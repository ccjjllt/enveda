"""Fit same-source precursor corrections and validate on the scaffold-purged Class1 panel."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
TRAIN_SOURCE = "enveda-np-examples"
QUERY = "enveda-075-class1-query-only"
MODEL = "enveda-075-0511-class1-native-top5"
SLUG = "enveda-075-class1-precursor-calibration"
FIT_FILE = "calibration_fit.json"
PRED_FILE = "calibration_predictions.json"
SEAL_FILE = "calibration_seal.json"
RESULT_FILE = "calibration_score.json"
ROWS_FILE = "calibration_rows.csv"
N_CASES = 48
N_SCANS = 184
LABEL_PIN = "ded91fc71d012829020ca30b61f4d741eeea1ef615560f749088fd58bee3b083"
QUERY_PIN = "aef188a4c89e5c0ec4dea361f793557edd51950fdbbbf33823b727fc5429f09c"
SHIFTS = {"[M+H]+": 1.007276466621, "[M-H]-": -1.007276466621}
ARMS = ("stock", "raw_protected", "calibrated_protected")
RANK_ARMS = (*ARMS, "official_positive_protected")
RANK_PROTOCOL = {
    "arms": list(RANK_ARMS),
    "official_positive_offset_da": 0.000548,
    "official_input": "Simulate the organizer's hidden-test convention on uncorrected Class1 input. Subtract the offset for positive ions and retain negative raw m/z. Use the raw arm's protection gate and fitted residual radii without a fitted bias.",
}
MIN_FIT = 15
PROTOCOL = {
    "fit": "One signed ppm median per normalized compound/adduct after deduplicating observed m/z. Fit a second median across compounds. Fit radius is the empirical 80th percentile absolute residual of the compound medians. Require >=15 independent compounds per adduct. Purge all Class1 identity keys and generic Murcko scaffolds, including the empty scaffold.",
    "primary_precision": "Raw vs calibrated median absolute ppm across eligible compound-adduct pairs on the 48 frozen Class1 cases. Scan-weighted precision is secondary.",
    "ranking": "Equal adduct median neutral centers. The winner must be uniquely closest at the overall center and both extremes of the union of adduct centers expanded by each adduct's training residual radius. Require each mass distance to be within max(5 mDa, 10 ppm). Use the same gate for both arms, preserve candidate membership, and move only the first structure with the winning neutral formula to rank 1.",
}


@lru_cache(maxsize=2000)
def neutral_structure(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
        return None
    if any(atom.GetIsotope() for atom in mol.GetAtoms()):
        return None
    return CalcExactMolWt(mol), CalcMolFormula(mol)


def checked_labels(bundle):
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function

    identify = identity_function()
    rows = pq.read_table(BytesIO(payload(bundle / "labels.parquet", LABEL_PIN)),
                         columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    if (len(rows) != N_CASES or len({r["molecule_id"] for r in rows}) != N_CASES
            or len({r["truth_key"] for r in rows}) != N_CASES):
        raise ValueError("Changed frozen Class1 labels")
    for row in rows:
        key = identify(row["truth_smiles"])
        if key is None or key[0] != row["truth_key"]:
            raise ValueError("Invalid official truth identity")
    return rows


def ion_error(measured, exact):
    return (measured / exact - 1.) * 1.e6


def fit(out, bundle):
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    held = [describe(r["truth_smiles"]) for r in checked_labels(bundle)]
    if any(d is None for d in held):
        raise ValueError("Could not exclude all held structures")
    keys = {d[0] for d in held}
    scaffolds = {d[3] for d in held}
    train = mounted(COMPETITION.lower(), "train.parquet")
    records = pq.read_table(train, columns=["adduct", "precursor_mz", "normalized_smiles", "instrument_type"],
                            filters=[("ingest_lib", "=", TRAIN_SOURCE)]).to_pylist()
    if len(records) != 1184:
        raise ValueError("Unexpected number of authentic source spectra")
    samples, exact_masses = defaultdict(set), defaultdict(set)
    retained, exclusions = set(), Counter()
    for row in records:
        smiles, ion = row["normalized_smiles"], row["adduct"]
        if str(row["instrument_type"]).lower().strip() != "timstof" or ion not in SHIFTS:
            exclusions["other_instrument_or_adduct"] += 1
            continue
        d = describe(smiles)
        if d is None:
            raise ValueError("Unknown generic scaffold in source row")
        key, heavy, _, scaffold = d
        if key in keys or scaffold in scaffolds:
            exclusions["held_identity" if key in keys else "held_scaffold"] += 1
            continue
        structure = neutral_structure(smiles)
        mz = float(row["precursor_mz"])
        if structure is None or not 0. < mz < math.inf:
            exclusions["unusable_neutral_or_precursor"] += 1
            continue
        exact = structure[0] + SHIFTS[ion]
        group = (key, heavy, ion)
        retained.add((key, scaffold))
        exact_masses[group].add(exact)
        samples[group].add(ion_error(mz, exact))
    if keys & {k for k, _ in retained} or scaffolds & {s for _, s in retained}:
        raise ValueError("Held identity or scaffold leaked into the fit")
    groups = defaultdict(list)
    for group, values in samples.items():
        if max(exact_masses[group]) - min(exact_masses[group]) > 1e-8:
            raise ValueError("One normalized identity has contradictory monoisotopic masses")
        groups[group[-1]].append(median(values))
    models = {}
    for adduct in sorted(SHIFTS):
        values = groups[adduct]
        if len(values) >= MIN_FIT:
            bias = median(values)
            radius = float(np.quantile(np.abs(np.asarray(values) - bias), .8))
            models[adduct] = dict(identities=len(values), bias_ppm=bias, residual_radius_ppm=radius)
    if not models:
        raise ValueError("No adduct met minimum independent calibration sample size")
    result = dict(status="sealed_calibration_fit", protocol=PROTOCOL, exclusion_payload_sha256=LABEL_PIN,
                  source=f"{TRAIN_SOURCE}/timsTOF", source_rows=len(records), held_identities=len(keys),
                  held_generic_scaffolds=len(scaffolds), held_acyclic="" in scaffolds,
                  fit_identities=len({k for k, _ in retained}), fit_generic_scaffolds=len({s for _, s in retained}),
                  excluded_rows=dict(exclusions), adduct_sample_counts={a: len(groups[a]) for a in sorted(SHIFTS)},
                  models=models)
    dump(out / FIT_FILE, result)
    print("Frozen per-adduct aggregate fit", models, flush=True)


def corrected_mz(mz, bias):
    return mz / (1. + bias * 1.e-6)


def protected_order(slate, observations, model, correction):
    distinct, formula_order = {}, []
    for text in slate:
        info = neutral_structure(text)
        if info is None:
            return slate
        mass, formula = info
        distinct.setdefault(formula, mass)
        formula_order.append(formula)
    if len(distinct) < 2 or not observations:
        return slate
    centers, extremes = [], []
    for ion, raw_mz in sorted(observations.items()):
        settings = model[ion]
        bias = settings["bias_ppm"] if correction else 0.
        focused = corrected_mz(median(raw_mz), bias)
        radius = settings["residual_radius_ppm"]
        centers.append(focused - SHIFTS[ion])
        extremes.extend((corrected_mz(focused, radius) - SHIFTS[ion],
                         corrected_mz(focused, -radius) - SHIFTS[ion]))

    def nearest(mass):
        choices = sorted((abs(mass - theory), key) for key, theory in distinct.items())
        error, key = choices[0]
        return key if error <= max(.005, mass * 10.e-6) and choices[1][0] - error > 1e-9 else None

    winner = nearest(median(centers))
    if winner is None or nearest(min(extremes)) != winner or nearest(max(extremes)) != winner:
        return slate
    pos = formula_order.index(winner)
    return [slate[pos], *slate[:pos], *slate[pos + 1:]]


def predict(out, fit_pin, gpu_pin):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    fitted = json.loads(payload(mounted(SLUG + "-fit", FIT_FILE), fit_pin))
    if (fitted["status"] != "sealed_calibration_fit" or fitted["protocol"] != PROTOCOL
            or fitted["exclusion_payload_sha256"] != LABEL_PIN):
        raise ValueError("Changed calibration protocol or model inputs")
    query = mounted(QUERY, "class1_anonymous_queries.parquet")
    payload(query, QUERY_PIN)
    rows = pq.read_table(query, columns=["molecule_id", "spectrum_id", "adduct", "ionization_mode",
                                        "precursor_mz"]).to_pylist()
    mids = {r["molecule_id"] for r in rows}
    if len(rows) != N_SCANS or len(mids) != N_CASES or len({r["spectrum_id"] for r in rows}) != N_SCANS:
        raise ValueError("Unexpected anonymous payload roster")
    models, centers = fitted["models"], defaultdict(lambda: defaultdict(set))
    measurements, rankings_by_id = [], {}
    for row in rows:
        mid, ion = row["molecule_id"], row["adduct"]
        mz = float(row["precursor_mz"])
        if not 0. < mz < math.inf:
            raise ValueError("Invalid anonymous precursor mass")
        if ion not in models:
            continue
        polarity = "positive" if ion.endswith("+") else "negative"
        if row["ionization_mode"].lower() != polarity:
            raise ValueError("Adduct has inconsistent polarity")
        centers[mid][ion].add(mz)
        measurements.append(dict(molecule_id=mid, spectrum_id=row["spectrum_id"], ion=ion, raw_mz=mz,
                                 calibrated_mz=corrected_mz(mz, models[ion]["bias_ppm"])))
    if gpu_pin:
        seal_path = mounted(MODEL, "class1_koushik_seal.json")
        seal = json.loads(payload(seal_path, gpu_pin))
        if seal["status"] != "sealed" or seal["queries"] != N_CASES or seal["queries_sha256"] != QUERY_PIN:
            raise ValueError("Unexpected frozen GPU candidate roster")
        stock = rankings(payload(seal_path.parent / "koushik_stock.csv", seal["hashes"]["koushik_stock.csv"]))
        if stock.keys() != mids:
            raise ValueError("Candidate and anonymous query rosters differ")
        for mid, slate in stock.items():
            arms = dict(stock=slate, raw_protected=protected_order(slate, centers[mid], models, False),
                        calibrated_protected=protected_order(slate, centers[mid], models, True))
            if any(Counter(order) != Counter(slate) for order in arms.values()):
                raise ValueError("Calibration modified candidate membership")
            rankings_by_id[mid] = arms
    pred = dict(measurements=measurements, rankings=rankings_by_id,
                covered_molecules=len(centers), covered_spectra=len(measurements))
    checksum = dump(out / PRED_FILE, pred)
    dump(out / SEAL_FILE, dict(status="sealed_predictions", fit_sha256=fit_pin, query_sha256=QUERY_PIN,
                               gpu_sha256=gpu_pin, protocol=PROTOCOL, cases=N_CASES,
                               covered_spectra=len(measurements), prediction_sha256=checksum))


def predict_rank(out, fit_pin, gpu_pin):
    import tempfile

    with tempfile.TemporaryDirectory(prefix="class1-rank-base-") as directory:
        base = Path(directory)
        predict(base, fit_pin, gpu_pin)
        seal = json.loads((base / SEAL_FILE).read_bytes())
        pred = json.loads(payload(base / PRED_FILE, seal["prediction_sha256"]))

    fitted = json.loads(payload(mounted(SLUG + "-fit", FIT_FILE), fit_pin))
    centers = defaultdict(lambda: defaultdict(set))
    for row in pred["measurements"]:
        ion = row["ion"]
        offset = RANK_PROTOCOL["official_positive_offset_da"] if ion.endswith("+") else 0.
        centers[row["molecule_id"]][ion].add(row["raw_mz"] - offset)
    for mid, arms in pred["rankings"].items():
        slate = arms["stock"]
        official = protected_order(slate, centers[mid], fitted["models"], False)
        if Counter(official) != Counter(slate):
            raise ValueError("The official offset changed candidate membership")
        arms["official_positive_protected"] = official

    checksum = dump(out / PRED_FILE, pred)
    dump(out / SEAL_FILE, dict(seal, rank_protocol=RANK_PROTOCOL, prediction_sha256=checksum))


def metrics(evidence):
    import numpy as np

    raw, corrected = np.asarray(evidence, dtype=float).T
    def arm(errors):
        absolute = np.abs(errors)
        return dict(median_signed_ppm=float(np.median(errors)), median_abs_ppm=float(np.median(absolute)),
                    p90_abs_ppm=float(np.quantile(absolute, .9)), within_1ppm=int(sum(absolute <= 1)),
                    within_3ppm=int(sum(absolute <= 3)))
    return dict(pairs=len(evidence), raw=arm(raw), calibrated=arm(corrected),
                improved=int(sum(np.abs(corrected) < np.abs(raw))))


def grade(out, bundle, predict_slug, predict_pin):
    from c39_request_cache import identity_function

    seal_path = mounted(predict_slug, SEAL_FILE)
    seal = json.loads(payload(seal_path, predict_pin))
    if (seal["status"] != "sealed_predictions" or seal["cases"] != N_CASES
            or seal["query_sha256"] != QUERY_PIN or seal["protocol"] != PROTOCOL):
        raise ValueError("Changed anonymous prediction protocol")
    pred = json.loads(payload(seal_path.parent / PRED_FILE, seal["prediction_sha256"]))
    truth = {r["molecule_id"]: r for r in checked_labels(bundle)}
    unique = defaultdict(dict)
    scan_errors = []
    for row in pred["measurements"]:
        mid, ion = row["molecule_id"], row["ion"]
        neutral = neutral_structure(truth[mid]["truth_smiles"])
        if neutral is None:
            raise ValueError("Missing exact mass for a covered sample")
        expected = neutral[0] + SHIFTS[ion]
        errors = [ion_error(row[key], expected) for key in ("raw_mz", "calibrated_mz")]
        unique[mid, ion][row["raw_mz"]] = errors
        scan_errors.append(errors)
    by_ion, mass_rows = defaultdict(list), []
    for (mid, ion), mapping in sorted(unique.items()):
        raw, cal = zip(*mapping.values(), strict=True)
        pair = (median(raw), median(cal))
        by_ion[ion].append(pair)
        mass_rows.append(dict(molecule_id=mid, ion=ion, raw_ppm=pair[0], calibrated_ppm=pair[1]))
    metric = dict(primary=metrics([v for pairs in by_ion.values() for v in pairs]), scan_weighted=metrics(scan_errors),
                  by_adduct={a: metrics(v) for a, v in by_ion.items()},
                  covered_molecules=len({m for m, _ in unique}), covered_spectra=len(scan_errors))
    ranked = pred["rankings"]
    rank_metrics, changes = {}, {}
    if ranked:
        if set(ranked) != set(truth):
            raise ValueError("Structural comparison must cover the full Class1 roster")
        identify = identity_function()
        rows = []
        for mid, arms in ranked.items():
            label = truth[mid]
            key = identify(label["truth_smiles"])
            row = dict(molecule_id=mid, scaffold=label["scaffold"])
            for name in ARMS:
                row[name] = next((i for i, s in enumerate(arms[name], 1) if identify(s) == key), 0)
            rows.append(row)
        rank_metrics = {name: summary(rows, name, "stock") for name in ARMS}
        rank_metrics["calibrated_vs_raw"] = summary(rows, "calibrated_protected", "raw_protected")
        changes = {name: sum(arms[name] != arms["stock"] for arms in ranked.values()) for name in ARMS}
        ranks_file = out / "calibration_rank_rows.csv"
        with ranks_file.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        rank_metrics["per_query_sha256"] = sha256(ranks_file.read_bytes()).hexdigest()
    file = out / ROWS_FILE
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(mass_rows[0]))
        writer.writeheader()
        writer.writerows(mass_rows)
    digest = sha256(file.read_bytes()).hexdigest()
    dump(out / RESULT_FILE, dict(status="scored", prediction_sha256=predict_pin, label_sha256=LABEL_PIN,
                                 mass=metric, rank_metrics=rank_metrics, changes=changes, per_query_sha256=digest))
    print("Class1 held-out mass summary", metric, flush=True)


def grade_rank(out, bundle, predict_slug, predict_pin):
    import tempfile

    seal = json.loads(payload(mounted(predict_slug, SEAL_FILE), predict_pin))
    if seal.get("rank_protocol") != RANK_PROTOCOL:
        raise ValueError("Changed Class1 ranking protocol or missing official offset arm")
    ranks_name = "calibration_rank_rows.csv"
    with tempfile.TemporaryDirectory(prefix="class1-rank-grade-") as directory:
        base = Path(directory)
        grade(base, bundle, predict_slug, predict_pin)
        result = json.loads((base / RESULT_FILE).read_bytes())
        ranks = (base / ranks_name).read_bytes()
        mass = (base / ROWS_FILE).read_bytes()

    rows = list(csv.DictReader(StringIO(ranks.decode())))
    for row in rows:
        row.update({arm: int(row[arm]) for arm in RANK_PROTOCOL["arms"]})
    result["rank_metrics"].update(
        official_vs_raw=summary(rows, "official_positive_protected", "raw_protected"),
        calibrated_vs_official=summary(rows, "calibrated_protected", "official_positive_protected"),
    )
    result["rank_protocol"] = RANK_PROTOCOL
    (out / ranks_name).write_bytes(ranks)
    (out / ROWS_FILE).write_bytes(mass)
    dump(out / RESULT_FILE, result)


def build(args):
    from real_trace_build import CFG, functions

    stage, out = args.stage, args.out
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    slug = f"{SLUG}-{stage.replace('predict', 'pred')}"
    deps, competition, files = [], [], {}
    if stage == "fit" or stage.endswith("grade"):
        label_path = CFG["class1"][2]
        files["labels.parquet"] = label_path.read_bytes()
        if sha256(files["labels.parquet"]).hexdigest() != LABEL_PIN:
            raise ValueError("Class1 label pin mismatch")
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
    if stage == "fit":
        funcs = ["neutral_structure", "checked_labels", "ion_error", "fit"]
        competition = [COMPETITION]
        entry = "fit(out,tmp)"
    elif stage.endswith("predict"):
        if not args.fit_sha:
            raise ValueError("Missing fit artifact digest")
        gpu = args.gpu_sha if stage == "rank-predict" else None
        if stage == "rank-predict" and gpu is None:
            raise ValueError("Missing GPU seal digest")
        deps = [f"{OWNER}/{SLUG}-fit/{args.fit_version}", f"{OWNER}/{QUERY}/1"]
        if gpu:
            deps.append(f"{OWNER}/{MODEL}/{args.gpu_version}")
        funcs = ["neutral_structure", "corrected_mz", "protected_order", "predict"]
        entry = f"predict(out,{args.fit_sha!r},{gpu!r})"
        if stage == "rank-predict":
            funcs.append("predict_rank")
            entry = f"predict_rank(out,{args.fit_sha!r},{gpu!r})"
    else:
        if not args.pred_sha:
            raise ValueError("Missing blind prediction seal digest")
        pred_sl = f"{SLUG}-{stage.replace('grade', 'pred')}"
        deps = [f"{OWNER}/{pred_sl}/{args.pred_version}"]
        funcs = ["neutral_structure", "checked_labels", "ion_error", "metrics", "grade"]
        entry = f"grade(out,tmp,{pred_sl!r},{args.pred_sha!r})"
        if stage == "rank-grade":
            funcs.append("grade_rank")
            entry = f"grade_rank(out,tmp,{pred_sl!r},{args.pred_sha!r})"
    keys = ("COMPETITION", "TRAIN_SOURCE", "QUERY", "MODEL", "SLUG", "FIT_FILE", "PRED_FILE", "SEAL_FILE",
            "RESULT_FILE", "ROWS_FILE", "N_CASES", "N_SCANS", "LABEL_PIN", "QUERY_PIN", "SHIFTS", "ARMS",
            "MIN_FIT", "PROTOCOL")
    values = {key: globals()[key] for key in keys}
    if stage.startswith("rank-"):
        values.update(ARMS=RANK_ARMS, RANK_PROTOCOL=RANK_PROTOCOL)
    constants = "\n".join(f"{key}={value!r}" for key, value in values.items())
    aliases = functions(HERE / "npx_head_protection.py", ["payload", "dump", "rankings", "summary"])
    aliases += "\n\n" + functions(HERE / "precursor_field_audit.py", ["mounted"])
    desc = functions(HERE.parent / "e180_holdout/select.py", ["generic_mol", "describe"]) if stage == "fit" else ""
    data = {name: common["pack"](content) for name, content in files.items()}
    runtime = functions(Path(__file__), funcs)
    runner = f"""import base64,csv,json,math,sys,subprocess,tempfile,zlib
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO,StringIO
from pathlib import Path
from statistics import median
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
TAUT=rdMolStandardize.TautomerEnumerator()
{constants}
{aliases}
{desc}
{runtime}
with tempfile.TemporaryDirectory(prefix='class1-mass-calibration-') as d:
    tmp=Path(d)
    for name,(packed,pin) in {data!r}.items():
        raw=zlib.decompress(base64.b64decode(packed))
        if sha256(raw).hexdigest()!=pin: raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,d)
    {entry}
"""
    compile(runner, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(runner)
    (out / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
        is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
        competition_sources=competition, dataset_sources=[common["WHEEL"]], kernel_sources=deps), indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "mass-predict", "mass-grade", "rank-predict", "rank-grade"))
    cli.add_argument("--out", type=Path, required=True)
    for key in ("fit", "gpu", "pred"):
        cli.add_argument(f"--{key}-sha")
        cli.add_argument(f"--{key}-version", type=int, default=1)
    build(cli.parse_args())
