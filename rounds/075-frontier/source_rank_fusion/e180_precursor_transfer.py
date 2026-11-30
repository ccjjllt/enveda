"""Blind precursor-mass retest on the sealed non-protonated E180 cohort."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
SLUG = "enveda-075-e18057-precursor-transfer"
MODEL = "enveda-075-0511-e18057-confirmation"
QUERY = "enveda-075-e180-nonprotonated-blind"
LABELS = "enveda-075-e180-nonprotonated-select"
N_MOLECULES = 57
N_SPECTRA = 201
ARMS = ("stock", "median_mass", "cross_adduct", "stable_3ppm")
PRIMARY = "stable_3ppm"
PROTON = 1.007276466621
WATER = 18.010564684
SHIFTS = {
    "[M-H]-": -PROTON, "[M+Na]+": 22.989218, "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": PROTON - WATER, "[M+K]+": 38.963158,
    "[M-H2O-H]-": -PROTON - WATER, "[M+CH2O2-H]-": 46.005479304 - PROTON,
    "[M+Cl]-": 34.968852682 + .000548580, "[M-2H2O+H]+": PROTON - 2 * WATER,
}


def select_nearest(formula_masses, mass):
    import numpy as np

    delta = np.abs(formula_masses - mass)
    order = np.argsort(delta, kind="stable")
    best = order[0]
    if delta[best] > max(.005, mass * 10e-6) or delta[order[1]] - delta[best] <= 1e-9:
        return None
    return int(best)


def neutral_centers(rows):
    from statistics import median

    ions = defaultdict(set)
    for row in rows:
        ion = row["adduct"]
        polarity = "positive" if ion.endswith("+") else "negative"
        if row["ionization_mode"] != polarity or ion not in SHIFTS:
            raise ValueError("Unexpected adduct or polarity in the prospective release")
        mz = float(row["precursor_mz"])
        if not 0. < mz < float("inf"):
            raise ValueError("Invalid focused precursor mass")
        ions[ion].add(mz)
    centers = {ion: median(masses) - SHIFTS[ion] for ion, masses in sorted(ions.items())}
    # Instrument error is applied to the observed ion, before subtracting its adduct offset.
    ranges = [(mz * (1 + ppm * 1e-6) - SHIFTS[ion])
              for ion, masses in sorted(ions.items()) for mz in sorted(masses) for ppm in (-3, 3)]
    return centers, ranges


def rerank(slate, rows):
    from statistics import median
    from formula_blind import MASSES

    centers, ranges = neutral_centers(rows)
    audit = dict(centers=centers, neutral_bounds_da=[min(ranges), max(ranges)], scans=len(rows))
    arms = dict.fromkeys(ARMS, slate)
    labels, compositions = formulas_for_slate(slate)
    if compositions is None or len(compositions[0]) < 2:
        return arms, dict(audit, applicable=False)
    unique, compositions = compositions
    masses = compositions @ MASSES

    def promote(winner):
        pos = labels.index(unique[winner])
        return [slate[pos], *slate[:pos], *slate[pos + 1:]]

    chosen = select_nearest(masses, median(centers.values()))
    if chosen is not None:
        arms["median_mass"] = promote(chosen)
        if len(centers) >= 2 and all(select_nearest(masses, m) == chosen for m in centers.values()):
            arms["cross_adduct"] = promote(chosen)
        if all(select_nearest(masses, m) == chosen for m in (min(ranges), max(ranges))):
            arms["stable_3ppm"] = promote(chosen)
    return arms, dict(audit, applicable=True, formula_count=len(unique),
                      median_winner=None if chosen is None else unique[chosen])


def predict(out, model_pin, query_manifest_pin):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    prior = json.loads(payload(mounted(MODEL, "e180_confirm_seal.json"), model_pin))
    source = json.loads(payload(mounted(QUERY, "blind_manifest.json"), query_manifest_pin))
    if (prior["status"] != "sealed" or prior["molecules"] != N_MOLECULES
            or prior["blind_manifest_sha256"] != query_manifest_pin or source["status"] != "frozen"):
        raise ValueError("The original inference and released query archives differ")
    base = rankings(payload(mounted(MODEL, "koushik_stock.csv"), prior["files"]["koushik_stock.csv"]))
    queries = mounted(QUERY, "test.parquet")
    payload(queries, source["files"]["test.parquet"])
    data = pq.read_table(queries, columns=["molecule_id", "spectrum_id", "adduct",
                                         "ionization_mode", "precursor_mz"]).to_pylist()
    grouped = defaultdict(list)
    for row in data:
        grouped[row["molecule_id"]].append(row)
    if (len(data) != N_SPECTRA or len({r["spectrum_id"] for r in data}) != N_SPECTRA
            or len(base) != N_MOLECULES or set(grouped) != base.keys()):
        raise ValueError("Unmatched prospective precursor or structure roster")
    result, audits = {}, {}
    for key, slate in base.items():
        arms, audit = rerank(slate, grouped[key])
        if any(Counter(r) != Counter(slate) for r in arms.values()):
            raise ValueError("Precursor mass experiment must preserve candidate membership")
        result[key] = arms
        audits[key] = audit
    pin = dump(out / "precursor_transfer_predictions.json", dict(rankings=result, audits=audits))
    dump(out / "precursor_transfer_seal.json", dict(
        status="sealed", cases=N_MOLECULES, spectra=N_SPECTRA, prediction_sha256=pin,
        model_sha256=model_pin, query_manifest_sha256=query_manifest_pin, primary=PRIMARY,
        protocol="Nearest formula across per-adduct medians. Primary requires the same choice at both"
                 " extremes of the observed precursor span after expanding each side by 3 ppm."
                 " Promote the earliest candidate of that formula. Other candidates keep their relative order."))


def grade(out, prediction_pin, label_pin):
    import numpy as np
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function
    from formula_blind import MASSES

    seal_path = mounted(SLUG, "precursor_transfer_seal.json")
    seal = json.loads(payload(seal_path, prediction_pin))
    result = json.loads(payload(seal_path.with_name("precursor_transfer_predictions.json"), seal["prediction_sha256"]))
    label_path = mounted(LABELS, "labels.parquet")
    payload(label_path, label_pin)
    labels = pq.read_table(label_path, columns=["molecule_id", "truth_key", "truth_smiles",
                                              "generic_murcko", "primary_adduct"]).to_pylist()
    if (seal["status"] != "sealed" or seal["primary"] != PRIMARY or len(labels) != N_MOLECULES
            or len({r["generic_murcko"] for r in labels}) != N_MOLECULES
            or {r["molecule_id"] for r in labels} != result["rankings"].keys()):
        raise ValueError("The separate label roster does not match the sealed prospective predictions")
    ident = identity_function()
    rows = []
    errors = []
    for label in labels:
        mid = label["molecule_id"]
        truth = ident(label["truth_smiles"])
        if truth is None or truth[0] != label["truth_key"]:
            raise ValueError("Incorrect normalized identity")
        audit = result["audits"][mid]
        arms = result["rankings"][mid]
        row = dict(molecule_id=mid, scaffold=label["generic_murcko"], primary_adduct=label["primary_adduct"],
                   observed_adducts=len(audit["centers"]), formula_comparison=audit["applicable"])
        _, comp = formulas_for_slate([label["truth_smiles"]])
        if comp is not None:
            truth_mass = float(comp[1][0] @ MASSES)
            errors.extend((m - truth_mass) / truth_mass * 1e6 for m in audit["centers"].values())
        for name in ARMS:
            row[name] = next((i for i, s in enumerate(arms[name], 1) if ident(s) == truth), 0)
            row["changed_" + name] = arms[name] != arms["stock"]
        rows.append(row)
    loc = out / "precursor_transfer_rows.csv"
    with loc.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    absolute = np.abs(errors)
    digest = dict(adduct_centers=len(errors), within_point_one_ppm=int(sum(absolute <= .1)),
                  quantiles_abs_ppm=np.quantile(absolute, [.5, .9, 1.]).tolist() if len(absolute) else [])
    dump(out / "precursor_transfer_result.json", dict(
        status="scored", primary=PRIMARY, seal_sha256=prediction_pin, labels_sha256=label_pin,
        per_query_sha256=sha256(loc.read_bytes()).hexdigest(), raw_precursor_diagnostic=digest,
        applicable=sum(r["formula_comparison"] for r in rows), multi_adduct=sum(r["observed_adducts"] >= 2 for r in rows),
        actions={arm: sum(r["changed_" + arm] for r in rows) for arm in ARMS},
        metrics={arm: summary(rows, arm, "stock") for arm in ARMS}))


def build(stage, out, prediction_version, seal):
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    ref = json.loads((ROOT / "data/references/075-0511-e18057-confirmation-2026-11-28.json").read_bytes())
    gpu = ref["gpu"]
    constants = ("SLUG", "MODEL", "QUERY", "LABELS", "N_MOLECULES", "N_SPECTRA", "ARMS", "PRIMARY", "SHIFTS")
    helpers = functions(HERE / "npx_head_protection.py", ["payload", "mounted", "dump", "rankings", "summary"])
    parse = functions(HERE / "fragment_formula_gate.py", ["formulas_for_slate"])
    predictor = ["select_nearest", "neutral_centers", "rerank", "predict"]
    files = {"formula_blind.py": (HERE.parent / "pure_isolates/formula_blind.py").read_bytes()}
    slug = SLUG
    if stage == "predict":
        if gpu["status"] != "COMPLETE":
            raise ValueError("Awaiting the original E180 inference seal")
        entry = f"predict(out,{gpu['seal_sha256']!r},{ref['blind_manifest_sha256']!r})"
        deps = [gpu["ref"], ref["frozen_queries"]]
        code = functions(Path(__file__), predictor)
    else:
        if seal is None or len(seal) != 64:
            raise ValueError("Provide the completed prediction seal digest")
        slug += "-score"
        deps = [f"{OWNER}/{SLUG}/{prediction_version}", ref["selection"]]
        entry = f"grade(out,{seal!r},{ref['labels_sha256']!r})"
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        code = functions(Path(__file__), ["grade"])
    data = {name: common["pack"](raw) for name, raw in files.items()}
    settings = "\n".join(f"{name}={globals()[name]!r}" for name in constants)
    runner = f"""import base64,csv,json,re,sys,subprocess,tempfile,zlib
from collections import Counter,defaultdict
from hashlib import sha256
from io import StringIO
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{settings}
{helpers}
{parse}
{code}
with tempfile.TemporaryDirectory(prefix='e18057-precursor-') as d:
    for name,(blob,pin) in {data!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:
            raise ValueError(name)
        (Path(d)/name).write_bytes(raw)
    sys.path.insert(0,d)
    {entry}
"""
    compile(runner, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(runner)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common["WHEEL"]],
                kernel_sources=deps, competition_sources=[], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "grade"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--prediction-version", type=int, default=1)
    cli.add_argument("--seal")
    build(**vars(cli.parse_args()))
