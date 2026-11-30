"""Reorder a fixed deep E18057 shortlist using differential measured neutral losses."""

import argparse
import json
import re
from hashlib import sha256
from inspect import getsource
from pathlib import Path
from runpy import run_path

import bond_cut_isomer as cut
import e180_precursor_transfer as ions
import los_full_fingerprint_rerank as ranking
import native_candidate_objective_nonh_pairs as nonh
import native_objective_e18057_real_slate as previous
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / "data/references"
SLUG = "enveda-075-e18057-native-loss-union"
PREDICTIONS = "e18057_native_loss_union_predictions.json"
PREDICTION_SEAL = "e18057_native_loss_union_seal.json"
RESULT = "e18057_native_loss_union_grade.json"
ROWS = "e18057_native_loss_union_ranks.csv"
FAMILIES = ("c34", "hplus_candidate_cosine_ce", "nonh_from_scratch", "adapt_all")
ROUTES = ("fiddle_top5", "c34_mass_top5", "catalog_top5", "shifted_fiddle_top5")
ARMS = ("rank_only", "measured", "mass_shift", "paired_measured", "paired_wrong")
OFFSETS = (-.070, -.035, 0., .035, .070)
FAMILY_DEPTH = 100
POLICY = (
    "Freeze four uncombined native-10ppm ranking families at 100 distinct official identities each. Prefer each "
    "family's measured FIDDLE route and refill from the other fixed formula routes only when it has fewer than "
    "100 identities. Form the same per-query union for every method. The baseline is rank-only equal RRF at "
    "offset 20. All methods keep formula slots fixed. In each same-formula group use the same acyclic heavy-atom "
    "single-bond formula loss hypotheses from the earlier native-adduct transfer. Include H- and authentic "
    "water-deficit or ammonium bookkeeping only for the supported ion. Weight a matched neutral loss by "
    "square-root intensity and capped inverse support frequency across the scoreable candidates in the group. "
    "Measured scores subtract mean neighboring shifts; the placebo uses only shifted positions. Require positive "
    "differential support on two distinct scans per promoted candidate. The wrong-spectrum arm uses equal scan "
    "and peak budgets, same ion, instrument and finite measured energy, with distinct query and peak bytes within "
    "10 Da. All arms use the same graph and equal rank fusion weights. No fit or label-dependent parameters. "
    "These are neutral-loss mass compatibilities, not identifications of fragments or reaction mechanisms."
)


def read_rankings(pins):
    path = mounted(pins["archive_ref"].split("/")[1], NEURAL_SEAL)
    manifest = checked(path, pins["archive_sha256"])
    if (manifest["status"] != "sealed" or manifest["labels_mounted"] or manifest["competition_submission"]
            or manifest["cases"] != 57 or manifest["scans"] != 201 or manifest["full_top"] != FAMILY_DEPTH
            or manifest["checkpoint_refs"]["blind_ref"] != pins["blind_ref"]
            or manifest["predictions_sha256"] != pins["archive_predictions_sha256"]):
        raise ValueError("Different frozen wide shortlist or native query roster")
    data = checked(path.with_name(NEURAL_PREDICTIONS), manifest["predictions_sha256"])
    return data


def rank_union(record, identify):
    if set(record["arms"]) != set(ROUTES):
        raise ValueError("Original formula routes changed")
    scores, representatives = {}, {}
    for family in FAMILIES:
        seen = set()
        for route in ROUTES:
            arm = record["arms"][route]
            source = arm["c34"] if family == "c34" else arm["by_model"][family]["real"]["neural"]
            if len(source) > FAMILY_DEPTH:
                raise ValueError("The frozen family list exceeds its budget")
            for literal in source:
                key = identify(literal)
                if key is None:
                    raise ValueError("Frozen shortlist contains an invalid identity")
                if key not in seen:
                    seen.add(key)
                    representatives.setdefault(key, literal)
                    scores[key] = scores.get(key, 0.) + 1. / (20 + len(seen))
                if len(seen) == FAMILY_DEPTH:
                    break
            if len(seen) == FAMILY_DEPTH:
                break
    return [representatives[key] for key in sorted(scores, key=lambda k: (-scores[k], representatives[k]))]


def physical_views(table):
    groups, usable = defaultdict(list), []
    seen = set()
    for row in table:
        q = row["molecule_id"]
        groups[q]
        ion = row["adduct"]
        if ion not in WATER_LOSS:
            continue
        precursor = row["precursor_mz"]
        if (row["instrument_type"] != "timsTOF" or row["ionization_mode"] != ("negative" if ion.endswith("-") else "positive")
                or not isfinite(precursor) or precursor <= 0):
            raise ValueError("A supported spectrum changed its measured acquisition metadata")
        peaks = tuple((mz, a) for mz, a in zip(row["ms2_mzs"], row["ms2_normalized_intensities"], strict=True)
                      if isfinite(mz) and isfinite(a))
        key = q, ion, peaks
        if key in seen:
            continue
        seen.add(key)
        retained = peaks_for_ranking(dict(precursor_mz=precursor, peaks=peaks))
        if len(retained) < 6:
            continue
        item = dict(query=q, ion=ion, energy=energy_key(row["collision_energy_ev"]), peaks=tuple(retained),
                    peak_signature=peaks, precursor=precursor, spectrum_id=row["spectrum_id"],
                    instrument=row["instrument_type"])
        groups[q].append(item)
        usable.append(item)
    paired = {}
    for q, scans in groups.items():
        actual, wrong, used = [], [], set()
        for left in scans:
            if not left["energy"]:
                continue
            options = [(abs(row["precursor"]-left["precursor"]), row["spectrum_id"], row)
                       for row in usable if row["query"] != q and row["spectrum_id"] not in used
                       and row["ion"] == left["ion"] and row["energy"] == left["energy"]
                       and row["instrument"] == left["instrument"] and row["peak_signature"] != left["peak_signature"]
                       and abs(row["precursor"]-left["precursor"]) <= 10.]
            if not options:
                continue
            right = min(options, key=lambda pair: pair[:2])[-1]
            used.add(right["spectrum_id"])
            size = min(len(left["peaks"]), len(right["peaks"]))
            actual.append(dict(left, peaks=left["peaks"][:size]))
            wrong.append(dict(right, peaks=right["peaks"][:size]))
        paired[q] = actual, wrong
    return groups, paired


def scan_scores(theory, scan):
    import numpy as np

    scored = np.zeros((len(OFFSETS), len(theory)), dtype=np.float64)
    count = len(theory)
    if count < 2:
        return scored
    masses, candidates = zip(*sorted((mass, i) for i, options in enumerate(theory) for mass in options), strict=True)
    total = fsum(a for _, a in scan["peaks"])
    for mz, intensity in scan["peaks"]:
        if mz < 35 or scan["precursor"] - mz < 15:
            continue
        epsilon = min(.015, max(.003, mz * 20e-6))
        for i, offset in enumerate(OFFSETS):
            center = scan["precursor"] - mz + offset
            positions = set(candidates[bisect_left(masses, center - epsilon):bisect_right(masses, center + epsilon)])
            if positions:
                weight = (intensity / total) * log((count + 1) / (len(positions) + 1))
                scored[i, sorted(positions)] += weight
    return scored


def supports(theories, scans, mass_shift):
    import numpy as np

    count = len(next(iter(theories.values())))
    total, positive = np.zeros(count), np.zeros(count, dtype=np.int32)
    for scan in scans:
        source = theories[scan["ion"]]
        active = [i for i, row in enumerate(source) if row]
        if len(active) < 2:
            continue
        values = scan_scores([source[i] for i in active], scan)
        if mass_shift:
            differential = .5 * (values[1] + values[3] - values[0] - values[4])
        else:
            differential = values[2] - .5 * (values[1] + values[3])
        total[active] += differential
        positive[active] += differential > 0
    repeats = (positive >= 2) & (total > 0)
    return np.where(repeats, total / max(1, len(scans)), 0.)


def reorder(slates, indexes, measures):
    from scipy.stats import rankdata

    for name, evidence in measures.items():
        if not any(evidence > 0):
            continue
        old = slates[name]
        physical_rank = rankdata(-evidence, method="average") - 1.
        order = sorted(range(len(indexes)), key=lambda i: (i + physical_rank[i], i))
        revised = [old[indexes[i]] for i in order]
        for position, literal in zip(indexes, revised, strict=True):
            old[position] = literal


def predict(out, pins):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    if list(Path("/kaggle/input").rglob("labels.parquet")):
        raise ValueError("Anonymous ranking must not mount any answer file")
    records = read_rankings(pins)
    path = mounted(pins["blind_ref"].split("/")[1], "blind_manifest.json")
    manifest = checked(path, QUERY_MANIFEST)
    scans_path = path.with_name("test.parquet")
    if manifest["files"]["test.parquet"] != QUERY_PIN or digest(scans_path) != QUERY_PIN:
        raise ValueError("Measured E18057 spectrum bytes changed")
    fields = ("molecule_id", "spectrum_id", "adduct", "instrument_type", "ionization_mode",
              "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities")
    table = pq.read_table(scans_path, columns=list(fields)).to_pylist()
    if len(table) != 201 or len({r["spectrum_id"] for r in table}) != 201:
        raise ValueError("Measured spectrum roster differs")
    groups, paired = physical_views(table)
    if len(records) != 57 or records.keys() != groups.keys():
        raise ValueError("Candidate and acquisition query rosters differ")
    identify = identity_function()
    ranked = {}

    @lru_cache(maxsize=30000)
    def chemistry(literal):
        mol = Chem.MolFromSmiles(literal)
        if mol is None:
            raise ValueError("An official candidate does not yield its neutral formula")
        return CalcMolFormula(mol), loss_formulas(literal)

    for q, rec in records.items():
        ordered = rank_union(rec, identify)
        methods = {arm: list(ordered) for arm in ARMS}
        by_formula = defaultdict(list)
        for i, literal in enumerate(ordered):
            by_formula[chemistry(literal)[0]].append(i)
        real, (subset, wrong) = groups[q], paired[q]
        for indexes in by_formula.values():
            if len(indexes) < 2 or not real:
                continue
            graphs = [chemistry(ordered[i])[1] for i in indexes]
            theories = {ion: [losses(graph, ion) if graph is not None else () for graph in graphs]
                        for ion in sorted({scan["ion"] for scan in real})}
            measures = dict(measured=supports(theories, real, False), mass_shift=supports(theories, real, True),
                            paired_measured=supports(theories, subset, False), paired_wrong=supports(theories, wrong, False))
            reorder(methods, indexes, measures)
        roster = set(ordered)
        if len(roster) != len(ordered) or any(set(a) != roster for a in methods.values()):
            raise ValueError("A physical experiment changed frozen candidate membership")
        ranked[q] = dict(stock=rec["stock"], rankings=methods, scans=len(real), paired_scans=len(subset),
                         supported_ions=dict(Counter(r["ion"] for r in real)))
    pin = emit(out / PREDICTIONS, ranked)
    seal = dict(status="sealed", cases=len(ranked), scans=201, inputs=pins, no_labels=True, competition_submission=False,
                candidate_pairs=sum(len(r["rankings"]["rank_only"]) for r in ranked.values()),
                paired_queries=sum(r["paired_scans"] >= 2 for r in ranked.values()),
                measured_queries=sum(r["scans"] >= 2 for r in ranked.values()),
                changed_queries={a: sum(r["rankings"][a] != r["rankings"]["rank_only"] for r in ranked.values())
                                 for a in ARMS[1:]},
                predictions_sha256=pin, policy=POLICY, arms=ARMS)
    emit(out / PREDICTION_SEAL, seal)
    print(json.dumps(seal), flush=True)


def paired_mrr(rows, observed, reference):
    from random import Random

    def inverse(rank):
        return 1 / rank if 0 < rank <= 25 else 0.

    changes = [inverse(r[observed]) - inverse(r[reference]) for r in rows]
    rng = Random(20261129)
    n = len(changes)
    draws = sorted(fsum(rng.choices(changes, k=n)) / n for _ in range(4000))
    return dict(delta_mrr25=fsum(changes) / n, paired_interval95=[draws[100], draws[3900]],
                gained=sum(0 < r[observed] <= 25 and not 0 < r[reference] <= 25 for r in rows),
                lost=sum(0 < r[reference] <= 25 and not 0 < r[observed] <= 25 for r in rows))


def grade(out, pins):
    import csv
    import pyarrow.parquet as pq

    path = mounted(pins["prediction_ref"].split("/")[1], PREDICTION_SEAL)
    manifest = checked(path, pins["prediction_pin"])
    if (manifest["status"] != "sealed" or manifest["no_labels"] is not True or manifest["competition_submission"]
            or manifest["cases"] != 57 or tuple(manifest["arms"]) != ARMS or manifest["policy"] != POLICY):
        raise ValueError("Independent scoring did not receive the exact blind experiment")
    predictions = checked(path.with_name(PREDICTIONS), manifest["predictions_sha256"])
    labels_path = mounted(pins["labels_ref"].split("/")[1], "labels.parquet")
    if digest(labels_path) != pins["labels_sha256"]:
        raise ValueError("The independent truth roster changed")
    labels = pq.read_table(labels_path, columns=["molecule_id", "truth_smiles", "truth_key", "heavy",
                                                "generic_murcko", "primary_adduct"]).to_pylist()
    if len(labels) != 57 or len({x["generic_murcko"] for x in labels}) != 57 or predictions.keys() != {
            r["molecule_id"] for r in labels}:
        raise ValueError("Expected the same 57 independent scaffold queries")
    identify = identity_function()
    rows = []
    for truth in sorted(labels, key=lambda r: r["molecule_id"]):
        q = truth["molecule_id"]
        rec = predictions[q]
        key = (truth["truth_key"], tuple(tuple(x) for x in json.loads(truth["heavy"])))
        if identify(truth["truth_smiles"]) != key:
            raise ValueError("Official held identity mapping changed")
        stock = rec["stock"]
        row = dict(molecule_id=q, ion=truth["primary_adduct"], paired_scans=rec["paired_scans"],
                   stock=first_rank(stock, key, identify))
        candidate_set = set(map(identify, rec["rankings"]["rank_only"]))
        row["union_present"] = bool(key in candidate_set)
        for arm, ranked in rec["rankings"].items():
            if None in candidate_set or set(map(identify, ranked)) != candidate_set or len(ranked) != len(candidate_set):
                raise ValueError("A grade arm changed or duplicated frozen candidates")
            hybrid = conservative(stock, ranked, identify)
            if hybrid[:20] != stock[:20]:
                raise ValueError("A tail variant changed the first twenty positions")
            row[f"{arm}_direct"] = first_rank(ranked, key, identify)
            row[f"{arm}_protected"] = first_rank(hybrid, key, identify)
        rows.append(row)
    if sum(bool(row["stock"]) for row in rows) != 1:
        raise ValueError("Original frozen control no longer reproduces the independent one-hit score")
    all_metrics = {k: metrics(rows, k) for k in ("stock", *(f"{a}_{v}" for a in ARMS for v in ("direct", "protected")))}
    paired = [r for r in rows if r["paired_scans"] >= 2]
    paired_keys = [f"{a}_{v}" for a in ("rank_only", "paired_measured", "paired_wrong") for v in ("direct", "protected")]
    path = out / ROWS
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status="scored", cases=57, competition_submission=False, predictions=pins["prediction_ref"],
                  prediction_sha256=pins["prediction_pin"], same_candidates=True, policy=POLICY,
                  union_hits=sum(row["union_present"] for row in rows),
                  union_stock_misses=sum(row["union_present"] and not row["stock"] for row in rows),
                  all=all_metrics, paired={k: metrics(paired, k) for k in paired_keys} if paired else {},
                  contrasts={view: dict(
                      measured_vs_rank=paired_mrr(rows, f"measured_{view}", f"rank_only_{view}"),
                      measured_vs_shift=paired_mrr(rows, f"measured_{view}", f"mass_shift_{view}"),
                      measured_vs_wrong=paired_mrr(paired, f"paired_measured_{view}", f"paired_wrong_{view}") if paired else None
                  ) for view in ("direct", "protected")},
                  rows_sha256=digest(path))
    emit(out / RESULT, result)
    print(json.dumps(result), flush=True)


def build(stage, out, prediction_pin=None, prediction_version=2):
    report = json.loads((REFERENCES / "075-native-objective-e18057-slate-2026-11-29.json").read_bytes())
    src = report["adapted_prediction"]
    if (report["status"] != "VERIFIED" or src["seal"]["labels_mounted"] is not False
            or not set(FAMILIES[1:]) <= set(src["seal"]["variants"])):
        raise ValueError("Expected the verified full-depth anonymous family export")
    pin_pattern = r"[0-9a-f]{64}"
    const = {k: globals()[k] for k in ("PREDICTIONS", "PREDICTION_SEAL", "RESULT", "ROWS", "FAMILIES", "ROUTES",
                                      "ARMS", "OFFSETS", "FAMILY_DEPTH", "POLICY")}
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    if stage == "predict":
        if prediction_pin is not None:
            raise ValueError("Anonymous ranking does not consume downstream hashes")
        pins = dict(archive_ref=src["ref"], archive_sha256=src["sha256"],
                    archive_predictions_sha256=src["seal"]["predictions_sha256"],
                    blind_ref=src["seal"]["checkpoint_refs"]["blind_ref"])
        mounts = [pins["archive_ref"], pins["blind_ref"]]
        const.update(NEURAL_SEAL=previous.NEURAL_SEAL, NEURAL_PREDICTIONS=previous.NEURAL_PREDICTIONS,
                     QUERY_MANIFEST=ranking.QUERY_MANIFEST, QUERY_PIN=ranking.QUERY_PIN,
                     ELEMENT_MASS=cut.ELEMENT_MASS, PROTON=ions.PROTON, WATER=ions.WATER, SHIFTS=ions.SHIFTS,
                     WATER_LOSS={"[M-H]-": 0, "[M+NH4]+": 0, "[M-H2O+H]+": 1, "[M-2H2O+H]+": 2, "[M-H2O-H]-": 1})
        methods = [getsource(cut.neutral_dbe_valid), getsource(nonh.energy_key),
                   functions(HERE.parent / "e180_holdout/native_adduct_fragment_probe.py", ["loss_formulas", "losses"]),
                   functions(HERE.parent / "pure_isolates/formula_blind.py", ["peaks_for_ranking"]),
                   *(getsource(f) for f in (read_rankings, rank_union, physical_views, scan_scores, supports, reorder, predict))]
        names = (PREDICTION_SEAL, PREDICTIONS)
        slug = SLUG
    else:
        if not re.fullmatch(pin_pattern, prediction_pin or ""):
            raise ValueError("Score requires the exact independent prediction seal SHA-256")
        labels = json.loads((REFERENCES / "075-0511-e18057-confirmation-2026-11-28.json").read_bytes())
        pins = dict(prediction_ref=f"jiyujia/{SLUG}/{prediction_version}", prediction_pin=prediction_pin,
                    labels_ref=labels["selection"], labels_sha256=labels["labels_sha256"])
        mounts = [pins["prediction_ref"], pins["labels_ref"]]
        const.update(STOCK_LIMIT=ranking.STOCK_LIMIT, STOCK_HEAD=ranking.STOCK_HEAD)
        methods = [getsource(f) for f in (ranking.conservative, ranking.first_rank, previous.metrics, paired_mrr, grade)]
        names = (RESULT, ROWS)
        slug = SLUG + "-score"
    metadata = dict(id=f"jiyujia/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts, competition_sources=[],
                    dataset_sources=[common["WHEEL"] + "/1"], docker_image=common["IMAGE"])
    runtime = "\n\n".join((
        "import os, json, sys, subprocess\nfrom bisect import bisect_left, bisect_right\n"
        "from collections import Counter, defaultdict\nfrom functools import lru_cache\n"
        "from hashlib import sha256\nfrom math import fsum, isfinite, log\nfrom pathlib import Path\n"
        "for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'\n"
        "inputs = Path('/kaggle/input')",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{k} = {v!r}" for k, v in const.items()),
        functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"]),
        functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"]),
        *methods, f"{stage}(Path('/kaggle/working'), {pins!r})",
    )) + "\n"
    compile(runtime, slug, "exec")
    out.mkdir(parents=True, exist_ok=False)
    raw = json.dumps(metadata, indent=2) + "\n"
    (out / "run.py").write_text(runtime)
    (out / "kernel-metadata.json").write_text(raw)
    version = prediction_version if stage == "predict" else 1
    return dict(ref=f"{metadata['id']}/{version}", mounts=mounts, outputs=names,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prediction-pin")
    parser.add_argument("--prediction-version", type=int, choices=(1, 2), default=2)
    print(json.dumps(build(**vars(parser.parse_args()))))
