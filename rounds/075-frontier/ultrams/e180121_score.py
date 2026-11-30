"""Package independent scoring of the UltraMS replay on the frozen E180121 C41 candidates."""

import argparse
from base64 import b64encode
import csv
from hashlib import sha256
from inspect import getsource
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path
import sys
from textwrap import indent


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / "data/references"
FUSION = HERE.parent / "source_rank_fusion"
FORMULA = HERE.parent / "formula_fiddle"
VIRTUAL = HERE.parent / "virtual_np"
OWNER = "jiyujia"
BLIND_SLUG = "enveda-075-ultrams-e180121-blind"
SLUG = "enveda-075-ultrams-e180121-score"
PREDICTIONS = "ultrams_e180121_predictions.json"
SEAL = "ultrams_e180121_prediction_seal.json"
RESULT = "ultrams_e180121_score.json"
ROWS = "ultrams_e180121_rows.csv"
ARMS = ("c41", "ultrams", "rrf25", "rrf25_hold_head", "wrong_spectrum")
PAIRS = (("ultrams", "wrong_spectrum"),)
PAIRED = 112
FORMULA_TABLE = Path("/private/tmp/enveda-ultrams-msnlib-formula-split-1129aa.csv.gz")
FORMULA_REVISION = "57ea342e927d4f4a76665c25484cefe9d16cda8b"
FORMULA_URL = ("https://huggingface.co/datasets/dsadd4/UltraMS-MSnLib-Benchmark/resolve/"
               f"{FORMULA_REVISION}/split_A_full_msnlib/formula_split.csv.gz")
FORMULA_PIN = "d52d77139c06d8662972fa638981894cf9f88fb3a5da1e1b73017b939d19fd4a"
FORMULA_BYTES = 86_748
FOLDS = {"train": (16_885, 446_667), "val": (2_110, 55_980), "test": (2_112, 57_437)}


def stock_control():
    reference = REFERENCES / "075-cr1-e180121-paired-2026-11-29"
    receipt = json.loads(reference.with_suffix(".json").read_bytes())
    raw = reference.with_suffix(".csv").read_bytes()
    if (receipt["status"] != "SCORED" or receipt["grade_status"] != "COMPLETE"
            or receipt["result"]["status"] != "scored" or receipt["result"]["cases"] != 121
            or sha256(raw).hexdigest() != receipt["result"]["rows_sha256"]):
        raise ValueError("The independently scored C41 control CSV differs from its archive")
    rows = list(csv.DictReader(StringIO(raw.decode())))
    values = {row["molecule_id"]: (int(row["stock"]), row["scaffold"], row["scaffold_disjoint"] == "True",
                                   int(row["scans"]), row["donor"] or None, row["donor_same_scaffold"] == "True")
              for row in rows}
    if (len(rows) != len(values) or len(rows) != 121
            or sum(r[0] > 0 for r in values.values()) != 108
            or sum(r[2] for r in values.values()) != 115 or sum(r[4] is not None for r in values.values()) != PAIRED):
        raise ValueError("Unexpected independently scored E180121 control roster")
    return values, receipt["result"]["rows_sha256"]


def rank_orders(stock, measured, wrong):
    from math import isfinite

    scores = [measured] + ([wrong] if wrong is not None else [])
    if any(not isinstance(values, list) or len(values) != BUDGET
           or any(type(s) not in (float, int) or not isfinite(s) for s in values) for values in scores):
        raise ValueError("The sealed spectrum scores do not cover the fixed candidates")
    indices = range(BUDGET)
    ultra = sorted(indices, key=lambda i: (-measured[i], i))
    ultra_ranks = {i: rank for rank, i in enumerate(ultra, 1)}
    rrf = sorted(indices, key=lambda i: (-(1 / (26 + i) + 1 / (25 + ultra_ranks[i])), i))
    held = [0] + [i for i in rrf if i != 0]
    misplaced = sorted(indices, key=lambda i: (-wrong[i], i)) if wrong is not None else None
    return {name: [stock[i] for i in order] if order is not None else None for name, order in
            zip(ARMS, (indices, ultra, rrf, held, misplaced), strict=True)}


def group_scores(rows):
    if not rows:
        return dict(cases=0, paired_cases=0, metrics={}, comparisons={})
    paired = [r for r in rows if r["wrong_spectrum"] is not None]
    metrics = {arm: summary(rows, arm, "c41") for arm in ARMS if arm != "wrong_spectrum"}
    if paired:
        metrics["wrong_spectrum"] = summary(paired, "wrong_spectrum", "c41")
    return dict(cases=len(rows), paired_cases=len(paired), metrics=metrics,
                comparisons={f"{left}_vs_{right}": summary(paired, left, right) for left, right in PAIRS}
                if paired else {})


def grade(out, prediction_ref, prediction_pin, label_ref, label_pin, label_sha, formula_blob):
    from math import isclose

    from rdkit import RDLogger
    from c39_request_cache import identity_function

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    path = mounted(prediction_ref.split("/")[1], SEAL)
    seal = checked(path, prediction_pin)
    if (seal["status"], seal["cases"], seal["scans"], seal["paired_wrong_cases"], seal["query_sha256"],
            seal["c41_sha256"], seal["c34_sha256"]) != ("sealed", CASES, SCANS, PAIRED, QUERY, C41, C34):
        raise ValueError("Wrong UltraMS E180121 prediction seal or anonymous provenance")
    if (seal["candidate_budget"] != BUDGET or seal["methods"] != list(ARMS)
            or seal["inputs"] != dict(assets_ref=ASSETS_REF, assets=ASSETS_PIN, spectra=BLIND, candidate=BASE)):
        raise ValueError("Changed UltraMS weights, spectra, candidate source or method budget")
    frozen = checked(path.with_name(PREDICTIONS), seal["predictions_sha256"])
    label_path = mounted(label_ref.split("/")[1], "e180121_score_only_labels_seal.json")
    label_seal = checked(label_path, label_pin)
    if (label_seal["status"], label_seal["cases"], label_seal["query_sha256"], label_seal["label_sha256"]) != (
            "sealed", CASES, QUERY, label_sha):
        raise ValueError("Wrong independently pinned E180121 labels")
    labels = checked(label_path.with_name("e180121_score_only_labels.json"), label_sha)
    scans = read_scans()
    donors = matching_donors(scans)
    representative = {q: min(group, key=lambda row: (abs(row["collision_energy_ev"][0] - 40), row["spectrum_id"]))
                      for q, group in scans.items()}
    baseline = first_formula_slots(representative)
    if (len(frozen) != CASES or not frozen.keys() == labels.keys() == baseline.keys() == CONTROL.keys()
            or len(donors) != PAIRED or not all(label["identity_disjoint"] for label in labels.values())):
        raise ValueError("The candidates, controls and independent truth have different rosters")
    truths = {q: identify(label["smiles"]) for q, label in labels.items()}
    if None in truths.values() or len(set(truths.values())) != CASES:
        raise ValueError("The archived E180121 identities differ or contain duplicates")
    train, val, test = split_compositions(b64decode(formula_blob, validate=True))

    rows = []
    for q, case in sorted(frozen.items()):
        label, truth = labels[q], truths[q]
        key, atoms = label["official_identity"]
        if truth != (key, tuple(tuple(part) for part in atoms)):
            raise ValueError(f"The independently archived official identity changed at {q}")
        stock = baseline[q]["c41"]
        donor = donors.get(q)
        wrong = case["wrong_scores"]
        if (case["stock"] != stock or case["donor"] != donor or (wrong is None) != (donor is None)
                or case["scans"] != [s["spectrum_id"] for s in scans[q]]
                or case["energies"] != [s["collision_energy_ev"][0] for s in scans[q]]):
            raise ValueError(f"Changed C41 slots, spectrum order or wrong-spectrum match at {q}")
        orders = rank_orders(stock, case["measured_scores"], wrong)
        if case["orders"] != orders:
            raise ValueError(f"The published score ranks, RRF or protected head did not replay at {q}")
        ranks = {arm: next((n for n, literal in enumerate(order, 1) if identify(literal) == truth), 0)
                 if order is not None else None for arm, order in orders.items()}
        if (any((rank > 0) != (ranks["c41"] > 0) for rank in ranks.values() if rank is not None)
                or (ranks["c41"] == 1) != (ranks["rrf25_hold_head"] == 1)):
            raise ValueError(f"Changed fixed-candidate membership or protected official first rank at {q}")
        scaffold = label["generic_scaffold"]
        shared = bool(donor and scaffold and scaffold == labels[donor["id"]]["generic_scaffold"])
        row = dict(molecule_id=q, scaffold=scaffold or "acyclic:" + key,
                   np234_whuf_scaffold_disjoint=label["scaffold_disjoint"], scans=len(scans[q]),
                   donor=donor["id"] if donor else None, donor_max_gap_da=donor["max_gap_da"] if donor else None,
                   donor_same_scaffold=shared, split_a_train_heavy_present=truth[1] in train,
                   split_a_val_heavy_present=truth[1] in val, split_a_test_heavy_present=truth[1] in test, **ranks)
        if (row["c41"], row["scaffold"], row["np234_whuf_scaffold_disjoint"], row["scans"], row["donor"], shared) != CONTROL[q]:
            raise ValueError(f"The independently scored C41 rank or cohort lineage differs at {q}")
        rows.append(row)

    paired = [r for r in rows if r["donor"] is not None]
    distinct_pairs = [r for r in paired if not r["donor_same_scaffold"]]
    absent = [r for r in rows if not (r["split_a_train_heavy_present"] or r["split_a_val_heavy_present"])]
    groups = dict(all=rows, np234_whuf_scaffold_disjoint=[r for r in rows if r["np234_whuf_scaffold_disjoint"]],
                  paired=paired, paired_without_shared_scaffold=distinct_pairs,
                  paired_np234_whuf_disjoint_without_shared_scaffold=[r for r in distinct_pairs
                                                                     if r["np234_whuf_scaffold_disjoint"]],
                  fixed_candidate_truth_present=[r for r in rows if r["c41"]],
                  c41_top5_misses=[r for r in rows if not 0 < r["c41"] <= 5],
                  c41_top25_misses=[r for r in rows if not r["c41"]],
                  split_a_trainval_heavy_absent=absent,
                  split_a_trainval_heavy_absent_paired=[r for r in absent if r["donor"] is not None])
    summaries = {name: group_scores(group) for name, group in groups.items()}
    stock_score = summaries["all"]["metrics"]["c41"]
    if (not isclose(stock_score["mrr25"], 0.7615172706081796, abs_tol=1e-12, rel_tol=0.0)
            or (stock_score["cutoffs"][1]["count"], stock_score["cutoffs"][25]["count"]) != (85, 108)
            or len(paired) != PAIRED or len(groups["np234_whuf_scaffold_disjoint"]) != 115):
        raise ValueError("The independent C41 ranking or archived evaluation groups did not reproduce")

    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status="scored", cases=CASES, scans=SCANS, paired_wrong_cases=len(paired),
                  prediction_ref=prediction_ref, prediction_seal_sha256=prediction_pin,
                  predictions_sha256=seal["predictions_sha256"], inputs=seal["inputs"], query_sha256=QUERY,
                  c41_sha256=C41, c34_sha256=C34, labels_ref=label_ref, label_seal_sha256=label_pin,
                  labels_sha256=label_sha, c41_control_rows_sha256=CONTROL_PIN,
                  rows_sha256=digest(table), groups=summaries,
                  split_a_formula_table=dict(url=FORMULA_URL, sha256=FORMULA_PIN, bytes=FORMULA_BYTES, folds=FOLDS),
                  scope="Independent replay on the 25 frozen C41 candidates per E180121 query. The 115 disjoint "
                        "cases exclude common official identities and nonempty generic scaffolds with NP234 and WHUF. "
                        "The Split A group tests absence of heavy-element composition from head train and validation; "
                        "spectrum-backbone, chemical-structure pretraining, and competition-training scaffold exposure "
                        "are outside that audit.")
    emit(out / RESULT, result)
    print(json.dumps({"cases": CASES, "paired_wrong_cases": len(paired),
                      "metrics": summaries["all"]["metrics"]}), flush=True)


def build(out, prediction_ref, prediction_seal, formula_table=FORMULA_TABLE):
    if (prediction_ref != f"{OWNER}/{BLIND_SLUG}/1"
            or not re.fullmatch(r"[0-9a-f]{64}", prediction_seal or "")):
        raise ValueError("Pin the exact completed private UltraMS E180121 prediction /1 and its SHA-256 seal")
    sys.path[:0] = [str(FUSION), str(FORMULA)]
    import catalog_e180121_pubchem as prior
    import cr1_e180121 as cr1
    from real_trace_build import functions

    common = run_path(str(VIRTUAL / "build.py"))
    image = run_path(str(HERE.parent / "marlin/build.py"))["IMAGE"]
    formula_raw = formula_table.read_bytes()
    formula_source = functions(HERE / "mb110_head_exposure.py", ["heavy_composition", "split_compositions"])
    if len(formula_raw) != FORMULA_BYTES or sha256(formula_raw).hexdigest() != FORMULA_PIN:
        raise ValueError("The MSnLib Split A table differs from its pinned upstream release")
    labels = json.loads((REFERENCES / "075-e180121-catalog-pool-2026-11-28.json").read_bytes())
    if (labels["scorer_status"] != "COMPLETE" or labels["label_seal"]["status"] != "sealed"
            or labels["label_seal"]["query_sha256"] != prior.QUERY):
        raise ValueError("The independently scored E180121 label seal differs")
    label_ref = labels["scorer"]
    label_pin = labels["result"]["score_only_label_seal_sha256"]
    label_sha = labels["label_seal"]["label_sha256"]
    control, control_pin = stock_control()
    assets = json.loads((REFERENCES / "075-ultrams-mb110-open-transfer-2026-11-29.json").read_bytes())
    if (assets["asset_ref"] != f"{OWNER}/enveda-075-ultrams-open-assets/1"
            or assets["asset"]["status"] != "sealed" or not re.fullmatch(r"[0-9a-f]{64}", assets["asset_seal_sha256"])):
        raise ValueError("The independently verified UltraMS author assets differ")
    constants = {name: globals()[name] for name in ("PREDICTIONS", "SEAL", "RESULT", "ROWS", "ARMS", "PAIRS", "PAIRED",
                                                  "FORMULA_URL", "FORMULA_PIN", "FORMULA_BYTES", "FOLDS")}
    constants.update({name: getattr(prior, name) for name in ("BASE", "BLIND", "CASES", "ENERGY_COUNTS", "MANIFEST",
                                                            "QUERY", "SCANS", "ION", "C34", "C41", "BUDGET")})
    constants.update(MATCH_DA=cr1.MATCH_DA, CONTROL=control, CONTROL_PIN=control_pin,
                     ASSETS_REF=assets["asset_ref"], ASSETS_PIN=assets["asset_seal_sha256"])
    helpers = "\n\n".join(getsource(getattr(prior, name)) for name in (
        "checked", "digest", "emit", "hill", "mounted", "blind_query", "first_formula_slots"))
    metric = functions(FUSION / "npx_head_protection.py", ["summary"])
    payload = common["pack"]((VIRTUAL / "c39_request_cache.py").read_bytes())
    call = f"grade(out,{prediction_ref!r},{prediction_seal!r},{label_ref!r},{label_pin!r},{label_sha!r},"
    call += f"{b64encode(formula_raw).decode()!r})"
    launch = f'''with tempfile.TemporaryDirectory(prefix='ultrams-e180121-score-') as directory:
    blob,pin={payload!r}
    raw=zlib.decompress(b64decode(blob))
    if sha256(raw).hexdigest()!=pin: raise ValueError('Changed official metric helper')
    (Path(directory)/'c39_request_cache.py').write_bytes(raw)
    sys.path.insert(0,directory)
'''
    header = ("from base64 import b64decode\nfrom collections import Counter,defaultdict\n"
              "from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\n"
              "import csv,gzip,json,os,re,subprocess,sys,tempfile,zlib\nfrom pathlib import Path\n"
              "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
              "os.environ['OMP_NUM_THREADS']='2'\nos.environ['OPENBLAS_NUM_THREADS']='2'\n")
    runtime = "\n\n".join((header, common["METRIC_BOOTSTRAP"],
                           "\n".join(f"{name}={value!r}" for name, value in constants.items()), helpers,
                           formula_source, metric, *(getsource(fn) for fn in (cr1.read_scans, cr1.matching_donors,
                                                                             rank_orders, group_scores, grade)),
                           launch + indent(call, "    ") + "\n"))
    compile(runtime, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    mounts = [prediction_ref, prior.BLIND, prior.BASE, label_ref]
    meta = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, docker_image=image,
                competition_sources=[], dataset_sources=[common["WHEEL"] + "/1"], kernel_sources=mounts)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), mounts=mounts, artifacts=[RESULT, ROWS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prediction-ref", required=True)
    parser.add_argument("--prediction-seal", required=True)
    parser.add_argument("--formula-table", type=Path, default=FORMULA_TABLE)
    print(json.dumps(build(**vars(parser.parse_args()))))
