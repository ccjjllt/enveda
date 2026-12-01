"""Measure how much of the frozen MassBank plan can affect the competition metric."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import mb110_maxsim_deep_grade as known
import mb110_maxsim_deep_recall as pool
import mb110_mist_aug_preflight as plan
import mb110_mist_deep_reservoir as previous
import mb110_v80_deep_c34_score as stock
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
SLUG = "enveda-075-mb110-mist-aug-headroom"
OUTPUT = "mb110_mist_aug_headroom.json"


def evaluate():
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    def formula(literal):
        mol = Chem.MolFromSmiles(literal)
        if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
            return None
        return CalcMolFormula(mol)

    path = file_for(inputs, PLAN_REF, PLAN_SEAL)
    report = json.loads(checked(path, PLAN_PIN))
    if (report["status"] != "sealed" or not report["no_labels"] or not report["no_model_requests"]
            or report["competition_submission"] or report["counts"]["cases"] != 53):
        raise ValueError("Expected the exact registered blind experiment")
    rules = json.loads(checked(path.with_name(PLAN), report["plan_sha256"]))
    labels, original = grade_truths(inputs)
    base = file_for(inputs, BASE_REF, "final_top5_c41_provenance.json")
    library = json.loads(checked(base, PINS["provenance_sha256"]))["library"]
    manifest, table = read_reservoir(inputs, PINS["pool_ref"], PINS["pool_sha256"])
    if (len(rules) != 53 or not set(rules) <= original.keys() or library.keys() != original.keys()
            or manifest["output"]["sha256"] != PINS["pool_rows_sha256"]):
        raise ValueError("Original stock or pool not aligned with the sealed plan")
    orders = {mid: (CONTROL[mid][0], CONTROL[mid][0]) for mid in rules}
    counts = Counter(cases=len(rules), misses=sum(not rank for rank, _ in orders.values()))
    for mid, rule in rules.items():
        rank = CONTROL[mid][0]
        if 1 < rank <= 5:
            candidates = [formula(smi) for smi in original[mid][:5]]
            truth_formula = candidates[rank - 1]
            score = library[mid]
            if truth_formula in rule["formulas"] and isinstance(score, (float, int)) and score < .825:
                best = candidates.index(truth_formula) + 1
                orders[mid] = (rank, best)
                counts["correct_front_2_to_5_can_improve"] += best < rank
                counts["new_first_if_oracle"] += best == 1
    expected = {mid: detail["normalized"] for mid, detail in manifest["counts"].items()}
    for mid, data in cases_from_row_groups(table, expected, ("molecule_id", "rank", "identity", "smiles")):
        if mid not in rules or CONTROL[mid][0]:
            continue
        truth = labels[mid][0]
        hit = next(((rank, literal) for rank, key, literal in zip(data["rank"], data["identity"], data["smiles"], strict=True)
                    if key == truth), None)
        if hit is None:
            continue
        rank, literal = hit
        counts["miss_truth_present_any_formula"] += 1
        feasible = rules[mid]["formulas"]
        f = formula(literal)
        if f not in feasible:
            continue
        counts["miss_truth_in_registered_formulas"] += 1
        counts["miss_truth_in_first_formula"] += f == feasible[0]
        if rank > 100:
            counts["miss_truth_beyond_c34_100_with_registered_formula"] += 1
            counts["miss_truth_beyond_c34_100_first_formula"] += f == feasible[0]
    n = len(orders)
    original_mrr = sum(1. / a for a, _ in orders.values() if a) / n
    best_mrr = sum(1. / b for _, b in orders.values() if b) / n
    result = dict(status="scored", scope="Experimental training isolated; synthetic exposure may exist",
                  no_individual_rows=True, competition_submission=False, no_model_requests=True,
                  protocol_sha256=PLAN_PIN, counts=dict(counts), stock_mrr25=original_mrr,
                  guarded_perfect_head_mrr25=best_mrr,
                  guarded_perfect_head_delta_mrr25=best_mrr - original_mrr,
                  runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (out / OUTPUT).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


def build(out):
    source = json.loads((REFS / "075-mb110-mist-aug-preflight-2026-12-01.json").read_bytes())
    if (source["status"] != "VERIFIED_PREFLIGHT" or source["kaggle_status"] != "COMPLETE"
            or not source["readback_source_matches"]):
        raise ValueError("A verified independent blind plan is required")
    pins = previous.verified_pins()
    constants = dict(PLAN_REF=source["ref"], PLAN_PIN=source["result_sha256"], PLAN_SEAL=plan.SEAL, PLAN=plan.PLAN,
                     PINS=pins, CONTROL=stock.frozen_control(), OUTPUT=OUTPUT)
    constants.update({k: getattr(stock, k) for k in ("BASE_REF", "BASE_STOCK_PIN", "CASES", "LABEL_REF", "LABEL_PIN",
                                                   "QUERIES_PIN", "SOURCES")})
    constants.update({k: getattr(pool, k) for k in ("PREP_FILE", "PREP_SEAL", "LIMIT", "SCANS")})
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    code = "\n\n".join((
        "import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n"
        "from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n"
        "from pathlib import Path\nimport pyarrow.parquet as pq\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{k}={v!r}" for k, v in constants.items()),
        functions(HERE / "sim_pair_real_blind.py", ("file_for", "checked", "original_slates")),
        functions(HERE.parent / "virtual_np/c39_request_cache.py", ("identity_function",)),
        *map(getsource, (pool.checked_parquet, pool.identity_key, pool.cases_from_row_groups, pool.read_reservoir,
                         stock.label_data, known.grade_truths, evaluate)), "evaluate()\n",
    ))
    compile(code, SLUG, "exec")
    meta = dict(id=f"jiyujia/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[source["ref"], pins["pool_ref"], stock.BASE_REF, stock.LABEL_REF],
                dataset_sources=[common["WHEEL"] + "/1"], docker_image=common["IMAGE"])
    return write_package(out, meta, code.encode(), dict(stage="grade", device="CPU", output=OUTPUT,
                         plan_sha256=source["result_sha256"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
