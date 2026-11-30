"""Locate rank and candidate-set bottlenecks using completed prediction archives."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import CFG, functions

HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
BASELINE = "without_npx+expanded_consensus"
BRANCHES = ("main", "engine2", "raw_pc", "pc", "prefusion")


def run(tmp, cascade_slug, cascade_pin, trace_slug, trace_pin, label_pin):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from c39_request_cache import identity_function

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()

    @lru_cache(maxsize=30000)
    def formula(smiles):
        mol = Chem.MolFromSmiles(smiles)
        return CalcMolFormula(mol) if mol is not None else None

    def load(slug, seal_name, predictions_name, expected):
        path, = (p for p in Path("/kaggle/input").rglob(seal_name) if slug in p.parts)
        seal_data = path.read_bytes()
        if sha256(seal_data).hexdigest() != expected:
            raise ValueError("Sealed archive SHA differs")
        seal = json.loads(seal_data)
        body = (path.parent / predictions_name).read_bytes()
        if seal["status"] != "sealed" or sha256(body).hexdigest() != seal["prediction_sha256"]:
            raise ValueError("Frozen prediction bytes differ")
        return seal, json.loads(body)

    cascade, candidates = load(cascade_slug, "cascade_consensus_seal.json",
                               "cascade_consensus_predictions.json", cascade_pin)
    real, stages = load(trace_slug, "real_stage_seal.json", "real_stage_predictions.json", trace_pin)
    if cascade["parent_gpu_sha256"] != real["gpu_sha256"] or candidates.keys() != stages.keys():
        raise ValueError("Prediction archives refer to different parent runs")
    label_path = tmp / "labels.parquet"
    if sha256(label_path.read_bytes()).hexdigest() != label_pin:
        raise ValueError("Independent labels changed")
    labels = pq.read_table(label_path, columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    if len(labels) != cascade["queries"] or {r["molecule_id"] for r in labels} != candidates.keys():
        raise ValueError("Independent label roster differs")

    rows = []
    for label in labels:
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        truth_formula = formula(label["truth_smiles"])
        if truth is None or truth[0] != label["truth_key"] or truth_formula is None:
            raise ValueError("Invalid official identity or formula")

        def first(order):
            return next((i for i, s in enumerate(order, 1) if identify(s) == truth), 0)

        slate = candidates[mid][BASELINE]
        branch_lists = stages[mid]["slates"]
        if candidates[mid]["stock+original"] != branch_lists["stock"]:
            raise ValueError("Current and released stock differ")
        existing_ranks = {name: first(branch_lists.get(name, [])) for name in BRANCHES}
        archived = {name: first(values[:25]) for name, values in branch_lists.items()}
        best = min((r for r in archived.values() if r), default=0)
        rank = first(slate)
        known_formula_slate = [s for s in slate if formula(s) == truth_formula]
        formula_rank = first(known_formula_slate)
        if rank and not formula_rank:
            # The contest can equate normalized structures whose source literals have a different formula.
            formula_rank = rank
        if rank == 1:
            group = "correct_first"
        elif rank:
            group = "incorrect_first_same_formula" if formula(slate[0]) == truth_formula else "incorrect_first_different_formula"
        elif best:
            group = "true_structure_only_in_archived_source"
        else:
            group = "no_true_structure_in_archived_sources"
        row = dict(molecule_id=mid, scaffold=label["scaffold"], stock=archived["stock"], current=rank,
                   group=group, gold_formula_mates=len(known_formula_slate),
                   gold_formula_rank=formula_rank, best_archived_rank=best,
                   branches_with_truth=sum(r > 0 for r in existing_ranks.values()))
        row.update(existing_ranks)
        rows.append(row)

    def stats(ranks):
        return dict(MRR25=sum(1 / r for r in ranks if r) / len(ranks),
                    top1=sum(r == 1 for r in ranks), top5=sum(0 < r <= 5 for r in ranks),
                    top25=sum(r > 0 for r in ranks))

    scenarios = {}
    for n in (2, 5, 25):
        scenarios[f"promote_truth_within_{n}"] = stats([1 if 0 < r["current"] <= n else r["current"] for r in rows])
    for n in (25, 5, 1):
        scenarios[f"rescue_archived_at_{n}"] = stats([r["current"] or (n if r["best_archived_rank"] else 0) for r in rows])
    scope = "Label-aware ceilings on the fixed historical cohort. Archives include published stages and frozen allocation variants; a miss here does not establish that a deeper database window lacks the structure."
    report = dict(status="scored", cohort=cascade["cohort"], cases=len(rows), baseline=BASELINE,
                  current=stats([r["current"] for r in rows]), stock=stats([r["stock"] for r in rows]),
                  opportunity_groups=dict(Counter(r["group"] for r in rows)),
                  miss_has_gold_formula=sum(not r["current"] and r["gold_formula_mates"] > 0 for r in rows),
                  new_recall_by_archived_branch={arm: stats([r["current"] or (25 if r[arm] else 0) for r in rows])
                                                for arm in BRANCHES},
                  formula_oracle=stats([r["gold_formula_rank"] for r in rows]), scenarios=scenarios,
                  scope=scope, source=dict(cascade=cascade_pin, trace=trace_pin, labels=label_pin))
    files = Path("/kaggle/working")
    ledger = files / "candidate_opportunity_rows.csv"
    with ledger.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report["rows_sha256"] = sha256(ledger.read_bytes()).hexdigest()
    (files / "candidate_opportunity_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["current"], report["opportunity_groups"], report["scenarios"], flush=True)


def build(args):
    owner, label_pin, labels, _ = CFG[args.cohort]
    stem = f"enveda-075-{args.cohort}"
    slug = stem + "-candidate-opportunity"
    cascade, trace = stem + "-cascade-consensus", stem + "-real-stage-replay"
    common = run_path(str(FRONTIER / "virtual_np/build.py"))
    truth = labels.read_bytes()
    if sha256(truth).hexdigest() != label_pin:
        raise ValueError("Wrong archived label set")
    local = {
        "labels.parquet": truth,
        "c39_request_cache.py": (FRONTIER / "virtual_np/c39_request_cache.py").read_bytes(),
        "analysis.py": ("import csv, json\nfrom collections import Counter\nfrom hashlib import sha256\n"
                        "from functools import lru_cache\nfrom pathlib import Path\n"
                        f"BASELINE={BASELINE!r}\nBRANCHES={BRANCHES!r}\n"
                        + functions(Path(__file__), ["run"])).encode(),
    }
    archives = {name: common["pack"](content) for name, content in local.items()}
    program = f"""import base64,hashlib,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
{common['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='opportunity-') as p:
    tmp=Path(p)
    for filename,(encoded,digest) in {archives!r}.items():
        data=zlib.decompress(base64.b64decode(encoded))
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError(filename)
        (tmp/filename).write_bytes(data)
    sys.path.insert(0,p)
    from analysis import run
    run(tmp,{cascade!r},{args.cascade_seal!r},{trace!r},{args.trace_seal!r},{label_pin!r})
"""
    compile(local["analysis.py"], slug, "exec")
    compile(program, slug, "exec")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.py").write_text(program)
    sources = [f"{owner}/{cascade}/{args.cascade_version}", f"{owner}/{trace}/{args.trace_version}"]
    meta = dict(id=f"{owner}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common["WHEEL"]],
                kernel_sources=sources, competition_sources=[], docker_image=common["IMAGE"])
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("mb110", "np60", "class1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cascade-seal", required=True)
    parser.add_argument("--trace-seal", required=True)
    parser.add_argument("--cascade-version", default=1, type=int)
    parser.add_argument("--trace-version", default=1, type=int)
    build(parser.parse_args())
