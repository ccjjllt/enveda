"""Package independent scoring of the fixed-budget MassBank 110 v80 C34 replay."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
SLUG = "enveda-075-mb110-v80-deep-c34-score"
PREDICTION_SLUG = "enveda-075-mb110-v80-deep-c34-transfer"
PREDICTIONS = "mb110_v80_deep_c34_predictions.json"
SEAL = "mb110_v80_deep_c34_seal.json"
RESULT = "mb110_v80_deep_c34_score.json"
ROWS = "mb110_v80_deep_c34_rows.csv"
LABEL_REF = "jiyujia/enveda-075b-external-massbank-202611/1"
LABEL_PIN = "47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419"
QUERIES_PIN = "74929665fcceed3eb50e38f1bba500f7d208e21f7874c397b94df9071b6e75d5"
BASE_REF = "ccjjllt/enveda-075-0511-mb110-native-top5/1"
BASE_STOCK_PIN = "e0734145d51ec69e012218bc4f10fa74e86c628aab8e01466b9d49925292a4c3"
BASE_RECEIPT = "075-0511-mb110-native-top5-2026-11-28.json"
CASES = 110
BUDGET = 25
SOURCES = {"BAFG": 2, "Eawag": 87, "MSSJ": 1, "MUI": 20}
ARMS = ("stock", "first_at6", "pareto_at6", "pareto_at25")
PRIMARY = "pareto_at6"
PAIRS = (("first_at6", "stock"), (PRIMARY, "stock"), ("pareto_at25", "stock"),
         (PRIMARY, "first_at6"), (PRIMARY, "pareto_at25"))


def frozen_control():
    path = ROOT / "data/references" / BASE_RECEIPT
    report = json.loads(path.read_bytes())
    result = report["result"]
    if (report["gpu_notebook"] != BASE_REF or report["cpu_status"] != "COMPLETE"
            or report["manifest"]["original_inputs"] != {
                "labels.parquet": LABEL_PIN, "pipeline_queries.parquet": QUERIES_PIN}
            or report["manifest"]["molecule_sources"] != SOURCES
            or result["sealed_gpu"]["hashes"]["koushik_stock.csv"] != BASE_STOCK_PIN):
        raise ValueError("The independently scored v80 stock archive differs from the pinned control")
    rows = {r["molecule_id"]: (r["stock"], r["source"], r["scaffold"]) for r in result["per_query"]}
    if len(rows) != len(result["per_query"]) or len(rows) != CASES:
        raise ValueError("The approved v80 stock control requires 110 unique queries")
    return rows


def label_data(directory, read_bytes=None):
    from io import BytesIO

    import pyarrow.parquet as pq
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    read_bytes = checked if read_bytes is None else read_bytes
    labels = pq.read_table(BytesIO(read_bytes(directory / "labels.parquet", LABEL_PIN)),
                           columns=["molecule_id", "candidate_id", "truth_smiles"]).to_pylist()
    queries = pq.read_table(BytesIO(read_bytes(directory / "pipeline_queries.parquet", QUERIES_PIN)),
                            columns=["molecule_id", "spectrum_id"]).to_pylist()
    sources = defaultdict(set)
    for scan in queries:
        record, provider, _ = scan["spectrum_id"].split("-", 2)
        if record != "MSBNK" or provider not in SOURCES:
            raise ValueError(f"Unexpected source for {scan['molecule_id']}")
        sources[scan["molecule_id"]].add(provider)
    if len(queries) != 170 or len({r["spectrum_id"] for r in queries}) != 170:
        raise ValueError("The independent MassBank 110 acquisition roster differs")
    labels = sorted(labels, key=lambda row: row["molecule_id"])
    if (len(labels) != CASES or len({r["molecule_id"] for r in labels}) != CASES
            or len({r["candidate_id"] for r in labels}) != CASES
            or {r["molecule_id"] for r in labels} != sources.keys()):
        raise ValueError("The independent identity and acquisition rosters differ")
    tautomer = rdMolStandardize.TautomerEnumerator()
    for label in labels:
        label["source"], = sources[label["molecule_id"]]
        mol = Chem.MolFromSmiles(label["truth_smiles"])
        Chem.RemoveStereochemistry(mol)
        scaffold = MurckoScaffold.GetScaffoldForMol(tautomer.Canonicalize(mol))
        label["scaffold"] = (Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold))
                             if scaffold.GetNumAtoms() else "")
    if Counter(r["source"] for r in labels) != SOURCES or len({r["scaffold"] for r in labels}) != 95:
        raise ValueError("The independent source or generic scaffold groups differ from the v80 control")
    return labels


def checked_orders(mid, orders, identify):
    if set(orders) != set(ARMS) or any(not isinstance(items, list) or len(items) != BUDGET
                                      or not all(isinstance(x, str) and x for x in items)
                                      for items in orders.values()):
        raise ValueError(f"Unexpected {BUDGET}-slot orders at {mid}")
    stock = orders["stock"]
    keys = {arm: [identify(literal) for literal in slate] for arm, slate in orders.items()}
    if any(None in order or len(set(order)) != BUDGET for order in keys.values()):
        raise ValueError(f"Invalid or duplicate official identity at {mid}")
    active = orders[PRIMARY] != stock
    if any((orders[arm] != stock) != active for arm in ARMS[1:]):
        raise ValueError(f"Unmatched replacement budget at {mid}")
    if active:
        for arm, slot in (("first_at6", 5), (PRIMARY, 5), ("pareto_at25", 24)):
            order = orders[arm]
            if (order != stock[:slot] + [order[slot]] + stock[slot:-1]
                    or keys[arm][slot] in keys["stock"]):
                raise ValueError(f"The protected order or added identity differs at {mid}/{arm}")
        if orders[PRIMARY][5] != orders["pareto_at25"][-1]:
            raise ValueError(f"Different candidate in the matched Pareto arms at {mid}")
    return keys, active


def summarize(rows):
    metrics = {}
    for arm in ARMS:
        ranks = [r[arm] for r in rows]
        metrics[arm] = dict(mrr25=fsum(map(reciprocal, ranks)) / len(rows), top1=ranks.count(1),
                            top5=sum(0 < k <= 5 for k in ranks), top25=sum(k > 0 for k in ranks))
    comparisons = {}
    for arm, control in PAIRS:
        paired = [dict(r, d_delta_rr=reciprocal(r[arm]) - reciprocal(r[control])) for r in rows]
        cutoffs = {str(k): dict(
            gained=[r["molecule_id"] for r in rows if 0 < r[arm] <= k and not 0 < r[control] <= k],
            lost=[r["molecule_id"] for r in rows if 0 < r[control] <= k and not 0 < r[arm] <= k],
        ) for k in (1, 5, BUDGET)}
        comparisons[f"{arm}_vs_{control}"] = dict(
            delta_mrr25=fsum(r["d_delta_rr"] for r in paired) / len(rows),
            paired_scaffold_ci95=paired_scaffold_interval(paired, "d"), cutoffs=cutoffs,
        )
    return dict(cases=len(rows), actions=sum(r["active"] for r in rows), metrics=metrics, comparisons=comparisons)


def grade(inputs, out, ref, pin):
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    path = mounted(inputs, ref, SEAL)
    seal = json.loads(checked(path, pin))
    if (seal["status"] != "sealed" or seal["cases"] != CASES or seal["stock_sha256"] != BASE_STOCK_PIN):
        raise ValueError("The blind predictions do not bind the pinned v80 stock control")
    predictions = json.loads(checked(path.with_name(PREDICTIONS), seal["predictions_sha256"]))
    labels = label_data(mounted(inputs, LABEL_REF, "labels.parquet").parent)
    if predictions.keys() != CONTROL.keys() or predictions.keys() != {r["molecule_id"] for r in labels}:
        raise ValueError("The three independent rosters differ")
    rows = []
    for label in labels:
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        if truth is None or truth[0] != label["candidate_id"]:
            raise ValueError(f"Changed official truth identity at {mid}")
        orders, active = checked_orders(mid, predictions[mid]["orders"], identify)
        ranks = {arm: next((i for i, k in enumerate(slate, 1) if k == truth), 0) for arm, slate in orders.items()}
        if (ranks["stock"], label["source"], label["scaffold"]) != CONTROL[mid]:
            raise ValueError(f"The stock truth rank, source, or scaffold differs at {mid}")
        rows.append(dict(molecule_id=mid, source=label["source"], scaffold=label["scaffold"], active=active, **ranks))

    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status="scored", cases=CASES, primary=PRIMARY, prediction_ref=ref, prediction_seal_sha256=pin,
                  rows_sha256=sha256(table.read_bytes()).hexdigest(), stock_ref=BASE_REF,
                  stock_csv_sha256=BASE_STOCK_PIN, label_ref=LABEL_REF, labels_sha256=LABEL_PIN,
                  query_metadata_sha256=QUERIES_PIN, overall=summarize(rows),
                  by_source={s: summarize([row for row in rows if row["source"] == s]) for s in SOURCES},
                  scope="Paired transfer on the previously used MassBank 110 development panel and the frozen v80 stock.")
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["overall"]), flush=True)


def build(out, prediction_ref, prediction_seal):
    if (not re.fullmatch(rf"{OWNER}/{PREDICTION_SLUG}/[1-9][0-9]*", prediction_ref or "")
            or not re.fullmatch(r"[0-9a-f]{64}", prediction_seal or "")):
        raise ValueError("Pin the completed MassBank 110 replay version and its SHA-256 seal")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    constants = {name: globals()[name] for name in (
        "PREDICTIONS", "SEAL", "RESULT", "ROWS", "LABEL_REF", "LABEL_PIN", "QUERIES_PIN", "BASE_REF",
        "BASE_STOCK_PIN", "CASES", "BUDGET", "SOURCES", "ARMS", "PRIMARY", "PAIRS",
    )}
    constants["CONTROL"] = frozen_control()
    identity = functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    metric = functions(HERE.parent / "four_arm/retrieval_pilot_score.py", ["reciprocal", "paired_scaffold_interval"])
    read_inputs = functions(HERE / "deep_c34_pareto.py", ["mounted", "checked"])
    source = "\n\n".join((
        "import csv,json,random,subprocess,sys\nfrom collections import Counter,defaultdict\n"
        "from functools import lru_cache\nfrom hashlib import sha256\nfrom math import fsum\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{k}={v!r}" for k, v in constants.items()),
        identity, metric, read_inputs, *(getsource(f) for f in (label_data, checked_orders, summarize, grade)),
        f"grade(inputs,out,{prediction_ref!r},{prediction_seal!r})\n",
    ))
    compile(source, SLUG, "exec")
    out.mkdir(exist_ok=False, parents=True)
    (out / "run.py").write_text(source)
    mounts = [prediction_ref, LABEL_REF]
    metadata = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common["WHEEL"]], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(source.encode()).hexdigest(), mounts=mounts, artifacts=[RESULT, ROWS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prediction-ref", required=True)
    parser.add_argument("--prediction-seal", required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
