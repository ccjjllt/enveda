"""Package independent scoring of the fixed-candidate UltraMS MassBank 110 replay."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_probe as probe
import mb110_v80_deep_c34_score as baseline


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-ultrams-mb110-score"
RESULT = "ultrams_mb110_score.json"
ROWS = "ultrams_mb110_rows.csv"
VIEWS = ("full", "pure", "hybrid")
PAIRS = (("ultrams", "c34"), ("rrf25", "c34"), ("ultrams", "wrong_spectrum"))


def stock_digest(order):
    return sha256(json.dumps(order, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def fixed_pool(row, mid):
    if len(row["pc"]) != 100 or not all(row["pc"]):
        raise ValueError(f"Changed C34 source width at {mid}")
    first = {}
    for literal in row["pc"]:
        key = identify(literal)
        if key is None:
            raise ValueError(f"Invalid C34 candidate identity at {mid}")
        first.setdefault(key, literal)
    return list(first.values())


def checked_orders(mid, record, source, donor):
    stock, orders = record["stock"], record["orders"]
    stock_keys = {identify(s) for s in stock}
    if (not isinstance(stock, list) or len(stock) != 25 or len(stock_keys) != 25 or None in stock_keys
            or stock_digest(stock) != STOCK_DIGESTS[mid] or record["donor"] != donor
            or set(orders) != set(METHODS) or orders["c34"]["full"] != source):
        raise ValueError(f"Changed authentic stock, C34 order, or matched donor at {mid}")
    source_set = set(source)
    for method in METHODS:
        order = orders[method]
        if method == "wrong_spectrum" and donor is None:
            if order is not None:
                raise ValueError(f"Unpaired query has a wrong-spectrum slate at {mid}")
            continue
        if not isinstance(order, dict) or set(order) != set(VIEWS):
            raise ValueError(f"Missing matched rank view at {mid}/{method}")
        full = order["full"]
        if (not isinstance(full, list) or len(full) != len(source) or set(full) != source_set
                or order != slates(stock, full)):
            raise ValueError(f"Candidate pool, rank budget, or protected original head differs at {mid}/{method}")
    ultra = {s: i for i, s in enumerate(orders["ultrams"]["full"])}
    _, rrf = controls([-ultra[s] for s in source], source)
    if orders["rrf25"]["full"] != rrf:
        raise ValueError(f"Sealed RRF is not the declared equal-rank combination at {mid}")
    return stock, orders


def truth_rank(order, truth):
    return next((i for i, literal in enumerate(order, 1) if identify(literal) == truth), 0)


def cutoff_rank(rank):
    return rank if 0 < rank <= 25 else 0


def metric(rows, field):
    ranks = [cutoff_rank(r[field]) for r in rows if r[field] is not None]
    return (dict(cases=len(ranks), mrr25=fsum(map(reciprocal, ranks))/len(ranks),
                 top1=ranks.count(1), top5=sum(0 < rank <= 5 for rank in ranks),
                 top25=sum(rank > 0 for rank in ranks)) if ranks else None)


def comparison(rows, left, right):
    pairs = [(row, cutoff_rank(row[left]), cutoff_rank(row[right]))
             for row in rows if row[left] is not None and row[right] is not None]
    if not pairs:
        return None
    paired = [dict(row, d_delta_rr=reciprocal(a) - reciprocal(b)) for row, a, b in pairs]
    cutoffs = {str(k): dict(
        gained=[row["molecule_id"] for row, a, b in pairs if 0 < a <= k and not 0 < b <= k],
        lost=[row["molecule_id"] for row, a, b in pairs if 0 < b <= k and not 0 < a <= k],
    ) for k in (1, 5, 25)}
    return dict(cases=len(paired), delta_mrr25=fsum(r["d_delta_rr"] for r in paired)/len(paired),
                paired_scaffold_ci95=paired_scaffold_interval(paired, "d"), cutoffs=cutoffs)


def summarize(rows):
    metrics = {view: {m: metric(rows, f"{m}_{view}") for m in METHODS} for view in ("pure", "hybrid")}
    metrics["stock"] = metric(rows, "stock_rank")
    comparisons = {
        view: {f"{a}_vs_{b}": comparison(rows, f"{a}_{view}", f"{b}_{view}") for a, b in PAIRS}
        for view in ("pure", "hybrid")
    }
    comparisons["hybrid"].update({f"{m}_vs_stock": comparison(rows, f"{m}_hybrid", "stock_rank") for m in METHODS})
    return dict(cases=len(rows), stock_misses=sum(r["stock_rank"] == 0 for r in rows),
                candidate_truth_present=sum(r["candidate_truth_present"] for r in rows),
                paired_wrong_cases=sum(r["donor"] is not None for r in rows), metrics=metrics,
                comparisons=comparisons)


def grade(inputs, out, prediction_ref, prediction_pin):
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    path = mounted(inputs, prediction_ref, SEAL)
    seal = json.loads(checked(path, prediction_pin))
    pins = seal["inputs"]
    expected_device = "cpu" if "-cpu/" in prediction_ref else "cuda"
    if (seal["status"] != "sealed" or seal["cases"] != CASES or seal["scans"] != SCAN_COUNT
            or seal["budget"] != 100 or seal["device"] != expected_device or seal["methods"] != list(METHODS)
            or pins["candidate"] != DEPTH_REF or pins["stock"] != BASE_REF
            or seal["candidate_sha256"] != DEPTH_SHA or seal["stock_sha256"] != BASE_STOCK_PIN
            or seal["spectra_sha256"] != SPECTRA_SHA or seal["policy"] != POLICY
            or not re.fullmatch(r"jiyujia/enveda-075-ultrams-open-assets/[1-9][0-9]*", pins["assets_ref"])
            or not re.fullmatch(r"[0-9a-f]{64}", pins["assets"])):
        raise ValueError("Blind predictions do not bind the fixed acquisition, C34 candidate pool, and stock")
    predictions = json.loads(checked(path.with_name(PREDICTIONS), seal["predictions_sha256"]))
    depth = json.loads(checked(mounted(inputs, DEPTH_REF, "pc_depth.json"), DEPTH_SHA))
    labels = label_data(mounted(inputs, LABEL_REF, "labels.parquet").parent)
    if not (predictions.keys() == depth.keys() == CONTROL.keys() == STOCK_DIGESTS.keys() == ACQUISITION.keys()
            == {label["molecule_id"] for label in labels}):
        raise ValueError("The independent C34, stock, acquisition, label and blind prediction rosters differ")
    donors = make_donors(ACQUISITION, {mid: record["target"] for mid, record in depth.items()})
    if seal["paired_wrong_cases"] != sum(donor is not None for donor in donors.values()):
        raise ValueError("The independently reconstructed matched wrong-spectrum count differs")

    rows = []
    for label in labels:
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        if truth is None or truth[0] != label["candidate_id"]:
            raise ValueError(f"Changed official truth identity at {mid}")
        pool = fixed_pool(depth[mid], mid)
        stock, orders = checked_orders(mid, predictions[mid], pool, donors[mid])
        stock_rank = truth_rank(stock, truth)
        if (stock_rank, label["source"], label["scaffold"]) != CONTROL[mid]:
            raise ValueError(f"The independently scored authentic stock or acquisition differs at {mid}")
        ranks = {f"{m}_{view}": truth_rank(slates[view], truth) if slates is not None else None
                 for m, slates in orders.items() for view in VIEWS}
        if any((ranks[f"{m}_full"] > 0) != (ranks["c34_full"] > 0) for m in METHODS
               if orders[m] is not None):
            raise ValueError(f"A method changed truth presence in the fixed C34 source at {mid}")
        rows.append(dict(molecule_id=mid, source=label["source"], scaffold=label["scaffold"], donor=donors[mid],
                         pool_size=len(pool), stock_rank=stock_rank,
                         candidate_truth_present=ranks["c34_full"] > 0, **ranks))

    groups = dict(all=rows, paired_wrong=[r for r in rows if r["donor"] is not None],
                  stock_misses=[r for r in rows if r["stock_rank"] == 0],
                  candidate_truth_present=[r for r in rows if r["candidate_truth_present"]])
    grouped = {name: summarize(group) for name, group in groups.items()}
    stock_summary = grouped["all"]["metrics"]["stock"]
    if (stock_summary["top25"] != 53 or abs(stock_summary["mrr25"] - 0.3063341204250295) > 1e-12):
        raise ValueError("The independent stock does not reproduce the official v80 archive score")
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status="scored", cases=CASES, prediction_ref=prediction_ref,
                  prediction_seal_sha256=prediction_pin, rows_sha256=sha256(table.read_bytes()).hexdigest(),
                  labels_ref=LABEL_REF, labels_sha256=LABEL_PIN, query_metadata_sha256=QUERIES_PIN,
                  paired_wrong_cases=grouped["paired_wrong"]["cases"], candidate_ref=DEPTH_REF,
                  candidate_sha256=DEPTH_SHA, stock_ref=BASE_REF, stock_sha256=BASE_STOCK_PIN,
                  groups=grouped, by_source={s: summarize([r for r in rows if r["source"] == s]) for s in SOURCES},
                  scope="Fixed MassBank 110 development-panel transfer with an authentic common candidate pool.",
                  training_exposure="Exact identity and spectrum exposure to the released author models remains unaudited.")
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(cases=CASES, paired_wrong_cases=result["paired_wrong_cases"],
                          metrics=grouped["all"]["metrics"])), flush=True)


def build(out, prediction_ref, prediction_seal, archive):
    if (not re.fullmatch(rf"{probe.OWNER}/{probe.SLUG}(?:-cpu)?/1", prediction_ref or "")
            or not re.fullmatch(r"[0-9a-f]{64}", prediction_seal or "")):
        raise ValueError("Pin the completed private UltraMS blind /1 and its exact SHA-256 seal")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    blind = probe.frozen_queries(archive)
    frozen = baseline.frozen_control()
    if frozen.keys() != blind["stock"].keys() or frozen.keys() != blind["queries"].keys():
        raise ValueError("Cannot independently bind the authentic stock and acquisition roster")
    constants = {name: getattr(probe, name) for name in
                 ("DEPTH_REF", "DEPTH_SHA", "SPECTRA_SHA", "PREDICTIONS", "SEAL", "METHODS", "SCAN_COUNT", "POLICY")}
    constants.update({name: getattr(baseline, name) for name in
                      ("LABEL_REF", "LABEL_PIN", "QUERIES_PIN", "BASE_REF", "BASE_STOCK_PIN", "CASES", "SOURCES")})
    constants.update(RESULT=RESULT, ROWS=ROWS, VIEWS=VIEWS, PAIRS=PAIRS, CONTROL=frozen,
                     STOCK_DIGESTS={mid: stock_digest(order) for mid, order in blind["stock"].items()},
                     ACQUISITION={mid: [{k: s[k] for k in ("adduct", "instrument")} for s in scans]
                                  for mid, scans in blind["queries"].items()})
    identity = probe.functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    statistics = probe.functions(HERE.parent / "four_arm/retrieval_pilot_score.py",
                                 ["reciprocal", "paired_scaffold_interval"])
    source = "\n\n".join((
        "import csv,json,random,re,subprocess,sys\nfrom collections import Counter,defaultdict\n"
        "from functools import lru_cache\nfrom hashlib import sha256\nfrom math import fsum\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{k}={v!r}" for k, v in constants.items()), identity,
        "identify=identity_function()", statistics,
        *(getsource(fn) for fn in (probe.mounted, probe.checked, probe.make_donors, probe.slates, probe.controls,
                                   baseline.label_data, stock_digest, fixed_pool, checked_orders, truth_rank,
                                   cutoff_rank, metric, comparison, summarize, grade)),
        f"grade(inputs,out,{prediction_ref!r},{prediction_seal!r})\n",
    ))
    compile(source, SLUG, "exec")
    out.mkdir(exist_ok=False, parents=True)
    (out / "run.py").write_text(source)
    mounts = [prediction_ref, probe.DEPTH_REF, baseline.LABEL_REF]
    metadata = dict(id=f"{probe.OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common["WHEEL"]], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(source.encode()).hexdigest(), mounts=mounts, artifacts=[RESULT, ROWS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prediction-ref", required=True)
    parser.add_argument("--prediction-seal", required=True)
    parser.add_argument("--archive", type=Path, default=Path("/private/tmp/enveda-075-koushik-fr-interfaces"))
    print(json.dumps(build(**vars(parser.parse_args()))))
