"""Package independent scoring of the ammonium residual over the full PubChem pool."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import sys

import los_pubchem_full_source_fingerprint as upstream
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-pubchem-e18057-nh4-full-score"
PREDICT_SLUG = "enveda-075-pubchem-e18057-nh4-full"
PREDICTION_SEAL = "e18057_pubchem_nh4_full_seal.json"
PREDICTIONS = "e18057_pubchem_nh4_full_predictions.json"
RESULT = "e18057_pubchem_nh4_full_result.json"
ROWS = "e18057_pubchem_nh4_full_rows.csv"
NH4_CASES = 15
PAIRED_CASES = 13
METHODS = ("c34", "adduct_prior", "spectral_residual", "wrong_spectrum_residual")
SLATES = ("lots_top25", "stock_head20_new5")
RANKS = ("full_top100", *SLATES)
COMMON_INPUTS = ("strict_ref", "strict_seal", "cache_ref", "cache", "proposal_ref", "proposal", "c34")
POLICY = (
    "Score the 15 frozen dominant-ammonium queries and the 13 with an eligible nearest different spectrum. "
    "Check each C34 truth rank against the independently graded full-source C34 replay. Pure PubChem uses the "
    "first 25 unique identities. The hybrid preserves the first 20 stock slots and uses up to five new identities."
)


def load_baseline(pins, strict, ids):
    import csv

    path = mounted(pins["baseline_grade_ref"].split("/")[1], BASELINE_RESULT)
    report = checked(path, pins["baseline_grade_seal"])
    rows_path = path.with_name(BASELINE_ROWS)
    if (report["status"] != "scored" or report["cases"] != CASES
            or report["labels_sha256"] != pins["labels"]
            or report["source_file_sha256"] != strict["sha256"] or report["source_rows"] != strict["output_rows"]
            or any(report["inputs"].get(key) != pins[key] for key in (*COMMON_INPUTS, "labels", "label_ref"))
            or digest(rows_path) != report["rows_sha256"]):
        raise ValueError("Require the independently scored full-source C34 baseline on the identical inputs")
    with rows_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row["molecule_id"]: row for row in rows}
    if len(rows) != CASES or len(indexed) != CASES or indexed.keys() != set(ids):
        raise ValueError("The full-source C34 baseline has a different query roster")
    return indexed


def slate_ranks(ranking, proposal, view, index, target, stock, identity, identify, exact_mass):
    import math

    records = ranking["full_top100"]
    names = [item["smiles"] for item in records]
    keys = {identify(literal) for literal in names}
    order = []
    for item in records:
        literal = item["smiles"]
        formula, cid = index.get(literal, (None, None))
        if (formula not in proposal or cid != item["source_ordinal"] or not math.isfinite(item["full_score"])
                or view == "native_10ppm" and not within_native(exact_mass(literal), target)):
            raise ValueError("A ranked candidate is outside the exact PubChem source, formula arm or mass window")
        order.append((-item["full_score"], cid, literal))
    if (len(names) > FULL_LIMIT or None in keys or len(keys) != len(names) or order != sorted(order)
            or ranking["lots_top25"] != names[:STOCK_LIMIT]
            or ranking["stock_head20_new5"] != conservative(stock, names, identify)):
        raise ValueError("The ranked list violates the official identity, tie order, budget or stock protection")
    return dict(full_top100=first_rank(names, identity, identify),
                **{slate: first_rank(ranking[slate], identity, identify) for slate in SLATES})


def summarize(rows, methods):
    report = dict(cases=len(rows), stock=statistics(rows, "stock_rank", "stock_rank"), arms={})
    for arm in ARMS:
        report["arms"][arm] = {}
        for view in VIEWS:
            prefix = f"{arm}__{view}__"
            method_scores = {}
            for method in methods:
                ranks = {}
                for slate in SLATES:
                    target = f"{prefix}{method}__{slate}_rank"
                    contrasts = {"stock": "stock_rank"}
                    if method != "c34":
                        contrasts["c34"] = f"{prefix}c34__{slate}_rank"
                    if method == "spectral_residual":
                        contrasts["adduct_prior"] = f"{prefix}adduct_prior__{slate}_rank"
                        if "wrong_spectrum_residual" in methods:
                            contrasts["wrong_spectrum_residual"] = f"{prefix}wrong_spectrum_residual__{slate}_rank"
                    ranks[slate] = {name: statistics(rows, target, base) for name, base in contrasts.items()}
                method_scores[method] = {
                    "full_top100_hits": sum(row[f"{prefix}{method}__full_top100_rank"] > 0 for row in rows),
                    **ranks,
                }
            report["arms"][arm][view] = dict(
                strict_candidate_present=sum(row[f"{prefix}strict_candidate_present"] for row in rows),
                methods=method_scores)
    return report


def grade(out, pins):
    import csv
    from functools import lru_cache

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    from official_identity import identity_function

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Unexpected competition metric version")
    path = mounted(pins["prediction_ref"].split("/")[1], PREDICTION_SEAL)
    seal = checked(path, pins["prediction_seal"])
    predictions = checked(path.with_name(PREDICTIONS), seal["predictions_sha256"])
    ids, _, _, masses, proposals, cache = frozen_inputs(pins)
    strict, candidates, literals = read_candidates(pins, proposals)
    del candidates
    stock, stock_pin = original_stock()
    if (seal["status"] != "sealed" or seal["cases"] != NH4_CASES or seal["paired_wrong_cases"] != PAIRED_CASES
            or seal["native_ppm"] != PPM or seal["full_bits"] != N_BITS or seal["source_rows"] != strict["output_rows"]
            or seal["source_file_sha256"] != strict["sha256"] or seal["source_raw_tsv_sha256"] != strict["raw_tsv_sha256"]
            or seal["cache_array_sha256"] != cache["logits_sha256"] or seal["stock_ref"] != C34
            or seal["stock_payload_sha256"] != stock_pin
            or any(seal["inputs"].get(key) != pins[key] for key in (*COMMON_INPUTS, "query_ref", "query", "fit_ref", "fit"))
            or stock.keys() != set(ids)):
        raise ValueError("The blind seal differs from the frozen full-source inputs")
    baseline = load_baseline(pins, strict, ids)
    group_arrays, primaries, _ = load_query_features(dict(pins, base_inputs=pins), cache, ids)
    ammonium = {q for q, ion in primaries.items() if ion == AMMONIUM}
    if len(ammonium) != NH4_CASES or predictions.keys() != ammonium:
        raise ValueError("The predicted ammonium roster differs from the independently replayed blind selection")

    label_path = mounted(pins["label_ref"].split("/")[1], "labels.parquet")
    if digest(label_path) != pins["labels"]:
        raise ValueError("The independent labels differ from the original full-source C34 grade")
    labels = pq.read_table(label_path, columns=["molecule_id", "truth_smiles", "truth_key", "heavy", "generic_murcko"]).to_pylist()
    gold = {r["molecule_id"]: r for r in labels}
    if len(labels) != CASES or gold.keys() != set(ids) or len({r["generic_murcko"] for r in labels}) != CASES:
        raise ValueError("Require all 57 independent queries and unique scaffold groups")
    identify = identity_function()
    targets = dict(zip(ids, masses, strict=True))
    donor_roster = {q for q, ion in group_arrays if ion == AMMONIUM}

    @lru_cache(maxsize=100_000)
    def exact_mass(literal):
        return CalcExactMolWt(Chem.MolFromSmiles(literal))

    rows = []
    for q, query in sorted(predictions.items()):
        label = gold[q]
        identity = (label["truth_key"], tuple(tuple(pair) for pair in json.loads(label["heavy"])))
        if identify(label["truth_smiles"]) != identity:
            raise ValueError("An independent label differs from the official structure identity")
        distance, donor = min(((abs(targets[q] - targets[other]), other) for other in donor_roster - {q}),
                              default=(float("inf"), None))
        if distance > WRONG_MAX_DA:
            distance, donor = None, None
        if ((query["donor"], query["donor_distance_da"]) != (donor, distance)
                or donor is not None and gold[donor]["generic_murcko"] == label["generic_murcko"]):
            raise ValueError("The wrong-spectrum comparator does not reproduce the nearest same-adduct donor")
        stock_rank = first_rank(stock[q], identity, identify)
        old = baseline[q]
        if int(old["stock_rank"]) != stock_rank or query["arms"].keys() != set(ARMS):
            raise ValueError("The stock truth rank or blind formula arms differ from the original grade")
        row = dict(molecule_id=q, donor=donor, donor_distance_da=distance, stock_rank=stock_rank)
        for arm in ARMS:
            views = query["arms"][arm]
            if views.keys() != set(VIEWS):
                raise ValueError("The blind grade needs both formula and native-mass views")
            for view in VIEWS:
                method_rankings = views[view]
                if (method_rankings.keys() != set(METHODS)
                        or (method_rankings["wrong_spectrum_residual"] is None) != (donor is None)):
                    raise ValueError("Unexpected comparator availability")
                prefix = f"{arm}__{view}__"
                presence = prefix + "strict_candidate_present"
                row[presence] = int(old[presence])
                for method, ranking in method_rankings.items():
                    if ranking is None:
                        if method != "wrong_spectrum_residual":
                            raise ValueError("A required prediction arm is missing")
                        ranks = dict.fromkeys(RANKS)
                    else:
                        ranks = slate_ranks(ranking, proposals[q][arm], view, literals, targets[q], stock[q],
                                            identity, identify, exact_mass)
                        if ranks["full_top100"] and not row[presence]:
                            raise ValueError("The independently verified formula arm lacks this ranked truth")
                    if method == "c34" and any(rank != int(old[f"{prefix}{key}_rank"]) for key, rank in ranks.items()):
                        raise ValueError("The experiment's C34 control differs from the scored full-source C34 baseline")
                    row.update({f"{prefix}{method}__{key}_rank": rank for key, rank in ranks.items()})
        rows.append(row)
    paired = [row for row in rows if row["donor"] is not None]
    if len(paired) != PAIRED_CASES:
        raise ValueError("The paired comparison must use the original 13-query donor roster")
    csv_path = out / ROWS
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = dict(status="scored", cases=len(rows), paired_wrong_cases=len(paired), inputs=pins,
                  prediction_seal_sha256=pins["prediction_seal"], baseline_grade_sha256=pins["baseline_grade_seal"],
                  full_source_c34_truth_ranks_identical=True, rows_sha256=digest(csv_path), policy=POLICY,
                  groups=dict(all=summarize(rows, METHODS[:-1]), paired_wrong=summarize(paired, METHODS)))
    emit(out / RESULT, report)
    print(json.dumps({key: report[key] for key in ("status", "cases", "paired_wrong_cases", "rows_sha256")}), flush=True)


def build(out, prediction_ref, prediction_seal, baseline_grade_ref, baseline_grade_seal):
    reference = upstream.reference
    owner = reference.OWNER
    for ref, pin, slug in ((prediction_ref, prediction_seal, PREDICT_SLUG),
                           (baseline_grade_ref, baseline_grade_seal, upstream.SLUG + "-score")):
        if not re.fullmatch(rf"{owner}/{slug}/[1-9][0-9]*", ref) or not re.fullmatch(r"[0-9a-f]{64}", pin):
            raise ValueError("Require the exact prediction and independently scored baseline versions and digests")
    refs = HERE.parents[2] / "data/references"
    direct, proposal, cache, stock, query, fit = [json.loads((refs / name).read_bytes()) for name in (
        "075-e18057-pubchem-direct-rank-2026-11-29.json", "075-e180-los-blind-formula-prefix-2026-11-28.json",
        "075-e18057-c34-query-cache-2026-11-28.json", "075-0511-e18057-confirmation-2026-11-28.json",
        "075-e18057-native-query-features-2026-11-28.json", "075-e180-native-adduct-ammonium-fit-2026-11-28.json")]
    if (direct["status"] != "SCORED" or direct["resolve"]["status"] != "resolved"
            or proposal["proposal_status"] != "COMPLETE" or cache["status"] != "SEALED" or cache["cache_status"] != "COMPLETE"
            or stock["gpu"]["status"] != "COMPLETE" or stock["gpu"]["ref"] != reference.C34
            or stock["gpu"]["seal_sha256"] != reference.C34_SEAL or stock["blind_manifest_sha256"] != reference.QUERY_MANIFEST
            or query["status"] != "SEALED" or query["feature_status"] != "COMPLETE"
            or fit["status"] != "SCORED" or fit["fit_status"] != "COMPLETE"):
        raise ValueError("The complete frozen E18057 input receipts must be available before packaging")
    pins = dict(strict_ref=direct["resolve_ref"], strict_seal=direct["resolve_pin"], cache_ref=cache["cache"],
                cache=cache["seal_sha256"], proposal_ref=proposal["proposal"], proposal=proposal["proposal_seal_sha256"],
                c34=reference.C34_SEAL, query_ref=query["feature"], query=query["result_sha256"],
                fit_ref=fit["fit"], fit=fit["result_sha256"], label_ref=stock["selection"], labels=stock["labels_sha256"],
                prediction_ref=prediction_ref, prediction_seal=prediction_seal,
                baseline_grade_ref=baseline_grade_ref, baseline_grade_seal=baseline_grade_seal)
    mounts = [pins["strict_ref"], pins["cache_ref"], pins["proposal_ref"], reference.C34,
              pins["query_ref"], pins["label_ref"], prediction_ref, baseline_grade_ref]

    sys.path.insert(0, str(HERE.parent / "e180_holdout"))
    import native_adduct_residual_transfer as native

    constant_names = ("ASSETS", "C34", "C34_SEAL", "QUERY_MANIFEST", "QUERY_PIN", "ARRAY", "BIT_PIN", "N_BITS", "SEAL",
                      "E180_PINS", "PROPOSAL_FILE", "PROPOSAL_SEAL", "CASES", "ARMS", "VIEWS", "FULL_LIMIT",
                      "STOCK_LIMIT", "STOCK_HEAD", "PPM", "STOCK_FILE")
    constants = {name: getattr(reference, name) for name in constant_names}
    constants.update({name: getattr(upstream, name) for name in (
        "CORPUS_SHA", "MAX_CID", "SOURCE_ROWS", "HEADER", "MAX_ROW_BYTES", "OUTPUT", "STRICT_SEAL_FILE")})
    constants.update({name: getattr(native, name) for name in (
        "AMMONIUM", "WRONG_MAX_DA", "QUERY_ARCHIVE_IONS", "QUERY_SEAL", "QUERY_FEATURES")})
    constants.update({name: globals()[name] for name in (
        "PREDICTION_SEAL", "PREDICTIONS", "RESULT", "ROWS", "NH4_CASES", "PAIRED_CASES", "METHODS",
        "SLATES", "RANKS", "COMMON_INPUTS", "POLICY")})
    constants.update(BASELINE_RESULT=upstream.RESULT, BASELINE_ROWS=upstream.ROWS)
    methods = [upstream.DigestReader, reference.frozen_inputs, upstream.read_candidates, reference.original_stock,
               reference.within_native, reference.conservative, reference.first_rank, native.load_query_features,
               native.statistics, load_baseline, slate_ranks, summarize, grade]
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    identity = ("from collections import Counter\nfrom functools import lru_cache\n"
                + functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"]))
    code = "\n\n".join((
        "import io,json,os,re,subprocess,sys,tempfile\nfrom hashlib import sha256\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{key}={value!r}" for key, value in constants.items()),
        helpers, *(getsource(method) for method in methods),
        "with tempfile.TemporaryDirectory(prefix='pubchem-ammonium-residual-grade-') as tmp:\n"
        f"    Path(tmp,'official_identity.py').write_text({identity!r})\n    sys.path.insert(0,tmp)\n    grade(out,{pins!r})\n",
    ))
    compile(code, SLUG, "exec")
    compile(identity, "official_identity.py", "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(code)
    metadata = dict(id=f"{owner}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                    kernel_sources=mounts, competition_sources=[], dataset_sources=[common["WHEEL"]])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), mounts=mounts, output=RESULT, rows=ROWS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prediction-ref", required=True)
    parser.add_argument("--prediction-seal", required=True)
    parser.add_argument("--baseline-grade-ref", required=True)
    parser.add_argument("--baseline-grade-seal", required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
