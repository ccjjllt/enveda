"""Package a blind, uncapped full C34 fingerprint run on resolved PubChem candidates."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import los_full_fingerprint_rerank as reference
from los_blind_formula_probe import heavy
from los_full_formula_resolution import DigestReader, HEADER, MAX_ROW_BYTES, OUTPUT, SEAL as STRICT_SEAL_FILE
from los_pubchem_direct_resolve import CORPUS_SHA, MAX_CID, SOURCE_ROWS
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-pubchem-e18057-allfp"
PREDICTIONS = "e18057_pubchem_allfp_predictions.json"
PREDICTION_SEAL = "e18057_pubchem_allfp_seal.json"
RESULT = "e18057_pubchem_allfp_result.json"
ROWS = "e18057_pubchem_allfp_rows.csv"
STRICT_SCOPE = (
    "All eligible literals from the sealed strict PubChem file. Keep the earliest CID for an identical SMILES "
    "literal and use the same 10,226 ordered C34 bits, signed float32 dot product, native 10 ppm view and "
    "official structure identity as the Morgan-to-full control. Score every routed literal; no coarse ranking "
    "or per-arm candidate cap. Pure PubChem gives the top 25 unique identities. The hybrid preserves the original "
    "top 20 and inserts up to five new identities. CID order is only a tie-break and source presence is binary."
)


def read_candidates(pins, proposals):
    from collections import Counter, defaultdict
    import gzip
    import io

    seal_path = mounted(pins["strict_ref"].split("/")[1], STRICT_SEAL_FILE)
    seal = checked(seal_path, pins["strict_seal"])
    formulas = {f for arms in proposals.values() for values in arms.values() for f in values}
    if (seal["status"] != "resolved" or seal["path"] != OUTPUT or not seal["output_complete"]
            or not seal["covers_entire_capture_shard"] or not seal["physical_capture_verified"]
            or seal["corpus_sha256"] != CORPUS_SHA or seal["official_rdkit"] != "2026.03.3"
            or seal["input"]["catalog"] != "PubChem Compound" or seal["input"]["source_id"] != "CID"
            or seal["input"]["proposal_seal_sha256"] != pins["proposal"]
            or seal["input"]["shard_index"] != 0 or seal["input"]["shard_count"] != 1
            or seal["input_interval"] != [0, seal["capture_rows"]]
            or seal["processed_rows"] != seal["capture_rows"]
            or not 0 < seal["output_rows"] <= min(seal["capture_rows"], SOURCE_ROWS)
            or any(set(arms) != set(ARMS) or any(len(values) != len(set(values)) for values in arms.values())
                   for arms in proposals.values())):
        raise ValueError("Require the same complete strict PubChem candidate file and blind formula union")

    path = seal_path.with_name(OUTPUT)
    if path.stat().st_size != seal["compressed_bytes"]:
        raise ValueError("Strict candidate gzip size differs from the seal")
    by_formula, by_literal, histogram = defaultdict(list), {}, Counter()
    last = 0
    with path.open("rb", buffering=0) as file:
        transport = DigestReader(file)
        with io.BufferedReader(transport, 1 << 20) as wire, gzip.GzipFile(fileobj=wire, mode="rb") as expanded:
            payload = DigestReader(expanded)
            with io.BufferedReader(payload, 1 << 20) as source:
                if source.readline(MAX_ROW_BYTES) != HEADER:
                    raise ValueError("Invalid strict candidate header")
                while line := source.readline(MAX_ROW_BYTES):
                    raw_cid, sep1, fields = line.partition(b"\t")
                    raw_formula, sep2, raw_literal = fields.removesuffix(b"\n").partition(b"\t")
                    if (not line.endswith(b"\n") or not sep1 or not sep2 or not raw_cid.isdigit()
                            or raw_cid.startswith(b"0") or len(raw_cid) > len(str(MAX_CID))
                            or not raw_formula or not raw_literal or b"\t" in raw_literal):
                        raise ValueError("Malformed strict PubChem CID record")
                    cid = int(raw_cid)
                    formula, literal = raw_formula.decode("ascii"), raw_literal.decode("ascii")
                    if not last < cid <= MAX_CID or formula not in formulas:
                        raise ValueError("Out-of-order CID or formula outside the original proposal union")
                    last = cid
                    histogram[formula] += 1
                    previous = by_literal.setdefault(literal, (formula, cid))
                    if previous[0] != formula:
                        raise ValueError("The same strict literal was assigned two different neutral formulas")
                    if previous[1] == cid:
                        by_formula[formula].append((cid, literal))
    if (sum(histogram.values()) != seal["output_rows"]
            or histogram != {f: n for f, n in seal["resolved_formula_matches"].items() if n}
            or transport.size != seal["compressed_bytes"]
            or transport.digest.hexdigest() != seal["sha256"]
            or payload.digest.hexdigest() != seal["raw_tsv_sha256"]):
        raise ValueError("Strict candidate row counts or file hashes differ from the seal")
    return seal, by_formula, by_literal


def predict(out, pins):
    from collections import defaultdict
    import math
    from time import monotonic

    import numpy as np
    from rdkit import RDLogger, rdBase
    from official_identity import identity_function

    start = monotonic()
    RDLogger.DisableLog("rdApp.*")
    ids, logits, bits, masses, proposals, cache = frozen_inputs(pins)
    seal, candidates, literals = read_candidates(pins, proposals)
    stock, stock_pin = original_stock()
    if (set(stock) != set(ids) or logits.dtype != np.float32 or not np.isfinite(logits).all()
            or not np.issubdtype(bits.dtype, np.integer) or len(np.unique(bits)) != N_BITS):
        raise ValueError("Unbound candidate, fingerprint coordinate, or stock roster")
    chem_path, = (p for p in inputs.rglob("chem.py") if p.parent.name == "casmi"
                  and ASSETS.split("/")[1] in p.parts and "casmi26-v3-models" in p.parts)
    chem_pin = cache["source"]["runtime_source_sha256"]["chem.py"]
    if digest(chem_path) != chem_pin or rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("The original C34 chemistry source or official RDKit version changed")
    sys.path.insert(0, str(chem_path.parent.parent))
    from casmi import chem

    if bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS:
        raise ValueError("The original raw fingerprint does not contain all published coordinates")

    routes = defaultdict(list)
    for i, q in enumerate(ids):
        for formula in sorted({f for values in proposals[q].values() for f in values}):
            routes[formula].append(i)
    scores = [defaultdict(list) for _ in ids]
    exact_masses = {}
    failed = dot_products = computed = 0
    feature_started = monotonic()
    for formula, rows in candidates.items():
        for cid, literal in rows:
            props = chem.mol_props(literal)
            if props is None or props[0] != formula or not math.isfinite(props[1]):
                raise ValueError("A strict literal no longer agrees with the original neutral chemistry")
            raw = chem.raw_fingerprint(literal)
            computed += 1
            if raw is None:
                failed += 1
                continue
            if raw.shape != (chem.FP_RAW_BITS,) or raw.dtype != np.uint8:
                raise ValueError("Unexpected original raw fingerprint layout")
            exact_masses[literal] = props[1]
            active = raw[bits].astype(np.float32)
            for i in routes[formula]:
                score = float(active @ logits[i])
                if not math.isfinite(score):
                    raise ValueError("Nonfinite full fingerprint dot product")
                scores[i][formula].append((score, cid, literal))
                dot_products += 1
            if computed % 50_000 == 0:
                print(json.dumps(dict(distinct_literals_processed=computed, dot_products=dot_products)), flush=True)

    feature_seconds = monotonic() - feature_started
    if computed != len(literals) or len(exact_masses) != computed - failed:
        raise ValueError("Incomplete full-source fingerprint coverage")
    identify = identity_function()
    rankings = {}
    for i, q in enumerate(ids):
        rankings[q] = {}
        for arm, formulas in proposals[q].items():
            raw = [row for f in formulas for row in scores[i].get(f, ())]
            views = {}
            for view in VIEWS:
                current = raw if view == "formula" else [row for row in raw if within_native(exact_masses[row[2]], masses[i])]
                ranked, audit = best_unique(current, identify)
                names = [row["smiles"] for row in ranked]
                views[view] = dict(full_top100=ranked, lots_top25=names[:STOCK_LIMIT],
                                   stock_head20_new5=conservative(stock[q], names, identify),
                                   scoreable=len(current), identity_audit=audit)
            rankings[q][arm] = views
    ranking_pin = emit(out / PREDICTIONS, rankings)
    result = dict(status="sealed", cases=CASES, inputs=pins, source_file_sha256=seal["sha256"],
                  source_raw_tsv_sha256=seal["raw_tsv_sha256"], source_rows=seal["output_rows"],
                  rankings_sha256=ranking_pin, stock_payload_sha256=stock_pin, cache_array_sha256=cache["logits_sha256"],
                  full_bits=N_BITS, original_chemistry_sha256=chem_pin, native_ppm=PPM, distinct_literals=computed,
                  unscoreable_distinct_literals=failed, query_literal_scores=dot_products,
                  feature_seconds=feature_seconds, total_seconds=monotonic() - start, policy=STRICT_SCOPE)
    emit(out / PREDICTION_SEAL, result)
    print(json.dumps({k: result[k] for k in ("status", "source_rows", "distinct_literals", "feature_seconds")}), flush=True)


def read_morgan_grade(pins, strict, rows):
    import csv

    margin_path = mounted(pins["baseline_grade_ref"].split("/")[1], BASELINE_GRADE_FILE)
    margin = checked(margin_path, pins["baseline_grade_seal"])
    upstream = margin["shortlist_input_scope"]
    csv_path = margin_path.with_name(BASELINE_GRADE_ROWS)
    if (margin["status"] != "scored" or margin["cases"] != CASES or margin["labels_sha256"] != pins["labels"]
            or margin["native_ppm"] != PPM or margin["proposal_seal_sha256"] != pins["proposal"]
            or upstream["candidate_ref"] != pins["strict_ref"] or upstream["candidate_sha256"] != strict["sha256"]
            or upstream["candidate_file"] != strict["path"] or upstream["cache"] != pins["cache"]
            or upstream["c34"] != pins["c34"] or digest(csv_path) != margin["rows_sha256"]):
        raise ValueError("The reference grade must use the same source, frozen C34 vectors and independent labels")
    with csv_path.open(newline="") as stream:
        reference_rows = list(csv.DictReader(stream))
    indexed = {row["molecule_id"]: row for row in reference_rows}
    if (len(reference_rows) != len(indexed) or {r["molecule_id"] for r in rows} != indexed.keys()
            or any(int(indexed[r["molecule_id"]]["stock_rank"]) != r["stock_rank"] for r in rows)):
        raise ValueError("Baseline and full-source grades use different queries or stock ranks")
    return indexed


def group_scores(rows, baseline):
    summary = dict(cases=len(rows), stock_top25_hits=sum(r["stock_rank"] > 0 for r in rows),
                   stock_mrr25=sum(1 / r["stock_rank"] for r in rows if r["stock_rank"]) / len(rows), arms={})
    for arm in ARMS:
        views = {}
        for view in VIEWS:
            metrics = paired_scores(rows, arm, view)
            metrics["strict_candidate_present_cases"] = metrics.pop("coarse_hits")
            if baseline is not None:
                paired = {}
                for method in ("lots_top25", "stock_head20_new5"):
                    control = [dict(row, stock_rank=int(baseline[row["molecule_id"]][f"{arm}__{view}__{method}_rank"]))
                               for row in rows]
                    paired[method] = paired_scores(control, arm, view)[method]
                metrics["paired_vs_morgan_to_full"] = paired
            views[view] = metrics
        summary["arms"][arm] = dict(formula_hits=sum(r["formula_ranks"][arm] > 0 for r in rows), views=views)
    return summary


def grade(out, pins):
    import csv
    from functools import lru_cache
    import math

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
    from official_identity import identity_function

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Unexpected competition metric version")
    prediction_path = mounted(pins["predict_ref"].split("/")[1], PREDICTION_SEAL)
    frozen = checked(prediction_path, pins["predict_seal"])
    predictions = checked(prediction_path.with_name(PREDICTIONS), frozen["rankings_sha256"])
    ids, _, _, masses, proposals, cache = frozen_inputs(pins)
    strict, candidates, literals = read_candidates(pins, proposals)
    stock, stock_pin = original_stock()
    grade_only = {"predict_ref", "predict_seal", "label_ref", "labels", "baseline_grade_ref", "baseline_grade_seal"}
    if (frozen["status"] != "sealed" or frozen["inputs"] != {k: v for k, v in pins.items() if k not in grade_only}
            or frozen["cases"] != CASES or frozen["native_ppm"] != PPM or frozen["full_bits"] != N_BITS
            or frozen["cache_array_sha256"] != cache["logits_sha256"] or frozen["stock_payload_sha256"] != stock_pin
            or frozen["source_file_sha256"] != strict["sha256"] or frozen["source_raw_tsv_sha256"] != strict["raw_tsv_sha256"]
            or frozen["source_rows"] != strict["output_rows"] or frozen["distinct_literals"] != len(literals)
            or set(ids) != predictions.keys() or set(ids) != stock.keys()):
        raise ValueError("The blind output does not bind the complete candidate scope and exact cohort")

    label_path = mounted(pins["label_ref"].split("/")[1], "labels.parquet")
    if digest(label_path) != pins["labels"]:
        raise ValueError("Independent labels changed")
    labels = pq.read_table(label_path, columns=["molecule_id", "truth_smiles", "truth_key", "heavy", "generic_murcko"]).to_pylist()
    if (len(labels) != CASES or len({row["generic_murcko"] for row in labels}) != CASES
            or {r["molecule_id"] for r in labels} != set(ids)):
        raise ValueError("The independent label and scaffold roster changed")

    identify = identity_function()
    targets = dict(zip(ids, masses, strict=True))

    @lru_cache(maxsize=100_000)
    def exact_mass(literal):
        return CalcExactMolWt(Chem.MolFromSmiles(literal))

    rows = []
    for label in sorted(labels, key=lambda r: r["molecule_id"]):
        q = label["molecule_id"]
        expected = (label["truth_key"], tuple(tuple(pair) for pair in json.loads(label["heavy"])))
        if identify(label["truth_smiles"]) != expected:
            raise ValueError("Stored truth does not bind the official structure identity")
        truth_formula = CalcMolFormula(Chem.MolFromSmiles(label["truth_smiles"]))
        route_formulas = {f for formulas in proposals[q].values() for f in formulas}
        presence = {}
        for formula in route_formulas:
            if heavy(formula) == heavy(truth_formula):
                matches = [literal for _, literal in candidates.get(formula, ()) if identify(literal) == expected]
                presence[formula] = (bool(matches), any(within_native(exact_mass(literal), targets[q]) for literal in matches))
        row = dict(molecule_id=q, stock_rank=first_rank(stock[q], expected, identify), formula_ranks={}, ranks={})
        for arm in ARMS:
            formulas = proposals[q][arm]
            row["formula_ranks"][arm] = formulas.index(truth_formula) + 1 if truth_formula in formulas else 0
            row["ranks"][arm] = {}
            for view_i, view in enumerate(VIEWS):
                ranking = predictions[q][arm][view]
                records = ranking["full_top100"]
                names = [item["smiles"] for item in records]
                keys = {identify(literal) for literal in names}
                hybrid = ranking["stock_head20_new5"]
                order = [(-item["full_score"], item["source_ordinal"], item["smiles"]) for item in records]
                for item in records:
                    literal = item["smiles"]
                    f, cid = literals.get(literal, (None, None))
                    if (f not in formulas or cid != item["source_ordinal"] or not math.isfinite(item["full_score"])
                            or view == "native_10ppm" and not within_native(exact_mass(literal), targets[q])):
                        raise ValueError("A ranked literal falls outside its exact source, proposal or native window")
                if (len(names) > FULL_LIMIT or None in keys or len(keys) != len(names) or order != sorted(order)
                        or ranking["lots_top25"] != names[:STOCK_LIMIT] or hybrid != conservative(stock[q], names, identify)):
                    raise ValueError("The full ordering, identity deduplication or stock protection changed")
                rank100 = first_rank(names, expected, identify)
                present = any(presence.get(f, (False, False))[view_i] for f in formulas)
                if rank100 and not present:
                    raise ValueError("A full fingerprint hit does not exist in its validated source arm")
                # paired_scores expects this key. It is exported only as strict_candidate_present, never as a rank.
                row["ranks"][arm][view] = dict(coarse_rank=int(present), full_top100_rank=rank100,
                                             lots_top25_rank=rank100 if rank100 <= STOCK_LIMIT else 0,
                                             stock_head20_new5_rank=first_rank(hybrid, expected, identify))
        rows.append(row)
    if sum(r["stock_rank"] > 0 for r in rows) != 1:
        raise ValueError("The independent grade must reproduce the one-hit original stock control")

    baseline = read_morgan_grade(pins, strict, rows) if "baseline_grade_ref" in pins else None
    groups = dict(all=rows, stock_misses=[r for r in rows if not r["stock_rank"]])
    summary = {name: group_scores(items, baseline) for name, items in groups.items()}
    csv_path = out / ROWS
    flat = [dict(molecule_id=row["molecule_id"], stock_rank=row["stock_rank"],
                 **{arm + "_formula_rank": row["formula_ranks"][arm] for arm in ARMS},
                 **{f"{arm}__{view}__{'strict_candidate_present' if metric == 'coarse_rank' else metric}": val
                    for arm, views in row["ranks"].items() for view, metrics in views.items() for metric, val in metrics.items()})
            for row in rows]
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    report = dict(status="scored", cases=CASES, inputs=pins, source_file_sha256=strict["sha256"],
                  source_rows=strict["output_rows"], labels_sha256=pins["labels"], rows_sha256=digest(csv_path),
                  groups=summary, policy=STRICT_SCOPE)
    emit(out / RESULT, report)
    print(json.dumps({k: report[k] for k in ("status", "cases", "rows_sha256")}), flush=True)


def build(stage, out, strict_ref, strict_seal, predict_ref=None, predict_seal=None,
          baseline_grade_ref=None, baseline_grade_seal=None):
    owner = reference.OWNER

    def exact_ref(ref, pin, slug):
        return (re.fullmatch(rf"{owner}/{slug}/[1-9][0-9]*", ref or "")
                and re.fullmatch(r"[0-9a-f]{64}", pin or ""))

    if not exact_ref(strict_ref, strict_seal, r"enveda-075-pubchem-e18057-(?:direct|offline)-resolve"):
        raise ValueError("Require the exact resolved PubChem kernel version and seal digest")
    refs = HERE.parents[2] / "data/references"
    proposal, cache, stock = [json.loads((refs / f"075-{name}-2026-11-28.json").read_bytes()) for name in (
        "e180-los-blind-formula-prefix", "e18057-c34-query-cache", "0511-e18057-confirmation")]
    if (proposal["proposal_status"] != "COMPLETE" or cache["status"] != "SEALED" or cache["cache_status"] != "COMPLETE"
            or stock["gpu"]["status"] != "COMPLETE" or stock["gpu"]["ref"] != reference.C34
            or stock["gpu"]["seal_sha256"] != reference.C34_SEAL or stock["blind_manifest_sha256"] != reference.QUERY_MANIFEST):
        raise ValueError("The frozen blind E18057 artifacts must be available before packaging")
    pins = dict(strict_ref=strict_ref, strict_seal=strict_seal, cache_ref=cache["cache"], cache=cache["seal_sha256"],
                proposal_ref=proposal["proposal"], proposal=proposal["proposal_seal_sha256"], c34=reference.C34_SEAL)
    mounts = [strict_ref, pins["cache_ref"], pins["proposal_ref"], reference.C34]
    methods = [DigestReader, reference.frozen_inputs, read_candidates, reference.original_stock,
               reference.within_native, reference.conservative]
    if stage == "grade":
        if not exact_ref(predict_ref, predict_seal, SLUG):
            raise ValueError("Grade requires the exact blind all-source prediction and seal")
        if any((baseline_grade_ref, baseline_grade_seal)):
            if not exact_ref(baseline_grade_ref, baseline_grade_seal, r"enveda-075-pubchem-e18057-full-fingerprint-score"):
                raise ValueError("Baseline reference and seal must be an exact paired Morgan-to-full grade")
            pins.update(baseline_grade_ref=baseline_grade_ref, baseline_grade_seal=baseline_grade_seal)
            mounts.append(baseline_grade_ref)
        pins.update(predict_ref=predict_ref, predict_seal=predict_seal, label_ref=stock["selection"], labels=stock["labels_sha256"])
        mounts.extend([predict_ref, stock["selection"]])
        methods.extend([heavy, reference.first_rank, reference.paired_scores, read_morgan_grade, group_scores, grade])
    elif stage == "predict":
        if any((predict_ref, predict_seal, baseline_grade_ref, baseline_grade_seal)):
            raise ValueError("No prediction-derived or label-bearing sources enter a blind package")
        methods.extend([reference.best_unique, predict])
    else:
        raise ValueError("Unknown package stage")

    stock_names = ("ASSETS", "C34", "C34_SEAL", "QUERY_MANIFEST", "QUERY_PIN", "ARRAY", "BIT_PIN", "N_BITS", "SEAL",
                   "E180_PINS", "PROPOSAL_FILE", "PROPOSAL_SEAL", "CASES", "ARMS", "VIEWS", "FULL_LIMIT",
                   "STOCK_LIMIT", "STOCK_HEAD", "PPM", "STOCK_FILE")
    constants = {key: getattr(reference, key) for key in stock_names}
    constants.update({key: globals()[key] for key in ("CORPUS_SHA", "MAX_CID", "SOURCE_ROWS", "HEADER", "MAX_ROW_BYTES",
                                                     "OUTPUT", "STRICT_SEAL_FILE", "PREDICTIONS", "PREDICTION_SEAL", "RESULT", "ROWS",
                                                     "STRICT_SCOPE")})
    constants.update(BASELINE_GRADE_FILE=reference.GRADE_FILE, BASELINE_GRADE_ROWS=reference.GRADE_ROWS)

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
        "with tempfile.TemporaryDirectory(prefix='pubchem-full-fingerprint-') as tmp:\n"
        f"    Path(tmp,'official_identity.py').write_text({identity!r})\n    sys.path.insert(0,tmp)\n    {stage}(out,{pins!r})\n",
    ))
    slug = SLUG + ("-score" if stage == "grade" else "")
    compile(code, slug, "exec")
    compile(identity, "official_identity.py", "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(code)
    meta = dict(id=f"{owner}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                kernel_sources=mounts, competition_sources=[],
                dataset_sources=[common["WHEEL"]] if stage == "grade" else [reference.ASSETS, common["WHEEL"]])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), mounts=mounts,
                output=PREDICTION_SEAL if stage == "predict" else RESULT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--strict-ref", required=True)
    parser.add_argument("--strict-seal", required=True)
    parser.add_argument("--predict-ref")
    parser.add_argument("--predict-seal")
    parser.add_argument("--baseline-grade-ref")
    parser.add_argument("--baseline-grade-seal")
    print(json.dumps(build(**vars(parser.parse_args()))))
