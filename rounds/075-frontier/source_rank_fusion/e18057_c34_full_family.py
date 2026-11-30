"""Package a blind full-pool C34 scaffold diagnostic and its independent grade."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import los_pubchem_full_source_fingerprint as full
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-e18057-c34-full-family"
SEAL_FILE = "e18057_c34_full_family_seal.json"
RANKINGS = "e18057_c34_full_family_predictions.json"
POOL = "e18057_c34_full_family_pool.parquet"
RESULT = "e18057_c34_full_family_result.json"
ROWS = "e18057_c34_full_family_rows.csv"
SEEDS = tuple(range(8))
RANK_BAND = 64
MIN_ORACLE_DELTA = 0.01
MIN_FAMILY_RESCUES = 3
POLICY = (
    "Use the full strict PubChem source, the four unchanged blind formula routes and the original 10 ppm gate. "
    "Use the original FPNet dot product and CID tie order. After the exact mass gate, deduplicate official "
    "identities per formula and group generic Murcko scaffolds, using full generic connectivity for acyclic "
    "molecules. Rank families by log-mean-exp of native candidate scores with one within-formula standard "
    "deviation as the temperature. Within each family keep original order. In the candidate comparison "
    "take each family's first candidate, then second and so on, preserving the original sequence of "
    "formula slots. Eight fixed controls permute family assignments within each 64-row native rank band. "
    "Report family and individual ranks separately. A best-member oracle uses the true family rank in the "
    "first C34 formula, with the stock rank retained if already better. This oracle is label-side only."
)


def identity_text(value):
    return json.dumps(value, separators=(",", ":")) if value is not None else None


def candidate_order(candidate):
    return -candidate.score, candidate.cid, candidate.literal


def family_order(rows, query, formula, seed=None):
    from collections import defaultdict
    from math import exp, fsum, log, sqrt
    from random import Random

    if not rows:
        return [], []
    families = [row.family for row in rows]
    if seed is not None:
        digest = sha256(json.dumps([query, formula, seed]).encode()).digest()
        rng = Random(int.from_bytes(digest, "big"))
        for start in range(0, len(families), RANK_BAND):
            band = families[start:start + RANK_BAND]
            rng.shuffle(band)
            families[start:start + len(band)] = band
    members = defaultdict(list)
    for row, family in zip(rows, families, strict=True):
        members[family].append(row)
    mean = fsum(row.score for row in rows) / len(rows)
    temperature = sqrt(fsum((row.score - mean) ** 2 for row in rows) / len(rows)) or 1.0

    def family_key(item):
        family, candidates = item
        peak = candidates[0].score
        average = fsum(exp((row.score - peak) / temperature) for row in candidates) / len(candidates)
        return -(peak + temperature * log(average)), candidate_order(candidates[0]), family

    groups = sorted(members.items(), key=family_key)
    # Sorting the observed members avoids a dense scaffold by depth matrix.
    positions = [(depth, index, row) for index, (_, candidates) in enumerate(groups)
                 for depth, row in enumerate(candidates)]
    layered = [row for _, _, row in sorted(positions)]
    return layered, groups


def unique_route(sequence, limit):
    seen, chosen = set(), []
    for candidate in sequence:
        if candidate.key in seen:
            continue
        seen.add(candidate.key)
        chosen.append(candidate)
        if len(chosen) == limit:
            break
    return chosen


def protected_ids(stock, candidates):
    seen, winners = set(stock), []
    for row in candidates:
        if row.key not in seen:
            winners.append(row.key)
            seen.add(row.key)
            if len(winners) == STOCK_LIMIT - STOCK_HEAD:
                break
    return stock[:STOCK_HEAD] + winners + stock[STOCK_HEAD:STOCK_LIMIT-len(winners)]


def audit_case(query, source, proposals, stock):
    orders, pool_rows, ranks = {}, [], {}
    for formula, entries in source.items():
        ordinary = unique_route(sorted(entries, key=candidate_order), len(entries))
        layered, groups = family_order(ordinary, query, formula)
        orders[formula] = [ordinary, layered]
        orders[formula].extend(family_order(ordinary, query, formula, seed)[0] for seed in SEEDS)
        positions = {row.key: i for i, row in enumerate(ordinary, start=1)}
        for family_rank, (family, members) in enumerate(groups, start=1):
            for inside, row in enumerate(members, start=1):
                pool_rows.append((query, formula, row.key, family, row.cid, row.score,
                                  positions[row.key], family_rank, inside, len(members)))

    for arm, formulas in proposals.items():
        ordinary = [(row, formula) for formula in formulas if formula in orders for row in orders[formula][0]]
        ordinary.sort(key=lambda item: candidate_order(item[0]))
        control = unique_route((row for row, _ in ordinary), FULL_LIMIT)
        values = dict(formulas=formulas, raw_top100=[(r.literal, r.score, r.cid) for r in control],
                      raw=[row.key for row in control[:STOCK_LIMIT]], raw_protected=protected_ids(stock, control))
        for index, name in enumerate(("family", *(f"permuted_{seed}" for seed in SEEDS)), start=1):
            members = {formula: iter(orders[formula][index]) for formula in formulas if formula in orders}
            ordered = (next(members[formula]) for _, formula in ordinary)
            selected = unique_route(ordered, FULL_LIMIT)
            values[name] = [row.key for row in selected[:STOCK_LIMIT]]
            values[name + "_protected"] = protected_ids(stock, selected)
        ranks[arm] = values
    return pool_rows, ranks


def predict(out, pins):
    from collections import defaultdict
    import math
    from time import monotonic

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    start = monotonic()
    if any(inputs.rglob("labels.parquet")):
        raise ValueError("An independent label asset was mounted in the blind stage")
    RDLogger.DisableLog("rdApp.*")
    ids, logits, bits, masses, proposals, cache = frozen_inputs(pins)
    source, candidates, literals = read_candidates(pins, proposals)
    stock, stock_pin = original_stock()
    if (set(stock) != set(ids) or logits.dtype != np.float32 or not np.isfinite(logits).all()
            or bits.shape != (N_BITS,) or not np.issubdtype(bits.dtype, np.integer)
            or len(np.unique(bits)) != N_BITS):
        raise ValueError("Unbound original C34 query, formula or logit files")
    chem_path, = (p for p in inputs.rglob("chem.py") if p.parent.name == "casmi"
                  and ASSETS.split("/")[1] in p.parts and "casmi26-v3-models" in p.parts)
    if digest(chem_path) != cache["source"]["runtime_source_sha256"]["chem.py"] or rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Original chemistry or official RDKit changed")
    sys.path.insert(0, str(chem_path.parent.parent))
    from casmi import chem

    if bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS:
        raise ValueError("Original fingerprint layout changed")
    identify = identity_function()
    stock = {q: [identity_text(identify(literal)) for literal in values] for q, values in stock.items()}
    routes = defaultdict(list)
    for index, query in enumerate(ids):
        for formula in sorted({f for values in proposals[query].values() for f in values}):
            routes[formula].append(index)
    collected = [defaultdict(list) for _ in ids]
    counts = dict(source_literals=0, mass_gated_literals=0, invalid_identity=0, dot_products=0)
    for formula, rows in candidates.items():
        for cid, literal in rows:
            counts["source_literals"] += 1
            props = chem.mol_props(literal)
            if props is None or props[0] != formula or not math.isfinite(props[1]):
                raise ValueError("A strict source literal disagrees with the native chemistry")
            targets = [index for index in routes[formula] if within_native(props[1], masses[index])]
            if not targets:
                continue
            counts["mass_gated_literals"] += 1
            key = identity_text(identify(literal))
            if key is None:
                counts["invalid_identity"] += 1
                continue
            observed_formula, family = structural_key(literal)
            if observed_formula != formula:
                raise ValueError("Family and source formula differ")
            # Per-formula source rows already have unique literals. Reuse this vector across all routed queries.
            raw = chem.raw_fingerprint(literal)
            if raw is None or raw.shape != (chem.FP_RAW_BITS,) or raw.dtype != np.uint8:
                raise ValueError("Original scoring did not produce the expected fingerprint")
            active = raw[bits].astype(np.float32)
            for index in targets:
                score = float(active @ logits[index])
                if not math.isfinite(score):
                    raise ValueError("Nonfinite original C34 score")
                collected[index][formula].append(Candidate(score, cid, literal, key, repr(family)))
                counts["dot_products"] += 1
            if counts["mass_gated_literals"] % 50_000 == 0:
                print(json.dumps(counts), flush=True)
    if counts["source_literals"] != len(literals) or not counts["dot_products"]:
        raise ValueError("The complete source registry was not traversed")
    del candidates, literals

    columns = ("query", "formula", "identity", "scaffold", "cid", "score",
               "identity_rank", "family_rank", "member_rank", "family_size")
    types = (pa.string(),) * 4 + (pa.int64(), pa.float64()) + (pa.int32(),) * 4
    schema = pa.schema(list(zip(columns, types, strict=True)))
    rankings, records = {}, 0
    with pq.ParquetWriter(out / POOL, schema, compression="zstd") as writer:
        for query, source_rows in zip(ids, collected, strict=True):
            rows, ranked = audit_case(query, source_rows, proposals[query], stock[query])
            if rows:
                arrays = [pa.array(values, type=kind) for values, kind in zip(zip(*rows), types, strict=True)]
                writer.write_table(pa.Table.from_arrays(arrays, schema=schema), row_group_size=len(rows))
            rankings[query] = dict(stock=stock[query], arms=ranked)
            records += len(rows)
            source_rows.clear()
    prediction_pin = emit(out / RANKINGS, rankings)
    receipt = dict(status="sealed", cases=CASES, no_labels=True, competition_submission=False, inputs=pins,
                   policy=POLICY, source_sha256=source["sha256"], stock_sha256=stock_pin,
                   cache_array_sha256=cache["logits_sha256"], rankings_sha256=prediction_pin,
                   pool_sha256=digest(out / POOL), pool_rows=records, counts=counts, seconds=monotonic()-start)
    emit(out / SEAL_FILE, receipt)
    print(json.dumps(receipt), flush=True)


def rank(values, truth):
    return next((i for i, value in enumerate(values, start=1) if value == truth), 0)


def reciprocal(position):
    return 1 / position if 0 < position <= STOCK_LIMIT else 0.0


def grade(out, pins, blind_pins):
    from collections import defaultdict
    import csv
    from statistics import mean

    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    prediction = mounted(pins["prediction_ref"].split("/")[1], SEAL_FILE)
    seal = checked(prediction, pins["prediction_seal"])
    ranks = checked(prediction.with_name(RANKINGS), seal["rankings_sha256"])
    pool_path = prediction.with_name(POOL)
    baseline = mounted(pins["baseline_ref"].split("/")[1], BASELINE_SEAL_FILE)
    baseline_seal = checked(baseline, pins["baseline_seal"])
    baseline_ranks = checked(baseline.with_name(BASELINE_RANKINGS), baseline_seal["rankings_sha256"])
    label_path = mounted(pins["label_ref"].split("/")[1], "labels.parquet")
    if (seal["status"] != "sealed" or seal["inputs"] != blind_pins or seal["policy"] != POLICY
            or seal["cases"] != CASES or seal["no_labels"] is not True or seal["competition_submission"]
            or baseline_seal["inputs"] != blind_pins or baseline_seal["source_file_sha256"] != seal["source_sha256"]
            or baseline_seal["stock_payload_sha256"] != seal["stock_sha256"]
            or baseline_seal["cache_array_sha256"] != seal["cache_array_sha256"]
            or digest(pool_path) != seal["pool_sha256"] or digest(label_path) != pins["label_sha256"]):
        raise ValueError("Prediction, independent labels or original full-source C34 seal changed")
    labels = pq.read_table(label_path, columns=["molecule_id", "truth_smiles", "truth_key", "heavy",
                                                "generic_murcko"]).to_pylist()
    if (len(labels) != CASES or len({label["generic_murcko"] for label in labels}) != CASES
            or not {label["molecule_id"] for label in labels} == ranks.keys() == baseline_ranks.keys()):
        raise ValueError("Independent label or original candidate roster changed")

    identify = identity_function()
    target = {}
    for label in labels:
        query, literal = label["molecule_id"], label["truth_smiles"]
        identity = identity_text(identify(literal))
        if identity is None or json.loads(identity) != [label["truth_key"], json.loads(label["heavy"])]:
            raise ValueError("Stored structure and official identity disagree")
        formula, family = structural_key(literal)
        target[query] = (identity, formula, repr(family))
    witnesses = defaultdict(dict)
    scaffold_ranks = defaultdict(dict)
    pool = pq.ParquetFile(pool_path)
    if pool.metadata.num_rows != seal["pool_rows"]:
        raise ValueError("Blind full-pool row count changed")
    for batch in pool.iter_batches():
        for item in batch.to_pylist():
            query, formula = item["query"], item["formula"]
            identity, _, family = target[query]
            if item["identity"] == identity:
                if formula in witnesses[query]:
                    raise ValueError("The blind pool has duplicate formula/identity rows")
                witnesses[query][formula] = item
            if item["scaffold"] == family:
                pair = item["family_rank"], item["family_size"]
                if scaffold_ranks[query].setdefault(formula, pair) != pair:
                    raise ValueError("Members of one family have inconsistent ranks")

    rows, arm_metrics = [], {}
    variants = ("raw", "family", *(f"permuted_{seed}" for seed in SEEDS))
    for query in sorted(ranks):
        identity, truth_formula, _ = target[query]
        case = ranks[query]
        stock_position = rank(case["stock"], identity)
        for arm in ARMS:
            viewed = case["arms"][arm]
            original = baseline_ranks[query][arm]["native_10ppm"]
            original_order = [(item["smiles"], item["full_score"], item["source_ordinal"])
                              for item in original["full_top100"]]
            if [tuple(item) for item in viewed["raw_top100"]] != original_order:
                raise ValueError(f"Original C34 native top 100 differs on {query}, {arm}")
            if viewed["raw_protected"] != [identity_text(identify(item)) for item in original["stock_head20_new5"]]:
                raise ValueError(f"Original C34 protected 25 differs on {query}, {arm}")
            formula = truth_formula if truth_formula in viewed["formulas"] else ""
            witness = witnesses[query].get(formula)
            scaffold_position, family_size = scaffold_ranks[query].get(formula, (0, 0))
            oracle = scaffold_position if witness and scaffold_position and witness["scaffold"] == target[query][2] else 0
            formula_slot = rank(viewed["formulas"], formula)
            if arm != "c34_mass_top5" or formula_slot != 1:
                oracle = 0
            row = dict(query=query, arm=arm, stock_rank=stock_position, exact_formula_slot=formula_slot,
                       truth_formula_rank=witness["identity_rank"] if witness else 0,
                       witness_family_rank=witness["family_rank"] if witness else 0,
                       truth_scaffold_rank=scaffold_position, truth_scaffold_size=family_size,
                       truth_family_member_rank=witness["member_rank"] if witness else 0,
                       first_c34_family_oracle=oracle)
            row.update({name: rank(viewed[name], identity)
                        for variant in variants for name in (variant, variant + "_protected")})
            rows.append(row)
    for arm in ARMS:
        cases = [row for row in rows if row["arm"] == arm]
        metrics = {name: dict(mrr25=mean(reciprocal(row[name]) for row in cases),
                              top25=sum(0 < row[name] <= STOCK_LIMIT for row in cases))
                   for variant in variants for name in (variant, variant + "_protected")}
        metrics["real_family_minus_permuted_mrr25"] = {
            ending or "pure": metrics["family" + ending]["mrr25"] -
            mean(metrics[f"permuted_{seed}" + ending]["mrr25"] for seed in SEEDS)
            for ending in ("", "_protected")
        }
        arm_metrics[arm] = metrics
    first = [row for row in rows if row["arm"] == "c34_mass_top5"]
    if len(first) != CASES or sum(bool(row["stock_rank"]) for row in first) != 1:
        raise ValueError("Unexpected first C34 formula arm or original hit count")
    first_gain = mean(max(0.0, reciprocal(row["first_c34_family_oracle"]) - reciprocal(row["stock_rank"]))
                      for row in first)
    first_rescues = sum(not row["stock_rank"] and 0 < row["first_c34_family_oracle"] <= STOCK_LIMIT
                        for row in first)
    with (out / ROWS).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status="scored", cases=CASES, policy=POLICY, inputs=pins, blind_inputs=blind_pins,
                  competition_submission=False, blind_seal_sha256=pins["prediction_seal"],
                  exact_original_top100_parity=True, metrics=arm_metrics, result_rows_sha256=digest(out / ROWS),
                  first_c34=dict(stock_mrr25=mean(reciprocal(row["stock_rank"]) for row in first),
                                 family_oracle_delta_mrr25=first_gain, family_oracle_new_top25=first_rescues,
                                 minimum_delta=MIN_ORACLE_DELTA, minimum_new_top25=MIN_FAMILY_RESCUES,
                                 gate_met=first_gain >= MIN_ORACLE_DELTA and first_rescues >= MIN_FAMILY_RESCUES))
    emit(out / RESULT, result)
    print(json.dumps(result), flush=True)


def build(stage, out, predict_ref=None, predict_seal=None):
    reference = full.reference
    evidence = HERE.parents[2] / "data/references" / "075-e18057-pubchem-full-source-fingerprint-2026-11-29.json"
    receipt = json.loads(evidence.read_bytes())
    original = receipt["prediction"]
    blind_pins = original["inputs"]
    owner = reference.OWNER
    mounts = list(receipt["predict_mounts"])
    if mounts != [blind_pins[key] for key in ("strict_ref", "cache_ref", "proposal_ref")] + [reference.C34]:
        raise ValueError("The original same-owner references disagree")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    methods = [identity_text]
    datasets = [common["WHEEL"] + "/1"]
    args = f"out,{blind_pins!r}"
    if stage == "predict":
        if predict_ref or predict_seal:
            raise ValueError("A blind job cannot consume prediction or grading references")
        methods.extend((full.DigestReader, reference.frozen_inputs, full.read_candidates, reference.original_stock,
                        reference.within_native, candidate_order, family_order, unique_route, protected_ids,
                        audit_case, predict))
        datasets.append(reference.ASSETS + "/9")
    else:
        if (not re.fullmatch(rf"{owner}/{SLUG}/[1-9][0-9]*", predict_ref or "")
                or not re.fullmatch(r"[0-9a-f]{64}", predict_seal or "")):
            raise ValueError("Grading needs the exact same-owner completed prediction and seal digest")
        baseline = receipt["result"]["inputs"]
        pins = dict(prediction_ref=predict_ref, prediction_seal=predict_seal, baseline_ref=receipt["predict_ref"],
                    baseline_seal=receipt["prediction_pin"], label_ref=baseline["label_ref"],
                    label_sha256=baseline["labels"])
        mounts = [predict_ref, pins["baseline_ref"], pins["label_ref"]]
        methods.extend((rank, reciprocal, grade))
        args = f"out,{pins!r},{blind_pins!r}"
    if any(not re.fullmatch(rf"{owner}/[^/]+/[1-9][0-9]*", item) for item in mounts):
        raise ValueError("A same-owner versioned notebook reference is required")

    constants = {key: getattr(reference, key) for key in (
        "ASSETS", "C34", "C34_SEAL", "QUERY_MANIFEST", "QUERY_PIN", "ARRAY", "BIT_PIN", "N_BITS", "SEAL",
        "E180_PINS", "PROPOSAL_FILE", "PROPOSAL_SEAL", "CASES", "ARMS", "FULL_LIMIT", "STOCK_LIMIT",
        "STOCK_HEAD", "PPM", "STOCK_FILE")}
    constants.update({key: getattr(full, key) for key in (
        "CORPUS_SHA", "MAX_CID", "SOURCE_ROWS", "HEADER", "MAX_ROW_BYTES", "OUTPUT", "STRICT_SEAL_FILE")})
    constants.update({key: globals()[key] for key in (
        "SEAL_FILE", "RANKINGS", "POOL", "RESULT", "ROWS", "SEEDS", "RANK_BAND", "MIN_ORACLE_DELTA",
        "MIN_FAMILY_RESCUES", "POLICY")})
    constants.update(BASELINE_SEAL_FILE=full.PREDICTION_SEAL, BASELINE_RANKINGS=full.PREDICTIONS)
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    structure = functions(HERE / "e18057_scaffold_quota.py", ["structural_key"])
    identity = functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    code = "\n\n".join((
        "import io,json,os,subprocess,sys\nfrom collections import Counter,namedtuple\nfrom functools import lru_cache\n"
        "from hashlib import sha256\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "Candidate=namedtuple('Candidate','score cid literal key family')\n"
        "for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{k}={v!r}" for k, v in constants.items()),
        helpers, structure, identity, *(getsource(method) for method in methods), f"{stage}({args})\n",
    ))
    slug = SLUG + ("-score" if stage == "grade" else "")
    compile(code, slug, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(code)
    metadata = dict(id=f"{owner}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                    kernel_sources=mounts, competition_sources=[], dataset_sources=datasets)
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(package=str(out), runtime_sha256=sha256(code.encode()).hexdigest(), mounts=mounts,
                output=SEAL_FILE if stage == "predict" else RESULT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--predict-ref")
    parser.add_argument("--predict-seal")
    print(json.dumps(build(**vars(parser.parse_args()))))
