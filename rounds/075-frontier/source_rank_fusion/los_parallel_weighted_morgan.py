"""Package blind parallel Morgan ranking, lossless formula-heap merging and the prefix control."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from heapq import heappush, heapreplace, merge
from inspect import getsource
from itertools import islice
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import re
import resource
from runpy import run_path
from time import monotonic, process_time

from los_morgan_parser_benchmark import ROW_BYTES, engine
from los_weighted_morgan_shortlist import (
    ARMS, ARRAY, BATCH, BIT_PIN, BUDGET, C34_SEAL, E180_PINS, MORGAN_BITS, N_BITS, OWNER,
    PROPOSAL_FILE, PROPOSAL_SEAL, QUERY_PIN, ROOT, SEAL, allocate, frozen_inputs, keep_candidate,
    selected_weights, sparse_scores, stream_rows,
)
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-los-morgan-parallel"
HEAPS = "e18057_morgan_formula_heaps.json"
HEAP_SEAL = "e18057_morgan_formula_heaps_seal.json"
SLATES = "e18057_morgan_shortlists.json"
SLATE_SEAL = "e18057_morgan_shortlist_seal.json"
CONTROL = "los_morgan_parallel_equivalence.json"
BINDINGS = ("cache_ref", "cache", "proposal_ref", "proposal", "c34")
CANDIDATE_KEYS = ("candidate_ref", "candidate_file", "candidate_sha256")
DISPOSITIONS = ("eligible_rows", "smiles_parse_failed", "nonzero_formal_charge", "disconnected_components",
                "formula_disagreement", "isotopic_requires_exact_mass_route")
POLICY = (
    "All candidate ranges are half-open source-ordinal intervals. Physical formula shards may have overlapping "
    "ordinal ranges because each shard supplies different formulas. Each sealed range preserves up to 1,000 "
    "distinct literal SMILES per query and formula by the original signed Morgan dot product with earlier "
    "source ordinal winning score ties. Merge the formula heaps before allocating the final per-arm 1,000 slots. "
    "Completeness binds the candidate files named in the run. Filtering uses native-formula agreement, net "
    "formal charge zero, a single connected component, and no explicit isotope. Zwitterions with net formal "
    "charge zero follow the original shortlist eligibility policy. Counts report the first eligibility failure."
)


def candidate_batches(path, interval, routes, counts):
    start, stop = interval
    records = []
    last = 0
    for ordinal, formula, literal in stream_rows(path):
        if ordinal <= last or not literal:
            raise ValueError("Candidate ordinals must strictly increase with nonempty literal SMILES")
        last = ordinal
        counts["source_rows"] += 1
        if ordinal < start or (stop is not None and ordinal >= stop):
            continue
        counts["range_rows"] += 1
        if formula not in routes:
            counts["nonproposed_formula"] += 1
            continue
        records.append((ordinal, formula, literal))
        if len(records) == BATCH:
            yield records
            records = []
    if records:
        yield records
    counts["last_source_ordinal"] = last


def validate_and_fingerprint(rows):
    cpu_start = process_time()
    chem, formula_of, generator, to_bytes = engine()
    parsed = {}
    accepted = []
    dispositions = bytearray()
    start = monotonic()
    for _, formula, literal in rows:
        if literal not in parsed:
            mol = chem.MolFromSmiles(literal)
            if mol is None:
                info = (1, mol, None, False)
            elif chem.GetFormalCharge(mol):
                info = (2, mol, None, False)
            elif len(chem.GetMolFrags(mol)) != 1:
                info = (3, mol, None, False)
            else:
                info = (0, mol, formula_of(mol), any(atom.GetIsotope() for atom in mol.GetAtoms()))
            parsed[literal] = info
        status, _, derived, isotope = parsed[literal]
        if status == 0:
            if derived != formula:
                status = 4
            elif isotope:
                status = 5
            else:
                accepted.append(literal)
        dispositions.append(status)
    parse_seconds = monotonic() - start
    start = monotonic()
    unique = list(dict.fromkeys(accepted))
    vectors = generator.GetFingerprints(tuple(parsed[s][1] for s in unique), numThreads=1) if unique else ()
    fingerprint_seconds = monotonic() - start
    start = monotonic()
    encoded = dict(zip(unique, map(to_bytes, vectors), strict=True))
    fingerprints = b"".join(encoded[s] for s in accepted)
    return (bytes(dispositions), fingerprints, len(unique), parse_seconds, fingerprint_seconds, monotonic() - start,
            process_time() - cpu_start, os.getpid(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def ordered_fingerprints(batches, workers):
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        pending = deque((rows, pool.submit(validate_and_fingerprint, rows)) for rows in islice(batches, workers + 1))
        while pending:
            rows, task = pending.popleft()
            result = task.result()
            if following := next(batches, None):
                pending.append((following, pool.submit(validate_and_fingerprint, following)))
            yield rows, result


def formula_routes(ids, proposals):
    routes = defaultdict(list)
    for i, query in enumerate(ids):
        arms = proposals[query]
        if set(arms) != set(ARMS) or any(len(fs) > 5 or len(set(fs)) != len(fs) for fs in arms.values()):
            raise ValueError("Unexpected blind formula arms")
        for formula in sorted({f for formulas in arms.values() for f in formulas}):
            routes[formula].append(i)
    return routes


def parallel_heaps(path, interval, ids, proposals, logits, raw_bits, workers):
    import numpy as np
    from rdkit import DataStructs, rdBase

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected competition RDKit 2026.03.3")
    weights = selected_weights(logits, raw_bits)
    if len(weights) != len(ids):
        raise ValueError("One FPNet vector is required per sealed query")
    routes = formula_routes(ids, proposals)
    route_weights = {formula: weights[np.asarray(indices, dtype=np.intp)] for formula, indices in routes.items()}
    heaps, kept = defaultdict(list), defaultdict(set)
    counts = Counter(dict.fromkeys((*DISPOSITIONS, "source_rows", "range_rows", "nonproposed_formula",
                                   "computed_fingerprints", "weighted_dots"), 0))
    phases = Counter()
    peaks = {}
    started = monotonic()
    batches = candidate_batches(path, interval, routes, counts)
    for rows, prepared in ordered_fingerprints(batches, workers):
        status, encoded, distinct, parse, fingerprint, pack_time, cpu, pid, rss = prepared
        dispositions = Counter(status)
        if (len(status) != len(rows) or len(encoded) != dispositions[0] * ROW_BYTES
                or any(code >= len(DISPOSITIONS) for code in dispositions)):
            raise ValueError("Morgan workers returned invalid row dispositions or fingerprint bytes")
        peaks[pid] = max(rss, peaks.get(pid, 0))
        phases.update(worker_parse_seconds=parse, worker_fingerprint_seconds=fingerprint,
                      worker_pack_seconds=pack_time, worker_cpu_seconds=cpu)
        counts.update({reason: dispositions[code] for code, reason in enumerate(DISPOSITIONS)})
        counts["computed_fingerprints"] += distinct
        ranked_since = monotonic()
        offset = 0
        grouped = defaultdict(list)
        fingerprints = {}
        for (ordinal, formula, literal), disposition in zip(rows, status, strict=True):
            if disposition:
                continue
            if literal not in fingerprints:
                fingerprints[literal] = DataStructs.CreateFromBinaryText(encoded[offset:offset + ROW_BYTES])
            offset += ROW_BYTES
            grouped[formula].append((ordinal, literal))
        for formula, members in grouped.items():
            dots = sparse_scores([fingerprints[literal] for _, literal in members], route_weights[formula])
            for i, scores in zip(routes[formula], dots, strict=True):
                key = (ids[i], formula)
                for (ordinal, literal), score in zip(members, scores, strict=True):
                    keep_candidate(heaps[key], kept[key], literal, float(score), ordinal, BUDGET)
            counts["weighted_dots"] += len(members) * len(routes[formula])
        phases["parent_decode_dot_heap_seconds"] += monotonic() - ranked_since
    if counts["range_rows"] != sum(counts[k] for k in (*DISPOSITIONS, "nonproposed_formula")):
        raise ValueError("Range rows do not reconcile with recorded dispositions")
    result = {q: {} for q in ids}
    for (q, formula), heap in sorted(heaps.items()):
        result[q][formula] = sorted(heap, reverse=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result, dict(stats=dict(counts), phase_seconds=dict(phases), elapsed_seconds=monotonic() - started,
                        batch_size=BATCH, parser_workers=workers, capacity_per_query_formula=BUDGET,
                        combined_rss_upper_bound_kib=rss + sum(peaks.values()))


def final_slates(heaps, ids, proposals):
    slates = {}
    for q in ids:
        candidates = {formula: [(*row, formula) for row in rows] for formula, rows in heaps[q].items()}
        slates[q] = {arm: allocate(candidates, formulas, BUDGET) for arm, formulas in proposals[q].items()}
    return slates


def save_shortlist(out, slates, pins, array_sha, clocks):
    pin = emit(out / SLATES, slates)
    emit(out / SLATE_SEAL, dict(status="sealed", cases=len(slates), inputs=pins, cache_array_sha256=array_sha,
                               shortlist_sha256=pin, rdkit="2026.03.3", clocks=clocks, policy=POLICY,
                               shortlisted_by_arm={a: sum(len(row[a]) for row in slates.values()) for a in ARMS}))
    return pin


def run_range(out, pins, interval, workers, reference):
    ids, logits, bits, _, proposals, cache = frozen_inputs(pins)
    path = mounted(pins["candidate_ref"].split("/")[1], pins["candidate_file"])
    started = monotonic()
    if digest(path) != pins["candidate_sha256"]:
        raise ValueError("Candidate file does not match its frozen checksum")
    hash_seconds = monotonic() - started
    heaps, clock = parallel_heaps(path, interval, ids, proposals, logits, bits, workers)
    clock["candidate_hash_seconds"] = hash_seconds
    heap_pin = emit(out / HEAPS, heaps)
    emit(out / HEAP_SEAL, dict(status="formula_heaps_sealed", cases=len(ids), inputs=pins, interval=interval,
                              cache_array_sha256=cache["logits_sha256"], heaps_sha256=heap_pin, budget=BUDGET,
                              source_rows=clock["stats"]["source_rows"], range_rows=clock["stats"].get("range_rows", 0),
                              clocks=clock, policy=POLICY))
    if reference:
        original = mounted(reference["ref"].split("/")[1], SLATE_SEAL)
        seal = checked(original, reference["pin"])
        if (seal["status"] != "sealed" or seal["inputs"] != pins or seal["cases"] != len(ids)
                or seal["cache_array_sha256"] != cache["logits_sha256"] or interval != (1, None)
                or clock["stats"]["source_rows"] != reference["rows"]):
            raise ValueError("Original shortlist does not bind the same complete prefix input")
        expected = checked(original.with_name(SLATES), seal["shortlist_sha256"])
        actual = final_slates(heaps, ids, proposals)
        exact = save_shortlist(out, actual, pins, cache["logits_sha256"], clock) == seal["shortlist_sha256"]
        changes = [[q, arm] for q in ids for arm in ARMS if actual[q][arm] != expected[q][arm]]
        emit(out / CONTROL, dict(status="measured", full_slate_byte_identity=exact, different_arms=changes,
                                 checked_queries=len(ids), checked_arms=len(ids) * len(ARMS),
                                 rows=clock["stats"]["source_rows"], reference=reference, clocks=clock,
                                 original_rank_seconds=seal["clocks"]["elapsed_seconds"]))


def combined_heap(left, right):
    selected, seen = [], set()
    left_scores = {literal: score for score, _, literal in left}
    if any(literal in left_scores and left_scores[literal] != score for score, _, literal in right):
        raise ValueError("Repeated literal has a conflicting weighted score")
    for row in merge(left, right, reverse=True):
        if row[2] not in seen:
            selected.append(row)
            seen.add(row[2])
        if len(selected) == BUDGET:
            break
    return selected


def rank_and_shortlist(out, pins, workers):
    run_range(out, pins, (1, None), workers, None)
    report = json.loads((out / HEAP_SEAL).read_bytes())
    if (report["status"] != "formula_heaps_sealed" or report["interval"] != [1, None]
            or report["inputs"] != pins or report["source_rows"] != report["range_rows"]):
        raise ValueError("A single-pass shortlist requires all rows of its frozen candidate file")
    heaps = checked(out / HEAPS, report["heaps_sha256"])
    ids, _, _, _, proposals, cache = frozen_inputs(pins)
    if set(heaps) != set(ids) or report["cache_array_sha256"] != cache["logits_sha256"]:
        raise ValueError("The complete formula heap differs from the frozen query cache")
    clocks = dict(report["clocks"], source_files=1, formula_heaps_sha256=report["heaps_sha256"])
    save_shortlist(out, final_slates(heaps, ids, proposals), pins, cache["logits_sha256"], clocks)


def merge_ranges(out, pins, parts):
    ids, _, _, _, proposals, cache = frozen_inputs(pins)
    joined = {q: {} for q in ids}
    spans = defaultdict(list)
    for part in parts:
        path = mounted(part["ref"].split("/")[1], HEAP_SEAL)
        report = checked(path, part["pin"])
        if (report["status"] != "formula_heaps_sealed" or report["budget"] != BUDGET or report["cases"] != len(ids)
                or report["cache_array_sha256"] != cache["logits_sha256"]
                or any(report["inputs"][key] != pins[key] for key in BINDINGS)):
            raise ValueError("A partial heap does not bind the same model, proposals and budget")
        key = tuple(report["inputs"][k] for k in CANDIDATE_KEYS)
        start, stop = report["interval"]
        spans[key].append((start, stop, report["source_rows"], report["range_rows"]))
        heaps = checked(path.with_name(HEAPS), report["heaps_sha256"])
        if heaps.keys() != joined.keys():
            raise ValueError("A partial heap does not cover the sealed query roster")
        for q, by_formula in heaps.items():
            allowed = {f for formulas in proposals[q].values() for f in formulas}
            for formula, raw_rows in by_formula.items():
                rows = list(map(tuple, raw_rows))
                if (formula not in allowed or len(rows) > BUDGET or rows != sorted(rows, reverse=True)
                        or len({r[2] for r in rows}) != len(rows)
                        or any(not math.isfinite(score) or not literal or -ordinal < start
                               or (stop is not None and -ordinal >= stop) for score, ordinal, literal in rows)):
                    raise ValueError("Malformed query/formula heap or unbound source ordinal")
                joined[q][formula] = combined_heap(joined[q].get(formula, ()), rows)
    sources = []
    for key, ranges in sorted(spans.items()):
        expected = 1
        source_rows = ranges[0][2]
        for start, stop, total, count in sorted(ranges, key=lambda r: r[0]):
            if start != expected or (stop is not None and stop <= start) or total != source_rows or count < 0:
                raise ValueError("Partial intervals must tile each supplied source without gaps or overlaps")
            expected = stop
        if expected is not None or sum(row[3] for row in ranges) != source_rows:
            raise ValueError("Partial heaps do not cover all rows of a supplied source")
        sources.append(dict(zip(CANDIDATE_KEYS, key, strict=True), intervals=sorted(ranges, key=lambda r: r[0])))
    merged = dict(pins, candidate_sources=sources, parts=parts)
    if len(sources) == 1:
        merged.update({key: sources[0][key] for key in CANDIDATE_KEYS})
    else:
        merged["candidate_sha256"] = sha256(json.dumps(sources, separators=(",", ":")).encode()).hexdigest()
        merged["candidate_checksum_scope"] = "manifest of complete candidate files and intervals"
    merged_heaps_pin = emit(out / HEAPS, {q: {f: joined[q][f] for f in sorted(joined[q])} for q in ids})
    clock = dict(source_files=len(sources), partial_heaps=len(parts), merged_formula_heaps_sha256=merged_heaps_pin)
    save_shortlist(out, final_slates(joined, ids, proposals), merged, cache["logits_sha256"], clock)


def valid_ref(value):
    return re.fullmatch(r"[\w-]+/[\w-]+/[1-9][0-9]*", value or "") is not None


def valid_sha(value):
    return re.fullmatch(r"[0-9a-f]{64}", value or "") is not None


def build(args):
    refs = ROOT / "data/references"
    cache = json.loads((refs / "075-e18057-c34-query-cache-2026-11-28.json").read_bytes())
    blind = json.loads((refs / "075-e180-los-blind-formula-prefix-2026-11-28.json").read_bytes())
    if (cache["status"] != "SEALED" or cache["cache_status"] != "COMPLETE"
            or blind["status"] != "MEASURED" or blind["proposal_status"] != "COMPLETE"
            or not valid_ref(cache["cache"]) or not valid_ref(blind["proposal"])
            or not valid_sha(cache["seal_sha256"]) or not valid_sha(blind["proposal_seal_sha256"])):
        raise ValueError("Require the frozen FPNet query cache and anonymous formula proposals")
    pins = dict(cache_ref=cache["cache"], cache=cache["seal_sha256"], proposal_ref=blind["proposal"],
                proposal=blind["proposal_seal_sha256"], c34=C34_SEAL)
    mounts = [pins["cache_ref"], pins["proposal_ref"]]
    if args.stage == "merge":
        parts = []
        for spec in args.heap:
            ref, sep, pin = spec.partition("=")
            if not sep or not valid_ref(ref) or not valid_sha(pin):
                raise ValueError("Expected --heap owner/slug/version=sha256 for every sealed interval")
            parts.append(dict(ref=ref, pin=pin))
        if not parts or len({p["ref"].split("/")[1] for p in parts}) != len(parts):
            raise ValueError("Merge needs distinct versioned interval kernels")
        parts.sort(key=lambda part: part["ref"])
        mounts.extend(p["ref"] for p in parts)
        launch = f"merge_ranges(Path('/kaggle/working'),{pins!r},{parts!r})"
        slug = SLUG + "-merge-" + sha256(repr(parts).encode()).hexdigest()[:12]
    else:
        interval = (args.ordinal_start, args.ordinal_stop)
        reference = None
        if args.stage == "proof":
            state = json.loads((refs / "075-e180-los-prefix-candidates-2026-11-28.json").read_bytes())
            if state["status"] != "SHORTLIST_SEALED" or state["shortlist_status"] != "COMPLETE":
                raise ValueError("Require the archived original shortlist on the same sealed 75,295-row prefix")
            candidate = state["candidate_seal"]
            source = state["candidate"], candidate["path"], candidate["sha256"]
            reference = dict(ref=state["shortlist"], pin=state["shortlist_seal_sha256"], rows=candidate["totals"]["emitted_rows"])
            if (not valid_ref(reference["ref"]) or not valid_sha(reference["pin"]) or reference["rows"] != 75295):
                raise ValueError("Unexpected original prefix proof reference")
            interval = (1, None)
            mounts.append(reference["ref"])
        else:
            source = args.candidate_ref, args.candidate_file, args.candidate_sha256
        if (not valid_ref(source[0]) or not re.fullmatch(r"[\w.-]+\.tsv(?:\.gz)?", source[1] or "")
                or not valid_sha(source[2]) or interval[0] < 1
                or (interval[1] is not None and interval[1] <= interval[0])):
            raise ValueError("Provide an exact candidate file and a valid half-open source ordinal interval")
        pins.update(zip(CANDIDATE_KEYS, source, strict=True))
        mounts.append(source[0])
        launch = f"run_range(Path('/kaggle/working'),{pins!r},{interval!r},{args.workers!r},{reference!r})"
        slug = (SLUG + "-proof" if reference else SLUG + "-" + sha256(repr((source, interval, args.workers)).encode()).hexdigest()[:12])
        if args.stage == "rank-full":
            if interval != (1, None):
                raise ValueError("A single-pass shortlist must include the full candidate file")
            launch = f"rank_and_shortlist(Path('/kaggle/working'),{pins!r},{args.workers!r})"
            slug = SLUG + "-full-" + sha256(repr((source, args.workers)).encode()).hexdigest()[:12]

    if len({ref.split("/")[1] for ref in mounts}) != len(set(mounts)):
        raise ValueError("Mounted kernel slug names must identify one version each")

    h = run_path(str(ROOT / "rounds/075-frontier/virtual_np/build.py"))
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    constants = "\n".join(f"{key}={globals()[key]!r}" for key in (
        "ARMS", "ARRAY", "BATCH", "BIT_PIN", "BINDINGS", "BUDGET", "C34_SEAL", "CANDIDATE_KEYS", "CONTROL", "DISPOSITIONS", "E180_PINS",
        "HEAPS", "HEAP_SEAL", "MORGAN_BITS", "N_BITS", "POLICY", "PROPOSAL_FILE", "PROPOSAL_SEAL", "QUERY_PIN",
        "ROW_BYTES", "SEAL", "SLATES", "SLATE_SEAL"))
    definitions = (stream_rows, selected_weights, sparse_scores, keep_candidate, allocate, frozen_inputs, engine,
                   validate_and_fingerprint, candidate_batches, ordered_fingerprints, formula_routes, parallel_heaps,
                   final_slates, save_shortlist, run_range, combined_heap, merge_ranges)
    if args.stage == "rank-full":
        definitions = (*definitions, rank_and_shortlist)
    worker = "\n\n".join((
        "import csv,gzip,json,math,os,resource\nfrom collections import Counter,defaultdict,deque\n"
        "from concurrent.futures import ProcessPoolExecutor\nfrom functools import lru_cache\nfrom hashlib import sha256\n"
        "from heapq import heappush,heapreplace,merge\nfrom itertools import islice\nfrom multiprocessing import get_context\n"
        "from pathlib import Path\nfrom time import monotonic,process_time",
        constants, helpers, *(getsource(fn) for fn in definitions), f"if __name__ == '__main__':\n    {launch}\n"))
    compile(worker, "parallel_morgan.py", "exec")
    runner = f"""import os,subprocess,sys,tempfile
from pathlib import Path
inputs=Path('/kaggle/input')
{h['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='los-morgan-parallel-') as parent:
    worker=Path(parent)/'parallel_morgan.py'
    worker.write_text({worker!r})
    env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,str(worker)],env=env,check=True)
"""
    compile(runner, slug, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(runner)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=h["IMAGE"],
                    competition_sources=[], dataset_sources=[h["WHEEL"]], kernel_sources=list(dict.fromkeys(mounts)))
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return sha256(runner.encode()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("proof", "rank", "rank-full", "merge"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=(2, 3), default=3)
    cli.add_argument("--candidate-ref")
    cli.add_argument("--candidate-file")
    cli.add_argument("--candidate-sha256")
    cli.add_argument("--ordinal-start", type=int, default=1)
    cli.add_argument("--ordinal-stop", type=int)
    cli.add_argument("--heap", action="append", default=[])
    print(build(cli.parse_args()))
