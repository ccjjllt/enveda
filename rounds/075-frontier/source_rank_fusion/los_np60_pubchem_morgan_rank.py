"""Package blind NP60 Morgan ranking over the complete, strictly resolved PubChem capture."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import los_np60_fpnet_cache as query_cache
import los_np60_pubchem_formula_proposals as proposal_package
import los_parallel_weighted_morgan as morgan
import los_pubchem_direct_resolve as pubchem
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = pubchem.OWNER
SLUG = "enveda-075-np60-pubchem-morgan"
STRICT_SLUG = "enveda-075-np60-pubchem-resolve"
NP60_ARMS = proposal_package.ARMS
NP60_CASES = query_cache.CASES
NP60_SCANS = query_cache.SCANS
NP60_BITS = query_cache.native.N_BITS
NP60_ARRAY = query_cache.ARRAY
NP60_CACHE_SEAL = query_cache.SEAL
NP60_C34_SEAL = query_cache.C34_SEAL
NP60_CACHE_SOURCE = dict(
    query_container=query_cache.C34, query_member=query_cache.QUERY_ARTIFACT,
    query_sha256=query_cache.QUERY_PIN, archive=query_cache.C34, archive_seal_sha256=NP60_C34_SEAL,
    lists_sha256=query_cache.C34_LISTS, donor_notebook_sha256=query_cache.DONOR_PIN,
    ordered_bits_sha256=query_cache.native.BIT_PIN, checkpoints=query_cache.native.CHECKPOINTS,
)
NP60_PROPOSAL = proposal_package.PROPOSAL_FILE
NP60_PROPOSAL_SEAL = proposal_package.PROPOSAL_SEAL
NP60_PROPOSAL_INPUTS = proposal_package.PINS
NP60_PROPOSAL_SOURCES = proposal_package.SOURCES
NP60_RUNTIME_CONSTANTS = {name: globals()[name] for name in (
    "NP60_ARMS", "NP60_CASES", "NP60_SCANS", "NP60_BITS", "NP60_ARRAY", "NP60_CACHE_SEAL",
    "NP60_C34_SEAL", "NP60_CACHE_SOURCE", "NP60_PROPOSAL", "NP60_PROPOSAL_SEAL",
    "NP60_PROPOSAL_INPUTS", "NP60_PROPOSAL_SOURCES",
)}


def frozen_inputs(pins):
    import numpy as np

    cache_path = mounted(pins["cache_ref"].split("/")[1], NP60_CACHE_SEAL)
    cache = checked(cache_path, pins["cache"])
    array = cache_path.with_name(NP60_ARRAY)
    shape = (NP60_CASES, NP60_BITS)
    if (pins["c34"] != NP60_C34_SEAL or cache["status"] != "sealed" or cache["device"] != "cpu"
            or (cache["cases"], cache["scans"]) != (NP60_CASES, NP60_SCANS)
            or cache["vector_shape"] != list(shape) or cache["vector_dtype"] != "float32"
            or cache["rdkit"] != "2026.03.3"
            or any(cache["source"].get(key) != value for key, value in NP60_CACHE_SOURCE.items())
            or digest(array) != cache["logits_sha256"]):
        raise ValueError("The query cache does not bind the sealed NP60 C34 archive and models")
    columns = ("molecule_id", "logits", "selected_raw_bits", "target_mass")
    with np.load(array, allow_pickle=False) as matrix:
        if set(matrix.files) != set(columns):
            raise ValueError("Unexpected NP60 query cache arrays")
        identifiers, logits, bits, masses = (matrix[key] for key in columns)
    if (identifiers.shape != (NP60_CASES,) or identifiers.dtype.kind != "U"
            or logits.shape != shape or logits.dtype != np.float32 or not np.isfinite(logits).all()
            or bits.shape != (NP60_BITS,) or not np.issubdtype(bits.dtype, np.integer)
            or np.any(bits < 0) or len(np.unique(bits)) != NP60_BITS
            or masses.shape != (NP60_CASES,) or masses.dtype != np.float64
            or not np.isfinite(masses).all() or np.any(masses <= 0)):
        raise ValueError("Invalid NP60 query identifiers, model coordinates or neutral masses")
    ids = identifiers.tolist()
    proposal_path = mounted(pins["proposal_ref"].split("/")[1], NP60_PROPOSAL_SEAL)
    published = checked(proposal_path, pins["proposal"])
    payload = checked(proposal_path.with_name(NP60_PROPOSAL), published["proposal_sha256"])
    proposals, signatures = payload["per_query"], payload["formula_to_heavy"]
    if (published["status"] != "sealed" or published["cohort"] != "np60"
            or (published["cases"], published["spectra"]) != (NP60_CASES, NP60_SCANS)
            or published["arms"] != list(NP60_ARMS) or published["inputs"] != NP60_PROPOSAL_INPUTS
            or published["sources"] != NP60_PROPOSAL_SOURCES or published["counters"]["catalog_abstain"] != 13
            or len(set(ids)) != NP60_CASES or "" in ids or proposals.keys() != set(ids)
            or any(row.keys() != set(NP60_ARMS)
                   or any(not isinstance(values, list) or len(values) > 5 or len(set(values)) != len(values)
                          for values in row.values()) for row in proposals.values())):
        raise ValueError("Published formula proposals and the NP60 cache must share the same sixty queries")
    formula_set = {formula for row in proposals.values() for values in row.values() for formula in values}
    by_arm = {arm: sum(bool(row[arm]) for row in proposals.values()) for arm in NP60_ARMS}
    if (not formula_set or formula_set != signatures.keys() or len(formula_set) != published["distinct_formulas"]
            or by_arm != published["queries_with_proposals"]
            or by_arm["catalog_top5"] > NP60_CASES - 13 or not by_arm["c34_mass_top5"]):
        raise ValueError("Published NP60 proposal coverage or formula assignments changed")
    return ids, logits, bits, masses, proposals, cache


NP60_RUNTIME_FUNCTIONS = (frozen_inputs,)


def strict_binding(pins, proposals):
    seal_path = mounted(pins["candidate_ref"].split("/")[1], STRICT_SEAL)
    strict = checked(seal_path, pins["strict_seal"])
    source = strict["input"]
    proposal_path = mounted(pins["proposal_ref"].split("/")[1], NP60_PROPOSAL_SEAL)
    published = checked(proposal_path, pins["proposal"])
    formulas = sorted({f for row in proposals.values() for values in row.values() for f in values})
    assignment = sha256(json.dumps([formulas], separators=(",", ":")).encode()).hexdigest()
    total, rows = strict["capture_rows"], strict["output_rows"]
    hist = strict["resolved_formula_matches"]
    if (strict["status"] != "resolved" or strict["output_complete"] is not True
            or strict["covers_entire_capture_shard"] is not True or strict["physical_capture_verified"] is not True
            or strict["official_rdkit"] != "2026.03.3" or strict["corpus_sha256"] != CORPUS_SHA
            or strict["path"] != CANDIDATE_FILE
            or (strict["partition_index"], strict["partition_count"]) != (0, 1)
            or strict["input_interval"] != [0, total]
            or (strict["input_interval_total_rows"], strict["processed_rows"]) != (total, total)
            or type(total) is not int or type(rows) is not int or not 0 < rows <= total <= CORPUS_ROWS
            or hist.keys() != set(formulas) or any(type(n) is not int or n < 0 for n in hist.values())
            or sum(hist.values()) != rows
            or any(not valid_sha(strict[key]) for key in ("sha256", "raw_tsv_sha256"))
            or (source["cohort"], source["source_id"], source["catalog"]) != ("np60", "CID", "PubChem Compound")
            or (source["shard_index"], source["shard_count"]) != (0, 1)
            or not versioned(source["capture_ref"], CAPTURE_SLUG)
            or not valid_sha(source["capture_seal_sha256"])
            or source["proposal_ref"] != pins["proposal_ref"]
            or source["proposal_seal_sha256"] != pins["proposal"]
            or source["proposal_sha256"] != published["proposal_sha256"]
            or source["assignment_sha256"] != assignment):
        raise ValueError("Require the complete, physical NP60 PubChem CID resolution of these frozen proposals")
    path = seal_path.with_name(CANDIDATE_FILE)
    if path.stat().st_size != strict["compressed_bytes"]:
        raise ValueError("Mounted NP60 candidate gzip size differs from the strict seal")
    return strict, path


def rank_np60(out, pins):
    ids, logits, bits, _, proposals, cache = frozen_inputs(pins)
    strict, path = strict_binding(pins, proposals)
    started = monotonic()
    if digest(path) != strict["sha256"]:
        raise ValueError("Mounted NP60 candidate gzip checksum differs from the strict seal")
    hash_seconds = monotonic() - started
    interval = (1, None)
    heaps, clocks = parallel_heaps(path, interval, ids, proposals, logits, bits, 3)
    stats, rows = clocks["stats"], strict["output_rows"]
    if ((stats["source_rows"], stats["range_rows"], stats["eligible_rows"]) != (rows, rows, rows)
            or not 1 <= stats["last_source_ordinal"] <= MAX_CID):
        raise ValueError("Morgan ranking did not consume every strictly resolved PubChem candidate")
    pins = dict(pins, cohort="np60", source_id="CID", corpus_sha256=CORPUS_SHA, candidate_file=CANDIDATE_FILE,
                candidate_sha256=strict["sha256"], candidate_raw_tsv_sha256=strict["raw_tsv_sha256"])
    clocks["candidate_hash_seconds"] = hash_seconds
    heap_pin = emit(out / HEAPS, heaps)
    heap_seal = emit(out / HEAP_SEAL, dict(
        status="formula_heaps_sealed", cases=len(ids), inputs=pins, interval=interval,
        cache_array_sha256=cache["logits_sha256"], heaps_sha256=heap_pin, budget=BUDGET,
        source_rows=rows, range_rows=rows, clocks=clocks, policy=POLICY,
    ))
    save_shortlist(out, final_slates(heaps, ids, proposals), pins, cache["logits_sha256"],
                   dict(clocks, source_files=1, formula_heaps_sha256=heap_pin))
    print(json.dumps(dict(cases=len(ids), source_rows=rows, heaps_seal_sha256=heap_seal,
                          shortlist_seal_sha256=digest(out / SLATE_SEAL)), sort_keys=True), flush=True)


def versioned(ref, slug):
    return re.fullmatch(rf"{OWNER}/{slug}/[1-9][0-9]*", ref) is not None


def build(strict_ref, strict_seal, cache_ref, cache_seal, proposal_ref, proposal_seal, out):
    mounts = [strict_ref, cache_ref, proposal_ref]
    for ref, pin, slug in zip(mounts, (strict_seal, cache_seal, proposal_seal),
                              (STRICT_SLUG, query_cache.SLUG, proposal_package.SLUG), strict=True):
        if not versioned(ref, slug) or not morgan.valid_sha(pin):
            raise ValueError(f"Provide an exact {OWNER}/{slug} version and its seal SHA-256")
    pins = dict(candidate_ref=strict_ref, strict_seal=strict_seal, cache_ref=cache_ref, cache=cache_seal,
                proposal_ref=proposal_ref, proposal=proposal_seal, c34=NP60_C34_SEAL)
    constants = {name: getattr(morgan, name) for name in (
        "BATCH", "BUDGET", "DISPOSITIONS", "HEAPS", "HEAP_SEAL", "MORGAN_BITS", "POLICY", "ROW_BYTES",
        "SLATES", "SLATE_SEAL",
    )}
    constants.update(NP60_RUNTIME_CONSTANTS, ARMS=NP60_ARMS, OWNER=OWNER, CORPUS_SHA=pubchem.CORPUS_SHA,
                     CORPUS_ROWS=pubchem.SOURCE_ROWS, MAX_CID=pubchem.MAX_CID, CAPTURE_SLUG=pubchem.NP60_CAPTURE_SLUG,
                     CANDIDATE_FILE=pubchem.strict.OUTPUT, STRICT_SEAL=pubchem.strict.SEAL)
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    ranking = (morgan.stream_rows, morgan.selected_weights, morgan.sparse_scores, morgan.keep_candidate,
               morgan.allocate, morgan.engine, morgan.candidate_batches, morgan.validate_and_fingerprint,
               morgan.ordered_fingerprints, morgan.formula_routes, morgan.parallel_heaps, morgan.final_slates,
               morgan.save_shortlist)
    worker = "\n\n".join((
        "import csv,gzip,json,math,os,re,resource\nfrom collections import Counter,defaultdict,deque\n"
        "from concurrent.futures import ProcessPoolExecutor\nfrom functools import lru_cache\nfrom hashlib import sha256\n"
        "from heapq import heappush,heapreplace\nfrom itertools import islice\nfrom multiprocessing import get_context\n"
        "from pathlib import Path\nfrom time import monotonic,process_time",
        "\n".join(f"{name}={value!r}" for name, value in constants.items()), helpers,
        *(getsource(method) for method in (*NP60_RUNTIME_FUNCTIONS, *ranking, versioned, morgan.valid_sha,
                                           strict_binding, rank_np60)),
        f"if __name__ == '__main__':\n    rank_np60(Path('/kaggle/working'), {pins!r})\n",
    ))
    compile(worker, "parallel_morgan.py", "exec")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    runner = f"""import os,subprocess,sys,tempfile
from pathlib import Path
inputs=Path('/kaggle/input')
{common['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='np60-pubchem-morgan-') as parent:
    worker=Path(parent)/'parallel_morgan.py'
    worker.write_text({worker!r})
    env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,str(worker)],env=env,check=True)
"""
    compile(runner, "run.py", "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(runner)
    metadata = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    competition_sources=[], dataset_sources=[common["WHEEL"]], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return sha256(runner.encode()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--strict-ref", required=True)
    cli.add_argument("--strict-seal", required=True)
    cli.add_argument("--cache-ref", required=True)
    cli.add_argument("--cache-seal", required=True)
    cli.add_argument("--proposal-ref", required=True)
    cli.add_argument("--proposal-seal", required=True)
    cli.add_argument("--out", type=Path, required=True)
    print(build(**vars(cli.parse_args())))
