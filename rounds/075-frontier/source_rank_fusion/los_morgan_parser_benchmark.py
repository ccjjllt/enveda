"""Compare serial and bounded process-parallel Morgan preparation on one sealed candidate stream."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
from inspect import getsource
from itertools import islice
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import resource
from runpy import run_path
from struct import pack
from time import monotonic, process_time

from los_weighted_morgan_shortlist import BATCH, MORGAN_BITS, ROOT, THREADS, stream_rows


SLUG = "enveda-075-los-morgan-parser-benchmark"
ROW_BYTES = MORGAN_BITS // 8
RESULT = "los_morgan_parser_benchmark_result.json"


def file_digest(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def engine():
    from rdkit import Chem, DataStructs, RDLogger, rdBase
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected competition RDKit 2026.03.3")
    RDLogger.DisableLog("rdApp.*")
    return (Chem, CalcMolFormula, GetMorganGenerator(radius=2, fpSize=MORGAN_BITS, includeChirality=False),
            DataStructs.BitVectToBinaryText)


def fingerprint_batch(rows, threads):
    cpu_start = process_time()
    chem, formula_of, generator, to_bytes = engine()
    parsed = {}
    accepted = []
    dispositions = bytearray()
    start = monotonic()
    for _, formula, literal in rows:
        if literal not in parsed:
            mol = chem.MolFromSmiles(literal)
            if mol is None or chem.GetFormalCharge(mol) or len(chem.GetMolFrags(mol)) != 1:
                parsed[literal] = (mol, None, False)
            else:
                parsed[literal] = (mol, formula_of(mol), any(a.GetIsotope() for a in mol.GetAtoms()))
        _, computed_formula, isotope = parsed[literal]
        status = 1 if computed_formula is None else 2 if computed_formula != formula else 3 if isotope else 0
        dispositions.append(status)
        if status == 0:
            accepted.append(literal)
    parsed_seconds = monotonic() - start

    start = monotonic()
    unique = list(dict.fromkeys(accepted))
    vectors = generator.GetFingerprints(tuple(parsed[s][0] for s in unique), numThreads=threads) if unique else ()
    fingerprint_seconds = monotonic() - start

    start = monotonic()
    encoded = dict(zip(unique, map(to_bytes, vectors), strict=True))
    fingerprints = b"".join(encoded[s] for s in accepted)
    pack_seconds = monotonic() - start
    return (bytes(dispositions), fingerprints, len(unique), parsed_seconds, fingerprint_seconds,
            pack_seconds, process_time() - cpu_start, os.getpid(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def candidate_batches(path):
    last = 0
    source = iter(stream_rows(path))
    while rows := list(islice(source, BATCH)):
        for ordinal, _, literal in rows:
            if ordinal <= last or not literal:
                raise ValueError("Candidate source ordinals must strictly increase and have nonempty literals")
            last = ordinal
        yield rows


def consume_batches(path, pool=None, workers=0):
    batches = candidate_batches(path)
    if pool is None:
        for batch in batches:
            yield batch, fingerprint_batch(batch, THREADS)
        return

    pending = deque((batch, pool.submit(fingerprint_batch, batch, 1)) for batch in islice(batches, workers + 1))
    while pending:
        batch, future = pending.popleft()
        yield batch, future.result()
        if next_batch := next(batches, None):
            pending.append((next_batch, pool.submit(fingerprint_batch, next_batch, 1)))


def run_mode(path, workers):
    decisions, coordinates = sha256(), sha256()
    phase = Counter()
    counts = Counter()
    peaks = {}
    records = []

    def consume(pool=None):
        for batch, status_and_bits in consume_batches(path, pool, workers):
            status, bits, distinct, parse_s, fp_s, pack_s, worker_s, pid, peak = status_and_bits
            if len(status) != len(batch) or len(bits) != status.count(0) * ROW_BYTES:
                raise ValueError("A batch lost a row or packed a fingerprint at the wrong size")
            ordinals = b"".join(pack("<Q", row[0]) for row in batch)
            decisions.update(ordinals)
            decisions.update(status)
            coordinates.update(bits)
            records.append((batch[0][0], sha256(ordinals + status).hexdigest(), sha256(bits).hexdigest()))
            counts.update(status)
            counts["fingerprints_computed"] += distinct
            phase.update(parse_seconds=parse_s, fingerprint_seconds=fp_s, pack_seconds=pack_s, batch_cpu_seconds=worker_s)
            peaks[pid] = max(peaks.get(pid, 0), peak)

    started, cpu_start = monotonic(), process_time()
    if workers:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            consume(pool)
    else:
        consume()
    elapsed, parent_cpu = monotonic() - started, process_time() - cpu_start
    parent_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    worker_peaks = [peaks[pid] for pid in sorted(peaks) if pid != os.getpid()]
    total = sum(counts[k] for k in range(4))
    if not total:
        raise ValueError("The benchmark candidate stream is empty")
    return dict(
        rows=total, accepted=counts[0], rejected_invalid_charged_or_disconnected=counts[1],
        rejected_formula_disagreement=counts[2], rejected_explicit_isotope=counts[3],
        fingerprints_computed=counts["fingerprints_computed"], decision_sha256=decisions.hexdigest(),
        ordered_fingerprint_sha256=coordinates.hexdigest(), seconds=elapsed, rows_per_second=total / elapsed,
        phase_worker_seconds=dict(phase), parent_cpu_seconds=parent_cpu,
        mean_cpu_cores=(parent_cpu + (phase["batch_cpu_seconds"] if workers else 0)) / elapsed,
        parent_peak_rss_kib=parent_peak, worker_peak_rss_kib=worker_peaks,
        combined_rss_upper_bound_kib=parent_peak + sum(worker_peaks), batches=len(records),
    ), records


def benchmark(out, pins, workers):
    candidates, = (p for p in Path("/kaggle/input").rglob(pins["member"]) if pins["ref"].split("/")[1] in p.parts)
    if file_digest(candidates) != pins["sha256"]:
        raise ValueError("Candidate bytes differ from the sealed input")
    engine()
    serial, a = run_mode(candidates, 0)
    parallel, b = run_mode(candidates, workers)
    if serial["rows"] != parallel["rows"] or len(a) != len(b):
        raise ValueError("Serial and process-parallel candidates differ in geometry")
    if pins.get("rows") is not None and serial["rows"] != pins["rows"]:
        raise ValueError("The benchmark did not consume every sealed candidate row")
    changed = [x[0] for x, y in zip(a, b, strict=True) if x != y]
    report = dict(
        status="measured", device="CPU", source=pins, rdkit="2026.03.3", batch_size=BATCH,
        morgan=dict(radius=2, bits=MORGAN_BITS, chirality=False), available_cpus=len(os.sched_getaffinity(0)),
        serial_fingerprint_threads=THREADS, parallel_processes=workers, parallel_fingerprint_threads_per_process=1,
        parallel_max_in_flight_batches=workers + 1, serial=serial, parallel=parallel,
        same_acceptance=serial["decision_sha256"] == parallel["decision_sha256"],
        same_ordered_fingerprints=serial["ordered_fingerprint_sha256"] == parallel["ordered_fingerprint_sha256"],
        different_batches=len(changed), first_different_batch_start=changed[0] if changed else None,
        speedup=serial["seconds"] / parallel["seconds"],
        protocol="Both paths stream the identical sealed gzip TSV and include gzip parsing, validation, fingerprint encoding, "
                 "and ordered SHA-256 in wall time. The process arm includes child startup and transfers raw 512-byte "
                 "fingerprints. Baseline uses one Python parser and the original three RDKit fingerprint threads. "
                 "Worker phase times are sums, not wall time. CPU cores exclude process initialization outside tasks. "
                 "Combined RSS adds per-process high water marks, which may occur at different times. "
                 "Only timing and parity summaries are produced. No labels or model are read.",
    )
    (out / RESULT).write_text(json.dumps(report, indent=2) + "\n")


def build(out, workers, candidate_ref, candidate_file, candidate_sha256):
    rows = None
    if not any((candidate_ref, candidate_file, candidate_sha256)):
        receipt = ROOT / "data/references/075-e180-los-prefix-candidates-2026-11-28.json"
        state = json.loads(receipt.read_bytes())
        seal = state.get("candidate_seal", {})
        if state.get("candidate_status") != "COMPLETE" or seal.get("status") != "sealed":
            raise ValueError("Await the sealed LOTS candidate stream, or supply an explicit version, member, and SHA-256")
        candidate_ref, candidate_file, candidate_sha256 = state["candidate"], seal["path"], seal["sha256"]
        rows = seal["totals"]["emitted_rows"]
    if (not re.fullmatch(r"[\w-]+/[\w-]+/[1-9][0-9]*", candidate_ref or "")
            or not re.fullmatch(r"[\w.-]+\.tsv(?:\.gz)?", candidate_file or "")
            or not re.fullmatch(r"[0-9a-f]{64}", candidate_sha256 or "")):
        raise ValueError("Bind an exact candidate Kernel version, TSV member, and SHA-256")
    pins = dict(ref=candidate_ref, member=candidate_file, sha256=candidate_sha256, rows=rows)
    h = run_path(str(ROOT / "rounds/075-frontier/virtual_np/build.py"))
    includes = (stream_rows, file_digest, engine, fingerprint_batch, candidate_batches, consume_batches, run_mode, benchmark)
    worker = "\n\n".join((
        "import csv,gzip,json,os,resource\nfrom collections import Counter,deque\n"
        "from concurrent.futures import ProcessPoolExecutor\nfrom functools import lru_cache\nfrom hashlib import sha256\n"
        "from itertools import islice\nfrom multiprocessing import get_context\nfrom pathlib import Path\n"
        "from struct import pack\nfrom time import monotonic,process_time",
        "\n".join(f"{key}={globals()[key]!r}" for key in ("RESULT", "BATCH", "MORGAN_BITS", "ROW_BYTES", "THREADS")),
        *(getsource(fn) for fn in includes),
        f"if __name__ == '__main__':\n    benchmark(Path('/kaggle/working'),{pins!r},{workers!r})\n",
    ))
    compile(worker, "benchmark.py", "exec")
    runner = f"""import os,subprocess,sys,tempfile
from pathlib import Path
inputs=Path('/kaggle/input')
{h['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='los-morgan-parser-') as parent:
    worker=Path(parent)/'benchmark.py'
    worker.write_text({worker!r})
    env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,str(worker)],env=env,check=True)
"""
    compile(runner, SLUG, "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(runner)
    metadata = dict(id=f"jiyujia/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=h["IMAGE"],
                    competition_sources=[], dataset_sources=[h["WHEEL"]], kernel_sources=[candidate_ref])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return sha256(runner.encode()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=(2, 3), default=3)
    cli.add_argument("--candidate-ref")
    cli.add_argument("--candidate-file")
    cli.add_argument("--candidate-sha256")
    print(build(**vars(cli.parse_args())))
