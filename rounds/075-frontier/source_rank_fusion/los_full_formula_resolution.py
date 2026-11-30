"""Package offline RDKit resolution of the complete, blinded LOTS capture lanes."""

import argparse
from hashlib import sha256
from inspect import getsource
import io
import json
from pathlib import Path
import re
from runpy import run_path
from textwrap import indent

from los_exact_formula_probe import reference_formula
from los_full_formula_capture import LimitedBytes, OutputLimit, WORKING_RESERVE, SEAL as CAPTURE_SEAL, partition
from los_prefix_probe import CORPUS_ROWS, CORPUS_SHA, OWNER, REVISION


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "enveda-075-los-resolve"
NATIVE = "los_full_formula_candidates.tsv.gz"
PENDING = "los_full_formula_pending.tsv.gz"
OUTPUT = "los_resolved_formula_candidates.tsv.gz"
SEAL = "los_resolved_formula_candidates_seal.json"
OUTPUT_CAP = 16_000_000_000
HEADER = b"source_ordinal\tformula\tsmiles\n"
PENDING_HEADER = b"source_ordinal\tsmiles\n"
BUFFER_BYTES = 1 << 20
MAX_ROW_BYTES = BUFFER_BYTES + 1024
BATCH = 4096
BATCH_LITERAL_BYTES = 8 << 20
POLICY = (
    "Verify both captured gzip and raw TSV streams, headers, lane sizes, native histogram and strictly increasing "
    "original source ordinals. Read both entire streams even in partitioned mode. Resolve every selected captured "
    "record with metric RDKit. Only exact proposed Hill formulas with net charge zero, one component and no explicit "
    "isotopes enter the result. Native formula disagreements are counted; the RDKit formula controls eligibility "
    "within the same shard. Chemically eligible native disagreements with true formulas outside this shard are "
    "counted separately and excluded from this shard's output. Exclusions have mutually exclusive dispositions. "
    "No rank, sample or candidate cap "
    "is applied. Full chemistry coverage refers to captured rows in the declared interval, without inferring "
    "whether the upstream lexical parser missed uncaptured rows. No query or evaluation labels enter the job."
)


class DigestReader(io.RawIOBase):
    """Digest a binary stream as it is consumed without a second file pass."""

    def __init__(self, stream):
        self.stream = stream
        self.digest = sha256()
        self.size = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        size = self.stream.readinto(buffer)
        if size:
            self.digest.update(memoryview(buffer)[:size])
            self.size += size
        return size


def capture_geometry(seal, pins, expected):
    fields = ("proposal_seal_sha256", "proposal_sha256", "assignment_sha256", "shard_index", "shard_count")
    if (seal["status"] != "capture_sealed" or not seal["catalog_verified"] or not seal["output_complete"]
            or any(seal[k] != pins[k] for k in fields) or seal["formulas"] != expected["formulas"]
            or seal["shard_formula_count"] != len(expected["formulas"]) or seal["rows"] != CORPUS_ROWS
            or seal["decoded_bytes"] != expected["decoded_bytes"] or seal["compressed_bytes"] != expected["compressed_bytes"]
            or seal["corpus_sha256"] != CORPUS_SHA or seal["source_parts_verified"] != expected["source_parts"]
            or seal["frozen_source"]["revision"] != REVISION):
        raise ValueError("The complete published source, shard or proposal binding failed")
    lanes = seal["lanes"]
    for lane, filename, counts in (("native", NATIVE, "native_target_rows"), ("pending", PENDING, "pending_rows")):
        item = lanes[lane]
        if (item["path"] != filename or item["status"] != "finished" or item["rows"] != seal[counts]
                or type(item["rows"]) is not int or not 0 <= item["rows"] <= CORPUS_ROWS
                or type(item["bytes"]) is not int or item["bytes"] <= 0
                or any(not re.fullmatch(r"[0-9a-f]{64}", item[key]) for key in ("sha256", "raw_tsv_sha256"))):
            raise ValueError(f"Invalid capture manifest for {lane}")
    hist = seal["native_formula_matches"]
    if (hist.keys() != set(expected["formulas"]) or any(type(n) is not int or n < 0 for n in hist.values())
            or sum(hist.values()) != lanes["native"]["rows"]
            or sum(item["rows"] for item in lanes.values()) > CORPUS_ROWS):
        raise ValueError("Incomplete or invalid native formula histogram")


def lane_rows(path, lane, lane_pin, formulas, report):
    from collections import Counter
    import gzip

    native = lane == "native"
    header = HEADER if native else PENDING_HEADER
    previous, rows = 0, 0
    histogram = Counter()
    if path.stat().st_size != lane_pin["bytes"]:
        raise ValueError(f"Unexpected captured {lane} gzip size")
    with path.open("rb", buffering=0) as source:
        transport = DigestReader(source)
        with io.BufferedReader(transport, BUFFER_BYTES) as wire, gzip.GzipFile(fileobj=wire, mode="rb") as expanded:
            payload = DigestReader(expanded)
            with io.BufferedReader(payload, BUFFER_BYTES) as tsv:
                if tsv.readline(MAX_ROW_BYTES) != header:
                    raise ValueError(f"Unexpected captured {lane} TSV header")
                while line := tsv.readline(MAX_ROW_BYTES):
                    ordinal_bytes, sep, tail = line[:-1].partition(b"\t")
                    if (not line.endswith(b"\n") or not sep or not ordinal_bytes.isdigit()
                            or len(ordinal_bytes) > 11 or ordinal_bytes.startswith(b"0")):
                        raise ValueError(f"Malformed captured {lane} row")
                    ordinal = int(ordinal_bytes)
                    if not previous < ordinal <= CORPUS_ROWS:
                        raise ValueError(f"Non-increasing captured {lane} ordinal")
                    rows += 1
                    previous = ordinal
                    declared = None
                    if native:
                        raw_formula, sep, tail = tail.partition(b"\t")
                        if not sep or raw_formula not in formulas:
                            raise ValueError("Captured native formula falls outside the frozen assignment")
                        declared = formulas[raw_formula]
                        histogram[declared] += 1
                    yield ordinal, lane, declared, tail
    if (rows != lane_pin["rows"] or transport.size != lane_pin["bytes"]
            or transport.digest.hexdigest() != lane_pin["sha256"] or payload.digest.hexdigest() != lane_pin["raw_tsv_sha256"]):
        raise ValueError(f"Physical {lane} row count, compressed or decoded SHA-256 differs")
    report.update(rows=rows, bytes=transport.size, decoded_bytes=payload.size, sha256=transport.digest.hexdigest(),
                  raw_tsv_sha256=payload.digest.hexdigest(), last_source_ordinal=previous,
                  declared_formula_histogram=dict(histogram))


def selected_rows(native, pending, start, stop, total, progress):
    from heapq import merge
    from operator import itemgetter

    previous, rows = 0, 0
    for index, item in enumerate(merge(native, pending, key=itemgetter(0))):
        ordinal = item[0]
        if ordinal <= previous:
            raise ValueError("The same source ordinal appears in both capture lanes")
        previous = ordinal
        rows = index + 1
        if start <= index < stop:
            progress.setdefault("first_selected_ordinal", ordinal)
            progress["last_selected_ordinal"] = ordinal
            yield item
    if rows != total:
        raise ValueError("Merged input row count differs from the complete captured lanes")
    progress.update(whole_input_rows=rows, last_source_ordinal=previous)


def init_worker():
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected the fixed metric RDKit release in every parser")
    RDLogger.DisableLog("rdApp.*")


def bounded_batches(rows):
    batch, literal_bytes = [], 0
    for row in rows:
        batch.append(row)
        literal_bytes += len(row[3])
        if len(batch) == BATCH or literal_bytes >= BATCH_LITERAL_BYTES:
            yield batch
            batch, literal_bytes = [], 0
    if batch:
        yield batch


def resolve_batch(rows, formulas):
    from collections import Counter
    import resource
    import time

    started = time.process_time()
    outcomes = {lane: Counter() for lane in ("native", "pending")}
    diagnostics = {lane: Counter() for lane in outcomes}
    eligible = Counter()
    output = bytearray()
    literal_is_tsv = re.compile(rb"[!-~]+").fullmatch
    for ordinal, lane, declared, literal in rows:
        tally, notes = outcomes[lane], diagnostics[lane]
        if literal_is_tsv(literal) is None:
            tally["non_tsv_literal"] += 1
            continue
        formula, status, components, isotopic = reference_formula(literal.decode("ascii"))
        notes["rdkit_calls"] += 1
        notes["multi_component"] += components > 1
        notes["explicit_isotope"] += isotopic
        notes["neutral_proposed_formula"] += status == "neutral" and formula in formulas
        disagreement = lane == "native" and status == "neutral" and formula != declared
        notes["native_formula_disagreement"] += disagreement
        if status != "neutral":
            tally[status] += 1
        elif components != 1:
            tally["multi_component"] += 1
        elif isotopic:
            tally["explicit_isotope"] += 1
        elif formula not in formulas:
            tally["unproposed_formula"] += 1
        else:
            tally["accepted"] += 1
            notes["native_reassigned_in_shard"] += disagreement
            eligible[formula] += 1
            output.extend(str(ordinal).encode("ascii") + b"\t" + formula.encode("ascii") + b"\t" + literal + b"\n")
    return (bytes(output), outcomes, diagnostics, eligible, time.process_time() - started,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def resolve(out, pins, expected, workers, partition_index, partition_count, output_cap):
    from collections import Counter, deque
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import closing
    import gzip
    import multiprocessing as mp
    import os
    import time

    capture = checked(mounted(pins["capture_ref"].split("/")[1], CAPTURE_SEAL), pins["capture_seal_sha256"])
    capture_geometry(capture, pins, expected)
    namespace = pins["capture_ref"].split("/")[1]
    native_path, pending_path = (mounted(namespace, name) for name in (NATIVE, PENDING))
    total = capture["native_target_rows"] + capture["pending_rows"]
    start = total * partition_index // partition_count
    stop = total * (partition_index + 1) // partition_count
    target_formulas = frozenset(capture["formulas"])
    formulas = {f.encode("ascii"): f for f in target_formulas}
    reports = {lane: {} for lane in ("native", "pending")}
    outcomes = {lane: Counter() for lane in reports}
    diagnostics = {lane: Counter() for lane in reports}
    eligible, progress = Counter(), {}
    worker_count = min(workers, len(os.sched_getaffinity(0)))
    start_time = time.monotonic()
    baseline = dict(input=pins, corpus_sha256=CORPUS_SHA, capture_rows=total, partition_index=partition_index,
                    partition_count=partition_count, input_interval=[start, stop], policy=POLICY,
                    input_interval_total_rows=stop-start, batch_size=BATCH, batch_literal_bytes=BATCH_LITERAL_BYTES, workers=worker_count,
                    output_cap_bytes=output_cap, attribution=capture["attribution"])
    raw_digest = sha256(HEADER)
    done = 0
    worker_seconds = peak_worker_kib = 0
    output_path = out / OUTPUT
    partial = output_path.with_suffix(".gz.partial")
    try:
        with (closing(lane_rows(native_path, "native", capture["lanes"]["native"], formulas, reports["native"])) as native,
              closing(lane_rows(pending_path, "pending", capture["lanes"]["pending"], formulas, reports["pending"])) as pending,
              partial.open("wb") as raw):
            writer = LimitedBytes(raw, partial, output_cap)
            with (gzip.GzipFile(filename="", fileobj=writer, mode="wb", compresslevel=1, mtime=0) as compressed,
                  ProcessPoolExecutor(worker_count, mp_context=mp.get_context("spawn"), initializer=init_worker) as pool):
                compressed.write(HEADER)
                batches = bounded_batches(selected_rows(native, pending, start, stop, total, progress))
                pending_jobs = deque()

                def fill():
                    while len(pending_jobs) < worker_count + 1:
                        batch = next(batches, None)
                        if batch is None:
                            return
                        pending_jobs.append((len(batch), pool.submit(resolve_batch, batch, target_formulas)))

                next_log = 1_000_000
                fill()
                while pending_jobs:
                    size, job = pending_jobs.popleft()
                    block, counts, audit, hist, cpu, rss = job.result()
                    compressed.write(block)
                    raw_digest.update(block)
                    eligible.update(hist)
                    for lane in reports:
                        outcomes[lane].update(counts[lane])
                        diagnostics[lane].update(audit[lane])
                    done += size
                    worker_seconds += cpu
                    peak_worker_kib = max(peak_worker_kib, rss)
                    if done >= next_log:
                        print(f"Resolved {done:,} / {stop-start:,} captured records", flush=True)
                        next_log = (done // 1_000_000 + 1) * 1_000_000
                    fill()
        native_hist = reports["native"]["declared_formula_histogram"]
        if (progress.get("whole_input_rows") != total or done != stop - start
                or sum(sum(values.values()) for values in outcomes.values()) != done
                or sum(eligible.values()) != sum(x["accepted"] for x in outcomes.values())
                or any(native_hist.get(f, 0) != n for f, n in capture["native_formula_matches"].items())
                or partial.stat().st_size != writer.size):
            raise ValueError("Resolution, formula histogram or output persistence lost records")
        partial.replace(output_path)
    except OutputLimit as error:
        emit(out / SEAL, dict(baseline, status="cap_exceeded", output_complete=False, processed_rows=done,
                              detail=str(error), seconds=time.monotonic() - start_time))
        return
    finally:
        partial.unlink(missing_ok=True)
    disagreements = diagnostics["native"]["native_formula_disagreement"]
    reassigned = diagnostics["native"]["native_reassigned_in_shard"]
    outside_shard = outcomes["native"]["unproposed_formula"]
    native_formula_disposition = dict(reassigned_within_shard=reassigned, eligible_outside_shard=outside_shard,
                                      other_reported_disagreements=disagreements - reassigned - outside_shard)
    emit(out / SEAL, dict(baseline, status="resolved" if partition_count == 1 else "partition_resolved",
                         output_complete=True, covers_entire_capture_shard=partition_count == 1,
                         physical_capture_verified=True, official_rdkit="2026.03.3",
                         processed_rows=done, verified_inputs=reports, ordinal_coverage=progress, path=OUTPUT,
                         sha256=writer.digest.hexdigest(), raw_tsv_sha256=raw_digest.hexdigest(),
                         compressed_bytes=writer.size, output_rows=sum(eligible.values()),
                         resolved_formula_matches={f: eligible[f] for f in sorted(capture["formulas"])},
                         outcomes={lane: dict(counts) for lane, counts in outcomes.items()},
                         diagnostics={lane: dict(counts) for lane, counts in diagnostics.items()},
                         native_formula_disagreements=disagreements, native_formula_disposition=native_formula_disposition,
                         worker_cpu_seconds=worker_seconds,
                         max_single_worker_peak_rss_kib=peak_worker_kib,
                         seconds=time.monotonic()-start_time))
    print(f"Verified both lanes, resolved {done:,} rows and retained {sum(eligible.values()):,}", flush=True)


def build(out, capture_ref, capture_seal, workers, partition_index, partition_count, output_cap):
    from real_trace_build import functions

    ref = re.fullmatch(r"[\w-]+/enveda-075-los-full-formula-(\d{3})-(\d{3})/[1-9]\d*", capture_ref)
    if not ref or not re.fullmatch(r"[0-9a-f]{64}", capture_seal):
        raise ValueError("Supply an exact capture version and its seal SHA-256")
    shard_count, shard_index = map(int, ref.groups())
    if not (1 <= shard_count <= 334 and 0 <= shard_index < shard_count and 1 <= workers <= 3
            and 1 <= partition_count <= 999 and 0 <= partition_index < partition_count and 0 < output_cap <= OUTPUT_CAP):
        raise ValueError("Invalid shard, processing interval, worker count or storage budget")
    refs = ROOT / "data/references"

    def read(stem):
        return json.loads((refs / f"075-{stem}-2026-11-28.json").read_bytes())

    prefix = read("e180-los-exact-formula-th-prefix")
    proposal = read("e180-los-blind-formula-prefix")
    full = read("e180-los-membership")
    release = read("e180-open-structure-catalogs")["lots_of_smiles"]
    replay, complete = prefix["result"], full["result"]
    proposal_pin = proposal["proposal_seal_sha256"]
    if (prefix["status"] != "MEASURED" or replay["proposal_seal_sha256"] != proposal_pin
            or not replay["explicit_tetrahedral_classes"] or replay["rdkit_sample_discordance"]
            or not replay["slow_exact"] or full["status"] != "AUDITED" or complete["corpus_sha256"] != CORPUS_SHA
            or complete["rows"] != CORPUS_ROWS or proposal["proposal_status"] != "COMPLETE"
            or release["mirror_revision"] != REVISION or release["compressed_sha256"] != CORPUS_SHA):
        raise ValueError("Require the measured frozen proposal and whole source release")
    counts = replay["native_formula_matches"]
    if len(counts) != 334:
        raise ValueError("The frozen proposal count differs")
    weights = {f: n + replay["slow_exact"]["formula_matches"].get(f, 0) for f, n in counts.items()}
    assignment, _ = partition(counts, weights, shard_count)
    pins = dict(capture_ref=capture_ref, capture_seal_sha256=capture_seal, proposal_seal_sha256=proposal_pin,
                proposal_sha256=proposal["proposal_seal"]["proposal_sha256"], shard_count=shard_count,
                shard_index=shard_index, assignment_sha256=sha256(json.dumps(assignment, separators=(",", ":")).encode()).hexdigest())
    expected = dict(formulas=assignment[shard_index], decoded_bytes=complete["decoded_bytes"],
                    compressed_bytes=complete["compressed_bytes"], source_parts=sorted(x["file"] for x in release["parts"]))
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    names = ("CAPTURE_SEAL", "NATIVE", "PENDING", "OUTPUT", "SEAL", "WORKING_RESERVE", "HEADER", "PENDING_HEADER",
             "BUFFER_BYTES", "MAX_ROW_BYTES", "BATCH", "BATCH_LITERAL_BYTES", "POLICY", "CORPUS_SHA", "CORPUS_ROWS", "REVISION")
    definitions = "\n".join(f"{name}={globals()[name]!r}" for name in names)
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit", "hill"])
    methods = (OutputLimit, LimitedBytes, DigestReader, capture_geometry, lane_rows, selected_rows, init_worker,
               reference_formula, bounded_batches, resolve_batch, resolve)
    code = "\n\n".join((
        "import io,json,os,re,subprocess,sys\nfrom functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input');out=Path('/kaggle/working')\n"
        "for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'",
        definitions, helpers, *(getsource(method) for method in methods),
        f"if __name__ == '__main__':\n"
        f"{indent(common['METRIC_BOOTSTRAP'].strip(), '    ')}\n"
        f"    resolve(out,{pins!r},{expected!r},{workers},{partition_index},{partition_count},{output_cap})\n",
    ))
    slug = f"{SLUG}-{shard_count:03d}-{shard_index:03d}-{partition_count:03d}-{partition_index:03d}"
    compile(code, slug, "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(code)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                    kernel_sources=[capture_ref], dataset_sources=[common["WHEEL"]], competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), capture_ref=capture_ref, shard_index=shard_index,
                shard_count=shard_count, partition_index=partition_index, partition_count=partition_count)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--capture-ref", required=True)
    cli.add_argument("--capture-seal", required=True)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--partition-index", type=int, default=0)
    cli.add_argument("--partition-count", type=int, default=1)
    cli.add_argument("--output-cap", type=int, default=OUTPUT_CAP)
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
