"""Capture a formula shard from the verified full LOTS stream without reading labels."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

import los_exact_formula_probe as exact
from los_membership import send_part
from los_prefix_formula_candidates import replace_once
from los_prefix_probe import CORPUS_ROWS, CORPUS_SHA, OWNER, REPOSITORY, REVISION


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "enveda-075-los-full-formula"
NATIVE = "los_full_formula_candidates.tsv.gz"
PENDING = "los_full_formula_pending.tsv.gz"
SEAL = "los_full_formula_capture_seal.json"
NATIVE_CAP = 16_000_000_000
PENDING_CAP = 2_000_000_000
WORKING_RESERVE = 1_000_000_000
POLICY = (
    "Verify all published compressed parts and the complete decoded source. The sorted original row ordinal is "
    "the source identity. Native rows record every supported complete-formula match in the selected shard. "
    "Pending rows preserve original literals from ambiguous cases without assigning a formula. They may overlap "
    "between shards whose formulas share a heavy composition. Candidate TSV is provisional until RDKit validates "
    "the formula, molecular validity, component count, and isotope eligibility. No candidate cap or rank filter "
    "is applied. A storage cap yields a failure receipt and no candidate shard. No labels enter this scan."
)


class OutputLimit(RuntimeError):
    pass


class LimitedBytes:
    def __init__(self, stream, path, limit):
        self.stream = stream
        self.path = path
        self.limit = limit
        self.size = 0
        self.minimum_free = None
        self.next_free_check = 0
        self.digest = sha256()

    def write(self, data):
        import shutil

        wanted = self.size + len(data)
        if wanted > self.limit:
            raise OutputLimit(f"Compressed stream attempted {wanted} bytes under a {self.limit}-byte cap")
        if wanted >= self.next_free_check:
            free = shutil.disk_usage(self.path.parent).free
            self.minimum_free = free if self.minimum_free is None else min(self.minimum_free, free)
            if free < WORKING_RESERVE + len(data):
                raise OutputLimit(f"Only {free} bytes free before writing {len(data)} bytes")
            self.next_free_check = wanted + (8 << 20)
        written = self.stream.write(data)
        if written != len(data):
            raise OSError("Incomplete compressed output write")
        self.size = wanted
        self.digest.update(data)
        return written

    def flush(self):
        self.stream.flush()


def compress_lane(fifo, path, report, limit, header):
    import gzip
    import time

    started = time.monotonic()
    writer = None
    rows = 0
    raw = sha256(header)
    try:
        with fifo.open("rb") as source, path.open("wb") as target:
            writer = LimitedBytes(target, path, limit)
            with gzip.GzipFile(filename="", fileobj=writer, mode="wb", compresslevel=1, mtime=0) as compressed:
                compressed.write(header)
                while block := source.read(1 << 20):
                    raw.update(block)
                    rows += block.count(b"\n")
                    compressed.write(block)
        emit(report, dict(status="finished", rows=rows, bytes=writer.size, sha256=writer.digest.hexdigest(),
                          raw_tsv_sha256=raw.hexdigest(), minimum_free_bytes=writer.minimum_free,
                          seconds=time.monotonic() - started, level=1))
    except Exception as error:
        emit(report, dict(status="cap_exceeded" if isinstance(error, OutputLimit) else "error",
                          detail=str(error)[:500], compressed_bytes_written=writer.size if writer else 0,
                          rows_read_before_stop=rows, limit_bytes=limit, seconds=time.monotonic() - started))
        raise


def partition(formulas, weights, count):
    """Balance by byte-prefix counts, using chemistry-blind deterministic ties."""
    shards = [[] for _ in range(count)]
    totals = [0] * count
    for f in sorted(formulas, key=lambda formula: (-weights.get(formula, 0), formula)):
        i = min(range(count), key=lambda idx: (totals[idx], len(shards[idx]), idx))
        shards[i].append(f)
        totals[i] += weights.get(f, 0)
    return [sorted(items) for items in shards], totals


def proposal_formulas(pin, shard_index, shard_count):
    root = mounted(PROPOSAL_SLUG, PROPOSAL_SEAL)
    seal = checked(root, pin)
    payload = checked(root.with_name(PROPOSAL_FILE), seal["proposal_sha256"])
    roster = payload["per_query"]
    if (seal["status"] != "sealed" or seal["inputs"] != E180_PINS
            or (seal["cases"], seal["spectra"]) != (CASES, SPECTRA) or len(roster) != CASES
            or any(row.keys() != set(ARMS) or any(len(items) > 5 for items in row.values()) for row in roster.values())):
        raise ValueError("The mounted anonymous proposals differ from their frozen scope")
    formulas = {f for row in roster.values() for arm in row.values() for f in arm}
    compositions = {f: heavy(f) for f in formulas}
    if (compositions != payload["formula_to_heavy"] or formulas != PREFIX_WEIGHTS.keys()
            or len(formulas) != seal["distinct_formulas"] or any(hill(f) != f for f in formulas)):
        raise ValueError("Frozen proposals and previously measured formula space differ")
    assignment, weights = partition(formulas, PREFIX_WEIGHTS, shard_count)
    selected = assignment[shard_index]
    if not selected or sorted(f for part in assignment for f in part) != sorted(formulas):
        raise ValueError("Formula shard assignment must cover all frozen proposals without overlaps")
    assignment_sha = sha256(json.dumps(assignment, separators=(",", ":")).encode()).hexdigest()
    return seal, selected, {f: compositions[f] for f in selected}, assignment_sha, weights


def parse_scan(lines, expected, formulas, compositions):
    if not lines:
        raise ValueError("Missing native full stream counters")
    stream = lines[-1].split("\t")
    if len(stream) != 11 or stream[0] != "stream":
        raise ValueError("Malformed full Zstandard stream counters")
    rows, decoded, tail, collisions, hits, *bins = map(int, stream[1:])
    if rows != CORPUS_ROWS or decoded != expected or tail or sum(bins) != rows:
        raise ValueError("Decoded corpus differs from the independently verified full release")
    lexical = dict(zip(HEAVY_BINS, bins, strict=True))
    counts, native, heavy_counts, unresolved = {}, {}, {}, {}
    for line in lines[:-1]:
        kind, key, count, *extra = line.split("\t")
        destination = {"formula": counts, "exact": native, "heavy": heavy_counts}[kind]
        if key in destination or len(extra) != (kind == "heavy"):
            raise ValueError("Malformed or duplicate native histogram key")
        destination[key] = int(count)
        if extra:
            unresolved[key] = int(extra[0])
    if (counts.keys() != set(formulas) or native.keys() != set(EXACT_BINS)
            or heavy_counts.keys() != set(compositions.values()) or sum(counts.values()) != hits
            or sum(native.values()) != sum(heavy_counts.values())
            or sum(unresolved.values()) + native["ready"] != sum(heavy_counts.values())
            or any(not 0 <= count <= heavy_counts[k] for k, count in unresolved.items())
            or hits > native["ready"]):
        raise ValueError("Native formula, heavy composition, or slow accounting fails")
    pending = sum(unresolved.values()) + sum(lexical[key] for key in HEAVY_BINS[2:])
    return dict(rows=rows, decoded_bytes=decoded, heavy_hash_collisions=collisions, native_target_rows=hits,
                native_formula_matches=counts, heavy_counts=heavy_counts, pending_rows=pending,
                pending_within_heavy_by_composition=unresolved, heavy_disposition=lexical, native_disposition=native)


def full_capture(tmp, out, pin, shard_index, shard_count, native_cap, pending_cap):
    import multiprocessing as mp
    import os
    import resource
    import shutil
    import time

    import requests

    release, formulas, composition, assignment, weights = proposal_formulas(pin, shard_index, shard_count)
    targets = tmp / "formulas.tsv"
    lines = []
    for formula in sorted(formulas, key=lambda f: (composition[f], f)):
        atoms = dict(re.findall(r"([A-Z][a-z]?)([1-9][0-9]*)?", formula))
        h = int(atoms["H"] or 1) if "H" in atoms else 0
        lines.append(f"{composition[formula]}\t{h}\t{formula}\n")
    targets.write_text("".join(lines), encoding="ascii")
    scanner = tmp / "los_full_formula_scan.cpp"
    binary = tmp / "los_full_formula_scan"
    subprocess.run(["c++", "-O3", "-std=c++17", "-DLOS_EXPLICIT_TETRAHEDRAL=1", str(scanner), "-o", str(binary)],
                   check=True, timeout=180)
    if shutil.which("zstd"):
        decoder = ["zstd", "-d", "-c", "--long=31"]
        decoder_version = subprocess.check_output(["zstd", "--version"], text=True).strip()
    else:
        import zstandard

        decoder = [sys.executable, "-c", "import shutil,sys,zstandard; "
                   "r=zstandard.ZstdDecompressor(max_window_size=2147483648).stream_reader(sys.stdin.buffer); "
                   "shutil.copyfileobj(r,sys.stdout.buffer,1024*1024)"]
        decoder_version = f"python-zstandard {zstandard.__version__}"
    baseline = dict(proposal_seal_sha256=pin, proposal_sha256=release["proposal_sha256"],
                    shard_index=shard_index, shard_count=shard_count, assignment_sha256=assignment,
                    shard_formula_count=len(formulas), prefix_balance_counts=weights, formulas=formulas,
                    frozen_source=dict(revision=REVISION, expected_rows=CORPUS_ROWS, expected_sha256=CORPUS_SHA),
                    decoder=decoder_version, scanner_sha256=digest(scanner), policy=POLICY, attribution=ATTRIBUTION)
    paths = {
        "native": (tmp / "native.fifo", out / (NATIVE + ".partial"), tmp / "native.json", native_cap,
                   b"source_ordinal\tformula\tsmiles\n"),
        "pending": (tmp / "pending.fifo", out / (PENDING + ".partial"), tmp / "pending.json", pending_cap,
                    b"source_ordinal\tsmiles\n"),
    }
    writers = {}
    for name, spec in paths.items():
        os.mkfifo(spec[0])
        writers[name] = mp.get_context("fork").Process(target=compress_lane, args=spec)
        writers[name].start()
    started = time.monotonic()
    compressed = sha256()
    total = 0
    verified_parts = []
    decoder_result = native_result = None
    scan_error = None
    recorded = []
    with (tmp / "decoder.log").open("wb+") as decoder_log, (tmp / "scanner.log").open("wb+") as scanner_log:
        try:
            with requests.Session() as client:
                with subprocess.Popen(decoder, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=decoder_log) as dec:
                    command = [str(binary), str(targets), str(tmp / "diagnostics.tsv"),
                               str(paths["pending"][0]), str(paths["native"][0])]
                    with subprocess.Popen(command, stdin=dec.stdout, stdout=subprocess.PIPE, stderr=scanner_log, text=True) as scan:
                        dec.stdout.close()
                        try:
                            for name, part in sorted(PARTS.items()):
                                total += send_part(client, name, part, dec.stdin, compressed)
                                verified_parts.append(name)
                                print(f"Verified compressed part {name}, cumulative bytes {total}", flush=True)
                        except Exception as error:
                            scan_error = error
                        finally:
                            try:
                                dec.stdin.close()
                            except BrokenPipeError as error:
                                if scan_error is None:
                                    scan_error = error
                        try:
                            recorded = scan.communicate(timeout=900)[0].splitlines()
                            native_result = scan.returncode
                            decoder_result = dec.wait(timeout=900)
                        except subprocess.TimeoutExpired as error:
                            scan.kill()
                            dec.kill()
                            if scan_error is None:
                                scan_error = error
        finally:
            for process in writers.values():
                process.join(timeout=60)
                if process.is_alive():
                    process.kill()
                    process.join()
        lanes = {name: json.loads(spec[2].read_text()) if spec[2].exists() else {"status": "missing"}
                 for name, spec in paths.items()}
        if any(lane["status"] == "cap_exceeded" for lane in lanes.values()):
            for spec in paths.values():
                spec[1].unlink(missing_ok=True)
            emit(out / SEAL, dict(baseline, status="cap_exceeded", catalog_verified=False, output_complete=False,
                                 source_parts_verified=verified_parts, compressed_bytes_verified=total,
                                 lanes=lanes, caps=dict(native=native_cap, pending=pending_cap),
                                 seconds=time.monotonic() - started))
            print("Output cap exceeded. No candidate shard was released.", flush=True)
            return
        if (scan_error is not None or native_result != 0 or decoder_result != 0
                or any(p.exitcode or lanes[name]["status"] != "finished" for name, p in writers.items())):
            for spec in paths.values():
                spec[1].unlink(missing_ok=True)
            decoder_log.seek(0)
            scanner_log.seek(0)
            raise RuntimeError(f"Full source processing failed ({type(scan_error).__name__}); "
                               + decoder_log.read().decode(errors="replace")[-300:] + " "
                               + scanner_log.read().decode(errors="replace")[-300:])
    if (total != FULL_COMPRESSED_BYTES or compressed.hexdigest() != CORPUS_SHA
            or verified_parts != sorted(PARTS)):
        raise ValueError("Compressed source does not match the complete published release")
    counters = parse_scan(recorded, FULL_DECODED_BYTES, formulas, composition)
    if (lanes["native"]["rows"], lanes["pending"]["rows"]) != (counters["native_target_rows"], counters["pending_rows"]):
        raise ValueError("Persisted native and pending counts differ from the scanner")
    outputs = {"native": NATIVE, "pending": PENDING}
    for name, filename in outputs.items():
        path = paths[name][1]
        if path.stat().st_size != lanes[name]["bytes"]:
            raise ValueError("Physical gzip stream size differs from writer receipt")
        path.replace(out / filename)
        lanes[name]["path"] = filename
    emit(out / SEAL, dict(baseline, **counters, status="capture_sealed", catalog_verified=True,
                         output_complete=True, formula_resolution_complete=counters["pending_rows"] == 0,
                         source_parts_verified=verified_parts, compressed_bytes=total, corpus_sha256=CORPUS_SHA,
                         lanes=lanes, caps=dict(native=native_cap, pending=pending_cap, reserve=WORKING_RESERVE),
                         subprocess_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                         seconds=time.monotonic() - started))
    print(json.dumps({"status": "capture_sealed", "rows": counters["rows"],
                      "native": counters["native_target_rows"], "pending": counters["pending_rows"]}), flush=True)


def extend_scanner(source):
    """Add an uncapped FIFO writer to the pinned exact parser; stream caps are in the gzip sinks."""
    changes = (
        ("const char *slow_file) {", "const char *slow_file, const char *native_file) {"),
        ("    if (slow_file) slow.open(slow_file);", "    if (slow_file) slow.open(slow_file);\n"
         "    std::ofstream native(native_file);\n"
         '    if (!native) throw std::runtime_error("Cannot open native output");'),
        ("                ++fit->second.rows;", "                ++fit->second.rows;\n"
         "                native << rows << '\\t' << fit->second.text << '\\t' << line << '\\n';"),
        ("    diagnostics.close();", "    diagnostics.close();\n    native.close();\n"
         '    if (!native) throw std::runtime_error("Cannot finish native output");'),
        ("if (argc != 3 && argc != 4) {", "if (argc != 5) {"),
        (' [unresolved.tsv]\\n";', ' pending.fifo native.fifo\\n";'),
        ("return scan_exact(argv[1], argv[2], argc == 4 ? argv[3] : nullptr);",
         "return scan_exact(argv[1], argv[2], argv[3], argv[4]);"),
    )
    for old, new in changes:
        source = replace_once(source, old, new)
    return source


def build(out, shard_index, shard_count, native_cap=NATIVE_CAP, pending_cap=PENDING_CAP):
    from real_trace_build import functions

    if not (1 <= shard_count <= 334 and 0 <= shard_index < shard_count
            and 0 < native_cap <= NATIVE_CAP and 0 < pending_cap <= PENDING_CAP):
        raise ValueError("Use a valid formula shard and positive caps within the output budget")
    refs = ROOT / "data/references"

    def read(stem):
        return json.loads((refs / f"075-{stem}-2026-11-28.json").read_bytes())

    release = read("e180-open-structure-catalogs")["lots_of_smiles"]
    source = read("e180-los-membership")
    prefix = read("e180-los-exact-formula-th-prefix")
    sample = read("e180-los-prefix-candidates")
    proposals = read("e180-los-blind-formula-prefix")
    existing, replay = source["result"], prefix["result"]
    pin = proposals["proposal_seal_sha256"]
    parts = {row["file"]: {k: row[k] for k in ("bytes", "sha256")} for row in release["parts"]}
    if (release["mirror_revision"] != REVISION or release["compressed_sha256"] != CORPUS_SHA
            or release["rows"] != CORPUS_ROWS or release["license"] != "CC BY 4.0" or len(parts) != 9
            or source["status"] != "AUDITED" or existing["corpus_sha256"] != CORPUS_SHA
            or existing["compressed_bytes"] != sum(row["bytes"] for row in parts.values()) or existing["rows"] != CORPUS_ROWS
            or prefix["status"] != "MEASURED" or replay["proposal_seal_sha256"] != pin
            or not replay["explicit_tetrahedral_classes"] or not replay["slow_exact"]
            or replay["rdkit_sample_discordance"] or proposals["proposal_status"] != "COMPLETE"
            or not proposals["proposal"].startswith(f"{OWNER}/{exact.PROPOSAL_SLUG}/")):
        raise ValueError("The full published stream and measured anonymous prefix must share frozen inputs")
    selected = sorted(replay["native_formula_matches"])
    if len(selected) != 334:
        raise ValueError("The fixed anonymous proposals no longer contain exactly 334 formulas")
    weights = {f: replay["native_formula_matches"][f] + replay["slow_exact"]["formula_matches"].get(f, 0) for f in selected}
    lexer = (HERE / "los_blind_formula_scan.cpp").read_bytes()
    scanner = (HERE / "los_exact_formula_scan.cpp").read_bytes()
    if (sha256(lexer).hexdigest(), sha256(scanner).hexdigest()) != (replay["heavy_lexer_sha256"], replay["scanner_sha256"]):
        raise ValueError("Pinned formula sources differ from their measured versions")
    overlay = extend_scanner(scanner.decode()).encode()
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    files = {"los_blind_formula_scan.cpp": lexer, "los_full_formula_scan.cpp": overlay}
    bundled = {name: common["pack"](payload) for name, payload in files.items()}
    constants = {k: getattr(exact, k) for k in ("ARMS", "CASES", "E180_PINS", "PROPOSAL_FILE", "PROPOSAL_SEAL",
                                                "PROPOSAL_SLUG", "SPECTRA", "EXACT_BINS", "HEAVY_BINS")}
    constants.update(REPOSITORY=REPOSITORY, REVISION=REVISION, CORPUS_SHA=CORPUS_SHA, CORPUS_ROWS=CORPUS_ROWS,
                     FULL_COMPRESSED_BYTES=existing["compressed_bytes"], FULL_DECODED_BYTES=existing["decoded_bytes"],
                     ATTRIBUTION=release["attribution"], PARTS=parts, PREFIX_WEIGHTS=weights, NATIVE=NATIVE,
                     PENDING=PENDING, SEAL=SEAL, POLICY=POLICY, WORKING_RESERVE=WORKING_RESERVE)
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit", "hill"])
    code = "\n\n".join(map(getsource, (exact.heavy, send_part, OutputLimit, LimitedBytes, compress_lane, partition,
                                       proposal_formulas, parse_scan, full_capture)))
    defs = "\n".join(f"{k}={v!r}" for k, v in constants.items())
    action = f"""try:
    full_capture(tmp,out,{pin!r},{shard_index},{shard_count},{native_cap},{pending_cap})
finally:
    (out / (NATIVE + '.partial')).unlink(missing_ok=True)
    (out / (PENDING + '.partial')).unlink(missing_ok=True)"""
    runner = f"""import base64,json,re,subprocess,sys,tempfile,zlib
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{defs}
{helpers}
{code}
with tempfile.TemporaryDirectory(prefix='los-full-formula-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {bundled!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(data)
{indent(action, '    ')}
"""
    slug = f"{SLUG}-{shard_count:03d}-{shard_index:03d}"
    compile(runner, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(runner)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=True, docker_image=common["IMAGE"],
                    kernel_sources=[proposals["proposal"]], dataset_sources=[], competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    _, balanced = partition(selected, weights, shard_count)
    sealed_sample = sample["candidate_seal"]
    row_scale = CORPUS_ROWS / replay["complete_smiles_lines"]
    gzip6_per_row = sealed_sample["compressed_bytes"] / sealed_sample["totals"]["emitted_rows"]
    modeled_rows = round(balanced[shard_index] * row_scale)
    modeled_pending = round(replay["unresolved_rows"] * row_scale)
    prefix_mean_literal = replay["decoded_bytes"] / replay["complete_smiles_lines"]
    # Charge all unresolved rows to each shard in this scenario. A pending TSV adds the ordinal and tab.
    modeled_pending_tsv = round(modeled_pending * (prefix_mean_literal + len(str(CORPUS_ROWS)) + 1))
    modeled_compressed = round(modeled_rows * gzip6_per_row)
    return dict(runtime_sha256=sha256(runner.encode()).hexdigest(), scanner_overlay_sha256=sha256(overlay).hexdigest(),
                shard=shard_index, shard_count=shard_count, source_rows=CORPUS_ROWS,
                source_compressed_bytes=existing["compressed_bytes"], source_decoded_bytes=existing["decoded_bytes"],
                prefix_scan_hours_projection=round(replay["elapsed_seconds"] * row_scale / 3600, 3),
                prefix_density_native_plus_resolved_matches_projection=modeled_rows,
                prefix_density_all_pending_rows_projection=modeled_pending,
                prefix_density_all_pending_uncompressed_tsv_bytes_projection=modeled_pending_tsv,
                prefix_sample_gzip6_bytes_per_row=round(gzip6_per_row, 3),
                prefix_density_sample_compression_bytes_projection=modeled_compressed,
                prefix_density_double_sample_compression_bytes_projection=2 * modeled_compressed,
                runtime_and_storage_scope="Engineering scenario based on the byte-sorted prefix, not a measured full-catalog density or gzip level-1 speed.",
                output_budget_bytes=dict(native=native_cap, pending=pending_cap, free_reserve=WORKING_RESERVE))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--shard-index", type=int, default=0)
    cli.add_argument("--shard-count", type=int, default=1)
    cli.add_argument("--native-cap", type=int, default=NATIVE_CAP)
    cli.add_argument("--pending-cap", type=int, default=PENDING_CAP)
    print(json.dumps(build(**vars(cli.parse_args()))))
