"""Capture blind E18057 formula candidates from the pinned PubChem CID/SMILES table."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import los_exact_formula_probe as exact
import los_full_formula_capture as capture
from los_prefix_formula_candidates import replace_once
from los_pubchem_origin_witness import BASE, SMILES_ARCHIVE, archive_chunks, snapshot


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
SLUG = "enveda-075-pubchem-e18057-direct-capture"
OFFLINE_SLUG = "enveda-075-pubchem-e18057-offline-capture"
REVISION = "2026-11-28T13:56:38Z"
LAST_MODIFIED = "Sat, 28 Nov 2026 13:56:38 GMT"
CORPUS_SHA = "e55738f8730035e824d46e627ba987ea4f7d43fdaf8ed40eacadd4142244205a"
CORPUS_ROWS = 125_069_300
COMPRESSED_BYTES = 1_491_082_107
DECODED_BYTES = 8_895_979_477
MAX_CID = 179_457_766
ORDERED_CID_SHA = "164209eaf7e053ed3ceded1593a877f202f33f23ef84aa4479323b8490455a81"
NATIVE_CAP = 4_000_000_000
PENDING_CAP = 3_000_000_000
ATTRIBUTION = "PubChem Compound, U.S. National Library of Medicine"
POLICY = (
    "Scan the complete pinned CID-SMILES gzip from PubChem. In the two candidate TSV lanes, "
    "source_ordinal is the original PubChem CID. Candidate order follows the input. "
    "Complete formula matches and ambiguous heavy-composition records enter separate "
    "uncapped lanes. Both lanes require strict RDKit qualification before ranking. No labels, "
    "retrospective witness identities or CID lookup targets enter the scan."
)


def pubchem_scanner(source):
    source = capture.extend_scanner(source)
    changes = (
        ("#include <queue>", "#include <queue>\n#include <charconv>"),
        ("    constexpr size_t block_size", "    uint64_t first_cid = 0, cid = 0;\n    constexpr size_t block_size"),
        ("            const std::string_view line(p, static_cast<size_t>(newline - p));",
         """            const auto separator = static_cast<const char *>(
                std::memchr(p, '\\t', static_cast<size_t>(newline - p)));
            if (!separator || separator == p || separator + 1 == newline || *p == '0' ||
                std::memchr(separator + 1, '\\t', static_cast<size_t>(newline - separator - 1))) {
                throw std::runtime_error("Malformed PubChem CID/SMILES row");
            }
            uint64_t current_cid = 0;
            const auto parsed_cid = std::from_chars(p, separator, current_cid);
            if (parsed_cid.ec != std::errc() || parsed_cid.ptr != separator || current_cid <= cid) {
                throw std::runtime_error("Invalid or unordered PubChem CID");
            }
            cid = current_cid;
            if (!first_cid) first_cid = cid;
            const std::string_view line(separator + 1, static_cast<size_t>(newline - separator - 1));"""),
        ("native << rows <<", "native << cid <<"),
        ('    std::cout << "stream\\t"', '    std::cout << "cid_range\\t" << first_cid << \'\\t\' << cid << \'\\n\';\n'
                                     '    std::cout << "stream\\t"'),
    )
    for old, new in changes:
        source = replace_once(source, old, new)
    if source.count("slow << rows <<") != 2:
        raise ValueError("The pinned parser no longer has its expected pending writes")
    return source.replace("slow << rows <<", "slow << cid <<")


def capture_pubchem(tmp, out, pin, native_cap, pending_cap):
    import multiprocessing as mp
    import os

    import requests

    started = time.monotonic()
    proposal, formulas, compositions, assignment, weights = proposal_formulas(pin, 0, 1)
    targets = tmp / "formulas.tsv"
    with targets.open("w", encoding="ascii") as handle:
        for formula in sorted(formulas, key=lambda item: (compositions[item], item)):
            hydrogens = re.search(r"H([1-9][0-9]*)?", formula)
            count = int(hydrogens[1] or 1) if hydrogens else 0
            handle.write(f"{compositions[formula]}\t{count}\t{formula}\n")

    scanner = tmp / "los_pubchem_scan.cpp"
    binary = tmp / "los_pubchem_scan"
    subprocess.run(["c++", "-O3", "-std=c++17", "-DLOS_EXPLICIT_TETRAHEDRAL=1", str(scanner), "-o", str(binary)],
                   check=True, timeout=180)
    archive_path = out / SMILES_ARCHIVE
    archive_partial = out / (SMILES_ARCHIVE + ".partial")
    paths = {
        "native": (tmp / "native.fifo", out / (NATIVE + ".partial"), tmp / "native.json", native_cap,
                   b"source_ordinal\tformula\tsmiles\n"),
        "pending": (tmp / "pending.fifo", out / (PENDING + ".partial"), tmp / "pending.json", pending_cap,
                    b"source_ordinal\tsmiles\n"),
    }
    frozen = dict(revision=REVISION, catalog="PubChem Compound", file=SMILES_ARCHIVE,
                  expected_rows=CORPUS_ROWS, expected_sha256=CORPUS_SHA, max_cid=MAX_CID, source_id="CID")
    baseline = dict(proposal_seal_sha256=pin, proposal_sha256=proposal["proposal_sha256"],
                    shard_index=0, shard_count=1, assignment_sha256=assignment, shard_formula_count=len(formulas),
                    prefix_balance_counts=weights, formulas=formulas, frozen_source=frozen, policy=POLICY,
                    attribution=ATTRIBUTION, scanner_sha256=digest(scanner))
    stream = {}
    total = 0
    writers = []
    decoder = scan = None
    failure = None
    with ((tmp / "gzip.log").open("wb+") as gzip_log, (tmp / "scan.log").open("wb+") as scan_log,
          (tmp / "scan.tsv").open("w+") as scan_output):
        try:
            for spec in paths.values():
                os.mkfifo(spec[0])
                process = mp.get_context("fork").Process(target=compress_lane, args=spec)
                process.start()
                writers.append(process)
            decoder = subprocess.Popen(["gzip", "-dc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=gzip_log)
            command = [str(binary), str(targets), str(tmp / "diagnostics.tsv"),
                       str(paths["pending"][0]), str(paths["native"][0])]
            try:
                scan = subprocess.Popen(command, stdin=decoder.stdout, stdout=scan_output, stderr=scan_log)
            finally:
                decoder.stdout.close()
            with requests.Session() as session:
                meta = snapshot(session, SMILES_ARCHIVE)
                if meta["compressed_bytes"] != COMPRESSED_BYTES or meta["last_modified"] != LAST_MODIFIED:
                    raise ValueError("The currently published PubChem archive is not the sealed snapshot")
                with (closing(archive_chunks(session, SMILES_ARCHIVE, meta, stream)) as chunks,
                      archive_partial.open("xb") as archive_file):
                    archive_writer = LimitedBytes(archive_file, archive_partial, COMPRESSED_BYTES)
                    for block in chunks:
                        archive_writer.write(block)
                        written = decoder.stdin.write(block)
                        if written != len(block):
                            raise OSError("Short write into the gzip input")
                        total += written
                        if total % (256 << 20) < written:
                            print(f"Received {total:,} compressed bytes", flush=True)
            decoder.stdin.close()
            if decoder.wait(timeout=900) or scan.wait(timeout=900):
                raise RuntimeError("The verified gzip reader or native PubChem scanner failed")
        except Exception as error:
            failure = error
        finally:
            for process in (scan, decoder):
                if process is not None and process.poll() is None:
                    process.kill()
                    process.wait()
            if decoder is not None and not decoder.stdin.closed:
                try:
                    decoder.stdin.close()
                except BrokenPipeError:
                    pass
            for process in writers:
                process.join(timeout=30)
                if process.is_alive():
                    process.kill()
                    process.join()
        gzip_log.seek(0)
        scan_log.seek(0)
        diagnostics = " ".join(log.read().decode(errors="replace")[-500:] for log in (gzip_log, scan_log))
        scan_output.seek(0)
        recorded = scan_output.read().splitlines()

    lanes = {name: json.loads(spec[2].read_bytes()) if spec[2].exists() else {"status": "missing"}
             for name, spec in paths.items()}
    if any(item["status"] == "cap_exceeded" for item in lanes.values()):
        emit(out / SEAL, dict(baseline, status="cap_exceeded", catalog_verified=False, output_complete=False,
                             lanes=lanes, compressed_bytes_verified=total, seconds=time.monotonic() - started))
        return
    if failure is not None or any(process.exitcode != 0 for process in writers):
        raise RuntimeError(f"PubChem capture failed: {failure or 'candidate writer failed'} {diagnostics}") from failure
    if (stream.get("compressed_sha256") != CORPUS_SHA or total != COMPRESSED_BYTES
            or len(recorded) < 2 or recorded[-2].split("\t") != ["cid_range", "1", str(MAX_CID)]):
        raise ValueError("Archive SHA-256, full byte count, or ordered CID bounds differ")
    if (archive_writer.size != total or archive_partial.stat().st_size != total
            or archive_writer.digest.hexdigest() != CORPUS_SHA):
        raise ValueError("The saved PubChem archive differs from the frozen stream")
    counters = parse_scan([*recorded[:-2], recorded[-1]], DECODED_BYTES, formulas, compositions)
    for lane, filename, count in (("native", NATIVE, "native_target_rows"), ("pending", PENDING, "pending_rows")):
        partial = paths[lane][1]
        receipt = lanes[lane]
        if (receipt["status"] != "finished" or receipt["rows"] != counters[count]
                or partial.stat().st_size != receipt["bytes"]):
            raise ValueError(f"Persisted {lane} lane differs from the scanner and compressed receipt")
        receipt["path"] = filename
    for lane, receipt in lanes.items():
        paths[lane][1].replace(out / receipt["path"])
    archive_partial.replace(archive_path)
    emit(out / SEAL, dict(baseline, **counters, status="capture_sealed", catalog_verified=True, output_complete=True,
                         formula_resolution_complete=counters["pending_rows"] == 0, lanes=lanes,
                         caps=dict(native=native_cap, pending=pending_cap, archive=COMPRESSED_BYTES, reserve=WORKING_RESERVE),
                         source_parts_verified=[SMILES_ARCHIVE], compressed_bytes=total, corpus_sha256=CORPUS_SHA,
                         archive_artifact=dict(path=archive_path.name, bytes=total, sha256=CORPUS_SHA),
                         source=dict(meta, **stream, gzip_eof_verified=True, strict_cid_order=True, first_cid=1,
                                     last_cid=MAX_CID, expected_ordered_cid_sha256=ORDERED_CID_SHA),
                         seconds=time.monotonic() - started))
    print(json.dumps(dict(rows=counters["rows"], native=counters["native_target_rows"], pending=counters["pending_rows"])),
          flush=True)


def mounted_snapshot():
    seal_path = mounted(SNAPSHOT_REF.split("/")[1], SEAL)
    seal = checked(seal_path, SNAPSHOT_SEAL)
    artifact = dict(path=SMILES_ARCHIVE, bytes=COMPRESSED_BYTES, sha256=CORPUS_SHA)
    if (seal.get("status") != "capture_sealed" or seal.get("catalog_verified") is not True
            or seal.get("output_complete") is not True or seal.get("archive_artifact") != artifact
            or seal.get("corpus_sha256") != CORPUS_SHA or seal.get("compressed_bytes") != COMPRESSED_BYTES):
        raise ValueError("The pinned capture seal does not bind the full PubChem archive")
    source = seal["source"]
    if (source["url"] != BASE + SMILES_ARCHIVE or source["last_modified"] != LAST_MODIFIED
            or source["compressed_bytes"] != COMPRESSED_BYTES or source["compressed_sha256"] != CORPUS_SHA
            or not source["gzip_eof_verified"] or not source["strict_cid_order"]
            or (source["first_cid"], source["last_cid"]) != (1, MAX_CID)
            or source["expected_ordered_cid_sha256"] != ORDERED_CID_SHA):
        raise ValueError("The mounted archive receipt describes a different PubChem snapshot")
    archive = seal_path.with_name(SMILES_ARCHIVE)
    if archive.stat().st_size != COMPRESSED_BYTES:
        raise ValueError("Mounted PubChem archive size differs from the pinned capture")
    meta = {name: source[name] for name in ("url", "compressed_bytes", "last_modified", "etag", "accept_ranges")}
    return archive, meta


def mounted_archive_chunks(archive, result):
    checksum = sha256()
    size = 0
    while block := archive.read(1 << 20):
        size += len(block)
        if size > COMPRESSED_BYTES:
            raise ValueError("Extra compressed bytes in the mounted PubChem archive")
        checksum.update(block)
        yield block
    if size != COMPRESSED_BYTES or checksum.hexdigest() != CORPUS_SHA:
        raise ValueError("Mounted PubChem archive does not match its sealed size and SHA-256")
    result.update(compressed_sha256=checksum.hexdigest(), get_requests=0)


def offline_capture_source():
    # Keep the online package bytes and reuse its FIFO scan and lane validation.
    source = getsource(capture_pubchem)
    swaps = (
        ("    import requests\n\n", ""),
        ("    archive_path = out / SMILES_ARCHIVE\n    archive_partial = out / (SMILES_ARCHIVE + \".partial\")\n", ""),
        ('''            with requests.Session() as session:
                meta = snapshot(session, SMILES_ARCHIVE)
                if meta["compressed_bytes"] != COMPRESSED_BYTES or meta["last_modified"] != LAST_MODIFIED:
                    raise ValueError("The currently published PubChem archive is not the sealed snapshot")
                with (closing(archive_chunks(session, SMILES_ARCHIVE, meta, stream)) as chunks,
                      archive_partial.open("xb") as archive_file):
                    archive_writer = LimitedBytes(archive_file, archive_partial, COMPRESSED_BYTES)
''', '''            archive, meta = mounted_snapshot()
            with archive.open("rb") as archive_file:
                with closing(mounted_archive_chunks(archive_file, stream)) as chunks:
'''),
        ("                        archive_writer.write(block)\n", ""),
        ('''    if (archive_writer.size != total or archive_partial.stat().st_size != total
            or archive_writer.digest.hexdigest() != CORPUS_SHA):
        raise ValueError("The saved PubChem archive differs from the frozen stream")
''', ""),
        ("    archive_partial.replace(archive_path)\n", ""),
        ("pending=pending_cap, archive=COMPRESSED_BYTES, reserve=WORKING_RESERVE",
         "pending=pending_cap, reserve=WORKING_RESERVE"),
        ("archive_artifact=dict(path=archive_path.name, bytes=total, sha256=CORPUS_SHA),",
         "archive_input=dict(ref=SNAPSHOT_REF, seal_sha256=SNAPSHOT_SEAL,\n"
         "                                            path=SMILES_ARCHIVE, bytes=total, sha256=CORPUS_SHA),"),
    )
    for online, offline in swaps:
        source = replace_once(source, online, offline)
    return source


def build(out, native_cap=NATIVE_CAP, pending_cap=PENDING_CAP, snapshot_ref=None, snapshot_seal=None):
    from real_trace_build import functions

    if not (0 < native_cap <= NATIVE_CAP and 0 < pending_cap <= PENDING_CAP):
        raise ValueError("Candidate lane caps exceed the fixed storage budget")
    offline = snapshot_ref is not None or snapshot_seal is not None
    if offline and (not re.fullmatch(rf"{OWNER}/{SLUG}/[1-9][0-9]*", snapshot_ref or "")
                    or not re.fullmatch(r"[0-9a-f]{64}", snapshot_seal or "")):
        raise ValueError("Provide both the exact PubChem capture version and its seal SHA-256")
    refs = ROOT / "data/references"
    proposals = json.loads((refs / "075-e180-los-blind-formula-prefix-2026-11-28.json").read_bytes())
    prefix = json.loads((refs / "075-e180-los-exact-formula-th-prefix-2026-11-28.json").read_bytes())
    observed = prefix["result"]
    pin = proposals["proposal_seal_sha256"]
    if (prefix["status"] != "MEASURED" or observed["proposal_seal_sha256"] != pin
            or not observed["explicit_tetrahedral_classes"] or not observed["slow_exact"]
            or observed["rdkit_sample_discordance"] or proposals["proposal_status"] != "COMPLETE"
            or not proposals["proposal"].startswith(f"{OWNER}/{exact.PROPOSAL_SLUG}/")):
        raise ValueError("Require the frozen anonymous proposal and previously measured exact parser")
    weights = {f: n + observed["slow_exact"]["formula_matches"].get(f, 0)
               for f, n in observed["native_formula_matches"].items()}
    lexer = (HERE / "los_blind_formula_scan.cpp").read_bytes()
    scanner = (HERE / "los_exact_formula_scan.cpp").read_bytes()
    if (sha256(lexer).hexdigest(), sha256(scanner).hexdigest()) != (observed["heavy_lexer_sha256"], observed["scanner_sha256"]):
        raise ValueError("Pinned parser source differs from the previous measurement")
    overlay = pubchem_scanner(scanner.decode()).encode()
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    packed = {name: common["pack"](data) for name, data in (("los_blind_formula_scan.cpp", lexer),
                                                            ("los_pubchem_scan.cpp", overlay))}
    settings = {name: globals()[name] for name in (
        "BASE", "SMILES_ARCHIVE", "REVISION", "LAST_MODIFIED", "CORPUS_SHA", "CORPUS_ROWS", "COMPRESSED_BYTES",
        "DECODED_BYTES", "MAX_CID", "ORDERED_CID_SHA", "ATTRIBUTION", "POLICY")}
    settings.update({name: getattr(exact, name) for name in ("ARMS", "CASES", "E180_PINS", "PROPOSAL_FILE", "PROPOSAL_SEAL",
                                                            "PROPOSAL_SLUG", "SPECTRA", "EXACT_BINS", "HEAVY_BINS")})
    settings.update({name: getattr(capture, name) for name in ("NATIVE", "PENDING", "SEAL", "WORKING_RESERVE")})
    settings["PREFIX_WEIGHTS"] = weights
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit", "hill"])
    readers = (archive_chunks, snapshot)
    scan_source = getsource(capture_pubchem)
    cleanup = "NATIVE,PENDING,SMILES_ARCHIVE"
    slug = SLUG
    mounts = [proposals["proposal"]]
    artifacts = [capture.NATIVE, capture.PENDING, capture.SEAL]
    if offline:
        settings.update(SNAPSHOT_REF=snapshot_ref, SNAPSHOT_SEAL=snapshot_seal)
        readers = (mounted_snapshot, mounted_archive_chunks)
        scan_source = offline_capture_source()
        cleanup = "NATIVE,PENDING"
        slug = OFFLINE_SLUG
        mounts.append(snapshot_ref)
    else:
        artifacts.append(SMILES_ARCHIVE)
    methods = (*readers, exact.heavy, capture.OutputLimit, capture.LimitedBytes, capture.compress_lane,
               capture.partition, capture.proposal_formulas, capture.parse_scan)
    runtime = "\n\n".join((
        "import base64,json,re,subprocess,tempfile,time,zlib\nfrom contextlib import closing\nfrom hashlib import sha256\n"
        "from functools import lru_cache\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input');out=Path('/kaggle/working')",
        "\n".join(f"{key}={value!r}" for key, value in settings.items()),
        helpers, *(getsource(method) for method in methods), scan_source,
        f"""with tempfile.TemporaryDirectory(prefix='pubchem-direct-capture-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packed!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=pin:
            raise ValueError(name)
        (tmp/name).write_bytes(data)
    try:
        capture_pubchem(tmp,out,{pin!r},{native_cap},{pending_cap})
    finally:
        for name in ({cleanup}):
            (out/(name+'.partial')).unlink(missing_ok=True)
""",
    ))
    compile(runtime, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(runtime)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=not offline, docker_image=common["IMAGE"],
                    dataset_sources=[], competition_sources=[], kernel_sources=mounts)
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), scanner_sha256=sha256(overlay).hexdigest(),
                mounts=mounts, source_sha256=CORPUS_SHA, artifacts=artifacts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native-cap", type=int, default=NATIVE_CAP)
    parser.add_argument("--pending-cap", type=int, default=PENDING_CAP)
    parser.add_argument("--snapshot-ref")
    parser.add_argument("--snapshot-seal")
    print(json.dumps(build(**vars(parser.parse_args()))))
