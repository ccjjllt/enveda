"""Measure a mounted formula index against sealed LOTS shortlists."""

import argparse
import csv
import gzip
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from heapq import heappush, heapreplace
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from time import monotonic

from los_morgan_parser_benchmark import engine
from los_parallel_weighted_morgan import HEAPS, final_slates
from los_weighted_morgan_shortlist import (
    ARMS, ARRAY, BIT_PIN, BUDGET, C34_SEAL, E180_PINS, MORGAN_BITS, N_BITS, OWNER,
    PROPOSAL_FILE, PROPOSAL_SEAL, QUERY_PIN, ROOT, SEAL, allocate, frozen_inputs, keep_candidate,
    selected_weights, stream_rows,
)
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-los-index-mount-probe"
MANIFEST = "los_formula_index_manifest.json"
RESULT = "los_formula_index_mount_probe.json"
FEATURES = "los_formula_index_morgan.bin"
STRUCTURES = "los_formula_index_smiles.bin"
SLATES = "e18057_morgan_shortlists.json"
SLATE_SEAL = "e18057_morgan_shortlist_seal.json"
FRAME_ROWS = 256


def pack_index(out, source):
    import numpy as np
    import zstandard as zstd

    started = monotonic()
    member = mounted(source["candidate_ref"].split("/")[1], source["candidate_file"])
    if digest(member) != source["candidate_sha256"]:
        raise ValueError("Prefix candidate member differs from its receipt")
    grouped, seen = defaultdict(list), set()
    previous = 0
    for ordinal, formula, literal in stream_rows(member):
        if not literal or ordinal <= previous or literal in seen:
            raise ValueError("Index sample requires unique literal and global source ordinal")
        grouped[formula].append((ordinal, literal))
        seen.add(literal)
        previous = ordinal
    if len(seen) != source["rows"]:
        raise ValueError("Unexpected complete prefix sample count")
    chem, formula_of, generator, _ = engine()
    compressor = zstd.ZstdCompressor(level=3, write_checksum=True)
    blocks = defaultdict(list)
    with (out / FEATURES).open("wb") as fp_out, (out / STRUCTURES).open("wb") as smi_out:
        for formula, rows in sorted(grouped.items()):
            for first in range(0, len(rows), FRAME_ROWS):
                chunk = rows[first:first + FRAME_ROWS]
                molecules = [chem.MolFromSmiles(smi) for _, smi in chunk]
                if any(mol is None or chem.GetFormalCharge(mol) or len(chem.GetMolFrags(mol)) != 1
                       or formula_of(mol) != formula or any(a.GetIsotope() for a in mol.GetAtoms())
                       for mol in molecules):
                    raise ValueError("Index sample has a changed RDKit eligibility decision")
                vectors = generator.GetFingerprints(tuple(molecules), numThreads=3)
                on = [tuple(vector.GetOnBits()) for vector in vectors]
                ordinals = np.asarray([ordinal for ordinal, _ in chunk], dtype="<u8")
                sizes = np.cumsum([0, *map(len, on)], dtype="<u4")
                positions = np.fromiter((bit for row in on for bit in row), dtype="<u2", count=int(sizes[-1]))
                info = dict(rows=len(chunk))
                codes = b"".join(smi.encode("ascii") + b"\n" for _, smi in chunk)
                for key, handle, raw in (("morgan", fp_out, ordinals.tobytes() + sizes.tobytes() + positions.tobytes()),
                                         ("smiles", smi_out, codes)):
                    blob = compressor.compress(raw)
                    info[key] = [handle.tell(), len(blob), len(raw), sha256(blob).hexdigest()]
                    handle.write(blob)
                blocks[formula].append(info)
    members = {name: dict(bytes=(out / name).stat().st_size, sha256=digest(out / name)) for name in (FEATURES, STRUCTURES)}
    manifest = dict(status="sealed", scope="throughput sample only", source=source, rows=len(seen),
                    raw_gzip_bytes=member.stat().st_size, zstandard=zstd.__version__, rdkit="2026.03.3",
                    frame_rows=FRAME_ROWS, files=members, blocks=blocks, pack_seconds=monotonic() - started)
    emit(out / MANIFEST, manifest)


def read_frame(handle, binding, decompressor):
    offset, size, decoded_size, pin = binding
    handle.seek(offset)
    blob = handle.read(size)
    if len(blob) != size or sha256(blob).hexdigest() != pin:
        raise ValueError("Mounted formula frame bytes disagree")
    raw = decompressor.decompress(blob, max_output_size=decoded_size)
    if len(raw) != decoded_size:
        raise ValueError("Unexpected formula frame size")
    return raw, size


def score_frame(payload, count, route_weights):
    import numpy as np

    ordinals = np.frombuffer(payload, dtype="<u8", count=count)
    offsets = np.frombuffer(payload, dtype="<u4", count=count + 1, offset=8 * count)
    bits = np.frombuffer(payload, dtype="<u2", offset=12 * count + 4)
    active = offsets[1:] > offsets[:-1]
    if offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1]) or offsets[-1] != len(bits):
        raise ValueError("Malformed offsets in a packed Morgan frame")
    scores = np.zeros((len(route_weights), count), dtype=np.float32)
    if active.any():
        scores[:, active] = np.add.reduceat(route_weights[:, bits], offsets[:-1][active], axis=1)
    return ordinals, scores


def mount_probe(out, pack_ref, pack_pin, pins, source, original):
    import zstandard as zstd

    manifest_path = mounted(pack_ref.split("/")[1], MANIFEST)
    manifest = checked(manifest_path, pack_pin)
    if manifest["status"] != "sealed" or manifest["source"] != source or manifest["rows"] != source["rows"]:
        raise ValueError("Mounted index derives from different candidates")
    raw = mounted(original["ref"].split("/")[1], SLATE_SEAL)
    baseline = checked(raw, original["pin"])
    ids, logits, bits, _, proposals, cache = frozen_inputs(pins)
    weights = selected_weights(logits, bits)
    for key in ("candidate_ref", "candidate_file", "candidate_sha256"):
        if baseline["inputs"][key] != source[key]:
            raise ValueError("Original slate derives from different candidates")
    if baseline["cache_array_sha256"] != cache["logits_sha256"] or any(baseline["inputs"][k] != v for k, v in pins.items()):
        raise ValueError("Original slate has a different model or proposal source")
    expected = checked(raw.with_name(SLATES), baseline["shortlist_sha256"])
    routes = defaultdict(list)
    for i, q in enumerate(ids):
        for formula in {f for arm in proposals[q].values() for f in arm}:
            routes[formula].append(i)
    heaps = defaultdict(list)
    read_bytes, read_rows, dots, hydrated_rows, structure_bytes, frame_reads = 0, 0, 0, 0, 0, 0
    t = monotonic()
    decoder = zstd.ZstdDecompressor()
    with manifest_path.with_name(FEATURES).open("rb") as handle:
        for formula, members in manifest["blocks"].items():
            owners = routes.get(formula)
            if not owners:
                continue
            route_weights = weights[owners]
            for block_index, entry in enumerate(members):
                payload, cost = read_frame(handle, entry["morgan"], decoder)
                read_bytes += cost
                frame_reads += 1
                n = entry["rows"]
                ordinals, scores = score_frame(payload, n, route_weights)
                dots += n * len(owners)
                read_rows += n
                for owner, values in zip(owners, scores, strict=True):
                    heap = heaps[owner, formula]
                    for position, (ordinal, score) in enumerate(zip(ordinals, values, strict=True)):
                        item = (float(score), -int(ordinal), (block_index, position), formula)
                        if len(heap) < BUDGET:
                            heappush(heap, item)
                        elif item > heap[0]:
                            heapreplace(heap, item)
    score_seconds = monotonic() - t
    t = monotonic()
    with manifest_path.with_name(STRUCTURES).open("rb") as handle:
        @lru_cache(maxsize=32)
        def literals(formula, block_index):
            nonlocal structure_bytes, hydrated_rows
            entry = manifest["blocks"][formula][block_index]
            payload, cost = read_frame(handle, entry["smiles"], decoder)
            rows = payload.decode("ascii").splitlines()
            if len(rows) != entry["rows"] or not all(rows):
                raise ValueError("Malformed SMILES frame")
            structure_bytes += cost
            hydrated_rows += len(rows)
            return rows

        ranked = {}
        for i, q in enumerate(ids):
            candidates = {f: heaps[i, f] for f in {f for arm in proposals[q].values() for f in arm}}
            ranked[q] = {arm: allocate(candidates, fs, BUDGET) for arm, fs in proposals[q].items()}
            for slate in ranked[q].values():
                for entry in slate:
                    frame, position = entry["smiles"]
                    entry["smiles"] = literals(entry["formula"], frame)[position]
    ranked_sha = emit(out / SLATES, ranked)
    differences = [[q, arm] for q in ids for arm in ARMS if ranked[q][arm] != expected[q][arm]]
    result = dict(status="measured", scope=manifest["scope"], index_ref=pack_ref, index_seal=pack_pin, reference=original,
                  source=source, rows=read_rows, queries=len(ids), weighted_dots=dots, morgan_frames=frame_reads,
                  morgan_bytes_read=read_bytes, structure_bytes_read=structure_bytes, hydrated_rows=hydrated_rows,
                  frames_request_cache=32, score_seconds=score_seconds, lookup_seconds=monotonic() - t,
                  full_slate_byte_identity=ranked_sha == baseline["shortlist_sha256"], different_arms=differences,
                  pack_seconds=manifest["pack_seconds"], file_sizes=manifest["files"], source_gzip_bytes=manifest["raw_gzip_bytes"],
                  reference_rank_seconds=baseline["clocks"]["elapsed_seconds"])
    emit(out / RESULT, result)
    if read_rows != source["rows"] or differences or not result["full_slate_byte_identity"]:
        raise ValueError("Index scores, row coverage or final shortlist order changed")


def mount_resolved_probe(out, pack_ref, pack_pin, pins, source, original):
    import numpy as np
    import zstandard as zstd

    started = monotonic()
    manifest_path = mounted(pack_ref.split("/")[1], MANIFEST)
    manifest = checked(manifest_path, pack_pin)
    if (manifest["status"] != "sealed" or manifest["scope"] != "resolved partition"
            or manifest["rdkit"] != "2026.03.3" or manifest["source"] != source or manifest["rows"] != source["rows"]
            or sum(e["rows"] for frames in manifest["blocks"].values() for e in frames) != source["rows"]):
        raise ValueError("Mounted index does not cover the frozen strict partition")
    baseline_path = mounted(original["ref"].split("/")[1], SLATE_SEAL)
    baseline = checked(baseline_path, original["pin"])
    ids, logits, bits, _, proposals, cache = frozen_inputs(pins)
    candidate = {k: source[k] for k in ("candidate_ref", "candidate_file", "candidate_sha256")}
    wanted = dict(candidate, intervals=[[1, None, source["rows"], source["rows"]]])
    if (baseline["status"] != "sealed" or baseline["cases"] != len(ids) or baseline["rdkit"] != manifest["rdkit"]
            or baseline["cache_array_sha256"] != cache["logits_sha256"]
            or baseline["inputs"]["candidate_sources"] != [wanted]
            or baseline["inputs"]["parts"] != [original["rank"]]
            or any(baseline["inputs"][key] != value for key, value in (pins | candidate).items())):
        raise ValueError("The comparison shortlist did not rank exactly the mounted strict partition")
    expected = checked(baseline_path.with_name(SLATES), baseline["shortlist_sha256"])
    weights = selected_weights(logits, bits)
    routes = defaultdict(list)
    for i, q in enumerate(ids):
        for formula in {f for arm in proposals[q].values() for f in arm}:
            routes[formula].append(i)
    heaps, kept = defaultdict(list), defaultdict(set)
    decoder = zstd.ZstdDecompressor()
    feature_bytes = feature_frames = structure_bytes = structure_frames = structure_rows = read_rows = dots = 0
    feature_seconds = structure_seconds = dot_seconds = 0.0
    loop_start = monotonic()
    with (manifest_path.with_name(FEATURES).open("rb") as features,
          manifest_path.with_name(STRUCTURES).open("rb") as structures):
        for formula, frames in manifest["blocks"].items():
            owners = routes.get(formula)
            if not owners:
                continue
            route_weights = weights[owners]
            previous = 0
            for entry in frames:
                t = monotonic()
                payload, size = read_frame(features, entry["morgan"], decoder)
                feature_seconds += monotonic() - t
                feature_bytes += size
                feature_frames += 1
                n = entry["rows"]
                t = monotonic()
                ordinals, scores = score_frame(payload, n, route_weights)
                if not n or ordinals[0] <= previous or np.any(ordinals[1:] <= ordinals[:-1]):
                    raise ValueError("Packed formula lost increasing source ordinal order")
                previous = int(ordinals[-1])
                dot_seconds += monotonic() - t
                dots += n * len(owners)
                read_rows += n
                literals = None
                for owner, values in zip(owners, scores, strict=True):
                    key = owner, formula
                    heap = heaps[key]
                    positions = range(n)
                    if len(heap) == BUDGET:
                        score, ordinal, _ = heap[0]
                        # A full heap's threshold can only rise, so the frame-start test is safe.
                        positions = np.flatnonzero((values > score) | ((values == score) & (ordinals < -ordinal)))
                    if not len(positions):
                        continue
                    if literals is None:
                        t = monotonic()
                        packed, size = read_frame(structures, entry["smiles"], decoder)
                        literals = packed.decode("ascii").splitlines()
                        if len(literals) != n or not all(literals):
                            raise ValueError("Malformed SMILES frame")
                        structure_seconds += monotonic() - t
                        structure_bytes += size
                        structure_frames += 1
                        structure_rows += n
                    selected = kept[key]
                    for i in positions:
                        keep_candidate(heap, selected, literals[i], float(values[i]), int(ordinals[i]), BUDGET)
    loop_seconds = monotonic() - loop_start
    t = monotonic()
    ordered = {q: {} for q in ids}
    for (owner, formula), heap in sorted(heaps.items()):
        if heap:
            ordered[ids[owner]][formula] = sorted(heap, reverse=True)
    rankings = final_slates(ordered, ids, proposals)
    allocation_seconds = monotonic() - t
    heap_sha = emit(out / HEAPS, ordered)
    shortlist_sha = emit(out / SLATES, rankings)
    different = [[q, a] for q in ids for a in ARMS if rankings[q][a] != expected[q][a]]
    heaps_exact = heap_sha == baseline["clocks"]["merged_formula_heaps_sha256"]
    shortlist_exact = shortlist_sha == baseline["shortlist_sha256"]
    result = dict(status="measured", scope=manifest["scope"], index_ref=pack_ref, index_seal=pack_pin,
                  reference=original, source=source, packed_rows=source["rows"], rows=read_rows, queries=len(ids),
                  weighted_dots=dots, morgan_frames=feature_frames, morgan_bytes_read=feature_bytes,
                  structure_frames=structure_frames, structure_bytes_read=structure_bytes, hydrated_rows=structure_rows,
                  morgan_read_and_decode_seconds=feature_seconds, structure_read_and_decode_seconds=structure_seconds,
                  score_seconds=dot_seconds, heap_seconds=loop_seconds - feature_seconds - structure_seconds - dot_seconds,
                  allocation_seconds=allocation_seconds, elapsed_seconds=monotonic() - started,
                  full_heap_byte_identity=heaps_exact, full_slate_byte_identity=shortlist_exact, different_arms=different,
                  pack_seconds=manifest["pack_seconds"], file_sizes=manifest["files"],
                  source_gzip_bytes=manifest["raw_gzip_bytes"], reference_rank_seconds=original["rank_seconds"])
    emit(out / RESULT, result)
    if (read_rows != original["eligible_rows"] or dots != original["weighted_dots"]
            or not heaps_exact or not shortlist_exact or different):
        raise ValueError("Mounted physical partition does not reproduce its sealed Morgan heaps and shortlists")


def resolved_control(resolved_receipt, rank_receipt):
    resolved = json.loads(resolved_receipt.read_bytes())
    seal = resolved["seal"]
    if (resolved["status"] != "RESOLVED" or resolved["resolver_status"] != "COMPLETE"
            or not seal["physical_capture_verified"] or not seal["output_complete"]
            or seal["official_rdkit"] != "2026.03.3"):
        raise ValueError("Require a complete sealed strict RDKit partition")
    candidate = dict(candidate_ref=resolved["resolver"], candidate_file=seal["path"], candidate_sha256=seal["sha256"])
    source = dict(candidate, rows=seal["output_rows"], resolution=resolved["seal_sha256"])
    rank = json.loads(rank_receipt.read_bytes())
    if (rank.get("rank_status") != "COMPLETE" or rank.get("merge_status") != "COMPLETE"
            or not rank.get("rank_seal") or not rank.get("merge_seal")):
        raise ValueError("Require the sealed rank and merged shortlist of the complete physical partition")
    heap, shortlist = rank["rank_seal"], rank["merge_seal"]
    part = dict(ref=rank["rank"], pin=rank["rank_seal_sha256"])
    wanted = dict(candidate, intervals=[[1, None, source["rows"], source["rows"]]])
    if (rank["resolution"] != candidate["candidate_ref"] or rank["resolution_seal_sha256"] != source["resolution"]
            or rank["resolution_interval"] != seal["input_interval"] or rank["resolved_rows"] != source["rows"]
            or heap["status"] != "formula_heaps_sealed" or heap["interval"] != [1, None]
            or heap["budget"] != BUDGET or heap["source_rows"] != source["rows"] or heap["range_rows"] != source["rows"]
            or any(heap["inputs"][key] != value for key, value in candidate.items())
            or shortlist["status"] != "sealed" or shortlist["inputs"]["candidate_sources"] != [wanted]
            or shortlist["inputs"]["parts"] != [part] or shortlist["cache_array_sha256"] != heap["cache_array_sha256"]
            or shortlist["clocks"]["merged_formula_heaps_sha256"] != heap["heaps_sha256"]):
        raise ValueError("The rank and shortlist do not bind the exact complete strict partition")
    if not (all(re.fullmatch(r"[\w-]+/[\w-]+/[1-9][0-9]*", ref) for ref in
                (candidate["candidate_ref"], part["ref"], rank["merge"]))
            and all(re.fullmatch(r"[0-9a-f]{64}", pin) for pin in
                    (candidate["candidate_sha256"], source["resolution"], part["pin"], rank["merge_seal_sha256"]))):
        raise ValueError("Require exact physical versions and SHA-256 digests")
    stats = heap["clocks"]["stats"]
    original = dict(ref=rank["merge"], pin=rank["merge_seal_sha256"], rank=part,
                    eligible_rows=stats["eligible_rows"], weighted_dots=stats["weighted_dots"],
                    rank_seconds=heap["clocks"]["elapsed_seconds"])
    return source, original


def build(args):
    refs = ROOT / "data/references"
    physical = args.resolved_receipt is not None or args.rank_receipt is not None
    slug = f"{SLUG}-{args.stage}"
    if physical:
        if args.stage != "read" or args.resolved_receipt is None or args.rank_receipt is None:
            raise ValueError("Use both strict-partition and rank receipts in read mode")
        source, original = resolved_control(args.resolved_receipt, args.rank_receipt)
    else:
        cat = json.loads((refs / "075-e180-los-prefix-candidates-2026-11-28.json").read_bytes())
        cand = cat["candidate_seal"]
        source = dict(candidate_ref=cat["candidate"], candidate_file=cand["path"], candidate_sha256=cand["sha256"],
                      rows=cand["totals"]["emitted_rows"])
        if cat["status"] != "SHORTLIST_SEALED" or source["rows"] != 75295:
            raise ValueError("Require the complete archived 75,295-row engineering sample")
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    templates = run_path(str(HERE.parent / "virtual_np/build.py"))
    if args.stage == "pack":
        mounts = [source["candidate_ref"]]
        defs = (stream_rows, engine, pack_index)
        launch = f"pack_index(Path('/kaggle/working'),{source!r})"
        bootstrap = templates["METRIC_BOOTSTRAP"]
    else:
        if (not re.fullmatch(r"[\w-]+/[\w-]+/[1-9][0-9]*", args.pack_ref or "")
                or not re.fullmatch(r"[0-9a-f]{64}", args.pack_seal or "")):
            raise ValueError("Require the mounted pack's exact version and manifest SHA-256")
        cache = json.loads((refs / "075-e18057-c34-query-cache-2026-11-28.json").read_bytes())
        blind = json.loads((refs / "075-e180-los-blind-formula-prefix-2026-11-28.json").read_bytes())
        pins = dict(cache_ref=cache["cache"], cache=cache["seal_sha256"], proposal_ref=blind["proposal"],
                    proposal=blind["proposal_seal_sha256"], c34=C34_SEAL)
        if physical:
            read = mount_resolved_probe
            suffix = sha256(repr((args.pack_ref, args.pack_seal, original)).encode()).hexdigest()[:10]
            slug = f"{SLUG}-r-{suffix}"
            defs = (frozen_inputs, selected_weights, keep_candidate, allocate, final_slates, read_frame, score_frame, read)
        else:
            original = dict(ref=cat["shortlist"], pin=cat["shortlist_seal_sha256"])
            read = mount_probe
            defs = (frozen_inputs, selected_weights, allocate, read_frame, score_frame, read)
        mounts = [args.pack_ref, pins["cache_ref"], pins["proposal_ref"], original["ref"]]
        launch = (f"{read.__name__}(Path('/kaggle/working'),{args.pack_ref!r},{args.pack_seal!r},"
                  f"{pins!r},{source!r},{original!r})")
        bootstrap = ""
    constants = ("ARMS", "ARRAY", "BIT_PIN", "BUDGET", "C34_SEAL", "E180_PINS", "FEATURES", "FRAME_ROWS", "MANIFEST", "MORGAN_BITS",
                 "N_BITS", "PROPOSAL_FILE", "PROPOSAL_SEAL", "QUERY_PIN", "RESULT", "SEAL", "SLATES", "SLATE_SEAL", "STRUCTURES")
    if physical:
        constants += ("HEAPS",)
    imports = ("import csv,gzip,json,subprocess,sys\nfrom collections import defaultdict\nfrom functools import lru_cache\n"
               "from hashlib import sha256\nfrom heapq import heappush,heapreplace\nfrom pathlib import Path\nfrom time import monotonic")
    runner = "\n\n".join([imports, "inputs=Path('/kaggle/input')", bootstrap, helpers,
                           "\n".join(f"{k}={globals()[k]!r}" for k in constants),
                           *(getsource(fn) for fn in defs), launch])
    compile(runner, slug, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(runner)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=templates["IMAGE"],
                competition_sources=[], dataset_sources=[templates["WHEEL"]] if args.stage == "pack" else [], kernel_sources=mounts)
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return sha256(runner.encode()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("pack", "read"))
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--pack-ref")
    cli.add_argument("--pack-seal")
    cli.add_argument("--resolved-receipt", type=Path)
    cli.add_argument("--rank-receipt", type=Path)
    print(build(cli.parse_args()))
