"""Build a bounded-memory formula index from verified LOTS candidate streams."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from textwrap import indent

from los_full_formula_capture import LimitedBytes, WORKING_RESERVE
from los_morgan_parser_benchmark import engine
from los_mount_index_probe import FEATURES, MANIFEST, STRUCTURES
from los_weighted_morgan_shortlist import MORGAN_BITS, OWNER, ROOT, stream_rows
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-los-streaming-formula-index"
FEATURE_CAP = 16_000_000_000
STRUCTURE_CAP = 3_000_000_000


def formula_frames(path, frame_rows, stats):
    from collections import defaultdict

    carry = defaultdict(list)
    previous = 0
    for ordinal, formula, literal in stream_rows(path):
        if ordinal <= previous or not literal or not formula:
            raise ValueError("Expected increasing physical source ordinals with nonempty formula and literal")
        previous = ordinal
        stats["rows"] += 1
        batch = carry[formula]
        batch.append((ordinal, literal))
        if len(batch) == frame_rows:
            yield formula, batch
            carry[formula] = []
    for formula, batch in sorted(carry.items()):
        if batch:
            yield formula, batch


def encode_frame(formula, rows):
    import numpy as np

    chem, formula_of, generator, _ = engine()
    molecules = [chem.MolFromSmiles(literal) for _, literal in rows]
    if any(mol is None or chem.GetFormalCharge(mol) or len(chem.GetMolFrags(mol)) != 1
           or formula_of(mol) != formula or any(atom.GetIsotope() for atom in mol.GetAtoms()) for mol in molecules):
        raise ValueError("Index candidate fails frozen chemical eligibility")
    vectors = generator.GetFingerprints(tuple(molecules), numThreads=1)
    on_bits = [tuple(vector.GetOnBits()) for vector in vectors]
    ordinals = np.asarray([ordinal for ordinal, _ in rows], dtype="<u8")
    offsets = np.cumsum([0, *map(len, on_bits)], dtype="<u4")
    positions = np.fromiter((bit for row in on_bits for bit in row), dtype="<u2", count=int(offsets[-1]))
    literals = b"".join(literal.encode("ascii") + b"\n" for _, literal in rows)
    return ordinals.tobytes() + offsets.tobytes() + positions.tobytes(), literals


def ordered_encodings(frames, workers):
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor
    from itertools import islice
    from multiprocessing import get_context

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        def submit(frame):
            formula, rows = frame
            return formula, len(rows), pool.submit(encode_frame, formula, rows)

        pending = deque(map(submit, islice(frames, 2 * workers)))
        while pending:
            formula, n, task = pending.popleft()
            result = task.result()
            following = next(frames, None)
            if following is not None:
                pending.append(submit(following))
            yield formula, n, result


def pack(out, source, frame_rows, workers):
    from collections import defaultdict
    import resource
    from time import monotonic

    import zstandard as zstd

    started = monotonic()
    candidate = mounted(source["candidate_ref"].split("/")[1], source["candidate_file"])
    if digest(candidate) != source["candidate_sha256"]:
        raise ValueError("Mounted candidates differ from the frozen archive")
    stats = dict(rows=0)
    blocks = defaultdict(list)
    feature, structure = out / FEATURES, out / STRUCTURES
    pending_feature, pending_structure = (file.with_suffix(".bin.partial") for file in (feature, structure))
    compressor = zstd.ZstdCompressor(level=3, write_checksum=True)
    try:
        with pending_feature.open("wb") as fp, pending_structure.open("wb") as smi:
            writers = (LimitedBytes(fp, pending_feature, FEATURE_CAP), LimitedBytes(smi, pending_structure, STRUCTURE_CAP))
            frames = formula_frames(candidate, frame_rows, stats)
            written_rows = 0
            for formula, n, raws in ordered_encodings(frames, workers):
                entry = dict(rows=n)
                for name, writer, raw in zip(("morgan", "smiles"), writers, raws, strict=True):
                    blob = compressor.compress(raw)
                    entry[name] = [writer.size, len(blob), len(raw), sha256(blob).hexdigest()]
                    writer.write(blob)
                blocks[formula].append(entry)
                written_rows += n
        if written_rows != source["rows"] or stats["rows"] != written_rows:
            raise ValueError("Candidate archive and index frame counts disagree")
        members = {file.name: dict(bytes=writer.size, sha256=writer.digest.hexdigest())
                   for file, writer in zip((feature, structure), writers, strict=True)}
        pending_feature.replace(feature)
        pending_structure.replace(structure)
        scope = "resolved partition" if "resolution" in source else "throughput sample only"
        emit(out / MANIFEST, dict(status="sealed", scope=scope,
                                  source=source, rows=written_rows, raw_gzip_bytes=candidate.stat().st_size,
                                  zstandard=zstd.__version__, rdkit="2026.03.3", frame_rows=frame_rows,
                                  frame_layout="Interleaved formula frames with ascending source ordinals within each formula",
                                  files=members, blocks=dict(sorted(blocks.items())), pack_seconds=monotonic() - started,
                                  parent_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                  single_child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))
    finally:
        pending_feature.unlink(missing_ok=True)
        pending_structure.unlink(missing_ok=True)


def build(out, resolved_receipt, frame_rows, workers):
    if not 64 <= frame_rows <= 4096 or not 1 <= workers <= 3:
        raise ValueError("Choose a bounded frame size and at most three worker processes")
    if resolved_receipt is None:
        prefix = json.loads((ROOT / "data/references/075-e180-los-prefix-candidates-2026-11-28.json").read_bytes())
        c = prefix["candidate_seal"]
        if prefix["status"] != "SHORTLIST_SEALED" or c["totals"]["emitted_rows"] != 75295:
            raise ValueError("The prefix parity archive changed")
        source = dict(candidate_ref=prefix["candidate"], candidate_file=c["path"], candidate_sha256=c["sha256"], rows=75295)
        suffix = "proof"
    else:
        receipt = json.loads(resolved_receipt.read_bytes())
        result = receipt["seal"]
        if (receipt["status"] != "RESOLVED" or receipt["resolver_status"] != "COMPLETE"
                or not result["physical_capture_verified"] or not result["output_complete"]
                or result["official_rdkit"] != "2026.03.3"):
            raise ValueError("Expected a sealed strict RDKit partition")
        source = dict(candidate_ref=receipt["resolver"], candidate_file=result["path"], candidate_sha256=result["sha256"],
                      rows=result["output_rows"], resolution=receipt["seal_sha256"])
        suffix = sha256(repr((source, frame_rows, workers)).encode()).hexdigest()[:12]
    if (not re.fullmatch(r"[\w-]+/[\w-]+/[1-9][0-9]*", source["candidate_ref"])
            or not re.fullmatch(r"[0-9a-f]{64}", source["candidate_sha256"])):
        raise ValueError("Expected a versioned candidate gzip with a fixed SHA-256")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    constants = "\n".join(f"{k}={globals()[k]!r}" for k in ("FEATURES", "FEATURE_CAP", "MANIFEST", "MORGAN_BITS", "STRUCTURES",
                                                                  "STRUCTURE_CAP", "WORKING_RESERVE"))
    methods = (LimitedBytes, stream_rows, engine, formula_frames, encode_frame, ordered_encodings, pack)
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "digest", "emit", "mounted"])
    header = ("import csv,gzip,json,os,subprocess,sys\nfrom functools import lru_cache\nfrom hashlib import sha256\n"
              "from pathlib import Path\ninputs=Path('/kaggle/input')\n"
              "for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'")
    launch = (f"if __name__=='__main__':\n"
              f"{indent(common['METRIC_BOOTSTRAP'].strip(), '    ')}\n"
              f"    pack(Path('/kaggle/working'),{source!r},{frame_rows},{workers})")
    slug = f"{SLUG}-{suffix}"
    code = "\n\n".join((header, constants, helpers, "class OutputLimit(RuntimeError):\n    pass",
                        *(getsource(f) for f in methods), launch))
    compile(code, slug, "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(code)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                competition_sources=[], dataset_sources=[common["WHEEL"]], kernel_sources=[source["candidate_ref"]])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), source=source, frame_rows=frame_rows, workers=workers)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--resolved-receipt", type=Path)
    cli.add_argument("--frame-rows", type=int, default=256)
    cli.add_argument("--workers", type=int, default=3)
    print(json.dumps(build(**vars(cli.parse_args()))))
