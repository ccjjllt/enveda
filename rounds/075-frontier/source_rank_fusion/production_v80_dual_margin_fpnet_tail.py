"""Package a guarded live FPNet-A tail after the sealed v4 dual-margin overlay."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

import production_v80_dual_margin as dual
from production import definition
from production_npx import replace_once
from production_v80_c34_depth import archived_literal, serialize


HERE = Path(__file__).resolve().parent
VIRTUAL = HERE.parent / "virtual_np"
SLUG = "enveda-075-v80-dual-margin-fpnet-tail"
CONTEXT = "fpnet_tail_c34_context.json"
SOURCES = "fpnet_tail_source_capture.json"
RESULT = "v80_fpnet_a_tail_receipt.json"
POOL_SHA = "82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0"
BITS_SHA = "c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677"
HELPER_SHA = "e3d6474361cb1082f64dcc0d64de90cddd7a23ba9458b118e0edd0c6f540e8b6"
MODEL_SHA = "edccf479a2a2e53461a06bc5e1aee4341b22abb32302c4f6d2c45281000d742a"
V3_HASHES = {
    "chem.py": "99474f23d8a67040b0c0f8c70e73592a6f7f656f50103e350ca473451e2169f1",
    "fpnet.py": "0ea6e372d1f045a877d350234c2ccf5d93fdd98cb23bd4c22376bf7e99547608",
    "spectra.py": "e2481761cdfb2515e8a945751f85f6b9e885680a8e974d7ac35c78bbf279ae74",
}
POOL_ROWS = 710_701
AUTHOR_PPM = (-3.0, 4.6)
NBITS, CAP, HEAD = 10_226, 24, 20
WORKERS, MAX_SECONDS = 4, 1_200
LIBRARY = 0.825


def file_pin(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def write_atomic(path, value):
    raw = json.dumps(value, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    temp = path.with_suffix(".tmp")
    temp.write_bytes(raw)
    temp.replace(path)
    return sha256(raw).hexdigest()


def initialize_tail_worker(code, pool, bits):
    global MASSES, SMILES, BITS, CHEM, TAUTOMER
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    sys.path.insert(0, code)
    from casmi import chem

    RDLogger.DisableLog("rdApp.*")
    table = pq.read_table(pool, columns=["mass", "smiles"])
    MASSES = np.asarray(table["mass"], dtype=np.float64)
    SMILES = table["smiles"].to_pylist()
    if (len(MASSES) != POOL_ROWS or np.any(np.diff(MASSES) < 0) or not np.isfinite(MASSES).all()
            or np.any(MASSES <= 0) or table["smiles"].null_count):
        raise ValueError("Unexpected mass-sorted main pool")
    BITS, CHEM = bits, chem
    TAUTOMER = rdMolStandardize.TautomerEnumerator()


def rank_tail_window(task):
    """Choose exactly the raw-mass representatives and shortlist used in NP60."""
    import numpy as np

    mid, target, vector, native = task
    delta = target * 10 * 1e-6
    lo = int(np.searchsorted(MASSES, target - delta, side="left"))
    hi = int(np.searchsorted(MASSES, target + delta, side="right"))
    selected = {}
    for index in range(lo, hi):
        text, mass = SMILES[index], float(MASSES[index])
        identity = normalize(text)
        if identity is None:
            continue
        error = (target - mass) / mass * 1e6
        order = (not AUTHOR_PPM[0] <= error <= AUTHOR_PPM[1], abs(error), text, index)
        if identity not in selected or order < selected[identity]:
            selected[identity] = order

    def dot(text):
        raw = CHEM.raw_fingerprint(text)
        if raw is not None:
            value = float(raw[BITS].astype(np.float32) @ vector)
            if isfinite(value):
                return value
        return None

    # The independent comparison capped both arms by valid native C34 support
    # before excluding candidates previously present in any original source.
    limit = min(CAP, sum(dot(text) is not None and bool(CHEM.score_key(text)) for text in native))
    scored = [(value, text) for _, _, text, _ in selected.values() if (value := dot(text)) is not None]
    shortlist = [text for _, text in sorted(scored, key=lambda item: (-item[0], item[1]))[:limit]]
    return mid, shortlist, (hi - lo, len(selected), len(scored), limit)


def worker(work, request, output):
    import ast
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    import numpy as np
    import pandas as pd
    from rdkit import rdBase
    import torch

    timer = monotonic()
    plan = json.loads(request.read_bytes())
    context = json.loads((work / CONTEXT).read_bytes())
    if (file_pin(work / CONTEXT) != plan["context_sha256"]
            or file_pin(work / "pc_lists.json") != context["pc_sha256"]
            or rdBase.rdkitVersion != "2026.03.3"):
        raise ValueError("C34 context changed before native scoring")
    code, models, pool, query = (Path(context[key]).resolve() for key in ("code", "models", "pool", "query"))
    bits_path = pool / "fp_bits.npy"
    pool_path = pool / "pool_meta.parquet"
    checkpoint = models / "fpnet_0.pt"
    assets = {checkpoint: MODEL_SHA, bits_path: BITS_SHA, pool_path: POOL_SHA, query: plan["query_sha256"]}
    assets.update({code / "casmi" / name: pin for name, pin in V3_HASHES.items()})
    if any(file_pin(path) != pin for path, pin in assets.items()):
        raise ValueError("The exact FPNet-A, source, pool, bits or measured input changed")
    bits = np.load(bits_path, allow_pickle=False)
    if (bits.ndim != 1 or len(bits) != NBITS or not np.issubdtype(bits.dtype, np.integer)
            or len(set(bits)) != NBITS or np.min(bits) < 0):
        raise ValueError("Unexpected selected FPNet bit order")
    core = (work / "probe_core2.py").read_text()
    function, = [node for node in ast.parse(core).body
                 if isinstance(node, ast.FunctionDef) and node.name == "molecule_logits"]
    if sha256(ast.get_source_segment(core, function).encode()).hexdigest() != HELPER_SHA:
        raise ValueError("The live C34 spectra transform differs")
    sys.path.insert(0, str(code))
    from casmi import chem, fpnet

    if max(bits) >= chem.FP_RAW_BITS or Path(chem.__file__).resolve() != code / "casmi/chem.py":
        raise ValueError("Unexpected native FPNet source import")
    scoped = {"np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "probe_core2.py", "exec"), scoped)
    requested = plan["requests"]
    fields = ["molecule_id", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev",
              "ms2_mzs", "ms2_normalized_intensities"]
    table = pd.read_parquet(query, columns=fields)
    table = table[table["molecule_id"].astype(str).isin(requested)]
    native = json.loads((work / "pc_lists.json").read_bytes())
    torch.set_num_threads(WORKERS)
    bank = fpnet.ModelBank([str(checkpoint)], device="cpu")
    if bank.nbits != NBITS:
        raise ValueError("FPNet-A checkpoint width changed")
    tasks = []
    for raw_mid, group in table.groupby("molecule_id", sort=False):
        mid = str(raw_mid)
        precursor = group.precursor_mz.to_numpy(dtype=np.float64)
        neutral = chem.neutral_mass(precursor, group.adduct.to_numpy())
        finite = neutral[np.isfinite(neutral)]
        target = requested[mid]
        if not len(finite) or not np.isclose(np.median(finite), target, atol=1e-8, rtol=0.):
            raise ValueError("Live FPNet-A and C34 differ in measured mass")
        spectra = []
        for row in group.itertuples(index=False):
            ce = (np.atleast_1d(np.asarray(row.collision_energy_ev, dtype=float))
                  if row.collision_energy_ev is not None else np.zeros(0))
            spectra.append(dict(mz=np.asarray(row.ms2_mzs, np.float64),
                                it=np.asarray(row.ms2_normalized_intensities, np.float64),
                                mode=1 if row.ionization_mode == "positive" else -1, adduct=row.adduct,
                                prec=float(row.precursor_mz), ce=float(ce.mean()) if len(ce) else np.nan,
                                ce_n=int(len(ce)) if len(ce) else 1))
        vector = scoped["molecule_logits"](bank, spectra[:16])
        if vector.shape != (NBITS,) or not np.isfinite(vector).all():
            raise ValueError("Incomplete live A-only spectrum vector")
        tasks.append((mid, target, vector, native[mid]["pc"]))
    if len(tasks) != len(requested) or {t[0] for t in tasks} != set(requested):
        raise ValueError("Live C34 queries did not match the requested roster")
    del bank
    vector_seconds = monotonic() - timer
    shortlists = {}
    counts = Counter()
    largest = 0
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"),
                             initializer=initialize_tail_worker, initargs=(str(code), str(pool_path), bits)) as pool:
        for mid, shortlist, (raw, unique, scored, native_limit) in pool.map(rank_tail_window, tasks):
            shortlists[mid] = shortlist
            largest = max(largest, unique)
            counts.update(raw_window_rows=raw, unique_window_identities=unique, finite_main_scores=scored,
                          native_matched_budget=native_limit, shortlist_members=len(shortlist))
    write_atomic(output, dict(status="scored", request_sha256=file_pin(request), lists=shortlists,
                              opaque_coverage=dict(counts), largest_window=largest,
                              vector_seconds=round(vector_seconds, 3),
                              worker_seconds=round(monotonic() - timer, 3)))


def live_fpnet_tail(work, started):
    """Apply the NP60 tail policy only after proving the same native source rows."""
    import os
    import signal
    import subprocess

    timer = monotonic()
    path = work / "submission.csv"
    status = dict(status="kept_B", newly_forwarded_model="FPNet-A CPU only", new_ice_gl_requests=0,
                  head_protected=HEAD, cap_before_source_exclusion=CAP, replaced_rows=0)
    try:
        original = path.read_bytes()
        status["input_sha256"] = sha256(original).hexdigest()
        b = json.loads((work / "v80_dual_margin_receipt.json").read_bytes())
        if (b["status"] != "applied" or b["submission_sha256"] != status["input_sha256"]
                or b["v4_sha256"] != sha256(_fpnet_original_v4).hexdigest()):
            raise ValueError("The authentic B inputs are unavailable")
        if not _dual_margin_has_time():
            raise TimeoutError("No verified remaining session time")
        engine = json.loads((work / "v43_execution_receipt.json").read_bytes())
        context = json.loads((work / CONTEXT).read_bytes())
        tested = engine["processed_test"]["sha256"]
        processed = set(engine["processed_ids"])
        if (b["processed"] != len(processed) or len(processed) != len(engine["processed_ids"]) or not _v4_guarded <= processed
                or context["pc_sha256"] != file_pin(work / "pc_lists.json")
                or file_pin(Path(context["query"])) != tested):
            raise ValueError("Processed C34 query context changed")
        sources = json.loads((work / SOURCES).read_bytes())
        pc = json.loads((work / "pc_lists.json").read_bytes())
        vt = json.loads((work / "vt_lists.json").read_bytes())
        library = json.loads((work / "final_top5_c41_provenance.json").read_bytes())["library"]
        _, pre_vt = _dual_margin_read_slate(work / "submission_before_vt.csv")
        rows, ranked = _dual_margin_read_slate(path)
        identify = identity_function()
        requests, blocked = {}, {}
        for mid in ranked:
            strength = library.get(mid)
            if (mid not in _v4_guarded or mid not in _fpnet_author_stock or len(ranked[mid]) <= HEAD
                    or type(strength) not in (int, float) or not isfinite(strength) or strength >= LIBRARY):
                continue
            old = _fpnet_author_stock[mid]
            if (mid not in sources or mid not in pc or mid not in pre_vt
                    or digest(packed_json(old)) != b["stock_shadow_sha256_by_query"].get(mid)):
                continue
            branch = sources[mid]
            if set(branch) != {"main", "prefusion", "engine2", "pubchem"}:
                continue
            extra = (ranked[mid], old, pre_vt[mid], pc[mid]["pc"], vt.get(mid, {}).get("smiles", []))
            if any(not isinstance(values, list) or any(not isinstance(s, str) or not s for s in values)
                   for values in (*branch.values(), *extra)):
                continue
            identities = [identify(s) for s in ranked[mid]]
            target = pc[mid]["target"]
            if (None in identities or len(set(identities)) != len(identities)
                    or type(target) not in (int, float) or not isfinite(target) or target <= 0):
                continue
            blocked[mid] = {identify(s) for values in (*branch.values(), *extra) for s in values}
            requests[mid] = target
        status.update(processed=len(processed), guarded=len(_v4_guarded), authentic_source_rows=len(requests),
                      processed_query_sha256=tested, original_four_sources_sha256=file_pin(work / SOURCES))
        if not requests:
            status["reason"] = "no_guarded_rows_with_proved_source"
            return
        timeout = min(MAX_SECONDS, started + 9 * 3_600 - time() - 130)
        if timeout <= 0:
            raise TimeoutError("Remaining session time cannot fit another scoring pass")
        status["forward_timeout_s"] = round(timeout, 3)
        with TemporaryDirectory(prefix="live-fpnet-tail-", dir=work) as temporary:
            folder = Path(temporary)
            plan, result, script = (folder / name for name in ("requests.json", "result.json", "worker.py"))
            pin = write_atomic(plan, dict(context_sha256=file_pin(work / CONTEXT),
                                         query_sha256=tested, requests=requests))
            script.write_text(FPNET_WORKER)
            with subprocess.Popen([sys.executable, str(script), str(work), str(plan), str(result)],
                                  cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  start_new_session=True) as job:
                try:
                    if job.wait(timeout=timeout) != 0:
                        raise RuntimeError("Native FPNet-A worker failed its pins or timed inference")
                except subprocess.TimeoutExpired:
                    os.killpg(job.pid, signal.SIGKILL)
                    job.wait()
                    raise TimeoutError("Native FPNet-A reached its time budget") from None
            got = json.loads(result.read_bytes())
            if got["status"] != "scored" or got["request_sha256"] != pin or got["lists"].keys() != requests.keys():
                raise ValueError("Native FPNet-A output did not prove the complete request")
            status.update({name: got[name] for name in ("opaque_coverage", "largest_window", "vector_seconds", "worker_seconds")})
        inserted, changed = 0, 0
        for row in rows:
            mid = row["molecule_id"]
            if mid not in requests:
                continue
            current = ranked[mid]
            shortlist = got["lists"][mid]
            if not isinstance(shortlist, list) or len(shortlist) > CAP or any(not s or ";" in s for s in shortlist):
                raise ValueError("Native FPNet-A shortlist exceeded its candidate budget")
            additions = novel_prefix(shortlist, blocked[mid], identify, len(current) - HEAD)
            if additions:
                final = tail_order(current, additions)
                if len(final) != len(current) or final[:HEAD] != current[:HEAD] or len(set(map(identify, final))) != len(final):
                    raise ValueError("FPNet-A overlay violated its protected positions")
                row["smiles"] = ";".join(final)
                changed += 1
                inserted += len(additions)
        if changed:
            _dual_margin_commit(path, original, rows)
        status.update(status="applied", replaced_rows=changed, inserted_candidates=inserted)
    except (ValueError, TimeoutError, OSError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
        status["reason"] = type(exc).__name__
    finally:
        status["output_sha256"] = file_pin(path) if path.is_file() else None
        status["elapsed_seconds"] = round(monotonic() - timer, 3)
        write_atomic(work / RESULT, status)
        print("Guarded live FPNet-A tail", status["status"], status["replaced_rows"], flush=True)


def patch_inner(book, b_pin):
    anchor = "".join(book["cells"][4]["source"])
    payload, encoded = archived_literal(anchor, "FROZEN_B64")
    pin, expected = archived_literal(anchor, "FROZEN_SHA256")
    inner = zlib.decompress(base64.b64decode(encoded, validate=True))
    if sha256(inner).hexdigest() != b_pin or expected != b_pin:
        raise ValueError("The exact B physical capture changed")
    native = json.loads(inner)
    c34 = """
if PC:
    from hashlib import sha256 as _fp_window_sha
    from pathlib import Path as _FPWindowPath
    _fp_window = _FPWindowPath('/kaggle/working')
    try:
        _fp_context = dict(code=V3CODE, models=V3MOD, pool=POOL_DIR,
                           query=os.path.join(COMP, 'test.parquet'),
                           pc_sha256=_fp_window_sha((_fp_window/'pc_lists.json').read_bytes()).hexdigest())
        _fp_tmp = _fp_window / 'fpnet_tail_context.tmp'
        _fp_tmp.write_text(json.dumps(_fp_context, separators=(',',':')))
        _fp_tmp.replace(_fp_window / 'fpnet_tail_c34_context.json')
    except (OSError, TypeError, ValueError):
        print('Live FPNet-A C34 context unavailable', flush=True)
"""
    source_capture = """
try:
    from pathlib import Path as _FPWindowPath
    _fp_sources = {str(mid): dict(main=list(BASE[mid][0]),
                                  prefusion=list(globals().get('PREFUSION_LISTS', {}).get(mid, [])),
                                  engine2=list(ENG.get(mid, {}).get('smiles', [])),
                                  pubchem=list(PC.get(mid, {}).get('pc', []))) for mid in BASE}
    _fp_tmp = _FPWindowPath('/kaggle/working/fpnet_tail_sources.tmp')
    _fp_tmp.write_text(json.dumps(_fp_sources, separators=(',',':')))
    _fp_tmp.replace(_FPWindowPath('/kaggle/working/fpnet_tail_source_capture.json'))
except (OSError, TypeError, ValueError, KeyError):
    print('Live FPNet-A prior source capture unavailable', flush=True)
"""
    for index, addition in ((34, c34), (54, source_capture)):
        cell = native["cells"][index]
        source = "".join(cell["source"]) + "\n" + addition
        compile(source, f"{SLUG}:inner:{index}", "exec")
        cell["source"] = source.splitlines(keepends=True)
    updated = json.dumps(native, ensure_ascii=False, separators=(",", ":")).encode()
    digest = sha256(updated).hexdigest()
    zipped = base64.b64encode(zlib.compress(updated, level=9)).decode()
    anchor = replace_once(replace_once(anchor, payload, repr(zipped)), pin, repr(digest))
    book["cells"][4]["source"] = anchor.splitlines(keepends=True)
    return digest


def build(base, out):
    with TemporaryDirectory(prefix="enveda-b-fpnet-only-") as temporary:
        stage = Path(temporary) / "b"
        b = dual.build(base, stage)
        book = json.loads((stage / "experiment.ipynb").read_bytes())
        meta = json.loads((stage / "kernel-metadata.json").read_bytes())
    new_inner = patch_inner(book, b["captured_inner_sha256"])
    b_cell = book["cells"][-1]
    original = "".join(b_cell["source"])
    old_line = "                stock_shadows[mid] = digest(packed_json(stock))\n"
    revised = replace_once(original, old_line, old_line + "                _fpnet_author_stock[mid] = stock\n")
    read_v4 = "        original = path.read_bytes()\n        audit['v4_sha256'] = digest(original)\n"
    revised = replace_once(revised, read_v4, "        global _fpnet_original_v4\n" + read_v4
                           + "        _fpnet_original_v4 = original\n")
    marker = "apply_v80_dual_margin(Path('/kaggle/working'))"
    revised = replace_once(revised, marker,
                           "_fpnet_author_stock = {}\n_fpnet_original_v4 = None\n" + marker)
    b_cell["source"] = revised.splitlines(keepends=True)
    this = Path(__file__).resolve()
    constants = ("CONTEXT", "POOL_SHA", "BITS_SHA", "HELPER_SHA", "MODEL_SHA", "V3_HASHES",
                 "POOL_ROWS", "AUTHOR_PPM", "NBITS", "CAP", "WORKERS")
    worker_source = "\n\n".join((
        "from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest,sha256\n"
        "from math import isfinite\nfrom pathlib import Path\nimport json,sys\nfrom time import monotonic\nfrom rdkit import Chem",
        "\n".join(f"{label}={globals()[label]!r}" for label in constants),
        definition(VIRTUAL / "generate.py", "heavy_atoms"),
        definition(VIRTUAL / "generate.py", "normalize"),
        *(definition(this, label) for label in ("file_pin", "write_atomic", "initialize_tail_worker", "rank_tail_window", "worker")),
        'if __name__ == "__main__":\n    worker(*(Path(p) for p in sys.argv[1:]))\n',
    ))
    compile(worker_source, f"{SLUG}:worker", "exec")
    tail = "\n\n".join((
        "import sys\nfrom hashlib import file_digest\nfrom tempfile import TemporaryDirectory\nfrom time import monotonic",
        "\n".join(f"{label}={globals()[label]!r}" for label in ("CONTEXT", "SOURCES", "RESULT", "CAP", "HEAD", "MAX_SECONDS", "LIBRARY")),
        f"FPNET_WORKER={worker_source!r}",
        *(definition(HERE / "np60_main_fullwindow_transfer.py", label) for label in ("novel_prefix", "tail_order")),
        *(definition(this, label) for label in ("file_pin", "write_atomic", "live_fpnet_tail")),
        "live_fpnet_tail(Path('/kaggle/working'), NB_T0)\n",
    ))
    book["cells"].append(dict(id="fpnet-a-live-main-tail", cell_type="code", metadata={}, outputs=[],
                              execution_count=None, source=tail.splitlines(keepends=True)))
    for index, cell in enumerate(book["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{SLUG}:{index}", "exec")
    notebook = serialize(book)
    if len(notebook) >= 1_000_000:
        raise ValueError("The composed Kaggle inference package exceeds the notebook size limit")
    meta.update(id=f"jiyujia/{SLUG}", title=SLUG)
    config = (json.dumps(meta, indent=2) + "\n").encode()
    result = dict(status="packaged", candidate=meta["id"], notebook_sha256=sha256(notebook).hexdigest(),
                  metadata_sha256=sha256(config).hexdigest(), bytes=len(notebook), base_b_sha256=b["notebook_sha256"],
                  inner_sha256=new_inner, changed_inner_cells=[34, 54], cpu_tail_max_seconds=MAX_SECONDS,
                  production_runtime="unmeasured", same_run_source_proof=True, depth_sidecar=False,
                  benchmark_capacity=dict(source="jiyujia/enveda-075-np-virtual-window-full-main-fpnet-a/1",
                                          score_receipt_sha256="f05054088941a0317cb7cc995b49f2707ec28f5180cbde1d5affa1831cd749cd",
                                          scan_source="jiyujia/enveda-075-np-virtual-window-full-main-window/1",
                                          scan_receipt_sha256="6422eeca04da7f50000a58e15153faa6e8c7109d0ce0b08956be930dbb4fbaa0",
                                          queries=60, unique_window_candidates=4992, largest_window=530,
                                          archive_main_scan_seconds=67.024, archive_fpnet_scoring_seconds=141.52),
                  competition_submission=False, private=True)
    out.mkdir(parents=True, exist_ok=False)
    (out / "experiment.ipynb").write_bytes(notebook)
    (out / "kernel-metadata.json").write_bytes(config)
    (out / "candidate_seal.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
