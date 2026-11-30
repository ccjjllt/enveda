"""Package Ishan's published VT overlay with an independently rebuilt singleton parent index."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path

from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
from production_public_0512 import PARENT_IDS, PUBLIC_SHA256, REFS
from v80_parent_index_windows import runtime_source


SLUG = 'enveda-075-v80-parent-rebuilt'
BASE_RECEIPT = '075-public-0512-parent-spectrum-smoke-2026-11-30.json'
REBUILT_IDS = 'vt_pid_rebuilt.npy'
RESULT = 'vt_parent_rebuilt.json'


def rebuild_parent_ids(tasks, vt_dir, output, cfg, time_budget):
    import numpy as np
    import subprocess
    from tempfile import TemporaryDirectory

    if (float(cfg.get('ERR_LO', -3.0)), float(cfg.get('ERR_HI', 4.6))) != (-3.0, 4.6):
        raise ValueError('The parent replay needs the original VT mass window')
    if not 0 < time_budget:
        raise TimeoutError('The VT runner has no remaining time for parent reconstruction')
    masses = np.load(Path(vt_dir) / 'vt_mass.npy', mmap_mode='r', allow_pickle=False)
    selected = {}
    for mid, target, _, _, _, spectra in tasks:
        if spectra:
            first = np.searchsorted(masses, target / (1 + 4.6e-6), 'left')
            stop = np.searchsorted(masses, target / (1 - 3.0e-6), 'right')
            selected[str(mid)] = dict(target=target, n_window=int(stop - first))
    path = Path(output).with_name(REBUILT_IDS)
    with TemporaryDirectory(prefix='vt-parent-windows-') as temporary:
        windows = Path(temporary) / 'windows.json'
        windows.write_text(json.dumps({'vt': selected}, allow_nan=False))
        # The scorer already loaded the v3 casmi package. The pinned v4b reactions need a fresh interpreter.
        subprocess.run([sys.executable, str(Path(__file__).resolve()), str(windows), str(path), str(time_budget)],
                       check=True, timeout=time_budget)
    return str(path)


def run_parent_rebuild(windows, path, time_budget):
    import time
    import numpy as np

    start = time.monotonic()
    mapping, audit = reconstruct(Path('/kaggle/input'), json.loads(windows.read_bytes()))
    parents = np.lib.format.open_memmap(path, mode='w+', dtype='<i4', shape=(ROWS,))
    parents.fill(-1)
    if mapping:
        rows = np.fromiter(mapping, dtype=np.int64, count=len(mapping))
        values = np.fromiter(mapping.values(), dtype=np.int32, count=len(mapping))
        parents[rows] = values
    parents.flush()
    del parents
    report = {field: audit[field] for field in (
        'active_windows', 'candidate_release', 'transform_order_sha256', 'pool_sha256', 'union_rows',
        'singleton_rows', 'multiple_parent_rows', 'matched_rows', 'ambiguous_training_parent_rows',
    )}
    report.update(status='reconstructed', seconds=round(time.monotonic() - start, 3),
                  time_budget_seconds=time_budget, published_parent_index_used=False, isolated_reconstruction=True)
    path.with_name(RESULT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('independent VT parents', json.dumps(report, allow_nan=False), flush=True)


def patch_vt(source):
    matches = [node.value for node in ast.parse(source).body if isinstance(node, ast.Assign)
               and any(getattr(target, 'id', '') == '_VT_FILES' for target in node.targets)]
    old, = (ast.get_source_segment(source, node) for node in matches)
    modules = ast.literal_eval(old)
    runner = base64.b64decode(modules['vt_runner.py'], validate=True).decode()
    anchor = '            import pyarrow.parquet as _pq\n'
    runner = replace_once(runner, anchor,
        anchor + "            if PS.get('rebuild'):\n"
                 "                from vt_parent_rebuilt import rebuild_parent_ids\n"
                 "                _parent_cap = min(900.0, BUDGET * .2, BUDGET - (time.time() - T0))\n"
                 "                PS['pid'] = rebuild_parent_ids(tasks, VT_DIR, OUT, CFG, _parent_cap)\n")
    catcher = "            vc._PS = None; print('PARENT SPECTRA FAILED: plain channel kept', flush=True)"
    runner = replace_once(runner, catcher, "            if PS.get('rebuild'):\n"
                                            "                CFG.pop('PS', None)\n" + catcher)
    compile(runner, 'vt_runner.py', 'exec')
    bridge = '\n\n'.join((runtime_source(), f'REBUILT_IDS={REBUILT_IDS!r}\nRESULT={RESULT!r}',
                           getsource(rebuild_parent_ids), getsource(run_parent_rebuild),
                           "if __name__ == '__main__':\n"
                           "    run_parent_rebuild(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))")) + '\n'
    compile(bridge, 'vt_parent_rebuilt.py', 'exec')
    if 'vt_parent_rebuilt.py' in modules:
        raise ValueError('The original module bundle already has a parent reconstruction implementation')
    modules['vt_runner.py'] = base64.b64encode(runner.encode()).decode()
    modules['vt_parent_rebuilt.py'] = base64.b64encode(bridge.encode()).decode()
    source = replace_once(source, old, repr(modules))
    source = replace_once(source, "_ps['pid'] = _vt_find('vt_pid.npy')", "_ps['rebuild'] = True")
    original_wait = "    assert p.wait() == 0, f'vt_runner exit {p.returncode}'"
    revised_wait = ("    status = p.wait()\n"
                    f"    pid_path = os.path.join(work, {REBUILT_IDS!r})\n"
                    "    if os.path.isfile(pid_path):\n"
                    "        os.remove(pid_path)\n"
                    "    assert status == 0, f'vt_runner exit {status}'")
    source = replace_once(source, original_wait, revised_wait)
    compile(source, 'published_vt_overlay', 'exec')
    return source, sha256(bridge.encode()).hexdigest()


def build(base, owner, out):
    raw = (base / 'experiment.ipynb').read_bytes()
    meta_raw = (base / 'kernel-metadata.json').read_bytes()
    receipt = json.loads((REFS / BASE_RECEIPT).read_bytes())
    if (sha256(raw).hexdigest(), sha256(meta_raw).hexdigest()) != (PUBLIC_SHA256, receipt['metadata_sha256']):
        raise ValueError('Expected the exact published-source preflight package')
    book, meta = json.loads(raw), json.loads(meta_raw)
    if (len(book['cells']) != 31 or meta['dataset_sources'].count(PARENT_IDS) != 1
            or not meta['enable_gpu'] or not meta['is_private'] or meta['enable_internet']):
        raise ValueError('Original VT production inputs changed')
    cell = book['cells'][30]
    changed, bridge_sha = patch_vt(''.join(cell['source']))
    cell['source'] = changed.splitlines(keepends=True)
    content = json.dumps(book, ensure_ascii=False, separators=(',', ':')).encode()
    if len(content) >= 1_000_000:
        raise ValueError('Rebuilt notebook exceeds the Kaggle source limit')
    meta.update(id=f'{owner}/{SLUG}', title=SLUG,
                dataset_sources=[ref for ref in meta['dataset_sources'] if ref != PARENT_IDS])
    return write_package(out, meta, content, dict(author_source_sha256=PUBLIC_SHA256,
                         changed_author_cells=[30], parent_reconstruction_sha256=bridge_sha,
                         published_parent_index_used=False, new_model_requests=0,
                         outputs=[RESULT, 'vt_lists.json', 'submission.csv']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', choices=('ccjjllt', 'qingyu1232', 'zhuating', 'jiyujia'), default='ccjjllt')
    args = parser.parse_args()
    print(json.dumps(build(args.base, args.owner, args.out), allow_nan=False))
