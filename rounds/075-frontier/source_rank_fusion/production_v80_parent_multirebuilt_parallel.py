"""Replay the independent VT parent index with up to four CPU workers."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
import production_v80_parent_multirebuilt as serial


OWNER = 'jiyujia'
SLUG = 'enveda-075-v80-parent-parallel'
REPORT = 'vt_parent_parallel_bench.json'
WORKER_ENV = 'ENVEDA_VT_MULTI_WORKERS'
SERIAL_RECEIPT = '075-v80-parent-multirebuilt-bench-2026-11-30.json'


def _solve_multi_row(row):
    return _active_multi_lookup(row)


def map_multi_rows(rows, lookup, workers):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    if workers == 1 or not rows:
        return [(row, parent) for row in rows if (parent := lookup(row)) is not None]
    global _active_multi_lookup
    _active_multi_lookup = lookup
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('fork')) as pool:
            return [(row, parent) for row, parent in zip(rows, pool.map(_solve_multi_row, rows, chunksize=24),
                                                         strict=True) if parent is not None]
    finally:
        _active_multi_lookup = None


def run_multi_process(windows, destination, budget):
    import os
    import signal
    import subprocess

    command = [sys.executable, str(Path(__file__).resolve()), '--multiple', str(windows), str(destination)]
    with subprocess.Popen(command, start_new_session=True) as process:
        try:
            code = process.wait(timeout=budget)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)


def patch_bridge(source):
    old = '''    pairs = []
    for row in multi:
        first, stop = map(int, offsets[row:row + 2])
        text = bytes(smiles[first:stop]).decode('ascii')
        parent = minimum_literal_parent(text, int(masks[row]), names, reactions, deltas, masses, pids, parse_parent)
        if parent is not None:
            pairs.append((row, parent))
'''
    new = '''    import os

    def lookup(row):
        first, stop = map(int, offsets[row:row + 2])
        text = bytes(smiles[first:stop]).decode('ascii')
        return minimum_literal_parent(text, int(masks[row]), names, reactions, deltas, masses, pids, parse_parent)

    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    requested = int(os.environ.get(WORKER_ENV, '4'))
    workers = max(1, min(requested, available, 4))
    pairs = map_multi_rows(multi, lookup, workers)
'''
    source = replace_once(source, old, new)
    source = replace_once(source, 'multiple_unresolved=len(multi) - len(pairs), seconds=',
                          'multiple_unresolved=len(multi) - len(pairs), workers=workers, seconds=')
    source = replace_once(source, "        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--multiple', str(windows), str(multi_path)],\n"
                          '                       check=True, timeout=budget)\n',
                          '        run_multi_process(windows, multi_path, budget)\n')
    header = '\n\n'.join((f'WORKER_ENV={WORKER_ENV!r}\n_active_multi_lookup=None',
                          *map(getsource, (_solve_multi_row, map_multi_rows, run_multi_process))))
    source = replace_once(source, '\ndef minimum_literal_parent(', '\n' + header + '\n\ndef minimum_literal_parent(')
    compile(source, 'vt_parent_rebuilt.py', 'exec')
    return source


def paired_bench(root, out, cfg, reference_sha):
    import os
    from tempfile import TemporaryDirectory

    results = {}
    previous = os.environ.get(WORKER_ENV)
    try:
        for name, workers in (('serial', 1), ('parallel', 4)):
            os.environ[WORKER_ENV] = str(workers)
            with TemporaryDirectory(prefix=f'vt-parent-{name}-') as directory:
                path = Path(directory)
                benchmark(root, path, cfg)
                results[name] = json.loads((path / BENCH_OUTPUT).read_bytes())
    finally:
        if previous is None:
            os.environ.pop(WORKER_ENV, None)
        else:
            os.environ[WORKER_ENV] = previous
    matched = ('singleton_assignments', 'minimum_assignments', 'windows_ref', 'production_bridge_sha256')
    if any(results['serial'][name] != results['parallel'][name] for name in matched):
        raise ValueError('The tested worker pools reconstructed different comparison scopes')
    start, finish = (results[name]['benchmark_seconds'] for name in ('serial', 'parallel'))
    report = dict(status='verified', no_labels=True, competition_submission=False, rows_exported=False,
                  reference_sha256=reference_sha, paired_seconds={name: result['benchmark_seconds']
                                                                  for name, result in results.items()},
                  speed_ratio=start / finish, tests=results)
    (out / REPORT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, allow_nan=False), flush=True)


def package(smoke, out, stage, owner=None):
    refs = serial.singleton.REFS
    original = json.loads((refs / SERIAL_RECEIPT).read_bytes())
    baseline = original['result']
    if (original['status'] not in {'VERIFIED_BENCH', 'VERIFIED_BENCHMARK'}
            or (original['kaggle_status'], baseline['exact_singleton_index'], baseline['exact_minimum_index'],
                baseline['competition_submission']) != ('COMPLETE', True, True, False)):
        raise ValueError('Require the verified sequential benchmark before preparing the faster variant')

    book = json.loads((smoke / 'experiment.ipynb').read_bytes())
    cell = ''.join(book['cells'][30]['source'])
    (assignment,) = (node.value for node in ast.parse(cell).body if isinstance(node, ast.Assign)
                     and any(getattr(target, 'id', '') == '_VT_FILES' for target in node.targets))
    encoded = ast.get_source_segment(cell, assignment)
    modules = ast.literal_eval(encoded)
    bridge = base64.b64decode(modules['vt_parent_rebuilt.py'], validate=True)
    if sha256(bridge).hexdigest() != baseline['production_bridge_sha256']:
        raise ValueError('The smoke bridge and exact sequential index benchmark are different')
    new_bridge = patch_bridge(bridge.decode()).encode()
    modules['vt_parent_rebuilt.py'] = base64.b64encode(new_bridge).decode()
    book['cells'][30]['source'] = replace_once(cell, encoded, repr(modules)).splitlines(keepends=True)
    notebook = json.dumps(book, ensure_ascii=False, separators=(',', ':')).encode()
    if len(notebook) >= 1_000_000:
        raise ValueError('The packaged bridge exceeds the notebook source limit')
    bridge_pin = sha256(new_bridge).hexdigest()
    if stage == 'smoke':
        metadata = json.loads((smoke / 'kernel-metadata.json').read_bytes())
        owner = owner or metadata['id'].split('/')[0]
        metadata.update(id=f'{owner}/{SLUG}', title=SLUG)
        return write_package(out, metadata, notebook, dict(parent_reconstruction_sha256=bridge_pin,
                                                            outputs=[serial.OUTPUT, 'submission.csv']))

    with TemporaryDirectory(prefix='vt-parent-parallel-package-') as work:
        work = Path(work)
        (work / 'experiment.ipynb').write_bytes(notebook)
        base = work / 'bench'
        frozen = serial.build_benchmark(work, base)
        runtime = (base / 'run.py').read_text()
        metadata = json.loads((base / 'kernel-metadata.json').read_bytes())
    if frozen['production_bridge_sha256'] != bridge_pin or serial.singleton.PARENT_IDS in metadata['dataset_sources']:
        raise ValueError('The speed check must run the exact production bridge without the author PID vector')
    marker = "\nif __name__ == '__main__':\n"
    prefix, dispatch = runtime.split(marker, 1)
    call = "        benchmark(Path('/kaggle/input'), Path('/kaggle/working'), "
    if dispatch.count(call) != 1:
        raise ValueError('The benchmark entry changed')
    dispatch = replace_once(dispatch, call, call.replace('benchmark', 'paired_bench'))
    line, ending = dispatch.split('\n', 2)[1:]
    dispatch = dispatch.splitlines()[0] + '\n' + line[:-1] + f', {original["aggregate_sha256"]!r})\n' + ending
    runtime = prefix + '\n\n' + f'REPORT={REPORT!r}\n' + getsource(paired_bench) + marker + dispatch
    slug = SLUG + '-bench'
    compile(runtime, slug, 'exec')
    metadata.update(id=f'{OWNER}/{slug}', title=slug)
    return write_package(out, metadata, runtime.encode(), dict(parent_reconstruction_sha256=bridge_pin,
                                                               outputs=[REPORT], labels_mounted=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('benchmark', 'smoke'))
    parser.add_argument('--smoke', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', choices=('jiyujia', 'qingyu1232', 'zhuating', 'ccjjllt'))
    print(json.dumps(package(**vars(parser.parse_args())), allow_nan=False))
