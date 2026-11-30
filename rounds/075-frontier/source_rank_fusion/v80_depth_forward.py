"""Run the original two offline forward predictors on the sealed C34 request."""

import argparse
from hashlib import file_digest, sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from signal import SIGKILL
import subprocess
import sys
from time import monotonic

from v80_depth_apply import finite_score


MODEL_PINS = {
    'ice': ('casmi26-iceberg', 'fuse.py', {
        'fuse.py': '6d1bdf0c63ff8844d6994bb83cdadf07951ee40ed87ea5a2d870577c6fc76bb1',
        'ice_runner.py': 'dc0d5d1e14053e2e7d9088817c620d6615372abc3afdd02be2fc7ff9ee0b2802',
        'ckpt/gen.pt': 'deef0451c1870d2125653bb212c9d95c5b5d9bf80156dfa9b22fedda7db49bea',
        'ckpt/inten.pt': 'c49e330e049d3a8b0095026ed694fcf70045c24305354853732aaa5f89d55068',
    }),
    'gl': ('casmi26-glacier', 'gl_fuse.py', {
        'gl_fuse.py': 'ea390f5f29705c015f39c509cc2b86e6a360d0bb90db61c87c507068f38ae58e',
        'gl_runner.py': '5c4f74313ac54263d05d987c39d012d81ec57c5f35e1095ecd49a5bcb6440fca',
        'ckpt/glacier.pt': '9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12',
    }),
}
GRACE_SECONDS = 45


def read_native(kind, work):
    """Read one successful native model output and check its accepted candidate roster."""
    request_path = work / f'{kind}_in.json'
    score_path = work / f'{kind}_out.json'
    meta = json.loads(score_path.with_suffix('.json.meta.json').read_bytes())
    rows = json.loads(request_path.read_bytes())
    scores = json.loads(score_path.read_bytes())
    expected = {row['mid']: set(row['cands']) for row in rows}
    if (meta['status'] != 'ok' or meta['device'] != 'cuda' or len(rows) != len(expected)
            or expected.keys() != scores.keys() or meta['n_mols'] != len(rows)
            or meta['n_cands'] != sum(len(row['cands']) for row in rows)
            or any(len(row['cands']) != len(expected[row['mid']]) for row in rows)):
        raise ValueError(f'Incomplete native {kind} output')
    finite = 0
    for mid, score in scores.items():
        if (not isinstance(score, dict) or set(score) != expected[mid]
                or any(x is not None and not finite_score(x) for x in score.values())):
            raise ValueError(f'Invalid native {kind} scores for {mid}')
        finite += sum(value is not None for value in score.values())
    if finite != meta['n_scored']:
        raise ValueError(f'Invalid native {kind} finite score count')
    return request_path, scores, {k: meta[k] for k in ('device', 'n_mols', 'n_cands', 'n_scored', 'rdkit', 'torch')}


def mounted_models(inputs):
    packages = {}
    for kind, (directory, wrapper, hashes) in MODEL_PINS.items():
        matches = [p.parent for p in inputs.rglob(wrapper) if directory in p.parts
                   and 'casmi26-attributed-v4g-reproduction-assets' in p.parts]
        package, = matches
        for name, expected in hashes.items():
            with (package / name).open('rb') as stream:
                if file_digest(stream, 'sha256').hexdigest() != expected:
                    raise ValueError(f'Physical {kind} asset differs: {name}')
        packages[kind] = package
    return packages


def wrapper_wire(plan, path, spectral_array_bytes):
    """Check the exact wire representation used by the original json.dumps wrappers."""
    wire = json.dumps(json.loads(plan['request_bytes'])).encode()
    path.write_bytes(wire)
    actual = {mid: sha256(raw).hexdigest() for mid, raw in spectral_array_bytes(path).items()}
    if actual != {mid: row['spectra_sha256'] for mid, row in plan['queries'].items()}:
        raise ValueError('Physical wrapper serialization would change the original spectral bytes')
    return wire


def run_depth_models(plan, *, work, inputs, deadline, spectral_array_bytes):
    packages = mounted_models(inputs)
    site = work / 'ice_site'
    wheels = packages['ice'] / 'wheels'
    wheel_names = sorted((*wheels.glob('*.whl.ice'), *wheels.glob('*.whl')))
    if not wheel_names or (site / '.ice_site_ok').read_text() != '\n'.join(p.name for p in wheel_names):
        raise ValueError('Physical forward models require the original offline wheel site')
    side = work / 'c34_depth_forward'
    side.mkdir(exist_ok=False)
    request = side / 'request.json'
    wire = wrapper_wire(plan, request, spectral_array_bytes)
    scores, receipt = {}, {}
    environment = dict(os.environ, NUMBA_CACHE_DIR=str(work / 'numba_cache'))
    for remaining, kind in zip((2, 1), ('gl', 'ice'), strict=True):
        # Let the second model use the unused portion of the first model's allowance.
        wall = (deadline - monotonic()) / remaining
        budget = int(wall) - GRACE_SECONDS - 10
        if budget <= 0:
            raise TimeoutError(f'No time remains for supplemental {kind} predictions')
        dest = side / f'{kind}_work'
        command = [sys.executable, str(Path(__file__).resolve()), kind, str(packages[kind]), str(site),
                   str(wheels), str(request), str(dest), str(budget)]
        start = monotonic()
        with subprocess.Popen(command, cwd=side, env=environment, start_new_session=True) as proc:
            try:
                code = proc.wait(timeout=wall)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                try:
                    os.killpg(proc.pid, SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                if isinstance(exc, subprocess.TimeoutExpired):
                    raise TimeoutError(f'Supplemental {kind} reached the notebook time limit') from exc
                raise
        if code:
            raise RuntimeError(f'Supplemental {kind} wrapper returned {code}')
        actual, scores[kind], meta = read_native(kind, dest)
        if actual.read_bytes() != wire:
            raise ValueError(f'The actual supplemental {kind} request differs from its sealed bytes')
        receipt[kind] = dict(**meta, duration_s=round(monotonic() - start, 2), budget_s=budget)
    return scores, dict(models=receipt, request_sha256=sha256(wire).hexdigest())


def worker(kind, package, site, wheels, request, dest, budget):
    name = MODEL_PINS[kind][1]
    spec = spec_from_file_location(Path(name).stem, package / name)
    module = module_from_spec(spec)
    sys.path.insert(0, str(package))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    dest.mkdir()
    rows = json.loads(request.read_bytes())
    options = dict(workdir=str(dest), site=str(site), device='cuda', budget_s=budget, grace_s=GRACE_SECONDS,
                   extra_args=['--any-rdkit'])
    if kind == 'ice':
        module.run_ice(str(package), rows, **options)
    else:
        module.run_gl(str(package), rows, wheels=str(wheels), **options)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=MODEL_PINS)
    for name in ('package', 'site', 'wheels', 'request', 'dest'):
        parser.add_argument(name, type=Path)
    parser.add_argument('budget', type=int)
    worker(**vars(parser.parse_args()))
