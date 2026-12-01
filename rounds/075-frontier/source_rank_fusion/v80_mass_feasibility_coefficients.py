"""Export only the three frozen MB110 ranker vectors after reproducing their held-control seal."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pluskal_v80_acquisition_archive import write_package
import v80_mass_feasibility_transfer as original


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-v80-mass-feasibility-coefficients'
OUT = 'v80_mass_feasibility_coefficients.json'


def export(cfg, previous):
    from tempfile import TemporaryDirectory
    import numpy as np

    with TemporaryDirectory() as scratch:
        path = Path(scratch)
        vectors = fit_and_predict(cfg, path)
        actual_seal = sha256((path / SEAL).read_bytes()).hexdigest()
        actual_rows = sha256((path / ORDERS).read_bytes()).hexdigest()
    if (actual_seal, actual_rows) != (previous['seal'], previous['orders']):
        raise ValueError('Rebuilt predictions do not reproduce the frozen fit exactly')
    names = ARMS[1:-1]
    if (len(vectors) != len(names) or [len(vector) for vector in vectors] != [5, 7, 18]
            or not all(np.isfinite(vector).all() for vector in vectors)):
        raise ValueError('Unexpected ranker coefficients')
    coefficients = {name: vector.tolist() for name, vector in zip(names, vectors, strict=True)}
    result = dict(status='exported', original_fit=previous, output_contains_calibration_rows=False,
                  output_contains_candidate_rows=False, competition_submission=False,
                  fit_cases=38, coefficients=coefficients)
    print(json.dumps(dict(aggregate_sha256=dump(out / OUT, result), fit_cases=result['fit_cases'])), flush=True)


def build(out, original_source):
    receipt = json.loads((REFS / '075-v80-mass-feasibility-fit-2026-11-30.json').read_bytes())
    proof = receipt['result']
    ref = f'{original.OWNER}/{original.SLUG}/1'
    if (receipt['status'], receipt['ref'], proof['fit_cases'], proof['held_labels_mounted']) != ('VERIFIED_FIT', ref, 38, False):
        raise ValueError('Require the originally verified frozen MB110 fit')
    previous = dict(ref=ref, seal=receipt['aggregate_sha256'], orders=proof['orders_sha256'])
    with TemporaryDirectory() as scratch:
        directory = Path(scratch) / 'original'
        spec = original.build('fit', directory)
        meta = json.loads((directory / 'kernel-metadata.json').read_bytes())
    pristine = original_source.read_bytes()
    if (spec['ref'] != ref or spec['mounts'] != receipt['kernel_sources']
            or spec['metadata_sha256'] != receipt['metadata_sha256']
            or sha256(pristine).hexdigest() != receipt['runtime_sha256']):
        raise ValueError('The original source or sealed fit inputs changed')
    parsed = ast.parse(pristine)
    fit, call = parsed.body[-2:]
    if (not isinstance(fit, ast.FunctionDef) or fit.name != 'fit_and_predict'
            or not isinstance(call, ast.Expr) or not isinstance(call.value, ast.Call)
            or ast.literal_eval(call.value.args[0]) != proof['config']):
        raise ValueError('Unexpected final function or frozen fit configuration')
    cfg = ast.literal_eval(call.value.args[0])
    prefix, _ = pristine.decode().rsplit('\nfit_and_predict(', 1)
    signature = 'def fit_and_predict(cfg):'
    if prefix.count(signature) != 1:
        raise ValueError('Unexpected frozen fit signature')
    prefix = prefix.replace(signature, 'def fit_and_predict(cfg, out):').rstrip() + '\n    return models'
    source = '\n\n'.join((prefix, f'OUT={OUT!r}', getsource(export),
                            f'export({cfg!r}, {previous!r})')) + '\n'
    compile(source, SLUG, 'exec')
    meta.update(id=f'{original.OWNER}/{SLUG}', title=SLUG)
    return write_package(out, meta, source.encode(),
                         dict(observer_output=OUT, held_labels_in_runtime=False,
                              calibration_labels_mounted=True, timeout_seconds=1200))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--original-source', required=True, type=Path)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
