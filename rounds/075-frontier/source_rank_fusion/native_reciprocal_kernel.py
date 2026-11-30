"""Fit spectrum–structure interaction kernels on disjoint measured isomer pairs."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re

import native_reciprocal_pair_fit as paired


HERE = Path(__file__).resolve().parent
FIT_SLUG = 'enveda-075-native-reciprocal-kernel-fit'
SCORE_SLUG = 'enveda-075-native-reciprocal-kernel-score'
WEIGHTS = 'native_reciprocal_kernel.npz'
MANIFEST = 'native_reciprocal_kernel_fit.json'
RESULT = 'native_reciprocal_kernel_result.json'
ROWS = 'native_reciprocal_kernel_rows.json'
ARMS = ('endpoint', 'reciprocal', 'shuffled_alignment')
RIDGE = 0.1
PROTOCOL = ('Use the same two held spectra, candidate fingerprints and shared precursor as the neural control. '
            'Fit the interaction of a fragment/loss spectrum kernel and a structure kernel. Compare individual '
            'spectrum-to-structure margins with the symmetric assignment margin, using identical kernels and ridge '
            'strength. A fixed shuffled assignment is a fit null. Report fixed measured, swapped and empty spectra.')


def kernel_features(inputs, spec, role):
    import numpy as np
    from scipy.sparse import csr_matrix

    seal, pairs, ids, weights, candidates, fingerprints = read_pairs(inputs, spec['ref'], spec['sha256'], role)
    n = len(pairs)
    ids, weights = ids.reshape(n * 2, -1), weights.reshape(n * 2, -1)
    row, col = np.nonzero(ids)
    physical = csr_matrix((weights[row, col], (row, ids[row, col] - 1)), shape=(2 * n, 2 * BINS), dtype=np.float64)
    norm = np.sqrt(physical.multiply(physical).sum(axis=1).A1)
    if not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError('The measured spectral representation has an empty or nonfinite row')
    physical = physical.multiply(1 / norm[:, None]).tocsr()
    chemistry = fingerprints[candidates].astype(np.float64)
    chemistry /= np.linalg.norm(chemistry, axis=-1, keepdims=True)
    delta = chemistry[:, 0, :] - chemistry[:, 1, :]
    return seal, pairs, physical, delta


def solve_kernel(spectra, structure, multiplicity, targets):
    import numpy as np
    from scipy.linalg import solve

    gram = (spectra @ spectra.T).toarray()
    gram *= structure @ structure.T
    scale = gram.diagonal().mean()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('The interaction kernel has no measured variation')
    gram.flat[::len(gram) + 1] += RIDGE * scale * multiplicity
    coef = solve(gram, targets, assume_a='pos')
    if not np.isfinite(coef).all():
        raise ValueError('The fitted kernel coefficients are not finite')
    return coef, float(scale)


def fit_kernel(inputs, out, pins):
    import numpy as np

    started = monotonic()
    seal, pairs, physical, delta = kernel_features(inputs, pins['train'], 'train')
    if len(pairs) != 665:
        raise ValueError('The same fixed 665 training pairs are required')
    formulas = Counter(p['neutral_formula'] for p in pairs)
    multiplicity = np.array([formulas[p['neutral_formula']] for p in pairs])
    endpoint_delta = np.stack((delta, -delta), axis=1).reshape(2 * len(pairs), FINGERPRINT)
    endpoint, endpoint_scale = solve_kernel(physical, endpoint_delta, np.repeat(multiplicity * 2, 2), np.ones(2 * len(pairs)))
    assignment = (physical[::2] - physical[1::2]) / 2
    rng = np.random.default_rng(SEED)
    targets = np.column_stack((np.ones(len(pairs)), rng.choice((-1., 1.), size=len(pairs))))
    coefficients, reciprocal_scale = solve_kernel(assignment, delta, multiplicity, targets)
    out.mkdir(parents=True, exist_ok=True)
    path = out / WEIGHTS
    np.savez_compressed(path, data=physical.data, indices=physical.indices, indptr=physical.indptr, delta=delta,
                        endpoint=endpoint, reciprocal=coefficients[:, 0], shuffled_alignment=coefficients[:, 1])
    result = dict(status='sealed', scope='fit_only', policy=PROTOCOL, train=pins['train'], train_pairs=len(pairs),
                  formula_count=len(formulas), polarity_balance=int((targets[:, 1] > 0).sum()), ridge=RIDGE,
                  endpoint_scale=endpoint_scale, reciprocal_scale=reciprocal_scale, loss='weighted kernel ridge',
                  pair_selection_sha256=seal['pair_selection_sha256'], held_formula_sha256=seal['held_formula_sha256'],
                  weights=artifact(path), competition_submission=False, seconds=round(monotonic() - started, 3))
    (out / MANIFEST).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def predict_margins(held, held_delta, weights):
    import numpy as np
    from scipy.sparse import csr_matrix

    n = len(weights['delta'])
    physical = csr_matrix((weights['data'], weights['indices'], weights['indptr']), shape=(2 * n, 2 * BINS))
    original_overlap = (held @ physical.T).toarray()
    structure_overlap = held_delta @ weights['delta'].T
    overlap = original_overlap.reshape(len(held_delta), 2, 2 * n)
    endpoints = np.stack((structure_overlap, -structure_overlap), axis=-1).reshape(len(held_delta), 1, 2 * n)
    entry_sign = np.array([1., -1.])[None, :]
    margins = {'endpoint': ((overlap * endpoints) @ weights['endpoint']) * entry_sign}
    assignment_overlap = (overlap[:, :, ::2] - overlap[:, :, 1::2]) / 2
    interaction = assignment_overlap * structure_overlap[:, None, :]
    for arm in ('reciprocal', 'shuffled_alignment'):
        margins[arm] = (interaction @ weights[arm]) * entry_sign
    return margins


def grade_kernel(inputs, out, pins):
    import numpy as np

    started = monotonic()
    path = mounted(inputs, pins['fit']['ref'], MANIFEST)
    fit = load_json(path, pins['fit']['sha256'])
    seal, pairs, physical, delta = kernel_features(inputs, pins['held'], 'validation')
    if (fit['status'] != 'sealed' or fit['scope'] != 'fit_only' or fit['policy'] != PROTOCOL
            or fit['competition_submission'] is not False or fit['train_pairs'] != 665 or fit['ridge'] != RIDGE
            or fit['train']['sha256'] == pins['held']['sha256'] or len(pairs) != 59
            or any(seal[k] != fit[k] for k in ('pair_selection_sha256', 'held_formula_sha256'))):
        raise ValueError('The fit and held roles do not belong to the same independent measured split')
    with np.load(check_file(path.with_name(WEIGHTS), fit['weights']), allow_pickle=False) as weights:
        real = predict_margins(physical, delta, weights)
        empty = predict_margins(physical * 0, delta, weights)
    if any(not np.isfinite(values).all() for values in real.values()) or any(np.any(v) for v in empty.values()):
        raise ValueError('A candidate-only score survived the exact empty-spectrum control')
    rows = [dict(pair_id=p['pair_id'], formula=p['neutral_formula'], eV=p['collision_energy_ev'],
                 morgan_tanimoto=p['morgan_tanimoto'], shared_scaffold=p['shared_scaffold']) for p in pairs]
    for arm in ARMS:
        measured = real[arm]
        swapped = -measured[:, ::-1]
        for row, a, b, c in zip(rows, measured.tolist(), swapped.tolist(), empty[arm].tolist(), strict=True):
            row[f'{arm}_real'], row[f'{arm}_swap'], row[f'{arm}_zero'] = a, b, c
    metrics = {arm: {view: compare(rows, f'{arm}_{view}', None) for view in ('real', 'swap', 'zero')} for arm in ARMS}
    contrasts = {f'{arm}_vs_{control}': compare(rows, f'{arm}_real', f'{control}_real') for arm, control in
                 (('reciprocal', 'endpoint'), ('reciprocal', 'shuffled_alignment'))}
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    table.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False) + '\n')
    result = dict(status='scored', policy=PROTOCOL, held_pairs=len(rows), fit=pins['fit'], held=pins['held'],
                  metrics=metrics, contrasts=contrasts, rows=artifact(table), competition_submission=False,
                  seconds=round(monotonic() - started, 3), scope='Assignment conditional on two known isomers.')
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(metrics, allow_nan=False), flush=True)


def build(role, out, fit_pin):
    base = paired.base
    reference = json.loads((HERE.parents[2] / 'data/references/075-native-reciprocal-assignment-2026-11-29.json').read_bytes())
    train, held = (reference['data'][role] for role in ('train', 'validation'))
    for record, split, count in ((train, 'train', 665), (held, 'validation', 59)):
        if (record['ref'] != f'jiyujia/{paired.DATA_PREFIX}-{split}/1' or record['seal']['role'] != split
                or record['seal']['reciprocal_pairs'] != count or record['seal']['competition_submission'] is not False):
            raise ValueError('Require the sealed measured pair roles')
    if any(train['seal'][k] != held['seal'][k] for k in ('pair_selection_sha256', 'held_formula_sha256', 'external_exclusion')):
        raise ValueError('Train and held data use different isolation policies')
    train_spec, held_spec = ({k: item[k] for k in ('ref', 'sha256')} for item in (train, held))
    if role == 'fit':
        if fit_pin is not None:
            raise ValueError('The fitting process must use only the training pairs')
        pins, mounts = dict(train=train_spec), [train['ref']]
        entry, slug, outputs = fit_kernel, FIT_SLUG, [MANIFEST, WEIGHTS]
        specific = [solve_kernel, fit_kernel]
    else:
        if not re.fullmatch('[a-f0-9]{64}', fit_pin or ''):
            raise ValueError('Scoring requires the exact immutable fit receipt')
        fit_ref = f'jiyujia/{FIT_SLUG}/1'
        pins, mounts = dict(fit=dict(ref=fit_ref, sha256=fit_pin), held=held_spec), [fit_ref, held['ref']]
        entry, slug, outputs = grade_kernel, SCORE_SLUG, [RESULT, ROWS]
        specific = [paired.pair_metrics, paired.compare, predict_margins, grade_kernel]
    constants = {name: globals()[name] for name in ('WEIGHTS', 'MANIFEST', 'RESULT', 'ROWS', 'ARMS', 'RIDGE', 'PROTOCOL')}
    constants.update({name: getattr(paired, name) for name in ('DATA_SEAL', 'STRUCTURES', 'SCANS', 'PAIRS', 'SOURCE', 'INSTRUMENT', 'ADDUCT')})
    constants.update({name: getattr(base, name) for name in ('PEAKS', 'BINS', 'BIN_WIDTH', 'FINGERPRINT', 'SEED')})
    methods = [base.digest, base.mounted, base.check_file, base.artifact, base.binned,
               paired.load_json, paired.read_pairs, kernel_features, *specific]
    runtime = '\n\n'.join(('import os\nos.environ["OPENBLAS_NUM_THREADS"] = "4"\nos.environ["OMP_NUM_THREADS"] = "4"\n'
                           'from collections import Counter, defaultdict\nfrom hashlib import file_digest\n'
                           'from math import fsum, isfinite\nfrom pathlib import Path\nfrom random import Random\n'
                           'from time import monotonic\nimport json',
                           '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
                           *(getsource(f) for f in methods),
                           f'{entry.__name__}(Path("/kaggle/input"), Path("/kaggle/working"), {pins!r})\n'))
    compile(runtime, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=[], docker_image=base.IMAGE)
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', mounts=mounts, outputs=outputs,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('fit', 'score'))
    cli.add_argument('--fit-pin')
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
