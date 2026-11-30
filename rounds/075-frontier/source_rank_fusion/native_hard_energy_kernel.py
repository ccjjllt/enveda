"""Separate-fit test of collision-energy labels on sealed hard measured isomers."""

import argparse
import json
from hashlib import sha256
from inspect import getsource
from pathlib import Path
import re

import native_hard_collision_energy as acquisition
import native_reciprocal_kernel as kernel
import native_reciprocal_pair_fit as paired


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-hard-energy-kernel'
MANIFEST = 'native_hard_energy_kernel_fit.json'
WEIGHTS = 'native_hard_energy_kernel_weights.npz'
RESULT = 'native_hard_energy_kernel_result.json'
ROWS = 'native_hard_energy_kernel_rows.json'
ARMS = ('anchor', 'pooled', 'ordered')
VIEWS = ('real', 'swap', 'zero')
POLICY = ('Use the same hard pairs with at least one matched 20 or 60 eV spectrum on each isomer for every arm. '
          'Freeze the 40 eV anchor and compare the anchor alone, the normalized sum of normalized observed scan '
          'vectors, and the normalized concatenation in fixed 20/40/60 eV slots. Fit the same endpoint interaction '
          'ridge kernel with formula weighting to each representation. Swap isomer spectra and zero the entire '
          'representation as negative controls. In the fully observed subgroup reverse the 20 and 60 eV slots '
          'at scoring while retaining the same scans, fitted model, 40 eV anchor, and candidate pair.')


def normalize_rows(matrix, allow_missing=False):
    import numpy as np

    norms = np.sqrt(matrix.multiply(matrix).sum(axis=1).A1)
    if not np.isfinite(norms).all() or (not allow_missing and np.any(norms <= 0)):
        raise ValueError('A measured representation is empty or nonfinite')
    inverse = np.divide(1., norms, out=np.zeros_like(norms), where=norms > 0)
    return matrix.multiply(inverse[:, None]).tocsr()


def energy_features(inputs, spec, role):
    import numpy as np
    import pyarrow.parquet as pq
    from scipy.sparse import csr_matrix, hstack

    anchor, pairs, ids, weights, candidates, fingerprints = read_pairs(
        inputs, spec['anchor']['ref'], spec['anchor']['sha256'], role)
    path = mounted(inputs, spec['sidecar']['ref'], SIDE_SEAL)
    side = load_json(path, spec['sidecar']['sha256'])
    if (side['status'] != 'sealed' or side['role'] != role or side['anchor'] != spec['anchor']
            or side['anchor_pairs'] != len(pairs) or side['anchor_eV'] != 40 or side['ppm'] != 10
            or side['allowed_eV'] != [20, 40, 60] or side['raw_row_reuse'] != 0
            or side['pair_selection_sha256'] != anchor['pair_selection_sha256']
            or side['source_archive'] != anchor['source_archive'] or side['source_audit'] != anchor['source_audit']
            or side['models_trained'] != 0 or side['competition_submission'] is not False):
        raise ValueError('Collision-energy sidecar does not belong to the exact independent anchor role')
    extra = pq.read_table(check_file(path.with_name(SIDECAR), side['outputs'][SIDECAR])).to_pylist()
    if len(extra) != side['extra_rows']:
        raise ValueError('The number of extra measured pairs changed')
    index = {p['pair_id']: i for i, p in enumerate(pairs)}
    support = [{40} for _ in pairs]
    coordinates = {20: ([], [], []), 60: ([], [], [])}
    rows = set()
    for item in extra:
        i, energy = index[item['pair_id']], item['collision_energy_ev']
        pair = pairs[i]
        mz = [item[f'precursor_mz_{s}'] for s in ('a', 'b')]
        if (item['split'] != role or energy not in coordinates or energy in support[i]
                or any(not 0 <= item[k] <= 10 for k in ('mass_delta_ppm', 'to_anchor_ppm_a', 'to_anchor_ppm_b'))
                or any(not isfinite(x) or x <= 0 for x in mz) or pair['collision_energy_ev'] != 40):
            raise ValueError('An appended scan pair has unmatched measured conditions')
        support[i].add(energy)
        rr, cc, vv = coordinates[energy]
        midpoint = sum(mz) / 2
        for offset, suffix in enumerate(('a', 'b')):
            raw = item[f'parquet_row_{suffix}']
            if (raw in rows or item[f'anchor_scan_{suffix}'] != pair[f'scan_{suffix}']
                    or item[f'structure_{suffix}'] != pair[f'structure_{suffix}']):
                raise ValueError('Additional scan changed the selected pair or duplicates a raw row')
            rows.add(raw)
            scan = {name: item[f'{name}_{suffix}'] for name in PEAK_COLUMNS}
            channels, values = binned(scan, precursor=midpoint)
            nz = channels > 0
            rr.extend([2 * i + offset] * int(nz.sum()))
            cc.extend(channels[nz] - 1)
            vv.extend(values[nz])
    coverage = Counter(','.join(map(str, sorted(energies))) for energies in support)
    if dict(coverage) != side['coverage'][role]:
        raise ValueError('The measured coverage does not reproduce the sealed counts')
    keep = np.array([i for i, energies in enumerate(support) if len(energies) > 1], dtype=np.int64)
    if not len(keep):
        raise ValueError('No paired support with a second measured collision energy')
    complete = np.array([len(support[i]) == 3 for i in keep], dtype=bool)
    kept_endpoints = (2 * keep[:, None] + np.array([0, 1])).ravel()
    shape = (len(pairs) * 2, 2 * BINS)
    ids = ids.reshape(shape[0], -1)
    weights = weights.reshape(ids.shape)
    ri, ci = np.nonzero(ids)
    center = csr_matrix((weights[ri, ci], (ri, ids[ri, ci] - 1)), shape=shape, dtype=np.float64)
    center = normalize_rows(center[kept_endpoints])
    sides = []
    for energy in (20, 60):
        rr, cc, vv = coordinates[energy]
        side_matrix = csr_matrix((vv, (rr, cc)), shape=shape, dtype=np.float64)[kept_endpoints]
        expected = np.repeat([energy in support[i] for i in keep], 2)
        if not np.array_equal(side_matrix.getnnz(axis=1) > 0, expected):
            raise ValueError('A measured energy slot has empty peaks or appears without a scan')
        sides.append(normalize_rows(side_matrix, allow_missing=True))
    low, high = sides
    pooled = normalize_rows(low + center + high)
    ordered = normalize_rows(hstack((low, center, high), format='csr'))
    reversed_order = normalize_rows(hstack((high, center, low), format='csr'))
    chemistry = fingerprints[candidates[keep]].astype(np.float64)
    chemistry /= np.linalg.norm(chemistry, axis=-1, keepdims=True)
    return (anchor, dict(coverage), [pairs[i] for i in keep], complete, chemistry[:, 0] - chemistry[:, 1],
            dict(anchor=center, pooled=pooled, ordered=ordered), reversed_order)


def fit(inputs, out, pins):
    import numpy as np

    start = monotonic()
    anchor, coverage, pairs, complete, structures, arms, _ = energy_features(inputs, pins['train'], 'train')
    formulas = Counter(p['neutral_formula'] for p in pairs)
    multipliers = np.repeat([2 * formulas[p['neutral_formula']] for p in pairs], 2)
    delta = np.stack((structures, -structures), axis=1).reshape(2 * len(pairs), FINGERPRINT)
    saved = {'delta': delta}
    scales = {}
    for arm, physical in arms.items():
        coef, scales[arm] = solve_kernel(physical, delta, multipliers, np.ones(len(delta)))
        saved.update({f'{arm}_{name}': value for name, value in
                      dict(data=physical.data, indices=physical.indices, indptr=physical.indptr, coef=coef).items()})
    path = out / WEIGHTS
    np.savez_compressed(path, **saved)
    report = dict(status='sealed', scope='fit_only', policy=POLICY, ridge=RIDGE, train=pins['train'],
                  pair_selection_sha256=anchor['pair_selection_sha256'], held_formula_sha256=anchor['held_formula_sha256'],
                  coverage=coverage, pairs=len(pairs), formulas=len(formulas), complete_pairs=int(complete.sum()),
                  scales=scales, outputs={WEIGHTS: artifact(path)}, competition_submission=False,
                  seconds=round(monotonic() - start, 3))
    (out / MANIFEST).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, allow_nan=False), flush=True)


def grade(inputs, out, pins):
    import numpy as np
    from scipy.sparse import csr_matrix

    start = monotonic()
    path = mounted(inputs, pins['fit']['ref'], MANIFEST)
    fit_seal = load_json(path, pins['fit']['sha256'])
    anchor, coverage, pairs, complete, structures, arms, flipped_energy = energy_features(
        inputs, pins['validation'], 'validation')
    if (fit_seal['status'] != 'sealed' or fit_seal['scope'] != 'fit_only' or fit_seal['policy'] != POLICY
            or fit_seal['train'] != pins['train'] or fit_seal['ridge'] != RIDGE
            or fit_seal['competition_submission'] is not False or set(fit_seal['scales']) != set(ARMS)
            or any(fit_seal[k] != anchor[k] for k in ('pair_selection_sha256', 'held_formula_sha256'))):
        raise ValueError('The held role differs from the independent measured fitting protocol')
    rows = [dict(pair_id=p['pair_id'], formula=p['neutral_formula'], all_three=bool(full),
                 shared_scaffold=p['shared_scaffold'], morgan_tanimoto=p['morgan_tanimoto'])
            for p, full in zip(pairs, complete, strict=True)]
    with np.load(check_file(path.with_name(WEIGHTS), fit_seal['outputs'][WEIGHTS]), allow_pickle=False) as weights:
        delta = weights['delta']
        chemistry = structures @ delta.T
        signs = np.array([1., -1.])[None, :]
        reverse_rows = np.arange(len(pairs) * 2).reshape(-1, 2)[:, ::-1].ravel()
        for arm, held in arms.items():
            train = csr_matrix(tuple(weights[f'{arm}_{name}'] for name in ('data', 'indices', 'indptr')),
                               shape=(len(delta), held.shape[1]))
            coef = weights[f'{arm}_coef']

            def margins(physical):
                overlap = (physical @ train.T).toarray().reshape(len(rows), 2, len(delta))
                return ((overlap * chemistry[:, None, :]) @ coef) * signs

            measured, swap, zero = (margins(matrix) for matrix in (held, held[reverse_rows], held * 0))
            if (not np.isfinite(measured).all() or np.any(zero)
                    or not np.allclose(swap, -measured[:, ::-1], atol=1e-12, rtol=0)):
                raise ValueError('A spectrum swap or zero control is inconsistent')
            for row, real, wrong, empty in zip(rows, measured.tolist(), swap.tolist(), zero.tolist(), strict=True):
                row.update({f'{arm}_{key}': value for key, value in zip(VIEWS, (real, wrong, empty), strict=True)})
            if arm == 'ordered':
                exchanged = margins(flipped_energy)
                if not np.isfinite(exchanged).all():
                    raise ValueError('The ordered-slot control produced a nonfinite margin')
                for row, scores in zip(rows, exchanged.tolist(), strict=True):
                    if row['all_three']:
                        row['ordered_reversed_energy'] = scores
    metrics = {}
    for name, subset in (('all_supported', rows), ('all_three', [r for r in rows if r['all_three']]),
                         ('exactly_two', [r for r in rows if not r['all_three']])):
        if not subset:
            continue
        metrics[name] = dict(arms={arm: {view: compare(subset, f'{arm}_{view}', None) for view in VIEWS} for arm in ARMS},
                             contrasts={f'{arm}_vs_{ref}': compare(subset, f'{arm}_real', f'{ref}_real')
                                        for arm, ref in (('pooled', 'anchor'), ('ordered', 'anchor'), ('ordered', 'pooled'))})
        if name == 'all_three':
            metrics[name]['contrasts']['ordered_vs_reversed_energy'] = compare(
                subset, 'ordered_real', 'ordered_reversed_energy')
            metrics[name]['arms']['ordered']['reversed_energy'] = compare(subset, 'ordered_reversed_energy', None)
    table = out / ROWS
    table.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False) + '\n')
    result = dict(status='scored', policy=POLICY, fit=pins['fit'], validation=pins['validation'],
                  fitted_pairs=fit_seal['pairs'], fitted_formulas=fit_seal['formulas'], held_pairs=len(rows),
                  held_coverage=coverage, complete_pairs=int(complete.sum()), metrics=metrics, rows=artifact(table),
                  competition_submission=False, seconds=round(monotonic() - start, 3))
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build(role, out, fit_pin):
    base = paired.base
    receipt = json.loads((REFS / '075-native-hard-collision-energy-2026-11-29.json').read_bytes())
    if receipt['status'] != 'VERIFIED' or receipt['competition_submission'] is not False:
        raise ValueError('Require both immutable measured sidecar seals')
    direct = {}
    for label in ('train', 'validation'):
        data = receipt['data'][label]
        seal = data['seal']
        if (data['ref'] != f'jiyujia/{acquisition.SLUG}-{label}/1' or seal['role'] != label
                or seal['coverage'] != receipt['coverage'] or seal['anchor_pairs'] != acquisition.COHORTS[label][0]
                or seal['anchor']['ref'] != f'jiyujia/{paired.HARD_DATA_PREFIX}-{label}/1'):
            raise ValueError('Unexpected collision-energy data role')
        direct[label] = dict(anchor=seal['anchor'], sidecar={k: data[k] for k in ('ref', 'sha256')})
    if role == 'fit':
        if fit_pin is not None:
            raise ValueError('Fit only mounts the measured training role')
        pins = dict(train=direct['train'])
        mounts = [x['ref'] for x in pins['train'].values()]
        entry, methods, outputs = fit, [kernel.solve_kernel, fit], [MANIFEST, WEIGHTS]
    else:
        if not re.fullmatch('[a-f0-9]{64}', fit_pin or ''):
            raise ValueError('Score requires the exact isolated fit seal')
        pins = dict(**direct, fit=dict(ref=f'jiyujia/{SLUG}-fit/1', sha256=fit_pin))
        mounts = [pins['fit']['ref'], *(x['ref'] for x in direct['validation'].values())]
        entry, methods, outputs = grade, [paired.pair_metrics, paired.compare, grade], [RESULT, ROWS]
    constants = {name: globals()[name] for name in ('MANIFEST', 'WEIGHTS', 'RESULT', 'ROWS', 'ARMS', 'VIEWS', 'POLICY')}
    constants.update({name: getattr(paired, name) for name in ('DATA_SEAL', 'STRUCTURES', 'SCANS', 'PAIRS', 'SOURCE', 'INSTRUMENT', 'ADDUCT')})
    constants.update({name: getattr(base, name) for name in ('PEAKS', 'BINS', 'BIN_WIDTH', 'FINGERPRINT', 'SEED')})
    constants.update(SIDE_SEAL=acquisition.SIDE_SEAL, SIDECAR=acquisition.SIDECAR, RIDGE=kernel.RIDGE,
                     PEAK_COLUMNS=('ms2_mzs', 'ms2_normalized_intensities'))
    functions = [base.digest, base.mounted, base.check_file, base.artifact, base.binned, paired.load_json,
                 paired.read_pairs, normalize_rows, energy_features, *methods]
    slug = f'{SLUG}-{role}'
    runtime = '\n\n'.join(('import os\nos.environ["OPENBLAS_NUM_THREADS"] = "4"\nos.environ["OMP_NUM_THREADS"] = "4"\n'
                           'from collections import Counter, defaultdict\nfrom hashlib import file_digest\n'
                           'from math import fsum, isfinite\nfrom pathlib import Path\nfrom random import Random\n'
                           'from time import monotonic\nimport json',
                           '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
                           *(getsource(f) for f in functions),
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
