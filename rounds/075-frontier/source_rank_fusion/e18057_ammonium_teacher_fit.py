"""Fit a fixed low-rank C34 residual from exact-eV ammonium/protonated pairs."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import e18057_cross_adduct_teacher_supply as supply
from los_e18057_fpnet_cache import ASSETS, BIT_PIN, CHECKPOINTS, FOLD, HELPER_PIN, N_BITS, function, literals
from native_head_training_roster import checked, digest, mounted


HERE = Path(__file__).resolve().parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-e18057-ammonium-teacher-fit'
SUPPLY_REF = f'{supply.OWNER}/{supply.SLUG}/1'
SEAL = 'ammonium_teacher_fit_seal.json'
WEIGHTS = 'ammonium_teacher_fit_weights.npz'
ADDUCT = '[M+NH4]+'
H = supply.H
SOURCE = 'enveda-180'
INSTRUMENT = 'timsTOF'
SHIFTS = {ion: supply.SHIFTS[ion] for ion in (ADDUCT, H)}
COUNTS = {'train': (238, 226), 'validation': (67, 60), 'test': (120, 106)}
RANK = 16
SHRINKAGE = .5
RIDGE = .5
TRAIN_COLUMNS = (*supply.META, 'ms2_mzs', 'ms2_normalized_intensities')
POLICY = (
    'Read only the pinned original competition training file and sealed roster offsets. Native ammonium and '
    'its same-molecule and exact measured eV protonated teacher use the original single-scan C34 three-model '
    'representation. Fit both residual arms on the same 226 native training rows. Wrong protonated targets '
    'are the frozen reciprocal permutation within source, instrument, role, eV and 10 Da neutral mass. '
    'Use the same 16-axis native-only basis, relative ridge 0.5 and application strength 0.5 for both arms. '
    'Validation and test report teacher-vector agreement and reciprocal assignment only. External structural '
    'retrieval requires a separately frozen candidate bank and independent labels.'
)


def frozen_pairs(inputs, pins):
    from collections import Counter

    path = checked(mounted(inputs, SUPPLY_REF, SUPPLY_SEAL), pins['supply_seal'])
    seal = json.loads(path.read_bytes())
    if (seal['status'], seal['metadata_only'], seal['competition_submission'], seal['official_train_sha256'],
            seal['manifest_file'], seal['manifest_sha256'], seal['train_rows']) != (
            'sealed', True, False, pins['train'], MANIFEST, pins['manifest'], pins['train_rows']):
        raise ValueError('The signed paired-adduct roster does not describe the pinned training data')
    roster = [json.loads(line) for line in checked(path.with_name(MANIFEST), pins['manifest']).read_bytes().splitlines()]
    if len(roster) != seal['pairs']:
        raise ValueError('The signed export has a different number of rows')
    rows = [row for row in roster if (row['source'], row['instrument'], row['native_adduct']) == (SOURCE, INSTRUMENT, ADDUCT)]
    identity_count = len({row['identity'] for row in rows})
    by_teacher = {row['teacher_train_row_0based']: row for row in rows}
    native_offsets = {row['native_train_row_0based'] for row in rows}
    if (len(by_teacher) != len(rows) or len(native_offsets) != len(rows) or identity_count != len(rows)
            or native_offsets & by_teacher.keys()):
        raise ValueError('Each sealed ammonium row must declare a unique native and teacher acquisition')
    observed, controls, components = Counter(), Counter(), {}
    for row in rows:
        role, fold = row['role'], row['fold']
        if role not in COUNTS or type(fold) is not int or not 0 <= fold < 5 or (
                ('train', 'train', 'train', 'validation', 'test')[fold] != role
                or components.setdefault(row['component'], role) != role):
            raise ValueError('An ammonium structural component crosses a frozen cohort')
        observed[role] += 1
        swapped = row['swapped_teacher_train_row_0based']
        if swapped is None:
            continue
        other = by_teacher[swapped]
        if (other['role'] != role or other['component'] == row['component']
                or other['collision_ev'] != row['collision_ev']
                or abs(other['neutral_mass'] - row['neutral_mass']) > 10.
                or other['swapped_teacher_train_row_0based'] != row['teacher_train_row_0based']):
            raise ValueError('Wrong teachers must retain the exact reciprocal mass/energy control')
        controls[role] += 1
    if {role: (observed[role], controls[role]) for role in COUNTS} != COUNTS:
        raise ValueError('Unexpected ammonium cohort or reciprocal control counts')
    return rows, sorted(native_offsets | by_teacher.keys())


def measured_rows(train, offsets):
    from bisect import bisect_left
    import pyarrow as pa

    if not offsets or offsets[0] < 0 or offsets[-1] >= train.metadata.num_rows:
        raise ValueError('A frozen spectrum offset lies outside the official training file')
    result, start = {}, 0
    for group in range(train.metadata.num_row_groups):
        count = train.metadata.row_group(group).num_rows
        end = start + count
        if bisect_left(offsets, start) != bisect_left(offsets, end):
            cursor = start
            for batch in train.iter_batches(batch_size=4096, row_groups=[group], columns=list(TRAIN_COLUMNS)):
                left, right = bisect_left(offsets, cursor), bisect_left(offsets, cursor + batch.num_rows)
                if left != right:
                    indices = pa.array([offset - cursor for offset in offsets[left:right]], type=pa.int64())
                    subset = batch.take(indices).to_pylist()
                    result.update(zip(offsets[left:right], subset, strict=True))
                cursor += batch.num_rows
            if cursor != end:
                raise ValueError('Official training row-group offsets did not reproduce')
        start = end
        if start > offsets[-1]:
            break
    if result.keys() != set(offsets):
        raise ValueError('Some signed teacher offsets could not be read')
    return result


def spectrum(row, expected, ion):
    mz = np.asarray(row['ms2_mzs'], dtype=np.float64)
    intensity = np.asarray(row['ms2_normalized_intensities'], dtype=np.float64)
    precursor = float(row['precursor_mz'])
    energy = explicit_energy(row['collision_energy_orig'], row['collision_energy_orig_units'], row['collision_energy_ev'])
    nominal = expected['neutral_mass'] + SHIFTS[ion]
    if ((row['ingest_lib'], row['instrument_type'], row['adduct']) != (SOURCE, INSTRUMENT, ion)
            or str(row['ionization_mode']).casefold() not in ('positive', 'pos', '+')
            or energy != expected['collision_ev'] or precursor <= 0 or not np.isfinite(precursor)
            or abs(precursor - nominal) / precursor * 1e6 > 10.
            or mz.ndim != 1 or intensity.shape != mz.shape or not np.isfinite(mz).all()
            or not np.isfinite(intensity).all() or np.any(intensity < 0)
            or np.count_nonzero((mz > 0) & (intensity > 0)) < 4):
        raise ValueError('The official acquired spectrum does not reproduce its sealed pairing metadata')
    return dict(mz=mz, it=intensity, mode=1, adduct=ion, prec=precursor, ce=energy, ce_n=1)


def native_vectors(inputs, roster, records):
    import torch
    from rdkit import rdBase

    asset_slug, fold_slug = ASSETS.split('/')[1], FOLD.split('/')[1]
    model, = (path for path in inputs.rglob('fpnet_0.pt') if asset_slug in path.parts
              and path.parent.name == 'casmi26-v3-models')
    fold, = (path for path in inputs.rglob('fpnet_fold0.pt') if fold_slug in path.parts)
    bits_path, = (path for path in inputs.rglob('fp_bits.npy') if asset_slug in path.parts
                  and path.parent.name == 'casmi26-v2-pool')
    checkpoints = [checked(path, CHECKPOINTS[path.name]) for path in (model, model.with_name('fpnet_1.pt'), fold)]
    code = model.parent / 'code'
    for name, pin in V3_HASHES.items():
        checked(code / 'casmi' / name, pin)
    sys.path.insert(0, str(code))
    from casmi import chem, fpnet

    bits = np.load(checked(bits_path, BIT_PIN), allow_pickle=False)
    fold_bits = checked(fold.with_name('fp_bits.npy'), FOLD_BITS_PIN)
    if (bits.shape != (N_BITS,) or not np.issubdtype(bits.dtype, np.integer) or bits.min() < 0
            or bits.max() >= chem.FP_RAW_BITS or len(np.unique(bits)) != N_BITS
            or not np.array_equal(bits, np.load(fold_bits, allow_pickle=False)) or rdBase.rdkitVersion != '2026.03.3'):
        raise ValueError('Original C34 fingerprint basis or metric runtime differs')
    torch.set_num_threads(4)
    bank = fpnet.ModelBank(list(map(str, checkpoints)), device='cpu')
    if bank.nbits != N_BITS or any(model.nbits != N_BITS for model in bank.models):
        raise ValueError('A frozen FPNet checkpoint has incompatible fingerprint positions')
    vectors = {}
    with torch.inference_mode():
        for row in roster:
            left, right = row['native_train_row_0based'], row['teacher_train_row_0based']
            pair = records[left], records[right]
            if any(not pair[0][key] or pair[0][key] != pair[1][key] for key in ('inchikey14', 'normalized_smiles')):
                raise ValueError('A genuine teacher pair does not refer to the same original structure')
            for offset, ion in ((left, ADDUCT), (right, H)):
                result = molecule_logits(bank, [spectrum(records[offset], row, ion)])
                if result is None or result.shape != (N_BITS,) or not np.isfinite(result).all():
                    raise ValueError('Frozen native representation rejected a paired spectrum')
                vectors[offset] = result
            if len(vectors) % 100 == 0:
                print(f'Original FPNet encoded {len(vectors)} signed acquisitions', flush=True)
    return bits, vectors, dict(rdkit=rdBase.rdkitVersion, torch=str(torch.__version__), fold_bits_sha256=digest(fold_bits))


def adapt(x, true, wrong, bits):
    center = x.mean(axis=0, dtype=np.float64)
    centered = x - center
    eigenvalues, axis = np.linalg.eigh(centered @ centered.T)
    values, axis = eigenvalues[-RANK:], axis[:, -RANK:]
    if len(values) != RANK or values[0] <= 1e-8:
        raise ValueError('The native train spectrum logits have insufficient rank')
    basis = (centered.T @ axis) / np.sqrt(values)
    signs = np.sign(basis[np.argmax(np.abs(basis), axis=0), np.arange(RANK)])
    basis *= signs
    design = centered @ basis
    gram = design.T @ design
    gram += RIDGE * np.diag(np.diag(gram))
    fit = dict(center=center, basis=basis)
    for arm, teacher in (('real', true), ('wrong', wrong)):
        delta = teacher - x
        average = delta.mean(axis=0, dtype=np.float64)
        fit[f'{arm}_bias'] = average
        fit[f'{arm}_weights'] = np.linalg.solve(gram, design.T @ (delta - average))
    if any(not np.isfinite(value).all() for value in fit.values()):
        raise ValueError('A paired residual has nonfinite coefficients')
    return {key: value.astype(np.float32) for key, value in fit.items()} | dict(
        selected_raw_bits=bits, shrinkage=np.asarray(SHRINKAGE, dtype=np.float32))


def cosine(left, right):
    return np.sum(left * right, axis=1) / np.maximum(1e-12, np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1))


def cluster_interval(delta, groups):
    ids, sizes = np.unique(groups, return_inverse=True)
    totals = np.bincount(sizes, weights=delta, minlength=len(ids))
    counts = np.bincount(sizes, minlength=len(ids))
    draw = np.random.default_rng(57).integers(len(ids), size=(2000, len(ids)))
    values = totals[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return [float(value) for value in np.quantile(values, [.025, .975])]


def evaluate(rows, vectors, params):
    native = np.stack([vectors[row['native_train_row_0based']] for row in rows])
    true = np.stack([vectors[row['teacher_train_row_0based']] for row in rows])
    matched = np.asarray([i for i, row in enumerate(rows) if row['swapped_teacher_train_row_0based'] is not None])
    reverse = {row['teacher_train_row_0based']: i for i, row in enumerate(rows)}
    partner = np.asarray([reverse[rows[i]['swapped_teacher_train_row_0based']] for i in matched])
    one_side = matched < partner
    null = true[partner]
    same_formula = np.asarray([rows[i]['formula'] == rows[j]['formula'] for i, j in zip(matched, partner, strict=True)])
    features = (native - params['center']) @ params['basis']
    arms = {'base': native}
    for arm in ('real', 'wrong'):
        delta = params[f'{arm}_bias'] + features @ params[f'{arm}_weights']
        arms[arm] = native + params['shrinkage'] * delta
    groups = [rows[i]['component'] for i in matched]
    score, summaries, pair_positions = {}, {}, {i: slot for slot, i in enumerate(matched)}
    pair_left = np.flatnonzero(one_side)
    pair_right = [pair_positions[j] for j in partner[one_side]]
    for arm, prediction in arms.items():
        measured = cosine(prediction, true)
        null_margin = measured[matched] - cosine(prediction[matched], null)
        joint = null_margin[pair_left] + null_margin[pair_right]
        score[arm] = measured[matched]
        summaries[arm] = dict(cos_teacher_all=float(measured.mean()), cos_teacher_matched=float(measured[matched].mean()),
                              teacher_rmse_all=float(np.sqrt(np.square(prediction - true).mean())),
                              teacher_rmse_matched=float(np.sqrt(np.square(prediction[matched] - true[matched]).mean())),
                              matched_cos_margin=float(null_margin.mean()), reciprocal_assignment_wins=int((joint > 0).sum()),
                              reciprocal_assignment_ties=int((joint == 0).sum()),
                              same_formula_cos_margin=float(null_margin[same_formula].mean()) if same_formula.any() else None)
    comparisons = {}
    for reference in ('base', 'wrong'):
        change = score['real'] - score[reference]
        comparisons[f'real_vs_{reference}'] = dict(mean_cos_delta=float(change.mean()), component_ci95=cluster_interval(change, groups))
    return dict(identities=len(rows), matched_identities=len(matched), reciprocal_pairs=int(one_side.sum()),
                same_formula_control_identities=int(same_formula.sum()),
                max_reciprocal_neutral_mass_delta_da=max(abs(rows[i]['neutral_mass'] - rows[j]['neutral_mass'])
                                                        for i, j in zip(matched, partner, strict=True)),
                all_control_energies_equal=True, teacher_offset_multiset_equal=True,
                arms=summaries, matched_comparisons=comparisons)


def fit(inputs, out, pins):
    from time import monotonic
    import pyarrow.parquet as pq

    start = monotonic()
    roster, offsets = frozen_pairs(inputs, pins)
    train = checked(mounted(inputs, COMPETITION, 'train.parquet'), pins['train'])
    parquet = pq.ParquetFile(train)
    if parquet.metadata.num_rows != pins['train_rows']:
        raise ValueError('Official training row count differs from the sealed paired supply')
    records = measured_rows(parquet, offsets)
    print(f'Loaded {len(records)} official acquisition offsets', flush=True)
    bits, vectors, runtime = native_vectors(inputs, roster, records)
    paired_train = [row for row in roster if row['role'] == 'train' and row['swapped_teacher_train_row_0based'] is not None]
    if sorted(row['teacher_train_row_0based'] for row in paired_train) != sorted(
            row['swapped_teacher_train_row_0based'] for row in paired_train):
        raise ValueError('The two training arms must see exactly the same teacher acquisitions')
    matrices = (np.stack([vectors[row[name]] for row in paired_train]) for name in (
        'native_train_row_0based', 'teacher_train_row_0based', 'swapped_teacher_train_row_0based'))
    params = adapt(*matrices, bits)
    report = {role: evaluate([row for row in roster if row['role'] == role], vectors, params)
              for role in COUNTS}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / WEIGHTS, **params)
    result = dict(status='sealed', competition_submission=False, official_training_only=True, target_ions=[ADDUCT],
                  train_pairs=len(paired_train), rank=RANK, shrinkage=SHRINKAGE, relative_ridge=RIDGE,
                  acquisition_count=len(vectors), policy=POLICY, cohort_results=report, source=pins,
                  original_checkpoints_sha256=CHECKPOINTS, runtime_source_sha256=V3_HASHES,
                  original_helper_sha256=HELPER_PIN, ordered_bits_sha256=BIT_PIN,
                  weights_file=WEIGHTS, weights_sha256=digest(out / WEIGHTS), runtime=runtime,
                  elapsed_seconds=round(monotonic() - start, 3))
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(train_pairs=result['train_pairs'], elapsed_seconds=result['elapsed_seconds'],
                          cohort_results=report), allow_nan=False), flush=True)


def build(native_source, out):
    refs = HERE.parents[2] / 'data/references'
    upstream = json.loads((refs / '075-cross-adduct-teacher-supply-2026-11-30.json').read_bytes())
    evidence = upstream['result']
    if (upstream['status'], upstream['ref'], evidence['official_train_sha256']) != ('VERIFIED', SUPPLY_REF, supply.TRAIN_SHA):
        raise ValueError('Expected the verified same-owner paired ammonium census and exact official training version')
    for role, expected in COUNTS.items():
        observed = evidence['coverage']['/'.join((SOURCE, INSTRUMENT, ADDUCT, role))]
        if (observed['exported'], observed['reciprocal_controls']) != expected:
            raise ValueError('Ammonium training or fixed control count differs from the independent census')
    native = function(native_source.read_text(), 'molecule_logits')
    if sha256(native.encode()).hexdigest() != HELPER_PIN:
        raise ValueError('Source does not contain the exact native FPNet C34 molecular helper')
    cache = json.loads((refs / '075-e18057-c34-query-cache-2026-11-28.json').read_bytes())
    original = cache['seal']['source']
    if (cache['status'], cache['cache_status'], original['helper_sha256'], original['ordered_bits_sha256'],
            original['checkpoints']) != ('SEALED', 'COMPLETE', HELPER_PIN, BIT_PIN, CHECKPOINTS):
        raise ValueError('The exact original three-bank C34 numerical evidence differs')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    names = ('SUPPLY_REF', 'SEAL', 'WEIGHTS', 'ADDUCT', 'H', 'SOURCE', 'INSTRUMENT', 'SHIFTS', 'COUNTS', 'RANK',
             'SHRINKAGE', 'RIDGE', 'TRAIN_COLUMNS', 'POLICY', 'ASSETS', 'FOLD', 'BIT_PIN', 'CHECKPOINTS', 'HELPER_PIN', 'N_BITS')
    constants = {name: globals()[name] for name in names} | dict(
        COMPETITION=supply.COMPETITION, SUPPLY_SEAL=supply.SEAL, MANIFEST=supply.MANIFEST,
        FOLD_BITS_PIN=original['fold_ordered_bits_sha256'], V3_HASHES=original['runtime_source_sha256'])
    pins = dict(supply_seal=upstream['aggregate_sha256'], manifest=evidence['manifest_sha256'],
                train=evidence['official_train_sha256'], train_rows=evidence['train_rows'])
    runtime = '\n\n'.join((
        'import json,os,subprocess,sys\nfrom hashlib import file_digest\nfrom math import isfinite\nfrom pathlib import Path\n'
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")\n'
        'os.environ["OPENBLAS_NUM_THREADS"]="4"\nimport numpy as np',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
        *map(getsource, (digest, mounted, checked, supply.explicit_energy, frozen_pairs, measured_rows, spectrum,
                         native_vectors, adapt, cosine, cluster_interval, evaluate, fit)),
        native, f'fit(inputs,out,{pins!r})\n',
    ))
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                dataset_sources=[ASSETS + '/9', FOLD + '/5', common['WHEEL'] + '/1'],
                kernel_sources=[SUPPLY_REF], competition_sources=[supply.COMPETITION])
    raw = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{OWNER}/{SLUG}/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), outputs=[SEAL, WEIGHTS], timeout_seconds=2400)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args())), ensure_ascii=False))
