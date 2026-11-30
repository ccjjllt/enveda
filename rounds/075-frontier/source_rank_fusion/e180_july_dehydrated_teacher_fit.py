"""Fit a measured July single-water-loss correction with reciprocal residual controls."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import zlib

import e18057_ammonium_teacher_fit as ammonium
import los_e18057_fpnet_cache as c34
from native_head_training_roster import checked, digest, mounted


HERE = Path(__file__).resolve().parent
JULY = 'royalacecat/casmi26-enveda180-zenodo-ccby4/1'
JULY_FILE = 'enveda-180-filtered.parquet'
JULY_SHA = 'e578c6f401605cc29250c9c7c93d0016b044f6b8d4dc9c7e05f4adbb9efde256'
ROSTER_SEAL = 'dehydrated_teacher_roster_seal.json'
MANIFEST = 'dehydrated_teacher_roster_manifest.json'
SLUG = 'enveda-075-e180-july-dehydrated-teacher-fit'
SEAL = 'dehydrated_teacher_fit_seal.json'
WEIGHTS = 'dehydrated_teacher_fit_weights.npz'
NATIVE = '[M-H2O+H]+'
ANCHOR = '[M+H]+'
TRAIN_COLUMNS = ('inchikey', 'smiles', 'adduct', 'instrument', 'ionmode', 'pepmass',
                 'collision_energies', 'mzs', 'intensities')
POSITIVE_ELECTRON = .000548
RANK, RIDGE, SHRINKAGE = 16, .5, .5
NULL_REPEATS, NULL_SEED = 127, 113057
POLICY = (
    'Keep the original C34 A/B plus half Fold0 helper, original 10,226-bit order, and native measured '
    'precursor and adduct. Fit one common train-only shift and a fixed rank-16 ridge correction using '
    'differences of measured teacher-minus-own-native residuals within sealed reciprocal controls. '
    'Randomize the sign of each connected train block for the null without changing the native base, '
    'common shift, or inference formula. A validation block joins reciprocal matches and original '
    'structure split groups. Primary validation is the paired-minus-common-only margin between measured '
    'true and reciprocal teacher logits. Also report the original raw fingerprint-logit contrast on '
    'the true and reciprocal structures, which can falsify teacher resemblance without structural utility. '
    'July candidate diagnostics use two known mass/energy-matched choices per identity.'
)


def roster_contract(seal):
    overlap = seal['holdout_overlap_after_exclusion']
    closure = seal['evaluator_scaffold_closure']
    panels = {'E18057', 'E180121', 'NP234', 'WHUF'}
    if (seal['status'], seal['manifest_schema_version'], seal['primary_native_ion'],
            seal['manifest'], seal['source_hashes']['source'], seal['metadata_only'],
            seal['competition_submission'], seal['independent_labels_exported'], seal['peak_arrays_exported']) != (
            'roster_sealed', 1, NATIVE, MANIFEST, JULY_SHA, True, False, False, False):
        raise ValueError('A pinned metadata-only July roster is required')
    if set(overlap) != panels or set(closure) != panels or any(any(counts.values()) for counts in overlap.values()):
        raise ValueError('The July roster did not pass the four frozen external identity and scaffold audits')
    counts = {row['scope'][1]: row['count'] for row in seal['manifest_role_split_counts'] if row['scope'][0] == NATIVE}
    if set(counts) != {'train', 'validation'} or min(counts.values()) <= 0 or sum(counts.values()) > 944:
        raise ValueError('The signed source did not preserve both July splits within the census coverage')
    if seal['wrong_teacher_max_neutral_delta_da'] != 10.:
        raise ValueError('The reciprocal control changed its preselected neutral-mass tolerance')
    return counts


def frozen_roster(inputs, pins):
    from collections import Counter

    path = checked(mounted(inputs, pins['roster_ref'], ROSTER_SEAL), pins['roster_seal'])
    seal = json.loads(path.read_bytes())
    expected = roster_contract(seal)
    if (seal['manifest_sha256'], seal['source_rows'], expected) != (pins['manifest'], pins['source_rows'], pins['cohorts']):
        raise ValueError('The roster seal differs from the pinned July source and manifest')
    export = json.loads(checked(path.with_name(MANIFEST), pins['manifest']).read_bytes())
    rows = [r for r in export if r['native_ion'] == NATIVE]
    if Counter(r['split'] for r in rows) != expected or len(export) != seal['manifest_pairs']:
        raise ValueError('The full sealed July single-water-loss cohort did not reproduce')
    by_id = {r['pair_id']: r for r in rows}
    offsets = {r[k] for r in rows for k in ('native_row', 'anchor_row')}
    peak_hashes = {r[k] for r in rows for k in ('native_peak_hash', 'anchor_peak_hash')}
    if (len(by_id) != len(rows) or len({r['molecule_id'] for r in rows}) != len(rows)
            or len(offsets) != 2 * len(rows) or len(peak_hashes) != 2 * len(rows)):
        raise ValueError('July controls require distinct identities, source rows and normalized spectra')
    group_split = {}
    for row in rows:
        group, role = row['split_group'], row['split']
        if not group or group_split.setdefault(group, role) != role or row['anchor_ion'] != ANCHOR:
            raise ValueError('A July structural group crosses the frozen roles or anchor ion changed')
        if row['wrong_teacher_pair_id'] is None:
            if any(row[f'wrong_teacher_anchor_{k}'] is not None for k in ('row', 'peak_hash', 'precursor_mz')):
                raise ValueError('Unmatched July identities cannot specify a control acquisition')
            continue
        partner = by_id[row['wrong_teacher_pair_id']]
        if (partner['wrong_teacher_pair_id'] != row['pair_id'] or row['molecule_id'] == partner['molecule_id']
                or partner['split_group'] == group or partner['split'] != role
                or partner['recorded_ev'] != row['recorded_ev']
                or partner['source_run_relation'] != row['source_run_relation']
                or abs(row['neutral_mass'] - partner['neutral_mass']) > pins['control_mass_da']
                or any(row[f'wrong_teacher_anchor_{k}'] != partner[f'anchor_{k}']
                       for k in ('row', 'peak_hash', 'precursor_mz'))):
            raise ValueError('A reciprocal control changes July role, energy, run status, acquisition or mass stratum')
    return rows, sorted(offsets)


def july_spectrum(raw, row, role):
    ion = NATIVE if role == 'native' else ANCHOR
    recorded_ion = ''.join(str(raw['adduct'] or '').split())
    if recorded_ion == '[M+H-H2O]+':
        recorded_ion = NATIVE
    energy = energy_values(raw['collision_energies'], 'positive')
    precursor = float(raw['pepmass']) - POSITIVE_ELECTRON
    mz, intensity = (np.asarray(raw[key], dtype=np.float64) for key in ('mzs', 'intensities'))
    if (recorded_ion != ion or raw['adduct'] != row[f'recorded_{role}_adduct'] or raw['instrument'] != 'Bruker timsTOF Pro 2'
            or 'positive' not in str(raw['ionmode']).lower() or energy != (row['recorded_ev'],)
            or not np.isfinite(precursor) or precursor <= 0 or precursor != row[f'{role}_precursor_mz']
            or mz.ndim != 1 or intensity.shape != mz.shape or not np.isfinite(mz).all()
            or not np.isfinite(intensity).all() or np.any(mz <= 0) or np.any(intensity < 0)
            or np.count_nonzero(intensity > 0) < 3):
        raise ValueError('An acquired July spectrum did not reproduce its source metadata')
    positive = intensity > 0
    peaks = np.column_stack((np.rint(mz[positive] * 1e4),
                             np.rint(intensity[positive] / intensity.max() * 1e6))).astype('<i8')
    peaks = peaks[np.lexsort((peaks[:, 1], peaks[:, 0]))]
    if sha256(peaks.tobytes()).hexdigest() != row[f'{role}_peak_hash']:
        raise ValueError('A measured July normalized peak signature differs from the roster')
    return dict(mz=mz, it=intensity, mode=1, adduct=ion, prec=precursor, ce=energy[0], ce_n=1)


def extract(inputs, rows, raw, provenance):
    import torch
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    torch.set_num_threads(4)
    bank, bits, chem, _ = acquire_models(inputs, provenance, ASSETS, FOLD)
    if len({chem.adduct_index(ion) for ion in (ANCHOR, NATIVE, '<unk>')}) != 3:
        raise ValueError('Frozen C34 must encode native dehydration as a known separate adduct')
    vectors = np.empty((len(rows), 2, N_BITS), dtype=np.float32)
    candidates = np.empty((len(rows), N_BITS), dtype=np.uint8)
    formulas = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            native, anchor = (raw[row[f'{role}_row']] for role in ('native', 'anchor'))
            if any(not native[key] or native[key] != anchor[key] for key in ('inchikey', 'smiles')):
                raise ValueError('The two acquisitions differ in original full structural identity')
            smiles = native['smiles']
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
                raise ValueError('The original July parent must remain a neutral single structure')
            parent = rdMolDescriptors.CalcExactMolWt(mol)
            spectra = [july_spectrum(source, row, role)
                       for source, role in ((native, 'native'), (anchor, 'anchor'))]
            for j, (spec, shift) in enumerate(zip(spectra, (PROTON - WATER, PROTON), strict=True)):
                if abs(spec['prec'] - parent - shift) > spec['prec'] * 10e-6:
                    raise ValueError('Observed precursor m/z is inconsistent with the measured native ion')
                logits = molecule_logits(bank, [spec])
                if logits is None or logits.shape != (N_BITS,) or not np.isfinite(logits).all():
                    raise ValueError('Original C34 single-acquisition representation is incomplete')
                vectors[i, j] = logits
            measured_parent = spectra[1]['prec'] - PROTON
            if (abs(row['neutral_mass'] - measured_parent) > 1e-8
                    or abs(spectra[1]['prec'] - spectra[0]['prec'] - WATER) > max(s['prec'] for s in spectra) * 10e-6):
                raise ValueError('July anchor-derived neutral mass or native gap changed')
            fp = chem.raw_fingerprint(smiles)
            if fp is None or fp.shape != (chem.FP_RAW_BITS,):
                raise ValueError('Original July candidate fingerprint does not reproduce')
            candidates[i] = fp[bits]
            formula = rdMolDescriptors.CalcMolFormula(mol)
            if formula != row['calculated_neutral_formula']:
                raise ValueError('Original July parent formula differs from the sealed calculation')
            formulas.append(formula)
            if (i + 1) % 50 == 0:
                print(f'Encoded {2 * (i + 1)} pinned July acquisitions', flush=True)
    return bits, vectors, candidates, np.asarray(formulas), str(torch.__version__)


def reciprocal_blocks(rows, role):
    by_id = {row['pair_id']: i for i, row in enumerate(rows)}
    edges = [(i, by_id[row['wrong_teacher_pair_id']]) for i, row in enumerate(rows)
             if row['split'] == role and row['wrong_teacher_pair_id'] is not None
             and i < by_id[row['wrong_teacher_pair_id']]]
    left, right = np.asarray(edges, dtype=np.int64).reshape(-1, 2).T
    groups = {rows[i]['split_group'] for i in np.r_[left, right]}
    parents = {group: group for group in groups}

    def root(group):
        while group != parents[group]:
            group = parents[group]
        return group

    for i, j in edges:
        a, b = sorted((root(rows[i]['split_group']), root(rows[j]['split_group'])))
        parents[b] = a
    block_names = [root(rows[i]['split_group']) for i in left]
    _, block = np.unique(block_names, return_inverse=True)
    return left, right, block


def fit_displacements(vectors, left, right):
    native, teacher = vectors[:, 0], vectors[:, 1]
    matched = np.r_[left, right]
    center = native[matched].mean(axis=0, dtype=np.float64)
    common = (teacher[matched] - native[matched]).mean(axis=0, dtype=np.float64)
    dx = native[left].astype(np.float64) - native[right]
    dy = teacher[left].astype(np.float64) - teacher[right]
    matrix = dx @ dx.T
    eigenvalues, axis = np.linalg.eigh(matrix)
    eigenvalues, axis = eigenvalues[-RANK:], axis[:, -RANK:]
    if len(eigenvalues) != RANK or eigenvalues[0] <= 1e-8:
        raise ValueError('Reciprocal train native representation has insufficient rank')
    basis = (dx.T @ axis) / np.sqrt(eigenvalues)
    basis *= np.sign(basis[np.argmax(np.abs(basis), axis=0), np.arange(RANK)])
    design = dx @ basis
    gram = design.T @ design
    gradient = np.linalg.solve(gram + RIDGE * np.diag(np.diag(gram)), design.T)
    core = dict(center=center.astype(np.float32), common=common.astype(np.float32), basis=basis.astype(np.float32))
    return core, gradient, dy - dx


def apply_correction(native, core, weights):
    centered = native - core['center']
    return native + SHRINKAGE * (core['common'] + (centered @ core['basis']) @ weights)


def contrasts(prediction, true, wrong, bits_difference):
    teacher = cosine(prediction, true) - cosine(prediction, wrong)
    structure = np.einsum('ij,ij->i', prediction, bits_difference, dtype=np.float64)
    half = len(prediction) // 2
    return dict(teacher_cosine=(teacher[:half] + teacher[half:]) / 2,
                candidate_raw_fz=(structure[:half] + structure[half:]) / 2)


def validate(vectors, candidates, formulas, val, train, core, gradient, residual):
    left, right, groups = val
    if len(left) == 0:
        raise ValueError('There are no measured reciprocal blocks in the held-out July cohort')
    _, _, train_groups = train
    ids, wrong = np.r_[left, right], np.r_[right, left]
    native, true, null = vectors[ids, 0], vectors[ids, 1], vectors[wrong, 1]
    bits_difference = candidates[ids].astype(np.float32) - candidates[wrong]
    same_formula = formulas[left] == formulas[right]
    estimate = (gradient @ residual).astype(np.float32)
    if not all(np.isfinite(value).all() for value in (*core.values(), estimate)):
        raise ValueError('Reciprocal residual coefficients must be finite')
    mean_only = apply_correction(native, core, np.zeros_like(estimate))
    paired = apply_correction(native, core, estimate)
    controls = {name: contrasts(prediction, true, null, bits_difference)
                for name, prediction in (('native', native), ('common_shift', mean_only), ('paired', paired))}
    base = controls['common_shift']
    random = np.random.default_rng(NULL_SEED)
    null_changes = {key: [] for key in base}
    for signs in random.choice([-1., 1.], size=(NULL_REPEATS, int(train_groups.max()) + 1)):
        weights = ((gradient * signs[train_groups]) @ residual).astype(np.float32)
        shuffled = contrasts(apply_correction(native, core, weights), true, null, bits_difference)
        for key, values in shuffled.items():
            null_changes[key].append(float((values - base[key]).mean()))
    summaries = {name: {metric: dict(mean=float(values.mean()), wins=int((values > 0).sum()),
                                     ties=int((values == 0).sum()),
                                     same_formula_mean=float(values[same_formula].mean()) if same_formula.any() else None)
                        for metric, values in metrics.items()} for name, metrics in controls.items()}
    comparisons = {}
    for key, values in controls['paired'].items():
        delta = values - base[key]
        null_changes_metric = np.asarray(null_changes[key])
        comparisons[key] = dict(paired_minus_common_shift=float(delta.mean()),
                                component_ci95=cluster_interval(delta, groups),
                                randomized_residual_q95=float(np.quantile(null_changes_metric, .95)),
                                randomized_residual_p_upper=float((1 + (null_changes_metric >= delta.mean()).sum()) /
                                                                 (1 + NULL_REPEATS)))
    primary = comparisons['teacher_cosine']
    count_groups = len(np.unique(groups))
    gate = len(left) >= 30 and count_groups >= 15 and primary['component_ci95'][0] > 0 and (
        primary['paired_minus_common_shift'] > primary['randomized_residual_q95'])
    raw_positive = comparisons['candidate_raw_fz']['paired_minus_common_shift'] > 0
    return estimate, dict(matched_validation_identities=len(ids), validation_reciprocal_blocks=len(left),
                          validation_connected_components=count_groups, same_calculated_formula_blocks=int(same_formula.sum()),
                          comparisons=comparisons, arms=summaries, teacher_gate_passed=bool(gate),
                          structural_margin_point_positive=raw_positive, qualifies_for_external_check=bool(gate and raw_positive))


def run_fit(inputs, out, pins, provenance):
    from time import monotonic
    import pyarrow.parquet as pq

    start = monotonic()
    rows, offsets = frozen_roster(inputs, pins)
    source = checked(mounted(inputs, JULY, JULY_FILE), JULY_SHA)
    parquet = pq.ParquetFile(source)
    if parquet.metadata.num_rows != pins['source_rows']:
        raise ValueError('The pinned July file row count does not match the roster')
    raw = measured_rows(parquet, offsets)
    bits, vectors, candidates, formulas, torch_version = extract(inputs, rows, raw, provenance)
    train, val = (reciprocal_blocks(rows, role) for role in ('train', 'validation'))
    left, right, train_groups = train
    if len(left) < 32 or len(np.unique(train_groups)) < 16:
        raise ValueError('Too few independent training blocks for the fixed rank-16 correction')
    core, gradient, residual = fit_displacements(vectors, left, right)
    estimate, validation = validate(vectors, candidates, formulas, val, train, core, gradient, residual)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / WEIGHTS, **core, weights=estimate, selected_raw_bits=bits,
                        shrinkage=np.asarray(SHRINKAGE, dtype=np.float32))
    result = dict(status='sealed', competition_submission=False, external_holdout_scored=False, source=pins,
                  source_code=provenance, acquired_spectra=len(offsets), cohorts=pins['cohorts'],
                  target_adduct=NATIVE, training_reciprocal_blocks=len(left),
                  training_connected_components=len(np.unique(train_groups)),
                  rank=RANK, relative_ridge=RIDGE, shrinkage=SHRINKAGE, randomized_residual_controls=NULL_REPEATS,
                  validation=validation, policy=POLICY, device='cpu', torch=torch_version, rdkit='2026.03.3',
                  original_helper_sha256=HELPER_PIN, weights_file=WEIGHTS, weights_sha256=digest(out / WEIGHTS),
                  elapsed_seconds=round(monotonic() - start, 3))
    record = json.dumps(result, indent=2, allow_nan=False) + '\n'
    (out / SEAL).write_text(record)
    print(record, flush=True)


def build(donor, roster_ref, roster_seal, owner, out):
    if re.fullmatch(r'[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*/[1-9][0-9]*', roster_ref) is None:
        raise ValueError('Use a versioned read-accessible roster kernel reference')
    holdout = HERE.parent / 'e180_holdout'
    feature_file = holdout / 'native_adduct_fpnet_features.py'
    features = feature_file.read_text()
    energy = c34.function((holdout / 'energy.py').read_text(), 'energy_values')
    primary = c34.literals((HERE / 'e180_precursor_transfer.py').read_text(), 'PROTON', 'WATER')
    book = json.loads(checked(donor, c34.DONOR_PIN).read_bytes())
    wrapper = c34.literals(''.join(book['cells'][4]['source']), 'FROZEN_B64', 'FROZEN_SHA256')
    inner = zlib.decompress(base64.b64decode(wrapper['FROZEN_B64']))
    if sha256(inner).hexdigest() != wrapper['FROZEN_SHA256']:
        raise ValueError('Cannot reproduce the original C34 native helper payload')
    cell = ''.join(json.loads(inner)['cells'][34]['source'])
    native = c34.function(c34.literals(cell, 'CORE')['CORE'], 'molecule_logits')
    if sha256(cell.encode()).hexdigest() != c34.CELL_PIN or sha256(native.encode()).hexdigest() != c34.HELPER_PIN:
        raise ValueError('Original C34 cell or molecular aggregation helper changed')
    previous = json.loads((c34.ROOT / 'data/references/075-e18057-c34-query-cache-2026-11-28.json').read_bytes())
    provenance = previous['seal']['source']
    if (previous['status'], previous['cache_status'], provenance['helper_sha256'], provenance['ordered_bits_sha256'],
            provenance['checkpoints']) != ('SEALED', 'COMPLETE', c34.HELPER_PIN, c34.BIT_PIN, c34.CHECKPOINTS):
        raise ValueError('The prior verified C34 representation provenance differs')
    roster = json.loads(roster_seal.read_bytes())
    cohorts = roster_contract(roster)
    pins = dict(roster_ref=roster_ref, roster_seal=digest(roster_seal), manifest=roster['manifest_sha256'],
                source_rows=roster['source_rows'], control_mass_da=roster['wrong_teacher_max_neutral_delta_da'],
                cohorts=cohorts, july_sha256=JULY_SHA)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    names = ('JULY', 'JULY_FILE', 'JULY_SHA', 'ROSTER_SEAL', 'MANIFEST', 'SEAL', 'WEIGHTS', 'NATIVE', 'ANCHOR',
             'TRAIN_COLUMNS', 'POSITIVE_ELECTRON', 'RANK', 'RIDGE', 'SHRINKAGE', 'NULL_REPEATS',
             'NULL_SEED', 'POLICY')
    constants = {name: globals()[name] for name in names} | primary | {
        name: getattr(c34, name) for name in ('ASSETS', 'FOLD', 'N_BITS', 'HELPER_PIN')}
    runtime = '\n\n'.join((
        'import json,os,re,subprocess,sys\nfrom hashlib import file_digest,sha256\nfrom pathlib import Path\n'
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")\n'
        'os.environ["OPENBLAS_NUM_THREADS"]="4"\nimport numpy as np',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
        *map(getsource, (digest, checked, mounted, ammonium.measured_rows, ammonium.cosine, ammonium.cluster_interval,
                         roster_contract, frozen_roster, july_spectrum, extract, reciprocal_blocks, fit_displacements, apply_correction,
                         contrasts, validate, run_fit)), c34.function(features, 'locate'),
        c34.function(features, 'acquire_models'), native, energy, f'run_fit(inputs,out,{pins!r},{provenance!r})\n',
    ))
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                dataset_sources=[JULY, c34.ASSETS + '/9', c34.FOLD + '/5', common['WHEEL'] + '/1'],
                kernel_sources=[roster_ref], competition_sources=[])
    raw = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{owner}/{SLUG}/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), outputs=[SEAL, WEIGHTS], timeout_seconds=2400)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--donor', required=True, type=Path)
    parser.add_argument('--roster-ref', required=True)
    parser.add_argument('--roster-seal', required=True, type=Path)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(**vars(parser.parse_args())), ensure_ascii=False))
