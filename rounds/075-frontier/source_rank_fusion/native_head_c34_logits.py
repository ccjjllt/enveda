"""Package a label-free CPU capture of native C34 evidence on frozen Main512 spectra."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import los_e18057_fpnet_cache as native
from production_v80_c34_depth import V4_SOURCE_SHA


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = 'enveda-075-native-head-c34-logits'
VERSION = 2
BASE = ROOT / 'artifacts/075-frontier/production-v80-guarded-npx-v4/experiment.ipynb'
ARRAY = 'native_head_c34_logits.npz'
PAIRS = 'native_head_c34_logits_pairs.json'
SEAL = 'native_head_c34_logits_seal.json'
BLIND_SEAL = 'native_head_training_blind_seal.json'
MAIN_SEAL = 'native_head_main_c41_seal.json'
MAIN_ROWS = 'native_head_main_c41_rows.json'
CASES, SCANS, MAX_PPM, N_BITS = 512, 988, 10., native.N_BITS
FIELDS = ('molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'ionization_mode', 'instrument_type',
          'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units',
          'ms2_mzs', 'ms2_normalized_intensities')


def read_panel(inputs, pins):
    import pyarrow.parquet as pq

    blind, stock = pins['blind'], pins['main']
    path = checked(locate(inputs, BLIND_SEAL, blind['ref'].split('/')[1]), blind['seal_sha256'])
    binding = json.loads(path.read_bytes())
    if ((binding['status'], binding['mode'], binding['cases'], binding['scans']) != ('sealed', 'blind', CASES, SCANS)
            or binding['labels_exported'] is not False or binding['competition_submission'] is not False
            or binding['roster_sha256'] != blind['roster_sha256'] or binding['scans_sha256'] != blind['scans_sha256']
            or binding['outputs']['test.parquet']['sha256'] != blind['query_sha256']):
        raise ValueError('Expected the exact 512-query anonymous spectral roster')
    quotas = {key: item['kept'] for key, item in binding['quotas'].items()}
    if quotas != {'fit/enveda-180/timsTOF': 256, 'internal/enveda-180/timsTOF': 128,
                  'external/gnps/Orbitrap': 64, 'external/pluskal_ms2/Orbitrap': 64}:
        raise ValueError('Blind acquisition quotas cannot prove the Orbitrap evaluation role')
    forbidden = ('native_head_training_labels.json', 'native_head_fit_labels.json', 'native_head_validation_labels.json')
    if any(any(inputs.rglob(name)) for name in forbidden):
        raise ValueError('The spectral extraction must have no answer labels mounted')
    queries = checked(path.with_name('test.parquet'), blind['query_sha256'])
    stock_path = checked(locate(inputs, MAIN_SEAL, stock['ref'].split('/')[1]), stock['seal_sha256'])
    archived = json.loads(stock_path.read_bytes())
    if (archived['status'] != 'sealed' or (archived['cases'], archived['scans']) != (CASES, SCANS)
            or archived['blind'] != blind or archived['labels_exported'] is not False or archived['label_mounts'] != []
            or archived['competition_submission'] is not False or archived['artifacts'][MAIN_ROWS] != stock['rows_sha256']):
        raise ValueError('Frozen Main ranks differ from the original acquisition roster')
    orders = json.loads(checked(stock_path.with_name(MAIN_ROWS), stock['rows_sha256']).read_bytes())
    raw = pq.read_table(queries, columns=list(FIELDS)).to_pylist()
    ids = sorted({row['molecule_id'] for row in raw})
    if (len(raw) != SCANS or len({row['spectrum_id'] for row in raw}) != SCANS or len(ids) != CASES
            or orders.keys() != set(ids) or sha256(''.join(mid + '\n' for mid in ids).encode()).hexdigest() != blind['roster_sha256']
            or sha256(''.join(f'{r["molecule_id"]}/{r["spectrum_id"]}\n' for r in raw).encode()).hexdigest()
            != blind['scans_sha256']):
        raise ValueError('Raw query rows and original Main slates do not share exact query IDs and scan order')
    return ids, raw


def energy_key(row, energy):
    unit = row['collision_energy_orig_units']
    original = row['collision_energy_orig']
    if unit not in ('eV', 'NCE') or original is None or not len(energy) or not np.isfinite(energy).all():
        return None
    try:
        values = np.atleast_1d(np.asarray(original, np.float64))
    except (ValueError, TypeError):
        return None
    if not len(values) or not np.isfinite(values).all() or np.any(values < 0) or np.any(energy < 0):
        return None
    return unit, tuple(values.tolist()), tuple(energy.tolist())


def spectral_groups(raw, expected_scans=SCANS, expected_orbitrap=128):
    groups = defaultdict(list)
    for row in raw:
        x, y = (np.asarray(row[k], dtype='<f8') for k in ('ms2_mzs', 'ms2_normalized_intensities'))
        prec = float(row['precursor_mz'])
        if (row['adduct'] != '[M+H]+' or row['ionization_mode'] != 'positive'
                or row['instrument_type'] not in ('timsTOF', 'Orbitrap') or not 0 < prec < float('inf')
                or x.ndim != 1 or x.shape != y.shape or np.count_nonzero(
                    np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)) < 4):
            raise ValueError('The measured protonated spectrum does not match the native capture scope')
        raw_energy = row['collision_energy_ev']
        energy = np.atleast_1d(np.asarray(raw_energy, np.float64)) if raw_energy is not None else np.empty(0)
        order = np.lexsort((y, x))
        peak_hash = sha256(x[order].tobytes() + y[order].tobytes()).hexdigest()
        groups[row['molecule_id']].append(dict(mz=x, it=y, mode=1, adduct=row['adduct'], prec=prec,
                                              ce=float(energy.mean()) if len(energy) else np.nan,
                                              ce_n=len(energy) or 1, instrument=row['instrument_type'],
                                              energy=energy_key(row, energy), peak_hash=peak_hash,
                                              spectrum_id=row['spectrum_id']))
    if (sum(len(r) for r in groups.values()) != expected_scans or any(not 1 <= len(r) <= 16 for r in groups.values())
            or any(len({s['instrument'] for s in scans}) != 1 for scans in groups.values())
            or sum(scans[0]['instrument'] == 'Orbitrap' for scans in groups.values()) != expected_orbitrap):
        raise ValueError('Scan cap or the acquisition-only external-role classification changed')
    return groups


def make_pairs(groups):
    profiles, status = defaultdict(list), {}
    for mid, scans in sorted(groups.items()):
        if scans[0]['instrument'] != 'Orbitrap':
            status[mid] = 'role_unresolved_from_blind_input'
        elif any(row['energy'] is None for row in scans):
            status[mid] = 'insufficient_recorded_energy'
        elif len({row['peak_hash'] for row in scans}) != len(scans):
            status[mid] = 'duplicate_recipient_peaks'
        else:
            order = sorted(range(len(scans)), key=lambda i: (scans[i]['energy'], scans[i]['prec'], scans[i]['spectrum_id']))
            profiles[tuple(scans[i]['energy'] for i in order)].append((mid, order))
    paired = {}
    for members in profiles.values():
        for mid, order in members:
            if len(members) == 1:
                status[mid] = 'no_same_scan_count_and_energy_profile'
                continue
            scans = groups[mid]
            peaks = {s['peak_hash'] for s in scans}
            options = []
            for other, donor_order in members:
                donors = groups[other]
                if other == mid or peaks.intersection(s['peak_hash'] for s in donors):
                    continue
                positions = tuple(zip(order, donor_order, strict=True))
                gaps = [1e6 * abs(scans[i]['prec'] - donors[j]['prec']) / min(scans[i]['prec'], donors[j]['prec'])
                        for i, j in positions]
                if max(gaps) <= MAX_PPM:
                    options.append((max(gaps), sum(gaps), other, positions))
            if not options:
                status[mid] = 'no_distinct_peaks_within_10ppm'
                continue
            max_gap, _, other, positions = min(options)
            status[mid] = 'paired'
            paired[mid] = (other, max_gap, sorted(positions))
    return paired, status


def capture(inputs, out, pins, provenance):
    import torch
    from rdkit import rdBase

    start = monotonic()
    torch.set_num_threads(4)
    ids, raw = read_panel(inputs, pins)
    groups = spectral_groups(raw)
    pairs, status = make_pairs(groups)
    bank, bits, _, _ = acquire_models(inputs, provenance, pins['assets'], pins['fold'])
    empty = np.empty(0, np.float64)
    real, zero, wrong, indices, audit = [], [], [], [], []
    with torch.inference_mode():
        for i, mid in enumerate(ids):
            scans = groups[mid]
            real.append(molecule_logits(bank, scans))
            zero.append(zero_molecule_logits(bank, [dict(s, mz=empty, it=empty) for s in scans]))
            row = dict(molecule_id=mid, instrument=scans[0]['instrument'], scans=len(scans), status=status[mid])
            if mid in pairs:
                other, max_gap, positions = pairs[mid]
                donors = groups[other]
                wrong.append(molecule_logits(bank, [dict(scans[a], mz=donors[b]['mz'], it=donors[b]['it'])
                                                     for a, b in positions]))
                indices.append(i)
                row.update(donor_molecule_id=other, max_precursor_ppm=max_gap,
                           donor_scan_ids=[donors[b]['spectrum_id'] for _, b in positions],
                           recipient_scan_ids=[scans[a]['spectrum_id'] for a, _ in positions],
                           energy_profiles=[scans[a]['energy'] for a, _ in positions])
            audit.append(row)
            if (i + 1) % 64 == 0:
                print(f'Captured {i + 1}/{CASES} exact Main observations', flush=True)
    arrays = dict(molecule_id=np.asarray(ids), real_logits=np.stack(real), zero_logits=np.stack(zero),
                  wrong_row=np.asarray(indices, dtype=np.int32), selected_raw_bits=bits,
                  wrong_logits=np.stack(wrong) if wrong else np.empty((0, N_BITS), dtype=np.float32))
    for name, count in (('real_logits', CASES), ('zero_logits', CASES), ('wrong_logits', len(indices))):
        value = arrays[name]
        if value.shape != (count, N_BITS) or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f'Invalid native evidence array {name}')
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / ARRAY, **arrays)
    (out / PAIRS).write_text(json.dumps(audit, separators=(',', ':'), allow_nan=False) + '\n')
    result = dict(status='sealed', device='cpu', cases=CASES, scans=SCANS, competition_submission=False,
                  labels_exported=False, label_mounts=[], vector_dtype='float32', vector_shape=[CASES, N_BITS],
                  source=pins, model_source=provenance, wrong_pairs=len(indices),
                  wrong_eligible_external_role=128, wrong_status=dict(Counter(status.values())),
                  controls={'zero': 'Remove all fragment peaks; retain recipient precursor, adduct, CE, and scan count.',
                            'wrong': 'Replace peaks only within proven external Orbitrap evaluation role. Require distinct '
                                     'peak tables, equal counts and exact recorded eV/NCE profiles, and all paired '
                                     'precursors within 10 ppm. The blind schema omits individual acquisition source.'},
                  artifacts={name: digest(out / name) for name in (ARRAY, PAIRS)},
                  elapsed_s=round(monotonic() - start, 3), rdkit=rdBase.rdkitVersion, torch=torch.__version__)
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='sealed', cases=CASES, wrong_pairs=len(indices), elapsed_s=result['elapsed_s'])), flush=True)


def exact_logits_helpers(base, inner_sha256):
    book = json.loads(native.checked(base, V4_SOURCE_SHA).read_bytes())
    wrapper = native.literals(''.join(book['cells'][4]['source']), 'FROZEN_B64', 'FROZEN_SHA256')
    archived = base64.b64decode(wrapper['FROZEN_B64'], validate=True)
    if sha256(archived).hexdigest() != wrapper['FROZEN_SHA256'] or wrapper['FROZEN_SHA256'] != inner_sha256:
        raise ValueError('Frozen competition C34 donor is not the one from the archived Main run')
    cell = ''.join(json.loads(archived)['cells'][34]['source'])
    helper = native.function(native.literals(cell, 'CORE')['CORE'], 'molecule_logits')
    if (sha256(cell.encode()).hexdigest(), sha256(helper.encode()).hexdigest()) != (native.CELL_PIN, native.HELPER_PIN):
        raise ValueError('Original C34 aggregation helper changed')
    merge = "mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])"
    if helper.count(merge) != 1:
        raise ValueError('Could not locate the original no-fragment merge site')
    zero_helper = helper.replace('def molecule_logits(', 'def zero_molecule_logits(', 1).replace(
        merge, 'mm, ii = np.empty(0, np.float64), np.empty(0, np.float64)', 1)
    return helper, zero_helper


def build(out, base=BASE):
    refs = ROOT / 'data/references'
    roster = json.loads((refs / '075-native-head-training-roster-2026-11-29.json').read_bytes())
    main = json.loads((refs / '075-native-head-main-listwise-2026-11-29.json').read_bytes())
    features = json.loads((refs / '075-e180-native-fpnet-features-full-2026-11-28.json').read_bytes())
    original = main['native_seal']
    blind = roster['verified']['blind']
    fold = native.FOLD + '/5'
    pins = dict(blind=original['blind'], main=dict(ref=main['native_ref'], seal_sha256=main['native_seal_sha256'],
                                                  rows_sha256=original['artifacts'][MAIN_ROWS]),
                assets=features['result']['feature_refs']['assets'], fold=fold)
    provenance = features['result']['model_source']
    if (roster['status'] != 'VERIFIED' or main['status'] != 'VERIFIED' or features['status'] != 'SEALED'
            or (original['cases'], original['scans']) != (CASES, SCANS) or original['blind']['ref'] != blind['ref']
            or blind['seal_sha256'] != original['blind']['seal_sha256']
            or pins['assets'] != native.ASSETS + '/9' or fold not in original['provenance']['datasets']
            or features['result']['feature_refs']['fold'] not in (native.FOLD, fold)
            or provenance['checkpoints'] != native.CHECKPOINTS or provenance['ordered_bits_sha256'] != native.BIT_PIN):
        raise ValueError('Use the sealed Main512 archive and exact original fingerprint checkpoints')
    helper, zero_helper = exact_logits_helpers(base, original['provenance']['inner_sha256'])
    assets = run_path(str(HERE.parent / 'e180_holdout/native_adduct_fpnet_features.py'))
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    names = ('ARRAY', 'PAIRS', 'SEAL', 'BLIND_SEAL', 'MAIN_SEAL', 'MAIN_ROWS', 'CASES', 'SCANS', 'MAX_PPM', 'N_BITS', 'FIELDS')
    runtime = '\n\n'.join((
        'from collections import Counter,defaultdict\nfrom hashlib import file_digest,sha256\n'
        'import json,subprocess,sys\nfrom pathlib import Path\nfrom time import monotonic\nimport numpy as np\n'
        'inputs = Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{n} = {globals()[n]!r}' for n in names),
        *(getsource(assets[name]) for name in ('digest', 'checked', 'locate', 'acquire_models')),
        helper, zero_helper, *(getsource(f) for f in (read_panel, energy_key, spectral_groups, make_pairs, capture)),
        f'capture(inputs, Path("/kaggle/working"), {pins!r}, {provenance!r})\n',
    ))
    compile(runtime, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    mounts = [pins['blind']['ref'], pins['main']['ref']]
    datasets = [pins['assets'], pins['fold'], common['WHEEL'] + '/1']
    meta = dict(id=f'{native.OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    meta_raw = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(meta_raw)
    return dict(ref=f"{meta['id']}/{VERSION}", runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(meta_raw).hexdigest(), source_sha256=native.digest(Path(__file__)),
                kernel_sources=mounts, dataset_sources=datasets, outputs=[SEAL, ARRAY, PAIRS], inputs=pins)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--base', type=Path, default=BASE)
    print(json.dumps(build(**vars(cli.parse_args()))))
