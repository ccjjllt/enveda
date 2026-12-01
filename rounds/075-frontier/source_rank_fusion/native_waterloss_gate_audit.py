"""Locate the first depleted gate for reported water-loss spectra in the official train."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import native_multiview_nonh_capacity as capacity


OWNER = 'jiyujia'
SLUG = 'enveda-075-waterloss-gates'
OUTPUT = 'native_waterloss_gate_audit.json'
LOSSES = {
    '[M-H2O+H]+': (1, '[M+H]+'), '[M-H2O-H]-': (1, '[M-H]-'),
    '[M-2H2O+H]+': (2, '[M+H]+'), '[M-H4O2+H]+': (2, '[M+H]+'),
}
METADATA = ('inchikey14', 'ingest_lib', 'instrument_type', 'adduct', 'precursor_mz', 'num_peaks',
            'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units',
            'ionization_mode')


def energy_kind(row):
    values = row['collision_energy_ev']
    if scalar_ev(values) is not None:
        return 'scalar_in_range'
    if isinstance(values, (tuple, list)) and len(values) > 1:
        return 'multiple_numeric' if all(scalar_ev(value) is not None for value in values) else 'invalid_multi'
    return 'invalid_scalar' if values else 'missing'


def ppm_delta(observed, expected):
    return abs(observed - expected) * 1e6 / expected if expected > 0 else float('inf')


def frames(row, structure):
    loss, parent = LOSSES[row['adduct']]
    mass = structure['neutral_exact_mass_da'] + SHIFTS[parent]
    targets = {f'parent_minus_{count}_water': mass - count * WATER for count in range(loss + 1)}
    native = f'parent_minus_{loss}_water'
    precursor = row['precursor_mz']
    if not precursor or not isfinite(precursor) or precursor <= 0:
        return 'missing_or_invalid', native, targets
    nearest, error = min(((name, ppm_delta(precursor, target)) for name, target in targets.items()),
                         key=lambda item: item[1])
    if error <= 10:
        return nearest + '_10ppm', native, targets
    if error <= 20:
        return nearest + '_10_to_20ppm', native, targets
    return 'outside_all_frames_20ppm', native, targets


def data_rows(train):
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    fields = set(train.schema_arrow.names)
    missing = set(METADATA) - fields
    if missing:
        raise ValueError(f'Official spectrum metadata fields changed: {missing}')
    columns = [*METADATA, 'spectrum_id'] if 'spectrum_id' in fields else list(METADATA)
    query = pa.array(list(LOSSES))
    start = 0
    for batch in train.iter_batches(batch_size=32768, columns=columns):
        indices = np.flatnonzero(pc.is_in(batch.column(3), value_set=query).to_numpy(zero_copy_only=False))
        for index, item in zip(indices, batch.take(indices).to_pylist(), strict=True):
            yield start + int(index), item
        start += len(batch)


def diagnose(inputs, out, profiles):
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected metric-compatible RDKit')
    anchor = checked(mounted(inputs, INVENTORY, 'cr1_official_train_inventory.json'), INVENTORY_SEAL)
    inventory = json.loads(anchor.read_text())
    population = pq.read_table(checked(anchor.with_name(INVENTORY_FILE), inventory['files'][INVENTORY_FILE])).to_pylist()
    train = pq.ParquetFile(checked(mounted(inputs, COMPETITION, 'train.parquet'), TRAIN_SHA))
    if train.metadata.num_rows != inventory['training_rows']:
        raise ValueError('Pinned official training offsets disagree')
    denied_keys, denied_scaffolds, isolation = exclusions(inputs, profiles, identity_function())
    banks = {role: reserve_bank(population, role, denied_keys, denied_scaffolds) for role in ROLE_SOURCES}
    historical = defaultdict(set)
    for row in population:
        for raw in row['raw_connectivities']:
            historical[raw].add((row['molecule_id'], row['split']))
    by_source, wanted = defaultdict(Counter), {}
    strict = {role: defaultdict(dict) for role in ROLE_SOURCES}
    candidates = defaultdict(set)
    for offset, row in data_rows(train):
        ion, raw = row['adduct'], row['inchikey14']
        source, instrument = row['ingest_lib'] or 'missing', row['instrument_type']
        polarity = 'positive' if ion.endswith('+') else 'negative'
        role = next((name for name, sources in ROLE_SOURCES.items() if source in sources), None)
        group_key = (source, ion)
        count = by_source[group_key]
        count['reported_waterloss_rows'] += 1
        reported = row['ionization_mode']
        count['reported_polarity:' + (reported if reported in ('positive', 'negative')
                                      else 'other' if reported else 'missing')] += 1
        if role is None:
            count['outside_declared_sources'] += 1
            continue
        structures, mapping, _, _ = banks[role]
        old = historical.get(raw, set())
        if raw not in mapping:
            if not old:
                count['unlisted_raw_connectivity'] += 1
            elif len(old) > 1:
                count['ambiguous_raw_connectivity'] += 1
            elif next(iter(old))[1] != role:
                count['outside_role_split'] += 1
            else:
                count['blocked_by_held_identity_or_scaffold'] += 1
            continue
        count['role_isolated_rows'] += 1
        index = mapping[raw]
        if row['ionization_mode'] != polarity:
            count['wrong_or_missing_polarity'] += 1
            continue
        count['polarity_ok'] += 1
        if not instrument or instrument in ('__unknown__', 'N/A'):
            count['unknown_instrument'] += 1
            continue
        if 'nist' in str(row.get('spectrum_id') or '').casefold():
            count['nist_tag'] += 1
            continue
        if not row['num_peaks'] or row['num_peaks'] < 8:
            count['metadata_fewer_than_8_peaks'] += 1
            continue
        count['metadata_ok'] += 1
        ce = energy_kind(row)
        original = row['collision_energy_orig']
        if original:
            count[f'original_ce_report_present:{ce}'] += 1
        original_units = str(row['collision_energy_orig_units'] or '').casefold()
        units = original_units if original_units in ('ev', 'nce', '%', 'v') else ('other' if original_units else 'missing')
        frame, native, expected = frames(row, structures[index])
        count[f'frame:{frame}'] += 1
        count[f'ce:{ce}'] += 1
        count[f'ce_units:{units}'] += 1
        count[f'frame_ce:{frame}/{ce}'] += 1
        if not frame.endswith('_10ppm'):
            continue
        wanted[offset] = (group_key, role, index, frame, native, expected, ce)
        if frame != native + '_10ppm' or ce != 'scalar_in_range':
            continue
        energy = scalar_ev(row['collision_energy_ev'])
        channel = (index, source, instrument, ion)
        option = (int(row['num_peaks']), -offset, row['precursor_mz'])
        options = strict[role][channel]
        if energy not in options or option > options[energy]:
            options[energy] = option

    spectra = read_spectra(train, set(wanted), list(PEAKS)) if wanted else {}
    for offset, (group_key, role, index, frame, native, expected, ce) in wanted.items():
        count = by_source[group_key]
        spectrum = spectra[offset]
        if top_peaks(spectrum) is None:
            count[f'actual_peak_filter_failure:{frame}/{ce}'] += 1
            continue
        count[f'actual_peak_filter_pass:{frame}/{ce}'] += 1
        candidates[(group_key, 'native_single_spectrum' if frame == native + '_10ppm' else 'alternate_frame')].add(index)
        peaks = [(m, y) for m, y in zip(*(spectrum[key] for key in PEAKS), strict=True)
                 if m is not None and y is not None and isfinite(m) and isfinite(y) and m > 0 and y > 0]
        threshold = 0.005 * max(y for m, y in peaks)
        supported = {name for name, mass in expected.items()
                     if any(y >= threshold and ppm_delta(m, mass) <= 25 for m, y in peaks)}
        if native in supported:
            count[f'observed_native_ion:{frame}'] += 1
        if 'parent_minus_0_water' in supported:
            count[f'observed_parent_ion:{frame}'] += 1

    summaries = {}
    for role, options in strict.items():
        structures, _, _, _ = banks[role]
        rows, pair_audit = paired_rows(train, options, structures, role)
        attach_candidates(rows, structures, role)
        by_adduct = summarize_capacity(structures, options, rows)
        summaries[role] = dict(pair_audit=dict(pair_audit), by_adduct={ion: by_adduct[ion] for ion in LOSSES})
        formula_width = Counter(item['neutral_formula'] for item in structures)
        for (group_key, kind), indices in candidates.items():
            if group_key[0] not in ROLE_SOURCES[role]:
                continue
            by_source[group_key][f'{kind}_identities'] = len(indices)
            by_source[group_key][f'{kind}_identities_formula_width_ge2'] = sum(
                formula_width[structures[index]['neutral_formula']] >= 2 for index in indices)
    observed = [dict(source=source, adduct=adduct, counts=dict(counts))
                for (source, adduct), counts in sorted(by_source.items())]
    report = dict(status='measured', inventory_ref=INVENTORY, inventory_sha256=INVENTORY_SEAL,
                  official_train_sha256=TRAIN_SHA, capacity_parent_sha256=CAPACITY_PIN, isolation=isolation,
                  declared_role_sources=ROLE_SOURCES, reported_loss_rows=observed, strict_pairs=summaries,
                  scope='Exact declared water-loss aliases. The alternate theoretical parent/intermediate frames '
                        'are diagnostic only. Multiple numeric energies do not constitute separately measured '
                        'views. Parent and loss-ion peaks are measured above 0.5% at 25 ppm after the quality gate.',
                  test_read=False, competition_submission=False, pair_rows_exported=False, new_model_requests=0)
    payload = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + '\n'
    (out / OUTPUT).write_text(payload)
    print(json.dumps({'source_groups': len(observed), 'strict_roles': list(summaries)}), flush=True)


def build(out, np60_archive, version):
    receipts = Path(__file__).resolve().parents[3] / 'data/references'
    parent = json.loads((receipts / '075-native-multiview-nonh-capacity-2026-12-01.json').read_text())
    if parent['status'] != 'VERIFIED_CAPACITY':
        raise ValueError('Expected verified capacity predecessor')
    with TemporaryDirectory(prefix='waterloss-gates-base-') as tmp:
        staging = Path(tmp) / 'prior'
        base = capacity.build(staging, np60_archive)
        runtime = (staging / 'run.py').read_text()
        metadata = json.loads((staging / 'kernel-metadata.json').read_text())
    if base['runtime_sha256'] != parent['runtime_sha256']:
        raise ValueError('Capacity predecessor no longer reproduces')
    nodes = ast.parse(runtime).body
    prior = nodes[-2]
    entry = nodes[-1].value
    if not isinstance(prior, ast.FunctionDef) or prior.name != 'measure_capacity' or entry.func.id != 'measure_capacity':
        raise ValueError('Unexpected capacity packaging contract')
    profiles = ast.get_source_segment(runtime, entry.args[2])
    code = ''.join(runtime.splitlines(keepends=True)[:prior.lineno - 1])
    constants = dict(LOSSES=LOSSES, METADATA=METADATA, OUTPUT=OUTPUT, WATER=capacity.WATER,
                     CAPACITY_PIN=parent['aggregate_sha256'])
    code += '\n' + ''.join(f'{key}={value!r}\n' for key, value in constants.items())
    code += '\n\n'.join(getsource(f) for f in (energy_kind, ppm_delta, frames, data_rows, diagnose))
    code += f'\ndiagnose(inputs,out,{profiles})\n'
    compile(code, SLUG, 'exec')
    metadata.update(id=f'{OWNER}/{SLUG}', title=SLUG)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    config = (json.dumps(metadata, indent=2) + '\n').encode()
    (out / 'run.py').write_bytes(code.encode())
    (out / 'kernel-metadata.json').write_bytes(config)
    return dict(status='PACKAGED', ref=f'{OWNER}/{SLUG}/{version}', output=OUTPUT, mounts=metadata['kernel_sources'],
                runtime_sha256=sha256(code.encode()).hexdigest(), metadata_sha256=sha256(config).hexdigest(),
                capacity_parent_sha256=parent['aggregate_sha256'], device='CPU', private=True,
                internet=False, competition_submission=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--np60-archive', type=Path, required=True)
    cli.add_argument('--version', type=int, default=2)
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
