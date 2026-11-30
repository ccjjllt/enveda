"""Seal measured multi-energy extensions of the frozen hard-isomer pairs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

import native_hard_isomer_inventory as inventory
import native_hard_isomer_pairs as hard
import native_reciprocal_pair_prepare as original
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-hard-collision-energy'
SIDECAR = 'native_hard_collision_energy_rows.parquet'
SIDE_SEAL = 'native_hard_collision_energy_seal.json'
ANCHOR = 40
COHORTS = {'train': (337, 316), 'validation': (51, 50)}
POLICY = ('40 eV remains frozen. Additional pairs use the same members and equal explicitly measured eV, '
          'an unchanged positive protonated timsTOF channel, and 10 ppm matching both between endpoints '
          'and between each endpoint and its own 40 eV anchor. No interpolation or replacement.')


def load_anchors(inputs, pin, role, pair_pins):
    import pyarrow.parquet as pq

    path = checked(mounted(inputs, pin['ref'], SEAL), pin['sha256'])
    seal = json.loads(path.read_bytes())
    expected_pairs, expected_formulas = COHORTS[role]
    if (seal['status'] != 'sealed' or seal['role'] != role or seal['threshold'] != .6
            or seal['seed'] != ANCHOR_SEED or seal['held_fold'] != HELD_FOLD
            or tuple(seal['channel']) != (SOURCE, INSTRUMENT, ADDUCT)
            or seal['ppm'] != PPM or seal['train_sha256'] != TRAIN_SHA
            or seal['pair_selection_sha256'] != pair_pins
            or seal['reciprocal_pairs'] != expected_pairs or seal['models_trained'] != 0
            or seal['competition_submission'] is not False):
        raise ValueError(f'Unexpected frozen anchor seal for {role}')
    structures, scans, pairs = (pq.read_table(checked(path.with_name(name), seal['outputs'][name]['sha256'])).to_pylist()
                                for name in (STRUCTURES, SCANS, PAIRS))
    if (len(pairs) != expected_pairs or len(scans) != len(structures) or len(scans) != 2 * expected_pairs
            or len({p['neutral_formula'] for p in pairs}) != expected_formulas
            or len({s['molecule_id'] for s in structures}) != len(structures)
            or len({s['parquet_row'] for s in scans}) != len(scans)):
        raise ValueError(f'Unexpected anchor roster for {role}')
    anchors, selection = [], []
    for index, pair in enumerate(pairs):
        endpoints = (scans[pair['scan_a']], scans[pair['scan_b']])
        ids = []
        for scan, expected_scan, struct_index in zip(endpoints, (2 * index, 2 * index + 1),
                                                     (pair['structure_a'], pair['structure_b']), strict=True):
            struct = structures[struct_index]
            if (scan['scan_index'] != expected_scan or scan['structure_index'] != struct_index
                    or struct['structure_index'] != struct_index or scan['molecule_id'] != struct['molecule_id']
                    or struct['neutral_formula'] != pair['neutral_formula'] or struct['split'] != role
                    or scan['split'] != role or scan['collision_energy_ev'] != [ANCHOR]
                    or (scan['source'], scan['instrument_type'], scan['adduct']) != (SOURCE, INSTRUMENT, ADDUCT)):
                raise ValueError(f'Inconsistent frozen scan and structure mapping for {role}')
            ids.append((scan['molecule_id'], scan['parquet_row'], scan['precursor_mz']))
        left, right = ids
        expected_id = sha256(f'{ANCHOR_SEED}{left[1]}/{right[1]}'.encode()).hexdigest()
        if (pair['pair_id'] != expected_id or pair['split'] != role or pair['collision_energy_ev'] != ANCHOR
                or left[0] == right[0] or not .6 <= pair['morgan_tanimoto'] < 1.):
            raise ValueError(f'Inconsistent measured hard pair for {role}')
        selection.append((-pair['morgan_tanimoto'], pair['mass_delta_ppm'], left, right, pair['neutral_formula'], ANCHOR))
        anchors.append((pair, *endpoints))
    if sha256(json.dumps(selection, separators=(',', ':'), allow_nan=False).encode()).hexdigest() != pair_pins[role]:
        raise ValueError(f'Frozen pair selection digest differs for {role}')
    closure = tuple({r[field] for r in rows} for rows, field in (
        (structures, 'molecule_id'), (structures, 'split_group'), (structures, 'neutral_formula'), (scans, 'parquet_row')))
    return seal, anchors, closure


def precursor_ppm(left, right):
    return abs(left - right) * 1e6 / min(left, right)


def extend_pairs(anchors, measured, raw, counters):
    extras, coverage = [], Counter()
    for pair, anchor_a, anchor_b in anchors:
        a, b = anchor_a['molecule_id'], anchor_b['molecule_id']
        for identity, scan in ((a, anchor_a), (b, anchor_b)):
            recorded = measured.get((identity, ANCHOR))
            if (recorded is None or recorded[1:] != (scan['parquet_row'], scan['precursor_mz'])
                    or any(raw[recorded[1]][field] != scan[field] for field in PEAKS)):
                raise ValueError('Re-read anchor does not match the frozen raw measured scan')
        energies = [ANCHOR]
        for energy in ENERGIES:
            if energy == ANCHOR:
                continue
            left, right = measured.get((a, energy)), measured.get((b, energy))
            if left is None or right is None:
                counters['missing_endpoint'] += 1
                continue
            _, row_a, mz_a = left
            _, row_b, mz_b = right
            delta = precursor_ppm(mz_a, mz_b)
            to_a = precursor_ppm(mz_a, anchor_a['precursor_mz'])
            to_b = precursor_ppm(mz_b, anchor_b['precursor_mz'])
            offsets = {row_a, row_b, anchor_a['parquet_row'], anchor_b['parquet_row']}
            if len(offsets) != 4 or max(delta, to_a, to_b) > PPM:
                counters['mismatched_rows_or_precursors'] += 1
                continue
            item = dict(pair_id=pair['pair_id'], split=pair['split'], collision_energy_ev=energy,
                        mass_delta_ppm=delta, to_anchor_ppm_a=to_a, to_anchor_ppm_b=to_b)
            for side, anchor, raw_row, mz in (('a', anchor_a, row_a, mz_a), ('b', anchor_b, row_b, mz_b)):
                item.update({f'anchor_scan_{side}': anchor['scan_index'], f'anchor_parquet_row_{side}': anchor['parquet_row'],
                             f'structure_{side}': anchor['structure_index'], f'parquet_row_{side}': raw_row,
                             f'precursor_mz_{side}': mz, **{f'{field}_{side}': raw[raw_row][field] for field in PEAKS}})
            extras.append(item)
            energies.append(energy)
        coverage[tuple(sorted(energies))] += 1
    return extras, coverage


def materialize(inputs, out, pins, role):
    import pyarrow as pa
    import pyarrow.parquet as pq

    start = monotonic()
    anchors, closures = {}, {}
    for label in ROLES:
        pin = pins['anchors'][label]
        seal, anchors[label], closures[label] = load_anchors(inputs, pin, label, pins['pair_selection_sha256'])
        if seal['source_archive'] != pins['inventory']['supply'] or seal['source_audit'] != pins['audit']:
            raise ValueError(f'Frozen spectral provenance differs for {label}')
    if any(a & b for a, b in zip(closures['train'], closures['validation'], strict=True)):
        raise ValueError('Frozen roles intersect in identity, scaffold, formula or anchor row')
    observed = read_inventory(inputs, pins['inventory'])
    audit_path = checked(mounted(inputs, pins['audit']['ref'], RESULT), pins['audit']['sha256'])
    audit = json.loads(audit_path.read_bytes())
    if (audit['status'] != 'audited' or audit['audit'] != observed['audit'] or audit['pins'] != pins['inventory']['supply']
            or json.loads(json.dumps(observed['exclusion'])) != audit['exclusions']):
        raise ValueError('Live measured acquisition inventory differs from the original audit')
    keys_to_role = {key: label for label in ROLES for key in closures[label][0]}
    chemistry = observed['chemistry']
    aliases = {label: {alias for key in closures[label][0] for alias in chemistry[key][0]} for label in ROLES}
    if aliases['train'] & aliases['validation']:
        raise ValueError('Frozen roles intersect at the raw or canonical identity level')
    for key, label in keys_to_role.items():
        expected_held = label == 'validation'
        if (observed['candidates'][key]['fold'] == HELD_FOLD) != expected_held or key in observed['main_denied']:
            raise ValueError('Extension crossed the original competition-panel or role exclusions')
        if expected_held and key in observed['old_denied']:
            raise ValueError('Extension crossed an earlier fitting closure')
    choices = {(key, energy): [(-observed['metadata'][offset]['num_peaks'], offset, mz) for offset, mz in options]
               for key in keys_to_role for energy, options in chemistry[key][2].items() if options}
    deduplication = Counter()
    measured, raw = measured_peaks(observed['train'], choices, {k: {'split': label} for k, label in keys_to_role.items()},
                                   deduplication)
    counters, extensions, coverage = {}, {}, {}
    for label in ROLES:
        counters[label] = Counter()
        extensions[label], coverage[label] = extend_pairs(anchors[label], measured, raw, counters[label])
    all_rows = [scan['parquet_row'] for label in ROLES for _, a, b in anchors[label] for scan in (a, b)]
    all_rows.extend(row[f'parquet_row_{side}'] for label in ROLES for row in extensions[label] for side in ('a', 'b'))
    if len(set(all_rows)) != len(all_rows):
        raise ValueError('Measured row reused between extensions or roles')
    fields = [('pair_id', pa.string()), ('split', pa.string()), ('collision_energy_ev', pa.int64()),
              ('mass_delta_ppm', pa.float64()), ('to_anchor_ppm_a', pa.float64()), ('to_anchor_ppm_b', pa.float64())]
    for side in ('a', 'b'):
        fields += [(f'{name}_{side}', pa.int64()) for name in ('anchor_scan', 'anchor_parquet_row', 'structure', 'parquet_row')]
        fields.append((f'precursor_mz_{side}', pa.float64()))
        fields += [(f'{name}_{side}', pa.list_(pa.float64())) for name in PEAKS]
    out.mkdir(parents=True, exist_ok=True)
    path = out / SIDECAR
    pq.write_table(pa.Table.from_pylist(extensions[role], schema=pa.schema(fields)), path, compression='zstd')
    counts = {label: {','.join(map(str, energies)): count for energies, count in sorted(coverage[label].items())}
              for label in ROLES}
    result = dict(status='sealed', role=role, policy=POLICY, anchor_eV=ANCHOR, allowed_eV=ENERGIES,
                  ppm=PPM, channel=[SOURCE, INSTRUMENT, ADDUCT], held_fold=HELD_FOLD,
                  anchor=pins['anchors'][role], pair_selection_sha256=pins['pair_selection_sha256'],
                  anchor_pairs=len(anchors[role]), input_train_sha256=TRAIN_SHA, source_archive=pins['inventory']['supply'],
                  source_audit=pins['audit'], coverage=counts, extra_rows=len(extensions[role]),
                  skipped=counters[role], peak_deduplication=deduplication, raw_row_reuse=0,
                  outputs={SIDECAR: dict(bytes=path.stat().st_size, sha256=digest(path))},
                  models_trained=0, competition_submission=False, seconds=round(monotonic() - start, 3))
    (out / SIDE_SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build(out, role, isolation_source):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    source_pins, mounts = inventory.inventory_inputs(isolation_source)
    receipt = json.loads((inventory.REFERENCES / '075-native-hard-pairs-m060-2026-11-29.json').read_bytes())
    anchors, shared = {}, None
    for label in original.ROLES:
        entry = receipt['data'][label]
        seal = entry['seal']
        counts = seal['cohorts'][label]
        expected = dict(archive=seal['source_archive'], audit=seal['source_audit'], selection=seal['pair_selection_sha256'])
        if (entry['ref'] != f'jiyujia/{hard.SLUG}-m060-{label}/1' or seal['role'] != label
                or seal['status'] != 'sealed' or seal['threshold'] != .6 or seal['seed'] != hard.SEED
                or seal['source_archive'] != source_pins['supply'] or (shared is not None and expected != shared)
                or (counts['pairs'], counts['formulas']) != COHORTS[label] or counts['energies'] != {'40': counts['pairs']}
                or seal['competition_submission'] is not False or seal['models_trained'] != 0):
            raise ValueError(f'Expected the verified hard-isomer 40 eV role {label}')
        anchors[label] = {key: entry[key] for key in ('ref', 'sha256')}
        shared = expected
    pins = dict(inventory=source_pins, anchors=anchors, audit=shared['audit'], pair_selection_sha256=shared['selection'])
    constants = {name: getattr(original, name) for name in ('PEAKS', 'ROLES', 'SEAL', 'STRUCTURES', 'SCANS', 'PAIRS')}
    constants.update(ANCHOR_SEED=hard.SEED, ANCHOR=ANCHOR, COHORTS=COHORTS, SIDECAR=SIDECAR,
                     SIDE_SEAL=SIDE_SEAL, POLICY=POLICY)
    runtime = '\n\n'.join((inventory.inventory_runtime(common),
        '\n'.join(f'{name} = {value!r}' for name, value in constants.items()),
        functions(HERE / 'native_reciprocal_pair_prepare.py', ('measured_peaks',)),
        functions(Path(__file__), ('load_anchors', 'precursor_ppm', 'extend_pairs', 'materialize')),
        f'materialize(inputs, Path("/kaggle/working"), {pins!r}, {role!r})\n'))
    slug = f'{SLUG}-{role}'
    compile(runtime, slug, 'exec')
    mounts.extend([pins['audit']['ref'], *(pin['ref'] for pin in anchors.values())])
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    competition_sources=[original.COMPETITION], dataset_sources=[common['WHEEL'] + '/1'],
                    docker_image=common['IMAGE'])
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=metadata['id'] + '/1', role=role, pins=pins, mounts=mounts, outputs=[SIDECAR, SIDE_SEAL],
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--role', choices=original.ROLES, required=True)
    cli.add_argument('--isolation-source', type=Path,
                     default=Path('/private/tmp/enveda-native-head-training-roster-1129fresh/labels/run.py'))
    print(json.dumps(build(**vars(cli.parse_args()))))
