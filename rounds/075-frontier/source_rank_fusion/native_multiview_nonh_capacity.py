"""Measure non-protonated training support using the frozen multiview split."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import native_multiview_wide as wide


OWNER = 'jiyujia'
SLUG = 'enveda-075-multiview-nonh-cap'
OUTPUT = 'native_multiview_nonh_capacity.json'
WATER = 18.01056468403
PROTON = wide.SHIFTS['[M+H]+']
SHIFTS = {
    **wide.SHIFTS,
    '[M-H]-': -PROTON,
    '[M+NH4]+': 18.03382555335,
    '[M+K]+': 38.9626093265,
    '[M-H2O+H]+': PROTON - WATER,
    '[M-H2O-H]-': -PROTON - WATER,
    '[M-2H2O+H]+': PROTON - 2 * WATER,
    '[M-H4O2+H]+': PROTON - 2 * WATER,
    '[M+CH2O2-H]-': 46.0054793036 - PROTON,
}


def summarize_capacity(structures, channels, pairs):
    by_ion = {ion: [] for ion in SHIFTS}
    for pair in pairs:
        by_ion[pair['adduct']].append(pair)
    result = {}
    for ion, rows in by_ion.items():
        indices = {row['structure_index'] for row in rows}
        result[ion] = {
            'native_channels': sum(channel[3] == ion for channel in channels),
            'channels_with_separated_eV': sum(
                channel[3] == ion and max(levels) - min(levels) >= MIN_EV_SPAN
                for channel, levels in channels.items()
            ),
            'pairs': len(rows),
            'identities': len(indices),
            'scaffold_groups': len({structures[i]['split_group'] for i in indices}),
            'formulas': len({structures[i]['neutral_formula'] for i in indices}),
            'candidate_width': dict(Counter(str(len(row['candidates'])) for row in rows)),
            'matched_wrong_pairs': sum(row['wrong_query'] is not None for row in rows),
            'source_pairs': dict(Counter(row['source'] for row in rows)),
        }
    return result


def measure_capacity(inputs, out, profiles):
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
    roles = {}
    for role, sources in ROLE_SOURCES.items():
        structures, mapping, removed, _ = reserve_bank(population, role, denied_keys, denied_scaffolds)
        channels, scan_audit = acquisition_index(train, mapping, structures, role)
        pairs, pair_audit = paired_rows(train, channels, structures, role)
        attach_candidates(pairs, structures, role)
        roles[role] = dict(sources=list(sources), bank_identities=len(structures), removed_components=removed,
                           scan_audit=dict(scan_audit), pair_audit=dict(pair_audit),
                           by_adduct=summarize_capacity(structures, channels, pairs))
    report = dict(status='measured', inventory_ref=INVENTORY, inventory_sha256=INVENTORY_SEAL,
                  official_train_sha256=TRAIN_SHA, isolation=isolation, roles=roles, test_read=False,
                  competition_submission=False, pair_rows_exported=False, new_model_requests=0,
                  policy='Scope matches the closed multiview folds. Adduct and recorded polarity must agree. '
                         'Report measured, distinct spectra at least 5 eV apart with compatible 10 ppm precursors, '
                         'same-formula candidate width, and identical-source same-energy wrong controls.')
    (out / OUTPUT).write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps(report, allow_nan=False), flush=True)


def build(out, np60_archive):
    with TemporaryDirectory(prefix='native-nonh-census-') as tmp:
        staged = Path(tmp) / 'original'
        base = wide.build(staged, 'train', OWNER, np60_archive)
        runtime = (staged / 'run.py').read_text()
        metadata = json.loads((staged / 'kernel-metadata.json').read_text())
    nodes = ast.parse(runtime).body
    entry = nodes[-1].value
    last_function = nodes[-2]
    if (not isinstance(entry, ast.Call) or entry.func.id != 'write_freeze'
            or not isinstance(entry.args[2], ast.Dict) or entry.args[3].value != 'train'
            or not isinstance(last_function, ast.FunctionDef) or last_function.name != 'write_freeze'):
        raise ValueError('The multiview freeze packaging contract changed')
    profiles = ast.get_source_segment(runtime, entry.args[2])
    helpers = ''.join(runtime.splitlines(keepends=True)[:last_function.lineno - 1])
    shifts = f'SHIFTS={wide.SHIFTS!r}'
    meta = f'META={wide.META!r}'
    needle = "            if source not in ROLE_SOURCES[role] or not instrument or instrument in ('__unknown__', 'N/A'):"
    if any(helpers.count(part) != 1 for part in (shifts, meta, needle)):
        raise ValueError('The multiview acquisition contract changed')
    full = helpers.replace(shifts, f'SHIFTS={SHIFTS!r}').replace(meta, f'META={(*wide.META, "ionization_mode")!r}')
    full = full.replace(needle, "            polarity = 'positive' if str(adduct).endswith('+') else 'negative'\n"
                                "            if row['ionization_mode'] != polarity:\n                continue\n" + needle)
    full += f'\nOUTPUT={OUTPUT!r}\n\n{getsource(summarize_capacity)}\n\n{getsource(measure_capacity)}\n'
    full += f'measure_capacity(inputs,out,{profiles})\n'
    compile(full, SLUG, 'exec')
    metadata.update(id=f'{OWNER}/{SLUG}', title=SLUG)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    code_bytes = full.encode()
    metadata_bytes = (json.dumps(metadata, indent=2) + '\n').encode()
    (out / 'run.py').write_bytes(code_bytes)
    (out / 'kernel-metadata.json').write_bytes(metadata_bytes)
    return dict(status='PACKAGED', ref=f'{OWNER}/{SLUG}/1', output=OUTPUT,
                runtime_sha256=sha256(code_bytes).hexdigest(), metadata_sha256=sha256(metadata_bytes).hexdigest(),
                original_freeze_runtime_sha256=base['runtime_sha256'], mounts=metadata['kernel_sources'],
                device='CPU', private=True, internet=False, competition_submission=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--np60-archive', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
