"""Audit independently recovered multi-parent VT0 rows across exact active windows."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from pluskal_v80_acquisition_archive import write_package
from v80_parent_index_audit import ASSETS, OWNER, PID, ROWS, VT, locate, product_parents
from v80_parent_index_windows import EXPECTED_ACTIVE, SEAL as WINDOW_SEAL, merge_ranges, runtime_source
from v80_parent_index_windows_grade import BLIND as WINDOWS, PUBLISHED_PID_SHA256, checked


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-v80-parent-multiple-audit'
OUTPUT = 'v80_parent_multiple_audit.json'


def recover(inputs, windows):
    scope = VT.split('/')[1]
    arrays = {name: np.load(locate(inputs, f'vt_{name}.npy', scope), mmap_mode='r', allow_pickle=False)
              for name in ('off', 'smiles', 'npar', 'tfmask')}
    offsets = arrays['off']
    if (offsets.shape != (ROWS + 1,) or any(arrays[name].shape != (ROWS,) for name in ('tfmask', 'npar'))
            or int(offsets[0]) != 0 or int(offsets[-1]) != len(arrays['smiles'])):
        raise ValueError('The exact VT0 vectors are not row-aligned')
    transform_names = locate(inputs, 'vt_tf_names.json', scope)
    names = json.loads(checked(transform_names, TRANSFORM_ORDER_SHA256))
    if len(names) != 45 or len(set(names)) != 45:
        raise ValueError('The pinned VT0 transform order has changed')
    contract = load_public_contract()
    pool_file = locate(inputs, 'pool_meta.parquet', 'casmi26-v2-pool')
    if contract['file_hash'](pool_file) != contract['POOL_SHA256']:
        raise ValueError('The published parent pool changed')
    pool = pq.read_table(pool_file, columns=['pid', 'mass', 'smiles', 'train_sid'])
    masses, pids = (pool[name].to_numpy() for name in ('mass', 'pid'))
    if (len(pool) != contract['POOL_ROWS'] or not np.isfinite(masses).all() or np.any(masses <= 0)
            or np.any(np.diff(masses) < 0) or np.unique(pids).size != len(pool)):
        raise ValueError('The complete published pool is not mass-sorted and unique')
    parent_texts = pool['smiles'].to_pylist()
    linked = {int(pid) for pid, sid in zip(pids, pool['train_sid'].to_pylist(), strict=True)
              if sid is not None and sid >= 0}
    pool_order = {int(pid): row for row, pid in enumerate(pids)}
    _, derive = contract['public_source'](locate(inputs, 'derive.py', 'casmi26-v4b-models'))
    reactions, deltas = {}, {}
    for name in names:
        reactions[name] = derive._rxn(name).RunReactants
        elements = derive._TRANSFORMS[name][1]
        corrected = contract['DELTA_CORRECTIONS'].get(name, elements)
        deltas[name] = sorted({derive._delta_mass(elements), derive._delta_mass(corrected)})
    by_panel = {panel: [first + int(pos)
                        for first, stop in merge_ranges((w['first_row'], w['stop_row']) for w in rows)
                        for pos in np.flatnonzero(arrays['npar'][first:stop] > 1)]
                for panel, rows in windows.items()}
    by_panel['all'] = sorted({row for rows in by_panel.values() for row in rows})
    recovered = {}
    for row in by_panel['all']:
        start, stop = int(offsets[row]), int(offsets[row + 1])
        literal, _, _ = product_parents(bytes(arrays['smiles'][start:stop]).decode('ascii'),
                                        int(arrays['tfmask'][row]), names, reactions, deltas,
                                        masses, parent_texts, pids)
        recovered[row] = [int(arrays['npar'][row]), literal]
    return by_panel, recovered, pool_order, linked


def summarize(rows, recovered, public, pool_order, linked):
    counts = Counter()
    rules = dict.fromkeys(('min_pid', 'max_pid', 'first_pool_row', 'last_pool_row',
                          'first_training_pool_row', 'last_training_pool_row'), 0)
    complete_rules = dict.fromkeys(rules, 0)
    for row in rows:
        published = int(public[row])
        expected, candidates = recovered[row]
        measured = [pid for pid in candidates if pid in linked]
        complete = len(candidates) == expected
        counts.update(rows=1, count_matches=complete, any_parent=bool(candidates),
                      unique_recovered=len(candidates) == 1, released_parent_in_set=published in candidates,
                      released_training=published in linked, reconstructed_training=bool(measured),
                      additional_training_when_released_unlinked=bool(measured) and published not in linked,
                      released_training_not_recovered=published in linked and published not in candidates,
                      multiple_training=len(measured) > 1)
        if len(candidates) < 2 or published not in candidates:
            continue
        counts['comparable_parent_choices'] += 1
        counts['comparable_count_matched_choices'] += complete
        choices = (min(candidates), max(candidates), min(candidates, key=pool_order.__getitem__),
                   max(candidates, key=pool_order.__getitem__),
                   min(measured or candidates, key=pool_order.__getitem__),
                   max(measured or candidates, key=pool_order.__getitem__))
        for rule, choice in zip(rules, choices, strict=True):
            rules[rule] += choice == published
            complete_rules[rule] += complete and choice == published
    return dict(counts=counts, tie_matches=rules, tie_matches_count_matched=complete_rules)


def audit(inputs, out, window_pin, expected_rows, expected_linked):
    RDLogger.DisableLog('rdApp.*')
    source = locate(inputs, WINDOW_SEAL, WINDOWS.split('/')[1])
    seal = json.loads(checked(source, window_pin))
    windows = seal['windows']
    if (seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['original_pid_mounted'] is not False
            or seal['competition_submission'] or seal['multiple_parent_rows'] != expected_rows
            or {name: len(rows) for name, rows in windows.items()} != EXPECTED_ACTIVE
            or rdBase.rdkitVersion != '2026.03.3'):
        raise ValueError('The archived active search windows differ from the verified singleton trial')
    by_panel, recovered, pool_order, linked = recover(inputs, windows)
    if len(recovered) != expected_rows:
        raise ValueError('The multi-parent rows do not fill the exact sealed union')
    frozen = sha256(json.dumps(recovered, separators=(',', ':'), sort_keys=True).encode()).hexdigest()
    path = locate(inputs, 'vt_pid.npy', PID.split('/')[1])
    if load_public_contract()['file_hash'](path) != PUBLISHED_PID_SHA256:
        raise ValueError('The author parent release changed')
    public = np.load(path, mmap_mode='r', allow_pickle=False)
    if public.shape != (ROWS,) or public.dtype != np.dtype('<i4'):
        raise ValueError('Published parent IDs are not aligned with VT0')
    groups = {name: summarize(rows, recovered, public, pool_order, linked) for name, rows in by_panel.items()}
    if groups['all']['counts']['released_training'] != expected_linked:
        raise ValueError('The number of author training links differs from the detached singleton audit')
    result = dict(status='audited', no_labels=True, competition_submission=False, scored_spectra=False,
                  public_release_opened_after_recovery=True, active_windows=seal['active_windows'],
                  windows_ref=WINDOWS, windows_sha256=window_pin, recovered_sha256=frozen,
                  parent_release=PID, published_sha256=PUBLISHED_PID_SHA256, groups=groups,
                  individual_rows_exported=False)
    (out / OUTPUT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build(out):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    blind, grade = (json.loads((REFS / f'075-v80-parent-index-windows-{stage}-2026-11-30.json').read_bytes())
                    for stage in ('blind', 'grade'))
    if (blind['ref'] != WINDOWS or blind['status'] != 'VERIFIED_BLIND' or grade['status'] != 'VERIFIED'
            or grade['result']['blind_seal_sha256'] != blind['aggregate_sha256']):
        raise ValueError('Require the exact sealed windows and their detached source audit')
    expected_rows = blind['result']['multiple_parent_rows']
    expected_linked = grade['result']['sections']['all']['published_training_multiple']
    constants = {name: globals()[name] for name in ('WINDOWS', 'WINDOW_SEAL', 'OUTPUT', 'PID', 'PUBLISHED_PID_SHA256')}
    code = '\n\n'.join((
        'import subprocess, sys\nfrom collections import Counter, defaultdict\n'
        'from pathlib import Path\ninputs = Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'],
        'import numpy as np\nimport pyarrow.parquet as pq\nfrom rdkit import Chem, RDLogger, rdBase\n'
        'from rdkit.Chem import rdMolDescriptors',
        runtime_source().split('\ndef archived_windows(', 1)[0],
        '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
        *map(getsource, (checked, product_parents, recover, summarize, audit)),
        f'audit(Path("/kaggle/input"),Path("/kaggle/working"),{blind["aggregate_sha256"]!r},'
        f'{expected_rows!r},{expected_linked!r})',
    )) + '\n'
    compile(code, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=[WINDOWS],
                dataset_sources=[ASSETS, VT, PID, common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(observer_output=OUTPUT, labels_mounted=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(parser.parse_args().out), allow_nan=False))
