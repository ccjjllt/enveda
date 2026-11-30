"""Reconstruct training-linked singleton VT0 parents in archived active mass windows."""

import argparse
import ast
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

from v80_parent_index_audit import ASSETS, ROWS, VT, locate


HERE = Path(__file__).resolve().parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-v80-parent-index-windows'
SEAL = 'v80_parent_index_windows_seal.json'
INDEX = 'v80_parent_index_windows.json'
VT_MASS_SHA256 = 'f0ab996ef48e857b67e76653bb661eb70d6e68d337fc2158a38e1367af5fced0'
TRANSFORM_ORDER_SHA256 = '8fc2d1f723321e2e7770a3bf7bb93d3fb0573af0f364c170bf5cc046c4b8c386'
EXPECTED_ACTIVE = {'riken80': 40, 'e18096': 43}
POLICY = ('Use the original archived active VT0 mass windows and released row metadata. '
          'Only publish a PID for a row with released npar=1 and exactly one independently recovered '
          'public-pool PID tied to official training. Match literal product SMILES and the corresponding '
          'released transform bit. Deduplicate parent-transform work across overlapping windows. '
          'Do not mount the original PID export, official training spectra, or scoring labels.')


def load_public_contract():
    return run_path(str(HERE.parent / 'virtual_np/generate.py'))


def merge_ranges(ranges):
    merged = []
    for start, stop in sorted(ranges):
        if start >= stop:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return merged


def archived_windows(mass, selections):
    import numpy as np

    windows = {}
    for panel, records in sorted(selections.items()):
        selected = []
        for alias, record in sorted(records.items()):
            target = float(record['target'])
            if not isfinite(target) or target <= 0:
                raise ValueError('The archived VT target mass must be finite and positive')
            lower = target / (1 + 4.6e-6)
            upper = target / (1 - 3.0e-6)
            first = int(np.searchsorted(mass, lower, 'left'))
            stop = int(np.searchsorted(mass, upper, 'right'))
            if stop - first != record['n_window']:
                raise ValueError(f'The published VT0 mass window differs for {panel}/{alias}')
            alias_digest = sha256(f'{panel}\0{alias}'.encode()).hexdigest()
            selected.append(dict(alias_sha256=alias_digest, target_mass=target, lower_mass=lower,
                                 upper_mass=upper, first_row=first, stop_row=stop, rows=stop-first))
        windows[panel] = selected
    return windows


def window_targets(mass, offsets, smiles, counts, masks, ranges, rules):
    import numpy as np

    targets = [{} for _ in range(rules)]
    extents = [[] for _ in range(rules)]
    total = singleton_count = 0
    for first, stop in ranges:
        row_counts = counts[first:stop]
        row_masses = mass[first:stop]
        row_masks = masks[first:stop]
        row_offsets = offsets[first:stop + 1]
        if (np.any(row_counts < 1) or not np.isfinite(row_masses).all() or np.any(np.diff(row_masses) < 0)
                or np.any(row_masks < 1) or np.any(np.right_shift(row_masks, rules))
                or np.any(row_offsets[1:] <= row_offsets[:-1])):
            raise ValueError('Malformed row metadata in a selected VT0 window')
        encoded_start = int(row_offsets[0])
        encoded = bytes(smiles[encoded_start:int(row_offsets[-1])])
        present = {}
        singleton_offsets = np.flatnonzero(row_counts == 1)
        for pos in singleton_offsets:
            key = encoded[int(row_offsets[pos]) - encoded_start:int(row_offsets[pos + 1]) - encoded_start]
            row = first + int(pos)
            value = float(row_masses[pos])
            bits = int(row_masks[pos])
            while bits:
                bit = bits & -bits
                rule = bit.bit_length() - 1
                targets[rule].setdefault(key, []).append(row)
                present.setdefault(rule, [value, value])[1] = value
                bits ^= bit
        for rule, extent in present.items():
            extents[rule].append(extent)
        total += stop - first
        singleton_count += singleton_offsets.size
    return targets, extents, total, int(singleton_count)


def replay_training_parents(targets, extents, masses, pids, smiles, names, derive, corrections, slack):
    import numpy as np
    from rdkit import Chem

    @lru_cache(maxsize=2048)
    def parse_parent(index):
        return Chem.MolFromSmiles(smiles[index])

    matches, by_rule = {}, {}
    for targets_for_rule, extents_for_rule, name in zip(targets, extents, names, strict=True):
        elements = derive._TRANSFORMS[name][1]
        deltas = {derive._delta_mass(elements), derive._delta_mass(corrections.get(name, elements))}
        ranges = merge_ranges((int(np.searchsorted(masses, lower - delta - slack, 'left')),
                               int(np.searchsorted(masses, upper - delta + slack, 'right')))
                              for lower, upper in extents_for_rule for delta in sorted(deltas))
        react = derive._rxn(name).RunReactants
        stats = dict(parent_transform_attempts=0, unparsed_training_parents=0, literal_products=0)
        for first, stop in ranges:
            for index in range(first, stop):
                stats['parent_transform_attempts'] += 1
                parent = parse_parent(index)
                if parent is None:
                    stats['unparsed_training_parents'] += 1
                    continue
                pid = int(pids[index])
                for product, *_ in react((parent,), 0):
                    try:
                        Chem.SanitizeMol(product)
                        key = Chem.MolToSmiles(product).encode('ascii')
                    except (RuntimeError, ValueError):
                        continue
                    rows = targets_for_rule.get(key)
                    if rows is None:
                        continue
                    stats['literal_products'] += 1
                    for row in rows:
                        if matches.setdefault(row, pid) != pid:
                            matches[row] = -1
        by_rule[name] = stats
    return matches, by_rule


def reconstruct(root, selections):
    """Given panel/alias records with target and n_window, return the sparse public parent index and summary."""
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    contract = load_public_contract()
    hash_file = contract['file_hash']
    scope = VT.split('/')[1]
    names_path = locate(root, 'vt_tf_names.json', scope)
    files = {key: locate(root, f'vt_{key}.npy', scope) for key in ('mass', 'off', 'smiles', 'tfmask', 'npar')}
    if (hash_file(names_path) != TRANSFORM_ORDER_SHA256 or hash_file(files['mass']) != VT_MASS_SHA256
            or rdBase.rdkitVersion != '2026.03.3'):
        raise ValueError('Expected the pinned transform order, VT0 masses, and official RDKit')
    names = json.loads(names_path.read_bytes())
    if not isinstance(names, list) or len(names) != 45 or len(set(names)) != 45:
        raise ValueError('Expected the 45 distinct published transforms in the pinned order')
    arrays = {key: np.load(path, mmap_mode='r', allow_pickle=False) for key, path in files.items()}
    mass, offsets, smiles, masks, counts = (arrays[key] for key in ('mass', 'off', 'smiles', 'tfmask', 'npar'))
    if (mass.shape != (ROWS,) or counts.shape != (ROWS,) or masks.shape != (ROWS,)
            or mass.dtype.kind != 'f' or counts.dtype.kind not in 'iu' or masks.dtype.kind not in 'iu'
            or offsets.shape != (ROWS + 1,) or int(offsets[0]) != 0 or int(offsets[-1]) != len(smiles)):
        raise ValueError('Published VT0 metadata does not align across rows')
    windows = archived_windows(mass, selections)
    ranges = merge_ranges((item['first_row'], item['stop_row']) for panel in windows.values() for item in panel)
    targets, extents, total, singletons = window_targets(mass, offsets, smiles, counts, masks, ranges, len(names))

    pool_path = locate(root, 'pool_meta.parquet', 'casmi26-v2-pool')
    if hash_file(pool_path) != contract['POOL_SHA256'] or pq.ParquetFile(pool_path).metadata.num_rows != contract['POOL_ROWS']:
        raise ValueError('Expected the verified public training-linked parent pool')
    _, derive = contract['public_source'](locate(root, 'derive.py', 'casmi26-v4b-models'))
    pool = pq.read_table(pool_path, columns=['pid', 'mass', 'smiles'], filters=[('train_sid', '>=', 0)])
    masses, pids = (pool[name].to_numpy() for name in ('mass', 'pid'))
    if (not len(pool) or not np.isfinite(masses).all() or np.any(masses <= 0) or np.any(np.diff(masses) < 0)
            or pids.dtype.kind not in 'iu' or np.any(pids < 0) or np.any(pids > np.iinfo(np.int32).max)
            or len(np.unique(pids)) != len(pids) or pool['smiles'].null_count):
        raise ValueError('Training-linked pool rows must have sorted finite masses and unique nonnegative IDs')
    largest = float(mass[ranges[-1][1] - 1]) if ranges else 0.
    slack = .0002 + float(np.spacing(mass.dtype.type(largest)))
    matches, by_rule = replay_training_parents(targets, extents, masses, pids, pool['smiles'].to_pylist(),
                                                names, derive, contract['DELTA_CORRECTIONS'], slack)

    mapping = {row: pid for row, pid in sorted(matches.items()) if pid >= 0}
    mapped_rows = np.asarray(list(mapping), dtype=np.int64)
    ambiguous_rows = np.asarray(sorted(row for row, pid in matches.items() if pid < 0), dtype=np.int64)
    for panel in windows.values():
        for item in panel:
            first, stop = item['first_row'], item['stop_row']
            matched = int(np.diff(np.searchsorted(mapped_rows, (first, stop)))[0])
            ambiguous = int(np.diff(np.searchsorted(ambiguous_rows, (first, stop)))[0])
            singleton = int(np.count_nonzero(counts[first:stop] == 1))
            item.update(singleton_rows=singleton, multiple_parent_rows=item['rows']-singleton,
                        uniquely_mapped_rows=matched, ambiguous_training_parent_rows=ambiguous,
                        singleton_rows_without_training_match=singleton-matched-ambiguous)
    summary = dict(status='sealed', policy=POLICY, rdkit=rdBase.rdkitVersion, candidate_release=VT,
                   pool_release=ASSETS, vt_mass_sha256=VT_MASS_SHA256, pool_sha256=contract['POOL_SHA256'],
                   transform_order_sha256=TRANSFORM_ORDER_SHA256, transform_source_sha256=contract['SOURCE_HASHES'],
                   public_index_only=True, original_pid_mounted=False, no_labels=True, model_requests=0,
                   competition_submission=False, active_windows=sum(len(panel) for panel in windows.values()),
                   training_pool_rows=len(pool), union_ranges=ranges, union_rows=total, singleton_rows=singletons,
                   multiple_parent_rows=total-singletons, matched_rows=len(mapping),
                   ambiguous_training_parent_rows=len(ambiguous_rows),
                   singleton_rows_without_training_match=singletons-len(matches),
                   reverse_mass_slack_da=slack, by_rule=by_rule, windows=windows)
    return mapping, summary


def blind(root, destination, specs):
    selections = {}
    for panel, spec in specs.items():
        _, _, records, active, _, _, _ = verify_panel(spec)
        if len(active) != EXPECTED_ACTIVE[panel] or active - records.keys():
            raise ValueError(f'The archived active VT roster differs for {panel}')
        selections[panel] = {alias: {key: records[alias][key] for key in ('target', 'n_window')}
                             for alias in sorted(active)}
    mapping, summary = reconstruct(root, selections)
    content = (json.dumps(mapping, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (destination / INDEX).write_bytes(content)
    summary.update(archive_refs={panel: spec['ref'] for panel, spec in specs.items()},
                   stock_csv_byte_parity=True, index_sha256=sha256(content).hexdigest(), index_bytes=len(content))
    (destination / SEAL).write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: summary[key] for key in ('active_windows', 'union_rows', 'matched_rows', 'index_sha256')}),
          flush=True)


def runtime_source():
    """Return the independently reproducible index functions for an offline Kaggle entry point."""
    names = ('ASSETS', 'ROWS', 'VT', 'SEAL', 'INDEX', 'VT_MASS_SHA256', 'TRANSFORM_ORDER_SHA256', 'EXPECTED_ACTIVE', 'POLICY')
    origin = (HERE.parent / 'virtual_np/generate.py').read_text()
    fields = ('file_hash', 'public_source', 'SOURCE_HASHES', 'POOL_SHA256', 'POOL_ROWS', 'DELTA_CORRECTIONS')
    helpers = []
    for node in ast.parse(origin).body:
        if (isinstance(node, ast.FunctionDef) and node.name in fields
                or isinstance(node, ast.Assign) and any(getattr(target, 'id', '') in fields for target in node.targets)):
            helpers.append(ast.get_source_segment(origin, node))
    if len(helpers) != len(fields):
        raise ValueError('The existing public transformation source verifier changed')
    contract = 'def load_public_contract():\n    return {' + ', '.join(f'{key!r}: {key}' for key in fields) + '}'
    imports = ('import json, sys\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
               'from math import isfinite\nfrom pathlib import Path')
    return '\n\n'.join((imports, '\n'.join(f'{name}={globals()[name]!r}' for name in names), *helpers, contract,
                       *map(getsource, (locate, merge_ranges, archived_windows, window_targets,
                                        replay_training_parents, reconstruct))))


def build(out, author=None):
    import v80_vt_score_only_diagnostic as stock_vt
    from pluskal_v80_acquisition_archive import write_package

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    specs = stock_vt.inputs_from_verified_receipts()
    with TemporaryDirectory(prefix='v80-parent-index-stock-') as scratch:
        stock_package = Path(scratch) / 'stock'
        stock_vt.build(stock_package, author or stock_vt.attribution.AUTHOR)
        stock = (stock_package / 'run.py').read_text()
    setup, anchor, _ = stock.partition('\ndef diagnose_panel(')
    if not anchor:
        raise ValueError('The stock VT verification entry point changed')
    runtime = '\n\n'.join((setup, runtime_source(), getsource(blind), f'blind(inputs,out,{specs!r})')) + '\n'
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[spec['ref'] for spec in specs.values()], dataset_sources=[ASSETS, VT, common['WHEEL']+'/1'],
                docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', labels_mounted=False, outputs=[SEAL, INDEX],
                                                          active_windows=EXPECTED_ACTIVE))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--author', type=Path)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
