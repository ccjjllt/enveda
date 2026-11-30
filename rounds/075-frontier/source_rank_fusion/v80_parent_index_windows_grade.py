"""Compare a sealed independently rebuilt VT index against the author's released IDs."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from pluskal_v80_acquisition_archive import write_package
from v80_parent_index_audit import ASSETS, PID, ROWS, VT, locate
from v80_parent_index_windows import (
    EXPECTED_ACTIVE, INDEX, OWNER, SEAL, SLUG, TRANSFORM_ORDER_SHA256, merge_ranges,
)


HERE = Path(__file__).resolve().parent
BLIND = f'{OWNER}/{SLUG}/1'
GRADE_SLUG = f'{SLUG}-grade'
RESULT = 'v80_parent_index_windows_grade.json'
PUBLISHED_PID_SHA256 = 'a97aacf97afb7abbc170459d1f754a889da806ea253376d769951e027bb20c78'
POOL_SHA256 = '82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'Sealed file changed: {path.name}')
    return raw


def compare(ranges, row_counts, public_ids, retained_rows, retained_ids, training_ids):
    import numpy as np

    counters = dict(rows=0, singleton_rows=0, published_training_singletons=0,
                    published_training_multiple=0, mapped_rows=0, same_training_pid=0,
                    different_training_pid=0, independent_only=0, published_only=0)
    for first, stop in ranges:
        lo, hi = np.searchsorted(retained_rows, (first, stop), side='left')
        singleton = row_counts[first:stop] == 1
        public = public_ids[first:stop]
        has_training = np.isin(public, training_ids)
        mapped = retained_rows[lo:hi] - first
        proposed = retained_ids[lo:hi]
        if not singleton[mapped].all() or not np.isin(proposed, training_ids).all():
            raise ValueError('A rebuilt row violates the training-linked singleton policy')
        same = public[mapped] == proposed
        expected_mapped = has_training[mapped]
        counters['rows'] += stop - first
        counters['singleton_rows'] += int(np.count_nonzero(singleton))
        counters['published_training_singletons'] += int(np.count_nonzero(singleton & has_training))
        counters['published_training_multiple'] += int(np.count_nonzero(~singleton & has_training))
        counters['mapped_rows'] += len(mapped)
        counters['same_training_pid'] += int(np.count_nonzero(same))
        counters['different_training_pid'] += int(np.count_nonzero(expected_mapped & ~same))
        counters['independent_only'] += int(np.count_nonzero(~expected_mapped))
    counters['published_only'] = (counters['published_training_singletons'] - counters['same_training_pid']
                                  - counters['different_training_pid'])
    return counters


def grade(inputs, destination, pin):
    import numpy as np
    import pyarrow.parquet as pq

    seal_path = locate(inputs, SEAL, BLIND.split('/')[1])
    seal = json.loads(checked(seal_path, pin))
    if (seal['status'] != 'sealed' or seal['candidate_release'] != VT or seal['pool_release'] != ASSETS
            or seal['pool_sha256'] != POOL_SHA256 or seal['transform_order_sha256'] != TRANSFORM_ORDER_SHA256
            or seal['stock_csv_byte_parity'] is not True or seal['original_pid_mounted'] is not False
            or seal['no_labels'] is not True or seal['competition_submission'] or seal['model_requests']
            or {panel: len(windows) for panel, windows in seal['windows'].items()} != EXPECTED_ACTIVE):
        raise ValueError('Expected the independent blind index from both exact archived panels')
    rows = json.loads(checked(seal_path.with_name(INDEX), seal['index_sha256']))
    ordered = sorted((int(row), pid) for row, pid in rows.items())
    if (len(rows) != seal['matched_rows'] or len({key for key, _ in ordered}) != len(rows)
            or any(not 0 <= row < ROWS or type(pid) is not int or not 0 <= pid <= np.iinfo(np.int32).max
                   for row, pid in ordered)):
        raise ValueError('Rebuilt index contains invalid or duplicate coordinates')
    row_array = np.asarray([row for row, _ in ordered], dtype=np.int64)
    pid_array = np.asarray([pid for _, pid in ordered], dtype=np.int32)

    counts = np.load(locate(inputs, 'vt_npar.npy', VT.split('/')[1]), mmap_mode='r', allow_pickle=False)
    original = locate(inputs, 'vt_pid.npy', PID.split('/')[1])
    if counts.shape != (ROWS,) or file_hash(original) != PUBLISHED_PID_SHA256:
        raise ValueError('Published comparison assets changed')
    public = np.load(original, mmap_mode='r', allow_pickle=False)
    if public.shape != counts.shape or public.dtype != np.dtype('<i4'):
        raise ValueError('Published parent IDs do not align to the released VT table')
    pool = locate(inputs, 'pool_meta.parquet', 'casmi26-v2-pool')
    if file_hash(pool) != POOL_SHA256:
        raise ValueError('Published pool changed')
    training = pq.read_table(pool, columns=['pid'], filters=[('train_sid', '>=', 0)])['pid'].to_numpy()
    groups = {}
    for name, windows in seal['windows'].items():
        ranges = [(window['first_row'], window['stop_row']) for window in windows]
        if any(not 0 <= first <= stop <= ROWS for first, stop in ranges):
            raise ValueError('Sealed mass window is outside the released table')
        groups[name] = ranges
    union = merge_ranges(span for ranges in groups.values() for span in ranges)
    if [list(span) for span in union] != seal['union_ranges']:
        raise ValueError('Sealed window union changed')
    groups['all'] = union
    sections = {name: compare(merge_ranges(ranges), counts, public, row_array, pid_array, training)
                for name, ranges in groups.items()}
    combined = sections['all']
    if (combined['rows'], combined['singleton_rows'], combined['mapped_rows']) != (
            seal['union_rows'], seal['singleton_rows'], seal['matched_rows']):
        raise ValueError('The comparison did not cover the full sealed union')
    result = dict(status='audited', blind_ref=BLIND, blind_seal_sha256=pin,
                  published_index_sha256=PUBLISHED_PID_SHA256, active_windows=seal['active_windows'],
                  independent_index_sha256=seal['index_sha256'], individual_rows_exported=False,
                  competition_submission=False, sections=sections)
    (destination / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def build(out, blind_pin):
    if re.fullmatch('[0-9a-f]{64}', blind_pin) is None:
        raise ValueError('Expected the independent blind seal SHA-256')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = ('ASSETS', 'PID', 'ROWS', 'VT', 'EXPECTED_ACTIVE', 'INDEX', 'SEAL',
                 'TRANSFORM_ORDER_SHA256', 'BLIND', 'RESULT', 'PUBLISHED_PID_SHA256', 'POOL_SHA256')
    origin = (HERE.parent / 'virtual_np/generate.py').read_text()
    import ast

    file_hash, = (ast.get_source_segment(origin, node) for node in ast.parse(origin).body
                  if isinstance(node, ast.FunctionDef) and node.name == 'file_hash')
    runtime = '\n\n'.join((
        'import json\nfrom hashlib import sha256\nfrom pathlib import Path',
        '\n'.join(f'{name}={globals()[name]!r}' for name in constants),
        file_hash, *map(getsource, (locate, merge_ranges, checked, compare, grade)),
        f'grade(Path("/kaggle/input"), Path("/kaggle/working"), {blind_pin!r})',
    )) + '\n'
    compile(runtime, GRADE_SLUG, 'exec')
    metadata = dict(id=f'{OWNER}/{GRADE_SLUG}', title=GRADE_SLUG, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                    competition_sources=[], dataset_sources=[ASSETS, VT, PID], kernel_sources=[BLIND],
                    docker_image=common['IMAGE'])
    return write_package(out, metadata, runtime.encode(), dict(output=RESULT, individual_rows_exported=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('grade',))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin', required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.blind_pin), allow_nan=False))
