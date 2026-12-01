"""Measure the exact four-worker parent rebuild at competition-sized VT workload."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
import production_v80_parent_multirebuilt as serial
import production_v80_parent_multirebuilt_parallel as parallel


SLUG = 'enveda-075-v80-parent-budget-probe'
REPORT = 'vt_parent_budget_probe.json'
CC_SMOKE = '075-v80-parent-parallel-cc-smoke-2026-11-30.json'
QING_SMOKE = '075-v80-parent-multirebuilt-smoke-2026-11-30.json'


def workload(masses, counts, original, size):
    import numpy as np

    def span(target):
        return (int(np.searchsorted(masses, target / (1 + 4.6e-6), 'left')),
                int(np.searchsorted(masses, target / (1 - 3.0e-6), 'right')))

    seeds = [float(row['target_mass']) for panel in original['windows'].values() for row in panel]
    windows = [(target, *span(target)) for target in seeds]
    occupancy = [(first, stop) for _, first, stop in windows]
    families = [(mass, stop - first, int(np.count_nonzero(counts[first:stop] > 1)))
                for mass, first, stop in windows]
    for offset in range(1, 1601):
        step = ((offset + 1) // 2) * .025 * (1 if offset % 2 else -1)
        for base_mass, base_width, base_multi in families:
            if len(windows) == size:
                return windows
            if not base_width:
                continue
            mass = base_mass + step
            first, stop = span(mass)
            if not .75 * base_width <= stop - first <= 1.35 * base_width:
                continue
            if any(first < end and start < stop for start, end in occupancy):
                continue
            multi = int(np.count_nonzero(counts[first:stop] > 1))
            if not max(0, .5 * base_multi - 4) <= multi <= 1.7 * base_multi + 4:
                continue
            windows.append((mass, first, stop))
            occupancy.append((first, stop))
    return windows


def baseline_assignment_parity(root, windows_path, windows, cfg, ids, counts, full):
    import numpy as np

    prior = json.loads(checked(windows_path.with_name(cfg['single_index']), windows['index_sha256']))
    release = locate(root, cfg['teacher_seal'], cfg['teacher_ref'].split('/')[1])
    seal = json.loads(checked(release, cfg['teacher_sha256']))
    teacher = json.loads(checked(release.with_name(cfg['teacher_coordinates']), seal['coordinates_sha256']))
    row_counts = {'singleton': 0, 'minimum': 0}
    for first, stop in windows['union_ranges']:
        assigned = ids[first:stop] >= 0
        single = counts[first:stop] == 1
        row_counts['singleton'] += int(np.count_nonzero(assigned & single))
        row_counts['minimum'] += int(np.count_nonzero(assigned & ~single))
    if row_counts['singleton'] != len(prior) or any(ids[int(row)] != pid for row, pid in prior.items()):
        raise ValueError('Scaled rebuild changed the singleton assignments on the independent baseline')
    if full and (row_counts['minimum'] != len(teacher['minimum'])
                 or any(ids[row] != pid for row, pid in teacher['minimum'])):
        raise ValueError('Scaled rebuild changed the minimum-PID assignments on the independent baseline')
    if not full and row_counts['minimum']:
        raise ValueError('A timed-out bulk pass should preserve only the independently rebuilt singletons')
    return row_counts


def run_budget_probe(root, out, cfg):
    from tempfile import TemporaryDirectory
    from time import monotonic
    import numpy as np

    windows_path = locate(root, cfg['windows_file'], cfg['windows_ref'].split('/')[1])
    original = json.loads(checked(windows_path, cfg['windows_sha256']))
    if not original['no_labels'] or original['active_windows'] != 83:
        raise ValueError('Expected 83 archive windows with no labels')
    tier = locate(root, 'vt_mass.npy', VT.split('/')[1]).parent
    masses = np.load(tier / 'vt_mass.npy', mmap_mode='r', allow_pickle=False)
    counts = np.load(tier / 'vt_npar.npy', mmap_mode='r', allow_pickle=False)
    output = out / REPORT
    result = dict(status='running', parent_bridge_sha256=cfg['production_bridge_sha256'],
                  original_windows=83, per_pass_cap_seconds=900, no_labels=True,
                  competition_submission=False, cases=[])
    windows = workload(masses, counts, original, size=400)
    result['available_windows'] = len(windows)
    result['max_mass_displacement_da'] = 20.
    for size in sorted({min(240, len(windows)), len(windows)}):
        selected = windows[:size]
        ranges = merge_ranges((first, stop) for _, first, stop in selected)
        tasks = [(str(i), target, None, None, None, True) for i, (target, _, _) in enumerate(selected)]
        item = dict(windows=size, unique_pool_rows=sum(stop - first for first, stop in ranges),
                    multi_rows=sum(int(np.count_nonzero(counts[first:stop] > 1)) for first, stop in ranges))
        print(json.dumps(item), flush=True)
        with TemporaryDirectory(prefix='vt-parent-budget-') as temporary:
            here = Path(temporary)
            start = monotonic()
            try:
                index = rebuild_parent_ids(tasks, tier, here / 'vt_lists.json', {}, 900.)
            except subprocess.TimeoutExpired:
                item['status'] = 'outer_budget_exhausted'
            else:
                detail = json.loads((here / MULTI_OUTPUT).read_bytes())
                if (detail['active_windows'], detail['union_rows'], detail['multiple_parent_rows'],
                        detail['published_parent_index_used']) != (size, item['unique_pool_rows'], item['multi_rows'], False):
                    raise ValueError('The probe no longer exercises the stated workload')
                full = detail['multiple_status'] == 'reconstructed'
                ids = np.load(index, mmap_mode='r', allow_pickle=False)
                item.update(status=detail['multiple_status'], exact_archive_assignments=baseline_assignment_parity(
                    root, windows_path, original, cfg, ids, counts, full), parent_report=detail)
            item['total_seconds'] = round(monotonic() - start, 3)
        result['cases'].append(item)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps(item), flush=True)
        if item['status'] != 'reconstructed':
            break
    result['status'] = 'measured'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def build(base, out, owner):
    qing, cc = (json.loads((serial.singleton.REFS / name).read_bytes()) for name in (QING_SMOKE, CC_SMOKE))
    if any(item['status'] != 'VERIFIED_SMOKE' or item['kaggle_status'] != 'COMPLETE' for item in (qing, cc)):
        raise ValueError('Both production notebooks must be verified on the visible cohort')
    with TemporaryDirectory(prefix='vt-budget-package-') as temporary:
        path = Path(temporary)
        sequential = serial.build(base, 'qingyu1232', path / 'serial')
        concurrent = parallel.package(path / 'serial', path / 'parallel', 'smoke', 'ccjjllt')
        for spec, original in ((sequential, qing), (concurrent, cc)):
            if spec['runtime_sha256'] != original['runtime_sha256']:
                raise ValueError('The local package does not reproduce the verified exact Kaggle notebook')
        verified = serial.build_benchmark(path / 'parallel', path / 'remote')
        source = (path / 'remote/run.py').read_text()
        meta = json.loads((path / 'remote/kernel-metadata.json').read_bytes())
    if verified['production_bridge_sha256'] != cc['production_bridge_sha256']:
        raise ValueError('Wrong production rebuild in the benchmark')
    marker = "\nif __name__ == '__main__':\n"
    source = replace_once(source, marker, '\n\n' + '\n\n'.join((f'REPORT={REPORT!r}', getsource(workload),
                          getsource(baseline_assignment_parity), getsource(run_budget_probe))) + '\n' + marker)
    source = replace_once(source, "        benchmark(Path('/kaggle/input'),", "        run_budget_probe(Path('/kaggle/input'),")
    compile(source, SLUG, 'exec')
    meta.update(id=f'{owner}/{SLUG}', title=SLUG)
    return write_package(out, meta, source.encode(), dict(
        production_bridge_sha256=verified['production_bridge_sha256'], exact_production_ref=cc['ref'],
        source_windows=83, max_windows=400, budget_seconds=900, labels_mounted=False, outputs=[REPORT]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--owner', default='ccjjllt')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
