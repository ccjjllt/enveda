"""Count which source-held acquisitions can support the sealed eV agreement rule."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from pluskal_v80_acquisition_archive import write_package
from sim_pair_real_blind import checked, file_for


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-exclusive-agreement-external-scope'
RESULT = 'exclusive_agreement_external_scope.json'


def frozen():
    names = {
        'riken64': '075-msg-prospective-riken-blind-2026-11-30.json',
        'mb110': '075-mb110-native-ce-query-transport-retry-2026-11-30.json',
    }
    panels = {}
    for panel, name in names.items():
        receipt = json.loads((REFS / name).read_bytes())
        result = receipt['result']
        if (receipt['status'], receipt['kaggle_status'], result['labels_exported']) != (
                'VERIFIED_BRIDGE', 'COMPLETE', False):
            raise ValueError(f'Unverified measured bridge for {panel}')
        panels[panel] = dict(ref=receipt['ref'], seal=receipt['observer_output'],
                             seal_sha256=receipt['aggregate_sha256'], cases=result['cases'], scans=result['scans'],
                             query=result.get('output', {}).get('sha256') or result['output_sha256']['test.parquet'])
    return panels


def exact_ev(row):
    units = str(row['collision_energy_orig_units'] or '').casefold().strip()
    if units != 'ev':
        return None
    original = str(row['collision_energy_orig'] or '').strip().lower().removesuffix('ev').strip()
    if not re.fullmatch(r'\d+(?:\.\d+)?', original):
        return None
    value, reported = float(original), row['collision_energy_ev']
    if (not isfinite(value) or value <= 0 or not reported or len(reported) != 1 or reported[0] is None
            or not isclose(value, reported[0], abs_tol=1e-5, rel_tol=1e-6)):
        return None
    return value


def census():
    import pyarrow.parquet as pq

    report = {}
    columns = ['molecule_id', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz',
               'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units']
    for panel, spec in PANELS.items():
        path = file_for(inputs, spec['ref'], spec['seal'])
        seal = json.loads(checked(path, spec['seal_sha256']))
        if (seal['cases'], seal['scans'], seal['labels_exported'], seal['competition_submission']) != (
                spec['cases'], spec['scans'], False, False):
            raise ValueError('Bridge scope changed')
        table = pq.read_table(BytesIO(checked(path.with_name('test.parquet'), spec['query'])), columns=columns)
        scans = table.to_pylist()
        if (len({row['molecule_id'] for row in scans}), len(scans)) != (spec['cases'], spec['scans']):
            raise ValueError('Acquisition roster changed')
        groups, energies, units, devices = defaultdict(list), Counter(), Counter(), Counter()
        for row in scans:
            units[str(row['collision_energy_orig_units'] or '').casefold().strip() or 'unknown'] += 1
            device = str(row['instrument_type'] or '').casefold().strip()
            mass = row['precursor_mz']
            if (row['adduct'] != '[M+H]+' or str(row['ionization_mode'] or '').casefold().strip() != 'positive'
                    or not device or mass is None or not isfinite(mass) or mass <= 0):
                continue
            energy = exact_ev(row)
            if energy is not None:
                groups[row['molecule_id'], device].append((energy, mass))
                energies[str(energy)] += 1
                devices[device] += 1
        bank = defaultdict(list)
        for (mid, device), scans in groups.items():
            for energy, mass in scans:
                bank[device, energy].append((mid, mass))
        multi, paired, compatible = set(), set(), set()
        for (mid, device), scans in groups.items():
            for _, ref_mass in scans:
                group = [(ce, mass) for ce, mass in scans if abs(mass-ref_mass) <= ref_mass * 1e-5]
                if len({ce for ce, _ in group}) < 2:
                    continue
                multi.add(mid)
                if device in ('qtof', 'orbitrap', 'timstof'):
                    compatible.add(mid)
                supported = {ce for ce, mass in group if any(other != mid and abs(mass-donor_mass) <= 10
                             for other, donor_mass in bank[device, ce])}
                if len(supported) >= 2:
                    paired.add(mid)
        report[panel] = dict(**spec, raw_energy_units=dict(units), exact_protonated_ev_scans=sum(energies.values()),
                             exact_protonated_ev_cases=len({mid for mid, _ in groups}), exact_ev_values=dict(energies),
                             exact_ev_instruments=dict(devices), two_distinct_same_device_ev=len(multi),
                             two_ev_exact_supported_device_labels=len(compatible), two_ev_with_donor_metadata=len(paired))
    result = dict(status='censused', panels=report, labels_mounted=False, individual_rows_exported=False,
                  competition_submission=False, scope='Metadata upper bounds before stock guard and same-formula enumeration')
    data = (json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + '\n').encode()
    (out / RESULT).write_bytes(data)
    print(data.decode(), flush=True)


def build(out):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    panels = frozen()
    declarations = dict(PANELS=panels, RESULT=RESULT)
    runtime = '\n\n'.join((
        'import json,re\nfrom collections import Counter,defaultdict\nfrom hashlib import sha256\n'
        'from io import BytesIO\nfrom math import isclose,isfinite\nfrom pathlib import Path\n'
        'inputs=Path("/kaggle/input");out=Path("/kaggle/working")',
        '\n'.join(f'{name}={value!r}' for name, value in declarations.items()),
        *map(getsource, (checked, file_for, exact_ev, census)), 'census()', '',
    ))
    compile(runtime, SLUG, 'exec')
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=[spec['ref'] for spec in panels.values()], dataset_sources=[], docker_image=common['IMAGE'])
    return write_package(out, metadata, runtime.encode(), dict(outputs=[RESULT], labels_mounted=False, device='CPU'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
