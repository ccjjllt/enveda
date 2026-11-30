"""Bound native FRIGID equal-budget availability using the sealed declared ions."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import frigid_synthetic_inventory as inventory
import sim_real_equal_match as match


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-frigid-native-ion-capacity'
VERSION = 2
RESULT = 'frigid_native_ion_capacity.json'


def upper(synthetic, real):
    """Largest count with the same heavy-atom bin and at least the real scan count."""
    total = 0
    for heavy in synthetic.keys() & real.keys():
        supply = synthetic[heavy].copy()
        for need in range(MAX_ACQUISITIONS, 0, -1):
            remaining = real[heavy][need]
            for offered in range(need, MAX_ACQUISITIONS + 1):
                used = min(remaining, supply[offered])
                remaining -= used
                supply[offered] -= used
                total += used
    return total


def audit(inputs, out, pins):
    import pyarrow.parquet as pq

    measured_seal = checked(mounted(inputs, MEASURED_REF, MEASURED_SEAL), pins['measured']).read_bytes()
    catalog_seal = checked(mounted(inputs, INVENTORY_REF, INVENTORY_SEAL), pins['inventory']).read_bytes()
    measured, inventory = map(json.loads, (measured_seal, catalog_seal))
    if (measured['status'] != 'sealed' or measured['adduct'] != ADDUCT or measured['held_truth_exported']
            or inventory['status'] != 'inventoried' or inventory['first_training_prefix'] != TARGET
            or inventory['selected_structures'] != pins['size'] or inventory['sample_sha256'] != pins['catalog']
            or not inventory['no_gold_export']):
        raise ValueError('The paired warmup and native source no longer share the sealed setup')
    warmup = measured['outputs'][WARMUP]
    source = checked(mounted(inputs, MEASURED_REF, WARMUP), warmup['sha256'])
    group_meta, group_counts = {}, Counter()
    columns = ['identity', 'heavy_atoms', 'acquisition_count']
    for row in pq.read_table(source, columns=columns).to_pylist():
        identity, heavy, scans = (row[name] for name in columns)
        if (not identity or type(heavy) is not int or heavy < 1 or type(scans) is not int
                or not 1 <= scans <= MAX_ACQUISITIONS
                or group_meta.setdefault(identity, (heavy, scans)) != (heavy, scans)):
            raise ValueError('Measured heavy atoms or acquisition counts changed within an identity')
        group_counts[identity] += 1
    if (len(group_meta) != warmup['identities'] or sum(group_counts.values()) != warmup['spectra']
            or any(group_counts[identity] != scans for identity, (_, scans) in group_meta.items())):
        raise ValueError('Measured warmup did not reproduce the sealed row/identity multiplicities')
    real = defaultdict(Counter)
    for heavy, scans in group_meta.values():
        real[(heavy - 1) // HEAVY_WIDTH][scans] += 1
    totals = Counter()
    for counts in real.values():
        totals.update(counts)
    if {str(n): count for n, count in totals.items()} != measured['roles']['warmup_real']['acquisition_histogram']:
        raise ValueError('Measured heavy-atom marginals do not reproduce the acquisition counts')
    catalog = checked(mounted(inputs, INVENTORY_REF, CATALOG), pins['catalog'])
    columns = ['selection_index', 'spectrum_id', 'heavy_atoms', 'published_ion']
    rows = pq.read_table(catalog, columns=columns).to_pylist()
    groups, ids = {}, set()
    for row in rows:
        index, spectrum_id, heavy, ion = (row[column] for column in columns)
        if type(heavy) is not int or heavy < 1 or not spectrum_id or spectrum_id in ids:
            raise ValueError('Invalid declared FRIGID structure or duplicate spectrum identifier')
        ids.add(spectrum_id)
        bound_heavy, count = groups.setdefault(index, (heavy, Counter()))
        if heavy != bound_heavy:
            raise ValueError('One catalog structure binds distinct heavy-atom counts')
        count[ion or '<unspecified>'] += 1
    if set(groups) != set(range(pins['size'])) or any(sum(count.values()) > MAX_ACQUISITIONS for _, count in groups.values()):
        raise ValueError('The structure prefixes or the acquisition cap changed')
    reports = {}
    for size in (TARGET, pins['size']):
        ions, proton_counts, possible_counts = Counter(), defaultdict(Counter), defaultdict(Counter)
        for index in range(size):
            heavy, count = groups[index]
            bucket = (heavy - 1) // HEAVY_WIDTH
            ions.update(count)
            proton_counts[bucket][count[ADDUCT]] += 1
            possible_counts[bucket][count[ADDUCT] + count['<unspecified>']] += 1
        declared = {str(n): sum(count[n] for count in proton_counts.values()) for n in range(MAX_ACQUISITIONS + 1)}
        reports[str(size)] = dict(declared_ions=dict(ions), declared_proton_acquisitions=declared,
                                  declared_proton_heavy_bin_upper=upper(proton_counts, real),
                                  declared_or_unspecified_heavy_bin_upper=upper(possible_counts, real))
    outcome = dict(status='audited', competition_submission=False, pins=pins, prefix_capacity=reports,
                   minimum_pairs=MINIMUM_WARMUP, heavy_bin_width=HEAVY_WIDTH,
                   heavy_axis='(heavy_atoms - 1) // 4 recomputed from raw integer counts on both sides',
                   measured_warmup_sha256=warmup['sha256'],
                   scope='Upper bound ignores neutral mass, adaptation exclusion and invalid peak losses. '
                         'Counts unspecified ions only in the conservative possible upper bound.')
    (out / RESULT).write_text(json.dumps(outcome, indent=2, allow_nan=False) + '\n')
    print(json.dumps(reports), flush=True)


def build(out):
    measured = json.loads((REFS / '075-sim-real-measured-roles-2026-11-30.json').read_bytes())
    source = json.loads((REFS / '075-frigid-synthetic-inventory-2026-11-30.json').read_bytes())
    if (measured['status'], source['status'], measured['ref'], source['ref']) != (
            'VERIFIED', 'VERIFIED', match.MEASURED_REF, match.INVENTORY_REF):
        raise ValueError('The source seals must both be independently verified')
    pins = dict(measured=measured['result_sha256'], inventory=source['result_sha256'],
                catalog=source['result']['sample_sha256'], size=source['result']['selected_structures'])
    constants = {name: getattr(match, name) for name in ('MEASURED_REF', 'MEASURED_SEAL', 'INVENTORY_REF',
                                                         'INVENTORY_SEAL', 'MAX_ACQUISITIONS', 'TARGET',
                                                         'ADDUCT', 'HEAVY_WIDTH', 'MINIMUM_WARMUP')}
    constants.update(CATALOG=inventory.SAMPLE, RESULT=RESULT, WARMUP=match.FILES['warmup_real'])
    script = '\n\n'.join((
        'from collections import Counter,defaultdict\nfrom hashlib import file_digest\nimport json\nfrom pathlib import Path',
        '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
        *(getsource(fn) for fn in (match.checked, match.digest, match.mounted, upper, audit)),
        f'audit(Path("/kaggle/input"),Path("/kaggle/working"),{pins!r})',
    )) + '\n'
    compile(script, SLUG, 'exec')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    owner = inventory.OWNER
    mounts = [match.MEASURED_REF, match.INVENTORY_REF]
    meta = dict(id=f'{owner}/{SLUG}', title=SLUG, language='python', kernel_type='script', code_file='run.py',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                competition_sources=[], dataset_sources=[], docker_image=common['IMAGE'])
    raw = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(script)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{owner}/{SLUG}/{VERSION}', output=RESULT, pins=pins, mounts=mounts,
                runtime_sha256=sha256(script.encode()).hexdigest(), metadata_sha256=sha256(raw.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(cli.parse_args().out)))
