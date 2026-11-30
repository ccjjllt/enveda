"""Select isolated public FRIGID [M+H]+ acquisitions against sealed warmup bins."""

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
SLUG = 'enveda-075-frigid-matched-catalog'
RESULT = 'frigid_matched_catalog_seal.json'
SELECTION = 'frigid_matched_catalog.parquet'
SEED = 'enveda-075-frigid-matched-catalog-2026-11-30/v1'


def measured_bins(inputs, seal, Chem):
    import pyarrow.parquet as pq

    groups = {}
    columns = ['identity', 'raw_identity', 'smiles', 'scaffold_keys', 'heavy_atoms', 'neutral_exact_mass',
               'acquisition_count']
    for role in ('warmup_real', 'adapt_real'):
        name = FILES[role]
        entry = seal['outputs'][name]
        table = pq.read_table(checked(mounted(inputs, MEASURED_REF, name), entry['sha256']), columns=columns)
        by_id, counts = {}, Counter()
        for row in table.to_pylist():
            identity = row['identity']
            counts[identity] += 1
            if row != by_id.setdefault(identity, row):
                raise ValueError('Measured acquisition rows disagree on structure metadata')
        if (len(counts) != entry['identities'] or table.num_rows != entry['spectra']
                or any(count != by_id[key]['acquisition_count'] or not 1 <= count <= MAX_ACQUISITIONS
                       for key, count in counts.items())):
            raise ValueError('Measured acquisition counts differ from the sealed role')
        groups[role] = by_id
    adapt = groups['adapt_real']
    adapt_keys = set(adapt) | {row['raw_identity'] for row in adapt.values()}
    adapt_cores = {core for row in adapt.values() for core in row['scaffold_keys']}
    demand = Counter()
    warmup_rejects = Counter()
    for row in groups['warmup_real'].values():
        if {row['identity'], row['raw_identity']} & adapt_keys or set(row['scaffold_keys']) & adapt_cores:
            raise ValueError('Sealed measured roles overlap by identity or generic scaffold')
        molecule = Chem.MolFromSmiles(row['smiles'])
        if molecule is None or Chem.GetFormalCharge(molecule) or len(Chem.GetMolFrags(molecule)) != 1:
            raise ValueError('The sealed measured role does not contain neutral single structures')
        if molecule.GetNumAtoms() > ATOM_LIMIT:
            warmup_rejects['above_atom_limit'] += 1
            continue
        heavy, mass = row['heavy_atoms'], row['neutral_exact_mass']
        if heavy != molecule.GetNumHeavyAtoms() or not (mass > 0 and isfinite(mass)):
            raise ValueError('Measured chemical metadata is invalid')
        demand[int(mass // MASS_WIDTH), (heavy - 1) // HEAVY_WIDTH, row['acquisition_count']] += 1
    return demand, adapt_keys, adapt_cores, dict(warmup_rejects)


def candidates(catalog, count, demand, adapt_keys, adapt_cores):
    scans, aliases = defaultdict(list), set()
    identities = set()
    for row in catalog.to_pylist():
        alias, index = row['spectrum_id'], row['selection_index']
        if not alias or alias in aliases:
            raise ValueError('Missing or duplicate published native spectrum IDs')
        aliases.add(alias)
        scans[index].append(row)
    if set(scans) != set(range(count)):
        raise ValueError('Full source catalog does not have the expected fixed indices')

    supported_sizes = {size for _, size, _ in demand}
    supply = defaultdict(list)
    rejects, ions = Counter(), Counter()
    chemistry = ('smiles', 'raw_key', 'official_key', 'heavy_atoms')
    for index, rows in sorted(scans.items()):
        if index and index % 4096 == 0:
            print(json.dumps(dict(stage='catalog_screen', checked_parents=index)), flush=True)
        meta = tuple(rows[0][k] for k in chemistry)
        if (not 1 <= len(rows) <= MAX_ACQUISITIONS or meta[2] in identities
                or any(tuple(row[k] for k in chemistry) != meta for row in rows)):
            raise ValueError('Inconsistent or repeated structure in the sealed source catalog')
        identities.add(meta[2])
        protonated = [row for row in rows if row['published_ion'] == ADDUCT]
        ions[len(protonated)] += 1
        size = (meta[3] - 1) // HEAVY_WIDTH
        if not protonated or size not in supported_sizes or meta[3] > ATOM_LIMIT:
            rejects['no_native_proton_scan_or_compatible_size'] += 1
            continue
        if {meta[1], meta[2]} & adapt_keys:
            rejects['measured_adaptation_identity'] += 1
            continue
        record = chemical_record(meta[0])
        if record is None or record[-1] > ATOM_LIMIT:
            rejects['not_neutral_single_supported_structure'] += 1
            continue
        raw, key, cores, heavy, mass, _ = record
        if (raw, key, heavy) != meta[1:]:
            raise ValueError('A source identity does not reproduce under official chemistry')
        if set(cores) & adapt_cores:
            rejects['measured_adaptation_generic_scaffold'] += 1
            continue
        bin_id = int(mass // MASS_WIDTH), size, len(protonated)
        if not any(demand.get((*bin_id[:2], n)) for n in range(1, len(protonated) + 1)):
            rejects['no_measured_mass_size_acquisition_bin'] += 1
            continue
        protonated.sort(key=lambda row: ranked_hash(f'{index}/{row["spectrum_id"]}'))
        supply[bin_id].append((key, cores[0], protonated))
    return supply, dict(rejects), dict(ions)


def diverse(records):
    groups = defaultdict(list)
    for record in records:
        groups[record[1]].append(record)
    queues = deque(deque(sorted(group, key=lambda row: ranked_hash(row[0]))) for _, group in
                   sorted(groups.items(), key=lambda item: ranked_hash(item[0])))
    while queues:
        queue = queues.popleft()
        yield queue.popleft()
        if queue:
            queues.append(queue)


def select(supply, demand, target):
    waiting = {key: deque(diverse(records)) for key, records in supply.items()}
    support = sum(min(len(supply.get(key, ())), count) for key, count in demand.items())
    matched, reserve = [], []
    for mass, size, need in sorted(demand, key=lambda key: (key[0], key[1], -key[2])):
        remaining = demand[mass, size, need]
        for offered in range(need, MAX_ACQUISITIONS + 1):
            queue = waiting.get((mass, size, offered), ())
            take = min(remaining, len(queue))
            for _ in range(take):
                matched.append((need, queue.popleft()))
            remaining -= take

    for (mass, size, offered), queue in sorted(waiting.items()):
        if queue:
            count = max(n for n in range(1, offered + 1) if demand.get((mass, size, n)))
            reserve.extend((count, item) for item in queue)

    def round_robin(pairs):
        assignments = {row[0]: (count, row[2]) for count, row in pairs}
        for key, _, _ in diverse(row for _, row in pairs):
            yield assignments[key]

    planned = [*round_robin(matched), *round_robin(reserve)][:target]
    return planned, len(matched), support


def audit(inputs, out, pins):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The competition RDKit version is required to reproduce isolation and mass bins')
    RDLogger.DisableLog('rdApp.*')
    global tautomer
    tautomer = rdMolStandardize.TautomerEnumerator()
    start = monotonic()
    source = json.loads(checked(mounted(inputs, INVENTORY_REF, INVENTORY_SEAL), pins['inventory']).read_bytes())
    measured = json.loads(checked(mounted(inputs, MEASURED_REF, MEASURED_SEAL), pins['measured']).read_bytes())
    if (source['status'] != 'inventoried' or source['no_gold_export'] is not True
            or source['source_sha256'] != LABELS_SHA or source['sample_sha256'] != pins['catalog']
            or source['selected_structures'] != pins['size'] or measured['status'] != 'sealed'
            or measured['train_sha256'] != TRAIN_SHA or measured['instrument'] != 'timsTOF'
            or measured['adduct'] != ADDUCT or measured['held_truth_exported'] is not False
            or measured['competition_submission'] is not False):
        raise ValueError('Expected the original isolated synthetic catalog and measured training roles')
    check_holdouts(source)
    check_holdouts(measured)
    demand, adapt_keys, adapt_cores, rejected = measured_bins(inputs, measured, Chem)
    print(json.dumps(dict(stage='measured_bins', structures=sum(demand.values()), occupied_bins=len(demand))), flush=True)
    path = checked(mounted(inputs, INVENTORY_REF, CATALOG), pins['catalog'])
    catalog = pq.read_table(path)
    if catalog.num_rows != source['selected_rows']:
        raise ValueError('Original catalog acquisition count differs from the sealed input')
    supply, source_rejected, ions = candidates(catalog, pins['size'], demand, adapt_keys, adapt_cores)
    plan, flexible, untrimmed = select(supply, demand, pins['target'])
    if not 0 <= untrimmed <= flexible <= pins['all_ion_upper']:
        raise ValueError('The native ion capacity exceeds the verified all-ion capacity')
    matched = min(flexible, len(plan))
    rows = []
    if matched >= MINIMUM_WARMUP:
        for index, (needed, candidates_for_parent) in enumerate(plan):
            rows.extend(dict(row, selection_index=index) for row in candidates_for_parent[:needed])
        dest = out / SELECTION
        pq.write_table(pa.Table.from_pylist(rows, schema=catalog.schema), dest, compression='zstd')
    result = dict(status='sealed' if rows else 'corpus_limited', competition_submission=False, no_gold_export=True,
                  inventory_ref=INVENTORY_REF, inventory_report_sha256=pins['inventory'],
                  inventory_catalog_sha256=pins['catalog'], measured_ref=MEASURED_REF,
                  measured_seal_sha256=pins['measured'], holdouts=source['holdouts'],
                  all_ion_capacity_sha256=pins['all_ion_capacity'], all_ion_upper=pins['all_ion_upper'],
                  adduct=ADDUCT, target=pins['target'], selected_structures=len(plan) if rows else 0,
                  selected_rows=len(rows), selection_sha256=digest(dest) if rows else None,
                  matched_support=matched, exact_flexible_upper=flexible,
                  exact_same_counts_before_trimming=untrimmed, minimum_pairs=MINIMUM_WARMUP,
                  compatible_parents=sum(map(len, supply.values())), measured_compatible_identities=sum(demand.values()),
                  mass_bin_width=MASS_WIDTH, heavy_bin_width=HEAVY_WIDTH,
                  measured_atom_exclusions=rejected, synthetic_exclusions=source_rejected,
                  declared_proton_count_by_structure=ions, seconds=monotonic()-start)
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result), flush=True)


def build(out, target=8192):
    if not 8192 <= target <= 16384:
        raise ValueError('Select an extraction budget between 8,192 and 16,384 structures')
    measured = json.loads((REFS / '075-sim-real-measured-roles-2026-11-30.json').read_bytes())
    source = json.loads((REFS / '075-frigid-synthetic-inventory-2026-11-30.json').read_bytes())
    capacity = json.loads((REFS / '075-sim-real-match-capacity-2026-11-30.json').read_bytes())
    if (measured['status'], source['status'], measured['ref'], source['ref']) != (
            'VERIFIED', 'VERIFIED', match.MEASURED_REF, match.INVENTORY_REF):
        raise ValueError('The source catalog and measured role seals must both be independently verified')
    pins = dict(measured=measured['result_sha256'], inventory=source['result_sha256'], target=target,
                catalog=source['result']['sample_sha256'], size=source['result']['selected_structures'])
    cap = capacity['stages']['capacity']
    cap_pins = cap['result']['pins']
    if capacity['status'] != 'VERIFIED' or cap['status'] != 'VERIFIED' or (
            cap_pins['measured_sha256'], cap_pins['inventory_sha256'], cap_pins['catalog_sha256'], cap_pins['catalog_size']
    ) != (pins['measured'], pins['inventory'], pins['catalog'], pins['size']):
        raise ValueError('The full all-ion audit must use the same verified inputs')
    pins['all_ion_capacity'] = cap['result_sha256']
    pins['all_ion_upper'] = cap['result']['prefix_capacity'][str(pins['size'])]['declared_acquisition_drop_allowed_upper']
    values = ('MEASURED_REF', 'MEASURED_SEAL', 'INVENTORY_REF', 'INVENTORY_SEAL', 'TRAIN_SHA', 'LABELS_SHA', 'HOLDOUTS',
              'FILES', 'MAX_ACQUISITIONS', 'MINIMUM_WARMUP', 'MASS_WIDTH', 'HEAVY_WIDTH', 'ATOM_LIMIT', 'ADDUCT')
    constants = {name: getattr(match, name) for name in values}
    constants.update(CATALOG=inventory.SAMPLE, RESULT=RESULT, SELECTION=SELECTION, SEED=SEED)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    script = '\n\n'.join((
        'from collections import Counter,defaultdict,deque\nfrom functools import lru_cache\n'
        'from hashlib import file_digest,sha256\nfrom math import isfinite\nimport json,subprocess,sys\n'
        'from pathlib import Path\nfrom time import monotonic\ninputs=Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{name} = {value!r}' for name, value in constants.items()),
        *(getsource(fn) for fn in (match.checked, match.digest, match.mounted, match.check_holdouts, match.generic_cores,
                                   match.chemical_record, match.ranked_hash, measured_bins, candidates, diverse, select, audit)),
        f'audit(inputs,Path("/kaggle/working"),{pins!r})',
    )) + '\n'
    compile(script, SLUG, 'exec')
    mounts = [match.MEASURED_REF, match.INVENTORY_REF]
    owner = inventory.OWNER
    meta = dict(id=f'{owner}/{SLUG}', title=SLUG, language='python', kernel_type='script', code_file='run.py',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                competition_sources=[], dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(script)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{owner}/{SLUG}/1', output=RESULT, selection=SELECTION, pins=pins, mounts=mounts,
                runtime_sha256=sha256(script.encode()).hexdigest(), metadata_sha256=sha256(raw.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--target', type=int, default=8192)
    print(json.dumps(build(**vars(cli.parse_args()))))
