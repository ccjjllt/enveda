"""Audit the reachable paired warmup size on the sealed Kaggle training roles."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import sim_real_equal_match as match
from frigid_synthetic_inventory import SAMPLE

HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-sim-real-match-capacity'
RESULT = 'sim_real_match_capacity.json'


def inventory_prefix(path, indexes):
    import pyarrow.parquet as pq

    columns = ('selection_index', 'spectrum_id', 'smiles', 'official_key', 'raw_key', 'heavy_atoms')
    rows = pq.read_table(path, columns=list(columns), filters=[('selection_index', '<', indexes)]).to_pylist()
    if (len({row['selection_index'] for row in rows}) != indexes
            or len({row['spectrum_id'] for row in rows}) != len(rows)):
        raise ValueError('Catalog prefix indexes or spectrum IDs changed')
    aliases, groups, counts = {}, {}, Counter()
    for row in rows:
        index, key = row['selection_index'], row['official_key']
        meta = row['smiles'], row['raw_key'], row['heavy_atoms']
        if aliases.setdefault(index, (key, meta)) != (key, meta):
            raise ValueError('A frozen synthetic identity binds different chemistry')
        counts[key] += 1
        record = chemical_record(meta[0])
        if record is None or record[-1] > ATOM_LIMIT:
            continue
        raw, identity, cores, heavy, mass, _ = record
        if (raw, identity, heavy) != (meta[1], key, meta[2]):
            raise ValueError('The catalog no longer reproduces its normalized chemistry')
        groups.setdefault(key, dict(raw={raw}, cores=set(cores), heavy=heavy, mass=mass, scans=[]))['scans'].append(index)
    if len(counts) != indexes or any(n > MAX_ACQUISITIONS for n in counts.values()):
        raise ValueError('The catalog prefix count or acquisition cap changed')
    return groups, len(rows)


def flexible_capacity(real, synthetic):
    real_bins, synthetic_bins = cohort_buckets(real), cohort_buckets(synthetic)
    total = 0
    for mass, heavy in sorted({(m, h) for m, h, _ in real_bins.keys() | synthetic_bins.keys()}):
        want = [0] + [len(real_bins.get((mass, heavy, n), ())) for n in range(1, MAX_ACQUISITIONS + 1)]
        available = [0] + [len(synthetic_bins.get((mass, heavy, n), ())) for n in range(1, MAX_ACQUISITIONS + 1)]
        for n in range(MAX_ACQUISITIONS, 0, -1):
            remaining = want[n]
            for offered in range(n, MAX_ACQUISITIONS + 1):
                used = min(remaining, available[offered])
                available[offered] -= used
                remaining -= used
                total += used
    return total


def audit(inputs, out, config):
    from rdkit import RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The original metric RDKit build is required')
    RDLogger.DisableLog('rdApp.*')
    global tautomer
    tautomer = rdMolStandardize.TautomerEnumerator()
    start = monotonic()
    measured_path = mounted(inputs, MEASURED_REF, MEASURED_SEAL)
    measured = json.loads(checked(measured_path, config['measured_sha256']).read_bytes())
    inventory_path = mounted(inputs, INVENTORY_REF, INVENTORY_SEAL)
    inventory = json.loads(checked(inventory_path, config['inventory_sha256']).read_bytes())
    if (measured['status'] != 'sealed' or measured['held_truth_exported'] or measured['competition_submission']
            or measured['train_sha256'] != TRAIN_SHA or measured['adduct'] != ADDUCT
            or inventory['status'] != 'inventoried' or not inventory['no_gold_export']
            or inventory['source_sha256'] != LABELS_SHA or inventory['sample_sha256'] != config['catalog_sha256']
            or inventory['first_training_prefix'] != TARGET or inventory['selected_structures'] != config['catalog_size']):
        raise ValueError('Unexpected source roles or isolate invariants')
    check_holdouts(measured)
    check_holdouts(inventory)
    role_meta = {}
    groups = {}
    for role in ('warmup_real', 'adapt_real'):
        entry = measured['outputs'][FILES[role]]
        groups[role], role_meta[role] = read_role(checked(measured_path.with_name(FILES[role]), entry['sha256']),
                                                role, entry['spectra'], entry['identities'])
    real, adapt = groups['warmup_real'], groups['adapt_real']
    _, overlap = exclude_adaptation(real, adapt)
    if overlap:
        raise ValueError('The original measured warmup overlaps adaptation')
    catalog = checked(mounted(inputs, INVENTORY_REF, config['catalog_name']), config['catalog_sha256'])
    reports = {}
    for n in sorted({TARGET, config['catalog_size']}):
        synthetic, attempted = inventory_prefix(catalog, n)
        usable, excluded = exclude_adaptation(synthetic, adapt)
        _, _, exact = select_pairs(real, usable)
        full_three = {key: dict(value, scans=[0] * MAX_ACQUISITIONS) for key, value in usable.items()}
        _, _, sim_exact = select_pairs(real, full_three)
        reports[str(n)] = dict(catalog_rows=attempted, within_atom_limit=len(synthetic), after_adaptation=len(usable),
                               adaptation_exclusions=excluded, declared_acquisition_exact_common_support=exact,
                               declared_acquisition_drop_allowed_upper=flexible_capacity(real, usable),
                               generated_three_acquisitions_exact_upper=sim_exact)
    outcome = dict(status='audited', competition_submission=False, simulated_spectra_required=False,
                   scope='No model forward. Counts test catalog and actual measured chemistry overlap. Synthetic peak validity and simulator eligibility remain to be established.',
                   pins=config, measured_roles=role_meta, prefix_capacity=reports,
                   matching_axes=dict(mass_width=MASS_WIDTH, heavy_width=HEAVY_WIDTH, minimum_pairs=MINIMUM_WARMUP),
                   seconds=monotonic()-start)
    (out/RESULT).write_text(json.dumps(outcome, indent=2, allow_nan=False)+'\n')
    print(json.dumps(reports), flush=True)


def build(out, version=1):
    if version < 1:
        raise ValueError('Use a positive exact Kaggle version')
    measured = json.loads((REFERENCES / '075-sim-real-measured-roles-2026-11-30.json').read_bytes())
    inventory = json.loads((REFERENCES / '075-frigid-synthetic-inventory-2026-11-30.json').read_bytes())
    checked_inputs = (measured['ref'], inventory['ref'], measured['status'], inventory['status'])
    if checked_inputs != (match.MEASURED_REF, match.INVENTORY_REF, 'VERIFIED', 'VERIFIED'):
        raise ValueError('Both existing Kaggle training input receipts must be verified')
    config = dict(measured_sha256=measured['result_sha256'], inventory_sha256=inventory['result_sha256'],
                  catalog_sha256=inventory['result']['sample_sha256'], catalog_size=inventory['result']['selected_structures'],
                  catalog_name=SAMPLE)
    common = run_path(str(HERE.parent/'virtual_np/build.py'))
    names = ('MEASURED_REF','MEASURED_SEAL','INVENTORY_REF','INVENTORY_SEAL','FILES','SCHEMA','MEASURED_COLUMNS',
             'SYNTHETIC_COLUMNS','MASS_WIDTH','HEAVY_WIDTH','TARGET','MINIMUM_WARMUP','MAX_ACQUISITIONS',
             'ATOM_LIMIT','SEED','ADDUCT','HOLDOUTS','LABELS_SHA','TRAIN_SHA')
    constants = {name: getattr(match, name) for name in names}
    constants.update(RESULT=RESULT)
    parts = (match.checked, match.digest, match.mounted, match.generic_cores, match.chemical_record,
             match.normal_peaks, match.read_role, match.check_holdouts, match.isolation_keys,
             match.exclude_adaptation, match.cohort_buckets, match.ranked_hash, match.select_pairs,
             inventory_prefix, flexible_capacity, audit)
    intro = ('from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
             'from hashlib import file_digest,sha256\nfrom math import isclose,isfinite\n'
             'from pathlib import Path\nfrom time import monotonic\nimport json,subprocess,sys\n'
             'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    text = '\n\n'.join((intro, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k,v in constants.items()),
                        *(getsource(part) for part in parts), f'audit(inputs,out,{config!r})'))+'\n'
    compile(text, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[match.MEASURED_REF,match.INVENTORY_REF], dataset_sources=[common['WHEEL']+'/1'],
                docker_image=common['IMAGE'])
    raw = (json.dumps(meta,indent=2)+'\n').encode()
    out.mkdir(parents=True,exist_ok=False)
    (out/'run.py').write_text(text)
    (out/'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{meta["id"]}/{version}',pins=config,outputs=[RESULT],mounts=meta['kernel_sources'],
                runtime_sha256=sha256(text.encode()).hexdigest(),metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--version', type=int, default=1)
    print(json.dumps(build(**vars(cli.parse_args()))))
