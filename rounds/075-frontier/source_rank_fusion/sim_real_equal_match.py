"""Seal matched measured and simulated warmups and the common measured adaptation shard."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
from inspect import getsource
import json
from math import isclose, isfinite
from pathlib import Path
import re
from runpy import run_path
from time import monotonic

from casmi2022_holdout_exposure import generic_cores
from frigid_synthetic_inventory import HOLDOUTS, LABELS_SHA
from native_head_training_roster import TRAIN_SHA, checked, digest, mounted
from sim_to_real_glacier_catalog_cpu import SLUG as CPU_CATALOG_SLUG


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-sim-real-equal-match'
MATCHED_SLUG = 'enveda-075-sim-real-equal-match-matched'
GLACIER_MATCHED_SLUG = 'enveda-075-sim-real-equal-match-glacier-matched'
MEASURED_REF = 'jiyujia/enveda-075-sim-real-measured-roles/1'
MEASURED_SEAL = 'sim_real_measured_seal.json'
INVENTORY_REF = 'jiyujia/enveda-075-frigid-synthetic-inventory/1'
INVENTORY_SEAL = 'frigid_synthetic_inventory.json'
MATCHED_SELECTION_REF = 'jiyujia/enveda-075-frigid-matched-catalog/1'
SYNTHETIC = {
    'frigid': ('enveda-075-frigid-synthetic-raw-peaks', 'frigid_synthetic_peaks_seal.json',
               'frigid_synthetic_peaks.parquet', 'recovered_rows', 'recovered_structures', 'spectrum_adduct'),
    'frigid_matched': ('enveda-075-frigid-matched-native-peaks', 'frigid_synthetic_peaks_seal.json',
                       'frigid_synthetic_peaks.parquet', 'recovered_rows', 'recovered_structures', 'spectrum_adduct'),
    'glacier': ('enveda-075-glacier-isolated-catalog-8192', 'glacier_isolated_peaks_seal.json',
                'glacier_isolated_peaks.parquet', 'valid_spectra', 'valid_structures', 'adduct'),
    'glacier_matched': ('enveda-075-glacier-training-matched-8192', 'glacier_isolated_peaks_seal.json',
                        'glacier_isolated_peaks.parquet', 'valid_spectra', 'valid_structures', 'adduct'),
}
SYNTHETIC_SLUGS = {**{forms[0]: kind for kind, forms in SYNTHETIC.items()}, CPU_CATALOG_SLUG: 'glacier'}
FILES = {role: role + '.parquet' for role in ('warmup_real', 'warmup_synthetic', 'adapt_real')}
RESULT = 'sim_real_equal_match_seal.json'
SCHEMA = ('spectrum_id', 'identity', 'smiles', 'scaffold', 'mz', 'intensity')
MEASURED_COLUMNS = (*SCHEMA, 'heavy_atoms', 'raw_identity', 'scaffold_keys', 'neutral_exact_mass',
                    'acquisition_count')
SYNTHETIC_COLUMNS = ('spectrum_id', 'official_key', 'raw_key', 'smiles', 'heavy_atoms', 'mz', 'intensity')
MASS_WIDTH, HEAVY_WIDTH = 50., 4
TARGET, MINIMUM_WARMUP, MINIMUM_ADAPT, MAX_ACQUISITIONS = 8192, 4096, 64, 3
ATOM_LIMIT = 64
SEED = 'enveda-075-sim-real-equal-match-2026-11-30/v1'
ADDUCT = '[M+H]+'


@lru_cache(maxsize=65536)
def chemical_record(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    molecule = Chem.MolFromSmiles(smiles)
    if (molecule is None or len(Chem.GetMolFrags(molecule)) != 1
            or Chem.GetFormalCharge(molecule) != 0):
        return None
    raw = Chem.MolToInchiKey(molecule)[:14]
    Chem.RemoveStereochemistry(molecule)
    canonical = tautomer.Canonicalize(molecule)
    official = Chem.MolToInchiKey(canonical)[:14]
    cores = tuple(sorted(generic_cores(molecule) | generic_cores(canonical)))
    heavy, mass = molecule.GetNumHeavyAtoms(), CalcExactMolWt(canonical)
    if len(raw) != 14 or len(official) != 14 or not cores or not 0. < mass or not isfinite(mass):
        return None
    return raw, official, cores, heavy, mass, molecule.GetNumAtoms()


def normal_peaks(mz, intensity):
    if mz is None or intensity is None or len(mz) != len(intensity):
        return None
    values = sorted((float(m), float(i)) for m, i in zip(mz, intensity, strict=True)
                    if m is not None and i is not None and isfinite(m) and isfinite(i) and m > 0. and i > 0.)
    if len(values) < 4:
        return None
    m, i = zip(*values, strict=True)
    return list(m), list(i)


def read_role(path, role, expected_rows, expected_molecules, adduct_column=None):
    import pyarrow.parquet as pq

    measured = adduct_column is None
    key_field = 'identity' if measured else 'official_key'
    raw_field = 'raw_identity' if measured else 'raw_key'
    columns = MEASURED_COLUMNS if measured else (*SYNTHETIC_COLUMNS, adduct_column)
    declared_counts, promised_counts, groups, rejected, spectrum_ids = Counter(), {}, {}, Counter(), set()
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=4096, columns=list(columns)):
            for row in batch.to_pylist():
                identity, alias, smiles = row[key_field], row['spectrum_id'], row['smiles']
                if not alias or alias in spectrum_ids or not identity:
                    raise ValueError(f'Duplicate or invalid spectrum identifiers in {role}')
                spectrum_ids.add(alias)
                declared_counts[identity] += 1
                if measured and promised_counts.setdefault(identity, row['acquisition_count']) != row['acquisition_count']:
                    raise ValueError(f'Inconsistent measured acquisition count in {role}')
                if not measured and row[adduct_column] != ADDUCT:
                    raise ValueError(f'Unexpected input adduct in {role}')
                record = chemical_record(smiles) if isinstance(smiles, str) and smiles else None
                if record is None:
                    rejected['unresolved_neutral_single_structure'] += 1
                    continue
                raw, official, cores, heavy, mass, atoms = record
                if (raw, official, heavy) != (row[raw_field], identity, row['heavy_atoms']):
                    raise ValueError(f'Pinned chemistry does not bind its declared identity in {role}')
                if measured and (list(cores) != sorted(row['scaffold_keys']) or cores[0] != row['scaffold']
                                 or not isclose(mass, row['neutral_exact_mass'], abs_tol=1e-6)
                                 or not 1 <= row['acquisition_count'] <= MAX_ACQUISITIONS):
                    raise ValueError(f'Pinned measured mass or generic scaffold metadata differs in {role}')
                if atoms > ATOM_LIMIT:
                    rejected['above_model_atom_limit'] += 1
                    continue
                peaks = normal_peaks(row['mz'], row['intensity'])
                if peaks is None:
                    rejected['fewer_than_four_finite_positive_peaks'] += 1
                    continue
                group = groups.setdefault(identity, dict(raw=set(), cores=set(), heavy=heavy, mass=mass, scans=[]))
                if heavy != group['heavy'] or not isclose(mass, group['mass'], abs_tol=1e-6):
                    raise ValueError(f'Inconsistent precursor chemistry within one identity in {role}')
                group['raw'].add(raw)
                group['cores'].update(cores)
                mz, intensity = peaks
                group['scans'].append(dict(spectrum_id=alias, identity=identity, smiles=smiles, scaffold=cores[0],
                                           mz=mz, intensity=intensity))
    if len(spectrum_ids) != expected_rows or len(declared_counts) != expected_molecules:
        raise ValueError(f'Pinned source cardinality differs in {role}')
    if any(count > MAX_ACQUISITIONS for count in declared_counts.values()):
        raise ValueError(f'Unexpected per-identity multiplicity in {role}')
    if measured and declared_counts != promised_counts:
        raise ValueError(f'Measured acquisition count no longer matches the input rows in {role}')
    return groups, dict(declared_rows=len(spectrum_ids), declared_identities=len(declared_counts),
                        usable_identities=len(groups), usable_rows=sum(len(m['scans']) for m in groups.values()),
                        rejected=dict(rejected))


def check_holdouts(receipt):
    expected = {name: dict(ref=ref, labels_sha256=pin, cases=count)
                for name, (ref, _, pin, count, _) in HOLDOUTS.items()}
    if receipt['holdouts'] != expected:
        raise ValueError('Upstream receipts use different held-out populations')


def isolation_keys(groups):
    identities, scaffolds = set(groups), set()
    for item in groups.values():
        identities.update(item['raw'])
        scaffolds.update(item['cores'])
    return identities, scaffolds


def exclude_adaptation(groups, adapt):
    keys, cores = isolation_keys(adapt)
    kept, dropped = {}, Counter()
    for identity, item in groups.items():
        if identity in keys or item['raw'] & keys:
            dropped['raw_or_metric_identity'] += 1
        elif item['cores'] & cores:
            dropped['raw_or_tautomer_generic_scaffold'] += 1
        else:
            kept[identity] = item
    return kept, dict(dropped)


def cohort_buckets(groups):
    by_bin = defaultdict(list)
    for identity, group in groups.items():
        key = (int(group['mass'] // MASS_WIDTH), (group['heavy'] - 1) // HEAVY_WIDTH, len(group['scans']))
        by_bin[key].append(identity)
    return by_bin


def ranked_hash(value):
    return sha256(f'{SEED}/{value}'.encode()).hexdigest()


def select_pairs(real, synthetic):
    real_bins, synthetic_bins = cohort_buckets(real), cohort_buckets(synthetic)
    pairs, summary = [], []
    for key in sorted(real_bins.keys() | synthetic_bins.keys()):
        rr = sorted(real_bins[key], key=lambda identity: ranked_hash(f'real/{identity}'))
        ss = sorted(synthetic_bins[key], key=lambda identity: ranked_hash(f'synthetic/{identity}'))
        pairs.extend((key, a, b) for a, b in zip(rr, ss))
        m, heavy, count = key
        summary.append(dict(mass_index=m, heavy_atoms_index=heavy, acquisitions=count,
                            real=len(rr), synthetic=len(ss), possible=min(len(rr), len(ss))))
    order = sorted(pairs, key=lambda triple: ranked_hash(f'match/{triple[1]}/{triple[2]}'))[:TARGET]
    selected = Counter(key for key, _, _ in order)
    for item in summary:
        item['selected'] = selected[item['mass_index'], item['heavy_atoms_index'], item['acquisitions']]
    return order, summary, len(pairs)


def shard(out, role, groups, order):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = out / FILES[role]
    columns = pa.schema([*(pa.field(name, pa.string(), nullable=False) for name in SCHEMA[:4]),
                         *(pa.field(name, pa.list_(pa.float64()), nullable=False) for name in SCHEMA[4:])])
    rows = [record for identity in order for record in groups[identity]['scans']]
    pq.write_table(pa.Table.from_pylist(rows, schema=columns), path, compression='zstd')
    return dict(sha256=digest(path), bytes=path.stat().st_size, rows=len(rows), identities=len(order),
                acquisition_histogram=dict(sorted(Counter(len(groups[i]['scans']) for i in order).items())))


def bind_inputs(inputs, measured_pin, synthetic_source, synthetic_ref, synthetic_pin, inventory_pin):
    expected = json.loads(checked(mounted(inputs, INVENTORY_REF, INVENTORY_SEAL), inventory_pin).read_bytes())
    if (expected.get('status') != 'inventoried' or expected.get('no_gold_export') is not True
            or expected.get('source_sha256') != LABELS_SHA or expected.get('first_training_prefix') != TARGET):
        raise ValueError('Expected the exact held-out-isolated public catalog')
    check_holdouts(expected)
    measured = json.loads(checked(mounted(inputs, MEASURED_REF, MEASURED_SEAL), measured_pin).read_bytes())
    if (measured.get('status') != 'sealed' or measured.get('train_sha256') != TRAIN_SHA
            or measured.get('source') != 'enveda-180' or measured.get('instrument') != 'timsTOF'
            or measured.get('adduct') != ADDUCT or measured.get('held_truth_exported') is not False
            or measured.get('competition_submission') is not False):
        raise ValueError('Expected an exact sealed measured training partition')
    check_holdouts(measured)
    _, seal, spectrum, row_count, molecule_count, adduct_column = SYNTHETIC[synthetic_source]
    synthetic = json.loads(checked(mounted(inputs, synthetic_ref, seal), synthetic_pin).read_bytes())
    if (synthetic.get('status') != 'sealed' or synthetic.get('inventory_ref') != INVENTORY_REF
            or synthetic.get('inventory_report_sha256') != inventory_pin
            or synthetic.get('competition_submission') is not False):
        raise ValueError('Expected the synthetic peaks bound to the isolated public catalog')
    if synthetic_source == 'frigid':
        if (synthetic.get('adduct') != ADDUCT or synthetic.get('sample_sha256') != expected['sample_sha256']
                or synthetic.get('fixed_parent_prefix') != TARGET or not synthetic.get('explicit_mz_field')):
            raise ValueError('Expected the archive branch with directly recorded m/z')
    elif synthetic_source == 'frigid_matched':
        if (synthetic.get('selection_ref') != MATCHED_SELECTION_REF or synthetic.get('adduct') != ADDUCT
                or synthetic.get('inventory_catalog_sha256') != expected['sample_sha256']
                or synthetic.get('measured_ref') != MEASURED_REF or synthetic.get('measured_seal_sha256') != measured_pin
                or not synthetic.get('explicit_mz_field') or not re.fullmatch('[a-f0-9]{64}', synthetic.get('selection_sha256', ''))
                or not MINIMUM_WARMUP <= synthetic.get('matched_support', 0) <= synthetic.get('selected_structures', 0)):
            raise ValueError('Expected the sealed matched native m/z selection for this measured training role')
    elif (synthetic.get('conditions', {}).get('adduct') != ADDUCT
          or synthetic.get('inventory_catalog_sha256') != expected['sample_sha256']
          or synthetic.get('requested_molecules') != TARGET or synthetic.get('ref') != synthetic_ref):
        raise ValueError('Expected the verified independent simulated structure prefix')
    if synthetic_source == 'glacier_matched' and (
            synthetic.get('training_roster_ref') != MATCHED_SELECTION_REF
            or synthetic.get('measured_ref') != MEASURED_REF or synthetic.get('measured_seal_sha256') != measured_pin
            or synthetic.get('min_pairs') != MINIMUM_WARMUP
            or not MINIMUM_WARMUP <= synthetic.get('matched_three_scan_identities', 0)
                   <= synthetic['valid_structures'] <= TARGET
            or synthetic['valid_structures'] != synthetic.get('full_condition_structures')
            or synthetic['valid_spectra'] != MAX_ACQUISITIONS * synthetic['valid_structures']):
        raise ValueError('Expected a sealed GLACIER three-scan roster matched to these measured training roles')
    path = checked(mounted(inputs, synthetic_ref, spectrum), synthetic['spectra_sha256'])
    return measured, (path, synthetic[row_count], synthetic[molecule_count], adduct_column)


def run(inputs, out, measured_pin, synthetic_source, synthetic_ref, synthetic_pin, inventory_pin):
    from rdkit import RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The competition RDKit version is required for isolation')
    RDLogger.DisableLog('rdApp.*')
    global tautomer
    tautomer = rdMolStandardize.TautomerEnumerator()
    start = monotonic()
    measured, (path, n_rows, n_molecules, adduct) = bind_inputs(
        inputs, measured_pin, synthetic_source, synthetic_ref, synthetic_pin, inventory_pin)
    reports = {}
    for role in ('warmup_real', 'adapt_real'):
        entry = measured['outputs'][FILES[role]]
        file = checked(mounted(inputs, MEASURED_REF, FILES[role]), entry['sha256'])
        reports[role] = read_role(file, role, entry['spectra'], entry['identities'])
    reports['warmup_synthetic'] = read_role(path, 'warmup_synthetic', n_rows, n_molecules, adduct)
    real, adapt, synth = (reports[role][0] for role in ('warmup_real', 'adapt_real', 'warmup_synthetic'))
    real, real_dropped = exclude_adaptation(real, adapt)
    if real_dropped:
        raise ValueError('The measured warmup and adaptation partitions overlap')
    synth, synth_dropped = exclude_adaptation(synth, adapt)
    paired, bins, possible = select_pairs(real, synth)
    report = dict(status='corpus_limited', training=False, competition_submission=False, rdkit=rdBase.rdkitVersion,
                  measured_ref=MEASURED_REF, measured_seal_sha256=measured_pin, synthetic_source=synthetic_source,
                  synthetic_ref=synthetic_ref, synthetic_seal_sha256=synthetic_pin, inventory_ref=INVENTORY_REF,
                  inventory_seal_sha256=inventory_pin, heldout_provenance=measured['holdouts'],
                  output_schema=SCHEMA, no_evaluation_mounts=True,
                  warmup_match=dict(target=TARGET, minimum=MINIMUM_WARMUP, common_support=possible, selected=len(paired),
                                    mass_axis='RDKit neutral exact mass in Da; no fabricated acquisition precursor',
                                    mass_bin_width=MASS_WIDTH, heavy_atom_bin_width=HEAVY_WIDTH,
                                    acquisition_count_matched=True, bins=bins),
                  source_roles={role: value[1] for role, value in reports.items()},
                  adaptation=dict(minimum=MINIMUM_ADAPT, selected=len(adapt)),
                  synthetic_exclusions_from_adaptation=synth_dropped, outputs={})
    if len(paired) >= MINIMUM_WARMUP and len(adapt) >= MINIMUM_ADAPT:
        real_order, synth_order = ([item[i] for item in paired] for i in (1, 2))
        outputs = {
            FILES['warmup_real']: shard(out, 'warmup_real', real, real_order),
            FILES['warmup_synthetic']: shard(out, 'warmup_synthetic', synth, synth_order),
            FILES['adapt_real']: shard(out, 'adapt_real', adapt, sorted(adapt)),
        }
        first, second = (outputs[FILES[role]] for role in ('warmup_real', 'warmup_synthetic'))
        if any(first[k] != second[k] for k in ('rows', 'identities', 'acquisition_histogram')):
            raise ValueError('Warmup acquisition mix or budget changed during writing')
        selected = ({i: real[i] for i in real_order}, {i: synth[i] for i in synth_order})
        a, b = map(isolation_keys, selected)
        report.update(status='sealed', outputs=outputs, warmup_cross_arm_overlap=dict(
            raw_or_metric_keys=len(a[0] & b[0]), generic_scaffold_keys=len(a[1] & b[1])),
            adaptation_raw_or_metric_overlap=0, adaptation_generic_scaffold_overlap=0)
    report['wall_seconds'] = monotonic() - start
    (out / RESULT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: report[k] for k in ('status', 'synthetic_source', 'outputs', 'wall_seconds')}), flush=True)


def build(out, measured_seal_pin, synthetic_ref, synthetic_seal_pin, inventory_seal_pin, version=1):
    match = re.fullmatch(r'([a-z0-9_-]+)/([a-z0-9_-]+)/([1-9][0-9]*)', synthetic_ref)
    if not match or match[2] not in SYNTHETIC_SLUGS or version < 1:
        raise ValueError('Expected a pinned synthetic peak source')
    source = SYNTHETIC_SLUGS[match[2]]
    slug = {'frigid_matched': MATCHED_SLUG, 'glacier_matched': GLACIER_MATCHED_SLUG}.get(source, SLUG)
    pins = (measured_seal_pin, synthetic_seal_pin, inventory_seal_pin)
    if any(not re.fullmatch('[a-f0-9]{64}', pin) for pin in pins):
        raise ValueError('Provide exact remote JSON SHA-256 seals for all mounted inputs')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    runtime = ('from collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import file_digest, sha256\nimport json,re\nfrom math import isclose, isfinite\n'
               'from pathlib import Path\nimport subprocess,sys\nfrom time import monotonic\n'
               "inputs=Path('/kaggle/input');out=Path('/kaggle/working')")
    names = ('MEASURED_REF', 'MEASURED_SEAL', 'INVENTORY_REF', 'INVENTORY_SEAL', 'MATCHED_SELECTION_REF', 'SYNTHETIC', 'FILES', 'RESULT',
             'SCHEMA', 'MEASURED_COLUMNS', 'SYNTHETIC_COLUMNS', 'MASS_WIDTH', 'HEAVY_WIDTH', 'TARGET',
             'MINIMUM_WARMUP', 'MINIMUM_ADAPT', 'MAX_ACQUISITIONS', 'ATOM_LIMIT', 'SEED', 'ADDUCT', 'HOLDOUTS',
             'LABELS_SHA', 'TRAIN_SHA')
    functions = (checked, digest, mounted, generic_cores, chemical_record, normal_peaks, read_role, check_holdouts,
                 isolation_keys, exclude_adaptation, cohort_buckets, ranked_hash, select_pairs, shard, bind_inputs, run)
    body = '\n\n'.join((runtime, common['METRIC_BOOTSTRAP'], '\n'.join(f'{key} = {globals()[key]!r}' for key in names),
                         *(getsource(fn) for fn in functions), f'run(inputs, out, {pins[0]!r}, {source!r}, '
                         f'{synthetic_ref!r}, {pins[1]!r}, {pins[2]!r})\n'))
    compile(body, slug, 'exec')
    options = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                   is_private=True, enable_gpu=False, enable_internet=False,
                   kernel_sources=[MEASURED_REF, synthetic_ref, INVENTORY_REF],
                   dataset_sources=[common['WHEEL'] + '/1'], competition_sources=[], docker_image=common['IMAGE'])
    metadata = json.dumps(options, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(body)
    (out / 'kernel-metadata.json').write_text(metadata)
    return dict(ref=f'{options["id"]}/{version}', runtime_sha256=sha256(body.encode()).hexdigest(),
                metadata_sha256=sha256(metadata.encode()).hexdigest(),
                outputs=[RESULT, *FILES.values()], inputs=options['kernel_sources'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--version', type=int, default=1)
    cli.add_argument('--measured-seal-pin', required=True)
    cli.add_argument('--synthetic-ref', required=True)
    cli.add_argument('--synthetic-seal-pin', required=True)
    cli.add_argument('--inventory-seal-pin', required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
