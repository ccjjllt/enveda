"""Stage a private, CPU-only inventory of measured E180 training acquisitions."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-e180-native-adduct-train-inventory'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
COMPACT = 'aryanawasthiteykik/casmi26-e180-not-in-train/2'
JULY = 'royalacecat/casmi26-enveda180-zenodo-ccby4/1'
HISTORY = 'dmitriigluzdov/casmi26-natural-product-panel-benchmark/10'
E18057 = 'jiyujia/enveda-075-e180-nonprotonated-select/2'
E180121 = 'jiyujia/enveda-075-e180121-catalog-pool-score/1'
NP234 = 'jiyujia/enveda-075-np-cross-source-library/1'
NP_TRANSFER = 'jiyujia/enveda-075-np234-transfer-labels/1'
WHUF_SHA = '0b89d470feba6d760e49cc037cb9bc12ea0efae60f89b5d26605a509f5891451'
PINS = {
    'compact': (COMPACT, 'e180_not_in_train.parquet', '2d55c117a5a8caf90e2cb660881a9dd361ba6ee378c3fae50e43ed339277c50a'),
    'source': (JULY, 'enveda-180-filtered.parquet', 'e578c6f401605cc29250c9c7c93d0016b044f6b8d4dc9c7e05f4adbb9efde256'),
    'history': (HISTORY, 'structures.parquet', '7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8'),
    'e18057': (E18057, 'labels.parquet', 'd6229ce63e97928c5fb80ff61af83e90c8704600224ac37ffff92f71b3d04552'),
    'e180121': (E180121, 'e180121_score_only_labels.json', '10f64f7caaefc607e13644cb566c803adf31f6fa7e48db36a6cde78c382686e6'),
    'np234': (NP234, 'cross_source_library_blind.json', 'd3318bc388da21cf01da6683cffaf0bd7d483a65a14c83498c900ccc720bece8'),
    'np_transfer': (NP_TRANSFER, 'np234_transfer_labels.json', '8c01606eb66b678249a60904af8a57af27941b92d7926e081a8c1399f4f08a80'),
    'train': (COMPETITION, 'train.parquet', '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'),
}
SEED = 'E180-native-listwise-inventory/2026-11-28/v1'


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Input hash changed: {path.name}')
    return path


def mounted(inputs, scope, name, pin):
    slug = scope.split('/')[1] if '/' in scope else scope
    path, = (p for p in inputs.rglob(name) if slug.lower() in tuple(part.lower() for part in p.parts))
    return verified(path, pin)


def historical_np234(train, panel):
    import legacy_np
    import pyarrow.parquet as pq

    grouped, _, census = legacy_np.queries(train)
    observed = (census['source_rows'], census['usable_identities'], census['distinct_scans'])
    if observed != (1184, 234, 831) or grouped.keys() != json.loads(panel.read_bytes()).keys():
        raise ValueError('Original NP234 cannot be reconstructed from its frozen source')
    rows = pq.read_table(train, columns=legacy_np.COL, filters=[('ingest_lib', '=', legacy_np.QUERY_LIBRARY)])
    structures = defaultdict(set)
    for row in rows.to_pylist():
        if (row['adduct'] not in legacy_np.NEUTRAL_SHIFT
                or legacy_np.norm(row['instrument_type']) != legacy_np.QUERY_INSTRUMENT):
            continue
        smiles = row['normalized_smiles']
        info = legacy_np.describe(smiles)
        if info is not None:
            query = sha256(('library-source-support/' + info[0]).encode()).hexdigest()[:20]
            if query in grouped:
                structures[query].add(smiles)
    if structures.keys() != grouped.keys():
        raise ValueError('NP234 is missing historical source structures')
    return {smiles for variants in structures.values() for smiles in variants}


@lru_cache(maxsize=30000)
def describe(smiles):
    from frozen_identity import describe as metric_describe, generic_mol
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.Chem import rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    info = metric_describe(smiles)
    if mol is None or info is None:
        return None
    raw = Chem.MolToInchiKey(mol)[:14]
    Chem.RemoveStereochemistry(mol)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    cores = {info[3], generic_mol(scaffold)} - {''}
    if scaffold.GetNumAtoms():
        cores.add(Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold), isomericSmiles=False))
    return ((info[0], info[1]), raw, frozenset(cores), rdMolDescriptors.CalcMolFormula(mol),
            rdMolDescriptors.CalcExactMolWt(mol), len(Chem.GetMolFrags(mol)) == 1)


def scope_index(smiles):
    identities, connectivity, scaffolds = set(), set(), set()
    for value in sorted(set(smiles)):
        info = describe(value)
        if info is None:
            raise ValueError('Unparseable evaluation label')
        key, raw, cores, _, _, _ = info
        identities.add(key)
        connectivity.update((raw, key[0]))
        scaffolds.update(cores)
    return identities, connectivity, scaffolds


def panels(paths, whuf):
    import pyarrow.parquet as pq

    prospective = pq.read_table(paths['e18057']).to_pylist()
    retrospective = list(json.loads(paths['e180121'].read_bytes()).values())
    transfer = list(json.loads(paths['np_transfer'].read_bytes()).values())
    whuf_labels = list(json.loads(verified(whuf, WHUF_SHA).read_bytes()).values())
    if tuple(map(len, (prospective, retrospective, transfer, whuf_labels))) != (57, 121, 198, 42):
        raise ValueError('Frozen evaluation roster changed')
    e57 = scope_index(row['truth_smiles'] for row in prospective)
    e121 = scope_index(row['smiles'] for row in retrospective)
    np = scope_index(historical_np234(paths['train'], paths['np234']) |
                     {s for row in transfer for s in row['equivalent_source_smiles']})
    wh = scope_index(row['smiles'] for row in whuf_labels)
    if (len(e57[0]), len(e121[0]), len(np[0]), len(wh[0])) != (57, 121, 234, 41):
        raise ValueError('Evaluation identity count changed')
    e57[1].update(row['truth_key'] for row in prospective)
    e57[2].update(row['generic_murcko'] for row in prospective if row['generic_murcko'])
    e121[1].update(row['raw_connectivity'] for row in retrospective)
    e121[2].update(row['generic_scaffold'] for row in retrospective if row['generic_scaffold'])
    np[1].update(raw for row in transfer for raw in row['raw_connectivity'])
    np[2].update(core for row in transfer for core in row['generic_scaffolds'] if core)
    return dict(E18057=e57, E180121=e121, NP234=np, WHUF=wh)


def historical_index(path):
    import pandas as pd
    from frozen_identity import describe as metric_describe, generic_scaffold

    table = pd.read_parquet(path, columns=['inchikey14', 'scorer_key', 'scaffold', 'smiles'])
    if len(table) != 277566:
        raise ValueError('Historical CASMI index row count changed')
    identities = set(table.inchikey14.dropna()) | set(table.scorer_key.dropna())
    lookup = {value: generic_scaffold(value) for value in set(table.scaffold.dropna()) - {''}}
    scaffolds = set(lookup.values()) - {'', None}
    invalid = {value for value, core in lookup.items() if core is None}
    for smiles in table.loc[table.scaffold.isin(invalid), 'smiles'].drop_duplicates():
        info = metric_describe(smiles)
        if info is None:
            raise ValueError('Unrecoverable historical CASMI scaffold')
        if info[3]:
            scaffolds.add(info[3])
    return identities, scaffolds


def compact_groups(path):
    import pyarrow.parquet as pq
    from frozen_identity import describe as metric_describe

    rows = pq.read_table(path, columns=['ik14', 'smiles']).to_pylist()
    canonical_connectivity = set()
    groups = defaultdict(dict)
    for raw, smiles in sorted({(r['ik14'] or '', r['smiles'] or '') for r in rows}):
        canonical = metric_describe(smiles)
        if canonical is not None:
            canonical_connectivity.add(canonical[0])
        info = describe(smiles)
        if info is not None and info[5]:
            groups[info[0]][raw, smiles] = (raw, info)
    if len(rows) != 14471 or len(canonical_connectivity) != 3719:
        raise ValueError('Compact E180 roster changed')
    return groups


def measured_scans(path, groups, shifts):
    import numpy as np
    from frozen_identity import adduct
    from native_energy import energy_values, july_rows

    aliases = defaultdict(set)
    for key, variants in groups.items():
        for raw, info in variants.values():
            for value in {raw, info[1]}:
                if len(value) == 14:
                    aliases[value].add(key)

    spectra, source_forms = defaultdict(dict), defaultdict(dict)
    counts = Counter()
    for source_order, row in enumerate(july_rows(path, aliases)):
        raw = str(row['inchikey'])[:14]
        smiles = row['smiles']
        info = describe(smiles)
        if info is None or info[0] not in aliases[raw]:
            counts['nonmatching_author_identity'] += 1
            continue
        key = info[0]
        # Include author variants even when their own spectra fail quality checks.
        source_forms[key][raw, smiles] = (raw, info)
        ion = adduct(row['adduct'])
        if ion not in shifts:
            counts['unsupported_or_protonated'] += 1
            continue
        mode = 'positive' if ion.endswith('+') else 'negative'
        if row['instrument'] != 'Bruker timsTOF Pro 2' or mode not in str(row['ionmode']).lower():
            counts['other_instrument_or_polarity'] += 1
            continue
        ce = energy_values(row['collision_energies'], mode)
        if len(ce) != 1:
            counts['not_single_recorded_ev'] += 1
            continue
        mz = np.asarray(row['mzs'], dtype=float)
        intensity = np.asarray(row['intensities'], dtype=float)
        precursor = float(row['pepmass']) if row['pepmass'] is not None else float('nan')
        if (mz.ndim != 1 or len(mz) < 3 or mz.shape != intensity.shape or not np.isfinite(mz).all()
                or not np.isfinite(intensity).all() or (intensity < 0).any() or intensity.max() <= 0
                or not np.isfinite(precursor) or precursor <= 0):
            counts['invalid_spectrum'] += 1
            continue
        shift = .000548 if mode == 'positive' else 0.
        order = np.argsort(mz, kind='stable')
        mz = np.round(mz[order] - shift, 4)
        if mz[0] <= 0:
            counts['invalid_spectrum'] += 1
            continue
        precursor = round(precursor - shift, 4)
        normalized = intensity[order] / intensity.max()
        peak_hash = sha256(np.c_[mz, normalized.round(10)].astype('<f8').tobytes()).hexdigest()
        tag = (ion, precursor, ce[0], peak_hash)
        if tag in spectra[key]:
            counts['replicate_rows_collapsed'] += 1
            continue
        spectra[key][tag] = dict(adduct=ion, precursor_mz=precursor, ionization_mode=mode, source_order=source_order,
                                 instrument_type='timsTOF', ms2_mzs=mz.tolist(),
                                 ms2_normalized_intensities=normalized.tolist(), base_peak_intensity=None,
                                 collision_energy_orig=json.dumps(row['collision_energies']),
                                 collision_energy_ev=list(ce), collision_energy_orig_units='eV')
    return spectra, source_forms, counts


def aliases_for(key, variants):
    raw = {key[0]} | {r for alias, info in variants for r in (alias, info[1]) if r and len(r) == 14}
    cores = set().union(*(info[2] for _, info in variants))
    return raw, cores


def expand_e180_evaluation(compact, forms, evaluation):
    # Include alternate public source representations of known evaluator identities.
    for name in ('E18057', 'E180121'):
        identities, blocked_raw, blocked_cores = evaluation[name]
        expanded = set()
        while True:
            found = set()
            for key, variants in compact.items():
                if key in expanded:
                    continue
                raw, cores = aliases_for(key, [*variants.values(), *forms[key].values()])
                if key in identities or raw & blocked_raw:
                    found.add(key)
                    blocked_raw.update(raw)
                    blocked_cores.update(cores)
            expanded.update(found)
            if not found:
                break


def choose_groups(compact, forms, evaluation, history):
    excluded = Counter()
    pool = {}
    for key, variants in sorted(compact.items()):
        union = [*variants.values(), *forms[key].values()]
        raw, cores = aliases_for(key, union)
        hits = []
        for name, (identities, connectivity, scaffolds) in evaluation.items():
            if key in identities or raw & connectivity:
                hits.append(name + '_identity')
            if cores & scaffolds:
                hits.append(name + '_nonempty_generic_scaffold')
        if raw & history[0]:
            hits.append('historical_casmi_identity')
        if hits:
            excluded.update(hits)
            continue
        physical = {(info[3], round(info[4], 8)) for _, info in union}
        if len(physical) != 1:
            excluded['conflicting_exact_formula_or_mass'] += 1
            continue
        formula, mass = physical.pop()
        pool[key] = dict(smiles=min(smiles for _, smiles in variants), raw_connectivities=sorted(raw), generic_scaffolds=sorted(cores),
                         historical_scaffold=('shared' if cores & history[1] else 'new' if cores else 'empty'),
                         neutral_formula=formula, neutral_exact_mass_da=mass)
    return pool, excluded


def assign_splits(pool):
    # Alternate representations can bridge generic scaffolds. Split connected components.
    parent = {key: key for key in pool}
    owner = {}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for key, row in pool.items():
        for kind, values in [('scaffold', row['generic_scaffolds']), ('connectivity', row['raw_connectivities'])]:
            for value in values:
                ancestor = root(owner.setdefault((kind, value), key))
                parent[root(key)] = ancestor
    for key, row in pool.items():
        component = sha256((SEED + repr(root(key))).encode()).hexdigest()[:20]
        row.update(molecule_id=sha256((SEED + repr(key)).encode()).hexdigest()[:20], official_identity=key[0],
                   split_group=component, split='validation' if int(component, 16) % 5 == 0 else 'train')

    for field in ('raw_connectivities', 'generic_scaffolds'):
        left = {v for row in pool.values() if row['split'] == 'train' for v in row[field]}
        right = {v for row in pool.values() if row['split'] == 'validation' for v in row[field]}
        if left & right:
            raise ValueError('Train/validation group overlap')


def count_decoys(pool, spectra, shifts):
    by_split, formulas = defaultdict(list), Counter()
    for key, row in pool.items():
        by_split[row['split']].append((row['neutral_exact_mass_da'], key))
        formulas[row['split'], row['neutral_formula']] += 1
    for rows in by_split.values():
        rows.sort()
    masses = {split: [mass for mass, _ in rows] for split, rows in by_split.items()}

    for key, row in pool.items():
        ions = defaultdict(list)
        for spec in spectra.get(key, {}).values():
            ions[spec['adduct']].append(spec)
        split, formula = row['split'], row['neutral_formula']
        for ion, scans in sorted(ions.items()):
            mz = median({s['precursor_mz'] for s in scans})
            center = mz - shifts[ion]
            tolerance = mz * 1e-5
            a = bisect_left(masses[split], center - tolerance)
            b = bisect_right(masses[split], center + tolerance)
            truth_in_window = abs(row['neutral_exact_mass_da'] - center) <= tolerance
            keys = [candidate for _, candidate in by_split[split][a:b] if candidate != key]
            yield dict(molecule_id=row['molecule_id'], split=split, historical_scaffold=row['historical_scaffold'],
                       adduct=ion, scans=len(scans), measured_neutral_mass_da=center, truth_in_10ppm=truth_in_window,
                       decoys_10ppm=len(keys), decoys_same_formula=formulas[split, formula] - 1,
                       decoys_same_formula_10ppm=sum(pool[k]['neutral_formula'] == formula for k in keys))


def census(rows, pool):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['split'], row['adduct'], 'all')].append(row)
        grouped[(row['split'], row['adduct'], row['historical_scaffold'])].append(row)
    indexed = {row['molecule_id']: row for row in pool.values()}
    result = []
    for (split, ion, stratum), members in sorted(grouped.items()):
        cores = {core for row in members for core in indexed[row['molecule_id']]['generic_scaffolds']}
        counts = dict(split=split, adduct=ion, historical_scaffold=stratum, identities=len(members),
                      native_spectra=sum(r['scans'] for r in members), generic_scaffolds=len(cores),
                      truth_in_10ppm=sum(r['truth_in_10ppm'] for r in members))
        for name in ('decoys_10ppm', 'decoys_same_formula', 'decoys_same_formula_10ppm'):
            sizes = [r[name] for r in members]
            counts[name] = dict(sum=sum(sizes), median=median(sizes), zero=sizes.count(0),
                                ge4=sum(n >= 4 for n in sizes), ge16=sum(n >= 16 for n in sizes))
        result.append(counts)
    return result


def audit_asset_scope(pool, evaluation, history):
    raw = {raw for row in pool.values() for raw in row['raw_connectivities']}
    cores = {core for row in pool.values() for core in row['generic_scaffolds']}
    audit = {name: dict(official_identity=len(pool.keys() & identities), raw_connectivity=len(raw & connections),
                        nonempty_generic_scaffold=len(cores & scaffolds))
             for name, (identities, connections, scaffolds) in evaluation.items()}
    if raw & history[0] or any(count for panel in audit.values() for count in panel.values()):
        raise ValueError('An excluded identity or evaluation scaffold reached the allowed asset')
    return audit


def inventory(inputs, output, scratch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase
    from precursor_shifts import SHIFTS

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Official identity metric RDKit is required')
    RDLogger.DisableLog('rdApp.*')
    paths = {key: mounted(inputs, *pin) for key, pin in PINS.items()}
    evaluation = panels(paths, scratch / 'whuf_labels.json')
    history = historical_index(paths['history'])
    compact = compact_groups(paths['compact'])
    spectra, forms, notes = measured_scans(paths['source'], compact, SHIFTS)
    expand_e180_evaluation(compact, forms, evaluation)
    pool, excluded = choose_groups(compact, forms, evaluation, history)
    audit = audit_asset_scope(pool, evaluation, history)
    assign_splits(pool)
    windows = list(count_decoys(pool, spectra, SHIFTS))
    if not pool or len({r['split'] for r in windows}) != 2:
        raise ValueError('Both splits must contain measured in-scope E180 spectra')

    queries = []
    for key, row in pool.items():
        for tag, scan in sorted(spectra.get(key, {}).items(), key=lambda entry: entry[1]['source_order']):
            mid = row['molecule_id']
            sid = sha256((mid + repr(tag)).encode()).hexdigest()[:24]
            queries.append(dict(molecule_id=mid, spectrum_id=sid, split=row['split'],
                                **{name: value for name, value in scan.items() if name != 'source_order'}))
    files = {'native_training_spectra.parquet': queries, 'native_decoy_pool.parquet': list(pool.values()),
             'native_training_windows.parquet': windows}
    for filename, rows in files.items():
        table = pa.Table.from_pylist(rows)
        if rows is queries:
            field = table.schema.get_field_index('base_peak_intensity')
            table = table.set_column(field, 'base_peak_intensity', pa.nulls(len(rows), pa.float64()))
        pq.write_table(table, output / filename)
    summary = dict(status='inventoried', official_rdkit=rdBase.rdkitVersion, compact_single_fragment_identities=len(compact),
                   physical_pool_identities=len(pool), eligible_native_queries=len({q['molecule_id'] for q in queries}),
                   eligible_native_spectra=len(queries), exclusions_by_overlapping_reason=dict(excluded),
                   evaluation_panel_identity_counts={name: len(scopes[0]) for name, scopes in evaluation.items()},
                   output_asset_exclusion_audit=audit,
                   scan_processing_counts=dict(notes), pool_by_split=dict(Counter(r['split'] for r in pool.values())),
                   adduct_and_scaffold=census(windows, pool),
                   source_hashes={key: pin[2] for key, pin in PINS.items()} | {'whuf': WHUF_SHA},
                   file_hashes={name: digest(output / name) for name in files})
    (output / 'native_training_inventory.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')


def build(out, whuf, owner):
    from ast import parse
    from textwrap import indent

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    precursor = (HERE.parent / 'source_rank_fusion/e180_precursor_transfer.py').read_text()
    lines = precursor.splitlines(keepends=True)
    constants = [node for node in parse(precursor).body if hasattr(node, 'targets') and
                 any(getattr(t, 'id', '') in {'PROTON', 'WATER', 'SHIFTS'} for t in node.targets)]
    if len(constants) != 3:
        raise ValueError('Existing measured-adduct mass constants changed')
    mass_code = ''.join(''.join(lines[n.lineno - 1:n.end_lineno]) for n in constants)
    assets = {'inventory.py': Path(__file__).read_bytes(), 'precursor_shifts.py': mass_code.encode(),
              'frozen_identity.py': (HERE / 'select.py').read_bytes(), 'native_energy.py': (HERE / 'energy.py').read_bytes(),
              'legacy_np.py': (HERE.parent / 'library_support/run.py').read_bytes(),
              'whuf_labels.json': verified(whuf, WHUF_SHA).read_bytes()}
    payload = {name: common['pack'](value) for name, value in assets.items()}
    stage = f"""for name, (data, pin) in {payload!r}.items():
    raw = zlib.decompress(base64.b64decode(data))
    if sha256(raw).hexdigest() != pin:
        raise ValueError('Staged input failed integrity check')
    (scratch / name).write_bytes(raw)
sys.path.insert(0, str(scratch))
sys.dont_write_bytecode = True
from inventory import inventory
inventory(inputs, Path('/kaggle/working'), scratch)
"""
    source = f"""import base64, subprocess, sys, tempfile, zlib
from hashlib import sha256
from pathlib import Path
inputs = Path('/kaggle/input')
{common['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='e180-native-cpu-inventory-') as tmp:
    scratch = Path(tmp)
{indent(stage, '    ')}"""
    compile(source, 'run.py', 'exec')
    compile(mass_code, 'precursor_shifts.py', 'exec')
    metadata = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                    dataset_sources=[common['WHEEL'], COMPACT, JULY, HISTORY],
                    kernel_sources=[E18057, E180121, NP234, NP_TRANSFER], competition_sources=[COMPETITION])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--whuf-labels', type=Path, required=True)
    cli.add_argument('--owner', default='jiyujia')
    args = cli.parse_args()
    build(args.out, args.whuf_labels, args.owner)
