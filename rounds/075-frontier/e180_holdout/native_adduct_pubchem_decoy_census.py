"""Stage a CPU census of PubChem same-formula decoys for measured E180 training."""

import argparse
import base64
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic
import zlib


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-e180-native-adduct-pc-decoy-census'
INVENTORY = 'jiyujia/enveda-075-e180-native-adduct-train-inventory/1'
POOL_PIN = '175e26f34fbe891b24dc5a4b28cfdc9bc4e3590d2ca55cdff5404389fbc181d5'
WINDOWS_PIN = '27a35e923ede020ac94e56ba587ecb7068313286d654c33ba86fad289679e954'
INDEX = 'dmitriigluzdov/casmi26-pubchem-popularity-prior'
ASSETS = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'
BIT_PIN = 'c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677'
N_BITS = 10226
STORE_SIZES = {'pc': (105875489, 5520120062), 'delta_pc': (36303, 2320475), 'growth_pc': (11177, 559168)}
SAMPLE_PER_STRATUM = 12
MAX_WINDOW_ROWS = 12000
MAX_TOTAL_ROWS = 120000
MAX_CHEM_SECONDS = 1200
SEED = 'E180-native-pubchem-decoy-census/2026-11-28/v1'


def locate(inputs, name, *components):
    path, = (p for p in inputs.rglob(name) if all(component in p.parts for component in components))
    return path


def read_stores(inputs):
    import numpy as np

    for prefix, expected in STORE_SIZES.items():
        mass, offsets, encoded = (
            np.load(locate(inputs, f'{prefix}_{kind}.npy', INDEX.split('/')[1]), mmap_mode='r')
            for kind in ('mass', 'off', 'smiles')
        )
        if (len(mass), len(encoded)) != expected or offsets.shape != (len(mass) + 1,):
            raise ValueError(f'PubChem store changed shape: {prefix}')
        if offsets[0] != 0 or offsets[-1] != len(encoded):
            raise ValueError(f'PubChem offsets are misaligned: {prefix}')
        yield prefix, mass, offsets, encoded


def plan_windows(rows, stores, shifts):
    grouped = defaultdict(list)
    for row in rows:
        center = row['measured_neutral_mass_da']
        tolerance = (center + shifts[row['adduct']]) * 1e-5
        if not isfinite(center) or center <= 0 or tolerance <= 0:
            raise ValueError('Invalid measured native adduct window')
        lower, upper = center - tolerance, center + tolerance
        spans = [(int(mass.searchsorted(lower)), int(mass.searchsorted(upper, side='right')))
                 for _, mass, _, _ in stores]
        row.update(lower=lower, upper=upper, spans=spans,
                   pubchem_index_rows=sum(stop - start for start, stop in spans), disposition='outside_pilot')
        grouped[row['split'], row['adduct']].append(row)

    sampled = [
        sorted(group, key=lambda r: sha256((SEED + r['molecule_id'] + r['adduct']).encode()).digest())
        [:SAMPLE_PER_STRATUM] for _, group in sorted(grouped.items())
    ]
    chosen, rows_left = [], MAX_TOTAL_ROWS
    for level in range(SAMPLE_PER_STRATUM):
        for group in sampled:
            if level >= len(group):
                continue
            row = group[level]
            if not row['truth_in_10ppm']:
                row['disposition'] = 'truth_outside_measured_window'
                continue
            count = row['pubchem_index_rows']
            if count > MAX_WINDOW_ROWS or count > rows_left:
                row['disposition'] = 'row_budget'
                continue
            row['disposition'] = 'scheduled'
            chosen.append(row)
            rows_left -= count
    return chosen, grouped


def evaluation_scopes(inputs, scratch):
    import inventory as original
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    paths = {key: original.mounted(inputs, *pin) for key, pin in original.PINS.items()}
    panels = original.panels(paths, scratch / 'whuf_labels.json')
    compact = original.compact_groups(paths['compact'])
    aliases = defaultdict(set)
    for key, variants in compact.items():
        raw, _ = original.aliases_for(key, variants.values())
        for value in raw:
            aliases[value].add(key)
    alias_array = pa.array(sorted(aliases), type=pa.string())
    forms = defaultdict(dict)
    for batch in pq.ParquetFile(paths['source']).iter_batches(columns=['inchikey', 'smiles'], batch_size=8192):
        matches = pc.is_in(pc.utf8_slice_codeunits(batch['inchikey'], 0, 14), value_set=alias_array)
        for row in batch.filter(matches).to_pylist():
            raw, smiles = row['inchikey'][:14], row['smiles']
            info = original.describe(smiles)
            if info is not None and info[0] in aliases[raw]:
                forms[info[0]][raw, smiles] = (raw, info)
    original.expand_e180_evaluation(compact, forms, panels)
    history = pq.read_table(paths['history'], columns=['inchikey14', 'scorer_key'])
    if len(history) != 277566:
        raise ValueError('Historical CASMI index changed')
    historical_raw = {v for column in history.columns for v in column.to_pylist() if v}
    return panels, historical_raw


def scan_decoys(chosen, pool, stores, counters, deadline):
    import inventory as original
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    cache, variants = {}, defaultdict(set)
    completed = []
    for row in chosen:
        row_hits, row_variants = set(), set()
        formula = pool[row['molecule_id']]['neutral_formula']
        if monotonic() >= deadline:
            row['disposition'] = 'wall_budget'
            continue
        for (prefix, mass, offsets, encoded), (start, stop) in zip(stores, row['spans'], strict=True):
            if start == stop:
                continue
            borders = offsets[start:stop + 1]
            masses = mass[start:stop]
            if (np.any(borders[1:] <= borders[:-1]) or np.any(masses[1:] < masses[:-1])
                    or not np.all((masses >= row['lower']) & (masses <= row['upper']))):
                raise ValueError(f'Malformed rows in selected PubChem range: {prefix}')
            literals = encoded[int(borders[0]):int(borders[-1])].tobytes()
            base = int(borders[0])
            for index, (left, right) in enumerate(zip(borders[:-1], borders[1:], strict=True)):
                if index % 64 == 0 and monotonic() >= deadline:
                    break
                smiles = literals[int(left) - base:int(right) - base].decode('utf8')
                counters['index_rows_read'] += 1
                if smiles not in cache:
                    mol = Chem.MolFromSmiles(smiles)
                    cache[smiles] = ((rdMolDescriptors.CalcMolFormula(mol), rdMolDescriptors.CalcExactMolWt(mol))
                                     if mol is not None and len(Chem.GetMolFrags(mol)) == 1 else (None, None))
                    counters['smiles_parsed'] += 1
                    counters['invalid_smiles'] += mol is None
                candidate_formula, exact_mass = cache[smiles]
                if candidate_formula != formula or not row['lower'] <= exact_mass <= row['upper']:
                    continue
                info = original.describe(smiles)
                if info is None or not info[5] or not info[1] or not info[0][0]:
                    counters['metric_identity_unavailable'] += 1
                    continue
                key, raw, scaffolds, _, _, _ = info
                row_variants.add((key, raw, scaffolds))
                row_hits.add(key)
            else:
                continue
            row['disposition'] = 'wall_budget'
            break
        if row['disposition'] != 'scheduled':
            continue
        for key, raw, scaffolds in row_variants:
            variants[key].add((raw, scaffolds))
        row['disposition'] = 'complete'
        row['matched_keys'] = row_hits
        completed.append(row)
    return completed, variants


def candidate_folds(variants, pool, panels, historical_raw, counters):
    import inventory as original

    raw_blocked = set().union(historical_raw, *(scope[1] for scope in panels.values()))
    scaffolds_blocked = set().union(*(scope[2] for scope in panels.values()))
    identities_blocked = set().union(*(scope[0] for scope in panels.values()))
    signatures = {}
    for key, forms in variants.items():
        raw = {key[0]} | {connectivity for connectivity, _ in forms}
        cores = set().union(*(scaffolds for _, scaffolds in forms))
        signatures[key] = (raw, cores)

    # Propagate blocked structure aliases only through connectivity, including all observed forms.
    from_alias = defaultdict(set)
    for key, (raw, _) in signatures.items():
        for value in raw:
            from_alias[value].add(key)
    direct_identity_collision = (identities_blocked & signatures.keys()) | {
        key for key, (raw, _) in signatures.items() if raw & raw_blocked
    }
    direct_scaffold_collision = {key for key, (_, cores) in signatures.items() if cores & scaffolds_blocked}
    blocked = direct_identity_collision | direct_scaffold_collision
    new = list(blocked)
    while new:
        for value in signatures[new.pop()][0]:
            linked = from_alias.pop(value, set()) - blocked
            blocked.update(linked)
            new.extend(linked)
    counters['direct_collision_official_or_raw'] = len(direct_identity_collision)
    counters['direct_collision_nonempty_generic_scaffold'] = len(direct_scaffold_collision)
    counters['additional_connectivity_alias_collisions'] = len(blocked - direct_identity_collision
                                                                - direct_scaffold_collision)
    eligible = {key: dict(raw_connectivities=raw, generic_scaffolds=cores)
                for key, (raw, cores) in signatures.items() if key not in blocked}

    fields = ('raw_connectivities', 'generic_scaffolds')
    frozen = {
        (field, value): row['split'] for row in pool.values() for field in fields for value in row[field]
    }
    parent = {key: key for key in eligible}
    owner = {}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for key, row in eligible.items():
        for field in fields:
            for value in row[field]:
                parent[root(key)] = root(owner.setdefault((field, value), key))

    groups = defaultdict(list)
    for key in eligible:
        groups[root(key)].append(key)
    accepted, folds = {}, {}
    for members in groups.values():
        anchors = {frozen[field, value] for key in members for field in fields for value in eligible[key][field]
                   if (field, value) in frozen}
        if len(anchors) > 1:
            counters['bridge_between_folds'] += len(members)
            continue
        token = sha256((SEED + repr(min(members))).encode()).digest()
        split = anchors.pop() if anchors else ('validation' if int.from_bytes(token, 'big') % 5 == 0 else 'train')
        for key in members:
            accepted[key] = eligible[key]
            folds[key] = split

    audit = original.audit_asset_scope(accepted, panels, (historical_raw, set()))
    for field in fields:
        left = {v for key, row in accepted.items() if folds[key] == 'train' for v in row[field]}
        right = {v for key, row in accepted.items() if folds[key] == 'validation' for v in row[field]}
        if left & right or any(frozen.get((field, v), 'train') != 'train' for v in left):
            raise ValueError('Disjoint PubChem training fold failed')
        if any(frozen.get((field, v), 'validation') != 'validation' for v in right):
            raise ValueError('Disjoint PubChem validation fold failed')
    return accepted, folds, audit


def summarize(grouped, completed, pool, accepted, folds):
    compact_raw = {key for row in pool.values() for key in row['raw_connectivities']}
    summaries = []
    for row in completed:
        truth = pool[row['molecule_id']]
        raw = set(truth['raw_connectivities'])
        selected = {key for key in row.pop('matched_keys') if key in accepted
                    and folds[key] == row['split'] and key[0] != truth['official_identity']
                    and not raw & accepted[key]['raw_connectivities']}
        row['eligible_pubchem_decoys_same_formula_10ppm'] = len(selected)
        row['new_pubchem_decoys_same_formula_10ppm'] = sum(
            not accepted[key]['raw_connectivities'] & compact_raw for key in selected
        )

    for (split, ion), rows in sorted(grouped.items()):
        verified = [row for row in rows if row['disposition'] == 'complete']
        sizes = [row['eligible_pubchem_decoys_same_formula_10ppm'] for row in verified]
        added = [row['new_pubchem_decoys_same_formula_10ppm'] for row in verified]
        control = [row['decoys_same_formula_10ppm'] for row in verified]
        raw = [row['pubchem_index_rows'] for row in rows]
        summaries.append(dict(
            split=split, adduct=ion, windows=len(rows), dispositions=dict(Counter(r['disposition'] for r in rows)),
            raw_pubchem_rows=dict(median=median(raw), max=max(raw)),
            audited_control_compact_median=median(control) if control else None,
            audited_external_decoys=dict(median=median(sizes) if sizes else None, ge4=sum(n >= 4 for n in sizes),
                                         ge16=sum(n >= 16 for n in sizes), zero=sizes.count(0)),
            audited_new_decoys=dict(median=median(added) if added else None, ge4=sum(n >= 4 for n in added),
                                    ge16=sum(n >= 16 for n in added), zero=added.count(0)),
        ))
    return summaries


def run(inputs, output, scratch, index_version, assets_version):
    import inventory as original
    import numpy as np
    import pyarrow.parquet as pq
    from precursor_shifts import SHIFTS
    from rdkit import RDLogger, rdBase

    start = monotonic()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Official metric RDKit is required')
    RDLogger.DisableLog('rdApp.*')
    bit_path = locate(inputs, 'fp_bits.npy', ASSETS.split('/')[1], 'casmi26-v2-pool')
    bits = np.load(original.verified(bit_path, BIT_PIN))
    if bits.shape != (N_BITS,) or bits.dtype.kind not in 'iu' or len(np.unique(bits)) != N_BITS:
        raise ValueError('Changed exact C34 coordinate list')
    rows = pq.read_table(original.mounted(inputs, INVENTORY, 'native_training_windows.parquet', WINDOWS_PIN)).to_pylist()
    records = pq.read_table(original.mounted(inputs, INVENTORY, 'native_decoy_pool.parquet', POOL_PIN)).to_pylist()
    pool = {row['molecule_id']: row for row in records}
    if len({r['molecule_id'] for r in rows}) != 902 or len(pool) != len(records) or len(pool) != 2205:
        raise ValueError('Changed measured query or eligible compact roster')
    if any(pool[r['molecule_id']]['split'] != r['split'] for r in rows):
        raise ValueError('Inconsistent frozen query folds')

    stores = list(read_stores(inputs))
    chosen, grouped = plan_windows(rows, stores, SHIFTS)
    print(f'Windows={len(rows)}; scheduled={len(chosen)}; raw scheduled={sum(r["pubchem_index_rows"] for r in chosen)}',
          flush=True)
    panels, historical_raw = evaluation_scopes(inputs, scratch)
    counters = Counter()
    started_chemistry = monotonic()
    completed, variants = scan_decoys(chosen, pool, stores, counters, started_chemistry + MAX_CHEM_SECONDS)
    accepted, folds, audit = candidate_folds(variants, pool, panels, historical_raw, counters)
    by_adduct = summarize(grouped, completed, pool, accepted, folds)
    result = dict(
        status='CENSUS_COMPLETE' if completed else 'NO_AUDITED_WINDOWS', native_inventory=INVENTORY,
        inventory_hashes={'windows': WINDOWS_PIN, 'pool': POOL_PIN},
        scope='External PubChem same-formula pilot. All index-window counts are raw rows; '
              'only fully scanned sampled windows with in-window known training truth have audited counts. '
              'The new-decoy count excludes all compact official/raw connectivities. '
              'No chemical structures, labels or features are exported.',
        pubchem_index=f'{INDEX}/{index_version}', stores=STORE_SIZES, c34_assets=f'{ASSETS}/{assets_version}',
        c34_bits={'count': N_BITS, 'sha256': BIT_PIN}, official_rdkit=rdBase.rdkitVersion,
        predeclared_limits=dict(sample_per_split_adduct=SAMPLE_PER_STRATUM, row_budget=MAX_TOTAL_ROWS,
                                single_window_budget=MAX_WINDOW_ROWS, chemistry_seconds=MAX_CHEM_SECONDS),
        measured_windows=len(rows), completed_windows=len(completed), public_candidate_identities=len(variants),
        candidate_counts_by_fold=dict(Counter(folds.values())), counters=dict(counters),
        evaluation_exclusion_audit=audit, by_adduct=by_adduct, elapsed_s=round(monotonic() - start, 2),
    )
    (output / 'native_pubchem_decoy_census.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')


def build(out, whuf, owner, index_version, assets_version):
    staging = run_path(str(HERE / 'native_adduct_train_inventory.py'))
    with TemporaryDirectory(prefix='enveda-native-decoy-stage-') as temp:
        tmp = Path(temp)
        staging['build'](tmp, whuf, owner)
        metadata = json.loads((tmp / 'kernel-metadata.json').read_text())
        source = (tmp / 'run.py').read_text()
    prefix, suffix = source.split('    from inventory import inventory\n')
    if suffix.strip() != "inventory(inputs, Path('/kaggle/working'), scratch)":
        raise ValueError('Unexpected upstream package layout')
    code = Path(__file__).read_bytes()
    payload = base64.b64encode(zlib.compress(code)).decode('ascii')
    source = prefix + f"""    census = zlib.decompress(base64.b64decode({payload!r}))
    if sha256(census).hexdigest() != {sha256(code).hexdigest()!r}:
        raise ValueError('Census code failed integrity check')
    (scratch / 'native_census.py').write_bytes(census)
    from native_census import run
    run(inputs, Path('/kaggle/working'), scratch, {index_version}, {assets_version})
"""
    compile(source, 'run.py', 'exec')
    metadata.update(id=f'{owner}/{SLUG}', title=SLUG)
    metadata['dataset_sources'] += [f'{INDEX}/{index_version}', f'{ASSETS}/{assets_version}']
    metadata['kernel_sources'] += [INVENTORY]
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--whuf-labels', type=Path, required=True)
    cli.add_argument('--owner', default='jiyujia')
    cli.add_argument('--index-version', type=int, required=True)
    cli.add_argument('--assets-version', type=int, required=True)
    args = cli.parse_args()
    if args.index_version < 1 or args.assets_version < 1:
        cli.error('Public input versions must be positive integers')
    build(args.out, args.whuf_labels, args.owner, args.index_version, args.assets_version)
