"""Build a blind, compact PubChem decoy asset for native E180 listwise research."""

import argparse
import ast
import base64
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from runpy import run_path
from tempfile import TemporaryDirectory
from time import monotonic
import zlib


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-e180-native-adduct-pc-decoy-pool'
MB110_SOURCE = 'jiyujia/enveda-075b-external-massbank-202611/1'
MB110_FILE = 'labels.parquet'
MB110_PIN = '47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'
CHEM_PIN = '99474f23d8a67040b0c0f8c70e73592a6f7f656f50103e350ca473451e2169f1'
SEED = 'E180-native-PubChem-training-decoy-pool/2026-11-28/v2'
TARGET = 16
MAIN_ADDUCTS = ('[M-H2O+H]+', '[M-2H2O+H]+', '[M+NH4]+', '[M-H2O-H]-')
WINDOWS_PER_FOLD = {'train': 32, 'validation': 16}
SAMPLE_PER_WINDOW = 1024
SCAN_SECONDS = 1200
PACKED_BYTES = 1279
OUTPUT = 'native_adduct_decoys.parquet'
REPORT = 'native_adduct_decoys_seal.json'


def stable(*items):
    return sha256(json.dumps(items, separators=(',', ':')).encode()).digest()


def load_safe_inventory(inputs, scratch):
    import native_census as census
    import inventory as original
    import pyarrow.parquet as pq
    from massbank_scope import purge_massbank

    panels, historical_raw = census.evaluation_scopes(inputs, scratch)
    labels = original.mounted(inputs, MB110_SOURCE, MB110_FILE, MB110_PIN)
    mb110 = pq.read_table(labels, columns=['molecule_id', 'truth_smiles']).to_pylist()
    panels['MB110'] = original.scope_index(row['truth_smiles'] for row in mb110)
    records = pq.read_table(original.mounted(inputs, census.INVENTORY, 'native_decoy_pool.parquet',
                                             census.POOL_PIN)).to_pylist()
    windows = pq.read_table(original.mounted(inputs, census.INVENTORY, 'native_training_windows.parquet',
                                             census.WINDOWS_PIN)).to_pylist()
    allowed, purge = purge_massbank(records, mb110)
    pool = {mid: row for mid, (_, row) in allowed.items()}
    signatures = {}
    for row in records:
        info = original.describe(row['smiles'])
        if info is None or info[0][0] != row['official_identity']:
            raise ValueError('Frozen compact identity cannot be rederived')
        key, raw, cores, _, _, _ = info
        raw = set(row['raw_connectivities']) | {raw, key[0]}
        cores = (set(row['generic_scaffolds']) | cores) - {''}
        signatures[row['molecule_id']] = (key, raw, cores)

    compact_audit_rows = {
        key: dict(raw_connectivities=raw, generic_scaffolds=cores)
        for mid, (key, raw, cores) in signatures.items() if mid in pool
    }
    if len(records) != 2205 or len(windows) != 1024 or len(compact_audit_rows) != len(pool):
        raise ValueError('Changed pinned inventory census or duplicated identity')
    compact_audit = original.audit_asset_scope(compact_audit_rows, panels, (historical_raw, set()))
    compact_raw = set().union(*(raw for _, raw, _ in signatures.values()))
    windows = [row for row in windows if row['molecule_id'] in pool]
    return panels, historical_raw, pool, windows, compact_raw, compact_audit, purge


def plan(windows, stores, shifts):
    grouped = defaultdict(list)
    for row in windows:
        grouped[row['split'], row['adduct']].append(row)

    scheduled = defaultdict(list)
    for stratum, rows in sorted(grouped.items()):
        split, adduct = stratum
        if adduct not in MAIN_ADDUCTS:
            continue
        eligible = [row for row in rows if row['truth_in_10ppm']]
        chosen = sorted(eligible, key=lambda row: stable(SEED, row['molecule_id'], row['adduct']))[:WINDOWS_PER_FOLD[split]]
        for row in chosen:
            center = row['measured_neutral_mass_da']
            tolerance = (center + shifts[row['adduct']]) * 1e-5
            row['lower'], row['upper'] = center - tolerance, center + tolerance
            spans = [(int(mass.searchsorted(row['lower'])), int(mass.searchsorted(row['upper'], side='right')))
                     for _, mass, _, _ in stores]
            total = sum(hi - lo for lo, hi in spans)
            count = min(total, SAMPLE_PER_WINDOW)
            random = Random(int.from_bytes(stable(SEED, 'ordinals', row['molecule_id'], row['adduct']), 'big'))
            ordinals = sorted(random.sample(range(total), count))
            ranges, start, offset = [], 0, 0
            for lower, upper in spans:
                end = offset + upper - lower
                stop = start
                while stop < count and ordinals[stop] < end:
                    stop += 1
                ranges.append([lower + nr - offset for nr in ordinals[start:stop]])
                start, offset = stop, end
            if start != count or offset != total:
                raise ValueError('Uniform sampling lost index rows')
            row.update(positions=ranges, index_window_rows=total, requested_rows=count,
                       mode='full_window' if count == total else 'uniform_sample')
            scheduled[stratum].append(row)
    return grouped, scheduled


def scan_sample(row, stores, formula, physical, counters, deadline):
    import numpy as np
    import inventory as original
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    matched = defaultdict(list)
    for (tier, masses, offsets, encoded), indices in zip(stores, row['positions'], strict=True):
        if not indices:
            continue
        sampled_masses = masses[indices]
        left, right = offsets[indices], offsets[np.asarray(indices) + 1]
        if (np.any(right <= left) or np.any(sampled_masses[1:] < sampled_masses[:-1])
                or not np.all((sampled_masses >= row['lower']) & (sampled_masses <= row['upper']))):
            raise ValueError(f'Misaligned sampled mass/SMILES rows in {tier}')
        for index, (rid, lo, hi) in enumerate(zip(indices, left, right, strict=True)):
            if index % 64 == 0 and monotonic() >= deadline:
                return None
            smiles = encoded[int(lo):int(hi)].tobytes().decode('utf8')
            counters['index_rows_read'] += 1
            if smiles not in physical:
                mol = Chem.MolFromSmiles(smiles)
                physical[smiles] = ((rdMolDescriptors.CalcMolFormula(mol), rdMolDescriptors.CalcExactMolWt(mol))
                                    if mol is not None and len(Chem.GetMolFrags(mol)) == 1 else (None, None))
                counters['smiles_parsed'] += 1
                counters['invalid_smiles'] += mol is None
            candidate_formula, mass = physical[smiles]
            if formula != candidate_formula or not row['lower'] <= mass <= row['upper']:
                continue
            info = original.describe(smiles)
            if info is not None and info[5] and len(info[1]) == 14:
                matched[info[0]].append((tier, rid, smiles, mass, info[1], info[2]))
    return matched


def encode(rows, pool, accepted, folds, compact_raw, bits, chem, counters):
    import numpy as np
    from massbank_scope import candidate_id

    exact_fps = {}
    assets = []
    exported = set()
    representatives = {}
    for row in rows:
        for key, hits in row['matched'].items():
            if key not in accepted or compact_raw & accepted[key]['raw_connectivities']:
                continue
            choice = min(hits, key=lambda hit: stable(SEED, hit[0], int(hit[1])))
            existing = representatives.get(key, choice)
            representatives[key] = min(existing, choice, key=lambda hit: stable(SEED, hit[0], int(hit[1])))

    for row in rows:
        mid, ion, split = (row[k] for k in ('molecule_id', 'adduct', 'split'))
        formula = pool[mid]['neutral_formula']
        matches = row.pop('matched')
        later = {key for key in matches if key in representatives and folds[key] == split
                 and representatives[key] in matches[key]}
        row['eligible_before_fingerprints'] = len(later)
        order = sorted(later, key=lambda key: stable(SEED, 'retain', mid, ion, candidate_id(key)))
        candidate_rows = []
        chosen = set()
        for key in order:
            tier, ordinal, smiles, mass, _, _ = representatives[key]
            if smiles not in exact_fps:
                fp = chem.raw_fingerprint(smiles)
                if fp is None or fp.shape != (chem.FP_RAW_BITS,) or not np.isin(fp, (0, 1)).all():
                    exact_fps[smiles] = None
                    counters['exact_fingerprint_unavailable'] += 1
                else:
                    exact_fps[smiles] = np.packbits(fp[bits], bitorder='big').tobytes()
            packed = exact_fps[smiles]
            if packed is None:
                continue
            if len(packed) != PACKED_BYTES or packed[-1] & 0b111111:
                raise ValueError('Unexpected padding in native ordered fingerprint')
            candidate_rows.append(dict(molecule_id=mid, adduct=ion, split=split, candidate_id=candidate_id(key),
                                       source_tier=tier, source_row=int(ordinal), neutral_formula=formula,
                                       calc_neutral_mass=mass, packed_c34_fp=packed))
            chosen.add(key)
            if len(candidate_rows) == TARGET:
                break
        row['verified_selected'] = len(candidate_rows)
        row['pool_ready'] = len(candidate_rows) == TARGET
        if row['pool_ready']:
            assets += candidate_rows
            exported.update(chosen)
    return assets, exported


def run(inputs, output, scratch, index_version, assets_version):
    import inventory as original
    import native_census as census
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import sys
    from precursor_shifts import SHIFTS
    from rdkit import RDLogger, rdBase

    started = monotonic()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Official metric RDKit is required')
    RDLogger.DisableLog('rdApp.*')
    helper = census.locate(inputs, 'chem.py', census.ASSETS.split('/')[1], 'casmi26-v3-models', 'casmi')
    original.verified(helper, CHEM_PIN)
    sys.path.insert(0, str(helper.parents[1]))
    from casmi import chem
    bit_file = census.locate(inputs, 'fp_bits.npy', census.ASSETS.split('/')[1], 'casmi26-v2-pool')
    bits = np.load(original.verified(bit_file, census.BIT_PIN), allow_pickle=False)
    if (bits.shape != (census.N_BITS,) or bits.dtype.kind not in 'iu' or len(np.unique(bits)) != census.N_BITS
            or bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS):
        raise ValueError('Changed native C34 fingerprint bit ordering')
    panels, historical_raw, pool, windows, compact_raw, compact_audit, purge = load_safe_inventory(inputs, scratch)
    stores = list(census.read_stores(inputs))
    grouped, scheduled = plan(windows, stores, SHIFTS)
    print(f'Eligible compact structures={len(pool)}; windows={len(windows)}; '
          f'selected windows={sum(map(len, scheduled.values()))}', flush=True)
    counters = Counter()
    physical, variants = {}, defaultdict(set)
    complete = []
    deadline = monotonic() + SCAN_SECONDS
    for index in range(max(WINDOWS_PER_FOLD.values())):
        for rows in scheduled.values():
            if index >= len(rows):
                continue
            row = rows[index]
            matched = scan_sample(row, stores, pool[row['molecule_id']]['neutral_formula'], physical,
                                  counters, deadline) if monotonic() < deadline else None
            if matched is None:
                row['status'] = 'wall_budget'
                continue
            row.update(matched=matched, status='sample_audited')
            complete.append(row)
            for key, forms in matched.items():
                variants[key].update((raw, cores) for _, _, _, _, raw, cores in forms)
    accepted, folds, _ = census.candidate_folds(variants, pool, panels, historical_raw, counters)
    assets, exported = encode(complete, pool, accepted, folds, compact_raw, bits, chem, counters)
    audit = original.audit_asset_scope({key: accepted[key] for key in exported}, panels, (historical_raw, set()))
    identities = {split: {key[0] for key in exported if folds[key] == split} |
                  {r['official_identity'] for r in pool.values() if r['split'] == split}
                  for split in ('train', 'validation')}
    split_audit = {'official_identity': len(identities['train'] & identities['validation'])}
    for field in ('raw_connectivities', 'generic_scaffolds'):
        signatures = {split: {v for key in exported if folds[key] == split for v in accepted[key][field]} |
                      {v for r in pool.values() if r['split'] == split for v in r[field]}
                      for split in ('train', 'validation')}
        split_audit[field] = len(signatures['train'] & signatures['validation'])
    if any(split_audit.values()):
        raise ValueError('Exported candidate asset crossed compact folds')
    schema = pa.schema([
        ('molecule_id', pa.string()), ('adduct', pa.string()), ('split', pa.string()), ('candidate_id', pa.string()),
        ('source_tier', pa.string()), ('source_row', pa.int64()), ('neutral_formula', pa.string()),
        ('calc_neutral_mass', pa.float64()), ('packed_c34_fp', pa.binary(PACKED_BYTES)),
    ])
    if assets:
        pq.write_table(pa.Table.from_pylist(assets, schema=schema), output / OUTPUT)
    by_adduct = []
    for (split, adduct), rows in sorted(grouped.items()):
        selected = scheduled[split, adduct]
        by_adduct.append(dict(
            split=split, adduct=adduct, eligible_windows=len(rows), sampled_windows=len(selected),
            full_windows=sum(r['mode'] == 'full_window' for r in selected),
            complete_windows=sum(r['status'] == 'sample_audited' for r in selected),
            usable_windows=sum(r.get('pool_ready', False) for r in selected),
            windows=[{k: r[k] for k in ('molecule_id', 'mode', 'index_window_rows', 'requested_rows', 'status',
                                       'eligible_before_fingerprints', 'verified_selected', 'pool_ready') if k in r}
                     for r in selected],
        ))
    result = dict(
        status='sealed' if assets else 'no_qualified_groups', private_output=True,
        pubchem_index=f'{census.INDEX}/{index_version}', c34_assets=f'{census.ASSETS}/{assets_version}',
        native_inventory=census.INVENTORY, mb110_source=MB110_SOURCE, mb110_labels_sha256=MB110_PIN,
        rdkit=rdBase.rdkitVersion, raw_fingerprint_helper_sha256=CHEM_PIN,
        c34_bits=census.N_BITS, c34_bits_sha256=census.BIT_PIN, packed_bitorder='big',
        frozen_limits={'groups_per_split_adduct': WINDOWS_PER_FOLD, 'rows_per_window': SAMPLE_PER_WINDOW,
                       'required_negatives': TARGET, 'max_sampling_seconds': SCAN_SECONDS},
        allowed_physical_ids_sha256=sha256((json.dumps(sorted(pool), indent=2) + '\n').encode()).hexdigest(),
        compact_eligible_by_split=dict(Counter(row['split'] for row in pool.values())),
        compact_mb110_exclusion=purge, compact_zero_intersections=compact_audit,
        panel_exclusions=audit, fold_disjoint=True, fold_zero_intersections=split_audit,
        exported_rows=len(assets), exported_unique_identities=len(exported), by_adduct=by_adduct, counters=dict(counters),
        output_files={OUTPUT: original.digest(output / OUTPUT)} if assets else {},
        elapsed_s=round(monotonic() - started, 2),
    )
    (output / REPORT).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')


def build(out, whuf, owner, index_version, assets_version):
    census = run_path(str(HERE / 'native_adduct_pubchem_decoy_census.py'))
    with TemporaryDirectory(prefix='enveda-native-decoy-pool-stage-') as stage:
        tmp = Path(stage)
        census['build'](tmp, whuf, owner, index_version, assets_version)
        metadata = json.loads((tmp / 'kernel-metadata.json').read_text())
        source = (tmp / 'run.py').read_text()
    prefix, suffix = source.split('    from native_census import run\n')
    if suffix.strip() != f"run(inputs, Path('/kaggle/working'), scratch, {index_version}, {assets_version})":
        raise ValueError('Unexpected upstream census package layout')
    feature_code = (HERE / 'native_adduct_fpnet_features.py').read_text()
    helper_nodes = [node for node in ast.parse(feature_code).body if isinstance(node, ast.FunctionDef)
                    and node.name in {'candidate_id', 'purge_massbank'}]
    if len(helper_nodes) != 2:
        raise ValueError('Missing shared MB110 physical-pool contract')
    shared = 'from collections import Counter\nfrom hashlib import sha256\nimport json\n\n'
    shared += '\n\n'.join(ast.get_source_segment(feature_code, node) for node in helper_nodes)
    compile(shared, 'massbank_scope.py', 'exec')
    shared_bytes = shared.encode()
    shared_payload = base64.b64encode(zlib.compress(shared_bytes)).decode('ascii')
    code = Path(__file__).read_bytes()
    payload = base64.b64encode(zlib.compress(code)).decode('ascii')
    source = prefix + f"""    shared_scope = zlib.decompress(base64.b64decode({shared_payload!r}))
    if sha256(shared_scope).hexdigest() != {sha256(shared_bytes).hexdigest()!r}:
        raise ValueError('Shared MB110 scope code failed integrity check')
    (scratch / 'massbank_scope.py').write_bytes(shared_scope)
    training_pool = zlib.decompress(base64.b64decode({payload!r}))
    if sha256(training_pool).hexdigest() != {sha256(code).hexdigest()!r}:
        raise ValueError('Training pool code failed integrity check')
    (scratch / 'native_pool.py').write_bytes(training_pool)
    from native_pool import run
    run(inputs, Path('/kaggle/working'), scratch, {index_version}, {assets_version})
"""
    compile(source, 'run.py', 'exec')
    metadata.update(id=f'{owner}/{SLUG}', title=SLUG)
    metadata['kernel_sources'].append(MB110_SOURCE)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--whuf-labels', type=Path, required=True)
    cli.add_argument('--owner', default='jiyujia')
    cli.add_argument('--index-version', type=int, default=10)
    cli.add_argument('--assets-version', type=int, default=9)
    args = cli.parse_args()
    build(args.out, args.whuf_labels, args.owner, args.index_version, args.assets_version)
