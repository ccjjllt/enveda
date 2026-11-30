"""Prepare measured same-mass candidate lists for a controlled retrieval objective study."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from native_head_training_roster import COMPETITION, FILES, INVENTORY, INVENTORY_SEAL, RIKEN, TRAIN_SHA
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-native-candidate-objective'
VERSION = 2
STRUCTURES = 'candidate_objective_native_structures.parquet'
QUERIES = 'candidate_objective_native_queries.parquet'
SEAL = 'candidate_objective_native_pairs_seal.json'
SOURCE = 'enveda-180'
INSTRUMENT = 'timsTOF'
ADDUCT = '[M+H]+'
PROTON = 1.007276466621
PPM = 10
NEGATIVES = 32
CAPS = {'train': 8192, 'validation': 1024}
SEED = 'candidate-objective-native-pairs/2026-11-29/v1/'
NATIVE = ('adduct', 'instrument_type', 'collision_energy_ev',
          'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities')
SCOPE = (
    'Private controlled candidate-objective data. Positives come from measured official Enveda-180 '
    'timsTOF [M+H]+ rows. The known positive is injected for training/validation, with disjoint-fold '
    'candidate structures selected by the measured precursor and gold fingerprint similarity. '
    'These are not v4 candidate lists or a leaderboard estimate. The current 512 roster and pinned '
    'external labels contribute only to exclusion. RIKEN80 provides exact scaffold hashes but not '
    'complete cross-source identity evidence. External near-copy spectra and inherited provenance '
    'not described in official source fields are not audited.'
)


def protected_roster(inputs, head):
    path = checked(mounted(inputs, head['ref'], 'native_head_training_labels_seal.json'), head['seal_sha256'])
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['mode'] != 'labels' or seal['labels_exported'] is not True
            or (seal['cases'], seal['scans']) != (512, 988) or seal['train_sha256'] != TRAIN_SHA
            or seal['inventory'] != INVENTORY or seal['inventory_seal_sha256'] != INVENTORY_SEAL
            or seal['competition_submission'] is not False or seal['new_model_requests'] != 0
            or seal['roster_sha256'] != head['roster_sha256']
            or set(seal['outputs']) != {'native_head_training_labels.json'}):
        raise ValueError('The exact measured head evaluation roster seal changed')
    proof = seal['outputs']['native_head_training_labels.json']
    labels = checked(path.with_name('native_head_training_labels.json'), proof['sha256'])
    if labels.stat().st_size != proof['bytes']:
        raise ValueError('Measured head roster payload size changed')
    rows = json.loads(labels.read_bytes())
    ids = [row['molecule_id'] for row in rows]
    if (len(ids) != 512 or ids != sorted(set(ids))
            or sha256(''.join(mid + '\n' for mid in ids).encode()).hexdigest() != head['roster_sha256']):
        raise ValueError('The measured head labels do not bind the original roster')
    return rows


def scope_inventory(population, scans, held, denied_keys, denied_cores, describe):
    from rdkit import Chem

    @lru_cache(maxsize=32768)
    def core_hashes(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError('Unparseable generic scaffold in the exact inventory')
        return {sha256(s.encode()).hexdigest() for s in {smiles} | generic_cores(mol)}

    held_identities, head_keys, head_cores = set(), set(), set()
    for row in held:
        item = describe(row['truth_smiles'])
        expected = row['official_identity'][0], tuple(tuple(t) for t in row['official_identity'][1])
        if item is None or item[0] != expected:
            raise ValueError('A protected head-label identity differs from its seal')
        identity, raw, cores = item
        held_identities.add(identity)
        head_keys.update((identity[0], raw))
        head_cores.update(sha256(s.encode()).hexdigest() for s in cores)
    if len(held_identities) != len(held):
        raise ValueError('Duplicate identity in the protected head roster')

    matched, head_groups = set(), set()
    for row in population:
        if row['official_identity'] not in head_keys:
            continue
        item = describe(row['smiles'])
        if item is not None and item[0] in held_identities:
            matched.add(item[0])
            head_groups.add(row['split_group'])
    if matched != held_identities or len(head_groups) != len(held_identities):
        raise ValueError('Protected head labels did not resolve to their original inventory components')

    blocked_keys = denied_keys | head_keys
    blocked_cores = denied_cores | head_cores
    quarantined = set(head_groups)
    ids_by_mid = {row['molecule_id']: row for row in population}
    split_cores = defaultdict(set)
    for row in population:
        split = row['split']
        if split not in CAPS:
            raise ValueError('Unexpected original inventory fold')
        keys = {row['official_identity'], *row['raw_connectivities']}
        cores = set().union(*(core_hashes(s) for s in row['generic_scaffolds']))
        if keys & blocked_keys or cores & blocked_cores:
            quarantined.add(row['split_group'])
        split_cores[split].update(cores)
    shared_cores = split_cores['train'] & split_cores['validation']
    if shared_cores:
        # Original split groups bind original scaffold strings. Exclude components
        # also linked by the stricter generic-scaffold variants in the held audit.
        for row in population:
            if any(core_hashes(core) & shared_cores for core in row['generic_scaffolds']):
                quarantined.add(row['split_group'])
    channels = defaultdict(list)
    for scan in scans:
        if (scan['source'], scan['instrument'], scan['adduct']) != (SOURCE, INSTRUMENT, ADDUCT):
            continue
        structure = ids_by_mid[scan['molecule_id']]
        if structure['split_group'] not in quarantined:
            channels[scan['molecule_id']].append(scan)
    pool = [row for row in population if row['molecule_id'] in channels]
    split_keys, split_components, retained_cores = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in pool:
        split = row['split']
        split_keys[split].update([row['official_identity'], *row['raw_connectivities']])
        split_components[split].add(row['split_group'])
        retained_cores[split].update(set().union(*(core_hashes(s) for s in row['generic_scaffolds'])))
    for by_split in (split_keys, split_components, retained_cores):
        if by_split['train'] & by_split['validation']:
            raise ValueError('Identity, alias, component or expanded scaffold crossed the retained folds')
    if not pool or len(ids_by_mid) != len(population):
        raise ValueError('No unique eligible structures remain after protected-component exclusion')
    return pool, channels, dict(protected_head_components=len(head_groups),
                                all_quarantined_components=len(quarantined), shared_expanded_cores=len(shared_cores))


def candidates(rows, query, mz, sorted_indices, masses, fingerprints):
    from bisect import bisect_left, bisect_right
    from rdkit import DataStructs

    center, tolerance = mz - PROTON, mz * PPM * 1e-6
    folds = query['split']
    positions = masses[folds]
    start = bisect_left(positions, center - tolerance - 1e-9)
    end = bisect_right(positions, center + tolerance + 1e-9)
    others = [i for i in sorted_indices[folds][start:end]
              if rows[i]['official_identity'] != query['official_identity']
              and abs(mz - rows[i]['neutral_exact_mass_da'] - PROTON) <= tolerance]
    equal, different = [], []
    sim = DataStructs.BulkTanimotoSimilarity(fingerprints[query['structure_index']],
                                             [fingerprints[i] for i in others])
    for i, _ in sorted(zip(others, sim, strict=True), key=lambda item: (-item[1], item[0])):
        arm = equal if rows[i]['neutral_formula'] == query['neutral_formula'] else different
        if len(arm) < NEGATIVES:
            arm.append(i)
    return equal, different, len(others)


def assign_wrong_spectra(queries, rows, peak_by_row):
    from bisect import bisect_left, bisect_right

    ordered = sorted(queries, key=lambda r: (r['precursor_mz'], r['parquet_row']))
    masses = [row['precursor_mz'] for row in ordered]
    for row in queries:
        mz = row['precursor_mz']
        tolerance = mz * PPM * 1e-6
        lo, hi = bisect_left(masses, mz - tolerance), bisect_right(masses, mz + tolerance)
        key = rows[row['structure_index']]['official_identity']
        donors = (candidate for candidate in ordered[lo:hi]
                  if rows[candidate['structure_index']]['official_identity'] != key
                  and peak_by_row[candidate['parquet_row']] != peak_by_row[row['parquet_row']])
        closest = min(donors, key=lambda r: (abs(r['precursor_mz'] - mz), r['parquet_row']), default=None)
        row['wrong_spectrum_parquet_row'] = closest['parquet_row'] if closest is not None else None


def prepare(inputs, out, profiles, head, role):
    from rdkit import DataStructs, RDLogger, rdBase
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    start = monotonic()
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    inventory_path = checked(mounted(inputs, INVENTORY, 'cr1_official_train_inventory.json'), INVENTORY_SEAL)
    inventory = json.loads(inventory_path.read_bytes())
    train = pq.ParquetFile(checked(mounted(inputs, COMPETITION, 'train.parquet'), TRAIN_SHA))
    fields = ('normalized_smiles', 'inchikey14', 'ingest_lib', 'ionization_mode', *NATIVE)
    if (inventory['status'] != 'measured' or inventory['training_sha256'] != TRAIN_SHA
            or inventory['training_rows'] != train.metadata.num_rows or inventory['rdkit'] != rdBase.rdkitVersion):
        raise ValueError('Measured inventory is not bound to the exact official train file')
    if missing := set(fields) - set(train.schema_arrow.names):
        raise ValueError(f'Official train file lacks measured columns {sorted(missing)}')
    structures, observations = (pq.read_table(checked(inventory_path.with_name(name), inventory['files'][name])).to_pylist()
                                for name in FILES)
    if (len(structures), len(observations)) != (23735, 83937):
        raise ValueError('Measured CR1 inventory row counts changed')
    keys, cores, profiles_audit = exclusions(inputs, profiles, identify)
    pool, channels, isolation = scope_inventory(structures, observations, protected_roster(inputs, head),
                                                 keys, cores, chemistry_description())
    ordered = sorted(pool, key=lambda item: (item['split'], item['molecule_id']))
    rows, splits = [], defaultdict(list)
    names = ('molecule_id', 'split', 'split_group', 'smiles', 'official_identity', 'neutral_formula',
             'neutral_exact_mass_da', 'morgan_r2_1024')
    for i, item in enumerate(ordered):
        mass, bits = item['neutral_exact_mass_da'], item['morgan_r2_1024']
        if not isfinite(mass) or mass <= 0 or not isinstance(bits, bytes) or len(bits) != 128:
            raise ValueError('Frozen mass or original 1024-bit Morgan vector differs')
        rows.append(dict(structure_index=i, **{name: item[name] for name in names}))
        splits[item['split']].append(i)
    sorted_indices = {split: sorted(ids, key=lambda i: (rows[i]['neutral_exact_mass_da'], i))
                      for split, ids in splits.items()}
    masses = {split: [rows[i]['neutral_exact_mass_da'] for i in indices] for split, indices in sorted_indices.items()}
    fingerprints = [DataStructs.CreateFromBinaryText(row['morgan_r2_1024']) for row in rows]
    selected = [i for split, limit in CAPS.items() for i in sorted(
        splits[split], key=lambda i: sha256((SEED + rows[i]['molecule_id']).encode()).digest())[:limit]]
    by_row = {}
    for i in selected:
        scans = channels[rows[i]['molecule_id']]
        if not 1 <= len(scans) <= 2:
            raise ValueError('Inventory promised at most two native spectrum rows per channel')
        for scan in scans:
            offset = scan['parquet_row']
            if offset in by_row:
                raise ValueError('A frozen official row was selected twice')
            by_row[offset] = i, scan['precursor_mz']
    retrieved = read_spectra(train, set(by_row), list(fields))
    counts, queries = defaultdict(Counter), []
    peak_folds = {}
    inventory_by_mid = {row['molecule_id']: row for row in pool}
    for offset, (i, precursor) in sorted(by_row.items()):
        raw, entry = retrieved[offset], rows[i]
        identity = identify(raw['normalized_smiles'])
        original = inventory_by_mid[entry['molecule_id']]
        if (identity is None or identity[0] != entry['official_identity']
                or identity != identify(entry['smiles'])
                or raw['inchikey14'] not in original['raw_connectivities']
                or (raw['ingest_lib'], raw['instrument_type'], raw['adduct']) != (SOURCE, INSTRUMENT, ADDUCT)
                or str(raw['ionization_mode']).casefold() not in ('positive', 'pos', '+')
                or raw['precursor_mz'] != precursor or not isfinite(precursor) or precursor <= 0
                or abs(precursor - entry['neutral_exact_mass_da'] - PROTON) > precursor * PPM * 1e-6):
            raise ValueError('Selected scan does not bind the official row, identity or native channel')
        split = entry['split']
        mz = np.asarray(raw['ms2_mzs'], dtype='<f8')
        intensity = np.asarray(raw['ms2_normalized_intensities'], dtype='<f8')
        if (mz.ndim != 1 or mz.shape != intensity.shape or not np.isfinite(mz).all()
                or not np.isfinite(intensity).all() or np.count_nonzero((mz > 0) & (intensity > 0)) < 4):
            counts[split]['unusable_native_peak_rows'] += 1
            continue
        signature = sha256(np.array([mz.size], dtype='<i8').tobytes() + mz.tobytes() + intensity.tobytes()).digest()
        peak_folds.setdefault(signature, set()).add(split)
        equal, different, available = candidates(rows, entry, precursor, sorted_indices, masses, fingerprints)
        if not equal and not different:
            counts[split]['no_compatible_negatives'] += 1
            continue
        scan_key = sha256(f'{TRAIN_SHA}/{offset}'.encode()).hexdigest()
        queries.append((signature, dict(structure_index=i, molecule_id=entry['molecule_id'], split=split,
                                         parquet_row=offset, spectrum_id=scan_key, same_formula_negatives=equal,
                                         mass_only_negatives=different, negative_pool_size=available,
                                         **{name: raw[name] for name in NATIVE})))
    keep = []
    for signature, row in queries:
        split = row['split']
        if len(peak_folds[signature]) > 1:
            counts[split]['cross_fold_identical_peak_rows_removed'] += 1
            continue
        counts[split].update(retained_scans=1, same_formula_scans=bool(row['same_formula_negatives']),
                             mass_only_scans=bool(row['mass_only_negatives']),
                             same_formula_negatives=len(row['same_formula_negatives']),
                             mass_only_negatives=len(row['mass_only_negatives']))
        keep.append(row)
    if {row['split'] for row in keep} != set(CAPS):
        raise ValueError('One isolated split has no verified contrastable spectra')
    role_queries = [row for row in keep if row['split'] == role]
    for row in role_queries:
        row['wrong_spectrum_parquet_row'] = None
    if role == 'validation':
        peak_by_row = {row['parquet_row']: signature for signature, row in queries}
        assign_wrong_spectra(role_queries, rows, peak_by_row)
    role_structures = [dict(rows[i], structure_index=j) for j, i in enumerate(splits[role])]
    remap = {i: j for j, i in enumerate(splits[role])}
    for row in role_queries:
        row['structure_index'] = remap[row['structure_index']]
        for arm in ('same_formula_negatives', 'mass_only_negatives'):
            row[arm] = [remap[i] for i in row[arm]]
    structure_schema = pa.schema([
        ('structure_index', pa.int64()), ('molecule_id', pa.string()), ('split', pa.string()),
        ('split_group', pa.string()), ('smiles', pa.string()), ('official_identity', pa.string()),
        ('neutral_formula', pa.string()), ('neutral_exact_mass_da', pa.float64()),
        ('morgan_r2_1024', pa.binary(128)),
    ])
    query_schema = pa.schema([
        ('structure_index', pa.int64()), ('molecule_id', pa.string()), ('split', pa.string()),
        ('parquet_row', pa.int64()), ('spectrum_id', pa.string()), ('same_formula_negatives', pa.list_(pa.int64())),
        ('mass_only_negatives', pa.list_(pa.int64())), ('negative_pool_size', pa.int64()),
        ('wrong_spectrum_parquet_row', pa.int64()),
        *(train.schema_arrow.field(name) for name in NATIVE),
    ])
    out.mkdir(parents=True, exist_ok=True)
    for filename, payload, schema in (
            (STRUCTURES, role_structures, structure_schema), (QUERIES, role_queries, query_schema)):
        pq.write_table(pa.Table.from_pylist(payload, schema=schema), out / filename, compression='zstd')
    proof = dict(status='sealed', role=role, scope=SCOPE, competition_submission=False, models_trained=0,
                 inventory_ref=INVENTORY, inventory_seal_sha256=INVENTORY_SEAL, train_sha256=TRAIN_SHA, rdkit=rdBase.rdkitVersion,
                 channel=[SOURCE, INSTRUMENT, ADDUCT], seed=SEED, ppm=PPM, negative_cap_per_arm=NEGATIVES,
                 scan_key='sha256 of frozen train file digest and zero-based Parquet row; no native accession',
                 protected_head=head, external_exclusion=profiles_audit, isolation=isolation,
                 wrong_spectrum_rows=sum(row['wrong_spectrum_parquet_row'] is not None for row in role_queries),
                 cohorts={split: dict(counts[split], candidate_structures=len(splits[split]), query_cap=CAPS[split],
                                     selected_identities=sum(rows[i]['split'] == split for i in selected),
                                     retained_identities=len({row['structure_index'] for row in keep if row['split'] == split}))
                          for split in CAPS},
                 outputs={name: dict(sha256=digest(out / name), bytes=(out / name).stat().st_size)
                          for name in (STRUCTURES, QUERIES)}, seconds=round(monotonic() - start, 3))
    (out / SEAL).write_text(json.dumps(proof, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(proof['cohorts']), flush=True)


def build(out, isolation_source, role):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    receipt = json.loads((REFERENCES / '075-native-head-training-roster-2026-11-29.json').read_bytes())
    if receipt['status'] != 'VERIFIED':
        raise ValueError('Expected the independently verified measured head roster')
    source = isolation_source.read_bytes()
    if sha256(source).hexdigest() != receipt['packages']['labels']['runtime_sha']:
        raise ValueError('Expected the exact archived label-roster source with external exclusion pins')
    entry = ast.parse(source).body[-1]
    if not isinstance(entry, ast.Expr) or not isinstance(entry.value, ast.Call) or entry.value.func.id != 'run':
        raise ValueError('Expected the frozen label-roster terminal signature')
    profiles = ast.literal_eval(entry.value.args[2])
    labeled = receipt['verified']['labels']
    for label, (ref, name, pin, count, _, _) in profiles.items():
        saved = labeled['seal']['isolation'][label]
        if [ref, name, pin, count] != [saved[k] for k in ('ref', 'file', 'sha256', 'cases')]:
            raise ValueError(f'External isolation provenance does not match the sealed roster for {label}')
    head = dict(ref=labeled['ref'], seal_sha256=labeled['seal_sha256'], roster_sha256=labeled['seal']['roster_sha256'])
    constants = ('COMPETITION', 'FILES', 'INVENTORY', 'INVENTORY_SEAL', 'RIKEN', 'TRAIN_SHA', 'STRUCTURES',
                 'QUERIES', 'SEAL', 'SOURCE', 'INSTRUMENT', 'ADDUCT', 'PROTON', 'PPM', 'NEGATIVES',
                 'CAPS', 'SEED', 'NATIVE', 'SCOPE')
    header = ('import base64,csv,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO\n'
              'from math import isfinite\nfrom pathlib import Path\nfrom time import monotonic\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    body = '\n\n'.join((
        header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked', 'exclusions', 'read_spectra')),
        functions(HERE / 'native_head_training_references.py', ('chemistry_description',)),
        functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(Path(__file__), ('protected_roster', 'scope_inventory', 'candidates', 'assign_wrong_spectra', 'prepare')),
        f'prepare(inputs, out, {profiles!r}, {head!r}, {role!r})\n',
    ))
    slug = f'{SLUG}-{role}'
    compile(body, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(body)
    mounts = [INVENTORY, head['ref'], RIKEN[0], *(role[0] for role in profiles.values() if role[0])]
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    competition_sources=[COMPETITION], dataset_sources=[common['WHEEL'] + '/1'],
                    docker_image=common['IMAGE'])
    meta = out / 'kernel-metadata.json'
    meta.write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=f"{metadata['id']}/{VERSION}", role=role, runtime_sha256=sha256(body.encode()).hexdigest(),
                metadata_sha256=sha256(meta.read_bytes()).hexdigest(), mounts=mounts,
                outputs=[STRUCTURES, QUERIES, SEAL])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--role', choices=CAPS, required=True)
    cli.add_argument('--isolation-source', type=Path,
                     default=Path('/private/tmp/enveda-native-head-training-roster-1129fresh/labels/run.py'))
    print(json.dumps(build(**vars(cli.parse_args()))))
