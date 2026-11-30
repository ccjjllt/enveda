"""Measure physical PubChem deck width for independently split dehydrated spectra."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

import native_candidate_objective_broad_pool as broad
import native_candidate_objective_nonh_pairs as native
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-native-dehydration-width'
GUARD_REF = f'jiyujia/{SLUG}-guard/1'
GUARD_SEAL = 'native_dehydration_guard_seal.json'
GUARD_TAGS = 'native_dehydration_guard_tags.json'
WIDTH_SEAL = 'native_dehydration_width_seal.json'
WINDOWS = 'native_dehydration_windows.json'
NEGATIVES = 'native_dehydration_pubchem_negatives.parquet'
ADDUCT = '[M-H2O+H]+'
SHUFFLE = 'native-dehydration-physical-width/v1'
ROLE_BIT = {'train': 0, 'validation': 1}
CAPS = {'train': 64, 'validation': 26}
ROLE_COUNTS = {'train': (3855, 7114, 427, 180), 'validation': (575, 1155, 70, 26)}
MAX_DRAW = 8192
WIDTHS = (16, 32, 64)


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(',', ':')) + '\n')


def pin_file(path):
    return dict(name=path.name, bytes=path.stat().st_size, sha256=digest(path))


def guard(inputs, out, pins):
    from rdkit import Chem, RDLogger, rdBase
    import pyarrow.parquet as pq

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected metric RDKit for exposure tags')
    RDLogger.DisableLog('rdApp.*')
    keys, cores, checked_profiles = exclusions(inputs, pins['profiles'], identity_function())
    if checked_profiles != pins['exposure']:
        raise ValueError('The original non-H external exclusion scope differs')

    @lru_cache(maxsize=32768)
    def expanded(core):
        mol = Chem.MolFromSmiles(core)
        if mol is None:
            raise ValueError('Frozen scaffold cannot be interpreted')
        return {sha256(s.encode()).hexdigest() for s in generic_cores(mol) | {core}}

    def absorb(rows):
        for row in rows:
            keys.update({row['official_identity'], *row['raw_connectivities']} - {''})
            for scaffold in row['generic_scaffolds']:
                if scaffold:
                    cores.update(expanded(scaffold))

    official = checked(mounted(inputs, INVENTORY, 'cr1_official_train_inventory.json'), INVENTORY_SEAL)
    official_seal = json.loads(official.read_bytes())
    if (official_seal['status'] != 'measured' or official_seal['training_sha256'] != TRAIN_SHA
            or official_seal['rdkit'] != rdBase.rdkitVersion or set(official_seal['files']) != set(FILES)):
        raise ValueError('The original CR1 scope differs')
    columns = ['official_identity', 'raw_connectivities', 'generic_scaffolds']
    rows = pq.read_table(checked(official.with_name(FILES[0]), official_seal['files'][FILES[0]]),
                         columns=columns).to_pylist()
    if len(rows) != 23735:
        raise ValueError('The frozen official structure roster differs')
    absorb(rows)

    legacy = checked(mounted(inputs, pins['legacy']['ref'], LEGACY_SEAL), pins['legacy']['seal_sha256'])
    legacy_seal = json.loads(legacy.read_bytes())
    if (legacy_seal['status'] != 'inventoried' or legacy_seal['source_hashes']['train'] != TRAIN_SHA
            or legacy_seal['official_rdkit'] != rdBase.rdkitVersion):
        raise ValueError('The original July scope differs')
    rows = pq.read_table(checked(legacy.with_name(LEGACY_STRUCTURES), legacy_seal['file_hashes'][LEGACY_STRUCTURES]),
                         columns=columns + ['smiles']).to_pylist()
    if len(rows) != 2205:
        raise ValueError('The frozen July structure roster differs')
    absorb(rows)
    describe = chemistry_description()
    for row in rows:
        item = describe(row['smiles'])
        if item is None:
            continue
        identity, raw, variants = item
        keys.update((identity[0], raw))
        cores.update(sha256(s.encode()).hexdigest() for s in variants)
    for row in protected_roster(inputs, pins['head']):
        identity, raw, variants = describe(row['truth_smiles'])
        if identity != (row['official_identity'][0], tuple(tuple(pair) for pair in row['official_identity'][1])):
            raise ValueError('A protected Main identity differs')
        keys.update((identity[0], raw))
        cores.update(sha256(s.encode()).hexdigest() for s in variants)

    out.mkdir(parents=True, exist_ok=True)
    tags = out / GUARD_TAGS
    write_json(tags, dict(keys=sorted(sha256(key.encode()).hexdigest() for key in keys), cores=sorted(cores)))
    seal = dict(status='sealed', scope='hashed blocked identity/alias and scaffold tags only',
                inventory=INVENTORY, inventory_sha256=INVENTORY_SEAL, legacy=pins['legacy'], head=pins['head'],
                exposure=checked_profiles, keys=len(keys), cores=len(cores), output=pin_file(tags),
                competition_submission=False)
    write_json(out / GUARD_SEAL, seal)
    print(json.dumps(dict(status=seal['status'], keys=len(keys), cores=len(cores))), flush=True)


def load_role(inputs, spec, role):
    import pyarrow.parquet as pq

    name, pin = spec['ref'], spec['sha256']
    path = checked(mounted(inputs, name, SEAL), pin)
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['role'] != role or seal['ppm'] != PPM
            or seal['rdkit'] != '2026.03.3' or seal['models_trained'] != 0 or seal['competition_submission']
            or seal['train_sha256'] != TRAIN_SHA or seal['outputs'] != spec['outputs']
            or seal['external_exclusion'] != spec['external_exclusion']):
        raise ValueError('Require the immutable role-specific non-H measurement package')
    queries_count, structs_count, same_channel_scans, same_channel_ids = ROLE_COUNTS[role]
    struct_cols = ['structure_index', 'molecule_id', 'split', 'split_group', 'neutral_formula', 'neutral_exact_mass_da']
    query_cols = ['structure_index', 'molecule_id', 'split', 'parquet_row', 'spectrum_id', 'scan_origin',
                  'acquisition_source', 'instrument_type', 'adduct', 'precursor_mz', 'wrong_spectrum_parquet_row']
    structures, queries = [pq.read_table(checked(path.with_name(file), seal['outputs'][file]['sha256']),
                                       columns=cols).to_pylist()
                           for file, cols in ((STRUCTURES, struct_cols), (QUERIES, query_cols))]
    if (len(queries), len(structures)) != (queries_count, structs_count) or any(
            row['split'] != role or row['structure_index'] != i for i, row in enumerate(structures)):
        raise ValueError('The physical role structure or scan count changed')
    if len({row['parquet_row'] for row in queries}) != queries_count or any(row['split'] != role for row in queries):
        raise ValueError('The measured role or unique Parquet rows do not match')
    groups = defaultdict(list)
    for row in queries:
        if (row['acquisition_source'], row['instrument_type'], row['adduct']) != (SOURCE, INSTRUMENT, ADDUCT):
            continue
        positive = structures[row['structure_index']]
        mz = row['precursor_mz']
        if (row['molecule_id'] != positive['molecule_id'] or row['scan_origin'] != 'july'
                or not isfinite(mz) or mz <= 0 or abs(mz - ION_SHIFT - positive['neutral_exact_mass_da']) > mz * PPM * 1e-6):
            raise ValueError('A dehydration scan is outside the frozen native channel or measured mass window')
        groups[row['molecule_id']].append(row)
    if (sum(map(len, groups.values())), len(groups)) != (same_channel_scans, same_channel_ids):
        raise ValueError('The independent dehydration measurement census changed')
    return seal, structures, groups


def candidate_window(stores, query, positive, role, decode, keys, cores):
    from bisect import bisect_right
    from rdkit import Chem

    mz = query['precursor_mz']
    center, tol = mz - ION_SHIFT, mz * PPM * 1e-6
    lo, hi = center - tol, center + tol
    spans, stops = [], [0]
    for tier, (masses, _, _) in stores.items():
        a, b = int(masses.searchsorted(lo)), int(masses.searchsorted(hi, side='right'))
        spans.append((tier, a))
        stops.append(stops[-1] + b - a)
    total = stops[-1]
    rng = Random(int.from_bytes(stable('draw', role, query['molecule_id']), 'big'))
    draws = rng.sample(range(total), min(MAX_DRAW, total))
    matches, stats = {}, Counter(index_rows=total, sampled_rows=0, same_formula=0)
    for offset in draws:
        index = bisect_right(stops, offset) - 1
        tier, start = spans[index]
        ordinal = start + offset - stops[index]
        masses, pointers, smiles = stores[tier]
        a, b = int(pointers[ordinal]), int(pointers[ordinal + 1])
        if not (0 <= a < b <= len(smiles) and lo <= masses[ordinal] <= hi):
            raise ValueError(f'Unaligned physical PubChem row: {tier}/{ordinal}')
        stats['sampled_rows'] += 1
        literal = smiles[a:b].tobytes().decode('ascii')
        try:
            raw = Chem.MolFromSmiles(literal)
            raw_cores = generic_cores(raw) if raw is not None else ()
        except (ValueError, RuntimeError):
            raw_cores = ()
        if any(sha256(core.encode()).hexdigest() in cores for core in raw_cores):
            stats['protected'] += 1
            continue
        info = decode(literal)
        if info is None:
            stats['outside_chemistry'] += 1
            continue
        key, aliases, scaffolds, formula, mass, _, _, partition = info
        if not lo <= mass <= hi:
            stats['rdkit_outside_window'] += 1
            continue
        if scaffolds & cores or any(sha256(alias.encode()).hexdigest() in keys for alias in aliases):
            stats['protected'] += 1
            continue
        if partition != {ROLE_BIT[role]}:
            stats['other_or_mixed_role'] += 1
            continue
        if key in matches:
            stats['duplicate_identity'] += 1
            continue
        matches[key] = (tier, ordinal, literal, info)
        if formula == positive['neutral_formula']:
            stats['same_formula'] += 1
            if stats['same_formula'] == max(WIDTHS) - 1:
                break
    stats.update(distinct=len(matches), mass_only=len(matches) - stats['same_formula'])
    stop = 'enough_same_formula' if stats['same_formula'] == max(WIDTHS) - 1 else (
        'window_exhausted' if stats['sampled_rows'] == total else 'draw_cap')
    return center, tol, stats, matches, stop


def width(inputs, out, role, spec, guard_pin):
    from statistics import median
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import DataStructs, RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected metric RDKit for candidate identity')
    RDLogger.DisableLog('rdApp.*')
    started = monotonic()
    guard_path = mounted(inputs, GUARD_REF, GUARD_SEAL)
    seal = json.loads(checked(guard_path, guard_pin).read_bytes())
    if (seal['status'] != 'sealed' or seal['inventory_sha256'] != INVENTORY_SEAL
            or seal['exposure'] != spec['external_exclusion'] or seal['legacy'] != spec['legacy']
            or seal['head'] != spec['head'] or seal['output']['name'] != GUARD_TAGS):
        raise ValueError('Exclusion tags are not from the fixed protected rosters')
    tags = json.loads(checked(guard_path.with_name(GUARD_TAGS), seal['output']['sha256']).read_bytes())
    keys, cores = set(tags['keys']), set(tags['cores'])
    if (len(keys), len(cores)) != (seal['keys'], seal['cores']):
        raise ValueError('The hashed guard coverage differs')
    _, structures, groups = load_role(inputs, spec, role)
    stores, catalogue = catalog_arrays(inputs)
    decoder = public_description()
    selected = sorted(groups, key=lambda mid: stable('selected', role, mid))[:CAPS[role]]
    out.mkdir(parents=True, exist_ok=True)
    rows, physical = [], []
    for mid in selected:
        scans = groups[mid]
        middle = median(row['precursor_mz'] for row in scans)
        query = min(scans, key=lambda row: (abs(row['precursor_mz'] - middle), stable('scan', row['spectrum_id'])))
        positive = structures[query['structure_index']]
        center, tol, stats, matches, stop = candidate_window(stores, query, positive, role, decoder, keys, cores)
        order = sorted(matches, key=lambda key: stable('deck', mid, key))
        same = [key for key in order if matches[key][3][3] == positive['neutral_formula']]
        mass_deck = set(order[:max(WIDTHS) - 1])
        same_deck = set(same[:max(WIDTHS) - 1])
        for key in sorted(mass_deck | same_deck):
            tier, ordinal, literal, info = matches[key]
            _, _, _, formula, exact, canonical, fingerprint, _ = info
            physical.append(dict(molecule_id=mid, official_identity=key, tier=tier, source_row=ordinal,
                                 physical_smiles=literal, canonical_smiles=canonical, formula=formula, neutral_da=exact,
                                 morgan_r2_1024=DataStructs.BitVectToBinaryText(fingerprint),
                                 mass_deck=key in mass_deck, same_formula_deck=key in same_deck))
        rows.append(dict(molecule_id=mid, split_group=positive['split_group'], spectrum_id=query['spectrum_id'],
                         parquet_row=query['parquet_row'], precursor_mz=query['precursor_mz'], center=center, tolerance=tol,
                         scans=len(scans), paired_wrong_scans=sum(row['wrong_spectrum_parquet_row'] is not None for row in scans),
                         selected_scan_has_wrong=query['wrong_spectrum_parquet_row'] is not None, stop=stop, **stats))
        if len(rows) % 8 == 0:
            print(json.dumps(dict(role=role, complete=len(rows), wide=sum(r['same_formula'] >= 63 for r in rows))), flush=True)
    schema = pa.schema([('molecule_id', pa.string()), ('official_identity', pa.string()), ('tier', pa.string()),
                        ('source_row', pa.int64()), ('physical_smiles', pa.string()), ('canonical_smiles', pa.string()),
                        ('formula', pa.string()), ('neutral_da', pa.float64()), ('morgan_r2_1024', pa.binary(128)),
                        ('mass_deck', pa.bool_()), ('same_formula_deck', pa.bool_())])
    pq.write_table(pa.Table.from_pylist(physical, schema=schema), out / NEGATIVES, compression='zstd')
    write_json(out / WINDOWS, rows)
    report = dict(status='sealed', role=role, measured_ref=spec['ref'], measured_sha256=spec['sha256'],
                  guard_ref=GUARD_REF, guard_sha256=guard_pin, catalogue=CATALOG, catalogue_arrays=catalogue,
                  adduct=ADDUCT, source=SOURCE, instrument=INSTRUMENT, ppm=PPM, raw_draw_limit=MAX_DRAW,
                  model_requests=0, competition_submission=False, queries=len(rows), measured_identities=len(groups),
                  measured_scans=sum(map(len, groups.values())), chosen_scans_with_wrong=sum(r['selected_scan_has_wrong'] for r in rows),
                  chosen_identities_with_wrong=sum(bool(r['paired_wrong_scans']) for r in rows),
                  stops=Counter(r['stop'] for r in rows), candidate_rows=len(physical),
                  width_including_known_positive={str(k): dict(mass=sum(r['distinct'] >= k - 1 for r in rows),
                                      same_formula=sum(r['same_formula'] >= k - 1 for r in rows),
                                      same_formula_with_wrong=sum(r['same_formula'] >= k - 1 and bool(r['paired_wrong_scans'])
                                                                  for r in rows)) for k in WIDTHS},
                  outputs={file: pin_file(out / file) for file in (WINDOWS, NEGATIVES)},
                  elapsed_s=round(monotonic() - started, 3))
    write_json(out / WIDTH_SEAL, report)
    print(json.dumps(dict(role=role, widths=report['width_including_known_positive'], elapsed_s=report['elapsed_s'])), flush=True)


def build(stage, out, isolation_source, guard_pin=None):
    studies = json.loads((REFERENCES / '075-native-objective-nonh-2026-11-29.json').read_bytes())
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: globals()[name] for name in (
        'GUARD_REF', 'GUARD_SEAL', 'GUARD_TAGS', 'WIDTH_SEAL', 'WINDOWS', 'NEGATIVES', 'ADDUCT', 'SHUFFLE',
        'ROLE_BIT', 'CAPS', 'ROLE_COUNTS', 'MAX_DRAW', 'WIDTHS')}
    constants.update({name: getattr(native, name) for name in (
        'INVENTORY', 'INVENTORY_SEAL', 'TRAIN_SHA', 'FILES', 'RIKEN', 'SOURCE', 'INSTRUMENT', 'STRUCTURES',
        'QUERIES', 'SEAL', 'PPM', 'LEGACY_SEAL', 'LEGACY_STRUCTURES')})
    constants.update({name: getattr(broad, name) for name in ('CATALOG', 'CATALOG_MANIFEST', 'CATALOG_PIN', 'CATALOG_TIERS')})
    constants.update(PILOT=24576, ION_SHIFT=run_path(str(HERE / 'e180_precursor_transfer.py'))['SHIFTS'][ADDUCT])
    helpers = functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked'))
    chemistry = functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',))
    datasets = [common['WHEEL'] + '/1']
    if stage == 'guard':
        if guard_pin is not None:
            raise ValueError('Guard stage produces the reusable exclusion seal')
        roster = json.loads((REFERENCES / '075-native-head-training-roster-2026-11-29.json').read_bytes())
        archive = isolation_source.read_bytes()
        if roster['status'] != 'VERIFIED' or sha256(archive).hexdigest() != roster['packages']['labels']['runtime_sha']:
            raise ValueError('Expected exact pinned roster exclusion inputs')
        profiles = ast.literal_eval(ast.parse(archive).body[-1].value.args[2])
        measured = studies['data']['train']['seal']
        scopes = dict(profiles=profiles, exposure=measured['external_exclusion'], legacy=measured['july_native_input'],
                      head=measured['protected_head'])
        if any(studies['data']['validation']['seal'][key] != measured[key]
               for key in ('external_exclusion', 'july_native_input', 'protected_head')):
            raise ValueError('The two frozen measurement roles disagree on protected data')
        methods = (functions(HERE / 'native_head_training_roster.py', ('exclusions',)),
                   functions(HERE / 'native_head_training_references.py', ('chemistry_description',)),
                   functions(HERE / 'candidate_objective_native_pairs.py', ('protected_roster',)),
                   functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                   functions(Path(__file__), ('write_json', 'pin_file', 'guard')))
        call = f'guard(inputs, out, {scopes!r})'
        mounts = [native.INVENTORY, scopes['legacy']['ref'], scopes['head']['ref'], native.RIKEN[0],
                  *(v[0] for v in profiles.values() if v[0])]
        outputs = [GUARD_SEAL, GUARD_TAGS]
    else:
        if not guard_pin or len(guard_pin) != 64 or any(c not in '0123456789abcdef' for c in guard_pin):
            raise ValueError('Width roles require the actual guard seal digest')
        role = studies['data'][stage]
        source = role['seal']
        spec = dict(ref=role['ref'], sha256=role['sha256'], outputs=source['outputs'], legacy=source['july_native_input'],
                    head=source['protected_head'], external_exclusion=source['external_exclusion'])
        if spec['ref'] != f'jiyujia/{native.SLUG}-{stage}/1':
            raise ValueError('Expected exact native role measurement version')
        methods = (functions(Path(broad.__file__), ('catalog_arrays', 'public_description', 'stable')),
                   functions(HERE / 'cr1_official_train_inventory.py', ('nature',)),
                   functions(Path(__file__), ('write_json', 'pin_file', 'load_role', 'candidate_window', 'width')))
        call = f'width(inputs, out, {stage!r}, {spec!r}, {guard_pin!r})'
        mounts = [spec['ref'], GUARD_REF]
        datasets.insert(0, broad.CATALOG)
        outputs = [WIDTH_SEAL, WINDOWS, NEGATIVES]
    header = ('import base64,csv,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO\n'
              'from math import isfinite\nfrom pathlib import Path\nfrom random import Random\nfrom time import monotonic\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], *(f'{key}={value!r}' for key, value in constants.items()),
                          helpers, chemistry, *methods, call, ''))
    slug = f'{SLUG}-{stage}'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=list(dict.fromkeys(mounts)), dataset_sources=datasets, docker_image=common['IMAGE'])
    metadata_raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(metadata_raw)
    return dict(ref=metadata['id'] + '/1', outputs=outputs, kernel_sources=metadata['kernel_sources'],
                dataset_sources=datasets, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(metadata_raw.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('guard', *CAPS))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--isolation-source', type=Path,
                        default=Path('/private/tmp/enveda-native-head-training-roster-1129fresh/labels/run.py'))
    parser.add_argument('--guard-pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
