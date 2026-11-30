"""Seal role-isolated native non-protonated spectra and complete mass-window candidate decks."""

import argparse
import ast
from bisect import bisect_left, bisect_right
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from native_head_training_roster import COMPETITION, FILES, INVENTORY, INVENTORY_SEAL, RIKEN, TRAIN_SHA
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-native-objective-nonh'
STRUCTURES = 'native_objective_nonh_structures.parquet'
QUERIES = 'native_objective_nonh_queries.parquet'
SEAL = 'native_objective_nonh_pairs_seal.json'
H_STRUCTURE = 'candidate_objective_native_structures.parquet'
H_SEAL = 'candidate_objective_native_pairs_seal.json'
LEGACY_STRUCTURES = 'native_decoy_pool.parquet'
LEGACY_SPECTRA = 'native_training_spectra.parquet'
LEGACY_SEAL = 'native_training_inventory.json'
ROLES = ('train', 'validation')
SEED = 'candidate-objective-native-nonh/2026-11-29/v1/'
SOURCE = 'enveda-180'
INSTRUMENT = 'timsTOF'
WATER_DONORS = ('gnps', 'pluskal_ms2')
WATER_IONS = ('[M-H2O+H]+', '[M-2H2O+H]+')
PPM = 10
NATIVE = ('adduct', 'instrument_type', 'collision_energy_ev', 'precursor_mz', 'ms2_mzs',
          'ms2_normalized_intensities')


def read_rosters(inputs, h_sources, legacy, head, profiles):
    import pyarrow.parquet as pq

    inv_path = checked(mounted(inputs, INVENTORY, 'cr1_official_train_inventory.json'), INVENTORY_SEAL)
    inv = json.loads(inv_path.read_bytes())
    if (inv['status'] != 'measured' or inv['rdkit'] != '2026.03.3' or inv['training_sha256'] != TRAIN_SHA
            or set(inv['files']) != set(FILES)):
        raise ValueError('The official CR1 inventory seal changed')
    official, observations = (pq.read_table(checked(inv_path.with_name(name), inv['files'][name])).to_pylist()
                              for name in FILES)
    if (len(official), len(observations)) != (23735, 83937):
        raise ValueError('The official CR1 inventory counts changed')
    by_mid = {row['molecule_id']: row for row in official}
    roles = {}
    for role, spec in h_sources.items():
        path = checked(mounted(inputs, spec['ref'], H_SEAL), spec['seal_sha256'])
        seal = json.loads(path.read_bytes())
        if (seal['status'] != 'sealed' or seal['role'] != role or seal['rdkit'] != inv['rdkit']
                or seal['inventory_ref'] != INVENTORY or seal['inventory_seal_sha256'] != INVENTORY_SEAL
                or seal['train_sha256'] != TRAIN_SHA or seal['protected_head'] != head
                or seal['channel'] != [SOURCE, INSTRUMENT, '[M+H]+']
                or seal['competition_submission'] is not False or seal['models_trained'] != 0):
            raise ValueError(f'The exact parent H+ {role} input does not bind the original CR1/H+ scope')
        file = seal['outputs'][H_STRUCTURE]
        parent_path = checked(path.with_name(H_STRUCTURE), file['sha256'])
        if parent_path.stat().st_size != file['bytes']:
            raise ValueError('The parent H+ sealed structure deck size changed')
        rows = pq.read_table(parent_path).to_pylist()
        if len(rows) != seal['cohorts'][role]['candidate_structures']:
            raise ValueError('Parent H+ structure deck does not match its sealed census')
        mids = set()
        key_fields = ('molecule_id', 'split', 'split_group', 'smiles', 'official_identity', 'neutral_formula',
                      'neutral_exact_mass_da', 'morgan_r2_1024')
        for i, row in enumerate(rows):
            mid = row['molecule_id']
            original = by_mid[mid]
            if (row['structure_index'] != i or row['split'] != role or mid in mids
                    or any(row[field] != original[field] for field in key_fields)):
                raise ValueError('A parent H+ structure does not resolve to its original official component')
            mids.add(mid)
        roles[role] = mids
    if roles['train'] & roles['validation']:
        raise ValueError('The original two H+ decks overlap')
    legacy_path = checked(mounted(inputs, legacy['ref'], LEGACY_SEAL), legacy['seal_sha256'])
    legacy_seal = json.loads(legacy_path.read_bytes())
    if (legacy_seal['status'] != 'inventoried' or legacy_seal['official_rdkit'] != inv['rdkit']
            or legacy_seal['source_hashes']['train'] != TRAIN_SHA
            or legacy_seal['source_hashes']['e18057'] != profiles['e18057'][2]
            or legacy_seal['evaluation_panel_identity_counts']['E18057'] != 57
            or any(legacy_seal['output_asset_exclusion_audit']['E18057'].values())):
        raise ValueError('The prior native panels cannot attest E18057 exclusion')
    legacy_rows, legacy_scans = (pq.read_table(checked(legacy_path.with_name(name),
                                                        legacy_seal['file_hashes'][name])).to_pylist()
                               for name in (LEGACY_STRUCTURES, LEGACY_SPECTRA))
    if len(legacy_rows) != 2205 or len(legacy_scans) != legacy_seal['eligible_native_spectra']:
        raise ValueError('The audited July native inventory counts changed')
    return inv, official, observations, roles, legacy_rows, legacy_scans


def component_bank(official, legacy_rows, parent_roles, denied_keys, denied_cores, describe, molecular):
    from rdkit import Chem, DataStructs

    @lru_cache(maxsize=32768)
    def hashes(core):
        mol = Chem.MolFromSmiles(core)
        if mol is None:
            raise ValueError('An original generic core could not be reconstructed')
        return {sha256(s.encode()).hexdigest() for s in {core} | generic_cores(mol)}

    indexed = {'official': {}, 'july': {}}
    members = []
    for origin, rows in (('official', official), ('july', legacy_rows)):
        for original in rows:
            mid = original['molecule_id']
            raw = {original['official_identity'], *original['raw_connectivities']}
            cores = set().union(*(hashes(c) for c in original['generic_scaffolds']))
            row = dict(original)
            if origin == 'july':
                item, info = molecular(row['smiles']), describe(row['smiles'])
                if (item is None or info is None or item[0] != info[0] or item[0][0] != row['official_identity']
                        or item[3] != row['neutral_formula'] or abs(item[4] - row['neutral_exact_mass_da']) > 1e-7):
                    continue
                _, alias, scaffold_variants = info
                raw.add(alias)
                cores.update(sha256(s.encode()).hexdigest() for s in scaffold_variants)
                row.update(smiles=item[5], neutral_exact_mass_da=item[4], morgan_r2_1024=DataStructs.BitVectToBinaryText(item[6]))
            if mid in indexed[origin] or row['split'] not in ROLES or len(row['morgan_r2_1024']) != 128:
                raise ValueError('Invalid identity, role, or 1024-bit layout in a frozen source')
            indexed[origin][mid] = len(members)
            members.append((origin, row, raw, cores))

    links = list(range(len(members)))

    def root(i):
        while links[i] != i:
            links[i] = links[links[i]]
            i = links[i]
        return i

    owner = {}
    for i, (origin, row, raw, cores) in enumerate(members):
        for kind, values in (('key', raw), ('scaffold', cores), (origin + '_component', (row['split_group'],))):
            for value in sorted(values):
                a, b = root(i), root(owner.setdefault((kind, value), i))
                if a != b:
                    links[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for i in range(len(members)):
        groups[root(i)].append(i)

    selected, denied, closures = [], Counter(), {}
    for group in groups.values():
        official_roles = {members[i][1]['split'] for i in group if members[i][0] == 'official'}
        legacy_roles = {members[i][1]['split'] for i in group if members[i][0] == 'july'}
        inherited = official_roles or legacy_roles
        if any(members[i][2] & denied_keys or members[i][3] & denied_cores for i in group):
            denied['evaluation_quarantine_components'] += 1
            continue
        if len(inherited) != 1:
            denied['cross_role_component_quarantine'] += 1
            continue
        role, = inherited
        for i in group:
            origin, row, _, _ = members[i]
            if origin == 'official' and row['molecule_id'] in parent_roles['validation' if role == 'train' else 'train']:
                raise ValueError('A retained non-H component overlaps the other parent H+ role')
        component = min((members[i][0], members[i][1]['molecule_id']) for i in group)
        stamp = sha256((SEED + '/'.join(component)).encode()).hexdigest()[:20]
        for i in group:
            closures[i] = role, stamp
            selected.append(i)

    chemistry = defaultdict(list)
    for i in selected:
        chemistry[members[i][1]['official_identity']].append(i)
    rows, lookup = [], {}
    for key, aliases in sorted(chemistry.items()):
        representations = {(members[i][1]['neutral_formula'], round(members[i][1]['neutral_exact_mass_da'], 6))
                           for i in aliases}
        if len(representations) != 1:
            denied['identities_with_conflicting_formula_or_mass'] += 1
            continue
        if len({closures[i] for i in aliases}) != 1:
            raise ValueError('Canonical connectivity crossed a joint scaffold/alias component')
        i = min(aliases, key=lambda j: (members[j][0] != 'official', members[j][1]['molecule_id']))
        record = members[i][1]
        role, component = closures[i]
        keep = dict(molecule_id=sha256((SEED + key).encode()).hexdigest()[:24], split=role, split_group=component,
                    source_kind=members[i][0], **{name: record[name] for name in ('smiles', 'official_identity',
                        'neutral_formula', 'neutral_exact_mass_da', 'morgan_r2_1024')})
        rows.append(keep)
        for alias in aliases:
            lookup[alias] = len(rows) - 1
    source_index = {source: {mid: lookup[i] for mid, i in source_rows.items() if i in lookup}
                    for source, source_rows in indexed.items()}
    overlaps = {}
    for role in ROLES:
        cross = 'validation' if role == 'train' else 'train'
        parent_members = {i for i, (origin, row, _, _) in enumerate(members)
                          if origin == 'official' and row['molecule_id'] in parent_roles[cross]}
        parent_keys = set().union(*(members[i][2] for i in parent_members))
        parent_cores = set().union(*(members[i][3] for i in parent_members))
        retained_members = [i for i in lookup if closures[i][0] == role]
        aliases = set().union(*(members[i][2] for i in retained_members))
        scaffolds = set().union(*(members[i][3] for i in retained_members))
        overlaps[role] = dict(other_parent_h_role=cross, parent_keys=len(parent_keys), parent_scaffolds=len(parent_cores),
                              shared_keys=len(aliases & parent_keys), shared_scaffolds=len(scaffolds & parent_cores),
                              external_keys=len(aliases & denied_keys), external_scaffolds=len(scaffolds & denied_cores))
        if any(overlaps[role][name] for name in ('shared_keys', 'shared_scaffolds', 'external_keys', 'external_scaffolds')):
            raise ValueError('A role violated the exact H+ or exclusion scaffold closure')
    return rows, source_index, dict(source_structures=len(members), joint_components=len(groups),
                                    removal_counts=dict(denied), parent_h_overlap=overlaps)


def compatible_decks(mz, ion, i, bank, mass_indices, masses):
    center, tolerance = mz - SHIFTS[ion], mz * PPM * 1e-6
    a = bisect_left(masses, center - tolerance - 1e-9)
    b = bisect_right(masses, center + tolerance + 1e-9)
    same, different = [], []
    formula = bank[i]['neutral_formula']
    for j in mass_indices[a:b]:
        candidate = bank[j]
        if j == i or abs(candidate['neutral_exact_mass_da'] - center) > tolerance:
            continue
        (same if candidate['neutral_formula'] == formula else different).append(j)
    return same, different


def pair_donors(queries, bank, signatures):
    by_channel = defaultdict(list)
    for row in queries:
        ce = energy_key(row['collision_energy_ev'])
        by_channel[row['acquisition_source'], row['scan_origin'], row['adduct'], row['instrument_type'], ce].append(row)
    for runs in by_channel.values():
        order = sorted(runs, key=lambda r: (r['precursor_mz'], r['parquet_row']))
        masses = [r['precursor_mz'] for r in order]
        for q in order:
            mz = q['precursor_mz']
            span = mz * PPM * 1e-6
            a, b = bisect_left(masses, mz - span), bisect_right(masses, mz + span)
            q_index, key = q['structure_index'], q['parquet_row']
            donor = min((r for r in order[a:b]
                         if r['structure_index'] != q_index
                         and bank[r['structure_index']]['split_group'] != bank[q_index]['split_group']
                         and signatures[r['parquet_row']] != signatures[key]),
                        key=lambda r: (abs(r['precursor_mz'] - mz), r['parquet_row']), default=None)
            q['wrong_spectrum_parquet_row'] = donor['parquet_row'] if donor else None


def energy_key(values):
    entries = values if isinstance(values, (tuple, list)) else (values,)
    return tuple(float(v) for v in entries if isinstance(v, (float, int)) and isfinite(v))


def prepare(inputs, out, h_sources, legacy, head, profiles, role):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    start = monotonic()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Use the competition RDKit release')
    RDLogger.DisableLog('rdApp.*')
    inv, official, observations, parent_roles, legacy_rows, legacy_scans = read_rosters(
        inputs, h_sources, legacy, head, profiles)
    chemistry = chemistry_description()
    identify = identity_function()
    denied_keys, denied_cores, external = exclusions(inputs, profiles, identify)
    for row in protected_roster(inputs, head):
        item = chemistry(row['truth_smiles'])
        expected = row['official_identity'][0], tuple(tuple(t) for t in row['official_identity'][1])
        if item is None or item[0] != expected:
            raise ValueError('A protected Main identity changed')
        key, alias, cores = item
        denied_keys.update((key[0], alias))
        denied_cores.update(sha256(s.encode()).hexdigest() for s in cores)
    bank, index, isolation = component_bank(official, legacy_rows, parent_roles, denied_keys, denied_cores,
                                            chemistry, nature())
    remap = {i: j for j, i in enumerate(i for i, row in enumerate(bank) if row['split'] == role)}
    role_bank = [dict(bank[i], structure_index=j) for i, j in remap.items()]
    if not role_bank:
        raise ValueError('The requested non-H role has no retained candidate bank')
    mass_indices = sorted(range(len(role_bank)), key=lambda i: (role_bank[i]['neutral_exact_mass_da'], i))
    masses = [role_bank[i]['neutral_exact_mass_da'] for i in mass_indices]
    official_index = {r['molecule_id']: r for r in official}
    wanted = {r['parquet_row']: r for r in observations
              if r['molecule_id'] in index['official'] and r['adduct'] in SHIFTS
              and ((r['source'], r['instrument']) == (SOURCE, INSTRUMENT)
                   or (r['source'] in WATER_DONORS and r['instrument'] == 'Orbitrap' and r['adduct'] in WATER_IONS))}
    path = checked(mounted(inputs, COMPETITION, 'train.parquet'), TRAIN_SHA)
    train = pq.ParquetFile(path)
    if train.metadata.num_rows != inv['training_rows']:
        raise ValueError('The sealed official Parquet row offsets changed')
    source_rows = read_spectra(train, set(wanted), ['normalized_smiles', 'inchikey14', 'ingest_lib',
                                                   'ionization_mode', *NATIVE]) if wanted else {}
    rejected, origin_counts = defaultdict(Counter), Counter()
    queries, signatures, other_signatures = [], {}, set()
    present, exact_seen = set(), set()

    def consume(raw, global_index, offset, origin, acquisition):
        ion, mz = raw['adduct'], float(raw['precursor_mz'])
        cohort = acquisition, origin, raw['instrument_type'], ion
        stats = rejected[cohort] if global_index in remap else Counter()
        stats['selected_rows'] += 1
        entry = bank[global_index]
        if not isfinite(mz) or mz <= 0 or abs(mz - SHIFTS[ion] - entry['neutral_exact_mass_da']) > mz * PPM * 1e-6:
            stats['truth_outside_native_window'] += 1
            return
        x, y = (np.asarray(raw[k], dtype='<f8') for k in ('ms2_mzs', 'ms2_normalized_intensities'))
        if (x.ndim != 1 or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all()
                or np.count_nonzero((x > 0) & (y > 0)) < 4):
            stats['unusable_native_peaks'] += 1
            return
        xs = np.lexsort((y, x))
        peak_hash = sha256(np.array([x.size], dtype='<i8').tobytes() + x[xs].tobytes() + y[xs].tobytes()).digest()
        present.add((global_index, acquisition, raw['instrument_type'], ion))
        if global_index not in remap:
            other_signatures.add(peak_hash)
            return
        i = remap[global_index]
        scan = i, cohort, mz, energy_key(raw['collision_energy_ev']), peak_hash
        if scan in exact_seen:
            stats['exact_replicate_rows'] += 1
            return
        exact_seen.add(scan)
        same, different = compatible_decks(mz, ion, i, role_bank, mass_indices, masses)
        signatures[offset] = peak_hash
        queries.append(dict(structure_index=i, molecule_id=entry['molecule_id'], split=role, parquet_row=offset,
                            spectrum_id=sha256(f'{origin}/{offset}/{SEED}'.encode()).hexdigest()[:24],
                            scan_origin=origin, acquisition_source=acquisition,
                            same_formula_negatives=same, mass_only_negatives=different,
                            negative_pool_size=len(same)+len(different), wrong_spectrum_parquet_row=None,
                            **{key: raw[key] for key in NATIVE}))

    for offset, manifest in sorted(wanted.items()):
        mid = manifest['molecule_id']
        record = source_rows[offset]
        original = official_index[mid]
        if (identify(record['normalized_smiles']) != identify(original['smiles'])
                or record['inchikey14'] not in original['raw_connectivities']
                or any(record[a] != manifest[b] for a, b in (('ingest_lib', 'source'), ('instrument_type', 'instrument'),
                                                             ('adduct', 'adduct')))
                or record['precursor_mz'] != manifest['precursor_mz']):
            raise ValueError('A pinned official measured row did not bind its identity and measurement channel')
        mode = str(record['ionization_mode']).casefold()
        if {'positive': '+', 'negative': '-', 'pos': '+', 'neg': '-', '+': '+', '-': '-'}.get(mode) != record['adduct'][-1]:
            raise ValueError('Measured ionization polarity differs from the pinned native ion')
        consume(record, index['official'][mid], offset, 'official', record['ingest_lib'])

    # The independently measured July asset supplies native ions missing from official rows.
    official_present = set(present)
    for j, raw in enumerate(legacy_scans):
        source_index = index['july'].get(raw['molecule_id'])
        ion = raw['adduct']
        if source_index is None or ion not in SHIFTS:
            continue
        if (source_index, SOURCE, INSTRUMENT, ion) in official_present:
            if source_index in remap:
                rejected[SOURCE, 'july', INSTRUMENT, ion]['july_rows_with_official_equivalent_channel'] += 1
            continue
        if raw['instrument_type'] != INSTRUMENT or raw['ionization_mode'] != ('positive' if ion.endswith('+') else 'negative'):
            raise ValueError('An eligible July scan differs from its recorded native channel')
        consume(raw, source_index, train.metadata.num_rows + j, 'july', SOURCE)

    safe = []
    for row in queries:
        if signatures[row['parquet_row']] in other_signatures:
            cohort = tuple(row[k] for k in ('acquisition_source', 'scan_origin', 'instrument_type', 'adduct'))
            rejected[cohort]['cross_role_exact_peak_rows_removed'] += 1
        else:
            safe.append(row)
    queries = safe

    if not queries:
        raise ValueError('This isolated non-H role has no measured query retained')
    if len({r['parquet_row'] for r in queries}) != len(queries):
        raise ValueError('Raw row namespaces are not unique')
    if role == 'validation':
        pair_donors(queries, role_bank, signatures)
    counts, all_counts, covered = defaultdict(Counter), defaultdict(Counter), defaultdict(set)
    for group, stats in rejected.items():
        counts[group].update(stats)
        all_counts[group[-1]].update(stats)
    for row in queries:
        cohort = tuple(row[k] for k in ('acquisition_source', 'scan_origin', 'instrument_type', 'adduct'))
        same, different = row['same_formula_negatives'], row['mass_only_negatives']
        n = len(same) + len(different)
        i = row['structure_index']
        bits = role_bank[i]['morgan_r2_1024']
        totals = dict(retained_rows=1, no_compatible_negatives=not n, same_formula_rows=bool(same), mass_only_rows=bool(different),
                      same_formula_negatives=len(same), mass_only_negatives=len(different), rows_ge_16_negatives=n >= 16,
                      rows_ge_64_negatives=n >= 64, wrong_spectrum_rows=row['wrong_spectrum_parquet_row'] is not None,
                      identical_positive_fp_negatives=sum(role_bank[j]['morgan_r2_1024'] == bits for j in (*same, *different)))
        counts[cohort].update(totals)
        all_counts[cohort[-1]].update(totals)
        origin_counts[row['scan_origin']] += 1
        for group in (cohort, cohort[-1]):
            covered[group, 'retained'].add(i)
            if n:
                covered[group, 'with_negative'].add(i)
    struct_fields = [
        ('structure_index', pa.int64()), ('molecule_id', pa.string()), ('split', pa.string()),
        ('split_group', pa.string()), ('smiles', pa.string()), ('official_identity', pa.string()),
        ('neutral_formula', pa.string()), ('neutral_exact_mass_da', pa.float64()),
        ('morgan_r2_1024', pa.binary(128)), ('source_kind', pa.string()),
    ]
    query_fields = [
        ('structure_index', pa.int64()), ('molecule_id', pa.string()), ('split', pa.string()),
        ('parquet_row', pa.int64()), ('spectrum_id', pa.string()), ('scan_origin', pa.string()),
        ('acquisition_source', pa.string()),
        ('same_formula_negatives', pa.list_(pa.int64())), ('mass_only_negatives', pa.list_(pa.int64())),
        ('negative_pool_size', pa.int64()), ('wrong_spectrum_parquet_row', pa.int64()),
        *(train.schema_arrow.field(name) for name in NATIVE),
    ]
    out.mkdir(parents=True, exist_ok=True)
    for name, data, fields in ((STRUCTURES, role_bank, struct_fields), (QUERIES, queries, query_fields)):
        pq.write_table(pa.Table.from_pylist(data, schema=pa.schema(fields)), out / name, compression='zstd')
    receipt = dict(status='sealed', role=role, ppm=PPM, competition_submission=False, models_trained=0,
                   instrument=INSTRUMENT, measured_instruments=[INSTRUMENT, 'Orbitrap'], supported_adducts=SHIFTS,
                   official_inventory_ref=INVENTORY,
                   official_inventory_seal_sha256=INVENTORY_SEAL, train_sha256=TRAIN_SHA, rdkit=rdBase.rdkitVersion,
                   parent_h_inputs=h_sources, july_native_input=legacy, protected_head=head, external_exclusion=external,
                   isolation=isolation, source_rows=dict(origin_counts), structures=len(role_bank), rows=len(queries),
                   coverage={ion: dict(all_counts[ion], retained_identities=len(covered[ion, 'retained']),
                                      identities_with_decoys=len(covered[ion, 'with_negative'])) for ion in sorted(SHIFTS)},
                   coverage_by_channel={'/'.join(group): dict(stats, retained_identities=len(covered[group, 'retained']),
                                        identities_with_decoys=len(covered[group, 'with_negative']))
                                        for group, stats in sorted(counts.items())},
                   outputs={name: dict(sha256=digest(out / name), bytes=(out / name).stat().st_size)
                            for name in (STRUCTURES, QUERIES)},
                   query_row_namespace='Official Parquet offset; July row offset plus official total row count.',
                   candidate_scope='Every distinct in-role CR1 or measured July identity inside the native neutral mass window; '
                                   'known positives are present and null decks retained. No public broad index negatives in this role.',
                   wrong_spectrum_scope='Different identity and scaffold component; same origin, source, native adduct and '
                                        'instrument with matching recorded CE tuple; measured precursor +/-10 ppm and distinct peak bytes.',
                   seconds=round(monotonic() - start, 3))
    (out / SEAL).write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(role=role, rows=len(queries), structures=len(role_bank), coverage=receipt['coverage'])), flush=True)


def build(out, isolation_source, role):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    parent = json.loads((REFERENCES / '075-native-candidate-objective-2026-11-29.json').read_bytes())
    h_sources = {r: {k: parent['input_seals'][r][k] for k in ('ref', 'seal_sha256')} for r in ROLES}
    if any(h_sources[r]['ref'] != f'jiyujia/enveda-075-native-candidate-objective-{r}/2' for r in ROLES):
        raise ValueError('The two exact original H+ role inputs are required')
    native = json.loads((REFERENCES / '075-e180-native-adduct-train-inventory-2026-11-28.json').read_bytes())
    if native['status'] != 'INVENTORIED' or native['job_status'] != 'COMPLETE':
        raise ValueError('The independent measured July inventory must be complete')
    legacy = dict(ref=native['job'], seal_sha256=native['result_sha256'])
    roster = json.loads((REFERENCES / '075-native-head-training-roster-2026-11-29.json').read_bytes())
    original = isolation_source.read_bytes()
    if roster['status'] != 'VERIFIED' or sha256(original).hexdigest() != roster['packages']['labels']['runtime_sha']:
        raise ValueError('Use the original role-isolation package with the exact external exclusion pins')
    entry = ast.parse(original).body[-1]
    if not isinstance(entry, ast.Expr) or not isinstance(entry.value, ast.Call) or entry.value.func.id != 'run':
        raise ValueError('The original roster entry contract changed')
    profiles = ast.literal_eval(entry.value.args[2])
    labeled = roster['verified']['labels']
    for name, (ref, file, pin, count, _, _) in profiles.items():
        saved = labeled['seal']['isolation'][name]
        if [ref, file, pin, count] != [saved[k] for k in ('ref', 'file', 'sha256', 'cases')]:
            raise ValueError(f'Historical exclusion seal changed for {name}')
    if profiles['e18057'][3] != 57:
        raise ValueError('All 57 E18057 labels must contribute to scope exclusion')
    head = dict(ref=labeled['ref'], seal_sha256=labeled['seal_sha256'], roster_sha256=labeled['seal']['roster_sha256'])
    shifts = run_path(str(HERE / 'e180_precursor_transfer.py'))['SHIFTS']
    constants = ('COMPETITION', 'FILES', 'INVENTORY', 'INVENTORY_SEAL', 'RIKEN', 'TRAIN_SHA', 'STRUCTURES',
                 'QUERIES', 'SEAL', 'H_STRUCTURE', 'H_SEAL', 'LEGACY_STRUCTURES', 'LEGACY_SPECTRA', 'LEGACY_SEAL',
                 'SOURCE', 'INSTRUMENT', 'WATER_DONORS', 'WATER_IONS', 'ROLES', 'SEED', 'PPM', 'NATIVE')
    header = ('import base64,csv,json,subprocess,sys,zlib\nfrom bisect import bisect_left,bisect_right\n'
              'from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
              'from hashlib import file_digest,sha256\nfrom io import BytesIO\nfrom math import isfinite\n'
              'from pathlib import Path\nfrom time import monotonic\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    body = '\n\n'.join((
        header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={globals()[name]!r}' for name in constants),
        f'SHIFTS={shifts!r}\nPILOT=24576',
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked', 'exclusions', 'read_spectra')),
        functions(HERE / 'native_head_training_references.py', ('chemistry_description',)),
        functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'cr1_official_train_inventory.py', ('nature',)),
        functions(HERE / 'candidate_objective_native_pairs.py', ('protected_roster',)),
        functions(Path(__file__), ('read_rosters', 'component_bank', 'compatible_decks', 'pair_donors', 'energy_key', 'prepare')),
        f'prepare(inputs,out,{h_sources!r},{legacy!r},{head!r},{profiles!r},{role!r})',
    ))
    slug = f'{SLUG}-{role}'
    compile(body, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(body)
    mounts = [INVENTORY, *(h['ref'] for h in h_sources.values()), legacy['ref'], head['ref'], RIKEN[0],
              *(p[0] for p in profiles.values() if p[0])]
    meta = dict(id='jiyujia/' + slug, title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                competition_sources=[COMPETITION], dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    encoded = json.dumps(meta, indent=2) + '\n'
    (out / 'kernel-metadata.json').write_text(encoded)
    return dict(ref=meta['id'] + '/1', role=role, runtime_sha256=sha256(body.encode()).hexdigest(),
                metadata_sha256=sha256(encoded.encode()).hexdigest(), mounts=mounts, outputs=[STRUCTURES, QUERIES, SEAL])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--role', choices=ROLES, required=True)
    cli.add_argument('--isolation-source', type=Path,
                     default=Path('/private/tmp/enveda-native-head-training-roster-1129fresh/labels/run.py'))
    print(json.dumps(build(**vars(cli.parse_args()))))
