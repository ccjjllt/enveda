"""Seal separate official-spectrum decks with sampled equal-mass PubChem negatives."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

from candidate_objective_native_pairs import (
    ADDUCT, INSTRUMENT, PPM, PROTON, QUERIES, SEAL, SLUG as INPUT_SLUG,
    SOURCE, STRUCTURES,
)
from native_head_training_roster import FILES, INVENTORY, INVENTORY_SEAL, RIKEN, TRAIN_SHA
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-native-broad-pool'
CATALOG = 'dmitriigluzdov/casmi26-pubchem-popularity-prior/13'
CATALOG_MANIFEST = 'MANIFEST_FP_V1.json'
CATALOG_PIN = '4fc9371aad09032f707508b6fe4d340b4c1c73dec6d85ff447ec31f2677160de'
CATALOG_TIERS = {
    'pc': ('casmi26-pubchem-tier', 105875489, 5520120062),
    'delta_pc': ('', 36303, 2320475),
    'growth_pc': ('', 11177, 559168),
}
CAPS = {'train': 512, 'validation': 256}
ROLE_BIT = {'train': 0, 'validation': 1}
SHUFFLE = 'native-broad-equal-mass/2026-11-29/v1'
RAW_SAMPLE = (512, 1024)
DECK_WIDTHS = {'hard64': 64, 'random64': 64, 'random256': 256, 'hybrid256': 256}
MASS_BANDS = (150, 250, 350, 450, 600, 800, 1000, 1250)
OUTPUTS = ('native_broad_pool_decks.parquet', 'native_broad_pool_structures.parquet')
PROOF = 'native_broad_pool_seal.json'


def stable(*items):
    return sha256(json.dumps((SHUFFLE, *items), separators=(',', ':')).encode()).digest()


def catalog_arrays(inputs):
    import numpy as np

    path = checked(mounted(inputs, CATALOG, CATALOG_MANIFEST), CATALOG_PIN)
    manifest = json.loads(path.read_bytes())
    if manifest['status'] != 'SEALED' or manifest['full_payload_hashes_verified'] is not True:
        raise ValueError('Expected the exact author PubChem payload manifest')
    stores, sources = {}, {}
    for tier, (folder, total, size) in CATALOG_TIERS.items():
        arrays = []
        for suffix in ('mass', 'off', 'smiles'):
            rel = Path(folder, f'{tier}_{suffix}.npy')
            metadata = manifest['files'][rel.as_posix()]
            member = path.parent / rel
            if member.stat().st_size != metadata['bytes']:
                raise ValueError(f'PubChem array byte count differs: {rel}')
            arrays.append(np.load(checked(member, metadata['sha256']), mmap_mode='r', allow_pickle=False))
            sources[rel.as_posix()] = metadata
        mass, off, smiles = arrays
        if ((mass.shape, off.shape, smiles.shape) != ((total,), (total + 1,), (size,))
                or (mass.dtype, off.dtype, smiles.dtype) != (np.dtype('float64'), np.dtype('int64'), np.dtype('uint8'))
                or off[0] != 0 or off[-1] != size):
            raise ValueError(f'PubChem tier array alignment differs: {tier}')
        stores[tier] = tuple(arrays)
    return stores, sources


def load_measured(inputs, ref, pin, role):
    import pyarrow.parquet as pq

    path = checked(mounted(inputs, ref, SEAL), pin)
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['role'] != role or seal['channel'] != [SOURCE, INSTRUMENT, ADDUCT]
            or seal['train_sha256'] != TRAIN_SHA or seal['inventory_ref'] != INVENTORY
            or seal['inventory_seal_sha256'] != INVENTORY_SEAL or seal['rdkit'] != '2026.03.3'
            or seal['ppm'] != PPM or seal['competition_submission'] is not False or seal['models_trained'] != 0
            or set(seal['outputs']) != {STRUCTURES, QUERIES}):
        raise ValueError('Physically separate exact measured spectrum role is required')
    tables = {}
    for name, proof in seal['outputs'].items():
        asset = checked(path.with_name(name), proof['sha256'])
        if asset.stat().st_size != proof['bytes']:
            raise ValueError(f'Role table size changed: {name}')
        tables[name] = pq.read_table(asset).to_pylist()
    structures = sorted(tables[STRUCTURES], key=lambda row: row['structure_index'])
    queries = tables[QUERIES]
    if (not structures or not queries
            or any(row['split'] != role or i != row['structure_index'] for i, row in enumerate(structures))
            or len({row['parquet_row'] for row in queries}) != len(queries)):
        raise ValueError('Mixed role or ambiguous source rows')
    for row in queries:
        i, mz = row['structure_index'], row['precursor_mz']
        if (row['split'] != role or row['adduct'] != ADDUCT or row['instrument_type'] != INSTRUMENT
                or not 0 <= i < len(structures) or row['molecule_id'] != structures[i]['molecule_id']
                or not isfinite(mz) or mz <= PROTON
                or abs(mz - structures[i]['neutral_exact_mass_da'] - PROTON) > mz * PPM * 1e-6):
            raise ValueError('Candidate deck source is outside its measured protonated window')
    return seal, structures, queries


def blocked_public(inputs, profiles, seal):
    import pyarrow.parquet as pq
    from rdkit import Chem

    @lru_cache(maxsize=32768)
    def expand(core):
        mol = Chem.MolFromSmiles(core)
        if mol is None:
            raise ValueError('Unparseable scaffold in sealed official inventory')
        return {sha256(s.encode()).hexdigest() for s in {core} | generic_cores(mol)}

    keys, cores, evidence = exclusions(inputs, profiles, identity_function())
    if evidence != seal['external_exclusion']:
        raise ValueError('Benchmark exclusion manifest does not bind the measured role')
    path = checked(mounted(inputs, INVENTORY, 'cr1_official_train_inventory.json'), INVENTORY_SEAL)
    inventory = json.loads(path.read_bytes())
    if (inventory['status'] != 'measured' or inventory['training_sha256'] != TRAIN_SHA
            or inventory['rdkit'] != seal['rdkit']):
        raise ValueError('Exact scoped official inventory is required for decoy isolation')
    rows = pq.read_table(checked(path.with_name(FILES[0]), inventory['files'][FILES[0]]),
                         columns=['official_identity', 'raw_connectivities', 'generic_scaffolds']).to_pylist()
    if len(rows) != 23735:
        raise ValueError('Frozen official identity population changed')
    for row in rows:
        keys.update((row['official_identity'], *row['raw_connectivities']))
        for core in row['generic_scaffolds']:
            cores.update(expand(core))
    return keys, cores, evidence


def choose_queries(queries, role):
    from bisect import bisect_right

    one, bands = {}, defaultdict(list)
    for row in sorted(queries, key=lambda row: stable('scan', row['parquet_row'])):
        one.setdefault(row['molecule_id'], row)
    for row in one.values():
        center = row['precursor_mz'] - PROTON
        bands[bisect_right(MASS_BANDS, center)].append(row)
    ordered = {band: sorted(rows, key=lambda row: stable(role, 'query', row['molecule_id']))
               for band, rows in bands.items()}
    chosen = []
    for i in range(max(map(len, ordered.values()))):
        for band, block in sorted(ordered.items()):
            if i < len(block):
                chosen.append((band, block[i]))
                if len(chosen) == CAPS[role]:
                    return chosen
    return chosen


def public_description():
    from rdkit import Chem

    # Match the frozen official Morgan representation and add the stricter scaffold aliases used for exclusions.
    describe = nature()

    @lru_cache(maxsize=16384)
    def decode(literal):
        info = describe(literal)
        if info is None or len(info[1]) != 14:
            return None
        (key, _), raw, cores, formula, mass, normalized, fp = info
        raw_mol = Chem.MolFromSmiles(literal)
        canonical = Chem.MolFromSmiles(normalized)
        if raw_mol is None or canonical is None:
            return None
        aliases = frozenset((key, raw))
        core_hashes = frozenset(sha256(s.encode()).hexdigest() for s in
                                (cores | generic_cores(raw_mol) | generic_cores(canonical)))
        bits = tuple(int.from_bytes(stable('role-key', k)[:1], 'big') & 1 for k in aliases)
        core_bits = tuple(int.from_bytes(stable('role-core', c)[:1], 'big') & 1 for c in core_hashes)
        partition = frozenset((*bits, *core_bits))
        return key, aliases, core_hashes, formula, mass, normalized, fp, partition

    return decode


def sample_window(stores, row, role, decode, keys, cores):
    from bisect import bisect_right

    mz = row['precursor_mz']
    center, tol = mz - PROTON, mz * PPM * 1e-6
    lo, hi = center - tol, center + tol
    spans, stops = [], [0]
    for tier, (mass, _, _) in stores.items():
        start, stop = int(mass.searchsorted(lo)), int(mass.searchsorted(hi, side='right'))
        spans.append((tier, start))
        stops.append(stops[-1] + stop - start)
    count = stops[-1]
    rng = Random(int.from_bytes(stable('index-window', row['parquet_row']), 'big'))
    ordinals = rng.sample(range(count), min(count, RAW_SAMPLE[-1]))
    accepted, stats = {}, Counter(index_window_rows=count)
    for j, offset in enumerate(ordinals):
        if j == RAW_SAMPLE[0] and len(accepted) >= max(DECK_WIDTHS.values()) - 1:
            break
        tier_index = bisect_right(stops, offset) - 1
        tier, start = spans[tier_index]
        source_row = start + offset - stops[tier_index]
        mass, off, encoded = stores[tier]
        index_mass, a, b = float(mass[source_row]), int(off[source_row]), int(off[source_row + 1])
        if not (lo <= index_mass <= hi and 0 <= a < b <= len(encoded)):
            raise ValueError(f'Malformed sampled PubChem row: {tier}/{source_row}')
        stats['sampled_rows'] += 1
        literal = encoded[a:b].tobytes().decode('ascii')
        info = decode(literal)
        if info is None:
            stats['outside_chemistry_scope'] += 1
            continue
        key, aliases, scaffolds, _, actual, _, _, partition = info
        if not isfinite(actual) or not lo <= actual <= hi:
            stats['rdkit_outside_window'] += 1
            continue
        if aliases & keys or scaffolds & cores:
            stats['protected_identity_or_scaffold'] += 1
            continue
        if partition != {ROLE_BIT[role]}:
            stats['other_or_mixed_partition'] += 1
            continue
        if key in accepted:
            stats['official_identity_duplicates'] += 1
            continue
        accepted[key] = (tier, source_row, info)
    stats['accepted_distinct'] = len(accepted)
    return center, accepted, stats


def choose_decks(accepted, positive, row_id):
    from rdkit import DataStructs

    keys = list(accepted)
    target = DataStructs.CreateFromBinaryText(positive['morgan_r2_1024'])
    fps = [accepted[key][2][6] for key in keys]
    similarities = dict(zip(keys, DataStructs.BulkTanimotoSimilarity(target, fps), strict=True))
    hard = sorted(keys, key=lambda key: (-similarities[key], stable('hard-tie', row_id, key)))[:63]
    random = sorted(keys, key=lambda key: stable('random-order', row_id, key))[:255]
    hard_keys = set(hard)
    hybrid = hard + sorted((key for key in keys if key not in hard_keys),
                           key=lambda key: stable('hybrid-rest', row_id, key))[:192]
    decks = dict(hard64=hard, random64=random[:63], random256=random, hybrid256=hybrid)
    return decks, similarities


def make_pool(inputs, out, role, ref, pin, profiles):
    from rdkit import DataStructs, RDLogger, rdBase
    import pyarrow as pa
    import pyarrow.parquet as pq

    started = monotonic()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected metric RDKit for candidate identity and fingerprints')
    RDLogger.DisableLog('rdApp.*')
    seal, structures, queries = load_measured(inputs, ref, pin, role)
    keys, cores, benchmark = blocked_public(inputs, profiles, seal)
    stores, catalog = catalog_arrays(inputs)
    decode = public_description()
    selected = choose_queries(queries, role)
    deck_rows, candidate_rows = [], []
    signature_rows, by_mass = {}, defaultdict(Counter)
    overall = Counter()
    for band, row in selected:
        positive = structures[row['structure_index']]
        offset = row['parquet_row']
        center, accepted, stats = sample_window(stores, row, role, decode, keys, cores)
        decks, sim = choose_decks(accepted, positive, offset)
        refs = {}
        for key in sorted(set().union(*decks.values())):
            tier, source_row, info = accepted[key]
            _, aliases, scaffolds, formula, exact, canonical, fp, _ = info
            signature = tier, source_row
            if signature not in signature_rows:
                i = signature_rows[signature] = len(candidate_rows)
                candidate_rows.append(dict(catalog_index=i, official_identity=key, source_tier=tier,
                                           source_row=source_row, canonical_smiles=canonical,
                                           neutral_formula=formula, neutral_exact_mass_da=exact,
                                           tie_key=stable('rank-tie', key).hex(),
                                           raw_connectivities=sorted(aliases), generic_scaffold_sha256=sorted(scaffolds),
                                           morgan_r2_1024=DataStructs.BitVectToBinaryText(fp)))
            refs[key] = signature_rows[signature]
        stats.update(queries=1, full64=len(decks['hard64']) == 63,
                     full256=len(decks['random256']) == 255, no_eligible=not accepted,
                     outside_main_tier_mass_range=not 150 <= center <= 1250,
                     positive_fingerprint_ties=sum(value == 1. for value in sim.values()),
                     accepted_same_formula=sum(hit[2][3] == positive['neutral_formula'] for hit in accepted.values()))
        overall.update(stats)
        by_mass[str(band)].update(stats)
        deck_rows.append(dict(parquet_row=offset, molecule_id=row['molecule_id'],
                              spectrum_id=row['spectrum_id'], precursor_mz=row['precursor_mz'],
                              wrong_spectrum_parquet_row=row['wrong_spectrum_parquet_row'],
                              positive_structure_index=row['structure_index'],
                              positive_tie_key=stable('rank-tie', positive['official_identity']).hex(),
                              accepted_distinct=len(accepted), index_window_rows=stats['index_window_rows'],
                              sampled_rows=stats['sampled_rows'], same_formula_count=stats['accepted_same_formula'],
                              positive_fingerprint_ties=stats['positive_fingerprint_ties'],
                              max_tanimoto=max(sim.values(), default=None),
                              **{name: [refs[key] for key in deck] for name, deck in decks.items()}))
        if len(deck_rows) % 64 == 0:
            print(json.dumps(dict(role=role, done=len(deck_rows), summary=overall)), flush=True)
    candidate_schema = pa.schema([
        ('catalog_index', pa.int64()), ('official_identity', pa.string()), ('source_tier', pa.string()),
        ('source_row', pa.int64()), ('canonical_smiles', pa.string()), ('neutral_formula', pa.string()),
        ('neutral_exact_mass_da', pa.float64()), ('tie_key', pa.string()), ('raw_connectivities', pa.list_(pa.string())),
        ('generic_scaffold_sha256', pa.list_(pa.string())), ('morgan_r2_1024', pa.binary(128)),
    ])
    deck_schema = pa.schema([
        ('parquet_row', pa.int64()), ('molecule_id', pa.string()), ('spectrum_id', pa.string()),
        ('precursor_mz', pa.float64()), ('wrong_spectrum_parquet_row', pa.int64()), ('positive_structure_index', pa.int64()),
        ('positive_tie_key', pa.string()), ('accepted_distinct', pa.int64()), ('index_window_rows', pa.int64()),
        ('sampled_rows', pa.int64()), ('same_formula_count', pa.int64()), ('positive_fingerprint_ties', pa.int64()),
        ('max_tanimoto', pa.float64()), *((name, pa.list_(pa.int64())) for name in DECK_WIDTHS),
    ])
    out.mkdir(exist_ok=True, parents=True)
    for name, payload, schema in zip(OUTPUTS, (deck_rows, candidate_rows), (deck_schema, candidate_schema), strict=True):
        pq.write_table(pa.Table.from_pylist(payload, schema=schema), out / name, compression='zstd')
    report = dict(
        status='sealed', role=role, catalog=CATALOG, catalog_manifest=CATALOG_PIN, catalog_arrays=catalog,
        measured_ref=ref, measured_seal_sha256=pin, measured_outputs=seal['outputs'], rdkit=rdBase.rdkitVersion,
        inventory=INVENTORY, inventory_seal_sha256=INVENTORY_SEAL, external_exclusions=benchmark,
        blocked_identity_or_aliases=len(keys), blocked_scaffold_hashes=len(cores),
        deterministic_role_bit=ROLE_BIT[role], raw_sample=RAW_SAMPLE, width_includes_positive=DECK_WIDTHS,
        queries=len(deck_rows), catalogue_literals=len(candidate_rows), counts=overall, mass_band_edges_da=MASS_BANDS,
        mass_band_counts=by_mass, query_role_cap=CAPS[role], identity_tie_rule='Compare tie_key across positive and decoys',
        fallback='Keep underfull and empty queries in the report. No replacement, widened window, or truth from an external panel.',
        cross_role='Require same assignment for every official/raw alias and raw/canonical generic scaffold tag. '
                   'Any shared tag implies both public candidates have the same role. Public negatives also exclude '
                   'all CR1 pilot identities, aliases and generic scaffold tags, and audited external scopes. '
                   'RIKEN exclusion is scaffold only. Non-pilot official literature or unknown source aliases are unaudited.',
        scope='Controlled PubChem negative supply for measured official Enveda-180 timsTOF [M+H]+. '
              'The official positive is carried by reference. The precursor, candidate count and negative source alone '
              'do not establish real C41 or hidden retrieval gains.',
        models_trained=0, competition_submission=False, elapsed_s=round(monotonic() - started, 3),
        outputs={name: dict(sha256=digest(out / name), bytes=(out / name).stat().st_size) for name in OUTPUTS},
    )
    (out / PROOF).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(role=role, counts=overall, elapsed_s=report['elapsed_s'])), flush=True)


def build(out, role, source_ref, source_seal, isolation_source):
    if source_ref != f'{OWNER}/{INPUT_SLUG}-{role}/2' or not re.fullmatch('[a-f0-9]{64}', source_seal):
        raise ValueError('Supply the exact repaired official role /2 input and its measured seal')
    receipt = json.loads((REFERENCES / '075-native-head-training-roster-2026-11-29.json').read_bytes())
    archive = isolation_source.read_bytes()
    if receipt['status'] != 'VERIFIED' or sha256(archive).hexdigest() != receipt['packages']['labels']['runtime_sha']:
        raise ValueError('Use the exact verified archive with the frozen external exclusion pins')
    terminal = ast.parse(archive).body[-1]
    if not isinstance(terminal, ast.Expr) or not isinstance(terminal.value, ast.Call) or terminal.value.func.id != 'run':
        raise ValueError('Missing frozen roster terminal signature')
    profiles = ast.literal_eval(terminal.value.args[2])
    existing = receipt['verified']['labels']['seal']['isolation']
    for name, (ref, file, pin, count, _, _) in profiles.items():
        if [ref, file, pin, count] != [existing[name][k] for k in ('ref', 'file', 'sha256', 'cases')]:
            raise ValueError(f'Frozen external exclusion profile differs: {name}')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = ('ADDUCT', 'INSTRUMENT', 'PPM', 'PROTON', 'QUERIES', 'SEAL', 'SOURCE', 'STRUCTURES',
                 'FILES', 'INVENTORY', 'INVENTORY_SEAL', 'RIKEN', 'TRAIN_SHA', 'CATALOG', 'CATALOG_MANIFEST',
                 'CATALOG_PIN', 'CATALOG_TIERS', 'CAPS', 'ROLE_BIT', 'SHUFFLE', 'RAW_SAMPLE', 'DECK_WIDTHS',
                 'MASS_BANDS', 'OUTPUTS', 'PROOF')
    # nature() only uses PILOT for its cache bound. Use the same upstream constant.
    official = ast.parse((HERE / 'cr1_official_train_inventory.py').read_text())
    pilot = next(ast.literal_eval(node.value) for node in official.body
                 if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'PILOT' for t in node.targets))
    header = ('import base64,csv,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO\n'
              'from math import isfinite\nfrom pathlib import Path\nfrom random import Random\nfrom time import monotonic\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    runtime = '\n\n'.join((
        header, common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants), f'PILOT = {pilot!r}',
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked', 'exclusions')),
        functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
        functions(HERE / 'cr1_official_train_inventory.py', ('nature',)),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(Path(__file__), ('stable', 'catalog_arrays', 'load_measured', 'blocked_public', 'choose_queries',
                                   'public_description', 'sample_window', 'choose_decks', 'make_pool')),
        f'make_pool(inputs, out, {role!r}, {source_ref!r}, {source_seal!r}, {profiles!r})\n',
    ))
    slug = f'{SLUG}-{role}'
    compile(runtime, slug, 'exec')
    out.mkdir(exist_ok=False, parents=True)
    (out / 'run.py').write_text(runtime)
    refs = [source_ref, INVENTORY, RIKEN[0], *(profile[0] for profile in profiles.values() if profile[0])]
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=refs, dataset_sources=[CATALOG, common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = json.dumps(metadata, indent=2) + '\n'
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=metadata['id'] + '/1', role=role, catalog=CATALOG, mounts=refs,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw.encode()).hexdigest(),
                artifacts=[PROOF, *OUTPUTS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--role', required=True, choices=CAPS)
    cli.add_argument('--source-ref', required=True)
    cli.add_argument('--source-seal', required=True)
    cli.add_argument('--isolation-source', type=Path,
                     default=Path('/private/tmp/enveda-native-head-training-roster-1129fresh/labels/run.py'))
    print(json.dumps(build(**vars(cli.parse_args()))))
