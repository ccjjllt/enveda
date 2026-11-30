"""Freeze reciprocal measured same-formula matches from the official training set."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from candidate_objective_native_pairs import ADDUCT, INSTRUMENT, PPM, PROTON, SOURCE
from native_head_training_roster import COMPETITION, FILES, INVENTORY, INVENTORY_SEAL, RIKEN, TRAIN_SHA
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-native-reciprocal-pairs'
SEAL = 'native_reciprocal_pair_seal.json'
STRUCTURES = 'native_reciprocal_pair_structures.parquet'
SCANS = 'native_reciprocal_pair_scans.parquet'
PAIRS = 'native_reciprocal_pair_pairs.parquet'
ROLES = ('train', 'validation')
SEED = 'native-reciprocal-measured-pairs/2026-11-29/v1/'
ROW_CAP = 2
METADATA = ('inchikey14', 'normalized_smiles', 'ingest_lib', 'instrument_type', 'adduct', 'ionization_mode',
            'num_peaks', 'precursor_mz', 'collision_energy_orig_units', 'collision_energy_orig', 'collision_energy_ev')
PEAKS = ('ms2_mzs', 'ms2_normalized_intensities')
SCOPE = ('Reciprocal measured official Enveda-180 spectra with identical elemental formula, acquisition channel '
         'and explicitly recorded single eV. Distinct canonical structures and Morgan vectors, measured precursors '
         'within 10 ppm, same-molecule pairs never cross roles. Original external and 512-panel exclusions are '
         'preserved. Train removes all formulas selected in held pairs. Positive candidates are observed and '
         'provided to the model; this is conditional supervised data and not an estimate of natural candidate recall.')


def observed_ev(row):
    if str(row['collision_energy_orig_units']).strip().casefold() != 'ev':
        return None
    original = vector(row['collision_energy_orig'])
    checked_ev = vector(row['collision_energy_ev'])
    if not original or not checked_ev or len(original) != 1 or len(checked_ev) != 1:
        return None
    if original[0] <= 0 or not isclose(original[0], checked_ev[0], rel_tol=0, abs_tol=1e-6):
        return None
    return original[0]


def native_scan_offsets(train, pool, identify):
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    aliases = defaultdict(set)
    by_mid = {row['molecule_id']: row for row in pool}
    for mid, row in by_mid.items():
        for key in {row['official_identity'], *row['raw_connectivities']}:
            aliases[key].add(mid)
    unique = {key: next(iter(mids)) for key, mids in aliases.items() if len(mids) == 1}
    allowed = pa.array(sorted(unique), type=train.schema_arrow.field('inchikey14').type)
    identity = {mid: identify(row['smiles']) for mid, row in by_mid.items()}
    counts = Counter(ambiguous_aliases=len(aliases) - len(unique))
    choices = defaultdict(list)
    at = 0
    for batch in train.iter_batches(batch_size=32768, columns=list(METADATA)):
        compatible = pc.is_in(batch.column(0), value_set=allowed)
        for field, value in (('ingest_lib', SOURCE), ('instrument_type', INSTRUMENT), ('adduct', ADDUCT)):
            compatible = pc.and_kleene(compatible, pc.equal(batch.column(batch.schema.get_field_index(field)), value))
        take = np.flatnonzero(pc.fill_null(compatible, False).to_numpy(zero_copy_only=False))
        for ix, row in zip(take, batch.take(take).to_pylist(), strict=True):
            counts['native_rows'] += 1
            mid = unique[row['inchikey14']]
            if (str(row['ionization_mode']).casefold() not in ('positive', 'pos', '+')
                    or (row['num_peaks'] or 0) < 4 or identify(row['normalized_smiles']) != identity[mid]):
                counts['identity_or_channel_mismatch'] += 1
                continue
            mz = row['precursor_mz']
            if mz is None or not isfinite(mz) or mz <= 0 or abs(mz - by_mid[mid]['neutral_exact_mass_da'] - PROTON) > mz * PPM * 1e-6:
                counts['single_row_mass_incompatible'] += 1
                continue
            energy = observed_ev(row)
            if energy is None:
                counts['no_explicit_singleton_ev'] += 1
                continue
            counts['recorded_ev_rows'] += 1
            group = choices[mid, energy]
            group.append((-row['num_peaks'], int(at + ix), float(mz)))
            group.sort()
            del group[ROW_CAP:]
        at += len(batch)
    return choices, counts


def measured_peaks(train, choices, by_mid, counts):
    import numpy as np

    offsets = {offset for group in choices.values() for _, offset, _ in group}
    if not offsets:
        raise ValueError('No official rows have explicitly recorded singleton eV')
    raw = read_spectra(train, offsets, list(PEAKS))
    by_peak, invalid = defaultdict(list), 0
    for (mid, energy), group in sorted(choices.items()):
        for size, offset, precursor in group:
            row = raw[offset]
            mz = np.asarray(row['ms2_mzs'], dtype='<f8')
            intensity = np.asarray(row['ms2_normalized_intensities'], dtype='<f8')
            if (mz.ndim != 1 or mz.shape != intensity.shape or not np.isfinite(mz).all()
                    or not np.isfinite(intensity).all()):
                invalid += 1
                continue
            useful = (mz > 0) & (intensity > 0)
            if np.count_nonzero(useful) < 4:
                invalid += 1
                continue
            mx, yy = mz[useful], intensity[useful]
            order = np.lexsort((yy, mx))
            code = sha256(np.asarray([len(order)], dtype='<i8').tobytes() + mx[order].tobytes()
                          + (yy[order] / yy.max()).astype('<f8').tobytes()).hexdigest()
            by_peak[code].append((mid, energy, size, offset, precursor))
    counts.update(offsets_selected=len(offsets), unusable_peak_rows=invalid,
                  distinct_peak_signatures=len(by_peak))
    picked = {}
    for same_peaks in by_peak.values():
        if len({r[0] for r in same_peaks}) != 1:
            counts['duplicated_cross_identity_scans_excluded'] += len(same_peaks)
            if len({by_mid[r[0]]['split'] for r in same_peaks}) > 1:
                counts['duplicated_cross_role_scans_excluded'] += len(same_peaks)
            continue
        counts['duplicated_within_identity_scans_removed'] += len(same_peaks) - 1
        mid, ev, size, offset, mz = min(same_peaks, key=lambda r: (r[2], r[3], r[1]))
        if (mid, ev) not in picked or (size, offset) < picked[mid, ev][:2]:
            picked[mid, ev] = size, offset, mz
    return picked, raw


def formula_edges(rows, by_mid):
    from rdkit import DataStructs
    from bisect import bisect_right

    by_group = defaultdict(list)
    decode = DataStructs.CreateFromBinaryText
    fps = {mid: decode(by_mid[mid]['morgan_r2_1024']) for mid in {key[0] for key in rows}}
    for (mid, energy), (_, offset, mz) in rows.items():
        item = by_mid[mid]
        by_group[item['split'], item['neutral_formula'], energy].append((mz, mid, offset))
    edges, summaries = defaultdict(list), defaultdict(Counter)
    for (role, formula, energy), scans in sorted(by_group.items()):
        scans.sort()
        masses = [row[0] for row in scans]
        for ix, (mz, mid, offset) in enumerate(scans):
            stop = bisect_right(masses, mz + mz * PPM * 1e-6, lo=ix + 1)
            peers = scans[ix + 1:stop]
            sim = DataStructs.BulkTanimotoSimilarity(fps[mid], [fps[r[1]] for r in peers])
            for (other_mz, other, other_offset), tanimoto in zip(peers, sim, strict=True):
                summaries[role]['mass_compatible_reciprocal_edges'] += 1
                if tanimoto == 1.0:
                    summaries[role]['identical_morgan_edges_excluded'] += 1
                    continue
                ppm = (other_mz - mz) * 1e6 / mz
                if ppm > PPM:
                    continue
                a, b = (mid, offset, mz), (other, other_offset, other_mz)
                if a[0] > b[0]:
                    a, b = b, a
                edges[role].append((-tanimoto, ppm, a, b, formula, energy))
    return edges, summaries


def pick_pairs(edges, unavailable_formulas):
    used, pairs = set(), []
    for score, ppm, a, b, formula, energy in sorted(edges):
        if formula in unavailable_formulas or a[0] in used or b[0] in used:
            continue
        used.update((a[0], b[0]))
        pairs.append((score, ppm, a, b, formula, energy))
    return pairs


def old_training_overlap(inputs, old, by_mid, mids):
    import pyarrow.parquet as pq

    root = checked(mounted(inputs, old['ref'], 'candidate_objective_native_pairs_seal.json'), old['seal_sha256'])
    info = json.loads(root.read_bytes())
    upstream = 'candidate_objective_native_structures.parquet'
    if (info['status'] != 'sealed' or info['role'] != 'train' or info['inventory_ref'] != INVENTORY
            or info['inventory_seal_sha256'] != INVENTORY_SEAL or info['train_sha256'] != TRAIN_SHA
            or info['outputs'][upstream]['sha256'] != old['structures_sha256']):
        raise ValueError('Frozen H+ warm comparison training dataset differs')
    fit = pq.read_table(checked(root.with_name(upstream), old['structures_sha256']),
                        columns=['molecule_id', 'split', 'official_identity', 'neutral_formula', 'split_group']).to_pylist()
    if any(r['split'] != 'train' or r['molecule_id'] not in by_mid or
           any(r[k] != by_mid[r['molecule_id']][k] for k in ('official_identity', 'neutral_formula', 'split_group')) for r in fit):
        raise ValueError('Original warm fit is not the official training role of this scoped inventory')
    held = [by_mid[mid] for mid in mids]
    fit_keys = {key for r in fit for key in [r['official_identity'], *by_mid[r['molecule_id']]['raw_connectivities']]}
    fit_groups = {r['split_group'] for r in fit}
    fit_formulas = {r['neutral_formula'] for r in fit}
    same_aliases = fit_keys & {key for r in held for key in [r['official_identity'], *r['raw_connectivities']]}
    same_groups = fit_groups & {r['split_group'] for r in held}
    same_formulas = fit_formulas & {r['neutral_formula'] for r in held}
    if same_aliases or same_groups:
        raise ValueError('A reciprocal held identity or generic scaffold leaked into the original H+ fit')
    return dict(ref=old['ref'], seal_sha256=old['seal_sha256'], fit_identities=len(fit),
                selected_held_identities=len(held), identity_or_alias_overlap=len(same_aliases),
                scaffold_component_overlap=len(same_groups), formula_overlap=len(same_formulas))


def write_role(out, selected, by_mid, raw, role):
    import pyarrow as pa
    import pyarrow.parquet as pq

    mids = {r[0] for _, _, a, b, _, _ in selected for r in (a, b)}
    indexes = {mid: i for i, mid in enumerate(sorted(mids))}
    structures = []
    for mid, ix in indexes.items():
        row = by_mid[mid]
        if not isinstance(row['morgan_r2_1024'], bytes) or len(row['morgan_r2_1024']) != 128:
            raise ValueError('Expected exact 1024 bit Morgan fingerprint')
        structures.append(dict(structure_index=ix, molecule_id=mid, split=role,
                               **{key: row[key] for key in ('split_group', 'neutral_formula', 'neutral_exact_mass_da', 'morgan_r2_1024')}))
    rows, pairs = [], []
    for similarity, ppm, a, b, formula, energy in selected:
        start = len(rows)
        for mid, offset, mz in (a, b):
            rows.append(dict(scan_index=len(rows), structure_index=indexes[mid], molecule_id=mid,
                             parquet_row=offset, precursor_mz=mz, collision_energy_ev=[energy],
                             source=SOURCE, instrument_type=INSTRUMENT, adduct=ADDUCT, split=role,
                             **{key: raw[offset][key] for key in PEAKS}))
        pair_id = sha256(f'{SEED}{a[1]}/{b[1]}'.encode()).hexdigest()
        pairs.append(dict(pair_id=pair_id, scan_a=start, scan_b=start + 1, structure_a=indexes[a[0]],
                          structure_b=indexes[b[0]], neutral_formula=formula, collision_energy_ev=energy,
                          mass_delta_ppm=ppm, morgan_tanimoto=-similarity, split=role))
    if len(mids) != 2 * len(pairs) or len({r['parquet_row'] for r in rows}) != len(rows):
        raise ValueError('Matching should have disjoint identity and source-spectrum endpoints')
    structure_schema = pa.schema([
        ('structure_index', pa.int64()), ('molecule_id', pa.string()), ('split', pa.string()),
        ('split_group', pa.string()), ('neutral_formula', pa.string()), ('neutral_exact_mass_da', pa.float64()),
        ('morgan_r2_1024', pa.binary(128))])
    scan_schema = pa.schema([
        ('scan_index', pa.int64()), ('structure_index', pa.int64()), ('molecule_id', pa.string()), ('parquet_row', pa.int64()),
        ('precursor_mz', pa.float64()), ('collision_energy_ev', pa.list_(pa.float64())), ('source', pa.string()),
        ('instrument_type', pa.string()), ('adduct', pa.string()), ('split', pa.string()),
        *((name, pa.list_(pa.float64())) for name in PEAKS)])
    pair_schema = pa.schema([
        ('pair_id', pa.string()), ('scan_a', pa.int64()), ('scan_b', pa.int64()), ('structure_a', pa.int64()),
        ('structure_b', pa.int64()), ('neutral_formula', pa.string()), ('collision_energy_ev', pa.float64()),
        ('mass_delta_ppm', pa.float64()), ('morgan_tanimoto', pa.float64()), ('split', pa.string())])
    out.mkdir(parents=True, exist_ok=True)
    for name, data, schema in ((STRUCTURES, structures, structure_schema), (SCANS, rows, scan_schema),
                               (PAIRS, pairs, pair_schema)):
        pq.write_table(pa.Table.from_pylist(data, schema=schema), out / name, compression='zstd')
    return mids


def prepare(inputs, out, profiles, head, role, old):
    from rdkit import RDLogger, rdBase
    import pyarrow.parquet as pq

    start = monotonic()
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    inventory_path = checked(mounted(inputs, INVENTORY, 'cr1_official_train_inventory.json'), INVENTORY_SEAL)
    inventory = json.loads(inventory_path.read_bytes())
    train = pq.ParquetFile(checked(mounted(inputs, COMPETITION, 'train.parquet'), TRAIN_SHA))
    if (inventory['status'] != 'measured' or inventory['training_sha256'] != TRAIN_SHA
            or inventory['training_rows'] != train.metadata.num_rows or inventory['rdkit'] != rdBase.rdkitVersion
            or not set((*METADATA, *PEAKS)) <= set(train.schema_arrow.names)):
        raise ValueError('Unexpected official in-domain spectrum source or inventory')
    pool, observations = (pq.read_table(checked(inventory_path.with_name(name), inventory['files'][name])).to_pylist()
                          for name in FILES)
    if (len(pool), len(observations)) != (23735, 83937):
        raise ValueError('Frozen inventory sizes changed')
    keys, cores, exclusion = exclusions(inputs, profiles, identify)
    pool, _, isolation = scope_inventory(pool, observations, protected_roster(inputs, head), keys, cores,
                                         chemistry_description())
    by_mid = {r['molecule_id']: r for r in pool}
    choices, counts = native_scan_offsets(train, pool, identify)
    selected, raw = measured_peaks(train, choices, by_mid, counts)
    edges, census = formula_edges(selected, by_mid)
    held = pick_pairs(edges['validation'], set())
    held_formulas = {record[4] for record in held}
    cohorts = {'validation': held, 'train': pick_pairs(edges['train'], held_formulas)}
    closure = {}
    for split, pairs in cohorts.items():
        mids = {r[0] for _, _, a, b, _, _ in pairs for r in (a, b)}
        entries = [by_mid[mid] for mid in mids]
        if not pairs or len(entries) != 2 * len(pairs):
            raise ValueError(f'No usable independent reciprocal matches in {split}')
        closure[split] = [{row['official_identity'] for row in entries}, {row['split_group'] for row in entries},
                          {r[4] for r in pairs}, {k for row in entries for k in row['raw_connectivities']}]
        census[split].update(pairs=len(pairs), identities=len(entries), spectra=len(mids),
                             formulas=len({r[4] for r in pairs}), native_candidate_ids=len({mid for mid, _ in selected if by_mid[mid]['split'] == split}),
                             same_scaffold_pairs=sum(by_mid[r[2][0]]['split_group'] == by_mid[r[3][0]]['split_group'] for r in pairs))
    if any(a & b for a, b in zip(closure['train'], closure['validation'], strict=True)):
        raise ValueError('A structure, alias, generic scaffold component or formula is shared across roles')
    mids = write_role(out, cohorts[role], by_mid, raw, role)
    warm = old_training_overlap(inputs, old, by_mid, mids) if role == 'validation' else None
    pair_digests = {split: sha256(json.dumps(pairs, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
                    for split, pairs in cohorts.items()}
    summary = dict(status='sealed', role=role, scope=SCOPE, channel=[SOURCE, INSTRUMENT, ADDUCT], ppm=PPM,
                   inventory_ref=INVENTORY, inventory_seal_sha256=INVENTORY_SEAL, train_sha256=TRAIN_SHA,
                   roles=ROLES, seed=SEED, old_frozen_hplus_training=warm, protected_head=head,
                   competition_submission=False, models_trained=0, external_exclusion=exclusion, isolation=isolation,
                   reciprocal_pairs=len(cohorts[role]), cohorts=census, deduplication=counts,
                   pair_selection_sha256=pair_digests, held_formula_sha256=sha256('\n'.join(sorted(held_formulas)).encode()).hexdigest(),
                   outputs={name: dict(bytes=(out / name).stat().st_size, sha256=digest(out / name))
                            for name in (STRUCTURES, SCANS, PAIRS)}, seconds=round(monotonic() - start, 3))
    (out / SEAL).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(cohorts=census, deduplication=counts, seconds=summary['seconds'])), flush=True)


def build(out, role, isolation_source):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    receipt = json.loads((REFERENCES / '075-native-head-training-roster-2026-11-29.json').read_bytes())
    cold = json.loads((REFERENCES / '075-native-candidate-objective-2026-11-29.json').read_bytes())
    source = isolation_source.read_bytes()
    if receipt['status'] != 'VERIFIED' or sha256(source).hexdigest() != receipt['packages']['labels']['runtime_sha']:
        raise ValueError('Expected the frozen, independently verified head roster and its isolation source')
    entry = ast.parse(source).body[-1]
    if not isinstance(entry, ast.Expr) or not isinstance(entry.value, ast.Call) or entry.value.func.id != 'run':
        raise ValueError('Expected the frozen management signature')
    profiles = ast.literal_eval(entry.value.args[2])
    labeled = receipt['verified']['labels']
    for label, (ref, name, pin, count, _, _) in profiles.items():
        saved = labeled['seal']['isolation'][label]
        if [ref, name, pin, count] != [saved[k] for k in ('ref', 'file', 'sha256', 'cases')]:
            raise ValueError(f'External isolation provenance differs for {label}')
    head = dict(ref=labeled['ref'], seal_sha256=labeled['seal_sha256'], roster_sha256=labeled['seal']['roster_sha256'])
    historical = cold['input_seals']['train']
    old = dict(ref=historical['ref'], seal_sha256=historical['seal_sha256'],
               structures_sha256=historical['seal']['outputs']['candidate_objective_native_structures.parquet']['sha256'])
    constants = ('COMPETITION', 'FILES', 'INVENTORY', 'INVENTORY_SEAL', 'RIKEN', 'TRAIN_SHA', 'SOURCE', 'INSTRUMENT',
                 'ADDUCT', 'PROTON', 'PPM', 'METADATA', 'PEAKS', 'SEED', 'ROW_CAP', 'SEAL', 'STRUCTURES', 'SCANS',
                 'PAIRS', 'ROLES', 'SCOPE')
    header = ('import base64,csv,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO\n'
              'from math import isclose,isfinite\nfrom pathlib import Path\nfrom time import monotonic\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    body = '\n\n'.join((
        header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        'CAPS = dict.fromkeys(ROLES)',
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked', 'exclusions', 'read_spectra')),
        functions(HERE / 'candidate_objective_native_pairs.py', ('protected_roster', 'scope_inventory')),
        functions(HERE / 'native_head_training_references.py', ('chemistry_description',)),
        functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'native_head_energy_pair_audit.py', ('vector',)),
        functions(Path(__file__), ('observed_ev', 'native_scan_offsets', 'measured_peaks', 'formula_edges', 'pick_pairs',
                                   'old_training_overlap', 'write_role', 'prepare')),
        f'prepare(inputs, out, {profiles!r}, {head!r}, {role!r}, {old!r})\n',
    ))
    slug = f'{SLUG}-{role}'
    compile(body, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(body)
    mounts = [INVENTORY, head['ref'], RIKEN[0], *(item[0] for item in profiles.values() if item[0])]
    if role == 'validation':
        mounts.append(old['ref'])
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    competition_sources=[COMPETITION], dataset_sources=[common['WHEEL'] + '/1'],
                    docker_image=common['IMAGE'])
    meta = out / 'kernel-metadata.json'
    meta.write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=f"{metadata['id']}/1", role=role, runtime_sha256=sha256(body.encode()).hexdigest(),
                metadata_sha256=sha256(meta.read_bytes()).hexdigest(), mounts=mounts,
                outputs=[STRUCTURES, SCANS, PAIRS, SEAL])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--role', choices=ROLES, required=True)
    cli.add_argument('--isolation-source', type=Path,
                     default=Path('/private/tmp/enveda-native-head-training-roster-1129fresh/labels/run.py'))
    print(json.dumps(build(**vars(cli.parse_args()))))
