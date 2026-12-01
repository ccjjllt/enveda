"""Freeze measured, source-held multiview training slates for a contrastive ranker."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from runpy import run_path


OWNER = 'zhuating'
SLUG = 'enveda-075-native-multiview-wide'
ROLE_SOURCES = {'train': ('enveda-180', 'gnps'), 'validation': ('pluskal_ms2', 'massbank')}
SHIFTS = {'[M+H]+': 1.007276466621, '[M+Na]+': 22.9892207021}
SEAL = 'native_multiview_wide_seal.json'
BANK = 'native_multiview_wide_structures.parquet'
PAIRS = 'native_multiview_wide_queries.parquet'
MAX_CANDIDATES = 33
MIN_EV_SPAN = 5.0
SEED = 'native-real-multi-acquisition-v1'
META = ('inchikey14', 'ingest_lib', 'instrument_type', 'adduct', 'precursor_mz', 'num_peaks', 'collision_energy_ev')
PEAKS = ('ms2_mzs', 'ms2_normalized_intensities')


def digest_object(*parts):
    return sha256('/'.join((SEED, *map(str, parts))).encode()).hexdigest()


def scalar_ev(value):
    if isinstance(value, (tuple, list)):
        if len(value) != 1:
            return None
        value = value[0]
    if isinstance(value, (int, float)) and isfinite(value) and 0 < value <= 150:
        return round(float(value), 3)
    return None


def reserve_bank(population, role, forbidden_keys, forbidden_scaffolds):
    from rdkit import Chem

    @lru_cache(maxsize=32768)
    def aliases(core):
        mol = Chem.MolFromSmiles(core)
        if mol is None:
            raise ValueError('Invalid generic scaffold in the pinned inventory')
        return {sha256(s.encode()).hexdigest() for s in {core} | generic_cores(mol)}

    excluded = {
        row['split_group'] for row in population
        if forbidden_keys.intersection((row['official_identity'], *row['raw_connectivities']))
        or any(aliases(core) & forbidden_scaffolds for core in row['generic_scaffolds'])
    }
    selected = sorted((row for row in population if row['split'] == role and row['split_group'] not in excluded),
                      key=lambda row: row['molecule_id'])
    all_aliases = defaultdict(set)
    for row in population:
        for raw in row['raw_connectivities']:
            all_aliases[raw].add(row['molecule_id'])
    dense = {row['molecule_id']: i for i, row in enumerate(selected)}
    aliases_to_id = {
        alias: dense[next(iter(ids))] for alias, ids in all_aliases.items()
        if len(ids) == 1 and next(iter(ids)) in dense
    }
    return selected, aliases_to_id, len(excluded), sum(len(ids) > 1 for ids in all_aliases.values())


def acquisition_index(train, alias_to_index, structures, role):
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    options, counts = defaultdict(dict), Counter()
    allowed = pa.array(list(alias_to_index))
    fields = list(META)
    if 'spectrum_id' in train.schema_arrow.names:
        fields.append('spectrum_id')
    start = 0
    for batch in train.iter_batches(batch_size=32768, columns=fields):
        offsets = np.flatnonzero(pc.is_in(batch.column(0), value_set=allowed).to_numpy(zero_copy_only=False))
        for step, row in zip(offsets, batch.take(offsets).to_pylist(), strict=True):
            source, instrument, adduct = row['ingest_lib'], row['instrument_type'], row['adduct']
            if source not in ROLE_SOURCES[role] or not instrument or instrument in ('__unknown__', 'N/A'):
                continue
            if adduct not in SHIFTS or not row['num_peaks'] or row['num_peaks'] < 8:
                continue
            if 'nist' in str(row.get('spectrum_id') or '').casefold():
                continue
            counts['metadata_eligible'] += 1
            energy, mz = scalar_ev(row['collision_energy_ev']), row['precursor_mz']
            index = alias_to_index[row['inchikey14']]
            target = structures[index]['neutral_exact_mass_da'] + SHIFTS[adduct]
            if energy is None or not mz or not isfinite(mz) or mz <= 0 or abs(mz - target) > target * 1e-5:
                continue
            counts['valid_precursor_and_eV'] += 1
            group = (index, source, instrument, adduct)
            offset = int(start + step)
            item = (int(row['num_peaks']), -offset, float(mz))
            if energy not in options[group] or item > options[group][energy]:
                options[group][energy] = item
        start += len(batch)
    return options, counts


def top_peaks(row):
    import numpy as np

    mz, intensity = (np.asarray(row[name], dtype=np.float32) for name in PEAKS)
    if mz.ndim != 1 or mz.shape != intensity.shape:
        return None
    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    mz, intensity = mz[valid], intensity[valid]
    if len(mz) < 8:
        return None
    # Use the complete normalized peak shape for detecting exact and quantized duplicates.
    ordered = np.lexsort((intensity, mz))
    scaled = intensity[ordered] / intensity.max()
    shape = np.column_stack((np.round(mz[ordered] * 100), np.round(scaled * 10000))).astype('<i4')
    signature = sha256(shape.tobytes()).hexdigest()
    selected = np.lexsort((mz, -intensity))[:96]
    return mz[selected].tolist(), (intensity[selected] / intensity.max()).tolist(), signature


def paired_rows(train, options, structures, role):
    by_formula = Counter(row['neutral_formula'] for row in structures)
    requests, counts = [], Counter()
    for channel, members in sorted(options.items()):
        index, source, instrument, adduct = channel
        if by_formula[structures[index]['neutral_formula']] < 2:
            counts['without_same_formula_alternative'] += 1
            continue
        levels = sorted(members)
        a, b = levels[0], levels[-1]
        if b - a < MIN_EV_SPAN:
            counts['insufficient_eV_separation'] += 1
            continue
        first, second = [members[energy] for energy in (a, b)]
        if abs(first[2] - second[2]) > first[2] * 1e-5:
            counts['pair_precursor_disagreement'] += 1
            continue
        requests.append((channel, (a, b), (-first[1], -second[1]), (first[2], second[2])))
    wanted = {offset for _, _, offsets, _ in requests for offset in offsets}
    counts['read_spectra'] = len(wanted)
    found = read_spectra(train, wanted, list(PEAKS)) if wanted else {}
    rows, seen = [], set()
    for channel, energies, offsets, masses in requests:
        first, second = (top_peaks(found[offset]) for offset in offsets)
        if first is None or second is None or first[2] == second[2]:
            counts['invalid_or_duplicate_views'] += 1
            continue
        index, source, instrument, adduct = channel
        token = (index, first[2], second[2])
        if token in seen:
            counts['cross_channel_identical_pair'] += 1
            continue
        seen.add(token)
        rows.append(dict(query=digest_object(role, *offsets), structure_index=index, source=source,
                         instrument=instrument, adduct=adduct, energy_a=energies[0], energy_b=energies[1],
                         precursor_a=masses[0], precursor_b=masses[1], row_a=offsets[0], row_b=offsets[1],
                         mz_a=first[0], intensity_a=first[1], mz_b=second[0], intensity_b=second[1],
                         signature_a=first[2], signature_b=second[2]))
    return rows, counts


def attach_candidates(rows, structures, role):
    from rdkit import DataStructs

    form = defaultdict(list)
    original = [DataStructs.CreateFromBinaryText(row['morgan_r2_1024']) for row in structures]
    for i, row in enumerate(structures):
        form[row['neutral_formula']].append(i)

    @lru_cache(maxsize=32768)
    def deck(index):
        members = [other for other in form[structures[index]['neutral_formula']] if other != index]
        sims = DataStructs.BulkTanimotoSimilarity(original[index], [original[other] for other in members])
        ranked = sorted(zip(members, sims, strict=True), key=lambda pair: (-pair[1], pair[0]))
        shortlist = [other for other, _ in ranked[:(MAX_CANDIDATES - 1) // 2]]
        rest = sorted((other for other, _ in ranked if other not in shortlist),
                      key=lambda other: digest_object(role, index, other))
        return [index, *shortlist, *rest[:MAX_CANDIDATES - 1 - len(shortlist)]]

    groups = defaultdict(list)
    for row in rows:
        index = row['structure_index']
        row['candidates'] = deck(index)
        group = (row['source'], row['instrument'], row['adduct'], row['energy_a'], row['energy_b'],
                 structures[index]['neutral_formula'])
        groups[group].append(row)
    for members in groups.values():
        for row in members:
            index = row['structure_index']
            donor = [other for other in members if other['structure_index'] != index
                     and structures[other['structure_index']]['split_group'] != structures[index]['split_group']
                     and {row['signature_a'], row['signature_b']}.isdisjoint((other['signature_a'], other['signature_b']))
                     and all(abs(row[slot] - other[slot]) <= row[slot] * 1e-5
                             for slot in ('precursor_a', 'precursor_b'))]
            chosen = min(donor, key=lambda other: digest_object(row['query'], other['query']), default=None)
            row['wrong_query'] = chosen['query'] if chosen else None


def write_freeze(inputs, out, profiles, role):
    from rdkit import Chem, DataStructs, RDLogger, rdBase
    from rdkit.Chem import rdFingerprintGenerator
    import pyarrow as pa
    import pyarrow.parquet as pq

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected metric-compatible RDKit')
    inv_path = checked(mounted(inputs, INVENTORY, 'cr1_official_train_inventory.json'), INVENTORY_SEAL)
    inventory = json.loads(inv_path.read_text())
    source = checked(mounted(inputs, COMPETITION, 'train.parquet'), TRAIN_SHA)
    train = pq.ParquetFile(source)
    if train.metadata.num_rows != inventory['training_rows']:
        raise ValueError('Pinned official training offsets disagree')
    population_path = checked(inv_path.with_name(INVENTORY_FILE), inventory['files'][INVENTORY_FILE])
    population = pq.read_table(population_path).to_pylist()
    denied_keys, denied_scaffolds, isolation = exclusions(inputs, profiles, identity_function())
    structures, mapping, removed, ambiguous = reserve_bank(population, role, denied_keys, denied_scaffolds)
    options, scan_audit = acquisition_index(train, mapping, structures, role)
    rows, pair_audit = paired_rows(train, options, structures, role)
    if not rows:
        raise ValueError('No two-energy query with compatible same-formula candidates')
    attach_candidates(rows, structures, role)
    r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    banks = []
    for i, row in enumerate(structures):
        mol = Chem.MolFromSmiles(row['smiles'])
        if mol is None:
            raise ValueError('Stored canonical candidate failed to resolve')
        fingerprints = b''.join(DataStructs.BitVectToBinaryText(g.GetFingerprint(mol)) for g in (r2, r3))
        banks.append(dict(index=i, molecule_id=row['molecule_id'], split_group=row['split_group'],
                          formula=row['neutral_formula'], fingerprint=fingerprints))
    pq.write_table(pa.Table.from_pylist(banks), out / BANK)
    pq.write_table(pa.Table.from_pylist(rows), out / PAIRS)
    strata = {source: {'queries': sum(r['source'] == source for r in rows),
                       'identities': len({r['structure_index'] for r in rows if r['source'] == source}),
                       'matched_wrong': sum(r['source'] == source and bool(r['wrong_query']) for r in rows)}
              for source in ROLE_SOURCES[role]}
    proof = dict(status='sealed', role=role, declared_sources=list(ROLE_SOURCES[role]),
                 official_train_sha256=TRAIN_SHA, inventory_ref=INVENTORY, inventory_sha256=INVENTORY_SEAL,
                 external_isolation=isolation, excluded_components=removed, ambiguous_inventory_aliases=ambiguous,
                 scope='Actual different-eV peak arrays from one reported acquisition source and instrument per query. '
                       'Official connected identity, raw-connectivity and scaffold folds remain intact. All aliases '
                       'of rejected external components were removed. Same-formula banks are fold-separated. '
                       'Wrong views use distinct identities and scaffold groups at equal eV on the same source and '
                       'instrument, with each aligned precursor within 10 ppm. Held user panels are exclusion only.',
                 rows=len(rows), identities=len({r['structure_index'] for r in rows}), bank=len(banks),
                 distinct_query_formulas=len({banks[r['structure_index']]['formula'] for r in rows}),
                 candidate_width=dict(Counter(str(len(r['candidates'])) for r in rows)),
                 scan_audit=dict(scan_audit), pair_audit=dict(pair_audit), strata=strata,
                 outputs={name: {'sha256': digest(out / name), 'bytes': (out / name).stat().st_size}
                          for name in (BANK, PAIRS)}, competition_submission=False, test_read=False)
    (out / SEAL).write_text(json.dumps(proof, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({k: proof[k] for k in ('role', 'rows', 'identities', 'candidate_width', 'strata')}), flush=True)


def build(out, role, owner, np60_archive):
    from real_trace_build import CFG, functions

    here = Path(__file__).resolve().parent
    refs = here.parents[2] / 'data/references'
    common = run_path(str(here.parent / 'virtual_np/build.py'))
    roster = run_path(str(here / 'native_head_training_roster.py'))
    recover = run_path(str(here / 'pc_guard_identity_audit.py'))['packed_label']
    profiles = {}
    for cohort, count in (('np60', 60), ('mb110', 110), ('class1', 48)):
        _, pin, path, _ = CFG[cohort]
        raw = recover(np60_archive, pin) if cohort == 'np60' else roster['checked'](path, pin).read_bytes()
        profiles[cohort] = (None, f'{cohort} pinned label bundle', pin, count, 'parquet', common['pack'](raw)[0])
    e180 = json.loads((refs / '075-e180121-catalog-pool-2026-11-28.json').read_text())
    casmi = json.loads((refs / '075-casmi2022-holdout-assets-2026-11-29.json').read_text())
    labels = casmi['verified_assets']['labels']
    filename = 'casmi2022_holdout_labels.csv'
    if e180['scorer_status'] != 'COMPLETE' or casmi['status'] != 'VERIFIED':
        raise ValueError('Expected exact E180121 and CASMI2022 held labels for exclusion')
    profiles['e18057'] = ('jiyujia/enveda-075-e180-nonprotonated-select/2', 'labels.parquet',
                          CFG['e18057'][1], 57, 'parquet', None)
    profiles['e180121'] = (e180['scorer'], 'e180121_score_only_labels.json',
                           e180['label_seal']['label_sha256'], 121, 'json', None)
    profiles['casmi2022'] = (labels['ref'], filename, labels['manifest']['outputs'][filename]['sha256'], 177, 'csv', None)
    constants = {name: roster[name] for name in ('INVENTORY', 'INVENTORY_SEAL', 'COMPETITION', 'TRAIN_SHA', 'RIKEN')}
    constants['INVENTORY_FILE'] = roster['FILES'][0]
    constants.update({name: globals()[name] for name in ('ROLE_SOURCES', 'SHIFTS', 'SEAL', 'BANK', 'PAIRS',
                                                       'MAX_CANDIDATES', 'MIN_EV_SPAN', 'SEED', 'META', 'PEAKS')})
    helper = ('import base64,csv,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO\n'
              'from math import isfinite\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    runtime = '\n\n'.join((helper, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                           functions(here / 'native_head_training_roster.py',
                                     ['digest', 'mounted', 'checked', 'exclusions', 'read_spectra']),
                           functions(here / 'casmi2022_holdout_exposure.py', ['generic_cores']),
                           functions(here.parent / 'virtual_np/c39_request_cache.py', ['identity_function']),
                           functions(Path(__file__), ['digest_object', 'scalar_ev', 'reserve_bank', 'acquisition_index',
                                                      'top_peaks', 'paired_rows', 'attach_candidates', 'write_freeze']),
                           f'write_freeze(inputs,out,{profiles!r},{role!r})')) + '\n'
    slug = f'{SLUG}-{role}'
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    (out / 'run.py').write_bytes(runtime.encode())
    mounts = [constants['INVENTORY'], constants['RIKEN'][0], *(p[0] for p in profiles.values() if p[0])]
    metadata = dict(id=f'{owner}/{slug}', title=slug, language='python', code_file='run.py', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[constants['COMPETITION']],
                    kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    metadata_bytes = (json.dumps(metadata, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(metadata_bytes)
    return dict(status='PACKAGED', ref=metadata['id'] + '/1', role=role, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(metadata_bytes).hexdigest(), mounts=mounts, competition_submission=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--role', choices=tuple(ROLE_SOURCES), required=True)
    cli.add_argument('--owner', default=OWNER, choices=('zhuating', 'jiyujia'))
    cli.add_argument('--np60-archive', type=Path, default=Path('/private/tmp/enveda-1128-trace-template-np60/run.py'))
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
