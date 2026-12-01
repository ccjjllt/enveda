"""Audit source-held ExpoLib ions against fixed competition training and APEX references."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import sys

from expolib_native_ions import FILE, LICENSE, OWNER, SEAL, SLUG as SOURCE_SLUG, SOURCE_MD5, load_entries


HERE = Path(__file__).resolve().parent
EXPERIMENT = 'enveda-075-expolib-ion-holdout-audit'
SOURCE = f'{OWNER}/{SOURCE_SLUG}/1'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
RESULT = 'expolib_native_holdout.json'
SHIFTS = {'[M+NH4]+': 18.03382555335, '[M-H2O+H]+': 1.007276466621 - 18.010564684}
ALIASES = {'[M+H-H2O]+': '[M-H2O+H]+', '[M+H3N+H]+': '[M+NH4]+'}
ASSETS = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
POOL_SHA = '82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'
POOL_ROWS = 710_701
MULTI_REF = 'qingyu1232/enveda-075-multims2-source/1'
MULTI_SEAL = 'multims2_source_seal.json'
MULTI_FILE = 'multims2_cid.jsonl.gz'
MULTI_AUDIT = 'enveda-075-multims2-ion-holdout-retry'


def fields_for(row):
    raw = {**row.get('metadata', {}), **row} if isinstance(row.get('metadata'), dict) else row
    return {re.sub(r'[^a-z0-9]', '', name.lower()): value for name, value in raw.items()}


def first(fields, *aliases):
    return next((fields[key] for key in aliases if key in fields and fields[key] not in (None, '')), None)


def author_rows(inputs, pin, identify, tautomer, capture=None):
    seal_path = file_for(inputs, SOURCE, SEAL)
    seal = json.loads(checked(seal_path, pin))
    if (seal['status'], seal['source_md5'], seal['license'], seal['competition_input_read']) != ('sealed', SOURCE_MD5, LICENSE, False):
        raise ValueError('Unexpected author asset identity or scope')
    entries = load_entries(checked(seal_path.with_name(FILE), seal['source_sha256']))
    if len(entries) != seal['entries']:
        raise ValueError('The sealed author roster differs')
    rows, counts = parse_measured_records(entries, identify, tautomer, capture)
    return rows, counts, seal['source_sha256']


def multims_rows(inputs, pin, identify, tautomer, capture=None):
    from gzip import open as gzopen

    seal_path = file_for(inputs, SOURCE, MULTI_SEAL)
    seal = json.loads(checked(seal_path, pin))
    if ((seal['status'], seal['doi'], seal['data_license'], seal['cid_records']) !=
            ('sealed', '10.5281/zenodo.17417089', 'CC0-1.0', 35673)):
        raise ValueError('Expected the verified measured MultiMS2 author CID source')
    path = seal_path.with_name(MULTI_FILE)
    with path.open('rb') as handle:
        if file_digest(handle, 'sha256').hexdigest() != seal['cid_sha256']:
            raise ValueError('Changed author MultiMS2 CID projection')
    with gzopen(path, 'rt', encoding='utf-8') as stream:
        entries = [json.loads(line) for line in stream]
    measured = Counter(row['adduct'] for row in entries)
    if (len(entries), measured['[M+NH4]+'], measured['[M-H2O+H]+'] + measured['[M+H-H2O]+']) != (35673, 90, 864):
        raise ValueError('The two native ion counts changed')
    if not all(row['source_usi'] or row['source_file'] for row in entries):
        raise ValueError('A measured author CID entry lacks acquisition provenance')
    rows, counts = parse_measured_records(entries, identify, tautomer, capture)
    return rows, counts, seal['cid_sha256']


def parse_measured_records(entries, identify, tautomer, capture=None):
    from math import isfinite
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    counts, rows = defaultdict(Counter), []
    for source_row in entries:
        fields = fields_for(source_row)
        adduct = str(first(fields, 'adduct', 'precursortype', 'precursoriontype', 'iontype') or '').replace(' ', '').replace(']1+', ']+')
        adduct = ALIASES.get(adduct, adduct)
        if adduct not in SHIFTS:
            continue
        bucket = counts[adduct]
        bucket['source'] += 1
        level = first(fields, 'mslevel', 'msnlevel', 'msorder')
        if level is not None and str(level).casefold() not in ('2', '2.0', 'ms2'):
            bucket['unusable_ms_level'] += 1
            continue
        chimeric = str(first(fields, 'qualitychimeric', 'chimeric', 'ischimeric', 'chimera') or '').strip().casefold()
        if chimeric in ('yes', 'true', '1', 'chimeric'):
            bucket['author_chimeric_flag'] += 1
            continue
        literal = first(fields, 'smiles', 'canonicalsmiles', 'isomericsmiles')
        mol = Chem.MolFromSmiles(literal) if isinstance(literal, str) else None
        if mol is None:
            inchi = first(fields, 'inchi')
            mol = Chem.MolFromInchi(inchi) if isinstance(inchi, str) and inchi.startswith('InChI=') else None
            literal = Chem.MolToSmiles(mol) if mol is not None else None
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
            bucket['not_resolved_neutral'] += 1
            continue
        key = identify(literal)
        reported = first(fields, 'inchikey', 'inchikeyinchi', 'inchikeysmiles')
        Chem.RemoveStereochemistry(mol)
        raw = Chem.MolToInchiKey(mol)[:14]
        if key is None or not raw or (reported and str(reported).upper()[:14] != raw):
            bucket['identity_unresolved_or_disagrees'] += 1
            continue
        precursor = first(fields, 'precursormz', 'pepmass', 'precursor')
        try:
            precursor = float(precursor)
        except (TypeError, ValueError):
            bucket['missing_precursor'] += 1
            continue
        exact = ExactMolWt(mol)
        if not isfinite(precursor) or precursor <= 0 or abs(precursor - exact - SHIFTS[adduct]) > precursor * 10e-6:
            bucket['outside_10ppm'] += 1
            continue
        peaks = first(fields, 'peaks', 'datapoints', 'massspectrum')
        if not isinstance(peaks, list) or len(peaks) < 4 or not all(
                isinstance(pair, list) and len(pair) >= 2 and all(isinstance(x, (int, float)) and isfinite(x) and x > 0
                for x in pair[:2]) for pair in peaks):
            bucket['unusable_peaks'] += 1
            continue
        cores = generic_cores(mol) | generic_cores(tautomer.Canonicalize(mol))
        rows.append((adduct, key, {raw}, cores, precursor - SHIFTS[adduct]))
        if capture is not None:
            capture.append(dict(adduct=adduct, key=key, smiles=literal, precursor=precursor, peaks=peaks,
                                energy=first(fields, 'collisionenergy', 'energy')))
        bucket['retained'] += 1
    return rows, {key: dict(value) for key, value in counts.items()}


def apex_identities(inputs, specs, profiles, identify):
    import pyarrow.parquet as pq
    from rdkit import Chem

    target_ids = {row[1] for row in profiles}
    compositions = {key[1] for key in target_ids}
    union, details = set(), {}
    for name, spec in specs.items():
        path = file_for(inputs, spec['ref'], spec['file'])
        with path.open('rb') as handle:
            if file_digest(handle, 'sha256').hexdigest() != spec['sha256']:
                raise ValueError(f'Changed APEX {name} source')
        table = pq.ParquetFile(path)
        if table.metadata.num_rows != spec['rows']:
            raise ValueError(f'Changed APEX {name} row count')
        fields = ['normalized_smiles', 'source_library'] if name == 'A' else ['smiles', 'source', 'is_casmi_subset']
        unique = set()
        for batch in table.iter_batches(columns=fields, batch_size=16384):
            for literal, source, *flag in zip(*(col.to_pylist() for col in batch.columns), strict=True):
                if literal and 'nist' not in str(source or '').casefold() and not any(flag):
                    unique.add(literal)
        seen = set()
        for literal in unique:
            mol = Chem.MolFromSmiles(literal)
            if mol is not None and heavy_atoms(mol) in compositions:
                key = identify(literal)
                if key in target_ids:
                    seen.add(key)
        union.update(seen)
        details[name] = dict(rows=spec['rows'], distinct_structures_examined=len(unique), target_identities_seen=len(seen))
    return union, details


def window_oracle(inputs, representatives, identify):
    import numpy as np
    import pyarrow.parquet as pq

    path = file_for(inputs, ASSETS, 'pool_meta.parquet')
    with path.open('rb') as handle:
        if file_digest(handle, 'sha256').hexdigest() != POOL_SHA:
            raise ValueError('Changed exact candidate pool')
    table = pq.read_table(path, columns=['mass', 'smiles'])
    masses = np.asarray(table['mass'], dtype=float)
    smiles = table['smiles'].to_pylist()
    if len(masses) != POOL_ROWS or not np.isfinite(masses).all() or np.any(np.diff(masses) < 0):
        raise ValueError('Expected the fixed sorted candidate pool')
    results = {}
    for adduct, key in sorted(representatives):
        measured = float(np.median(representatives[adduct, key]))
        delta = measured * 10e-6
        lo = int(np.searchsorted(masses, measured - delta))
        hi = int(np.searchsorted(masses, measured + delta, side='right'))
        qualified = {candidate for text in smiles[lo:hi] if (candidate := identify(text)) is not None}
        results[adduct, key] = (len(qualified), key in qualified)
    return results


def scope(inputs, out, pins, get_author_rows):
    from rdkit import RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected competition metric chemistry')
    identity = identity_function()
    tautomer = rdMolStandardize.TautomerEnumerator()
    query, source_counts, author_sha = get_author_rows(inputs, pins['asset'], identity, tautomer)
    if not query:
        raise ValueError(f'No verified measured target adduct remains: {source_counts}')
    print(json.dumps(dict(stage='verified_measured_source', spectra=len(query))), flush=True)
    profiles = list({(a, k, tuple(sorted(raw)), tuple(sorted(cores))) for a, k, raw, cores, _ in query})
    profiles = [(a, k, set(raw), set(cores)) for a, k, raw, cores in profiles]
    train = verified_train(inputs)
    print(json.dumps(dict(stage='verified_training_input')), flush=True)
    raw_hits, metric_hits, cores, unresolved, train_counts, cols = exposures(train, profiles, identity, tautomer)
    print(json.dumps(dict(stage='official_training_exposure', distinct_smiles=train_counts['distinct_smiles'])), flush=True)
    seen_apex, bank_counts = apex_identities(inputs, pins['banks'], profiles, identity)
    print(json.dumps(dict(stage='apex_identity_exposure', identities=len(seen_apex))), flush=True)
    centers = defaultdict(list)
    eligibility = {}
    for adduct, key, aliases, family, mass in query:
        tag = adduct, key
        centers[tag].append(mass)
        clean = aliases.isdisjoint(raw_hits) and key not in metric_hits and key[1] not in unresolved
        state = (clean, key not in seen_apex, clean and bool(family) and family.isdisjoint(cores), bool(family))
        if tag in eligibility:
            state = tuple(a and b for a, b in zip(state, eligibility[tag], strict=True))
        eligibility[tag] = state
    windows = window_oracle(inputs, centers, identity)
    groups = {}
    for adduct in SHIFTS:
        for stage in ('measured', 'train_identity_unseen', 'train_and_apex_identity_unseen', 'and_scaffold_unseen'):
            keys = [key for key, flags in eligibility.items() if key[0] == adduct and (
                stage == 'measured' or flags[0] and (stage == 'train_identity_unseen' or flags[1]
                and (stage == 'train_and_apex_identity_unseen' or flags[2])))]
            groups[f'{adduct}/{stage}'] = dict(cases=len(keys), spectra=sum(len(centers[key]) for key in keys),
                                                acyclic=sum(not eligibility[key][3] for key in keys),
                                                fixed_main_pool_truth_covered=sum(windows[key][1] for key in keys),
                                                fixed_main_pool_candidate_counts=sorted(windows[key][0] for key in keys))
    result = dict(status='audited', competition_submission=False, competition_test_read=False,
                  individual_records_exported=False, author_sha256=author_sha, source=SOURCE, instrument='SCIEX ZenoTOF 7600',
                  source_counts=source_counts, train_sha256=TRAIN_SHA, train_columns=cols, training=dict(train_counts),
                  bank_counts=bank_counts, fixed_main_pool_sha256=POOL_SHA, results=groups,
                  policy='Source and chemistry eligibility audit only. Collapse by measured adduct and score identity. Check non-NIST official train '
                         'raw and normalized structural exposure and generic scaffold, and either legal APEX bank at any precursor. '
                         'The fixed Main exact 10 ppm pool oracle uses no truth insertion or spectral/library prior. '
                         'Spectrum-copy and third-party checkpoint exposure were not assessed. SCIEX acquisition is not a native timsTOF transfer claim.')
    output = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(output)
    print(json.dumps(dict(aggregate_sha256=sha256(output).hexdigest(), results=groups)), flush=True)


def build(out, pin, multi=False):
    refs = HERE.parents[2] / 'data/references'
    receipt_name = 'multims2-source' if multi else 'expolib-author-jsonl'
    receipt = json.loads((refs / f'075-{receipt_name}-2026-11-30.json').read_bytes())
    source, verified = (MULTI_REF, 'VERIFIED_SOURCE') if multi else (SOURCE, 'VERIFIED_ASSET')
    if (receipt['ref'], receipt['status'], receipt['aggregate_sha256']) != (source, verified, pin):
        raise ValueError('Expected the verified exact author-asset receipt')
    slug = MULTI_AUDIT if multi else EXPERIMENT
    owner = source.split('/')[0]
    output = 'multims2_native_holdout.json' if multi else RESULT
    reader = multims_rows if multi else author_rows
    banks = json.loads((refs / '075-li2023-plant-mzvault-coverage-2026-11-29.json').read_bytes())['result']['original_apex']
    fusion = HERE.parent / 'source_rank_fusion'
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    functions = run_path(str(fusion / 'real_trace_build.py'))['functions']
    sys.path.insert(0, str(HERE.parent / 'reference_delta'))
    import mfam_timstof_holdout_eligibility as exposure

    imports = ('from collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import file_digest, sha256\nimport json,re,subprocess,sys\nfrom pathlib import Path\n'
               'inputs = Path("/kaggle/input")')
    names = ('FILE', 'LICENSE', 'SEAL', 'SOURCE', 'SOURCE_MD5', 'RESULT', 'SHIFTS', 'ALIASES', 'ASSETS', 'POOL_SHA', 'POOL_ROWS')
    constants = {name: globals()[name] for name in names}
    constants.update(TRAIN_SHA=exposure.TRAIN_SHA, PROVENANCE=exposure.PROVENANCE, SOURCE=source, RESULT=output,
                     MULTI_SEAL=MULTI_SEAL, MULTI_FILE=MULTI_FILE)
    runtime = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                           functions(fusion / 'sim_pair_real_blind.py', ('checked', 'file_for')),
                           functions(fusion / 'casmi2022_holdout_exposure.py', ('heavy_atoms', 'generic_cores')),
                           functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                           *(getsource(fn) for fn in (exposure.verified_train, exposure.training_metadata, exposure.exposures,
                                                       load_entries, fields_for, first, reader, parse_measured_records,
                                                       apex_identities, window_oracle, scope)),
                           f'scope(Path("/kaggle/input"), Path("/kaggle/working"), {dict(asset=pin,banks=banks)!r}, {reader.__name__})')) + '\n'
    compile(runtime, slug, 'exec')
    ref = f'{owner}/{slug}'
    meta = dict(id=ref, title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[COMPETITION],
                kernel_sources=[source], dataset_sources=[ASSETS, common['WHEEL'] + '/1', *(banks[key]['ref'] for key in ('A', 'B'))],
                docker_image=common['IMAGE'])
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=f'{ref}/1', output=output, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--pin', required=True)
    parser.add_argument('--multi', action='store_true')
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.pin, args.multi)))
