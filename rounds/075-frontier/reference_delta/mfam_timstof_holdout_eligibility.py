"""Count fixed mFam timsTOF holdout cases by official-training exposure."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path


HERE = Path(__file__).resolve().parent
OWNER = 'qingyu1232'
SLUG = 'enveda-075-mfam-timstof-holdout-eligibility'
CENSUS = f'{OWNER}/enveda-075-mfam-massbank-census/1'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
RESULT = 'mfam_timstof_holdout_eligibility.json'
ADDUCTS = {'[M+H]+': 112, '[M-H]-': 123, '[M+Na]+': 6, '[M]+': 6,
           '[M+H-H2O]+': 2, '[M-H2O-H]-': 2, '[M-2H]2-': 1}
PROVENANCE = ('ingest_lib', 'spectrum_id', 'source_library', 'library', 'source')


def verified_train(inputs):
    candidates = {path.resolve() for path in inputs.rglob('train.parquet') if path.is_file()}
    matches = []
    for path in sorted(candidates):
        with path.open('rb') as handle:
            if file_digest(handle, 'sha256').hexdigest() == TRAIN_SHA:
                matches.append(path)
    if len(matches) != 1:
        raise ValueError(f'Expected one verified official train.parquet, found {len(matches)} among {len(candidates)}')
    return matches[0]


def census_profiles(inputs, pins, identify, tautomer):
    from rdkit import Chem

    path = file_for(inputs, CENSUS, 'mfam_massbank_census.json')
    seal = json.loads(checked(path, pins['census']))
    if ((seal['status'], seal['source_commit'], seal['payload'], seal['competition_submission']) !=
            ('inventoried', pins['commit'], dict(file=pins['name'], sha256=pins['metadata']), False)):
        raise ValueError('The frozen mFam author census differs')
    rows = json.loads(checked(path.with_name(pins['name']), pins['metadata']))
    if (len(rows) != 252 or len({row['accession'] for row in rows}) != 252
            or len({row['structure_key'] for row in rows}) != 146
            or Counter(row['adduct'] for row in rows) != ADDUCTS
            or not all(row['explicit_ev'] and row['license'] == 'CC BY'
                       and re.search(r'\btims[ -]?tof\s+pro\b', row['instrument'], re.I) for row in rows)):
        raise ValueError('The 252 fixed author acquisitions differ')
    profiles = []
    for row in rows:
        smiles = row['smiles']
        key = identify(smiles)
        if key is None:
            profiles.append((row['adduct'], None, {row['structure_key']}, set()))
            continue
        mol = Chem.MolFromSmiles(smiles)
        Chem.RemoveStereochemistry(mol)
        raw = {row['structure_key'], Chem.MolToInchiKey(mol)[:14]} - {''}
        cores = generic_cores(mol) | generic_cores(tautomer.Canonicalize(mol))
        profiles.append((row['adduct'], key, raw, cores))
    return profiles


def training_metadata(path):
    import pyarrow.parquet as pq

    train = pq.ParquetFile(path)
    sources = [field for field in PROVENANCE if field in train.schema_arrow.names]
    if 'ingest_lib' not in sources:
        raise ValueError('Official train source attribution is missing')
    columns = ['normalized_smiles', 'inchikey14', *sources]
    unique, raw_keys, counts = set(), set(), Counter()
    for batch in train.iter_batches(columns=columns, batch_size=32768):
        counts['rows'] += len(batch)
        for smiles, raw, *origin in zip(*(col.to_pylist() for col in batch.columns), strict=True):
            if any('nist' in str(value or '').casefold() for value in origin):
                counts['explicit_nist_excluded_rows'] += 1
                continue
            counts['eligible_metadata_rows'] += 1
            if raw:
                raw_keys.add(raw.upper())
            if not smiles:
                counts['missing_smiles_rows'] += 1
            else:
                unique.add(smiles)
    if counts['rows'] != train.metadata.num_rows or counts['rows'] != 2539608:
        raise ValueError('The official metadata pass did not reconcile with the fixed row count')
    counts['distinct_smiles'] = len(unique)
    counts['distinct_metadata_raw_keys'] = len(raw_keys)
    return unique, raw_keys, counts, columns


def exposures(path, profiles, identify, tautomer):
    from rdkit import Chem

    smiles_set, raw_keys, counts, columns = training_metadata(path)
    targets = {key for _, key, _, _ in profiles if key is not None}
    target_heavy = {key[1] for key in targets}
    target_cores = set().union(*(cores for _, _, _, cores in profiles))
    target_raw = set().union(*(raw for _, _, raw, _ in profiles))
    raw_hits, metric_hits, raw_core_hits = target_raw & raw_keys, set(), set()
    unresolved_identity = set()
    for smiles in smiles_set:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            counts['unparseable_train_smiles'] += 1
            continue
        Chem.RemoveStereochemistry(mol)
        composition = heavy_atoms(mol)
        if composition in target_heavy:
            key = identify(smiles)
            if key is None:
                unresolved_identity.add(composition)
            elif key in targets:
                metric_hits.add(key)
            raw_key = Chem.MolToInchiKey(mol)[:14]
            if raw_key in target_raw:
                raw_hits.add(raw_key)
        if len(raw_core_hits) < len(target_cores):
            try:
                raw_core_hits.update(generic_cores(mol) & target_cores)
            except (RuntimeError, ValueError):
                counts['unresolved_raw_scaffold_train_smiles'] += 1

    canonical_needed = set().union(*(cores for _, key, raw, cores in profiles
                                   if key is not None and key not in metric_hits
                                   and raw.isdisjoint(raw_hits) and cores.isdisjoint(raw_core_hits)))
    canonical_hits = set()
    for smiles in smiles_set:
        if canonical_needed <= canonical_hits:
            break
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetRingInfo().NumRings():
            continue
        Chem.RemoveStereochemistry(mol)
        try:
            canonical_hits.update(generic_cores(tautomer.Canonicalize(mol)) & canonical_needed)
            counts['canonical_scaffold_train_smiles'] += 1
        except (RuntimeError, ValueError):
            counts['unresolved_canonical_scaffold_train_smiles'] += 1
    counts['raw_target_scaffolds_observed'] = len(raw_core_hits)
    counts['canonical_target_scaffolds_needed'] = len(canonical_needed)
    counts['canonical_target_scaffolds_observed'] = len(canonical_hits)
    return raw_hits, metric_hits, raw_core_hits | canonical_hits, unresolved_identity, counts, columns


def aggregate(profiles, raw_hits, metric_hits, core_hits, unresolved, counts):
    names = ('source', 'metric_usable', 'raw_unseen', 'metric_unseen', 'identity_unseen',
             'scaffold_unseen_among_identity_unseen', 'strictly_resolved')
    groups = defaultdict(lambda: {name: (Counter(), set(), set()) for name in names})
    complete_train = not any(counts[key] for key in (
        'missing_smiles_rows', 'unparseable_train_smiles', 'unresolved_raw_scaffold_train_smiles',
        'unresolved_canonical_scaffold_train_smiles',
    ))
    for add, key, raw, cores in profiles:
        unseen_raw = raw.isdisjoint(raw_hits)
        unseen_metric = key is not None and key not in metric_hits
        unseen_id = unseen_raw and unseen_metric
        unseen_scaffold = unseen_id and bool(cores) and cores.isdisjoint(core_hits)
        resolved = unseen_scaffold and complete_train and key[1] not in unresolved
        for group in (groups['all'], groups[add]):
            for name, keep in zip(names, (True, key is not None, unseen_raw, unseen_metric, unseen_id,
                                          unseen_scaffold, resolved), strict=True):
                if keep:
                    values, identities, scaffold_keys = group[name]
                    values['records'] += 1
                    if key is not None:
                        identities.add(key)
                    scaffold_keys.update(cores)
    return {name: {stage: dict(records=counts['records'], metric_structures=len(ids), generic_scaffold_keys=len(cores))
                   for stage, (counts, ids, cores) in group.items()} for name, group in groups.items()}


def run(inputs, out, pins):
    from rdkit import RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    tautomer = rdMolStandardize.TautomerEnumerator()
    path = verified_train(inputs)
    profiles = census_profiles(inputs, pins, identify, tautomer)
    raw, metric, cores, unresolved, counts, columns = exposures(path, profiles, identify, tautomer)
    grouped = aggregate(profiles, raw, metric, cores, unresolved, counts)
    report = dict(status='audited', census=CENSUS, source_commit=pins['commit'], census_sha256=pins['census'],
                  census_records=252, census_original_connectivities=146, train_sha256=TRAIN_SHA,
                  train_rows=counts['rows'], train_columns=columns, rdkit=rdBase.rdkitVersion,
                  train_metadata=dict(counts), unresolved_identity_compositions=len(unresolved), counts=grouped,
                  train_query_or_test_read=False, peak_arrays_decoded=False, individual_records_exported=False,
                  evaluated_queries=0, competition_submission=False,
                  scope='Official train metadata only. Explicit NIST rows are excluded from structural comparison. '
                        'Candidate raw and stereo-free canonical tautomer connectivities both must be unseen. '
                        'Strict comparisons exclude acyclic candidates and missing or unresolved training metadata. '
                        'Generic Murcko cores with and without terminal branches are compared before and after '
                        'tautomer normalization. Reference-bank and checkpoint exposure are outside this audit.')
    print(json.dumps(dict(aggregate_sha256=emit(out / RESULT, report), counts=grouped['all'])), flush=True)


def build(out):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    fusion = HERE.parent / 'source_rank_fusion'
    functions = run_path(str(fusion / 'real_trace_build.py'))['functions']
    receipt = json.loads((HERE.parents[2] / 'data/references/075-mfam-massbank-census-2026-11-30.json').read_text())
    result = receipt['result']
    if ((receipt['ref'], receipt['status'], receipt['kaggle_status'], result['status']) !=
            (CENSUS, 'VERIFIED_CENSUS', 'COMPLETE', 'inventoried') or result['retained']['adducts'] != ADDUCTS):
        raise ValueError('Expected the sealed same-owner author census')
    pins = dict(census=receipt['aggregate_sha256'], metadata=result['payload']['sha256'],
                name=result['payload']['file'], commit=result['source_commit'])
    constants = ('CENSUS', 'TRAIN_SHA', 'RESULT', 'ADDUCTS', 'PROVENANCE')
    src = '\n\n'.join((
        'from collections import Counter, defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import file_digest, sha256\nimport json, re, subprocess, sys\nfrom pathlib import Path',
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        functions(fusion / 'sim_pair_real_blind.py', ('checked', 'file_for')),
        functions(fusion / 'casmi2022_holdout_exposure.py', ('heavy_atoms', 'generic_cores')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'multims2_reference_probe.py', ('emit',)),
        *(getsource(fn) for fn in (verified_train, census_profiles, training_metadata, exposures, aggregate, run)),
        'inputs = Path("/kaggle/input")', common['METRIC_BOOTSTRAP'],
        f'run(inputs, Path("/kaggle/working"), {pins!r})',
    )) + '\n'
    compile(src, SLUG, 'exec')
    ref = f'{OWNER}/{SLUG}'
    meta = dict(id=ref, title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[COMPETITION],
                kernel_sources=[CENSUS], dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(src)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=ref + '/1', output=RESULT, runtime_sha256=sha256(src.encode()).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), timeout_seconds=3600)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args().out), indent=2))
