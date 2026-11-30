"""Build a bounded, public-only GNPS accession provenance pilot for Kaggle."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
PRIOR = '075-harmonized-gnps-direct-assets-v2-2026-11-30.json'
PILOT_SLUG = 'enveda-075-harmonized-gnps-legacy-pilot'
LEGACY_API = 'https://external.gnps2.org/gnpslibrary'
GNPS_API_DOCS = 'https://ccms-ucsd.github.io/GNPSDocumentation/api/'
PILOT_LIBRARIES = ('ECRFS_DB', 'ELIXDB-LICHEN-DATABASE', 'GNPS-COLLECTIONS-MISC', 'AASDB',
                   'GNPS-NIH-CLINICALCOLLECTION2')
MAX_BYTES = 300_000_000
MAX_SECONDS = 1500
MAX_LEGACY_BYTES = 20_000_000
LEGACY_SEAL = 'harmonized_gnps_legacy_pilot.json'


def strict_study(record, accounting):
    import re

    declared = values(record, *STUDY_FIELDS['source_dataset_accession'])
    usis = values(record, *STUDY_FIELDS['source_usi'])
    studies = {value for value in declared if DATASET_ACCESSION.fullmatch(value)}
    for usi in usis:
        match = re.fullmatch(r'mzspec:(MSV[0-9]{9}|PXD[0-9]{6}):[^:]+:(?:scan|index|nativeId):[^:]+(?::.+)?', usi)
        if match:
            studies.add(match[1])
    accounting['explicit_study_field'] += bool(declared)
    accounting['explicit_usi_field'] += bool(usis)
    accounting['filename_present'] += bool(one(record, *STUDY_FIELDS['source_file']))
    accounting['task_present'] += bool(one(record, *STUDY_FIELDS['source_task']))
    if len(studies) > 1:
        accounting['strict_study_conflict'] += 1
        return None, False
    return next(iter(studies), None), True


def study_candidate(identifier, release, original, slim, library, receipt, accounting):
    key = release[0]
    keys = values(original, 'InChIKey_smiles', 'InChIKey_inchi', 'inchikey', 'InChIKey')
    slim_keys = values(slim, 'InChIKey_smiles', 'InChIKey_inchi', 'inchikey', 'InChIKey')
    if keys != {key} or (slim_keys and slim_keys != {key}):
        accounting['full_inchikey_conflict_or_missing'] += 1
        return None
    source_context = ' '.join(str(original.get(name, '')) for name in (
        *STUDY_FIELDS['source_file'], *STUDY_FIELDS['source_pi'], *STUDY_FIELDS['source_data_collector']))
    if UNSAFE_LIBRARY.search(source_context.upper()):
        accounting['excluded_source_context'] += 1
        return None
    published_class = release[3]
    if published_class and published_class.casefold() == 'gold':
        published_class = '1'
    anchor = (key[:14], *release[1:3], published_class, release[4])
    row = compare(identifier, anchor, original, slim, library, receipt, accounting)
    if row is None:
        return None
    study, unambiguous = strict_study(original, accounting)
    if not unambiguous:
        return None
    row['source_study'] = study
    row['source_full_inchikey'] = key
    return row


def pilot(out, frozen):
    import pyarrow as pa
    import pyarrow.parquet as pq

    started = monotonic()
    budget = dict(bytes=0, deadline=started + MAX_SECONDS)
    catalog_counts, counts, source_counts = Counter(), Counter(), Counter()
    joined, owners, conflicts = {}, {}, set()
    report = dict(status='acquisition_failed', method='official_legacy_exact_accession_pilot',
                  requested_libraries=list(frozen), license_policy=LICENSE_URL, standard_evidence=STANDARD_URL,
                  api_documentation=GNPS_API_DOCS, complete_library_coverage=False,
                  legacy_acquisition_proof='Explicit MSV or PXD accession or acquisition USI in the original record',
                  release=dict(record=RECORD, license='CC-BY-4.0', sha256=RELEASE_SHA, bytes=RELEASE_BYTES),
                  catalog={}, libraries={}, counts={}, output=None, competition_inputs=False,
                  competition_submission=False, spectra_exported=False, peak_arrays_exported=False)
    with TemporaryDirectory(prefix='gnps-legacy-pilot-') as scratch:
        path = Path(scratch) / 'public.tmp'
        try:
            report['catalog'] = fetch(CATALOG, path, 4_000_000, budget)
            libraries = catalog_entries(path, catalog_counts)
            archive = fetch(f'{RECORD}/files/{FILE}?download=1', path, RELEASE_BYTES, budget)
            if (archive['sha256'], archive['bytes']) != (RELEASE_SHA, RELEASE_BYTES):
                raise ValueError('The pinned harmonized release changed')
            report['release'].update(archive)
            release = read_release(path, source_counts)
        except (ValueError, OSError, RuntimeError) as error:
            report['error'] = str(error)
            release = {}
        counts['release_gnps_with_valid_anchor_metadata'] = len(release)
        for library, pin in frozen.items():
            if not release:
                break
            accounting = Counter()
            entry = report['libraries'][library] = dict(status='unavailable', frozen_slim=pin,
                                                        legacy_url=f'{LEGACY_API}/{library}.json')
            try:
                if library not in libraries or libraries[library]['catalog_rows'] != pin['catalog_rows']:
                    raise ValueError('The requested standard library has changed membership metadata')
                entry['slim'] = fetch(libraries[library]['slim_url'], path, pin['bytes'], budget)
                if (entry['slim']['sha256'], entry['slim']['bytes']) != (pin['sha256'], pin['bytes']):
                    raise ValueError('The official GNPS2 Slim bytes differ from the frozen control')
                slim, entry['slim_rows'], entry['slim_ccmslib_rows'] = collect(
                    path, release, library, True, conflicts, accounting)
                entry['exact_release_ids'] = len(slim)
                if (entry['slim_rows'], len(slim)) != (pin['catalog_rows'], pin['exact_release_ids']):
                    raise ValueError('The official GNPS2 row count or published-release intersection changed')
                for identifier in slim:
                    if owners.setdefault(identifier, library) != library:
                        conflicts.add(identifier)
                entry['legacy'] = fetch(entry['legacy_url'], path, MAX_LEGACY_BYTES, budget)
                original, entry['legacy_rows'], entry['legacy_ccmslib_rows'] = collect(
                    path, slim, library, False, conflicts, accounting)
                entry['exact_legacy_ids'] = len(original)
                accounting['missing_legacy_record'] += len(slim.keys() - original.keys())
                for identifier, record in original.items():
                    if identifier not in conflicts:
                        row = study_candidate(identifier, release[identifier], record, slim[identifier], library,
                                              entry['legacy'], accounting)
                        if row:
                            joined[identifier] = row
                entry['status'] = 'checked'
            except (ValueError, OSError) as error:
                entry['error'] = str(error)
            entry['checks'] = dict(accounting)
            counts.update(accounting)
            print(f'{library}: {entry["status"]}, {entry.get("exact_legacy_ids", 0)} exact legacy IDs', flush=True)

    counts['ambiguous_or_conflicting_pilot_accessions'] = len(conflicts)
    rows = [joined[identifier] for identifier in sorted(joined.keys() - conflicts)]
    confirmed = [row for row in rows if row['source_study']]
    counts['verified_standard_rows'] = len(rows)
    counts['verified_rows_with_confirmed_study_accession'] = len(confirmed)
    for entry in report['libraries'].values():
        entry['verified_standard_rows'] = 0
        entry['confirmed_study_rows'] = 0
    for row in rows:
        entry = report['libraries'][row['source_library']]
        entry['verified_standard_rows'] += 1
        entry['confirmed_study_rows'] += bool(row['source_study'])
    if confirmed:
        schema = pa.schema([(name, pa.float64() if name in {'precursor_mz', 'release_precursor_mz'} else pa.string())
                            for name in confirmed[0]])
        path = out / ASSET
        pq.write_table(pa.Table.from_pylist(confirmed, schema=schema), path, compression='zstd')
        with path.open('rb') as stream:
            digest = file_digest(stream, 'sha256')
        report['output'] = dict(file=ASSET, rows=len(confirmed), sha256=digest.hexdigest(), bytes=path.stat().st_size,
                                fields=schema.names)
        report['status'] = 'sealed'
    elif any(entry['status'] == 'checked' for entry in report['libraries'].values()):
        report['status'] = 'no_confirmed_study'
    report.update(counts=dict(counts), catalog_counts=dict(catalog_counts), release_sources=dict(source_counts),
                  downloaded_bytes=budget['bytes'], elapsed_seconds=monotonic() - started,
                  checked_all_pilot_libraries=len(report['libraries']) == len(frozen) and
                  all(entry['status'] == 'checked' for entry in report['libraries'].values()))
    (out / LEGACY_SEAL).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                  encoding='utf-8')
    print(json.dumps(dict(status=report['status'], counts=report['counts'], output=report['output']),
                     allow_nan=False), flush=True)


def build(out, owner):
    from inspect import getsource

    receipt = json.loads((REFS / PRIOR).read_bytes())
    previous = receipt['result']
    if previous['status'] != 'no_verified_records' or previous['counts']['release_gnps_with_valid_anchor_metadata'] != 389199:
        raise ValueError('Use the original completed GNPS2 accession census')
    frozen = {}
    for name in PILOT_LIBRARIES:
        sealed = previous['libraries'][name]
        if sealed['source'] != 'GNPS' or sealed['category'] != 'Standard' or not sealed['exact_release_ids']:
            raise ValueError('A pilot library lacks a previous exact official intersection')
        frozen[name] = dict(catalog_rows=sealed['catalog_rows'], exact_release_ids=sealed['exact_release_ids'],
                            bytes=sealed['slim']['bytes'], sha256=sealed['slim']['sha256'])
    source = (HERE / 'harmonized_gnps_direct_assets.py').read_text(encoding='utf-8')
    source = source[:source.index('\ndef build_asset(out):')]
    old = "key = inchikey(fields.get('INCHIKEY'))"
    if source.count(old) != 1:
        raise ValueError('The pinned release identity loader changed')
    source = source.replace(old, "value = fields.get('INCHIKEY')\n                key = value if inchikey(value) else None")
    vars_used = 'LEGACY_API', 'GNPS_API_DOCS', 'MAX_SECONDS', 'MAX_LEGACY_BYTES', 'LEGACY_SEAL'
    constants = '\n'.join(f'{name} = {globals()[name]!r}' for name in vars_used)
    constants += f'\nBYTE_LIMIT = {MAX_BYTES}'
    runtime = '\n\n'.join((source, constants, *map(getsource, (strict_study, study_candidate, pilot)),
                          f'pilot(Path("/kaggle/working"), {frozen!r})\n'))
    compile(runtime, PILOT_SLUG, 'exec')
    image = run_path(str(HERE.parent / 'virtual_np/build.py'))['IMAGE']
    metadata = dict(id=f'{owner}/{PILOT_SLUG}', title=PILOT_SLUG, language='python', kernel_type='script',
                    code_file='run.py', is_private=True, enable_gpu=False, enable_internet=True, kernel_sources=[],
                    competition_sources=[], dataset_sources=[], docker_image=image)
    raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime, encoding='utf-8')
    (out / 'kernel-metadata.json').write_text(raw, encoding='utf-8')
    return dict(ref=f'{owner}/{PILOT_SLUG}/1', seal=LEGACY_SEAL, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), frozen=frozen)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', default='jiyujia')
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.owner)))
