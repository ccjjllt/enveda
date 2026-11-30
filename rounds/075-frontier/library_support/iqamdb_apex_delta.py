"""Package an offline IQAMDB coverage audit against pinned spectrum metadata."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
from inspect import getsource
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path
import sys
from time import perf_counter

FRONTIER = Path(__file__).resolve().parents[1]
ROOT = FRONTIER.parents[1]

from li2023_mzvault_coverage import BANK_COLUMNS, BANK_COUNTS, polarity, precursor
from msnlib_v8_query_coverage import LIBRARIES, TRAIN, TRAIN_SHA, digest, exact_overlap, mounted
from iqamdb_gnps_acquire import ADDUCT_COUNTS, PROJECTION, SEAL

REF = 'jiyujia/enveda-075-iqamdb-gnps-assets/1'
SLUG = 'enveda-075-iqamdb-apex-delta'
RESULT = 'iqamdb_apex_delta.json'
ROWS = 'iqamdb_apex_delta_rows.json'
ADDUCT = '[M+H]+'
TOLERANCE_DA = 0.02
ACCESSION_NAMES = {'spectrumid', 'spectrumaccession', 'spectralaccession', 'gnpsspectrumid',
                   'gnpsaccession', 'sourcespectrumid', 'sourcespectrumaccession',
                   'sourcespectralaccession', 'libraryspectrumid', 'libraryaccession',
                   'accession', 'recordid', 'sourceid'}
ADDUCT_NAMES = {'adduct', 'reported_adduct', 'precursor_adduct', 'precursor_type', 'precursortype',
                'ion_type', 'iontype', 'adduct_type'}
KEY_NAMES = {'inchikey', 'inchikey14', 'full_inchikey', 'inchi_key', 'inchi_key14', 'inchiaux'}


def accession(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if re.fullmatch(r'CCMSLIB[0-9]+', value) else None


def declared_adduct(row, columns):
    values = set()
    for field in columns:
        value = row[field]
        if isinstance(value, str) and value.strip().lower() not in ('', 'none', 'unknown', 'na', 'n/a', 'null'):
            values.add(re.sub(r'\s+', '', value).upper())
    values = {ADDUCT.upper() if value in {'M+H', 'M+H+', '[M+H]1+', ADDUCT.upper()} else value
              for value in values}
    return next(iter(values)) if len(values) == 1 else None, len(values) > 1


def source_fields(table):
    names = table.schema_arrow.names
    return (
        [name for name in names if re.sub('[^a-z0-9]', '', name.lower()) in ACCESSION_NAMES],
        [name for name in names if name.lower() in ADDUCT_NAMES],
        [name for name in names if name.lower() in KEY_NAMES],
    )


def accession_census(row, fields, query_ids, counts, matches):
    for field in fields:
        value = row[field]
        if isinstance(value, str) and value.strip():
            counts[field]['nonempty_rows'] += 1
        source_id = accession(value)
        if source_id:
            counts[field]['ccmslib_namespace_rows'] += 1
        if source_id in query_ids:
            counts[field]['matched_rows'] += 1
            matches[source_id][field] += 1


def reference_census(inputs, spec, bank, targets, query_by_identity, query_ids, raw_keys, identify):
    import pyarrow.parquet as pq

    ref, filename, pin = spec
    path = mounted(inputs, ref, filename, pin)
    table = pq.ParquetFile(path)
    names = table.schema_arrow.names
    ids, adducts, keys = source_fields(table)
    matches, raw_matches, provenance, row_hits = defaultdict(Counter), defaultdict(Counter), defaultdict(set), defaultdict(Counter)
    id_counts = {field: Counter() for field in ids}
    row_counts = Counter()
    is_train = bank == 'official_train'
    if is_train:
        smile, source = 'normalized_smiles', ('ingest_lib',)
        columns = [smile, *source, *ids]
    else:
        smile, mass, mode, source, subset = BANK_COLUMNS[bank]
        columns = [smile, mass, mode, *source, *ids, *adducts, *keys]
        if subset:
            columns.append(subset)
        if table.metadata.num_rows != BANK_COUNTS[bank]:
            raise ValueError(f'Pinned APEX {bank} spectrum row count changed')
    columns = list(dict.fromkeys(columns))

    if not set(columns) <= set(names):
        raise ValueError(f'Pinned reference metadata schema changed: {ref}/{filename}')
    for batch in table.iter_batches(batch_size=16384, columns=columns):
        for row in batch.to_pylist():
            accession_census(row, ids, query_ids, id_counts, matches)
            literal = row[smile]
            if literal:
                provenance[literal].update(str(row[col]) for col in source if row[col])
            if is_train:
                continue
            for field in keys:
                value = row[field]
                if not isinstance(value, str):
                    continue
                value = value.strip().upper()
                if re.fullmatch(r'[A-Z]{14}-[A-Z]{10}-[A-Z]', value):
                    row_counts[f'{field}:full_raw_key_rows'] += 1
                    if value in raw_keys[0]:
                        raw_matches[value][f'{field}:full_raw_key'] += 1
                if re.fullmatch(r'[A-Z]{14}(?:-[A-Z]{10}-[A-Z])?', value):
                    row_counts[f'{field}:raw_key_prefix_rows'] += 1
                    if value[:14] in raw_keys[1]:
                        raw_matches[value[:14]][f'{field}:raw_key_prefix'] += 1

    # Narrow exact structure normalization to reference strings sharing a target heavy-atom composition.
    reference_rows = ((literal, '', (literal,)) for literal in provenance)
    exact_literals, checked = exact_overlap(reference_rows, targets, identify, bank)
    overlap = {identity: set().union(*(provenance[literal] for literal in literals))
               for identity, literals in exact_literals.items()}
    if not is_train:
        overlap_smiles = {literal: identity for identity, literals in exact_literals.items() for literal in literals}
        for batch in table.iter_batches(batch_size=16384, columns=[smile, mass, mode, *adducts]):
            for row in batch.to_pylist():
                mz, ion = precursor(row[mass]), polarity(row[mode])
                adduct, conflicting = declared_adduct(row, adducts)
                if mz is not None and ion == '+':
                    row_counts['positive_with_recorded_precursor'] += 1
                    if adduct == ADDUCT.upper():
                        row_counts['positive_with_recorded_m_plus_h_and_precursor'] += 1
                if conflicting:
                    row_counts['conflicting_adduct_rows'] += 1
                identity = overlap_smiles.get(row[smile])
                if identity is None or mz is None:
                    continue
                for query in query_by_identity[identity]:
                    for role in ('selected', 'experimental'):
                        query_mz = query[f'precursor_mz_{role}']
                        if query_mz is None or abs(mz - query_mz) > TOLERANCE_DA:
                            continue
                        counts = row_hits[query['spectrum_id']]
                        counts[f'{role}:any_polarity_precursor'] += 1
                        if ion == '+':
                            counts[f'{role}:same_polarity_precursor'] += 1
                            relation = ('same_recorded_adduct' if adduct == ADDUCT.upper() else
                                        'unknown_or_conflicting_adduct' if adduct is None else 'different_recorded_adduct')
                            counts[f'{role}:{relation}'] += 1
    return dict(overlap=overlap, accession_matches=matches, raw_matches=raw_matches, precursor_matches=row_hits,
                ref=ref, file=filename, sha256=pin, rows=table.metadata.num_rows, schema=names,
                consumed_columns=columns, accession_fields=id_counts, adduct_fields=adducts if not is_train else [],
                raw_key_fields=keys if not is_train else [], counts=row_counts, exact_overlap_diagnostics=checked)


def run(inputs, out, receipt_sha, projection_sha):
    from rdkit import RDLogger

    started = perf_counter()
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    seal = json.loads(mounted(inputs, REF, SEAL, receipt_sha).read_bytes())
    records = json.loads(mounted(inputs, REF, PROJECTION, projection_sha).read_bytes())
    if (seal['status'] != 'sealed' or seal['artifacts']['rows']['sha256'] != projection_sha
            or Counter(row['recorded_adduct'] for row in records) != ADDUCT_COUNTS):
        raise ValueError('The previously verified IQAMDB projection census changed')
    query = [row for row in records if row['recorded_adduct'] == ADDUCT]
    query_ids, query_by_identity = set(), defaultdict(list)
    raw_keys = ({row['supplied_inchikey'] for row in query}, {row['supplied_inchikey'][:14] for row in query})
    for row in query:
        if row['recorded_ion_mode'] != 'Positive' or not accession(row['spectrum_id']):
            raise ValueError('Unexpected recorded polarity or accession')
        query_ids.add(row['spectrum_id'])
        key = identify(row['smiles'])
        row['identity'] = key
        if key is not None:
            query_by_identity[key].append(row)
    if len(query_ids) != len(query):
        raise ValueError('The IQAMDB primary cohort must have unique accessions')
    targets = set(query_by_identity)
    specs = dict(zip(('A', 'B'), LIBRARIES, strict=True))
    specs['official_train'] = (TRAIN, 'train.parquet', TRAIN_SHA)
    books = {bank: reference_census(inputs, spec, bank, targets, query_by_identity, query_ids, raw_keys, identify)
             for bank, spec in specs.items()}
    rows, counters = [], defaultdict(Counter)
    for row in query:
        query_id, identity, raw = row['spectrum_id'], row['identity'], row['supplied_inchikey']
        evidence = {}
        for bank, book in books.items():
            accessions = book['accession_matches'].get(query_id, {})
            precursors = book['precursor_matches'].get(query_id, {})
            raw_full = {k: v for k, v in book['raw_matches'].get(raw, {}).items() if k.endswith(':full_raw_key')}
            raw_prefix = {k: v for k, v in book['raw_matches'].get(raw[:14], {}).items() if k.endswith(':raw_key_prefix')}
            evidence[bank] = dict(exact_accession_matches=accessions, normalized_identity_seen=identity in book['overlap'],
                                  matched_identity_source_values=sorted(book['overlap'].get(identity, ())),
                                  recorded_precursor_matches=precursors, raw_key_diagnostic_full=raw_full,
                                  raw_key_diagnostic_prefix=raw_prefix)
            counters[bank]['spectra_with_accession_overlap'] += bool(accessions)
            counters[bank]['spectra_with_identity_overlap'] += identity in book['overlap']
            counters[bank]['spectra_with_full_raw_key_overlap'] += bool(raw_full)
            counters[bank]['spectra_with_raw_key_prefix_overlap'] += bool(raw_prefix)
            for key, count in precursors.items():
                counters[bank][f'spectra_with_{key}'] += bool(count)
        rows.append(dict(spectrum_id=query_id, official_identity=identity, supplied_inchikey_diagnostic=raw,
                         selected_precursor_mz=row['precursor_mz_selected'],
                         experimental_precursor_mz=row['precursor_mz_experimental'], evidence=evidence))

    union = set(books['A']['overlap']) | set(books['B']['overlap'])
    train = set(books['official_train']['overlap'])
    all_accessions = set(books['A']['accession_matches']) | set(books['B']['accession_matches'])
    new = targets - union
    sources = {}
    for bank, book in books.items():
        sources[bank] = {k: v for k, v in book.items() if k not in ('overlap', 'accession_matches', 'raw_matches', 'precursor_matches')}
        has_ccmslib = any(counts['ccmslib_namespace_rows'] for counts in book['accession_fields'].values())
        sources[bank].update(matched_distinct_identities=len(book['overlap']), query_spectrum_counts=counters[bank],
                             exact_accession_namespace_observed=has_ccmslib,
                             declared_same_adduct_positive_precursor_observed=(
                                 bool(book['counts']['positive_with_recorded_m_plus_h_and_precursor'])
                                 if bank != 'official_train' else None))
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    table.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
    report = dict(status='audited', role='private_offline_reference_coverage_metadata', benchmark_labels_read=False,
                  competition_submission=False, source_kernel=REF, source_receipt_sha256=receipt_sha,
                  source_projection_sha256=projection_sha,
                  scope=dict(acquisition_rows=len(records), recorded_adduct=ADDUCT, recorded_polarity='Positive',
                             query_spectra=len(query), output_spectra=len(rows), distinct_supplied_raw_keys=len(raw_keys[0]),
                             spectra_without_official_identity=sum(row['identity'] is None for row in query),
                             distinct_metric_identities=len(targets), tolerance_da=TOLERANCE_DA,
                             exact_accession='Literal CCMSLIB namespace token in listed fields after trimming. '
                                             'Fields without CCMSLIB entries cannot establish source-accession coverage.',
                             precursor_match='Same normalized identity, recorded precursor within tolerance, recorded positive '
                                             'polarity and one consistent declared adduct. Selected and experimental audited separately.',
                             training='Official train source spectrum IDs and normalized structure metadata only. '
                                      'The official spectrum_id is a source accession only when it preserves the CCMSLIB namespace. '
                                      'No test, held-query table, benchmark labels or training peaks opened.',
                             peaks_compared=False),
                  sources=sources, aggregate=dict(distinct_identities_seen_apex=len(union), distinct_identities_new_to_apex=len(new),
                          distinct_apex_new_identities_seen_train=len(new & train),
                          distinct_identities_absent_apex_and_train=len(new - train),
                          spectra_with_any_apex_accession_overlap=len(all_accessions),
                          spectra_with_exact_train_ccmslib_overlap=len(books['official_train']['accession_matches']),
                          spectra_with_any_apex_identity_overlap=sum(row['identity'] in union for row in query),
                          spectra_with_identity_new_to_apex=sum(row['identity'] in new for row in query),
                          spectra_with_positive_and_same_adduct_selected_precursor=sum(
                              any(row['evidence'][bank]['recorded_precursor_matches'].get('selected:same_recorded_adduct', 0)
                                  for bank in ('A', 'B')) for row in rows),
                          spectra_with_positive_and_same_adduct_experimental_precursor=sum(
                              any(row['evidence'][bank]['recorded_precursor_matches'].get('experimental:same_recorded_adduct', 0)
                                  for bank in ('A', 'B')) for row in rows)),
                  rows_sha256=digest(table), seconds=round(perf_counter() - started, 3))
    (out / RESULT).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(report['aggregate']), flush=True)


def build(out):
    receipt = json.loads((ROOT / 'data/references/075-iqamdb-gnps-assets-2026-11-29.json').read_bytes())
    receipt_sha, artifact = receipt['seal_sha256'], receipt['seal']['artifacts']['rows']
    if (receipt['status'] != 'VERIFIED' or receipt['ref'] != REF or artifact['file'] != PROJECTION
            or not all(re.fullmatch('[0-9a-f]{64}', x) for x in (receipt_sha, artifact['sha256']))):
        raise ValueError('The exact mounted IQAMDB projection must be verified first')
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    identity_function = run_path(str(FRONTIER / 'virtual_np/c39_request_cache.py'))['identity_function']
    constants = ('LIBRARIES', 'TRAIN', 'TRAIN_SHA', 'BANK_COLUMNS', 'BANK_COUNTS', 'ADDUCT_COUNTS', 'PROJECTION',
                 'SEAL', 'REF', 'RESULT', 'ROWS', 'ADDUCT', 'TOLERANCE_DA', 'ACCESSION_NAMES', 'ADDUCT_NAMES', 'KEY_NAMES')
    header = ('from collections import Counter, defaultdict\nfrom functools import lru_cache\n'
              'from hashlib import file_digest\nimport json, re, subprocess, sys\nfrom math import isfinite\n'
              'from pathlib import Path\nfrom time import perf_counter\ninputs = Path("/kaggle/input")')
    runtime_constants = {name: globals()[name] for name in constants}
    for name in ('ACCESSION_NAMES', 'ADDUCT_NAMES', 'KEY_NAMES'):
        runtime_constants[name] = tuple(sorted(runtime_constants[name]))
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'],
                          '\n'.join(f'{name} = {value!r}' for name, value in runtime_constants.items()),
                          *(getsource(fn) for fn in (digest, mounted, identity_function, exact_overlap, polarity, precursor,
                              accession, declared_adduct, source_fields, accession_census, reference_census, run)),
                          f'run(inputs, Path("/kaggle/working"), {receipt_sha!r}, {artifact["sha256"]!r})\n'))
    compile(runtime, SLUG, 'exec')
    datasets = [common['WHEEL'] + '/1', *(spec[0] for spec in LIBRARIES)]
    config = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python',
                  kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                  competition_sources=[TRAIN], dataset_sources=datasets, kernel_sources=[REF],
                  docker_image=common['IMAGE'])
    metadata = json.dumps(config, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(metadata)
    print(json.dumps(dict(ref=config['id'] + '/1', outputs=[RESULT, ROWS], package=str(out), acquisition=REF,
                          receipt_sha256=receipt_sha, projection_sha256=artifact['sha256'],
                          runtime_sha256=sha256(runtime.encode()).hexdigest(),
                          metadata_sha256=sha256(metadata.encode()).hexdigest())))


if __name__ == '__main__':
    build(Path(sys.argv[1]))
