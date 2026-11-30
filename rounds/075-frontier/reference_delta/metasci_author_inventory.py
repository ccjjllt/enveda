"""Inventory public author metadata for the MetaSci timsTOF reference-standard deposit."""

from collections import Counter
from contextlib import closing
import csv
import ftplib
from hashlib import sha256
from html import unescape
from io import StringIO
import json
import math
from pathlib import Path, PurePosixPath
import re
from ssl import create_default_context
from time import sleep
from urllib.parse import quote, unquote

import requests


ACCESSION = 'MSV000101494'
TASK = '73cad9eec7364589b55eea8acbe46ae7'
BASE = 'https://massive.ucsd.edu/ProteoSAFe/'
SOURCE = BASE + 'dataset.jsp?accession=' + ACCESSION
INDEX = [
    BASE + 'dataset_files.jsp?task=' + TASK,
    'https://massiveproxy.gnps2.org/ftpfilelog/datasets/' + ACCESSION + '/files?format=txt',
    'https://massiveproxy.gnps2.org/ftpfilelog/datasets/' + ACCESSION + '.json',
]
PRIOR = '0a2fd6b8ca29507e2bd6882bcaebde60f8b0d335d5c19dfaf24ec965f918d05b'
CSV_ROOT = 'search/Search Engine Files/'
MGF_ROOT = 'peak/Peak List Files/'
IDENTITY_COLS = {'Name', 'Formula', 'm/z', 'RT', 'Bucket label'}
POSITIVE = re.compile(r'(?i)(?<![A-Za-z0-9])(?:pos|positive)(?![A-Za-z0-9])')
PRO2 = re.compile(r'(?i)(?<![A-Za-z0-9])(?:pro[ ._+-]*2|timsq?tof)(?![A-Za-z0-9])')
PATH = re.compile(
    r'(?<![\w-])(?P<path>search/Search Engine Files/[^/"<>\r\n]+?\.csv'
    r'|peak/Peak List Files/[^/"<>\r\n]+?\.mgf)(?=["<\r\n\t, ]|$)'
)
CE_FIRST = 'CE 7.1 - Pro 2 PASEF Pos'
INDEX_CAP = 8_000_000
FILE_CAP = 1_000_000
FTP_HOST = 'massive-ftp.ucsd.edu'
FTP_ROOT = f'/v12/{ACCESSION}/'
PROXY = 'https://massiveproxy.gnps2.org/massiveproxy/' + ACCESSION + '/'
PROXY_INTERVAL = 65
TRANSPORT_ERRORS = (*ftplib.all_errors, ValueError, requests.RequestException)
ANCHOR_SHA = 'b552f5f67fa7b1fd7d94684a4721c235b7dafebcf1b50c416ce73049e43e1da3'
# Exact byte counts are from the pinned author file index. Beyond the anchor,
# select the three largest paired positive-ion author tables in that index.
AUTHOR_TABLES = (
    (CE_FIRST, 'Chemical Exposome_7.1_', 586),
    ('FE 5.10 - Pro 2 PASEF Pos', 'Food Exposome_5.10_', 116_187),
    ('CE 9.1 - Pro 2 PASEF Pos', 'Chemical Exposome_9.1_', 84_773),
    ('ME 10.1 - Pro 2 PASEF Pos', 'Microbiota Exposome_10.1_', 68_674),
)
SMALL_STEMS_SHA = '6b894d014f8b37c73f332a0e3ce0cf1599fd9331866470416d1fc6796886895a'
SMALL_FILE_CAP = 1_950
SMALL_COUNT_CAP = 77
SMALL_BYTES_CAP = 160_000
FTPS_INTERVAL = 1.1


def get(session, url, cap, params=None):
    with session.get(url, params=params, stream=True, timeout=(10, 20)) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_content(32_768):
            data.extend(chunk)
            if len(data) > cap:
                raise ValueError('source response exceeds byte cap')
        return bytes(data)


def structured_index_sizes(raw):
    marker = 'var dataset_files = '
    _, found, author_json = raw.partition(marker)
    if not found:
        return None
    parsed, _ = json.JSONDecoder().raw_decode(author_json.lstrip())
    descriptor_prefix = f'f.{ACCESSION}/'
    paths = {}
    for row in parsed['row_data']:
        descriptor = row.get('file_descriptor', '')
        if row.get('type') != 'File' or not descriptor.startswith(descriptor_prefix):
            continue
        path = descriptor.removeprefix(descriptor_prefix)
        if PATH.fullmatch(path):
            size = row.get('size')
            if path in paths and paths[path] != size:
                raise ValueError('conflicting author index lengths for a single path')
            paths[path] = size
    return paths


def index_paths(data):
    raw = data.decode('utf-8')
    structured = structured_index_sizes(raw)
    if structured is not None:
        return sorted(structured)
    raw = unescape(unquote(raw)).replace(r'\/', '/')
    return sorted({x.group('path') for x in PATH.finditer(raw)})


def source_csv(session, path):
    return get(session, BASE + 'DownloadResultFile', FILE_CAP,
               {'file': 'f.' + ACCESSION + '/' + path, 'forceDownload': 'true'})


def author_rows(raw, sample_tag, *, sample_plate=None):
    decoded = raw.decode('utf-8-sig')
    if decoded.lstrip().lower().startswith(('<html', '<!doctype')):
        raise ValueError('the author endpoint returned a web page')
    reader = csv.DictReader(StringIO(decoded))
    columns = {(col or '').strip(): col for col in reader.fieldnames or ()}
    samples = [col for col in columns if sample_tag in col.casefold() and 'blank' not in col.casefold()
               and (sample_plate is None or sample_plate.search(col))]
    blanks = [col for col in columns if 'blank' in col.casefold()]
    totals = Counter()
    leads = []
    for row in reader:
        totals['rows'] += 1
        if not IDENTITY_COLS <= columns.keys():
            continue
        name, formula = [(row.get(columns[col]) or '').strip() for col in ('Name', 'Formula')]
        if not name or not formula:
            continue
        totals['named_formula_rows'] += 1
        try:
            mz, rt = [float(row[columns[col]]) for col in ('m/z', 'RT')]
            if not (math.isfinite(mz) and math.isfinite(rt) and mz > 0 and rt >= 0):
                continue
        except (TypeError, ValueError):
            continue
        totals['named_formula_numeric_rows'] += 1
        if len(samples) != 1 or not blanks:
            continue
        try:
            signal = float(row[columns[samples[0]]] or 0.)
            controls = [float(row[columns[col]] or 0.) for col in blanks]
        except ValueError:
            continue
        if not all(math.isfinite(value) and value >= 0 for value in (signal, *controls)):
            continue
        baseline = max(controls)
        if signal > 0 and signal >= 5 * baseline:
            totals['named_formula_blank_supported_rows'] += 1
            identity = f'{name.casefold()}\t{formula}'
            leads.append(dict(name=name, formula=formula, author_mz=mz, author_rt=rt,
                              identity_sha256=sha256(identity.encode()).hexdigest(),
                              bucket=row.get(columns['Bucket label']), sample_column=samples[0],
                              sample_signal=signal, maximum_blank_signal=baseline))
    return dict(sha256=sha256(raw).hexdigest(), **totals,
                author_label_columns=IDENTITY_COLS <= columns.keys(),
                sample_columns=len(samples), blank_columns=len(blanks)), leads


def describe_csv(raw):
    metrics, leads = author_rows(raw, 'chemical exposome')
    return metrics, {lead['identity_sha256'] for lead in leads}


def ftp_table(ftp, path, size):
    data = bytearray()

    def append(chunk):
        data.extend(chunk)
        if len(data) > size:
            raise ValueError('author table exceeds pinned size')

    ftp.retrbinary('RETR ' + FTP_ROOT + path, append)
    return bytes(data)


def read_author_tables(fetch, interval):
    results, leads = {}, []
    for stem, sample_tag, size in AUTHOR_TABLES:
        path = CSV_ROOT + stem + '.csv'
        if results and interval:
            sleep(interval)
        result = results[stem] = dict(csv=path, declared_bytes=size,
                                      mgf=MGF_ROOT + stem + '.mgf')
        try:
            raw = fetch(path, size)
            if len(raw) != size:
                raise ValueError('author table length disagrees with pinned index')
            if stem == CE_FIRST and sha256(raw).hexdigest() != ANCHOR_SHA:
                raise ValueError('author transport anchor SHA-256 mismatch')
            stats, rows = author_rows(raw, sample_tag.casefold())
            result.update(stats, bytes=len(raw))
            leads.extend(dict(row, stem=stem, csv_sha256=stats['sha256']) for row in rows)
        except requests.HTTPError as exc:
            response = exc.response
            result.update(error=type(exc).__name__, http_status=response.status_code,
                          retry_after=response.headers.get('Retry-After'))
            break
        except TRANSPORT_ERRORS as exc:
            result.update(error=type(exc).__name__, detail=str(exc)[:180])
            break
    return results, leads


def author_transport_pilot(out):
    connect_error = None
    transport = 'anonymous_massive_ftps'
    phase = 'connect'
    try:
        with closing(ftplib.FTP_TLS(context=create_default_context(), timeout=15, encoding='utf-8')) as ftp:
            ftp.connect(FTP_HOST)
            phase = 'tls_login'
            ftp.login()
            ftp.prot_p()
            result, leads = read_author_tables(lambda path, size: ftp_table(ftp, path, size), 1)
    except OSError as exc:
        connect_error = dict(stage=phase, error=type(exc).__name__, detail=str(exc)[:180])
        transport = 'gnps2_documented_https_proxy'
        with requests.Session() as session:
            result, leads = read_author_tables(
                lambda path, size: get(session, PROXY + quote(path), size), PROXY_INTERVAL)
    except ftplib.all_errors as exc:
        result, leads = {}, []
        connect_error = dict(stage=phase, error=type(exc).__name__, detail=str(exc)[:180])
    anchor = result.get(CE_FIRST, {}).get('sha256') == ANCHOR_SHA
    anchor_ids = {row['identity_sha256'] for row in leads if row['stem'] == CE_FIRST}
    others = {row['identity_sha256'] for row in leads if row['stem'] != CE_FIRST}
    out.mkdir(parents=True, exist_ok=True)
    lead_payload = (json.dumps(leads, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    (out / 'metasci_author_metadata_leads.json').write_bytes(lead_payload)
    report = dict(status='anchor_verified' if anchor else 'anchor_unavailable', accession=ACCESSION,
                  doi='10.25345/C5C53FF5D', license='CC0-1.0', source=SOURCE,
                  pinned_index_sha256=PRIOR, anchor_sha256=ANCHOR_SHA, anchor_verified=anchor,
                  transport=transport, ftp_connection_error=connect_error,
                  ftp_documentation='https://ccms-ucsd.github.io/MassIVEDocumentation/download_data/',
                  proxy_documentation='https://massiveproxy.gnps2.org/',
                  tables=result, requested_tables=len(result), verified_tables=sum('sha256' in row for row in result.values()),
                  named_blank_supported_rows=len(leads), nonanchor_lead_identities=len(others),
                  new_lead_identities_vs_anchor=len(others - anchor_ids),
                  lead_sha256=sha256(lead_payload).hexdigest(), competition_submission=False,
                  scope='Author name/formula rows with one matching sample column and at least fivefold blank support. '
                        'No MGF, vendor acquisition file, PubChem data, or competition data was fetched.')
    (out / 'metasci_author_transport_pilot.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


def small_positive_tables(raw):
    paths = structured_index_sizes(raw.decode('utf-8'))
    if paths is None:
        raise ValueError('the official index did not contain structured file metadata')
    search = {PurePosixPath(path).stem: (path, size) for path, size in paths.items() if path.startswith(CSV_ROOT)}
    peaks = {PurePosixPath(path).stem: path for path in paths if path.startswith(MGF_ROOT)}
    stems = sorted(stem for stem in search.keys() & peaks.keys() if POSITIVE.search(stem) and PRO2.search(stem))
    if (len(stems) != 80 or sha256(('\n'.join(stems) + '\n').encode()).hexdigest() != SMALL_STEMS_SHA
            or any(type(search[stem][1]) is not int or search[stem][1] <= 0 for stem in stems)
            or any(search[stem][1] != size for stem, _, size in AUTHOR_TABLES)):
        raise ValueError('the official index differs from the verified positive paired roster or pinned table sizes')
    selected = [CE_FIRST] + [stem for stem in stems if stem != CE_FIRST and search[stem][1] <= SMALL_FILE_CAP]
    total = sum(search[stem][1] for stem in selected)
    if len(selected) > SMALL_COUNT_CAP or total > SMALL_BYTES_CAP:
        raise ValueError('the small-table selection exceeds the fixed request or transfer bounds')
    return [dict(stem=stem, csv=search[stem][0], mgf=peaks[stem], declared_bytes=search[stem][1]) for stem in selected]


def read_small_tables(ftp, roster, tables, leads):
    for item in roster:
        if tables:
            sleep(FTPS_INTERVAL)
        stem, size = item['stem'], item['declared_bytes']
        record = tables[stem] = dict(item)
        try:
            raw = ftp_table(ftp, item['csv'], size)
        except TRANSPORT_ERRORS as exc:
            record.update(status='transfer_stopped', error=type(exc).__name__, detail=str(exc)[:180])
            return 'transfer_stopped'
        if len(raw) != size or (stem == CE_FIRST and sha256(raw).hexdigest() != ANCHOR_SHA):
            record.update(status='index_or_anchor_mismatch', retrieved_bytes=len(raw), sha256=sha256(raw).hexdigest())
            return 'index_or_anchor_mismatch'
        record.update(retrieved_bytes=len(raw), sha256=sha256(raw).hexdigest())
        batch = re.match(r'^[A-Z]{2} (\d+)[._](\d+) ', stem)
        if batch is None:
            record['status'] = 'unrecognized_sample_plate'
            continue
        plate = re.compile(r'(?<![\d.])' + batch[1] + r'[._]' + batch[2] + r'(?![\d.])')
        try:
            stats, rows = author_rows(raw, 'exposome', sample_plate=plate)
        except (ValueError, csv.Error) as exc:
            record.update(status='unsupported_csv_format', error=type(exc).__name__, detail=str(exc)[:180])
            if stem == CE_FIRST:
                return 'anchor_schema_changed'
            continue
        record.update(stats)
        if not stats['author_label_columns']:
            record['status'] = 'missing_author_columns'
        elif stats['sample_columns'] != 1 or not stats['blank_columns']:
            record['status'] = 'missing_unique_sample_or_blank_columns'
        else:
            record['status'] = 'parsed'
            leads.extend(dict(row, stem=stem, csv_sha256=stats['sha256']) for row in rows)
        if stem == CE_FIRST and (record['status'] != 'parsed' or len(rows) != 5):
            return 'anchor_schema_changed'
    return 'inventoried'


def small_table_inventory(out):
    roster, tables, leads = [], {}, []
    index_sha = issue = None
    try:
        with requests.Session() as session:
            raw = get(session, INDEX[0], INDEX_CAP)
        index_sha = sha256(raw).hexdigest()
        roster = small_positive_tables(raw)
    except (requests.RequestException, KeyError, ValueError) as exc:
        issue = dict(error=type(exc).__name__, detail=str(exc)[:180])
        status = 'index_unavailable_or_changed'
    else:
        try:
            with closing(ftplib.FTP_TLS(context=create_default_context(), timeout=15, encoding='utf-8')) as ftp:
                ftp.connect(FTP_HOST)
                ftp.login()
                ftp.prot_p()
                status = read_small_tables(ftp, roster, tables, leads)
        except ftplib.all_errors as exc:
            issue = dict(error=type(exc).__name__, detail=str(exc)[:180])
            status = 'ftps_unavailable'
    anchor = {row['identity_sha256'] for row in leads if row['stem'] == CE_FIRST}
    additional = {row['identity_sha256'] for row in leads} - anchor
    for row in leads:
        row['in_anchor'] = row['identity_sha256'] in anchor
    out.mkdir(parents=True, exist_ok=True)
    lead_file = 'metasci_author_small_tables_leads.json'
    lead_payload = (json.dumps(leads, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    (out / lead_file).write_bytes(lead_payload)
    report = dict(status=status, accession=ACCESSION, doi='10.25345/C5C53FF5D', license='CC0-1.0', source=SOURCE,
                  index_url=INDEX[0], index_sha256=index_sha, positive_paired_stems_sha256=SMALL_STEMS_SHA,
                  transport='anonymous_massive_ftps', issue=issue, planned_tables=len(roster),
                  declared_total_bytes=sum(item['declared_bytes'] for item in roster),
                  retrieved_total_bytes=sum(row.get('retrieved_bytes', 0) for row in tables.values()),
                  anchor_verified=(tables.get(CE_FIRST, {}).get('status') == 'parsed' and bool(anchor)),
                  known_anchor_identities=len(anchor), additional_identities=len(additional),
                  named_blank_supported_rows=len(leads),
                  schema_coverage=dict(Counter(row['status'] for row in tables.values())),
                  tables=tables, leads=dict(file=lead_file, sha256=sha256(lead_payload).hexdigest()),
                  competition_submission=False, bounds=dict(file_bytes=SMALL_FILE_CAP, total_bytes=SMALL_BYTES_CAP,
                                                             file_count=SMALL_COUNT_CAP, interval_seconds=FTPS_INTERVAL),
                  scope='Qualified author names and formulas with matching sample and fivefold blank support. '
                        'No peak or vendor raw files, external chemistry identifiers, or competition data were read.')
    (out / 'metasci_author_small_tables.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'tables'}, indent=2, allow_nan=False), flush=True)


def main(out):
    index_attempts, paths = [], []
    with requests.Session() as session:
        for url in INDEX:
            try:
                data = get(session, url, INDEX_CAP)
                extracted = index_paths(data)
                index_attempts.append(dict(url=url, sha256=sha256(data).hexdigest(), paths=len(extracted)))
                paths = extracted if len(extracted) > len(paths) else paths
                if len(paths) >= 328:
                    break
            except (requests.RequestException, KeyError, ValueError) as exc:
                index_attempts.append(dict(url=url, error=type(exc).__name__, detail=str(exc)[:250]))
        search = {PurePosixPath(path).stem: path for path in paths if path.startswith(CSV_ROOT)}
        peak = {PurePosixPath(path).stem: path for path in paths if path.startswith(MGF_ROOT)}
        pairs = set(search) & set(peak)
        eligible = sorted(stem for stem in pairs if POSITIVE.search(stem) and PRO2.search(stem))
        sample = ([CE_FIRST] if CE_FIRST in eligible else []) + [stem for stem in eligible if stem != CE_FIRST][:12]
        outcomes, unique = {}, set()
        for stem in sample:
            try:
                outcome, names = describe_csv(source_csv(session, search[stem]))
                unique.update(names)
                outcomes[stem] = dict(csv=search[stem], mgf=peak[stem], **outcome)
            except (requests.RequestException, ValueError) as exc:
                outcomes[stem] = dict(csv=search[stem], mgf=peak[stem], error=type(exc).__name__, detail=str(exc)[:250])
    report = dict(
        status='inventoried' if paths else 'index_unavailable',
        accession=ACCESSION, doi='10.25345/C5C53FF5D', license='CC0-1.0', source=SOURCE,
        original_index_snapshot_sha256=PRIOR, index_attempts=index_attempts,
        search_csv=len(search), mgf=len(peak), exact_stem_pairs=len(pairs),
        filename_identified_positive_pro2_pairs=len(eligible), eligible_stems=eligible,
        sample_csv=outcomes, sample_csv_parsed=sum('sha256' in value for value in outcomes.values()),
        sample_unique_name_formula_blank_supported=len(unique),
        bounds='Public author text listings and at most thirteen linked CSV files. No peak or raw data fetched.',
        scope='A named author row is a curation lead and is not a verified reference spectrum.',
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / 'metasci_public_provenance.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('sample_csv', 'eligible_stems')}, indent=2))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ftp-pilot', dest='action', action='store_const', const=author_transport_pilot)
    mode.add_argument('--small-tables', dest='action', action='store_const', const=small_table_inventory)
    action = parser.parse_args().action or main
    action(Path('/kaggle/working'))
