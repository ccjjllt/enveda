"""Build a private Kaggle CPU job for independently verified GNPS standard metadata."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
from html.parser import HTMLParser
import io
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen


SLUG = 'enveda-075-harmonized-gnps-direct-assets'
CATALOG = 'https://library.gnps2.org/libraries'
LICENSE_URL = 'https://ccms-ucsd.github.io/GNPSDocumentation/browselibraries/#license'
STANDARD_URL = 'https://ccms-ucsd.github.io/GNPSDocumentation/spectrumcuration/#library-quality-level'
ASSET = 'harmonized_gnps_direct_metadata.parquet'
SEAL = 'harmonized_gnps_direct_assets_seal.json'
RECORD = 'https://zenodo.org/records/20042904'
FILE = 'combined-gnps-mass-spec-gym-npc-faithful.harmonized-subset.top128.mgf.zst'
RELEASE_SHA = 'aee5a595960ef1284fe9977b6560a1ff771c07bb28c4a8e2e2ef47020b35724e'
RELEASE_BYTES = 190_059_992
SOURCE_COUNTS = {'GNPS': 389_560, 'MassSpecGym': 54_345}
BYTE_LIMIT = 3_500_000_000
SECONDS_LIMIT = 5400
CCMSLIB = re.compile(r'CCMSLIB[0-9]+')
FULL_KEY = re.compile(r'[A-Z]{14}-[A-Z]{10}-[A-Z]')
DATASET_ACCESSION = re.compile(r'(?:MSV[0-9]{9}|PXD[0-9]{6})')
UNSAFE_LIBRARY = re.compile(r'NIST|CASMI|DEREPLICATOR|SUSPECT|PROP[AO]GAT|MASSQL|LYSATE')
STANDARD_SOURCES = {'commercial', 'synthetic', 'isolated', 'purified', 'standard', 'authentic standard'}
CC0_VALUES = {'cc0', 'cc0-1.0', 'cc0 1.0', 'https://creativecommons.org/publicdomain/zero/1.0'}
ION = {'positive': '+', 'negative': '-', 'pos': '+', 'neg': '-', '+': '+', '-': '-'}
ADDUCTS = {
    'M+H': '[M+H]+', 'M-H': '[M-H]-', 'M+NA': '[M+Na]+', 'M+K': '[M+K]+',
    'M+NH4': '[M+NH4]+', 'M+H-H2O': '[M+H-H2O]+', 'M-H2O+H': '[M+H-H2O]+',
    'M+H-2H2O': '[M+H-2H2O]+', 'M-2H2O+H': '[M+H-2H2O]+',
    'M-H-H2O': '[M-H-H2O]-', 'M+CL': '[M+Cl]-', 'M+FA-H': '[M+FA-H]-',
    'M+HCOO': '[M+FA-H]-', 'M+CH3COO': '[M+CH3COO]-',
}
MISSING = {'', 'n/a', 'na', 'null', 'none', 'unknown', 'not available', '-1', '0'}
MGF_FIELDS = {'SOURCEDATASET', 'SOURCERECORDID', 'LIBRARYQUALITY', 'INCHIKEY', 'PEPMASS',
              'IONMODE', 'SMILES', 'ADDUCT', 'MSLEVEL'}
STUDY_FIELDS = {
    'source_usi': ('usi', 'USI', 'Universal_Spectrum_Identifier'),
    'source_dataset_accession': ('dataset_accession', 'massive_id', 'massive_accession'),
    'source_file': ('source_file',), 'source_task': ('task', 'task_id'),
    'source_pi': ('PI',), 'source_submitter': ('submit_user', 'submitter'), 'source_pubmed': ('Pubmed_ID',),
    'source_compound_name': ('Compound_Name',), 'source_data_collector': ('Data_Collector',),
}
OFFICIAL_FIELDS = {
    'Smiles', 'SMILES', 'smiles', 'InChIKey_smiles', 'InChIKey_inchi', 'inchikey', 'InChIKey',
    'Precursor_MZ', 'precursor_mz', 'precursorMz', 'Adduct', 'adduct', 'Ion_Mode', 'ion_mode',
    'ionMode', 'library_class', 'Library_Class', 'Compound_Source', 'compound_source',
    'ms_level', 'msLevel', 'spectrum_status', 'Charge', 'charge', 'License', 'license', 'Licence', 'licence',
} | {key for aliases in STUDY_FIELDS.values() for key in aliases}


class CatalogTable(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.row = []
        elif tag in {'td', 'th'} and self.row is not None:
            self.cell = ([], [])
        elif tag == 'a' and self.cell is not None:
            self.cell[1].append(dict(attrs).get('href', ''))

    def handle_data(self, data):
        if self.cell is not None:
            self.cell[0].append(data)

    def handle_endtag(self, tag):
        if tag in {'td', 'th'} and self.cell is not None:
            pieces, links = self.cell
            self.row.append((' '.join(''.join(pieces).split()), links))
            self.cell = None
        elif tag == 'tr' and self.row is not None:
            self.rows.append(self.row)
            self.row = None


def fetch(url, path, byte_limit, budget):
    for attempt in range(2):
        try:
            digest, length = sha256(), 0
            request = Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'GNPS-reference-metadata-audit/1'})
            with urlopen(request, timeout=90) as response, path.open('wb') as output:
                final_url = response.geturl()
                if urlsplit(final_url).scheme != 'https' or urlsplit(final_url).netloc != urlsplit(url).netloc:
                    raise ValueError('Public input redirected outside its official host')
                for chunk in iter(lambda: response.read(1 << 20), b''):
                    length += len(chunk)
                    budget['bytes'] += len(chunk)
                    if length > byte_limit or budget['bytes'] > BYTE_LIMIT or monotonic() > budget['deadline']:
                        raise ValueError('Public acquisition exhausted its byte or time budget')
                    digest.update(chunk)
                    output.write(chunk)
            return dict(url=url, final_url=final_url, bytes=length, sha256=digest.hexdigest())
        except OSError:
            if attempt:
                raise
            sleep(2)


def catalog_entries(path, accounting):
    parser = CatalogTable()
    parser.feed(path.read_text(encoding='utf-8'))
    parser.close()
    header = [index for index, row in enumerate(parser.rows)
              if [cell[0] for cell in row[:3]] == ['Library', 'Source', 'Category']]
    if len(header) != 1:
        raise ValueError('Official catalog no longer exposes one Library/Source/Category table')
    libraries = {}
    for row in parser.rows[header[0] + 1:]:
        if len(row) != 6:
            continue
        name, source, category, _, count, _ = (cell[0] for cell in row)
        accounting['catalog_library_rows'] += 1
        if source != 'GNPS' or category != 'Standard':
            continue
        if UNSAFE_LIBRARY.search(name.upper()):
            accounting['catalog_excluded_derived_or_challenge_library'] += 1
            continue
        if not re.fullmatch(r'[A-Z0-9][A-Z0-9_.-]{1,100}', name) or name in libraries:
            raise ValueError(f'Invalid or duplicate GNPS Standard catalog library: {name!r}')
        links = {urljoin(CATALOG, value) for value in row[5][1]}
        base = f'https://library.gnps2.org/api/libraries/{name}'
        slim, original = f'{base}/spectra', f'{base}/json'
        if {slim, original} <= links:
            libraries[name] = dict(source=source, category=category, catalog_rows=int(count.replace(',', '')),
                                   slim_url=slim, original_url=original)
        else:
            accounting['catalog_missing_official_download_links'] += 1
    if not libraries:
        raise ValueError('Catalog contains no GNPS Standard library with verifiable official metadata downloads')
    return libraries


def inchikey(value):
    return value[:14] if value and FULL_KEY.fullmatch(value) else None


def precursor(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if isfinite(number) and number > 0 else None


def release_rows(stream, counts):
    rows, seen = {}, set()
    fields = None
    for line in stream:
        line = line.strip()
        if line == 'BEGIN IONS':
            if fields is not None:
                raise ValueError('Nested spectrum in the fixed MGF')
            fields = {}
        elif line == 'END IONS':
            if fields is None:
                raise ValueError('Record end without a spectrum in the fixed MGF')
            source = fields.get('SOURCEDATASET')
            counts[source] += 1
            if source == 'GNPS':
                identifier = fields.get('SOURCERECORDID', '')
                if not CCMSLIB.fullmatch(identifier) or identifier in seen:
                    raise ValueError('Fixed release did not provide unique exact original GNPS accessions')
                seen.add(identifier)
                mz = precursor((fields.get('PEPMASS', '').split() or [None])[0])
                key = inchikey(fields.get('INCHIKEY'))
                ion = ION.get(fields.get('IONMODE', '').casefold())
                if key and ion and mz and fields.get('SMILES') and fields.get('MSLEVEL') in {None, '2'}:
                    rows[identifier] = key, mz, ion, fields.get('LIBRARYQUALITY'), fields.get('ADDUCT')
            fields = None
        elif fields is not None and '=' in line and not line.startswith(('#', ';')):
            key, _, value = line.partition('=')
            key = re.sub('[^A-Z0-9]', '', key.upper())
            if key in MGF_FIELDS:
                value = value.strip()
                if key in fields and fields[key] != value:
                    raise ValueError(f'Conflicting {key} in the fixed MGF')
                fields[key] = value
    if fields is not None or counts != SOURCE_COUNTS:
        raise ValueError('Fixed release source counts or MGF boundaries changed')
    return rows


def read_release(path, counts):
    try:
        import zstandard
    except ImportError:
        executable = shutil.which('zstd')
        if not executable:
            raise RuntimeError('Kaggle image has no Zstandard decoder')
        with subprocess.Popen([executable, '-dc', str(path)], stdout=subprocess.PIPE, text=True,
                              encoding='utf-8') as process:
            rows = release_rows(process.stdout, counts)
            if process.wait() != 0:
                raise RuntimeError('Fixed release decompression failed')
            return rows
    with path.open('rb') as packed, zstandard.ZstdDecompressor().stream_reader(packed) as unpacked:
        with io.TextIOWrapper(unpacked, encoding='utf-8') as stream:
            return release_rows(stream, counts)


def json_rows(path):
    with path.open(encoding='utf-8') as stream:
        value = json.load(stream)
    if isinstance(value, dict):
        candidates = [value[field] for field in ('spectra', 'rows', 'results', 'data', 'items')
                      if isinstance(value.get(field), list)]
        value = candidates[0] if len(candidates) == 1 else None
    if not isinstance(value, list):
        raise ValueError('Official JSON has no recognized list of per-record metadata')
    return value


def values(record, *keys):
    return {str(record[key]).strip() for key in keys if isinstance(record.get(key), (str, int, float))
            and str(record[key]).strip().casefold() not in MISSING}


def one(record, *keys):
    options = values(record, *keys)
    return next(iter(options)) if len(options) == 1 else None


def accessions(record):
    options = values(record, 'spectrum_id', 'SpectrumID', 'spectrumID', 'spectrumId', 'spectrumid',
                     'accession', 'library_accession', 'spectrum_accession')
    options.update(value for value in values(record, 'id', 'identifier') if CCMSLIB.fullmatch(value))
    for usi in values(record, 'usi', 'USI', 'Universal_Spectrum_Identifier'):
        match = re.search(r':accession:(CCMSLIB[0-9]+)(?::|$)', usi)
        if match:
            options.add(match[1])
    return options


def collect(path, release, library, slim, conflicts, accounting):
    records = json_rows(path)
    if not records or not all(isinstance(record, dict) for record in records):
        raise ValueError('Official library list lacks per-record metadata objects')
    matches, recognizable = {}, 0
    for record in records:
        ids = accessions(record)
        looks_original = {identifier for identifier in ids if CCMSLIB.fullmatch(identifier)}
        recognizable += bool(looks_original)
        matching = looks_original.intersection(release)
        if not matching:
            continue
        if len(ids) != 1:
            conflicts.update(matching)
            continue
        identifier, = matching
        # Slim can omit membership. The original record must explicitly assert it.
        owners = values(record, 'library_membership', 'libraryMembership', 'Library_Membership', 'library_name',
                        'library')
        if (owners or not slim) and owners != {library}:
            conflicts.add(identifier)
            accounting['official_membership_conflict_or_missing'] += 1
            continue
        if identifier in matches:
            conflicts.add(identifier)
        matches[identifier] = {key: record[key] for key in OFFICIAL_FIELDS.intersection(record)}
    if not recognizable:
        raise ValueError('Official library list exposes no recognizable original CCMSLIB accession')
    return matches, len(records), recognizable


def explicit_adduct(value):
    if not value:
        return None
    text = re.sub(r'\s+', '', value).upper()
    bracket = re.fullmatch(r'\[([^\]]+)\]([+-])', text)
    if bracket:
        canonical = ADDUCTS.get(bracket[1])
        return canonical if canonical and canonical.endswith(bracket[2]) else None
    return ADDUCTS.get(text)


def compare(identifier, release, original, slim, library, receipt, accounting):
    key, released_mz, released_ion, published_class, published_adduct = release
    compound_source = one(original, 'Compound_Source', 'compound_source')
    explicit_licenses = values(original, 'License', 'license', 'Licence', 'licence') | values(
        slim, 'License', 'license', 'Licence', 'licence')
    if any(license.casefold().rstrip('/') not in CC0_VALUES for license in explicit_licenses):
        accounting['conflicting_origin_license'] += 1
        return None
    if (values(original, 'Library_Class', 'library_class') != {'1'} or published_class != '1'
            or not compound_source or compound_source.casefold() not in STANDARD_SOURCES):
        accounting['standard_substance_not_verified'] += 1
        return None
    levels = values(original, 'ms_level', 'msLevel')
    statuses = values(original, 'spectrum_status')
    if levels != {'2'} or statuses not in (set(), {'1'}):
        accounting['not_active_ms2'] += 1
        return None
    smiles = one(original, 'Smiles', 'SMILES', 'smiles')
    keys = {inchikey(value) for value in values(original, 'InChIKey_smiles', 'InChIKey_inchi', 'inchikey', 'InChIKey')}
    original_mz = precursor(one(original, 'Precursor_MZ', 'precursor_mz', 'precursorMz'))
    if (not smiles or inchikey(one(original, 'InChIKey_smiles')) != key or keys != {key}
            or original_mz is None or abs(original_mz - released_mz) > 1e-6 * original_mz):
        accounting['structure_or_precursor_conflict_or_missing'] += 1
        return None
    ions = {ION.get(value.casefold()) for value in values(original, 'Ion_Mode', 'ion_mode', 'ionMode')}
    adducts = {explicit_adduct(value) for value in values(original, 'Adduct', 'adduct')}
    adduct = next(iter(adducts)) if len(adducts) == 1 else None
    charge = values(original, 'Charge', 'charge')
    if (not adduct or ions != {released_ion} or not adduct.endswith(released_ion)
            or charge not in (set(), {'1'}, {'1+'} if released_ion == '+' else {'-1'}, {f'1{released_ion}'})
            or (published_adduct and explicit_adduct(published_adduct) != adduct)):
        accounting['adduct_or_ion_conflict_or_missing'] += 1
        return None
    slim_adducts = {explicit_adduct(value) for value in values(slim, 'Adduct', 'adduct')}
    slim_ions = {ION.get(value.casefold()) for value in values(slim, 'Ion_Mode', 'ion_mode', 'ionMode')}
    slim_keys = {inchikey(value) for value in values(slim, 'InChIKey_smiles', 'InChIKey_inchi', 'inchikey', 'InChIKey')}
    slim_mzs = {precursor(value) for value in values(slim, 'Precursor_MZ', 'precursor_mz', 'precursorMz')}
    if ((slim_adducts and slim_adducts != {adduct}) or (slim_ions and slim_ions != {released_ion})
            or (slim_keys and slim_keys != {key})
            or any(mz is None or abs(mz - original_mz) > 1e-6 * original_mz for mz in slim_mzs)):
        accounting['slim_original_metadata_conflict'] += 1
        return None
    study = {name: one(original, *aliases) for name, aliases in STUDY_FIELDS.items()}
    if any(len(values(original, *aliases)) > 1 for aliases in STUDY_FIELDS.values()):
        accounting['original_study_metadata_conflict'] += 1
        return None
    dataset = study['source_dataset_accession']
    usi = study['source_usi']
    accessions = {value for value in (dataset, usi.split(':')[1] if usi and usi.startswith('mzspec:') else None)
                  if value and DATASET_ACCESSION.fullmatch(value)}
    if len(accessions) > 1:
        accounting['original_study_metadata_conflict'] += 1
        return None
    return dict(source_record_id=identifier, source_library=library, source_smiles=smiles, inchikey14=key,
                precursor_mz=original_mz, release_precursor_mz=released_mz, adduct=adduct,
                source_adduct_literal=one(original, 'Adduct', 'adduct'), source_compound_source=compound_source,
                ion_mode='positive' if released_ion == '+' else 'negative', library_class='1',
                license='CC0-1.0', license_source=LICENSE_URL, source_metadata_url=receipt['url'],
                source_metadata_sha256=receipt['sha256'], source_study=next(iter(accessions), None), **study)


def build_asset(out):
    import pyarrow as pa
    import pyarrow.parquet as pq

    started = monotonic()
    budget = dict(bytes=0, deadline=started + SECONDS_LIMIT)
    accounting, sources, conflicts = Counter(), Counter(), set()
    joined, slim_owners = {}, {}
    report = dict(status='acquisition_failed', license_policy=LICENSE_URL, standard_evidence=STANDARD_URL,
                  release=dict(record=RECORD, license='CC-BY-4.0', sha256=RELEASE_SHA, bytes=RELEASE_BYTES),
                  catalog={}, libraries={}, counts={}, output=None, competition_inputs=False,
                  competition_submission=False, spectra_exported=False, peak_arrays_exported=False)
    with TemporaryDirectory(prefix='gnps-direct-') as scratch:
        path = Path(scratch) / 'source.download'
        try:
            report['catalog'] = fetch(CATALOG, path, 4_000_000, budget)
            report['libraries'] = libraries = catalog_entries(path, accounting)
            archive = fetch(f'{RECORD}/files/{FILE}?download=1', path, RELEASE_BYTES, budget)
            if (archive['sha256'], archive['bytes']) != (RELEASE_SHA, RELEASE_BYTES):
                raise ValueError('Fixed Zenodo release failed the exact SHA-256/size pin')
            report['release'].update(archive)
            release = read_release(path, sources)
            accounting['release_gnps_with_valid_anchor_metadata'] = len(release)
            print(f'Fixed GNPS anchor rows: {len(release)}; eligible official libraries: {len(libraries)}', flush=True)
        except (ValueError, OSError, RuntimeError) as error:
            report['error'] = str(error)
            release = {}
        for library, receipt in report['libraries'].items():
            if not release:
                break
            try:
                receipt['slim'] = fetch(receipt['slim_url'], path, 200_000_000, budget)
                slim, receipt['slim_rows'], receipt['slim_ccmslib_rows'] = collect(
                    path, release, library, True, conflicts, accounting)
                if receipt['slim_rows'] != receipt['catalog_rows']:
                    raise ValueError('Slim metadata row count differs from the official catalog')
                receipt['exact_release_ids'] = len(slim)
                for identifier in slim:
                    if slim_owners.setdefault(identifier, library) != library:
                        conflicts.add(identifier)
                if not slim:
                    receipt['status'] = 'no_exact_anchor'
                    continue
                receipt['original'] = fetch(receipt['original_url'], path, 650_000_000, budget)
                original, receipt['original_rows'], receipt['original_ccmslib_rows'] = collect(
                    path, slim, library, False, conflicts, accounting)
                receipt['exact_original_ids'] = len(original)
                receipt['status'] = 'checked'
                accounting['missing_original_record'] += len(slim.keys() - original.keys())
                verified = 0
                for identifier, record in original.items():
                    if identifier not in conflicts:
                        row = compare(identifier, release[identifier], record, slim[identifier], library,
                                      receipt['original'], accounting)
                        if row:
                            joined[identifier] = row
                            verified += 1
                print(f'{library}: {len(slim)} exact anchors, {verified} verified before cross-library conflict removal',
                      flush=True)
            except (ValueError, OSError) as error:
                receipt.update(status='unavailable', error=str(error))
                print(f'{library}: {error}', flush=True)
    accounting['ambiguous_or_conflicting_accessions'] = len(conflicts)
    accounting['unassigned_or_slim_unavailable'] = len(release.keys() - slim_owners.keys() - conflicts)
    records = [joined[identifier] for identifier in sorted(joined.keys() - conflicts)]
    accounting['verified_rows'] = len(records)
    accounting['verified_rows_with_confirmed_study_accession'] = sum(bool(row['source_study']) for row in records)
    for receipt in report['libraries'].values():
        receipt['verified_rows'] = 0
    for row in records:
        report['libraries'][row['source_library']]['verified_rows'] += 1
    if records:
        schema = pa.schema([(name, pa.float64() if name in {'precursor_mz', 'release_precursor_mz'} else pa.string())
                            for name in records[0]])
        path = out / ASSET
        pq.write_table(pa.Table.from_pylist(records, schema=schema), path, compression='zstd')
        with path.open('rb') as stream:
            digest = file_digest(stream, 'sha256')
        report['output'] = dict(file=ASSET, rows=len(records), sha256=digest.hexdigest(), bytes=path.stat().st_size,
                                fields=schema.names)
        report['status'] = 'sealed'
    elif 'error' not in report:
        report['status'] = 'no_verified_records'
    report.update(counts=dict(accounting), release_sources=dict(sources), seconds=monotonic() - started,
                  downloaded_bytes=budget['bytes'],
                  complete_library_coverage=all(item.get('status') in {'checked', 'no_exact_anchor'}
                                                for item in report['libraries'].values()) and bool(report['libraries']))
    (out / SEAL).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(status=report['status'], counts=report['counts'], output=report['output']), allow_nan=False),
          flush=True)


def build(out, owner):
    source = Path(__file__).read_text(encoding='utf-8')
    runtime = source[:source.index('\ndef build(out, owner):')] + '\n\nbuild_asset(Path("/kaggle/working"))\n'
    compile(runtime, SLUG, 'exec')
    image = run_path(str(Path(__file__).resolve().parents[1] / 'virtual_np/build.py'))['IMAGE']
    metadata = dict(id=f'{owner}/{SLUG}', title=SLUG, language='python', kernel_type='script', code_file='run.py',
                    is_private=True, enable_gpu=False, enable_internet=True, kernel_sources=[],
                    competition_sources=[], dataset_sources=[], docker_image=image)
    raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime, encoding='utf-8')
    (out / 'kernel-metadata.json').write_text(raw, encoding='utf-8')
    return dict(ref=f'{owner}/{SLUG}/1', output=ASSET, seal=SEAL, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', default='jiyujia')
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.owner)))
