"""Stage a private CPU audit of source mzML metadata for the frozen CASMI 2022 roster."""

import argparse
import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET


DATASET = 'MSV000089239'
PROXY = 'https://massiveproxy.gnps2.org'
DIRECTORY = f'{PROXY}/ftpfilelog/datasets/{DATASET}.json'
SLUG_CE = 'enveda-075-casmi2022-native-ce-audit'
FROZEN_RUN_SHA = 'e682c5e6130a9654d0f5a901dc73b98c4f26d02228161a4c1454817fc2bf4b95'
NAMESPACE_COMMITMENT = '253a1e6f0fc57f958582d37ff8420133fd7d63f9d0d05afc73fced1c76ff1f9c'
COHORT_SHA = 'd3fcdcfc12dd831fd1d56cbe5f01d4f41bfde8c7e5c6e91cc8201f3875d8f31b'
ARCHIVE_SHA = 'febe375faf786ab65950c50ec8f0c4ee8ea9c8ce6ff10b4cd68f25fcd5ce1e31'
ROWS = 177
RUNS = 44
INDEX_BYTES = 512 * 1024
HEADER_BYTES = 32 * 1024
SCAN_BYTES = 16 * 1024
PROXY_BYTES = 40 * 1024**2
MAX_REQUESTS = 320
MAX_SECONDS = 6 * 60 * 60
REQUEST_INTERVAL = 62
MZ_DELTA = Decimal('0.000001')
RT_DELTA = Decimal('0.00005001')  # MSP scan time is rounded to four decimal places.
ENERGY_COLUMNS = ('molecule_id', 'spectrum_id', 'audit_status', 'instrument_model',
                  'instrument_model_accession', 'mzml_collision_energy_electronvolt',
                  'mzml_normalized_collision_energy_percent', 'activation_accession')


class AuditError(ValueError):
    """A bounded source lookup cannot establish the requested identity or metadata."""


class BudgetReached(AuditError):
    pass


class RangeReader:
    def __init__(self):
        self.deadline = monotonic() + MAX_SECONDS
        self.next_request = monotonic()
        self.requests = 0
        self.requested_bytes = 0
        self.received_bytes = 0
        self.retries = 0

    def get(self, obj, start, end):
        size, path = obj['size'], obj['path']
        length = end - start + 1
        if not 0 <= start <= end < size:
            raise AuditError('invalid_range')
        for attempt in range(2):
            if (self.requests >= MAX_REQUESTS or self.requested_bytes + length > PROXY_BYTES
                    or max(monotonic(), self.next_request) + 25 > self.deadline):
                raise BudgetReached('range_budget_exhausted')
            sleep(max(0, self.next_request - monotonic()))
            self.next_request = monotonic() + REQUEST_INTERVAL
            self.requests += 1
            self.requested_bytes += length
            request = Request(f'{PROXY}/massiveproxy/{quote(path)}', headers={
                'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
            try:
                with urlopen(request, timeout=22) as response:
                    if (response.geturl() != request.full_url or response.status != 206
                            or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}'
                            or response.headers.get('Content-Encoding', 'identity') != 'identity'
                            or response.headers.get('Content-Length') != str(length)):
                        raise AuditError('unverified_range_response')
                    content = response.read(length)
                    self.received_bytes += len(content)
            except (URLError, OSError, HTTPException) as error:
                code = error.code if isinstance(error, HTTPError) else None
                if attempt == 0 and code in (None, 429, 500, 502, 503, 504):
                    self.retries += 1
                    continue
                raise AuditError(f'http_{code}' if code else 'source_transport_failure') from None
            if len(content) != length:
                raise AuditError('truncated_range')
            return content


def get_directory():
    with urlopen(DIRECTORY, timeout=25) as response:
        data = response.read(512 * 1024 + 1)
    if len(data) > 512 * 1024:
        raise ValueError('MassIVE directory exceeded the metadata budget')
    release = json.loads(data)
    if release.get('dataset') != DATASET or release.get('complete') is not True:
        raise ValueError('Unexpected MassIVE directory')
    runs = defaultdict(list)
    for obj in release['files']:
        path = PurePosixPath(obj['path'])
        if (path.parts[:4] == (DATASET, 'ccms_peak', 'CASMI2022', 'mzML Data')
                and len(path.parts) == 7 and path.parts[-2] == 'pos' and path.suffix == '.mzML'
                and path.parts[4] in ('1_Priority - Challenges 1-250', '2_Bonus - Challenges 250-500')
                and obj['partition'] == 'z01' and type(obj['size']) is int and obj['size'] > HEADER_BYTES):
            runs[path.stem].append(obj)
    return runs, sha256(data).hexdigest(), len(data)


def read_index(reader, obj):
    start = max(0, obj['size'] - INDEX_BYTES)
    tail = reader.get(obj, start, obj['size'] - 1)
    trailer = re.search(rb'<indexListOffset>(\d+)</indexListOffset>\s*'
                        rb'<fileChecksum>([0-9a-fA-F]{40})</fileChecksum>\s*</indexedmzML>\s*$', tail)
    if trailer is None:
        raise AuditError('missing_index_trailer')
    offset = int(trailer[1])
    if not start <= offset < start + trailer.start():
        raise AuditError('index_outside_range_budget')
    index = ET.fromstring(tail[offset - start:trailer.start()])
    spectra = index.findall('./{*}index[@name="spectrum"]/{*}offset')
    pairs = [(node.get('idRef'), int(node.text)) for node in spectra]
    if (not pairs or any(not key or not 0 < value < offset for key, value in pairs)
            or len({key for key, _ in pairs}) != len(pairs)
            or any(left[1] >= right[1] for left, right in zip(pairs, pairs[1:]))):
        raise AuditError('invalid_spectrum_index')
    ends = [value for _, value in pairs[1:]] + [offset]
    return trailer[2].lower().decode(), {key: (value, end) for (key, value), end in zip(pairs, ends)}


def read_header(reader, obj, run):
    front = reader.get(obj, 0, HEADER_BYTES - 1)
    match = re.search(rb'<run\b[^>]*>', front)
    if not match or not re.search(rb'<indexedmzML\b', front[:match.start()]):
        raise AuditError('missing_indexed_mzml_header')
    root = ET.fromstring(front[:match.end()] + b'</run></mzML></indexedmzML>')
    data = root.find('./{*}mzML')
    source = data.findall('./{*}fileDescription/{*}sourceFileList/{*}sourceFile')
    if (data.get('id') != run or len(source) != 1 or source[0].get('name') != f'{run}.raw'
            or source[0].find('./{*}cvParam[@accession="MS:1000768"]') is None):
        raise AuditError('raw_name_or_native_id_format_mismatch')
    groups = {node.get('id'): node.findall('./{*}cvParam') for node in
              data.findall('./{*}referenceableParamGroupList/{*}referenceableParamGroup')}
    instruments = {}
    for node in data.findall('./{*}instrumentConfigurationList/{*}instrumentConfiguration'):
        params = node.findall('./{*}cvParam')
        for ref in node.findall('./{*}referenceableParamGroupRef'):
            params.extend(groups.get(ref.get('ref'), []))
        models = {(p.get('name'), p.get('accession')) for p in params if p.get('accession') == 'MS:1002523'}
        if models == {('Q Exactive HF', 'MS:1002523')}:
            instruments[node.get('id')] = models.pop()
    default = data.find('./{*}run').get('defaultInstrumentConfigurationRef')
    return default, instruments


def cv(node, accession):
    return node.findall(f'./{{*}}cvParam[@accession="{accession}"]')


def only_cv(node, accession):
    params = cv(node, accession)
    if len(params) != 1:
        raise AuditError('missing_or_multiple_scan_coordinates')
    return params[0]


def finite(node):
    try:
        value = Decimal(node.get('value', ''))
    except InvalidOperation:
        raise AuditError('non_numeric_cv_value') from None
    if not value.is_finite():
        raise AuditError('non_numeric_cv_value')
    return value


def energies(activation):
    if activation is None:
        return '', '', '', 'collision_energy_missing'
    method = 'MS:1000422' if len(cv(activation, 'MS:1000422')) == 1 else ''
    ev = cv(activation, 'MS:1000045')
    nce = cv(activation, 'MS:1000138')
    nonscalar_terms = ('MS:1002013', 'MS:1002014', 'MS:1002218', 'MS:1002219', 'MS:1002680')
    unsupported = any(cv(activation, kind) for kind in nonscalar_terms)
    if unsupported or len(ev) > 1 or len(nce) > 1:
        return '', '', method, 'collision_energy_non_scalar'
    values = []
    for params, unit in ((ev, 'UO:0000266'), (nce, 'UO:0000187')):
        if not params:
            values.append('')
            continue
        if params[0].get('unitAccession') != unit:
            return '', '', method, 'collision_energy_unit_unverified'
        try:
            value = finite(params[0])
        except AuditError:
            return '', '', method, 'collision_energy_non_numeric'
        if value <= 0:
            return '', '', method, 'collision_energy_non_positive'
        values.append(str(value))
    return values[0], values[1], method, 'verified' if any(values) else 'collision_energy_missing'


def read_spectrum(reader, obj, offsets, item, instrument):
    if item.native_id not in offsets:
        raise AuditError('native_id_absent_from_index')
    start, end = offsets[item.native_id]
    piece = reader.get(obj, start, min(end, start + SCAN_BYTES) - 1)
    match = re.match(rb'\s*(<spectrum\b[\s\S]*?)(?:<binaryDataArrayList\b|</spectrum>)', piece)
    if not match:
        raise AuditError('spectrum_metadata_outside_range_budget')
    spectrum = ET.fromstring(match[1] + b'</spectrum>')
    if (spectrum.get('id') != item.native_id or only_cv(spectrum, 'MS:1000511').get('value') != '2'
            or len(cv(spectrum, 'MS:1000130')) != 1
            or only_cv(spectrum, 'MS:1000796').get('value', '').split(' ', 1)[0] != item.name):
        raise AuditError('native_id_title_or_ms2_mismatch')
    scans = spectrum.findall('./{*}scanList/{*}scan')
    precursors = spectrum.findall('./{*}precursorList/{*}precursor')
    if len(scans) != 1 or len(precursors) != 1:
        raise AuditError('scan_or_precursor_not_unique')
    scan, precursor = scans[0], precursors[0]
    ions = precursor.findall('./{*}selectedIonList/{*}selectedIon')
    if len(ions) != 1:
        raise AuditError('selected_ion_not_unique')
    mz = only_cv(ions[0], 'MS:1000744')
    rt = only_cv(scan, 'MS:1000016')
    unit = rt.get('unitAccession')
    if unit not in ('UO:0000031', 'UO:0000010') or mz.get('unitAccession') != 'MS:1000040':
        raise AuditError('scan_coordinate_unit_unverified')
    minutes = finite(rt) / (60 if unit == 'UO:0000010' else 1)
    dm, dt = abs(finite(mz) - item.mz), abs(minutes - item.rt)
    if dm > MZ_DELTA or dt > RT_DELTA:
        raise AuditError('msp_coordinate_mismatch')
    default, instrument_by_id = instrument
    model, model_id = instrument_by_id.get(scan.get('instrumentConfigurationRef', default), ('', ''))
    ev, nce, method, status = energies(precursor.find('./{*}activation'))
    return model, model_id, ev, nce, method, status, dm, dt


def audit(namespace, limit, output):
    if sha256(namespace).hexdigest() != NAMESPACE_COMMITMENT:
        raise ValueError('Frozen roster namespace commitment changed')
    with TemporaryDirectory(prefix='casmi2022-ce-') as directory:
        archive = Path(directory) / ARCHIVE_NAME
        release = download_archive(archive)
        if release['sha256'] != ARCHIVE_SHA:
            raise ValueError('Frozen author archive SHA-256 changed')
        selected, census = selected_spectra(archive)
    expected = defaultdict(list)
    for challenge, item in selected:
        if not item.native_id:
            raise ValueError('Frozen roster has an empty NativeID')
        molecule = shadow_id(namespace, 'm', challenge.number)
        spectrum = shadow_id(namespace, 's', challenge.run, item.name)
        expected[challenge.run].append((molecule, spectrum, item))
    pairs = sorted((molecule, spectrum) for rows in expected.values() for molecule, spectrum, _ in rows)
    cohort_hash = sha256(''.join(molecule + '\n' for molecule, _ in pairs).encode()).hexdigest()
    if (len(pairs) != ROWS or len(expected) != RUNS or cohort_hash != COHORT_SHA
            or len({spectrum for _, spectrum in pairs}) != ROWS or census['protonated_challenges'] != ROWS):
        raise ValueError('Frozen cohort differs from the verified 177-row blind roster')
    files, directory_hash, directory_bytes = get_directory()
    reader = RangeReader()
    results = {}
    checksums = []
    statuses = Counter()
    verified_coordinates = 0
    max_dm = max_dt = Decimal(0)
    for run in sorted(expected)[:limit]:
        try:
            choices = sorted(files[run], key=lambda obj: obj['path'])
            if not 1 <= len(choices) <= 2:
                raise AuditError('missing_or_ambiguous_directory_match')
            primary, *duplicates = choices
            checksum, offsets = read_index(reader, primary)
            for duplicate in duplicates:
                if read_index(reader, duplicate)[0] != checksum or duplicate['size'] != primary['size']:
                    raise AuditError('same_stem_mzml_content_differs')
            instrument = read_header(reader, primary, run)
            checksums.append((primary['path'], checksum))
        except BudgetReached:
            break
        except (AuditError, ET.ParseError) as error:
            reason = str(error) if isinstance(error, AuditError) else 'malformed_mzml'
            statuses[reason] += len(expected[run])
            for _, spectrum, _ in expected[run]:
                results[spectrum] = dict(audit_status=reason)
            continue
        for _, spectrum, item in sorted(expected[run], key=lambda row: offsets.get(row[2].native_id, (0, 0))):
            try:
                model, model_id, ev, nce, method, status, dm, dt = read_spectrum(reader, primary, offsets, item, instrument)
                max_dm, max_dt = max(max_dm, dm), max(max_dt, dt)
                verified_coordinates += 1
                results[spectrum] = dict(audit_status=status, instrument_model=model, instrument_model_accession=model_id,
                                         mzml_collision_energy_electronvolt=ev,
                                         mzml_normalized_collision_energy_percent=nce, activation_accession=method)
            except BudgetReached:
                break
            except (AuditError, ET.ParseError) as error:
                status = str(error) if isinstance(error, AuditError) else 'malformed_mzml'
                results[spectrum] = dict(audit_status=status)
            statuses[status] += 1
        print(json.dumps(dict(runs_read=len(checksums), rows_attempted=len(results), range_requests=reader.requests)),
              flush=True)
    output.mkdir(parents=True, exist_ok=True)
    table = output / 'casmi2022_native_ce_by_spectrum.csv'
    records = [dict(molecule_id=molecule, spectrum_id=spectrum,
                    **results.get(spectrum, {'audit_status': 'not_attempted'})) for molecule, spectrum in pairs]
    part = table.with_suffix('.part')
    write_csv(part, records, ENERGY_COLUMNS)
    part.replace(table)
    statuses['not_attempted'] = ROWS - len(results)
    quality = dict(verified_coordinates=verified_coordinates,
                   declared_electronvolt=sum(bool(row.get('mzml_collision_energy_electronvolt')) for row in results.values()),
                   declared_normalized_percent=sum(bool(row.get('mzml_normalized_collision_energy_percent')) for row in results.values()),
                   instrument_model_verified=sum(bool(row.get('instrument_model_accession')) for row in results.values()))
    info = dict(status='complete' if quality['verified_coordinates'] == ROWS else 'partial',
                source=DATASET, directory=DIRECTORY, directory_sha256=directory_hash, directory_bytes=directory_bytes,
                cohort_roster_sha256=cohort_hash, author_archive_sha256=ARCHIVE_SHA,
                indexed_objects_sha256=sha256(json.dumps(sorted(checksums)).encode()).hexdigest(),
                roster_rows=ROWS, roster_runs=RUNS, requested_run_limit=limit, runs_read=len(checksums),
                range_requests=reader.requests, range_retries=reader.retries, range_requested_bytes=reader.requested_bytes,
                range_received_bytes=reader.received_bytes, minimum_request_interval_seconds=REQUEST_INTERVAL,
                max_range_requests=MAX_REQUESTS, maximum_range_bytes=PROXY_BYTES, deadline_seconds=MAX_SECONDS,
                max_abs_msp_mz_delta_da=str(max_dm), max_abs_msp_rt_delta_min=str(max_dt),
                quality=quality, row_status=dict(statuses),
                ce_semantics='Literal mzML CV and units; no eV/NCE conversion or inference from filter strings',
                instrument_scope='Explicit Q Exactive HF CV in the scan-selected instrument configuration',
                provenance_scope='Exact Thermo NativeID, MSP spectrum title, positive MS2, measured precursor and rounded RT',
                labels_exported=False, new_model_requests=0, competition_submission=False,
                outputs={table.name: file_details(table)})
    manifest = output / 'casmi2022_native_ce_manifest.json'
    part = manifest.with_suffix('.part')
    part.write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')
    part.replace(manifest)
    print(json.dumps(info, allow_nan=False), flush=True)


def package_ce(frozen, destination, limit):
    asset_source = frozen.read_bytes()
    if sha256(asset_source).hexdigest() != FROZEN_RUN_SHA:
        raise ValueError('Supply the original verified private blind notebook run.py')
    text = asset_source.decode()
    tree = ast.parse(text)
    invoke = tree.body[-1].value
    namespace = invoke.args[1].args[0].value
    if sha256(bytes.fromhex(namespace)).hexdigest() != NAMESPACE_COMMITMENT:
        raise ValueError('Frozen private namespace does not match the manifest')
    base = text.split('\ndef roster(', 1)[0]
    helpers = {node.name: ast.get_source_segment(text, node) for node in tree.body
               if isinstance(node, ast.FunctionDef) and node.name in ('write_csv', 'file_details')}
    base += '\n\n' + '\n\n'.join(helpers[name] for name in ('write_csv', 'file_details'))
    own = Path(__file__).read_text().split('\ndef package_ce(', 1)[0]
    program = base + '\n\n' + own + f"\n\naudit(bytes.fromhex({namespace!r}), {limit}, Path('/kaggle/working'))\n"
    compile(program, SLUG_CE, 'exec')
    destination.mkdir(parents=True, exist_ok=False, mode=0o700)
    run_file = destination / 'run.py'
    run_file.write_text(program)
    run_file.chmod(0o600)
    ref = f'jiyujia/{SLUG_CE}'
    metadata = dict(id=ref, title=SLUG_CE, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, kernel_sources=[], dataset_sources=[],
                    competition_sources=[], docker_image='gcr.io/kaggle-private-byod/python@sha256:'
                    '2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f')
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=ref, runtime_sha256=sha256(program.encode()).hexdigest(), run_limit=limit)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--frozen-run', type=Path, required=True, help='Verified private blind kernel staging run.py')
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--max-runs', type=int, default=RUNS, choices=range(1, RUNS + 1))
    args = cli.parse_args()
    print(json.dumps(package_ce(args.frozen_run, args.out, args.max_runs)))
