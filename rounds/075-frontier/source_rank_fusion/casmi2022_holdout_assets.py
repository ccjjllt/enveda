"""Prepare separate anonymous spectra and answer-key kernels for the CASMI 2022 archive."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from hashlib import md5, sha256
import hmac
import io
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import re
import secrets
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


RECORD = 'https://zenodo.org/records/8399738'
ORGANIZER = 'https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000089239'
ARCHIVE_NAME = 'casmi_2022.tgz'
ARCHIVE_BYTES = 23_855_837
ARCHIVE_MD5 = 'a49055f71d4a6983c20f665c41c59eb6'
METADATA_NAME = 'casmi_2022/all_meta_results.csv'
LICENSE = 'CC-BY-4.0'
CREATORS = 'Adamo Young, Bo Wang, Hannes Röst. Public Data files for MassFormer, v0.3.2.'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f'
SLUG = 'enveda-075-casmi2022-holdout'
ADDUCT = '[M+H]+'
MASS_TOL = Decimal('0.005')
RT_TOL = Decimal('0.1')
MIN_POSITIVE_PEAKS = 3
NUMERIC = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
PEAK = re.compile(rf'^\s*({NUMERIC})\s+({NUMERIC})(?:\s+.*)?$')
CE_VALUE = re.compile(rf'\s*({NUMERIC})\s*([a-zA-Z%]*)\s*', re.IGNORECASE)
NAME_PREFIX = re.compile(r'^name:\s*', re.IGNORECASE)
BLIND_COLUMNS = ('molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev',
                 'ms2_mzs', 'ms2_normalized_intensities', 'instrument_type', 'collision_energy_orig',
                 'collision_energy_orig_units', 'base_peak_intensity')
LABEL_COLUMNS = ('molecule_id', 'truth_smiles', 'truth_inchikey', 'source_challenge_id', 'source_file',
                 'source_msp_name', 'source_native_id', 'challenge_mz', 'challenge_rt_min', 'measured_mz', 'measured_rt_min',
                 'abs_precursor_delta_da', 'abs_rt_delta_min', 'priority_or_bonus')


def download_archive(target):
    md5_hash = md5(usedforsecurity=False)
    sha = sha256()
    count = 0
    request = Request(f'{RECORD}/files/{ARCHIVE_NAME}', headers={'Accept-Encoding': 'identity'})
    with urlopen(request, timeout=60) as response, target.open('wb') as stream:
        for block in iter(lambda: response.read(1 << 20), b''):
            count += len(block)
            if count > ARCHIVE_BYTES:
                raise ValueError('CASMI 2022 archive exceeds its official byte count')
            md5_hash.update(block)
            sha.update(block)
            stream.write(block)
    if count != ARCHIVE_BYTES or md5_hash.hexdigest() != ARCHIVE_MD5:
        raise ValueError('CASMI 2022 archive differs from the official release')
    return {'bytes': count, 'md5': md5_hash.hexdigest(), 'sha256': sha.hexdigest()}


@dataclass(frozen=True)
class Challenge:
    number: str
    run: str
    mz: Decimal
    rt: Decimal
    adduct: str
    smiles: str
    inchikey: str
    priority: str


@dataclass(frozen=True)
class Extract:
    name: str
    native_id: str
    mz: Decimal
    rt: Decimal
    peaks: tuple
    ce: float | None
    ce_units: str
    ce_status: str
    instrument: str


def read_challenges(stream):
    stream.readline()  # Source has a title row before the CSV header.
    reader = csv.DictReader(stream)
    names = {'Compound Number', 'File', 'RT [min]', 'Precursor m/z (Da)', 'Priority/Bonus', 'Adduct', 'SMILES', 'InChIKey'}
    if not names <= set(reader.fieldnames or ()):
        raise ValueError('Unexpected source challenge CSV header')
    rows = []
    for row in reader:
        number, run, adduct = (row[name].strip() for name in ('Compound Number', 'File', 'Adduct'))
        mz, rt = (Decimal(row[name]) for name in ('Precursor m/z (Da)', 'RT [min]'))
        if not number or not run or not mz.is_finite() or mz <= 0 or not rt.is_finite() or rt < 0:
            raise ValueError('Source has an invalid challenge acquisition coordinate')
        rows.append(Challenge(number, run, mz, rt, adduct, row['SMILES'].strip(), row['InChIKey'].strip(),
                              row['Priority/Bonus'].strip()))
    protonated = [row for row in rows if row.adduct == ADDUCT]
    if (len(rows) != 500 or len({row.number for row in rows}) != 500 or len(protonated) != 177
            or any(not row.smiles or not row.inchikey or 'pos' not in row.run for row in protonated)):
        raise ValueError('Unexpected official CASMI 2022 challenge census')
    return rows


def normalized_field(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())


def collision_energy(headers):
    field_units = {'collisionenergyev': 'eV', 'normalizedcollisionenergy': 'NCE',
                   'nce': 'NCE', 'collisionenergynce': 'NCE', 'collisionenergy': '', 'ce': ''}
    supplied = [(key, headers[key]) for key in field_units if key in headers]
    if not supplied:
        return None, 'unknown', 'missing'
    units = {'': '', 'ev': 'eV', 'nce': 'NCE'}
    recognized = set()
    for key, text in supplied:
        match = CE_VALUE.fullmatch(text)
        if not match:
            return None, 'unknown', 'unknown_or_non_scalar'
        value = float(match[1])
        explicit = units.get(match[2].lower())
        default = field_units[key]
        if (not isfinite(value) or value <= 0 or explicit is None or (explicit and default and explicit != default)
                or not (explicit or default)):
            return None, 'unknown', 'unknown_or_non_scalar'
        recognized.add((value, explicit or default))
    if len(recognized) != 1:
        return None, 'unknown', 'unknown_or_non_scalar'
    value, unit = recognized.pop()
    return value, unit, unit


def msp_records(stream, run, census):
    def finish(headers, peaks):
        name = headers['name']
        if name.split('.')[0] != run:
            raise ValueError('The original MSP record belongs to a different acquisition file')
        try:
            mz, rt = Decimal(headers['precursormz']), Decimal(headers['retentiontime'])
            count = int(headers['numpeaks'])
        except (KeyError, ValueError, InvalidOperation):
            census['invalid_header'] += 1
            return None
        if (headers.get('spectrumtype', '').upper() != 'MS2' or len(peaks) != count
                or not mz.is_finite() or mz <= 0 or not rt.is_finite() or rt < 0
                or any(not isfinite(m) or m <= 0 or not isfinite(i) or i < 0 for m, i in peaks)):
            census['invalid_ms2_record'] += 1
            return None
        valid_peaks = tuple(sorted((m, i) for m, i in peaks if i > 0))
        if len(valid_peaks) < MIN_POSITIVE_PEAKS:
            census['too_few_peaks'] += 1
            return None
        raw_adduct = headers.get('precursortype', '').replace(' ', '')
        if raw_adduct.lower() not in ('', 'unknown', 'na', 'n/a') and raw_adduct != ADDUCT:
            census['incompatible_explicit_msp_adduct'] += 1
            return None
        value, units, reason = collision_energy(headers)
        census[f'eligible_msp_ce_{reason}'] += 1
        instrument = headers.get('instrumenttype') or headers.get('instrument') or 'unknown'
        native = re.search(r'(?:^|,\s*)NativeID:"([^"]+)"', headers.get('comments', ''), re.IGNORECASE)
        return Extract(name, native[1] if native else '', mz, rt, valid_peaks, value, units, reason, instrument)

    headers, peaks = {}, []
    for raw in stream:
        line = raw.strip()
        if not line:
            continue
        if NAME_PREFIX.match(line):
            if headers:
                result = finish(headers, peaks)
                if result is not None:
                    yield result
            headers, peaks = {'name': NAME_PREFIX.sub('', line, count=1)}, []
            census['msp_records_read'] += 1
            continue
        if not headers:
            raise ValueError('MSP data precede the first Name header')
        match = PEAK.match(line)
        if match:
            peaks.append((float(match[1]), float(match[2])))
            continue
        key, sep, value = line.partition(':')
        if sep:
            key = normalized_field(key)
            value = value.strip()
            if key in {'precursormz', 'retentiontime', 'numpeaks', 'spectrumtype'} and key in headers:
                raise ValueError('Repeated key in a required MSP header')
            headers[key] = value
        else:
            census['unrecognized_msp_lines'] += 1
    if headers:
        result = finish(headers, peaks)
        if result is not None:
            yield result


def match_run(stream, run, challenges, census):
    ordered = sorted(challenges, key=lambda row: (row.mz, row.number))
    masses = [row.mz for row in ordered]
    selected = {}
    plausible = set()
    ambiguous = set()
    seen_names = set()
    for spectrum in msp_records(stream, run, census):
        if spectrum.name in seen_names:
            raise ValueError('Repeated NativeID in the same source MSP file')
        seen_names.add(spectrum.name)
        left = bisect_left(masses, spectrum.mz - MASS_TOL)
        right = bisect_right(masses, spectrum.mz + MASS_TOL)
        near = [c for c in ordered[left:right] if abs(spectrum.mz - c.mz) <= MASS_TOL
                and abs(spectrum.rt - c.rt) <= RT_TOL]
        protonated = [c for c in near if c.adduct == ADDUCT]
        if not protonated:
            continue
        plausible.update(c.number for c in protonated)
        if len(near) != 1:
            census['ambiguous_spectra_rejected'] += 1
            ambiguous.update(c.number for c in protonated)
            continue
        row = protonated[0]
        ordering = (-sum(intensity for _, intensity in spectrum.peaks), abs(spectrum.mz - row.mz),
                    abs(spectrum.rt - row.rt), spectrum.name)
        if row.number not in selected or ordering < selected[row.number][0]:
            selected[row.number] = (ordering, row, spectrum)
    census['challenges_with_ambiguous_match'] += len(ambiguous)
    census['challenges_with_only_ambiguous_matches'] += len(ambiguous - selected.keys())
    census['challenges_without_in_window_spectrum'] += sum(row.adduct == ADDUCT and row.number not in plausible
                                                           for row in ordered)
    return [(row, spectrum) for _, row, spectrum in selected.values()]


def selected_spectra(path):
    # Inspect only the known challenge CSV and .msp members. No tar paths are extracted.
    with tarfile.open(path, mode='r|gz') as archive:
        for member in archive:
            if member.isfile() and member.name == METADATA_NAME:
                with archive.extractfile(member) as raw:
                    rows = read_challenges(io.StringIO(raw.read().decode('utf-8-sig'), newline=''))
                break
        else:
            raise ValueError('Missing official CASMI 2022 challenge table')
    positives = {row.run for row in rows if row.adduct == ADDUCT}
    catalogue = defaultdict(list)
    for row in rows:
        if row.run in positives:
            catalogue[row.run].append(row)
    done = set()
    selected = []
    census = Counter(official_challenges=len(rows), protonated_challenges=sum(row.adduct == ADDUCT for row in rows),
                     positive_acquisition_files=len(positives), challenges_without_in_window_spectrum=0,
                     challenges_with_only_ambiguous_matches=0, ambiguous_spectra_rejected=0,
                     selected_exact_match_violations=0)
    with tarfile.open(path, mode='r|gz') as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.parent != PurePosixPath('casmi_2022/all') or name.suffix.lower() != '.msp':
                continue
            run = name.stem
            if run not in positives:
                continue
            if run in done:
                raise ValueError('Duplicate source MSP member for one tested acquisition')
            done.add(run)
            with archive.extractfile(member) as raw:
                stream = (line.decode('utf-8-sig') for line in raw)
                selected.extend(match_run(stream, run, catalogue[run], census))
    missing = positives - done
    census['missing_acquisition_files'] = len(missing)
    census['challenges_without_acquisition_file'] = sum(row.adduct == ADDUCT and row.run in missing for row in rows)
    if (len({row.number for row, _ in selected}) != len(selected)
            or len({(row.run, item.name) for row, item in selected}) != len(selected)
            or len(selected) + sum(census[k] for k in ('challenges_without_acquisition_file',
                 'challenges_without_in_window_spectrum', 'challenges_with_only_ambiguous_matches')) != census['protonated_challenges']):
        raise ValueError('Unresolved or repeated source challenge/spectrum assignment')
    if not selected:
        raise ValueError('No protonated source spectra pass strict acquisition matching')
    return selected, census


def shadow_id(namespace, topic, *parts):
    message = '\0'.join((topic, *parts)).encode()
    return topic + '_' + hmac.digest(namespace, message, 'sha256').hex()[:24]


def roster(namespace, selected):
    blind, labels = [], []
    ce_census = Counter({'missing': 0, 'unknown_or_non_scalar': 0, 'NCE': 0, 'eV': 0})
    for row, spectrum in selected:
        dm, dr = abs(row.mz - spectrum.mz), abs(row.rt - spectrum.rt)
        if dm > MASS_TOL or dr > RT_TOL or row.adduct != ADDUCT:
            raise ValueError('Selected spectrum fails exact precursor/RT and adduct constraints')
        mid = shadow_id(namespace, 'm', row.number)
        sid = shadow_id(namespace, 's', row.run, spectrum.name)
        mz, intensities = zip(*spectrum.peaks)
        apex = max(intensities)
        blind.append(dict(molecule_id=mid, spectrum_id=sid, precursor_mz=float(spectrum.mz), adduct=ADDUCT,
                          ionization_mode='positive', collision_energy_ev=spectrum.ce if spectrum.ce_units == 'eV' else None,
                          ms2_mzs=list(mz), ms2_normalized_intensities=[value / apex for value in intensities],
                          instrument_type=spectrum.instrument, collision_energy_orig=spectrum.ce,
                          collision_energy_orig_units=spectrum.ce_units, base_peak_intensity=apex))
        labels.append(dict(molecule_id=mid, truth_smiles=row.smiles, truth_inchikey=row.inchikey,
                           source_challenge_id=row.number, source_file=row.run, source_msp_name=spectrum.name,
                           source_native_id=spectrum.native_id,
                           challenge_mz=float(row.mz), challenge_rt_min=float(row.rt), measured_mz=float(spectrum.mz),
                           measured_rt_min=float(spectrum.rt), abs_precursor_delta_da=float(dm), abs_rt_delta_min=float(dr),
                           priority_or_bonus=row.priority))
        ce_census[spectrum.ce_status] += 1
    blind.sort(key=lambda row: row['molecule_id'])
    labels.sort(key=lambda row: row['molecule_id'])
    if len({c['molecule_id'] for c in blind}) != len(blind) or len({c['spectrum_id'] for c in blind}) != len(blind):
        raise ValueError('Collision in pseudonymous spectrum or molecule IDs')
    return blind, labels, ce_census


def write_csv(path, rows, columns):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def file_details(path):
    return {'bytes': path.stat().st_size, 'sha256': sha256(path.read_bytes()).hexdigest()}


def emit_blind(root, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    types = (pa.string(), pa.string(), pa.float64(), pa.string(), pa.string(), pa.float64(),
             pa.list_(pa.float64()), pa.list_(pa.float64()), pa.string(), pa.float64(), pa.string(), pa.float64())
    schema = pa.schema(list(zip(BLIND_COLUMNS, types, strict=True)))
    parquet = root / 'test.parquet'
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), parquet, compression='zstd')
    sample = root / 'sample_submission.csv'
    write_csv(sample, [{'molecule_id': row['molecule_id'], 'smiles': 'CCO'} for row in rows], ('molecule_id', 'smiles'))
    return [parquet, sample]


def acquire(mode, namespace, output):
    if mode not in ('blind', 'labels') or len(namespace) != 32:
        raise ValueError('Missing private acquisition mode or common 32-byte namespace')
    with TemporaryDirectory(prefix='casmi2022-holdout-') as directory:
        root = Path(directory)
        raw = root / ARCHIVE_NAME
        release = download_archive(raw)
        extraction, census = selected_spectra(raw)
        blind, labels, ce = roster(namespace, extraction)
        if mode == 'blind':
            files = emit_blind(root, blind)
        else:
            target = root / 'casmi2022_holdout_labels.csv'
            write_csv(target, labels, LABEL_COLUMNS)
            files = [target]
        manifest = root / f'casmi2022_holdout_{mode}_manifest.json'
        roster_hash = sha256(''.join(row['molecule_id'] + '\n' for row in blind).encode()).hexdigest()
        info = dict(status='sealed', mode=mode, source=RECORD, organizer_acquisition=ORGANIZER, archive=release,
                    license=LICENSE, attribution=CREATORS, namespace_commitment=sha256(namespace).hexdigest(),
                    cohort_roster_sha256=roster_hash, cases=len(blind), scans=len(blind),
                    measured_ce_ev=ce['eV'], measured_ce_nce=ce['NCE'], ce_missing=ce['missing'],
                    ce_unknown_or_non_scalar=ce['unknown_or_non_scalar'],
                    ce_missing_or_unknown=ce['missing'] + ce['unknown_or_non_scalar'],
                    records_with_source_native_id=sum(bool(row['source_native_id']) for row in labels),
                    instrument_unknown=sum(row['instrument_type'] == 'unknown' for row in blind),
                    collision_energy_scope='Only explicit numeric per-record MSP eV or NCE; no raw mzML or defaults',
                    mass_tolerance_da=float(MASS_TOL), rt_tolerance_min=float(RT_TOL),
                    minimum_positive_peaks=MIN_POSITIVE_PEAKS,
                    raw_match_policy='Exact source file; unambiguous same challenge within both windows; highest total intensity',
                    input_adduct_provenance='Organizer solution metadata adduct corroborated by exact-file acquisition match',
                    max_precursor_delta_da=max(row['abs_precursor_delta_da'] for row in labels),
                    max_retention_delta_min=max(row['abs_rt_delta_min'] for row in labels),
                    census=dict(census), priority_counts=dict(Counter(row['priority_or_bonus'] for row in labels)),
                    structure_isolation='Public external acquisition; competition/panel/reference structure exposure not yet audited',
                    outputs={file.name: file_details(file) for file in files}, labels_exported=mode == 'labels',
                    new_model_requests=0, competition_submission=False)
        manifest.write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')
        output.mkdir(parents=True, exist_ok=True)
        for artifact in [*files, manifest]:
            temp = output / (artifact.name + '.part')
            temp.write_bytes(artifact.read_bytes())
            temp.replace(output / artifact.name)
        print(json.dumps(info, allow_nan=False), flush=True)


def package(destination):
    destination.mkdir(parents=True, exist_ok=False)
    namespace = secrets.token_hex(32)
    source = Path(__file__).read_text().split('\ndef package(destination):', 1)[0]
    result = {}
    for mode in ('blind', 'labels'):
        output = destination / mode
        output.mkdir()
        slug = f'{SLUG}-{mode}'
        program = source + f"\n\nacquire({mode!r}, bytes.fromhex({namespace!r}), Path('/kaggle/working'))\n"
        compile(program, slug, 'exec')
        (output / 'run.py').write_text(program)
        metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                        is_private=True, enable_gpu=False, enable_internet=True, kernel_sources=[], dataset_sources=[],
                        competition_sources=[], docker_image=IMAGE)
        (output / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        result[mode] = dict(ref=f'jiyujia/{slug}', runtime_sha256=sha256(program.encode()).hexdigest(),
                            manifest=f'casmi2022_holdout_{mode}_manifest.json')
    (destination / 'asset_package.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(package(cli.parse_args().out)))
