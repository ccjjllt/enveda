"""Census source-declared timsTOF standards in the original mFam MassBank contribution."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from tempfile import TemporaryFile
from time import monotonic
from zipfile import ZipFile

import requests


COMMIT = 'a91b1ca4841aea536545f7c1d452c1f80d225e84'
SOURCE = 'https://github.com/MassBank/MassBank-data/commit/' + COMMIT
ARCHIVE = 'https://codeload.github.com/MassBank/MassBank-data/zip/' + COMMIT
ARTICLE = 'https://doi.org/10.1007/s11306-026-02480-y'
PREFIX = f'MassBank-data-{COMMIT}/mFam/'
MEMBER = re.compile(re.escape(PREFIX) + r'(MSBNK-mFam-[A-Za-z0-9_-]+)\.txt\Z')
TIMSTOF = re.compile(r'(?<![a-z])tims[\s_-]*tof', re.IGNORECASE)
INCHIKEY = re.compile(r'[A-Z]{14}-[A-Z]{10}-[A-Z]\Z')
ION = re.compile(r'\[M[^\]]*\]([1-9][0-9]*)?([+-])\Z', re.IGNORECASE)
CHARGE = re.compile(r'([+-]?[1-9][0-9]*|[1-9][0-9]*[+-])\Z')
UNKNOWN = {'', 'na', 'n/a', 'unknown', 'not reported', 'null', '-'}
LICENSES = {'cc0', 'cc0 1.0', 'cc by', 'cc by 3.0', 'cc by 4.0'}
ARCHIVE_LIMIT = 512 * 1024 * 1024
HEADER_LIMIT = 32 * 1024
DOWNLOAD_SECONDS = 300


def download(destination):
    started = monotonic()
    digest = sha256()
    total = 0
    with requests.get(ARCHIVE, stream=True, timeout=(15, 30), allow_redirects=False) as response:
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError('Unexpected HTTP response for the pinned GitHub archive')
        length = response.headers.get('Content-Length')
        if length and int(length) > ARCHIVE_LIMIT:
            raise ValueError('The pinned ZIP exceeds the declared transfer budget')
        for chunk in response.iter_content(1024 * 1024):
            total += len(chunk)
            if total > ARCHIVE_LIMIT or monotonic() - started > DOWNLOAD_SECONDS:
                raise ValueError('The pinned ZIP exceeded the byte or time budget')
            digest.update(chunk)
            destination.write(chunk)
    return total, digest.hexdigest()


def fields(stream):
    metadata = defaultdict(list)
    digest = sha256()
    size = 0
    while line := stream.readline(HEADER_LIMIT + 1):
        size += len(line)
        if size > HEADER_LIMIT:
            raise ValueError('MassBank header exceeded per-record budget')
        if line.startswith(b'PK$PEAK:') or line.rstrip() == b'//':
            return metadata, digest.hexdigest()
        digest.update(line)
        key, sep, value = line.decode('utf-8').strip().partition(': ')
        if sep:
            metadata[key].append(value.strip())
    raise ValueError('No MassBank record boundary')


def one(values):
    candidates = {value for value in values if value.casefold() not in UNKNOWN}
    return next(iter(candidates)) if len(candidates) == 1 else None


def values(metadata, group, label):
    prefix = label + ' '
    return [value[len(prefix):].strip() for value in metadata.get(group, [])
            if value.upper().startswith(prefix)]


def observed_ion(metadata, mode):
    adduct = one(values(metadata, 'MS$FOCUSED_ION', 'PRECURSOR_TYPE'))
    adduct = adduct.replace(' ', '') if adduct else None
    match = ION.fullmatch(adduct or '')
    explicit = one(values(metadata, 'MS$FOCUSED_ION', 'CHARGE'))
    charges = set()
    if explicit and CHARGE.fullmatch(explicit):
        if explicit[0].isdigit() and explicit[-1].isdigit():
            explicit += '+' if mode == 'POSITIVE' else '-'
        charges.add(int(explicit[-1] + explicit[:-1]) if explicit[-1] in '+-' else int(explicit))
    if match:
        charges.add(int(match[2] + (match[1] or '1')))
    charge = next(iter(charges)) if len(charges) == 1 else None
    if charge is None or (charge > 0) != (mode == 'POSITIVE'):
        return None, None
    return adduct if match else None, charge


def inspect_record(accession, metadata, header_sha256, counts):
    if one(metadata.get('ACCESSION', [])) != accession:
        counts['accession_mismatch'] += 1
        return None
    instrument = one(metadata.get('AC$INSTRUMENT', []))
    instrument_type = one(metadata.get('AC$INSTRUMENT_TYPE', []))
    if not any(TIMSTOF.search(value) for value in (instrument, instrument_type) if value):
        return None
    counts['explicit_timstof'] += 1
    ms_type = one(values(metadata, 'AC$MASS_SPECTROMETRY', 'MS_TYPE'))
    if (ms_type or '').upper() != 'MS2':
        counts['timstof_missing_or_other_ms_type'] += 1
        return None
    counts['explicit_timstof_ms2'] += 1
    collision_energy = one(values(metadata, 'AC$MASS_SPECTROMETRY', 'COLLISION_ENERGY'))
    if collision_energy is None:
        counts['timstof_ms2_no_reported_ce'] += 1
    if not any(' '.join(value.casefold().split()) == 'confidence pure standard'
               for value in metadata.get('COMMENT', [])):
        counts['timstof_ms2_no_pure_standard_label'] += 1
        return None
    counts['timstof_ms2_pure_standard'] += 1
    license_label = one(metadata.get('LICENSE', []))
    if (license_label or '').casefold() not in LICENSES:
        counts['pure_standard_license_not_allowed'] += 1
        return None
    inchikey = one(values(metadata, 'CH$LINK', 'INCHIKEY'))
    if not inchikey or not INCHIKEY.fullmatch(inchikey):
        counts['pure_standard_missing_or_ambiguous_inchikey'] += 1
        return None
    mode = (one(values(metadata, 'AC$MASS_SPECTROMETRY', 'ION_MODE')) or '').upper()
    adduct, charge = observed_ion(metadata, mode) if mode in ('POSITIVE', 'NEGATIVE') else (None, None)
    if charge is None:
        counts['pure_standard_missing_or_conflicting_ion'] += 1
        return None
    precursor = one(values(metadata, 'MS$FOCUSED_ION', 'PRECURSOR_M/Z'))
    try:
        precursor_mz = float(precursor)
    except (TypeError, ValueError):
        precursor_mz = None
    if precursor_mz is not None and (not isfinite(precursor_mz) or precursor_mz <= 0):
        precursor_mz = None
    explicit_ev = bool(collision_energy and re.fullmatch(r'\d+(?:\.\d+)?\s*ev', collision_energy, re.I))
    institution = one(metadata.get('INSTITUTION', []) + values(metadata, 'COMMENT', 'INSTITUTION')
                      + values(metadata, 'COMMENT', 'ACQUISITION_INSTITUTION'))
    return dict(accession=accession, inchikey=inchikey, structure_key=inchikey[:14],
                name=next(iter(metadata.get('CH$NAME', [])), None),
                formula=one(metadata.get('CH$FORMULA', [])), smiles=one(metadata.get('CH$SMILES', [])),
                instrument=instrument, instrument_type=instrument_type, ion_mode=mode, adduct=adduct, charge=charge,
                precursor_mz=precursor_mz, collision_energy=collision_energy, explicit_ev=explicit_ev,
                acquisition_institution=institution, authors=one(metadata.get('AUTHORS', [])),
                publication=one(metadata.get('PUBLICATION', [])), license=license_label,
                splash=one(metadata.get('PK$SPLASH', [])), header_sha256=header_sha256)


def collect(stream):
    counts = Counter()
    selected = []
    with ZipFile(stream) as archive:
        members = {}
        for member in archive.infolist():
            if not member.is_dir() and member.filename.startswith(PREFIX):
                match = MEMBER.fullmatch(member.filename)
                if match:
                    accession = match[1]
                    if accession in members:
                        raise ValueError('Duplicate accession in the exact mFam subtree')
                    members[accession] = member
        if not 1000 <= len(members) <= 10000:
            raise ValueError('Unexpected record count in the exact mFam subtree')
        counts['members'] = len(members)
        accession_sha256 = sha256('\n'.join(sorted(members)).encode()).hexdigest()
        for accession, member in sorted(members.items()):
            try:
                with archive.open(member) as record:
                    metadata, header_sha256 = fields(record)
            except (UnicodeError, ValueError):
                counts['unreadable_headers'] += 1
                continue
            counts['headers_parsed'] += 1
            candidate = inspect_record(accession, metadata, header_sha256, counts)
            if candidate is not None:
                selected.append(candidate)
    return counts, accession_sha256, selected


def write_json(path, value):
    data = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True) + '\n').encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    report = dict(source=SOURCE, archive=ARCHIVE, article=ARTICLE, source_commit=COMMIT,
                  publication_spectra=7872, publication_structures=2126, competition_submission=False,
                  execution_scope='Pinned public MassBank mFam metadata census. No peak arrays parsed or exported.',
                  novelty_evaluated=False, transfer_limit_bytes=ARCHIVE_LIMIT, max_header_bytes=HEADER_LIMIT)
    try:
        with TemporaryFile() as stream:
            size, sha = download(stream)
            report.update(archive_bytes=size, archive_sha256=sha)
            counts, accession_sha256, selected = collect(stream)
    except (requests.RequestException, ValueError) as error:
        report.update(status='source_unavailable', reason=type(error).__name__)
        if isinstance(error, ValueError):
            report['detail'] = str(error)
        write_json(out / 'mfam_massbank_census.json', report)
        return
    file = 'mfam_timstof_candidate_metadata.json'
    retained = dict(records=len(selected), structure_keys=len({row['structure_key'] for row in selected}),
                    inchikeys=len({row['inchikey'] for row in selected}),
                    missing_ce=sum(row['collision_energy'] is None for row in selected),
                    explicit_ev=sum(row['explicit_ev'] for row in selected),
                    missing_institution=sum(row['acquisition_institution'] is None for row in selected),
                    adducts=dict(Counter(row['adduct'] or '(missing)' for row in selected)),
                    instrument=dict(Counter(row['instrument'] or row['instrument_type'] for row in selected)),
                    licenses=dict(Counter(row['license'] for row in selected)))
    report.update(status='inventoried', counts=dict(counts), retained=retained,
                  accession_sha256=accession_sha256, payload=dict(file=file, sha256=write_json(out / file, selected)))
    write_json(out / 'mfam_massbank_census.json', report)


def build(out):
    out.mkdir(parents=True)
    source = Path(__file__).read_text().split('\ndef build(out):', 1)[0]
    runner = source.replace('import argparse\n', '', 1) + '\nrun(Path("/kaggle/working"))\n'
    compile(runner, 'run.py', 'exec')
    (out / 'run.py').write_text(runner)
    meta = dict(id='qingyu1232/enveda-075-mfam-massbank-census', title='Enveda 075 mFam MassBank census',
                code_file='run.py', language='python', kernel_type='script', is_private=True,
                enable_gpu=False, enable_internet=True, dataset_sources=[], kernel_sources=[], competition_sources=[],
                docker_image='gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f')
    return dict(runtime_sha256=sha256(runner.encode()).hexdigest(),
                metadata_sha256=write_json(out / 'kernel-metadata.json', meta))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args().out)))
