"""Freeze three direct GNPS2 depositions for an independent library transfer assay."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import sleep
from urllib.request import Request, urlopen


OWNER = 'jiyujia'
SLUG = 'enveda-075-gnps2-recent-ref-asset'
VERSION = 3
INDEX = 'https://library.gnps2.org/libraries'
LICENSING = 'https://ccms-ucsd.github.io/GNPSDocumentation/browselibraries/#license'
SOURCE = {
    'CEMBIO_OXYLIPINS': dict(expected=75, tier='direct_standard', paper='https://doi.org/10.1021/acs.analchem.5c06084',
                            deposited='https://doi.org/10.5281/zenodo.17176661'),
    'USER-CONTRIBUTED-GNPS2': dict(expected=1543, tier='direct_standard'),
    'N-ACYL-DIPEPTIDES': dict(expected=5225, tier='multiplex_synthesis'),
}
BASE = 'https://library.gnps2.org/api/libraries'
ASSET_SEAL = 'gnps2_recent_reference_seal.json'
ASSET_ROWS = 'gnps2_recent_reference_rows.json'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f4f2f6b083ad2b2f'
LIMIT = 480_000_000
ION_ALIASES = {
    'M+H': '[M+H]+', 'M-H': '[M-H]-', 'M+NA': '[M+Na]+', 'M+K': '[M+K]+',
    'M+NH4': '[M+NH4]+', 'M+NH3+H': '[M+NH4]+', 'M+H+NH3': '[M+NH4]+',
    'M+H-H2O': '[M-H2O+H]+', 'M-H2O+H': '[M-H2O+H]+', 'M-H2O-H': '[M-H-H2O]-',
    'M-H-H2O': '[M-H-H2O]-', 'M+H-2H2O': '[M-2H2O+H]+', 'M-2H2O+H': '[M-2H2O+H]+',
    'M+FA-H': '[M+HCOO]-', 'M+HCOO': '[M+HCOO]-', 'M+CL': '[M+Cl]-',
}
STANDARD = {'commercial', 'purchased commercially', 'purified', 'isolated', 'standard', 'authentic standard'}
MISSING = {'', 'unknown', 'null', 'n/a', 'na', 'none', 'not available', '-1'}
ALLOWED = {'cc0', 'cc0 1.0', 'cc0-1.0', 'https://creativecommons.org/publicdomain/zero/1.0',
           'cc by 4.0', 'cc-by-4.0', 'https://creativecommons.org/licenses/by/4.0'}


def emit(path, obj):
    raw = (json.dumps(obj, sort_keys=True, allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def first(row, *fields):
    return next((str(row[k]).strip() for k in fields if isinstance(row.get(k), (str, int, float))
                 and str(row[k]).strip().casefold() not in MISSING), None)


def positive(value):
    from math import isfinite

    try:
        result = float(str(value).split()[0])
    except (ValueError, IndexError):
        return None
    return result if isfinite(result) and result > 0 else None


def adduct(value):
    value = re.sub(r'\s+', '', value or '').upper()
    bracket = re.fullmatch(r'\[([^]]+)\]([+-])', value)
    if bracket:
        named = ION_ALIASES.get(bracket.group(1))
        return named if named and named.endswith(bracket.group(2)) else None
    return ION_ALIASES.get(value)


def download(url, expected_content):
    request = Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'Enveda-reference-intake/1'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=75) as response:
                content = response.read(LIMIT + 1)
                actual_url = response.geturl()
                content_type = response.headers.get_content_type()
            break
        except OSError:
            if attempt == 2:
                raise
            sleep(2 + 2 * attempt)
    if len(content) > LIMIT or actual_url != url or expected_content not in content_type:
        raise ValueError(f'Unexpected public response for {url}: {content_type}, {len(content)} bytes')
    return content, dict(url=url, bytes=len(content), sha256=sha256(content).hexdigest())


def accession(row):
    sid = first(row, 'SPECTRUMID', 'spectrum_id', 'spectrumId', 'SpectrumID', 'spectrumID', 'accession')
    if sid:
        return sid
    usi = first(row, 'usi', 'USI', 'Universal_Spectrum_Identifier')
    if usi and ':accession:' in usi:
        return usi.split(':accession:', 1)[1].split(':', 1)[0]
    return None


def parse_rows(blob):
    data = json.loads(blob)
    if isinstance(data, dict):
        collections = [data[key] for key in ('rows', 'data', 'items', 'results', 'spectra')
                       if isinstance(data.get(key), list)]
        if len(collections) == 1:
            data = collections[0]
    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
        raise ValueError('GNPS response does not contain a per-spectrum list')
    return data


def index_unique(rows, section, counts):
    index, collisions = {}, set()
    for raw in rows:
        meta = raw.get('metadata', raw)
        if not isinstance(meta, dict):
            raise ValueError('Original GNPS2 spectra require structured metadata')
        sid = accession(meta) or accession(raw)
        if sid is None:
            counts[f'{section}_no_accession'] += 1
            continue
        if sid in collisions:
            counts[f'{section}_conflicting_duplicate_rows'] += 1
        elif sid in index:
            if index[sid] == raw:
                counts[f'{section}_equal_duplicate_rows'] += 1
            else:
                counts[f'{section}_conflicting_duplicate_accessions'] += 1
                del index[sid]
                collisions.add(sid)
        else:
            index[sid] = raw
    return index


def scan_library(library, tier, original, slim):
    stats, adducts, fields, columns, provenance = (Counter() for _ in range(5))
    originals = index_unique(original, 'original', stats)
    by_sid = index_unique(slim, 'slim', stats)
    records = []
    seen = set()
    for sid, raw in originals.items():
        body = raw.get('metadata', raw)
        fields.update(body.keys())
        columns.update(raw.keys())
        if sid not in by_sid:
            stats['no_version_matching_spectrum_id'] += 1
            continue
        seen.add(sid)
        projection = by_sid[sid]
        license_tag = first(body, 'License', 'Licence', 'license', 'licence')
        if license_tag is not None and license_tag.casefold().rstrip('/') not in ALLOWED:
            stats['other_license'] += 1
            continue
        notes = ' '.join(str(body.get(k, '')) for k in ('source', 'Source', 'LIBRARYNAME', 'DBNAME', 'PRECURSOR_TYPE',
                         'source_file', 'FILENAME', 'SOURCEDATASET', 'Compound_Source', 'COMPOUNDSOURCE')).casefold()
        if re.search(r'nist|casmi|mona|propagat|in.?silico|simulat|synthetic prediction|massql', notes):
            stats['other_origin'] += 1
            continue
        level = first(body, 'MSLEVEL', 'ms_level', 'msLevel', 'MsLevel') or first(projection, 'ms_level', 'msLevel')
        if level != '2':
            stats[f'ms_level:{level}'] += 1
            continue
        structure = first(body, 'SMILES', 'smiles', 'Smiles') or first(projection, 'smiles', 'Smiles')
        key = first(body, 'INCHIAUX', 'INCHIKEY', 'InChIKey_smiles', 'InChIKey', 'inchikey') or first(projection, 'inchikey')
        ion = adduct(first(body, 'ADDUCT', 'Adduct', 'adduct'))
        slim_ion = adduct(first(projection, 'adduct', 'Adduct'))
        if not structure or not key or not re.fullmatch(r'[A-Z]{14}-[A-Z]{10}-[A-Z]', key):
            stats['no_structured_identity'] += 1
            continue
        if not ion or (slim_ion and slim_ion != ion):
            stats['no_agreed_explicit_adduct'] += 1
            continue
        mode = first(body, 'IONMODE', 'Ion_Mode', 'ion_mode', 'ionMode') or first(projection, 'ion_mode')
        if mode and {'positive': '+', 'negative': '-', 'pos': '+', 'neg': '-', '+': '+', '-': '-'}.get(mode.casefold()) != ion[-1]:
            stats['ion_mode_conflict'] += 1
            continue
        experimental = positive(first(body, 'PEPMASS_EXPERIMENTAL', 'precursor_mz_experimental'))
        experimental = experimental or positive(first(projection, 'precursor_mz_experimental'))
        primary = positive(first(body, 'PEPMASS', 'PRECURSOR_MZ', 'precursor_mz', 'Precursor_MZ'))
        primary = primary or positive(first(projection, 'precursor_mz'))
        mass = experimental or primary
        if mass is None:
            stats['no_precursor'] += 1
            continue
        peaks = raw.get('peaks') or raw.get('peaks_json') or body.get('peaks_json')
        if isinstance(peaks, str):
            peaks = json.loads(peaks)
        if not isinstance(peaks, list) or len(peaks) < 6:
            stats['missing_peak_arrays'] += 1
            continue
        peaks = [(mz, intensity) for pair in peaks if isinstance(pair, list) and len(pair) >= 2
                 and (mz := positive(pair[0])) is not None and (intensity := positive(pair[1])) is not None]
        if len(peaks) < 6:
            stats['fewer_than_six_positive_peaks'] += 1
            continue
        acquisition = first(body, 'SOURCE_SCAN_USI', 'SOURCEUSI', 'USI', 'usi', 'ORIGINALUSI', 'SOURCE_FILE', 'FILENAME', 'file_name')
        stated = first(body, 'COMPOUNDSOURCE', 'COMPOUND_SOURCE', 'Compound_Source', 'compound_source')
        quality = first(body, 'LIBRARYQUALITY', 'LIBQUALITY', 'LIBRARY_CLASS', 'Library_Class', 'library_class')
        provenance[f'compound_source:{stated}'] += 1
        provenance[f'library_quality:{quality}'] += 1
        cembio = (library == 'CEMBIO_OXYLIPINS' and len(original) == len(slim) == 75 and ion == '[M-H]-'
                  and first(body, 'COLLISION_ENERGY') in ('20', '20.0', '20.00', '20 eV'))
        trusted = (tier == 'direct_standard' and ((stated and stated.casefold() in STANDARD) or cembio))
        observation = 'explicit_experimental' if experimental else 'library_reported_precursor'
        stats[observation] += 1
        stats['acquisition_provenance'] += acquisition is not None
        stats['standard_attribution'] += bool(trusted)
        stats['paper_cembio_20ev_ion'] += cembio
        adducts[ion] += 1
        records.append(dict(accession=library + '/' + sid, library=library, directory=library, source_accession=sid,
                            tier='direct_standard' if trusted else (
                                'multiplex_synthesis' if tier == 'multiplex_synthesis' else 'unconfirmed_standard'),
                            smiles=structure, raw_key=key, adduct=ion, precursor=mass, peaks=peaks,
                            mass_evidence=observation, acquisition=acquisition))
    return records, dict(original_rows=len(original), slim_rows=len(slim), same_accession=len(seen),
                         accepted=len(records), original_metadata_fields=sorted(fields), original_row_fields=sorted(columns),
                         by_adduct=dict(adducts), provenance_fields=dict(provenance), counts=dict(stats))


def acquire(out):
    catalog, catalog_info = download(INDEX, 'html')
    rows, reports = [], {}
    for library, plan in SOURCE.items():
        if library.encode() not in catalog:
            raise ValueError(f'{library} is no longer in the direct GNPS2 index')
        prefix = f'{BASE}/{library}'
        full, full_info = download(f'{prefix}/json', 'json')
        slim, slim_info = download(f'{prefix}/spectra', 'json')
        matched, report = scan_library(library, plan['tier'], parse_rows(full), parse_rows(slim))
        if not report['same_accession']:
            raise ValueError(f'No mutually bound records in full and slim exports for {library}')
        reports[library] = dict(report, full=full_info, slim=slim_info, catalog_count_snapshot=plan['expected'],
                                primary_paper=plan.get('paper'), author_deposition=plan.get('deposited'))
        print(json.dumps({library: reports[library]}), flush=True)
        rows.extend(matched)
    pin = emit(out / ASSET_ROWS, rows)
    report = dict(status='sealed', license_policy=LICENSING, catalog=catalog_info, sources=reports,
                  accepted_rows=len(rows), row_sha256=pin,
                  by_tier=dict(Counter(row['tier'] for row in rows)),
                  competition_data=False, competition_submission=False)
    emit(out / ASSET_SEAL, report)


def build(out):
    code = Path(__file__).read_text().rsplit('if __name__ ==', 1)[0]
    code += 'acquire(Path("/kaggle/working"))\n'
    compile(code, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, dataset_sources=[], kernel_sources=[],
                competition_sources=[], docker_image=IMAGE)
    runtime = code.encode()
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_bytes(runtime)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=f'{OWNER}/{SLUG}/{VERSION}', runtime_sha256=sha256(runtime).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), observer_output=ASSET_SEAL,
                private=True, internet=True, device='CPU', competition_submission=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(parser.parse_args().out)))
