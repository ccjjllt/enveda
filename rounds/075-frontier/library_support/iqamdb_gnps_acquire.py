"""Acquire and bind the exact public GNPS IQAMDB spectra and metadata on Kaggle CPU."""

import argparse
from collections import Counter
from hashlib import sha256
from http.client import IncompleteRead
from inspect import getsource
import json
from math import isfinite
from pathlib import Path
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

from li2023_mzvault_acquire import IMAGE


SLUG = 'enveda-075-iqamdb-gnps-assets'
BASE = 'https://library.gnps2.org/api/libraries/IQAMDB'
SOURCE = {
    'full': ('json', 'iqamdb_gnps_full.json', 1_072_125,
             'b116c4361f7da0c9be29d8dd3768855e9973d8b087f4e29def085a3650814d86'),
    'slim': ('spectra', 'iqamdb_gnps_slim.json', 168_419,
             '7901f84ca26dfd7f2acbd95234c012c19cad7f8393fa653611771c5f1b0205a7'),
}
INDEX = 'https://library.gnps2.org/libraries'
PAPER = 'https://doi.org/10.1038/s41597-022-01345-y'
DEPOSITION = 'https://doi.org/10.25345/C55D8NG3T'
LICENSE_POLICY = 'https://ccms-ucsd.github.io/GNPSDocumentation/browselibraries/#license'
LICENSE = 'https://creativecommons.org/publicdomain/zero/1.0/'
PROJECTION = 'iqamdb_gnps_rows.json'
SEAL = 'iqamdb_gnps_seal.json'
N_SPECTRA = 317
ADDUCT_COUNTS = {'[M+H]+': 292, '[M-H2O+H]+': 1, '[M]+': 24}


def download(endpoint, size, expected):
    request = Request(f'{BASE}/{endpoint}', headers={'User-Agent': 'Enveda-CASMI26-research/1.0',
                                                     'Accept-Encoding': 'identity'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                payload = response.read(size + 1)
            break
        except (URLError, IncompleteRead, TimeoutError):
            if attempt == 2:
                raise
            sleep(3 * (attempt + 1))
    if len(payload) != size or sha256(payload).hexdigest() != expected:
        raise ValueError(f'GNPS IQAMDB /{endpoint} differs from the frozen public snapshot')
    return payload


def positive_mass(value):
    if type(value) not in (str, int, float):
        raise ValueError('Expected the recorded precursor mass')
    numeric = float(value)
    if not isfinite(numeric) or numeric <= 0:
        raise ValueError('Expected a finite positive precursor mass')
    return numeric


def matching_optional_mass(raw, slim):
    if raw is None or raw == '':
        return slim is None
    return slim is not None and float(raw) == slim


def audit(full, slim):
    if type(full) is not list or type(slim) is not list or len(full) != N_SPECTRA or len(slim) != N_SPECTRA:
        raise ValueError('Expected all 317 GNPS Standard spectrum records in both projections')
    rows = []
    for i, (record, row) in enumerate(zip(full, slim, strict=True)):
        metadata, peaks = record['metadata'], record['peaks']
        sid, smiles, adduct, key = row['spectrum_id'], row['smiles'], row['adduct'], row['inchikey']
        if (type(row['spectrum_index']) is not int or row['spectrum_index'] != i or metadata['SPECTRUMID'] != sid
                or not sid.startswith('CCMSLIB') or not sid.removeprefix('CCMSLIB').isdigit()
                or not isinstance(smiles, str) or not smiles.strip() or metadata['SMILES'] != smiles
                or not isinstance(key, str) or not key.strip() or metadata['INCHIAUX'] != key
                or adduct not in ADDUCT_COUNTS or metadata['ADDUCT'] != adduct
                or row['ion_mode'] != 'Positive' or metadata['IONMODE'] != row['ion_mode']
                or metadata['MSLEVEL'] != '2' or metadata['IONSOURCE'] != 'LC-ESI'):
            raise ValueError(f'GNPS source and slim record disagree at index {i}')
        experimental = positive_mass(row['precursor_mz_experimental'])
        selected = positive_mass(row['precursor_mz'])
        if (positive_mass(metadata['PEPMASS_EXPERIMENTAL']) != experimental
                or positive_mass(metadata['PEPMASS']) != selected):
            raise ValueError(f'GNPS source and slim precursor masses disagree for {sid}')
        if (type(peaks) is not list or not peaks or not all(
                type(peak) is list and len(peak) == 2
                and all(type(value) in (int, float) and isfinite(value) for value in peak)
                and peak[0] > 0 and peak[1] >= 0 for peak in peaks)
                or not any(peak[1] > 0 for peak in peaks)):
            raise ValueError(f'Expected a finite MS/MS peak list with positive signal for {sid}')
        raw_theoretical = metadata.get('PEPMASS_THEORETICAL')
        slim_theoretical = row['precursor_mz_theoretical']
        rows.append(dict(spectrum_index=i, spectrum_id=sid, smiles=smiles, supplied_inchikey=key,
                         recorded_adduct=adduct, recorded_ion_mode=row['ion_mode'],
                         precursor_mz_experimental=experimental, precursor_mz_selected=selected,
                         raw_theoretical_precursor=raw_theoretical, slim_theoretical_precursor=slim_theoretical,
                         theoretical_fields_agree=matching_optional_mass(raw_theoretical, slim_theoretical),
                         peak_count=len(peaks)))
    ids = {row['spectrum_id'] for row in rows}
    keys = {row['supplied_inchikey'] for row in rows}
    counts = dict(Counter(row['recorded_adduct'] for row in rows))
    peak_counts = [row['peak_count'] for row in rows]
    theoretical_matches = sum(row['theoretical_fields_agree'] for row in rows)
    if (len(ids), len(keys), counts, sum(peak_counts), min(peak_counts), max(peak_counts), theoretical_matches) != (
            N_SPECTRA, 313, ADDUCT_COUNTS, 24_956, 7, 182, 293):
        raise ValueError('GNPS IQAMDB snapshot census did not reconcile')
    summary = dict(spectra=len(rows), distinct_spectrum_ids=len(ids), distinct_supplied_inchikeys=len(keys),
                   positive_mode=len(rows), recorded_adduct_counts=counts, valid_peak_rows=len(rows),
                   peak_pairs=sum(peak_counts), peak_count_range=[min(peak_counts), max(peak_counts)],
                   theoretical_precursor_agreement=theoretical_matches)
    return rows, summary


def write_file(path, payload):
    temporary = path.with_suffix(path.suffix + '.part')
    try:
        temporary.write_bytes(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def acquire(out):
    payloads = {role: download(endpoint, size, expected) for role, (endpoint, _, size, expected) in SOURCE.items()}
    rows, counts = audit(json.loads(payloads['full']), json.loads(payloads['slim']))
    projection = (json.dumps(rows, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
    files = {role: dict(file=name, bytes=size, sha256=expected, url=f'{BASE}/{endpoint}')
             for role, (endpoint, name, size, expected) in SOURCE.items()}
    files['rows'] = dict(file=PROJECTION, bytes=len(projection), sha256=sha256(projection).hexdigest())
    seal = dict(status='sealed', role='author_asset_acquisition', device='CPU', internet=True, input_mounts=[],
                benchmark_labels_read=False, competition_submission=False, structures_normalized=False,
                ions_filtered=False, records=counts, artifacts=files,
                source=dict(collection='IQAMDB', category='GNPS Standard', index=INDEX,
                            author_paper=PAPER, paper_reported_spectra=320, original_deposition=DEPOSITION,
                            massive_accession='MSV000088909', spectra_license=LICENSE, license_policy=LICENSE_POLICY,
                            attribution='Agnès et al., Scientific Data 9, 270 (2022); direct GNPS submission.'),
                precursor_scope='Retain the reported experimental and selected precursor separately. Preserve both original '
                                'theoretical fields for records where the slim projection does not give the same value.')
    out.mkdir(parents=True, exist_ok=True)
    for role, data in payloads.items():
        write_file(out / files[role]['file'], data)
    write_file(out / PROJECTION, projection)
    write_file(out / SEAL, (json.dumps(seal, indent=2, allow_nan=False) + '\n').encode())
    print(json.dumps(dict(status='sealed', spectra=counts['spectra'], peak_pairs=counts['peak_pairs'])), flush=True)


def build(out):
    constants = ('BASE', 'SOURCE', 'INDEX', 'PAPER', 'DEPOSITION', 'LICENSE_POLICY', 'LICENSE',
                 'PROJECTION', 'SEAL', 'N_SPECTRA', 'ADDUCT_COUNTS')
    imports = ('from collections import Counter\nfrom hashlib import sha256\nfrom http.client import IncompleteRead\n'
               'import json\nfrom math import isfinite\nfrom pathlib import Path\nfrom time import sleep\n'
               'from urllib.error import URLError\nfrom urllib.request import Request, urlopen')
    runtime = '\n\n'.join((imports, '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
                           *(getsource(fn) for fn in (download, positive_mass, matching_optional_mass,
                                                      audit, write_file, acquire)),
                           'acquire(Path("/kaggle/working"))\n'))
    compile(runtime, SLUG, 'exec')
    metadata = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, competition_sources=[],
                    dataset_sources=[], kernel_sources=[], docker_image=IMAGE)
    manifest = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(manifest)
    return dict(ref=metadata['id'] + '/1', device='CPU', private=True, internet=True, input_mounts=[],
                outputs=[*(item[1] for item in SOURCE.values()), PROJECTION, SEAL],
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(manifest.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(cli.parse_args().out)))
