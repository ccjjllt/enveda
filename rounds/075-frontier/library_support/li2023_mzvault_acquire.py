"""Stage the exact public Li plant-standard mzVault file on Kaggle CPU."""

import argparse
from contextlib import closing
from hashlib import md5, sha256
from http.client import IncompleteRead
from inspect import getsource
import json
from pathlib import Path
import re
import sqlite3
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen


SLUG = 'enveda-075-li2023-plant-mzvault-assets'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f4f2f6b083ad2b2f'
RECORD = 'https://zenodo.org/records/6916522'
PAPER = 'https://doi.org/10.3390/ijms24032249'
LICENSE = 'https://creativecommons.org/licenses/by/4.0/'
URL = (RECORD + '/files/Creation%20of%20a%20Plant%20Metabolite%20Spectral%20Library%20for%20'
       'Untargeted%20and%20targeted%20Metabolomics.db?download=1')
SIZE = 5_898_240
MD5 = '993ad3bf4fa6f24b4547b999893f57b2'
SHA256 = '2f32b743d522c7b19e9bdf0855fd4c996b9acc7ccb0ed9a5d2087bd8e72499cc'
DATABASE = 'li2023_plant_mzvault.db'
RECEIPT = 'li2023_plant_mzvault_seal.json'


def fetch():
    request = Request(URL, headers={'User-Agent': 'Enveda-CASMI26-research/1.0'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                payload = response.read(SIZE + 1)
            break
        except (URLError, IncompleteRead, TimeoutError):
            if attempt == 2:
                raise
            sleep(3 * (attempt + 1))
    if (len(payload) != SIZE or md5(payload).hexdigest() != MD5 or sha256(payload).hexdigest() != SHA256
            or not payload.startswith(b'SQLite format 3\x00')):
        raise ValueError('The public author mzVault archive does not match the fixed SQLite file')
    return payload


def inspect_database(path):
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA trusted_schema=OFF')
        if tuple(db.execute('PRAGMA quick_check').fetchone()) != ('ok',):
            raise ValueError('The published SQLite database failed its integrity check')
        compounds = dict(db.execute('''
            SELECT count(*) AS rows, count(distinct CompoundId) AS ids,
                   count(nullif(trim(SmilesDescription), '')) AS with_smiles,
                   count(nullif(trim(InChiKey), '')) AS with_reported_inchikey,
                   count(nullif(trim(PubChemId), '')) AS with_pubchem_id,
                   sum(coalesce(length(Structure), 0)>0) AS with_structure
            FROM CompoundTable
        ''').fetchone())
        fixed_key = re.compile('[A-Z]{14}-[A-Z]{10}-[A-Z]')
        compounds['with_standard_format_inchikey'] = sum(
            bool(fixed_key.fullmatch(key.strip())) for (key,) in db.execute(
                'SELECT InChiKey FROM CompoundTable WHERE InChiKey IS NOT NULL'))
        measured = "PrecursorMass > 0 AND Polarity IN ('+', '-') AND length(blobMass) > 0 AND length(blobIntensity) > 0"
        spectra = dict(db.execute(f'''
            SELECT count(*) AS rows, count(distinct SpectrumId) AS ids,
                   count(distinct CompoundId) AS compound_ids,
                   sum(CASE WHEN {measured} THEN 1 ELSE 0 END) AS measured_rows,
                   sum(CASE WHEN {measured} AND length(blobMass)=length(blobIntensity) THEN 1 ELSE 0 END)
                       AS measured_equal_length_peak_blobs,
                   count(nullif(trim(PrecursorIonType), '')) AS with_declared_adduct,
                   count(nullif(trim(CollisionEnergy), '')) AS with_reported_energy,
                   sum(CASE WHEN NOT EXISTS (SELECT 1 FROM CompoundTable c WHERE c.CompoundId=s.CompoundId)
                       THEN 1 ELSE 0 END) AS orphan_spectra
            FROM SpectrumTable s
        ''').fetchone())
        groups = [dict(row) for row in db.execute(f'''
            SELECT Polarity AS polarity, FragmentationMode AS fragmentation,
                   count(*) AS spectra, count(distinct CompoundId) AS compound_ids
            FROM SpectrumTable WHERE {measured}
            GROUP BY Polarity, FragmentationMode ORDER BY Polarity, FragmentationMode
        ''')]
        representatives = [dict(row) for row in db.execute(f'''
            SELECT SpectrumId AS spectrum_id, Polarity AS polarity, FragmentationMode AS fragmentation,
                   PrecursorMass AS reported_precursor_mz, CollisionEnergy AS reported_energy,
                   PrecursorIonType AS reported_adduct, length(blobMass) AS mass_blob_bytes,
                   length(blobIntensity) AS intensity_blob_bytes
            FROM SpectrumTable WHERE {measured} ORDER BY SpectrumId LIMIT 2
        ''')]
    if ((compounds['rows'], compounds['ids'], spectra['rows'], spectra['ids']) != (506, 506, 1897, 1897)
            or spectra['measured_rows'] != 1896 or spectra['orphan_spectra'] or len(representatives) != 2):
        raise ValueError('The fixed author archive failed the row and association checks')
    return dict(compounds=compounds, spectra=spectra, measured_by_polarity_and_fragmentation=groups,
                representatives=representatives)


def acquire(out):
    out.mkdir(parents=True, exist_ok=True)
    database = out / DATABASE
    temporary = database.with_suffix('.part')
    seal = out / RECEIPT
    temporary_seal = seal.with_suffix('.part')
    try:
        temporary.write_bytes(fetch())
        checks = inspect_database(temporary)
        result = dict(status='sealed', role='author_asset_acquisition', device='CPU',
                      competition_submission=False, input_mounts=[], benchmark_labels_read=False,
                      source=dict(record=RECORD, version='v1', paper=PAPER, license=LICENSE, download=URL,
                                  author_standards_measured=544, author_standards_retained=502),
                      database=dict(file=DATABASE, bytes=SIZE, md5=MD5, sha256=SHA256),
                      checks=checks, structures_normalized=False, peaks_decoded=False,
                      collision_energy_policy='Preserve raw SQLite strings. The author describes NCE; the file values have no unit.')
        temporary_seal.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        temporary.replace(database)
        temporary_seal.replace(seal)
    finally:
        temporary.unlink(missing_ok=True)
        temporary_seal.unlink(missing_ok=True)
    print(json.dumps(dict(status='sealed', database_sha256=SHA256,
                          compound_rows=checks['compounds']['rows'], spectra_rows=checks['spectra']['rows'])))


def build(out):
    imports = ('from contextlib import closing\nfrom hashlib import md5, sha256\nfrom http.client import IncompleteRead\n'
               'import json, re, sqlite3\nfrom pathlib import Path\nfrom time import sleep\n'
               'from urllib.error import URLError\nfrom urllib.request import Request, urlopen')
    constants = ('RECORD', 'PAPER', 'LICENSE', 'URL', 'SIZE', 'MD5', 'SHA256', 'DATABASE', 'RECEIPT')
    runtime = '\n\n'.join((imports, '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
                           *(getsource(function) for function in (fetch, inspect_database, acquire)),
                           'acquire(Path("/kaggle/working"))\n'))
    compile(runtime, SLUG, 'exec')
    metadata = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, competition_sources=[],
                    dataset_sources=[], kernel_sources=[], docker_image=IMAGE)
    manifest = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(manifest)
    return dict(ref=metadata['id'] + '/1', device='CPU', private=True, internet=True,
                dataset_sources=[], kernel_sources=[], competition_sources=[], outputs=[DATABASE, RECEIPT],
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(manifest.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(cli.parse_args().out)))
