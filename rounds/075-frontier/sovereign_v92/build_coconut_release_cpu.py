"""Materialize the primary December 2026 COCONUT catalogue on Kaggle CPU."""

import argparse
import json
from pathlib import Path

from run_phase6a_5panel_cpu import CPU_IMAGE

SLUG = 'enveda-075-wave41-coconut-dec2026-assets'
URL = 'https://coconut.s3.uni-jena.de/prod/downloads/2026-12/coconut_csv-12-2026.zip'

RUNNER = r'''
import csv
from hashlib import file_digest
import io
import json
import math
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

OUT = Path('/kaggle/working')
LIMIT = 320 << 20
SCHEMA = pa.schema([('identifier', pa.string()), ('smiles', pa.string()), ('formula', pa.string()),
                    ('raw_key', pa.string()), ('mass', pa.float64()), ('dois', pa.int32()),
                    ('collections', pa.int32()), ('organisms', pa.int32())])


def digest(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def download(path):
    with urlopen(Request(SOURCE, headers={'User-Agent': 'enveda-catalogue-audit/1'}), timeout=80) as response:
        header = {k: response.headers.get(k) for k in ('Content-Length', 'ETag', 'Last-Modified')}
        size = 0
        with path.open('wb') as out:
            while chunk := response.read(4 << 20):
                size += len(chunk)
                if size > LIMIT:
                    raise ValueError('Archive exceeds the published download limit')
                out.write(chunk)
    if header['Content-Length'] is not None and int(header['Content-Length']) != size:
        raise ValueError('Incomplete public download')
    return dict(bytes=size, sha256=digest(path), **header)


def columns(names):
    mapping = {name.casefold().strip(): name for name in names}
    options = dict(identifier=('identifier', 'coconut_id'), smiles=('canonical_smiles', 'smiles'),
                   formula=('molecular_formula', 'formula'), raw_key=('standard_inchi_key', 'inchikey'),
                   mass=('exact_molecular_weight', 'exact_mass', 'monoisotopic_mass'),
                   dois=('dois', 'doi'), collections=('collections',), organisms=('organisms',))
    available = {new: next((mapping[label] for label in variants if label in mapping), None)
                 for new, variants in options.items()}
    if any(available[key] is None for key in ('identifier', 'smiles', 'formula', 'raw_key', 'mass')):
        raise ValueError(f'Unexpected official COCONUT export columns: {list(mapping)}')
    return available


def project(source, table):
    csv.field_size_limit(32 << 20)
    kept, skipped = 0, 0
    with ZipFile(source) as bundle:
        members = [member for member in bundle.infolist()
                   if not member.is_dir() and PurePosixPath(member.filename).suffix.casefold() == '.csv'
                   and not member.filename.startswith('__MACOSX/')]
        if len(members) != 1 or members[0].file_size > 3 << 30:
            raise ValueError('Unexpected public archive inventory')
        member, = members
        with bundle.open(member) as raw, io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as text:
            reader = csv.DictReader(text)
            fields = columns(reader.fieldnames or ())
            pending = []
            with pq.ParquetWriter(table, SCHEMA, compression='zstd') as out:
                for row in reader:
                    data = {name: (row.get(field) or '').strip() for name, field in fields.items()}
                    try:
                        mass = float(data['mass'])
                    except ValueError:
                        mass = 0.
                    if not all(data[key] for key in ('identifier', 'smiles', 'formula', 'raw_key')) or not math.isfinite(mass) or mass <= 0:
                        skipped += 1
                        continue
                    data['mass'] = mass
                    for col in ('dois', 'collections', 'organisms'):
                        data[col] = len({value.strip() for value in data[col].split('|') if value.strip()})
                    pending.append(data)
                    kept += 1
                    if len(pending) == 32768:
                        out.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
                        pending.clear()
                if pending:
                    out.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
    if kept < 100000:
        raise ValueError(f'COCONUT release projection unexpectedly contains only {kept} matched rows')
    return dict(member=member.filename, export_columns=fields, kept=kept, skipped=skipped)


start = time.monotonic()
table = OUT / 'coconut_dec2026_index.parquet'
with TemporaryDirectory(prefix='coconut-release-') as work:
    source = Path(work) / 'public.zip'
    archive = download(source)
    print('[coconut-release] checked archive', json.dumps(archive), flush=True)
    projection = project(source, table)
report = dict(status='MATERIALIZED', release='2026-12', source=SOURCE,
              licence='CC0', licence_page='https://coconut.naturalproducts.net/download',
              archive=archive, projection=projection, output=table.name, output_sha256=digest(table),
              competition_inputs=False, competition_submission=False, elapsed_s=round(time.monotonic() - start, 3))
(OUT / 'coconut_dec2026_manifest.json').write_text(json.dumps(report, allow_nan=False, indent=2) + '\n')
print('[coconut-release] materialized', projection['kept'], report['output_sha256'], flush=True)
'''


def build(out):
    entry = f'SOURCE = {URL!r}\n' + RUNNER
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, enable_tpu=False, docker_image=CPU_IMAGE,
                competition_sources=[], dataset_sources=[], kernel_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    build(parser.parse_args().out)
