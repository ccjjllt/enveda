"""Verify and inspect the licensed CIeaD supplement without exporting spectral rows."""

import argparse
from collections import Counter
from hashlib import md5, sha256
from inspect import getsource
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

from li2023_mzvault_acquire import IMAGE


OWNER = 'zhuating'
SLUG = 'enveda-075-ciead-supplement-schema'
META_URL = 'https://api.figshare.com/v2/articles/30773398/versions/1'
DOWNLOAD = 'https://ndownloader.figshare.com/files/60060550'
SOURCE_NAME = 'js5c00329_si_002.xlsx'
RESULT = 'ciead_supplement_schema.json'
SIZE = 1_384_149
MD5 = '87e14936cd80ef6876c344032ab2f616'
LICENSE = 'https://creativecommons.org/licenses/by-nc/4.0/'
PAPER = '10.1021/jasms.5c00329'
SUPPLEMENT = PAPER + '.s002'
NUMBER = r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?'
PAIR = rf'{NUMBER}\s*:\s*{NUMBER}'
HEADER = r'\b(?:mz|m/z|mass|intensity|peaks?|smiles|inchikey|inchi|cid|adduct|formula|collision|fragment|spectrum|spectra|polarity|compound|precursor|product ion|name|ms2|ms/ms|ms\^2)\b'


def fetch(url, limit):
    request = Request(url, headers={'User-Agent': 'Enveda-CASMI26-research/1.0',
                                    'Accept-Encoding': 'identity'})
    with urlopen(request, timeout=70) as response:
        data = response.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError('The public Figshare response does not fit the pinned manifest')
    return data


def verify_manifest(manifest):
    if (manifest['id'], manifest['version'], manifest['doi'], manifest['resource_doi'],
        manifest['is_public'], manifest['license']['url'], len(manifest['files'])) != (
            30773398, 1, SUPPLEMENT, PAPER, True, LICENSE, 1):
        raise ValueError('Unexpected exact public supplement or license')
    source = manifest['files'][0]
    if (source['id'], source['name'], source['size'], source['download_url'], source['is_link_only'],
        source['supplied_md5'], source['computed_md5']) != (60060550, SOURCE_NAME, SIZE, DOWNLOAD, False, MD5, MD5):
        raise ValueError('The official workbook manifest differs from the pinned asset')


def sheet_schema(sheet):
    cell_types = Counter()
    columns = {}
    headers = {}
    nonempty = pair_rows = list_rows = 0
    for index, row in enumerate(sheet.iter_rows(values_only=True), 1):
        series = 0
        has_pairs = False
        if not any(value is not None for value in row):
            continue
        nonempty += 1
        for column, value in enumerate(row, 1):
            if value is None:
                continue
            cell_types[type(value).__name__] += 1
            features = columns.setdefault(column, Counter())
            features['nonempty'] += 1
            if isinstance(value, (float, int)) and not isinstance(value, bool):
                features['numeric'] += 1
            if not isinstance(value, str):
                continue
            if index <= 5 and len(value) <= 100 and re.search(HEADER, value, flags=re.IGNORECASE):
                headers.setdefault(column, value.strip())
            if index <= 3 or len(value) < 25:
                continue
            if len(re.findall(PAIR, value)) >= 5:
                features['peak_pair_strings'] += 1
                has_pairs = True
            tokens = re.split(r'[,;|\s]+', value.strip())
            if len(tokens) >= 10 and all(re.fullmatch(NUMBER, token) for token in tokens):
                features['numeric_series_strings'] += 1
                series += 1
        pair_rows += has_pairs
        list_rows += series >= 2
    return dict(name=sheet.title, nonempty_rows=nonempty, declared_rows=sheet.max_row,
                declared_columns=sheet.max_column, header_candidates=headers, cell_types=dict(cell_types),
                cells_by_column={column: dict(features) for column, features in columns.items()},
                rows_with_peak_pair_strings=pair_rows, rows_with_multiple_numeric_series=list_rows)


def run(out):
    from openpyxl import load_workbook

    manifest_raw = fetch(META_URL, 100_000)
    verify_manifest(json.loads(manifest_raw))
    data = fetch(DOWNLOAD, SIZE)
    if len(data) != SIZE or md5(data, usedforsecurity=False).hexdigest() != MD5:
        raise ValueError('The exact public workbook bytes do not match Figshare')
    workbook = load_workbook(BytesIO(data), read_only=True, data_only=True, keep_links=False)
    try:
        sheets = [sheet_schema(sheet) for sheet in workbook.worksheets]
    finally:
        workbook.close()
    if not sheets:
        raise ValueError('The verified workbook has no worksheets')
    raw_path = out / SOURCE_NAME
    raw_path.write_bytes(data)
    report = dict(status='sealed', intent='read-only schema and candidate peak-column detection',
                  source=DOWNLOAD, metadata=META_URL, doi=SUPPLEMENT, paper_doi=PAPER, license=LICENSE,
                  workbook=dict(file=raw_path.name, bytes=len(data), md5=MD5, sha256=sha256(data).hexdigest()),
                  figshare_metadata_sha256=sha256(manifest_raw).hexdigest(), sheets=sheets,
                  no_benchmark_input=True, no_row_export=True, competition_submission=False)
    (out / RESULT).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(filename=RESULT, sheets=len(sheets), workbook_sha256=report['workbook']['sha256'])), flush=True)


def build(out):
    constants = ('META_URL', 'DOWNLOAD', 'SOURCE_NAME', 'RESULT', 'SIZE', 'MD5', 'LICENSE', 'PAPER',
                 'SUPPLEMENT', 'NUMBER', 'PAIR', 'HEADER')
    header = ('from collections import Counter\nfrom hashlib import md5, sha256\nfrom io import BytesIO\n'
              'import json,re\nfrom pathlib import Path\nfrom urllib.request import Request,urlopen')
    code = '\n\n'.join((header, '\n'.join(f'{key}={globals()[key]!r}' for key in constants),
                        *map(getsource, (fetch, verify_manifest, sheet_schema, run)),
                        'run(Path("/kaggle/working"))')) + '\n'
    compile(code, SLUG, 'exec')
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, kernel_sources=[],
                    dataset_sources=[], competition_sources=[], docker_image=IMAGE)
    meta = json.dumps(metadata, indent=2).encode() + b'\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(meta)
    print(json.dumps(dict(ref=metadata['id']+'/1', runtime_sha256=sha256(code.encode()).hexdigest(),
                          metadata_sha256=sha256(meta).hexdigest(), output=RESULT)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
