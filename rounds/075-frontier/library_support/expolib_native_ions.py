"""Pin the original ExpoLib positive spectra on an isolated Kaggle CPU job."""

import argparse
from hashlib import md5, sha256
from inspect import getsource
import json
from pathlib import Path

from li2023_mzvault_acquire import IMAGE


OWNER = 'jiyujia'
SLUG = 'enveda-075-expolib-author-jsonl'
PAPER = 'https://doi.org/10.1007/s11306-026-02481-x'
RECORDS = (20715576, 20389921)
LICENSE = 'https://creativecommons.org/licenses/by/4.0/'
FILE = 'ExpoLib1.0_ESI+.json'
SOURCE_MD5 = '880f079caef098aa799900538efa0dde'
SEAL = 'expolib_native_asset_seal.json'


def fetch():
    from time import sleep
    from urllib.error import URLError
    from urllib.parse import quote, urlsplit
    from urllib.request import Request, urlopen

    errors = []
    for record in RECORDS:
        url = f'https://zenodo.org/records/{record}/files/{quote(FILE, safe="")}?download=1'
        for attempt in range(2):
            try:
                request = Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'CASMI26-open-research/1'})
                with urlopen(request, timeout=40) as response:
                    final = urlsplit(response.geturl())
                    if final.scheme != 'https' or final.hostname not in ('zenodo.org', 'sandbox.zenodo.org'):
                        raise ValueError('Author file redirected outside Zenodo')
                    raw = response.read(8_000_001)
            except (URLError, OSError) as error:
                errors.append((record, type(error).__name__, getattr(error, 'code', None)))
                sleep(2 * (attempt + 1))
                continue
            if len(raw) > 8_000_000 or md5(raw).hexdigest() != SOURCE_MD5:
                raise ValueError('The fixed author library does not match its published file checksum')
            return record, url, raw
    raise RuntimeError(f'Cannot fetch the fixed author file: {errors}')


def load_entries(raw):
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as error:
        if error.msg != 'Extra data':
            raise
        document = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if isinstance(document, dict):
        arrays = [document[name] for name in ('spectra', 'entries', 'library', 'records') if isinstance(document.get(name), list)]
        if len(arrays) != 1:
            raise ValueError('Cannot recognize the MZmine library container')
        document = arrays[0]
    if not isinstance(document, list) or not document or not all(isinstance(row, dict) for row in document):
        raise ValueError('Unexpected MZmine library records')
    return document


def asset(out):
    from collections import Counter

    record, url, raw = fetch()
    entries = load_entries(raw)
    key_names = Counter(str(key) for row in entries for key in row)
    ion_names = ('adduct', 'precursortype', 'precursoriontype', 'iontype')
    ions = Counter()
    for row in entries:
        fields = dict(row.get('metadata', {}), **row) if isinstance(row.get('metadata'), dict) else row
        for key, value in fields.items():
            if ''.join(ch for ch in key.casefold() if ch.isalnum()) in ion_names and isinstance(value, str):
                ions[value] += 1
                break
    result = dict(status='sealed', competition_submission=False, competition_input_read=False,
                  authors=['Vinicius Verri Hernandes', 'Benedikt Warth'], author_paper=PAPER, source_record=record,
                  author_record=f'https://zenodo.org/records/{RECORDS[0]}', license_record=f'https://zenodo.org/records/{RECORDS[1]}',
                  instrument='SCIEX ZenoTOF 7600', license=LICENSE, file=FILE, source_url=url,
                  size=len(raw), source_md5=SOURCE_MD5, source_sha256=sha256(raw).hexdigest(), entries=len(entries),
                  record_fields=dict(key_names), declared_adducts=dict(ions))
    out.mkdir(parents=True, exist_ok=True)
    (out / FILE).write_bytes(raw)
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build(out):
    constants = ('PAPER', 'RECORDS', 'LICENSE', 'FILE', 'SOURCE_MD5', 'SEAL')
    runtime = '\n\n'.join(('from hashlib import md5,sha256\nfrom pathlib import Path\nimport json',
                          '\n'.join(f'{name}={globals()[name]!r}' for name in constants),
                          *(getsource(fn) for fn in (fetch, load_entries, asset)),
                          'asset(Path("/kaggle/working"))\n'))
    compile(runtime, SLUG, 'exec')
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, competition_sources=[],
                    dataset_sources=[], kernel_sources=[], docker_image=IMAGE)
    manifest = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(manifest)
    return dict(ref=f'{OWNER}/{SLUG}/1', seal=SEAL, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(manifest.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(parser.parse_args().out)))
