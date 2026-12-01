"""Freeze author-attributed natural-product spectra from exact MoNA collection exports."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from time import sleep
from urllib.parse import urljoin
from urllib.request import Request, urlopen
from zipfile import ZipFile

from gnps2_recent_reference_intake import IMAGE, OWNER, emit


SLUG = 'enveda-075-mona-natural-ref-asset'
VERSION = 2
ASSET_SEAL = 'mona_natural_reference_seal.json'
BASE = 'https://massbank.us'
PUBLISHED_DOWNLOADS = BASE + '/rest/downloads/predefined'
LICENSE_URL = BASE + '/documentation/license'
LICENSE_SENTENCE = 'The content of the MoNA database is licensed under CC BY 4.0 by default.'
SOURCE = {
    'BMDMS-NP': ('2927f111-2260-4adb-84d7-993d3bc6812e', 227307, 166356071,
                 'https://doi.org/10.1016/j.phytochem.2020.112427'),
    'VF-NPL QTOF': ('d6ea56fb-d1f3-463c-81a3-c9c41f7f1984', 9997, 33445796,
                    'https://www.fiehnlab.ucdavis.edu/projects/FiehnLib/'),
    'PFP NP library': ('c4af610c-0c2b-4f2f-9c51-e3f62d56fb31', 3524, 15609444,
                       'https://bpb-us-w2.wpmucdn.com/u.osu.edu/dist/6/96309/files/2021/10/Full-Program_MANA-2021_1.pdf'),
}


def request(url):
    return Request(url, headers={'User-Agent': 'Enveda-source-reference-census/1', 'Accept-Encoding': 'identity'})


def page(url, maximum):
    with urlopen(request(url), timeout=60) as response:
        raw = response.read(maximum + 1)
    if len(raw) > maximum:
        raise ValueError(f'Metadata file exceeds declared size at {url}')
    return raw


def published_license():
    html = page(LICENSE_URL, 2_000_000).decode('utf-8')
    scripts = re.findall(r'<script[^>]+src="([^\"]+)"', html)
    candidates = [urljoin(BASE, path) for path in scripts if re.search(r'(^|/)main\.[a-f0-9]+\.js$', path)]
    if len(candidates) != 1 or not candidates[0].startswith(BASE + '/'):
        raise ValueError('The MoNA published license page uses unrecognized frontend assets')
    bundle = page(candidates[0], 7_000_000)
    if LICENSE_SENTENCE.encode() not in bundle:
        raise ValueError('MoNA default license is not the frozen one')
    return dict(url=LICENSE_URL, publication_asset=candidates[0], publication_sha256=sha256(bundle).hexdigest(),
                default='CC-BY-4.0', individual_license_conflicts_must_be_excluded=True)


def finish_zip(export_id, size, output):
    urls = (BASE + '/rest/downloads/retrieve/' + export_id,
            'https://mona.fiehnlab.ucdavis.edu/rest/downloads/retrieve/' + export_id)
    error = None
    for url in urls:
        for attempt in range(2):
            try:
                checksum, received = sha256(), 0
                with urlopen(request(url), timeout=80) as response, output.open('wb') as file:
                    for block in iter(lambda: response.read(2**20), b''):
                        received += len(block)
                        if received > size:
                            raise ValueError('MoNA archive exceeds pinned byte count')
                        checksum.update(block)
                        file.write(block)
                if received != size:
                    raise ValueError(f'MoNA archive byte count {received} differs from {size}')
                with ZipFile(output) as zipfile:
                    members = [m for m in zipfile.infolist() if m.filename.endswith('.json')]
                    if len(members) != 1 or members[0].file_size > 4_000_000_000:
                        raise ValueError('Unexpected MoNA export layout')
                    member = members[0]
                return dict(url=url, bytes=received, sha256=checksum.hexdigest(), archive=output.name,
                            json_member=member.filename, json_bytes=member.file_size, zip_crc=member.CRC)
            except (OSError, ValueError) as exc:
                error = exc
                if attempt == 0:
                    sleep(3)
    raise RuntimeError(f'Official MoNA export unavailable: {export_id}') from error


def acquire(out):
    license = published_license()
    manifest = page(PUBLISHED_DOWNLOADS, 2_000_000)
    entries = {row['query']: row for row in json.loads(manifest)}
    assets = {}
    for name, (identifier, expected, length, paper) in SOURCE.items():
        key = f"tags.text:'{name}'"
        item = entries.get(key, {}).get('jsonExport', {})
        official_current = ((item.get('id'), item.get('count'), item.get('size')) == (identifier, expected, length))
        # Exact listed UUIDs retain the original bytes after the changing list gets refreshed.
        result = finish_zip(identifier, length, out / f'{identifier}.zip')
        assets[name] = dict(result, id=identifier, expected_records=expected, paper=paper, query=key,
                            current_listing_matches=official_current)
        print(json.dumps({name: assets[name]}), flush=True)
    emit(out / ASSET_SEAL, dict(status='sealed', license=license, official_manifest=PUBLISHED_DOWNLOADS,
         manifest_sha256=sha256(manifest).hexdigest(), sources=assets, competition_data=False, competition_submission=False))


def package(out):
    from inspect import getsource

    declarations = '\n'.join(f'{name}={globals()[name]!r}' for name in (
        'BASE', 'PUBLISHED_DOWNLOADS', 'LICENSE_URL', 'LICENSE_SENTENCE', 'SOURCE', 'ASSET_SEAL'))
    prelude = ('from hashlib import sha256\nimport json,re\nfrom pathlib import Path\nfrom time import sleep\n'
               'from urllib.parse import urljoin\nfrom urllib.request import Request,urlopen\nfrom zipfile import ZipFile')
    code = '\n\n'.join((prelude, declarations, *(getsource(fn) for fn in (
        request, page, published_license, finish_zip, emit, acquire)), 'acquire(Path("/kaggle/working"))', ''))
    compile(code, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, dataset_sources=[], kernel_sources=[],
                competition_sources=[], docker_image=IMAGE)
    output = (json.dumps(meta, indent=2) + '\n').encode()
    runtime = code.encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_bytes(runtime)
    (out / 'kernel-metadata.json').write_bytes(output)
    return dict(ref=f'{OWNER}/{SLUG}/{VERSION}', runtime_sha256=sha256(runtime).hexdigest(),
                metadata_sha256=sha256(output).hexdigest(), observer_output=ASSET_SEAL, private=True,
                internet=True, device='CPU', competition_submission=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(package(parser.parse_args().out)))
