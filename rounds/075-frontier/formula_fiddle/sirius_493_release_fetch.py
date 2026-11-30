"""Freeze the official SIRIUS 4.9.3 Linux headless archive without spectrum inputs."""

from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


VERSION = '4.9.3'
ASSET = f'sirius-{VERSION}-linux64-headless.zip'
SIZE = 150358867
URL = f'https://github.com/sirius-ms/sirius/releases/download/v{VERSION}/{ASSET}'


def fetch(out):
    final = out / ASSET
    part = final.with_suffix('.part')
    digest = sha256()
    try:
        with urlopen(URL, timeout=90) as response, part.open('wb') as stream:
            if int(response.headers.get('Content-Length', 0)) != SIZE:
                raise ValueError('GitHub release asset length differs from HEAD and Range')
            while block := response.read(4 * 1024 * 1024):
                digest.update(block)
                stream.write(block)
        if part.stat().st_size != SIZE:
            raise ValueError('Incomplete GitHub release download')
        with ZipFile(part) as archive:
            executable, = (name for name in archive.namelist() if name.endswith('/bin/sirius'))
        part.replace(final)
    finally:
        part.unlink(missing_ok=True)
    seal = dict(status='PINNED', version=VERSION, archive=ASSET, archive_sha256=digest.hexdigest(),
                archive_bytes=SIZE, executable=executable, checksum_source='measured official GitHub release bytes', url=URL)
    (out / 'sirius_release_seal.json').write_text(json.dumps(seal, indent=2) + '\n')


if __name__ == '__main__':
    fetch(Path('/kaggle/working'))
