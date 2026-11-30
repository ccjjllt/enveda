"""Fetch the upstream Linux SIRIUS release in a Kaggle job with no spectrum inputs."""

from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


VERSION = '6.5.4'
ASSET = f'sirius-{VERSION}-linux-x64.zip'
SHA256 = '9556237eb8306f27dede2b7e3404952e02729a052b87fe942857bd26d20c9d63'
URL = f'https://github.com/sirius-ms/sirius/releases/download/v{VERSION}/{ASSET}'


def fetch(out):
    final = out / ASSET
    partial = final.with_suffix('.part')
    digest = sha256()
    try:
        with urlopen(URL, timeout=90) as response, partial.open('wb') as stream:
            while block := response.read(4 * 1024 * 1024):
                digest.update(block)
                stream.write(block)
        if digest.hexdigest() != SHA256:
            raise ValueError('Downloaded release differs from the published Linux x64 digest')
        with ZipFile(partial) as archive:
            executable, = (name for name in archive.namelist() if name.endswith('/bin/sirius'))
        partial.replace(final)
    finally:
        partial.unlink(missing_ok=True)
    seal = dict(status='PINNED', version=VERSION, archive=ASSET, archive_sha256=SHA256,
                archive_bytes=final.stat().st_size, executable=executable, url=URL)
    (out / 'sirius_release_seal.json').write_text(json.dumps(seal, indent=2) + '\n')


if __name__ == '__main__':
    fetch(Path('/kaggle/working'))
