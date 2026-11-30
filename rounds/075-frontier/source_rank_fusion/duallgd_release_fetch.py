"""Verify the published DualLGD archive on Kaggle and retain its end-to-end checkpoints."""

from hashlib import md5, sha256
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


SOURCE = 'https://zenodo.org/api/records/20281201/files/checkpoints_duallgd.tar.gz/content'
SIZE = 3216660853
PUBLISHED_MD5 = 'dbf0c8c10243001835f63f8f04ddaf2e'
CHECKPOINTS = {'duallgd_canopus.ckpt', 'duallgd_msg.ckpt'}
BLOCK = 8 * 1024 * 1024


def fetch_release(out):
    transport = md5(usedforsecurity=False)
    digest = sha256()
    bytes_read = 0
    members, retained = [], {}
    with TemporaryDirectory(prefix='duallgd-release-', dir=out) as work:
        temp = Path(work)
        packed = temp / 'author.tar.gz'
        request = Request(SOURCE, headers={'User-Agent': 'CASMI public checkpoint verification'})
        with urlopen(request, timeout=120) as response, packed.open('wb') as stream:
            while block := response.read(BLOCK):
                bytes_read += len(block)
                if bytes_read > SIZE:
                    raise ValueError('Zenodo response exceeds the published archive size')
                transport.update(block)
                digest.update(block)
                stream.write(block)
        if bytes_read != SIZE or transport.hexdigest() != PUBLISHED_MD5:
            raise ValueError('The downloaded bytes differ from the immutable Zenodo release')
        with tarfile.open(packed, 'r|gz') as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = Path(member.name).name
                members.append(dict(path=member.name, bytes=member.size))
                if name not in CHECKPOINTS:
                    continue
                if name in retained or not 0 < member.size <= SIZE:
                    raise ValueError('Invalid or repeated end-to-end checkpoint member')
                output = temp / name
                content = archive.extractfile(member)
                h = sha256()
                with content, output.open('xb') as stream:
                    while block := content.read(BLOCK):
                        stream.write(block)
                        h.update(block)
                if output.stat().st_size != member.size:
                    raise ValueError('Truncated checkpoint member')
                retained[name] = dict(path=member.name, bytes=member.size, sha256=h.hexdigest())
        for name in retained:
            (temp / name).replace(out / name)
    result = dict(status='PINNED' if retained else 'NO_EXPECTED_MEMBERS', doi='10.5281/zenodo.20281201',
                  license='CC-BY-4.0', source=SOURCE, bytes=bytes_read, archive_md5=transport.hexdigest(),
                  archive_sha256=digest.hexdigest(), members=members, retained=retained,
                  missing_expected=sorted(CHECKPOINTS - retained.keys()), checkpoint_execution=False)
    (out / 'duallgd_release_seal.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    fetch_release(Path('/kaggle/working'))
