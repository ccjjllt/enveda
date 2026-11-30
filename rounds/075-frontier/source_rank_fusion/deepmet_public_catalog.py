"""Build a private Kaggle CPU job that pins the published DeepMet catalogue."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-deepmet-public-catalog'
RECORD = 'https://zenodo.org/records/16813151'
DOWNLOAD_ROOT = 'https://zenodo.org/api/records/16813151/files'
FILE = 'generated-molecules-min_freq=5-no-HMDB.csv.gz'
MD5 = 'fb04e2f3dcf6461494ea67d92904ac72'
RESULT = 'deepmet_public_catalog.json'
EXPECTED_BYTES = 76_132_690


def archive(out):
    import csv
    import gzip
    from hashlib import md5
    from tempfile import TemporaryDirectory
    from urllib.parse import quote
    from urllib.request import Request, urlopen

    url = f'{DOWNLOAD_ROOT}/{quote(FILE)}/content'
    request = Request(url, headers={'Accept-Encoding': 'identity'})
    checksum, pin, size = md5(), sha256(), 0
    with TemporaryDirectory(dir=out) as staging:
        candidate = Path(staging) / FILE
        with urlopen(request, timeout=90) as response, candidate.open('wb') as stream:
            for block in iter(lambda: response.read(1 << 20), b''):
                size += len(block)
                if size > EXPECTED_BYTES:
                    raise ValueError('DeepMet release exceeds the expected compressed size')
                checksum.update(block)
                pin.update(block)
                stream.write(block)
        if (size, checksum.hexdigest()) != (EXPECTED_BYTES, MD5):
            raise ValueError('DeepMet release differs from the publisher checksum')
        with gzip.open(candidate, 'rt', encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream)
            header = next(reader)
            if not header or len(header) != len(set(header)) or len(header) > 32:
                raise ValueError('DeepMet release has an ambiguous CSV header')
            count = 0
            for count, row in enumerate(reader, 1):
                if len(row) != len(header):
                    raise ValueError(f'DeepMet CSV has a malformed row at record {count}')
            if count == 0:
                raise ValueError('DeepMet release has no records')
        candidate.replace(out / FILE)

    summary = dict(status='sealed', source=RECORD, license='CC-BY-4.0', file=FILE, publisher_md5=MD5,
                   sha256=pin.hexdigest(), compressed_bytes=size, columns=header, records=count,
                   minimum_sample_frequency=5, hmdb_excluded_by_publisher=True, competition_inputs=False,
                   competition_submission=False)
    (out / RESULT).write_text(json.dumps(summary, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps(summary, sort_keys=True, allow_nan=False), flush=True)


def build(out):
    constants = {name: globals()[name] for name in ('RECORD', 'DOWNLOAD_ROOT', 'FILE', 'MD5', 'RESULT',
                                                  'EXPECTED_BYTES')}
    source = '\n\n'.join(('from hashlib import sha256\nimport json\nfrom pathlib import Path',
                           '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
                           getsource(archive), 'archive(Path("/kaggle/working"))')) + '\n'
    compile(source, SLUG, 'exec')
    image = run_path(str(HERE.parent / 'virtual_np/build.py'))['IMAGE']
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, kernel_sources=[],
                    competition_sources=[], dataset_sources=[], docker_image=image)
    raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{OWNER}/{SLUG}/1', output=RESULT, runtime_sha256=sha256(source.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(parser.parse_args().out)))
