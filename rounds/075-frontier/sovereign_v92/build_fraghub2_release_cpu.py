"""Materialize the December FragHub2 release and inspect its origin metadata."""

import argparse
import json
from pathlib import Path

from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave77-fraghub2-release'
RECORD = 25008141
FILES = {
    'FH2_Nov2026_CSV_NEG_LC.zip': ('ddcdb7ed54270affe816e76d94582eca', 1_000_000_000),
    'FH2_Nov2026_CSV_POS_LC.zip': ('78804c6546ee81872f101b2075946fcc', 5_000_000_000),
}

RUNNER = r'''
import csv
from hashlib import md5, sha256
from io import TextIOWrapper
from itertools import chain, islice
import json
from pathlib import Path
import re
import time
from zipfile import ZipFile

import requests


def download(session, target, expected_md5, max_bytes):
    url = f'https://zenodo.org/api/records/{RECORD}/files/{target.name}/content'
    pending = target.with_suffix('.part')
    for attempt in range(3):
        total = 0
        checksum = md5(usedforsecurity=False)
        digest = sha256()
        try:
            with session.get(url, stream=True, timeout=(25, 120)) as response, pending.open('wb') as output:
                response.raise_for_status()
                for block in response.iter_content(4 << 20):
                    total += len(block)
                    if total > max_bytes:
                        raise ValueError(f'Public archive larger than the release budget: {target.name}')
                    output.write(block)
                    checksum.update(block)
                    digest.update(block)
            if checksum.hexdigest() != expected_md5:
                raise ValueError(f'Publisher checksum mismatch: {target.name}')
            pending.replace(target)
            return dict(url=url, compressed_bytes=total, md5=checksum.hexdigest(), sha256=digest.hexdigest())
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))
        finally:
            pending.unlink(missing_ok=True)


def inspect(path):
    with ZipFile(path) as archive:
        member, = (row for row in archive.infolist() if row.filename.lower().endswith('.csv'))
        if member.file_size > 24_000_000_000:
            raise ValueError(f'Public table exceeds the read budget: {member.filename}')
        with archive.open(member) as raw, TextIOWrapper(raw, encoding='utf-8-sig', newline='') as content:
            csv.field_size_limit(16 << 20)
            header = content.readline(128 << 10)
            delimiter = csv.Sniffer().sniff(header, delimiters=',;\t').delimiter
            reader = csv.DictReader(chain([header], content), delimiter=delimiter)
            columns = list(reader.fieldnames)
            selector = re.compile('origin|source|library|contribut|collector|instrument|collision|adduct|license|'
                                  'polarity|ion.?mode|quality|ms.?level|rights|database', re.I)
            provenance = [field for field in columns if selector.search(field)]
            samples = {field: set() for field in provenance}
            for row in islice(reader, 64):
                for field in provenance:
                    value = (row[field] or '').strip()
                    if value and len(samples[field]) < 8:
                        samples[field].add(value[:240])
    return dict(member=member.filename, decoded_bytes=member.file_size, delimiter=delimiter, columns=columns,
                provenance_examples={key: sorted(values) for key, values in samples.items()})


out = Path('/kaggle/working')
start = time.monotonic()
files = {}
with requests.Session() as session:
    for name, (checksum, limit) in FILES.items():
        path = out / name
        files[name] = download(session, path, checksum, limit) | inspect(path)
        print('[fraghub2-release]', name, json.dumps(files[name]), flush=True)
report = dict(status='MATERIALIZED', record=RECORD, release_license='CC-BY-4.0', competition_inputs=False,
              competition_submission=False, files=files, elapsed_s=round(time.monotonic() - start, 3))
(out / 'fraghub2_release_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
'''


def build(out):
    source = f'RECORD = {RECORD}\nFILES = {FILES!r}\n' + RUNNER
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    metadata = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=True,
                    enable_tpu=False, docker_image=CPU_IMAGE, dataset_sources=[], kernel_sources=[],
                    competition_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
