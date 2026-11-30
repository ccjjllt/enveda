"""Census the immutable harmonized GNPS/MassSpecGym spectral release on Kaggle."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
OWNER = 'zhuating'
SLUG = 'enveda-075-harmonized-reference-provenance'
RECORD = 'https://zenodo.org/records/20042904'
FILE = 'combined-gnps-mass-spec-gym-npc-faithful.harmonized-subset.top128.mgf.zst'
RELEASE_SHA = 'aee5a595960ef1284fe9977b6560a1ff771c07bb28c4a8e2e2ef47020b35724e'
RELEASE_MD5 = 'e2b792e384a9c9f577b17daad6c4247d'
CEILING_BYTES = 220_000_000
EXPECTED_SPECTRA = 443_905
RESULT = 'harmonized_reference_provenance.json'


def download(path):
    from hashlib import md5, sha256
    from urllib.request import Request, urlopen

    pin, md5pin, size = sha256(), md5(), 0
    request = Request(f'{RECORD}/files/{FILE}?download=1', headers={'Accept-Encoding': 'identity'})
    with urlopen(request, timeout=180) as response, path.open('wb') as output:
        for chunk in iter(lambda: response.read(1 << 20), b''):
            size += len(chunk)
            if size > CEILING_BYTES:
                raise ValueError('Compressed release exceeds the expected size')
            output.write(chunk)
            pin.update(chunk)
            md5pin.update(chunk)
    if (pin.hexdigest(), md5pin.hexdigest()) != (RELEASE_SHA, RELEASE_MD5):
        raise ValueError('The immutable public spectral release differs from both publisher digests')
    return size


def parse(stream):
    from collections import Counter, defaultdict
    import re

    def normalized(value):
        return re.sub('[^A-Z0-9]', '', value.upper())

    keys, values = Counter(), defaultdict(Counter)
    provenance = defaultdict(Counter)
    explicit = Counter()
    total, max_peaks = 0, 0
    fields = None
    for line in stream:
        line = line.strip()
        if not line or line.startswith(('#', ';')):
            continue
        if line == 'BEGIN IONS':
            if fields is not None:
                raise ValueError('Nested MGF spectrum')
            fields, peaks = {}, 0
            continue
        if fields is None:
            continue
        if line == 'END IONS':
            total += 1
            max_peaks = max(max_peaks, peaks)
            keys.update(fields.keys())
            for name, value in fields.items():
                if any(token in name for token in ('SOURCE', 'ORIGIN', 'LIBRARY', 'COLLECTION', 'INSTRUMENT', 'ADDUCT', 'IONMODE')):
                    values[name][value] += 1
                if any(token in name for token in ('SOURCE', 'ORIGIN', 'LIBRARY', 'COLLECTION')):
                    text = normalized(value)
                    provenance[name]['contains_nist'] += 'NIST' in text
                    provenance[name]['contains_massspecgym'] += 'MASSSPECGYM' in text
                    provenance[name]['contains_gnps'] += 'GNPS' in text
            for name in ('PEPMASS', 'CHARGE', 'IONMODE', 'SPLASH', 'SMILES', 'INCHIKEY'):
                explicit[name] += bool(fields.get(name))
            fields = None
        elif '=' in line:
            key, value = line.split('=', 1)
            name = normalized(key)
            if len(name) <= 50 and len(value) <= 8192:
                fields[name] = value.strip()
        elif line[0].isdigit() or line[0] in '.+-':
            peaks += 1
    if fields is not None or total != EXPECTED_SPECTRA or max_peaks != 128:
        raise ValueError('MGF parsing failed to reproduce the publisher spectrum cardinality or peak cap')
    return dict(spectra=total, max_peaks=max_peaks, record_fields=dict(keys), required_field_presence=dict(explicit),
                candidate_provenance={name: dict(counter) for name, counter in provenance.items()},
                metadata_vocabularies={name: dict(distinct=len(counter), common=counter.most_common(32))
                                       for name, counter in values.items()})


def run(out):
    from io import TextIOWrapper
    import shutil
    import subprocess
    from tempfile import TemporaryDirectory
    from time import monotonic

    started = monotonic()
    with TemporaryDirectory(prefix='harmonized-public-bank-') as temp:
        path = Path(temp) / FILE
        compressed_bytes = download(path)
        print(f'Verified exact compressed public release ({compressed_bytes} bytes)', flush=True)
        try:
            import zstandard
        except ImportError:
            executable = shutil.which('zstd')
            if executable is None:
                raise RuntimeError('Kaggle image does not provide a Zstandard reader')
            with subprocess.Popen([executable, '-dc', str(path)], stdout=subprocess.PIPE, text=True) as proc:
                summary = parse(proc.stdout)
                if proc.wait() != 0:
                    raise RuntimeError('Zstandard decoder did not complete')
        else:
            with path.open('rb') as packed, zstandard.ZstdDecompressor().stream_reader(packed) as decoded:
                with TextIOWrapper(decoded, encoding='utf-8') as text:
                    summary = parse(text)
    report = dict(status='audited', source=RECORD, license='CC-BY-4.0', publisher_sha256=RELEASE_SHA,
                  publisher_md5=RELEASE_MD5, compressed_bytes=compressed_bytes, **summary,
                  competition_inputs=False, competition_submission=False, spectra_exported=False,
                  seconds=monotonic() - started)
    (out / RESULT).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({name: report[name] for name in ('status', 'spectra', 'required_field_presence', 'candidate_provenance')}),
          flush=True)


def build(out):
    constants = {name: globals()[name] for name in ('RECORD', 'FILE', 'RELEASE_SHA', 'RELEASE_MD5', 'CEILING_BYTES',
                                                  'EXPECTED_SPECTRA', 'RESULT')}
    source = '\n\n'.join(('import json\nfrom pathlib import Path',
                           '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
                           *(getsource(fn) for fn in (download, parse, run)), 'run(Path("/kaggle/working"))')) + '\n'
    compile(source, SLUG, 'exec')
    image = run_path(str(HERE.parent / 'virtual_np/build.py'))['IMAGE']
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, language='python', kernel_type='script', code_file='run.py',
                is_private=True, enable_gpu=False, enable_internet=True, kernel_sources=[],
                competition_sources=[], dataset_sources=[], docker_image=image)
    raw = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{OWNER}/{SLUG}/1', output=RESULT, public_source=RECORD, source_sha256=RELEASE_SHA,
                runtime_sha256=sha256(source.encode()).hexdigest(), metadata_sha256=sha256(raw.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(cli.parse_args().out)))
