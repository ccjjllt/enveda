"""Stage the author's natural-product TTT-MS/MS checkpoint on Kaggle."""

import argparse
import json
from pathlib import Path

from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave45-ttt-msms-nplib1-assets'
SOURCE_COMMIT = 'f12f4772a468b857ebc7c20718323b9a53a6be93'
MODEL_REVISION = 'd5b005bb0bb770266794491cdbe6806dfc848a09'
MODEL_FILES = {
    'preprocessor.pkl': (48049, '8deb6489e16816a5c61e3e36af8fa2e96e918f6f069149ffe2f96288fb13ecfd'),
    'ttt-nplib1/config.yaml': (2577, '01c08601d42609783f63edfa4350fc497d79d35dc0be3326dca116d5fbca63be'),
    'ttt-nplib1/ttt-nplib1.ckpt': (1865471592, 'd48d342dad7647e6647db4a8b6406cce83d2946d0b1746b4abf0301e59694569'),
}


RUNNER = r'''
import json
from hashlib import sha256
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen
from zipfile import ZipFile


def download(url, path, limit, expected=None):
    digest, size = sha256(), 0
    pending = path.with_suffix(path.suffix + '.part')
    try:
        request = Request(url, headers={'User-Agent': 'enveda-ttt-msms/1'})
        with urlopen(request, timeout=90) as response, pending.open('wb') as output:
            for chunk in iter(lambda: response.read(4 << 20), b''):
                size += len(chunk)
                if size > limit:
                    raise ValueError(f'Unexpected asset size for {path.name}')
                digest.update(chunk)
                output.write(chunk)
        pin = digest.hexdigest()
        if expected and (size != limit or pin != expected):
            raise ValueError(f'Published bytes differ for {path.name}: {size}, {pin}')
        pending.replace(path)
        print('[ttt-msms-assets]', path.name, size, pin, flush=True)
        return dict(url=url, bytes=size, sha256=pin)
    finally:
        pending.unlink(missing_ok=True)


start = monotonic()
out = Path('/kaggle/working')
source_url = f'https://codeload.github.com/rxn4chemistry/MultimodalAnalytical/zip/{SOURCE_COMMIT}'
source = out / 'ttt_msms_source.zip'
files = {source.name: download(source_url, source, 100 << 20)}
with ZipFile(source) as archive:
    root = f'MultimodalAnalytical-{SOURCE_COMMIT}/'
    names = set(archive.namelist())
    for entry in ('README.md', 'requirements.txt', 'analytical_fm/cli/predict.py'):
        direct = root + entry
        src_layout = root + 'src/' + entry
        if direct not in names and src_layout not in names:
            raise ValueError(f'The immutable source archive lacks {entry}')
models = f'https://huggingface.co/laura-mismetti/ttt-msms/resolve/{MODEL_REVISION}/nplib1'
for name, (size, pin) in MODEL_FILES.items():
    path = out / Path(name).name
    files[path.name] = download(f'{models}/{name}', path, size, pin)
report = dict(status='MATERIALIZED', competition_inputs=False, competition_submission=False,
              source_commit=SOURCE_COMMIT, model_revision=MODEL_REVISION, files=files,
              source_license='MIT', model_license='OpenMDW-1.0',
              note='Only authored source, tokenizer and weights staged. No checkpoint loaded or inference performed.',
              elapsed_s=round(monotonic() - start, 3))
(out / 'ttt_msms_assets_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
'''


def build(out):
    constants = dict(SOURCE_COMMIT=SOURCE_COMMIT, MODEL_REVISION=MODEL_REVISION, MODEL_FILES=MODEL_FILES)
    source = '\n'.join(f'{key} = {value!r}' for key, value in constants.items()) + '\n' + RUNNER
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=[], competition_sources=[], kernel_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
