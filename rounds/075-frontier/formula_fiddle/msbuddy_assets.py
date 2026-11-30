"""Seal exact public MSBuddy 2.0.1 code, default v5 model and CPU dependencies."""

import argparse
from hashlib import file_digest, sha256
from inspect import getsource
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


SLUG = 'enveda-075-msbuddy-201-assets'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
VERSION = '2.0.1'
RELEASE = 'https://github.com/Philipbear/msbuddy/releases/tag/v2.0.1'
PROVENANCE = 'https://msbuddy.readthedocs.io/en/latest/updates.html#version-2-0-0-26-november-2026'
MSB_WHEEL = 'msbuddy-2.0.1-py3-none-any.whl'
WHEEL_URL = ('https://files.pythonhosted.org/packages/d1/76/'
             'e1ed8bdcc891f58423efdb001928a0130e7b6d1ac183247dbf2a89befce6/' + MSB_WHEEL)
WHEEL_PIN = 'a08a2a1c6b4076c29d32d638b1c3def8e23b4a4812618c4b421ee98464afdc8b'
DOWNLOAD = 'https://github.com/Philipbear/msbuddy/releases/download/'
PREFIX = 'msbuddy-201-payload'
WHEELS = 'msbuddy-201-wheels'
SEAL = 'msbuddy_201_assets.json'
ASSETS = {
    'common_db_v0.4.0.msbdb': ('msbuddy_database_v0.4.0', '961e092b20faae6bdc9ba16a8cdd8674755c911fed7f2c7bd7c37d85911d4bc9'),
    'formula_db_v0.4.0.msbdb': ('msbuddy_database_v0.4.0', '26b9ed9b4d1aa0a0bd5b03ed75b1d97e7fd19fe2137c38784280526fd7e678b8'),
    'ml_v2.0.0.joblib': ('msbuddy_data_v2.0.0', 'e18e848eb0d817ac0c6358497cc809f5a08bb250578d22a6ffb333207b03f874'),
}
REQUIREMENTS = ('numpy==1.26.4', 'pyarrow==19.0.1', 'pandas==2.2.3', 'scipy==1.15.3',
                'numba==0.61.2', 'lightgbm==4.6.0', 'onnxruntime==1.22.1',
                'brain-isotopic-distribution==1.5.19')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def file_info(path):
    return dict(bytes=path.stat().st_size, sha256=digest(path))


def fetch(url, target, pin, limit=32_000_000):
    size, hasher = 0, sha256()
    request = Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'enveda-msbuddy-audit/1'})
    with urlopen(request, timeout=90) as response, target.open('wb') as stream:
        while data := response.read(1 << 20):
            size += len(data)
            if size > limit:
                raise ValueError(f'Unexpected public artifact size: {target.name}')
            hasher.update(data)
            stream.write(data)
    if hasher.hexdigest() != pin:
        raise ValueError(f'Public artifact checksum differs: {target.name}')
    return dict(bytes=size, sha256=pin, url=url)


def install_wheels(root, site, manifest):
    if set(manifest) != {p.name for p in root.glob('*.whl')}:
        raise ValueError('Offline wheelhouse is incomplete or changed')
    files = []
    for name, info in sorted(manifest.items()):
        if Path(name).name != name or file_info(root / name) != info:
            raise ValueError(f'Unverified wheel {name}')
        files.append(str(root / name))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                    '--disable-pip-version-check', '--target', str(site), *files], check=True, timeout=420)


def stage(out):
    import os

    if sys.version_info[:2] != (3, 12):
        raise ValueError('Use the pinned Kaggle CPU image and its Python 3.12 ABI')
    with TemporaryDirectory(prefix='msbuddy-201-stage-', dir=out) as directory:
        stage_dir = Path(directory)
        payload, wheels = (stage_dir / name for name in (PREFIX, WHEELS))
        payload.mkdir()
        wheels.mkdir()
        wheel = wheels / MSB_WHEEL
        wheel_source = fetch(WHEEL_URL, wheel, WHEEL_PIN, 200_000)
        files = {name: fetch(DOWNLOAD + tag + '/' + name, payload / name, pin)
                 for name, (tag, pin) in ASSETS.items()}
        subprocess.run([sys.executable, '-m', 'pip', 'download', '--only-binary=:all:',
                        '--disable-pip-version-check', '--dest', str(wheels), str(wheel), *REQUIREMENTS],
                       check=True, timeout=720)
        wheel_files = {p.name: file_info(p) for p in sorted(wheels.glob('*.whl'))}
        if wheel_files[MSB_WHEEL]['sha256'] != WHEEL_PIN:
            raise ValueError('Wheel resolver changed the pinned MSBuddy artifact')
        site = stage_dir / 'site'
        install_wheels(wheels, site, wheel_files)
        probe = '''
from importlib.metadata import version
from pathlib import Path
import json, sys, pyarrow
from msbuddy.load import init_ml_models
from msbuddy._v2_engine import _get_v2_runtime

p = Path(sys.argv[1])
g = init_ml_models({}, data_files={'ml_model': p / 'ml_v2.0.0.joblib'})
r = _get_v2_runtime(g)
assert r['format_version'] == 5 and r['stage0'].get_providers() == ['CPUExecutionProvider']
print(json.dumps(dict(msbuddy=version('msbuddy'), pyarrow=pyarrow.__version__,
                      format_version=r['format_version'], cand_dim=r['cand_feat_dim'], pool_dim=r['pool_feat_dim'])))
'''
        env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONPATH=str(site), OMP_NUM_THREADS='1')
        observed = json.loads(subprocess.check_output([sys.executable, '-c', probe, str(payload)],
                                                      text=True, env=env, timeout=180).splitlines()[-1])
        if observed != dict(msbuddy=VERSION, pyarrow='19.0.1', format_version=5, cand_dim=179, pool_dim=14):
            raise ValueError('Upstream CPU smoke did not load the declared v5 model and ABI')
        report = dict(status='verified', input_data=False, competition_submission=False,
                      release=RELEASE, provenance=PROVENANCE, code_license='Apache-2.0', files=files,
                      wheel_source=wheel_source, wheels=wheel_files, python=list(sys.version_info[:2]),
                      requirements=REQUIREMENTS, imported=observed)
        for directory in (payload, wheels):
            directory.replace(out / directory.name)
        (out / SEAL).write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report), flush=True)


def build(out):
    constants = ('VERSION', 'RELEASE', 'PROVENANCE', 'MSB_WHEEL', 'WHEEL_URL', 'WHEEL_PIN', 'DOWNLOAD',
                 'PREFIX', 'WHEELS', 'SEAL', 'ASSETS', 'REQUIREMENTS')
    runtime = '\n\n'.join((
        'from hashlib import file_digest, sha256\nimport json\nfrom pathlib import Path\nimport subprocess\n'
        'import sys\nfrom tempfile import TemporaryDirectory\nfrom urllib.request import Request, urlopen',
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        *(getsource(fn) for fn in (digest, file_info, fetch, install_wheels, stage)),
        'stage(Path("/kaggle/working"))\n',
    ))
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, dataset_sources=[],
                competition_sources=[], kernel_sources=[], docker_image=IMAGE)
    raw_meta = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(raw_meta)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw_meta.encode()).hexdigest(), outputs=[SEAL])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
