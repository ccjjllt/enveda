"""Seal the author's dual-mode MS2DeepScore v5 and its offline CPU runtime on Kaggle."""

import argparse
from hashlib import new as hash_bytes, sha256
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urldefrag, urljoin, urlsplit
from urllib.request import Request, urlopen


SLUG = 'enveda-075-ms2deepscore-author-cpu-assets'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
RELEASE = 'https://zenodo.org/records/17826783'
TRAINING = 'https://zenodo.org/records/16882111'
SOURCE = 'https://github.com/matchms/ms2deepscore/tree/b63655cb9a1892908d4b0a2bdbdfb93af096a50d'
PAPER = 'https://doi.org/10.1038/s41467-026-69083-y'
WEIGHTS = 'ms2deepscore_model.pt'
SETTINGS = 'settings.json'
EVALUATOR = 'embedding_evaluator.pt'
EVALUATOR_SETTINGS = 'embedding_model_settings.json'
RELEASE_MD5 = {
    WEIGHTS: '26502fb9b110f457e15b395a23c578ba',
    SETTINGS: '518d5479e50ac9f7bc91b7baa7b49136',
    EVALUATOR: 'c875f5e084a0f0fe848ad68e0c48568a',
    EVALUATOR_SETTINGS: '713e3fb8330954870e39f373236b400c',
}
PYTHON_VERSION = '3.11.18'
PYTHON_URL = ('https://github.com/astral-sh/python-build-standalone/releases/download/20261124/'
              'cpython-3.11.18%2B20261124-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz')
PYTHON_PIN = 'd873f435e58d396a18858d4f52a335f1abe8cea385cb9d411ec511f958249d54'
PYTHON_ARCHIVE = 'ms2ds_cp311.tar.gz'
WHEEL_ARCHIVE = 'ms2ds_wheelhouse.tar'
SEAL = 'ms2ds_runtime_manifest.json'
TORCH_INDEX = 'https://download.pytorch.org/whl/cpu/torch/'
TORCH_WHEEL = 'torch-2.5.1+cpu-cp311-cp311-linux_x86_64.whl'
AUTHOR_WHEEL = 'ms2deepscore-2.5.5-py3-none-any.whl'
AUTHOR_PIN = '22182059d30dd88e116618a73a4496a42ef987945a21abad51e679120b596b0f'
MATCHMS_WHEEL = 'matchms-0.30.2-py3-none-any.whl'
MATCHMS_PIN = 'c47f2be9a9947f09166d44ebd5800518a9eed05add0c7a4f2a9e8ba2b9111fbb'
REQUIREMENTS = ('ms2deepscore==2.5.5', 'matchms==0.30.2', 'torch==2.5.1+cpu', 'numpy==2.1.3',
                'scipy==1.15.3', 'pandas==2.2.3', 'numba==0.61.2', 'rdkit==2024.9.6')
EXPECTED_SETTINGS = {
    'ionisation_mode': 'both',
    'embedding_dim': 500,
    'base_dims': [10000],
    'min_mz': 10,
    'max_mz': 1000,
    'mz_bin_width': 0.1,
    'intensity_scaling': 0.5,
    'fingerprint_type': 'daylight',
    'fingerprint_nbits': 4096,
    'additional_metadata': [
        ['CategoricalToBinary', {'metadata_field': 'ionmode', 'entries_becoming_one': 'positive',
                                 'entries_becoming_zero': 'negative'}],
        ['StandardScaler', {'metadata_field': 'precursor_mz', 'mean': 0, 'standard_deviation': 1000}],
    ],
}


def fingerprint(path, *algorithms):
    result = {'bytes': path.stat().st_size}
    digests = {name: hash_bytes(name, usedforsecurity=(name != 'md5')) for name in ('sha256', *algorithms)}
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            for digest in digests.values():
                digest.update(block)
    result.update({name: digest.hexdigest() for name, digest in digests.items()})
    return result


def download(url, path, algorithm, expected):
    request = Request(url, headers={'User-Agent': 'Enveda private research provenance'})
    with urlopen(request, timeout=120) as response, path.open('wb') as stream:
        shutil.copyfileobj(response, stream, length=1 << 20)
    details = fingerprint(path, *(['md5'] if algorithm == 'md5' else []))
    if details[algorithm] != expected:
        raise ValueError(f'Upstream {algorithm} differs for {path.name}')
    return dict(details, url=url)


class TorchLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.matches = []

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get('href')
        if tag != 'a' or not href:
            return
        url, fragment = urldefrag(urljoin(TORCH_INDEX, href))
        parsed = urlsplit(url)
        if (parsed.scheme == 'https' and parsed.hostname in ('download.pytorch.org', 'download-r2.pytorch.org')
                and Path(unquote(parsed.path)).name == TORCH_WHEEL and re.fullmatch(r'sha256=[0-9a-f]{64}', fragment)):
            self.matches.append((url, fragment.removeprefix('sha256=')))


def torch_download(wheels):
    links = TorchLinks()
    with urlopen(TORCH_INDEX, timeout=45) as response:
        links.feed(response.read().decode())
    (url, pin), = set(links.matches)
    return download(url, wheels / TORCH_WHEEL, 'sha256', pin)


def extract(archive, destination):
    with tarfile.open(archive) as handle:
        handle.extractall(destination, filter='data')


def pip(python, *arguments, capture=False):
    return subprocess.run([str(python), '-I', '-m', 'pip', '--isolated', '--disable-pip-version-check', *arguments],
                          check=True, timeout=1200, text=True, capture_output=capture,
                          env={**os.environ, 'PIP_CONFIG_FILE': os.devnull}).stdout


def interpreter(archive, destination):
    extract(archive, destination)
    python = destination / 'python/bin/python3.11'
    subprocess.run([str(python), '-I', '-m', 'ensurepip'], check=True, timeout=120)
    return python


def verify_settings(settings):
    for key, expected in EXPECTED_SETTINGS.items():
        if settings.get(key) != expected:
            raise ValueError(f'Unexpected author dual-mode setting {key}: {settings.get(key)!r}')


def native_check(assets):
    from importlib.metadata import version

    from matchms import Spectrum
    from ms2deepscore import MS2DeepScore
    from ms2deepscore.models import load_model
    import numpy as np
    import torch

    if (platform.python_version() != PYTHON_VERSION or torch.version.cuda is not None
            or version('torch') != '2.5.1+cpu' or version('ms2deepscore') != '2.5.5'):
        raise ValueError('Unexpected portable Python, PyTorch or author package')
    torch.set_num_threads(2)
    model = load_model(str(assets / WEIGHTS)).cpu().eval()
    loaded_settings = {key: getattr(model.model_settings, key) for key in EXPECTED_SETTINGS}
    verify_settings(json.loads(json.dumps(loaded_settings)))
    scorer = MS2DeepScore(model, progress_bar=False)
    identical_mz = np.array([47.049, 72.081, 91.054, 133.065], dtype=float)
    identical_intensity = np.array([0.18, 0.64, 1.0, 0.40], dtype=float)
    inputs = [
        Spectrum(mz=identical_mz, intensities=identical_intensity,
                 metadata={'ionmode': 'positive', 'precursor_mz': 181.073}),
        Spectrum(mz=identical_mz.copy(), intensities=identical_intensity.copy(),
                 metadata={'ionmode': 'negative', 'precursor_mz': 181.073}),
        Spectrum(mz=identical_mz.copy(), intensities=identical_intensity.copy(),
                 metadata={'ionmode': 'negative', 'precursor_mz': 205.073}),
        Spectrum(mz=np.array([62.018, 99.091, 161.042], dtype=float), intensities=np.array([0.9, 1.0, 0.23]),
                 metadata={'ionmode': 'positive', 'precursor_mz': 201.006}),
    ]
    with torch.inference_mode():
        embeddings = scorer.get_embedding_array(inputs)
        scores = scorer.matrix(inputs, inputs)
        cross = float(scorer.pair(inputs[0], inputs[1]))
    if (embeddings.shape != (4, 500) or not np.isfinite(embeddings).all() or scores.shape != (4, 4)
            or not np.isfinite(scores).all() or np.max(np.abs(scores)) > 1.00001
            or not np.allclose(scores, scores.T, atol=1e-5) or not np.allclose(np.diag(scores), 1, atol=1e-5)
            or not np.isclose(scores[0, 1], cross, atol=1e-5)
            or np.allclose(embeddings[0], embeddings[1]) or np.allclose(embeddings[1], embeddings[2])):
        raise ValueError('Malformed dual-mode native CPU check')
    result = dict(scope='synthetic positive and negative spectra', device='cpu', python=platform.python_version(),
                  torch_cuda=torch.version.cuda, embedding_shape=embeddings.shape, scores=scores.tolist(),
                  packages={name: version(name) for name in ('ms2deepscore', 'torch', 'matchms', 'numpy', 'rdkit')})
    print('MS2DS_NATIVE_CHECK ' + json.dumps(result, allow_nan=False), flush=True)


def install(wheels, python):
    pip(python, 'install', '--no-index', '--find-links', str(wheels), '--only-binary=:all:', *REQUIREMENTS)
    pip(python, 'check')


def acquire(out):
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise ValueError('Acquisition requires Kaggle Linux x86-64 CPU')
    with TemporaryDirectory(prefix='ms2ds-acquisition-', dir=out) as temporary:
        work = Path(temporary)
        assets, wheels = work / 'assets', work / 'wheels'
        assets.mkdir()
        wheels.mkdir()
        release = {name: download(f'{RELEASE}/files/{name}?download=1', assets / name, 'md5', md5)
                   for name, md5 in RELEASE_MD5.items()}
        verify_settings(json.loads((assets / SETTINGS).read_bytes()))
        python_artifact = download(PYTHON_URL, assets / PYTHON_ARCHIVE, 'sha256', PYTHON_PIN)
        python = interpreter(assets / PYTHON_ARCHIVE, work / 'runtime')
        torch_artifact = torch_download(wheels)
        pip(python, 'download', '--index-url', 'https://pypi.org/simple', '--dest', str(wheels),
            '--find-links', str(wheels), '--only-binary=:all:', *REQUIREMENTS)
        wheel_digests = {path.name: fingerprint(path) for path in sorted(wheels.glob('*.whl'))}
        for name, expected in ((AUTHOR_WHEEL, AUTHOR_PIN), (MATCHMS_WHEEL, MATCHMS_PIN),
                               (TORCH_WHEEL, torch_artifact['sha256'])):
            if wheel_digests.get(name, {}).get('sha256') != expected:
                raise ValueError(f'Expected official wheel hash for {name}')
        with tarfile.open(assets / WHEEL_ARCHIVE, 'w') as handle:
            for name in wheel_digests:
                handle.add(wheels / name, arcname=name)
        offline_wheels = work / 'offline_wheels'
        extract(assets / WHEEL_ARCHIVE, offline_wheels)
        install(offline_wheels, python)
        env = {**os.environ, 'OPENBLAS_NUM_THREADS': '2', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}
        output = subprocess.check_output([str(python), '-I', str(Path(__file__).resolve()), '--proof', str(assets)],
                                         cwd=work, env=env, text=True, timeout=360)
        print(output, flush=True)
        proof, = [json.loads(line.split(' ', 1)[1]) for line in output.splitlines()
                  if line.startswith('MS2DS_NATIVE_CHECK ')]
        report = dict(status='sealed', private_research=True, competition_submission=False,
                      model_release=RELEASE, model_license='CC-BY-4.0', author_code=SOURCE,
                      code_license='Apache-2.0', paper=PAPER, training_release=TRAINING,
                      training_release_license='CC-BY-4.0', training_release_downloaded=False,
                      training_exposure='Not audited against the competition or held-out panels.',
                      author_files=release, model_settings=EXPECTED_SETTINGS, python_archive=python_artifact,
                      cpu_torch_wheel=dict(torch_artifact, index=TORCH_INDEX), direct_requirements=REQUIREMENTS,
                      wheels=wheel_digests, runtime_check=proof,
                      installed=json.loads(pip(python, 'list', '--format=json', capture=True)),
                      artifacts={path.name: fingerprint(path) for path in sorted(assets.iterdir())})
        for path in assets.iterdir():
            path.replace(out / path.name)
        data = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
        seal = work / SEAL
        seal.write_bytes(data)
        seal.replace(out / SEAL)
        print(f'MS2DeepScore author CPU environment sealed: {sha256(data).hexdigest()}', flush=True)


def restore(assets, work, expected_seal):
    """Rebuild the CPU environment from the exact sealed dependency wheels without an index."""
    assets, work = assets.resolve(), work.resolve()
    payload = (assets / SEAL).read_bytes()
    if sha256(payload).hexdigest() != expected_seal:
        raise ValueError('Unexpected MS2DeepScore acquisition seal')
    report = json.loads(payload)
    names = {*RELEASE_MD5, PYTHON_ARCHIVE, WHEEL_ARCHIVE}
    if (report['status'] != 'sealed' or report['model_release'] != RELEASE or set(report['artifacts']) != names
            or any(fingerprint(assets / name) != report['artifacts'][name] for name in names)):
        raise ValueError('Changed MS2DeepScore archive or author artifact')
    work.mkdir(parents=True, exist_ok=False)
    wheels = work / 'wheels'
    extract(assets / WHEEL_ARCHIVE, wheels)
    python = interpreter(assets / PYTHON_ARCHIVE, work / 'runtime')
    install(wheels, python)
    return python, assets / WEIGHTS


def package(out, owner):
    source = Path(__file__).read_bytes()
    compile(source, 'acquire.py', 'exec')
    slug = f'{owner}/{SLUG}'
    metadata = dict(id=slug, title=SLUG, code_file='acquire.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
                    dataset_sources=[], kernel_sources=[], competition_sources=[], docker_image=IMAGE)
    out.mkdir(exist_ok=False, parents=True)
    (out / 'acquire.py').write_bytes(source)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(dict(slug=slug, source_sha256=sha256(source).hexdigest(), seal=SEAL,
                          outputs=[*RELEASE_MD5, PYTHON_ARCHIVE, WHEEL_ARCHIVE, SEAL])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--package', type=Path)
    action.add_argument('--proof', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--owner', default='jiyujia')
    options = parser.parse_args()
    if options.package is not None:
        package(options.package, options.owner)
    elif not Path('/kaggle/working').is_dir():
        parser.error('Provide --package locally. The model is only loaded on Kaggle.')
    elif options.proof is not None:
        native_check(options.proof)
    else:
        acquire(Path('/kaggle/working'))


if __name__ == '__main__':
    main()
