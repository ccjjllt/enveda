"""Seal the author MVP binnedSpec release and a relocatable CPU wheelhouse on Kaggle."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha1, sha256
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


SLUG = 'enveda-075-mvp-author-cpu-assets'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
HF_REVISION = '2500245cc0ff764d5093943116731c9c603c8954'
HF_SPACE = 'https://huggingface.co/spaces/HassounLab/MVP'
HF_TREE = f'https://huggingface.co/api/spaces/HassounLab/MVP/tree/{HF_REVISION}?recursive=true'
HF_RESOLVE = f'{HF_SPACE}/resolve/{HF_REVISION}'
SOURCE_TREE_PIN = 'c14a6e1480eb244fca30f3b3003705ab310e8294d1d6b0cb7838dd8c97b9ad24'
GITHUB_REVISION = 'da1d3c60e51ccdd09cfee8aad196c028ea9b68c4'
CHECKPOINT_COMMIT = 'a453beba239409dceb828269808594afaf72564a'
CHECKPOINT = 'msgym_binnedSpec.ckpt'
CHECKPOINT_PIN = '3bd180f0f099c88aeb23f4b26717e5e29bcdf3ad171f6e54f683350f1e803e2f'
CHECKPOINT_SIZE = 91_926_812
PYTHON_RELEASE = '20261124'
PYTHON_VERSION = '3.11.18'
PYTHON_ASSET = f'cpython-{PYTHON_VERSION}%2B{PYTHON_RELEASE}-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz'
PYTHON_URL = f'https://github.com/astral-sh/python-build-standalone/releases/download/{PYTHON_RELEASE}/{PYTHON_ASSET}'
PYTHON_PIN = 'd873f435e58d396a18858d4f52a335f1abe8cea385cb9d411ec511f958249d54'
TORCH_WHEEL = 'torch-2.7.1+cpu-cp311-cp311-manylinux_2_28_x86_64.whl'
TORCH_URL = 'https://download-r2.pytorch.org/whl/cpu/' + TORCH_WHEEL.replace('+', '%2B')
TORCH_PIN = 'a1684793e352f03fa14f78857e55d65de4ada8405ded1da2bf4f452179c4b779'
PYTHON_ARCHIVE = 'mvp_cp311.tar.gz'
SOURCE_ARCHIVE = 'mvp_source.tar.gz'
WHEEL_ARCHIVE = 'mvp_wheelhouse.tar'
SEAL = 'mvp_runtime_manifest.json'
REQUIREMENTS = (
    'numpy==1.26.4', 'scipy==1.14.1', 'rdkit==2024.9.6', 'pandas==2.2.3',
    'dgl==1.1.3', 'dgllife==0.3.2', 'matchms==0.28.2', 'torch-geometric==2.6.1',
    'pytorch-lightning==2.5.1.post0', 'torchmetrics==1.6.3', 'pulp==2.9.0',
)
WHEEL_PINS = {
    TORCH_WHEEL: TORCH_PIN,
    'dgl-1.1.3-cp311-cp311-manylinux1_x86_64.whl': '3fa4dde6e07768a2ca73f04fb8d3e585513f74987be911c4c1e97b94fedfcbe0',
}


NATIVE_CHECK = """
import json
from importlib.metadata import version
import platform
import sys

import dgl
from matchms import Spectrum
import numpy as np
import torch
import torch.nn.functional as F
from mvp.data.transforms import MolToGraph, SpecBinnerLog
from mvp.utils.models import MultiViewContrastive

torch.set_num_threads(2)
state = torch.load(sys.argv[1], map_location='cpu', weights_only=True)
params = state['hyper_parameters']
if (params['use_cons_spec'] is not True or params['spec_enc'] != 'MLP_BIN'
        or params['spectra_view'] != 'SpecBinnerLog' or params['gnn_type'] != 'gcn'):
    raise ValueError('Unexpected author MVP binned checkpoint parameters')
model = MultiViewContrastive(**params)
model.load_state_dict(state['state_dict'], strict=True)
model.eval()

binning = SpecBinnerLog(max_mz=params['max_mz'], bin_width=params['bin_width'])
mol_graph = MolToGraph(atom_feature=params['atom_feature'], bond_feature=params['bond_feature'],
                       element_list=params['element_list'])
example = 'CC(=O)Oc1ccccc1C(=O)O'
graph = dgl.batch([mol_graph(example)])
single = Spectrum(mz=np.array([43., 65., 119.]), intensities=np.array([0.8, 0.1, 1.]),
                  metadata={'precursor_mz': 181.})
consensus = Spectrum(mz=np.array([43., 65., 110., 119., 119.]),
                     intensities=np.array([0.8, 0.1, 0.4, 1., 0.7]),
                     metadata={'precursor_mz': 10000.})
with torch.inference_mode():
    molecules = model.mol_enc_model(graph)
    scan = model.spec_enc_model(binning(single).unsqueeze(0), None)
    merged = model.cons_spec_enc_model(binning(consensus).unsqueeze(0), None)
    scores = {name: float(F.cosine_similarity(query, molecules).item())
              for name, query in [('single', scan), ('consensus', merged)]}
if (any(item.shape != (1, params['final_embedding_dim']) or not torch.isfinite(item).all()
        for item in (molecules, scan, merged)) or any(not -1.00001 <= x <= 1.00001 for x in scores.values())):
    raise ValueError('Nonfinite or malformed native MVP encoder output')
versions = {name: version(name) for name in ('torch', 'dgl', 'dgllife', 'rdkit', 'matchms', 'numpy',
                                             'pytorch-lightning', 'torch-geometric')}
print('MVP_NATIVE_CHECK ' + json.dumps(dict(scope='synthetic runtime check', python=platform.python_version(),
      torch_cuda=torch.version.cuda, dimensions=tuple(molecules.shape), scores=scores, packages=versions)))
"""


def fingerprint(path):
    with path.open('rb') as stream:
        return dict(bytes=path.stat().st_size, sha256=file_digest(stream, 'sha256').hexdigest())


def download(url, path, pin, size=None):
    temporary = path.with_name(path.name + '.partial')
    try:
        request = Request(url, headers={'User-Agent': 'MVP private research provenance'})
        with urlopen(request, timeout=120) as response, temporary.open('wb') as stream:
            shutil.copyfileobj(response, stream, length=1 << 20)
        details = fingerprint(temporary)
        if details['sha256'] != pin or (size is not None and details['bytes'] != size):
            raise ValueError(f'Upstream digest or size differs for {path.name}')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(**details, url=url)


def author_sources(root):
    with urlopen(HF_TREE, timeout=30) as response:
        tree = json.loads(response.read(300_000))
    extra = {'README.md', 'requirements.txt', 'app.py', 'utils_app.py'}
    files = sorted((name, row['oid'], row['size']) for row in tree if row['type'] == 'file'
                   and ((name := row['path']) in extra or
                        (name.startswith(('mvp/', 'massspecgym/')) and name.endswith(('.py', '.yaml')))))
    pin = sha256(json.dumps(files, separators=(',', ':')).encode()).hexdigest()
    if len(files) != 55 or pin != SOURCE_TREE_PIN:
        raise ValueError('MVP author source tree differs from the fixed revision')

    def save(entry):
        name, blob, size = entry
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Unexpected author source path: {name}')
        path = root / relative
        with urlopen(f'{HF_RESOLVE}/{name}', timeout=40) as response:
            raw = response.read(size + 1)
        git_blob = sha1(f'blob {size}\0'.encode() + raw).hexdigest()
        if len(raw) != size or git_blob != blob:
            raise ValueError(f'Changed MVP author source: {name}')
        if path.suffix == '.py':
            compile(raw, name, 'exec')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return name, dict(bytes=size, sha256=sha256(raw).hexdigest(), git_blob=blob)

    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(pool.map(save, files))


def extract(archive, out):
    with tarfile.open(archive, 'r:*') as handle:
        handle.extractall(out, filter='data')


def dependencies(python, wheelhouse, use_internet):
    args = ['download', '--dest', str(wheelhouse), '--index-url', 'https://pypi.org/simple'] if use_internet else [
        'install', '--no-index']
    command = [str(python), '-I', '-m', 'pip', '--isolated', '--disable-pip-version-check', *args,
               '--find-links', str(wheelhouse), '--only-binary=:all:', 'torch==2.7.1+cpu', *REQUIREMENTS]
    subprocess.run(command, check=True, timeout=1200, env={**os.environ, 'PIP_CONFIG_FILE': os.devnull})


def pack(archive, root):
    mode = 'w:gz' if archive.suffix == '.gz' else 'w'
    with tarfile.open(archive, mode) as handle:
        for path in sorted(root.rglob('*')):
            if path.is_file():
                handle.add(path, arcname=path.relative_to(root))


def native_check(python, source, checkpoint, work):
    env = {**os.environ, 'PYTHONPATH': str(source), 'PYTHONNOUSERSITE': '1', 'DGLBACKEND': 'pytorch',
           'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'HF_HUB_OFFLINE': '1'}
    call = subprocess.run([str(python), '-c', NATIVE_CHECK, str(checkpoint)], cwd=work, check=True,
                          stdout=subprocess.PIPE, text=True, env=env, timeout=180)
    print(call.stdout, flush=True)
    line, = [part for part in call.stdout.splitlines() if part.startswith('MVP_NATIVE_CHECK ')]
    report = json.loads(line.split(' ', 1)[1])
    if report['python'] != PYTHON_VERSION or report['torch_cuda'] is not None:
        raise ValueError('Expected the pinned portable interpreter and CPU-only PyTorch')
    return report


def acquire(out):
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise ValueError('Acquisition is intended for the Kaggle Linux x86-64 CPU runtime')
    out = out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix='mvp-acquisition-', dir=out) as temporary:
        work = Path(temporary)
        source, wheelhouse = work / 'author', work / 'wheels'
        wheelhouse.mkdir()
        files = author_sources(source)
        checkpoint = work / CHECKPOINT
        weights = download(f'{HF_RESOLVE}/pretrained_models/{CHECKPOINT}', checkpoint, CHECKPOINT_PIN, CHECKPOINT_SIZE)
        dist = work / PYTHON_ARCHIVE
        cp = download(PYTHON_URL, dist, PYTHON_PIN)
        extract(dist, work / 'runtime')
        python = work / 'runtime/python/bin/python3.11'
        subprocess.run([str(python), '-m', 'ensurepip'], check=True, timeout=120)
        download(TORCH_URL, wheelhouse / TORCH_WHEEL, TORCH_PIN)
        dependencies(python, wheelhouse, use_internet=True)
        wheels = {path.name: fingerprint(path) for path in sorted(wheelhouse.glob('*.whl'))}
        for name, pin in WHEEL_PINS.items():
            if wheels.get(name, {}).get('sha256') != pin:
                raise ValueError(f'Expected official wheel hash: {name}')
        dependencies(python, wheelhouse, use_internet=False)
        subprocess.run([str(python), '-m', 'pip', '--isolated', 'check'], check=True, timeout=120)
        assets = work / 'assets'
        assets.mkdir()
        pack(assets / SOURCE_ARCHIVE, source)
        pack(assets / WHEEL_ARCHIVE, wheelhouse)
        extract(assets / SOURCE_ARCHIVE, work / 'replay_author')
        smoke = native_check(python, work / 'replay_author', checkpoint, work)
        installed = subprocess.check_output([str(python), '-m', 'pip', '--isolated', 'list', '--format=json'],
                                            text=True, timeout=120)
        dist.replace(assets / PYTHON_ARCHIVE)
        checkpoint.replace(assets / CHECKPOINT)
        output = {path.name: fingerprint(path) for path in sorted(assets.iterdir())}
        report = dict(status='sealed', private_research=True, competition_submission=False,
                      huggingface_revision=HF_REVISION, github_source_revision=GITHUB_REVISION,
                      source_tree_sha256=SOURCE_TREE_PIN, source_files=files, checkpoint_commit=CHECKPOINT_COMMIT,
                      checkpoint=weights, python_archive=cp, direct_requirements=REQUIREMENTS,
                      installed=json.loads(installed), wheelhouse=wheels, artifacts=output, runtime_check=smoke,
                      training_data='MassSpecGym, as identified by author and embedded checkpoint metadata',
                      redistribution='No explicit MVP code or checkpoint license located. Private research bundle.')
        for path in assets.iterdir():
            path.replace(out / path.name)
        sealed = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
        (out / SEAL).write_bytes(sealed)
        print(f'Author MVP CPU environment sealed: {sha256(sealed).hexdigest()}', flush=True)


def restore(assets, work, expected_seal):
    """Restore only from a completed acquisition's exact pinned offline artifacts."""
    assets, work = assets.resolve(), work.resolve()
    raw = (assets / SEAL).read_bytes()
    if sha256(raw).hexdigest() != expected_seal:
        raise ValueError('Unexpected MVP acquisition seal')
    proof = json.loads(raw)
    names = (SOURCE_ARCHIVE, WHEEL_ARCHIVE, PYTHON_ARCHIVE, CHECKPOINT)
    if (proof['status'] != 'sealed' or proof['huggingface_revision'] != HF_REVISION
            or set(proof['artifacts']) != set(names)
            or any(fingerprint(assets / name) != proof['artifacts'][name] for name in names)):
        raise ValueError('Changed author MVP runtime artifacts')
    work.mkdir(exist_ok=False, parents=True)
    for name, folder in ((SOURCE_ARCHIVE, 'author'), (WHEEL_ARCHIVE, 'wheels'), (PYTHON_ARCHIVE, 'runtime')):
        extract(assets / name, work / folder)
    python = work / 'runtime/python/bin/python3.11'
    subprocess.run([str(python), '-m', 'ensurepip'], check=True, timeout=120)
    dependencies(python, work / 'wheels', use_internet=False)
    return python, work / 'author', assets / CHECKPOINT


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
          outputs=[PYTHON_ARCHIVE, SOURCE_ARCHIVE, WHEEL_ARCHIVE, CHECKPOINT, SEAL])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path)
    parser.add_argument('--owner', default='jiyujia')
    parsed = parser.parse_args()
    if parsed.package is not None:
        package(parsed.package, parsed.owner)
    elif Path('/kaggle/working').is_dir():
        acquire(Path('/kaggle/working'))
    else:
        parser.error('Provide --package locally. Acquisition runs only on Kaggle.')


if __name__ == '__main__':
    main()
