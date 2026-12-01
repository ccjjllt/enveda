"""Build a private offline CPU wheelhouse and smoke the exact ICEBERG author model."""

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from shutil import copyfileobj
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZIP_STORED, ZipFile


SLUG = 'enveda-075-iceberg21-cpu-runtime'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
ASSET = 'jiyujia/enveda-075-iceberg21-msg-simulation-assets/1'
ASSET_SEAL = 'iceberg21_msg_simulation_assets.json'
ASSET_PIN = 'a01a15aba9a362fa465de8b81c70708075a51d067661ffbc2329a11b7d2ab4e3'
SEAL = 'iceberg21_cpu_runtime.json'
PYTHON_NAME = 'iceberg21_cp311.tar.gz'
PYTHON_URL = ('https://github.com/astral-sh/python-build-standalone/releases/download/20261124/'
              'cpython-3.11.18%2B20261124-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz')
PYTHON_PIN = 'd873f435e58d396a18858d4f52a335f1abe8cea385cb9d411ec511f958249d54'
WHEELHOUSE = 'iceberg21_cpu_wheels.zip'
TORCH = 'https://download-r2.pytorch.org/whl/cpu/'
PYG = 'https://data.pyg.org/whl/torch-2.6.0%2Bcpu/'
DGL = 'https://dgl-data.s3.us-west-2.amazonaws.com/wheels/torch-2.6/'
DIRECT_WHEELS = {
    'torch-2.6.0+cpu-cp311-cp311-linux_x86_64.whl': (TORCH, '5b6ae523bfb67088a17ca7734d131548a2e60346c622621e4248ed09dd0790cc'),
    'torchvision-0.21.0+cpu-cp311-cp311-linux_x86_64.whl': (TORCH, 'd67081026aad9642c46d3b14035f8ae69117468c09a07d628f3eafc7ae74841f'),
    'torch_scatter-2.1.2+pt26cpu-cp311-cp311-linux_x86_64.whl': (PYG, 'fd173464db95b2bc6201bfb5d1637f41a33b860aaf8277c5ec6be5eab2a61a83'),
    'torch_sparse-0.6.18+pt26cpu-cp311-cp311-linux_x86_64.whl': (PYG, 'bf0b118650c3418081210dc24ddc0dd797dab0d307eedb6b3bea0cae5cec0443'),
    'dgl-2.5.0-cp311-cp311-manylinux1_x86_64.whl': (DGL, 'd0562dc949e909fa8c314fb1197ee185ae869e401b146c225a9ffc267d6dee86'),
}
REQUIREMENTS = (
    'torchdata==0.9.0', 'pytorch-lightning==2.5.5', 'torchmetrics==1.7.4',
    'numpy==2.2.6', 'scipy==1.15.3', 'pandas==2.2.3', 'rdkit==2025.3.6',
    'pygmtools==0.5.5', 'platformdirs==4.4.0', 'einops==0.8.1', 'h5py==3.13.0',
    'matplotlib==3.10.1', 'seaborn==0.13.2', 'multiprocess==0.70.17', 'scikit-learn==1.6.1',
)
SMOKE = '''
import importlib.metadata
import json
from pathlib import Path, PosixPath
import sys

import dgl
import torch
from ms_pred.iceberg.joint_model import JointModel

root = Path(sys.argv[1])
torch.manual_seed(1)
torch.set_num_threads(2)
checkpoints = (root / 'iceberg21_msg_simulation_gen.ckpt', root / 'iceberg21_msg_simulation_inten_contr.ckpt')
allowed_metadata = 'pathlib.PosixPath'
for checkpoint in checkpoints:
    if set(torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint)) - {allowed_metadata}:
        raise ValueError(f'Unexpected checkpoint metadata class in {checkpoint.name}')
with torch.serialization.safe_globals([PosixPath]):
    model = JointModel.from_checkpoints(*map(str, checkpoints))
with torch.inference_mode():
    data = model.predict_mol('CCO', collision_eng=20., precursor_mz=47.049141,
                             adduct='[M+H]+', instrument='Orbitrap', threshold=0.,
                             max_nodes=40, device='cpu', canonical_root_smi=True)
peaks = data['spec']
positive = peaks[(peaks[:, 0] > 0) & (peaks[:, 1] > 0)]
if peaks.ndim != 2 or peaks.shape[1] != 2 or not torch.isfinite(peaks).all() or not len(positive):
    raise ValueError('Unexpected native synthetic spectrum')
order = torch.argsort(positive[:, 1], descending=True)
versions = {name: importlib.metadata.version(name) for name in
            ('torch', 'torchvision', 'dgl', 'torch-scatter', 'torch-sparse', 'rdkit', 'pytorch-lightning')}
report = dict(query='CCO', adduct='[M+H]+', instrument='Orbitrap', collision_energy_eV=20.,
              finite_positive_peaks=len(positive), strongest_peaks=positive[order[:5]].tolist(),
              versions=versions, python=sys.version.split()[0], cpu_only=True,
              checkpoint_weights_only=True, allowed_checkpoint_metadata=[allowed_metadata])
Path(sys.argv[2]).write_text(json.dumps(report, allow_nan=False) + '\\n')
'''


def describe(path):
    with path.open('rb') as handle:
        return dict(bytes=path.stat().st_size, sha256=file_digest(handle, 'sha256').hexdigest())


def fetch(url, destination, expected=None):
    for attempt in range(3):
        try:
            request = Request(url, headers={'User-Agent': 'Enveda public model research'})
            with urlopen(request, timeout=45) as connection, destination.open('wb') as output:
                copyfileobj(connection, output, length=1 << 20)
            break
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            sleep(attempt + 1)
    actual = describe(destination)
    if not actual['bytes'] or expected is not None and actual['sha256'] != expected:
        raise ValueError(f'Unexpected published runtime file: {destination.name}')
    return {**actual, 'url': url}


def stage(out, inputs):
    started = monotonic()
    seals = [path for path in inputs.rglob(ASSET_SEAL) if describe(path)['sha256'] == ASSET_PIN]
    seal, = seals
    origin = json.loads(seal.read_text())
    asset_dir = seal.parent
    raw_source = asset_dir / 'ms_pred_iceberg21_source.zip'
    verified = {raw_source.name: origin['source']['sha256'],
                **{name: row['sha256'] for name, row in origin['checkpoints'].items()}}
    for name, expected in verified.items():
        if describe(asset_dir / name)['sha256'] != expected:
            raise ValueError(f'Changed mounted author asset {name}')

    with TemporaryDirectory(dir=out) as directory:
        workspace = Path(directory)
        runtime = workspace / PYTHON_NAME
        print('Staging CPython', flush=True)
        python_info = fetch(PYTHON_URL, runtime, PYTHON_PIN)
        with tarfile.open(runtime) as archive:
            archive.extractall(workspace, filter='data')
        python = workspace / 'python/bin/python3'
        direct = workspace / 'direct'
        wheels = workspace / 'wheels'
        direct.mkdir()
        wheels.mkdir()
        direct_records = {}
        for name, (origin_url, expected) in sorted(DIRECT_WHEELS.items()):
            print(f'Staging {name}', flush=True)
            direct_records[name] = fetch(origin_url + name.replace('+', '%2B'), direct / name, expected)

        print('Resolving CPU wheels', flush=True)
        run_environment = dict(os.environ, DGLBACKEND='pytorch', PYTHONNOUSERSITE='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
                               MPLBACKEND='Agg', MPLCONFIGDIR=str(workspace / 'matplotlib'), XDG_CACHE_HOME=str(workspace / 'cache'))
        pip = [str(python), '-m', 'pip', '--isolated']
        subprocess.run(pip + ['download', '--only-binary=:all:', '--dest', str(wheels), '--index-url',
                              'https://pypi.org/simple', *REQUIREMENTS, *map(str, sorted(direct.glob('*.whl')))],
                       check=True, timeout=600, env=run_environment)
        selected = sorted(wheels.glob('*.whl'))
        if not set(direct_records) <= {path.name for path in selected}:
            raise ValueError('Wheel resolver failed to preserve an exact ABI wheel')
        site = workspace / 'site'
        subprocess.run(pip + ['install', '--no-index', '--no-deps', '--target', str(site), *map(str, selected)],
                       check=True, timeout=420, env=run_environment)
        with ZipFile(raw_source) as archive:
            archive.extractall(workspace / 'source')
        author_src = workspace / 'source' / f'ms-pred-{origin["source"]["commit"]}' / 'src'
        run_environment['PYTHONPATH'] = os.pathsep.join(map(str, (site, author_src)))
        run_environment['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
        smoke_path = workspace / 'iceberg_smoke.py'
        smoke_path.write_text(SMOKE)
        smoke_report = workspace / 'synthetic_smoke.json'
        print('Running exact native synthetic CPU smoke', flush=True)
        subprocess.run([str(python), str(smoke_path), str(asset_dir), str(smoke_report)], check=True, timeout=180,
                       env=run_environment, cwd=workspace)
        wheel_archive = workspace / WHEELHOUSE
        with ZipFile(wheel_archive, 'w', compression=ZIP_STORED) as archive:
            for item in selected:
                archive.write(item, item.name)
        result = dict(status='VERIFIED_NATIVE_CPU_RUNTIME', source_asset=ASSET, source_asset_seal_sha256=ASSET_PIN,
                      author_inputs=verified, competition_inputs=False, competition_submission=False,
                      python=dict(filename=PYTHON_NAME, **python_info),
                      wheelhouse=dict(filename=WHEELHOUSE, **describe(wheel_archive)),
                      wheels={item.name: describe(item) for item in selected}, direct_wheels=direct_records,
                      smoke=json.loads(smoke_report.read_text()), elapsed_s=round(monotonic() - started, 3))
        runtime.replace(out / PYTHON_NAME)
        wheel_archive.replace(out / WHEELHOUSE)
        receipt = out / SEAL
        receipt.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
        print('ICEBERG21_CPU_RUNTIME_SEAL', describe(receipt)['sha256'], flush=True)


def package(out, owner, version):
    out.mkdir(exist_ok=False, parents=True)
    code = out / 'run.py'
    code.write_bytes(Path(__file__).read_bytes())
    meta = out / 'kernel-metadata.json'
    meta.write_text(json.dumps(dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', kernel_type='script',
                                    language='python', is_private=True, enable_gpu=False, enable_internet=True,
                                    competition_sources=[], dataset_sources=[], kernel_sources=[ASSET],
                                    docker_image=IMAGE), indent=2) + '\n')
    print(json.dumps(dict(ref=f'{owner}/{SLUG}/{version}', runtime_sha256=describe(code)['sha256'],
                          metadata_sha256=describe(meta)['sha256'], observer_output=SEAL)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--owner', default='jiyujia')
    parser.add_argument('--version', type=int, default=3)
    arguments = parser.parse_args()
    if arguments.out:
        compile(SMOKE, 'iceberg_smoke.py', 'exec')
        package(arguments.out, arguments.owner, arguments.version)
    else:
        stage(Path('/kaggle/working'), Path('/kaggle/input'))
