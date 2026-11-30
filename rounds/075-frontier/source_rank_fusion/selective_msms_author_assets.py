"""Stage five author Selective-MSMS formula transformers and verify native CPU inference."""

import argparse
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen
import zipfile


SLUG = 'enveda-075-select-msms-assets'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
RECORD = 'https://zenodo.org/records/19108280'
COMMIT = '07d52c8458b085e88133eef552317b8aa72b84d1'
SOURCE = RECORD + '/files/source.zip'
SOURCE_SHA = '5cd777043a84111c83747e7380c4ccfd63fb4c31bf9defe4d38739d96e44cc7b'
ZIP_URL = RECORD + '/files/checkpoints.zip'
ZIP_BYTES = 2_667_549_098
ZIP_SHA = '769e0007c236522715d204c4a6c8a397656ee38324a19980ddbc989337776255'
WEIGHT_PATH = 'data/models/ensemble_transformer_formula/checkpoints/'
# Stored members: local header offset, byte length, ZIP CRC, author SHA-256.
MEMBERS = {
    'member_01.ckpt': (1991486952, 52193210, 0xb8601a5e, 'd6337d3813fb51c77ba9490b93a51eceeb4a524ef145169dbb490e8622b0e652'),
    'member_02.ckpt': (2043680279, 52193594, 0xbe302970, '5fe7bf37e574519bcbb829a7cd03661364efad65f187a1d44bd6e876f1deec3e'),
    'member_03.ckpt': (2095873990, 52193594, 0x286a94ab, '0380dc9cdcd1f90196657b72183af0f689bd4cf4c483648bbf7e6b474267bc79'),
    'member_04.ckpt': (2148067701, 52193594, 0xf01c4f77, 'dd6e9e7dea35c2dd4da33cfac61da82418ac39eafbad8f42d1f5933d069b9910'),
    'member_05.ckpt': (2200261412, 52193594, 0x6d5c506f, '819e83c5f957e4ea42500c71934d8a2f379baef1dfb9fd054ae49b71db4d444c'),
}
PYTHON_ARCHIVE = 'selective_msms_python311.tar.gz'
PYTHON_URL = ('https://github.com/astral-sh/python-build-standalone/releases/download/20261124/'
              'cpython-3.11.18%2B20261124-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz')
PYTHON_PIN = 'd873f435e58d396a18858d4f52a335f1abe8cea385cb9d411ec511f958249d54'
TORCH_WHEEL = 'torch-2.3.0+cpu-cp311-cp311-linux_x86_64.whl'
TORCH_URL = 'https://download-r2.pytorch.org/whl/cpu/' + TORCH_WHEEL.replace('+', '%2B')
TORCH_PIN = '97a38b25ee0e3d020691e7846efbca62a3d8a57645c027dcb5ba0adfec36fe55'
REQS = (
    'torch==2.3.0+cpu', 'massspecgym==1.3.1', 'depthcharge-ms==0.4.10',
    'pandas==2.3.3', 'scipy==1.10.1', 'spectrum-utils==0.5.0',
    # The author spectrum stack needs NumPy 1.x, including PyArrow's native extension.
    'numpy==1.24.4', 'pyarrow==19.0.1', 'pylance==14.0.3',
    'setuptools==80.10.2', 'tensorboard==2.17.1',
)
WHEEL_PINS = {
    'massspecgym-1.3.1-py3-none-any.whl': '5ce66520b8a968415e81ce0b45e4f8e3f9cdf4d18d31bfb2e0f0038e7d0e8ae0',
    'depthcharge_ms-0.4.10-py3-none-any.whl': '9a46f2620153d728bf5d7bfdf4caf45c951401f82f64936d40649815e3ade456',
    'matchms-0.26.2-py3-none-any.whl': '7914c67d86b35b7aca1f910a1c26eda815725ddf9e1aacbcb1c8770c26c37c20',
    'numpy-1.24.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl': '7215847ce88a85ce39baf9e89070cb860c98fdddacbaa6c0da3ffb31b3350bd5',
    'pyarrow-19.0.1-cp311-cp311-manylinux_2_28_x86_64.whl': '49a3aecb62c1be1d822f8bf629226d4a96418228a42f5b40835c1f10d42e4db6',
    'pylance-14.0.3-cp310-abi3-manylinux_2_28_x86_64.whl': '5e243a163bcea26d5762e1d5325bb49a81afa80b259aad923ec58521461a370c',
    TORCH_WHEEL: TORCH_PIN,
}
ASSET_TAR = 'selective_msms_author_members.tar'
WHEEL_TAR = 'selective_msms_wheelhouse.tar'
SEAL = 'selective_msms_author_assets_manifest.json'


def file_info(path):
    with path.open('rb') as stream:
        return dict(bytes=path.stat().st_size, sha256=sha256_stream(stream))


def sha256_stream(stream):
    result = sha256()
    for block in iter(lambda: stream.read(1 << 20), b''):
        result.update(block)
    return result.hexdigest()


def get(url, span=None):
    headers = {'User-Agent': 'Enveda private research asset acquisition', 'Accept-Encoding': 'identity'}
    if span is not None:
        start, length = span
        end = start + length - 1
        headers['Range'] = f'bytes={start}-{end}'
    response = urlopen(Request(url, headers=headers), timeout=120)
    if span is not None and (response.status != 206 or
                             response.headers.get('Content-Range') != f'bytes {start}-{end}/{ZIP_BYTES}'):
        response.close()
        raise ValueError(f'Zenodo did not return exact bounded ZIP range {start}-{end}')
    return response


def fetch(url, dest, pin, span=None):
    for attempt in range(3):
        try:
            with get(url, span) as src, dest.open('wb') as stream:
                shutil.copyfileobj(src, stream, length=1 << 20)
            info = file_info(dest)
            if info['sha256'] != pin or (span is not None and info['bytes'] != span[1]):
                raise ValueError(f'Publisher bytes changed for {dest.name}')
            return info
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def fetch_member(dest, name, entry):
    offset, size, crc, pin = entry
    expected_name = (WEIGHT_PATH + name).encode()
    name_end = 30 + len(expected_name)
    header_bytes = name_end + 20
    with get(ZIP_URL, span=(offset, header_bytes)) as source:
        header = source.read()
    if len(header) != header_bytes:
        raise ValueError(f'Truncated publisher local header for {name}')
    magic, version, flags, method, _, _, actual_crc, packed, plain, name_len, extra_len = (
        struct.unpack('<4s5H3I2H', header[:30]))
    zip64 = struct.unpack('<HHQQ', header[name_end:])
    # The publisher forced a ZIP64 local extra even for the five small stored members.
    if (magic, version, flags, method, actual_crc, packed, plain, name_len, extra_len,
            header[30:name_end], zip64) != (
            b'PK\x03\x04', 45, 0, 0, crc, 0xffffffff, 0xffffffff, len(expected_name), 20,
            expected_name, (1, 16, size, size)):
        raise ValueError(f'Unexpected publisher local header for {name}')
    return fetch(ZIP_URL, dest, pin, span=(offset + header_bytes, size))


def unpack_source(root):
    dest = root / 'source'
    with zipfile.ZipFile(root / 'source.zip') as archive:
        names = [p for p in archive.namelist() if p.startswith('source/ms_uq/') and
                 p.endswith(('.py', '.npy'))] + ['source/LICENSE', 'source/environment.lock.yml']
        for name in names:
            path = Path(name)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('Invalid author ZIP path')
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
    if 'MIT License' not in (dest / 'LICENSE').read_text():
        raise ValueError('Unexpected author software license')
    return dest


def smoke(root):
    src = unpack_source(root)
    sys.path.insert(0, str(src))
    import numpy as np
    from matchms import Spectrum
    from massspecgym.data.transforms import MolFingerprinter
    from ms_uq.core import similarity_matrix
    from ms_uq.inference.predictor import head_probs_fn
    from ms_uq.models.registry import get_model_class
    from ms_uq.utils.helper_functions import make_spec_transform
    import torch

    torch.set_num_threads(2)
    transform = make_spec_transform(architecture='transformer')
    mz_data = [[15.0235, 27.0235, 41.0391, 59.0497, 77.0391, 91.0548],
               [18.0106, 29.0386, 42.0106, 55.0548, 63.0220, 82.0412]]
    specs = [Spectrum(mz=np.array(mz), intensities=np.array([0.08, 0.15, 0.42, 1., 0.75, 0.19]),
                      metadata={'precursor_mz': 107.0497}) for mz in mz_data]
    batch = {'spec': torch.stack([transform(spec) for spec in specs]).float()}
    if tuple(batch['spec'].shape) != (2, 129, 2) or not torch.isfinite(batch['spec']).all():
        raise ValueError('Author tokenizer output differs from the 128-fragment contract')
    smiles = ['Oc1ccccc1C', 'COc1ccccc1', 'c1ccc(O)cc1C']
    fingerprinter = MolFingerprinter(fp_size=4096, radius=2)
    fingerprints = torch.as_tensor(np.stack([fingerprinter(s) for s in smiles]), dtype=torch.float32)
    predict = head_probs_fn('loss.fp_pred_head', torch.sigmoid)
    cls = get_model_class('transformer')
    reports = {}
    with torch.inference_mode():
        for name in MEMBERS:
            model = cls.load_from_checkpoint(root / 'checkpoints' / name, map_location='cpu',
                                             strict=True, mc_dropout_eval=False).eval()
            probs = predict(model, batch)
            scores = similarity_matrix(probs, fingerprints, metric='cosine')
            if (tuple(probs.shape) != (2, 4096) or tuple(scores.shape) != (2, 3)
                    or not torch.isfinite(probs).all() or not torch.isfinite(scores).all()
                    or torch.equal(probs[0], probs[1]) or torch.equal(scores[:, 0], scores[:, 1])):
                raise ValueError(f'Synthetic author forward failed for {name}')
            reports[name] = dict(tensor_state_keys=len(model.state_dict()), scores=scores.tolist())
            del model
    return dict(device='cpu', python=sys.version.split()[0], torch=torch.__version__,
                tokenizer_shape=list(batch['spec'].shape), candidates=smiles, members=reports,
                source_license_sha256=file_info(src / 'LICENSE')['sha256'],
                packages={name: importlib.metadata.version(name) for name in (
                    'massspecgym', 'depthcharge-ms', 'matchms', 'pytorch-lightning', 'torchmetrics',
                    'numpy', 'scipy', 'rdkit', 'setuptools')})


def pack(path, root, paths):
    with tarfile.open(path, 'w') as archive:
        for item in paths:
            archive.add(item, arcname=item.relative_to(root))


def dependency_probe(root):
    """Expose the precise error hidden by the author model constructor."""
    sys.path.insert(0, str(unpack_source(root)))
    distributions = ('torch', 'depthcharge-ms', 'massspecgym', 'matchms', 'numpy', 'numba',
                     'polars', 'pyarrow', 'pylance', 'pyteomics', 'pillow', 'rdkit', 'lxml', 'psims',
                     'spectrum-utils', 'timsrust_pyo3', 'pytorch-lightning', 'torchmetrics')
    print(json.dumps(dict(stage='dependency_probe', python=sys.version.split()[0],
                          packages={name: importlib.metadata.version(name) for name in distributions})),
          flush=True)
    import numpy
    from matchms import Spectrum
    from massspecgym.data.transforms import MolFingerprinter
    from ms_uq.core import similarity_matrix
    from ms_uq.inference.predictor import head_probs_fn
    from ms_uq.models.registry import get_model_class
    from ms_uq.utils.helper_functions import make_spec_transform
    import torch
    from depthcharge.transformers import SpectrumTransformerEncoder
    import pyarrow
    import lance

    print(json.dumps(dict(status='dependency_probe_passed', encoder=SpectrumTransformerEncoder.__module__,
                          numpy=numpy.__version__, pyarrow=pyarrow.__version__,
                          pylance=lance.__version__, torch=torch.__version__)), flush=True)


def acquire(out):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='selective-msms-') as folder:
        root = Path(folder)
        source = fetch(SOURCE, root / 'source.zip', SOURCE_SHA)
        runtime = root / PYTHON_ARCHIVE
        fetch(PYTHON_URL, runtime, PYTHON_PIN)
        with tarfile.open(runtime) as archive:
            archive.extractall(root, filter='data')
        python = root / 'python/bin/python3.11'
        wheelhouse = root / 'wheelhouse'
        wheelhouse.mkdir()
        fetch(TORCH_URL, wheelhouse / TORCH_WHEEL, TORCH_PIN)
        pip = [str(python), '-m', 'pip']
        subprocess.run([*pip, 'download', '--only-binary=:all:', '--find-links', str(wheelhouse),
                        '--dest', str(wheelhouse), *REQS], check=True)
        wheels = {p.name: file_info(p) for p in sorted(wheelhouse.glob('*.whl'))}
        if any(wheels.get(name, {}).get('sha256') != pin for name, pin in WHEEL_PINS.items()):
            raise ValueError('Core environment wheel pins differ from publisher hashes')
        subprocess.run([*pip, 'install', '--no-index', '--find-links', str(wheelhouse), *REQS], check=True)
        env = dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        # Test the native import before transferring the five large checkpoint ranges.
        # Keep stderr attached so the failing module appears in the Kaggle log.
        run = [str(python), '-X', 'faulthandler', str(Path(__file__).resolve())]
        subprocess.run([*run, 'dependency-probe', '--out', str(root)], env=env, check=True)
        checkpoints = root / 'checkpoints'
        checkpoints.mkdir()
        members = {name: fetch_member(checkpoints / name, name, info) for name, info in MEMBERS.items()}
        report = subprocess.check_output([*run, 'smoke', '--out',
                                          str(root)], text=True, env=env)
        proof = json.loads(report.splitlines()[-1])
        if (proof['torch'] != '2.3.0+cpu' or proof['device'] != 'cpu'
                or proof['python'] != '3.11.18' or set(proof['members']) != set(MEMBERS)):
            raise ValueError('Pinned author CPU smoke was incomplete')
        pack(out / ASSET_TAR, root, [root / 'source.zip', *sorted(checkpoints.glob('*.ckpt'))])
        pack(out / WHEEL_TAR, root, sorted(wheelhouse.glob('*.whl')))
        shutil.move(runtime, out / PYTHON_ARCHIVE)
        outputs = {name: file_info(out / name) for name in (ASSET_TAR, WHEEL_TAR, PYTHON_ARCHIVE)}
        seal = dict(status='verified', paper='https://arxiv.org/abs/2603.10950', record=RECORD,
                    source_commit=COMMIT, source_license='MIT', release_license='CC-BY-4.0', source=source,
                    checkpoint_archive=dict(url=ZIP_URL, bytes=ZIP_BYTES, declared_sha256=ZIP_SHA,
                                            verified_ranges_only=True),
                    model='ensemble_transformer_formula', training='MassSpecGym v1 official training folds',
                    members=members, wheels=wheels, outputs=outputs, smoke=proof,
                    visible_training_outcome=False, loaded_experimental_labels=False, competition_submission=False)
        (out / SEAL).write_text(json.dumps(seal, indent=2, sort_keys=True) + '\n')
        print(json.dumps(dict(status='verified', model=SLUG, assets=outputs, smoke=proof)), flush=True)


def build(out):
    runtime = Path(__file__).read_text()
    compile(runtime, 'run.py', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=False, enable_internet=True,
                dataset_sources=[], kernel_sources=[], competition_sources=[], docker_image=IMAGE)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], runtime_sha256=sha256(runtime.encode()).hexdigest(), members=len(MEMBERS),
                requested_checkpoint_bytes=sum(m[1] for m in MEMBERS.values()), seal=SEAL)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', default='acquire', nargs='?', choices=('acquire', 'dependency-probe', 'smoke', 'build'))
    cli.add_argument('--out', type=Path, default=Path('/kaggle/working'))
    args = cli.parse_args()
    if args.mode == 'acquire':
        acquire(args.out)
    elif args.mode == 'dependency-probe':
        dependency_probe(args.out)
    else:
        print(json.dumps((smoke if args.mode == 'smoke' else build)(args.out)))
