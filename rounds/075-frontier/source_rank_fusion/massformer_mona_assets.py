"""Stage the authors' public MoNA demo checkpoint and its original CPU ABI on Kaggle."""

import argparse
import gzip
from hashlib import file_digest, md5, sha256
from inspect import getsource
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


SLUG = 'enveda-075-massformer-mona-assets'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
SEAL = 'massformer_mona_assets.json'
AUTHOR = '8eeb29b6defbc445f0e00816d122291ba471444d'
RECORD = 'https://zenodo.org/records/8399738'
PYTHON_URL = ('https://github.com/astral-sh/python-build-standalone/releases/download/20240726/'
              'cpython-3.8.19%2B20240726-x86_64-unknown-linux-gnu-install_only.tar.gz')
ASSETS = {
    'python.tgz': (PYTHON_URL, 'sha256', 'e81ea4dd16e6057c8121bdbcb7b64e2956068ca019f244c814bc3ad907cb2765', 28 << 20),
    'source.tgz': (f'https://codeload.github.com/Roestlab/massformer/tar.gz/{AUTHOR}', 'sha256',
                   '8671ca7e8d9674e964db6b92c84c075b461994a7c885ce7be4a80d3b1a8d6c87', 20 << 20),
    'demo.pkl.gz': (RECORD + '/files/demo.pkl.gz?download=1', 'md5', '4a00ad8d88ced0a0cda1d5c9288d82d2', 780 << 20),
    'proc_demo.tgz': (RECORD + '/files/proc_demo.tgz?download=1', 'md5', 'cfa1ee20d88fb91d3d664f2694db0ed2', 350 << 20),
}
INDICES = ('https://download.pytorch.org/whl/cpu', 'https://data.pyg.org/whl/torch-1.12.1+cpu.html')
ADDUCTS = ('[M+H]+', '[M+H-H2O]+')
FORWARD_FILE = 'massformer_mona_forward.py'
TOOLCHAIN_SLUG = 'enveda-075-massformer-mona-toolchain'
TOOLCHAIN_SEAL = 'massformer_mona_toolchain.json'


def file_record(path):
    with path.open('rb') as handle:
        return dict(bytes=path.stat().st_size, sha256=file_digest(handle, 'sha256').hexdigest())


def download(target, url, algorithm, pin, limit):
    hasher = sha256() if algorithm == 'sha256' else md5(usedforsecurity=False)
    n = 0
    request = Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'enveda-massformer-audit/1'})
    with urlopen(request, timeout=120) as response, target.open('wb') as stream:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            n += len(chunk)
            if n > limit:
                raise ValueError(f'Public release file exceeds the bound: {target.name}')
            hasher.update(chunk)
            stream.write(chunk)
    if hasher.hexdigest() != pin:
        raise ValueError(f'Public release checksum changed: {target.name}')
    return dict(**file_record(target), url=url, upstream_algorithm=algorithm, upstream_digest=pin)


def extract(path, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, 'r:gz') as archive:
        archive.extractall(dest, filter='data')


def prepare_environment(assets, work):
    extract(assets / 'python.tgz', work)
    extract(assets / 'source.tgz', work)
    extract(assets / 'proc_demo.tgz', work / 'data')
    source = work / f'massformer-{AUTHOR}'
    python = work / 'python/bin/python3.8'
    data = work / 'data/proc_demo'
    if not all((data / name).is_file() for name in ('spec_df.pkl', 'mol_df.pkl')):
        raise ValueError('The author did not package the declared demo metadata sources')
    checkpoint = work / 'demo.pkl'
    with gzip.open(assets / 'demo.pkl.gz', 'rb') as original, checkpoint.open('wb') as target:
        shutil.copyfileobj(original, target, length=1 << 20)
    env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK='1', PYTHONNOUSERSITE='1', MKL_NUM_THREADS='2',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', DGLBACKEND='pytorch', WANDB_MODE='disabled',
               JOBLIB_TEMP_FOLDER=str(work / 'joblib'), LOKY_MAX_CPU_COUNT='2')
    env.pop('PYTHONPATH', None)
    return python, source, data, checkpoint, env


def install_wheels(python, wheels, env, pins=None):
    files = sorted(wheels.glob('*.whl'))
    if pins is not None and {path.name: file_record(path) for path in files} != pins:
        raise ValueError('MassFormer offline wheelhouse differs from its Kaggle receipt')
    subprocess.run([str(python), '-m', 'pip', 'install', '--no-index', '--no-deps', *map(str, files)],
                   env=env, check=True, timeout=900)


def run_author_forward(source, data, checkpoint, request, response):
    """Run under the separate CPython 3.8 runtime with pinned author dependencies."""
    from collections import defaultdict
    import runpy

    import numpy as np
    import pandas as pd
    import torch as th
    from massformer.runner import get_ds_model, load_config

    th.set_num_threads(2)
    _, _, _, data_options, model_options, run_options = load_config(
        str(source / 'config/template.yml'), str(source / 'config/demo/demo_eval.yml'), -1, None)
    if (data_options['primary_dset'] != ['mb_na'] or data_options['secondary_dset']
            or data_options['inst_type'] != ['FT'] or data_options['frag_mode'] != ['HCD']
            or data_options['ce_key'] != 'nce' or data_options['mz_bin_res'] != 1
            or data_options['mz_max'] != 1000 or model_options['checkpoint_name'] != 'demo'):
        raise ValueError('The named demo is no longer the documented MoNA FT/HCD/NCE model')
    data_options['proc_dp'] = str(data)
    # Load the complete demo checkpoint below without downloading the pretraining weights.
    model_options['gf_pretrain_name'] = 'none'
    run_options.update(num_workers=0, batch_size=48, grad_acc_interval=4, log_tqdm=False)
    dataset, model, _, _, _ = get_ds_model(data_options, model_options, run_options)
    if set(dataset.spec_df['dset']) != {'mb_na'}:
        raise ValueError('A non-MoNA spectrum entered the demo dataset selection')
    nce_min, nce_max = float(dataset.spec_df['nce'].min()), float(dataset.spec_df['nce'].max())
    nce_q = [float(x) for x in dataset.spec_df['nce'].quantile([.01, .5, .99])]
    dataset_summary = dict(rows=len(dataset.spec_df), nce_min=nce_min, nce_max=nce_max, nce_quantiles=nce_q,
                           adduct_counts={k: int(v) for k, v in dataset.spec_df['prec_type'].value_counts().items()})
    metadata = dict(zenodo=RECORD, source_commit=AUTHOR, spectrum_bins=1000, bins_da=1,
                    dataset=dataset_summary, torch=th.__version__)
    # Reproduce the author's pretraining setup that registers the learned encoder bias.
    model.embedders[0].encoder.reset_output_layer_parameters()
    model.load_state_dict(th.load(str(checkpoint), map_location='cpu')['best_model_sd'], strict=True)
    dataset.spec_df = dataset.spec_df.iloc[:0].copy()
    dataset.mol_df = dataset.mol_df.iloc[:0].copy()
    scope = runpy.run_path(str(source / 'scripts/run_inference.py'))
    rows = json.loads(request.read_text())
    groups = defaultdict(list)
    for row in rows:
        ion, energy = row['adduct'], float(row['nce'])
        if ion not in ADDUCTS or not np.isfinite(energy) or not nce_min <= energy <= nce_max:
            raise ValueError('Unsupported author demo adduct or out-of-range NCE')
        groups[ion, energy].append(row)
    out = {}
    for (ion, energy), group in groups.items():
        frames = pd.DataFrame([dict(mol_id=i, smiles=row['smiles']) for i, row in enumerate(group)])
        _, loader = scope['init_from_smiles'](dataset, frames, [ion], [energy], run_options)
        result = scope['run_inference'](model, loader, data_options, model_options, run_options, 'none', 'l1')
        if len(result['mol_id']) != len(group) or len(set(map(int, result['mol_id']))) != len(group):
            raise ValueError('MassFormer rejected or repeated an accepted physical candidate')
        for i, vector in zip(result['mol_id'], result['spec']):
            if len(vector) != 1000 or not np.isfinite(vector).all() or not (vector >= 0).all() or vector.sum() <= 0:
                raise ValueError('Invalid author spectrum prediction')
            out[group[int(i)]['id']] = [[int(j), float(vector[j])] for j in np.flatnonzero(vector)]
    if len(out) != len(rows):
        raise ValueError('Repeated MassFormer request identifier')
    response.write_text(json.dumps(dict(spectra=out, metadata=metadata), allow_nan=False) + '\n')


def copy_author_wheel(inputs, wheels, toolchain_ref, toolchain_pin, releases):
    slug = toolchain_ref.split('/')[1]
    seal_path, = {p.resolve() for p in inputs.rglob(TOOLCHAIN_SEAL) if slug in p.parts}
    if file_record(seal_path)['sha256'] != toolchain_pin:
        raise ValueError('Author compiler environment did not match the exact sealed probe')
    seal = json.loads(seal_path.read_bytes())
    expected_distance = [[0, 1, 2], [1, 0, 1], [2, 1, 0]]
    if (seal['status'] != 'verified' or seal['author'] != AUTHOR or seal['held_inputs'] != 0
            or seal['competition_submission'] is not False
            or any(seal['files'][name] != releases[name] for name in ('python.tgz', 'source.tgz'))
            or not any(row.get('matrices') == [expected_distance, expected_distance] for row in seal['trials'])):
        raise ValueError('Author wheel lacks the pinned two-extension runtime proof')
    info = seal['built_wheel']
    name = info['name']
    if Path(name).name != name or not name.startswith('massformer-0.3.0-cp38-') or not name.endswith('.whl'):
        raise ValueError('The author wheel does not match the published Python ABI')
    source = seal_path.with_name(name)
    if file_record(source) != {k: info[k] for k in ('sha256', 'bytes')}:
        raise ValueError('The author wheel payload changed')
    shutil.copyfile(source, wheels / name)
    return dict(ref=toolchain_ref, sha256=toolchain_pin, compiler=seal['compiler'], wheel=info)


def stage(out, forward_text, toolchain_ref, toolchain_pin):
    with TemporaryDirectory(prefix='massformer-mona-assets-', dir=out) as temporary:
        root = Path(temporary)
        artifacts, work = root / 'assets', root / 'scratch'
        artifacts.mkdir()
        wheels = artifacts / 'wheels'
        wheels.mkdir()
        releases = {name: download(artifacts / name, *args) for name, args in ASSETS.items()}
        python, source, data, checkpoint, env = prepare_environment(artifacts, work)
        subprocess.run([str(python), '-m', 'ensurepip'], env=env, check=True, timeout=240)
        print('MassFormer public releases are verified', flush=True)
        subprocess.run([str(python), '-m', 'pip', 'wheel', '--wheel-dir', str(wheels), '--extra-index-url', INDICES[0],
                        '--find-links', INDICES[1], '--only-binary=torch,torch-scatter,torch-sparse,dgl,rdkit-pypi,numpy,scipy',
                        '-r', str(source / 'env/requirements-cpu.txt')], env=env, check=True, timeout=1200)
        compiler = None
        if toolchain_pin:
            compiler = copy_author_wheel(Path('/kaggle/input'), wheels, toolchain_ref, toolchain_pin, releases)
        else:
            install_wheels(python, wheels, env)
            subprocess.run([str(python), '-m', 'pip', '-v', 'wheel', '--no-index', '--no-deps', '--no-build-isolation',
                            '--wheel-dir', str(wheels), str(source)], env=env, check=True, timeout=400)
        install_wheels(python, wheels, env)
        entry = artifacts / FORWARD_FILE
        entry.write_text(forward_text)
        request, response = work / 'smoke-request.json', work / 'smoke-response.json'
        molecules = ('CC(=O)NC1=CC=CC=C1', 'Oc1ccccc1')
        request.write_text(json.dumps([dict(id=f'{i}-{j}', smiles=smiles, adduct=ion, nce=40)
                                       for i, smiles in enumerate(molecules) for j, ion in enumerate(ADDUCTS)]))
        subprocess.run([str(python), str(entry), str(source), str(data), str(checkpoint), str(request), str(response)],
                       cwd=source, env=env, check=True, timeout=900)
        result = json.loads(response.read_text())
        spectra = result['spectra']
        if set(spectra) != {'0-0', '0-1', '1-0', '1-1'} or len({json.dumps(v) for v in spectra.values()}) != 4:
            raise ValueError('Author CPU smoke failed to distinguish the two adducts and molecules')
        info = dict(status='verified', models_trained=0, competition_submission=False, input_data=False,
                    record=RECORD, source_commit=AUTHOR, software_license='BSD-2-Clause', artifact_license='CC-BY-4.0',
                    files=releases, wheels={p.name: file_record(p) for p in wheels.glob('*.whl')},
                    forward=file_record(entry), demo=result['metadata'], smoke_peaks={k: len(v) for k, v in spectra.items()},
                    toolchain=compiler,
                    scope='Author MoNA-only demo spectrum head. Publisher InChIKey split; downstream exposure is unaudited.')
        for path in artifacts.iterdir():
            path.replace(out / path.name)
        (out / SEAL).write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')
    print(json.dumps(info['demo']), flush=True)


def build(out, toolchain_pin=None, toolchain_ref=None):
    if ((toolchain_pin is not None or toolchain_ref is not None)
            and (not re.fullmatch('[a-f0-9]{64}', toolchain_pin or '')
                 or not re.fullmatch(rf'jiyujia/{TOOLCHAIN_SLUG}/[1-9][0-9]*', toolchain_ref or ''))):
        raise ValueError('Use the exact verified toolchain manifest SHA256')
    names = ('AUTHOR', 'RECORD', 'ASSETS', 'INDICES', 'ADDUCTS', 'FORWARD_FILE', 'SEAL', 'TOOLCHAIN_SEAL')
    forward = '\n'.join((
        'import json, sys\nfrom pathlib import Path',
        '\n'.join(f'{name} = {globals()[name]!r}' for name in ('AUTHOR', 'RECORD', 'ADDUCTS')),
        getsource(run_author_forward), 'run_author_forward(*map(Path, sys.argv[1:]))\n',
    ))
    runtime = '\n\n'.join((
        'import gzip, json, os, shutil, subprocess, tarfile\nfrom hashlib import file_digest, md5, sha256\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory\nfrom urllib.request import Request, urlopen',
        '\n'.join(f'{name}={globals()[name]!r}' for name in names),
        *(getsource(fn) for fn in (file_record, download, extract, prepare_environment, install_wheels, copy_author_wheel, stage)),
        f'stage(Path("/kaggle/working"), {forward!r}, {toolchain_ref!r}, {toolchain_pin!r})\n',
    ))
    compile(forward, FORWARD_FILE, 'exec')
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, dataset_sources=[], competition_sources=[],
                kernel_sources=[toolchain_ref] if toolchain_ref else [], docker_image=IMAGE)
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/4', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), seal=SEAL)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--toolchain-pin')
    cli.add_argument('--toolchain-ref')
    print(json.dumps(build(**vars(cli.parse_args()))))
