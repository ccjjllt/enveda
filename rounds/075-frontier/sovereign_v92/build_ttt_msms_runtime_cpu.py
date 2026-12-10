"""Assemble an offline TTT-MS/MS CPU runtime and verify real checkpoint decoding."""

import argparse
import hashlib
import json
from pathlib import Path

from build_e217_paired_scan_cpu import pick_functions
from build_ttt_msms_assets_cpu import MODEL_REVISION, RUNNER as ASSETS_RUNNER, SLUG as ASSET_SLUG, SOURCE_COMMIT
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave46-ttt-msms-nplib1-cpu-runtime'
BART_REVISION = 'aadd2ab0ae0c8268c7c9693540e9904811f36177'
BART_PIN = 'c4022c931216afcb778991477332e5312aca8be478027ee3a8bf34b7004c44e2'
LOCK_PIN = '174e246a70665a343fa7ed737ce49a820d42a2269fd96e871847093ffce330fb'
SUPPLEMENTS = ('click==8.2.1', 'importlib-resources==6.5.2', 'matplotlib==3.10.3', 'openpyxl==3.1.5',
               'pybaselines==1.2.0', 'pydantic==2.11.7', 'pydantic-settings==2.9.1')


DECODER = r'''
import json
from pathlib import Path
import sys

import torch
import yaml
from analytical_fm.data.data_utils import read_preprocessors
from analytical_fm.data.datamodules import MultiModalDataCollator
from analytical_fm.modeling.wrapper import HFWrapper
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula


def model_and_preprocessors(assets, bart_dir):
    saved_config, preprocessors = read_preprocessors(assets / 'preprocessor.pkl')
    config = yaml.safe_load((assets / 'config.yaml').read_text())['model']
    config.update(model_name=str(bart_dir), guided_generation=False)
    target = [name for name, item in saved_config.items() if item['target'] and not item.get('alignment')]
    if target != ['Smiles']:
        raise ValueError(f'Unexpected TTT decoder modality: {target}')
    tokenizer = preprocessors[target[0]]
    model = HFWrapper(data_config=saved_config, target_tokenizer=tokenizer, num_steps=100, **config)
    checkpoint_path = assets / 'ttt-nplib1.ckpt'
    metadata = set(torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint_path))
    if metadata - {'pathlib.PosixPath'}:
        raise ValueError(f'Unrecognized published checkpoint metadata: {sorted(metadata)}')
    with torch.serialization.safe_globals([type(Path())]):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.eval(), saved_config, preprocessors, tokenizer, sorted(metadata)


def generate(model, config, preprocessors, tokenizer, rows, beams):
    formula = [row['formula'] for row in rows]
    peaks = [row['peaks'] for row in rows]
    max_formula_tokens = max(len(ids) for ids in preprocessors['Formula'](formula, padding=False)['input_ids']) + 5
    collator = MultiModalDataCollator(preprocessors=preprocessors, data_config=config, model_type='CustomModel',
                                     dataset={}, max_source_length={'Formula': max_formula_tokens}, max_target_length=128)
    tokens, mask = collator.prepare_encoder_input({'Formula': formula, 'MSMS': peaks}, return_tensors='pt')
    with torch.inference_mode():
        generated = model.generate({'encoder_input': tokens, 'encoder_pad_mask': mask}, n_beams=beams)
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
    if len(decoded) != len(rows) * beams or not any(decoded):
        raise ValueError('Unexpected beam count or empty TTT decoder output')
    results = []
    for i, row in enumerate(rows):
        accepted = {}
        for literal in decoded[i * beams:(i + 1) * beams]:
            mol = Chem.MolFromSmiles(literal.replace(' ', ''))
            if mol is not None and mol.GetNumAtoms() and CalcMolFormula(mol) == row['formula']:
                accepted.setdefault(Chem.MolToSmiles(mol), None)
        results.append(dict(id=row['id'], beams=beams, accepted=list(accepted)))
    return results


def main():
    torch.manual_seed(3247)
    torch.set_num_threads(4)
    assets, bart_dir, destination = map(Path, sys.argv[1:])
    model, config, preprocessors, tokenizer, metadata = model_and_preprocessors(assets, bart_dir)
    input_rows = [dict(id='synthetic-interface', formula='C8H8O3',
                       peaks=[[65.0, 14.], [93.0, 30.], [121.0, 100.], [137.0, 41.]])]
    rows = generate(model, config, preprocessors, tokenizer, input_rows, beams=2)
    report = dict(python=sys.version.split()[0], torch=torch.__version__, cpu=True,
                  strict_checkpoint=True, metadata_types=metadata, synthetic=rows)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
'''


RUNNER = r'''
import json
from hashlib import file_digest, sha256
import os
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import Request, urlopen
from zipfile import ZIP_STORED, ZipFile


def identity(path):
    with path.open('rb') as stream:
        return dict(bytes=path.stat().st_size, sha256=file_digest(stream, 'sha256').hexdigest())


def verify(path, pin):
    if identity(path)['sha256'] != pin:
        raise ValueError(f'Expected the recorded SHA-256 for {path.name}')
    return path


def requirements(author):
    lock = verify(author / 'requirements.txt', LOCK_PIN)
    keep = [line.strip() for line in lock.read_text().splitlines() if line.strip()
            and not line.startswith(('#', '-e ', 'torch==', 'nvidia-', 'triton=='))]
    return keep + list(SUPPLEMENTS)


started = monotonic()
out = Path('/kaggle/working')
asset_mount = [p for p in Path('/kaggle/input').rglob('ttt_msms_assets_report.json') if ASSET_SLUG in p.parts]
asset_report, = asset_mount
manifest = json.loads(verify(asset_report, ASSET_PIN).read_bytes())
if manifest['status'] != 'MATERIALIZED' or manifest['source_commit'] != SOURCE_COMMIT or manifest['model_revision'] != MODEL_REVISION:
    raise ValueError('Staged TTT model and source revisions differ from the pinned release')
assets = asset_report.parent
for name, evidence in manifest['files'].items():
    verify(assets / name, evidence['sha256'])

with TemporaryDirectory(prefix='enveda-ttt-msms-') as directory:
    root = Path(directory)
    runtime = out / 'ttt_msms_cp311.tar.gz'
    python_info = download(PYTHON_URL, runtime, PYTHON_SIZE, PYTHON_PIN)
    with tarfile.open(runtime) as archive:
        archive.extractall(root, filter='data')
    python = root / 'python/bin/python3'
    torch_wheel = root / TORCH_WHEEL
    download(TORCH_URL, torch_wheel, TORCH_SIZE, TORCH_PIN)
    with ZipFile(assets / 'ttt_msms_source.zip') as source_zip:
        source_zip.extractall(root)
    author = root / f'MultimodalAnalytical-{SOURCE_COMMIT}'
    bart = root / 'bart-config'
    bart.mkdir()
    bart_info = download(BART_URL, bart / 'config.json', 1716, BART_PIN)
    wheels, site = root / 'wheels', root / 'site'
    wheels.mkdir()
    pip = [str(python), '-m', 'pip', '--isolated']
    env = dict(os.environ, PYTHONNOUSERSITE='1', PIP_DISABLE_PIP_VERSION_CHECK='1', MPLBACKEND='Agg',
               MPLCONFIGDIR=str(root / 'matplotlib'), XDG_CACHE_HOME=str(root / 'cache'),
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    print('[ttt-msms-runtime] resolving authored CPU runtime', flush=True)
    subprocess.run(pip + ['wheel', '--wheel-dir', str(wheels), '--index-url', 'https://pypi.org/simple',
                          *requirements(author), str(torch_wheel)], cwd=root, env=env, check=True, timeout=1100)
    resolved = sorted(wheels.glob('*.whl'))
    if TORCH_WHEEL not in {item.name for item in resolved}:
        raise ValueError('The resolver substituted a different PyTorch build')
    verify(wheels / TORCH_WHEEL, TORCH_PIN)
    subprocess.run(pip + ['install', '--no-deps', '--no-index', '--target', str(site), *map(str, resolved)],
                   cwd=root, env=env, check=True, timeout=600)

    decoder = out / 'ttt_msms_decode.py'
    decoder.write_text(DECODER)
    smoke = root / 'smoke.json'
    env.update(PYTHONPATH=os.pathsep.join((str(site), str(author / 'src'))), HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', TORCH_FORCE_WEIGHTS_ONLY_LOAD='1')
    print('[ttt-msms-runtime] running checked checkpoint with offline model configuration', flush=True)
    subprocess.run([str(python), str(decoder), str(assets), str(bart), str(smoke)],
                   cwd=root, env=env, check=True, timeout=360)

    wheelhouse = out / 'ttt_msms_cpu_wheels.zip'
    with ZipFile(wheelhouse, 'w', ZIP_STORED) as archive:
        for item in resolved:
            archive.write(item, item.name)
    bart_path = out / 'ttt_msms_bart_config.json'
    bart_path.write_bytes((bart / 'config.json').read_bytes())
    result = dict(status='VERIFIED_CPU_DECODE', competition_inputs=False, competition_submission=False,
                  asset_pin=ASSET_PIN, source_commit=SOURCE_COMMIT, model_revision=MODEL_REVISION,
                  python=dict(filename=runtime.name, **python_info), bart=dict(filename=bart_path.name, **bart_info),
                  wheelhouse=dict(filename=wheelhouse.name, **identity(wheelhouse)), wheels={w.name: identity(w) for w in resolved},
                  decoder=dict(filename=decoder.name, **identity(decoder)), smoke=json.loads(smoke.read_bytes()),
                  elapsed_s=round(monotonic() - started, 3))
    manifest_path = out / 'ttt_msms_cpu_runtime_report.json'
    manifest_path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('[ttt-msms-runtime] verified', identity(manifest_path)['sha256'], flush=True)
'''


def build(out, asset_report, python_receipt):
    asset = asset_report.read_bytes()
    cpu = json.loads(python_receipt.read_bytes())
    python = cpu['python']
    wheel = 'torch-2.6.0+cpu-cp311-cp311-linux_x86_64.whl'
    torch = cpu['direct_wheels'][wheel]
    constants = dict(ASSET_SLUG=ASSET_SLUG, ASSET_PIN=hashlib.sha256(asset).hexdigest(), SOURCE_COMMIT=SOURCE_COMMIT,
                     MODEL_REVISION=MODEL_REVISION, LOCK_PIN=LOCK_PIN, SUPPLEMENTS=SUPPLEMENTS, DECODER=DECODER,
                     PYTHON_URL=python['url'], PYTHON_SIZE=python['bytes'], PYTHON_PIN=python['sha256'],
                     TORCH_WHEEL=wheel, TORCH_URL=torch['url'], TORCH_SIZE=torch['bytes'], TORCH_PIN=torch['sha256'],
                     BART_URL=f'https://huggingface.co/facebook/bart-base/resolve/{BART_REVISION}/config.json', BART_PIN=BART_PIN)
    shared = pick_functions(ASSETS_RUNNER, ('download',))
    source = '\n'.join(f'{name} = {value!r}' for name, value in constants.items()) + '\n' + shared + '\n' + RUNNER
    compile(source, SLUG, 'exec')
    compile(DECODER, 'ttt_msms_decode.py', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=[], competition_sources=[], kernel_sources=[f'zhuating/{ASSET_SLUG}/1'])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--asset-report', type=Path, required=True)
    parser.add_argument('--python-receipt', type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.asset_report, args.python_receipt)
