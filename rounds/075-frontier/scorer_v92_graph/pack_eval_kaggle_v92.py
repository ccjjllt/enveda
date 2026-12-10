"""Package the five-panel GraphSpec review against a pinned Kaggle checkpoint."""

from __future__ import annotations

import argparse
import base64
import json
import sys
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SOV_DIR = HERE.parent / 'sovereign_v92'
sys.path.insert(0, str(SOV_DIR))
from run_phase6a_5panel_cpu import build as build_reference


RUNNER = '''
import base64
import os
import subprocess
import sys
import zlib
from pathlib import Path

INPUT = Path('/kaggle/input')
SRC = Path('/tmp/enveda_graph_eval')
OUT = Path('/kaggle/working/v92_eval5_report.json')
try:
    from rdkit import rdBase
    version = rdBase.rdkitVersion
except ImportError:
    version = None
if version != '2026.03.3':
    if os.environ.get('ENVEDA_GRAPH_EVAL_RDKIT_READY'):
        raise RuntimeError(f'Expected RDKit 2026.03.3, got {version}')
    wheel = next(INPUT.rglob(f'rdkit-2026.3.3-cp{sys.version_info.major}{sys.version_info.minor}-*.whl'))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
    os.environ['ENVEDA_GRAPH_EVAL_RDKIT_READY'] = '1'
    os.execv(sys.executable, [sys.executable, __file__])

import torch
torch.set_num_threads(4)
for relative, encoded in MODULES.items():
    path = SRC / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zlib.decompress(base64.b64decode(encoded)))
ckpt = sorted(p for p in INPUT.rglob('best_validation_model.pt') if TRAINER_SLUG in p.parts)
if len(ckpt) != 1:
    raise FileNotFoundError(f'Expected one checkpoint from {TRAINER_SLUG}, got {ckpt}')
entry = SRC / 'scorer_v92_graph' / 'eval_5panel_v92.py'
subprocess.run([sys.executable, str(entry), '--bundle', str(ckpt[0].parent), '--eval-root', str(INPUT),
                '--out', str(OUT), '--device', DEVICE], check=True)
'''


def build(out: Path, owner: str, trainer: str, device: str):
    parts = trainer.split('/')
    if len(parts) != 3 or not parts[-1].isdigit():
        raise ValueError('Use a pinned trainer reference owner/slug/version')
    sources = [HERE / 'eval_5panel_v92.py', *(SOV_DIR / name for name in (
        'h1n1_shortlist.py', 'sdr_disagreement.py', 'vt_analog_agree.py', 'xfm_bayes_post.py'))]
    modules = {str(p.relative_to(HERE.parent)): base64.b64encode(zlib.compress(p.read_bytes(), 9)).decode()
               for p in sources}
    entry = f'MODULES = {modules!r}\nTRAINER_SLUG = {parts[1]!r}\nDEVICE = {device!r}\n' + RUNNER
    compile(entry, 'graphspec-eval', 'exec')
    with TemporaryDirectory() as temp:
        build_reference(Path(temp))
        metadata = json.loads((Path(temp) / 'kernel-metadata.json').read_text())
    metadata['dataset_sources'] = [ref for ref in metadata['dataset_sources']
                                   if ref.split('/')[1] in {'rdkit-2026-3-3-wheel', 'casmi26-e180-not-in-train',
                                                          'enveda-075-5panel-postpipe-blind-zhuating',
                                                          'casmi26-attributed-v4g-reproduction-assets',
                                                          'casmi26-pubchem-popularity-prior', 'casmi26-glacier'}]
    metadata['kernel_sources'] = [ref for ref in metadata['kernel_sources'] if not ref.startswith('popwenman/')]
    metadata['kernel_sources'].append(trainer)
    metadata.update(id=f'{owner}/enveda-075-wave8-graphspec-eval5', title='enveda-075-wave8-graphspec-eval5',
                    enable_gpu=device == 'cuda')
    if device == 'cuda':
        metadata.pop('docker_image')
        metadata['machine_shape'] = 'NvidiaTeslaT4'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--trainer', default='zhuating/enveda-075-wave8-graphspec/1')
    parser.add_argument('--owner', default='zhuating')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    build(args.out, args.owner, args.trainer, args.device)
