"""Package the blind candidate-window experiment and its independent Kaggle scorer."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
COMMON = run_path(str(FRONTIER / 'virtual_np/build.py'))
BASE = 'jiyujia/enveda-075-np-recall-reseal/2'
BLIND = 'enveda-075-fp-partitions-np60'
SCORE = 'enveda-075-fp-partitions-score'
LABEL = 'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'


def build(stage, out, labels=None, seal_sha=None, blind_version=1):
    files = {'evaluate.py': FRONTIER / 'virtual_np/evaluate.py',
             'retrieval_pilot_score.py': FRONTIER / 'four_arm/retrieval_pilot_score.py'}
    inputs = [BASE]
    datasets = [COMMON['WHEEL']]
    if stage == 'blind':
        slug = BLIND
        files.update({'blind.py': HERE / 'blind.py', 'relist_unseen.py': FRONTIER / 'virtual_np/relist_unseen.py'})
        datasets.append(COMMON['ASSETS'])
        inputs.extend(['jiyujia/enveda-075-np-virtual-window-full-main-fpnet-a/1',
                       'jiyujia/enveda-075-full-main-unseen/1'])
        runner = 'from blind import blind\n    blind()'
    else:
        if not seal_sha or not re.fullmatch(r'[0-9a-f]{64}', seal_sha) or blind_version < 1:
            raise ValueError('Score the exact version and SHA of a sealed blind run')
        if labels is None or sha256(labels.read_bytes()).hexdigest() != LABEL:
            raise ValueError('Expected the frozen NP60 labels')
        slug = SCORE
        files.update({'score.py': HERE / 'score.py', 'labels.parquet': labels})
        inputs.append(f'jiyujia/{BLIND}/{blind_version}')
        runner = f"""from score import score
    blind_manifest, = (p for p in inputs.rglob('partition_blind.json') if {BLIND!r} in p.parts)
    baseline_zip, = (p for p in inputs.rglob('baseline.zip') if {BASE.split('/')[1]!r} in p.parts)
    score(blind_manifest.parent, work/'labels.parquet', baseline_zip, Path('/kaggle/working'), seal_sha={seal_sha!r})"""
    payload = {}
    for name, path in files.items():
        raw = path.read_bytes()
        if name.endswith('.py'):
            compile(raw, name, 'exec')
        payload[name] = COMMON['pack'](raw)
    program = f'''
import base64, sys, subprocess, zlib
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
inputs = Path('/kaggle/input')
{COMMON['METRIC_BOOTSTRAP']}
with TemporaryDirectory() as folder:
    work = Path(folder)
    for name, (blob, digest) in {payload!r}.items():
        content = zlib.decompress(base64.b64decode(blob))
        if sha256(content).hexdigest() != digest:
            raise ValueError(name)
        (work/name).write_bytes(content)
    sys.path.insert(0, folder)
    {runner}
'''
    compile(program, slug, 'exec')
    out.mkdir(exist_ok=True, parents=True)
    (out / 'run.py').write_text(program)
    meta = dict(id='jiyujia/' + slug, title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=COMMON['IMAGE'],
                dataset_sources=datasets, kernel_sources=inputs, competition_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--seal-sha')
    parser.add_argument('--blind-version', type=int, default=1)
    build(**vars(parser.parse_args()))
