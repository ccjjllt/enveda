"""Package a CPU-only reference audit without attaching the competition or evaluation targets."""
import argparse
import ast
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
COMMON = run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG = 'enveda-075-direct-reference-delta'


def build(out, owner):
    curator = (HERE.parent/'e180_holdout/curate.py').read_text()
    reuse = ('normalize', 'near_peaks', 'near_duplicate')
    matches = [ast.get_source_segment(curator, node) for node in ast.parse(curator).body
               if isinstance(node, ast.FunctionDef) and node.name in reuse]
    if len(matches) != len(reuse):
        raise ValueError('The existing spectral copy checks could not be packaged')
    cosine = 'import numpy as np\n\n'+'\n\n'.join(matches)+'\n'
    files = {
        'c39_request_cache.py': (HERE.parent/'virtual_np/c39_request_cache.py').read_bytes(),
        'cosine.py': cosine.encode(),
    }
    payload = {name: COMMON['pack'](raw) for name,raw in files.items()}
    header = """import base64, json, subprocess, sys, tempfile, zlib
from hashlib import sha256
from pathlib import Path
inputs = Path('/kaggle/input')
""" + COMMON['METRIC_BOOTSTRAP']
    prepare = f"""
modules_dir = tempfile.TemporaryDirectory(prefix='reference-delta-')
modules = Path(modules_dir.name)
for name, (blob, recorded) in {payload!r}.items():
    content = zlib.decompress(base64.b64decode(blob))
    if sha256(content).hexdigest() != recorded:
        raise ValueError(f'Changed module: {{name}}')
    (modules/name).write_bytes(content)
sys.path.insert(0, modules_dir.name)

"""
    program = header + prepare + (HERE/'audit.py').read_text() + "\nrun(Path('/kaggle/working'))\n"
    compile(program, SLUG, 'exec')
    meta = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', kernel_type='script', language='python',
                is_private=True, enable_gpu=False, enable_internet=True, docker_image=COMMON['IMAGE'],
                dataset_sources=[COMMON['WHEEL'], COMMON['ASSETS']+'/9',
                                 'dmitriigluzdov/casmi26-natural-product-panel-benchmark/10',
                                 'taeyangg4/casmi26-extlib-gnps-full/1',
                                 'samartalwar/casmi-2026-spectral-library-massbankharmonized/1'],
                competition_sources=[], kernel_sources=[])
    out.mkdir(parents=True, exist_ok=True)
    (out/'run.py').write_text(program)
    (out/'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', choices=('jiyujia', 'zhuating', 'qingyu1232'), default='jiyujia')
    args = parser.parse_args()
    build(args.out, args.owner)
