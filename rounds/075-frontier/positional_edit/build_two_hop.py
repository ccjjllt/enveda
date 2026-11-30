"""Build a Kaggle CPU-only diagnostic from the original one-edit operator."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
COMMON = run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG = 'enveda-075-isomer-two-hop-diagnostic'
ORIGINAL = '0957aa312c25c8a3ec021d4e5a5f3cfef6ef188398c39a2e61b2283ad04a1e82'
NP_LABELS = 'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'


def build(original, labels, out):
    raw, gold = original.read_bytes(), labels.read_bytes()
    if sha256(raw).hexdigest() != ORIGINAL or sha256(gold).hexdigest() != NP_LABELS:
        raise ValueError('Use the archived exact-reach v1 operator and original NP60 labels')
    source = raw.decode()
    functions = [ast.get_source_segment(source, node) for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name in ('prepare_seed','edit_products')]
    if len(functions) != 2:
        raise ValueError('Missing original edit functions')
    library = ('from itertools import combinations\nfrom rdkit import Chem\n'
               'from rdkit.Chem.rdMolDescriptors import CalcMolFormula\n'
               'BondTypes = (None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)\n'
               + '\n\n'.join(functions))
    files = {'historical_edits.py': library.encode(), 'labels.parquet': gold,
             'edit.py': (HERE/'edit.py').read_bytes(), 'two_hop.py': (HERE/'two_hop.py').read_bytes()}
    for name, data in files.items():
        if name.endswith('.py'):
            compile(data, name, 'exec')
    payload = {k: COMMON['pack'](v) for k,v in files.items()}
    code = f'''
import base64, sys, subprocess, tempfile, zlib
from hashlib import sha256
from pathlib import Path
inputs = Path('/kaggle/input')
{COMMON['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    for name,(blob,expected) in {payload!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=expected:
            raise ValueError(name)
        (root/name).write_bytes(data)
    sys.path.insert(0,temp)
    from two_hop import run
    run(root/'labels.parquet')
'''
    compile(code, SLUG, 'exec')
    out.mkdir(exist_ok=True, parents=True)
    (out/'diagnose.py').write_text(code)
    metadata = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='diagnose.py', language='python',
                    kernel_type='script', enable_gpu=False, enable_internet=False, is_private=True,
                    dataset_sources=[COMMON['WHEEL']], competition_sources=[], docker_image=COMMON['IMAGE'],
                    kernel_sources=['jiyujia/enveda-075-final-native-top5/1',
                                    'jiyujia/enveda-075b-massbank-pipeline/1',
                                    'jiyujia/enveda-075b-external-massbank-202611/1'])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('original','labels','out'):
        ap.add_argument('--'+name, type=Path, required=True)
    build(**vars(ap.parse_args()))
