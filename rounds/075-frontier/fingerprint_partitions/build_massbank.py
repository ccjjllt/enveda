"""Package the MassBank replication with the exact NP60 bit-partition rule."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
VIRTUAL = HERE.parent/'virtual_np'
sys.path.insert(0,str(VIRTUAL))
from build import ASSETS, IMAGE, METRIC_BOOTSTRAP, WHEEL, pack
from build_score import baseline_core

BLIND='enveda-075-fp-partitions-mb110'
SCORER='enveda-075-fp-partitions-mb-score'
QUERY_SHA='74929665fcceed3eb50e38f1bba500f7d208e21f7874c397b94df9071b6e75d5'


def frozen_rule():
    src=(HERE/'blind.py').read_text()
    node,=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='partitions']
    arms,=[n for n in ast.parse(src).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='ARMS']
    return ('from hashlib import sha256\nimport numpy as np\n'+ast.get_source_segment(src,arms)
            +'\n\n'+ast.get_source_segment(src,node)+'\n').encode()


def build(stage, out, published, queries, pubchem=False):
    files={'massbank.py':(HERE/'massbank.py').read_bytes(),'generate.py':(VIRTUAL/'generate.py').read_bytes(),
           'native_score.py':(VIRTUAL/'score.py').read_bytes(),'partition_rule.py':frozen_rule()}
    refs=[]; datasets=[WHEEL]
    if pubchem:
        files['pubchem_transfer.py']=(HERE/'pubchem_transfer.py').read_bytes()
    if pubchem and stage=='blind':
        slug='enveda-075-pc-partitions-mb110'
        refs=['jiyujia/enveda-075b-massbank-pubchem-depth/2','jiyujia/'+BLIND+'/1']
        datasets.append(ASSETS)
    elif stage=='blind':
        slug=BLIND
        files.update({'queries.parquet':queries.read_bytes(),'probe_core2.py':baseline_core(published),
                      'scan_main_window.py':(VIRTUAL/'scan_main_window.py').read_bytes()})
        if sha256(files['queries.parquet']).hexdigest()!=QUERY_SHA:
            raise ValueError('Blind queries differ from original MassBank archive')
        refs.append('jiyujia/enveda-075b-massbank-pipeline/1');datasets.append(ASSETS)
    else:
        slug='enveda-075-pc-partitions-score' if pubchem else SCORER
        parent='enveda-075-pc-partitions-mb110' if pubchem else BLIND
        files['partition_grade.py']=(HERE/'score.py').read_bytes()
        refs=[f'jiyujia/{parent}/1','jiyujia/enveda-075b-external-massbank-202611/1']
    for name,raw in files.items():
        if name.endswith('.py'):
            compile(raw,name,'exec')
    payload={name:pack(value) for name,value in files.items()}
    program=f'''
import base64,os,sys,subprocess,tempfile,zlib
from hashlib import sha256
from pathlib import Path
for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[variable]='1'
inputs=Path('/kaggle/input')
{METRIC_BOOTSTRAP}
with tempfile.TemporaryDirectory() as temp:
    scratch=Path(temp)
    for name,(blob,expected) in {payload!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=expected:raise ValueError(name)
        (scratch/name).write_bytes(raw)
    sys.path.insert(0,temp)
    from {'pubchem_transfer' if pubchem else 'massbank'} import run
    run({stage!r},scratch)
'''
    compile(program,slug,'exec')
    out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(program)
    meta=dict(id=f'jiyujia/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',
              is_private=True,enable_gpu=False,enable_internet=False,kernel_sources=refs,dataset_sources=datasets,
              docker_image=IMAGE,competition_sources=[])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['blind','score'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pubchem',action='store_true')
    p.add_argument('--published',type=Path,default=Path('/private/tmp/enveda-public-0506-pablo-v29/source.ipynb'))
    p.add_argument('--queries',type=Path,default=Path('/private/tmp/enveda-1128-mb110-fr/pipeline_queries.parquet'))
    build(**vars(p.parse_args()))
