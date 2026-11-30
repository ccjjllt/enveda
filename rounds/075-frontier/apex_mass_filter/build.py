"""Build the sealed identification and independent score notebooks against two measured libraries."""
import argparse
import ast
import base64
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
import textwrap
import zlib

HERE=Path(__file__).resolve().parent
spec=spec_from_file_location('vpack',HERE.parent/'virtual_np/build.py')
helper=module_from_spec(spec);spec.loader.exec_module(helper)
SLUG='enveda-075-apex-legal-library-match'
PUBLIC_CELL_SHA='858927ae71dc42fe642097ac0a1709ad9340e4fcb19c1d557932fb8532ebee78'
LABEL_SHA='ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'
E180='jiyujia/enveda-075-e180-full-blind-input/1'
EBASE='jiyujia/enveda-075-first-formula-baseline-e180/2'
NP='jiyujia/enveda-075-np-recall-base/2'
RESERVE='jiyujia/enveda-075b-e180-d3-reserve-panel/1'
COMPACT='aryanawasthiteykik/casmi26-e180-not-in-train/2'
COMP='enveda-CASMI26-molecule-id-mass-spectra'
WHEEL='metric/rdkit-2026-3-3-wheel'


def build(source,labels,out,np_queries,np_native,score=False,version=1):
    import pyarrow.parquet as pq
    data=labels.read_bytes()
    if sha256(data).hexdigest()!=LABEL_SHA:raise ValueError('NP60 does not match the sealed label panel')
    body=''.join(json.loads(source.read_bytes())['cells'][15]['source'])
    if sha256(body.encode()).hexdigest()!=PUBLIC_CELL_SHA:raise ValueError('Expected frozen Koushik APEX cell')
    intro="import sys, subprocess, hashlib, json, base64, zlib\nfrom pathlib import Path\ninputs=Path('/kaggle/input')\n"+helper.METRIC_BOOTSTRAP
    if not score:
        # Recover the exact reference matching routine and mass shifts from the released source cell.
        fn=next(n for n in ast.walk(ast.parse(body)) if isinstance(n,ast.FunctionDef) and n.name=='calc_cosine')
        cosine=textwrap.dedent('\n'.join(body.splitlines()[fn.lineno-1:fn.end_lineno]))
        shifts=next(ast.get_source_segment(body,n.value) for n in ast.walk(ast.parse(body)) if isinstance(n,ast.Assign)
                    and any(isinstance(k,ast.Name) and k.id=='_ADD' for k in n.targets))
        q=np_queries.read_bytes();native=np_native.read_bytes()
        if sha256(q).hexdigest()!='2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4' or sha256(native).hexdigest()!='70b478a2ede1d92ea73df15c17ba526e7ad40bb8c4c637b14b476b78c32ee145':
            raise ValueError('NP60 measured spectra or archived library maximum differs')
        library={k:v['library_max'] for k,v in json.loads(native).items()}
        intro+=f"\nNP_LIBRARY={library!r}\nPath('/tmp/apex_np60_measured.parquet').write_bytes(zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(q,9)).decode()!r})))\n"
        origin={r['molecule_id']:r['source'] for r in pq.read_table(labels,columns=['molecule_id','source']).to_pylist()}
        intro+=f"\nPUBLIC_CELL_SHA={PUBLIC_CELL_SHA!r}\n_ADD={shifts}\nNP_SOURCES={origin!r}\n"+cosine+'\n'
        code=intro+(HERE/'blind.py').read_text()
        name=SLUG
        refs=[E180,EBASE]
        datasets=[WHEEL,'taeyangg4/casmi26-extlib-gnps-full/1','samartalwar/casmi-2026-spectral-library-massbankharmonized/1']
    else:
        scorer=(HERE.parent/'pipeline_candidates/first_formula/score_blind_pair.py').read_text()
        prefix=scorer[:scorer.index('def candidate_key_function')]
        intro+=prefix+f"\nNP_LABELS=zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(data,9)).decode()!r}))\n"
        code=intro+(HERE/'score.py').read_text()
        name=SLUG+'-score'
        refs=[f'jiyujia/{SLUG}/{version}',E180,RESERVE,EBASE]
        datasets=[WHEEL,COMPACT]
    compile(code,name,'exec')
    opts=dict(id='jiyujia/'+name,title=name,code_file='run.py',language='python',kernel_type='script',is_private=True,
              enable_internet=False,enable_gpu=False,docker_image=helper.IMAGE,kernel_sources=refs,dataset_sources=datasets,
              competition_sources=[COMP])
    out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(code)
    (out/'kernel-metadata.json').write_text(json.dumps(opts,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('source','labels','out'):cli.add_argument('--'+name,required=True,type=Path)
    cli.add_argument('--np-queries',type=Path,required=True)
    cli.add_argument('--np-native',type=Path,required=True)
    cli.add_argument('--score',action='store_true')
    cli.add_argument('--version',type=int,default=1)
    build(**vars(cli.parse_args()))
