"""Extract exact C32 fit functions and package the public-only frozen-fit CPU worker."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG='enveda-075-e180-c32-public-fit'
IMAGE='gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'


def build(cell,out):
    body=cell.read_bytes()
    assert sha256(body).hexdigest()=='90af83b179e38273c2a3e7f6bd6719f3dabc062404f87c06b09664926f5a519e'
    files=next(ast.literal_eval(n.value) for n in ast.parse(body).body if isinstance(n,ast.Assign) and n.targets[0].id=='ENG_FILES')
    engine,pv=files['casmi_engine.py'],files['pv.py']
    assert sha256(engine.encode()).hexdigest()=='e461349b37f5097fa2c2e52cedc0716e6fa26567513bab0bb3841cc37e1d5b4f'
    relevant={'RANK','_hgb','fit_rankers','fit_pv_rankers'}
    nodes=[ast.get_source_segment(engine,n) for n in ast.parse(engine).body if getattr(n,'name',None) in relevant]
    assert len(nodes)==4
    cfg=next(n for n in ast.parse(pv).body if getattr(n,'name',None)=='CFG')
    public_fit='import numpy as np\nlog=print\n'+ast.get_source_segment(pv,cfg)+'\n'+'\n\n'.join(nodes)
    payload={n:COMMON['pack'](raw) for n,raw in [('public_fit.py',public_fit.encode()),('worker.py',(HERE/'curate_rankers.py').read_bytes())]}
    code=f'''import base64,hashlib,sys,tempfile,zlib
from pathlib import Path
with tempfile.TemporaryDirectory(prefix='c32-fits-') as tmp:
    for name,(encoded,expected) in {payload!r}.items():
        raw=zlib.decompress(base64.b64decode(encoded))
        assert hashlib.sha256(raw).hexdigest()==expected
        (Path(tmp)/name).write_bytes(raw)
    sys.path.insert(0,tmp)
    from worker import main
    main()
'''
    compile(code,SLUG,'exec');out.mkdir(parents=True,exist_ok=True);(out/'run.py').write_text(code)
    metadata=dict(id='jiyujia/'+SLUG,title=SLUG,code_file='run.py',language='python',kernel_type='script',is_private=True,
                  enable_gpu=False,enable_internet=False,docker_image=IMAGE,dataset_sources=['dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9',
                  'prvsiyan/casmi26-ranker-features/7','megayak/casmi26-simulated-ranker-rows/4'],competition_sources=[],kernel_sources=[])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--cell',type=Path,required=True);cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args();build(args.cell,args.out)
