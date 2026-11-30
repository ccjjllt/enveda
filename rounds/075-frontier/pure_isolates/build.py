"""Package licensed-author source verification or separate coverage measurement."""
import argparse,ast,hashlib,json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
SRC='enveda-075-whuf0304-isolate-source'
COVER='enveda-075-whuf0304-isolate-coverage'
QUANT='a68d34300d1c5732d87807ab6223a069d645b3a7419a31a3b424bc637157268a'
OLD={'/private/tmp/enveda-075-retrieval-pilot-panel/private/labels.parquet':'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa','/private/tmp/enveda-koushik-mb110-blind-staging/private/score_labels.parquet':'dd3d755feb675e485acd8c61cf56e0683c65a50b696a9d891a0438ff6903472a','/private/tmp/enveda-pilot-dev-202603-labels.parquet':'714dcc189d4660416d7a6d7df16e540d48ae6b1826d29e6541cf33ec9d031b78','/private/tmp/enveda-pilot-dev-multims2-labels.parquet':'307cf03e9a79b93852d08a75e13e63ff9cf35eab9fd48094e62c8dbc563592e4'}
def exact(p,h):
    raw=Path(p).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=h:raise ValueError(str(p)+' checksum differs')
    return raw
def build(args):
    datasets=[];kernels=[];metric=''
    if args.stage=='source':
        slug=SRC;script='source';fn='source';params='tmp,out'
        files={'std_quant.csv':exact(args.quant,QUANT)}
    else:
        import pyarrow.parquet as pq
        demo=args.stage in ('examples','new2026')
        slug={'examples':'enveda-075-nmr-confirmed-pair-coverage','new2026':'enveda-075-new-natural-products-2026'}.get(args.stage,COVER)
        script='coverage';fn='run';params=f'tmp,out,{args.source_sha!r},{demo!r}'
        if not args.source_sha or len(args.source_sha)!=64:raise ValueError('Set the real source seal')
        metric=COMMON['METRIC_BOOTSTRAP']
        datasets=[COMMON['WHEEL'],COMMON['ASSETS'],'dmitriigluzdov/casmi26-natural-product-panel-benchmark/10','dmitriigluzdov/casmi26-pubchem-popularity-prior','ishankarnick/casmi26-vt0/1','nahidhossainredom/casmi26-massspecgym']
        kernels=[] if demo else [f'jiyujia/{SRC}/{args.version}']
        known=set()
        for p,h in OLD.items():
            exact(p,h)
            key='truth_key' if 'truth_key' in pq.read_schema(p).names else 'candidate_id'
            known.update(pq.read_table(p,columns=[key]).column(0).to_pylist())
        names={'generic_mol','generic_scaffold','describe'}
        defs=[n for n in ast.parse((HERE.parent/'e180_holdout/select.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
        head='from collections import Counter\nfrom functools import lru_cache\nfrom rdkit import Chem\nfrom rdkit.Chem.MolStandardize import rdMolStandardize\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\nTAUT=rdMolStandardize.TautomerEnumerator()\n'
        files={'frozen_identity.py':(head+'\n'.join(ast.unparse(n) for n in defs)).encode(),'old_development_keys.json':json.dumps(sorted(known)).encode(),
               'c39_request_cache.py':(HERE.parent/'virtual_np/c39_request_cache.py').read_bytes()}
        if demo:
            manifest=exact(args.examples/'pure_isolate_receipt.json',args.source_sha)
            files['pure_isolate_receipt.json']=manifest
            files['pure_isolate_bindings.json']=exact(args.examples/'pure_isolate_bindings.json',json.loads(manifest)['bindings_sha256'])
    files['isolate_'+script+'.py']=(HERE/(script+'.py')).read_bytes()
    packed={n:COMMON['pack'](raw) for n,raw in files.items()}
    code=f"""import base64,hashlib,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{metric}
with tempfile.TemporaryDirectory(prefix='whuf0304-') as d:
    tmp=Path(d)
    for n,(b,h) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(b))
        if hashlib.sha256(raw).hexdigest()!=h:raise ValueError(n)
        (tmp/n).write_bytes(raw)
    sys.path.insert(0,d)
    from isolate_{script} import {fn}
    {fn}({params})
"""
    args.out.mkdir(exist_ok=True,parents=True);compile(code,slug,'exec');(args.out/'run.py').write_text(code)
    meta=dict(id='jiyujia/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=False,
              enable_internet=args.stage=='source',dataset_sources=datasets,kernel_sources=kernels,competition_sources=[],docker_image=COMMON['IMAGE'])
    (args.out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('source','coverage','examples','new2026'));cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--examples',type=Path,default=Path('/private/tmp/enveda-1128-novel-nmr/examples'))
    cli.add_argument('--quant',type=Path,default=Path('/private/tmp/enveda-1128-novel-nmr/std_quant.csv'));cli.add_argument('--version',type=int,default=1);cli.add_argument('--source-sha');build(cli.parse_args())
