"""Pin both public AXV sources and the separate Koushik native VT scorer; package CPU replay or scoring."""
import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import zlib

HERE=Path(__file__).resolve().parent
VT=run_path(str(HERE.parent/'vt_fill/build.py'));H=VT['H'];CONFIG=VT['CONFIG'];BASE='enveda-075-vt-axv-'
PINS={'casmi26-v167-kmax1':('b5c39bac85b05b8ebd8f5eeadc4ae8b17f7a04689396361f55e9a253e69c23fd',41,42),
      'casmi26-v168-kmax1-npf':('fdc8b56f50cd5d29691e3ad2e529d9f3350574a68b581fdd15bf034f488ddfc6',42,43)}


def source_code(folder):
    sets=[]
    for slug,(expected,a,v) in PINS.items():
        raw=(folder/(slug+'.ipynb')).read_bytes();assert sha256(raw).hexdigest()==expected
        book=json.loads(raw);func,driver,prior=(''.join(book['cells'][i]['source']) for i in (a,v,33));sets.append((func,driver,prior))
    assert sets[0]==sets[1]
    func,driver,prior=sets[0]
    assert '_axv_merge(vt_core.merge, mid, L, d, _VT_RULE, not is_rerun)' in driver and "_AXV_MODE = 'gate'" in func
    module=prior[:prior.index('def ap_rerank(')]+func[:func.index('assert all(k in globals()')]
    files=next(ast.literal_eval(n.value) for n in ast.parse(driver).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='_VT_FILES')
    source=base64.b64decode(files['vt_core.py']).decode();fn=next(n for n in ast.parse(source).body if getattr(n,'name',None)=='merge')
    revised=(ast.get_source_segment(source,fn)+'\n').encode();assert sha256(revised).hexdigest()=='4b36d870f1bb4c30c55da30a69e09932ac7d105f3eddade7e0c185c7a1558ef3'
    compile(module,'author_axv.py','exec');return {'author_axv.py':module.encode(),'revised_merge.py':revised}


NATIVE_SHA={'np60':'0ed9f23c03e5721dd914628b00e8c6ba588e523f4b92701494d346a249e7183c','mb110':'f6aac4399b3bfe3f9f517adede9ae380b53c57241ae7b87659bbe7748eea0713','class1':'ebe7bd105fa8b2be5102d9ec58701ffbd44afbda0ae6145b9c2b2e9fbd68fd49'}

def load_mask(panel,cohort):
    if sha256(panel.read_bytes()).hexdigest()!=NATIVE_SHA[cohort]:raise ValueError('Reference mask source differs from the actual native notebook')
    setup=''.join(json.loads(panel.read_bytes())['cells'][1]['source'])
    blobs=next(ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='_four_blobs')
    files={}
    for name in ('mask.json','four_reference_mask.py','test.parquet'):
        encoded,h=blobs[name];raw=zlib.decompress(base64.b85decode(encoded));assert sha256(raw).hexdigest()==h
        if name=='four_reference_mask.py':
            old=b"PANEL = Path('/tmp/four_arm_comp')";assert raw.count(old)==1;raw=raw.replace(old,b'PANEL = Path(__file__).parent')
        files[name]=raw
    return files


def build(args):
    c=args.cohort;owner,native,folder,query_sha,label_sha=CONFIG[c];stem=BASE+c
    if c=='class1':owner='jiyujia'
    files={};prefix='';datasets=[H['WHEEL']];comp=[]
    if args.stage=='replay':
        slug=stem;files=source_code(args.authors);files['public_merge.py']=VT['auth_merge'](args.koushik)
        files['vt_controls.py']=(HERE.parent/'vt_fill/replay.py').read_bytes().replace(b'from author_merge import merge',b'from public_merge import merge')
        files['replay.py']=(HERE/'replay.py').read_bytes();parents=[f'{owner}/{native}/{args.version}'];comp=[VT['COMP']]
        if c=='smoke':
            parents+=['jiyujia/enveda-075-vt-fill-smoke/1']
            prefix="p,=(p for p in inputs.rglob('test.parquet') if 'enveda-casmi26-molecule-id-mass-spectra' in [s.lower() for s in p.parts]);(tmp/'test.parquet').symlink_to(p)\n    "
        else:
            if not args.seal_sha or len(args.seal_sha)!=64:raise ValueError('Supply the genuine AXV smoke control seal')
            files.update(load_mask(args.native,c));assert sha256(files['test.parquet']).hexdigest()==query_sha
            datasets+=['dmitriigluzdov/casmi26-natural-product-panel-benchmark/10']
        invoke=prefix+f'from replay import run\n    run({c!r},tmp,out,{native!r},{query_sha!r},{parents[0]!r},{args.seal_sha!r})'
    else:
        assert c!='smoke' and args.seal_sha and len(args.seal_sha)==64
        slug=stem+'-score';parents=[f'{owner}/{stem}/{args.version}'];p=Path(folder)/'private'/'score_labels.parquet'
        if not p.is_file():p=p.with_name('labels.parquet')
        files['labels.parquet']=p.read_bytes();assert sha256(files['labels.parquet']).hexdigest()==label_sha
        files['score.py']=(HERE/'score.py').read_bytes();files['c39_request_cache.py']=(HERE.parent/'virtual_np/c39_request_cache.py').read_bytes()
        invoke=f'from score import grade\n    grade(tmp,out,{c!r},{stem!r},{args.seal_sha!r},{label_sha!r})'
    data={n:H['pack'](b) for n,b in files.items()}
    code=f'''import base64,hashlib,subprocess,sys,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{H['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='vt-axv-') as directory:
    tmp=Path(directory)
    for n,(encoded,expected) in {data!r}.items():
        raw=zlib.decompress(base64.b64decode(encoded));assert hashlib.sha256(raw).hexdigest()==expected
        (tmp/n).write_bytes(raw)
    sys.path.insert(0,directory)
    {invoke}
'''
    compile(code,slug,'exec');args.out.mkdir(parents=True,exist_ok=True);(args.out/'run.py').write_text(code)
    meta=dict(id=owner+'/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_internet=False,
              docker_image='gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf',kernel_sources=parents,dataset_sources=datasets,competition_sources=comp)
    (args.out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=['replay','score']);cli.add_argument('cohort',choices=CONFIG);cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--authors',type=Path,default=Path('/private/tmp/enveda-axv-sources'));cli.add_argument('--koushik',type=Path,default=Path('/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb'));cli.add_argument('--native',type=Path);cli.add_argument('--version',type=int,default=1);cli.add_argument('--seal-sha');build(cli.parse_args())
