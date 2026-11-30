"""Package the original VT merge replay or its separately sealed evaluation on Kaggle CPU."""
import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
H=run_path(str(HERE.parent/'virtual_np/build.py'))
COMP='enveda-CASMI26-molecule-id-mass-spectra'
AUTHOR='461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e'
MERGE='258dd3e3a3cff3507ee83af23d4bca0f80756dbf65dc5a8e0bd3ef22ce3f534d'
CONFIG={
    'smoke':('jiyujia','enveda-0511-koushik-smoke',None,'2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0',None),
    'np60':('jiyujia','enveda-075-0511-np60-native-top5','/private/tmp/enveda-075-retrieval-pilot-panel',
            '2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4','ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'),
    'mb110':('ccjjllt','enveda-075-0511-mb110-native-top5','/private/tmp/enveda-koushik-mb110-blind-staging',
             '626d355e2c682172f9e49d5e0d6bc1153f56a10a3fef593c8de7919a20dfb7b0','dd3d755feb675e485acd8c61cf56e0683c65a50b696a9d891a0438ff6903472a'),
    'class1':('jiyujia','enveda-075-0511-class1-native-top5','/private/tmp/enveda-koushik-class1-blind-staging',
              'aef188a4c89e5c0ec4dea361f793557edd51950fdbbbf33823b727fc5429f09c','ded91fc71d012829020ca30b61f4d741eeea1ef615560f749088fd58bee3b083')}
PREFIX='enveda-075-vt-fill-'


def auth_merge(path):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=AUTHOR:raise ValueError('Expected Koushik original published v1')
    cell=''.join(json.loads(raw)['cells'][23]['source'])
    bundle=next(n for n in ast.parse(cell).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_VT_FILES' for t in n.targets))
    source=base64.b64decode(ast.literal_eval(bundle.value)['vt_core.py']).decode()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='merge')
    body=('\n'.join(source.splitlines()[node.lineno-1:node.end_lineno])+'\n').encode()
    if sha256(body).hexdigest()!=MERGE:raise ValueError('Published merge implementation changed')
    return body


def build(args):
    c=args.cohort;owner,src,folder,query_sha,label_sha=CONFIG[c]
    files={};blind=PREFIX+c
    if args.stage=='replay':
        if c!='smoke' and (not args.seal_sha or len(args.seal_sha)!=64):raise ValueError('Need the successful twelve-query smoke seal')
        script=blind;files['replay.py']=(HERE/'replay.py').read_bytes()
        files['author_merge.py']=auth_merge(args.author)
        sources=[f'{owner}/{src}/{args.version}'];comp=[COMP] if c=='smoke' else [];datasets=[];bootstrap=''
        if folder:
            raw=(Path(folder)/'blind/test.parquet').read_bytes()
            if sha256(raw).hexdigest()!=query_sha:raise ValueError('Original frozen spectra changed')
            files['query.parquet']=raw
            link=''
        else:
            link=f"""p,=(p for p in inputs.rglob('test.parquet') if {COMP.lower()!r} in [s.lower() for s in p.parts])
    (tmp/'query.parquet').symlink_to(p)
    """
        call=link+f'from replay import replay\n    replay(tmp,out,{c!r},{src!r},{sources[0]!r},{query_sha!r},{args.seal_sha!r})'
    else:
        if c=='smoke' or not args.seal_sha or len(args.seal_sha)!=64:raise ValueError('Need a sealed validation ranking')
        script=blind+'-score';sources=[f'{owner}/{blind}/{args.version}'];comp=[];datasets=[H['WHEEL']];bootstrap=H['METRIC_BOOTSTRAP']
        lp=Path(folder)/'private'/('labels.parquet' if c=='np60' else 'score_labels.parquet')
        raw=lp.read_bytes()
        if sha256(raw).hexdigest()!=label_sha:raise ValueError('Frozen labels changed')
        files.update({'labels.parquet':raw,'score.py':(HERE/'score.py').read_bytes(),
                      'c39_request_cache.py':(HERE.parent/'virtual_np/c39_request_cache.py').read_bytes()})
        call=f'from score import grade\n    grade(tmp,out,{c!r},{blind!r},{args.seal_sha!r},{label_sha!r})'
    packed={n:H['pack'](raw) for n,raw in files.items()}
    code=f"""import base64,hashlib,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{bootstrap}
with tempfile.TemporaryDirectory(prefix='vt-fill-') as d:
    tmp=Path(d)
    for n,(b,expected) in {packed!r}.items():
        data=zlib.decompress(base64.b64decode(b))
        if hashlib.sha256(data).hexdigest()!=expected:raise ValueError(n)
        (tmp/n).write_bytes(data)
    sys.path.insert(0,d)
    {call}
"""
    compile(code,script,'exec');args.out.mkdir(exist_ok=True,parents=True);(args.out/'run.py').write_text(code)
    meta=dict(id=owner+'/'+script,title=script,code_file='run.py',language='python',kernel_type='script',is_private=True,
              enable_gpu=False,enable_internet=False,docker_image=H['IMAGE'],competition_sources=comp,kernel_sources=sources,dataset_sources=datasets)
    (args.out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('replay','score'));cli.add_argument('cohort',choices=CONFIG)
    cli.add_argument('--author',type=Path,default=Path('/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb'))
    cli.add_argument('--seal-sha');cli.add_argument('--version',type=int,default=1);cli.add_argument('--out',type=Path,required=True);build(cli.parse_args())
