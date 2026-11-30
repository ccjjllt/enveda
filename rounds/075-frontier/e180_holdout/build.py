"""Pack the prospective holdout curator, energy recovery, or prediction-only Kaggle release."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
PREFIX='enveda-075-e180-nonprotonated'
SELECT=PREFIX+'-select'
CE=PREFIX+'-ce'
SIGNED=PREFIX+'-signed-ce'
BLIND=PREFIX+'-blind'
SOURCES={'np60.parquet':('/private/tmp/enveda-075-retrieval-pilot-panel/private/labels.parquet','ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'),
         'massbank101.parquet':('/private/tmp/enveda-pilot-dev-202603-labels.parquet','714dcc189d4660416d7a6d7df16e540d48ae6b1826d29e6541cf33ec9d031b78'),
         'multims2.parquet':('/private/tmp/enveda-pilot-dev-multims2-labels.parquet','307cf03e9a79b93852d08a75e13e63ff9cf35eab9fd48094e62c8dbc563592e4'),
         'casmi17.json':('/private/tmp/enveda-casmi17-panel.json','55ee3adf95981668dda8ccc47305b416750ca02dc08280295690e4ace960b065')}


def build(args):
    files={}
    datasets=[COMMON['WHEEL']]
    if args.stage=='select':
        for name,(path,expected) in SOURCES.items():
            raw=Path(path).read_bytes()
            if sha256(raw).hexdigest()!=expected:raise ValueError('Revision mismatch for '+name)
            files[name]=COMMON['pack'](raw)
        kernel=SELECT
        datasets.extend(['aryanawasthiteykik/casmi26-e180-not-in-train/2','dmitriigluzdov/casmi26-natural-product-panel-benchmark/10'])
        kernels=['jiyujia/enveda-075b-external-massbank-202611/1','jiyujia/enveda-075b-fragnnet-e180-d3-scale/1']
        script='select';invoke='select(tmp,out)'
    elif args.stage=='ce':
        kernel=CE
        if not args.parent_sha:raise ValueError('Supply the sealed selection SHA')
        kernels=[f'jiyujia/{SELECT}/{args.version}']
        datasets.append('royalacecat/casmi26-enveda180-zenodo-ccby4/1')
        script='energy';invoke=f'energy(out,{args.parent_sha!r})'
    elif args.stage=='signed':
        if not args.parent_sha:raise ValueError('Supply the original peak-match seal')
        kernel=SIGNED;kernels=[f'jiyujia/{CE}/{args.version}'];datasets=[]
        script='energy';invoke=f'signed(out,{args.parent_sha!r})'
    else:
        kernel=BLIND
        if not args.parent_sha:raise ValueError('Supply the energy seal SHA')
        kernels=[f'jiyujia/{args.energy_slug}/{args.version}']
        datasets=[]
        script='blind';invoke=f'blind(out,{args.parent_sha!r},{args.energy_slug!r})'
    module='e180_'+script
    files[module+'.py']=COMMON['pack']((HERE/(script+'.py')).read_bytes())
    if args.stage=='signed':datasets=[COMMON['WHEEL']]
    metric=COMMON['METRIC_BOOTSTRAP'] if args.stage!='blind' else ''
    code=f'''import base64,hashlib,subprocess,sys,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{metric}
with tempfile.TemporaryDirectory(prefix='e180-panel-code-') as directory:
    tmp=Path(directory)
    for name,(compressed,digest) in {files!r}.items():
        raw=zlib.decompress(base64.b64decode(compressed))
        if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
    from {module} import {'signed' if args.stage=='signed' else script}
    {invoke}
'''
    compile(code,kernel,'exec')
    args.out.mkdir(exist_ok=True,parents=True); (args.out/'run.py').write_text(code)
    meta=dict(id='jiyujia/'+kernel,title=kernel,code_file='run.py',language='python',kernel_type='script',
              is_private=True,enable_gpu=False,enable_internet=args.stage=='ce',docker_image=COMMON['IMAGE'],
              dataset_sources=datasets,kernel_sources=kernels,competition_sources=[])
    (args.out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('select','ce','signed','blind'))
    cli.add_argument('--out',type=Path,required=True);cli.add_argument('--version',type=int,default=1)
    cli.add_argument('--parent-sha');cli.add_argument('--energy-slug',choices=(SIGNED,CE),default=CE)
    build(cli.parse_args())
