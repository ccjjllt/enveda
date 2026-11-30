"""Package CPU cold-load, the offline T4 blind pilot, or independent NP60/MassBank scoring for MARLIN(MIST)."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

HERE=Path(__file__).resolve().parent
STAGE='jiyujia/enveda-075-marlin-decoder-assets/1'
PREP='jiyujia/enveda-075-marlin-mist-prepare'
GPU='jiyujia/enveda-075-marlin-mist-pilot/1'
IMAGE='gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
PYPI=['transformers==4.38.2','tokenizers==0.15.2','huggingface-hub==0.36.2','lightning==2.5.1',
      'pytorch-lightning==2.5.1','torchmetrics==1.6.3','lightning-utilities==0.15.3','safe-mol==0.1.13','datamol==0.12.5',
      'selfies==2.2.0','omegaconf==2.3.0','hydra-core==1.3.2','antlr4-python3-runtime==4.9.3',
      'datasets==3.6.0','multiprocess==0.70.16','dill==0.3.8','fsspec==2025.3.0','universal_pathlib==0.2.6',
      'rdkit==2026.3.3']


def pack(path):
    raw=path.read_bytes()
    return base64.b64encode(zlib.compress(raw,9)).decode(),sha256(raw).hexdigest()

def blind_proposals(args):
    origins={'np60':(args.np_candidates,'d7b28154b1bdf132528300bcf8faa1211984c843d5340ac81191472a452f564b',60),
             'mb110':(args.mb_candidates,'58092dc1f9db483f2681a7f90efb81d8f18fb6254c7982d90ca042d80c6d8f6c',110)}
    result={}
    for panel,(path,expected,n) in origins.items():
        raw=path.read_bytes()
        if sha256(raw).hexdigest()!=expected:raise ValueError('C34 blind archive hash changed: '+panel)
        supplied=json.loads(raw)
        if len(supplied)!=n:raise ValueError('C34 roster changed: '+panel)
        for key,row in supplied.items():result[panel+':'+key]=row['pc'][:1]
    raw=json.dumps(result,sort_keys=True,separators=(',',':')).encode()
    return base64.b64encode(zlib.compress(raw,9)).decode(),sha256(raw).hexdigest()


def build(args):
    stage=args.stage
    image=IMAGE
    files={'pilot.py':pack(HERE/'pilot.py')}
    datasets=['kvswim/frigidckpts-casmi26/1']
    kernels=[STAGE]
    code=''
    if stage=='prepare':
        slug=PREP.split('/')[1]
        kernels.append('jiyujia/enveda-075-vt0-coverage-window/1')
        files['blind_first_c34.json']=blind_proposals(args)
        code=f"""
wheels=out/'marlin_wheels'
wheels.mkdir()
requested={PYPI!r}
resolution=tmp/'dependency-report.json'
subprocess.run([sys.executable,'-m','pip','install','--dry-run','--disable-pip-version-check','--report',str(resolution),*requested],check=True)
resolved={{v['metadata']['name'].lower().replace('_','-'):v['metadata']['version'] for v in json.loads(resolution.read_bytes())['install']}}
system_stack=('torch','torchvision','torchaudio','triton')
if any(name.startswith('nvidia-') or name in system_stack for name in resolved):
    raise ValueError('Refusing to change Kaggle accelerator stack: '+str(resolved))
requirements=sorted(set(requested)|{{k+'=='+v for k,v in resolved.items()}})
subprocess.run([sys.executable,'-m','pip','wheel','--disable-pip-version-check','--no-deps','--wheel-dir',str(wheels),*requirements],check=True)
files={{p.name:sha256(p.read_bytes()).hexdigest() for p in wheels.glob('*.whl')}}
if files.get('rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl')!='c69a40ad52a2489cf592d55b41f5f6fa482f028341c038f3ed7d6b46834d1d3d':
    raise ValueError('RDKit wheel disagrees with its published PyPI checksum')
(out/'marlin_wheels.json').write_text(json.dumps(files,indent=2)+'\\n')
"""
    elif stage=='generate':
        slug=GPU.split('/')[1]
        kernels.append(PREP+'/'+str(args.prepare_version))
        code="""
wheelseal,=(p for p in inputs.rglob('marlin_wheels.json') if 'enveda-075-marlin-mist-prepare' in p.parts)
wheels=wheelseal.parent/'marlin_wheels'
files=json.loads(wheelseal.read_bytes())
"""
    else:
        slug='enveda-075-marlin-mist-score'
        gpu_ref=GPU.rsplit('/',1)[0]+'/'+str(args.generate_version)
        kernels=[gpu_ref,'jiyujia/enveda-075b-external-massbank-202611/1',
                 'jiyujia/enveda-075-final-native-outsider-np60-score/1','jiyujia/enveda-075-mb110-depth50-score/1']
        datasets=['metric/rdkit-2026-3-3-wheel/1']
        files={'score.py':pack(HERE/'score.py'),'c39_request_cache.py':pack(HERE.parent/'virtual_np/c39_request_cache.py')}
        blob=pack(args.np_labels)
        if blob[1]!='ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa':
            raise ValueError('Unexpected NP60 labels')
        files['np_labels.parquet']=blob
        from runpy import run_path
        metric=run_path(str(HERE.parent/'virtual_np/build.py'))
        image=metric['IMAGE']
        code=metric['METRIC_BOOTSTRAP']+"\nfrom score import score\nscore(tmp,out)\n"
    runtime="""
if sys.version_info[:2]!=(3,12):
    raise ValueError(f'Expected the verified Kaggle CPython 3.12 runtime, got {sys.version}')
wheel_paths=sorted(wheels.glob('*.whl'))
if {p.name:sha256(p.read_bytes()).hexdigest() for p in wheel_paths}!=files:
    raise ValueError('MARLIN offline wheelhouse changed')
site=tmp/'site'
subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-index','--no-deps','--target',str(site),*[str(p) for p in wheel_paths]],check=True)
env={**os.environ,'PYTHONPATH':str(site)+os.pathsep+os.environ.get('PYTHONPATH',''),'PIP_NO_INDEX':'1',
     'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','WANDB_DISABLED':'true'}
"""
    body=code+(runtime+f"\nsubprocess.run([sys.executable,str(tmp/'pilot.py'),{stage!r}],env=env,check=True)\n" if stage!='score' else '')
    from textwrap import indent
    generated=f'''import base64, json, os, subprocess, sys, tempfile, zlib
from pathlib import Path
from hashlib import sha256
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='marlin-code-') as directory:
    tmp=Path(directory)
    for name,(data,expected) in {files!r}.items():
        raw=zlib.decompress(base64.b64decode(data))
        if sha256(raw).hexdigest()!=expected: raise ValueError('Changed source '+name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
{indent(body,'    ')}'''
    compile(generated,slug,'exec')
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/'run.py').write_text(generated)
    metadata=dict(id='jiyujia/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',
                  is_private=True,enable_gpu=stage=='generate',enable_internet=stage=='prepare',docker_image=image,
                  dataset_sources=datasets,kernel_sources=kernels,competition_sources=[])
    if stage=='generate':
        metadata['machine_shape']='NvidiaTeslaT4'
    (args.out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('prepare','generate','score'))
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--prepare-version',type=int,default=3)
    cli.add_argument('--generate-version',type=int,default=1,
                     help='Bind the scoring notebook to the accepted blind generation version.')
    cli.add_argument('--np-candidates',type=Path,default=Path('/private/tmp/enveda-075-c39-cache/raw/pc_lists.json'))
    cli.add_argument('--mb-candidates',type=Path,default=Path('/private/tmp/enveda-1128-mb110-fr/pc_lists.json'))
    cli.add_argument('--np-labels',type=Path,default=Path('/private/tmp/enveda-075-retrieval-pilot-panel/private/labels.parquet'))
    build(cli.parse_args())
