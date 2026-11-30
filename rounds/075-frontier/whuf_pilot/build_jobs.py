import argparse,base64,json,zlib
from hashlib import sha256
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
ASSETS=run_path(str(HERE/'build_assets.py'))
SUBSET=run_path(str(HERE.parent/'pure_isolates/build_positive.py'))['code_subset']
FORMULA_SHA='7f36ad47342f78de2a37de7221bb5e267c1b7a658992264fcc2b96f4b163aefe'
def build(stage,local,out):
    source=json.loads((local/'curation_seal.json').read_bytes())
    payload=(local/'anonymous_spectra.json').read_bytes()
    if sha256(payload).hexdigest()!=source['blind_sha256'] or source['selected_identities']!=4:raise ValueError('Unsealed source selection')
    if stage=='formula':
        slug='enveda-whuf-four-formulas'
        algorithm=(HERE.parent/'pure_isolates/formula_blind.py').read_bytes()
        assert sha256(algorithm).hexdigest()==FORMULA_SHA
        runner=algorithm+b'\nimport base64,zlib\nrun(zlib.decompress(base64.b64decode('+repr(base64.b64encode(zlib.compress(payload,9))).encode()+b')),Path("/kaggle/working"))\n'
        kernel=[];dataset=[]
    else:
        slug='enveda-whuf-four-marlin-t4'
        sealfile=local/'formula_seal.json';seal=json.loads(sealfile.read_bytes())
        ranks=(local/'formula_ranks.json').read_bytes()
        assert sha256(ranks).hexdigest()==seal['ranks_sha256'] and seal['input_sha256']==source['blind_sha256']
        base=HERE.parent/'marlin/pilot.py'
        defs=SUBSET(base,{'STAGE','VERSION','DECODER_SHA','MIST_SHA','locate','digest','verify','runtime','strict_decoder'})
        defs=defs.replace(b'enveda-075-marlin-decoder-assets',ASSETS['SLUG'].encode())
        files={'anonymous_spectra.json':payload,'formula_ranks.json':ranks,'formula_seal.json':sealfile.read_bytes(),
               'run_t4.py':(HERE/'run_t4.py').read_bytes(),'marlin_runtime.py':defs,
               'metric_keys.py':SUBSET(HERE.parent/'virtual_np/c39_request_cache.py',{'identity_function'})}
        blobs={n:(base64.b64encode(zlib.compress(v,9)).decode(),sha256(v).hexdigest()) for n,v in files.items()}
        runner=f'''import base64,hashlib,json,os,subprocess,sys,tempfile,zlib
from pathlib import Path
assert sys.version_info[:2]==(3,12)
with tempfile.TemporaryDirectory() as d:
    tmp=Path(d)
    for name,(data,expected) in {blobs!r}.items():
        raw=zlib.decompress(base64.b64decode(data));assert hashlib.sha256(raw).hexdigest()==expected
        (tmp/name).write_bytes(raw)
    seal,=(p for p in Path('/kaggle/input').rglob('marlin_wheels.json') if {ASSETS['SLUG']!r} in p.parts)
    wheels=sorted((seal.parent/'marlin_wheels').glob('*.whl'))
    assert {{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in wheels}}==json.loads(seal.read_bytes())
    site=tmp/'site'
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-index','--no-deps','--target',str(site),*[str(p) for p in wheels]],check=True)
    env={{**os.environ,'PYTHONPATH':str(site)+os.pathsep+os.environ.get('PYTHONPATH',''),'PIP_NO_INDEX':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','WANDB_DISABLED':'true'}}
    subprocess.run([sys.executable,str(tmp/'run_t4.py')],env=env,check=True)
'''.encode()
        kernel=['zhuating/'+ASSETS['SLUG']+'/1'];dataset=['kvswim/frigidckpts-casmi26/1']
    out.mkdir(exist_ok=True,parents=True);compile(runner,slug,'exec')
    (out/'run.py').write_bytes(runner)
    metadata=dict(id='zhuating/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',is_private=True,
                  enable_gpu=stage=='gpu',enable_internet=False,kernel_sources=kernel,dataset_sources=dataset,competition_sources=[])
    if stage=='gpu':metadata.update(machine_shape='NvidiaTeslaT4',docker_image=ASSETS['IMAGE'])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('stage',choices=('formula','gpu'));c.add_argument('local',type=Path);c.add_argument('out',type=Path)
    x=c.parse_args();build(x.stage,x.local,x.out)
