"""Build a standalone offline CPU job from anonymous input, its blinded rankings, and approved public model assets."""
import argparse
import ast
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import zlib

HERE=Path(__file__).resolve().parent
def code_subset(path,names):
    source=path.read_text()
    tree=ast.parse(source)
    nodes=[]
    for node in tree.body:
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            nodes.append(node)
        elif isinstance(node,ast.FunctionDef) and node.name in names:
            nodes.append(node)
        elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets):
            nodes.append(node)
    return (ast.unparse(ast.Module(nodes,[]))+'\n').encode()

def pack(base,stage):
    upstream=HERE.parent/'marlin'
    settings=run_path(str(upstream/'build.py'))
    manifest=json.loads((base/'blind/blind_manifest.json').read_bytes())
    pred_file=base/'formula-output/formula_seal.json'
    seal=json.loads(pred_file.read_bytes())
    ranks=(base/'formula-output/formula_ranks.json').read_bytes()
    payload=gzip.decompress((base/'blind/blind_spectra.json.gz').read_bytes())
    assert sha256(payload).hexdigest()==seal['input_sha256']==manifest['input_sha256']
    assert sha256(ranks).hexdigest()==seal['ranks_sha256'] and manifest['standalone_predictor_sha256']==seal['blind_logic_sha256']
    entry=HERE/'marlin_positive.py'
    files={'spectra.json':payload,'formula_seal.json':pred_file.read_bytes(),'formula_ranks.json':ranks,
           'marlin_positive.py':entry.read_bytes(),
           'marlin_runtime.py':code_subset(upstream/'pilot.py',{'STAGE','VERSION','DECODER_SHA','MIST_SHA','locate','digest','verify','runtime','strict_decoder'}),
           'metric_keys.py':code_subset(HERE.parent/'virtual_np/c39_request_cache.py',{'identity_function'})}
    blobs={n:(base64.b64encode(zlib.compress(v,9)).decode(),sha256(v).hexdigest()) for n,v in files.items()}
    source=f'''import base64,json,os,subprocess,sys,tempfile,zlib
from pathlib import Path
from hashlib import sha256
inputs=Path('/kaggle/input')
assert sys.version_info[:2]==(3,12)
with tempfile.TemporaryDirectory(prefix='single-ms2-') as directory:
    tmp=Path(directory)
    for name,(blob,expected) in {blobs!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        assert sha256(data).hexdigest()==expected
        (tmp/name).write_bytes(data)
    seal,=(p for p in inputs.rglob('marlin_wheels.json') if 'enveda-075-marlin-mist-prepare' in p.parts)
    wheels=sorted((seal.parent/'marlin_wheels').glob('*.whl'))
    assert {{p.name:sha256(p.read_bytes()).hexdigest() for p in wheels}}==json.loads(seal.read_bytes())
    library=tmp/'site'
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-index','--no-deps','--target',str(library),*[str(p) for p in wheels]],check=True)
    env={{**os.environ,'PYTHONPATH':str(library)+os.pathsep+os.environ.get('PYTHONPATH',''),'PIP_NO_INDEX':'1','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','WANDB_DISABLED':'true'}}
    subprocess.run([sys.executable,str(tmp/'marlin_positive.py')],env=env,check=True)
'''
    compile(source,'standalone','exec')
    stage.mkdir(exist_ok=True,parents=True)
    slug='enveda-075-anon-marlin-positive'
    meta=dict(id='jiyujia/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',
              is_private=True,enable_gpu=False,enable_internet=False,docker_image=settings['IMAGE'],
              dataset_sources=['kvswim/frigidckpts-casmi26/1'],
              kernel_sources=[settings['STAGE'],settings['PREP']+'/3'],competition_sources=[])
    (stage/'run.py').write_text(source)
    (stage/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    return dict(kernel=meta['id'],source_sha256=sha256(source.encode()).hexdigest(),driver_sha256=sha256(entry.read_bytes()).hexdigest(),
                anonymous_spectra_sha256=seal['input_sha256'],source_formula_ranks_sha256=seal['ranks_sha256'],
                source_formula_seal_sha256=sha256(pred_file.read_bytes()).hexdigest(),draws=64,competition_submission=False,
                scope='One anonymous [M+H]+ Q-ToF scan, blind first formula. Negative scans excluded prior to MIST. Only approved model weights, tokenizer and the wheel subdirectory of pre-existing CPU preparation are read from mounts.')
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('base','stage','receipt'):
        a.add_argument(k,type=Path)
    x=a.parse_args();result=pack(x.base,x.stage)
    x.receipt.write_text(json.dumps(result,indent=2)+'\n')
