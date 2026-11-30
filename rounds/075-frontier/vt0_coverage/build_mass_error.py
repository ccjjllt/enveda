"""Package the native VT0 mass-window diagnostic, reusing completed Kaggle evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
H=run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG='enveda-075-vt0-mass-center'


def build(out,labels):
    import ast
    body=(HERE/'mass_error.py').read_bytes()
    pins=ast.literal_eval(next(n.value for n in ast.parse(body).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='LABELS'))
    data=labels.read_bytes()
    if sha256(data).hexdigest()!=pins['np60']:raise ValueError('Frozen NP60 labels differ')
    files={'mass_error.py':body,'np.parquet':data,'c39_request_cache.py':(HERE.parent/'virtual_np/c39_request_cache.py').read_bytes()}
    for name,raw in files.items():
        if name.endswith('.py'):compile(raw,name,'exec')
    payload={n:H['pack'](v) for n,v in files.items()}
    script=f'''
import base64,sys,subprocess,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
{H['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory() as tmp:
    scratch=Path(tmp)
    for name,(blob,expected) in {payload!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=expected:raise ValueError(name)
        (scratch/name).write_bytes(raw)
    sys.path.insert(0,tmp)
    from mass_error import run
    run(scratch)
'''
    compile(script,SLUG,'exec');out.mkdir(exist_ok=True,parents=True);(out/'run.py').write_text(script)
    meta=dict(id='jiyujia/'+SLUG,title=SLUG,kernel_type='script',code_file='run.py',language='python',is_private=True,
              enable_gpu=False,enable_internet=False,docker_image=H['IMAGE'],competition_sources=[],
              dataset_sources=[H['ASSETS'],H['WHEEL'],'ishankarnick/casmi26-vt0/1'],
              kernel_sources=[f'jiyujia/{s}/1' for s in ('enveda-075-vt0-coverage-window','enveda-075-vt0-coverage-raw-score','enveda-075b-external-massbank-202611')])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--labels',type=Path,default=Path('/private/tmp/enveda-075-retrieval-pilot-panel/private/labels.parquet'))
    build(**vars(p.parse_args()))
