"""Build the label-isolated projection of the sibling prior onto three native top-five archives."""

import argparse
import json
from pathlib import Path
from runpy import run_path


HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
BRANCH='enveda-075-final-native-top5'
BLIND='enveda-075-site-prior-native-pairs'
SCORE='enveda-075-site-prior-pair-score'


def build(stage,out):
    files={'physical_pair.py':HERE/'physical_pair.py'}
    if stage=='blind':
        slug=BLIND
        refs=[f'jiyujia/{BRANCH}{suffix}/1' for suffix in ('','-e180','-mb101')]
        refs+=['jiyujia/enveda-075-sibling-site-preference/1','jiyujia/enveda-075-transform-prior-supply/3']
        files.update({'site_model.py':HERE/'site_model.py',
                      'transform_prior_fit.py':HERE.parent/'virtual_np/transform_prior_fit.py'})
    else:
        slug=SCORE
        refs=[f'jiyujia/{BLIND}/1', f'jiyujia/{BRANCH}-compare/2',
              f'jiyujia/{BRANCH}-e180-score/1',f'jiyujia/{BRANCH}-mb101-score/1']
    payload={}
    for name,path in files.items():
        raw=path.read_bytes()
        compile(raw,name,'exec')
        payload[name]=COMMON['pack'](raw)
    code=f'''
import base64,sys,subprocess,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
{COMMON['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory() as temp:
    for name,(blob,digest) in {payload!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=digest: raise ValueError(name)
        Path(temp,name).write_bytes(raw)
    sys.path.insert(0,temp)
    from physical_pair import run
    run({stage!r})
'''
    compile(code,slug,'exec')
    out.mkdir(exist_ok=True,parents=True)
    (out/'run.py').write_text(code)
    meta=dict(id=f'jiyujia/{slug}',title=slug,language='python',kernel_type='script',code_file='run.py',
              dataset_sources=[COMMON['WHEEL']],kernel_sources=refs,competition_sources=[],
              enable_gpu=False,enable_internet=False,is_private=True,docker_image=COMMON['IMAGE'])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['blind','score'])
    p.add_argument('--out',type=Path,required=True)
    build(**vars(p.parse_args()))
