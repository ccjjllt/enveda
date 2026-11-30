"""Package a label-free historical gate or an independent score bound to its completed seal."""
import argparse,ast,base64,json,zlib
from hashlib import sha256
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG='enveda-075-stock-leader-membership'
RANK='jiyujia/enveda-075-cross-source-rank-fusion/1'


def build(stage,out,package,seal):
    program=(HERE/'leader_membership.py').read_text()
    if stage=='blind':
        recover=run_path(str(HERE/'gate_build.py'))['recover_file']
        original=recover(package,'frozen_lists.json')
        gate=(HERE/'gate.py').read_text();tree=ast.parse(gate)
        restore='\n\n'.join(ast.get_source_segment(gate,n) for n in tree.body if getattr(n,'name',None) in ('key','restore_ranks'))
        sources={'frozen_lists.json':original,'restore.py':restore.encode(),
                 'c39_request_cache.py':(HERE.parent/'virtual_np/c39_request_cache.py').read_bytes()}
        payload={k:COMMON['pack'](v) for k,v in sources.items()}
        program=("import base64,zlib,tempfile,sys,subprocess\nfrom pathlib import Path\nfrom hashlib import sha256\ninputs=Path('/kaggle/input')\n"
                 + COMMON['METRIC_BOOTSTRAP']+'\n'+program+f"""
with tempfile.TemporaryDirectory(prefix='stock-leader-membership-') as t:
    dest=Path(t)
    for k,(encoded,h) in {payload!r}.items():
        b=zlib.decompress(base64.b64decode(encoded));assert sha256(b).hexdigest()==h
        (dest/k).write_bytes(b)
    sys.path.insert(0,str(dest))
    predict(dest/'frozen_lists.json')
""")
        slug=SLUG;kernels=[RANK];datasets=[COMMON['WHEEL'],'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9']
    else:
        if not seal or len(seal)!=64:raise ValueError('Seal from actual completed blind execution required')
        slug=SLUG+'-score';kernels=[RANK,'jiyujia/'+SLUG+'/1'];datasets=[]
        program+='\nscore('+repr(seal)+')\n'
    compile(program,slug,'exec')
    out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(program)
    (out/'kernel-metadata.json').write_text(json.dumps(dict(id='jiyujia/'+slug,title=slug,code_file='run.py',
       language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_internet=False,
       docker_image=COMMON['IMAGE'],dataset_sources=datasets,kernel_sources=kernels,competition_sources=[]),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('blind','score'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--package',type=Path);p.add_argument('--seal');build(**vars(p.parse_args()))
