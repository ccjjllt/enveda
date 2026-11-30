"""Package a fixed Kaggle CPU site-preference experiment on supply v3 and its paired OOF scores."""
import argparse
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
from importlib.util import module_from_spec,spec_from_file_location
spec=spec_from_file_location('np_pack',HERE.parent/'virtual_np/build.py')
helper=module_from_spec(spec);spec.loader.exec_module(helper)
SLUG='enveda-075-sibling-site-preference'


def build(out):
    code="""import base64, zlib, subprocess, sys, tempfile
from pathlib import Path
from hashlib import sha256
inputs=Path('/kaggle/input')
"""+helper.METRIC_BOOTSTRAP
    sources={'site_model.py':(HERE/'site_model.py').read_bytes(),
             'transform_prior_fit.py':(HERE.parent/'virtual_np/transform_prior_fit.py').read_bytes()}
    code+="\nwith tempfile.TemporaryDirectory(prefix='site-preference-') as temp:\n"
    for name,data in sources.items():
        compile(data,name,'exec')
        packed,h=helper.pack(data)
        code+=f"    data=zlib.decompress(base64.b64decode({packed!r})); assert sha256(data).hexdigest()=={h!r}; (Path(temp)/{name!r}).write_bytes(data)\n"
    code+="    subprocess.run([sys.executable,str(Path(temp)/'site_model.py')],check=True)\n"
    compile(code,SLUG,'exec')
    opts=dict(id='jiyujia/'+SLUG,title=SLUG,language='python',kernel_type='script',code_file='run.py',
              dataset_sources=[helper.WHEEL],kernel_sources=['jiyujia/enveda-075-transform-prior-supply/3'],
              competition_sources=[],docker_image=helper.IMAGE,is_private=True,enable_gpu=False,enable_internet=False)
    out.mkdir(exist_ok=True,parents=True)
    (out/'run.py').write_text(code)
    (out/'kernel-metadata.json').write_text(json.dumps(opts,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    build(**vars(p.parse_args()))
