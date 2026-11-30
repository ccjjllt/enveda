"""Build a private metadata-only Kaggle CPU inventory."""
import argparse
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np'/'build.py'))
SLUG='enveda-075-na-proton-pair-supply'


def build(out):
    code="import sys,subprocess\nfrom pathlib import Path\ninputs=Path('/kaggle/input')\n"+COMMON['METRIC_BOOTSTRAP']+'\n'+(HERE/'inventory.py').read_text()
    compile(code,SLUG,'exec')
    meta=dict(id='jiyujia/'+SLUG,title=SLUG,language='python',kernel_type='script',code_file='run.py',
              kernel_sources=[],dataset_sources=[COMMON['WHEEL']],competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
              is_private=True,enable_gpu=False,enable_internet=False,docker_image=COMMON['IMAGE'])
    out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(code)
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);build(**vars(ap.parse_args()))
