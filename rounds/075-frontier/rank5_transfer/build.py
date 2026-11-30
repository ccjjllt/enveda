"""Build CPU-only replay using exact mounted requests and measurements."""
from argparse import ArgumentParser
import json
from pathlib import Path
from runpy import run_path
HERE=Path(__file__).resolve().parent
HELP=run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG='enveda-075-mb110-rank5-two-two'
def build(out):
    code="from pathlib import Path\nimport subprocess,sys\ninputs=Path('/kaggle/input')\n"+HELP['METRIC_BOOTSTRAP']+(HERE/'hybrid.py').read_text()
    compile(code,SLUG,'exec')
    conf=dict(id=f'jiyujia/{SLUG}',title=SLUG,code_file='run.py',language='python',kernel_type='script',is_private=True,
              enable_gpu=False,enable_internet=False,dataset_sources=[HELP['WHEEL']],competition_sources=[],
              kernel_sources=['jiyujia/enveda-075-mb110-fr-rank5-run/1','jiyujia/enveda-075-mb110-fr-rank5-plan/1','jiyujia/enveda-075b-external-massbank-202611/1'],
              docker_image=HELP['IMAGE'])
    out.mkdir(exist_ok=True,parents=True);(out/'run.py').write_text(code);(out/'kernel-metadata.json').write_text(json.dumps(conf,indent=2)+'\n')
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--out',type=Path,required=True);build(**vars(p.parse_args()))
