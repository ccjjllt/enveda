"""Package the private network-off CPU experiment and the separate post-seal scorer."""
import argparse
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np'/'build.py'))
SLUG='enveda-075-isomer-diff-mb110'
BASE='jiyujia/enveda-075b-massbank-pipeline/1'
PANEL='jiyujia/enveda-075b-external-massbank-202611/1'
SUPPLY='jiyujia/enveda-075-dual-energy-pair-supply/2'
COMP='enveda-CASMI26-molecule-id-mass-spectra'


def build(mode, out, version):
    blind=mode=='blind'
    name='blind.py' if blind else 'score.py'
    code=(HERE/name).read_text()
    compiled=f"""from pathlib import Path
import subprocess
import sys
inputs=Path('/kaggle/input')
{COMMON['METRIC_BOOTSTRAP']}
""" + code
    compile(compiled,name,'exec')
    slug=SLUG if blind else SLUG+'-score'
    sources=[BASE,PANEL,SUPPLY] if blind else [BASE,PANEL,f'jiyujia/{SLUG}/{version}']
    metadata=dict(id='jiyujia/'+slug,title=slug,code_file=name,language='python',
                  kernel_type='script',is_private=True,enable_gpu=False,enable_internet=False,
                  dataset_sources=[COMMON['WHEEL']],kernel_sources=sources,
                  competition_sources=[COMP] if blind else [],docker_image=COMMON['IMAGE'])
    out.mkdir(parents=True,exist_ok=True)
    (out/name).write_text(compiled)
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['blind','score'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--version',type=int,default=1)
    build(**vars(parser.parse_args()))
