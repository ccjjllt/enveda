"""Package the Enveda-only ridge, label-blind query inference, or independent scoring."""
import argparse
from pathlib import Path
import json
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np'/'build.py'))
ASSET='hengck23/hengck23-dreams-enveda-casmi26/2'
NATIVE='dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'
PANEL='jiyujia/enveda-075b-external-massbank-202611/1'
NAMES={'fit':'enveda-075-dreams-fp-probe-fit','blind':'enveda-075-dreams-fp-probe-mb110','score':'enveda-075-dreams-fp-probe-score'}


def build(stage,out):
    raw=(HERE/'probe.py').read_text()
    script="""import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='4'
import sys,subprocess
from pathlib import Path
inputs=Path('/kaggle/input')
"""+COMMON['METRIC_BOOTSTRAP']+'\n'+raw+f'\nrun({stage!r})\n'
    compile(script,NAMES[stage],'exec')
    kernels=[PANEL];datasets=[COMMON['WHEEL']]
    if stage=='fit':
        kernels.append('jiyujia/enveda-075b-dreams-asset-audit/2')
        datasets.extend([ASSET,NATIVE])
    elif stage=='blind':
        kernels.extend([f'jiyujia/{NAMES["fit"]}/1','jiyujia/enveda-075b-massbank-pubchem-depth/2',
                        'jiyujia/enveda-075-fp-partitions-mb110/1','jiyujia/enveda-075-pc-partitions-mb110/1'])
        datasets.extend([ASSET,NATIVE])
    else:
        kernels.append(f'jiyujia/{NAMES["blind"]}/1')
    meta=dict(id='jiyujia/'+NAMES[stage],title=NAMES[stage],kernel_type='script',language='python',code_file='run.py',
              enable_gpu=False,enable_internet=False,is_private=True,dataset_sources=datasets,kernel_sources=kernels,
              competition_sources=[],docker_image=COMMON['IMAGE'])
    out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(script)
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=NAMES);ap.add_argument('--out',type=Path,required=True)
    build(**vars(ap.parse_args()))
