"""Package the CPU-only measured cross-polarity neutral-loss coverage study."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG='enveda-075-cross-polarity-supply'


def build(out):
    base=(HERE/'run.py').read_text();shared=base[:base.index('def collect(')]
    rep=(HERE/'replicate.py').read_text();selection=rep[:rep.index('def replication_main():')]
    new=(HERE/'cross_polarity.py').read_text()
    code="import sys,subprocess\nfrom pathlib import Path\ninputs=Path('/kaggle/input')\n"+COMMON['METRIC_BOOTSTRAP']+'\n'+shared+'\n'+selection+'\n'+new+'\nmain()\n'
    compile(code,SLUG,'exec');out.mkdir(parents=True,exist_ok=True);(out/'run.py').write_text(code)
    meta=dict(id='jiyujia/'+SLUG,title=SLUG,code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_internet=False,
              docker_image=COMMON['IMAGE'],dataset_sources=[COMMON['WHEEL']],competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
              kernel_sources=['jiyujia/enveda-075-np-cross-source-library/1','jiyujia/enveda-075-riken-cross-source-library/1'])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Kernel SHA256',sha256(code.encode()).hexdigest())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--out',type=Path,required=True);build(cli.parse_args().out)
