"""Package only public competition inputs; retrieval results are not used to select queries."""
import argparse,json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
SLUG='enveda-075-class1-guard-input'


def build(out):
    helper=run_path(str(HERE.parent/'virtual_np/build.py'))
    query=(HERE.parent/'library_support/run.py').read_text()
    query=query[:query.index('def source_family(')]
    code="import sys,subprocess\nfrom pathlib import Path\ninputs=Path('/kaggle/input')\n"+helper['METRIC_BOOTSTRAP']+query+'\n'+(HERE/'prepare.py').read_text()
    compile(code,SLUG,'exec')
    opts=dict(id='ccjjllt/'+SLUG,title=SLUG,code_file='prepare.py',language='python',kernel_type='script',
              is_private=True,enable_gpu=False,enable_internet=False,dataset_sources=[helper['WHEEL']],kernel_sources=[],
              competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],docker_image=helper['IMAGE'])
    out.mkdir(parents=True,exist_ok=True)
    (out/'prepare.py').write_text(code)
    (out/'kernel-metadata.json').write_text(json.dumps(opts,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);build(**vars(ap.parse_args()))
