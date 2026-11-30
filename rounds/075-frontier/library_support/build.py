"""Package a private Jiyujia CPU run with official training data only."""
import argparse
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np'/'build.py'))
SLUG='enveda-075-np-cross-source-library'


def build(out,replicate=False,entropy=False):
    runtime='from pathlib import Path\nimport sys,subprocess\ninputs=Path("/kaggle/input")\n'
    source=(HERE/'run.py').read_text()
    slug=SLUG
    if replicate or entropy:
        source=source[:source.index("if __name__=='__main__':")]
        source=source.replace('def collect(train, grouped):','def collect(train, grouped, exclude_reference):')
        start=source.index('            if (source in UNKNOWN or')
        end=source.index('                continue',start)
        source=source[:start]+'            if exclude_reference(source,device):\n'+source[end:]
        replication=(HERE/'replicate.py').read_text()
        if entropy:
            source=source[:source.index('def rank(')]
            source+='\n'+replication[:replication.index('def replication_main():')]
            source+='\n'+(HERE/'entropy.py').read_text()+'\nentropy_experiment()\n'
            slug='enveda-075-entropy-reference-rank'
        else:
            source+='\n'+replication
            slug='enveda-075-riken-cross-source-library'
    runtime+=COMMON['METRIC_BOOTSTRAP']+'\n'+source
    compile(runtime,SLUG,'exec')
    meta=dict(id='jiyujia/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',
              is_private=True,enable_gpu=False,enable_internet=False,competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
              dataset_sources=[COMMON['WHEEL']],kernel_sources=[],docker_image=COMMON['IMAGE'])
    if entropy:
        meta['kernel_sources']=['jiyujia/enveda-075-np-cross-source-library/1','jiyujia/enveda-075-riken-cross-source-library/1']
    out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(runtime)
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--replicate',action='store_true')
    ap.add_argument('--entropy',action='store_true')
    build(**vars(ap.parse_args()))
