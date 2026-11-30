"""Package the label-free blind job or the independent small-label scoring job on Kaggle CPU."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np'/'build.py'))
SLUG='enveda-075-isomer-site-edit'
NP='jiyujia/enveda-075-final-native-top5/1'
MB='jiyujia/enveda-075b-massbank-pipeline/1'
LABELS='jiyujia/enveda-075b-external-massbank-202611/1'
NP_LABEL_SHA='ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'


def build(mode,out,version,np_labels):
    source=(HERE/'edit.py').read_text()
    runtime='from pathlib import Path\nimport sys,subprocess\ninputs=Path("/kaggle/input")\n'+COMMON['METRIC_BOOTSTRAP']+'\n'
    if mode=='blind':
        runtime+=source
        slug=SLUG
        refs=[NP,MB]
    else:
        if np_labels is None:
            raise ValueError('The authorized private post-seal scoring labels are required')
        raw=np_labels.read_bytes()
        if sha256(raw).hexdigest()!=NP_LABEL_SHA:
            raise ValueError('NP60 labels differ from the development panel')
        packed, _=COMMON['pack'](raw)
        # Scoring reads frozen parent lists and contest-normalized keys using the identical helper source.
        runtime+=source[:source.index('def movable(')]
        runtime+=f'NP_LABEL_BYTES={packed!r}\nNP_LABEL_SHA={NP_LABEL_SHA!r}\n'
        runtime+=(HERE/'score.py').read_text()
        slug=SLUG+'-score'
        refs=[NP,MB,LABELS,f'jiyujia/{SLUG}/{version}']
    compile(runtime,slug,'exec')
    metadata=dict(id='jiyujia/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',
                  enable_gpu=False,enable_internet=False,is_private=True,kernel_sources=refs,
                  dataset_sources=[COMMON['WHEEL']],competition_sources=[],docker_image=COMMON['IMAGE'])
    out.mkdir(exist_ok=True,parents=True)
    (out/'run.py').write_text(runtime)
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['blind','score'])
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--version',type=int,default=1)
    cli.add_argument('--np-labels',type=Path)
    build(**vars(cli.parse_args()))
