"""Package the full-window label-free VT site ranker or its independent evaluation."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path
import json
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np'/'build.py'))
BASE='enveda-075-vt-site-transfer'
WINDOW='jiyujia/enveda-075-vt0-coverage-window/1'
NATIVE='jiyujia/enveda-075-vt0-coverage-rank/1'
SITEMODEL='jiyujia/enveda-075-sibling-site-preference/1'
TRAIN_DIR='jiyujia/enveda-075-transform-prior-supply/3'
ARCHIVE='dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'
NP_LABEL='ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'


def build(mode,out,version,np_labels):
    files={}
    refs=[]
    datasets=[COMMON['WHEEL']]
    code='from pathlib import Path\nimport sys,subprocess,base64,zlib,tempfile\nfrom hashlib import sha256\ninputs=Path("/kaggle/input")\n'+COMMON['METRIC_BOOTSTRAP']
    if mode=='blind':
        code+='\n'+(HERE/'blind.py').read_text()
        refs=[WINDOW,NATIVE,SITEMODEL];datasets.append(ARCHIVE)
        slug=BASE
    else:
        if not np_labels or sha256(np_labels.read_bytes()).hexdigest()!=NP_LABEL:raise ValueError('Wrong private NP60 labels')
        files={'np_labels.parquet':np_labels.read_bytes(),'score.py':(HERE/'score.py').read_bytes(),
               'vt_inputs.py':(HERE.parent/'vt0_coverage'/'coverage.py').read_bytes(),
               'c39_request_cache.py':(HERE.parent/'virtual_np'/'c39_request_cache.py').read_bytes(),
               'transform_prior_fit.py':(HERE.parent/'virtual_np'/'transform_prior_fit.py').read_bytes()}
        # Reproduce the released model's training frontier without refitting or reading panel outcomes.
        source=(HERE.parent/'site_preference'/'site_model.py').read_text()
        n,=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='siblings']
        files['site_groups.py']=(ast.get_source_segment(source,n)+'\n').encode()
        packed={k:COMMON['pack'](v) for k,v in files.items()}
        code+=f"""
with tempfile.TemporaryDirectory(prefix='vt-site-post-seal-') as t:
    tmp=Path(t)
    for name,(blob,digest) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=digest:raise ValueError('Scoring source drift')
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,t)
    import score
    score.run(tmp)
"""
        refs=[f'jiyujia/{BASE}/{version}',TRAIN_DIR,'jiyujia/enveda-075-final-native-outsider-np60-score/1',
              'jiyujia/enveda-075-mb110-depth50-score/1','jiyujia/enveda-075b-external-massbank-202611/1']
        slug=BASE+'-score'
    compile(code,slug,'exec')
    out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(code)
    spec=dict(id='jiyujia/'+slug,title=slug,code_file='run.py',kernel_type='script',language='python',enable_gpu=False,
              enable_internet=False,is_private=True,kernel_sources=refs,dataset_sources=datasets,competition_sources=[],docker_image=COMMON['IMAGE'])
    (out/'kernel-metadata.json').write_text(json.dumps(spec,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['blind','score']);cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--version',type=int,default=1);cli.add_argument('--np-labels',type=Path)
    build(**vars(cli.parse_args()))
