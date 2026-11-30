"""Package the paired real-archive replay or its independent score-only task."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
BLIND='enveda-075-pubchem-merge-replay'
SCORE='enveda-075-pubchem-merge-score'
NP_LABEL_SHA='ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'


def build(stage,out,labels,np_cache,version):
    files={'replay.py':(HERE/'replay.py').read_bytes(),'c39_request_cache.py':(HERE.parent/'virtual_np/c39_request_cache.py').read_bytes()}
    datasets=[COMMON['WHEEL']]
    if stage=='np-input':
        import ast
        from zipfile import ZipFile,ZIP_DEFLATED
        pins=ast.literal_eval(next(n.value for n in ast.parse(files['replay.py'].decode()).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='NP_PINS'))
        out.mkdir(exist_ok=True,parents=True)
        with ZipFile(out/'np60_native_archive.zip','w',ZIP_DEFLATED,compresslevel=6) as z:
            for name,pin in sorted(pins.items()):
                raw=(np_cache/name).read_bytes()
                if sha256(raw).hexdigest()!=pin:raise ValueError('Historical NP60 input differs: '+name)
                z.writestr(name,raw)
        meta=dict(id='jiyujia/enveda-075-np60-native-archive',title='Enveda 075 NP60 native archive',
                  licenses=[dict(name='other')],description='Private research copy of 11 frozen, blind outputs from jiyujia/enveda-075-np-recall-base version 2. Original competition and source data terms apply.')
        (out/'dataset-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
        return
    if stage=='blind':
        slug=BLIND
        datasets.append('jiyujia/enveda-075-np60-native-archive/1')
        refs=['jiyujia/enveda-075b-massbank-pipeline/1',
              'jiyujia/enveda-075-first-formula-baseline-e180/2']
        datasets.append(COMMON['ASSETS'])
    else:
        slug=SCORE
        files['np.parquet']=labels.read_bytes()
        if sha256(files['np.parquet']).hexdigest()!=NP_LABEL_SHA:raise ValueError('Unexpected NP60 labels')
        files['e180_labels.py']=(HERE.parent/'pipeline_candidates/first_formula/score_blind_pair.py').read_bytes()
        datasets.append('aryanawasthiteykik/casmi26-e180-not-in-train/2')
        refs=[f'jiyujia/{BLIND}/{version}','jiyujia/enveda-075b-external-massbank-202611/1',
              'jiyujia/enveda-075b-e180-d3-reserve-panel/1','jiyujia/enveda-075-e180-full-blind-input/1']
    for name,raw in files.items():
        if name.endswith('.py'):compile(raw,name,'exec')
    payload={n:COMMON['pack'](v) for n,v in files.items()}
    program=f'''
import base64,sys,subprocess,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
{COMMON['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory() as tmp:
    scratch=Path(tmp)
    for name,(blob,expected) in {payload!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=expected:raise ValueError(name)
        (scratch/name).parent.mkdir(exist_ok=True,parents=True)
        (scratch/name).write_bytes(raw)
    sys.path.insert(0,tmp)
    from replay import run
    run({stage!r},scratch)
'''
    compile(program,slug,'exec');out.mkdir(exist_ok=True,parents=True)
    (out/'run.py').write_text(program)
    meta=dict(id='jiyujia/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',is_private=True,
              enable_internet=False,enable_gpu=False,docker_image=COMMON['IMAGE'],dataset_sources=datasets,
              kernel_sources=refs,competition_sources=[])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('np-input','blind','score'));parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--labels',type=Path,default=Path('/private/tmp/enveda-075-retrieval-pilot-panel/private/labels.parquet'))
    parser.add_argument('--np-cache',type=Path,default=Path('/private/tmp/enveda-1128-pcfusion-original-np2'))
    parser.add_argument('--version',type=int,default=2)
    build(**vars(parser.parse_args()))
