"""Package a Kaggle CPU audit of late-list aliases and genuinely vacant positions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG='enveda-075-official-identity-slots'
INPUTS={
    'np.parquet': ('enveda-075-retrieval-pilot-panel/private/labels.parquet',
                   'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'),
    'E180.csv': ('enveda-075-final-native-top5-e180-score-v1-final_native_top5_e180_per_query.csv',
                 '64def4fe2e59a83d577b69b54377db5e025e68c8f52e10e4423c6a62e8b6ad77'),
    'MB101.csv': ('enveda-075-final-native-top5-mb101-score-v1-final_native_top5_mb101_per_query.csv',
                  '2d3504e4a9af67d4ada69581e6e1412497f85e449e1b18f1c2fd6cdc3679db78'),
}


def build(out, cache):
    pack=COMMON['pack']
    body=(HERE/'audit.py').read_bytes()
    compile(body,'audit.py','exec')
    payload={'audit.py':pack(body)}
    for name,(relative,expected) in INPUTS.items():
        data=(cache/relative).read_bytes()
        if sha256(data).hexdigest()!=expected:
            raise ValueError('Changed archived validation input: '+name)
        payload[name]=pack(data)
    script=f'''
import base64,sys,subprocess,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
{COMMON['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory() as tmp:
    scratch=Path(tmp)
    for name,(blob,pin) in {payload!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin: raise ValueError(name)
        (scratch/name).write_bytes(raw)
    sys.path.insert(0,tmp)
    from audit import run
    run(scratch)
'''
    compile(script,SLUG,'exec')
    out.mkdir(exist_ok=True,parents=True);(out/'run.py').write_text(script)
    deps=['enveda-075-site-prior-native-pairs','enveda-075b-massbank-pipeline','enveda-075b-external-massbank-202611',
          'enveda-075-vt0-coverage-rank','enveda-0511-koushik-smoke']
    meta=dict(id='jiyujia/'+SLUG,title=SLUG,language='python',kernel_type='script',code_file='run.py',is_private=True,
              enable_gpu=False,enable_internet=False,docker_image=COMMON['IMAGE'],dataset_sources=[COMMON['WHEEL']],
              kernel_sources=['jiyujia/'+name+'/1' for name in deps],competition_sources=[])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,default=Path('/private/tmp'))
    build(**vars(p.parse_args()))
