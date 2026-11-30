"""Package the frozen 170+2 formal-condensation upper bound on two historical catalogs."""
import argparse,base64,json
from hashlib import sha256
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG='enveda-075-two-parent-condensation'


def build(ranking_package,out):
    recover=run_path(str(HERE.parent/'source_rank_fusion/gate_build.py'))['recover_file']
    np_bytes=recover(ranking_package,'np_labels.parquet')
    if sha256(np_bytes).hexdigest()!='ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa':raise ValueError('Changed NP60 targets')
    curated=run_path(str(HERE.parent/'pure_isolates/new_authors.py'))['SOURCES']
    fresh={r['key']:dict(id=r['name'],smiles=r['structure']) for r in curated.values()}
    if len(fresh)!=2:raise ValueError('Expected the separate two-structure series')
    files={'np_labels.parquet':np_bytes,**{p.name:p.read_bytes() for p in [HERE/'chemistry.py',HERE/'audit.py']}}
    h=sha256(files['chemistry.py']+b'\x00'+files['audit.py']).hexdigest()
    payload={k:COMMON['pack'](v) for k,v in files.items()}
    program="import base64,zlib,sys,subprocess,tempfile\nfrom hashlib import sha256\nfrom pathlib import Path\ninputs=Path('/kaggle/input')\n"+COMMON['METRIC_BOOTSTRAP']+f"""
with tempfile.TemporaryDirectory(prefix='two-parent-') as tmp:
    where=Path(tmp)
    for name,(blob,h) in {payload!r}.items():
        raw=zlib.decompress(base64.b64decode(blob));assert sha256(raw).hexdigest()==h
        (where/name).write_bytes(raw)
    sys.path.insert(0,tmp)
    from audit import run
    run(where/'np_labels.parquet',{list(fresh.values())!r},{h!r})
"""
    compile(program,SLUG,'exec');out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(program)
    (out/'kernel-metadata.json').write_text(json.dumps(dict(id='jiyujia/'+SLUG,title=SLUG,code_file='run.py',kernel_type='script',
       language='python',is_private=True,enable_gpu=False,enable_internet=False,
       dataset_sources=[COMMON['WHEEL'],'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'],
       kernel_sources=['jiyujia/enveda-075b-external-massbank-202611/1','jiyujia/enveda-075-coconut-2026-full-source/1',
                       'jiyujia/enveda-075-cross-source-rank-fusion/1'],competition_sources=[],docker_image=COMMON['IMAGE']),indent=2)+'\n')
    print(h)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--ranking-package',required=True,type=Path);ap.add_argument('--out',required=True,type=Path)
    build(**vars(ap.parse_args()))
