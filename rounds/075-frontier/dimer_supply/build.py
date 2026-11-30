"""Package spectrum-only candidate generation or independently score its sealed output."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
C=run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG='enveda-075-covalent-homodimer-supply'
BLIND=REPO/'artifacts/075-frontier/pure-isolates-2026/blind'
LABELS=REPO/'artifacts/075-frontier/pure-isolates-2026/independent-scoring'


def build(out, seal=None, corrected=False, original_seal=None, legacy_fragments=False):
    job='enveda-075-homodimer-formula-fragments' if corrected else SLUG
    if not seal:
        run=job
        kernels=['jiyujia/enveda-075-vt0-coverage-window/1','jiyujia/enveda-075-coconut-2026-full-source/1']
        datasets=[C['WHEEL'],C['ASSETS']]
        files={'retrieve.py':(HERE/'retrieve.py').read_bytes()}
        data={'queries.gz':(BLIND/'blind_spectra.json.gz','5fac50acc4a3a35ac3a6aff9fce5299bf50186f57c1131035d8c13864dc5a4f5')}
        invocation=f'from retrieve import run\n    run(tmp,out,legacy={legacy_fragments!r})'
        if corrected:
            if not original_seal or len(original_seal)!=64 or legacy_fragments:
                raise ValueError('Use the frozen old predictions for composition-rescoring')
            kernels=['jiyujia/enveda-075-vt0-coverage-window/1','jiyujia/'+SLUG+'/1']
            datasets=[C['WHEEL']]
            invocation=f'from retrieve import rerank\n    rerank(tmp,out,{original_seal!r})'
    else:
        if len(seal)!=64:raise ValueError('Expected completed blind seal')
        run=job+'-score';kernels=['jiyujia/'+job+'/1'];datasets=[C['WHEEL']]
        files={'score.py':(HERE/'score.py').read_bytes(),'c39_request_cache.py':(HERE.parent/'virtual_np/c39_request_cache.py').read_bytes()}
        data={
            'np60.parquet':(Path('/private/tmp/enveda-075-retrieval-pilot-panel/private/labels.parquet'),'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'),
            'mb110.parquet':(Path('/private/tmp/enveda-koushik-mb110-blind-staging/private/score_labels.parquet'),'dd3d755feb675e485acd8c61cf56e0683c65a50b696a9d891a0438ff6903472a'),
            'orig.json':(REPO/'data/references/075-vt0-recall-per-query-2026-11-28.json','4ada46bf80486a6e3679ee6ad6a32b6847419270e68c1675feb16fb1c235b0fb'),
            'new.json':(LABELS/'scoring_labels.json','9b7e1d90bae2c30dd0c77381b5ff31d62098b4a835218827259333c9fc8abc97')}
        public=json.loads((REPO/'data/references/075-2026-new-natural-products-2026-11-28.json').read_bytes())
        if public['coverage']['ref']!='jiyujia/enveda-075-new-natural-products-2026/1':raise ValueError('Unknown official normalization source')
        files['official.json']=json.dumps({r['molecule_id']:[r['key'],r['heavy'],r['raw_inchikey']] for r in public['coverage']['rows']}).encode()
        invocation=f'from score import grade\n    grade(tmp,out,{job!r},{seal!r})'
    for name,(p,expected) in data.items():
        b=p.read_bytes()
        if sha256(b).hexdigest()!=expected:raise ValueError('Changed '+name)
        files[name]=b
    payload={k:C['pack'](b) for k,b in files.items()}
    code=f"""import base64,hashlib,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{C['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory() as folder:
    tmp=Path(folder)
    for name,(value,pin) in {payload!r}.items():
        b=zlib.decompress(base64.b64decode(value))
        if hashlib.sha256(b).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(b)
    sys.path.insert(0,folder)
    {invocation}
"""
    for name,b in files.items():
        if name.endswith('.py'):compile(b,name,'exec')
    compile(code,run,'exec');out.mkdir(exist_ok=True,parents=True);(out/'run.py').write_text(code)
    meta=dict(id='jiyujia/'+run,title=run,kernel_type='script',language='python',code_file='run.py',
              is_private=True,enable_gpu=False,enable_internet=False,competition_sources=[],
              kernel_sources=kernels,dataset_sources=datasets,docker_image=C['IMAGE'])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seal');p.add_argument('--original-seal')
    p.add_argument('--corrected',action='store_true');p.add_argument('--legacy-fragments',action='store_true')
    build(**vars(p.parse_args()))
