"""Build either the experimental-spectrum-first retrieval or its independent scoring job."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
COMMON = run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG = 'enveda-075-measured-analog-supply'
DEFAULT_NP = Path('/private/tmp/enveda-075-retrieval-pilot-panel/private')
DEFAULT_MB = Path('/private/tmp/enveda-koushik-mb110-blind-staging/private')
ROOT = HERE.parents[2]


def pack_job(stage, out, np_dir, mb_dir, seal=None, novel=False, full_window=False):
    wheel = COMMON['WHEEL']
    dependencies = []
    data = {}
    if full_window and not novel:
        raise ValueError('Full-window follow-up is for the two new observations')
    job = ('enveda-075-new2-analog-coverage' if full_window else 'enveda-075-new2-measured-analogs') if novel else SLUG
    if stage == 'blind':
        name = job
        deps = [wheel, COMMON['ASSETS']]
        comp = ['enveda-CASMI26-molecule-id-mass-spectra']
        if not novel:
            dependencies.append('jiyujia/enveda-075-vt0-coverage-window/1')
        data['retrieve.py'] = (HERE/'retrieve.py').read_bytes()
        data['generate.py'] = (HERE.parent/'virtual_np/generate.py').read_bytes()
        measured = (HERE.parent/'library_support/run.py').read_text()
        data['measured.py'] = measured[:measured.index('def queries(path):')].encode()
        masks = {}
        for panel, directory, expected in ([] if novel else [('np60', np_dir, 48), ('mb110', mb_dir, 94)]):
            raw = json.loads((directory/'holdout.json').read_bytes())
            if len(raw['blocked_scaffolds']) != expected or not raw['blocked_keys']:
                raise ValueError('Wrong panel masks')
            if any(source in ('riken','masaryk','pluskal_ms2') for source in map(str.lower,raw['blocked_sources'])):
                raise ValueError('Planned reference library is excluded for this panel')
            masks[panel] = {'keys': sorted(sha256(k.encode()).hexdigest() for k in raw['blocked_keys']),
                            'scaffolds': sorted(sha256(k.encode()).hexdigest() for k in raw['blocked_scaffolds']),
                            'block_acyclic': raw['block_acyclic']}
        if novel:
            raw = (ROOT/'artifacts/075-frontier/pure-isolates-2026/blind/blind_spectra.json.gz').read_bytes()
            if sha256(raw).hexdigest() != '5fac50acc4a3a35ac3a6aff9fce5299bf50186f57c1131035d8c13864dc5a4f5':
                raise ValueError('Changed public anonymous spectra')
            data['blind_spectra.json.gz'] = raw
        else:
            data['masks.json'] = json.dumps(masks).encode()
        call = f'from retrieve import retrieve\n    retrieve(tmp,out,novel={novel!r},full_window={full_window!r})'
    else:
        if not seal or len(seal) != 64:
            raise ValueError('Need the sealed blind output digest')
        name = job+'-score'
        deps = [wheel]
        comp = []
        dependencies.append('jiyujia/'+job+'/1')
        data['score.py'] = (HERE/'score.py').read_bytes()
        data['c39_request_cache.py'] = (HERE.parent/'virtual_np/c39_request_cache.py').read_bytes()
        historical_inputs = [
            ('np60.parquet', np_dir/'labels.parquet', 'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'),
            ('mb110.parquet', mb_dir/'score_labels.parquet', 'dd3d755feb675e485acd8c61cf56e0683c65a50b696a9d891a0438ff6903472a'),
            ('previous.json', ROOT/'data/references/075-vt0-recall-per-query-2026-11-28.json', '4ada46bf80486a6e3679ee6ad6a32b6847419270e68c1675feb16fb1c235b0fb')]
        if novel:
            score_dir=ROOT/'artifacts/075-frontier/pure-isolates-2026/independent-scoring'
            bridge=(score_dir/'scoring_seal.json').read_bytes()
            if sha256(bridge).hexdigest()!='a5332e12ddf08eaaa04e1c8346b458679af2d2667a4875df12ccf6bf8aaa56f9':
                raise ValueError('Independent scoring bridge changed')
            expected=json.loads(bridge)['scoring_labels_sha256']
            if expected!='9b7e1d90bae2c30dd0c77381b5ff31d62098b4a835218827259333c9fc8abc97':
                raise ValueError('Different independent labels')
            audit=json.loads((ROOT/'data/references/075-2026-new-natural-products-2026-11-28.json').read_bytes())
            if audit['coverage']['ref']!='jiyujia/enveda-075-new-natural-products-2026/1' or audit['coverage']['status']!='COMPLETE':
                raise ValueError('Official identities were not independently verified')
            data['official_reference.json']=json.dumps({r['molecule_id']:{f:r[f] for f in ('key','heavy','scaffold','raw_inchikey')}
                                                       for r in audit['coverage']['rows']}).encode()
            score_inputs=[('labels.json',score_dir/'scoring_labels.json',expected)]
        else:
            score_inputs=historical_inputs
        for key, path, pin in score_inputs:
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != pin:
                raise ValueError('Input changed: '+key)
            data[key] = raw
        method='grade_novel' if novel else 'grade'
        call = f'from score import {method}\n    {method}(tmp,out,{job!r},{seal!r})'
    bundle = {k: COMMON['pack'](v) for k,v in data.items()}
    entry = f"""import base64,hashlib,json,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{COMMON['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory() as name:
    tmp=Path(name)
    for filename,(value,expected) in {bundle!r}.items():
        raw=zlib.decompress(base64.b64decode(value))
        if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError(filename)
        (tmp/filename).write_bytes(raw)
    sys.path.insert(0,name)
    {call}
"""
    for filename, raw in data.items():
        if filename.endswith('.py'):
            compile(raw, filename, 'exec')
    compile(entry, name, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out/'run.py').write_text(entry)
    meta = dict(id='jiyujia/'+name,title=name,kernel_type='script',code_file='run.py',language='python',
                enable_gpu=False,enable_internet=False,is_private=True,competition_sources=comp,
                kernel_sources=dependencies,dataset_sources=deps,docker_image=COMMON['IMAGE'])
    (out/'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('stage',choices=['blind','score'])
    args.add_argument('--out',required=True,type=Path)
    args.add_argument('--np-dir',default=DEFAULT_NP,type=Path)
    args.add_argument('--mb-dir',default=DEFAULT_MB,type=Path)
    args.add_argument('--seal')
    args.add_argument('--novel',action='store_true')
    args.add_argument('--full-window',action='store_true')
    pack_job(**vars(args.parse_args()))
