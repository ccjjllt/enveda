"""Independent E18057 replication of the Koushik v80 fill × C41 replay."""

import argparse
import csv
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import functions
from vt_c41_factorial import ARMS, PREDICTIONS, REFS, RESULT, ROWS, SEAL, predict, summarize


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-e18057-vt-c41-factorial'
CASES = {'e18057':57}
LABEL_REF = 'jiyujia/enveda-075-e180-nonprotonated-select/2'
VT_RULE = dict(mode='score',c=1.0,c1=1.5,pmin=1,kmax=1,strat='notrestpos',fill=[3,8],cmp1=True)


def load_panel(tmp, panel, pins):
    files = {
        'route': ('vt_apex_route_seal.json','vt_apex_route_predictions.json','prediction_sha256'),
        'trace': ('real_stage_seal.json','real_stage_predictions.json','prediction_sha256'),
    }
    archives, metadata = {}, {}
    for src,(seal_name,data_name,key) in files.items():
        source = mounted(pins[src]['ref'].split('/')[1],seal_name)
        metadata[src] = meta = checked(source,pins[src]['seal'])
        if meta['status']!='sealed':raise ValueError(f'Unsealed {src} artifact')
        archives[src] = checked(source.with_name(data_name),meta[key])
    gpu = mounted(pins['gpu']['ref'].split('/')[1],'e180_confirm_seal.json')
    parent = checked(gpu,pins['gpu']['seal'])
    rseal,tseal = metadata['route'],metadata['trace']
    if (parent['status']!='sealed' or parent['virtual']['failures']!=0 or parent['virtual']['kmax']!=VT_RULE['kmax']
            or rseal['queries_sha256']!=pins['query'] or rseal['original_gpu_seal_sha256']!=pins['gpu']['seal']
            or tseal['gpu_sha256']!=pins['gpu']['seal'] or rseal['stock_exact']!=CASES[panel]
            or rseal['input_sha256']['koushik_stock.csv']!=tseal['source_files']['koushik_stock.csv']):
        raise ValueError('E18057 independent VT and C41 do not share the same archive')
    native = checked(gpu.with_name('vt_lists.json'),rseal['input_sha256']['vt_lists.json'])
    route, trace = archives['route'], archives['trace']
    if set(route)!=set(trace) or set(native)!=set(route) or len(route)!=CASES[panel]:
        raise ValueError('E18057 roster differs across the three inputs')
    vt = {}
    no_fill = {k:v for k,v in VT_RULE.items() if k!='fill'}
    for mid,row in route.items():
        before, stock = row['before_vt'], row['stock']
        record = native[mid]
        original,revised = (merge(before,record,VT_RULE),merge(before,record,no_fill)) if row['stock_route'] else (before,before)
        if original!=stock:raise ValueError(f'Released VT no longer reproduces {mid}')
        vt[mid]=dict(stock=stock,before=before,no_fill=revised,virtual_candidates=record['smiles'])
    return vt,trace


def grade(out,parent,pin,label_pin,controls):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify=identity_function()
    path=mounted(parent.split('/')[1],SEAL)
    seal=checked(path,pin)
    predictions=checked(path.with_name(PREDICTIONS),seal['prediction_sha256'])['e18057']
    labels=mounted(LABEL_REF.split('/')[1],'labels.parquet')
    if seal['status']!='sealed' or seal['cases']!=CASES or digest(labels)!=label_pin:
        raise ValueError('Unsealed E18057 replay or labels')
    truth=pq.read_table(labels,columns=['molecule_id','truth_key','truth_smiles','generic_murcko']).to_pylist()
    if len(truth)!=57 or {r['molecule_id'] for r in truth}!=predictions.keys():raise ValueError('E18057 identity roster differs')
    rows=[]
    for label in truth:
        mid=label['molecule_id']; key=identify(label['truth_smiles'])
        if key is None or key[0]!=label['truth_key']:raise ValueError('Wrong reference normalizer')
        ranks={a:next((i for i,s in enumerate(predictions[mid][a],1) if identify(s)==key),0) for a in ARMS}
        if [ranks['stock'],ranks['c41']]!=controls[mid]:raise ValueError(f'Old independent E18057 ranks differ for {mid}')
        rr={a:(1/r if r else 0.) for a,r in ranks.items()}
        rows.append(dict(molecule_id=mid,scaffold=label['generic_murcko'] or '__acyclic__',**ranks,
                         **{a+'_delta_rr':v-rr['stock'] for a,v in rr.items()},
                         interaction_delta_rr=rr['joint']-rr['no_fill']-rr['c41']+rr['stock']))
    table=out/ROWS
    with table.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    emit(out/RESULT,dict(status='scored',cases=CASES,prediction_seal_sha256=pin,rows_sha256=digest(table),
                         summaries={'e18057':{'all':summarize(rows)}},scope='Frozen E18057 weak-coverage nonprotonated panel; no parameter was selected from these labels.'))


def build(out,prediction=None,seal_sha=None):
    def receipt(stem):return json.loads((REFS/f'075-{stem}-2026-11-28.json').read_text())
    trace,route=receipt('e18057-real-stage-replay'),receipt('e18057-vt-apex-route')
    h=run_path(str(HERE.parent/'virtual_np/build.py'))
    if prediction and seal_sha:
        historical=REFS/trace['per_query']; pin=trace['result']['per_query_sha256']
        if sha256(historical.read_bytes()).hexdigest()!=pin:raise ValueError('Historical rank table changed')
        with historical.open(newline='') as f:controls={r['molecule_id']:[int(r['stock']),int(r['consensus'])] for r in csv.DictReader(f)}
        refs=[prediction,LABEL_REF]
        slug=SLUG+'-score'
        stage=(*map(getsource,(summarize,grade)),functions(HERE.parent/'four_arm/retrieval_pilot_score.py',['paired_scaffold_interval']))
        call=f'grade(out,{prediction!r},{seal_sha!r},{trace["result"]["labels_sha256"]!r},{controls!r})'
    elif not (prediction or seal_sha):
        t=trace['result']['blind']; r=route['prediction_seal']
        pins={'e18057':dict(gpu=dict(ref=route['parent'],seal=r['original_gpu_seal_sha256']),
                            trace=dict(ref=trace['ref'],seal=sha256((json.dumps(t,indent=2)+'\n').encode()).hexdigest()),
                            route=dict(ref=route['prediction'],seal=route['prediction_seal_sha256']),query=r['queries_sha256'])}
        refs=[pins['e18057'][k]['ref'] for k in ('gpu','trace','route')]
        slug=SLUG
        vt=run_path(str(HERE.parent/'vt_fill/build.py'))
        author=Path('/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb')
        stage=(*map(getsource,(load_panel,predict)),functions(HERE/'pc_positions.py',['consensus_allocation']),vt['auth_merge'](author).decode())
        call=f'predict(None,out,{pins!r})'
    else:raise ValueError('Use both the exact prediction and completed seal')
    constants='\n'.join(f'{k}={globals()[k]!r}' for k in ('CASES','ARMS','PREDICTIONS','SEAL','RESULT','ROWS','LABEL_REF','VT_RULE'))
    helpers=functions(HERE.parent/'formula_fiddle/catalog_prior.py',['mounted','checked','digest','emit'])
    identity=functions(HERE.parent/'virtual_np/c39_request_cache.py',['identity_function'])
    prelude='import csv,json,math,random,subprocess,sys\nimport numpy as np\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")'
    code='\n\n'.join((prelude,h['METRIC_BOOTSTRAP'],constants,helpers,identity,*stage,call))
    compile(code,slug,'exec')
    out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(code)
    meta=dict(id='jiyujia/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',is_private=True,
              enable_gpu=False,enable_internet=False,competition_sources=[],kernel_sources=refs,
              dataset_sources=[h['WHEEL']],docker_image=h['IMAGE'])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    return sha256(code.encode()).hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--prediction')
    parser.add_argument('--seal-sha')
    print(build(**vars(parser.parse_args())))
