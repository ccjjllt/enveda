"""Replay Koushik v80 VT fill and fixed-slot C41 on the same frozen runs."""

import argparse
import csv
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-v80-vt-c41-factorial'
PREDICTIONS = 'vt_c41_factorial_predictions.json'
SEAL = 'vt_c41_factorial_seal.json'
RESULT = 'vt_c41_factorial_result.json'
ROWS = 'vt_c41_factorial_rows.csv'
CASES = {'np60': 60, 'mb110': 110}
ARMS = ('stock', 'no_fill', 'c41', 'joint')


def load_panel(inputs, panel, pin):
    def path(kind, filename):
        if panel == 'mb110':
            return inputs / filename
        return mounted(pin[kind]['ref'].split('/')[1], filename)

    vt_path = path('vt', 'vt_fill_seal.json')
    vt_seal = checked(vt_path, pin['vt']['seal'])
    trace_path = path('trace', 'real_stage_seal.json')
    trace_seal = checked(trace_path, pin['trace']['seal'])
    if (vt_seal['status'] != 'sealed' or trace_seal['status'] != 'sealed'
            or vt_seal['cohort'] != panel or vt_seal['source'] != pin['gpu_ref']
            or vt_seal['query_sha256'] != pin['query'] or trace_seal['gpu_sha256'] != pin['gpu_seal']
            or vt_seal['input_sha256']['koushik_stock.csv'] != trace_seal['source_files']['koushik_stock.csv']
            or vt_seal['counts']['stock_exact'] != CASES[panel]
            or vt_seal['controls']['no_fill'] != {k: v for k, v in vt_seal['controls']['stock'].items() if k != 'fill'}
            or vt_seal['controls']['stock']['fill'] != [3, 8]):
        raise ValueError(f'Mismatched source chain for {panel}')
    vt = checked(vt_path.with_name('vt_fill_rankings.json'), vt_seal['ranks_sha256'])
    trace = checked(trace_path.with_name('real_stage_predictions.json'), trace_seal['prediction_sha256'])
    if set(vt) != set(trace) or len(vt) != CASES[panel]:
        raise ValueError(f'Different blind query rosters for {panel}')
    return vt, trace


def predict(tmp, out, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    predictions, counts = {}, {}
    for panel, pin in pins.items():
        vt, trace = load_panel(tmp, panel, pin)
        results = predictions[panel] = {}
        count = counts[panel] = Counter()
        for mid, observed in vt.items():
            slates = trace[mid]['slates']
            stock, no_fill, pc = observed['stock'], observed['no_fill'], slates['pc']
            if stock != slates['stock'] or observed['before'] != slates['pre_vt'] or not 1 <= len(stock) == len(no_fill) <= 25:
                raise ValueError(f'Original slates or slot budgets differ for {mid}')
            if set(no_fill) - set(observed['before']) - set(observed['virtual_candidates']):
                raise ValueError(f'No-fill arm used a structure outside the frozen input for {mid}')
            ranks = dict(enumerate(pc, 1))
            c41 = consensus_allocation(stock, ranks, identify)
            joint = consensus_allocation(no_fill, ranks, identify)
            if c41 != slates['consensus']:
                raise ValueError(f'Fixed-slot single arm did not reproduce old full order for {mid}')
            allowed = {identify(s) for s in pc} - {None}
            for base, updated in ((stock,c41),(no_fill,joint)):
                if len(updated) != len(base) or any(old != new and (identify(old) not in allowed or identify(new) not in allowed)
                                                    for old, new in zip(base,updated,strict=True)):
                    raise ValueError(f'C41 changed an ineligible slot or candidate for {mid}')
            results[mid] = dict(stock=stock,no_fill=no_fill,c41=c41,joint=joint)
            count['old_controls_exact'] += 1
            for arm, slate in results[mid].items():
                count[arm + '_changed'] += slate != stock
                count[arm + '_head_changed'] += slate[0] != stock[0]
                count[arm + '_membership_changed'] += set(map(identify,slate)) != set(map(identify,stock))
            count['both_single_arms_changed'] += no_fill != stock and c41 != stock
    pred = emit(out / PREDICTIONS, predictions)
    emit(out / SEAL, dict(status='sealed',cases=CASES,pins=pins,counts=counts,prediction_sha256=pred,new_model_requests=0,
                         scope='Retrospective factorial on prior single-arm panels. No-fill retains the frozen VT-score insertion. C41 retains the target slate budget and its non-C41 positions.'))


def grade(tmp, out, parent, seal_pin, label_pins, controls_pin):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    path = mounted(parent.split('/')[1], SEAL)
    seal = checked(path,seal_pin)
    data = checked(path.with_name(PREDICTIONS),seal['prediction_sha256'])
    controls = checked(tmp / 'controls.json',controls_pin)
    if seal['status'] != 'sealed' or seal['cases'] != CASES or {p:len(v) for p,v in data.items()} != CASES:
        raise ValueError('Incomplete blind factorial')
    summaries, rows = {}, []
    for panel, slates in data.items():
        label = tmp / (panel+'.parquet')
        if digest(label) != label_pins[panel]:
            raise ValueError(f'Wrong label asset for {panel}')
        truth = pq.read_table(label,columns=['molecule_id','truth_key','truth_smiles','source','scaffold']).to_pylist()
        if len(truth) != CASES[panel] or {r['molecule_id'] for r in truth} != set(slates):
            raise ValueError(f'Wrong held-out roster for {panel}')
        scored = []
        for row in truth:
            mid = row['molecule_id']
            target = identify(row['truth_smiles'])
            if target is None or target[0] != row['truth_key']:
                raise ValueError(f'Wrong normalizer for {mid}')
            ranks = {a:next((i for i,s in enumerate(slates[mid][a],1) if identify(s)==target),0) for a in ARMS}
            if [ranks[a] for a in ('stock','no_fill','c41')] != controls[panel][mid]:
                raise ValueError(f'Old independent metric ranks differ for {mid}')
            rr = {a:(1/r if r else 0.) for a,r in ranks.items()}
            deltas = {a+'_delta_rr':value-rr['stock'] for a,value in rr.items()}
            scored.append(dict(panel=panel,molecule_id=mid,source=row['source'],scaffold=row['scaffold'] or '__acyclic__',
                               **ranks,**deltas, interaction_delta_rr=rr['joint']-rr['no_fill']-rr['c41']+rr['stock']))
        groups = {'all':scored}
        for source in sorted({r['source'] for r in scored}):
            groups[source] = [r for r in scored if r['source'] == source]
        summaries[panel] = {k:summarize(group) for k,group in groups.items()}
        rows.extend(scored)
    table = out / ROWS
    with table.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    emit(out / RESULT,dict(status='scored',cases=CASES,prediction_seal_sha256=seal_pin,rows_sha256=digest(table),
                           summaries=summaries,scope='Combination specified after independent single-arm results on each development panel. No hidden-test uplift inferred.'))


def summarize(rows):
    n=len(rows)
    gains = {a:{r['molecule_id'] for r in rows if r[a+'_delta_rr']>0} for a in ARMS}
    arms = {}
    for arm in ARMS:
        arms[arm] = dict(mrr25=sum(1/r[arm] for r in rows if r[arm])/n,
                         delta_mrr25=sum(r[arm+'_delta_rr'] for r in rows)/n,
                         interval=paired_scaffold_interval(rows,arm),top={})
        for k in (1,5,25):
            hit={r['molecule_id'] for r in rows if 0<r[arm]<=k}
            old={r['molecule_id'] for r in rows if 0<r['stock']<=k}
            arms[arm]['top'][k]=dict(count=len(hit),gained=sorted(hit-old),lost=sorted(old-hit))
    return dict(cases=n,arms=arms,interaction=sum(r['interaction_delta_rr'] for r in rows)/n,
                interaction_interval=paired_scaffold_interval(rows,'interaction'),
                both_single_arms_help=sorted(gains['no_fill'] & gains['c41']))


def build(out, auxiliary, prediction=None, seal_sha=None):
    h=run_path(str(HERE.parent/'virtual_np/build.py'))
    vt=json.loads((REFS/'075-vt-fill-2026-11-28.json').read_text())['cohorts']
    traces={p:json.loads((REFS/f'075-{p}-real-stage-replay-2026-11-28.json').read_text()) for p in CASES}
    labels={'np60':Path('/private/tmp/enveda-075-retrieval-pilot-panel/private/labels.parquet'),
            'mb110':Path('/private/tmp/enveda-koushik-mb110-blind-staging/private/score_labels.parquet')}
    pins, blobs, refs = {}, {}, []
    if prediction and seal_sha:
        controls={}
        lp={}
        for panel in CASES:
            t=traces[panel]['result']; s=vt[panel]['score']['receipt']
            lp[panel]=t['labels_sha256']
            blobs[panel+'.parquet']=labels[panel].read_bytes()
            if sha256(blobs[panel+'.parquet']).hexdigest() != lp[panel]:raise ValueError('Label seal changed')
            def old(filename, expected):
                path=REFS/filename
                if sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError(f'Old rank table changed: {filename}')
                with path.open(newline='') as f:return {r['molecule_id']:r for r in csv.DictReader(f)}
            v=old(vt[panel]['score']['per_query_file'],s['per_query_sha256']);z=old(traces[panel]['per_query'],t['per_query_sha256'])
            if v.keys()!=z.keys() or any(r['stock']!=z[q]['stock'] for q,r in v.items()):raise ValueError('Old stock controls differ')
            controls[panel]={q:[int(r['stock']),int(r['no_fill']),int(z[q]['consensus'])] for q,r in v.items()}
        blobs['controls.json']=json.dumps(controls).encode()
        refs=[prediction]
        slug=SLUG+'-score'
        bodies=(*map(getsource,(summarize,grade)),functions(HERE.parent/'four_arm/retrieval_pilot_score.py',['paired_scaffold_interval']))
        call=f'grade(tmp,out,{prediction!r},{seal_sha!r},{lp!r},{sha256(blobs["controls.json"]).hexdigest()!r})'
    elif not (prediction or seal_sha):
        for panel in CASES:
            v=vt[panel]['replay']; t=traces[panel]; b=t['result']['blind']
            if v['status']!='COMPLETE' or t['status']!='SCORED':raise ValueError('Source archive is incomplete')
            pins[panel]=dict(vt=dict(ref=v['ref'],seal=v['receipt_sha256']),query=v['receipt']['query_sha256'],gpu_ref=v['receipt']['source'],
                             gpu_seal=b['gpu_sha256'],trace=dict(ref=t['ref'],seal=sha256((json.dumps(b,indent=2)+'\n').encode()).hexdigest()))
        refs=[pins['np60'][k]['ref'] for k in ('vt','trace')]
        for name,pin in {'vt_fill_seal.json':pins['mb110']['vt']['seal'],'real_stage_seal.json':pins['mb110']['trace']['seal'],
                         'vt_fill_rankings.json':vt['mb110']['replay']['receipt']['ranks_sha256'],
                         'real_stage_predictions.json':traces['mb110']['result']['blind']['prediction_sha256']}.items():
            raw=(auxiliary/name).read_bytes()
            if sha256(raw).hexdigest()!=pin:raise ValueError(f'MB110 archive differs: {name}')
            blobs[name]=raw
        slug=SLUG
        bodies=(*map(getsource,(load_panel,predict)),functions(HERE/'pc_positions.py',['consensus_allocation']))
        call=f'predict(tmp,out,{pins!r})'
    else:
        raise ValueError('Specify both prediction ref and its seal for grading')
    constants='\n'.join(f'{k}={globals()[k]!r}' for k in ('CASES','ARMS','PREDICTIONS','SEAL','RESULT','ROWS'))
    data={name:h['pack'](raw) for name,raw in blobs.items()}
    helpers=functions(HERE.parent/'formula_fiddle/catalog_prior.py',['mounted','checked','digest','emit'])
    identity=functions(HERE.parent/'virtual_np/c39_request_cache.py',['identity_function'])
    prelude='import base64,csv,json,random,subprocess,sys,tempfile,zlib\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")'
    main=f'''with tempfile.TemporaryDirectory() as directory:
    tmp=Path(directory)
    for name,(data,pin) in {data!r}.items():
        raw=zlib.decompress(base64.b64decode(data))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    {call}'''
    code='\n\n'.join((prelude,h['METRIC_BOOTSTRAP'],constants,helpers,identity,*bodies,main))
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
    parser.add_argument('--auxiliary',type=Path)
    parser.add_argument('--prediction')
    parser.add_argument('--seal-sha')
    print(build(**vars(parser.parse_args())))
