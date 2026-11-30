"""Apply unmodified C43 nomination gates to the fixed RRF result; separate prediction and evaluation jobs."""
from collections import Counter
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

POOL_SHA='82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'
PANELS={'NP60':60,'MB110':110,'E180':121}
POLICIES=('promote','aggressive')
SEAL='enveda-075-c43-rrf-gates'
OUT=Path('/kaggle/working')


def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(p.read_bytes())


def key(t):return t[0],tuple(tuple(x) for x in t[1])


def restore_ranks(original,previous):
    stock,pc=({key(x):x[2] for x in previous[name]} for name in ('stock','pc'))
    ordered=sorted(stock.keys()|pc.keys(),key=lambda k:(stock.get(k,99),pc.get(k,99),k))
    def rrf(k):return (3/(2+stock[k]) if k in stock else 0)+(3/(2+pc[k]) if k in pc else 0)
    keys=sorted(ordered,key=lambda k:-rrf(k))[:25]
    archived=[key(x) for x in sorted(previous['rrf'],key=lambda x:x[2])]
    if archived!=keys:raise ValueError('RRF ranks differ from fixed prior experiment')
    return [original['stock'][stock[k]-1] if k in stock else original['pc'][pc[k]-1] for k in keys]


def gate_case(q,r,pool,identity):
    eligible=bool(q['pc']) and q['library_max']<.90
    if eligible!=(r['audit'] is not None):raise ValueError('Original eligibility and audit presence differ')
    if not eligible:
        return dict(reason='strong_library' if q['pc'] else 'empty_pc',eligible=False,promote=False,aggressive=False)
    audit=r['audit'];first=q['pc'][0];k=r['leader'];e=r['evidence']
    if first!=audit['leader_smiles'] or first!=e['smiles'] or k!=audit['leader_key']:
        raise ValueError('Current C41 first candidate and archived C43 decision refer to different structures')
    official=identity(first)
    if not official:raise ValueError('Invalid C41 leader')
    outside=k not in pool and official[0] not in pool
    if not np.isfinite([float(e[x]) for x in ('S','pop','raw_fz')]).all():raise ValueError('Missing C41 first-candidate evidence')
    p=r['best_pool_fz'];have_pool=p is not None and np.isfinite(p)
    s=float(e['S']);pop=float(e['pop']);rel=float(e['raw_fz'])-p if have_pool else 1e9
    channel=float(audit['channel_rel']);fz=r['fz_top']
    if have_pool and fz is None:
        channel_binding='archived_only'
    else:
        original_channel=(float(fz)-p) if have_pool else 1e9
        if not np.isclose(channel,original_channel,rtol=1e-10,atol=1e-7):raise ValueError('Channel relative-gate mismatch')
        channel_binding='reproduced'
    for name,val in [('candidate_S',s),('candidate_pop',pop),('candidate_rel',rel)]:
        if not np.isclose(float(audit[name]),val,rtol=1e-10,atol=1e-7):raise ValueError('Candidate decision input mismatch: '+name)
    if audit['new_promote'] not in ('True','False'):raise ValueError('Unknown C43 Boolean')
    decision=audit['new_promote']=='True'
    if decision!=((s>6. and pop>=5.) or rel>150.):raise ValueError('Archived new_promote and original formula disagree')
    return dict(reason='audited',eligible=True,outside_pool=outside,native_and_official_key_agree=k==official[0],
                promote=outside and decision,aggressive=outside and channel>600.,archived_new_promote=decision,
                channel_binding=channel_binding,channel_rel=channel,candidate_rel=rel,candidate_S=s,candidate_pop=pop)


def predict(tmp):
    from c39_request_cache import identity_function
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*');identity=identity_function()
    hits=[p for p in Path('/kaggle/input').rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts]
    if len(hits)!=1 or digest(hits[0])!=POOL_SHA:raise ValueError('C34 main pool source differs')
    pool_table=pq.read_table(hits[0],columns=['key']);pool=set(pool_table['key'].to_pylist())
    raw=read(tmp/'frozen_lists.json');earlier=read(tmp/'prior_ranks.json');source=read(tmp/'gate_bindings.json')
    all_decisions={};all_predictions={};summary={}
    for domain,n in PANELS.items():
        if not(len(raw[domain])==n and raw[domain].keys()==earlier[domain].keys()==source[domain].keys()):raise ValueError('Inconsistent query cohort')
        decisions={};predictions={}
        for m,q in raw[domain].items():
            rr=restore_ranks(q,earlier[domain][m]);d=gate_case(q,source[domain][m],pool,identity)
            predictions[m]={rule:(rr if d[rule] else q['stock']) for rule in POLICIES}
            decisions[m]=d
        all_decisions[domain]=decisions;all_predictions[domain]=predictions
        eligible=[v for v in decisions.values() if v['eligible']]
        summary[domain]=dict(queries=n,eligible=len(eligible),reasons=dict(Counter(v['reason'] for v in decisions.values())),
            outside_pool=sum(x['outside_pool'] for x in eligible),native_official_key_differences=sum(not x['native_and_official_key_agree'] for x in eligible),
            eligible_channel_verified=dict(Counter(x['channel_binding'] for x in eligible)),gates={k:sum(v[k] for v in decisions.values()) for k in POLICIES})
    dfile=OUT/'c43_gate_decisions.json';dfile.write_text(json.dumps(all_decisions,separators=(',',':'))+'\n')
    pred=OUT/'c43_gate_predictions.json';pred.write_text(json.dumps(all_predictions,separators=(',',':'))+'\n')
    report=dict(status='sealed',pool_sha256=POOL_SHA,pool_rows=pool_table.num_rows,unique_stored_pool_keys=len(pool),
                source=read(tmp/'gate_source_pins.json'),summary=summary,decision_sha256=digest(dfile),prediction_sha256=digest(pred),
                protocol='Eligible archived current C41 leader; membership excluded against C34 whole-pool key column in native and official identity. Main = archived new_promote, secondary = archived channel_rel>600. Reconstruct exact frozen RRF and use stock representation for duplicate source identities, unmodified literal stock list when off. Neither dataset name nor target outcomes enter either gate.')
    (OUT/'c43_gate_seal.json').write_text(json.dumps(report,indent=2)+'\n');print(summary,flush=True)


def summarize(rows,arm):
    n=len(rows)
    if not n:return {'n':0}
    r=np.array([x[arm] for x in rows]);b=np.array([x['stock'] for x in rows]);rr=lambda z:np.where(z>0,1./np.maximum(1,z),0)
    diff=rr(r)-rr(b)
    limits={}
    for top in (1,5,25):
        win=(r>0)&(r<=top);old=(b>0)&(b<=top)
        limits[top]=dict(hits=int(win.sum()),gained=int((win&~old).sum()),lost=int((old&~win).sum()))
    return dict(n=n,mrr25=float(rr(r).mean()),delta_vs_stock=float(diff.mean()),cutoffs=limits)


def grade(tmp,expected):
    def mounted(name):
        f,=[p for p in Path('/kaggle/input').rglob(name) if SEAL in p.parts];return f
    sf=mounted('c43_gate_seal.json');s=read(sf)
    if digest(sf)!=expected or s['status']!='sealed':raise ValueError('Gate freeze differs')
    decisions=mounted('c43_gate_decisions.json');pred=mounted('c43_gate_predictions.json')
    if digest(decisions)!=s['decision_sha256'] or digest(pred)!=s['prediction_sha256']:raise ValueError('Gate archive changed')
    g=read(decisions);labels=tmp/'prior_query_ranks.csv'
    if digest(labels)!='dace08588eae7c86f14abde91055ef9d66c85b0ce770e69deb8adf89850bafae':raise ValueError('Original scoring rows changed')
    cases=[]
    for v in csv.DictReader(labels.open()):
        panel=v['panel'];m=v['molecule_id'];d=g[panel][m];case=dict(panel=panel,molecule_id=m,reason=d['reason'],eligible=d['eligible'],
          outside_pool=d.get('outside_pool'),new_promote=d.get('archived_new_promote'),channel_rel=d.get('channel_rel'),
          stock=int(v['stock']),pc=int(v['pc']),rrf=int(v['rrf']))
        for k in POLICIES:
            case['trigger_'+k]=d[k];case[k]=case['rrf'] if d[k] else case['stock']
        cases.append(case)
    summary={}
    for p,n in PANELS.items():
        rows=[r for r in cases if r['panel']==p]
        if len(rows)!=n or {r['molecule_id'] for r in rows}!=g[p].keys():raise ValueError('Historical score IDs differ')
        summary[p]=dict(all={a:summarize(rows,a) for a in ('stock','pc','rrf',*POLICIES)},
            conditional_rrf={rule:{str(on):summarize([r for r in rows if r['trigger_'+rule]==on],'rrf') for on in (True,False)} for rule in POLICIES},
            overlap={f'{a},{b}':sum(r['trigger_promote']==a and r['trigger_aggressive']==b for r in rows) for a in (False,True) for b in (False,True)})
    per=OUT/'c43_gate_rows.csv'
    with per.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(cases[0]));writer.writeheader();writer.writerows(cases)
    report=dict(status='scored',blind_sha256=expected,decision_sha256=s['decision_sha256'],previous_per_query_sha256=digest(labels),
        per_query_sha256=digest(per),blind_population=s['summary'],panels=summary,
        macro_mrr={a:float(np.mean([summary[p]['all'][a]['mrr25'] for p in PANELS])) for a in ('stock','pc','rrf',*POLICIES)},
        exposure='Historical source domains and result of unconditional RRF including MB110 gain and NP60 loss were known at design. Thresholds are original C43 constants, never fitted here. No new E180-57 or 0.511 results used.')
    (OUT/'c43_gate_result.json').write_text(json.dumps(report,indent=2)+'\n');print(report['macro_mrr'],flush=True)
