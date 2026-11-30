"""Fixed source-rank fusion with complete external-panel holdouts and purged scaffold groups."""
from collections import Counter, defaultdict
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from rdkit import RDLogger, rdBase
from frozen_identity import describe
from frozen_energy_labels import blind_labels

PANEL_N = {'NP60':60, 'MB110':110, 'E180':121}
ARMS = ('stock', 'pc', 'rrf', 'learned')
FEATURES = ('stock3_over_2plusrank','pc3_over_2plusrank','in_both','library_times_stock3_over_2plusrank','outside_union')
RIDGE = .01


def fingerprint(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def mounted(slug,name):
    p, = [p for p in Path('/kaggle/input').rglob(name) if slug in p.parts]
    return p


def get_labels(scratch):
    mb=mounted('enveda-075b-external-massbank-202611','labels.parquet')
    assert fingerprint(mb)=='47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'
    results={}
    for panel,path in [('NP60',scratch/'np_labels.parquet'),('MB110',mb)]:
        rows=pq.read_table(path,columns=['molecule_id','truth_smiles']).to_pylist()
        results[panel]={str(r['molecule_id']):describe(r['truth_smiles']) for r in rows}
    compact=mounted('casmi26-e180-not-in-train','e180_not_in_train.parquet')
    reserve='enveda-075b-e180-d3-reserve-panel'
    roster_path=mounted(reserve,'e180_fresh_d3_panel.parquet')
    raw_path=mounted(reserve,'e180_scan_pipeline_queries_ce.parquet')
    blind_path=mounted('enveda-075-e180-full-blind-input','test.parquet')
    assert fingerprint(roster_path)=='0d493e7127bbc0424c8de121f18ce193b5fe7884d1d6484a5888c2a571409e9a'
    assert fingerprint(raw_path)=='6b30f38cc7172d8895599502e461546471a368c99b230c27d65147517dcb692d'
    assert fingerprint(blind_path)=='6fe782c57481b6fea95d1197da05ce4968c393881e3d962bcf8cdaed09b3bf7b'
    roster=pq.read_table(roster_path).to_pylist()
    by_key={r['query']:r for r in roster}
    binding=blind_labels(blind_path,raw_path)
    c=pq.read_table(compact,columns=['smiles','ik14'])
    results['E180']={}
    for mid,k in binding.items():
        spec=by_key[k];row=c.slice(spec['selected_compact_row'],1).to_pylist()[0]
        d=describe(row['smiles'])
        if d is None or d[0]!=k or row['ik14']!=spec['raw_key']:
            raise ValueError('Historical E180 answer binding differs')
        results['E180'][mid]=d
    for p,n in PANEL_N.items():
        if len(results[p])!=n or None in results[p].values():raise ValueError(f'{p} labels incomplete')
    return results,{'mb_labels':fingerprint(mb),'e180_compact':fingerprint(compact)}


def ranks(entries):
    values={}
    for i,s in enumerate(entries,1):
        d=describe(s)
        if d is None:continue
        values.setdefault(d[:2],i)
    return values


def make_case(row):
    stock,pc=map(ranks,(row['stock'],row['pc']))
    keys=sorted(stock.keys()|pc.keys(),key=lambda k:(stock.get(k,99),pc.get(k,99),k))
    if not keys:raise ValueError('Empty candidate union')
    strength=float(row['library_max'])
    if not np.isfinite(strength) or not 0 <= strength <= 1.00001:raise ValueError('Unexpected library maximum')
    a=np.array([3/(2+stock[k]) if k in stock else 0 for k in keys])
    b=np.array([3/(2+pc[k]) if k in pc else 0 for k in keys])
    X=np.zeros((1+len(keys),5))
    X[:-1,:4]=np.stack((a,b,((a>0)&(b>0)).astype(float),strength*a),axis=1)
    X[-1,-1]=1.
    return dict(stock=stock,pc=pc,keys=keys,X=X,rrf=a+b,library=strength)


def exclusions(labels,held):
    domains=sorted(set(labels)-{held})
    groups={p:[{d[i] for d in lab.values()} for i in (0,2,3)] for p,lab in labels.items()}
    chosen={};report={}
    for name in domains:
        other,=set(domains)-{name}
        good=[];counts=Counter()
        for mid,d in labels[name].items():
            val=(d[0],d[2],d[3])
            with_hold=tuple(v in g for v,g in zip(val,groups[held],strict=True))
            across_train=tuple(v in g for v,g in zip(val,groups[other],strict=True))
            for stage,mask in [('held',with_hold),('other_training_domain',across_train)]:
                for match,k in zip(mask,('identity','typed_scaffold','generic_scaffold'),strict=True):
                    if match:counts[stage+'_'+k]+=1
            if any(with_hold) or any(across_train):continue
            good.append(mid)
        if not good:raise ValueError('An entire source was removed after scaffold purging')
        chosen[name]=sorted(good)
        report[name]=dict(total=len(labels[name]),used=len(good),removed=len(labels[name])-len(good),overlapping_reasons=dict(counts),
                          fit_ids_sha256=sha256('\n'.join(sorted(good)).encode()).hexdigest(),unique_generic=len({labels[name][m][3] for m in good}))
    return chosen,report


def fit(cases,labels,chosen):
    examples=[]
    for domain,ids in chosen.items():
        for mid in ids:
            c=cases[domain][mid];key=labels[domain][mid][:2]
            # Include queries without a correct candidate via a separate outside-union alternative.
            y=c['keys'].index(key) if key in c['keys'] else len(c['keys'])
            examples.append((c['X'],y,1/(len(chosen)*len(ids))))
    def objective(beta):
        loss=.5*RIDGE*(beta@beta);grad=RIDGE*beta
        for X,y,w in examples:
            logits=X@beta
            loss+=w*(logsumexp(logits)-logits[y]);grad+=w*(softmax(logits)@X-X[y])
        return loss,grad
    result=minimize(objective,np.zeros(5),jac=True,method='L-BFGS-B',options={'gtol':1e-8,'ftol':1e-13,'maxiter':300})
    if not result.success or not np.isfinite(result.x).all():raise ValueError(result.message)
    return result.x,float(result.fun)


def rank_maps(c,beta):
    def top(scores):
        order=np.argsort(-scores,kind='stable')[:25]
        return {c['keys'][i]:j for j,i in enumerate(order,1)}
    return {'stock':c['stock'], 'pc':c['pc'], 'rrf':top(c['rrf']), 'learned':top(c['X'][:-1]@beta)}


def metric(rows,arm):
    r=np.array([x[arm] for x in rows]);b=np.array([x['stock'] for x in rows]);rr=lambda a:np.where(a>0,1/np.maximum(a,1),0)
    d=rr(r)-rr(b);thresholds={}
    for k in (1,5,25):
        win=(r>0)&(r<=k);base=(b>0)&(b<=k)
        thresholds[k]=dict(count=int(win.sum()),gained=int((win&~base).sum()),lost=int((base&~win).sum()))
    groups=defaultdict(list)
    for i,row in enumerate(rows):groups[row['cluster']].append(i)
    idx=list(groups.values()); sums=np.array([d[ix].sum() for ix in idx]);sizes=np.array(list(map(len,idx)))
    rng=np.random.default_rng(11282026);choices=rng.integers(0,len(idx),size=(3000,len(idx)))
    interval=np.quantile(sums[choices].sum(1)/sizes[choices].sum(1),[.025,.975])
    return dict(molecules=len(r),generic_scaffolds=len(groups),mrr25=float(rr(r).mean()),delta_vs_stock=float(d.mean()),
                paired_generic_bootstrap_95=interval.tolist(),cutoffs=thresholds)


def main(scratch):
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Metric dependency differs')
    RDLogger.DisableLog('rdApp.*')
    out=Path('/kaggle/working');raw=json.loads((scratch/'frozen_lists.json').read_bytes())
    cases={p:{m:make_case(row) for m,row in rows.items()} for p,rows in raw.items()}
    labels,label_hashes=get_labels(scratch)
    if any(set(cases[p])!=set(labels[p]) for p in PANEL_N):raise ValueError('Mismatched query IDs')
    predictions={};folds={}
    for held in PANEL_N:
        chosen,removed=exclusions(labels,held)
        beta,objective=fit(cases,labels,chosen)
        fit_positive={p:sum(labels[p][m][:2] in cases[p][m]['keys'] for m in ids) for p,ids in chosen.items()}
        folds[held]=dict(train=removed,positive_in_union_by_training_source=fit_positive,beta=dict(zip(FEATURES,beta)),objective=objective)
        predictions[held]={m:rank_maps(c,beta) for m,c in cases[held].items()}
    # Serialize held-out predictions before calculating any evaluation ranks. Raw source ranks retain original slots.
    pred_file=out/'heldout_ranks.json'
    serialized={p:{m:{arm:[[k[0],list(k[1]),rank] for k,rank in mapping.items()] for arm,mapping in outputs.items()} for m,outputs in by_m.items()} for p,by_m in predictions.items()}
    pred_file.write_text(json.dumps(serialized,separators=(',',':'))+'\n')
    summary={};per=[]
    for p,rows in predictions.items():
        data=[]
        for m,outputs in rows.items():
            truth=labels[p][m];key=truth[:2]
            item=dict(panel=p,molecule_id=m,cluster=truth[3],union_contains_truth=key in cases[p][m]['keys'],
                      union_size=len(cases[p][m]['keys']),library_max=cases[p][m]['library'])
            item.update({arm:ranks.get(key,0) for arm,ranks in outputs.items()});data.append(item)
        summary[p]=dict(eligible=len(data),union_hits=sum(x['union_contains_truth'] for x in data),arms={a:metric(data,a) for a in ARMS})
        per.extend(data)
    grouped={a:{'macro_MRR25':float(np.mean([v['arms'][a]['mrr25'] for v in summary.values()])),
                'macro_delta_vs_stock':float(np.mean([v['arms'][a]['delta_vs_stock'] for v in summary.values()]))} for a in ARMS}
    for r in per:del r['cluster']
    file=out/'source_rank_rows.csv'
    with file.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    report=dict(status='scored',input_sha256=json.loads((scratch/'source_pins.json').read_bytes()),labels_sha256=label_hashes,
                prediction_sha256=fingerprint(pred_file),per_query_sha256=fingerprint(file),panel_folds=folds,metrics=summary,macro=grouped,
                exposure='The MB110 single PubChem source advantage was known before this design, and all three historical panels were previously analyzed. Out-of-domain ranking estimates are retrospective. Upstream pretrained models retain their original exposure.',
                protocol='25 slots, raw first metric-identity source rank and pre-frozen union. Stable ties favor better stock rank, then PC rank. All evaluation queries including empty-PC cases kept. Four candidate features plus outside-union bias; equal training-domain weights, ridge=.01; no hyperparameter or threshold selection. Purge other-domain and held-out canonical identity or typed/generic Murcko incl. empty scaffold. Paired bootstrap resamples held-out generic scaffolds within panel, seed 11282026, 3000 replicates.')
    (out/'source_rank_result.json').write_text(json.dumps(report,indent=2)+'\n');print('cross-source macro',grouped,flush=True)
