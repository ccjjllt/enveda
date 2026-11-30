"""Score the three pre-frozen merge rules only after verifying the independent replay seal."""
from collections import Counter,defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from c39_request_cache import identity_function


def sha(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def grade(tmp,out,cohort,ref,seal_sha,label_sha):
    path,=(p for p in Path('/kaggle/input').rglob('vt_fill_seal.json') if ref in p.parts)
    if sha(path)!=seal_sha:raise ValueError('Changed replay seal')
    seal=json.loads(path.read_bytes());ranks=path.with_name('vt_fill_rankings.json')
    if seal['cohort']!=cohort or seal['status']!='sealed' or sha(ranks)!=seal['ranks_sha256'] or not seal['smoke_parent_seal_sha256']:
        raise ValueError('Released stock could not be replayed')
    records=json.loads(ranks.read_bytes());label=tmp/'labels.parquet'
    if sha(label)!=label_sha:raise ValueError('Different frozen label pack')
    truth=pd.read_parquet(label)
    if set(truth.molecule_id)!=set(records) or not truth.molecule_id.is_unique:raise ValueError('Missing or duplicate labels')
    identity=identity_function();names=('before','stock','no_fill','fill6')
    rows=[]
    for r in truth.itertuples(index=False):
        mid=r.molecule_id;obj=records[mid];target=identity(r.truth_smiles)
        if target is None or target[0]!=r.truth_key:raise ValueError('Wrong normalized label identity')
        ranked={a:[identity(s) for s in obj[a]] for a in names}
        virtual={identity(s) for s in obj['virtual_candidates']};old=target in ranked['before'];vt=target in virtual
        origin='before_and_vt' if old and vt else 'before_only' if old else 'vt_new' if vt else 'neither'
        rows.append(dict(molecule_id=mid,source=r.source,scaffold=r.scaffold,origin=origin,neural=obj['neural'],
                         vt_enabled=obj['vt_enabled'],strong=obj['strong'],apex_rank1_changed=obj['apex_rank1_changed'],
                         has_nonpositive=obj['has_nonpositive'],**{a:x.index(target)+1 if target in x else 0 for a,x in ranked.items()}))
    def rr(v):return 1/v if v else 0.
    def summary(group):
        arms={a:dict(top1=sum(r[a]==1 for r in group),top5=sum(0<r[a]<=5 for r in group),
                     top25=sum(r[a]>0 for r in group),mrr25=sum(rr(r[a]) for r in group)/len(group)) for a in names}
        paired={}
        for arm in ('no_fill','fill6'):
            delta=[rr(r[arm])-rr(r['stock']) for r in group]
            item={'delta_mrr25':sum(delta)/len(group),'improved':[r['molecule_id'] for r,d in zip(group,delta) if d>0],
                  'worsened':[r['molecule_id'] for r,d in zip(group,delta) if d<0]}
            for k in (1,5,25):
                item['top'+str(k)]={'gains':[{ 'id':r['molecule_id'],'origin':r['origin']} for r in group if 0<r[arm]<=k and not 0<r['stock']<=k],
                                    'losses':[{ 'id':r['molecule_id'],'origin':r['origin']} for r in group if 0<r['stock']<=k and not 0<r[arm]<=k]}
            grp=defaultdict(list)
            for r,x in zip(group,delta):grp[str(r['scaffold'])].append(x)
            parts=list(grp.values());rng=np.random.default_rng(20261128);idx=rng.integers(0,len(parts),(4000,len(parts)))
            boot=np.asarray([sum(p) for p in parts])[idx].sum(axis=1)/np.asarray([len(p) for p in parts])[idx].sum(axis=1)
            item['paired_scaffold_ci95']=np.quantile(boot,[.025,.975]).tolist();paired[arm]=item
        return dict(n=len(group),arms=arms,vs_stock=paired)
    groups={'all':rows}
    for r in rows:
        for k in ('vt_enabled','strong','apex_rank1_changed','has_nonpositive','origin','source'):
            groups.setdefault(k+'/'+str(r[k]),[]).append(r)
    result={n:summary(v) for n,v in groups.items()}
    p=out/'vt_fill_per_query.csv'
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    doc=dict(status='scored',cohort=cohort,replay_seal_sha256=seal_sha,labels_sha256=label_sha,
             per_query_sha256=sha(p),groups=result,scope='Source/scaffold-masked development panels or class1 independent spectral references. VT strata and candidate origins do not establish class 3 or hidden-test prevalence.')
    (out/'vt_fill_metrics.json').write_text(json.dumps(doc,indent=2)+'\n');print(result['all'])
