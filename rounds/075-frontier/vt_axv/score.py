"""Independently score real held-out native lists; use the two outer c1 controls only as sensitivity bounds."""
import csv
from hashlib import file_digest
import json
from pathlib import Path
import pandas as pd
from c39_request_cache import identity_function


def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def grade(tmp,out,c,ref,seal_sha,label_sha):
    found,=[p for p in Path('/kaggle/input').rglob('axv_seal.json') if ref in p.parts];label=tmp/'labels.parquet';rankfile=found.with_name('axv_ranks.json')
    seal=json.loads(found.read_bytes());assert seal['status']=='sealed' and seal['cohort']==c and digest(found)==seal_sha and digest(rankfile)==seal['ranks_sha256'] and digest(label)==label_sha
    cases=json.loads(rankfile.read_bytes());frame=pd.read_parquet(label);assert frame.molecule_id.is_unique and set(frame.molecule_id)==set(cases)
    identity=identity_function();rows=[]
    for row in frame.itertuples(index=False):
        r=cases[row.molecule_id];target=identity(row.truth_smiles);assert target and target[0]==row.truth_key
        def at(name):
            if r[name] is None:return None
            return next((i for i,s in enumerate(r[name],1) if identity(s)==target),0)
        rows.append(dict(molecule_id=row.molecule_id,source=row.source,possible=r['possible'],actual_method=r['actual_method'],**{k:at(k) for k in ('low','stock','high','actual')}))
    metrics={}
    for a in ('low','stock','high','actual'):
        if any(r[a] is None for r in rows):metrics[a]={'status':'not_wholly_reconstructed'};continue
        rr=lambda k:sum(1/r[k] for r in rows if r[k])/len(rows)
        metrics[a]=dict(n=len(rows),mrr25=rr(a),delta_mrr25=rr(a)-rr('stock'),first=sum(r[a]==1 for r in rows),new_first=sum(r[a]==1 and r['stock']!=1 for r in rows),lost_first=sum(r[a]!=1 and r['stock']==1 for r in rows))
    f=out/'axv_rows.csv'
    with f.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'axv_result.json').write_text(json.dumps(dict(status='scored',cohort=c,seal=seal_sha,rows=digest(f),metrics=metrics),indent=2)+'\n')
