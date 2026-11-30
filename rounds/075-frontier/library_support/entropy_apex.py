"""Replay the prepared Class 1 Koushik C15 external matching stage on exactly its measured spectra."""
from collections import Counter
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger,rdBase
from c39_request_cache import identity_function
from entropy_pair import signal_vectors,scores

WORK=Path('/kaggle/working')
A='casmi26-extlib-gnps-full'
B='casmi-2026-spectral-library-massbankharmonized'
ARM=('stock_cosine','weak_entropy')


def sha(path):
    with path.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def mounted(slug,name):
    p,=[p for p in Path('/kaggle/input').rglob(name) if slug in p.parts]
    return p


def vector(mz,it):
    root=np.sqrt(it);root/=np.linalg.norm(root)+1e-12
    return signal_vectors((mz,root))


def run(scratch):
    from apex_source import references,queries_and_mass,calc_cosine
    RDLogger.DisableLog('rdApp.*');assert rdBase.rdkitVersion=='2026.03.3'
    expected=json.loads((scratch/'source_model.json').read_bytes())
    actual={name:sha(mounted(A if n=='A' else B,name)) for name,n in [('ext_meta.parquet','A'),('ext_mz.npy','A'),('ext_in.npy','A'),('spectra.parquet','B')]}
    if actual!=expected['library_sha256']:raise ValueError('The actual external banks changed')
    panel=scratch/'test.parquet';frame=pd.read_parquet(panel)
    assert sha(panel)=='aef188a4c89e5c0ec4dea361f793557edd51950fdbbbf33823b727fc5429f09c' and len(frame)==184 and frame.molecule_id.nunique()==48
    refs,detail=references();refs.sort(key=lambda r:r[1]);masses=np.array([r[1] for r in refs])
    queries,mass_ok=queries_and_mass(frame);identity=identity_function()
    @lru_cache(8000)
    def ref_vec(i):return vector(refs[i][2],refs[i][3])
    def propose(pair,mid):
        if pair is None:return dict(s=None,rank=0,cos=None,entropy=None,pair=None,mass_ok=None)
        cos,ent,scan,rid,k,ref=pair
        s=ref[5];ok=bool(mass_ok(s,mid));rank=0 if not ok else (1 if cos>=.80 else (2 if cos>=.72 else 0))
        return dict(s=s,rank=rank,cos=cos,entropy=ent,pair=[scan,ref[7],int(ref[8])],peaks=k,mass_ok=ok)
    seal={};attempts=0;aligned=0;unsafe=0
    for mid,qset in queries.items():
        best={};best_cos=None;best_entropy=None
        for j,q in enumerate(qset):
            qv=vector(q['mz'],q['it']);prec=q['prec'];tol=prec*1e-5+.002
            lo=np.searchsorted(masses,prec-tol,'left');hi=np.searchsorted(masses,prec+tol,'right')
            for i in range(lo,hi):
                ref=refs[i]
                if ref[0]!=q['mode']:continue
                attempts+=1;orig,n=calc_cosine(q['mz'],q['it'],ref[2],ref[3]);values=scores(qv,ref_vec(i))
                if (values is None)!=(n<4) or (values is not None and not np.isclose(values[0],orig,atol=2e-12,rtol=0)):
                    raise ValueError('Cosine or eligible matched peaks differ from actual Koushik C15')
                if values is None:continue
                unsafe+=int(not ref[9]);aligned+=1
                e=float(values[2]);pair=(float(orig),e,j,i,n,ref)
                if best_cos is None or orig>best_cos[0]:best_cos=pair
                if best_entropy is None or e>best_entropy[1]:best_entropy=pair
                k=identity(ref[5])
                if k:
                    if k not in best:best[k]=[(float(orig),attempts),(e,attempts)]
                    else:
                        for at,value in enumerate((orig,e)):
                            if value>best[k][at][0]:best[k][at]=(value,attempts)
        strong=best_cos is not None and best_cos[0]>=.90
        chosen=best_cos if strong else best_entropy
        def ranked(pos):
            return [[k[0],list(k[1])] for k in sorted(best,key=lambda k:(-best[k][pos][0],best[k][pos][1]))[:25]]
        seal[mid]=dict(source_rankings={'stock_cosine':ranked(0),'weak_entropy':ranked(0 if strong else 1)},
                       proposals={'stock_cosine':propose(best_cos,mid),'weak_entropy':propose(chosen,mid)},
                       candidates=len(best),strong_external_cosine=strong)
    if unsafe:
        raise ValueError(f'{unsafe} candidate pairs remained with unverifiable provenance in the original Class 1 filter; no valid controlled score')
    export=WORK/'apex_entropy_candidates.json';export.write_text(json.dumps(seal,separators=(',',':'),allow_nan=False)+'\n')
    evidence=dict(status='sealed',query_sha256=sha(panel),library_sha256=actual,original_sha256=expected['class1_cell_sha256'],counts=detail,
                  exact_cosine_pair_comparisons=attempts,matched_at_least_four_pairs=aligned,unsafe_matched_pairs=unsafe,archive_sha256=sha(export))
    (WORK/'apex_entropy_seal.json').write_text(json.dumps(evidence,indent=2)+'\n')
    labels=scratch/'score_labels.parquet';assert sha(labels)=='ded91fc71d012829020ca30b61f4d741eeea1ef615560f749088fd58bee3b083'
    data=pq.read_table(labels).to_pylist();assert len(data)==48 and {r['molecule_id'] for r in data}==seal.keys()
    per=[]
    for row in data:
        m=row['molecule_id'];truth=identity(row['truth_smiles']);assert truth is not None
        case=seal[m];rec=dict(molecule_id=m,strong_external=case['strong_external_cosine'],candidates=case['candidates'])
        for arm in ARM:
            vals=[(k,tuple(tuple(x) for x in heavy)) for k,heavy in case['source_rankings'][arm]];p=case['proposals'][arm]
            rec[arm]=vals.index(truth)+1 if truth in vals else 0;rec[arm+'_tier']=p['rank'];rec[arm+'_correct_nominee']=bool(p['s'] and identity(p['s'])==truth)
        per.append(rec)
    groups={'all':per,'weak_cosine_with_candidates':[v for v in per if not v['strong_external'] and v['candidates']]}
    result={}
    for group,values in groups.items():
        result[group]={}
        for arm in ARM:
            get=lambda p:sum(bool(p(r)) for r in values)
            result[group][arm]=dict(n=len(values),first=get(lambda r:r[arm]==1),top25=get(lambda r:r[arm]>0),
                mrr25=sum(1/r[arm] for r in values if r[arm])/max(1,len(values)),new_first=get(lambda r:r[arm]==1 and r['stock_cosine']!=1),
                lost_first=get(lambda r:r[arm]!=1 and r['stock_cosine']==1),
                tier1_correct=get(lambda r:r[arm+'_tier']==1 and r[arm+'_correct_nominee']),tier1_wrong=get(lambda r:r[arm+'_tier']==1 and not r[arm+'_correct_nominee']),
                tier2_correct=get(lambda r:r[arm+'_tier']==2 and r[arm+'_correct_nominee']),tier2_wrong=get(lambda r:r[arm+'_tier']==2 and not r[arm+'_correct_nominee']))
    out=WORK/'apex_entropy_rows.csv';pd.DataFrame(per).to_csv(out,index=False)
    report=dict(status='scored',cohort='48 hash-selected Class 1 identities and 184 spectra, subset of development NP234.',evidence=evidence,
                results=result,per_query_sha256=sha(out),num_weak_changed_nomination=sum(seal[m]['proposals']['stock_cosine']['s']!=seal[m]['proposals']['weak_entropy']['s'] for m in seal),
                scope='APEX external branch only. Strong in-pipeline library_max, original incumbent lists, downstream reordering and VT require actual native 0.511 output. No substituted internal scores or synthetic competition lists were used.')
    (WORK/'apex_entropy_result.json').write_text(json.dumps(report,indent=2)+'\n');print(result,flush=True)
