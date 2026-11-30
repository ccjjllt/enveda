"""Compare fixed c1 boundaries and, if informative and recoverable, the upstream recorded-adduct gate."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import pandas as pd
from public_merge import merge
from revised_merge import merge as alternate_merge
from vt_controls import RULE,digest,read_rows

SNAPSHOT={'status':'sealed','hash':'d92c126ce5c9b5ea6c177192a5afa164c824d11cc8818c07ccca274a8699b147',
          'vt_lists.json':'3ecde4bc8cfce949c0f87dedf646cde69f3c67001eda2187b3b08fd637d5e2b8',
          'submission.csv':'7bf55a16975f9873e0edf68a29b421898907d579860d0f305a30590efe2fc76c'}


def fit_original(c,cache,work,query,models):
    q=work/'aprior_audit.json'
    if not q.is_file():return None,{'state':'unavailable','reason':'Missing actual historical APRIOR audit'}
    audit=json.loads(q.read_bytes())
    if c=='class1':
        # Class1 explicitly deletes every Enveda source; no fitted empirical Enveda-180 prior exists.
        if audit.get('status')!='applied' and not audit.get('train_molecules') and (audit.get('status')=='disabled' or 'stack' in str(audit.get('exception','')).lower()):
            return None,{'state':'confirmed_no_model','reason':'Full native run with all Enveda-source rows excluded; APRIOR audit confirms no trained state, so original AXV falls back to native merge','original_audit':audit}
        return None,{'state':'unavailable','reason':'Class1 source filter excludes APRIOR training rows, but native fallback cannot be bound to the available audit','original_audit':audit}
    if audit.get('status')!='applied' or audit.get('train_molecules',0)<=0:
        return None,{'state':'unavailable','reason':'Native APRIOR full fit absent or disabled','original_audit':audit}
    raw,=[p for p in Path('/kaggle/input').rglob('train.parquet') if any(s.lower()=='enveda-casmi26-molecule-id-mass-spectra' for s in p.parts)]
    if digest(raw)!='9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98':raise ValueError('Different raw training version')
    path=raw
    if c!='smoke':
        import four_reference_mask as mask
        idx,=[p for p in Path('/kaggle/input').rglob('structures.parquet') if 'casmi26-identity-disjoint-validation-folds' in p.parts]
        if digest(idx)!='7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8':raise ValueError('Different input identity scaffold index')
        stats=mask.filter_train(raw,idx)
        if stats!=json.loads((work/'four_reference_audit.json').read_bytes()):raise ValueError('Reference filtering did not match the archived same-run counts')
        path=cache/'train.parquet'
    fit,info=models.ap_train(path,n_train=60000,trees=300,seed=0)
    for k in ('engine','train_molecules','label_rates'):
        if audit.get(k)!=info[k]:raise ValueError('Refit differs from historical native APRIOR: '+k)
    seen=query.groupby(query['molecule_id'].astype(str)).adduct.agg(lambda x:set(map(str,x)))
    models._AXV_STATE=(fit,lru_cache(maxsize=30000)(models._ap_featurizer()),seen)
    return models,dict(state='reconstructed',original_audit=audit,training=info)


def run(c,tmp,out,source,query_sha,source_ref,bound_seal):
    from author_axv import _axv_merge
    import author_axv as author
    work,=[p.parent for p in Path('/kaggle/input').rglob('vt_lists.json') if source in p.parts]
    vt_path=work/'vt_lists.json';R=json.loads(vt_path.read_bytes());pre_path=work/'submission_before_vt.csv';stock_path=work/('submission.csv' if c=='smoke' else 'koushik_stock.csv')
    pre,stock=read_rows(pre_path),read_rows(stock_path);q=tmp/'test.parquet'
    assert digest(q)==query_sha and set(pre)==set(stock) and R.keys()<=pre.keys()
    if c=='smoke':
        audit,=[p for p in Path('/kaggle/input').rglob('vt_fill_seal.json') if 'enveda-075-vt-fill-smoke' in p.parts]
        if digest(audit)!=SNAPSHOT['hash'] or digest(vt_path)!=SNAPSHOT['vt_lists.json'] or digest(stock_path)!=SNAPSHOT['submission.csv']:raise ValueError('Smoke fixture differs')
        assert len(pre)==400 and len(R)==12
    else:
        native=json.loads((work/(c+'_koushik_seal.json')).read_bytes())
        if native['status']!='sealed' or native['queries_sha256']!=query_sha or native['hashes'][stock_path.name]!=digest(stock_path) or native['hashes'][pre_path.name]!=digest(pre_path):raise ValueError('Missing frozen native panel')
        if native['virtual']['neural_weights']!=[.125,.375,.15] or native['virtual']['failures']!=0:raise ValueError('Native neural source differs')
        assert len(pre)==len(R)=={'np60':60,'mb110':110,'class1':48}[c]
    from vt_controls import ARMS
    if ARMS['stock']!=RULE:raise ValueError('Public stock rule differs')
    ev=work/'frozen_candidate_evidence.parquet';pr=work/'submission_pre_apex_extlib.csv';pu=work/'submission_pre_uniq.csv'
    lib=pd.read_parquet(ev,columns=['molecule_id','library_max']).groupby('molecule_id').library_max.max().to_dict()
    pre_ext=read_rows(pr);cur=read_rows(pu) if pu.exists() else {};query=pd.read_parquet(q,columns=['molecule_id','ionization_mode','adduct'])
    pos=query.assign(p=query.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
    assert set(pre)==set(pos)
    cases={};counts=Counter();levels={'low':1.25,'stock':1.5,'high':2.}
    for m,text in pre.items():
        tower=[s for s in text.split(';') if s][:25];d=R.get(m)
        active=bool(lib.get(m,0)>=.825 or pre_ext.get(m,text).split(';')[0]!=cur.get(m,text).split(';')[0] or not pos.get(m,False))
        arms={a:merge(tower,d,dict(RULE,c1=t)) if active and d is not None else list(tower) for a,t in levels.items()}
        for a,t in levels.items():
            if active and d is not None and alternate_merge(tower,d,dict(RULE,c1=t))!=arms[a]:raise ValueError('Two released merge implementations disagree')
        if ';'.join(arms['stock'])!=stock[m]:raise ValueError('Paired Koushik baseline differs')
        counts['exact_stock_rows']+=1
        if d is None:continue
        if len(d.get('sn',[]))!=min(len(d['smiles']),40):raise ValueError('Missing archived neural head')
        counts['true_vt_rows']+=1;counts['active']+=int(active)
        have=set(k for k in d.get('tower_keys',[]) if k);j=next((j for j,k in enumerate(d['keys'][:40]) if k not in have),None)
        for a in ('low','high'):
            counts[a+'_changes_head']+=int(arms[a][0]!=arms['stock'][0]);counts[a+'_changes_list']+=int(arms[a]!=arms['stock'])
        possible=arms['low']!=arms['stock'] or arms['high']!=arms['stock'];head=len({z[0] for z in arms.values()})>1
        counts['any_boundary_changes_list']+=int(possible);counts['any_boundary_changes_head']+=int(head)
        cases[m]=dict(before=tower,vt_enabled=active,first_new_index=j,first_new_smiles=d['smiles'][j] if j is not None else None,
                      low=arms['low'],stock=arms['stock'],high=arms['high'],possible=possible)
    if not counts['any_boundary_changes_list']:
        fitted=None;info=dict(state='mathematically_invariant',reason='Every allowed upstream gate produces the same list on every active query')
    else:fitted,info=fit_original(c,tmp,work,query,author)
    for m,r in cases.items():
        tower=r['before'];d=R[m]
        if not r['vt_enabled'] or (not r['possible'] and (c=='smoke' or fitted is None)):
            r['actual']=r['stock'];r['actual_method']='invariant'
        elif info['state']=='confirmed_no_model':
            r['actual']=r['stock'];r['actual_method']='verified_original_missing_state_fallback'
        elif fitted is None:
            r['actual']=None;r['actual_method']='not_reconstructed'
        else:
            result=_axv_merge(merge,m,tower,d,RULE,True);r['actual']=result;r['actual_method']='original_axv_fit'
            delta=fitted._axv_delta(m,tower,d['smiles'][:40]);j=r['first_new_index'];x=delta[1][j] if delta is not None and j is not None else 0.
            r['delta']=float(x);r['actual_c1']=1.25 if x>=.5 else (2. if x<=-1.5 else 1.5)
            if result!=r[{1.25:'low',1.5:'stock',2.:'high'}[r['actual_c1']]]:raise ValueError('Author AXV and verified coefficient disagree')
        if r['actual'] is not None:
            counts['determined_actual']+=1;counts['actual_changes_head']+=int(r['actual'][0]!=r['stock'][0]);counts['actual_changes_list']+=int(r['actual']!=r['stock'])
    f=out/'axv_ranks.json';f.write_text(json.dumps(cases,separators=(',',':'),allow_nan=False)+'\n')
    report=dict(status='sealed',cohort=c,source=source_ref,inputs={p.name:digest(p) for p in (pre_path,stock_path,q,ev,pr,pu,vt_path) if p.exists()},
        verified_vt_fill_smoke_sha256=SNAPSHOT['hash'],paired_bounds_smoke_sha256=bound_seal,counts=dict(counts),native_aprior=info,
        ranks_sha256=digest(f),protocol='Only rank-one c1 varies. Unconditional c1=1.25,1.5,2.0 are sensitivity bounds, not adduct predictions. Actual is separately derived only if invariant under all values or rebuilt from the original same-source and query-filtered input. Smoke is a controls/trigger check only.')
    (out/'axv_seal.json').write_text(json.dumps(report,indent=2)+'\n');print(counts,info.get('state'),flush=True)
