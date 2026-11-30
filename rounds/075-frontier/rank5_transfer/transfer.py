"""Same-spectrum transfer audit, then freeze new formula-conditioned FR nominations on an authentic 0.511 seal."""
from collections import Counter
from hashlib import sha256
import csv,json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import numpy as np
from rdkit import RDLogger,rdBase
from c39_request_cache import identity_function,population
from mb110_fr_rank5_plan import coarse_pool,fr_order,fr_spectra
from outsider_rule import formula


def canonical(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def run(runtime,cohort,archive,previous):
    import torch
    torch.set_num_threads(2)
    RDLogger.DisableLog('rdApp.*')
    inp,out=Path('/kaggle/input'),Path('/kaggle/working')
    sealed,=[p for p in inp.rglob(f'{cohort}_koushik_seal.json') if archive in p.parts]
    root=sealed.parent
    def read(name):return json.loads((root/name).read_bytes())
    def csv_lists(name):
        with (root/name).open(newline='') as f:return {r['molecule_id']:r['smiles'].split(';') for r in csv.DictReader(f)}
    seal=read(sealed.name)
    assert seal['status']=='sealed' and (cohort,seal['queries']) in [('np60',60),('mb110',110)]
    for name in ('koushik_stock.csv','submission_before_vt.csv'):
        assert sha256((root/name).read_bytes()).hexdigest()==seal['hashes'][name]
    inputs_used=['effective_query_spectra.parquet','four_source_lists.json','pc_lists.json','vt_lists.json',
                 'frozen_candidate_evidence.parquet','final_top5_c41_provenance.json']
    input_hashes={name:sha256((root/name).read_bytes()).hexdigest() for name in inputs_used}
    if cohort=='mb110':
        assert sha256(sealed.read_bytes()).hexdigest()=='456188fddd5d2a0a2b416076491bcf88d236cb5c6c696d6800f08026d1696e9b'
        assert input_hashes['effective_query_spectra.parquet']=='8e4255a815e74c3633a09ca0aa2742d5b0057e172bc07a333c9d9bd440cd315f'
    stock=csv_lists('koushik_stock.csv');before_vt=csv_lists('submission_before_vt.csv')
    c41=read('final_top5_c41_provenance.json')
    lanes={}
    for model in ('ice','gl'):
        filename=f'{model}_work/{model}_in.json'
        assert sha256((root/filename).read_bytes()).hexdigest()==c41['file_sha256'][filename]
        lanes[model]=population(read(filename))
    features=pd.read_parquet(root/'frozen_candidate_evidence.parquet',columns=['molecule_id','library_max','proxy_gl','processed'])
    proxies=features.loc[features.processed.astype(bool)].groupby('molecule_id').proxy_gl.max().to_dict()
    sources=read('four_source_lists.json');pc=read('pc_lists.json');vt=read('vt_lists.json')
    identity=identity_function()
    assert set(stock)==set(before_vt)==set(sources)==set(c41['library'])
    manifest={};plans={};known={}
    for mid,listing in stock.items():
        candidates=[*listing,*before_vt[mid],*pc.get(mid,{}).get('pc',[]),*vt.get(mid,{}).get('smiles',[])]
        for values in sources[mid].values():
            assert isinstance(values,list) and all(isinstance(s,str) for s in values)
            candidates.extend(values)
        known[mid]={key for s in candidates if (key:=identity(s)) is not None}
        ice,gl=[lanes[m].get(mid,{}) for m in ('ice','gl')]
        same=bool(ice.get('spectra')) and ice.get('spectra')==gl.get('spectra')
        strength=c41['library'][mid];inc=listing[4] if len(listing)>=5 else None
        f=formula(inc) if inc else None
        reason=('missing fifth' if not f else 'unequal spectra' if not same else 'strong/proxy library'
                if strength>=.9 or proxies.get(mid,True) else 'no C34 mass' if not pc.get(mid,{}).get('target') else 'eligible')
        row=dict(incumbent=inc,formula=f,reason=reason,library_max=strength,original_sources=len(known[mid]),
                 source_identities=sorted([k[0]+'|'+','.join(f'{a}{n}' for a,n in k[1]) for k in known[mid]]))
        if previous and mid in previous:
            old=previous[mid];same_inc=bool(inc) and identity(inc)==identity(old['incumbent'])
            same_formula=old['formula']==f
            spec_match=bool(same and old['accepted_spectra_hash'] and canonical(ice['spectra'])==old['accepted_spectra_hash'])
            row['historical']=dict(same_incumbent=same_inc,same_formula=same_formula,same_native_spectra=spec_match,
                                   exact_incumbent_score_in_cpu_cache=bool(spec_match and inc in old['cpu_pairs']))
            for arm in ('c34','fr','two_two'):
                row['historical'][arm]=[dict(s=s,still_novel=identity(s) not in known[mid],same_fifth_formula=formula(s)==f,
                              cpu_score_reusable=s in old['cpu_pairs'] and spec_match) for s in old['nominees'][arm]]
            c34=old['nominees']['c34']
            compatible=bool(reason=='eligible' and same_inc and same_formula and spec_match and c34
                            and inc in old['cpu_pairs'] and all(s in old['cpu_pairs'] and
                            identity(s) not in known[mid] and formula(s)==f for s in c34))
            chosen=choose(listing,c34,old['cpu_pairs'],True,formula) if compatible else None
            row['cached_c34_agreement']=dict(cache_qualified=compatible,
                    winner=chosen['worst_percentile'] if chosen else inc, fired=bool(chosen and chosen['worst_percentile']!=inc))
        if reason=='eligible':plans[mid]=dict(target=float(pc[mid]['target']),formula=f)
        manifest[mid]=row
    audit=dict(cohort=cohort,control='Koushik released v1 after virtual overlay',roster_sha256=seal['hashes']['koushik_stock.csv'],
               counts=dict(Counter(r['reason'] for r in manifest.values())),historical_cache=bool(previous),
               data='old MB110 cache only when both exact accepted spectrum arrays and comparative CPU scores are present',
               cases=manifest)
    audit_path=out/'rank5_transfer_audit.json'
    audit_path.write_text(json.dumps(audit,separators=(',',':'),allow_nan=False))
    requests=[];stats={}
    if plans:
        # A fresh model pass uses precisely the native measured spectra accepted by both branches.
        # The C34 planner requires the exact order/values of precursor and adduct columns used by the native C34.
        # Use the sealed original query parquet; the extracted evidence parquet is equivalent only on required columns.
        q=pd.read_parquet(root/'effective_query_spectra.parquet')
        assert set(q.molecule_id)==set(stock) and q.spectrum_id.is_unique
        q=q[q.molecule_id.isin(plans)]
        wide=coarse_pool(runtime,q,plans)
        import sys
        sys.path.insert(0,runtime['V3CODE'])
        from casmi.chem import score_key
        pool_keys=set(pd.read_parquet(Path(runtime['POOL_DIR'])/'pool_meta.parquet',columns=['key'])['key'])
        ff,nets,_=runtime['_f3_load'](runtime['_f3_find_assets'](inp),'cpu')
        for mid in plans:
            scans=lanes['ice'][mid]['spectra'];target_formula=plans[mid]['formula'];inc=stock[mid][4]
            ranked,detail=fr_order(wide[mid]['formulas'][target_formula],fr_spectra(scans),ff,nets,
                                   runtime['_f3_score_list'],known[mid],pool_keys,score_key,identity,target_formula)
            picks=[r['smiles'] for r in ranked[:4]]
            assert all(identity(s) not in known[mid] and formula(s)==target_formula for s in picks)
            if picks:requests.append(dict(mid=mid,cands=[inc,*picks],spectra=scans))
            stats[mid]=dict(num_nominees=len(picks),finite_literals=detail['fr_finite_literals'])
    ranked={r['mid']:r for r in requests}
    for mid in stock:
        assert mid not in ranked or ranked[mid]['cands'][0]==stock[mid][4]
    # Seal the nominations before any answer file or additional physical predictor is opened.
    def dump(name,value):
        raw=json.dumps(value,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
        (out/name).write_bytes(raw)
        return sha256(raw).hexdigest()
    files={n:dump(n,v) for n,v in [('new_fr_requests.json',requests),('new_fr_stock.json',stock)]}
    files[audit_path.name]=sha256(audit_path.read_bytes()).hexdigest()
    report=dict(status='sealed',size=seal['queries'],scope='Unseen in actual four source lists, stock and entire scored VT list. '
                'Fresh FR uses its own allowance of up to four; unlike the historical ablation it need not match C34 depth-26–100.',
                source_seal_sha256=sha256(sealed.read_bytes()).hexdigest(),cohort=cohort,requests=len(requests),
                candidate_spectra_per_model=sum(len(r['cands'])*len(r['spectra']) for r in requests),
                max_nominees=4,files=files,source_input_sha256=input_hashes,stats=stats)
    (out/'fresh_fr_plan.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['cohort'],audit['counts'],report['candidate_spectra_per_model'],flush=True)
