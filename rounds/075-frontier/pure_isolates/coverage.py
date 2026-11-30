"""Compare licensed author pure-isolate pairs to pinned competition training, pool, PubChem and VT0 snapshots."""
from collections import Counter
from functools import lru_cache
from hashlib import file_digest
import json,multiprocessing as mp,os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem import rdMolDescriptors as D
from rdkit.Chem.MolStandardize import rdMolStandardize

from c39_request_cache import identity_function
from frozen_identity import describe,generic_scaffold

ROOT=Path('/kaggle/input')
TRAIN='7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8'
MAIN='82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'
TIER=47_702_392
MSG='0c9cc50450def3f0d4fe2dc09dea1105fc15e635db8c6656bc3e3be37a3bcd95'
def find(slug,name):
    p,=(p for p in ROOT.rglob(name) if slug in p.parts);return p
def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()
def store(slug,prefix):
    mass=find(slug,prefix+'_mass.npy')
    m,off,raw=(np.load(mass.with_name(prefix+'_'+kind+'.npy'),mmap_mode='r') for kind in ('mass','off','smiles'))
    if len(off)!=len(m)+1 or off[0]!=0 or off[-1]!=len(raw):raise ValueError('Invalid stored mass/SMILES index')
    return m,off,raw

def initialize():
    global VT,PCS,identity
    RDLogger.DisableLog('rdApp.*');identity=identity_function()
    VT=store('casmi26-vt0','vt');PCS={name:store('casmi26-pubchem-popularity-prior',name) for name in ('pc','delta_pc','growth_pc')}
    if len(VT[0])!=TIER:raise ValueError('Different VT release')

def scan(store,target,mass,lower,upper):
    masses,off,buf=store
    a=int(np.searchsorted(masses,lower,'left'));b=int(np.searchsorted(masses,upper,'right'))
    hits=[];invalid=0
    for i in range(a,b):
        text=bytes(buf[int(off[i]):int(off[i+1])]).decode('ascii')
        try:
            mol=Chem.MolFromSmiles(text)
            if mol is None:invalid+=1;continue
            if tuple(sorted(Counter(x.GetSymbol() for x in mol.GetAtoms() if x.GetSymbol()!='H').items()))!=target[1]:continue
            k=identity(text)
            if k is None:invalid+=1
            elif k==target:hits.append({'row':i,'mass':float(masses[i])})
        except (ValueError,RuntimeError):invalid+=1
    return dict(scanned=b-a,matches=hits,unresolved=invalid)
def worker(d):
    m=Chem.MolFromSmiles(d['smiles']);target=identity(d['smiles']);true=D.CalcExactMolWt(m)
    shifts={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621}
    observed=d['precursor_mz']-shifts[d['adduct']]
    # Entire theoretical mass neighborhood to test database coverage, and the released Koushik measured interval.
    left,right=observed/(1+4.6e-6),observed/(1-3e-6)
    half=max(.0003,true*2e-6)
    a,b=min(left,true-half),max(right,true+half)
    vt=scan(VT,target,true,a,b);vt['observed_window_hits']=[x['row'] for x in vt['matches'] if left<=x['mass']<=right]
    # Structure-index coverage need not enumerate all 118M rows: all expected normalized exact masses have a narrow isobaric neighborhood.
    pc={name:scan(s,target,true,true-half,true+half) for name,s in PCS.items()}
    return dict(molecule_id=d['molecule_id'],adduct=d['adduct'],mass=true,measured_mass=observed,precursor_error_ppm=(observed-true)/true*1e6,
                vt=vt,pubchem=pc,raw_inchikey=Chem.MolToInchiKey(m),key=target[0],heavy=target[1],formula=D.CalcMolFormula(m))

def run(tmp,out,expected,examples=False):
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Wrong metric runtime')
    seal=tmp/'pure_isolate_receipt.json' if examples else find('enveda-075-whuf0304-isolate-source','pure_isolate_receipt.json')
    d=json.loads(seal.read_bytes());file=seal.with_name('pure_isolate_bindings.json')
    if digest(seal)!=expected or digest(file)!=d['bindings_sha256']:raise ValueError('Unsealed source data')
    rows=json.loads(file.read_bytes());source={r['molecule_id']:r for r in rows}
    idx=find('casmi26-natural-product-panel-benchmark','structures.parquet');pool=find('casmi26-v2-pool','pool_meta.parquet')
    if digest(idx)!=TRAIN or digest(pool)!=MAIN:raise ValueError('Training or pool hash changed')
    tr=pd.read_parquet(idx,columns=['inchikey14','scorer_key','scaffold']);ids=set(tr.inchikey14)|set(tr.scorer_key)
    train_scaf={generic_scaffold(s) for s in set(tr.scaffold.dropna()) if s}-{None,''}
    main=pd.read_parquet(pool,columns=['key','smiles','mass'])
    old=set(json.loads((tmp/'old_development_keys.json').read_bytes()))
    np250=set(pd.read_parquet(find('casmi26-natural-product-panel-benchmark','panel.parquet'),columns=['molecule']).molecule)
    with mp.get_context('fork').Pool(max(1,min(len(os.sched_getaffinity(0)),4)),initializer=initialize) as poolx:
        results=[]
        for r in poolx.imap_unordered(worker,rows):
            results.append(r);print('checked',r['molecule_id'],len(results),flush=True)
    normalize=identity_function()
    msg_path=find('casmi26-massspecgym','MassSpecGym.tsv')
    if digest(msg_path)!=MSG:raise ValueError('Unexpected MassSpecGym official split')
    msg=pd.read_csv(msg_path,sep='\t',usecols=['smiles','fold']).dropna().drop_duplicates()
    signatures={tuple(map(tuple,r['heavy'])) for r in results}
    msg_folds={}
    for row in msg.itertuples(index=False):
        mol=Chem.MolFromSmiles(row.smiles)
        if mol is None:continue
        for variant in Chem.GetMolFrags(mol,asMols=True):
            heavy=tuple(sorted(Counter(x.GetSymbol() for x in variant.GetAtoms() if x.GetSymbol()!='H').items()))
            if heavy not in signatures:continue
            observed=normalize(Chem.MolToSmiles(variant))
            if observed:msg_folds.setdefault(observed[0],set()).add(row.fold)
    for r in results:
        ref=source[r['molecule_id']];truth=normalize(ref['smiles']);desc=describe(ref['smiles']);k=truth[0]
        r.update(train_seen=(k in ids or r['raw_inchikey'][:14] in ids),generic_scaffold_seen_in_train=bool(desc[3] in train_scaf) if desc[3] else None,
                 massspecgym_folds=sorted(msg_folds.get(k,set())),
                 in_old_panel=k in (old|np250),scaffold=desc[3],scan=ref['scan'],injection=ref['source_injection'],
                 raw_peak_count=len(ref['peaks']))
        # Include every stored key equality as well as all candidates in a generous theoretical mass bin.
        near=main[(main.key==k)|(main.key==r['raw_inchikey'][:14])|((main.mass-r['mass']).abs()<max(.0003,r['mass']*2e-6))]
        r['main_matching_rows']=[int(i) for i,s in near.smiles.items() if normalize(s)==truth]
        r['has_pc']=any(p['matches'] for p in r['pubchem'].values())
        r['unresolved_window_structures']=r['vt']['unresolved']+sum(x['unresolved'] for x in r['pubchem'].values())
        r['outside_tested_current_tiers']=(not r['train_seen'] and not r['main_matching_rows'] and not r['vt']['matches'] and not r['has_pc'] and not r['unresolved_window_structures'])
    results.sort(key=lambda x:(int(x['scan']),x['molecule_id']))
    paths=out/'pure_isolate_coverage_rows.json';paths.write_text(json.dumps(results,indent=2)+'\n')
    counts={k:len({r['key'] for r in results if test(r)}) for k,test in {
        'normalized_structures':lambda r:True,'in_training':lambda r:r['train_seen'],'in_main_pool':lambda r:bool(r['main_matching_rows']),
        'in_pubchem_tiers':lambda r:r['has_pc'],'in_vt_raw_theory_or_measured_window':lambda r:bool(r['vt']['matches']),
        'in_native_measured_vt_window':lambda r:bool(r['vt']['observed_window_hits']),'in_old_panels':lambda r:r['in_old_panel'],
        'in_msg_train_or_val':lambda r:bool(set(r['massspecgym_folds'])&{'train','val'}),
        'absent_all_tested':lambda r:r['outside_tested_current_tiers'],'absent_all_and_old':lambda r:r['outside_tested_current_tiers'] and not r['in_old_panel'] and not r['massspecgym_folds']}.items()}
    summary=dict(status='audited',source_seal_sha256=expected,files={'per_query':digest(paths),'training_index':TRAIN,'main_pool':MAIN,'massspecgym':MSG},
                 pure_scans=len(results),unique=counts,vt_rows=TIER,
                 candidate_outside_all_and_old=[r['molecule_id'] for r in results if r['outside_tested_current_tiers'] and not r['in_old_panel'] and not r['massspecgym_folds']],
                 scope='Raw/scorer keys in published competition train index, frozen v2 main pool, three PubChem stores in +/-max(2ppm,0.0003 Da) about the neutral true mass, 47.7M VT0 in union of that theoretical window and the stock measured precursor window. Absence does not prove no public identity, no pretraining exposure, or a newly discovered compound; confirmation in the source paper is separate.')
    (out/'pure_isolate_coverage.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)
