"""Open identities only after checking the frozen blind matching ledger."""
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT=Path('/kaggle/input')
OUT=Path('/kaggle/working')
ARMS=('stock','mass_first','A_single_sqrt','B_reported_precursor','B_reported_precursor_adduct')
SRC='enveda-075-apex-legal-library-match'
E180='enveda-075-e180-full-blind-input'
EB='enveda-075-first-formula-baseline-e180'
NB='enveda-075-np-recall-base'
RES='enveda-075b-e180-d3-reserve-panel'
COMP='enveda-casmi26-molecule-id-mass-spectra'
TAUT=rdMolStandardize.TautomerEnumerator()
ADD=('[M+H]+','[M+NH4]+','[M-H2O+H]+','[M-2H2O+H]+','[M+Na]+','[M+K]+',
     '[M-H]-','[M-H2O-H]-','[M+CH2O2-H]-','[M+Cl]-')


def locate(slug,name,optional=False):
    files=[p for p in ROOT.rglob(name) if slug.lower() in [c.lower() for c in p.parts]]
    if not files and optional:return None
    path,=files
    return path


@lru_cache(65536)
def identity(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if not mol:return None
    Chem.RemoveStereochemistry(mol)
    key=Chem.MolToInchiKey(TAUT.Canonicalize(mol))[:14]
    heavy=tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum()>1).items()))
    return key,heavy


@lru_cache(65536)
def formula(smiles):
    mol=Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None else None


def make_labels():
    blind=locate(E180,'test.parquet')
    raw=locate(RES,'e180_scan_pipeline_queries_ce.parquet')
    panel=locate(RES,'e180_fresh_d3_panel.parquet')
    for x,h in ((blind,'6fe782c57481b6fea95d1197da05ce4968c393881e3d962bcf8cdaed09b3bf7b'),
                (raw,'6b30f38cc7172d8895599502e461546471a368c99b230c27d65147517dcb692d'),
                (panel,'0d493e7127bbc0424c8de121f18ce193b5fe7884d1d6484a5888c2a571409e9a')):
        assert sha256(x.read_bytes()).hexdigest()==h
    mapping=blind_labels(blind,raw).to_dict()
    compact=pq.read_table(locate('casmi26-e180-not-in-train','e180_not_in_train.parquet'),columns=['smiles'])
    ref={r['query']:compact['smiles'][r['selected_compact_row']].as_py() for r in pq.read_table(panel).to_pylist()}
    result={}
    for mid,k in mapping.items():
        assert identity(ref[k])[0]==k
        result['e180',mid]=ref[k]
    assert sha256(NP_LABELS).hexdigest()=='ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'
    for item in pq.read_table(BytesIO(NP_LABELS),columns=['molecule_id','truth_key','truth_smiles']).to_pylist():
        assert identity(item['truth_smiles'])[0]==item['truth_key']
        result['np60',item['molecule_id']]=item['truth_smiles']
    extra=pq.read_table(locate(COMP,'train.parquet'),columns=['ingest_lib','inchikey14','adduct','normalized_smiles'],
                        filters=[('ingest_lib','in',['enveda-180','enveda-np-examples'])]).to_pandas().drop_duplicates()
    for row in extra.itertuples(index=False):
        if row.adduct not in ADD or not isinstance(row.inchikey14,str):continue
        mid='q_'+sha256(('APEX20261128|'+'|'.join([row.ingest_lib,row.inchikey14,row.adduct])).encode()).hexdigest()[:22]
        if ('enveda_adduct',mid) in result:
            if identity(row.normalized_smiles)!=identity(result['enveda_adduct',mid]):
                # Keep the exact ambiguity explicit; never choose an arbitrary side for scoring.
                result['enveda_adduct',mid]=''
        else:result['enveda_adduct',mid]=row.normalized_smiles
    return result


@lru_cache(10000)
def connectivity(s):
    mol=Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else None


def rerank(stock,candidate,score):
    if candidate is None:return stock
    k=connectivity(candidate)
    idx=next((i for i,s in enumerate(stock) if k and connectivity(s)==k),-1)
    if score>=.80:
        return ([stock[idx]]+[s for i,s in enumerate(stock) if i!=idx]) if idx>=0 else ([candidate]+stock)[:25]
    if idx in (0,1) or not stock:return stock
    return [stock[0],stock[idx],*[s for i,s in enumerate(stock) if i not in (0,idx)]] if idx>1 else (stock[:1]+[candidate]+stock[1:])[:25]


def main():
    RDLogger.DisableLog('rdApp.*');assert rdBase.rdkitVersion=='2026.03.3'
    sealpath=locate(SRC,'apex_seal.json')
    seal=json.loads(sealpath.read_bytes()); data=(sealpath.parent/'apex_candidates.json').read_bytes()
    assert seal['status']=='sealed' and sha256(data).hexdigest()==seal['candidates_sha256']
    cases=json.loads(data);labels=make_labels()
    before={}
    for name,slug in [('e180',EB),('np60',NB)]:
        path=locate(slug,'submission_pre_apex_extlib.csv',optional=True)
        if path:before[name]=dict(pd.read_csv(path,keep_default_na=False)[['molecule_id','smiles']].itertuples(index=False,name=None))
    assert set((c['cohort'],c['mid']) for c in cases)<=set(labels)
    results=[]; skipped=[]
    for case in cases:
        cohort,mid=case['cohort'],case['mid']
        sm=labels[cohort,mid];truth=identity(sm) if sm else None
        if truth is None:
            skipped.append([cohort,mid]);continue
        form=formula(sm)
        eligible=case['library_max'] is None or case['library_max']<.9
        stock=before.get(cohort,{}).get(mid)
        stock=stock.split(';') if stock else None
        for arm in ARMS:
            ranked=case['arms'][arm]
            for catalog in ('combined','A','B'):
                subset=[r for r in ranked if catalog=='combined' or r['lib']==catalog]
                won=subset[0] if subset else {}
                cf=won.get('order',[0])[0]
                accepted=bool(won and won['valid'])
                smi=won.get('s') if accepted else None
                truth_hit=bool(accepted and identity(smi)==truth)
                wrong_isomer=bool(accepted and not truth_hit and formula(smi)==form)
                # A challenging within-formula opponent clears the real four-peak and >=0.72 gates.
                hard=any(r['valid'] and identity(r['s']) is not None and identity(r['s'])!=truth
                         and formula(r['s'])==form for r in subset)
                data_row=dict(cohort=cohort,mid=mid,origin=case['origin'],adducts=';'.join(case['adducts']),arm=arm,
                    catalog=catalog,eligible=eligible,known_lib_gate=case['library_max'] is not None,
                    high=int(accepted and cf>=.80),high_correct=int(truth_hit and cf>=.80),
                    high_wrong=int(accepted and cf>=.80 and not truth_hit),
                    high_wrong_isomer=int(wrong_isomer and cf>=.80),
                    tail_trigger=int(accepted and cf<.80),tail_correct=int(truth_hit and cf<.80),
                    illegal_winner=int(bool(won and not won['valid'])),hard_window=hard)
                if catalog=='combined' and stock is not None:
                    def rr(xs):
                        return next((1/i for i,x in enumerate(xs,1) if identity(x)==truth),0.)
                    proposal=rerank(stock,smi,cf) if eligible else stock
                    data_row.update(pre_rr=rr(stock),rr=rr(proposal),rank1_changed=stock[:1]!=proposal[:1])
                results.append(data_row)
    frame=pd.DataFrame(results)
    cols=['high','high_correct','high_wrong','high_wrong_isomer','tail_trigger','tail_correct','illegal_winner']
    def totals(group):
        out={k:int(group[k].sum()) for k in cols}
        out['queries']=len(group); out['hard_windows']=int(group.hard_window.sum())
        if 'rr' in group and group.rr.notna().any():out['archived_mrr25']=float(group.rr.mean())
        return out
    groups={}
    for keys,g in frame.groupby(['cohort','arm','catalog']):
        groups['/'.join(keys)]={'all':totals(g),'eligible':totals(g[g.eligible]),'isomer_windows':totals(g[g.hard_window])}
    for keys,g in frame[frame.catalog=='combined'].groupby(['cohort','adducts','arm']):
        groups['adduct/'+'/'.join(keys)]=totals(g[g.eligible])
    for keys,g in frame[frame.catalog=='combined'].groupby(['cohort','origin','arm']):
        groups['source/'+'/'.join(keys)]=totals(g[g.eligible])
    paired=[]
    for cohort,g in frame[(frame.catalog=='combined')&frame.eligible].groupby('cohort'):
        base=g[g.arm=='stock'].set_index('mid')
        for arm in ARMS[1:]:
            x=g[g.arm==arm].set_index('mid').loc[base.index]
            diff=dict(cohort=cohort,arm=arm,n=len(x),new_high=int(((x.high==1)&(base.high==0)).sum()),
                      new_correct_high=int(((x.high_correct==1)&(base.high_correct==0)).sum()),
                      lost_correct_high=int(((x.high_correct==0)&(base.high_correct==1)).sum()),
                      new_wrong_high=int(((x.high_wrong==1)&(base.high_wrong==0)).sum()),
                      lost_wrong_high=int(((x.high_wrong==0)&(base.high_wrong==1)).sum()))
            if 'rr' in x and x.rr.notna().any():diff['eligible_archived_delta_mrr']=float((x.rr-base.rr).mean())
            paired.append(diff)
    final=dict(status='scored',seal=seal,ambiguous_truth_excluded=skipped,results=groups,paired=paired,
               notes='Enveda adduct probes are stratified repeated identities from the public competition training spectra; '
               'no internal library selector is available there. Historical E180 and NP60 eligible scores use archived pre-APEX lists only when available.')
    (OUT/'apex_score.json').write_text(json.dumps(final,indent=2,allow_nan=False)+'\n')
    frame.to_csv(OUT/'apex_cases.csv',index=False)
    print(paired,flush=True)


if __name__=='__main__':main()
