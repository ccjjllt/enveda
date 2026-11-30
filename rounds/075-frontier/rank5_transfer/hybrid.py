"""Exact MI06 paired-budget replay from the two sealed independent physical score channels."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json,math
from pathlib import Path

import pyarrow.parquet as pq
from rdkit import Chem,rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.MolStandardize import rdMolStandardize

IN=Path('/kaggle/input');OUT=Path('/kaggle/working')
PLAN='enveda-075-mb110-fr-rank5-plan';RUN='enveda-075-mb110-fr-rank5-run';LAB='enveda-075b-external-massbank-202611'
PINS={'mb110_fr_rank5_plan.json':'89f48d0515272c7ce9f975eeb3303204c8c010b691b917a889cdba1ee647d5db',
      'mb110_fr_rank5_run.json':'042f4fad3f8caa8aac071521a4c8d0e70189b60200be0e218c4180a5834acb40',
      'labels.parquet':'47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'}
ARMS=('stock','c34','fr','two_two')
TAUT=rdMolStandardize.TautomerEnumerator()


def hash_bytes(raw):return sha256(raw).hexdigest()
def digest(obj):return hash_bytes(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode())
def read(path,h=None):
    raw=path.read_bytes()
    if h and hash_bytes(raw)!=h:raise ValueError(f'Unexpected {path.name}')
    return json.loads(raw)


def pick(slug,name):
    p,=[p for p in IN.rglob(name) if slug in p.parts]
    return p


@lru_cache(maxsize=15000)
def chem(s):
    mol=Chem.MolFromSmiles(s)
    Chem.RemoveStereochemistry(mol)
    h=','.join(f'{k}{v}' for k,v in sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum()>1).items()))
    return Chem.MolToInchiKey(TAUT.Canonicalize(mol))[:14]+'|'+h,CalcMolFormula(mol)


def run():
    assert rdBase.rdkitVersion=='2026.03.3'
    p=pick(PLAN,'mb110_fr_rank5_plan.json'); plan=read(p,PINS[p.name])
    r=pick(RUN,'mb110_fr_rank5_run.json'); run=read(r,PINS[r.name])
    assert plan['status']==run['status']=='sealed' and run['plan_sha256']==PINS[p.name]
    rosters=read(r.parent/'historical_final.json',run['files']['historical_final.json'])
    arm_rows={a:read(r.parent/(a+'_final.json'),run['files'][a+'_final.json']) for a in ('c34','fr')}
    requests={a:{t['mid']:t for t in read(p.parent/(a+'_requests.json'),plan['files'][a+'_requests.json'])} for a in ('c34','fr')}
    models={m:read(r.parent/(m+'_work')/(m+'_out.json')) for m in ('ice','gl')}
    accepted=read(p.parent/'mb110_fr_rank5_plan_per_query.json',plan['files']['mb110_fr_rank5_plan_per_query.json'])
    cache={};changed={a:dict(rosters) for a in ARMS}
    for mid,orig in rosters.items():
        q=accepted[mid];n=q['budget']
        case=dict(incumbent=orig[4],formula=chem(orig[4])[1],budget=n,accepted_spectra_hash=None,source=q['reason'],
                  nominees={a:[] for a in ARMS[1:]},cpu_pairs={},native_spectrum_count=0)
        if n:
            c,f=requests['c34'][mid],requests['fr'][mid]
            assert c['spectra']==f['spectra'] and c['cands'][0]==f['cands'][0]==orig[4]
            left,right=c['cands'][1:],f['cands'][1:]
            assert 1<=n<=4 and len(left)==len(right)==n
            assert not {chem(s)[0] for s in left}&{chem(s)[0] for s in right}
            mix=[s for pair in zip(left[:2],right[:2]) for s in pair][:n]
            case.update(accepted_spectra_hash=digest(c['spectra']),native_spectrum_count=len(c['spectra']),
                        nominees={'c34':left,'fr':right,'two_two':mix})
            for s in [orig[4],*left,*right]:
                pair=[models[m].get(mid,{}).get(s) for m in ('ice','gl')]
                if all(v is not None and math.isfinite(v) for v in pair):case['cpu_pairs'][s]=pair
            incumbent=case['cpu_pairs'].get(orig[4])
            if incumbent:
                for arm,values in case['nominees'].items():
                    for s in values:
                        scores=case['cpu_pairs'].get(s)
                        if scores and all(x>y for x,y in zip(scores,incumbent)):
                            after=list(orig);after[4]=s;changed[arm][mid]=after;break
        for a in ('c34','fr'):assert changed[a][mid]==arm_rows[a][mid]
        cache[mid]=case
    budget=sum((v['budget']+1)*v['native_spectrum_count'] for v in cache.values() if v['budget'])
    assert budget==run['logical_requests_per_arm_and_model']['fr']==663
    blob=OUT/'rank5_transfer_cache.json'
    blob.write_text(json.dumps(cache,separators=(',',':'),allow_nan=False))
    finals=OUT/'rank5_two_two_lists.json';finals.write_text(json.dumps(changed,separators=(',',':')))
    seal=dict(status='sealed',budget_per_arm_per_model=budget,cache_sha256=hash_bytes(blob.read_bytes()),rosters_sha256=hash_bytes(finals.read_bytes()),
              population=len(cache),pooled_requests=run['shared_actual_requests_per_model'],plan_sha256=PINS[p.name],run_sha256=PINS[r.name],
              policy='C1,F1,C2,F2 order, truncate to historical paired k<=4; zero if either route lacked nominees; no off-list backfill; first dual win replaces only slot 5.')
    (OUT/'rank5_two_two_seal.json').write_text(json.dumps(seal,indent=2)+'\n')
    labels=pick(LAB,'labels.parquet')
    assert hash_bytes(labels.read_bytes())==PINS[labels.name]
    table=pq.read_table(labels,columns=['molecule_id','candidate_id','truth_smiles']).to_pylist()
    per={}
    for row in table:
        mid=row['molecule_id'];truth=chem(row['truth_smiles'])[0];assert truth.split('|')[0]==row['candidate_id']
        per[mid]={'rank':{a:next((j for j,s in enumerate(xx[mid],1) if chem(s)[0]==truth),0) for a,xx in changed.items()},
                  'nominated':{a:next((j for j,s in enumerate(v,1) if chem(s)[0]==truth),0) for a,v in cache[mid]['nominees'].items()},
                  'changed':{a:changed[a][mid][4]!=changed['stock'][mid][4] for a in ARMS[1:]}}
    assert len(per)==110
    metrics={}
    for arm in ARMS:
        ranks=[r['rank'][arm] for r in per.values()]
        metrics[arm]=dict(mrr25=sum(1/v for v in ranks if v)/len(ranks),first=ranks.count(1),
                          top5=sum(0<v<=5 for v in ranks),top25=sum(bool(v) for v in ranks),
                          swaps=sum(x['changed'].get(arm,False) for x in per.values()),
                          gains=[m for m,r in per.items() if 0<r['rank'][arm]<=5 and not 0<r['rank']['stock']<=5],
                          losses=[m for m,r in per.items() if not 0<r['rank'][arm]<=5 and 0<r['rank']['stock']<=5])
    (OUT/'rank5_two_two_score.json').write_text(json.dumps(dict(scope='Retrospective frozen MB110 development panel.',seal=seal,metrics=metrics,per_query=per),indent=2)+'\n')


if __name__=='__main__':run()
