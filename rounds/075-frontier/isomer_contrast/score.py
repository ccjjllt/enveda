"""Score frozen permutations against normalized MassBank identities in a separate Kaggle job."""
from collections import Counter,defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

BLIND='enveda-075-isomer-diff-mb110'
BASE='enveda-075b-massbank-pipeline'
PANEL='enveda-075b-external-massbank-202611'
BASE_SHA='a2277d569ccf838c11cc2b8fd36cf6bcb1b6565ffbe3c4312017480eaac7c5a1'
LABEL_SHA='47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'
TAUTOMER=rdMolStandardize.TautomerEnumerator()


def pinned(slug, name, expected=None):
    path,=(p for p in Path('/kaggle/input').rglob(name) if slug in p.parts)
    if expected and sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('Changed evaluation input: '+name)
    return path


@lru_cache(maxsize=10000)
def identity(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Invalid structure in fixed roster')
    heavy=tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol()!='H').items()))
    Chem.RemoveStereochemistry(mol)
    key=Chem.MolToInchiKey(TAUTOMER.Canonicalize(mol))[:14]
    return key,heavy


def rr(rank):
    return 1./rank if rank else 0.


def summarize(rows,arm):
    groups=defaultdict(list)
    gains=losses=up=down=0
    for row in rows:
        delta=rr(row[arm])-rr(row['baseline'])
        groups[row['scaffold']].append(delta)
        gains+=int(delta>0)
        losses+=int(delta<0)
        up+=int(row[arm]==1 and row['baseline']!=1)
        down+=int(row[arm]!=1 and row['baseline']==1)
    rng=np.random.default_rng(750511)
    sums=np.array([sum(group) for group in groups.values()])
    sizes=np.array([len(group) for group in groups.values()])
    draws=rng.integers(len(groups),size=(4000,len(groups)))
    samples=sums[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    return dict(mrr25=float(np.mean([rr(r[arm]) for r in rows])),
                top1=sum(r[arm]==1 for r in rows),top5=sum(0<r[arm]<=5 for r in rows),
                top25=sum(r[arm]>0 for r in rows),new_top1=up,lost_top1=down,
                gains=gains,losses=losses,delta_mrr25=float(sums.sum()/len(rows)),
                scaffold_clusters=len(groups),paired_group_bootstrap_95=np.quantile(samples,[.025,.975]).tolist())


def main():
    if rdBase.rdkitVersion!='2026.03.3':
        raise ValueError('Unexpected RDKit version')
    RDLogger.DisableLog('rdApp.*')
    receipt=json.loads(pinned(BLIND,'isomer_contrast_blind.json').read_text())
    if receipt['status']!='sealed_blind_predictions' or receipt['candidate_slots']!=2750:
        raise ValueError('Original blind fit did not complete')
    arms=json.loads(pinned(BLIND,'isomer_contrast_predictions.json',receipt['predictions_sha256']).read_text())
    with pinned(BASE,'submission.csv',BASE_SHA).open() as f:
        ranks={r['molecule_id']:r['smiles'].split(';') for r in csv.DictReader(f)}
    if set(arms)!={k+'_'+s for k in ('observed','wrong_spectrum') for s in ('rank2','top5')}:
        raise ValueError('Missing experiment or negative control')
    for name,orders in arms.items():
        if set(orders)!=set(ranks):
            raise ValueError('Incorrect molecule IDs')
        for m,original in ranks.items():
            cap=2 if name.endswith('rank2') else 5
            if sorted(original[:cap])!=sorted(orders[m][:cap]) or original[cap:]!=orders[m][cap:]:
                raise ValueError('Candidate membership or scores outside the intervention changed')
    arms['baseline']=ranks
    rows=[]
    truths=pq.read_table(pinned(PANEL,'labels.parquet',LABEL_SHA),
                         columns=['molecule_id','candidate_id','truth_smiles']).to_pylist()
    if len(truths)!=110 or set(t['molecule_id'] for t in truths)!=set(ranks):
        raise ValueError('Unexpected labeled cohort')
    for t in truths:
        m=t['molecule_id']
        answer=identity(t['truth_smiles'])
        if answer[0]!=t['candidate_id']:
            raise ValueError('Historical scoring identity changed')
        scaffold=MurckoScaffold.GetScaffoldForMol(TAUTOMER.Canonicalize(Chem.MolFromSmiles(t['truth_smiles'])))
        core=Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)) if scaffold.GetNumAtoms() else 'acyclic'
        row={'molecule_id':m,'scaffold':core}
        for name,orders in arms.items():
            row[name]=next((i for i,s in enumerate(orders[m],1) if identity(s)==answer),0)
        rows.append(row)
    metrics={name:summarize(rows,name) for name in arms}
    base=metrics['baseline']
    if abs(base['mrr25']-0.3368516738288762)>1e-12 or [base['top1'],base['top5'],base['top25']]!=[33,41,58]:
        raise ValueError('Original score failed independent replay')
    for name in ('rank2','top5'):
        diff=np.array([rr(r['observed_'+name])-rr(r['wrong_spectrum_'+name]) for r in rows])
        metrics['observed_'+name]['delta_vs_wrong_mrr25']=float(np.mean(diff))
    output=dict(status='scored',scope='Source-disjoint 110-case MassBank development replay, not a Kaggle competition score',
                blind=receipt,metrics=metrics,per_query=rows,labels_sha256=LABEL_SHA)
    (Path('/kaggle/working')/'isomer_contrast_result.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(json.dumps(metrics),flush=True)


if __name__=='__main__':
    main()
