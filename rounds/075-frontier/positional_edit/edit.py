"""Bounded substituent migration among formula-preserving attachment sites on frozen search results."""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT=Path('/kaggle/input')
WORK=Path('/kaggle/working')
NP_BASE='enveda-075-final-native-top5'
MB_BASE='enveda-075b-massbank-pipeline'
NP_SHA='63ffdf07ead065032218caf9ad079502c3be79944a94f42fe77a00b8cc0b47fe'
MB_SHA='a2277d569ccf838c11cc2b8fd36cf6bcb1b6565ffbe3c4312017480eaac7c5a1'
CAP=64
PER_SEED_ATTEMPTS=48
TAUT=rdMolStandardize.TautomerEnumerator()


def pinned(slug, name, digest):
    path,=(p for p in ROOT.rglob(name) if slug in p.parts)
    if sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('Source fingerprint mismatch: '+name)
    return path


@lru_cache(maxsize=60000)
def metric(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Invalid archived SMILES')
    Chem.RemoveStereochemistry(mol)
    heavy=Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum()>1)
    key=Chem.MolToInchiKey(TAUT.Canonicalize(mol))[:14]
    if len(key)!=14:
        raise ValueError('Invalid competition key')
    return key+'|'+','.join(f'{a}{heavy[a]}' for a in sorted(heavy))


def fixed_lists():
    natural=json.loads(pinned(NP_BASE,'historical_final.json',NP_SHA).read_text())
    with pinned(MB_BASE,'submission.csv',MB_SHA).open() as file:
        massbank={r['molecule_id']:r['smiles'].split(';') for r in csv.DictReader(file)}
    if (len(natural),sum(map(len,natural.values())),len(massbank),sum(map(len,massbank.values())))!=(60,1476,110,2750):
        raise ValueError('Frozen panel populations changed')
    return {'NP60':natural,'MB110':massbank}


def movable(atom):
    return atom.GetAtomicNum() in {7,8,9,16,17,35,53} or (
        atom.GetAtomicNum()==6 and atom.GetDegree()==1 and atom.GetTotalNumHs()==3)


def operations(mol):
    """Move a terminal methyl or heteroatom-linked moiety to another neutral carbon bearing H."""
    distances=Chem.GetDistanceMatrix(mol)
    rings=[set(ring) for ring in mol.GetRingInfo().AtomRings()]
    moves=[]
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType()!=Chem.BondType.SINGLE:
            continue
        i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        for old,sub in ((i,j),(j,i)):
            a,w=mol.GetAtomWithIdx(old),mol.GetAtomWithIdx(sub)
            if a.GetAtomicNum()!=6 or a.GetFormalCharge() or not movable(w):
                continue
            # Restrict attachment chemistry to aromatic or saturated neutral carbons.
            if not a.GetIsAromatic() and a.GetHybridization()!=Chem.HybridizationType.SP3:
                continue
            for target in mol.GetAtoms():
                t=target.GetIdx()
                if (target.GetAtomicNum()!=6 or target.GetFormalCharge() or target.GetTotalNumHs()<1
                        or a.GetIsAromatic()!=target.GetIsAromatic() or a.GetHybridization()!=target.GetHybridization()
                        or t in (old,sub) or mol.GetBondBetweenAtoms(t,sub) is not None):
                    continue
                dist=int(distances[old,t])
                if dist not in (1,2,3) or distances[sub,t]!=dist+1:
                    continue
                if (a.IsInRing() or target.IsInRing()) and not any(old in ring and t in ring for ring in rings):
                    continue
                family='aromatic' if a.GetIsAromatic() else 'saturated'
                kind='methyl' if w.GetAtomicNum()==6 else 'hetero'
                moves.append((family,kind,dist,old,sub,t))
    return sorted(moves,key=lambda m:(m[1]!='hetero',m[2],m[0]!='aromatic',m[3:]))


@lru_cache(maxsize=8000)
def edit_seed(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Invalid seed')
    if len(Chem.GetMolFrags(mol))!=1 or Chem.GetFormalCharge(mol) or mol.GetNumHeavyAtoms()>100:
        return (),0
    Chem.RemoveStereochemistry(mol)
    mol=Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    formula=rdMolDescriptors.CalcMolFormula(mol)
    baseline=Chem.MolToSmiles(mol)
    proposed={}
    attempts=0
    for family,kind,dist,old,sub,t in operations(mol)[:PER_SEED_ATTEMPTS]:
        attempts+=1
        graph=Chem.RWMol(mol)
        graph.RemoveBond(old,sub)
        graph.AddBond(t,sub,Chem.BondType.SINGLE)
        try:
            Chem.SanitizeMol(graph)
        except (ValueError,RuntimeError):
            continue
        if len(Chem.GetMolFrags(graph))!=1 or rdMolDescriptors.CalcMolFormula(graph)!=formula:
            continue
        new=Chem.MolToSmiles(graph)
        if new!=baseline and new not in proposed:
            proposed[new]=(family,kind,dist)
    return tuple(proposed.items()),attempts


def roster(seed_list):
    incumbents={metric(s) for s in seed_list}
    seeds={}
    for rank,s in enumerate(seed_list,1):
        seeds.setdefault(metric(s),(rank,s))
    provenance=defaultdict(dict)
    attempts=0
    for rank,s in seeds.values():
        products,used=edit_seed(s)
        attempts+=used
        for new,op in products:
            provenance[new][rank]=op
    # Consensus and per-parent round-robin are fixed before reading answers.
    def order(item):
        s,parents=item
        best=min((k!='hetero',d,f!='aromatic',r) for r,(f,k,d) in parents.items())
        return -len(parents),best,sha256(s.encode()).hexdigest()
    multi=sorted(((s,r) for s,r in provenance.items() if len(r)>1),key=order)
    singleton=defaultdict(list)
    for s,parents in provenance.items():
        if len(parents)==1:
            singleton[next(iter(parents))].append((s,parents))
    groups=[sorted(singleton[r],key=order) for r in sorted(singleton)]
    sequence=[*multi]
    for depth in range(max(map(len,groups),default=0)):
        sequence.extend(group[depth] for group in groups if depth<len(group))
    chosen=[]
    seen=set(incumbents)
    for s,parents in sequence:
        key=metric(s)
        if key in seen:
            continue
        seen.add(key)
        # Keys undergo the exact competition tautomer and connectivity normalization.
        chosen.append({'smiles':s,'key':key,'supporting_seed_ranks':sorted(parents),
                       'operation_examples':{str(r):op for r,op in sorted(parents.items())[:2]}})
        if len(chosen)==CAP: break
    return dict(seed_keys=[metric(s) for s in seed_list],attempts=attempts,
                raw_distinct_before_shortlist=len(provenance),novel=chosen)


def main():
    if rdBase.rdkitVersion!='2026.03.3': raise ValueError('Contest RDKit is required')
    RDLogger.DisableLog('rdApp.*')
    panels=fixed_lists()
    outputs={}
    counts={}
    for name,queries in panels.items():
        rows={}
        for i,(m,s) in enumerate(sorted(queries.items()),1):
            rows[m]=roster(s)
            if i%25==0: print(name,i,flush=True)
        outputs[name]=rows
        counts[name]=dict(queries=len(rows),slots=sum(len(q['novel']) for q in rows.values()),
                          enabled=sum(bool(q['novel']) for q in rows.values()),
                          attempted_edits=sum(q['attempts'] for q in rows.values()))
    path=WORK/'positional_edit_shortlist.json'
    path.write_text(json.dumps(outputs,separators=(',',':')))
    receipt=dict(status='blind_sealed',baseline_sha256={'NP60':NP_SHA,'MB110':MB_SHA},
                 candidate_cap=CAP,per_seed_attempt_cap=PER_SEED_ATTEMPTS,
                 source='only frozen top25 SMILES; no measured spectra, labels, or external structure bank',
                 counts=counts,shortlist_sha256=sha256(path.read_bytes()).hexdigest(),rdkit=rdBase.rdkitVersion)
    (WORK/'positional_edit_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    main()
