"""Reverse non-ring carboxylic esters/amides, then explicitly reassemble neutral records."""
from collections import Counter
from functools import lru_cache
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

TAUT=rdMolStandardize.TautomerEnumerator()
MIN_HEAVY=6


def composition(mol):
    return tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum()>1).items()))


def identifier(mol):
    copy=Chem.Mol(mol)
    Chem.RemoveStereochemistry(copy)
    key=Chem.MolToInchiKey(TAUT.Canonicalize(copy))[:14]
    if len(key)!=14:raise ValueError('Invalid competition connectivity key')
    return key+'|'+','.join(k+':'+str(n) for k,n in composition(copy))


def clean_text(mol):
    m=Chem.Mol(mol);Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def neutral_component(mol):
    return mol is not None and len(Chem.GetMolFrags(mol))==1 and Chem.GetFormalCharge(mol)==0


def acid_carbon(mol,c,x):
    atom=mol.GetAtomWithIdx(c)
    if atom.GetAtomicNum()!=6 or atom.GetIsAromatic() or atom.GetFormalCharge()!=0:return False
    others=[a for a in atom.GetNeighbors() if a.GetIdx()!=x]
    carbonyl=[a for a in others if a.GetAtomicNum()==8 and a.GetFormalCharge()==0 and
              mol.GetBondBetweenAtoms(c,a.GetIdx()).GetBondType()==Chem.BondType.DOUBLE]
    return len(carbonyl)==1 and all(a.GetIdx()==carbonyl[0].GetIdx() or a.GetAtomicNum() in (1,6) for a in others)


def donor(mol,i,kind):
    a=mol.GetAtomWithIdx(i)
    if a.GetAtomicNum()!=(8 if kind=='ester' else 7) or a.GetFormalCharge()!=0 or a.GetIsAromatic() or a.GetTotalNumHs()<1:
        return False
    neighbors=[n for n in a.GetNeighbors() if n.GetAtomicNum()!=1]
    if not neighbors or (kind=='ester' and len(neighbors)!=1):return False
    for n in neighbors:
        if n.GetAtomicNum()!=6 or mol.GetBondBetweenAtoms(i,n.GetIdx()).GetBondType()!=Chem.BondType.SINGLE:return False
        # Exclude carboxylic OH and amide/imide N; the released partner must be an alcohol/phenol/amine.
        if any(b.GetBondType()==Chem.BondType.DOUBLE and b.GetOtherAtom(n).GetAtomicNum() in (7,8,16) for b in n.GetBonds()):
            return False
    return True


@lru_cache(maxsize=6000)
def parent_sites(a_text,x_text,kind):
    acid=Chem.MolFromSmiles(a_text);partner=Chem.MolFromSmiles(x_text)
    pairs=[]
    for oxygen in acid.GetAtoms():
        if oxygen.GetAtomicNum()!=8 or oxygen.GetFormalCharge()!=0 or oxygen.GetTotalNumHs()!=1 or oxygen.GetDegree()!=1:continue
        c=oxygen.GetNeighbors()[0].GetIdx();o=oxygen.GetIdx()
        if acid.GetBondBetweenAtoms(c,o).GetBondType()==Chem.BondType.SINGLE and acid_carbon(acid,c,o):
            pairs.append((c,o))
    xs=[a.GetIdx() for a in partner.GetAtoms() if donor(partner,a.GetIdx(),kind)]
    products={}
    for c,o in pairs:
        for xi in xs:
            join=Chem.RWMol(Chem.CombineMols(acid,partner));x=acid.GetNumAtoms()+xi
            atom=join.GetAtomWithIdx(x);atom.SetNumExplicitHs(atom.GetTotalNumHs()-1);atom.SetNoImplicit(True)
            join.AddBond(c,x,Chem.BondType.SINGLE);join.RemoveAtom(o)
            try:
                product=join.GetMol();Chem.SanitizeMol(product);key=identifier(product)
            except (RuntimeError,ValueError):continue
            products.setdefault(key,dict(acid_carbon=c,removed_oh=o,partner_atom=xi,product=clean_text(product)))
    return products


def cuts(text):
    mol=Chem.MolFromSmiles(text)
    if not neutral_component(mol):return [],'target_not_single_neutral'
    Chem.RemoveStereochemistry(mol)
    truth=identifier(mol);routes=[]
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType()!=Chem.BondType.SINGLE:continue
        for ci,xi in ((bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()),(bond.GetEndAtomIdx(),bond.GetBeginAtomIdx())):
            x=mol.GetAtomWithIdx(xi)
            if x.GetAtomicNum() not in (7,8) or x.GetFormalCharge()!=0 or not acid_carbon(mol,ci,xi):continue
            kind='ester' if x.GetAtomicNum()==8 else 'amide'
            work=Chem.RWMol(mol);work.RemoveBond(ci,xi)
            ox=Chem.Atom(8);ox.SetNumExplicitHs(1);ox.SetNoImplicit(True);oi=work.AddAtom(ox);work.AddBond(ci,oi,Chem.BondType.SINGLE)
            xa=work.GetAtomWithIdx(xi);xa.SetNumExplicitHs(x.GetTotalNumHs()+1);xa.SetNoImplicit(True)
            try:
                product=work.GetMol();Chem.SanitizeMol(product)
                if not donor(product,xi,kind):continue
                mapping=[];pieces=Chem.GetMolFrags(product,asMols=True,sanitizeFrags=True,fragsMolAtomMapping=mapping)
                if len(pieces)!=2:continue
                acid,partner=[next(f for f,inds in zip(pieces,mapping) if i in inds) for i in (ci,xi)]
                if not all(neutral_component(f) and f.GetNumHeavyAtoms()>=MIN_HEAVY for f in (acid,partner)):continue
                a,d=clean_text(acid),clean_text(partner)
            except (ValueError,RuntimeError):continue
            forward=parent_sites(a,d,kind).get(truth)
            routes.append(dict(bond=bond.GetIdx(),acyl_carbon=ci,heteroatom=xi,kind=kind,acid_smiles=a,partner_smiles=d,
                acid_identity=identifier(acid),partner_identity=identifier(partner),acid_heavy=acid.GetNumHeavyAtoms(),
                partner_heavy=partner.GetNumHeavyAtoms(),cut_reassembled=forward is not None,cut_reassembly=forward))
    return routes,'ok'
