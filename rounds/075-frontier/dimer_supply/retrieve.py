"""Rank symmetric covalent C–C homodimers from two independently frozen monomer catalogs."""
from collections import defaultdict
import csv
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors

H=1.00782503223
ION={'[M+H]+':1.00727646662,'[M-H]-':-1.00727646662}
POOL='82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'
COCONUT='74582c17f34ce33ea8ff27ba721a7bcfb654e2521aa94d6d3caf53f19159187a'
WINDOW='enveda-075-vt0-coverage-window'


def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def pinned(slug,name,hash_value):
    p,=(p for p in Path('/kaggle/input').rglob(name) if slug in p.parts)
    if digest(p)!=hash_value:raise ValueError('Changed input: '+name)
    return p


def peaks(mz,intensity,precursor):
    x,y=np.asarray(mz,dtype=float),np.asarray(intensity,dtype=float)
    good=np.isfinite(x)&np.isfinite(y)&(x>0)&(y>0)&(x<precursor-.5)
    x,y=x[good],y[good]
    if len(x)<4:return None
    keep=y>=.005*y.max()
    x,y=x[keep],y[keep]
    ii=np.argsort(-y,kind='stable')[:80]
    weights=np.sqrt(y[ii])
    return (x[ii],weights/weights.sum()) if len(ii)>=4 else None


def query_inputs(scratch):
    p=pinned(WINDOW,'vt0_window_ranges.json','f68602bbfbb68cfffbe4d7bd00154660e3d7e9260478845f43536241b9e8fd9c')
    targets={k:v['target'] for k,v in json.loads(p.read_bytes()).items()}
    f=pinned(WINDOW,'vt0_queries.parquet','2e6f42c35dd2d0298aa6d2d83418cb25338167503be1a884e51a1cbe338ebfee')
    scans=[(r['molecule_id'],r['adduct'],r['precursor_mz'],r['ms2_mzs'],r['ms2_normalized_intensities'])
           for r in pq.read_table(f).to_pylist()]
    anon=gzip.decompress((scratch/'queries.gz').read_bytes())
    if sha256(anon).hexdigest()!='04a3a5c726d5094e2e5e7f4e3afec05f4ff655c7b64b0ac8ce8da98e4d4aad14':raise ValueError('Different two public queries')
    neutral=defaultdict(list)
    for row in json.loads(anon):
        mid='novel2:'+row['query_id'];add=row['ion_type'];m=row['precursor_mz']
        x,y=zip(*row['peaks']);scans.append((mid,add,m,x,y));neutral[mid].append(m-ION[add])
    targets.update({mid:float(np.median(v)) for mid,v in neutral.items()})
    if len(targets)!=172 or len(scans)!=271:raise ValueError('Unexpected frozen population')
    signals=defaultdict(list)
    for mid,add,m,x,y in scans:
        if add in ION:
            scan=peaks(x,y,m)
            if scan:signals[mid].append((ION[add],*scan))
    return targets,signals


def sources():
    f=pinned('casmi26-v2-pool','pool_meta.parquet',POOL)
    for batch in pq.ParquetFile(f).iter_batches(columns=['mass','smiles'],batch_size=30000):
        yield 'main',batch.column('mass').to_numpy(zero_copy_only=False),batch.column('smiles').to_pylist()
    catalog=pinned('enveda-075-coconut-2026-full-source','coconut_csv-11-2026.zip',COCONUT)
    with ZipFile(catalog) as z,z.open('coconut_csv-11-2026.csv') as stream:
        for batch in pd.read_csv(stream,usecols=['exact_molecular_weight','canonical_smiles'],chunksize=30000):
            yield 'coconut',pd.to_numeric(batch.exact_molecular_weight,errors='coerce').to_numpy(),batch.canonical_smiles.tolist()


def products(parent):
    # Add exactly one C–C bond at corresponding sites of two copies. Covalent, neutral mass 2M−2H.
    n=parent.GetNumAtoms();seen=set()
    classes=Chem.CanonicalRankAtoms(parent,breakTies=False,includeChirality=False)
    for atom,group in zip(parent.GetAtoms(),classes,strict=True):
        if group in seen or atom.GetAtomicNum()!=6 or atom.GetFormalCharge() or atom.GetTotalNumHs()<1:continue
        seen.add(group)
        i=atom.GetIdx()
        combined=Chem.RWMol(Chem.CombineMols(parent,parent))
        for j in (i,i+n):
            a=combined.GetAtomWithIdx(j)
            if a.GetNumExplicitHs()>0:a.SetNumExplicitHs(a.GetNumExplicitHs()-1)
        combined.AddBond(i,i+n,Chem.BondType.SINGLE)
        result=combined.GetMol()
        try:Chem.SanitizeMol(result)
        except (ValueError,RuntimeError):continue
        if abs(rdMolDescriptors.CalcExactMolWt(result)-(2*rdMolDescriptors.CalcExactMolWt(parent)-2*H))>1e-5:continue
        yield result


def legacy_fragments(mol):
    # A non-ring bond is a bridge. Subtree masses give both neutral pieces of every
    # single bridge cleavage in one traversal. Cap the two pieces separately with H.
    pt=Chem.GetPeriodicTable()
    masses=[pt.GetMostCommonIsotopeMass(a.GetAtomicNum())+H*a.GetTotalNumHs() for a in mol.GetAtoms()]
    total=sum(masses);previous={0:None};stack=[0];order=[];bonds={}
    while stack:
        i=stack.pop();order.append(i)
        for bond in mol.GetAtomWithIdx(i).GetBonds():
            j=bond.GetOtherAtomIdx(i)
            if j not in previous:
                previous[j]=i;bonds[j]=bond;stack.append(j)
    values=[]
    for j in reversed(order[1:]):
        bond=bonds[j]
        if not bond.IsInRing() and bond.GetBondType()==Chem.BondType.SINGLE:
            values.extend((masses[j]+H,total-masses[j]+H))
        masses[previous[j]]+=masses[j]
    return np.unique(np.asarray(values))


def fragments(mol):
    """Enumerate each capped neutral fragment composition once, independent of graph traversal order."""
    elements=sorted({1,*(a.GetAtomicNum() for a in mol.GetAtoms())})
    indices={element:i for i,element in enumerate(elements)}
    hydrogen=indices[1]
    composition=np.zeros((mol.GetNumAtoms(),len(elements)),dtype=np.int32)
    for atom in mol.GetAtoms():
        i=atom.GetIdx()
        composition[i,indices[atom.GetAtomicNum()]]+=1
        composition[i,hydrogen]+=atom.GetTotalNumHs()
    total=composition.sum(axis=0)
    predecessors={0:None};stack=[0];order=[];bridges=set()
    while stack:
        i=stack.pop();order.append(i)
        for bond in mol.GetAtomWithIdx(i).GetBonds():
            j=bond.GetOtherAtomIdx(i)
            if j in predecessors:continue
            predecessors[j]=i;stack.append(j)
            if not bond.IsInRing() and bond.GetBondType()==Chem.BondType.SINGLE:bridges.add(j)
    formulas=set()
    for j in reversed(order[1:]):
        side=composition[j]
        if j in bridges:
            for part in (side.copy(),total-side):
                part[hydrogen]+=1
                formulas.add(tuple(map(int,part)))
        composition[predecessors[j]]+=side
    pt=Chem.GetPeriodicTable()
    atom_masses=np.array([H if z==1 else pt.GetMostCommonIsotopeMass(z) for z in elements])
    return np.unique(np.array([np.dot(formula,atom_masses) for formula in sorted(formulas)],dtype=float))


def neutral_mass_from_composition(mol):
    pt=Chem.GetPeriodicTable()
    counts=defaultdict(int)
    for atom in mol.GetAtoms():
        counts[atom.GetAtomicNum()]+=1
        counts[1]+=atom.GetTotalNumHs()
    return sum(n*(H if z==1 else pt.GetMostCommonIsotopeMass(z)) for z,n in sorted(counts.items()))


def spectrum_score(neutrals,signals):
    best=0.
    if not len(neutrals):return best
    for ion,x,y in signals:
        masses=neutrals+ion
        left=np.searchsorted(masses,x-.015)
        right=np.searchsorted(masses,x+.015,side='right')
        # One measured peak for each theoretical ion, with highest-intensity match first.
        used=set();intensity=0.
        for i in np.flatnonzero(left<right):
            choices=(j for j in range(left[i],right[i]) if j not in used)
            j=min(choices,key=lambda t:abs(masses[t]-x[i]),default=None)
            if j is not None:
                used.add(j);intensity+=y[i]
        best=max(best,float(intensity))
    return best


def run(scratch,out,legacy=False):
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Wrong official chemistry runtime')
    targets,signals=query_inputs(scratch)
    centers=sorted(((target+2*H)/2,mid) for mid,target in targets.items() if target is not None and np.isfinite(target))
    axis=np.array([x[0] for x in centers])
    parents=defaultdict(dict);scanned=defaultdict(int)
    for name,masses,smiles in sources():
        scanned[name]+=len(masses)
        # Published bulk records sometimes round mass. Select a broad 0.05 Da
        # metadata window, then require exact RDKit mass on the neutral single component.
        ix=(np.searchsorted(axis,masses-.05)<np.searchsorted(axis,masses+.05,side='right'))&np.isfinite(masses)
        for i in np.flatnonzero(ix):
            text=smiles[i]
            if not isinstance(text,str) or '.' in text:continue
            p=Chem.MolFromSmiles(text)
            if p is None or Chem.GetFormalCharge(p) or any(a.GetIsotope() or a.GetNumRadicalElectrons() for a in p.GetAtoms()) or len(Chem.GetMolFrags(p))!=1:continue
            Chem.RemoveStereochemistry(p)
            mass=rdMolDescriptors.CalcExactMolWt(p);product=2*mass-2*H
            half_width=(.002+abs(product)*1.0001e-5)/2+.00001
            for _,mid in centers[np.searchsorted(axis,mass-half_width):np.searchsorted(axis,mass+half_width,side='right')]:
                if abs(product-targets[mid])<=.002+targets[mid]*1e-5:
                    parents[mid].setdefault(Chem.MolToSmiles(p),set()).add(name)
    if scanned!={'main':710701,'coconut':738793}:raise ValueError('Incomplete frozen source')
    archive={};stats={}
    for mid,target in targets.items():
        ranked={}
        for smi,origin in parents[mid].items():
            parent=Chem.MolFromSmiles(smi)
            for mol in products(parent):
                text=Chem.MolToSmiles(mol)
                if text not in ranked:
                    mass_list=legacy_fragments(mol) if legacy else fragments(mol)
                    exact=rdMolDescriptors.CalcExactMolWt(mol) if legacy else neutral_mass_from_composition(mol)
                    ranked[text]=dict(smiles=text,source=set(),monomers=set(),score=spectrum_score(mass_list,signals[mid]),
                                      error_da=abs(exact-target))
                ranked[text]['source'].update(origin);ranked[text]['monomers'].add(smi)
        for row in ranked.values():
            row['source']=sorted(row['source']);row['monomers']=sorted(row['monomers'])
        tie=lambda v:sha256(v['smiles'].encode()).hexdigest()
        ordered=sorted(ranked.values(),key=lambda v:(-v['score'],v['error_da'],tie(v)))
        archive[mid]=ordered
        stats[mid]=dict(parents=len(parents[mid]),products=len(ordered),scored_scans=len(signals[mid]))
    p=out/'dimer_supply.json.gz'
    with gzip.open(p,'wt',encoding='utf-8') as stream:json.dump(archive,stream,separators=(',',':'),allow_nan=False)
    result=dict(status='sealed',candidates_sha256=digest(p),queries=len(targets),source_rows=dict(scanned),per_query=stats,
                fragment_identity='exact-float mass (historical)' if legacy else 'integer elemental composition',
                scope='Same-site C–C homodimer of a single-component neutral catalog structure; 2M-2H precursor mass, original source mass preselection within 0.05 Da and recalculated product within 10 ppm+0.002. One-bond fragment match to real protonated/deprotonated MS2, otherwise mass order. An exploratory hypothesis informed by seeing structural motifs during source curation of two 2026 molecules.')
    (out/'dimer_seal.json').write_text(json.dumps(result,indent=2)+'\n')


def rerank(scratch,out,original_seal):
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Wrong official chemistry runtime')
    targets,signals=query_inputs(scratch)
    parent=pinned('enveda-075-covalent-homodimer-supply','dimer_seal.json',original_seal)
    old=json.loads(parent.read_bytes());archive=parent.with_name('dimer_supply.json.gz')
    if old['status']!='sealed' or digest(archive)!=old['candidates_sha256']:raise ValueError('Original candidate roster changed')
    with gzip.open(archive,'rt') as stream:cases=json.load(stream)
    if set(cases)!=set(targets):raise ValueError('Different experiment population')
    altered=0;changed_queries=0;checked=0
    for mid,rows in cases.items():
        before=[r['smiles'] for r in rows]
        for i,r in enumerate(rows):
            mol=Chem.MolFromSmiles(r['smiles'])
            masses=fragments(mol)
            if i==0:
                reverse=Chem.RenumberAtoms(mol,list(reversed(range(mol.GetNumAtoms()))))
                if not np.array_equal(fragments(reverse),masses):raise ValueError('Atom numbering changed neutral fragment masses')
                checked+=1
            score=spectrum_score(masses,signals[mid])
            altered+=abs(score-r['score'])>1e-10
            r['score']=score
            r['error_da']=abs(neutral_mass_from_composition(mol)-targets[mid])
        rows.sort(key=lambda r:(-r['score'],r['error_da'],sha256(r['smiles'].encode()).hexdigest()))
        changed_queries+=before!=[r['smiles'] for r in rows]
    path=out/'dimer_supply.json.gz'
    with gzip.open(path,'wt',encoding='utf-8') as stream:json.dump(cases,stream,separators=(',',':'),allow_nan=False)
    old.update(candidates_sha256=digest(path),original_candidates_sha256=digest(archive),original_seal_sha256=original_seal,
               fragment_identity='neutral capped fragments deduplicated by integer elemental composition before converting to theoretical mass',
               mass_tie_break='compute whole-molecule neutral mass from ordered integer elemental counts; same formula has identical mass error',
               new_score_count=int(altered),changed_query_orders=int(changed_queries),renumbered_graphs_checked=checked)
    (out/'dimer_seal.json').write_text(json.dumps(old,indent=2)+'\n')
