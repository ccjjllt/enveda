"""Freeze a prospective, non-protonated, identity- and generic-scaffold-disjoint E180 panel."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
import hmac
import json
from pathlib import Path
import secrets
import time

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold


COMPACT='casmi26-e180-not-in-train'
INDEX='casmi26-natural-product-panel-benchmark'
FIT='enveda-075b-fragnnet-e180-d3-scale'
MB='enveda-075b-external-massbank-202611'
TRAIN_SHA='7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8'
MB_SHA='47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'
SEED='CASMI26/E180/prospective/nonH/v1/20261128'
CAP=80
ORDER=('[M-H]-','[M+Na]+','[M+NH4]+','[M-H2O+H]+','[M+K]+','[M-H2O-H]-','[M+CH2O2-H]-','[M+Cl]-','[M-2H2O+H]+')
ALIASES={'[M-H4O2+H]+':'[M-2H2O+H]+','[M+H-2H2O]+':'[M-2H2O+H]+','[M+H-H2O]+':'[M-H2O+H]+',
         '[M-H-H2O]-':'[M-H2O-H]-','[M+H3N+H]+':'[M+NH4]+','[M+HCOO]-':'[M+CH2O2-H]-'}
TAUT=rdMolStandardize.TautomerEnumerator()


def locate(name,slug):
    p,=(p for p in Path('/kaggle/input').rglob(name) if slug in p.parts)
    return p


def digest(path):
    with path.open('rb') as f: return file_digest(f,'sha256').hexdigest()


def generic_mol(scaffold):
    if not scaffold.GetNumAtoms():return ''
    # Bond orders and aromaticity vanish in the generic graph. Building the
    # uncoloured graph directly also handles aromatic Murcko fragments whose
    # original parent supplied the substituent required for kekulisation.
    graph=Chem.RWMol()
    for atom in scaffold.GetAtoms():
        carbon=Chem.Atom(6);carbon.SetNoImplicit(True)
        graph.AddAtom(carbon)
    for bond in scaffold.GetBonds():
        graph.AddBond(bond.GetBeginAtomIdx(),bond.GetEndAtomIdx(),Chem.BondType.SINGLE)
    while True:
        ends=[a.GetIdx() for a in graph.GetAtoms() if a.GetDegree()<=1]
        if not ends:break
        for i in reversed(ends):graph.RemoveAtom(i)
    for atom in graph.GetAtoms():atom.SetNoImplicit(False)
    graph.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(graph,isomericSmiles=False)


@lru_cache(maxsize=150000)
def generic_scaffold(scaffold):
    if not scaffold:return ''
    mol=Chem.MolFromSmiles(scaffold,sanitize=False)
    if mol is None:return None
    return generic_mol(mol)


@lru_cache(maxsize=13000)
def describe(smiles):
    m=Chem.MolFromSmiles(smiles)
    if m is None:return None
    Chem.RemoveStereochemistry(m)
    can=TAUT.Canonicalize(m)
    key=Chem.MolToInchiKey(can)[:14]
    scaf=MurckoScaffold.GetScaffoldForMol(can)
    exact=Chem.MolToSmiles(scaf,isomericSmiles=False) if scaf.GetNumAtoms() else ''
    heavy=tuple(sorted(Counter(a.GetSymbol() for a in can.GetAtoms() if a.GetSymbol()!='H').items()))
    return (key,heavy,exact,generic_mol(scaf)) if len(key)==14 else None


def ranked(value):
    return sha256((SEED+'|'+value).encode()).digest()


def valid_spectrum(row):
    mz,it=np.asarray(row.mzs,dtype=float),np.asarray(row.intensities,dtype=float)
    return (np.isfinite(row.precursor_mz) and row.precursor_mz>0 and mz.ndim==1 and len(mz)==len(it)
            and len(mz)>=3 and np.isfinite(mz).all() and np.isfinite(it).all() and (mz>0).all()
            and (it>=0).all() and it.max()>0 and (np.diff(mz)>=0).all())


def adduct(raw):
    return ALIASES.get(raw,raw)


def nearest(selected, references):
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    query_fps={key:gen.GetFingerprint(Chem.MolFromSmiles(smiles)) for key,smiles in selected.items()}
    result={key:{'max':0.,'nearest_id':None,'count_ge_0.6':0,'count_ge_0.8':0,'count_ge_0.9':0} for key in selected}
    total=0
    for start in range(0,len(references),2500):
        batch=references[start:start+2500]
        valid=[]
        for ref,smi in batch:
            mol=Chem.MolFromSmiles(smi)
            if mol is not None:valid.append((ref,mol))
        if not valid:continue
        total+=len(valid)
        fps=gen.GetFingerprints([m for _,m in valid],numThreads=3)
        for key,fp in query_fps.items():
            sims=np.asarray(DataStructs.BulkTanimotoSimilarity(fp,list(fps)))
            best=int(sims.argmax())
            row=result[key]
            if row['nearest_id'] is None or sims[best]>row['max']:
                row['max']=float(sims[best]);row['nearest_id']=valid[best][0]
            for threshold in (.6,.8,.9):row[f'count_ge_{threshold}']+=int(np.sum(sims>=threshold))
    return result,{'representatives':len(references),'usable':total}


def select(local,out):
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Incorrect competition identity runtime')
    RDLogger.DisableLog('rdApp.*')
    started=time.monotonic()
    index_path=locate('structures.parquet',INDEX);compact_path=locate('e180_not_in_train.parquet',COMPACT)
    if digest(index_path)!=TRAIN_SHA:raise ValueError('Published training identity/scaffold index SHA mismatch')
    train=pd.read_parquet(index_path,columns=['inchikey14','scorer_key','scaffold','smiles'])
    train_ids=set(train.inchikey14.dropna()) | set(train.scorer_key.dropna())
    train_exact=set(train.scaffold.dropna())-{''}
    generic_lookup={s:generic_scaffold(s) for s in train_exact}
    train_generic=set(generic_lookup.values())-{'',None}
    failed={s for s,g in generic_lookup.items() if g is None}
    if failed:
        for row in train.loc[train.scaffold.isin(failed),['scaffold','smiles']].drop_duplicates().itertuples():
            record=describe(row.smiles)
            if record is None:raise ValueError('Unrecoverable training scaffold and matching original structure')
            if record[3]:train_generic.add(record[3])
    compact=pd.read_parquet(compact_path).reset_index(drop=True)
    if len(train)!=277566 or len(compact)!=14471:raise ValueError('Unexpected source version')
    unique,aliases={},defaultdict(set)
    for row in compact[['smiles','ik14']].drop_duplicates().itertuples():
        descr=describe(row.smiles)
        if descr is None:continue
        key=descr[0]
        if key in unique and unique[key][1]!=descr:raise ValueError('Conflicting normalized E180 identity')
        if key not in unique or row.smiles<unique[key][0]:unique[key]=(row.smiles,descr)
        aliases[key].add(row.ik14)
    if len(unique)!=3719:raise ValueError('Canonical E180 universe changed')
    compact['key']=[describe(s)[0] if describe(s) is not None else None for s in compact.smiles]
    compact['contest_adduct']=[adduct(s) for s in compact.adduct]
    proton=set(compact.loc[compact.contest_adduct.eq('[M+H]+'),'key'].dropna())
    if len(proton)<417:raise ValueError('Earlier protonated development universe missing')
    known_ids=set(proton)
    dev_smiles={k:unique[k][0] for k in proton}
    blocked_generic={unique[k][1][3] for k in proton}-{''}
    blocked_exact={unique[k][1][2] for k in proton}-{''}
    coverage={'prior_protonated_all':len(proton)}
    def exclude(name,values):
        keys=set()
        for s in values:
            if not isinstance(s,str) or not s:continue
            desc=describe(s)
            if desc is None:raise ValueError(f'Unparseable structure in frozen exclusions: {name}')
            k,_,scaf,gen=desc;keys.add(k)
            dev_smiles.setdefault(k,s)
            if scaf:blocked_exact.add(scaf)
            if gen:blocked_generic.add(gen)
        known_ids.update(keys);coverage[name]=len(keys)
    mb=locate('labels.parquet',MB)
    if digest(mb)!=MB_SHA:raise ValueError('MB110 frozen labels changed')
    exclude('MassBank110',pd.read_parquet(mb,columns=['truth_smiles']).truth_smiles)
    for name in ('np60','massbank101','multims2'):
        exclude(name,pd.read_parquet(local/(name+'.parquet'),columns=['truth_smiles']).truth_smiles)
    exclude('CASMI2017', [r['smiles'] for r in json.loads((local/'casmi17.json').read_bytes())])
    panel=locate('panel.parquet',INDEX)
    np250=set(pd.read_parquet(panel,columns=['molecule']).molecule)
    np_rows=train[train.inchikey14.isin(np250)|train.scorer_key.isin(np250)]
    resolved=np250 & (set(np_rows.scorer_key)|set(np_rows.inchikey14))
    if len(np250)!=250 or resolved!=np250: raise ValueError(f'Unresolved NP250 dev structures: {len(np250-resolved)}')
    exclude('NP250',np_rows.smiles)
    known_ids.update(np250)
    fit=locate('e180_fragnnet_d3_structure_selection.parquet',FIT)
    fit_rows=pd.read_parquet(fit,columns=['raw_key','metric_key','generic_murcko','fold'])
    if len(fit_rows)!=2000 or set(fit_rows.fold)!={'train','val'}:raise ValueError('Prior FraGNNet development roster changed')
    known_ids.update(fit_rows.raw_key);known_ids.update(fit_rows.metric_key)
    blocked_generic.update(set(fit_rows.generic_murcko.dropna())-{''});coverage['fragnnet_train_val']=len(fit_rows)
    compatible=compact[compact.contest_adduct.isin(ORDER)]
    candidate_rows=defaultdict(list)
    for row in compatible.itertuples():
        if row.key is None or (row.mode=='positive')!=(row.contest_adduct[-1]=='+') or not valid_spectrum(row):continue
        candidate_rows[row.key].append(row)
    counts=Counter();classes=defaultdict(list)
    for key in sorted(candidate_rows):
        smi,(_,heavy,exact,gen)=unique[key]
        check={key}|aliases[key]
        if key in proton: counts['prior_protonated']+=1; continue
        if check & train_ids: counts['training_identity']+=1;continue
        if check & known_ids: counts['prior_identity']+=1;continue
        if not gen:counts['acyclic_or_empty_generic']+=1;continue
        if exact in train_exact or gen in train_generic:counts['training_scaffold']+=1;continue
        if exact in blocked_exact or gen in blocked_generic:counts['prior_development_scaffold']+=1;continue
        counts['eligible']+=1
        for ion in {r.contest_adduct for r in candidate_rows[key]}:classes[ion].append(key)
    for ion in ORDER:classes[ion].sort(key=lambda k:ranked(ion+'|'+k))
    active=sorted((a for a in ORDER if classes[a]),key=lambda a:(len(classes[a]),ORDER.index(a)))
    chosen={};used_scaff=set();ptr=Counter()
    while len(chosen)<CAP:
        added=0
        for ion in active:
            while ptr[ion]<len(classes[ion]):
                key=classes[ion][ptr[ion]];ptr[ion]+=1;gen=unique[key][1][3]
                if key in chosen or gen in used_scaff:continue
                chosen[key]=ion;used_scaff.add(gen);added+=1;break
            if len(chosen)==CAP:break
        if not added:break
    chosen_smiles={k:unique[k][0] for k in chosen}
    print('SELECTION FROZEN',len(chosen),'generic scaffolds; profiling nearest training structures',flush=True)
    train_repr=train.sort_values(['scorer_key','inchikey14']).dropna(subset=['smiles']).drop_duplicates('scorer_key')
    near,ref_stats=nearest(chosen_smiles,list(zip(train_repr.scorer_key,train_repr.smiles)))
    old_near,old_stats=nearest(chosen_smiles,sorted(dev_smiles.items()))
    salt=secrets.token_bytes(32)
    def anon(tag,value):return tag+'_'+hmac.new(salt,(tag+'/'+value).encode(),'sha256').hexdigest()[:28]
    private=out/'selection_private';private.mkdir(parents=True,exist_ok=True)
    labels=[];spectra=[];used_signatures=set();dup=0
    for key,ion in chosen.items():
        mid=anon('m',key)
        s,desc=unique[key]
        labels.append(dict(molecule_id=mid,truth_smiles=s,truth_key=key,heavy=json.dumps(desc[1]),murcko=desc[2],generic_murcko=desc[3],
                           primary_adduct=ion,nearest_training_id=near[key]['nearest_id'],nearest_train_tanimoto=near[key]['max'],
                           train_ge_06=near[key]['count_ge_0.6'],train_ge_08=near[key]['count_ge_0.8'],train_ge_09=near[key]['count_ge_0.9'],
                           nearest_old_id=old_near[key]['nearest_id'],nearest_old_tanimoto=old_near[key]['max']))
        for r in candidate_rows[key]:
            raw=sha256(np.asarray(r.mzs,dtype='<f8').tobytes()+np.asarray(r.intensities,dtype='<f8').tobytes()).hexdigest()
            signature=(key,r.contest_adduct,float(r.precursor_mz),raw)
            if signature in used_signatures:dup+=1;continue
            used_signatures.add(signature)
            spectra.append(dict(molecule_id=mid,spectrum_id=anon('s',str(r.Index)),row_index=int(r.Index),truth_key=key,
                                raw_ik14=r.ik14,raw_adduct=r.adduct,adduct=r.contest_adduct,mode=r.mode,precursor_mz=float(r.precursor_mz),
                                mzs=r.mzs,intensities=r.intensities,compact_peak_sha256=raw))
    ld=pd.DataFrame(labels);sd=pd.DataFrame(spectra)
    if not len(chosen):raise RuntimeError('Zero eligible scaffolds; preserve the selection audit and explicitly inspect exclusions')
    if not ld.molecule_id.is_unique or not ld.generic_murcko.is_unique or not sd.spectrum_id.is_unique:
        raise ValueError('Nonunique prospective IDs')
    ld.sort_values('molecule_id').to_parquet(private/'labels.parquet',index=False)
    sd.sort_values(['molecule_id','spectrum_id']).to_parquet(private/'selected_spectra.parquet',index=False)
    (private/'anonymous_id_salt.txt').write_text(salt.hex()+'\n')
    nearest_vals=np.asarray([x['max'] for x in near.values()])
    report=dict(status='selected',selection_seed=SEED,target_generic_scaffolds=CAP,selection_rule='Hash order within each supported ion; round-robin among ions ordered by remaining original abundance ascending; one molecule per unseen generic scaffold; no model, CE or outcome used.',
                selection_input_scope='Full compact 2-release E180 library; all competition-supported non-protonated spectra of selected structures kept. Positive m/z has original compact electron subtraction, negative unchanged.',
                compact_spectra=len(compact),compact_identities=len(unique),e180_with_protonated_anywhere=len(proton),
                training_rows=len(train),training_id_keys_union=len(train_ids),training_nonempty_murcko=len(train_exact),
                training_nonempty_generic=len(train_generic),training_scaffold_texts_rebuilt_from_parent=len(failed),
                dev_identity_sets=coverage,eligible_input_identities=len(candidate_rows),
                exclusions_or_eligible=dict(counts),eligible_unique_generic=len({unique[k][1][3] for ks in classes.values() for k in ks}),
                primary_adduct_eligible={a:len(classes[a]) for a in ORDER},selected_molecules=len(chosen),
                selected_generic_scaffolds=len(used_scaff),selected_spectra=len(sd),deduplicated_literal_spectra=dup,
                primary_adducts=dict(Counter(chosen.values())),spectral_adducts=sd.adduct.value_counts().to_dict(),
                nearest_train_scope='Maximum over one representative of each scorer_key in the published training structure index. Morgan radius=2, 2048 bits, chirality disabled, on source SMILES before tautomer normalization.',
                nearest_training_input=ref_stats,nearest_dev_input=old_stats,
                nearest_train_max_quantiles={str(q):float(np.quantile(nearest_vals,q)) for q in (0,.25,.5,.75,1)},
                close_neighbours={str(t):int((nearest_vals>=t).sum()) for t in (.6,.8,.9)},
                input_sha256={'compact':digest(compact_path),'train_index':TRAIN_SHA,'np250':digest(panel),'mb110':MB_SHA,'prior_fragnnet':digest(fit)},
                files={n:digest(private/n) for n in ('labels.parquet','selected_spectra.parquet')},
                limitations='Grouping holds out whole normalized structures and nonempty generic Murcko scaffolds from the indexed competition train and named prior development cohorts. It cannot establish absence from all external pretraining or libraries. Domain is E180 drug-like compounds enriched for non-protonated adducts.',
                seconds=time.monotonic()-started)
    (out/'e180_prospective_selection.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(report,flush=True)
