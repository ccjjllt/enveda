"""Inventory source- and acquisition-matched sodium/proton recording contrasts, without model fitting."""
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import pyarrow.dataset as ds
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

H='[M+H]+'
NA='[M+Na]+'
COMP='enveda-casmi26-molecule-id-mass-spectra'
OUT=Path('/kaggle/working')
TAUT=rdMolStandardize.TautomerEnumerator()
MAX_FORMULA=200
RAW_CAP=40
SEED='adduct-recording-supply-v1'


def ordering(*items):
    return sha256(('/'.join((SEED,*items))).encode()).digest()


@lru_cache(maxsize=30000)
def exact(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol))!=1 or Chem.GetFormalCharge(mol) or any(a.GetIsotope() for a in mol.GetAtoms()):
        return None
    Chem.RemoveStereochemistry(mol)
    mol=TAUT.Canonicalize(mol)
    heavy=Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum()>1)
    key=Chem.MolToInchiKey(mol)[:14]+'|'+','.join(f'{k}:{v}' for k,v in sorted(heavy.items()))
    core=MurckoScaffold.GetScaffoldForMol(mol)
    family=Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core),isomericSmiles=False) if core.GetNumAtoms() else '@acyclic'
    fold=int.from_bytes(ordering(family)[:4],'big')%5
    return key,family,fold,rdMolDescriptors.CalcMolFormula(mol)


def instrument_selection(data):
    # Count distinct identity observations per adduct. No spectral row frequencies enter the choice.
    filt=(ds.field('ingest_lib')=='riken') & ds.field('adduct').isin([H,NA]) & (ds.field('num_peaks')>=4)
    counts=defaultdict(lambda:defaultdict(set))
    for b in data.to_batches(filter=filt,columns=['instrument_type','adduct','inchikey14']):
        for row in b.to_pylist():
            dev=(row['instrument_type'] or '').strip()
            if dev.lower() not in ('','unknown','na','none','n/a') and row['inchikey14']:
                counts[dev][row['adduct']].add(row['inchikey14'])
    support={d:{a:len(groups[a]) for a in [H,NA]} for d,groups in counts.items()}
    if not support:raise ValueError('No RIKEN acquisition metadata')
    choice=min(support,key=lambda d:(-min(support[d].values()),d))
    return choice,support


def gather(data,source,instrument):
    filters=(ds.field('ingest_lib')==source)&(ds.field('instrument_type')==instrument)&ds.field('adduct').isin([H,NA])&(ds.field('num_peaks')>=4)
    cols=['inchikey14','molecular_formula','normalized_smiles','adduct']
    records=defaultdict(dict);counts=Counter()
    for b in data.to_batches(columns=cols,filter=filters):
        for r in b.to_pylist():
            f,key,s=r['molecular_formula'],r['inchikey14'],r['normalized_smiles']
            if not (f and key and s):continue
            counts[r['adduct']]+=1
            obs=records[f].setdefault(key,[set(),set()])
            obs[0].add(s);obs[1].add(r['adduct'])
    return records,dict(counts)


def conditions(ions):
    return 'both' if H in ions and NA in ions else 'Na_only_recorded' if NA in ions else 'H_only_recorded'


def contrast(records):
    mixed=0;strict=0;total=Counter()
    for group in records.values():
        a=Counter(conditions(v[1]) for v in group.values());total.update(a)
        mixed+=int(a['H_only_recorded']>0 and a['Na_only_recorded']+a['both']>0)
        strict+=int(a['H_only_recorded']>0 and a['Na_only_recorded']>0)
    return dict(raw_identity_formula_bins=dict(total),formulas_with_H_only_and_Na_recorded=mixed,
                formulas_with_H_only_and_Na_only=strict,raw_formula_groups=len(records))


def normalize_groups(records,formulas):
    members={}
    for f in formulas:
        for _,(strings,ions) in records.get(f,{}).items():
            for s in strings:
                info=exact(s)
                if info is None:continue
                key,scaf,fold,formula=info
                if formula!=f:continue
                if key not in members:members[key]=dict(scaffold=scaf,fold=fold,formula=formula,ions=set())
                members[key]['ions'].update(ions)
    return members


def supply(members):
    grouped=defaultdict(list)
    for k,v in members.items():grouped[(v['formula'],v['fold'])].append((k,v))
    counts=Counter();rows=[]
    for (formula,fold),items in sorted(grouped.items()):
        per=defaultdict(list)
        for k,v in items:per[conditions(v['ions'])].append(k)
        for pattern,positives in [('Na_only_vs_H_only',per['Na_only_recorded']),('both_vs_H_only',per['both'])]:
            h=per['H_only_recorded']
            if not h or not positives:continue
            counts[pattern+'_formula_fold_groups']+=1;counts[pattern+'_raw_pairs']+=len(positives)*len(h)
            counts[pattern+'_max_disjoint_within_group']+=min(len(positives),len(h))
            k1=min(positives,key=lambda k:ordering('Na',k));k2=min(h,key=lambda k:ordering('H',k))
            rows.append(dict(formula=formula,fold=fold,contrast=pattern,na_recorded_id=k1,h_only_recorded_id=k2,
                             na_scaffold=members[k1]['scaffold'],h_scaffold=members[k2]['scaffold']))
    return dict(identities=len(members),formulas=len({x['formula'] for x in members.values()}),
                categories=dict(Counter(conditions(v['ions']) for v in members.values())),
                scaffold_folds=dict(Counter(v['fold'] for v in members.values())),counts=dict(counts)),rows


def main():
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Contest RDKit required')
    RDLogger.DisableLog('rdApp.*')
    train,=(p for p in Path('/kaggle/input').rglob('train.parquet') if COMP in [s.lower() for s in p.parts])
    data=ds.dataset(train,format='parquet')
    chosen,options=instrument_selection(data);print('Riken instrument',chosen,options,flush=True)
    er,ec=gather(data,'enveda-180','timsTOF');rr,rc=gather(data,'riken',chosen)
    eligible=[]
    for f,rows in er.items():
        if len(rows)>RAW_CAP or len(rr.get(f,{}))>RAW_CAP:continue
        types={conditions(v[1]) for v in rows.values()}
        if 'H_only_recorded' in types and types&{'both','Na_only_recorded'}:eligible.append(f)
    formulas=sorted(eligible,key=lambda f:ordering('formula',f))[:MAX_FORMULA]
    train_set=normalize_groups(er,formulas);other=normalize_groups(rr,formulas)
    fam={v['scaffold'] for v in train_set.values()}
    disjoint={k:v for k,v in other.items() if k not in train_set and v['scaffold'] not in fam}
    on_both=set(train_set)&set(other)
    concordance=Counter((conditions(train_set[k]['ions']),conditions(other[k]['ions'])) for k in on_both)
    samples={};examples={}
    for n,pop in [('train_enveda',train_set),('riken_same_formula_before_exclusion',other),('riken_unseen_identity_and_scaffold',disjoint)]:
        samples[n],examples[n]=supply(pop)
    f=OUT/'adduct_recording_selected_pairs.json'
    f.write_text(json.dumps(examples,separators=(',',':')))
    result=dict(status='completed_observation_inventory',scope='H and Na recording only; no model, no template or outcome of the prospective third panel, no competition score',
                source_acquisitions={'enveda-180':'timsTOF','riken':chosen},riken_instrument_support=options,
                spectrum_rows_before_dedup={'enveda-180':ec,'riken':rc},
                raw_inventory={'enveda-180':contrast(er),'riken':contrast(rr)},
                sampling=dict(eligible_formulas_under_40_raw_id_limit=len(eligible),selected=len(formulas),maximum_formulas=MAX_FORMULA,
                              selected_formulas_sha256=sha256(json.dumps(formulas).encode()).hexdigest()),
                normalized_samples=samples,external_union_same_formula_shared_identity=len(on_both),
                recording_agreement_across_sources={a+' / '+b:v for (a,b),v in concordance.items()},
                pairs_sha256=sha256(f.read_bytes()).hexdigest(),rdkit=rdBase.rdkitVersion)
    (OUT/'adduct_recording_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(samples),flush=True)


if __name__=='__main__':
    main()
