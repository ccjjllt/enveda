"""Score only frozen virtual shortlists, stratifying query truth exposure to site-model fitting."""
from collections import Counter
import json
from pathlib import Path

import pyarrow.parquet as pq
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold
from c39_request_cache import identity_function
from site_groups import siblings
from transform_prior_fit import load_inputs,grouped_paths
from vt_inputs import truth_tables,locate,digest,read,verify,LABEL_SHA

INPUTS=Path('/kaggle/input')
OUT=Path('/kaggle/working')
SLUG='enveda-075-vt-site-transfer'
SUPPLY='enveda-075-transform-prior-supply'
SUPPLY_SHA='f970c6f40fb75f4b7dc9de7d81e0ac455ef3630c6b5379bb8828e1637db76840'
ARMS=('native','blend','site','permuted')
CUTS=(1,4,25,50)


def family(smiles):
    mol=Chem.MolFromSmiles(smiles)
    scaffold=MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold),isomericSmiles=False) if scaffold.GetNumAtoms() else '@acyclic'


def exposure_keys():
    path=verify(locate(INPUTS,'transform_prior_supply_receipt.json',SUPPLY),SUPPLY_SHA)
    e,g=load_inputs(path.parent,SUPPLY_SHA)
    e,g,p,_=grouped_paths(e,g)
    rosters=siblings(e,g,p)
    if len(rosters)!=167 or sum(len(r['positive'])*len(r['unknown']) for r in rosters)!=587:
        raise ValueError('The exact released training groups differ')
    parent={r['parent'] for r in rosters}
    product={x for r in rosters for x in r['keys']}
    return dict(parent=parent,product=product,observed={x for r in rosters for x in r['positive']},
                unknown={x for r in rosters for x in r['unknown']},
                product_families=set(e.loc[sorted(product),'family']),parent_families=set(e.loc[sorted(parent),'family']))


def metrics(rows):
    result={}
    for a in ARMS:
        result[a]=dict(molecules=len(rows),top1=sum(r[a]==1 for r in rows),
            mrr25=sum(1/r[a] for r in rows if 0<r[a]<=25)/len(rows) if rows else None,
            lost_native_true_first=[r['query'] for r in rows if r['native']==1 and r[a]!=1],
            new_true_first=[r['query'] for r in rows if r['native']!=1 and r[a]==1])
        for cut in CUTS:
            new=[r['query'] for r in rows if 0<r[a]<=cut and not 0<r['native']<=cut]
            lost=[r['query'] for r in rows if 0<r['native']<=cut and not 0<r[a]<=cut]
            result[a][f'top{cut}_hits']=sum(0<r[a]<=cut for r in rows)
            result[a][f'top{cut}_new_vs_native']=new
            result[a][f'top{cut}_lost_vs_native']=lost
    return result


def run(tmp):
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Incorrect official identity implementation')
    seal_path=locate(INPUTS,'vt_site_seal.json',SLUG);seal=read(seal_path)
    if seal['status']!='sealed':raise ValueError('Blind job did not seal')
    queries=read(verify(seal_path.with_name('vt_site_orders.json'),seal['orders_sha256']))
    if len(queries)!=170:raise ValueError('Incomplete frozen rosters')
    # Only this independent job reads truth/labels and previous pipeline ranking summaries.
    truth=truth_tables(INPUTS,tmp)
    label_smiles={}
    for panel in ('mb110','np60'):
        f=(tmp/'np_labels.parquet') if panel=='np60' else locate(INPUTS,'labels.parquet','enveda-075b-external-massbank-202611')
        for r in pq.read_table(verify(f,LABEL_SHA[panel]),columns=['molecule_id','truth_smiles']).to_pylist():
            label_smiles[panel+':'+r['molecule_id']]=r['truth_smiles']
    if queries.keys()!=truth.keys() or truth.keys()!=label_smiles.keys():raise ValueError('Evaluation populations differ')
    sets=exposure_keys();identity=identity_function();rows=[]
    for q,data in sorted(queries.items()):
        value=truth[q];key,heavy=value['key']
        endpoint=key+'|'+','.join(f'{e}:{n}' for e,n in heavy)
        fam=family(label_smiles[q])
        row=dict(query=q,original_pipeline_rank=value['original_rank'],all_source_miss=value['all_source_miss'],
                 train_exact_product=endpoint in sets['product'],train_exact_parent=endpoint in sets['parent'],
                 train_product_catalog_observed=endpoint in sets['observed'],train_product_catalog_unknown=endpoint in sets['unknown'],
                 train_product_family=fam in sets['product_families'],train_parent_family=fam in sets['parent_families'])
        row['no_exact_or_family_exposure']=not any(row[k] for k in ('train_exact_product','train_exact_parent','train_product_family','train_parent_family'))
        if set(data['arms'])!=set(ARMS):raise ValueError('An arm is missing')
        lookup=data['selected']
        expected=[lookup[str(i)]['formula'] for i in data['arms']['native']]
        for a in ARMS:
            selected=[lookup[str(i)] for i in data['arms'][a]]
            if [v['formula'] for v in selected]!=expected or len({v['native_key'] for v in selected})!=len(expected) or len(expected)>50:
                raise ValueError('Arm changed a formula slot or duplicated a native key')
            row[a]=next((i for i,v in enumerate(selected,1) if identity(v['smiles'])==value['key']),0)
        rows.append(row)
    panels={}
    for panel in ['np60','mb110']:
        cohort=[r for r in rows if r['query'].startswith(panel+':')]
        miss=[r for r in cohort if not r['original_pipeline_rank']]
        if len(miss)!={'np60':12,'mb110':52}[panel]:raise ValueError('Original final-25 misses changed')
        slices=dict(all=cohort,original_final25_miss=miss,all_source_miss=[r for r in cohort if r['all_source_miss']],
                    no_exact_or_family_exposure=[r for r in cohort if r['no_exact_or_family_exposure']],
                    misses_no_exact_or_family_exposure=[r for r in miss if r['no_exact_or_family_exposure']])
        panels[panel]=dict(cohorts={n:metrics(sample) for n,sample in slices.items()},
                           exposure={k:sum(r[k] for r in cohort) for k in rows[0] if k.startswith('train_')})
    result=dict(status='scored',blind_sha256=digest(seal_path),scope='Actual MS/MS conditioned pre-neural VT nominations only. '
        'Final pipeline displacement not measured. A lost native true first is a virtual-tier nomination rank, not a competition submission loss.',
        audit='Training unknown marks catalog absence, not confirmed chemically wrong. Full-data model vs training overlap is explicitly stratified.',
        cohort=panels,training={k:len(s) for k,s in sets.items()},per_query=rows)
    (OUT/'vt_site_result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for p,obj in panels.items():
        for scope in ('all','original_final25_miss','all_source_miss'):
            print(p,scope,{a:[m[f'top{k}_hits'] for k in CUTS] for a,m in obj['cohorts'][scope].items()},flush=True)
