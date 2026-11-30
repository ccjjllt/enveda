"""Product-only OOF site preference on the frozen catalog sibling proxy."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import csr_matrix,vstack
from sklearn.linear_model import LogisticRegression
from transform_prior_fit import load_inputs,grouped_paths,digest,stable_hash,FOLDS

SUPPLY='enveda-075-transform-prior-supply'
DIM=4096
SEED=281126
ARMS=('hash','learned','site','mean_percentile')


def count_fingerprints(smiles):
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=DIM, includeChirality=False)
    values,columns,indptr=[],[],[0]
    for s in smiles:
        mol=Chem.MolFromSmiles(s)
        if mol is None:raise ValueError('Unexpected invalid supply product')
        counts=generator.GetCountFingerprint(mol).GetNonzeroElements()
        for i,n in sorted(counts.items()):
            columns.append(i)
            values.append(n)
        indptr.append(len(columns))
    return csr_matrix((np.array(values,dtype=np.float64),columns,indptr),shape=(len(smiles),DIM))


def siblings(endpoints,edges,products):
    rows=edges.copy()
    rows['formula']=rows.product_id.map(products.formula)
    rosters=[]
    for (fold,parent,rule,formula),g in rows.groupby(['fold','parent_id','rule','formula'],sort=True):
        keys=sorted(set(g.product_id))
        if endpoints.at[parent,'family']=='@unresolved' or any(endpoints.at[k,'family']=='@unresolved' for k in keys):
            continue
        pos=[k for k in keys if products.at[k,'pool_match']]
        neg=[k for k in keys if not products.at[k,'pool_match']]
        if pos and neg:
            rosters.append(dict(fold=int(fold),parent=parent,rule=rule,formula=formula,
                                family=endpoints.at[parent,'family'],keys=keys,positive=pos,unknown=neg))
    return rosters


def train_model(groups,features,idx):
    left,right,weights=[],[],[]
    for g in groups:
        weight=1.0/(len(g['positive'])*len(g['unknown']))
        for p in g['positive']:
            for n in g['unknown']:
                left.append(idx[p]); right.append(idx[n]); weights.append(weight)
    if not left:return None, dict(groups=0,pairs=0)
    delta=features[left]-features[right]
    # Equal weight per sibling group, unit mean per symmetric pair row.
    w=np.asarray(weights)/np.mean(weights)
    x=vstack((delta,-delta),format='csr')
    y=np.r_[np.ones(len(left)),np.zeros(len(left))]
    model=LogisticRegression(penalty='l2',C=1.,fit_intercept=False,solver='liblinear',
                             random_state=SEED,max_iter=500,tol=1e-6)
    model.fit(x,y,sample_weight=np.tile(w,2))
    if model.n_iter_.max()>=model.max_iter:raise ValueError('Solver failed to converge')
    return model,dict(groups=len(groups),pairs=len(left),unidentifiable_pairs=int((delta.getnnz(axis=1)==0).sum()),
                      parent_families=len({g['family'] for g in groups}))


def assess(keys, scores, truth, family, group):
    s=scores.loc[keys].copy()
    s['hash']=0.
    # A fixed equal mix of tied percentiles keeps model scales and label information out of the blend.
    s['mean_percentile']=(s.site.rank(method='average',pct=True)+s.learned.rank(method='average',pct=True))/2
    s['tie']=[stable_hash('tie',k) for k in keys]
    ranks={}
    for a in ARMS:
        ordered=s.sort_values([a,'tie'],ascending=[False,True]).index.tolist()
        ranks[a]={k:i for i,k in enumerate(ordered,1)}
    positive=[k for k in keys if truth[k]]
    return [dict(group=group,product=k,family=family[k],weight=1.0/len(positive),
                 **{a:ranks[a][k] for a in ARMS}) for k in positive]


def summarize(rows):
    if not rows:return None
    frame=pd.DataFrame.from_records(rows)
    summary={}
    rr={a:np.where(frame[a]<=25,1.0/frame[a],0.) for a in ARMS}
    for a in ARMS:
        summary[a]=dict(mrr25=float(np.average(rr[a],weights=frame.weight)),
                        positive_top1=float(np.average(frame[a]==1,weights=frame.weight)),
                        positive_top5=float(np.average(frame[a]<=5,weights=frame.weight)))
    # For siblings cluster by emitting-parent framework; on the full formula roster cluster by positive-product framework.
    ci={}
    for model in ('site','mean_percentile'):
        for base in ('hash','learned'):
            diff=rr[model]-rr[base]
            sums=frame.assign(x=diff*frame.weight).groupby('family')[['x','weight']].sum().to_numpy()
            rng=np.random.default_rng(SEED)
            draws=[]
            for _ in range(2000):
                v=sums[rng.integers(0,len(sums),size=len(sums))].sum(axis=0)
                draws.append(v[0]/v[1])
            ci[f'{model}_minus_{base}']=dict(delta_mrr25=float(np.average(diff,weights=frame.weight)),
                percentile95=np.percentile(draws,[2.5,97.5]).tolist() if len(sums)>1 else None,
                clusters=len(sums))
    return dict(groups=int(frame.group.nunique()),positive_placements=len(frame),scores=summary,differences=ci)


def main():
    out=Path('/kaggle/working')
    supply_file,=[p for p in Path('/kaggle/input').rglob('transform_prior_supply_receipt.json') if SUPPLY in p.parts]
    manifest=json.loads(supply_file.read_bytes())
    fitfile=supply_file.parent/'transform_prior_fit_receipt.json'
    fit=json.loads(fitfile.read_bytes())
    h=digest(supply_file)
    assert rdBase.rdkitVersion=='2026.03.3' and manifest['sample_size']==576 and len(manifest['mass_bands'])==12
    assert manifest['outcome_cap_per_parent_rule']==8 and fit['input_supply_receipt_sha256']==h
    report=dict(status='insufficient_support',supply=f'jiyujia/{SUPPLY}/3',supply_sha256=h,global_fit_sha256=digest(fitfile),
        endpoint='Catalog-observed vs catalog-unknown positional products. No MS/MS or competition labels.',
        method='Radius-2 nonchiral 4096-bin count Morgan differences, symmetric examples, no intercept, L2 C=1. '
               'All support-bearing siblings within a training group have equal total group weight. Caps from the frozen supply.',
        evaluation='Equal roster then equal positive; zero reciprocal rank below slot 25. Larger is better. '
            'Percentiles are combined within the evaluation roster without using labels. Multiple routes can share products.')
    def save():
        (out/'site_preference_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if not manifest['counts']['edges']:
        report['reason']='empty supply';save();return
    endpoints,edges=load_inputs(supply_file.parent,h)
    try:endpoints,edges,products,support=grouped_paths(endpoints,edges)
    except ValueError as e:
        report['reason']=str(e);save();return
    rosters=siblings(endpoints,edges,products)
    report.update(support=support,sibling_groups=len(rosters),sibling_groups_by_fold=dict(Counter(g['fold'] for g in rosters)),
        sibling_parent_families=len({g['family'] for g in rosters}), group_count_by_rule=dict(Counter(g['rule'] for g in rosters)),
        pairs=sum(len(g['positive'])*len(g['unknown']) for g in rosters),global_fit_status=fit['status'])
    if fit['status']!='complete' or not rosters:
        report['reason']='No complete global OOF comparator or no mixed sibling groups';save();return
    ranks_path=supply_file.parent/'transform_prior_heldout_ranks.parquet'
    assert digest(ranks_path)==fit['output_sha256'][ranks_path.name]
    global_oof=pd.read_parquet(ranks_path).set_index('endpoint_id')
    assert global_oof.index.is_unique
    shared=products.loc[global_oof.index]
    if not all(shared[col].equals(global_oof[col]) for col in ('formula','fold','pool_match')):
        raise ValueError('Prior OOF labels or groups differ from the sealed supply')
    order=list(products.index)
    features=count_fingerprints(products.loc[order,'smiles'])
    idx={p:i for i,p in enumerate(order)}
    truth=products.pool_match.to_dict()
    family_by_product=endpoints.family.to_dict()
    detail={}
    all_sibling,all_formula=[],[]
    for fold in range(FOLDS):
        train=[g for g in rosters if g['fold']!=fold]
        evaluate=[g for g in rosters if g['fold']==fold]
        ids=products.index[products.fold.eq(fold)].tolist()
        if not ids:continue
        eval_families=set(endpoints.loc[ids,'family'])|{g['family'] for g in evaluate}
        train_ids={k for g in train for k in [g['parent'],*g['keys']]}
        if set(endpoints.loc[sorted(train_ids),'family'])&eval_families:raise ValueError('Fold family leakage')
        model,diag=train_model(train,features,idx)
        if model is None or not set(ids)<=set(global_oof.index):
            detail[fold]=dict(status='unassessed',training=diag);continue
        s=global_oof.loc[ids,['learned']].copy()
        s['site']=model.decision_function(features[[idx[k] for k in ids]])
        positives,formula_positives=[],[]
        for g in evaluate:
            group='|'.join([g['parent'],g['rule'],g['formula']])
            positives+=assess(g['keys'],s,truth,dict.fromkeys(g['keys'],g['family']),group)
        for formula,pop in products.loc[ids].groupby('formula'):
            keys=pop.index.tolist()
            # Exact same full held-out roster and ties as the original global model.
            for arm,expected in [('learned','learned_rank'),('hash','hash_order_rank')]:
                key_sort=sorted(keys,key=lambda k:(-float(s.at[k,'learned']) if arm=='learned' else 0.,stable_hash('tie',k)))
                if any(int(global_oof.at[k,expected])!=rank for rank,k in enumerate(key_sort,1)):
                    raise ValueError('Global model held-out roster changed')
            formula_positives+=assess(keys,s,truth,family_by_product,f'{fold}/{formula}')
        detail[fold]=dict(status='scored',training=diag,sibling_groups=len(evaluate),formula_rosters=int(products.loc[ids,'formula'].nunique()))
        for scope,tallies in [('sibling',positives),('full_formula',formula_positives)]:
            if tallies:
                sample=pd.DataFrame(tallies)
                detail[fold][scope+'_mrr25']={a:float(np.average(
                    np.where(sample[a]<=25,1.0/sample[a],0.),weights=sample.weight)) for a in ARMS}
        all_sibling+=positives
        all_formula+=formula_positives
    report['folds']=detail
    if sum(s['status']=='scored' for s in detail.values())<2 or not all_sibling:
        report['reason']='Fewer than two scored folds or no assessable sibling groups';save();return
    report.update(status='complete_proxy',sibling=summarize(all_sibling),full_formula=summarize(all_formula),
                  small_sample_note='Non-overlapping family folds; percentile intervals are exploratory. '
                       'Overlapping families across sibling routes or exact formula groups can induce residual dependence.')
    for name,rows in [('sibling',all_sibling),('full_formula',all_formula)]:
        pd.DataFrame.from_records(rows).to_parquet(out/f'site_preference_{name}_positive_ranks.parquet',index=False)
    # Deployment candidate only. No reported held-out number comes from these coefficients.
    model,diag=train_model(rosters,features,idx)
    weights=model.coef_[0]
    (out/'site_preference_weights.json').write_text(json.dumps(dict(dim=DIM,radius=2,include_chirality=False,
        representation='RDKit count Morgan; endpoint source SMILES, no chirality',intercept=0.,
        coefficients={str(i):float(x) for i,x in enumerate(weights) if x!=0},training=diag))+'\n')
    save()


if __name__=='__main__':
    main()
