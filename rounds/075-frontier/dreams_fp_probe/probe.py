"""Fit an Enveda-only positive-mode linear probe for the published FPNet A fingerprint bits."""
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import file_digest,sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.linalg import cho_factor,cho_solve
from scipy.stats import rankdata
from rdkit import Chem,DataStructs,RDLogger,rdBase
from rdkit.Chem import rdFingerprintGenerator,rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

INPUT=Path('/kaggle/input')
OUTPUT=Path('/kaggle/working')
ASSET='hengck23-dreams-enveda-casmi26'
PANEL='enveda-075b-external-massbank-202611'
PARENT='enveda-075-fp-partitions-mb110'
DEPTH='enveda-075b-massbank-pubchem-depth'
TRAIN='enveda-075-dreams-fp-probe-fit'
BLIND='enveda-075-dreams-fp-probe-mb110'
TRAIN_N=8192
SEED='dreams-structure-fp-transfer-v1'
H='[M+H]+'
WEIGHT_SHA='59c5a0dc6a6e5828e58aae857d8d707d191394d6f61e459c2c037fd708ba06b7'
PARITY_SHA='a907bb5db818ee8a78a653861d2593bd9cbe099a0d7539e95e4d9e39188a5801'
LABEL_SHA='47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'
QUERY_SHA='74929665fcceed3eb50e38f1bba500f7d208e21f7874c397b94df9071b6e75d5'
CONTROL_SHA='342971d3abdb3b7b9fc54e944d992d9218b13ca066ce2f1dccbae5b1e7543376'
DEPTH_SHA='ca1042629166b8935e1f08f726586246c763ee31f64de02865c41a19d5363f24'
ARMS=('release','native','dreams','blend','wrong_blend')
TAUT=rdMolStandardize.TautomerEnumerator()
FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)


def digest(path):
    with path.open('rb') as stream:return file_digest(stream,'sha256').hexdigest()


def file(slug,name,pin=None):
    hits=sorted((p for p in INPUT.rglob(name) if slug in p.parts),key=lambda p:(len(str(p)),str(p)))
    if not hits:raise FileNotFoundError(slug+'/'+name)
    path=hits[0]
    if pin and digest(path)!=pin:raise ValueError('Unexpected input hash: '+name)
    return path


def read(path):return json.loads(path.read_bytes())


def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def l2(matrix):
    norm=np.linalg.norm(matrix,axis=-1,keepdims=True)
    return np.divide(matrix,norm,out=np.zeros_like(matrix),where=norm>0)


def feature_interface():
    sys.path.insert(0,str(file('casmi26-v3-models','fpnet.py').parent.parent))
    from casmi import chem
    bits_path=file('casmi26-v2-pool','fp_bits.npy')
    bits=np.load(bits_path,allow_pickle=False)
    if len(bits)!=len(set(bits.tolist())):raise ValueError('Duplicate FPNet bit coordinates')
    return chem,bits,digest(bits_path)


@lru_cache(maxsize=30000)
def identity(s):
    mol=Chem.MolFromSmiles(s)
    if mol is None:raise ValueError('Invalid source SMILES')
    Chem.RemoveStereochemistry(mol)
    mol=TAUT.Canonicalize(mol)
    heavy=Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum()>1)
    key=Chem.MolToInchiKey(mol)[:14]+'|'+','.join(f'{k}:{v}' for k,v in sorted(heavy.items()))
    return key


def scaffold_fp(s):
    mol=Chem.MolFromSmiles(s)
    Chem.RemoveStereochemistry(mol)
    canon=TAUT.Canonicalize(mol);core=MurckoScaffold.GetScaffoldForMol(canon)
    return (Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core)) if core.GetNumAtoms() else '@acyclic',
            FP.GetFingerprint(canon))


def sample_train(chem,bits,parity):
    # The independent cohort's curated labels serve ONLY to exclude matching/near training structures.
    forbidden=pq.read_table(file(PANEL,'labels.parquet',LABEL_SHA),columns=['truth_smiles']).column(0).to_pylist()
    blocked_keys={identity(s) for s in forbidden}; masks=[scaffold_fp(s) for s in forbidden]
    blocked_scaf={d[0] for d in masks};blocked_fp=[d[1] for d in masks]
    labels=pd.read_parquet(file(ASSET,'Enveda180_DreaMS_index.parquet'),columns=['ingest_lib','adduct','inchikey14','normalized_smiles'])
    matrix=np.load(file(ASSET,'Enveda180_DreaMS_embeddings.npy'),mmap_mode='r')
    if matrix.shape!=tuple(parity['matrix_shape']) or matrix.dtype!=np.float32 or not labels.ingest_lib.eq('enveda-180').all() or len(labels)!=len(matrix):
        raise ValueError('Encoded reference library changed')
    filtered=labels.loc[labels.adduct.eq(H)&labels.inchikey14.notna()&labels.normalized_smiles.notna()]
    if len(filtered)!=parity['protonated_rows']:raise ValueError('Wrong positive-mode reference subset')
    groups=filtered.groupby('inchikey14',sort=False).indices
    selected=[];targets=[];ids=set();exclusions=Counter();families=set();max_close=0.
    for raw in sorted(groups,key=lambda k:sha256((SEED+'/'+k).encode()).digest()):
        pos=groups[raw];s=filtered.iloc[pos[0]]['normalized_smiles']
        key=identity(s)
        if key in blocked_keys or key in ids:
            exclusions['same_identity_or_already_chosen']+=1;continue
        scaf,fp=scaffold_fp(s)
        if scaf in blocked_scaf:
            exclusions['held_scaffold']+=1;continue
        nearest=max(DataStructs.BulkTanimotoSimilarity(fp,blocked_fp))
        if nearest>=.80:
            exclusions['near_held_structure']+=1;continue
        raw_fp=chem.raw_fingerprint(s)
        if raw_fp is None:
            exclusions['unscorable_structure']+=1;continue
        if len(pos)>4:pos=pos[np.linspace(0,len(pos)-1,4,dtype=int)]
        picked=filtered.iloc[pos].index.to_numpy(np.int64)
        selected.append(picked);targets.append(raw_fp[bits].astype(np.uint8))
        ids.add(key);families.add(scaf);max_close=max(nearest,max_close)
        if len(selected)>=TRAIN_N:break
    if len(selected)!=TRAIN_N:raise ValueError('Insufficient qualified training observations')
    ix=np.unique(np.concatenate(selected))
    vectors=l2(np.asarray(matrix[ix],dtype=np.float32))
    x=l2(np.stack([vectors[np.searchsorted(ix,i)].mean(axis=0) for i in selected]))
    return x,np.stack(targets).astype(np.float32),dict(identities=len(ids),spectra=len(ix),generic_scaffolds=len(families),
         max_tanimoto_to_validation=max_close,excluded_before_reaching_target=dict(exclusions),validation_identities=len(blocked_keys),
         validation_generic_scaffolds=len(blocked_scaf),training_keys_hash=sha256('\n'.join(sorted(ids)).encode()).hexdigest())


def train():
    parity=read(file('enveda-075b-dreams-asset-audit','dreams_asset_audit.json',PARITY_SHA))
    if parity['provenance_weights_sha256']!=WEIGHT_SHA or len(parity['pair_checks'])!=9 or any(
       r['same_row_cosine']<.999 or not all(r['input_metadata_matches'].values()) for r in parity['pair_checks']):
        raise ValueError('DreaMS embedding parity not established')
    chem,bits,bit_hash=feature_interface()
    x,y,split=sample_train(chem,bits,parity)
    mean=x.mean(axis=0);p=y.mean(axis=0)
    x-=mean
    y-=p
    gram=x.T@x
    gram.flat[::len(gram)+1]+=1.
    coef=cho_solve(cho_factor(gram,lower=True),x.T@y)
    if not np.isfinite(coef).all():raise ValueError('Nonfinite head coefficients')
    path=OUTPUT/'dreams_native_bits_ridge.npz'
    np.savez_compressed(path,coef=coef,x_mean=mean,prior=p)
    save(OUTPUT/'dreams_native_bits_train.json',dict(status='fitted',source='enveda-180',adduct=H,split=split,
         dim_embedding=x.shape[1],dim_bits=len(bits),encoder_hash=WEIGHT_SHA,parity_evidence_sha256=PARITY_SHA,
         regularization=1.,bits_sha256=bit_hash,weights_sha256=digest(path),
         pretraining_limit='The public GeMS/MoNA encoder was not retrained; absence of every external spectrum from its pretraining cannot be certified.'))
    print('fit',split,coef.shape,flush=True)


def query_features(df,params):
    import torch
    torch.set_num_threads(4)
    model_path=file(ASSET,'dreams_minimal_model.py')
    sys.path.insert(0,str(model_path.parent))
    from dreams_minimal_model import load_model,preprocess_spectrum,embed_preprocessed
    model=load_model(file(ASSET,'embedding_model_state_dict.pt',WEIGHT_SHA),device='cpu')
    spectra=[];mids=[]
    for r in df.itertuples(index=False):
        if r.adduct!=H:continue
        mz=np.asarray(r.ms2_mzs,dtype=np.float32);ints=np.asarray(r.ms2_normalized_intensities,dtype=np.float32)
        keep=np.isfinite(mz)&np.isfinite(ints)&(mz>0)&(ints>0)
        if keep.sum()<3 or not np.isfinite(r.precursor_mz):continue
        spectra.append(preprocess_spectrum(mz[keep],ints[keep],float(r.precursor_mz)));mids.append(str(r.molecule_id))
    batch=np.stack(spectra)
    pred=l2(np.concatenate([embed_preprocessed(model,batch[i:i+8]) for i in range(0,len(batch),8)]))
    groups=defaultdict(list)
    for i,m in enumerate(mids):groups[m].append(i)
    names=sorted(groups)
    mean_vectors=l2(np.stack([pred[groups[m]].mean(axis=0) for m in names]))
    estimate=np.clip((mean_vectors-params['x_mean'])@params['coef']+params['prior'],.02,.98)
    prior=np.clip(params['prior'],.02,.98)
    log_odds=np.log(estimate/(1.-estimate))-np.log(prior/(1.-prior))
    return dict(zip(names,log_odds)),len(spectra)


def swap(order,ranks,arm):
    result=list(order)
    for i,x in enumerate(order[:4]):
        if x not in ranks:continue
        for j in range(i+1,min(5,len(order))):
            y=order[j]
            if y not in ranks:continue
            if (ranks[x]['formula']==ranks[y]['formula'] and ranks[x]['native']<ranks[y]['native']
                    and ranks[x][arm]>ranks[y][arm]):
                result[i],result[j]=result[j],result[i]
                return result
    return result


def rankings(pool,chem,bits,z,d,null,record):
    seen=set();keys=[];texts=[];formulas=defaultdict(list);a=[];b=[];c=[]
    for s in pool:
        ident=identity(s)
        if ident in seen:continue
        seen.add(ident)
        mask=chem.raw_fingerprint(s)
        if mask is None:raise ValueError('Native finalist lacks structural fingerprint')
        mask=mask[bits].astype(np.float32)
        formulas[rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s))].append(len(keys))
        keys.append(ident);texts.append(s);a.append(float(mask@z));b.append(float(mask@d));c.append(float(mask@null))
    ordered={arm:list(keys) for arm in ARMS}
    for f,ix in formulas.items():
        p=rankdata(np.take(a,ix),method='average')/len(ix);q=rankdata(np.take(b,ix),method='average')/len(ix)
        null_q=rankdata(np.take(c,ix),method='average')/len(ix)
        for arm,values in [('native',p),('dreams',q),('blend',(p+q)/2),('wrong_blend',(p+null_q)/2)]:
            for position,other in zip(ix,sorted(range(len(ix)),key=lambda j:(-values[j],texts[ix[j]]))):
                ordered[arm][position]=keys[ix[other]]
    rankmap={k:{'formula':f} for f,ix in formulas.items() for i in ix for k in [keys[i]]}
    for arm,ls in ordered.items():
        for i,k in enumerate(ls):rankmap[k][arm]=i
    known=set(record['known']);old=record['original'];weak=record['library_max']<.90
    return dict(weak=weak,known=sorted(known),original=old,complete_c34=keys,
                branch={arm:ls[:25] for arm,ls in ordered.items()},
                outsiders={arm:[k for k in ls if k not in known][:4] for arm,ls in ordered.items()},
                final={arm:swap(old,rankmap,arm) if weak and arm not in ('release','native') else old for arm in ARMS})


def blind():
    meta=read(file(TRAIN,'dreams_native_bits_train.json'))
    chem,bits,bits_hash=feature_interface()
    if meta['bits_sha256']!=bits_hash or meta['encoder_hash']!=WEIGHT_SHA or meta['split']['identities']!=TRAIN_N:
        raise ValueError('Training model or bit bank does not match')
    with np.load(file(TRAIN,'dreams_native_bits_ridge.npz',meta['weights_sha256']),allow_pickle=False) as x:
        params={k:x[k] for k in x.files}
    query=pq.read_table(file(PANEL,'pipeline_queries.parquet',QUERY_SHA)).to_pandas()
    d,scans=query_features(query,params)
    parent=read(file(PARENT,'massbank_partitions.json',CONTROL_SHA))
    historical_pc=read(file('enveda-075-pc-partitions-mb110','massbank_partitions.json','2f06c82c3df90583cdced1ba11e96dfc6051eb426665b8b3f101fd487e45fee1'))
    cas=read(file(PARENT,'massbank_partition_seal.json'))
    depth=read(file(DEPTH,'pc_depth.json',DEPTH_SHA))
    ca=file(PARENT,'fpnet_a_query_logits.npz')
    descriptor=read(ca.with_suffix('.json'))
    if descriptor['inputs']!=cas['inputs'] or digest(ca)!=descriptor['logits_sha256'] or cas['inputs']['bits_sha256']!=bits_hash:
        raise ValueError('Unmatched native FPNet A control')
    with np.load(ca,allow_pickle=False) as f:a=dict(zip(f['molecule_id'],f['logits'],strict=True))
    if set(parent)!=set(depth) or len(parent)!=110 or set(a)!=set(parent) or not set(d)<=set(parent):
        raise ValueError('Frozen panel coverage differs')
    masses=query[query.adduct.eq(H)].groupby('molecule_id').precursor_mz.median().to_dict()
    names=sorted(d)
    donor={m:min((n for n in names if n!=m),key=lambda n:(abs(masses[n]-masses[m]),n)) for m in names}
    outputs={}
    for i,m in enumerate(sorted(parent),1):
        pool=depth[m]['pc']
        if len(pool)!=100:raise ValueError('Published C34 roster changed')
        # On unsupported spectra every experimental arm must revert to A.
        outputs[m]=rankings(pool,chem,bits,a[m],d.get(m,a[m]),d[donor[m]] if m in donor else a[m],parent[m])
        for arm,previous in [('native','native'),('release','released_c34')]:
            if (outputs[m]['branch'][arm]!=historical_pc[m]['branch'][previous] or
                    outputs[m]['outsiders'][arm]!=historical_pc[m]['outside'][previous]):
                raise ValueError('Published C34 or native FPNet A control diverged: '+m+'/'+arm)
        outputs[m]['query_encoded']=m in d;outputs[m]['null_donor']=donor.get(m)
        if i%20==0:print('Frozen queries',i,flush=True)
    path=OUTPUT/'dreams_native_bits_blind.json';path.write_text(json.dumps(outputs,separators=(',',':')))
    save(OUTPUT/'dreams_native_bits_seal.json',dict(status='sealed',arms=ARMS,queries=110,
         encoded_queries=len(names),encoded_scans=scans,weak=sum(r['weak'] for r in outputs.values()),bits=len(bits),
         candidate_budget='100 frozen C34 entries per query; fixed formula slots, top 25 and 4 novel nominations',
         primary='weak-library C34 subbranch MRR@25, equal within-formula percentiles vs original FPNet A',
         weights_sha256=meta['weights_sha256'],query_sha256=QUERY_SHA,depth_sha256=DEPTH_SHA,native_parent_sha256=CONTROL_SHA,
         native_logits_sha256=descriptor['logits_sha256'],orders_sha256=digest(path)))


def score():
    seal=read(file(BLIND,'dreams_native_bits_seal.json'))
    if seal['status']!='sealed' or seal['queries']!=110:raise ValueError('Incomplete blind run')
    rows=read(file(BLIND,'dreams_native_bits_blind.json',seal['orders_sha256']))
    labels=pq.read_table(file(PANEL,'labels.parquet',LABEL_SHA),columns=['molecule_id','truth_smiles','candidate_id']).to_pylist()
    detail=[]
    for r in labels:
        m=r['molecule_id'];truth=identity(r['truth_smiles'])
        if truth.split('|')[0]!=r['candidate_id']:raise ValueError('Wrong target key')
        row=rows[m]
        case=dict(query=m,weak=row['weak'],supported=row['query_encoded'],all_source_miss=truth not in row['known'],
                  in_c34_100=truth in row['complete_c34'],scaffold=scaffold_fp(r['truth_smiles'])[0])
        for kind in ('branch','outsiders','final'):
            for arm in ARMS:
                ranking=row[kind][arm]
                case[kind+'_'+arm]=ranking.index(truth)+1 if truth in ranking else 0
        detail.append(case)
    if len(detail)!=110 or len({r['query'] for r in detail})!=110:raise ValueError('Incorrect count')
    rr=lambda k: 1./k if k else 0.
    populations={'all':detail,'weak_supported':[r for r in detail if r['weak'] and r['supported']],
                 'original_all_source_miss':[r for r in detail if r['all_source_miss']]}
    metrics={}
    for pop,items in populations.items():
        per={}
        for kind in ('branch','outsiders','final'):
            per[kind]={}
            for arm in ARMS:
                a=kind+'_'+arm;n=kind+'_native'
                if not items:continue
                groups=defaultdict(list)
                for r in items:groups[r['scaffold']].append(rr(r[a])-rr(r[n]))
                sums=np.array([sum(s) for s in groups.values()]);counts=np.array([len(s) for s in groups.values()])
                rng=np.random.default_rng(751128);draw=rng.integers(len(groups),size=(2000,len(groups)))
                per[kind][arm]=dict(mrr=float(np.mean([rr(r[a]) for r in items])),top1=sum(r[a]==1 for r in items),
                     hits=sum(r[a]>0 for r in items),new_first=sum(r[a]==1 and r[n]!=1 for r in items),
                     lost_first=sum(r[a]!=1 and r[n]==1 for r in items),
                     delta_vs_native=float(sums.sum()/len(items)),group_ci95=np.quantile(sums[draw].sum(1)/counts[draw].sum(1),[.025,.975]).tolist())
        metrics[pop]=dict(n=len(items),metrics=per)
    if abs(metrics['all']['metrics']['final']['native']['mrr']-.3368516738288762)>1e-12:
        raise ValueError('Historical pipeline control changed')
    save(OUTPUT/'dreams_native_bits_result.json',dict(status='scored',seal_sha256=seal['orders_sha256'],metrics=metrics,per_query=detail))
    print(json.dumps(metrics),flush=True)


def run(stage):
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Official RDKit required')
    RDLogger.DisableLog('rdApp.*')
    {'fit':train,'blind':blind,'score':score}[stage]()
