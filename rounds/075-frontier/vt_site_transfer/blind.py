"""Reorder full-window virtual candidates within the native FPNet+VTLP top-50 formula slots."""
from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest,sha256
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem import rdFingerprintGenerator,rdMolDescriptors

INPUT=Path('/kaggle/input')
OUT=Path('/kaggle/working')
WINDOW='enveda-075-vt0-coverage-window'
NATIVE='enveda-075-vt0-coverage-rank'
SITE='enveda-075-sibling-site-preference'
PINS={'window':'59ab8ff406c4e2e440d709a37f3850e67699205e0773f29ca4114338f4a1deb4',
      'native':'43ce52ad1cb387df46f5045aa57d8b033a0b79d2153f48ef02189a5210f68d87',
      'site_weights':'c6247b3fd3c5bf70a45f9c288922a08bd67dfc23f3ce10541d7a7ad1a7951bfb',
      'mother_pool':'82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'}
ARMS=('native','blend','site','permuted')
WEIGHTS=np.zeros(4096,dtype=float)
FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
MEM={}


def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def pin(p,expected):
    if digest(p)!=expected:raise ValueError(f'Input drift: {p.name}')
    return p


def locate(slug,name):
    matches=sorted((p for p in INPUT.rglob(name) if slug in p.parts),key=lambda p:(len(str(p)),str(p)))
    if not matches:raise FileNotFoundError(slug+'/'+name)
    return matches[0]


def read(p):
    return json.loads(p.read_bytes())


@lru_cache(maxsize=32000)
def site_feature(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:return None
    c=FP.GetCountFingerprint(mol).GetNonzeroElements()
    return rdMolDescriptors.CalcMolFormula(mol),sum(WEIGHTS[int(i)]*n for i,n in sorted(c.items()))


def prepare():
    global WEIGHTS
    root=pin(locate(WINDOW,'vt0_window_seal.json'),PINS['window'])
    ws=read(root)
    wp=pin(root.with_name('vt0_window.parquet'),ws['files']['vt0_window.parquet'])
    ranges=read(pin(root.with_name('vt0_window_ranges.json'),ws['files']['vt0_window_ranges.json']))
    nr=pin(locate(NATIVE,'vt0_rank_seal.json'),PINS['native']); native=read(nr)
    if native['window_sha256']!=PINS['window'] or native['processed']!=170 or native['missing']:
        raise ValueError('Native FPNet/VTLP scores are incomplete or refer to another window')
    ranks=read(pin(nr.with_name('vt0_pre_neural.json'),native['predictions_sha256']))
    if ranges.keys()!=ranks.keys():raise ValueError('Window/native populations differ')
    weights=read(pin(locate(SITE,'site_preference_weights.json'),PINS['site_weights']))
    if (weights['dim'],weights['radius'],weights['include_chirality'],weights['intercept'])!=(4096,2,False,0.):
        raise ValueError('Site model representation changed')
    for i,w in weights['coefficients'].items(): WEIGHTS[int(i)]=w
    pool=pin(locate('casmi26-v2-pool','pool_meta.parquet'),PINS['mother_pool'])
    code=locate('casmi26-v3-models','engine.py').parent.parent
    sys.path.insert(0,str(code))
    from casmi import chem
    groups={}
    table=pq.ParquetFile(wp)
    for i in range(table.num_row_groups):
        meta=table.metadata.row_group(i);stats=meta.column(0).statistics
        if stats.min!=stats.max or stats.min in groups or meta.num_rows!=ranges[stats.min]['rows']:
            raise ValueError('Unexpected row grouping')
        groups[stats.min]=i
    MEM.update(pool=set(pd.read_parquet(pool,columns=['key']).key.to_list()),
               score_key=lru_cache(maxsize=32000)(chem.score_key),traces=nr.parent/'vt0_preselect',
               windows=ranges,parquet=wp,groups=groups,ranks=ranks,pins=native['preselect_sha256'])
    return sorted(ranks,key=lambda q:-ranges[q]['rows'])


def rank_query(query):
    row=MEM['windows'][query]; archived=MEM['ranks'][query]
    if not row['rows']:
        if archived['smiles']:raise ValueError('Nonempty native outputs with empty mass window')
        return query,dict(arms={a:[] for a in ARMS},selected={},window_rows=0,finite=0,formula_count=0)
    df=pq.ParquetFile(MEM['parquet']).read_row_group(MEM['groups'][query],use_threads=False).to_pandas()
    start=int(row['lo'])
    if (df['query'].nunique()!=1 or df['query'].iat[0]!=query or
        not np.array_equal(df['row'].to_numpy(),np.arange(start,int(row['hi'])))):
        raise ValueError('Raw VT row identity mismatch')
    smiles=df.smiles.to_list()
    tr=pin(MEM['traces']/(sha256(query.encode()).hexdigest()+'.npz'),MEM['pins'][query])
    with np.load(tr) as data:
        if int(data['start'])!=start:raise ValueError('Shifted native trace')
        native=data['combined'];fz=data['fz']
    if not len(native)==len(smiles)==len(fz):raise ValueError('Unequal native trace lengths')
    # Native hard score filter, then the same key extraction/uniqueness/mother-pool veto as the original.
    finite=np.flatnonzero(np.isfinite(native))
    key_fn=MEM['score_key']; pool=MEM['pool']
    def eligible(i,seen):
        k=key_fn(smiles[i])
        if k is None or k in seen:return None
        seen.add(k)
        return None if k in pool else k
    base=[];base_keys=[];seen=set()
    for i in finite[np.argsort(-native[finite],kind='stable')]:
        k=eligible(i,seen)
        if k is not None:base.append(int(i));base_keys.append(k)
        if len(base)==50:break
    if [smiles[i] for i in base]!=archived['smiles'] or base_keys!=archived['keys']:
        raise ValueError('Exact native top-50 reproduction failed: '+query)
    # Percentiles are computed among ALL finite candidates of the formula, before key/pool
    # de-duplication. Retained output rows obey the native key/pool filter in every arm.
    meta={};by_formula=defaultdict(list)
    for i in finite:
        v=site_feature(smiles[i])
        if v is None: raise ValueError('Finite native row has no RDKit fingerprint')
        meta[int(i)]=v;by_formula[v[0]].append(int(i))
    slots=[meta[i][0] for i in base];arms={'native':base}
    queues={a:{} for a in ARMS if a!='native'}
    for formula in dict.fromkeys(slots):
        ix=np.array(by_formula[formula],dtype=int)
        values=np.array([meta[i][1] for i in ix])
        p_native=rankdata(native[ix],method='average')/len(ix)
        p_site=rankdata(values,method='average')/len(ix)
        seed=int.from_bytes(sha256(('site-vt-transfer-v1/'+query+'/'+formula).encode()).digest()[:8],'little')
        rng=np.random.default_rng(seed)
        vals={'blend':(p_native+p_site)/2,'site':p_site,'permuted':(p_native+rng.permutation(p_site))/2}
        for a,z in vals.items():
            queues[a][formula]=iter(ix[np.argsort(-z,kind='stable')].tolist())
    for arm,order in queues.items():
        seen=set(); selected=[]
        for formula in slots:
            for i in order[formula]:
                if eligible(i,seen) is not None:
                    selected.append(i);break
            else: raise ValueError('Could not preserve a native formula slot: '+query+'/'+formula)
        arms[arm]=selected
    summary={}
    for i in set(j for order in arms.values() for j in order):
        summary[str(i+start)]=dict(smiles=smiles[i],native_key=key_fn(smiles[i]),formula=meta[i][0],
                                   site=float(meta[i][1]),combined=float(native[i]),fingerprint=float(fz[i]))
    converted={a:[i+start for i in order] for a,order in arms.items()}
    return query,dict(arms=converted,selected=summary,window_rows=len(smiles),finite=len(finite),
                      formula_count=len(by_formula),native_slots=len(base))


def main():
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Competition RDKit required')
    qs=prepare();rows={}
    workers=max(1,min(4,len(os.sched_getaffinity(0))))
    with mp.get_context('fork').Pool(workers) as pool:
        for q,r in pool.imap_unordered(rank_query,qs,chunksize=1):
            rows[q]=r
            if len(rows)%10==0:print('sealed query',len(rows),len(qs),flush=True)
    if len(rows)!=170:raise ValueError('Incomplete panel')
    path=OUT/'vt_site_orders.json'
    path.write_text(json.dumps(dict(sorted(rows.items())),separators=(',',':'),allow_nan=False))
    by_panel={}
    for p in ('np60','mb110'):
        selected=[r for q,r in rows.items() if q.startswith(p+':')]
        by_panel[p]=dict(queries=len(selected),raw_rows=sum(r['window_rows'] for r in selected),
                         native_finite_rows=sum(r['finite'] for r in selected),
                         native_slot_count=sum(len(r['arms']['native']) for r in selected),
                         changed_first={a:sum(r['arms'][a][:1]!=r['arms']['native'][:1] for r in selected) for a in ARMS})
    seal=dict(status='sealed',score_semantics='pre-neural VT nomination only; native slots, native key and mother-pool filter',
              primary='within-formula equal percentile blend of native FPNet+VTLP and frozen product-only site prior',
              controls=['unmodified native', 'site only', 'native with fixed within-formula shuffled site percentiles'],
              pins=PINS,workers=workers,coverage=by_panel,orders_sha256=digest(path))
    (OUT/'vt_site_seal.json').write_text(json.dumps(seal,indent=2)+'\n')
    print(json.dumps(seal),flush=True)


if __name__=='__main__':
    main()
