"""Audit Koushik v1's published virtual-tier mass windows and pre-neural top 50 on frozen panels."""
import csv
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys


BASE = 'enveda-075-vt0-coverage'
SOURCE_SHA = '461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e'
PANELS = {'np60': 60, 'mb110': 110}
QUERY_SHA = {'np60':'2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4',
             'mb110':'74929665fcceed3eb50e38f1bba500f7d208e21f7874c397b94df9071b6e75d5'}
LABEL_SHA = {'np60':'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa',
             'mb110':'47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'}
BASE_RANKS = {
    'np60':('final_native_outsider_np60_per_query.csv','e0f69d0ff06f89b21863586a53bcfcccca5f1ebd1cb013dae1afb16bb2c52ccf'),
    'mb110':('final_native_outsider_mb110_depth50_per_query.csv','a8fe29fe0ca9f0604087dc84a46feef29403341fa6f45eeaffc4506820e92d3a'),
}
LIBRARY = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'
VT = 'ishankarnick/casmi26-vt0/1'
LP = 'ishankarnick/casmi26-vtlp/2'
N_VT = 47_702_392


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def verify(path, sha):
    if digest(path)!=sha:
        raise ValueError(f'Unexpected digest for {path.name}')
    return path


def read(path):
    return json.loads(path.read_bytes())


def publish(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def locate(inputs, pattern, slug):
    matches = sorted((p for p in inputs.rglob(pattern) if slug in p.parts), key=lambda p:(len(str(p)),str(p)))
    if not matches:
        raise FileNotFoundError(f'{slug}/{pattern}')
    return matches[0]


def window(inputs, tmp, out):
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import vt_core as vt

    code = locate(inputs,'engine.py','casmi26-v3-models').parent.parent
    sys.path.insert(0,str(code))
    from casmi import chem
    vt_dir = locate(inputs,'vt_tfmask.npy','casmi26-vt0').parent
    tier = {name: np.load(vt_dir/f'vt_{name}.npy',mmap_mode='r') for name in ('mass','off','smiles')}
    if len(tier['mass'])!=N_VT or len(tier['off'])!=N_VT+1 or tier['off'][-1]!=len(tier['smiles']):
        raise ValueError('Wrong published virtual tier or offset layout')
    vt._W.update(cfg={'ERR_LO':vt.ERR_LO,'ERR_HI':vt.ERR_HI},tiers=[tier])
    windows, frames, counts = {}, [], {}
    schema=pa.schema([('query',pa.string()),('row',pa.int64()),('smiles',pa.string())])
    with pq.ParquetWriter(out/'vt0_window.parquet',schema,compression='zstd') as writer:
        for panel,count in PANELS.items():
            path=verify(tmp/(panel+'.parquet'),QUERY_SHA[panel])
            df=pd.read_parquet(path)
            if df.molecule_id.nunique()!=count:
                raise ValueError(f'Wrong neutral-mass query inventory: {panel}')
            df['molecule_id']=panel+':'+df.molecule_id.astype(str)
            nm=chem.neutral_mass(df.precursor_mz.values.astype(np.float64),df.adduct.values)
            frames.append(df)
            for name,group in df.assign(nm=nm).groupby('molecule_id',sort=False):
                vals=group.nm.values
                vals=vals[np.isfinite(vals)]
                target=float(np.median(vals)) if len(vals) else None
                hits,smiles=vt.window(target) if target is not None else ([],[])
                if hits:
                    _,lo,hi=hits[0]
                    if len(hits)!=1 or len(smiles)!=hi-lo:
                        raise ValueError('Window disagrees with native VT rows')
                    writer.write_table(pa.table({'query':[name]*len(smiles),'row':np.arange(lo,hi,dtype=np.int64),'smiles':smiles},schema=schema))
                else:
                    lo,hi=None,None
                windows[name]=dict(target=target,rows=len(smiles),lo=lo,hi=hi,spectra=len(group),
                                   adducts=dict(Counter(map(str,group.adduct))))
            counts[panel]=dict(molecules=count,total_rows=sum(r['rows'] for m,r in windows.items() if m.startswith(panel+':')))
    pd.concat(frames,ignore_index=True).to_parquet(out/'vt0_queries.parquet',index=False)
    publish(out/'vt0_window_ranges.json',windows)
    files={name:digest(out/name) for name in ('vt0_queries.parquet','vt0_window.parquet','vt0_window_ranges.json')}
    summary=dict(status='sealed',panels=counts,input_sha256=QUERY_SHA,source_sha256=SOURCE_SHA,
                 search_source='Koushik v1 vt_core.window, native v3 chem.neutral_mass, median finite neutral masses',
                 err_ppm=[vt.ERR_LO,vt.ERR_HI],tier=VT,tier_rows=N_VT,files=files)
    publish(out/'vt0_window_seal.json',summary)
    print(summary,flush=True)


def rank50(inputs,tmp,out,window_ref,window_sha):
    path=verify(locate(inputs,'vt0_window_seal.json',window_ref),window_sha)
    seal=read(path)
    ranges=read(verify(path.with_name('vt0_window_ranges.json'),seal['files']['vt0_window_ranges.json']))
    queries=verify(path.with_name('vt0_queries.parquet'),seal['files']['vt0_queries.parquet'])
    source=locate(inputs,'engine.py','casmi26-v3-models').parent.parent
    v3=locate(inputs,'ranker_0.pkl','casmi26-v3-models').parent
    pool=locate(inputs,'pool_meta.parquet','casmi26-v2-pool').parent
    vt=locate(inputs,'vt_tfmask.npy','casmi26-vt0').parent
    fold=locate(inputs,'fpnet_fold0.pt','casmi26-fold-safe-fpnet')
    prior=locate(inputs,'vt_lp_e1.npy','casmi26-vtlp')
    cfg=dict(BUDGET_S=20_000,STALL_S=2400,DEVICE='cpu',W_TF=0,W_NP=0,W_LP=0.25,LP_PATH=str(prior))
    trace_dir=out/'vt0_preselect'
    trace_dir.mkdir(exist_ok=True)
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1',
         'NUMBA_CACHE_DIR':'/tmp/vt0-cov-numba','PYTHONUNBUFFERED':'1','VT0_AUDIT_DIR':str(trace_dir)}
    target=out/'vt0_pre_neural.json'
    workers=max(1,min(4,len(os.sched_getaffinity(0))))
    subprocess.run([sys.executable,str(tmp/'vt_runner.py'),str(source),str(v3),str(pool),str(vt),str(fold),
                    str(queries),str(target),str(workers),json.dumps(cfg),'-'],env=env,check=True)
    ranks=read(target)
    for q,d in ranks.items():
        if q not in ranges or d['n_window']!=ranges[q]['rows'] or abs(d['target']-ranges[q]['target'])>1e-9:
            raise ValueError(f'Pre-neural run used different spectra or a different mass window: {q}')
        if not len(d['smiles'])==len(d['s'])<=50:
            raise ValueError(f'Unexpected cutoff: {q}')
    traces={q:digest(trace_dir/(sha256(q.encode()).hexdigest()+'.npz')) for q,r in ranks.items() if r['n_window']}
    report=dict(status='sealed', window_ref=window_ref,window_sha256=window_sha,source_sha256=SOURCE_SHA,
                processed=len(ranks),missing=sorted(set(ranges)-set(ranks)),predictions_sha256=digest(target),
                preselect_sha256=traces, preselect_semantics='Raw native fingerprint dot product and combined VTLP score for every row, recorded before sorting, pool exclusion and de-duplication.',
                tier=VT,prior=LP,scope='Unmodified VT runner FPNet ensemble plus VTLP top 50 before neural reranking and merge',
                workers=workers)
    publish(out/'vt0_rank_seal.json',report)
    print(report,flush=True)


def truth_tables(inputs,tmp):
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function
    identity=identity_function()
    truth={}
    for panel in PANELS:
        if panel=='np60':
            labels=tmp/'np_labels.parquet'
            scorer='enveda-075-final-native-outsider-np60-score'
        else:
            labels=locate(inputs,'labels.parquet','enveda-075b-external-massbank-202611')
            scorer='enveda-075-mb110-depth50-score'
        data=pq.read_table(verify(labels,LABEL_SHA[panel]),columns=['molecule_id','truth_smiles']).to_pylist()
        file,sha=BASE_RANKS[panel]
        with verify(locate(inputs,file,scorer),sha).open() as stream:
            baseline={r['molecule_id']:r for r in csv.DictReader(stream)}
        if len(data)!=PANELS[panel] or baseline.keys()!={v['molecule_id'] for v in data}:
            raise ValueError('Frozen controls and truths differ')
        for r in data:
            mid=r['molecule_id']
            row=baseline[mid]
            rank=int(row['top5_rank' if panel=='np60' else 'historical_rank'] or 0)
            all_miss=row['original_sources_missed']=='True' if panel=='np60' else row['seen_in_original_union']=='False'
            key=identity(r['truth_smiles'])
            if key is None or (all_miss and rank): raise ValueError(f'Unusable truth: {mid}')
            truth[panel+':'+mid]=dict(key=key,original_rank=rank,all_source_miss=all_miss)
    return truth


def find_window_truth(task):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit import rdBase

    if rdBase.rdkitVersion!='2026.03.3': raise ValueError('Metric RDKit version mismatch')
    RDLogger.DisableLog('rdApp.*')
    file,group,query,r = task
    rows=pq.ParquetFile(file).read_row_group(group).to_pylist() if group is not None else []
    if any(x['query']!=query for x in rows): raise ValueError('Wrong query row group')
    truth,composition=r['key']
    enum=rdMolStandardize.TautomerEnumerator()
    checked_rows=0
    invalid=0
    matches=[]
    for row in rows:
        try:
            mol=Chem.MolFromSmiles(row['smiles'])
            if mol is None:
                invalid+=1
                continue
            atoms=tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol()!='H').items()))
            if atoms!=composition: continue
            checked_rows+=1
            Chem.RemoveStereochemistry(mol)
            key=Chem.MolToInchiKey(enum.Canonicalize(mol))[:14]
            if len(key)!=14:
                invalid+=1
                continue
            if key==truth:
                matches.append(row['row'])
        except (ValueError,TypeError,RuntimeError):
            invalid+=1
    return dict(query=query,original_rank=r['original_rank'],all_source_miss=r['all_source_miss'],window_rows=len(rows),
                match=bool(matches),matching_vt_rows=matches,rows_canonicalized=checked_rows,
                invalid_rows=invalid)


def summarize(rows):
    output={}
    for panel in PANELS:
        subset=[r for r in rows if r['query'].startswith(panel+':')]
        output[panel]={}
        for name,condition in [('all',lambda x:True),('final25_miss',lambda x:not x['original_rank']),
                               ('all_source_miss',lambda x:x['all_source_miss'])]:
            items=[r for r in subset if condition(r)]
            entry=dict(n=len(items),raw_hits=sum(r['match'] for r in items),
                       raw_hit_ids=[r['query'] for r in items if r['match']],
                       no_hit_with_unresolved_structures=[r['query'] for r in items
                                                         if not r['match'] and r['invalid_rows']])
            if items and 'top50_rank' in items[0]:
                valid=[r for r in items if r['scored']]
                entry.update(pre_neural_scored=len(valid),pre_neural_top50_hits=sum(bool(r['top50_rank']) for r in valid),
                             raw_hits_with_finite_native_score=sum(bool(r['combined_raw_rank']) for r in valid),
                             raw_fingerprint_top50=sum(0 < r['fingerprint_raw_rank'] <= 50 for r in valid),
                             raw_combined_top50=sum(0 < r['combined_raw_rank'] <= 50 for r in valid),
                             lost_during_pre_neural_selection=[r['query'] for r in valid if r['match'] and not r['top50_rank']],
                             ranking_missing=[r['query'] for r in items if not r['scored']])
            output[panel][name]=entry
    return output


def score_window(inputs,tmp,out,window_ref,window_sha):
    import multiprocessing as mp
    import pyarrow.parquet as pq
    path=verify(locate(inputs,'vt0_window_seal.json',window_ref),window_sha)
    seal=read(path)
    raw=verify(path.with_name('vt0_window.parquet'),seal['files']['vt0_window.parquet'])
    windows=read(verify(path.with_name('vt0_window_ranges.json'),seal['files']['vt0_window_ranges.json']))
    truth=truth_tables(inputs,tmp)
    if truth.keys()!=windows.keys(): raise ValueError('Inconsistent query identities')
    table=pq.ParquetFile(raw); groups={}
    for i in range(table.num_row_groups):
        group=table.metadata.row_group(i)
        c=group.column(0).statistics
        if c.min!=c.max or c.min in groups or windows[c.min]['rows']!=group.num_rows:
            raise ValueError('Invalid window range or mixed row group')
        groups[c.min]=i
    jobs=[(str(raw),groups.get(q),q,r) for q,r in truth.items()]
    jobs.sort(key=lambda x: -windows[x[2]]['rows'])
    ctx=mp.get_context('fork')
    workers=max(1,min(4,len(os.sched_getaffinity(0))))
    rows=[]
    with ctx.Pool(workers) as pool:
        for item in pool.imap_unordered(find_window_truth,jobs,chunksize=1):
            rows.append(item)
            if len(rows)%10==0: print(f'finished {len(rows)}/{len(jobs)}',flush=True)
    rows.sort(key=lambda r:r['query'])
    per=out/'vt0_raw_per_query.json'
    publish(per,rows)
    result=dict(status='scored',window_ref=window_ref,window_sha256=window_sha,labels_sha256=LABEL_SHA,
                workers=workers,panels=summarize(rows),per_query_sha256=digest(per))
    publish(out/'vt0_raw_metrics.json',result)
    print(result,flush=True)


def score_rank(inputs,tmp,out,ranks_ref,ranks_sha,raw_ref,raw_sha):
    import numpy as np
    from c39_request_cache import identity_function
    identity=identity_function()
    rank_path=verify(locate(inputs,'vt0_rank_seal.json',ranks_ref),ranks_sha)
    rank_seal=read(rank_path); ranks=read(verify(rank_path.with_name('vt0_pre_neural.json'),rank_seal['predictions_sha256']))
    path=verify(locate(inputs,'vt0_raw_metrics.json',raw_ref),raw_sha)
    raw=read(path); rows=read(verify(path.with_name('vt0_raw_per_query.json'),raw['per_query_sha256']))
    if rank_seal['window_sha256']!=raw['window_sha256']: raise ValueError('Different raw-window controls')
    true=truth_tables(inputs,tmp)
    for r in rows:
        q=r['query']; d=ranks.get(q)
        r['scored']=d is not None
        r['top50_rank']=next((i for i,s in enumerate(d['smiles'],1) if identity(s)==true[q]['key']),0) if d else None
        r['fingerprint_raw_rank'],r['combined_raw_rank']=0,0
        if d and r['match']:
            filename=sha256(q.encode()).hexdigest()+'.npz'
            trace_path=verify(rank_path.parent/'vt0_preselect'/filename,rank_seal['preselect_sha256'][q])
            with np.load(trace_path) as trace:
                starts=int(trace['start'])
                indices=np.asarray(r['matching_vt_rows'],dtype=np.int64)-starts
                for field,name in [('fz','fingerprint_raw_rank'),('combined','combined_raw_rank')]:
                    value=trace[field]
                    if len(value)!=r['window_rows'] or np.any(indices<0) or np.any(indices>=len(value)):
                        raise ValueError(f'Native scores are not aligned to the committed VT0 window: {q}')
                    # Stable descending ordering exactly like vt_core, before any pool/duplicate removal.
                    inverse=np.empty(len(value),dtype=np.int64)
                    inverse[np.argsort(-value,kind='stable')]=np.arange(1,len(value)+1)
                    r[name]=min((int(inverse[i]) for i in indices if np.isfinite(value[i])),default=0)
        if r['top50_rank'] and not r['match']: raise ValueError('A retained true structure is absent from its source window')
    p=out/'vt0_recall_per_query.json'; publish(p,rows)
    result=dict(status='scored',window_sha256=raw['window_sha256'],raw_score_sha256=raw_sha,rank_seal_sha256=ranks_sha,
                scope=rank_seal['scope'],panels=summarize(rows),per_query_sha256=digest(p))
    publish(out/'vt0_recall_metrics.json',result)
    print(result,flush=True)
