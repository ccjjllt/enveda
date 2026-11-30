"""Cross-acquisition reference retrieval for the entire natural-product example source."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

COMP='enveda-casmi26-molecule-id-mass-spectra'
QUERY_LIBRARY='enveda-np-examples'
QUERY_INSTRUMENT='timstof'
NEUTRAL_SHIFT={'[M+H]+':-1.007276,'[M-H]-':1.007276}
COL=['ingest_lib','instrument_type','normalized_smiles','precursor_mz','adduct','ms2_mzs','ms2_normalized_intensities']
TAUT=rdMolStandardize.TautomerEnumerator()
WORK=Path('/kaggle/working')
AGGREGATORS={'gnps','mona','massbank','msdial','spectraverse'}
UNKNOWN={'','unknown','none','na','nan','n/a','other','unavailable','not specified'}


def norm(text):
    return str(text or '').lower().strip().replace(' ','')


@lru_cache(maxsize=50000)
def describe(smiles):
    mol=Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or len(Chem.GetMolFrags(mol))!=1: return None
    Chem.RemoveStereochemistry(mol)
    heavy=Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum()>1)
    identity=Chem.MolToInchiKey(TAUT.Canonicalize(mol))[:14]+'|'+','.join(f'{k}{n}' for k,n in sorted(heavy.items()))
    return identity,rdMolDescriptors.CalcMolFormula(mol),rdMolDescriptors.CalcExactMolWt(mol)


def peaks(row,query):
    mass=float(row['precursor_mz'])
    m=np.asarray(row['ms2_mzs'],dtype=np.float64)
    v=np.asarray(row['ms2_normalized_intensities'],dtype=np.float64)
    if len(m)!=len(v): return None
    mask=np.isfinite(m)&np.isfinite(v)&(m>0)&(v>0)
    if query: mask&=m<=mass+.5
    m,v=m[mask],v[mask]
    if len(m)<4: return None
    order=np.argsort(m,kind='stable')
    m,v=m[order],v[order]
    # Copy check removes the precursor envelope and tiny peaks before comparing
    # two scans. Common re-exports can differ in scaling, peak order or rounding.
    core=(m<mass-.5)&(v>=.005*v.max())
    if core.sum()<4: return None
    pick=np.where(core)[0]
    pick=np.sort(pick[np.argsort(-v[pick],kind='stable')[:80]])
    ci=np.sqrt(v[pick]); ci/=np.linalg.norm(ci)+1e-12
    signal=np.sqrt(v); signal/=np.linalg.norm(signal)+1e-12
    fingerprint=sha256(np.c_[m[pick].round(3),ci.round(4)].astype('<f8').tobytes()).hexdigest()
    return (m,signal,m[pick],ci,fingerprint)


def dot(left,right,core=False):
    # Same 0.015 Da, one-to-one greedy peak assignment as the public APEX cell.
    a,x=left[2:4] if core else left[:2]
    b,y=right[2:4] if core else right[:2]
    tol=0.01 if core else .015
    lo=np.searchsorted(b,a-tol,'left'); hi=np.searchsorted(b,a+tol,'right')
    matches=[(x[i]*y[j],i,j) for i in np.where(hi>lo)[0] for j in range(lo[i],hi[i])]
    used_a=set();used_b=set();score=0.
    for weight,i,j in sorted(matches,reverse=True):
        if i not in used_a and j not in used_b:
            used_a.add(i);used_b.add(j);score+=weight
    return float(score),len(used_a)


def copy(left,right):
    if left[4]==right[4]: return True
    score,n=dot(left,right,True)
    return score>=.97 and n>=.8*max(len(left[2]),len(right[2]))


def queries(path):
    tab=pq.read_table(path,columns=COL,filters=[('ingest_lib','=',QUERY_LIBRARY)])
    grouped=defaultdict(list);answers={};counts=Counter()
    for row in tab.to_pylist():
        counts['source_rows']+=1
        add=row['adduct'];instrument=norm(row['instrument_type'])
        if add not in NEUTRAL_SHIFT or instrument!=QUERY_INSTRUMENT: continue
        spectrum=peaks(row,True)
        info=describe(row['normalized_smiles'])
        m=row['precursor_mz']
        if spectrum is None or info is None or not m or not np.isfinite(m): continue
        key,formula,_=info
        qid=sha256(('library-source-support/'+key).encode()).hexdigest()[:20]
        answers[qid]=(key,formula)
        grouped[qid].append((add,float(m),spectrum))
    for qid,records in grouped.items():
        kept=[]
        for add,m,spec in sorted(records,key=lambda r:(r[0],r[1],r[2][4])):
            if any(add==prev and copy(spec,other) for prev,_,other in kept):
                counts['within_query_replicates_removed']+=1
            else: kept.append((add,m,spec))
        grouped[qid]=kept
    counts['usable_identities']=len(grouped)
    counts['distinct_scans']=sum(map(len,grouped.values()))
    return grouped,answers,dict(counts)


def source_family(name):
    # Aggregators can re-export each other's original acquisition. Count their
    # entire family once; another family must also supply a dissimilar scan.
    return 'merged_public_archives' if name in AGGREGATORS else name


def collect(train, grouped):
    targets=defaultdict(list)
    for mid,scans in grouped.items():
        for adduct,mz,_ in scans: targets[adduct].append((mz,mid))
    index={}
    for adduct,targets_for_add in targets.items():
        ordered=sorted(targets_for_add);index[adduct]=(np.array([v for v,_ in ordered]),ordered)
    centers={m:float(np.median([v+NEUTRAL_SHIFT[a] for a,v,_ in rows])) for m,rows in grouped.items()}
    bank=defaultdict(list)
    candidate_formula=defaultdict(dict)
    inventory=Counter()
    dataset=pq.ParquetFile(train)
    if dataset.metadata.num_rows!=2539608: raise ValueError('Unexpected competition training rows')
    for batch in dataset.iter_batches(batch_size=12288,columns=COL):
        prec=batch.column('precursor_mz').to_numpy(zero_copy_only=False)
        add=batch.column('adduct').to_numpy(zero_copy_only=False)
        select=np.zeros(len(batch),bool)
        for code,(qmass,_) in index.items():
            # Invert the precise public q*10ppm+0.002 window conservatively.
            low=(prec-.002)/(1.+1.e-5); high=(prec+.002)/(1.-1.e-5)
            select|=(add==code)&np.isfinite(prec)&(np.searchsorted(qmass,low,'left')<np.searchsorted(qmass,high,'right'))
        for row in batch.filter(pa.array(select)).to_pylist():
            source=norm(row['ingest_lib']); device=norm(row['instrument_type'])
            if (source in UNKNOWN or 'enveda' in source or device in UNKNOWN or 'tims' in device
                    or 'unknown' in device or 'unspecified' in device):
                continue
            spectrum=peaks(row,False)
            info=describe(row['normalized_smiles'])
            if spectrum is None or info is None: continue
            key,formula,exact=info
            code,mass=row['adduct'],float(row['precursor_mz'])
            qmass,ordered=index[code]
            a=bisect_left(qmass,(mass-.002)/(1.+1.e-5))
            b=bisect_right(qmass,(mass+.002)/(1.-1.e-5))
            for mid in {s[1] for s in ordered[a:b]}:
                if abs(exact-centers[mid])>max(.003,centers[mid]*10e-6):
                    continue
                candidate_formula[mid][key]=formula
                bank[mid].append((key,source,device,code,mass,spectrum))
                inventory['query_reference_pairs_before_copy_filter']+=1
    print('Mass-window reference records',dict(inventory),flush=True)
    return bank,candidate_formula,inventory


def rank(grouped,bank,formulas,inventory):
    result={}
    for mid,queries_for_m in sorted(grouped.items()):
        by_id=defaultdict(list); exact_seen=set(); calls=0
        for key,source,device,code,mass,spec in bank[mid]:
            dedup=(key,source_family(source),code,spec[4],round(mass,4))
            if dedup in exact_seen: continue
            exact_seen.add(dedup)
            # Compare to all query scans of the same precursor within the match
            # window, so a copy at a second collision energy cannot corroborate.
            compatible=[(mz,q) for ad,mz,q in queries_for_m if ad==code and abs(mass-mz)<=mz*10e-6+.002]
            if not compatible: continue
            if any(copy(q,spec) for _,q in compatible):
                inventory['near_duplicate_query_reference_removed']+=1
                continue
            best=0.
            for _,q in compatible:
                s,n=dot(q,spec);calls+=1
                if n>=4:best=max(best,s)
            if best>0: by_id[key].append((best,source_family(source),device,code,spec))
        evidence={}
        for key,rows in by_id.items():
            rows.sort(key=lambda v:(-v[0],v[1],v[2],v[4][4]))
            primary=rows[0]
            second=next((r for r in rows[1:] if r[1]!=primary[1] and
                         # No cross-mode confluence of incompatible precursor chemistries here.
                         r[3]==primary[3] and not copy(primary[4],r[4])),None)
            evidence[key]=(primary[0],second[0] if second else 0.)
        base=sorted(evidence,key=lambda k:(-evidence[k][0],k))
        guarded=list(base);unguarded=list(base)
        if base:
            leader=evidence[base[0]][0]
            # Prespecified ambiguous calls only: the contender has similar best
            # match plus an independently acquired and sufficiently strong second match.
            options=[k for k in base[:5] if evidence[k][0]>=max(.72,leader-.08) and evidence[k][1]>=.72]
            if options:
                def strength(k):
                    first,second=evidence[k]
                    return ((first+second)/2.,first)
                chosen=max(options,key=strength)
                if chosen!=base[0] and strength(chosen)>strength(base[0]):
                    pos=base.index(chosen)
                    unguarded[0],unguarded[pos]=unguarded[pos],unguarded[0]
                    if leader<.9:guarded=list(unguarded)
        result[mid]=dict(baseline=base[:25],guarded=guarded[:25],unguarded=unguarded[:25],
                         evidence={k:[round(a,9),round(b,9)] for k,(a,b) in evidence.items()},
                         formulas=formulas.get(mid,{}),reference_spectrum_comparisons=calls)
    return result


def score(rows,truths):
    groups=defaultdict(list)
    for mid,r in rows.items():
        key,formula=truths[mid]
        # Formulas/labels only stratify sealed predictions retrospectively.
        rr={}
        for arm in ('baseline','guarded','unguarded'):
            rr[arm]=r[arm].index(key)+1 if key in r[arm] else 0
        leader=r['baseline'][0] if r['baseline'] else None
        strong=bool(leader and r['evidence'][leader][0]>=.9)
        same_formula=sum(r['formulas'][candidate]==formula for candidate in r['evidence'])
        groups['all'].append((rr,strong))
        if key in r['evidence']: groups['has_scored_independent_reference'].append((rr,strong))
        if key in r['evidence'] and same_formula>=2: groups['has_reference_and_mass_isomers'].append((rr,strong))
        if strong: groups['high_confidence_leader'].append((rr,strong))
        if leader and r['evidence'][leader][0]>=.8: groups['apex_cosine_0_80_or_higher'].append((rr,strong))
        if any(x[1]>=.72 for x in r['evidence'].values()): groups['has_corroborating_reference_0_72'].append((rr,strong))
        if r['guarded']!=r['baseline']: groups['guarded_changed'].append((rr,strong))
    out={}
    for name,data in groups.items():
        summary={}
        for arm in ('baseline','guarded','unguarded'):
            rank=np.array([r[arm] for r,_ in data]);base=np.array([r['baseline'] for r,_ in data])
            rec=lambda a: np.divide(1.,a,out=np.zeros(len(a)),where=a>0)
            summary[arm]=dict(mrr25=float(rec(rank).mean()),delta_mrr25=float((rec(rank)-rec(base)).mean()),
                              top1=int((rank==1).sum()),new_top1=int(((rank==1)&(base!=1)).sum()),
                              lost_top1=int(((rank!=1)&(base==1)).sum()))
        out[name]=dict(molecules=len(data),models=summary)
    return out


def main():
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion!='2026.03.3': raise ValueError('Contest RDKit required')
    train,=(path for path in Path('/kaggle/input').rglob('train.parquet') if COMP in [str(s).lower() for s in path.parts])
    grouped,answers,availability=queries(train)
    bank,formulas,inventory=collect(train,grouped)
    frozen=rank(grouped,bank,formulas,inventory)
    path=WORK/'cross_source_library_blind.json'
    path.write_text(json.dumps(frozen,separators=(',',':')))
    raw=path.read_bytes()
    report=score(json.loads(raw),answers)
    result=dict(status='scored independent spectra retrieval',source=QUERY_LIBRARY,query_instrument=QUERY_INSTRUMENT,
                scope='Known identities only as a separate class-1 proxy. Not an unseen-structure identification benchmark.',
                availability=availability,reference_inventory=dict(inventory),counts=report,
                blind_sha256=sha256(raw).hexdigest(),rdkit=rdBase.rdkitVersion,
                true_formula_used_in_retrieval=False,reference_raw_provenance_limit='Different ingest/source families and near-duplicate filtering do not prove distinct laboratory accession.')
    (WORK/'cross_source_library_score.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
