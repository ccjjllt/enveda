"""Archive Koushik APEX candidate-level evidence with fixed rule variants and provenance exclusion."""
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.Descriptors import ExactMolWt

ROOT=Path('/kaggle/input')
OUT=Path('/kaggle/working')
A='casmi26-extlib-gnps-full'
B='casmi-2026-spectral-library-massbankharmonized'
E180='enveda-075-e180-full-blind-input'
EBASE='enveda-075-first-formula-baseline-e180'
NP='enveda-075-np-recall-base'
COMP='enveda-casmi26-molecule-id-mass-spectra'
SCANS=('molecule_id','spectrum_id','adduct','ionization_mode','precursor_mz','ms2_mzs','ms2_normalized_intensities')
ARMS=('stock','mass_first','A_single_sqrt','B_reported_precursor','B_reported_precursor_adduct')
COHORTS=('enveda-np-examples','enveda-180')


def mounted(slug,name):
    paths=[p for p in ROOT.rglob(name) if slug.lower() in [s.lower() for s in p.parts]]
    if len(paths)!=1:raise ValueError(f'{slug}/{name}: {len(paths)} matching inputs')
    return paths[0]


def stable(text):
    return sha256(('APEX20261128|'+text).encode()).hexdigest()


def heldout_id(src,key,adduct):
    return 'q_'+stable('|'.join([src,key,adduct]))[:22]


def make_query_panel():
    query_groups={}
    expected_hashes={'e180':('6fe782c57481b6fea95d1197da05ce4968c393881e3d962bcf8cdaed09b3bf7b',E180,'test.parquet'),
                     'np60':('2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4',None,'test.parquet')}
    for cohort,(expected,slug,name) in expected_hashes.items():
        path=mounted(slug,name) if slug else Path('/tmp/apex_np60_measured.parquet')
        assert sha256(path.read_bytes()).hexdigest()==expected
        frame=pd.read_parquet(path,columns=list(SCANS))
        lm=NP_LIBRARY
        if cohort=='e180':
            evidence=pd.read_parquet(mounted(EBASE,'frozen_candidate_evidence.parquet'),columns=['molecule_id','library_max'])
            lm=evidence.groupby('molecule_id',sort=False).library_max.first().to_dict()
        assert set(lm)==set(frame.molecule_id)
        for mid,rows in frame.groupby('molecule_id',sort=True):
            query_groups[(cohort,str(mid))]=(rows.to_dict('records'),float(lm[mid]),'enveda-180' if cohort=='e180' else NP_SOURCES[mid])
    # Additional adduct-specific retrieval probes. Only a hashed grouping identity is required for inference;
    # the evaluation job separately reconstructs normalized labels. Sample by stable ID within source/adduct.
    path=mounted(COMP,'train.parquet')
    cols=['ingest_lib','inchikey14','adduct','ionization_mode','precursor_mz','ms2_mzs','ms2_normalized_intensities']
    frame=pq.read_table(path,columns=cols,filters=[('ingest_lib','in',list(COHORTS))]).to_pandas()
    frame=frame[frame.adduct.isin(_ADD) & frame.inchikey14.notna()]
    frame['mid']=[heldout_id(src,k,a) for src,k,a in frame[['ingest_lib','inchikey14','adduct']].itertuples(index=False,name=None)]
    del frame['inchikey14']
    for (source,adduct),gr in frame.groupby(['ingest_lib','adduct'],sort=True):
        ids=set(sorted(set(gr.mid))[:120])
        for mid,part in gr[gr.mid.isin(ids)].groupby('mid',sort=True):
            scans=part.to_dict('records')
            def order(row):
                mz=np.asarray(row['ms2_mzs'],dtype='<f8').tobytes()
                it=np.asarray(row['ms2_normalized_intensities'],dtype='<f8').tobytes()
                return sha256(mz+it).digest()
            distinct={order(s):s for s in scans}
            query_groups[('enveda_adduct',mid)]=([distinct[h] for h in sorted(distinct)[:3]],None,source)
    return query_groups


def token(s):
    return re.sub('[^a-z0-9]','',str(s).lower())


def normalize_adduct(a):
    a=str(a).strip().replace(' ','')
    return {'[M+FA-H]-':'[M+CH2O2-H]-','[M+HCOO]-':'[M+CH2O2-H]-'}.get(a,a)


@lru_cache(100000)
def neutral_mass(smiles):
    mol=Chem.MolFromSmiles(smiles)
    return float(ExactMolWt(mol)) if mol is not None else None


def load_refs():
    a=pd.read_parquet(mounted(A,'ext_meta.parquet')).reset_index(drop=True)
    b=pd.read_parquet(mounted(B,'spectra.parquet')).reset_index(drop=True)
    build=json.loads(mounted(A,'BUILD.json').read_bytes())
    assert 'sqrt(intensity/max)' in build['format'] and build['rows']==len(a)
    am=np.load(mounted(A,'ext_mz.npy'),mmap_mode='r')
    ai=np.load(mounted(A,'ext_in.npy'),mmap_mode='r')
    assert am.shape==ai.shape==(len(a),128)
    assert {'precursor_mz','adduct','source_institution','authors','source'}<=set(b.columns)
    meta=[]
    for lib,table in [('A',a),('B',b)]:
        for r in table.itertuples():
            if lib=='A':
                src=str(r.source_library)
                if 'nist' in src.lower():continue
                smi=str(r.normalized_smiles);mode=1 if 'pos' in str(getattr(r,'ionization_mode','positive')).lower() else -1
                pr=float(r.precursor_mz);measured=pr;adduct=normalize_adduct(getattr(r,'adduct',''))
            else:
                if bool(r.is_casmi_subset) or pd.isna(r.smiles):continue
                src=' '.join(str(x) for x in [r.source,r.source_institution,r.authors])
                if 'nist' in src.lower() or 'enveda' in src.lower():continue
                smi=str(r.smiles);mode=1 if 'pos' in str(r.ion_mode).lower() else -1
                pr=float(r.exact_mass)+1.007276*mode
                measured=float(r.precursor_mz) if pd.notna(r.precursor_mz) else float('nan')
                adduct=normalize_adduct(r.adduct)
            if not np.isfinite(pr) or pr<=0:continue
            meta.append((lib,int(r.Index),pr,measured if np.isfinite(measured) and measured>0 else pr,
                         mode,smi,adduct,token(src)))
    masses=np.asarray([[r[2],r[3]] for r in meta])
    indices=[]
    for c in (0,1):
        order=np.argsort(masses[:,c],kind='stable')
        indices.append((masses[order,c],order))
    @lru_cache(5000)
    def peaks(i):
        lib,n=meta[i][:2]
        if lib=='A':mz,it=am[n],ai[n]
        else:mz,it=b.at[n,'mzs'],b.at[n,'intensities']
        mz,it=np.asarray(mz,dtype=np.float64),np.asarray(it,dtype=np.float64)
        good=(mz>0)&(it>0)
        mz,it=mz[good],it[good]
        order=np.argsort(mz)
        return mz[order],it[order]
    schema=dict(A_rows=len(a),B_rows=len(b),A_build=build,
                A_after_exclusions=sum(r[0]=='A' for r in meta),B_after_exclusions=sum(r[0]=='B' for r in meta),
                B_reported_precursor=int((b.precursor_mz.notna()&(b.precursor_mz>0)).sum()),
                B_adducts={str(k):int(v) for k,v in b.adduct.value_counts(dropna=False).items()})
    return meta,indices,peaks,schema


def near_copy(qm,qi,rm,ri):
    if min(len(qm),len(rm))<3:return False
    def reliable(mz,intensity):
        ok=intensity>=.01*np.max(intensity)
        x,y=mz[ok],intensity[ok]
        top=np.argsort(-y,kind='stable')[:60]
        ordered=top[np.argsort(x[top],kind='stable')]
        return x[ordered],y[ordered]
    qx,qy=reliable(qm,qi);rx,ry=reliable(rm,ri)
    score,k=calc_cosine(qx,qy,rx,ry,tol=.01)
    return k>=3 and score>=.985 and k>=.90*max(len(qx),len(rx))


def assess(cohort,mid,rows,lm,source,meta,indices,peaks):
    qs=[]
    for r in rows:
        mz=np.asarray(r['ms2_mzs'],dtype=np.float64);it=np.asarray(r['ms2_normalized_intensities'],dtype=np.float64)
        pr=float(r['precursor_mz']);ok=(mz>0)&(it>0)&(mz<=pr+.5)
        mz,it=mz[ok],it[ok];idx=np.argsort(mz)
        qs.append((pr,1 if 'pos' in str(r['ionization_mode']).lower() else -1,str(r['adduct']),mz[idx],it[idx]))
    masses=[p+_ADD[a] for p,_,a,_,_ in qs if a in _ADD and p>0]
    center=float(np.median(masses)) if masses else None
    # Sorting by original global reference order during ties reproduces the stock stable mass sort.
    rankings={a:{} for a in ARMS}
    banned=set()
    visited=set()
    for qi,(p,mode,adduct,x,y) in enumerate(qs):
        tol=p*10e-6+.002
        found=[]
        for vals,idx in indices:
            found.append(set(idx[np.searchsorted(vals,p-tol,'left'):np.searchsorted(vals,p+tol,'right')].tolist()))
        for i in found[0]|found[1]:
            if i in banned:continue
            lib,n,pr,measured,rmode,smi,ref_a,provenance=meta[i]
            if mode!=rmode:continue
            src=token(source)
            if ('enveda' in provenance or ('myco' in src and ('myco' in provenance or 'helmholtz' in provenance))
                 or ('eawag' in src and (lib=='B' or 'massbank' in provenance or 'eawag' in provenance))
                 or ('tuebingen' in src and (lib=='A' or 'tuebingen' in provenance))):
                banned.add(i);continue
            rm,ri=peaks(i)
            if len(rm)<3:continue
            if i not in visited:
                visited.add(i)
                if any(near_copy(qx,qy,rm,ri**2 if lib=='A' else ri) or
                       (lib=='A' and near_copy(qx,qy,rm,ri)) for _,qm,_,qx,qy in qs if qm==mode):
                    banned.add(i);continue
            mass=neutral_mass(smi)
            valid=center is None or mass is None or abs(center-mass)<=max(.003,1e-5*center)
            stock,n_stock=calc_cosine(x,y,rm,ri)
            fixed,n_fixed=calc_cosine(x,y,rm,ri**2) if lib=='A' and i in found[0] else (stock,n_stock)
            for arm,within,score,num,rmass in (
                ('stock',i in found[0],stock,n_stock,pr),
                ('mass_first',i in found[0] and valid,stock,n_stock,pr),
                ('A_single_sqrt',i in found[0],fixed,n_fixed,pr),
                ('B_reported_precursor',i in found[1],stock,n_stock,measured),
                ('B_reported_precursor_adduct',i in found[1] and (lib=='A' or ref_a not in _ADD or normalize_adduct(adduct)==ref_a),stock,n_stock,measured)):
                if within and num>=4 and score>=.72:
                    # Same candidate may appear in multiple measurements; preserve the Koushik winner and per-origin score.
                    key=(smi,lib)
                    value=(float(score),-qi,-rmass,-i)
                    old=rankings[arm].get(key)
                    if old is None or value>tuple(old['order']):
                        rankings[arm][key]=dict(s=smi,lib=lib,order=value,valid=bool(valid),
                                                adduct=adduct,source_row=n,peaks=int(num))
    answers={}
    for arm,items in rankings.items():
        items_list=sorted(items.values(),key=lambda x:x['order'],reverse=True)
        answers[arm]=items_list
    return dict(cohort=cohort,mid=mid,origin=source,library_max=lm,adducts=sorted({q[2] for q in qs}),
                source_or_copy_excluded=len(banned),arms=answers)


def main():
    RDLogger.DisableLog('rdApp.*');assert rdBase.rdkitVersion=='2026.03.3'
    start=time.monotonic()
    q=make_query_panel();meta,indices,peaks,schema=load_refs()
    cases=[assess(*k,*v,meta,indices,peaks) for k,v in q.items()]
    dest=OUT/'apex_candidates.json'
    dest.write_text(json.dumps(cases,separators=(',',':'),allow_nan=False))
    result=dict(status='sealed',cases=len(cases),cohorts=dict(Counter(c['cohort'] for c in cases)),seconds=time.monotonic()-start,
                source_sha256=PUBLIC_CELL_SHA, schema=schema, candidates_sha256=sha256(dest.read_bytes()).hexdigest(),
                readme='Cross-source library matches under fixed public thresholds; strong historical internal hits separated where available.')
    (OUT/'apex_seal.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':main()
