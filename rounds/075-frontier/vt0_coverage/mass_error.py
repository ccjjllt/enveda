"""Distinguish precursor-window errors from virtual-catalog omissions without reranking any candidates."""
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
from c39_request_cache import identity_function

WINDOW='enveda-075-vt0-coverage-window'
RAW='enveda-075-vt0-coverage-raw-score'
CHEM_SHA='99474f23d8a67040b0c0f8c70e73592a6f7f656f50103e350ca473451e2169f1'
LABELS={'np60':'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa',
        'mb110':'47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'}


def sha(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def path(slug,name,pin=None):
    file,=[p for p in Path('/kaggle/input').rglob(name) if slug in p.parts]
    if pin and sha(file)!=pin:raise ValueError('Unmatched reference '+name)
    return file


def merge(intervals):
    acc=[]
    for a,b in sorted(intervals):
        if a==b:continue
        if acc and a<=acc[-1][1]:
            acc[-1]=(acc[-1][0],max(b,acc[-1][1]))
        else:acc.append((a,b))
    return acc


def run(scratch):
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Unexpected chemistry runtime')
    identity=identity_function()
    source=path('casmi26-v3-models','chem.py',CHEM_SHA)
    sys.path.insert(0,str(source.parent.parent))
    from casmi import chem
    win=json.loads(path(WINDOW,'vt0_window_seal.json','59ab8ff406c4e2e440d709a37f3850e67699205e0773f29ca4114338f4a1deb4').read_bytes())
    raw=json.loads(path(RAW,'vt0_raw_metrics.json','23f99caef6109678f6a6dc571af1b8ab0bce4e559a594255dd87cc9685989732').read_bytes())
    prior={r['query']:r for r in json.loads(path(RAW,'vt0_raw_per_query.json',raw['per_query_sha256']).read_bytes())}
    ranges=json.loads(path(WINDOW,'vt0_window_ranges.json',win['files']['vt0_window_ranges.json']).read_bytes())
    query=pq.read_table(path(WINDOW,'vt0_queries.parquet',win['files']['vt0_queries.parquet']),columns=['molecule_id','precursor_mz','adduct']).to_pandas()
    mass=path('casmi26-vt0','vt_mass.npy')
    index=np.load(mass,mmap_mode='r');off=np.load(mass.with_name('vt_off.npy'),mmap_mode='r')
    text=np.load(mass.with_name('vt_smiles.npy'),mmap_mode='r')
    if len(index)!=47702392 or len(off)!=len(index)+1 or int(off[-1])!=len(text):
        raise ValueError('VT0 tier layout differs')
    def window(target,lo,hi):
        a=np.searchsorted(index,target/(1+hi*1e-6),'left');b=np.searchsorted(index,target/(1+lo*1e-6),'right')
        return int(a),int(b)
    def admitted(i,intervals):
        return any(a<=i<b for a,b in intervals)
    query['neutral']=chem.neutral_mass(query.precursor_mz.to_numpy(float),query.adduct.to_numpy())
    groups={m:v for m,v in query.groupby('molecule_id')}
    rows=[];summary={}
    for panel in ('np60','mb110'):
        lp=scratch/'np.parquet' if panel=='np60' else path('enveda-075b-external-massbank-202611','labels.parquet')
        if sha(lp)!=LABELS[panel]:raise ValueError('Frozen truth digest differs')
        for truth in pq.read_table(lp,columns=['molecule_id','truth_smiles']).to_pylist():
            mid=panel+':'+truth['molecule_id'];r=prior[mid];wr=ranges[mid];g=groups[mid]
            mol=Chem.MolFromSmiles(truth['truth_smiles']);key=identity(truth['truth_smiles'])
            exact=float(CalcExactMolWt(mol))
            scans=g.neutral.to_numpy(float);scans=scans[np.isfinite(scans)]
            centre=float(np.median(scans))
            if abs(wr['target']-centre)>1e-8:raise ValueError('Original measured center differs')
            a,b=window(centre,-3,4.6)
            if b-a!=wr['rows'] or (b>a and (a,b)!=(wr['lo'],wr['hi'])):raise ValueError('Unexpected catalog slice')
            individual=merge([window(x,-3,4.6) for x in np.unique(scans)])
            wide=window(centre,-10,10)
            true_band=window(exact,-1,1)
            ppm=(centre-exact)/exact*1e6
            delta=[(x-exact)/exact*1e6 for x in scans]
            native_ok=-3<=ppm<=4.6;any_ok=any(-3<=d<=4.6 for d in delta);wide_ok=abs(ppm)<=10
            positive=r['matching_vt_rows']
            matched=[(float(index[i])-exact)/exact*1e6 for i in positive]
            row=dict(panel=panel,molecule_id=truth['molecule_id'],final_miss=not r['original_rank'],all_source_miss=r['all_source_miss'],
                     native_row_hit=bool(positive),reported_adducts='|'.join(sorted(set(g.adduct))),charge=Chem.GetFormalCharge(mol),
                     components=len(Chem.GetMolFrags(mol)),native_center_error_ppm=ppm,extreme_scan_error_ppm=max(map(abs,delta)),
                     truth_mass_inside_native=native_ok,truth_mass_inside_per_scan=any_ok,truth_mass_inside_wide=wide_ok,
                     original_window_rows=b-a,per_scan_union_rows=sum(end-start for start,end in individual),wide_rows=wide[1]-wide[0],
                     native_hit_stored_mass_error_ppm=','.join(f'{v:.6f}' for v in matched),checked_outside_rows=0,invalid=0,
                     discovered_by_per_scan=False,discovered_by_wide=False,additional_vt_rows='')
            # Answer-guided search only diagnoses whether a *measured* alternate window demonstrably recovers an
            # original miss near its published exact mass. It is not a prediction or a claim about other protomers.
            found=[]
            if row['final_miss'] and not positive:
                for i in range(*true_band):
                    if a<=i<b or not (admitted(i,individual) or admitted(i,[wide])):continue
                    row['checked_outside_rows']+=1
                    s=bytes(text[int(off[i]):int(off[i+1])]).decode()
                    k=identity(s)
                    if k is None:row['invalid']+=1
                    if k!=key:continue
                    found.append(i)
                    row['discovered_by_per_scan']|=admitted(i,individual)
                    row['discovered_by_wide']|=admitted(i,[wide])
            row['additional_vt_rows']=','.join(map(str,found));rows.append(row)
        chunk=[r for r in rows if r['panel']==panel];miss=[r for r in chunk if r['final_miss']]
        checks=[abs(float(d)) for r in chunk for d in r['native_hit_stored_mass_error_ppm'].split(',') if d]
        summary[panel]={'total':len(chunk),'final_misses':len(miss),'native_hits':sum(r['native_row_hit'] for r in chunk),
                        'positive_control_row_max_abs_exact_mass_error_ppm':max(checks) if checks else None,
                        'mass_outside_native_among_misses':sum(not r['truth_mass_inside_native'] for r in miss),
                        'scan_centers_restore_labeled_mass_among_misses':sum(not r['truth_mass_inside_native'] and r['truth_mass_inside_per_scan'] for r in miss),
                        'wider_center_restores_labeled_mass_among_misses':sum(not r['truth_mass_inside_native'] and r['truth_mass_inside_wide'] for r in miss),
                        'candidate_counts':{k:sum(r[k] for r in chunk) for k in ('original_window_rows','per_scan_union_rows','wide_rows')},
                        'checked_additional_rows':sum(r['checked_outside_rows'] for r in chunk),
                        'additional_invalid':sum(r['invalid'] for r in chunk),
                        'confirmed_new_from_per_scan':[r['molecule_id'] for r in miss if r['discovered_by_per_scan']],
                        'confirmed_new_from_widened':[r['molecule_id'] for r in miss if r['discovered_by_wide']]}
    if len(rows)!=170 or sum(r['native_row_hit'] for r in rows)!=12:raise ValueError('Wrong original positive controls or cohort')
    out=Path('/kaggle/working');per=out/'vt_mass_center_rows.csv'
    with per.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(status='complete',panels=summary,per_query_sha256=sha(per),native_precursor_error=[-3,4.6],
                scope='Label-assisted diagnostic on the exact reported formula/charge only. Only previously unseen rows within +/-1 ppm of the label mass and an alternate measured window were inspected. A found identity is a proven recovery; absence is not full wide-window or whole-catalog absence. No final ranks changed.')
    (out/'vt_mass_center_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(summary,flush=True)
