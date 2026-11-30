"""Recover official E180 collision energies by identity, adduct, precursor and entire observed peak sequence."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gzip
from hashlib import file_digest,sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize


SELECT='enveda-075-e180-nonprotonated-select'
JULY='casmi26-enveda180-zenodo-ccby4'
MAY='https://zenodo.org/api/records/20436851/files/enveda-180-filtered.jsonl.gz/content'
MAY_MD5='9b6f5b7c1fe35bd2dcc4046f841cfc33'
MAY_SIZE=298183238
INGESTED=('title','inchikey','adduct','ionmode','pepmass','mzs','intensities','collision_energies','smiles','instrument')
ORDER=('molecule_id','spectrum_id','ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode',
       'instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units')
SCHEMA=pa.schema([(n,pa.list_(pa.float64()) if n in ('ms2_mzs','ms2_normalized_intensities','collision_energy_ev')
                   else pa.float64() if n in ('precursor_mz','base_peak_intensity') else pa.large_string()) for n in ORDER])
KEY=re.compile(rb'"inchikey"\s*:\s*"([A-Z]{14})-')


def locate(name,slug):
    p,=(p for p in Path('/kaggle/input').rglob(name) if slug in p.parts)
    return p


def digest(path,algorithm='sha256'):
    with path.open('rb') as stream:return file_digest(stream,algorithm).hexdigest()


def energy_values(raw,mode=None):
    if isinstance(raw,(list,tuple)):
        if not raw:return ()
        values=[]
        for x in raw:
            parts=energy_values(x,mode)
            if len(parts)!=1:return ()
            values.extend(parts)
        return tuple(sorted(set(values)))
    if not isinstance(raw,(float,int,str)):return ()
    s=str(raw).strip().strip('[]()').strip()
    s=re.sub(r'\s*eV\b','',s,flags=re.I)
    if re.fullmatch(r'\s*[+-]?\d+(?:\.\d+)?(?:[\s,;/]+[+-]?\d+(?:\.\d+)?)*\s*',s) is None:return ()
    nums=[float(v) for v in re.split(r'[\s,;/]+',s) if v]
    if mode=='negative' and nums and all(x<0 for x in nums):nums=[abs(x) for x in nums]
    ev=tuple(sorted(set(nums)))
    return ev if ev and all(np.isfinite(x) and x>0 for x in ev) else ()


def july_rows(path,keys):
    values=pa.array(sorted(keys),type=pa.string())
    for b in pq.ParquetFile(path).iter_batches(columns=INGESTED,batch_size=8192):
        raw=pc.utf8_slice_codeunits(b['inchikey'],start=0,stop=14)
        yield from b.filter(pc.is_in(raw,value_set=values)).to_pylist()


def may_file(tmp):
    block=32*1024**2
    bins=[(i,min(i+block,MAY_SIZE)-1) for i in range(0,MAY_SIZE,block)]
    def fetch(bounds):
        start,last=bounds
        for attempt in range(3):
            try:
                name=tmp/str(start)
                with requests.get(MAY+'?range_start='+str(start),headers={'Range':f'bytes={start}-{last}'},timeout=(30,120),stream=True) as r:
                    r.raise_for_status()
                    if r.status_code!=206 or r.headers.get('Content-Range','').lower()!=f'bytes {start}-{last}/{MAY_SIZE}':
                        raise ValueError('Official source did not return the exact requested range')
                    with name.open('wb') as out:
                        for b in r.iter_content(2*1024**2):out.write(b)
                if name.stat().st_size!=last-start+1:raise ValueError('Incomplete source range')
                return name
            except (ValueError,requests.RequestException):
                if attempt==2:raise
    target=tmp/'may.jsonl.gz'
    try:
        with ThreadPoolExecutor(max_workers=3) as pool,target.open('wb') as out:
            for piece in pool.map(fetch,bins):
                with piece.open('rb') as src:
                    while b:=src.read(2*1024**2):out.write(b)
                piece.unlink()
    except (ValueError,requests.RequestException):
        # Some mirrors serve the whole body for Range. Retry the ordinary official content URL once.
        with requests.get(MAY,stream=True,timeout=(30,180)) as r,target.open('wb') as out:
            r.raise_for_status()
            for b in r.iter_content(2*1024**2):out.write(b)
    if target.stat().st_size!=MAY_SIZE or digest(target,'md5')!=MAY_MD5:raise ValueError('Official May filtered release checksum mismatch')
    return target


def may_rows(path,keys):
    rawset={k.encode() for k in keys}
    with gzip.open(path,'rb') as stream:
        for line in stream:
            hit=KEY.search(line)
            if hit and hit[1] in rawset:yield json.loads(line)


def match(source,records,index):
    counter=Counter();matches=[]
    taut=rdMolStandardize.TautomerEnumerator()
    @lru_cache(maxsize=2000)
    def norm(smi):
        m=Chem.MolFromSmiles(smi)
        if m is None:return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(taut.Canonicalize(m))[:14]
    for record in records:
        raw=str(record['inchikey'])[:14];add=str(record['adduct'])
        orig_mode=str(record['ionmode']).lower()
        if 'positive' in orig_mode:mode='positive'
        elif 'negative' in orig_mode:mode='negative'
        else:continue
        shift=.000548 if mode=='positive' else 0.
        precursor=round(float(record['pepmass'])-shift,4)
        maybe=index.get((raw,add,mode,precursor),[])
        if not maybe:continue
        counter['identity_adduct_mode_precursor']+=1
        m=np.asarray(record['mzs'],dtype=float);v=np.asarray(record['intensities'],dtype=float)
        if m.ndim!=1 or len(m)<3 or m.shape!=v.shape or not np.isfinite(m).all() or not np.isfinite(v).all() or v.max()<=0:continue
        order=np.argsort(m); m,v=np.round(m[order]-shift,4),v[order]/v.max()
        accepted=[]
        for r in maybe:
            rm,rv=np.asarray(r.mzs,dtype=float),np.asarray(r.intensities,dtype=float)
            kind='full_spectrum'
            if len(m)!=len(rm):
                keep=rv>=.01;rm,rv=rm[keep],rv[keep];kind='one_percent_projection'
            if len(rm)<3 or not np.array_equal(rm,m) or not np.allclose(rv,v,rtol=5e-8,atol=1e-12):continue
            if norm(str(record['smiles']))!=r.truth_key:continue
            accepted.append((r,kind))
        exact=[pair for pair in accepted if pair[1]=='full_spectrum']
        accepted=exact or accepted
        if len(accepted)>1:
            counter['ambiguous_compact_scans']+=1
            continue
        if accepted:
            r,kind=accepted[0];counter[kind]+=1
            s=record['collision_energies']
            matches.append(dict(spectrum_id=r.spectrum_id,source=source,release_title=str(record['title']),
                                instrument=str(record['instrument']),raw_ce=json.dumps(s,ensure_ascii=False) if s is not None else None,
                                ev=energy_values(s,mode),kind=kind,peaks_verified=len(m)))
    return matches,dict(counter)


def energy(out,selection_sha):
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Wrong metric RDKit')
    manifest=locate('e180_prospective_selection.json',SELECT)
    if digest(manifest)!=selection_sha:raise ValueError('Selection changed before CE retrieval')
    sel=json.loads(manifest.read_bytes()); private=manifest.parent/'selection_private'
    source=private/'selected_spectra.parquet'
    if digest(source)!=sel['files'][source.name]:raise ValueError('Frozen spectra changed')
    scans=pd.read_parquet(source)
    index=defaultdict(list)
    for r in scans.itertuples(index=False):index[r.raw_ik14,r.raw_adduct,r.mode,r.precursor_mz].append(r)
    keys=set(scans.raw_ik14)
    july=locate('enveda-180-filtered.parquet',JULY)
    evidence,stats=match('21346580',july_rows(july,keys),index)
    initially={r['spectrum_id'] for r in evidence if r['ev']}
    used_may=False;may_error=None;may_stats={}
    if len(initially)<len(scans):
        try:
            with TemporaryDirectory(prefix='e180-may-source-') as directory:
                path=may_file(Path(directory))
                rows,may_stats=match('20436851',may_rows(path,keys),index)
                evidence.extend(rows);used_may=True
        except requests.RequestException as e:
            may_error=type(e).__name__
    per=defaultdict(list)
    for r in evidence:per[r['spectrum_id']].append(r)
    anonymous=[];binding=[];summary=Counter()
    for r in sorted(scans.itertuples(index=False),key=lambda x:(x.molecule_id,x.spectrum_id)):
        hits=per.get(r.spectrum_id,[]);sets={e['ev'] for e in hits if e['ev']}
        values=None;original=None
        if len(sets)==1:
            values=list(next(iter(sets)))
            examples=sorted((h for h in hits if h['ev']),key=lambda h:(h['kind']!='full_spectrum',h['source'],h['release_title']))
            original=json.loads(examples[0]['raw_ce'])
            original=','.join(map(str,original)) if isinstance(original,list) else str(original)
            status='single_ev' if len(values)==1 else 'multiple_ev_one_spectrum'
        elif len(sets)>1:status='conflicting_official_values'
        elif hits:status='matched_without_usable_ev'
        else:status='no_unique_peak_match'
        summary[status]+=1
        anonymous.append(dict(molecule_id=r.molecule_id,spectrum_id=r.spectrum_id,ms2_mzs=r.mzs,
                              ms2_normalized_intensities=r.intensities,base_peak_intensity=None,
                              adduct=r.adduct,ionization_mode=r.mode,instrument_type='timsTOF',precursor_mz=r.precursor_mz,
                              collision_energy_orig=original,collision_energy_ev=values,collision_energy_orig_units='eV' if values else None))
        binding.append(dict(spectrum_id=r.spectrum_id,selection_row=r.row_index,status=status,accepted_ev=values,
                            compact_peak_sha256=r.compact_peak_sha256,matching_official_records=hits))
    release=out/'inference_files';release.mkdir()
    pq.write_table(pa.Table.from_pylist(anonymous,schema=SCHEMA),release/'test.parquet')
    mids=sorted(set(scans.molecule_id))
    pd.DataFrame({'molecule_id':mids,'smiles':['C']*len(mids)}).to_csv(release/'sample_submission.csv',index=False)
    path=out/'energy_provenance_private.json';path.write_text(json.dumps(binding,ensure_ascii=False,allow_nan=False)+'\n')
    report=dict(status='sealed',selection_sha256=selection_sha,selected_molecules=len(mids),selected_spectra=len(scans),
                july_source_sha256=digest(july),july_match_stats=stats,july_preliminary_with_energy=len(initially),
                may_filtered_official_md5=MAY_MD5,may_fetched_and_verified=used_may,may_fetch_error=may_error,may_match_stats=may_stats,
                energy_status=dict(summary),spectra_with_unique_official_energy=summary['single_ev']+summary['multiple_ev_one_spectrum'],
                files={n:digest(release/n) for n in ('test.parquet','sample_submission.csv')},provenance_sha256=digest(path),
                base_peak_intensity='null because the compact release preserves only normalized intensity',
                rule='Recovered CE only on a unique normalized identity/adduct/polarity/rounded precursor/full peak or exact published 1%-projection match. Multi-energy scans kept as one spectrum; conflicting/unknown CE retained as null. No selection after CE matching.')
    (out/'e180_prospective_energy.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(report,flush=True)


def signed(out,first_sha):
    """Apply the competition's signed CE convention to the already verified peak alignments."""
    prev=locate('e180_prospective_energy.json','enveda-075-e180-nonprotonated-ce')
    if digest(prev)!=first_sha:raise ValueError('Initial peak-match seal changed')
    report=json.loads(prev.read_bytes());private=prev.with_name('energy_provenance_private.json')
    if digest(private)!=report['provenance_sha256']:raise ValueError('Official peak bindings changed')
    first=prev.parent/'inference_files'
    for name,expected in report['files'].items():
        if digest(first/name)!=expected:raise ValueError('Selected query file changed: '+name)
    import shutil
    target=out/'inference_files';target.mkdir()
    table=pq.read_table(first/'test.parquet')
    rows=table.to_pylist();bindings=json.loads(private.read_bytes())
    by_id={r['spectrum_id']:r for r in bindings}
    if len(rows)!=len(by_id) or not len(rows)==len(bindings):raise ValueError('Unpaired peak-matched rows')
    distribution=Counter();instruments=Counter();changes=Counter()
    for r in rows:
        binding=by_id[r['spectrum_id']];observed=[]
        for h in binding['matching_official_records']:
            instruments[h['instrument']]+=1
            original=json.loads(h['raw_ce']) if h['raw_ce'] is not None else None
            vals=energy_values(original,r['ionization_mode'])
            h['ev']=list(vals)
            if vals:observed.append((h,original,vals))
        sets={v for _,_,v in observed}
        ev=None;original=None
        if len(sets)==1:
            ev=list(next(iter(sets)))
            _,original,_=min(observed,key=lambda t:(t[0]['kind']!='full_spectrum',t[0]['source'],t[0]['release_title']))
            original=','.join(map(str,original)) if isinstance(original,list) else str(original)
            status='single_ev' if len(ev)==1 else 'multiple_ev_one_spectrum'
        elif len(sets)>1:status='conflicting_official_values'
        elif binding['matching_official_records']:status='matched_without_usable_ev'
        else:status='no_unique_peak_match'
        old=r['collision_energy_ev']
        if old is not None and ev!=old:raise ValueError('Previously accepted eV magnitude changed')
        if old is None and ev is not None:changes[r['ionization_mode']]+=1
        r.update(collision_energy_orig=original,collision_energy_ev=ev,collision_energy_orig_units='eV' if ev else None)
        binding.update(accepted_ev=ev,status=status);distribution[status]+=1
    if set(instruments)!={'Bruker timsTOF Pro 2'}:raise ValueError('Official instrument mismatch')
    pq.write_table(pa.Table.from_pylist(rows,schema=SCHEMA),target/'test.parquet')
    shutil.copyfile(first/'sample_submission.csv',target/'sample_submission.csv')
    revised=out/private.name;revised.write_text(json.dumps(bindings,ensure_ascii=False,allow_nan=False)+'\n')
    report.update(initial_peak_match_sha256=first_sha,energy_status=dict(distribution),
                  official_matched_instruments=dict(instruments),additional_signed_ce_rows=dict(changes),
                  spectra_with_unique_official_energy=distribution['single_ev']+distribution['multiple_ev_one_spectrum'],
                  provenance_sha256=digest(revised),files={n:digest(target/n) for n in report['files']},
                  signed_convention='Official competition enveda-180 negative-mode records preserve signed original values and store their positive magnitudes in collision_energy_ev; -60,-40,-20 maps to [20,40,60]. Previously verified precursor/peak assignments were reused unchanged.')
    (out/'e180_prospective_energy.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(report,flush=True)
