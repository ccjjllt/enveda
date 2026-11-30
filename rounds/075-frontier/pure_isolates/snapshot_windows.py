"""Seal all structures in two anonymous measured mass windows from two prior complete releases."""
from collections import Counter,defaultdict
import csv
import gzip
from hashlib import file_digest,sha256
from io import TextIOWrapper
from itertools import islice
import json
import math
import multiprocessing
from pathlib import Path
from zipfile import ZipFile

from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

OUT=Path('/kaggle/working')
ROOT=Path('/kaggle/input')
C26='enveda-075-coconut-2026-full-source'
N25='enveda-075-npmrd-2025-source'
QUERY_SHA='5fac50acc4a3a35ac3a6aff9fce5299bf50186f57c1131035d8c13864dc5a4f5'
PINS={C26:('coconut_2026_full_source_receipt.json','e9838f712e24bf145eca56fb742e5a883d23e9a61f6e1ca0772c7fa745e111ce'),
      N25:('npmrd_2025_source_receipt.json','b929009c23ff71c8c1490a9507582c3b6d544f03449d04287428567b654a378a')}
PROTON=1.007276466621


def digest(p):
    with p.open('rb') as stream:return file_digest(stream,'sha256').hexdigest()


def write(name,items):
    p=OUT/name;p.write_text(json.dumps(items,separators=(',',':'),allow_nan=False)+'\n')
    return digest(p)


def windows(blob):
    if sha256(blob).hexdigest()!=QUERY_SHA:raise ValueError('Changed anonymous query input')
    scans=json.loads(gzip.decompress(blob)); result=defaultdict(list)
    fields={'query_id','scan_id','peaks','precursor_mz','ion_type','polarity','instrument','collision_energy_raw',
            'collision_energy_unit','collision_energy_ev'}
    if len(scans)!=3 or len({s['scan_id'] for s in scans})!=3 or any(set(s)!=fields for s in scans):
        raise ValueError('The frozen anonymous three-scan input changed')
    shifts={'[M+H]+':PROTON,'[M-H]-':-PROTON}
    for scan in scans:
        mass=scan['precursor_mz']-shifts[scan['ion_type']]
        result[scan['query_id']].append(dict(id=scan['scan_id'],mz=scan['precursor_mz'],adduct=scan['ion_type'],
                   observed_neutral_mass=mass,lower=mass/(1+4.6e-6),upper=mass/(1-3e-6)))
    if len(result)!=2:raise ValueError('Expected two independent structures')
    return result


def rows(slug,counts):
    filename,pin=PINS[slug]
    p,=(p for p in ROOT.rglob(filename) if slug in p.parts)
    if digest(p)!=pin:raise ValueError('Snapshot receipt differs')
    archive=json.loads(p.read_bytes())
    def read_csv(stream,header,ac,smi):
        reader=csv.reader(stream,strict=True)
        if next(reader)!=header:raise ValueError('Snapshot header mismatch')
        i,j=header.index(ac),header.index(smi)
        for fields in reader:
            counts['source_rows']+=1
            if len(fields)!=len(header):
                counts['malformed_width']+=1;continue
            text=fields[j].strip()
            if not text:
                counts['missing_smiles']+=1;continue
            yield fields[i].strip(),text
    if slug==C26:
        a=p.with_name(archive['filename'])
        if digest(a)!=archive['sha256'] or archive['license']!='CC0-1.0' or archive['version']!='2026-11':
            raise ValueError('Changed COCONUT release')
        with ZipFile(a) as zipped:
            info=zipped.getinfo(archive['csv_member'])
            if info.file_size!=archive['csv_bytes'] or f'{info.CRC:08x}'!=archive['csv_crc32']:
                raise ValueError('Changed full COCONUT CSV')
            with zipped.open(info) as member,TextIOWrapper(member,encoding='utf-8-sig',newline='') as reader:
                yield from read_csv(reader,archive['columns'],'identifier','canonical_smiles')
    else:
        if archive['release_date']!='2025-08-01' or archive['license']!='CC-BY-NC-4.0':
            raise ValueError('Changed NP-MRD release')
        for part in archive['artifacts']:
            a=p.with_name(part['filename'])
            if a.stat().st_size!=part['bytes'] or digest(a)!=part['sha256']:raise ValueError('Changed NP-MRD CSV')
            with gzip.open(a,'rt',encoding='utf-8-sig',newline='') as reader:
                yield from read_csv(reader,archive['columns'],'NP_MRD_ID','SMILES')


def initialize(intervals):
    global LIMITS,FRAG,TAUT
    LIMITS=intervals;FRAG=rdMolStandardize.LargestFragmentChooser();TAUT=rdMolStandardize.TautomerEnumerator()
    RDLogger.DisableLog('rdApp.*')


def scan(items):
    counts=Counter();hits=[]
    for accession,text in items:
        counts['nonempty_smiles']+=1
        mol=Chem.MolFromSmiles(text)
        if mol is None:
            counts['parse_failed']+=1;continue
        try:
            if len(Chem.GetMolFrags(mol))>1:
                mol=FRAG.choose(mol);counts['largest_fragment_used']+=1
            if not mol.GetNumHeavyAtoms():
                counts['no_heavy_atoms']+=1;continue
            Chem.RemoveStereochemistry(mol)
            mass=rdMolDescriptors.CalcExactMolWt(mol)
            if not math.isfinite(mass) or mass<=0:raise ValueError('Invalid mass')
        except (RuntimeError,ValueError):
            counts['mass_failed']+=1;continue
        counts['exact_mass_scanned']+=1
        matched={q:[w['id'] for w in arms if w['lower']<=mass<=w['upper']] for q,arms in LIMITS.items()}
        matched={q:ids for q,ids in matched.items() if ids}
        if not matched:continue
        counts['window_source_rows']+=1
        try:
            key=Chem.MolToInchiKey(TAUT.Canonicalize(mol))[:14]
            if len(key)!=14:raise ValueError('Missing metric key')
            heavy=tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol()!='H').items()))
            smiles=Chem.MolToSmiles(mol);molecular_formula=rdMolDescriptors.CalcMolFormula(mol)
        except (RuntimeError,ValueError):
            counts['window_normalization_failed']+=1;continue
        for q,ids in matched.items():
            hits.append(dict(query=q,scans=ids,accession=accession,mass=mass,smiles=smiles,metric_key=key,heavy=heavy,
                             formula=molecular_formula))
    return counts,hits


def batches(source,n=500):
    while group:=list(islice(source,n)):
        yield group


def run(blob):
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Expected official RDKit')
    csv.field_size_limit(64*1024*1024)
    limits=windows(blob); all_rows={};source_counts={};by_query={}
    with multiprocessing.get_context('fork').Pool(4,initializer=initialize,initargs=(limits,)) as pool:
        for slug in PINS:
            counts=Counter();candidates=[]
            # Bounded batches avoid streaming both data releases into host memory from the input thread.
            it=batches(rows(slug,counts))
            while tasks:=list(islice(it,16)):
                for stats,hits in pool.map(scan,tasks,chunksize=1):
                    counts.update(stats);candidates.extend(hits)
            if counts['source_rows']!=counts['nonempty_smiles']+counts['missing_smiles']+counts['malformed_width']:
                raise ValueError('Snapshot row accounting failed')
            if counts['nonempty_smiles']!=sum(counts[k] for k in ('parse_failed','mass_failed','no_heavy_atoms','exact_mass_scanned')):
                raise ValueError('Snapshot exact-mass accounting failed')
            candidates.sort(key=lambda r:(r['query'],r['mass'],r['metric_key'],r['accession'],r['smiles']))
            source_counts[slug]=dict(counts);all_rows[slug]=candidates
            by_query[slug]={q:dict(rows=sum(r['query']==q for r in candidates),
                metric_identities=len({(r['metric_key'],r['heavy']) for r in candidates if r['query']==q}),
                scans={w['id']:sum(w['id'] in r['scans'] for r in candidates) for w in scans})
                        for q,scans in limits.items()}
            print(slug,dict(counts),by_query[slug],flush=True)
    sha=write('anonymous_snapshot_candidates.json',all_rows)
    write('anonymous_snapshot_seal.json',dict(status='sealed',snapshots=PINS,query_sha256=QUERY_SHA,
          windows=limits,counts=source_counts,candidate_counts=by_query,roster_sha256=sha,
          policy='Complete source CSVs; largest fragment; RDKit exact molecular weight; frozen native measured interval [neutral/(1+4.6 ppm),neutral/(1-3 ppm)]; keep all matching source records, deduplicate publicly only by the competition key plus heavy atoms. No labels, names or spectral search during coverage.'))
