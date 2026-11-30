"""Exhaustive retrospective precursor membership and actual-record forward reconstruction."""
from collections import Counter,defaultdict
import csv
from hashlib import file_digest,sha256
from io import TextIOWrapper
from itertools import islice
import json,multiprocessing
from pathlib import Path
from zipfile import ZipFile
import pyarrow.parquet as pq
from rdkit import Chem,RDLogger,rdBase
from chemistry import cuts,clean_text,composition,identifier,neutral_component,parent_sites

ROOT=Path('/kaggle/input')
OUT=Path('/kaggle/working')
COCO='enveda-075-coconut-2026-full-source'
MAIN_SHA='82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'
COCO_RECEIPT_SHA='e9838f712e24bf145eca56fb742e5a883d23e9a61f6e1ca0772c7fa745e111ce'
GRADE_SHA='dace08588eae7c86f14abde91055ef9d66c85b0ce770e69deb8adf89850bafae'
METRIC='2026.03.3'


def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def located(slug,name,h):
    p,=(p for p in ROOT.rglob(name) if slug in p.parts)
    if digest(p)!=h:raise ValueError('Changed pinned file '+name)
    return p


def supply(db):
    if db=='main':
        p=located('casmi26-v2-pool','pool_meta.parquet',MAIN_SHA)
        f=pq.ParquetFile(p);assert f.metadata.num_rows==710701
        for b in f.iter_batches(batch_size=8192,columns=['key','smiles']):
            for r in b.to_pylist():yield r['key'],r['smiles']
    else:
        p=located(COCO,'coconut_2026_full_source_receipt.json',COCO_RECEIPT_SHA);r=json.loads(p.read_bytes())
        archive=p.with_name(r['filename']);assert digest(archive)==r['sha256'] and r['license']=='CC0-1.0'
        with ZipFile(archive) as z, z.open(r['csv_member']) as member, TextIOWrapper(member,encoding='utf-8-sig',newline='') as file:
            reader=csv.reader(file,strict=True);fields=next(reader);assert fields==r['columns']
            ci,si=fields.index('identifier'),fields.index('canonical_smiles')
            for row in reader:
                if len(row)!=len(fields):raise ValueError('Invalid complete COCONUT row')
                yield row[ci],row[si]


def initialize(identities,signatures):
    global WANTED,HEAVY
    RDLogger.DisableLog('rdApp.*');WANTED=identities;HEAVY=signatures


def lookup(items):
    tally=Counter();matches=[]
    for accession,text in items:
        tally['source_rows']+=1
        if not text: tally['missing_smiles']+=1;continue
        raw=Chem.MolFromSmiles(text,sanitize=False)
        if raw is None:tally['unreadable_structure']+=1;continue
        if composition(raw) not in HEAVY:continue
        tally['compatible_heavy_composition']+=1
        m=Chem.MolFromSmiles(text)
        if m is None:tally['compatible_invalid']+=1;continue
        eligible=neutral_component(m)
        if not eligible:tally['compatible_not_single_neutral']+=1
        try: k=identifier(m)
        except (ValueError,RuntimeError):tally['undefined_official_identity']+=1;continue
        if k in WANTED:matches.append((k,clean_text(m),accession,eligible))
    return tally,matches


def inventory(db,wanted,signatures):
    records=defaultdict(dict);catalog_keys=set();tally=Counter();it=iter(supply(db))
    with multiprocessing.get_context('fork').Pool(4,initializer=initialize,initargs=(wanted,signatures)) as workers:
        while True:
            tasks=[list(islice(it,512)) for _ in range(16)];tasks=[t for t in tasks if t]
            if not tasks:break
            for count,matched in workers.map(lookup,tasks,chunksize=1):
                tally.update(count)
                for k,form,accession,eligible in matched:
                    catalog_keys.add(k)
                    if not eligible:continue
                    records[k].setdefault(form,dict(first_accession=accession,rows=0))['rows']+=1
    if tally['source_rows']!={'main':710701,'coconut':738793}[db]:raise ValueError('Unexpected complete release size')
    print('SOURCE',db,tally,'matched keys',len(records),flush=True)
    return records,catalog_keys,dict(tally)


def verify_pairs(route,truth,stores):
    out={}
    for acid_src,acid_store in stores.items():
        acids=acid_store.get(route['acid_identity'],{})
        for other_src,other_store in stores.items():
            partners=other_store.get(route['partner_identity'],{})
            count=0; example=None
            for a,x in acids.items():
                for b,y in partners.items():
                    forward=parent_sites(a,b,route['kind']).get(truth)
                    if not forward:continue
                    count+=1
                    if example is None:
                        example=dict(acid_accession=x['first_accession'],partner_accession=y['first_accession'],
                            acid_record_smiles=a,partner_record_smiles=b,**forward)
            out[acid_src+'+'+other_src]=dict(acid_forms=len(acids),partner_forms=len(partners),
                   matched_parent_identities=bool(acids and partners),actual_record_pairs_reassembled=count,example=example)
    return out


def stats(rows):
    out=dict(n=len(rows))
    for k in ('has_allowed_cut','contains_both_parents','reassembled_main','reassembled_coconut','reassembled_any','mixed_sources_required'):
        out[k]=sum(bool(x[k]) for x in rows)
    return out


def run(np_file,fresh,protocol_hash):
    if rdBase.rdkitVersion!=METRIC:raise ValueError('Official RDKit required')
    RDLogger.DisableLog('rdApp.*');csv.field_size_limit(64*1024*1024)
    controls={}
    for name,text,expected in [('benzyl benzoate','O=C(OCc1ccccc1)c1ccccc1',1),('N-benzylbenzamide','O=C(NCc1ccccc1)c1ccccc1',1),
                               ('methyl benzoate','COC(=O)c1ccccc1',0),('ring amide','O=C1NCCCCCCCCC1',0)]:
        paths,_=cuts(text);controls[name]=len(paths)
        if len(paths)!=expected or not all(q['cut_reassembled'] for q in paths):raise ValueError('Independent chemistry control failed '+name)
    grade=located('enveda-075-cross-source-rank-fusion','source_rank_rows.csv',GRADE_SHA)
    with grade.open(newline='') as f:
        ranks={(r['panel'],r['molecule_id']):int(r['stock']) for r in csv.DictReader(f) if r['panel'] in ('NP60','MB110')}
    mb=located('enveda-075b-external-massbank-202611','labels.parquet','47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419')
    assert digest(np_file)=='ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'
    keys_to_find=set();signatures=set();cases=[]
    cohorts=([(panel,r['molecule_id'],r['truth_smiles'],ranks[(panel,r['molecule_id'])]) for panel,p in [('NP60',np_file),('MB110',mb)]
              for r in pq.read_table(p,columns=['molecule_id','truth_smiles']).to_pylist()]
              +[('fresh2',r['id'],r['smiles'],None) for r in fresh])
    if Counter(r[0] for r in cohorts)!=dict(NP60=60,MB110=110,fresh2=2):raise ValueError('Incomplete 170+2 panel')
    for panel,m,text,rank in cohorts:
        mol=Chem.MolFromSmiles(text);key=identifier(mol)
        routes,status=cuts(text)
        keys_to_find.add(key);signatures.add(composition(mol))
        for r in routes:
            for field in ('acid','partner'):
                keys_to_find.add(r[field+'_identity']); signatures.add(composition(Chem.MolFromSmiles(r[field+'_smiles'])))
        cases.append(dict(panel=panel,query=m,stock_rank=rank,truth_identity=key,truth_smiles=text,cut_status=status,routes=routes))
    catalog_counts={};stores={};all_recorded={}
    for db in ('main','coconut'):
        stores[db],all_recorded[db],catalog_counts[db]=inventory(db,keys_to_find,signatures)
    for q in cases:
        k=q['truth_identity'];truth_in={db:k in keys for db,keys in all_recorded.items()}
        q.update(truth_in=truth_in,outside_main=not truth_in['main'],outside_both=not any(truth_in.values()))
        for path in q['routes']:
            path['record_support']=verify_pairs(path,k,stores)
        paths=q['routes'];joint=[(mode,x) for path in paths for mode,x in path['record_support'].items()]
        modes={mode for mode,s in joint if s['actual_record_pairs_reassembled']}
        q.update(has_allowed_cut=bool(paths),contains_both_parents=any(d['matched_parent_identities'] for _,d in joint),
                reassembled_main='main+main' in modes,reassembled_coconut='coconut+coconut' in modes,reassembled_any=bool(modes),
                mixed_sources_required=bool(modes) and not modes.intersection({'main+main','coconut+coconut'}))
    summary={}
    for panel in ('NP60','MB110','fresh2','historical170'):
        pop=[q for q in cases if q['panel']==panel or (panel=='historical170' and q['panel']!='fresh2')]
        slices={'all':pop,'outside_main':[q for q in pop if q['outside_main']],'outside_both':[q for q in pop if q['outside_both']]}
        if panel!='fresh2':
            for name,keep in [('stock_miss',lambda r:r==0),('stock_hit',lambda r:r>0)]:
                subset=[q for q in pop if keep(q['stock_rank'])]
                slices[name]=subset
                for flag in ('outside_main','outside_both'):slices[name+'_'+flag]=[q for q in subset if q[flag]]
        summary[panel]={name:stats(g) for name,g in slices.items()}
    report=dict(status='complete',protocol_sha256=protocol_hash,catalogs=catalog_counts,query_identities=len(keys_to_find),
             min_parent_heavy_atoms=6,chemistry_controls=controls,per_query=cases,groups=summary,catalog_checksums=dict(main=MAIN_SHA,coconut_full=COCO_RECEIPT_SHA),
             input_checksums=dict(np=digest(np_file),mb=digest(mb),historical_ranks=digest(grade)),
             scope='Target-directed one-step retrosynthetic upper bound for nonring carboxylic ester/amide hydrolysis; both putative parents must have an actual recorded neutral single-component form. No spectra, blind retrieval, prediction rank or synthesis yield is estimated. New two-target series was selected after its structures were seen.')
    p=OUT/'two_parent_condensation_result.json';p.write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')
    print('FINAL',json.dumps(summary),flush=True)
