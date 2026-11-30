"""Replay only the released Koushik VT-score merge from its archived neural output."""
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path

import pandas as pd

from author_merge import merge

RULE={'mode':'score','c':1.0,'c1':1.5,'pmin':1,'kmax':1,'strat':'notrestpos','fill':[3,8],'cmp1':True}
ARMS={'stock':RULE,'no_fill':{k:v for k,v in RULE.items() if k!='fill'},'fill6':{**RULE,'fill':[6,8]}}


def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def read_rows(path):
    with path.open(newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['molecule_id','smiles']:raise ValueError('Unexpected answers '+path.name)
        rows=list(reader)
    data={r['molecule_id']:r['smiles'] for r in rows}
    if len(rows)!=len(data):raise ValueError('Duplicate question identifiers')
    return data


def replay(tmp,out,cohort,slug,src_ref,query_sha,smoke_seal):
    inp=Path('/kaggle/input')
    path,=(p for p in inp.rglob('vt_lists.json') if slug in p.parts)
    work=path.parent
    R=json.loads(path.read_bytes());pre_path=work/'submission_before_vt.csv'
    stock_path=work/('submission.csv' if cohort=='smoke' else 'koushik_stock.csv')
    pre,stock=read_rows(pre_path),read_rows(stock_path)
    query=tmp/'query.parquet'
    if digest(query)!=query_sha:raise ValueError('Query SHA changed')
    dims={'smoke':(400,12),'np60':(60,60),'mb110':(110,110),'class1':(48,48)}
    if (len(pre),len(R))!=dims[cohort] or pre.keys()!=stock.keys() or not R.keys()<=pre.keys():raise ValueError('Archived roster changed')
    if cohort=='smoke':
        if digest(stock_path)!='7bf55a16975f9873e0edf68a29b421898907d579860d0f305a30590efe2fc76c':raise ValueError('Different completed smoke')
    else:
        seal=json.loads((work/(cohort+'_koushik_seal.json')).read_bytes())
        if (seal['status']!='sealed' or seal['queries_sha256']!=query_sha or seal['queries']!=len(pre)
                or seal['hashes'][pre_path.name]!=digest(pre_path) or seal['hashes'][stock_path.name]!=digest(stock_path)
                or seal['virtual']['neural_weights']!=[.125,.375,.15] or seal['virtual']['prior']!=.25 or seal['virtual']['failures']!=0):
            raise ValueError('Missing actual native Koushik panel seal')
    ev=work/'frozen_candidate_evidence.parquet';pr=work/'submission_pre_apex_extlib.csv';pu=work/'submission_pre_uniq.csv'
    peak=pd.read_parquet(ev,columns=['molecule_id','library_max']).groupby('molecule_id').library_max.max().to_dict()
    pre_ext=read_rows(pr);cur=read_rows(pu) if pu.exists() else {}
    spectra=pd.read_parquet(query,columns=['molecule_id','ionization_mode'])
    pos=spectra.assign(p=spectra.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
    assert set(pre)==set(pos)
    records={};counts=Counter()
    for mid,orig in pre.items():
        base=[s for s in orig.split(';') if s][:25];d=R.get(mid)
        strong=bool(peak.get(mid,0.)>=.825)
        ext=pre_ext.get(mid,orig).split(';')[0]!=cur.get(mid,orig).split(';')[0]
        negative=not bool(pos.get(mid,False))
        active=strong or ext or negative
        arms={k:merge(base,d,r) if active and d is not None else list(base) for k,r in ARMS.items()}
        if stock[mid]!=';'.join(arms['stock']):raise ValueError('Exact released stock mismatch for '+mid)
        if any(not 1<=len(v)<=25 for v in arms.values()):raise ValueError('Invalid budget')
        counts['stock_exact']+=1
        if d is None:continue
        neural=bool(d.get('sn'))
        if d.get('smiles') and (len(d.get('s',[]))!=len(d['smiles']) or len(d.get('keys',[]))!=len(d['smiles'])):
            raise ValueError('Incomplete native virtual output')
        if neural and len(d['sn'])!=min(len(d['smiles']),40):raise ValueError('Unexpected neural list size')
        for k,v in {'vt_scored':True,'native_neural_sn':neural,'vt_enabled':active,'stock_changed_vs_pre':arms['stock']!=base,
                    'no_fill_changed':arms['no_fill']!=arms['stock'],'fill6_changed':arms['fill6']!=arms['stock']}.items():
            counts[k]+=int(v)
        records[mid]=dict(before=base,**arms,virtual_candidates=d['smiles'],neural=neural,vt_enabled=active,
                          strong=strong,apex_rank1_changed=ext,has_nonpositive=negative)
    if not counts['native_neural_sn']:raise ValueError('True post-neural native VT ranks are absent')
    if cohort=='smoke' and not(counts['native_neural_sn']==counts['vt_scored']==12 and counts['stock_exact']==400):
        raise ValueError('The completed twelve-molecule smoke control was not reproduced')
    dest=out/'vt_fill_rankings.json';dest.write_text(json.dumps(records,separators=(',',':'),allow_nan=False)+'\n')
    stats=dict(status='sealed',cohort=cohort,source=src_ref,smoke_parent_seal_sha256=smoke_seal,
               controls=ARMS,query_sha256=query_sha,counts=dict(counts),
               input_sha256={p.name:digest(p) for p in (path,pre_path,stock_path,ev,pr,pu) if p.exists()},
               ranks_sha256=digest(dest),stratum_groups=dict(Counter('notrestpos' if r['vt_enabled'] else 'restpos' for r in records.values())),
               scope='Actual native VT lists with original ordering/weights; no scorer inference. Out-of-stratum rows retain the unmodified base.')
    (out/'vt_fill_seal.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats)
