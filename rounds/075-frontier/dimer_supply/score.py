"""Count official identities in the frozen complete and top-ranked symmetric dimer candidates."""
import csv
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
import pyarrow.parquet as pq
from c39_request_cache import identity_function


def grade(tmp,out,slug,seal_sha):
    p,=(p for p in Path('/kaggle/input').rglob('dimer_seal.json') if slug in p.parts)
    if sha256(p.read_bytes()).hexdigest()!=seal_sha:raise ValueError('Wrong candidate seal')
    seal=json.loads(p.read_bytes());path=p.with_name('dimer_supply.json.gz')
    with path.open('rb') as stream:
        if file_digest(stream,'sha256').hexdigest()!=seal['candidates_sha256']:raise ValueError('Changed candidate list')
    with gzip.open(path,'rt') as stream:data=json.load(stream)
    identify=identity_function();truth={};names={}
    old={r['query']:r for r in json.loads((tmp/'orig.json').read_bytes())}
    for panel in ('np60','mb110'):
        for row in pq.read_table(tmp/(panel+'.parquet'),columns=['molecule_id','truth_smiles']).to_pylist():
            truth[panel+':'+row['molecule_id']]=identify(row['truth_smiles'])
    official=json.loads((tmp/'official.json').read_bytes())
    for mid,entry in json.loads((tmp/'new.json').read_bytes()).items():
        a=[official[x] for x in entry['source_spectra'].values()]
        if not a or not all(x==a[0] and x[2]==entry['author_full_inchikey'] for x in a):raise ValueError('Cannot map anonymous query')
        truth['novel2:'+mid]=(a[0][0],tuple(map(tuple,a[0][1])))
        names['novel2:'+mid]=entry['compound']
    if set(truth)!=set(data) or len(data)!=172 or any(x is None for x in truth.values()):raise ValueError('Prediction population differs')
    per=[];witnesses={}
    for mid,raw in data.items():
        key=truth[mid];old_case=old.get(mid)
        for source in ('main','coconut','union'):
            rows=[r for r in raw if source=='union' or source in r['source']]
            ordered={};mass={}
            for r in rows:
                k=identify(r['smiles'])
                if k is not None:ordered.setdefault(k,r)
            for r in sorted(rows,key=lambda x:(x['error_da'],sha256(x['smiles'].encode()).hexdigest())):
                k=identify(r['smiles'])
                if k is not None:mass.setdefault(k,r)
            rank=list(ordered).index(key)+1 if key in ordered else 0
            mass_rank=list(mass).index(key)+1 if key in mass else 0
            if rank:
                resolved=ordered[key]
                score_ties=[j for j,r in enumerate(ordered.values(),1) if abs(r['score']-resolved['score'])<=1e-10]
                pair_ties=[j for j,r in enumerate(ordered.values(),1) if abs(r['score']-resolved['score'])<=1e-10
                           and abs(r['error_da']-resolved['error_da'])<=1e-8]
                witness={k:resolved[k] for k in ('smiles','source','monomers','score','error_da')}
                witness.update(score_tie_interval=[min(score_ties),max(score_ties)],score_tie_count=len(score_ties),
                               score_and_mass_tie_interval=[min(pair_ties),max(pair_ties)],score_and_mass_tie_count=len(pair_ties))
                witnesses[mid,source]=witness
            per.append(dict(panel=mid.split(':')[0],query=mid,compound=names.get(mid,''),catalog=source,
                            count=len(ordered),rank=rank,mass_only_rank=mass_rank,
                            original_rank=old_case['original_rank'] if old_case else None,
                            original_all_source_miss=old_case['all_source_miss'] if old_case else None,
                            stock_virtual_window_hit=old_case['match'] if old_case else None))
    summary={}
    for panel in ('np60','mb110','novel2'):
        summary[panel]={}
        for catalog in ('main','coconut','union'):
            group=[r for r in per if r['panel']==panel and r['catalog']==catalog]
            def metrics(rows):
                return dict(n=len(rows),nonempty=sum(r['count']>0 for r in rows),raw=sum(r['rank']>0 for r in rows),
                            top1=sum(r['rank']==1 for r in rows),top5=sum(0<r['rank']<=5 for r in rows),
                            top25=sum(0<r['rank']<=25 for r in rows),mass_only_top25=sum(0<r['mass_only_rank']<=25 for r in rows),
                            hit_ids=[r['query'] for r in rows if r['rank']])
            result={'all':metrics(group)}
            if panel!='novel2':
                result['original_miss']=metrics([r for r in group if r['original_rank']==0])
            summary[panel][catalog]=result
    path=out/'dimer_rows.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    report=dict(status='scored',panels=summary,positive_routes={m+'|'+s:v for (m,s),v in witnesses.items()},
                novel_queries=[r for r in per if r['panel']=='novel2'],seal_sha256=seal_sha,per_query_sha256=sha256(path.read_bytes()).hexdigest(),
                scope='Exploratory symmetric covalent dimer recall. The motif of one of the two new isolates was known when the rule was proposed. No compound identity, formula or named parent was used in candidate generation.')
    (out/'dimer_result.json').write_text(json.dumps(report,indent=2)+'\n')
