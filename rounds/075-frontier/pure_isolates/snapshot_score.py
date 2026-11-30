"""Evaluate complete, sealed mass-window rosters using the separate frozen source-to-identity binding."""
from hashlib import sha256
import json
from pathlib import Path

SLUG='enveda-075-anonymous-two-snapshot-windows'
EXPECTED='5fac50acc4a3a35ac3a6aff9fce5299bf50186f57c1131035d8c13864dc5a4f5'


def score(expected,truth,labels_sha):
    source,=(p for p in Path('/kaggle/input').rglob('anonymous_snapshot_seal.json') if SLUG in p.parts)
    raw=source.read_bytes();seal=json.loads(raw)
    if sha256(raw).hexdigest()!=expected or seal['status']!='sealed' or seal['query_sha256']!=EXPECTED:
        raise ValueError('Expected the actual frozen anonymous mass windows')
    raw=source.with_name('anonymous_snapshot_candidates.json').read_bytes()
    if sha256(raw).hexdigest()!=seal['roster_sha256']:raise ValueError('Sealed candidate roster changed')
    records=json.loads(raw)
    if set(seal['windows'])!=set(truth) or set(records)!=set(seal['snapshots']) or len(truth)!=2:
        raise ValueError('Anonymous source binding mismatch')
    def identity(r):
        return r['metric_key'],tuple(tuple(x) for x in r['heavy'])
    results={}
    for q,ref in sorted(truth.items()):
        key=ref['key'],tuple(tuple(x) for x in ref['heavy'])
        candidates={};membership={};source_ids={};raw_counts={}
        for src,all_rows in records.items():
            rows=[r for r in all_rows if r['query']==q]
            candidates[src]={identity(r) for r in rows}
            matches=[r for r in rows if identity(r)==key]
            source_ids[src]=[dict(accession=r['accession'],mass=r['mass'],scans=r['scans']) for r in matches]
            membership[src]=bool(matches);raw_counts[src]=len(rows)
            if len(candidates[src])!=seal['candidate_counts'][src][q]['metric_identities']:
                raise ValueError('Independent identity-count verification failed')
        qualifying=sorted(s for s,hit in membership.items() if hit)
        windows=seal['windows'][q]
        a,b=candidates.values()
        results[q]=dict(paper_identity=ref['paper_identity'],formula=ref['formula'],metric_key=ref['key'],
               outside_prior_train_main_pc_vt=ref['prior_outside_train_main_pc_vt'],reference_mass=ref['mass'],
               reference_in_measured_window={r['id']:r['lower']<=ref['mass']<=r['upper'] for r in windows},
               unique_by_source={s:len(x) for s,x in candidates.items()},source_rows=raw_counts,
               shared_unique=len(a&b),union_unique=len(a|b),contains=membership,witness_records=source_ids,
               stratum=' + '.join(qualifying) if qualifying else 'outside both frozen measured-window rosters')
    report=dict(status='scored',blind_sha256=expected,query_gzip_sha256=EXPECTED,labels_sha256=labels_sha,
        sealed_roster_sha256=seal['roster_sha256'],snapshots=seal['snapshots'],windows=seal['windows'],counts=seal['counts'],per_query=results,
        scope='Observed original mass windows only; exact library lookup with two pre-existing complete snapshots. Candidate coverage, no spectral ranking or inferred leaderboard gain. Unreadable structure records have undefined mass and are counted separately.')
    (Path('/kaggle/working')/'anonymous_snapshot_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(results),flush=True)
