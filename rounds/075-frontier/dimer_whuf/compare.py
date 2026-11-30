"""Compare only sealed v1/v2 WHUF ranks, including the pooled duplicate identity."""
from collections import Counter
import gzip
import json
from c39_request_cache import identity_function
from rdkit import RDLogger
import retrieve
from score import spectrum_rank


def run(tmp,out,updated,original,replicate):
    RDLogger.DisableLog('rdApp.*')
    original_path=retrieve.pinned('enveda-075-whuf42-dimer-supply','whuf_dimer_seal.json',original)
    revised_path=retrieve.pinned('enveda-075-whuf42-dimer-rescore','whuf_dimer_seal.json',updated)
    revised=json.loads(revised_path.read_bytes())
    pair=retrieve.pinned('enveda-075-whuf42-dimer-replicate','whuf_replicate_seal.json',replicate)
    dup=json.loads(pair.read_bytes())
    assert revised['original_whuf_seal']==original and revised['replicate_archive']==replicate
    assert revised['replicate_candidates']==0 and list(dup['native']['per_query'].values())[0]['products']==0
    def rows(seal):
        a=json.loads(seal.read_bytes());p=seal.with_name('dimer_supply.json.gz')
        assert retrieve.digest(p)==a['original_archive']['candidates_sha256']
        with gzip.open(p,'rt') as f:return json.load(f)
    v1,v2=rows(original_path),rows(revised_path)
    labs=json.loads((tmp/'whuf_labels.json').read_bytes());identity=identity_function()
    assert len(labs)==42 and set(labs)==set(v1)==set(v2)
    members=set(dup['members']);assert len({identity(labs[m]['smiles']) for m in members})==1
    per={}
    for mid,lab in labs.items():
        if mid in members:continue
        assert Counter(r['smiles'] for r in v1[mid])==Counter(r['smiles'] for r in v2[mid])
        truth=identity(lab['smiles'])
        per[mid]=dict(spectra=[lab['molecule_id']],material=lab['author_sample'],key=truth[0],
                      v1=spectrum_rank(v1[mid],truth,identity),v2=spectrum_rank(v2[mid],truth,identity))
    empty=spectrum_rank([],None,identity)
    per[dup['group_id']]=dict(spectra=[labs[q]['molecule_id'] for q in sorted(members)],
                              key=identity(labs[next(iter(members))]['smiles'])[0],v1=empty,v2=empty)
    assert len(per)==41 and len({r['key'] for r in per.values()})==41
    metric={}
    for arm in ('v1','v2'):
        ranks=[r[arm]['official_rank_after_dedup'] or 0 for r in per.values()]
        metric[arm]=dict(any_hit=sum(bool(i) for i in ranks),top1=ranks.count(1),
                         top5=sum(0<i<=5 for i in ranks),top25=sum(0<i<=25 for i in ranks))
    path=out/'whuf_dimer_rescore_rows.json';path.write_text(json.dumps(per,indent=2,allow_nan=False)+'\n')
    experiment=dict(status='scored',unique_identities=41,scans=42,seals=dict(v1=original,v2=updated,pair=replicate),
                    metrics=metric,positive_rows={k:v for k,v in per.items() if v['v1']['official_rank_after_dedup']},
                    source_stats={k:revised['original_archive'][k] for k in ('new_score_count','changed_query_orders','renumbered_graphs_checked')},
                    rows_sha256=retrieve.digest(path))
    (out/'whuf_dimer_rescore_result.json').write_text(json.dumps(experiment,indent=2,allow_nan=False)+'\n')
