"""Verify anonymously generated structure outputs before joining the labels for the two measured compounds."""
from hashlib import sha256
import json

def digest(raw):
    return sha256(raw).hexdigest()

def score(blind_dir,output,scoring_dir,coverage_file,expected):
    manifest=(blind_dir/'blind_manifest.json').read_bytes()
    seal_file=(output/'positive_structure_seal.json').read_bytes()
    sealed=json.loads(seal_file)
    ranked_file=(output/'positive_ranked_structures.json').read_bytes()
    if (sealed['status']!='sealed' or sealed['driver_sha256']!=expected['driver_sha256']
            or sealed['inputs_sha256']!=expected['anonymous_spectra_sha256']
            or sealed['inputs_sha256']!=json.loads(manifest)['input_sha256']
            or sealed['formula_ranks_sha256']!=expected['source_formula_ranks_sha256']
            or sealed['input_formula_seal_sha256']!=expected['source_formula_seal_sha256']
            or digest(ranked_file)!=sealed['ranked_sha256'] or sealed['draws']!=64):
        raise ValueError('Structure output or blind provenance mismatch')
    qs=json.loads(ranked_file)
    if set(qs)!={sealed['query_id']}:
        raise ValueError('Structure output did not match supported query roster')
    q=sealed['query_id'];rows=qs[q]
    if len(rows)!=sealed['top25'] or len(rows)>25 or [r['rank'] for r in rows]!=list(range(1,len(rows)+1)):
        raise ValueError('Invalid structure ranks')
    # No scoring identities are accessed above.
    bridge=json.loads((scoring_dir/'scoring_seal.json').read_bytes())
    labels=(scoring_dir/'scoring_labels.json').read_bytes()
    if digest(labels)!=bridge['scoring_labels_sha256'] or digest(manifest)!=bridge['blind_manifest_sha256']:
        raise ValueError('Independent truth does not match the previously frozen bridge')
    truth=json.loads(labels)
    verified=json.loads(coverage_file.read_bytes())
    if bridge['source_seal_sha256']!=verified['source_seal_sha256'] or verified['coverage']['status']!='COMPLETE':
        raise ValueError('Audit reference was not sealed')
    lookup={r['molecule_id']:r for r in verified['coverage']['rows']}
    scored=[]
    for key,gt in sorted(truth.items()):
        refs=[lookup[sid] for sid in gt['source_spectra'].values()]
        target=refs[0]
        if not all(r['key']==target['key'] and r['heavy']==target['heavy'] for r in refs):
            raise ValueError('Spectra within a query disagree about identity')
        if key!=q:
            scored.append(dict(query_id=key,compound=gt['compound'],status='unsupported_negative_mode',candidates=0))
            continue
        exact=next((c['rank'] for c in rows if c['metric_key']==target['key'] and c['metric_heavy']==target['heavy']),None)
        scored.append(dict(query_id=q,compound=gt['compound'],status='scored',candidate_count=len(rows),rank=exact,
                           hit_at_1=exact==1,hit_at_5=exact is not None and exact<=5,hit_at_25=exact is not None,
                           mrr_at_25=(1/exact if exact else 0.)))
    return dict(status='scored',n_eligible_queries=1,n_unsupported_queries=len(truth)-1,model='MARLIN(MIST) with blind first formula',
                ranked_sha256=digest(ranked_file),output_seal_sha256=digest(seal_file),labels_sha256=digest(labels),
                source_binding_seal_sha256=bridge['source_seal_sha256'],results=scored)
