"""Score a sealed anonymous formula list against isolated independent author formula labels."""
import json
from hashlib import sha256
from pathlib import Path

def digest(data):
    return sha256(data).hexdigest()

def score(blind_dir, supplied, scoring_dir):
    manifest_bytes=(blind_dir/'blind_manifest.json').read_bytes()
    manifest=json.loads(manifest_bytes)
    predicted_seal=(supplied/'formula_seal.json').read_bytes()
    pred=json.loads(predicted_seal)
    ranks=(supplied/'formula_ranks.json').read_bytes()
    if pred['input_sha256']!=manifest['input_sha256'] or pred['blind_logic_sha256']!=manifest['standalone_predictor_sha256'] or digest(ranks)!=pred['ranks_sha256']:
        raise ValueError('The prediction output does not match its previously frozen input and source')
    by_id=json.loads(ranks)
    if {q:len(rs) for q,rs in by_id.items()}!=pred['ranked_counts']:
        raise ValueError('Prediction output is incomplete')
    for rs in by_id.values():
        if [r['rank'] for r in rs]!=list(range(1,len(rs)+1)) or len({r['formula'] for r in rs})!=len(rs):
            raise ValueError('Invalid ranked output')
    # Open independent labels only after validating the full blind list.
    bridge=json.loads((scoring_dir/'scoring_seal.json').read_bytes())
    labels=(scoring_dir/'scoring_labels.json').read_bytes()
    if digest(labels)!=bridge['scoring_labels_sha256'] or digest(manifest_bytes)!=bridge['blind_manifest_sha256']:
        raise ValueError('Evaluation labels or input bridge changed')
    truth=json.loads(labels)
    if set(truth)!=set(by_id):
        raise ValueError('Query roster mismatch')
    rows=[]
    for q,label in sorted(truth.items()):
        rs=by_id[q]
        matches=[r for r in rs if r['formula']==label['formula']]
        r=matches[0] if matches else {}
        rows.append(dict(query_id=q,scans=len(label['source_spectra']),compound=label['compound'],formula=label['formula'],
                         blind_formula_top1=rs[0]['formula'] if rs else None,rank=r.get('rank'),raw_fragment_rank=r.get('raw_fragment_rank'),
                         mass_only_rank=r.get('mass_only_rank'),candidate_count=len(rs),reference_in_window=bool(matches)))
    metrics={}
    for rank_type in ('rank','raw_fragment_rank','mass_only_rank'):
        ranked=[r[rank_type] for r in rows]
        metrics[rank_type]={f'hit_at_{k}':sum(x is not None and x<=k for x in ranked) for k in (1,5,25)}
        metrics[rank_type]['MRR_at_25']=sum(1/x for x in ranked if x is not None and x<=25)/len(rows)
    return dict(stage='independent_formula_scoring',n_structures=len(rows),n_spectra=sum(r['scans'] for r in rows),
                input_sha256=pred['input_sha256'],output_sha256=digest(ranks),prediction_seal_sha256=digest(predicted_seal),
                label_sha256=digest(labels),source_binding_seal_sha256=bridge['source_seal_sha256'],rows=rows,metrics=metrics,
                interpretation='Two chemical identities. Formula accuracy alone does not establish structure identity. This is an input-blinded feasibility audit; the source-curation investigator had previously seen the published identities.')
