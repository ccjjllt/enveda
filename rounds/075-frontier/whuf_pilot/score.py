"""Independent identity/formula scoring after a four-query anonymous GPU output has been sealed."""
from hashlib import sha256
import json

def check(path,wanted):
    content=path.read_bytes()
    if sha256(content).hexdigest()!=wanted:raise ValueError('Mismatched '+path.name)
    return json.loads(content)

def score(folder,labels,selection,freeze,coverage=None,nmr=None):
    gpu=json.loads((folder/'whuf_gpu_seal.json').read_bytes())
    structures=check(folder/'whuf_ranked_structures.json',gpu['ranked_sha256'])
    formulas=check(folder/'formula_ranks.json',gpu['formula_ranks_sha256'])
    if (gpu['driver_sha256']!=freeze['gpu_driver_sha256'] or gpu['anonymous_spectra_sha256']!=selection['blind_sha256']
            or gpu['formula_seal_sha256']!=freeze['formula_seal_sha256'] or len(structures)!=4
            or set(structures)!=set(formulas) or set(formulas)!=set(gpu['cases'])):
        raise ValueError('Incorrect anonymous roster, formula rankings, or GPU code')
    for rs in structures.values():
        if [r['rank'] for r in rs]!=list(range(1,len(rs)+1)) or len(rs)>25: raise ValueError('Invalid output ranks')
    # The separate author labels are loaded only after all predicted ranks and input provenance have been checked.
    truth=check(labels,selection['independent_scoring_labels_sha256'])
    if set(truth)!=set(structures):raise ValueError('Independent label roster changed')
    cover={} if coverage is None else {str(r['scan']):r for r in coverage}
    trace={} if nmr is None else {str(r['scan']):r for r in nmr['rows']}
    rows=[]
    for q in sorted(truth):
        label=truth[q];rs=structures[q];fs=formulas[q];timing=gpu['cases'][q];sid=label['source_scan']
        matches=[r['rank'] for r in rs if r['key']==label['key'] and r['heavy']==label['heavy']]
        f=next((r for r in fs if r['formula']==label['normalized_formula']),{})
        row=dict(query_id=q,source_scan=sid,author_sample=label['author_sample'],standard_label='Author pure isolate with scan-to-structure mapping',
                 author_formula=label['author_formula'],smiles_formula=label['normalized_formula'],formula_top1=fs[0]['formula'] if fs else None,
                 formula_rank=f.get('rank'),mass_only_formula_rank=f.get('mass_only_rank'),structure_rank=min(matches) if matches else None,
                 candidates=len(rs),gpu_status=timing['status'],draws=timing.get('draws',0),accepted=timing.get('accepted',0),
                 assigned_subformulae=timing.get('assigned_subformulae'),sampling_seconds=sum(timing.get('sampling_seconds',[])),
                 independently_named_nmr=bool(nmr and sid in nmr['confirmed_scans']),provisional_nmr=bool(nmr and sid in nmr['provisional_scans']))
        if sid in trace:row['original_nmr_name']=trace[sid]['original_name']
        if sid in cover:
            c=cover[sid]
            if c['key']!=label['key'] or c['heavy']!=label['heavy']:raise ValueError('Coverage source and controlled score disagree')
            row['coverage']={k:c[k] for k in ('train_seen','generic_scaffold_seen_in_train','massspecgym_folds','in_old_panel','has_pc','outside_tested_current_tiers','unresolved_window_structures')}
            row['coverage'].update(main=bool(c['main_matching_rows']),vt=bool(c['vt']['matches']))
        rows.append(row)
    scores={}
    for target in ('formula_rank','structure_rank'):
        ranks=[r[target] for r in rows]
        scores[target]={f'hit_at_{k}':sum(x is not None and x<=k for x in ranks) for k in (1,5,25)}
        scores[target]['mrr_at_25']=sum(1/x for x in ranks if x is not None and x<=25)/len(rows)
    return dict(queries=len(rows),rows=rows,metrics=scores,ranked_sha256=gpu['ranked_sha256'],labels_sha256=selection['independent_scoring_labels_sha256'],
                coverage_available=bool(coverage),peak_allocated_bytes=gpu['max_gpu_allocated_bytes'],peak_reserved_bytes=gpu['max_gpu_reserved_bytes'],
                cold_seconds=gpu['decoder_cold_seconds'],sampling_seconds=gpu['total_draw_seconds'],device=gpu['device'],
                interpretation='Four prospectively hash-selected author-purified WHUF reference identities, primarily a throughput/coverage pilot. Explicit NMR reconfirmation and measured snapshot exposure are reported separately per identity. Structure-decoder pretraining exposure is unknown.')
