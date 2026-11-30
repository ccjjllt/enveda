"""Independently verify full draw and rank archives, then score both blind arms and assess original-run reproduction."""
from collections import Counter
from hashlib import sha256
import json

def h(data):
    return sha256(data).hexdigest()

def score(paired,original,labels,freeze):
    rawseal=(paired/'paired_seal.json').read_bytes();s=json.loads(rawseal)
    if s['driver_sha256']!=freeze['driver_sha256'] or s['status']!='sealed':raise ValueError('Sealed implementation differs')
    curation=json.loads((original/'curation_seal.json').read_bytes())
    previous_pred=json.loads((original/'whuf_gpu_seal.json').read_bytes())
    if s['inputs_sha256']!=curation['blind_sha256'] or s['formula_ranks_sha256']!=previous_pred['formula_ranks_sha256']:
        raise ValueError('Underlying blind inputs changed')
    def read(name):
        raw=(paired/name).read_bytes()
        if h(raw)!=s['writes'][name]:raise ValueError('Output digest mismatch')
        return json.loads(raw)
    ranked=read('paired_full_ranks.json');draws=read('paired_draws.json')
    prior_raw=(original/'whuf_ranked_structures.json').read_bytes()
    if h(prior_raw)!=freeze['prior_structure_sha256']:raise ValueError('Different original experiment')
    prior=json.loads(prior_raw)
    for arm in ('baseline','mixture'):
        if set(ranked[arm])!=set(prior) or set(draws[arm])!=set(prior):raise ValueError('Query roster changed')
        for q,rs in ranked[arm].items():
            all_draws=draws[arm][q]
            if len(all_draws)!=64 or [r['rank'] for r in rs]!=list(range(1,len(rs)+1)):raise ValueError('Incomplete ranks or draws')
            reasons=Counter(x['reason'] for x in all_draws)
            if dict(reasons)!=s['details'][q]['arms'][arm]['reasons'] or sum(reasons.values())!=64:raise ValueError('Draw counts changed')
    replay={q:rows[:25] for q,rows in ranked['baseline'].items()}
    replay_bytes=(json.dumps(replay,indent=2,allow_nan=False)+'\n').encode()
    coupled={q:all(a==b for a,b in zip(draws['baseline'][q][:16],draws['mixture'][q][:16])) for q in prior}
    # No scoring labels are accessed above.
    rawlabels=labels.read_bytes()
    if h(rawlabels)!=curation['independent_scoring_labels_sha256']:raise ValueError('Wrong independent label mapping')
    truth=json.loads(rawlabels)
    aggregate={};per=[]
    for arm in ('baseline','mixture'):
        reasons=Counter();counters=Counter();ranks=[];warm=0
        for q,rs in ranked[arm].items():
            ref=truth[q];a=s['details'][q]['arms'][arm];raw=draws[arm][q]
            r=next((row['rank'] for row in rs if row['key']==ref['key'] and row['heavy']==ref['heavy']),None)
            ranks.append(r);reasons.update(a['reasons']);warm+=sum(a['sampling_seconds'])
            counters.update({k:a[k] for k in ('accepted','unique_accepted','duplicate_accepted','truncated_at_25','deadend','rejection_deadend','rejected_eos','rejected_no_eos_at_cap')})
            per.append(dict(arm=arm,query_id=q,source_scan=ref['source_scan'],author_sample=ref['author_sample'],rank=r,
                            acceptance=a['accepted'],unique_accepted=a['unique_accepted'],reasons=a['reasons'],deadend=a['deadend'],
                            median_valid_rejected_mass_error_ppm=_median([x['mass_err_ppm'] for x in raw if x['reason']=='valid_structure_outside_10ppm']),
                            max_rank=len(rs),sampling_seconds=sum(a['sampling_seconds'])))
        aggregate[arm]=dict(draws=256,per_reason=dict(reasons),**counters,sampling_seconds=warm,
                            hit_at_1=sum(r==1 for r in ranks),hit_at_5=sum(r is not None and r<=5 for r in ranks),
                            hit_at_25=sum(r is not None and r<=25 for r in ranks),mrr_at_25=sum(1/r for r in ranks if r is not None and r<=25)/4)
    return dict(status='independently_scored',baseline_top25_byte_match=h(replay_bytes)==h(prior_raw),baseline_top25_value_match=replay==prior,
                baseline_top25_replayed_sha256=h(replay_bytes),original_top25_sha256=h(prior_raw),coupled_rank1_first_16_all_fields_identical=coupled,
                aggregates=aggregate,per_query=per,labels_sha256=h(rawlabels),seal_sha256=h(rawseal),draws_sha256=s['writes']['paired_draws.json'],
                full_ranked_sha256=s['writes']['paired_full_ranks.json'],allocation='64 draws per anonymous identity per arm; same measured mass, native sampling and rank-1 comparison fingerprint.',
                caveat='The author deadend flag overlaps both final rejection categories and accepted draws; it is an intermediate lower-mass/remaining-token diagnostic. EOS presence or a block-length limit is observable on replay. Whether a particular EOS was forced or sampled is not individually archived.')
def _median(values):
    from statistics import median
    return median(values) if values else None
