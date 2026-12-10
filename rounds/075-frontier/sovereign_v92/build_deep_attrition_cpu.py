"""Separate recall, shortlist and ranking losses on the rebased terminal lists."""

import argparse
import json
from pathlib import Path

from build_deep_background_cpu import panel_bundle
from build_deep_fragment_budget_cpu import FEATURES_SHA, FROZEN, REBASE_SLUG
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP_RUNNER
from build_e217_paired_scan_cpu import pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave31-deep-attrition-cpu'
REBASE = f'qingyu1232/{REBASE_SLUG}/2'
REBASE_SHA = 'a744c4ac03c5fc4c67a55384f6afd8d30d0be7428942af5819a4d84cac324862'


RUNNER = r'''
from collections import Counter

STAGES = ('stock', 'vtchk_exp355', 'vtchk_v90s2_e1')
ARMS = ('prior', 'neural', 'rank_fusion', 'fragment', 'wrong_fragment')
FRACTIONS = (.25, 1.)


def read_pin(mount, name, pin):
    raw = find_file(mount, name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f'Frozen input digest changed for {name}')
    return json.loads(raw)


def candidate_orders(source, live):
    if not source['can_compare']:
        return {}, 0.
    present = set(live)
    ids = [key for key in source['candidates'] if key not in present]
    if not ids:
        return {}, 0.
    original = {key: i for i, key in enumerate(source['candidates'])}
    features = np.asarray(source['features'])
    actual = np.asarray(source['real'])
    wrong = np.asarray(source['wrong'])
    idx = np.asarray([original[key] for key in ids])
    # Column 2 is -log(native retrieval rank)/2, column 3 is v90 relative to the old slate.
    channels = dict(prior=features[idx, 2], neural=features[idx, 3], true_frag=actual[idx, 1], wrong_frag=wrong[idx, 1])
    ranks = {name: sorted(range(len(ids)), key=lambda i: (-values[i], ids[i])) for name, values in channels.items()}
    ranked = {}
    for name, votes in (('rank_fusion', ('prior', 'neural')), ('fragment', ('prior', 'neural', 'true_frag')),
                        ('wrong_fragment', ('prior', 'neural', 'wrong_frag'))):
        combined = np.zeros(len(ids))
        for vote in votes:
            combined[ranks[vote]] += 1. / (10. + np.arange(1, len(ids) + 1))
        ranked[name] = sorted(range(len(ids)), key=lambda i: (-combined[i], ids[i]))
    ranked.update(prior=ranks['prior'], neural=ranks['neural'])
    cast = {name: [ids[i] for i in order] for name, order in ranked.items()}
    head = [original[key] for key in live[:5] if key in original]
    incumbent = max((features[i, 3] for i in head), default=0.)
    return cast, float(channels['neural'].max() - incumbent)


def freeze(sources, terminal):
    if len(sources) != 391 or sum(map(len, terminal.values())) != 391:
        raise ValueError('Frozen query roster differs from the 391 recorded cases')
    result = {stage: [] for stage in STAGES}
    for source in sources:
        record = terminal[source['panel']][source['mid']]
        strongest = record['meta']['library_max']
        protected = bool(record['meta']['apex_hit'] or strongest is None or strongest >= .825)
        for stage in STAGES:
            slate = record['slates'][stage]
            present = set(slate)
            assert 0 < len(slate) <= 25 and len(present) == len(slate)
            possible = {key: 0 for key in source['stock'] if key not in present}
            possible.update({k: v for k, v in source['outside'].items() if k not in present})
            shortlist, priority = candidate_orders(source, slate)
            can_compare = bool(shortlist) and not protected and len(slate) >= 5
            row = dict(panel=source['panel'], mid=source['mid'], stock=slate, outside=possible,
                       protected=protected, can_compare=can_compare, shortlist=shortlist,
                       priority=priority, candidates=list(shortlist.get('prior', ())))
            result[stage].append(row)
    for rows in result.values():
        selection = {}
        for panel in PANEL_MOUNTS:
            eligible = sorted((r for r in rows if r['panel'] == panel and r['can_compare']),
                              key=lambda r: (-r['priority'], r['mid']))
            selection[panel] = {f: {r['mid'] for r in eligible[:math.ceil(f * len(eligible))]} for f in FRACTIONS}
        for r in rows:
            r['moves'] = {f'{arm}_{fraction:g}': r['shortlist'][arm][0]
                          if r['mid'] in selection[r['panel']][fraction] else None
                          for arm in ARMS for fraction in FRACTIONS}
    raw = json.dumps(result, separators=(',', ':'), allow_nan=False).encode()
    (OUT / 'deep_attrition_predictions.json').write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    print('[deep-attrition] predictions sealed', digest, flush=True)
    return result, digest


def headroom(section):
    counts = Counter()
    gain = Counter()
    for row in section:
        rank, truth = row['rank'], row['truth']
        if rank:
            position = 'top1' if rank == 1 else 'rank2to5' if rank <= 5 else 'rank6to25'
        elif truth not in row['outside']:
            position = 'missing_from_full_reservoir'
        elif truth not in row['candidates']:
            position = 'full_reservoir_only'
        else:
            position = 'shortlisted_outsider'
        counts[position] += 1
        if row['protected']:
            counts[f'protected_{position}'] += 1
            continue
        for target in (2, 5):
            if rank == 0 and truth in row['outside']:
                gain[f'full_reservoir_at_{target}'] += 1. / target
            if row['can_compare'] and rank == 0 and truth in row['candidates']:
                gain[f'shortlist_at_{target}'] += 1. / target
        if 2 <= rank <= 5:
            gain['rank2to5_to_head'] += 1. - 1. / rank
    caps = {k: float(v / len(section)) for k, v in gain.items()}
    return dict(counts=dict(counts), ideal_net_mrr_upper_bounds=caps)


raw_features = read_pin(FEATURE_MOUNT, 'deep_fragment_features.json', FEATURES_SHA)
baseline = read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)
frozen, digest = freeze(raw_features, baseline)
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truths = {p: bind_e180_truth(m, compact) for p, m in PANEL_MOUNTS.items() if p.startswith('e180')}
truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
report_stages = {}
for stage, rows in frozen.items():
    for row in rows:
        truth, scaffold = truths[row['panel']][row['mid']]
        row.update(truth=truth, scaffold=scaffold, rank=row['stock'].index(truth) + 1 if truth in row['stock'] else 0)
    split = dict(all=rows, enveda=[r for r in rows if r['panel'].startswith('e180')],
                 external=[r for r in rows if not r['panel'].startswith('e180')])
    split.update({p: [r for r in rows if r['panel'] == p] for p in PANEL_MOUNTS})
    report_stages[stage] = {}
    for name, section in split.items():
        stats = headroom(section)
        stats['placements'] = {}
        for SLOT in (2, 5):
            stats['placements'][str(SLOT)] = evaluate(section)
        report_stages[stage][name] = stats

result = dict(status='SCORED', competition_submission=False, n=len(raw_features), features_sha256=FEATURES_SHA,
              baseline_sha256=REBASE_SHA, predictions_sha256=digest, stages=report_stages,
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'deep_attrition_report.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
for name in ('enveda', 'external'):
    d = result['stages']['vtchk_v90s2_e1'][name]
    print('[deep-attrition]', name, json.dumps(dict(counts=d['counts'], upper=d['ideal_net_mrr_upper_bounds'],
          real={slot: {arm: v['delta'] for arm, v in score['arms'].items()}
                for slot, score in d['placements'].items()})), flush=True)
'''


def build(out):
    helpers, mounts, panel_sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, FEATURE_MOUNT=FROZEN.split('/')[1], FEATURES_SHA=FEATURES_SHA,
                    REBASE_MOUNT=REBASE_SLUG, REBASE_SHA=REBASE_SHA)
    preamble = DEEP_RUNNER.split('exec(FRAGMENT_MODULE', 1)[0]
    entry = '\n'.join(f'{key} = {value!r}' for key, value in settings.items()) + '\n' + preamble + RUNNER
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[FROZEN, REBASE, *panel_sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
