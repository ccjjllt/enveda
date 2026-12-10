"""Score graph and forward-model agreement and source-held expected swap utility."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib

from pack_stock_eval_kaggle_v92 import HERE
from build_deep_attrition_cpu import REBASE_SHA
from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from run_phase6a_5panel_cpu import CPU_IMAGE

SLUG = 'enveda-075-wave40-graph-forward-fusion'
SHORT = 'zhuating/enveda-075-wave36-l4-graph-terminal/1'
LONG = 'zhuating/enveda-075-wave36-t4-graph-terminal/1'
VOTES = 'a8223f4bdf038228f0c908465673859220c0472468863edc6acd79363b3fb470'

RUNNER = r'''
import base64
from collections import Counter
import zlib
from sklearn.linear_model import LogisticRegression

ARMS = ('stock', 'graph_short', 'graph_long', 'graphs_agree', 'forward_agree', 'forward_plus_long',
        'one_forward_plus_long', 'source_held', 'source_held_no_forward', 'paired_real', 'paired_wrong')


def graph_rows(reference):
    mount = reference.split('/')[1]
    report = json.loads(find_file(mount, 'graph_terminal_report.json').read_bytes())
    if report['status'] != 'SCORED' or report['stock_sha256'] != REBASE_SHA or report['results']['all']['n'] != 391:
        raise ValueError(f'Unverified graph run: {reference}')
    raw = find_file(mount, 'graph_terminal_blind.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != report['frozen_sha256']:
        raise ValueError(f'Graph proposal file differs from {reference} receipt')
    rows = {(row['panel'], row['mid']): row for row in json.loads(raw)}
    if len(rows) != 391:
        raise ValueError(f'Unexpected graph evaluation roster: {reference}')
    return rows, report['checkpoint_sha256']


def candidate_position(slate, identity):
    return slate.index(identity) if identity in slate else 0


def merge(forward, short, long):
    rows = []
    for item in forward:
        panel, mid = item['panel'], item['mid']
        a, b = short[(panel, mid)], long[(panel, mid)]
        slate = a['slates']['stock']
        if (slate != b['slates']['stock'] or slate[:5] != item['prefix'] or a['eligible'] != b['eligible'] or
                a['guarded'] != b['guarded'] or a['guarded'] != item['guarded']):
            raise ValueError(f'Candidate or protection mismatch: {panel}/{mid}')
        sa, sb = (candidate_position(slate, record['slates']['graph'][0]) for record in (a, b))
        ice, gl, consensus = (candidate_position(slate, item['votes'][key]) for key in ('ice', 'glacier', 'forward_agree'))
        ma, mb = a['margins'], b['margins']
        supported = ma.get('graph') is not None and mb.get('graph') is not None and mb.get('v90') is not None
        paired = bool(a['paired'] and b['paired'] and supported)
        long_for_consensus = (mb['graph'][b['eligible'].index(consensus)]
                              if supported and consensus in b['eligible'] else 0.)
        picks = dict.fromkeys(ARMS, 0)
        picks.update(graph_short=sa, graph_long=sb, graphs_agree=sa if sa == sb else 0,
                     forward_agree=consensus, forward_plus_long=consensus if long_for_consensus > .04 else 0,
                     one_forward_plus_long=sb if sb and sb in (ice, gl) else 0)
        origin = 'enveda' if panel.startswith('e180') else panel
        rows.append(dict(panel=panel, mid=mid, source=origin, slate=slate, allowed=b['eligible'],
                         votes=(ice, gl), short=ma, long=mb, supported=supported, paired=paired, picks=picks))
    return rows


def bind(rows):
    compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
    truths = {p: bind_e180_truth(m, compact) for p, m in PANEL_MOUNTS.items() if p.startswith('e180')}
    truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
    for row in rows:
        truth, row['scaffold'] = truths[row['panel']][row['mid']]
        row['rank'] = row['slate'].index(truth) + 1 if truth in row['slate'] else 0


def features(row, view='real', keep_forward=True):
    allowed, a, b = row['allowed'], row['short'], row['long']
    if not row['supported'] or (view != 'real' and not row['paired']):
        return [], []
    ga, gb, v90 = (a['graph'], b['graph'], b['v90']) if view == 'real' else (
        a['paired_graph' if view == 'paired_real' else 'paired_wrong'],
        b['paired_graph' if view == 'paired_real' else 'paired_wrong'], b['paired_v90'])
    proposed, matrix = [], []
    for k, slot in enumerate(allowed[1:], 1):
        shortlist = [.75 * ga[k], .75 * gb[k], .75 * v90[k]]
        shortlist = np.clip(shortlist, -2.0, 2.0).tolist()
        nominees = ([float(slot == vote) for vote in row['votes']] if keep_forward else [])
        proposed.append(slot)
        matrix.append([*shortlist, 1. / (slot + 1), *nominees])
    return proposed, matrix


def fit(training, keep_forward):
    x, outcome, weights = [], [], []
    for row in training:
        slots, matrix = features(row, keep_forward=keep_forward)
        if not slots:
            continue
        x.extend(matrix)
        outcome.extend(1 if row['rank'] == slot + 1 else -1 if row['rank'] == 1 else 0 for slot in slots)
        weights.extend([1. / len(slots)] * len(slots))
    if len(set(outcome)) < 2 or not {-1, 1} <= set(outcome):
        return None, dict(cases=len(training), proposals=len(outcome), labels=dict(Counter(outcome)))
    model = LogisticRegression(C=.25, max_iter=1500)
    model.fit(x, outcome, sample_weight=weights)
    return model, dict(cases=len(training), proposals=len(outcome), labels=dict(Counter(outcome)),
                       classes=model.classes_.tolist(), coefficients=model.coef_.tolist(), intercept=model.intercept_.tolist())


def apply(row, model, view, keep_forward):
    slots, matrix = features(row, view, keep_forward)
    if model is None or not slots:
        return 0
    classes = model.classes_.tolist()
    prob = model.predict_proba(matrix)
    benefit = (prob[:, classes.index(1)] - prob[:, classes.index(-1)]) * (1. - 1. / (1. + np.asarray(slots)))
    high = int(benefit.argmax())
    return slots[high] if benefit[high] > 0. else 0


def crossfit(rows):
    reports = {}
    for source in dict.fromkeys(row['source'] for row in rows):
        held = [r for r in rows if r['source'] == source]
        deny = {r['scaffold'] for r in held}
        candidates = [r for r in rows if r['source'] != source and r['supported']]
        train = [r for r in candidates if r['scaffold'] not in deny]
        model, info = fit(train, True)
        baseline, base_info = fit(train, False)
        reports[source] = dict(held=len(held), discarded_scaffold_overlap=len(candidates) - len(train),
                               joint=info, without_forward=base_info)
        for row in held:
            row['picks'].update(source_held=apply(row, model, 'real', True),
                                source_held_no_forward=apply(row, baseline, 'real', False),
                                paired_real=apply(row, model, 'paired_real', True),
                                paired_wrong=apply(row, model, 'paired_wrong', True))
    return reports


def grade(rows):
    if not rows:
        return dict(n=0)
    initial = np.asarray([r['rank'] for r in rows])
    before = np.asarray([rr(rank) for rank in initial])
    groups = np.unique([r['scaffold'] for r in rows], return_inverse=True)[1]
    sizes = np.bincount(groups)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    den = sizes[draws].sum(axis=1)

    def interval(delta):
        weighted = np.bincount(groups, weights=delta)
        return np.quantile(weighted[draws].sum(axis=1) / den, [.025, .975]).tolist()

    results, differences = {}, {}
    for arm in ARMS:
        slot = np.asarray([r['picks'][arm] for r in rows])
        changed = slot > 0
        rank = np.where(changed & (initial == 1), slot + 1,
                        np.where(changed & (initial == slot + 1), 1, initial))
        values = np.asarray([rr(pos) for pos in rank])
        delta = values - before
        differences[arm] = delta
        results[arm] = dict(mrr25=float(values.mean()), delta=float(delta.mean()), ci95=interval(delta),
                            changed=int(changed.sum()), fixed=int(((initial != 1) & (rank == 1)).sum()),
                            broken=int(((initial == 1) & (rank != 1)).sum()))
    contrasts = {}
    for arm, base in (('paired_real', 'paired_wrong'), ('source_held', 'source_held_no_forward')):
        delta = differences[arm] - differences[base]
        contrasts[f'{arm}_vs_{base}'] = dict(delta=float(delta.mean()), ci95=interval(delta))
    return dict(n=len(rows), model_coverage=sum(r['supported'] for r in rows), paired=sum(r['paired'] for r in rows),
                arms=results, contrasts=contrasts)


staged = zlib.decompress(base64.b64decode(FORWARD))
if hashlib.sha256(staged).hexdigest() != FORWARD_SUBSET_SHA:
    raise ValueError('Forward nomination subset changed')
short, short_sha = graph_rows(SHORT)
long, long_sha = graph_rows(LONG)
rows = merge(json.loads(staged), short, long)
if len(rows) != 391:
    raise ValueError('Expected the same candidate roster for all three sources')
bind(rows)
fits = crossfit(rows)
snapshot = [{k: r[k] for k in ('panel', 'mid', 'picks', 'paired')} for r in rows]
payload = json.dumps(snapshot, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'graph_forward_crossfit_moves.json').write_bytes(payload)
subsets = dict(all=rows, enveda=[r for r in rows if r['source'] == 'enveda'],
               external=[r for r in rows if r['source'] != 'enveda'], paired=[r for r in rows if r['paired']])
report = dict(status='SCORED', competition_submission=False, stock_sha256=REBASE_SHA,
              checkpoints=dict(short=short_sha, long=long_sha), forward_source_sha256=VOTES,
              moves_sha256=hashlib.sha256(payload).hexdigest(), fits=fits,
              results={name: grade(section) for name, section in subsets.items()},
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'graph_forward_fusion_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[graph-forward-fusion] completed', json.dumps(report['results']['enveda']['arms']), flush=True)
'''


def build(out, votes):
    helpers, mounts, sources = panel_bundle()
    raw = votes.read_bytes()
    if hashlib.sha256(raw).hexdigest() != VOTES:
        raise ValueError('Need the pinned, label-free Wave-37 forward votes')
    compact = [dict(panel=r['panel'], mid=r['mid'], prefix=r['slate'][:5], votes=r['votes'], guarded=r['guarded'])
               for r in json.loads(raw)]
    staged = json.dumps(compact, separators=(',', ':'), allow_nan=False).encode()
    config = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, VOTES=VOTES, SHORT=SHORT, LONG=LONG, REBASE_SHA=REBASE_SHA,
                  FORWARD_SUBSET_SHA=hashlib.sha256(staged).hexdigest(),
                  FORWARD=base64.b64encode(zlib.compress(staged)).decode())
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    source = '\n'.join(f'{name} = {value!r}' for name, value in config.items()) + '\n' + preamble + RUNNER
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[*sources[1:], SHORT, LONG])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--votes', required=True, type=Path)
    args = parser.parse_args()
    build(args.out, args.votes)
