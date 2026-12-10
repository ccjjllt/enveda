"""Calibrate PubChem proposals against the existing ranked list before inserting."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from build_e217_paired_scan_cpu import pick_functions
from build_native_forward_listwise_cpu import RUNNER as LISTWISE
from build_pubchem_delta_blind_rank_cpu import SLUG as DELTA_SLUG


SLUG = 'enveda-075-wave86-pubchem-joint-insertion'
DELTA_PACKAGE_SHA = '1b6ccbb9200cdedfa1cf58421556959160fdc7a4aa7cd8ebe273f5af0e5ff6eb'
DELTA_BLIND_SHA = 'c0baeb677f3782f80226e2e1a5b0215c4221b9e7ddfe5a7113714c677d0340e2'

SCORING = r'''
from scipy.optimize import minimize
from scipy.special import logsumexp

OUTSIDE = 50
REGULARIZATION = 6.
FRACTION = .10


def aligned_scores(cases, scorer):
    prior_path = verify(find_file(DELTA_MOUNT, 'pubchem_delta_rank_blind.json'), DELTA_BLIND_SHA)
    prior = {(row['panel'], row['mid']): row for row in json.loads(prior_path.read_bytes())}
    if prior.keys() != cases.keys():
        raise ValueError('Wave-79 and Wave-86 use different frozen rosters')
    rows = []
    for (panel, mid), case in cases.items():
        old = case['base']
        reference = prior[panel, mid]
        if old != reference['base'] or len(old) != 25 or len(set(old)) != 25:
            raise ValueError(f'The frozen top-25 changed at {panel}/{mid}')
        literals = {key: record[0] for key, record in zip(old, case['base_literals'], strict=True) if record[0]}
        extra = {}
        for _, _, literal in sorted(case['candidates']['analog'], reverse=True):
            record = candidate_identity(literal)
            if record and record[0] not in old:
                extra.setdefault(record[0], literal)
        views = {}
        for view, spectra in case['spectra'].items():
            novel = reference['votes'][view]['analog'][:25]
            if not novel:
                continue
            if not spectra or set(novel) - extra.keys():
                raise ValueError(f'Could not reproduce the sealed analog proposals at {panel}/{mid}/{view}')
            requested = literals | {key: extra[key] for key in novel}
            scores = scorer.score_candidates(spectra, list(requested.values()))
            by_key = {key: float(score) for key, score in zip(requested, scores, strict=True) if math.isfinite(score)}
            if set(novel) - by_key.keys() or old[0] not in by_key:
                continue
            old_scores = [by_key.get(key) for key in old]
            anchor = np.asarray([score for score in old_scores if score is not None])
            lo, hi = np.quantile(anchor, [.25, .75])
            center = float(np.median(anchor))
            scale = max(float(hi - lo), .05)
            features = []
            for positions, is_old in ((old, True), (novel, False)):
                for index, key in enumerate(positions, 1):
                    score = by_key.get(key)
                    z = float(np.clip((score - center) / scale, -5., 5.)) if score is not None else 0.
                    features.append([1. / index if is_old else 0., 0. if is_old else 1. / index,
                                     z, float(score is None), float(not is_old), 0.])
            views[view] = dict(novel=novel, features=features)
        rows.append(dict(panel=panel, mid=mid, base=old, views=views))
    return rows


def encode(rows, mode):
    values = np.zeros((len(rows), OUTSIDE + 1, 6), dtype=float)
    mask = np.zeros(values.shape[:2], dtype=bool)
    for i, row in enumerate(rows):
        vectors = row['views'][mode]['features']
        values[i, :len(vectors)] = vectors
        values[i, OUTSIDE, -1] = 1.
        mask[i, :len(vectors)] = True
        mask[i, OUTSIDE] = True
    return values, mask


def ranked_actions(rows, view, fit, slots):
    ranked = []
    probabilities = slate_probabilities(rows, view, *fit, encode=encode)
    for row, p in zip(rows, probabilities, strict=True):
        novel = row['views'][view]['novel']
        novel_p = p[25:25 + len(novel)]
        choice = int(novel_p.argmax())
        costs = p[:25] * np.concatenate((1. / np.arange(1, 25) - 1. / np.arange(2, 26), [.04]))
        gain, slot = max((float(novel_p[choice] / slot - costs[slot - 1:].sum()), slot) for slot in slots)
        ranked.append((gain, row['mid'], novel[choice], slot))
    return sorted(ranked, key=lambda item: (-item[0], item[1]))


def actions(ranked, cap, positive=True):
    return {mid: (key, slot) for score, mid, key, slot in ranked[:cap] if score > 0. or not positive}


def compare(held, training, view, paired):
    fit = fit_slate(training, view, encode=encode)
    cap = math.ceil(len(held) * FRACTION)
    rows = {row['mid']: row for row in held}
    protected = actions(ranked_actions(held, view, fit, (2, 5)), cap)
    head = actions(ranked_actions(held, view, fit, (1, 2, 5)), cap)
    results = dict(protected=protected, head=head, same_rows_slot5={
        mid: (rows[mid]['views'][view]['novel'][0], 5) for mid in protected},
        fixed_slot5={mid: (row['views'][view]['novel'][0], 5) for mid, row in rows.items()})
    if paired:
        results['wrong_at_protected_budget'] = actions(ranked_actions(held, 'wrong', fit, (2, 5)), len(protected), False)
        results['wrong_at_head_budget'] = actions(ranked_actions(held, 'wrong', fit, (1, 2, 5)), len(head), False)
    return results, dict(training=len(training), eligible=len(held), new_truths=sum(
        row['before'] > 25 for row in training))


def grade(rows, plans):
    baseline = np.asarray([rr(row['base'], row['target']) for row in rows])
    _, ids = np.unique([row['scaffold'] or row['target'] for row in rows], return_inverse=True)
    sizes = np.bincount(ids)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    counts = sizes[draws].sum(axis=1)

    def metric(delta):
        sums = np.bincount(ids, weights=delta)
        return dict(delta=float(delta.mean()), ci95=np.quantile(sums[draws].sum(axis=1) / counts, [.025, .975]).tolist())

    deltas, report = {}, {}
    for arm, by_mid in plans.items():
        changed = []
        recovered = 0
        for row in rows:
            order, target = row['base'], row['target']
            if row['mid'] in by_mid:
                key, position = by_mid[row['mid']]
                order = (order[:position - 1] + [key] + order[position - 1:])[:25]
                recovered += key == target
            changed.append(rr(order, target))
        deltas[arm] = delta = np.asarray(changed) - baseline
        report[arm] = dict(**metric(delta), applied=len(by_mid), recovered=recovered,
                           improved=int((delta > 0).sum()), harmed=int((delta < 0).sum()))
    report['protected_vs_same_rows_slot5'] = metric(deltas['protected'] - deltas['same_rows_slot5'])
    if 'wrong_at_protected_budget' in deltas:
        report['protected_vs_wrong'] = metric(deltas['protected'] - deltas['wrong_at_protected_budget'])
        report['head_vs_wrong'] = metric(deltas['head'] - deltas['wrong_at_head_budget'])
    return dict(n=len(rows), baseline=float(baseline.mean()), results=report)
'''

EVAL = r'''
sealed = json.dumps(rows, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'pubchem_joint_features.json').write_bytes(sealed)
features_pin = hashlib.sha256(sealed).hexdigest()
print('[pubchem-joint] sealed candidate scores', len(rows), features_pin, flush=True)
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truth = {panel: labels(mount, compact)[0] for panel, mount in PANELS.items()}
for row in rows:
    key, _, scaffold = truth[row['panel']][row['mid']]
    row.update(target=key, scaffold=scaffold)
panels = {panel: [row for row in rows if row['panel'] == panel] for panel in PANELS}
moves, fits, results = {}, {}, {}
for mode, paired in (('standalone', False), ('paired', True)):
    view = 'paired' if paired else 'real'
    panel_moves = moves[mode] = {}
    panel_fits = fits[mode] = {}
    for panel, held in panels.items():
        blocked = {r['target'] for r in held}
        scaffolds = {r['scaffold'] for r in held if r['scaffold']}
        queries = [r for r in held if view in r['views'] and (not paired or 'wrong' in r['views'])]
        training = []
        for row in rows:
            if (row['panel'] == panel or row['target'] in blocked or row['scaffold'] in scaffolds
                    or view not in row['views'] or (paired and 'wrong' not in row['views'])):
                continue
            keys = row['base'] + row['views'][view]['novel']
            before = keys.index(row['target']) + 1 if row['target'] in keys else 0
            training.append(dict(row, rivals=list(range(len(keys))), before=before))
        panel_moves[panel], panel_fits[panel] = compare(queries, training, view, paired)
    enveda = {arm: panel_moves['e180121'][arm] | panel_moves['e18096'][arm] for arm in panel_moves['e180121']}
    results[mode] = {panel: grade(panels[panel], plan) for panel, plan in panel_moves.items()}
    panel_moves['enveda'] = enveda
    results[mode]['enveda'] = grade(rows, enveda)

sealed_moves = json.dumps(moves, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'pubchem_joint_moves.json').write_bytes(sealed_moves)
report = dict(status='SCORED', competition_submission=False, features_sha256=features_pin,
              decisions_sha256=hashlib.sha256(sealed_moves).hexdigest(), prior_sha256=DELTA_BLIND_SHA,
              fits=fits, grades=results, elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'pubchem_joint_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[pubchem-joint] complete', json.dumps({view: grade['enveda'] for view, grade in results.items()}), flush=True)
'''


def build(delta, out):
    raw = (delta / 'run.py').read_bytes()
    if sha256(raw).hexdigest() != DELTA_PACKAGE_SHA:
        raise ValueError('Expected the exact Wave-79 blind package')
    lines = raw.decode().split('\nsealed = json.dumps(rows,sort_keys=True', 1)[0]
    anchor = "            forms = list(dict.fromkeys(f for text, f in matches if text and f))[:3]"
    if lines.count(anchor) != 1:
        raise ValueError('Expected the original Wave-79 formula selector')
    lines = lines.replace(anchor, "            base_literals = resolve(old, (stock[mid], before[mid], (extra.get(mid) or {}).get('smiles', ())))\n" + anchor)
    lines = lines.replace('dict(base=old, center=centers.get(mid)', 'dict(base=old, base_literals=base_literals, center=centers.get(mid)')
    lines = lines.replace('rows = rank_cases(cases, scorer)', 'rows = aligned_scores(cases, scorer)')
    model = pick_functions(LISTWISE, ('fit_slate', 'slate_probabilities')).replace('encode=slate_features', 'encode=encode')
    intake = lines.index("\nasset = find_file(ASSET_SLUG, 'pubchem_bulk_assets.json')")
    settings = f'DELTA_MOUNT = {DELTA_SLUG!r}\nDELTA_BLIND_SHA = {DELTA_BLIND_SHA!r}\n'
    code = '\n'.join((settings, lines[:intake], SCORING, model, lines[intake:], EVAL))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = json.loads((delta / 'kernel-metadata.json').read_bytes())
    metadata.update(id=f'qingyu1232/{SLUG}', title=SLUG)
    metadata['kernel_sources'].append(f'qingyu1232/{DELTA_SLUG}/1')
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delta', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    build(**vars(parser.parse_args()))
