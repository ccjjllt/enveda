"""Calibrate the utility of native spectrum swaps on disjoint Enveda panels."""

import argparse
import json
from pathlib import Path

from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import pick_functions
from build_native_forward_residual_cpu import RUNNER as RESIDUAL
from build_native_forward_top5_cpu import SLUG as FORWARD_SLUG
from build_top5_complement_cpu import SLUG as VOTES_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE

SLUG = 'enveda-075-wave51-native-forward-utility'
DEPLOYABLE_SLUG = 'enveda-075-wave55-forward-utility-live-features'
FORWARD_PIN = '68968f5885c321f5c94f904fe7834b83eb1d44819ab0dbd07fba76364a6f1a57'
VOTES_PIN = 'a8223f4bdf038228f0c908465673859220c0472468863edc6acd79363b3fb470'

RUNNER = r'''
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

FRACTION = .10
ALPHA = 12.
ARMS = ('raw', 'prior', 'joint', 'wrong_raw', 'wrong_joint')
FOLDS = {'e180121': ('e18096',), 'e18096': ('e180121',),
         'mb110': ('e180121', 'e18096'), 'pluskal64': ('e180121', 'e18096')}


def load_pinned(mount, filename, pin):
    payload = find_file(mount, filename).read_bytes()
    if hashlib.sha256(payload).hexdigest() != pin:
        raise ValueError(f'Sealed input changed: {filename}')
    return json.loads(payload)


def features(row, mode, prior_only=False):
    slots = row['rivals'][1:]
    slate = row['stock']
    prior = np.asarray([[1. / (slot + 1), *[float(slate[slot] == row['votes'][name])
                                           for name in VOTE_NAMES]] for slot in slots])
    if prior_only:
        return prior
    scans = np.asarray(row['scores'][mode], dtype=float)
    gaps = scans[:, 1:] - scans[:, [0]]
    return np.column_stack((prior, gaps.mean(axis=0), gaps.min(axis=0), scans[:, 1:].mean(axis=0)))


def eligible(row, matched):
    scores, slots = row['scores'], row['rivals']
    if not scores['real'] or (matched and not scores['wrong']):
        return False
    modes = ('paired_real', 'wrong') if matched else ('real',)
    for mode in modes:
        scans = np.asarray(scores[mode], dtype=float)
        expected = (len(scores[mode]), len(slots))
        if row['guarded'] or len(slots) < 2 or slots[0] != 0 or scans.shape != expected or not np.isfinite(scans).all():
            raise ValueError(f"Unexpected candidate or spectrum coordinates: {row['panel']}/{row['mid']}")
    if matched and len(scores['paired_real']) != len(scores['wrong']):
        raise ValueError('Real and wrong spectra must share the same acquisition conditions')
    return True


def learn(rows, mode, prior_only):
    matrices, labels, weights = [], [], []
    for row in rows:
        slots = row['rivals'][1:]
        matrices.append(features(row, mode, prior_only))
        values = [1. - 1. / (slot + 1) for slot in slots]
        labels.extend(-gain if row['before'] == 1 else gain if row['before'] == slot + 1 else 0.
                      for slot, gain in zip(slots, values, strict=True))
        weights.extend([1. / len(slots)] * len(slots))
    x = np.vstack(matrices)
    scaler = StandardScaler().fit(x, sample_weight=weights)
    model = Ridge(alpha=ALPHA).fit(scaler.transform(x), labels, sample_weight=weights)
    return scaler, model


def export_model(rows):
    training = [r for r in rows if r['panel'].startswith('e180') and eligible(r, False)]
    scaler, model = learn(training, 'real', False)
    bundle = dict(feature_names=['inverse_candidate_rank', *VOTE_NAMES, 'mean_entropy_gap', 'min_entropy_gap',
                                 'mean_challenger_entropy'], mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                  weights=model.coef_.tolist(), intercept=float(model.intercept_), alpha=ALPHA, fraction=FRACTION,
                  training_cases=len(training), source_sha256=FORWARD_PIN, votes_sha256=VOTES_PIN)
    data = json.dumps(bundle, separators=(',', ':'), allow_nan=False).encode()
    (OUT / 'native_forward_utility_model.json').write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def seal_proposals(rows, training, matched):
    real_mode = 'paired_real' if matched else 'real'
    prior_scale, prior = learn(training, real_mode, True)
    joint_scale, joint = learn(training, real_mode, False)
    arms = ARMS if matched else ARMS[:3]
    ranked = {arm: [] for arm in arms}
    for row in rows:
        real, rivals = np.asarray(row['scores'][real_mode]), row['rivals']
        values = dict(raw=(real[:, 1:] - real[:, [0]]).mean(axis=0),
                      prior=prior.predict(prior_scale.transform(features(row, real_mode, True))),
                      joint=joint.predict(joint_scale.transform(features(row, real_mode))))
        if matched:
            wrong = np.asarray(row['scores']['wrong'])
            values['wrong_raw'] = (wrong[:, 1:] - wrong[:, [0]]).mean(axis=0)
            values['wrong_joint'] = joint.predict(joint_scale.transform(features(row, 'wrong')))
        for arm, scores in values.items():
            best = int(scores.argmax())
            ranked[arm].append((float(scores[best]), row['mid'], rivals[best + 1]))
    budget = math.ceil(len(rows) * FRACTION)
    return {arm: {mid: pos for _, mid, pos in sorted(proposals, key=lambda item: (-item[0], item[1]))[:budget]}
            for arm, proposals in ranked.items()}


def grade(rows, decisions, contrasts=None):
    _, groups = np.unique([row['scaffold'] for row in rows], return_inverse=True)
    sizes = np.bincount(groups)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    denom = sizes[draws].sum(axis=1)

    def metric(delta):
        totals = np.bincount(groups, weights=delta)
        return dict(delta=float(delta.mean()), ci95=np.quantile(totals[draws].sum(axis=1) / denom, [.025, .975]).tolist())

    arms, deltas = {}, {}
    before = np.asarray([row['before'] for row in rows])
    for arm, proposal in decisions.items():
        positions = np.asarray([proposal.get(row['mid'], 0) for row in rows])
        changed = positions > 0
        fixed = changed & (before == positions + 1)
        broken = changed & (before == 1)
        delta = (fixed.astype(float) - broken) * (1. - 1. / (positions + 1))
        deltas[arm] = delta
        arms[arm] = dict(**metric(delta), swaps=int(changed.sum()), fixed=int(fixed.sum()), broken=int(broken.sum()))
    if contrasts is None:
        controls = ('raw', 'prior', 'wrong_joint') if 'wrong_joint' in deltas else ('raw', 'prior')
        contrasts = {arm: ('joint', arm) for arm in controls}
    return dict(n=len(rows), arms=arms, joint_gaps={name: metric(deltas[a] - deltas[b])
                                                    for name, (a, b) in contrasts.items()})


spectrum = load_pinned(FORWARD_MOUNT, 'native_forward_top5_blind.json', FORWARD_PIN)
votes = load_pinned(VOTES_MOUNT, 'top5_model_complement_blind.json', VOTES_PIN)
by_key = {(item['panel'], item['mid']): item for item in votes}
if len(spectrum) != 391 or len(by_key) != 391:
    raise ValueError('Expected both sealed files to cover the same 391 cases')
for row in spectrum:
    item = by_key[(row['panel'], row['mid'])]
    if row['stock'] != item['slate']:
        raise ValueError('The forward model and prior votes use different slates')
    row.update(votes=item['votes'], guarded=item['guarded'])
bind(spectrum)
panels = {panel: [row for row in spectrum if row['panel'] == panel] for panel in FOLDS}
predictions, fits = {}, {}
for name, matched in (('standalone', False), ('paired', True)):
    predictions[name], fits[name] = {}, {}
    for panel, train_panels in FOLDS.items():
        held = panels[panel]
        blocked_id = {row['target'] for row in held}
        blocked_scaffold = {row['scaffold'] for row in held}
        available = [row for other in train_panels for row in panels[other] if eligible(row, matched)]
        train = [row for row in available if row['target'] not in blocked_id and row['scaffold'] not in blocked_scaffold]
        queries = [row for row in held if eligible(row, matched)]
        if not train:
            raise ValueError(f'No scaffold-disjoint training examples for {panel}')
        fits[name][panel] = dict(train_panels=train_panels, train=len(train), omitted_overlap=len(available)-len(train),
                                 eligible=len(queries), budget=math.ceil(FRACTION*len(queries)))
        predictions[name][panel] = seal_proposals(queries, train, matched)

sealed = json.dumps(predictions, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'native_forward_utility_moves.json').write_bytes(sealed)
results = {name: {panel: grade(panels[panel], decisions) for panel, decisions in plan.items()}
           for name, plan in predictions.items()}
extra = {}
if DEPLOYABLE:
    enveda = [row for row in spectrum if row['panel'].startswith('e180')]
    if len({row['mid'] for row in enveda}) != 217:
        raise ValueError('Enveda calibration panels must have distinct molecule IDs')
    for name, plan in predictions.items():
        combined = {arm: plan['e180121'][arm] | plan['e18096'][arm] for arm in plan['e180121']}
        results[name]['enveda'] = grade(enveda, combined)
    extra = dict(vote_names=VOTE_NAMES, model_sha256=export_model(spectrum))
report = dict(status='SCORED', competition_submission=False, forward_sha256=FORWARD_PIN, votes_sha256=VOTES_PIN,
              prediction_sha256=hashlib.sha256(sealed).hexdigest(), alpha=ALPHA, fraction=FRACTION, fits=fits,
              results=results, elapsed_s=round(time.monotonic() - START, 3), **extra)
(OUT / 'native_forward_utility_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[native-forward-utility]', json.dumps(report['results']['standalone']), flush=True)
'''


def build(out, deployable=False):
    helpers, mounts, sources = panel_bundle()
    slug = DEPLOYABLE_SLUG if deployable else SLUG
    vote_names = ('ice', 'glacier') if deployable else ('ice', 'glacier', 'exp355_head')
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, FORWARD_MOUNT=FORWARD_SLUG, VOTES_MOUNT=VOTES_SLUG,
                    FORWARD_PIN=FORWARD_PIN, VOTES_PIN=VOTES_PIN, DEPLOYABLE=deployable, VOTE_NAMES=vote_names)
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    shared = pick_functions(RESIDUAL, ('bind', 'position'))
    source = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + shared + RUNNER
    compile(source, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'qingyu1232/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[f'qingyu1232/{FORWARD_SLUG}/1', f'qingyu1232/{VOTES_SLUG}/1', *sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--deployable', action='store_true')
    args = parser.parse_args()
    build(args.out, args.deployable)
