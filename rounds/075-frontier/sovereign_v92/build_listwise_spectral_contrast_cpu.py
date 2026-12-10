"""Calibrate candidate probabilities with matched wrong spectra during fitting."""

import argparse
import json
from pathlib import Path

from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import pick_functions
from build_listwise_energy_cpu import LISTWISE_PIN, RUNNER as ENERGY
from build_native_forward_listwise_cpu import RUNNER as SLATE, SLUG as LISTWISE_SLUG
from build_native_forward_residual_cpu import RUNNER as RESIDUAL
from build_native_forward_utility_cpu import FORWARD_PIN, FORWARD_SLUG, RUNNER as UTILITY, VOTES_PIN, VOTES_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave67-listwise-spectral-contrast'

RUNNER = r'''
from collections import Counter
from scipy.special import expit

PAIR_WEIGHT = .5


def paired_features(rows):
    pairs, labels = [], []
    for row in rows:
        slots = row['rivals']
        target = row['before'] - 1
        if target in slots and eligible(row, True):
            pairs.append(row)
            labels.append(slots.index(target))
    if not pairs:
        raise ValueError('No matched target-in-slate contrasts in the training fold')
    actual, mask = slate_features(pairs, 'paired_real')
    wrong, _ = slate_features(pairs, 'wrong')
    mask[:, OUTSIDE] = False
    difference = actual - wrong
    idx = np.arange(len(pairs))
    target = difference[idx, labels]
    others = (difference.sum(axis=1) - target) / (mask.sum(axis=1, keepdims=True) - 1)
    return target - others


def fit_contrast(rows, mode):
    x, mask = slate_features(rows, mode)
    labels = np.asarray([next((j for j, slot in enumerate(row['rivals']) if slot + 1 == row['before']), OUTSIDE)
                         for row in rows])
    idx = np.arange(len(rows))
    scale = x[mask].std(axis=0)
    scale[scale < 1e-8] = 1.
    x /= scale
    contrasts = paired_features(rows) / scale

    def objective(weights):
        logits = np.where(mask, x @ weights, -np.inf)
        total = logsumexp(logits, axis=1)
        margin = contrasts @ weights
        loss = (total - logits[idx, labels]).sum() + REGULARIZATION * (weights @ weights) / 2
        loss += PAIR_WEIGHT * np.logaddexp(0., -margin).sum()
        probabilities = np.exp(logits - total[:, None])
        probabilities[idx, labels] -= 1.
        grad = np.einsum('ij,ijk->k', probabilities, x) + REGULARIZATION * weights
        grad -= PAIR_WEIGHT * (expit(-margin) @ contrasts)
        return loss, grad

    fit = minimize(objective, np.zeros(x.shape[-1]), jac=True, method='L-BFGS-B')
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f'Contrast fit failed: {fit.message}')
    return (scale, fit.x), len(contrasts)


def headroom(rows, ranking, selected):
    known = {mid: (score, slot) for score, mid, slot in ranking}
    counts, caps = Counter(), Counter()
    for row in rows:
        before, mid = row['before'], row['mid']
        if not 2 <= before <= 5 or row['target'] not in row['same_formula']:
            continue
        if row['guarded']:
            reason = 'protected'
        elif mid not in known:
            reason = 'no_supported_native_spectrum'
        else:
            score, slot = known[mid]
            if slot != before - 1:
                reason = 'different_challenger'
            elif score <= 0.:
                reason = 'correct_candidate_but_nonpositive'
            elif mid not in selected:
                reason = 'outside_swap_budget'
            else:
                reason = 'correct_swap'
        counts[reason] += 1
        caps[reason] += 1. - 1. / before
    return dict(cases=dict(counts), ideal_delta={key: value / len(rows) for key, value in caps.items()})


rows = load_pinned(FORWARD_MOUNT, 'native_forward_top5_blind.json', FORWARD_PIN)
votes = load_pinned(VOTES_MOUNT, 'top5_model_complement_blind.json', VOTES_PIN)
baseline = load_pinned(LISTWISE_MOUNT, 'native_forward_listwise_moves.json', LISTWISE_PIN)
by_key = {(row['panel'], row['mid']): row for row in votes}
if len(rows) != 391 or len(by_key) != 391:
    raise ValueError('Expected the same 391 sealed cases for both native score sources')
for row in rows:
    key = row['panel'], row['mid']
    prior = by_key[key]
    if row['stock'] != prior['slate']:
        raise ValueError(f'Sealed candidate order changed: {key}')
    row.update(votes=prior['votes'], guarded=prior['guarded'], same_formula=prior['eligible'])
bind(rows)
panels = {panel: [row for row in rows if row['panel'] == panel] for panel in FOLDS}
panels['enveda'] = panels['e180121'] + panels['e18096']
if len({row['mid'] for row in panels['enveda']}) != 217:
    raise ValueError('Expected distinct Enveda development queries')
plans, fits, attribution = {}, {}, {}
for evaluation, paired in (('standalone', False), ('paired', True)):
    mode = 'paired_real' if paired else 'real'
    plans[evaluation], fits[evaluation], attribution[evaluation] = {}, {}, {}
    for panel, training_panels in FOLDS.items():
        held = panels[panel]
        blocked_id, blocked_scaffold = ({row[key] for row in held} for key in ('target', 'scaffold'))
        training = [row for p in training_panels for row in panels[p] if eligible(row, paired)
                    and row['target'] not in blocked_id and row['scaffold'] not in blocked_scaffold]
        queries = [row for row in held if eligible(row, paired)]
        base = fit_slate(training, mode)
        adapted, pair_count = fit_contrast(training, mode)
        base_ranking = rank_swaps(queries, mode, base, slate_features)
        corrected = rank_swaps(queries, mode, adapted, slate_features)
        budget = math.ceil(len(queries) * FRACTION)
        base_positive = select(base_ranking, budget, True)
        if base_positive != baseline[evaluation][panel]['slate_positive']:
            raise ValueError(f'Baseline did not reproduce the sealed {evaluation} decisions for {panel}')
        contrast_positive = select(corrected, budget, True)
        used = len(contrast_positive)
        moves = dict(base=select(base_ranking, budget), contrast=select(corrected, budget), base_positive=base_positive,
                     contrast_positive=contrast_positive, base_at_contrast_budget=select(base_ranking, used))
        if paired:
            wrong = rank_swaps(queries, 'wrong', adapted, slate_features)
            moves.update(contrast_wrong=select(wrong, budget), contrast_wrong_at_positive_budget=select(wrong, used))
        plans[evaluation][panel] = moves
        fits[evaluation][panel] = dict(training=len(training), positive_pair_training=pair_count, queries=len(queries))
        attribution[evaluation][panel] = dict(base=headroom(held, base_ranking, base_positive),
                                               contrast=headroom(held, corrected, contrast_positive))
    plan = plans[evaluation]
    plan['enveda'] = {arm: plan['e180121'][arm] | plan['e18096'][arm] for arm in plan['e180121']}

sealed = json.dumps(plans, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'listwise_spectral_contrast_moves.json').write_bytes(sealed)
contrasts = dict(contrast_vs_base=('contrast','base'), positive_vs_base=('contrast_positive','base_positive'),
                 positive_vs_equal_base=('contrast_positive','base_at_contrast_budget'))
paired_contrasts = contrasts | dict(contrast_real_vs_wrong=('contrast','contrast_wrong'),
                                    positive_real_vs_wrong=('contrast_positive','contrast_wrong_at_positive_budget'))
results = {name: {panel: grade(panels[panel], moves, paired_contrasts if name == 'paired' else contrasts)
                  for panel, moves in plan.items()} for name, plan in plans.items()}
report = dict(status='SCORED', competition_submission=False, baseline_moves_sha256=LISTWISE_PIN,
              prediction_sha256=hashlib.sha256(sealed).hexdigest(), pair_weight=PAIR_WEIGHT,
              fits=fits, attribution=attribution, results=results, elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'listwise_spectral_contrast_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('[listwise-spectral-contrast]', json.dumps({name: value['enveda'] for name, value in results.items()}), flush=True)
'''


def build(out):
    helpers, mounts, sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, FORWARD_MOUNT=FORWARD_SLUG, VOTES_MOUNT=VOTES_SLUG,
                    FORWARD_PIN=FORWARD_PIN, VOTES_PIN=VOTES_PIN, VOTE_NAMES=('ice', 'glacier'),
                    LISTWISE_MOUNT=LISTWISE_SLUG, LISTWISE_PIN=LISTWISE_PIN)
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    utility = UTILITY[UTILITY.index('FRACTION ='):UTILITY.index('\ndef load_pinned')]
    slate = SLATE[:SLATE.index('\ndef slate_features')]
    shared = '\n'.join((pick_functions(RESIDUAL, ('bind', 'position')), utility, slate,
                        pick_functions(UTILITY, ('load_pinned', 'eligible', 'grade')),
                        pick_functions(SLATE, ('slate_features', 'fit_slate', 'slate_probabilities', 'slate_gain', 'select')),
                        pick_functions(ENERGY, ('rank_swaps',))))
    header = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    code = '\n'.join((header, preamble, shared, RUNNER))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[f'qingyu1232/{FORWARD_SLUG}/1', f'qingyu1232/{VOTES_SLUG}/1',
                                    f'qingyu1232/{LISTWISE_SLUG}/2', *sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
