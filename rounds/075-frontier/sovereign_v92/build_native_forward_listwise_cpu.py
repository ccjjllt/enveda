"""Compare candidate-slate probabilities with direct swap-utility regression."""

import argparse
import json
from pathlib import Path

from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import pick_functions
from build_native_forward_residual_cpu import RUNNER as RESIDUAL
from build_native_forward_utility_cpu import FORWARD_PIN, FORWARD_SLUG, RUNNER as UTILITY, VOTES_PIN, VOTES_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave59-forward-listwise-utility'

RUNNER = r'''
from scipy.optimize import minimize
from scipy.special import logsumexp

OUTSIDE = 5
REGULARIZATION = 6.
FEATURE_NAMES = ('inverse_candidate_rank', *VOTE_NAMES, 'mean_entropy', 'min_entropy', 'outside_slate')


def slate_features(rows, mode):
    x = np.zeros((len(rows), OUTSIDE + 1, len(FEATURE_NAMES)), dtype=float)
    mask = np.zeros(x.shape[:2], dtype=bool)
    for j, row in enumerate(rows):
        slots = row['rivals']
        score = np.asarray(row['scores'][mode], dtype=float)
        priors = [[1. / (slot + 1), *[float(row['stock'][slot] == row['votes'][name])
                                    for name in VOTE_NAMES]] for slot in slots]
        x[j, :len(slots), :-1] = np.column_stack((priors, score.mean(axis=0), score.min(axis=0)))
        x[j, OUTSIDE, -1] = 1.
        mask[j, :len(slots)] = True
        mask[j, OUTSIDE] = True
    return x, mask


def fit_slate(rows, mode, encode=slate_features):
    x, mask = encode(rows, mode)
    labels = np.asarray([next((j for j, slot in enumerate(row['rivals']) if slot + 1 == row['before']), OUTSIDE)
                         for row in rows])
    idx = np.arange(len(rows))
    scale = x[mask].std(axis=0)
    scale[scale < 1e-8] = 1.
    x /= scale

    def objective(weights):
        logits = np.where(mask, x @ weights, -np.inf)
        normalizer = logsumexp(logits, axis=1)
        loss = (normalizer - logits[idx, labels]).sum() + REGULARIZATION * (weights @ weights) / 2
        probabilities = np.exp(logits - normalizer[:, None])
        probabilities[idx, labels] -= 1.
        gradient = np.einsum('ij,ijk->k', probabilities, x) + REGULARIZATION * weights
        return loss, gradient

    fit = minimize(objective, np.zeros(x.shape[-1]), jac=True, method='L-BFGS-B')
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f'Slate fit failed: {fit.message}')
    return scale, fit.x


def slate_probabilities(rows, mode, scale, weights, encode=slate_features):
    from scipy.special import logsumexp

    x, mask = encode(rows, mode)
    logits = np.where(mask, (x / scale) @ weights, -np.inf)
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def slate_gain(probability, slots):
    return (probability[1:len(slots) + 1] - probability[0]) * (1. - 1. / (slots + 1))


def proposals(rows, mode, ridge, slate):
    ridge_scale, reg = ridge
    probabilities = slate_probabilities(rows, mode, *slate)
    ranked = {'ridge': [], 'slate': []}
    for row, p in zip(rows, probabilities, strict=True):
        slots = np.asarray(row['rivals'][1:])
        ridge_gain = reg.predict(ridge_scale.transform(features(row, mode)))
        for name, gain in (('ridge', ridge_gain), ('slate', slate_gain(p, slots))):
            best = int(gain.argmax())
            ranked[name].append((float(gain[best]), row['mid'], int(slots[best])))
    return {name: sorted(items, key=lambda item: (-item[0], item[1])) for name, items in ranked.items()}


def select(ranking, budget, positive=False):
    return {mid: slot for score, mid, slot in ranking[:budget] if not positive or score > 0.}


def compare(rows, training, matched):
    mode = 'paired_real' if matched else 'real'
    ridge = learn(training, mode, False)
    slate = fit_slate(training, mode)
    real = proposals(rows, mode, ridge, slate)
    budget = math.ceil(len(rows) * FRACTION)
    moves = {name: select(ranks, budget) for name, ranks in real.items()}
    moves.update({f'{name}_positive': select(ranks, budget, True) for name, ranks in real.items()})
    positive_budget = len(moves['slate_positive'])
    moves['ridge_at_slate_positive_budget'] = select(real['ridge'], positive_budget)
    if matched:
        wrong = proposals(rows, 'wrong', ridge, slate)
        moves.update({f'{name}_wrong': select(ranks, budget) for name, ranks in wrong.items()})
        moves['slate_wrong_at_positive_budget'] = select(wrong['slate'], positive_budget)
    return moves


def contrasts(matched):
    result = dict(slate_vs_ridge=('slate', 'ridge'),
                  positive_slate_vs_equal_ridge=('slate_positive', 'ridge_at_slate_positive_budget'),
                  positive_slate_vs_fixed_slate=('slate_positive', 'slate'),
                  positive_ridge_vs_fixed_ridge=('ridge_positive', 'ridge'))
    if matched:
        result.update(slate_real_vs_wrong=('slate', 'slate_wrong'), ridge_real_vs_wrong=('ridge', 'ridge_wrong'),
                      positive_slate_real_vs_wrong=('slate_positive', 'slate_wrong_at_positive_budget'))
    return result


spectrum = load_pinned(FORWARD_MOUNT, 'native_forward_top5_blind.json', FORWARD_PIN)
votes = load_pinned(VOTES_MOUNT, 'top5_model_complement_blind.json', VOTES_PIN)
by_key = {(row['panel'], row['mid']): row for row in votes}
if len(spectrum) != 391 or len(by_key) != 391:
    raise ValueError('Both sealed inputs must cover the same 391 cases')
for row in spectrum:
    reference = by_key[(row['panel'], row['mid'])]
    if row['stock'] != reference['slate']:
        raise ValueError('Candidate slates differ across the sealed inputs')
    row.update(votes=reference['votes'], guarded=reference['guarded'])
bind(spectrum)
panels = {name: [row for row in spectrum if row['panel'] == name] for name in FOLDS}
panels['enveda'] = panels['e180121'] + panels['e18096']
if len({row['mid'] for row in panels['enveda']}) != 217:
    raise ValueError('Enveda fold molecule IDs must be distinct')
plans, fits = {}, {}
for evaluation, matched in (('standalone', False), ('paired', True)):
    plans[evaluation], fits[evaluation] = {}, {}
    for panel, train_panels in FOLDS.items():
        held = panels[panel]
        blocked_id = {row['target'] for row in held}
        blocked_scaffold = {row['scaffold'] for row in held}
        training = [row for other in train_panels for row in panels[other]
                    if eligible(row, matched) and row['target'] not in blocked_id
                    and row['scaffold'] not in blocked_scaffold]
        queries = [row for row in held if eligible(row, matched)]
        plans[evaluation][panel] = compare(queries, training, matched)
        fits[evaluation][panel] = dict(training=len(training), eligible=len(queries))
    plan = plans[evaluation]
    plan['enveda'] = {arm: plan['e180121'][arm] | plan['e18096'][arm] for arm in plan['e180121']}

sealed = json.dumps(plans, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'native_forward_listwise_moves.json').write_bytes(sealed)
results = {evaluation: {panel: grade(panels[panel], moves, contrasts(evaluation == 'paired'))
                        for panel, moves in plan.items()} for evaluation, plan in plans.items()}
training = [row for row in panels['enveda'] if eligible(row, False)]
scale, weights = fit_slate(training, 'real')
model = dict(feature_names=FEATURE_NAMES, scale=scale.tolist(), weights=weights.tolist(),
             alpha=REGULARIZATION, fraction=FRACTION, training_cases=len(training),
             forward_sha256=FORWARD_PIN, votes_sha256=VOTES_PIN)
payload = json.dumps(model, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'native_forward_listwise_model.json').write_bytes(payload)
report = dict(status='SCORED', competition_submission=False, forward_sha256=FORWARD_PIN, votes_sha256=VOTES_PIN,
              prediction_sha256=hashlib.sha256(sealed).hexdigest(), alpha_slate=REGULARIZATION, fraction=FRACTION,
              model_sha256=hashlib.sha256(payload).hexdigest(), fits=fits, results=results,
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'native_forward_listwise_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[forward-listwise]', json.dumps({name: value['enveda'] for name, value in results.items()}), flush=True)
'''


def build(out):
    helpers, mounts, sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, FORWARD_MOUNT=FORWARD_SLUG, VOTES_MOUNT=VOTES_SLUG,
                    FORWARD_PIN=FORWARD_PIN, VOTES_PIN=VOTES_PIN, VOTE_NAMES=('ice', 'glacier'))
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    utilities = UTILITY[UTILITY.index('from sklearn.linear_model'):UTILITY.index('\ndef load_pinned')]
    shared = '\n'.join((pick_functions(RESIDUAL, ('bind', 'position')), utilities,
                        pick_functions(UTILITY, ('load_pinned', 'features', 'eligible', 'learn', 'grade'))))
    source = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + shared + RUNNER
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[f'qingyu1232/{FORWARD_SLUG}/1', f'qingyu1232/{VOTES_SLUG}/1', *sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
