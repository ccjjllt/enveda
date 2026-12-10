"""Calibrate incumbent correctness separately from the best challenger."""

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


SLUG = 'enveda-075-wave70-listwise-incumbent-confidence'

RUNNER = r'''
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def head_features(rows, mode):
    values = []
    for row in rows:
        scores = np.asarray(row['scores'][mode])
        head = scores[:, 0]
        strongest = (scores[:, 1:] - head[:, None]).mean(axis=0).max()
        prior = [float(row['stock'][0] == row['votes'][method]) for method in VOTE_NAMES]
        values.append([head.mean(), head.min(), strongest, len(row['rivals']) - 1, *prior])
    return np.asarray(values)


def challenger_rows(rows, mode):
    return [row | dict(rivals=row['rivals'][1:], scores={mode: np.asarray(row['scores'][mode])[:, 1:]}) for row in rows]


def fit_heads(training, mode):
    features = head_features(training, mode)
    actual = [row['before'] == 1 for row in training]
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(C=0.1, max_iter=300).fit(scaler.transform(features), actual)
    challenger = fit_slate(challenger_rows([row for row in training if row['before'] != 1], mode), mode)
    return scaler, classifier, challenger


def factorized_rankings(rows, mode, base, separate):
    rankings = dict(own_incumbent=[], own_challenger=[])
    if not rows:
        return rankings, []
    scaler, classifier, challenger = separate
    head_p = classifier.predict_proba(scaler.transform(head_features(rows, mode)))[:, 1]
    base_probs = slate_probabilities(rows, mode, *base)
    conditional = slate_probabilities(challenger_rows(rows, mode), mode, *challenger)
    for row, p, phead, alternate in zip(rows, base_probs, head_p, conditional, strict=True):
        slots = np.asarray(row['rivals'][1:])
        odds = (1. - phead) * p[1:len(slots)+1] / max(1e-12, 1. - p[0])
        own = (1. - phead) * alternate[:len(slots)]
        scale = 1. - 1. / (slots + 1)
        for name, updated in (('own_incumbent', odds), ('own_challenger', own)):
            gain = (updated - phead) * scale
            best = int(gain.argmax())
            rankings[name].append((float(gain[best]), row['mid'], int(slots[best])))
    confidence = [(row['mid'], float(p), float(new)) for row, p, new in zip(rows, base_probs[:, 0], head_p, strict=True)]
    return {name: sorted(items, key=lambda x: (-x[0], x[1])) for name, items in rankings.items()}, confidence


def calibration(rows, predictions):
    if not predictions:
        return dict(n=0)
    truth = {row['mid']: row['before'] == 1 for row in rows}
    delta = np.asarray([[p - truth[mid], candidate - truth[mid]] for mid, p, candidate in predictions])
    before, after = np.square(delta).mean(axis=0)
    return dict(n=len(predictions), head_brier_base=float(before), head_brier_separate=float(after))


scores = load_pinned(FORWARD_MOUNT, 'native_forward_top5_blind.json', FORWARD_PIN)
votes = load_pinned(VOTES_MOUNT, 'top5_model_complement_blind.json', VOTES_PIN)
baseline = load_pinned(LISTWISE_MOUNT, 'native_forward_listwise_moves.json', LISTWISE_PIN)
by_key = {(row['panel'], row['mid']): row for row in votes}
if len(scores) != 391 or len(by_key) != 391:
    raise ValueError('Expected both sealed sources to cover the exact 391 cases')
for row in scores:
    ref = by_key[(row['panel'], row['mid'])]
    if row['stock'] != ref['slate']:
        raise ValueError('Normalized candidate slates differ')
    row.update(votes=ref['votes'], guarded=ref['guarded'])
bind(scores)
panels = {name: [row for row in scores if row['panel'] == name] for name in FOLDS}
panels['enveda'] = panels['e180121'] + panels['e18096']
if len({row['mid'] for row in panels['enveda']}) != 217:
    raise ValueError('Development queries must have distinct IDs')
plans, confidences = {}, {}
for evaluation, paired in (('standalone', False), ('paired', True)):
    mode = 'paired_real' if paired else 'real'
    plans[evaluation], confidences[evaluation] = {}, {}
    for panel, other_panels in FOLDS.items():
        held = panels[panel]
        blocked_id, blocked_scaffold = ({row[key] for row in held} for key in ('target','scaffold'))
        training = [row for p in other_panels for row in panels[p] if eligible(row, paired)
                    and row['target'] not in blocked_id and row['scaffold'] not in blocked_scaffold]
        queries = [row for row in held if eligible(row, paired)]
        base, factorized = fit_slate(training, mode), fit_heads(training, mode)
        base_ranking = rank_swaps(queries, mode, base, slate_features)
        ranking, details = factorized_rankings(queries, mode, base, factorized)
        budget = math.ceil(len(queries) * FRACTION)
        moves = dict(base=select(base_ranking, budget), base_positive=select(base_ranking, budget, True))
        if moves['base_positive'] != baseline[evaluation][panel]['slate_positive']:
            raise ValueError(f'Baseline decisions did not match {evaluation}/{panel}')
        moves.update({key: select(values, budget) for key, values in ranking.items()})
        moves.update({key + '_positive': select(values, budget, True) for key, values in ranking.items()})
        k = len(moves['own_challenger_positive'])
        moves['base_at_own_challenger_budget'] = select(base_ranking, k)
        if paired:
            wrong, _ = factorized_rankings(queries, 'wrong', base, factorized)
            moves.update(own_challenger_wrong=select(wrong['own_challenger'], budget),
                         own_challenger_wrong_at_positive_budget=select(wrong['own_challenger'], k))
        plans[evaluation][panel] = moves
        confidences[evaluation][panel] = details
    plan = plans[evaluation]
    plan['enveda'] = {key: plan['e180121'][key] | plan['e18096'][key] for key in plan['e180121']}

sealed = json.dumps(plans, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'listwise_incumbent_confidence_moves.json').write_bytes(sealed)
diagnostics = {name: {panel: calibration(panels[panel], values) for panel, values in splits.items()}
               for name, splits in confidences.items()}
comparisons = dict(incumbent_vs_base=('own_incumbent','base'), incumbent_positive_vs_base=('own_incumbent_positive','base_positive'),
                   challenger_vs_base=('own_challenger','base'), challenger_positive_vs_base=('own_challenger_positive','base_positive'),
                   challenger_positive_vs_equal_base=('own_challenger_positive','base_at_own_challenger_budget'))
paired_comparisons = comparisons | dict(challenger_real_vs_wrong=('own_challenger','own_challenger_wrong'),
                  challenger_positive_real_vs_wrong=('own_challenger_positive','own_challenger_wrong_at_positive_budget'))
results = {name: {panel: grade(panels[panel], moves, paired_comparisons if name == 'paired' else comparisons)
                  for panel, moves in plan.items()} for name, plan in plans.items()}
report = dict(status='SCORED', competition_submission=False, baseline_moves_sha256=LISTWISE_PIN,
              prediction_sha256=hashlib.sha256(sealed).hexdigest(), diagnostics=diagnostics,
              results=results, elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'listwise_incumbent_confidence_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('[listwise-incumbent]', json.dumps({key: value['enveda'] for key, value in results.items()}), flush=True)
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
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
