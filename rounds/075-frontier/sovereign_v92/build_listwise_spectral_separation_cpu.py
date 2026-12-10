"""Measure whether prediction-to-prediction similarity improves isomer reranking."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from build_e217_paired_scan_cpu import pick_functions
from build_listwise_energy_cpu import LISTWISE_PIN, RUNNER as ENERGY
from build_native_forward_listwise_cpu import RUNNER as SLATE, SLUG as LISTWISE_SLUG
from build_native_forward_residual_cpu import RUNNER as RESIDUAL
from build_native_forward_utility_cpu import FORWARD_PIN, FORWARD_SLUG, RUNNER as UTILITY, VOTES_PIN, VOTES_SLUG


SLUG = 'enveda-075-wave76-listwise-spectral-separation'
FORWARD_PACKAGE_SHA = 'e9a00586380a5417d0f5d68695b2ce137693ec4e12b6bb0ca18ef6653224559e'

RUNNER = r'''
from itertools import combinations
from hashlib import file_digest


def separation_scores(job, predicted):
    panel, mid, slate, rivals, conditions, instrument = job
    original = {view: [] for view in VIEWS}
    contrasts = {view: [] for view in ('real', 'paired_real', 'wrong')}
    for entry in conditions:
        scored, = score_jobs([(panel, mid, slate, rivals, [entry], instrument)], predicted)
        scores = scored['scores']
        if not scores['real']:
            continue
        scan, _, keys = entry
        n = len(keys)
        matrix = np.ones((n, n))
        for a, b in combinations(range(n), 2):
            similarity = entropy_similarity(predicted[keys[a]], predicted[keys[b]], scan[2])
            if similarity is None:
                raise ValueError('A predicted candidate with a valid query match has no usable peaks')
            matrix[a, b] = matrix[b, a] = similarity
        denom = np.sqrt(np.maximum(1. - matrix, .05))
        for view, values in scores.items():
            original[view].extend(values)
            if view in contrasts and values:
                x, = np.asarray(values, dtype=float)
                margins = (x[:, None] - x[None, :]) / denom
                contrasts[view].append((margins.sum(axis=1) / (n - 1)).tolist())
    return original, contrasts


def separation_features(rows, mode):
    x, mask = slate_features(rows, mode)
    extra = np.zeros(mask.shape)
    for i, row in enumerate(rows):
        values = np.asarray(row['separation'][mode], dtype=float)
        if values.shape != (len(row['scores'][mode]), len(row['rivals'])) or not np.isfinite(values).all():
            raise ValueError('The calibrated contrast and frozen scores are misaligned')
        extra[i, :len(row['rivals'])] = values.mean(axis=0)
    return np.concatenate((x, extra[..., None]), axis=-1), mask


def compare(rows, training, paired):
    view = 'paired_real' if paired else 'real'
    baseline = fit_slate(training, view)
    expanded = fit_slate(training, view, encode=separation_features)
    base_moves = rank_swaps(rows, view, baseline, slate_features)
    real_moves = rank_swaps(rows, view, expanded, separation_features)
    cap = math.ceil(len(rows) * FRACTION)
    plans = dict(base=select(base_moves, cap), base_positive=select(base_moves, cap, True),
                 separation=select(real_moves, cap), separation_positive=select(real_moves, cap, True))
    used = len(plans['separation_positive'])
    plans['base_at_separation_budget'] = select(base_moves, used)
    if paired:
        # Replace only the added spectral contrast and keep Wave-59's true-spectrum evidence.
        control = [dict(row, separation=row['separation'] | {view: row['separation']['wrong']}) for row in rows]
        wrong_moves = rank_swaps(control, view, expanded, separation_features)
        plans.update(separation_wrong=select(wrong_moves, cap), separation_wrong_at_real_budget=select(wrong_moves, used))
    return plans


archive = read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)
jobs, requests = freeze_inputs(archive)
frozen = load_pinned(FORWARD_MOUNT, 'native_forward_top5_blind.json', FORWARD_PIN)
baseline = load_pinned(LISTWISE_MOUNT, 'native_forward_listwise_moves.json', LISTWISE_PIN)
vote_rows = load_pinned(VOTES_MOUNT, 'top5_model_complement_blind.json', VOTES_PIN)
references = {(row['panel'], row['mid']): row for row in frozen}
votes = {(row['panel'], row['mid']): row for row in vote_rows}
if references.keys() != votes.keys() or len(references) != len(jobs) or len(jobs) != 391 or len(requests) != 2102:
    raise ValueError('Expected the exact Wave-33 acquisition and candidate roster')
predicted, runtime = author_spectra(INPUT, requests)
differences = []
for job in jobs:
    panel, mid, slate, rivals, _, _ = job
    row, prior = references[panel, mid], votes[panel, mid]
    if row['stock'] != slate or prior['slate'] != slate or row['rivals'] != rivals:
        raise ValueError(f'Frozen candidate alignment changed for {panel}/{mid}')
    original, separation = separation_scores(job, predicted)
    for view, observed in original.items():
        logged = np.asarray(row['scores'][view], dtype=float)
        current = np.asarray(observed, dtype=float)
        if logged.shape != current.shape or not np.allclose(logged, current, atol=1e-5, rtol=0):
            raise ValueError(f'Forward measures changed for {panel}/{mid}/{view}')
        if logged.size:
            differences.append(float(np.max(np.abs(logged - current))))
    row.update(votes=prior['votes'], guarded=prior['guarded'], separation=separation)
geometry = [dict(panel=row['panel'], mid=row['mid'], separation=row['separation']) for row in frozen]
raw = json.dumps(geometry, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'listwise_spectral_separation_blind.json').write_bytes(raw)
print('[spectral-separation] sealed', hashlib.sha256(raw).hexdigest(), flush=True)

bind(frozen)
panels = {name: [row for row in frozen if row['panel'] == name] for name in FOLDS}
panels['enveda'] = panels['e180121'] + panels['e18096']
plans = {}
for evaluation, paired in (('standalone', False), ('paired', True)):
    plan = plans[evaluation] = {}
    for panel, sources in FOLDS.items():
        held = panels[panel]
        blocked_id, blocked_scaffold = ({row[key] for row in held} for key in ('target', 'scaffold'))
        training = [row for name in sources for row in panels[name] if eligible(row, paired)
                    and row['target'] not in blocked_id and row['scaffold'] not in blocked_scaffold]
        queries = [row for row in held if eligible(row, paired)]
        plan[panel] = compare(queries, training, paired)
        if plan[panel]['base_positive'] != baseline[evaluation][panel]['slate_positive']:
            raise ValueError(f'Wave-59 base choices did not reproduce for {evaluation}/{panel}')
    plan['enveda'] = {arm: plan['e180121'][arm] | plan['e18096'][arm] for arm in plan['e180121']}

sealed = json.dumps(plans, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'listwise_spectral_separation_moves.json').write_bytes(sealed)
joint = dict(separation_vs_base=('separation', 'base'),
             separation_vs_base_positive=('separation_positive', 'base_positive'),
             separation_vs_equal_base=('separation_positive', 'base_at_separation_budget'))
paired_joint = joint | dict(separation_real_vs_wrong=('separation', 'separation_wrong'),
                            separation_positive_real_vs_wrong=('separation_positive', 'separation_wrong_at_real_budget'))
results = {mode: {panel: grade(panels[panel], moves, paired_joint if mode == 'paired' else joint)
                  for panel, moves in plan.items()} for mode, plan in plans.items()}
report = dict(status='SCORED', competition_submission=False, forward_prediction_sha256=FORWARD_PIN,
              baseline_moves_sha256=LISTWISE_PIN, feature_sha256=hashlib.sha256(raw).hexdigest(),
              prediction_sha256=hashlib.sha256(sealed).hexdigest(), request_count=len(requests),
              max_baseline_score_error=max(differences), runtime=runtime, results=results,
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'listwise_spectral_separation_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[spectral-separation] complete', json.dumps({name: result['enveda'] for name, result in results.items()}), flush=True)
'''


def build(out, forward):
    raw = (forward / 'run.py').read_bytes()
    if sha256(raw).hexdigest() != FORWARD_PACKAGE_SHA:
        raise ValueError('Expected the exact Wave-33 author forward package')
    anchor = "\narchive = read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)"
    source = raw.decode()
    if source.count(anchor) != 1:
        raise ValueError('The forward package entry point changed')
    preamble = source.split(anchor)[0]
    utility = UTILITY[UTILITY.index('FRACTION ='):UTILITY.index('\ndef load_pinned')]
    slate = SLATE[:SLATE.index('\ndef slate_features')]
    helpers = '\n'.join((utility, slate, pick_functions(RESIDUAL, ('bind', 'position')),
                         pick_functions(UTILITY, ('load_pinned', 'eligible', 'grade')),
                         pick_functions(SLATE, ('slate_features', 'fit_slate', 'slate_probabilities', 'slate_gain', 'select')),
                         pick_functions(ENERGY, ('rank_swaps',))))
    settings = dict(VOTE_NAMES=('ice', 'glacier'), FORWARD_MOUNT=FORWARD_SLUG, VOTES_MOUNT=VOTES_SLUG,
                    LISTWISE_MOUNT=LISTWISE_SLUG, FORWARD_PIN=FORWARD_PIN, VOTES_PIN=VOTES_PIN, LISTWISE_PIN=LISTWISE_PIN)
    header = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    code = '\n'.join((header, preamble, helpers, RUNNER))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = json.loads((forward / 'kernel-metadata.json').read_bytes())
    metadata.update(id=f'qingyu1232/{SLUG}', title=SLUG)
    metadata['kernel_sources'] += [f'qingyu1232/{FORWARD_SLUG}/1', f'qingyu1232/{VOTES_SLUG}/1', f'qingyu1232/{LISTWISE_SLUG}/2']
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--forward', type=Path, required=True)
    build(**vars(parser.parse_args()))
