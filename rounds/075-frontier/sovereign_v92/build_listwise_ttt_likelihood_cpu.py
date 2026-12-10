"""Measure the independent contribution of TTT-MS/MS likelihood to the listwise model."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import zlib

from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import pick_functions
from build_listwise_energy_cpu import LISTWISE_PIN, RUNNER as ENERGY
from build_native_forward_listwise_cpu import RUNNER as SLATE, SLUG as LISTWISE_SLUG
from build_native_forward_residual_cpu import RUNNER as RESIDUAL
from build_native_forward_utility_cpu import FORWARD_PIN, FORWARD_SLUG, RUNNER as UTILITY, VOTES_PIN, VOTES_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave68-listwise-ttt-likelihood'

RUNNER = r'''
import base64
from hashlib import sha256
import zlib

ENVEDA_FOLDS = {key: value for key, value in FOLDS.items() if key.startswith('e180')}


def ttt_features(rows, mode):
    native_mode = 'paired_real' if mode == 'paired_ttt_wrong' else mode
    ttt_view = 'wrong' if mode == 'paired_ttt_wrong' else 'real'
    x, mask = slate_features(rows, native_mode)
    likelihood = np.zeros(mask.shape)
    for j, row in enumerate(rows):
        vector = row['ttt'].get(ttt_view)
        if vector is not None:
            likelihood[j, :len(vector)] = np.asarray(vector) - vector[0]
    return np.concatenate((x, likelihood[:, :, None]), axis=-1), mask


def arm(moves, rows, training, paired):
    mode = 'paired_real' if paired else 'real'
    base = fit_slate(training, mode)
    augmented = fit_slate(training, mode, encode=ttt_features)
    base_ranking = rank_swaps(rows, mode, base, slate_features)
    ttt_ranking = rank_swaps(rows, mode, augmented, ttt_features)
    budget = math.ceil(len(rows) * FRACTION)
    moves.update(base=select(base_ranking, budget), base_positive=select(base_ranking, budget, True),
                 ttt=select(ttt_ranking, budget), ttt_positive=select(ttt_ranking, budget, True))
    used = len(moves['ttt_positive'])
    moves['base_at_ttt_budget'] = select(base_ranking, used)
    if paired:
        wrong = rank_swaps(rows, 'paired_ttt_wrong', augmented, ttt_features)
        moves.update(ttt_wrong=select(wrong, budget), ttt_wrong_at_positive_budget=select(wrong, used))


source = zlib.decompress(base64.b64decode(TTT_PAYLOAD))
if sha256(source).hexdigest() != TTT_SHA:
    raise ValueError('Sealed TTT likelihoods differ from the verified report')
ttt = json.loads(source)
all_rows = load_pinned(FORWARD_MOUNT, 'native_forward_top5_blind.json', FORWARD_PIN)
votes = load_pinned(VOTES_MOUNT, 'top5_model_complement_blind.json', VOTES_PIN)
baseline = load_pinned(LISTWISE_MOUNT, 'native_forward_listwise_moves.json', LISTWISE_PIN)
by_key = {(row['panel'], row['mid']): row for row in votes}
rows = [row for row in all_rows if row['panel'] in ENVEDA_FOLDS]
ids = {row['mid'] for row in rows}
if len(all_rows) != 391 or len(ids) != 217 or any(key.rsplit('/', 1)[0] not in ids for key in ttt):
    raise ValueError('The sealed TTT and origination rosters do not align')
for row in rows:
    prior = by_key[(row['panel'], row['mid'])]
    if row['stock'] != prior['slate']:
        raise ValueError('The prior and likelihood arms use different frozen candidate lists')
    row.update(votes=prior['votes'], guarded=prior['guarded'], ttt={})
    for view in ('real', 'wrong'):
        vector = ttt.get(f"{row['mid']}/{view}")
        if vector is None:
            continue
        if len(vector) != len(row['rivals']):
            raise ValueError(f"TTT candidate positions changed for {row['mid']}")
        if None not in vector:
            row['ttt'][view] = vector
bind(rows)
panels = {panel: [row for row in rows if row['panel'] == panel] for panel in ENVEDA_FOLDS} | {'enveda': rows}
plans, coverage = {}, {}
for name, paired in (('standalone', False), ('paired', True)):
    plans[name], coverage[name] = {}, {}
    for panel, training_panels in ENVEDA_FOLDS.items():
        held = panels[panel]
        blocked_id, blocked_scaffold = ({row[key] for row in held} for key in ('target','scaffold'))
        training = [row for other in training_panels for row in panels[other] if eligible(row, paired)
                    and row['target'] not in blocked_id and row['scaffold'] not in blocked_scaffold]
        usable = [row for row in held if eligible(row, paired)
                  and (not paired or {'real', 'wrong'} <= row['ttt'].keys())]
        moves = {}
        arm(moves, usable, training, paired)
        if not paired and moves['base_positive'] != baseline['standalone'][panel]['slate_positive']:
            raise ValueError(f'Standalone base decisions changed for {panel}')
        plans[name][panel] = moves
        coverage[name][panel] = dict(training=len(training), eligible=len(usable),
                                    with_ttt=sum('real' in row['ttt'] for row in usable))
    plan = plans[name]
    first, last = plan['e180121'], plan['e18096']
    plan['enveda'] = {key: first[key] | last[key] for key in first}
sealed = json.dumps(plans, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'listwise_ttt_likelihood_moves.json').write_bytes(sealed)
contrasts = dict(ttt_vs_base=('ttt','base'), positive_ttt_vs_base=('ttt_positive','base_positive'),
                 positive_ttt_vs_equal_base=('ttt_positive','base_at_ttt_budget'))
paired_contrasts = contrasts | dict(ttt_real_vs_wrong=('ttt','ttt_wrong'),
                                    positive_ttt_real_vs_wrong=('ttt_positive','ttt_wrong_at_positive_budget'))
results = {name: {panel: grade(panels[panel], moves, paired_contrasts if name == 'paired' else contrasts)
                  for panel, moves in plan.items()} for name, plan in plans.items()}
report = dict(status='SCORED', competition_submission=False, ttt_scores_sha256=TTT_SHA,
              baseline_moves_sha256=LISTWISE_PIN, prediction_sha256=sha256(sealed).hexdigest(), coverage=coverage,
              results=results, elapsed_s=round(time.monotonic()-START, 3))
(OUT / 'listwise_ttt_likelihood_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('[listwise-ttt]', json.dumps({key: result['enveda'] for key, result in results.items()}), flush=True)
'''


def build(out, receipt, scores):
    source = scores.read_bytes()
    report = json.loads(receipt.read_bytes())
    digest = sha256(source).hexdigest()
    if report['status'] != 'SCORED' or report['source_sha256'] != FORWARD_PIN or report['scores_sha256'] != digest:
        raise ValueError('Expected the verified Wave-66 blind TTT scores for the Wave-33 lists')
    helpers, mounts, sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, FORWARD_MOUNT=FORWARD_SLUG, VOTES_MOUNT=VOTES_SLUG,
                    FORWARD_PIN=FORWARD_PIN, VOTES_PIN=VOTES_PIN, VOTE_NAMES=('ice','glacier'),
                    LISTWISE_MOUNT=LISTWISE_SLUG, LISTWISE_PIN=LISTWISE_PIN, TTT_SHA=digest,
                    TTT_PAYLOAD=b64encode(zlib.compress(source, 9)).decode())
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
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    build(**vars(parser.parse_args()))
