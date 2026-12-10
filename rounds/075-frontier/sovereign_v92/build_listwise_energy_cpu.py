"""Measure the incremental value of collision energy in the candidate probability model."""

import argparse
import json
from pathlib import Path

from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import pick_functions
from build_forward_energy_interaction_cpu import SLUG as ENERGY_SLUG
from build_native_forward_listwise_cpu import RUNNER as SLATE, SLUG as LISTWISE_SLUG
from build_native_forward_residual_cpu import RUNNER as RESIDUAL
from build_native_forward_utility_cpu import FORWARD_PIN, FORWARD_SLUG, RUNNER as UTILITY, VOTES_PIN, VOTES_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave62-forward-listwise-energy'
ENERGY_PIN = 'fd2b914d519551fcc4bd1332a27e6831e6d7402d708d846775bd072c43f12303'
LISTWISE_PIN = 'e8db3ef246a8c9d7019195cd61e5d899cb96be19c51d3693f8f2add02890e769'

RUNNER = r'''
def energy_features(rows, mode):
    x, mask = slate_features(rows, mode)
    preference = np.zeros(mask.shape)
    for j, row in enumerate(rows):
        if mode in row['energy']:
            values = row['energy'][mode]
            preference[j, 1:len(values) + 1] = values
    return np.concatenate((x, preference[:, :, None]), axis=-1), mask


def rank_swaps(rows, mode, fit, encode):
    ranks = []
    probabilities = slate_probabilities(rows, mode, *fit, encode=encode)
    for row, p in zip(rows, probabilities, strict=True):
        slots = np.asarray(row['rivals'][1:])
        gain = slate_gain(p, slots)
        best = int(gain.argmax())
        ranks.append((float(gain[best]), row['mid'], int(slots[best])))
    return sorted(ranks, key=lambda item: (-item[0], item[1]))


def decide(rows, training, paired):
    real_mode = 'paired_real' if paired else 'real'
    base = fit_slate(training, real_mode)
    energy = fit_slate(training, real_mode, encode=energy_features)
    base_ranking = rank_swaps(rows, real_mode, base, slate_features)
    energy_ranking = rank_swaps(rows, real_mode, energy, energy_features)
    budget = math.ceil(len(rows) * FRACTION)
    decisions = dict(base=select(base_ranking, budget), energy=select(energy_ranking, budget),
                     base_positive=select(base_ranking, budget, True), energy_positive=select(energy_ranking, budget, True))
    k = len(decisions['energy_positive'])
    decisions['base_at_energy_positive_budget'] = select(base_ranking, k)
    if paired:
        wrong = rank_swaps(rows, 'wrong', energy, energy_features)
        decisions.update(energy_wrong=select(wrong, budget), energy_wrong_at_positive_budget=select(wrong, k))
    return decisions


def graft(source, reference, prior):
    if source['stock'] != reference['stock'] or source['stock'] != prior['slate']:
        raise ValueError('Candidate alignment changed across the sealed inputs')
    source.update(votes=prior['votes'], guarded=prior['guarded'], energy={})
    measured = reference['scores'].get('real')
    if not measured:
        return
    if source['rivals'] != reference['rivals'] or len(source['scores']['real']) != len(measured):
        raise ValueError(f"Acquisition or candidate roster changed: {source['panel']}/{source['mid']}")
    source['energy']['real'] = reference['extras']['real']
    # Use the same scoring run for both views in the paired comparison.
    wrong = reference['scores'].get('wrong', [])
    source['scores']['wrong'] = wrong
    source['scores']['paired_real'] = measured if wrong else []
    if wrong:
        source['energy'].update(paired_real=reference['extras']['real'], wrong=reference['extras']['wrong'])


spectrum = load_pinned(FORWARD_MOUNT, 'native_forward_top5_blind.json', FORWARD_PIN)
votes = load_pinned(VOTES_MOUNT, 'top5_model_complement_blind.json', VOTES_PIN)
energy = load_pinned(ENERGY_MOUNT, 'forward_energy_interaction_blind.json', ENERGY_PIN)
baseline = load_pinned(LISTWISE_MOUNT, 'native_forward_listwise_moves.json', LISTWISE_PIN)
votes_by_key = {(row['panel'], row['mid']): row for row in votes}
energy_by_key = {(row['panel'], row['mid']): row for row in energy}
if len(spectrum) != 391 or len(votes_by_key) != len(spectrum) or votes_by_key.keys() != energy_by_key.keys():
    raise ValueError('Expected three sealed inputs for the same 391 queries')
for row in spectrum:
    key = row['panel'], row['mid']
    graft(row, energy_by_key[key], votes_by_key[key])
bind(spectrum)
panels = {name: [row for row in spectrum if row['panel'] == name] for name in FOLDS}
panels['enveda'] = panels['e180121'] + panels['e18096']
if len({row['mid'] for row in panels['enveda']}) != 217:
    raise ValueError('Expected distinct Enveda development queries')
plans, fits = {}, {}
for evaluation, paired in (('standalone', False), ('paired', True)):
    plans[evaluation], fits[evaluation] = {}, {}
    for panel, training_panels in FOLDS.items():
        held = panels[panel]
        blocked_id, blocked_scaffold = ({r[key] for r in held} for key in ('target', 'scaffold'))
        training = [row for p in training_panels for row in panels[p] if eligible(row, paired)
                    and row['target'] not in blocked_id and row['scaffold'] not in blocked_scaffold]
        queries = [row for row in held if eligible(row, paired)]
        moves = decide(queries, training, paired)
        if not paired and moves['base_positive'] != baseline['standalone'][panel]['slate_positive']:
            raise ValueError(f'Standalone baseline did not reproduce frozen decisions for {panel}')
        plans[evaluation][panel] = moves
        fits[evaluation][panel] = dict(training=len(training), eligible=len(queries),
                                       with_energy=sum(bool(r['energy']) for r in queries))
    plan = plans[evaluation]
    plan['enveda'] = {arm: plan['e180121'][arm] | plan['e18096'][arm] for arm in plan['e180121']}

sealed = json.dumps(plans, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'forward_listwise_energy_moves.json').write_bytes(sealed)
contrasts = dict(energy_vs_base=('energy', 'base'), energy_vs_base_positive=('energy_positive', 'base_positive'),
                 energy_positive_vs_equal_base=('energy_positive', 'base_at_energy_positive_budget'))
paired_contrasts = contrasts | dict(energy_real_vs_wrong=('energy', 'energy_wrong'),
                                    energy_positive_real_vs_wrong=('energy_positive', 'energy_wrong_at_positive_budget'))
report = dict(status='SCORED', competition_submission=False, energy_sha256=ENERGY_PIN,
              baseline_moves_sha256=LISTWISE_PIN, prediction_sha256=hashlib.sha256(sealed).hexdigest(), fits=fits,
              results={name: {p: grade(panels[p], moves, paired_contrasts if name == 'paired' else contrasts)
                              for p, moves in plan.items()} for name, plan in plans.items()},
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'forward_listwise_energy_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[forward-listwise-energy]', json.dumps({k: v['enveda'] for k, v in report['results'].items()}), flush=True)
'''


def build(out):
    helpers, mounts, sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, FORWARD_MOUNT=FORWARD_SLUG, VOTES_MOUNT=VOTES_SLUG,
                    FORWARD_PIN=FORWARD_PIN, VOTES_PIN=VOTES_PIN, VOTE_NAMES=('ice', 'glacier'),
                    ENERGY_MOUNT=ENERGY_SLUG, ENERGY_PIN=ENERGY_PIN, LISTWISE_MOUNT=LISTWISE_SLUG, LISTWISE_PIN=LISTWISE_PIN)
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    utility = UTILITY[UTILITY.index('FRACTION ='):UTILITY.index('\ndef load_pinned')]
    slate = SLATE[:SLATE.index('\ndef slate_features')]
    shared = '\n'.join((pick_functions(RESIDUAL, ('bind', 'position')), utility, slate,
                        pick_functions(UTILITY, ('load_pinned', 'eligible', 'grade')),
                        pick_functions(SLATE, ('slate_features', 'fit_slate', 'slate_probabilities', 'slate_gain', 'select'))))
    header = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    code = '\n'.join((header, preamble, shared, RUNNER))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[f'qingyu1232/{FORWARD_SLUG}/1', f'qingyu1232/{VOTES_SLUG}/1',
                                    f'qingyu1232/{ENERGY_SLUG}/1', f'qingyu1232/{LISTWISE_SLUG}/2', *sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
