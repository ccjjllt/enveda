"""Measure same-formula candidate reordering below the incumbent."""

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


SLUG = 'enveda-075-wave69-listwise-challenger-order'

RUNNER = r'''
def challenger_orders(rows, mode, fit, promote_only):
    candidates = []
    for row, p in zip(rows, slate_probabilities(rows, mode, *fit), strict=True):
        slots = np.asarray(row['rivals'][1:])
        if len(slots) < 2:
            continue
        p = p[1:len(slots) + 1]
        if promote_only:
            best = int(p.argmax())
            order = np.asarray([best, *[i for i in range(len(slots)) if i != best]])
        else:
            order = np.argsort(-p, kind='stable')
        gain = float((p[order] - p) @ (1. / (slots + 1)))
        if gain <= 0.:
            continue
        changes = {int(before): int(after) for before, after in zip(slots[order], slots, strict=True) if before != after}
        candidates.append((gain, row['mid'], changes))
    return sorted(candidates, key=lambda item: (-item[0], item[1]))


def initial_maps(choices):
    return {mid: {0: slot, slot: 0} for mid, slot in choices.items()}


def tail_maps(orders, count):
    return {mid: order for _, mid, order in orders[:count]}


def evaluate_fold(queries, training, mode, pinned, paired):
    fit = fit_slate(training, mode)
    expected = rank_swaps(queries, mode, fit, slate_features)
    head = select(expected, math.ceil(FRACTION * len(queries)), True)
    if head != pinned:
        raise ValueError('The primary swap policy did not reproduce the frozen Wave-59 plans')
    candidates = [row for row in queries if row['mid'] not in head and len(row['rivals']) >= 3]
    quota = math.ceil(FRACTION * len(candidates))
    original = initial_maps(head)
    reordered = challenger_orders(candidates, mode, fit, False)
    promoted = challenger_orders(candidates, mode, fit, True)
    decisions = dict(head=original, full_positive=original | tail_maps(reordered, len(reordered)),
                     full_top_budget=original | tail_maps(reordered, quota),
                     promote_top_budget=original | tail_maps(promoted, quota))
    if paired:
        wrong = challenger_orders(candidates, 'wrong', fit, False)
        common = min(quota, len(wrong), len(reordered))
        decisions.update(paired_real=original | tail_maps(reordered, common), paired_wrong=original | tail_maps(wrong, common))
    return decisions, dict(eligible=len(candidates), budget=quota, reorderable=len(reordered), promotable=len(promoted))


def grade_permutations(rows, decisions, paired):
    before = np.asarray([row['before'] for row in rows])
    base_rr = 1. / np.where(before > 0, before, np.inf)
    _, group = np.unique([row['scaffold'] for row in rows], return_inverse=True)
    sizes = np.bincount(group)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    denom = sizes[draws].sum(axis=1)

    def metric(delta):
        sums = np.bincount(group, weights=delta)
        return dict(delta=float(delta.mean()), ci95=np.quantile(sums[draws].sum(axis=1) / denom, [.025, .975]).tolist())

    by_arm, changes = {}, {}
    for name, plan in decisions.items():
        after = np.asarray([plan.get(row['mid'], {}).get(old - 1, old - 1) + 1
                            for row, old in zip(rows, before, strict=True)])
        delta = 1. / np.where(after > 0, after, np.inf) - base_rr
        changes[name] = delta
        by_arm[name] = dict(**metric(delta), modified=len(plan), rises=int((delta > 0.).sum()), drops=int((delta < 0.).sum()),
                            fixes_head=int(((before > 1) & (after == 1)).sum()),
                            loses_head=int(((before == 1) & (after != 1)).sum()))
    contrasts = {name: metric(delta - changes['head']) for name, delta in changes.items() if name != 'head'}
    if paired:
        contrasts['paired_real_vs_wrong'] = metric(changes['paired_real'] - changes['paired_wrong'])
    return dict(n=len(rows), arms=by_arm, contrasts=contrasts)


rows = load_pinned(FORWARD_MOUNT, 'native_forward_top5_blind.json', FORWARD_PIN)
votes = load_pinned(VOTES_MOUNT, 'top5_model_complement_blind.json', VOTES_PIN)
baseline = load_pinned(LISTWISE_MOUNT, 'native_forward_listwise_moves.json', LISTWISE_PIN)
by_key = {(row['panel'], row['mid']): row for row in votes}
if len(rows) != 391 or len(by_key) != 391:
    raise ValueError('The 391-query frozen roster changed')
for row in rows:
    ref = by_key[(row['panel'], row['mid'])]
    if row['stock'] != ref['slate']:
        raise ValueError('The native spectrum and historical votes disagree about the slate')
    row.update(votes=ref['votes'], guarded=ref['guarded'])
bind(rows)
panels = {name: [row for row in rows if row['panel'] == name] for name in FOLDS}
panels['enveda'] = panels['e180121'] + panels['e18096']
if len({row['mid'] for row in panels['enveda']}) != 217:
    raise ValueError('Expected distinct Enveda development queries')
plans, counts = {}, {}
for name, paired in (('standalone', False), ('paired', True)):
    mode = 'paired_real' if paired else 'real'
    plans[name], counts[name] = {}, {}
    for panel, train_panels in FOLDS.items():
        held = panels[panel]
        blocked_id, blocked_scaffold = ({row[key] for row in held} for key in ('target', 'scaffold'))
        training = [row for other in train_panels for row in panels[other] if eligible(row, paired)
                    and row['target'] not in blocked_id and row['scaffold'] not in blocked_scaffold]
        queries = [row for row in held if eligible(row, paired)]
        plans[name][panel], counts[name][panel] = evaluate_fold(queries, training, mode,
                                                               baseline[name][panel]['slate_positive'], paired)
    moves = plans[name]
    moves['enveda'] = {key: moves['e180121'][key] | moves['e18096'][key] for key in moves['e180121']}

raw = json.dumps(plans, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'listwise_challenger_order_moves.json').write_bytes(raw)
results = {name: {panel: grade_permutations(panels[panel], moves, name == 'paired') for panel, moves in plan.items()}
           for name, plan in plans.items()}
report = dict(status='SCORED', competition_submission=False, baseline_moves_sha256=LISTWISE_PIN,
              prediction_sha256=hashlib.sha256(raw).hexdigest(), counts=counts, results=results,
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'listwise_challenger_order_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('[challenger-order]', json.dumps({key: result['enveda'] for key, result in results.items()}), flush=True)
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
                        pick_functions(UTILITY, ('load_pinned', 'eligible')),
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
