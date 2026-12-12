"""Apply the deployable e160 policies to sealed spectra before bringing in labels."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from build_0531_e160_notebook import CROSS_FORMULA_POLICY, OVERLAY, REPORT_SHA, runtime
from build_0531_held_input import COMPACT, PANEL_SOURCES, RUNNER as INPUT_RUNNER
from build_0531_held_replay import EXTERNAL_SLUG, SLUG as ENVEDA_SLUG, SOURCE_SHA
from build_0531_held_score import RUNNER as SCORE_RUNNER
from build_e217_paired_scan_cpu import EXTERNAL_LABELS, EXTERNAL_PANELS, RUNNER as PAIR, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


RUNNER = '''
manifest = find_file(REPLAY_MOUNT, 'held_replay_receipt.json')
receipt = json.loads(verified(manifest, REPLAY_SHA))
assert receipt['status'] == 'BLINDED_STAGE_PREDICTIONS' and receipt['label_rows'] == 0
root = manifest.parent
control = root / 'submission.csv'
verified(control, receipt['stage_sha256']['c2'])
stock = _enveda_read_orders(control)
stage = _enveda_read_orders(root / 'submission_pre_strat.csv')
assert len(stock) == receipt['rows'] and set(stock) == set(stage)
c2 = json.loads((root / 'c2a_real_audit.json').read_bytes())
protected = {str(row['mid']) for row in c2['fired']} if c2['written'] else set()
assert len(protected) == c2['written']
eligible = _weak_group(str(root)) - protected
ice, ice_sha = read_member(root, 'ice_work', 'ice_out.json')
glacier, gl_sha = read_member(root, 'gl_work', 'gl_out.json')
predictions = {'stock': {mid: list(map(metric, slate)) for mid, slate in stock.items()}}
audits = {}
for mode in ('head', 'tail', 'joint'):
    orders, moves = protected_e160(stock, stage, ice, glacier, eligible, mode)
    changed = {mid for mid in stock if orders[mid] != stock[mid]}
    assert changed <= eligible and all(set(stock[mid]) == set(orders[mid]) for mid in changed)
    assert {mid for mid in changed if stock[mid][0] != orders[mid][0]} == set(moves)
    audits[mode] = dict(altered=len(changed), swaps=len(moves))
    predictions[mode] = {mid: list(map(metric, slate)) for mid, slate in orders.items()}
sealed = json.dumps(predictions, sort_keys=True, separators=(',', ':')).encode()
(OUT / 'e160_policy_blind.json').write_bytes(sealed)
pin = hashlib.sha256(sealed).hexdigest()

if EXTERNAL:
    labels = {'mb110': bind_mb110_truth(), 'pluskal64': bind_pluskal_truth()}
else:
    compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
    labels = {panel: bind_e180_truth(mount, compact) for panel, mount in PANEL_MOUNTS.items()}
groups = {panel: {alias(panel, mid): item for mid, item in truth.items()} for panel, truth in labels.items()}
combined = {mid: item for group in groups.values() for mid, item in group.items()}
assert set(combined) == set(stock)


def grade_batch(labels):
    before = [grade(predictions['stock'][mid], gold) for mid, (gold, _) in labels.items()]
    groups = [scaffold for _, scaffold in labels.values()]
    result = {}
    for mode, orders in predictions.items():
        ranks = [grade(orders[mid], gold) for mid, (gold, _) in labels.items()]
        result[mode] = dict(mrr25=float(np.mean([rr(rank) for rank in ranks])),
                            top1=sum(rank == 1 for rank in ranks), top25=sum(bool(rank) for rank in ranks),
                            delta=comparison(before, ranks, groups))
    return result


result = grade_batch(combined)
for arm, expected in PARITY.items():
    assert abs(result[arm]['mrr25'] - expected) < 1e-10, (arm, result[arm], expected)
report = dict(status='SCORED', competition_submission=False, replay=REPLAY_REF, replay_sha256=REPLAY_SHA,
              eligible=len(eligible), original_protected_c2=len(protected), member_sha256=dict(ice=ice_sha, glacier=gl_sha),
              prediction_sha256=pin, actions=audits, combined=result, cohorts={p: grade_batch(t) for p, t in groups.items()})
(OUT / 'e160_policy_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\\n')
print(json.dumps(result), flush=True)
'''


SWAP_BUDGET = '''
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def agreement_features():
    candidates = {}
    for mid in sorted(eligible):
        originals = stock[mid]
        keys = predictions['stock'][mid]
        if len(keys) < 2 or len(set(keys)) != len(keys):
            continue
        left = standardized(ice.get(mid, {}), keys)
        right = standardized(glacier.get(mid, {}), keys)
        a, b = left - left[0], right - right[0]
        grade_tail = list(predictions['tail'][mid])
        base_formula = formula(originals[0])
        encoded = []
        for i in range(1, min(5, len(keys))):
            if not np.isfinite(a[i]) or not np.isfinite(b[i]) or min(a[i], b[i]) <= 0:
                continue
            if formula(originals[i]) != base_formula:
                continue
            key = keys[i]
            slot = grade_tail.index(key) + 1
            input_rank = i + 1
            encoded.append(dict(mid=mid, key=key, pos=slot, score=float(min(a[i], b[i])),
                                values=(min(a[i], b[i]), (a[i]+b[i])/2., abs(a[i]-b[i]),
                                        1./input_rank, 1./slot, (left[0]+right[0])/2.)))
        if encoded:
            candidates[mid] = encoded
    return candidates


def action_map(rows):
    return {row['mid']: row['key'] for row in rows}


def placed_ranks(truth, changes):
    out = []
    for mid, (gold, _) in truth.items():
        rank = grade(predictions['tail'][mid], gold)
        if mid in changes:
            challenger = grade(predictions['tail'][mid], changes[mid])
            if rank == challenger:
                rank = 1
            elif rank == 1:
                rank = challenger
        out.append(rank)
    return out


offers = agreement_features()
fixed = [max(items, key=lambda row: row['score']) for items in offers.values()]
fixed.sort(key=lambda row: (-row['score'], row['mid']))
assert len(fixed) >= 15 and len(fixed) == len({r['mid'] for r in fixed})
fixed15 = action_map(fixed[:15])
assert placed_ranks(combined, fixed15) == [grade(predictions['joint'][mid], g) for mid, (g, _) in combined.items()]
policies = {f'margin_{cap}': action_map(fixed[:cap]) for cap in (8, 15, 24, 32, 48)}
policies['margin_all'] = action_map(fixed)
fits, predicted = {}, []
for hold_panel, evaluations in groups.items():
    blocked_ids = {label for label, _ in evaluations.values()}
    blocked_groups = {scaffold for _, scaffold in evaluations.values()}
    allowed = {mid for name, roster in groups.items() if name != hold_panel for mid, (label, scaffold) in roster.items()
               if label not in blocked_ids and scaffold not in blocked_groups}
    fit_rows, gains, weights = [], [], []
    for mid in sorted(allowed & set(offers)):
        gold = combined[mid][0]
        stock_head = predictions['tail'][mid][0]
        for proposal in offers[mid]:
            effect = float(gold == proposal['key']) - float(gold == stock_head)
            fit_rows.append(proposal['values'])
            gains.append(effect * (1. - 1./proposal['pos']))
            weights.append(1. / len(offers[mid]))
    assert len(fit_rows) >= 8
    fit = make_pipeline(StandardScaler(), Ridge(alpha=12.))
    fit.fit(fit_rows, gains, ridge__sample_weight=weights)
    fits[hold_panel] = dict(training_proposals=len(fit_rows), screened_labels=len(allowed),
                           held_with_proposals=len(set(evaluations) & set(offers)),
                           coefficient=fit['ridge'].coef_.tolist(), intercept=float(fit['ridge'].intercept_))
    for mid in sorted(set(evaluations) & set(offers)):
        local = offers[mid]
        utility = fit.predict([p['values'] for p in local])
        chosen = int(np.argmax(utility))
        predicted.append((float(utility[chosen]), local[chosen]))
predicted.sort(key=lambda row: (-row[0], row[1]['mid']))
policies['crossfit_15'] = action_map(row for _, row in predicted[:15])
policies['crossfit_positive_24'] = action_map(row for gain, row in predicted[:24] if gain > 0.)

frozen = json.dumps(policies, sort_keys=True, separators=(',', ':')).encode()
(OUT/'e160_swap_budget_blind.json').write_bytes(frozen)


def budget_score(labels):
    start = placed_ranks(labels, {})
    scaffolds = [group for _, group in labels.values()]
    report = {}
    for arm, decisions in policies.items():
        ranks = placed_ranks(labels, decisions)
        report[arm] = dict(swaps=len(set(labels) & set(decisions)),
                           mrr25=float(np.mean([rr(rank) for rank in ranks])),
                           vs_tail=comparison(start, ranks, scaffolds))
    return report


budget_report = dict(status='SCORED', competition_submission=False, replay=REPLAY_REF,
                     replay_sha256=REPLAY_SHA, unique_proposals=len(offers), fits=fits,
                     predictions_sha256=hashlib.sha256(frozen).hexdigest(), combined=budget_score(combined),
                     cohorts={p: budget_score(t) for p, t in groups.items()})
(OUT/'e160_swap_budget_report.json').write_text(json.dumps(budget_report, indent=2, allow_nan=False) + '\\n')
print(json.dumps(budget_report['combined']), flush=True)
'''


def build(parent, replay_receipt, out, external=False, validation_report=None, budget_analysis=False,
          cross_formula=False, cross_report=None, replay_owner=None):
    owner, replay_slug, stage, panels = (
        ('qingyu1232', EXTERNAL_SLUG, '158-external', EXTERNAL_PANELS) if external
        else ('zhuating', ENVEDA_SLUG, '158', PANEL_SOURCES))
    if budget_analysis:
        stage = '160-external' if external else '160'
    if cross_formula:
        stage = '163-external' if external else '163'
    replay = f'{replay_owner or owner}/{replay_slug}/1'
    receipt = replay_receipt.read_bytes()
    assert json.loads(receipt)['status'] == 'BLINDED_STAGE_PREDICTIONS'
    raw = parent.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Expected the exact public Sanpier v1 source')
    weak = ''.join(json.loads(raw)['cells'][37]['source'])
    route = "os.path.join(str(COMP), 'test.parquet')"
    assert weak.count(route) == 1
    weak = weak.replace(route, "os.path.join(work, 'effective_query_spectra.parquet')")
    helper_names = ('official_digest_and_scaf', 'peak_signature', 'bind_e180_truth', 'bind_mb110_truth', 'bind_pluskal_truth')
    helpers = '\n\n'.join((pick_functions(PAIR, ('find_file',)), pick_functions(INPUT_RUNNER, ('alias',)),
                           pick_functions(PHASE6A_RUNNER, helper_names)))
    parity = {}
    if not external:
        validation = validation_report.read_bytes()
        assert sha256(validation).hexdigest() == REPORT_SHA
        arms = json.loads(validation)['combined']
        parity = {mode: arms[arm]['mrr25'] for mode, arm in (('head', 'agree_head'), ('tail', 'keep1_common'))}
    settings = dict(HELPERS=helpers, REPLAY_REF=replay, REPLAY_SHA=sha256(receipt).hexdigest(), PARITY=parity,
                    REPLAY_MOUNT=replay_slug, EXTERNAL=external, PANEL_MOUNTS={p: r.split('/')[1] for p, r in panels.items()})
    setup = SCORE_RUNNER.split('manifest = find_file(', 1)[0]
    readers = pick_functions(OVERLAY, ('_enveda_read_orders',))
    replay_code, policy_code = RUNNER, runtime()
    if cross_formula:
        policy_code += CROSS_FORMULA_POLICY
        hook = 'sealed = json.dumps(predictions'
        assert replay_code.count(hook) == 1
        replay_code = replay_code.replace(hook, """
protonated = protonated_cases(root / 'effective_query_spectra.parquet')
orders, moves = protected_e160(stock, stage, ice, glacier, eligible, 'joint')
cross_moves = cross_formula_e160(orders, ice, glacier, eligible & protonated, moves)
assert set(cross_moves).isdisjoint(moves)
assert all(set(stock[mid]) == set(order) for mid, order in orders.items())
predictions['extended'] = {mid: list(map(metric, slate)) for mid, slate in orders.items()}
audits['extended'] = dict(altered=sum(orders[mid] != stock[mid] for mid in stock),
                          swaps=len(moves)+len(cross_moves), cross_formula_swaps=len(cross_moves))
""" + hook)
        if not external:
            reference = cross_report.read_bytes()
            assert sha256(reference).hexdigest() == '6e1863bdc602540714731276416fc201b4531019db75c6b5aa2ba9b8f0277a6a'
            comparison = json.loads(reference)['combined']['agreement_full']
            settings.update(CROSS_DELTA=comparison['result']['delta'], CROSS_SWAPS=comparison['swaps'])
            replay_code = replay_code.replace('report = dict(status=', """assert audits['extended']['cross_formula_swaps'] == CROSS_SWAPS
assert abs(result['extended']['mrr25']-result['joint']['mrr25']-CROSS_DELTA) < 1e-10
report = dict(status=""")
    code = (''.join(f'{k} = {v!r}\n' for k, v in settings.items())
            + '\n'.join((setup, weak, policy_code, readers, replay_code)))
    if budget_analysis:
        code += '\n' + SWAP_BUDGET
    slug = f'enveda-075-wave{stage}-0531-e160-policy-replay'
    compile(code, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    datasets = ['metric/rdkit-2026-3-3-wheel/1']
    if not external:
        datasets.append(COMPACT)
    meta = dict(id=owner + '/' + slug, title=slug, language='python', kernel_type='script', code_file='run.py',
                enable_gpu=False, enable_tpu=False, enable_internet=False, is_private=True,
                docker_image=CPU_IMAGE, dataset_sources=datasets,
                kernel_sources=[replay, *(EXTERNAL_LABELS if external else panels.values())])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], sha256(code.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'replay-receipt', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--validation-report', type=Path)
    parser.add_argument('--external', action='store_true')
    parser.add_argument('--budget-analysis', action='store_true')
    parser.add_argument('--cross-formula', action='store_true')
    parser.add_argument('--cross-report', type=Path)
    parser.add_argument('--replay-owner', choices=('zhuating', 'qingyu1232'))
    build(**vars(parser.parse_args()))
