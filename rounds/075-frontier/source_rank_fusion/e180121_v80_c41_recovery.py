"""Measure C41 head recovery beyond the frozen strict H1 decisions on E180121."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_archived_pooled_head as h1
import e180121_v80_c41_public_grade as public_grade
import e180121_v80_public_truth_proof as proof
import e180121_v80_split_acquisition as held
from e18096_v80_native_stage_grade import identity_digest
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
OWNER = held.OWNER
SLUGS = {'blind': 'enveda-075-e180121-v80-c41-recovery-blind',
         'grade': 'enveda-075-e180121-v80-c41-recovery-score'}
SEAL = 'e180121_v80_c41_recovery_seal.json'
PLAN = 'e180121_v80_c41_recovery_plan.json'
RESULT = 'e180121_v80_c41_recovery_score.json'
ARMS = ('stock', 'h1', 'raw_c41', 'guarded_rank1', 'real_rank1', 'shuffle_rank1',
        'real_absent_rank2', 'shuffle_absent_rank2')
STRATA = ('different_formula_top5', 'terminal_6_25', 'absent')
COMPARISONS = (('stock', 'stock'), ('h1', 'stock'), ('raw_c41', 'stock'),
               *((arm, 'h1') for arm in ARMS[3:]),
               ('real_rank1', 'shuffle_rank1'), ('real_absent_rank2', 'shuffle_absent_rank2'))
POLICY = (
    'Retain all six sealed strict H1 actions. Test the original C41 head only on other queries when it is '
    'at ranks 6–25, has a different formula within ranks 2–5, or is absent. A protected APEX or library '
    'head, incomplete stage or failure to reproduce the full ordered multi-energy measured spectrum in '
    'both native workers abstains. The unconditional eligible-head and raw C41 arms are diagnostics. '
    'The authentic head must be in each model top two and exceed incumbent score by at least 5% of '
    'each q90–q10 common literal score span. A nonzero deterministic shift of whole ICE/GL score pairs '
    'within each query is the evidence control. A present challenger swaps with the incumbent, while '
    'an absent challenger can be inserted at the first or second position in separate arms at equal width. '
    'Evaluate exact source-held E180121. No labels in blind prediction and no new model requests.'
)


def read_json(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Unexpected exact archive digest for {path.name}')
    return json.loads(raw)


def frozen_h1():
    path = public_grade.REFS / '075-e180121-v80-archived-pooled-head-blind-2026-11-30.json'
    receipt = json.loads(path.read_bytes())
    result = receipt['result']
    ref = f'{OWNER}/{h1.SLUGS["blind"]}/1'
    if ((receipt['ref'], receipt['status'], receipt['kaggle_status']) != (ref, 'VERIFIED_BLIND', 'COMPLETE')
            or sha256((json.dumps(result, allow_nan=False) + '\n').encode()).hexdigest() != receipt['aggregate_sha256']
            or (result['status'], result['cases'], result['eligible'], result['no_labels'],
                result['new_model_requests'], result['competition_submission']) != ('sealed', 121, 11, True, 0, False)
            or result['counts']['same_scans']['native_swaps'] != 6 or result['counts'].get('dropped_scans')):
        raise ValueError('Expected the exact verified strict H1 archive')
    return dict(ref=ref, pin=receipt['aggregate_sha256'], plan=result['plan_sha256'],
                archive=result['archive_ref'], stock=result['stock_sha256'])


def read_h1(inputs, contract, stock):
    path = file_for(inputs, contract['ref'], H1_SEAL)
    h1_seal = read_json(path, contract['pin'])
    if ((h1_seal['status'], h1_seal['archive_ref'], h1_seal['stock_sha256'], h1_seal['plan_sha256'])
            != ('sealed', contract['archive'], contract['stock'], contract['plan'])):
        raise ValueError('The H1 seal must commit to the identical original stock')
    previous = read_json(path.with_name(H1_PLAN), contract['plan'])
    if previous.keys() != stock.keys() or sum(bool(value['native']) for value in previous.values()) != 6:
        raise ValueError('Unexpected H1 roster or action count')
    for mid, item in previous.items():
        slot = item['native']
        if (item['size'] != len(stock[mid]) or type(slot) is not int
                or (slot and (item['group'] != 'same_scans' or not 2 <= slot <= min(5, item['size'])))):
            raise ValueError('Original H1 changed a protected or missing slot')
    return {mid: item['native'] for mid, item in previous.items()}


def common_decision(mid, incumbent, challenger, ice, glacier):
    from numpy import quantile

    common = sorted(ice.keys() & glacier.keys())
    if len(common) < 5 or incumbent not in common or challenger not in common:
        return None, False, False
    pairs = [(ice[key], glacier[key]) for key in common]
    lo, hi = quantile(pairs, [.10, .90], axis=0)
    spans = hi - lo
    if any(not isfinite(span) or span <= 0 for span in spans):
        return None, False, False
    left, right = common.index(incumbent), common.index(challenger)

    def passes(a, b):
        return all(pairs[b][lane] - pairs[a][lane] >= .05 * span
                   and sum(pair[lane] > pairs[b][lane] for pair in pairs) < 2
                   for lane, span in enumerate(spans))

    offset = 1 + int(sha256(mid.encode()).hexdigest()[:16], 16) % (len(common) - 1)
    return len(common), passes(left, right), passes((left + offset) % len(common), (right + offset) % len(common))


def make_orders(stock, c41, h1_slot, stratum, guarded, real, shuffled):
    base = list(stock)
    if h1_slot:
        base[0], base[h1_slot - 1] = base[h1_slot - 1], base[0]
    if not guarded:
        return dict(zip(ARMS, (stock, base, c41, base, base, base, base, base), strict=True))
    challenger = c41[0]
    promoted = list(base)
    absent_second = list(base)
    if stratum == 'absent':
        promoted = [challenger, *base[:-1]]
        if len(base) > 1:
            absent_second = [base[0], challenger, *base[1:-1]]
    else:
        slot = base.index(challenger)
        promoted[0], promoted[slot] = promoted[slot], promoted[0]
    return dict(zip(ARMS, (stock, base, c41, promoted, promoted if real else base,
                           promoted if shuffled else base, absent_second if real else base,
                           absent_second if shuffled else base), strict=True))


def blind():
    if any(inputs.rglob('e180_not_in_train.parquet')) or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('Scoring truth must stay detached from the recovery plan')
    root, files = archive_manifest(inputs, CONFIG)
    stock, c41, scans, protected, lanes, _ = load_panel(CONFIG)
    if files['koushik_stock.csv'] != H1['stock'] or c41.keys() != stock.keys():
        raise ValueError('Unexpected original C41 or terminal stock')
    h1_slots = read_h1(inputs, H1, stock)
    gpu = read_json(root / 'pc_guard_gpu_archive.json', CONFIG['gpu'])
    actions = read_json(root / 'pc_guard_blind_actions.json', files['pc_guard_blind_actions.json'])
    npx_applied = gpu['stage_status']['npx'] == 'applied'
    if (gpu['stage_status']['npx'] not in ('applied', 'gate failed: original bytes kept')
            or gpu['stage_status']['e180x'] != 'applied' or stock.keys() != actions.keys()):
        raise ValueError('Unexpected original route completion status')

    identify, rows, counts = identity_function(), {}, defaultdict(Counter)
    for mid, originals in sorted(stock.items()):
        terminal = list(map(identify, originals))
        early = list(dict.fromkeys(key for literal in c41[mid] if (key := identify(literal)) is not None))
        if not terminal or len(terminal) > 25 or None in terminal or len(terminal) != len(set(terminal)) or len(early) > 25:
            raise ValueError('Original metric slate has an invalid budget or identity')
        position, stratum = None, 'same_missing_or_local'
        candidate = c41[mid][0] if c41[mid] else None
        candidate_identity = identify(candidate) if candidate else None
        if candidate_identity is not None:
            position = terminal.index(candidate_identity) if candidate_identity in terminal else None
            if position is None:
                stratum = 'absent'
            elif position >= 5:
                stratum = 'terminal_6_25'
            elif position > 0 and (formula(originals[0]) and formula(originals[position])
                                   and formula(originals[0]) != formula(originals[position])):
                stratum = 'different_formula_top5'
        if stratum in STRATA and (not early or early[0] != candidate_identity):
            raise ValueError('C41 candidate is different from its original rank-one identity')
        guarded = (stratum in STRATA and not h1_slots[mid] and not protected[mid]
                   and (not npx_applied or actions[mid]['complete_stages'] is True))
        measured = [scan for _, scan in scans[mid]]
        selected = selected_scans(scans[mid]) if guarded else []
        exact = bool(selected and selected == scans[mid] and all(
            lanes[model][0].get(mid, {}).get('spectra') == measured for model in MODELS))
        support, real, shuffled = None, False, False
        if exact:
            literal = candidate if position is None else originals[position]
            ice, glacier = (lanes[model][1].get(mid, {}) for model in MODELS)
            support, real, shuffled = common_decision(mid, originals[0], literal, ice, glacier)
        orders = make_orders(terminal, early, h1_slots[mid], stratum, guarded and exact, real, shuffled)
        rows[mid] = dict(orders={arm: list(map(identity_digest, order)) for arm, order in orders.items()},
                         c41_head=identity_digest(candidate_identity) if candidate_identity is not None else None,
                         stratum=stratum, guarded=guarded, exact=exact, common=support,
                         real=real, shuffled=shuffled)
        counts[stratum].update(cases=1, guarded=guarded, exact=exact, scoreable=support is not None,
                               real=real, shuffled=shuffled, h1=bool(h1_slots[mid]))
    plan_pin = emit(out / PLAN, rows)
    report = dict(status='sealed', policy=POLICY, cases=CONFIG['cases'], scans=CONFIG['scans'],
                  archive=CONFIG['archive'], stock_sha256=H1['stock'], h1=H1, plan_sha256=plan_pin,
                  counts={name: dict(group) for name, group in counts.items()}, no_labels=True,
                  new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(aggregate_sha256=emit(out / SEAL, report), **report)), flush=True)


def assess(rows):
    if not rows:
        return {'cases': 0}
    reach = {}
    for label, predicate in (('all', lambda row: True), ('guarded', lambda row: row['guarded']),
                             ('exact', lambda row: row['exact']), ('scoreable', lambda row: row['scoreable'])):
        group = [row for row in rows if predicate(row)]
        hits = [row for row in group if row['c41_head_true']]
        reach[label] = dict(cases=len(group), c41_head_true=len(hits), top25_misses=sum(not row['h1'] for row in hits),
                            prior_rank2_25=sum(2 <= row['h1'] <= 25 for row in hits),
                            promotion_ceiling_per_cohort_case=sum(1. - (1. / row['h1'] if row['h1'] else 0.)
                                                                  for row in hits) / len(rows))
    metrics = {}
    for arm, baseline in COMPARISONS:
        record = summary(rows, arm, baseline)
        for endpoint in record['cutoffs'].values():
            endpoint.update(gained=len(endpoint['gained']), lost=len(endpoint['lost']))
        record.update(actions=sum(row['changed'][arm, baseline] for row in rows),
                      origin_miss_recovered=sum(not row['h1'] and bool(row[arm]) for row in rows),
                      origin_miss_new_first=sum(not row['h1'] and row[arm] == 1 for row in rows))
        metrics[f'{arm}_vs_{baseline}'] = record
    return dict(cases=len(rows), reach=reach, metrics=metrics)


def grade(blind_pin):
    path = file_for(inputs, BLIND_REF, RECOVERY_SEAL)
    sealed = read_json(path, blind_pin)
    if ((sealed['status'], sealed['policy'], sealed['cases'], sealed['scans'], sealed['archive'],
         sealed['stock_sha256'], sealed['h1'], sealed['no_labels'], sealed['new_model_requests'], sealed['competition_submission'])
            != ('sealed', POLICY, CASES, SCANS, CONFIG['archive'], H1['stock'], H1, True, 0, False)):
        raise ValueError('The independent score requires the original blinded experiment contract')
    plan = read_json(path.with_name(PLAN), sealed['plan_sha256'])
    root, files = archive_manifest(inputs, CONFIG)
    stock = original_slates(checked(root / 'koushik_stock.csv', files['koushik_stock.csv']).read_bytes())
    c41 = read_json(root / CONFIG['early'], files[CONFIG['early']])['pubchem']
    h1_slots = read_h1(inputs, H1, stock)
    truth, binding, truth_pin = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                       TRUTH['compact_ref'], TRUTH['compact_sha256'])
    if (files['koushik_stock.csv'] != H1['stock'] or stock.keys() != c41.keys() or stock.keys() != truth.keys()
            or stock.keys() != plan.keys() or truth_pin != TRUTH_SHA
            or binding != dict(exact_compact_scan_bindings=SCANS, distinct_peak_signatures=SCANS,
                               ambiguous_scan_signatures=0)):
        raise ValueError('The independent scoring roster, archive or public truth commitment changed')
    identify, rows, counts = identity_function(), [], defaultdict(Counter)
    for mid, choice in sorted(plan.items()):
        terminal = [identity_digest(identify(literal)) for literal in stock[mid]]
        original_pc = c41[mid]['pc']
        primary = identify(original_pc[0]) if original_pc else None
        c41_head = identity_digest(primary) if primary is not None else None
        early = list(dict.fromkeys(identity_digest(official) for literal in original_pc
                                   if (official := identify(literal)) is not None))
        if (c41_head != choice['c41_head'] or choice['guarded'] and choice['stratum'] not in STRATA
                or choice['exact'] and not choice['guarded'] or choice['common'] is not None and not choice['exact']
                or (choice['real'] or choice['shuffled']) and not choice['common']):
            raise ValueError('The C41 head and blinded eligibility did not reproduce')
        expected = make_orders(terminal, early, h1_slots[mid], choice['stratum'], choice['guarded'] and choice['exact'],
                               choice['real'], choice['shuffled'])
        if (expected != choice['orders'] or any(len(order) != len(set(order)) for order in expected.values())
                or any(len(expected[arm]) != len(terminal) for arm in ARMS if arm != 'raw_c41')):
            raise ValueError('A frozen C41 intervention changed ordering, identity or budget')
        counts[choice['stratum']].update(cases=1, guarded=choice['guarded'], exact=choice['exact'],
                                        scoreable=choice['common'] is not None, real=choice['real'],
                                        shuffled=choice['shuffled'], h1=bool(h1_slots[mid]))
        answer = identity_digest(truth[mid]['identity'])
        ranks = {arm: order.index(answer) + 1 if answer in order else 0 for arm, order in expected.items()}
        rows.append(dict(molecule_id=mid, scaffold=truth[mid]['scaffold'] or mid, **ranks,
                         changed={pair: expected[pair[0]] != expected[pair[1]] for pair in COMPARISONS},
                         c41_head_true=answer == c41_head, stratum=choice['stratum'], guarded=choice['guarded'],
                         exact=choice['exact'], scoreable=choice['common'] is not None))
    if {name: dict(group) for name, group in counts.items()} != sealed['counts']:
        raise ValueError('The scored cohort did not reproduce its frozen blind eligibility')
    panels = {'all': assess(rows)} | {part: assess([row for row in rows if row['stratum'] == part]) for part in STRATA}
    controls = read_json(file_for(inputs, H1_SCORE['ref'], H1_SCORE['file']), H1_SCORE['pin'])
    if controls['roster_truth_sha256'] != truth_pin or controls['stock_csv_sha256'] != H1['stock']:
        raise ValueError('The original independent H1 grade has a different cohort')
    old = controls['metrics']['all']['comparisons']
    for name, previous in (('stock_vs_stock', 'stock_vs_stock'), ('h1_vs_stock', 'native_vs_stock')):
        scored, committed = panels['all']['metrics'][name], old[previous]
        if (abs(scored['mrr25'] - committed['mrr25']) > 1e-12
                or any(endpoint != committed['cutoffs'][str(k)] for k, endpoint in scored['cutoffs'].items())):
            raise ValueError('Detached score did not reproduce original stock and strict H1 outcomes')
    result = dict(status='scored', policy=POLICY, cases=CASES, scans=SCANS, original_rank_parity=len(rows),
                  strict_h1_verified=True, stock_sha256=H1['stock'], roster_truth_sha256=truth_pin,
                  blind_seal_sha256=blind_pin, panels=panels, competition_submission=False, new_model_requests=0,
                  labels_exported=False, individual_rows_exported=False)
    print(json.dumps(dict(aggregate_sha256=emit(out / RESULT, result), cases=CASES)), flush=True)


def build(stage, out, blind_pin=None):
    cfg = held.frozen_config()
    h1_inputs = frozen_h1()
    if cfg['archive'] != h1_inputs['archive']:
        raise ValueError('The rank recovery and strict H1 must start from one archived terminal')
    common = run_path(str(held.FRONTIER / 'virtual_np/build.py'))
    constants = dict(CONFIG=cfg, H1=h1_inputs, H1_SEAL=h1.SEAL, H1_PLAN=h1.PLAN, NATIVE_FILES=held.NATIVE_FILES,
                     POLICY=POLICY, SEAL=SEAL, PLAN=PLAN, RESULT=RESULT, ARMS=ARMS, STRATA=STRATA)
    mounts = [cfg['archive'], cfg['bridge'], h1_inputs['ref']]
    datasets = [common['WHEEL'] + '/1']
    files = HERE / 'sim_pair_real_blind.py'
    catalog = held.FRONTIER / 'formula_fiddle/catalog_prior.py'
    specs = (functions(catalog, ('emit',)), *map(getsource, (read_json, read_h1, make_orders, identity_digest)),
             getsource(held.archive_manifest))
    if stage == 'blind':
        constants.update(MODELS=split.forward.MODELS)
        runtime = (
            'import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
            'from math import isfinite\nfrom pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")',
            common['METRIC_BOOTSTRAP'], held.declarations(constants), functions(files, ('file_for', 'checked', 'original_slates')),
            functions(held.FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            functions(HERE / 'e18096_v80_c41_physical_head.py', ('formula', 'bridge_scans', 'payload_file')),
            functions(catalog, ('digest',)), functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
            *map(getsource, (split.native.read_lane, split.load_panel)), 'load_configured_panel = load_panel',
            getsource(held.load_panel), *map(getsource, (split.native_key, split.selected_scans, common_decision)),
            *specs, getsource(blind), 'blind()',
        )
        outputs = [SEAL, PLAN]
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Score requires the exact label-free recovery seal SHA256')
        truth = public_grade.verified_truth()
        score_ref = f'{OWNER}/{h1.SLUGS["grade"]}/1'
        receipt = json.loads((public_grade.REFS / '075-e180121-v80-archived-pooled-head-score-2026-11-30.json').read_bytes())
        if ((receipt['ref'], receipt['status'], receipt['kaggle_status'], receipt['result']['blind_seal_sha256'])
                != (score_ref, 'VERIFIED', 'COMPLETE', h1_inputs['pin'])):
            raise ValueError('Expected the verified independent strict H1 score')
        constants.update(BLIND_REF=f'{OWNER}/{SLUGS["blind"]}/1', TRUTH=truth, TRUTH_SHA=public_grade.TRUTH_SHA,
                         H1_SCORE=dict(ref=score_ref, pin=receipt['aggregate_sha256'], file=h1.RESULT),
                         COMPARISONS=COMPARISONS, RECOVERY_SEAL=constants.pop('SEAL'))
        runtime = (
            'import csv,re\nfrom collections import Counter,defaultdict\nfrom io import StringIO',
            *proof.proof_runtime(common, 'public'), 'out=Path("/kaggle/working")',
            held.declarations(constants), functions(files, ('file_for', 'original_slates')),
            functions(HERE / 'npx_head_protection.py', ('summary',)), *specs,
            getsource(assess), getsource(grade), f'grade({blind_pin!r})',
        )
        mounts.extend((constants['BLIND_REF'], score_ref))
        datasets.append(truth['compact_ref'])
        outputs = [RESULT]
    code = '\n\n'.join(runtime) + '\n'
    slug = SLUGS[stage]
    compile(code, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, metadata, code.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=1200))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=SLUGS)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--blind-pin')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
