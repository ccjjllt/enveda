"""Project the frozen MB110 mass-feasibility fit on stock and C41 E180121 slates."""

import argparse
import ast
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

import e180121_v80_c41_public_grade as historical
import e180121_v80_public_truth_proof as proof
import v80_c41_route_precedence as route
import v80_mass_feasibility_transfer as base
from e18096_v80_mass_feasibility import truth_with_calibration_group
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'zhuating'
SLUG = 'enveda-075-e180121-v80-mass-feasibility'
HELD_SEAL = 'e180121_v80_mass_feasibility_seal.json'
HELD_ORDERS = 'e180121_v80_mass_feasibility_orders.json'
HELD_SCORE = 'e180121_v80_mass_feasibility_score.json'
POLICY = (
    'Reproduce the original MB110 38-query fit and NP60 blind prediction bytes. Apply exactly the same '
    'first-five swap rule separately to the archived v80 terminal slate and the independently sealed '
    'C41 precedence slate on 299 measured protonated timsTOF acquisitions. Hold each slate membership '
    'fixed. Compare mass/rank, simple peak coverage, detailed feasibility and deterministic shifted '
    'peaks on both slates. Grade on independently bound E180121 source truth and exclude exact MB110 '
    'identity and nonempty generic scaffold overlaps from the primary score. E180121 and E18096 share '
    'the Enveda-180 source. No fitting or threshold selection on E180121 and no competition submission.'
)


def predict(calibration, cfg, original_fit, c41):
    if any(inputs.rglob('e180_not_in_train.parquet')) or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('The prediction must not mount target labels')
    acquisitions = read_bridge_metadata(inputs, cfg)
    archive_path = file_for(inputs, cfg['archive'], 'pc_guard_blind_seal.json')
    seal = read_json(archive_path, cfg['seal'])
    gpu = read_json(archive_path.with_name('pc_guard_gpu_archive.json'), cfg['gpu'])
    expected = ('sealed', cfg['cases'], cfg['scans'], cfg['query'])
    if (any((row['status'], row['cases'], row['scans'], row['query_sha256']) != expected for row in (seal, gpu))
            or (seal['stock_last'], seal['new_model_requests'], seal['bridge_sha256'], seal['gpu_archive_sha256'],
                gpu['source_sha256'], gpu['hashes']['koushik_stock.csv'])
            != (True, 0, cfg['bridge_pin'], cfg['gpu'], cfg['source'], cfg['stock_pin'])):
        raise ValueError('The sealed E180121 archive changed')

    stock = rankings(payload(archive_path.with_name('koushik_stock.csv'), cfg['stock_pin']))
    early = json.loads(payload(archive_path.with_name(cfg['early']), gpu['hashes'][cfg['early']]))['pubchem']
    previous = file_for(inputs, c41['ref'], C41_SEAL)
    previous_seal = read_json(previous, c41['seal'])
    if ((previous_seal['status'], previous_seal['panel'], previous_seal['input_archive'],
         previous_seal['stock_sha256'], previous_seal['no_labels'], previous_seal['orders_sha256'])
            != ('sealed', 'e180121', cfg['archive'], cfg['stock_pin'], True, c41['orders'])):
        raise ValueError('The earlier blind C41 precedence did not bind the exact archive')
    candidate_plan = read_json(previous.with_name(C41_PLAN), c41['orders'])
    if stock.keys() != acquisitions.keys() or stock.keys() != candidate_plan.keys() or stock.keys() != early.keys():
        raise ValueError('The stock, C41 and acquisition rosters differ')

    identify, context_lists = identity_function(), {'stock': stock, 'c41': {}}

    def token(literal):
        key = identify(literal)
        return identity_digest(key) if key is not None else None

    for mid, original in stock.items():
        pool = {token(literal): literal for literal in reversed(early[mid]['pc'])}
        pool.update({token(literal): literal for literal in original})
        identities = candidate_plan[mid]['orders']
        baseline, routed = identities['stock'], identities['c41_first']
        if (list(map(token, original)) != baseline or None in baseline or len(routed) != len(set(routed))
                or len(routed) != len(original) or not set(routed) <= pool.keys()):
            raise ValueError('The exact sealed C41 slates cannot be resolved from the original candidates')
        context_lists['c41'][mid] = [pool[key] for key in routed]

    bridge_path = file_for(inputs, cfg['bridge'], 'test.parquet')
    scans = scan_rows(BytesIO(payload(bridge_path, cfg['query'])), stock, cfg['scans'])
    with TemporaryDirectory() as folder:
        target = Path(folder)
        models, fit_groups = fit_and_predict(calibration, output_directory=target)
        original_fit_result = read_json(target / SEAL, original_fit['pin'])
        payload(target / ORDERS, original_fit['orders_pin'])
    if ((original_fit_result['fit_cases'], original_fit_result['fit_adducts'], original_fit_result['orders_sha256'],
         len(models), len(fit_groups)) != (38, {'[M+H]+': 38}, original_fit['orders_pin'], 3, 110)):
        raise ValueError('The original MB110 fit and held NP60 prediction must reproduce')

    predictions, actions, eligible = {}, {}, {}
    for context, slates in context_lists.items():
        rows = project_orders(scans, slates, models)
        predictions[context] = {mid: dict(item, stock=list(map(token, item['stock']))) for mid, item in rows.items()}
        actions[context] = {arm: sum(bool(row['swaps'][arm]) for row in rows.values()) for arm in ARMS}
        eligible[context] = sum(row['eligible'] for row in rows.values())
    report = dict(status='sealed', cases=cfg['cases'], scans=cfg['scans'], fit_cases=38, policy=TRANSFER_POLICY,
                  fit_np60_seal_sha256=original_fit['pin'], fit_np60_orders_sha256=original_fit['orders_pin'],
                  no_held_labels=True, query_sha256=cfg['query'], stock_sha256=cfg['stock_pin'],
                  c41_prior_seal_sha256=c41['seal'], c41_prior_orders_sha256=c41['orders'],
                  orders_sha256=dump(out / HELD_ORDERS, dict(predictions=predictions, fit_groups=fit_groups)),
                  actions=actions, eligible=eligible, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(seal_sha256=dump(out / HELD_SEAL, report), cases=report['cases'])), flush=True)


def grade(prediction_pin, cfg, original_fit, c41, score_pins):
    path = file_for(inputs, PREDICTION_REF, HELD_SEAL)
    seal = read_json(path, prediction_pin)
    if (seal['status'], seal['policy'], seal['cases'], seal['scans'], seal['fit_cases'], seal['fit_np60_seal_sha256'],
        seal['fit_np60_orders_sha256'], seal['query_sha256'], seal['stock_sha256'], seal['c41_prior_seal_sha256'],
        seal['c41_prior_orders_sha256'], seal['no_held_labels'], seal['competition_submission']) != (
            'sealed', TRANSFER_POLICY, CASES, SCANS, 38, original_fit['pin'], original_fit['orders_pin'], cfg['query'],
            cfg['stock_pin'], c41['seal'], c41['orders'], True, False):
        raise ValueError('The exact prediction provenance changed')
    frozen = read_json(path.with_name(HELD_ORDERS), seal['orders_sha256'])
    plan_path = file_for(inputs, c41['ref'], C41_PLAN)
    expected = read_json(plan_path, c41['orders'])
    compact, compact_pin, truth_pin, historical_parity = score_pins
    truth, binding, actual = read_public_assignment(inputs, cfg['bridge'], cfg['bridge_pin'], compact, compact_pin)
    if (actual != truth_pin or binding != dict(exact_compact_scan_bindings=SCANS, distinct_peak_signatures=SCANS,
                                              ambiguous_scan_signatures=0)
            or len(truth) != CASES or truth.keys() != expected.keys()):
        raise ValueError('The independent public peak-to-truth binding changed')
    fit_identity, fit_scaffold = (set(col) - {''} for col in zip(*frozen['fit_groups'], strict=True))
    contexts = {'stock': 'stock', 'c41': 'c41_first'}
    rows = {mid: dict(molecule_id=mid, scaffold=item['scaffold'] or mid, actions={},
                      disjoint=item['calibration_group'][0] not in fit_identity and
                               item['calibration_group'][1] not in fit_scaffold,
                      c41_changed=expected[mid]['orders']['stock'] != expected[mid]['orders']['c41_first'])
            for mid, item in truth.items()}
    for context, reference in contexts.items():
        candidates = frozen['predictions'][context]
        if candidates.keys() != truth.keys():
            raise ValueError('The blind arm has a different roster')
        for mid, item in candidates.items():
            slate, swaps = item['stock'], item['swaps']
            if not 1 <= len(slate) <= 25 or slate != expected[mid]['orders'][reference] or set(swaps) != set(ARMS):
                raise ValueError('The fixed candidate identities changed')
            answer = identity_digest(truth[mid]['identity'])
            for arm, slot in swaps.items():
                if (type(slot) is not int or (arm == 'stock' and slot)
                        or slot and (not item['eligible'] or not 2 <= slot <= min(5, len(slate)))):
                    raise ValueError('An arm violated the frozen first-five rule')
                order = list(slate)
                if slot:
                    order[0], order[slot - 1] = order[slot - 1], order[0]
                key = f'{context}_{arm}'
                rows[mid][key] = order.index(answer) + 1 if answer in order else 0
                rows[mid]['actions'][key] = bool(slot)
    all_rows = list(rows.values())
    primary = [row for row in all_rows if row['disjoint']]
    if {context: {arm: sum(row['actions'][f'{context}_{arm}'] for row in all_rows) for arm in ARMS}
            for context in contexts} != seal['actions']:
        raise ValueError('Blind action counts changed')
    metrics = {}
    for name, selected in (('all_descriptive', all_rows), ('primary_mb110_disjoint', primary),
                           ('primary_c41_changed', [row for row in primary if row['c41_changed']]),
                           ('primary_c41_unchanged', [row for row in primary if not row['c41_changed']])):
        comparisons = []
        for context in contexts:
            comparisons.extend((f'{context}_{arm}', f'{context}_stock') for arm in ARMS)
            comparisons.extend((f'{context}_feasibility', f'{context}_{arm}')
                               for arm in ('coverage', 'shifted_feasibility'))
        comparisons.extend((f'c41_{arm}', 'stock_stock') for arm in ('stock', 'coverage', 'feasibility'))
        totals = {}
        if selected:
            for arm, reference in comparisons:
                score = summary(selected, arm, reference)
                for entry in score['cutoffs'].values():
                    entry.update(gained=len(entry['gained']), lost=len(entry['lost']))
                totals[f'{arm}_vs_{reference}'] = score
        metrics[name] = dict(cases=len(selected), scores=totals,
                             actions={key: sum(row['actions'][key] for row in selected)
                                      for key in all_rows[0]['actions']})
    for context, parity in historical_parity.items():
        scores = metrics['all_descriptive']['scores'][f'{context}_stock_vs_stock_stock']
        if (abs(scores['mrr25'] - parity[0]) > 1e-12
                or tuple(scores['cutoffs'][k]['count'] for k in (1, 5, 25)) != tuple(parity[1:])):
            raise ValueError('An original detached stock or C41 score failed exact parity')
    report = dict(status='scored', cases=CASES, scans=SCANS, fit_cases=38, policy=TRANSFER_POLICY,
                  original_rank_parity=CASES, prediction_seal_sha256=prediction_pin, truth_sha256=actual,
                  c41_prior_seal_sha256=c41['seal'], fit_np60_seal_sha256=original_fit['pin'], metrics=metrics,
                  excluded_calibration_overlap=len(all_rows) - len(primary), held_labels_exported=False,
                  individual_rows_exported=False, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(result_sha256=dump(out / HELD_SCORE, report), cases=report['cases'])), flush=True)


def build(stage, out, blind_pin=None):
    owner, cfg = route.config('e180121')
    if owner != OWNER:
        raise ValueError('Expected the verified zhuating replay assets')
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    fit = json.loads((REFS / '075-v80-mass-feasibility-fit-2026-11-30.json').read_bytes())
    prior = json.loads((REFS / '075-e180121-c41-precedence-blind-2026-11-30.json').read_bytes())
    old = prior['result']
    if (fit['status'], fit['kaggle_status'], fit['result']['fit_cases'], fit['result']['fit_adducts']) != (
            'VERIFIED_FIT', 'COMPLETE', 38, {'[M+H]+': 38}):
        raise ValueError('Expected the verified original MB110 fit')
    if (prior['status'], prior['kaggle_status'], old['input_archive'], old['stock_sha256'], old['no_labels']) != (
            'VERIFIED_BLIND', 'COMPLETE', cfg['archive'], cfg['stock_pin'], True):
        raise ValueError('Expected the independently sealed C41 precedence arm')
    fit_pins = dict(pin=fit['aggregate_sha256'], orders_pin=fit['result']['orders_sha256'])
    c41 = dict(ref=prior['ref'], seal=prior['aggregate_sha256'], orders=old['orders_sha256'])
    constants = dict(CONFIG=cfg, ORIGINAL_FIT=fit_pins, C41=c41, C41_SEAL=route.SEAL, C41_PLAN=route.PLAN,
                     TRANSFER_POLICY=POLICY, HELD_SEAL=HELD_SEAL, HELD_ORDERS=HELD_ORDERS, HELD_SCORE=HELD_SCORE,
                     PREDICTION_REF=f'{OWNER}/{SLUG}/1')
    helpers = (functions(HERE / 'sim_pair_real_blind.py', ('file_for',)), getsource(route.recovery.read_json),
               getsource(route.recovery.identity_digest))
    datasets = [common['WHEEL'] + '/1']
    if stage == 'blind':
        with TemporaryDirectory() as folder:
            location = Path(folder) / 'original'
            original = base.build('fit', location)
            source = (location / 'run.py').read_text()
        prelude, invocation = source.rsplit('\nfit_and_predict(', 1)
        calibration, = (ast.literal_eval(arg) for arg in ast.parse('fit_and_predict(' + invocation).body[0].value.args)
        if calibration != fit['result']['config'] or original['mounts'] != fit['kernel_sources']:
            raise ValueError('The original MB110 fit package inputs changed')
        parts = (prelude, 'from hashlib import file_digest\nfrom tempfile import TemporaryDirectory',
                 *helpers, getsource(route.read_bridge_metadata), getsource(predict),
                 f'predict({calibration!r}, CONFIG, ORIGINAL_FIT, C41)')
        kernels = [*original['mounts'], cfg['archive'], cfg['bridge'], c41['ref']]
        slug, output = SLUG, HELD_SEAL
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Detached grading requires an independently verified blind seal digest')
        old_grade = json.loads((REFS / '075-e180121-c41-precedence-score-2026-11-30.json').read_bytes())
        result = old_grade['result']
        if (old_grade['status'], old_grade['kaggle_status'], result['blind_seal_sha256'], result['truth_sha256']) != (
                'VERIFIED_SCORE', 'COMPLETE', c41['seal'], historical.TRUTH_SHA):
            raise ValueError('Historical C41 scores must bind the exact independent roster')
        saved = result['groups']['all']['metrics']
        parity = {name: (item['mrr25'], *(item['cutoffs'][str(k)]['count'] for k in (1, 5, 25)))
                  for name, item in (('stock', saved['stock_vs_stock']), ('c41', saved['c41_first_vs_stock']))}
        qualified = historical.verified_truth()
        score_pins = (qualified['compact_ref'], qualified['compact_sha256'], historical.TRUTH_SHA, parity)
        constants.update(ARMS=base.ARMS)
        parts = (*proof.proof_runtime(common, 'public'), 'from collections import defaultdict\nout=Path("/kaggle/working")',
                 *helpers, functions(HERE / 'npx_head_protection.py', ('dump', 'summary')),
                 getsource(base.grouping_digest), getsource(truth_with_calibration_group),
                 'original_truth_row=truth_row\ntruth_row=truth_with_calibration_group',
                 getsource(grade), f'grade({blind_pin!r}, CONFIG, ORIGINAL_FIT, C41, {score_pins!r})')
        kernels = [constants['PREDICTION_REF'], cfg['bridge'], c41['ref']]
        datasets.append(qualified['compact_ref'])
        slug, output = SLUG + '-score', HELD_SCORE
    source = '\n\n'.join((*parts[:-1], '\n'.join(f'{k}={v!r}' for k, v in constants.items()), parts[-1])) + '\n'
    compile(source, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=kernels, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, meta, source.encode(), dict(observer_output=output,
                         held_labels_mounted=stage == 'grade', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
