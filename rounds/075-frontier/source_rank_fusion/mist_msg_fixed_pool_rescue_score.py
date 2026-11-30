"""Package a retrospective one-candidate replay into the pinned MassBank v80 terminal."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import mist_msg_fixed_pool_score as fixed


SLUG = fixed.prediction.SLUG + '-rescue-score'
BLIND_SLUG = fixed.prediction.SLUG + '-rescue-blind'
SEALED_SCORE_SLUG = 'enveda-075-mist-msg-rescue-sealed-score'
REPORT = 'mist_msg_fixed_pool_rescue_score.json'
ROWS = 'mist_msg_fixed_pool_rescue_rows.csv'
PLAN_SEAL = 'mist_msg_fixed_pool_rescue_seal.json'
PLAN_ORDERS = 'mist_msg_fixed_pool_rescue_orders.json'
CHOICES = ('aug_real', 'aug_shift', 'c34_stock')
SLOTS = (6, 25)
RULE = dict(version='sealed-c34-augmentation-rescue-v1', c34_same_formula_stock_limits=(4, 20),
            augmented_rank_limit=3, minimum_gain_over_c34=3, minimum_lead_over_other_view=4,
            peak_mz_shift_da=fixed.prediction.SHIFT, minimum_paired_scans=1, terminal_budget=25,
            insertion_ranks=SLOTS, exclude_protected=True, require_terminal_head_formula=True,
            trigger='either directional evidence nominates a new candidate; use C34 stock for a missing direction',
            stock_control='first eligible same-formula candidate in the original C34 order',
            tie_break='sealed order; original C34 position for model ties')
SCOPE = ('Retrospective on the previously scored MassBank 110 panel and historical C34 lists. '
         'Both augmented views are paired ScaledMIST orders from identical scan metadata and candidate slots. '
         'No refit, rescore, independent generalization estimate, or competition submission.')


def choose_nominees(terminal, c34, item, orders, protected, identify):
    if protected:
        return 'protected', {}
    if len(terminal) != RULE['terminal_budget']:
        return 'different_terminal_budget', {}
    if molecular_formula(terminal[0]) != molecular_formula(c34[0]):
        return 'different_head_formula', {}
    if item['n_scan_pairs'] < RULE['minimum_paired_scans']:
        return 'no_paired_scans', {}

    terminal_ids = set(map(identify, terminal))
    slots = item['slots']
    first, last = RULE['c34_same_formula_stock_limits']
    eligible = [index for index in slots[first - 1:last] if identify(c34[index]) not in terminal_ids]
    if not eligible:
        return 'no_new_stock_corroboration', {}
    relative = {arm: {order[slot]: rank for rank, slot in enumerate(slots, 1)}
                for arm, order in orders.items() if arm in ('stock', *CHOICES[:2])}
    directional = {}
    real, shifted = CHOICES[:2]
    for arm, other in ((real, shifted), (shifted, real)):
        nominees = [index for index in eligible
                    if relative[arm][index] <= RULE['augmented_rank_limit']
                    and relative['stock'][index] - relative[arm][index] >= RULE['minimum_gain_over_c34']
                    and relative[other][index] - relative[arm][index] >= RULE['minimum_lead_over_other_view']]
        if nominees:
            directional[arm] = min(nominees, key=relative[arm].__getitem__)
    if not directional:
        return 'no_directional_evidence', {}
    choices = {}
    for arm in CHOICES:
        index = directional.get(arm, eligible[0])
        choices[arm] = dict(c34_index=index, directional=arm in directional,
                            **{f'{view}_same_formula_rank': positions[index] for view, positions in relative.items()})
    return 'matched_budget', choices


def plan_rescue(inputs, config, identify):
    location = file_for(inputs, config['prediction_ref'], SEAL)
    sealed = json.loads(checked(location, config['prediction_sha256']))
    if (sealed != config['expected_seal'] or not sealed['no_labels'] or sealed['competition_submission']
            or sealed['policy'] != POLICY or sealed['status'] != 'sealed'):
        raise ValueError('Expected the verified label-free ScaledMIST prediction seal')
    output = json.loads(checked(location.with_name(PREDICTIONS), sealed['predictions_sha256']))['mb110']
    frozen = json.loads(checked(file_for(inputs, BLIND_REF, BLIND_SEAL), sealed['pins']['blind_seal']))
    stock = config['stock']
    expected = frozen['inputs']['mb110']
    if (expected['ref'] != stock['ref'] or expected['seal_sha256'] != stock['seal_sha256']
            or expected['files'][stock['file']] != stock['sha256']):
        raise ValueError('The original v80 terminal stock archives differ')
    stocks = original_slates(checked(file_for(inputs, stock['ref'], stock['file']), stock['sha256']))
    pools = read_cases(inputs, sealed['pins'], identify)
    if len(stocks) != CASES or stocks.keys() != output.keys():
        raise ValueError('The original MassBank terminal or paired prediction roster changed')

    actions, keys, originals, verified = {}, {}, {}, Counter()
    for mid, terminal in stocks.items():
        if terminal != pools['mb110', mid, 'terminal'][0] or set(output[mid]) != {'terminal', 'c34'}:
            raise ValueError('Missing historical C34 lane or changed selected original v80 terminal')
        decoded = {}
        for lane in ('terminal', 'c34'):
            slate, slots, protected, scans = pools['mb110', mid, lane]
            item = output[mid][lane]
            orders = evaluate_orders(item, slate, slots, protected, scans)
            identities = list(map(identify, slate))
            if None in identities or len(set(identities)) != len(identities):
                raise ValueError('A sealed lane has non-unique official identities')
            keys[mid, lane] = identities
            originals[mid, lane] = (orders, protected, item['n_scan_pairs'])
            decoded[lane] = (item, orders)
            prefix = 'mb110/' + lane + '/'
            verified[prefix + 'cases'] += 1
            if item['n_scan_pairs']:
                verified[prefix + 'changed_eligible'] += 1
                for arm in ARMS[1:]:
                    verified[prefix + arm + '_changed'] += orders[arm] != orders['stock']
        c34 = pools['mb110', mid, 'c34'][0]
        item, orders = decoded['c34']
        actions[mid] = choose_nominees(terminal, c34, item, orders, originals[mid, 'terminal'][1], identify)
    if dict(verified) != {key: value for key, value in sealed['summary'].items() if key.startswith('mb110/')}:
        raise ValueError('MassBank reconstructed action counts differ from the seal')
    return actions, keys, originals


def seal_rescue(inputs, out, config):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    actions, _, _ = plan_rescue(inputs, config, identity_function())
    raw = json.dumps(actions, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    (out / PLAN_ORDERS).write_bytes(raw)
    counts = Counter(status for status, _ in actions.values())
    directions = {arm: sum(choices.get(arm, {}).get('directional', False) for _, choices in actions.values())
                  for arm in CHOICES[:2]}
    differences = {arm: sum(choices[arm]['c34_index'] != choices['c34_stock']['c34_index']
                            for _, choices in actions.values() if choices) for arm in CHOICES[:2]}
    report = dict(status='sealed', cases=len(actions), competition_submission=False, labels_mounted=False,
                  model_requests=0, rule=RULE, inputs=config['provenance'], action_status=dict(sorted(counts.items())),
                  directional=directions, differs_from_c34_control=differences, plan_sha256=sha256(raw).hexdigest())
    (out / PLAN_SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, allow_nan=False), flush=True)


def trial_ranks(terminal, c34, nominees, truth):
    stock = terminal.index(truth) + 1 if truth in terminal else 0
    result = {'stock': stock}
    for arm in CHOICES:
        if not nominees:
            result.update({f'{arm}_at{rank}': stock for rank in SLOTS})
            continue
        candidate = c34[nominees[arm]['c34_index']]
        for rank in SLOTS:
            trial = terminal[:rank - 1] + [candidate] + terminal[rank - 1:-1]
            if trial[:5] != terminal[:5] or candidate in terminal or len(trial) != len(terminal):
                raise ValueError('Replacement changed the untouched top five or the candidate budget')
            result[f'{arm}_at{rank}'] = trial.index(truth) + 1 if truth in trial else 0
    return result


def summarize_trials(rows):
    count = len({row['scaffold'] for row in rows})
    draws = np.random.default_rng(20261130).integers(0, count, (4096, count))
    assays, comparisons = {}, {}
    arms = ('stock', *(f'{arm}_at{slot}' for slot in SLOTS for arm in CHOICES))
    for arm in arms:
        ranks = [row[arm] for row in rows]
        assays[arm] = dict(mrr25=fsum(1. / rank for rank in ranks if rank) / len(rows), top1=ranks.count(1),
                           top5=sum(0 < rank <= 5 for rank in ranks), top25=sum(rank > 0 for rank in ranks))
    for slot in SLOTS:
        real, shifted, c34 = (f'{arm}_at{slot}' for arm in CHOICES)
        for arm, control in ((real, 'stock'), (shifted, 'stock'), (c34, 'stock'), (real, shifted), (real, c34)):
            score = compare(rows, arm, control, draws)
            for outcome in ('top1', 'top25'):
                score[outcome] = {key: value for key, value in score[outcome].items() if not key.endswith('_ids')}
            transitions = Counter(f'{row[control]}->{row[arm]}' for row in rows if row[control] != row[arm])
            score['truth_rank_transitions'] = dict(sorted(transitions.items()))
            comparisons[f'{arm}_vs_{control}'] = score
    return dict(cases=len(rows), scaffold_clusters=count, assays=assays, comparisons=comparisons)


def grade_rescue(inputs, out, config):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the competition RDKit')
    identify = identity_function()
    actions, keys, originals = plan_rescue(inputs, config, identify)
    plan_sha = sha256(json.dumps(actions, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    blind = config.get('blind_plan')
    if blind is not None:
        path = file_for(inputs, blind['ref'], PLAN_SEAL)
        seal = json.loads(checked(path, blind['seal_sha256']))
        if (seal != blind['result'] or seal['plan_sha256'] != plan_sha
                or seal['inputs'] != {key: config['provenance'][key] for key in seal['inputs']}):
            raise ValueError('Reconstructed nomination differs from the independent label-free seal')
        checked(path.with_name(PLAN_ORDERS), plan_sha)
    previous = config['grade']
    score_path = file_for(inputs, previous['ref'], previous['file'])
    score = json.loads(checked(score_path, previous['sha256']))
    if (score['status'] != 'scored' or score['competition_submission'] or score['rows_sha256'] != previous['rows_sha256']
            or score['prediction_ref'] != config['prediction_ref']
            or score['prediction_seal_sha256'] != config['prediction_sha256']
            or score['original_terminal_rank_parity']['mb110'] != CASES):
        raise ValueError('The earlier detached grade does not verify this prediction release')
    prior_rows = list(csv.DictReader(StringIO(checked(score_path.with_name(previous['rows']), previous['rows_sha256']).decode())))
    prior = {(row['molecule_id'], row['lane']): row for row in prior_rows if row['panel'] == 'mb110'}
    labels = label_data(file_for(inputs, LABEL_REF, 'labels.parquet').parent)
    if {row['molecule_id'] for row in labels} != actions.keys() or prior.keys() != keys.keys():
        raise ValueError('The measured candidate and detached label rosters differ')

    rows = []
    for label in labels:
        mid, source = label['molecule_id'], label['source']
        truth = identify(label['truth_smiles'])
        if truth is None or truth[0] != label['candidate_id']:
            raise ValueError('The original official MassBank identity could not be reproduced')
        for lane in ('terminal', 'c34'):
            slate = keys[mid, lane]
            order, protected, pairs = originals[mid, lane]
            position = slate.index(truth) if truth in slate else None
            expected = prior[mid, lane]
            if (expected['scaffold'] != 'mb110:' + label['scaffold'] or expected['protected'] != str(protected)
                    or int(expected['paired_scans']) != pairs
                    or any(int(expected[arm]) != (order[arm].index(position) + 1 if position is not None else 0)
                           for arm in ARMS)):
                raise ValueError('Exact terminal/C34 truth-rank parity with previous scored lanes failed')
        status, choices = actions[mid]
        ranks = trial_ranks(keys[mid, 'terminal'], keys[mid, 'c34'], choices, truth)
        witness = {f'{arm}_{field}': choices.get(arm, {}).get(field) for arm in CHOICES
                   for field in ('directional', 'stock_same_formula_rank', 'aug_real_same_formula_rank',
                                 'aug_shift_same_formula_rank')}
        for arm in CHOICES:
            witness[f'{arm}_c34_stock_rank'] = choices[arm]['c34_index'] + 1 if arm in choices else None
        rows.append(dict(panel='mb110', molecule_id=mid, source=source, scaffold=label['scaffold'], status=status,
                         paired_scans=originals[mid, 'c34'][2], c34_truth_stock_rank=int(prior[mid, 'c34']['stock']),
                         **witness, **ranks))

    all_metrics = summarize_trials(rows)
    expected_stock = score['metrics']['mb110/terminal']['assays']['stock']
    if any(expected_stock[key] != value for key, value in all_metrics['assays']['stock'].items()):
        raise ValueError('Aggregate original MassBank v80 metrics differ')
    active = [row for row in rows if row['status'] == 'matched_budget']
    family = {source: summarize_trials([row for row in rows if row['source'] == source]) for source in SOURCES}
    nominees = {}
    for arm in CHOICES:
        directional = [row for row in active if row[f'{arm}_directional'] is True]
        truth = [row for row in active if row[f'{arm}_c34_stock_rank'] == row['c34_truth_stock_rank']]
        gains = (row[f'{arm}_stock_same_formula_rank'] - row[f'{arm}_{arm}_same_formula_rank'] for row in directional)
        nominees[arm] = dict(directional=len(directional), c34_fallback=len(active) - len(directional) if arm != 'c34_stock' else 0,
                             differs_from_c34_control=sum(row[f'{arm}_c34_stock_rank'] != row['c34_stock_c34_stock_rank']
                                                          for row in active),
                             same_formula_stock_rank_gains=dict(sorted(Counter(gains).items())),
                             from_c34_stock_rank_over25=sum(row[f'{arm}_c34_stock_rank'] > 25 for row in active),
                             truth=len(truth), directional_truth=sum(row[f'{arm}_directional'] is True for row in truth),
                             truth_from_c34_stock_rank_over25=sum(row['c34_truth_stock_rank'] > 25 for row in truth))
    report = dict(status='scored', competition_submission=False, scope=SCOPE, rule=RULE, inputs=config['provenance'],
                  label_free_plan_sha256=plan_sha, verified_original_ranks={'terminal': CASES, 'c34': CASES},
                  action_status=dict(Counter(row['status'] for row in rows)), matched_actions=len(active),
                  matched_actions_by_source={source: sum(row['source'] == source for row in active) for source in SOURCES},
                  nominees=nominees,
                  metrics=all_metrics, metrics_by_source=family)
    if blind is None:
        file = out / ROWS
        with file.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        report['rows_sha256'] = sha256(file.read_bytes()).hexdigest()
    else:
        report.update(blind_seal_sha256=blind['seal_sha256'], individual_rows_exported=False)
    raw = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    (out / REPORT).write_bytes(raw)
    print(json.dumps(dict(result_sha256=sha256(raw).hexdigest(), **report), allow_nan=False), flush=True)


def build(out, stage='score'):
    prediction, blind, massbank = fixed.prediction, fixed.blind, fixed.massbank
    reference = json.loads((prediction.REFS / '075-mist-msg-fixed-pool-2026-11-30.json').read_bytes())
    previous = json.loads((prediction.REFS / '075-mist-msg-fixed-pool-score-2026-11-30.json').read_bytes())
    witness = json.loads((prediction.REFS / '075-c45-terminal-witness-2026-11-29.json').read_bytes())
    state, report = reference['stages']['blind'], previous['result']
    sent = state['result']
    if (state['ref'] != fixed.REF or previous['ref'] != f'{fixed.OWNER}/{fixed.SLUG}/1'
            or any(receipt['status'] != 'VERIFIED' or receipt['kaggle_status'] != 'COMPLETE' for receipt in (state, previous))
            or sent['policy'] != prediction.POLICY or not sent['no_labels'] or sent['competition_submission']
            or report['prediction_ref'] != fixed.REF or report['prediction_seal_sha256'] != state['result_sha256']
            or report['original_terminal_rank_parity']['mb110'] != massbank.CASES or witness['status'] != 'VERIFIED'):
        raise ValueError('Only independently verified predictions and the original detached score may be replayed')
    pin = witness['prediction']['inputs']['mb110']
    if pin['ref'] != massbank.BASE_REF or pin['files']['koushik_stock.csv'] != massbank.BASE_STOCK_PIN:
        raise ValueError('The replay must use the selected original v80 terminal')
    stock = dict(ref=pin['ref'], seal_sha256=pin['seal_sha256'], file='koushik_stock.csv',
                 sha256=pin['files']['koushik_stock.csv'])
    grade = dict(ref=previous['ref'], file=fixed.REPORT, sha256=previous['result_sha256'],
                 rows=fixed.ROWS, rows_sha256=report['rows_sha256'])
    provenance = dict(prediction=dict(ref=fixed.REF, manifest_sha256=state['result_sha256'],
                                      predictions_sha256=sent['predictions_sha256']),
                      frozen_spectra=dict(ref=blind.REF, manifest_sha256=sent['pins']['blind_seal'],
                                          sha256=sent['pins']['blind_output']),
                      v80_terminal=stock, c34=dict(ref=prediction.DEPTH_REF, sha256=prediction.DEPTH_SHA))
    config = dict(prediction_ref=fixed.REF, prediction_sha256=state['result_sha256'], expected_seal=sent,
                  stock=stock, grade=grade, provenance=provenance)
    here = fixed.HERE
    common = run_path(str(here.parent / 'virtual_np/build.py'))
    params = {key: getattr(prediction, key) for key in ('SEAL', 'PREDICTIONS', 'POLICY', 'DEPTH_REF', 'DEPTH_SHA', 'ARMS')}
    params.update(REPORT=REPORT, ROWS=ROWS, RULE=RULE, SCOPE=SCOPE, CHOICES=CHOICES, SLOTS=SLOTS,
                  BLIND_REF=blind.REF, BLIND_SEAL=blind.SEAL, CASES=massbank.CASES, SOURCES=massbank.SOURCES,
                  LABEL_REF=massbank.LABEL_REF, LABEL_PIN=massbank.LABEL_PIN, QUERIES_PIN=massbank.QUERIES_PIN)
    bindings = ('import csv,json,subprocess,sys\nimport numpy as np\nfrom collections import Counter,defaultdict\n'
                'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\n'
                'from math import fsum\nfrom pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    if stage == 'blind':
        for key in ('REPORT', 'ROWS', 'LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES', 'SCOPE'):
            params.pop(key)
        params.update(PLAN_SEAL=PLAN_SEAL, PLAN_ORDERS=PLAN_ORDERS)
        config.pop('grade')
        runtime_functions = (prediction.read_cases, fixed.evaluate_orders, choose_nominees, plan_rescue, seal_rescue)
        entry, slug, outputs = 'seal_rescue', BLIND_SLUG, [PLAN_SEAL, PLAN_ORDERS]
    else:
        params.update(PLAN_SEAL=PLAN_SEAL, PLAN_ORDERS=PLAN_ORDERS)
        provenance.update(labels=dict(ref=massbank.LABEL_REF, sha256=massbank.LABEL_PIN,
                                      queries_sha256=massbank.QUERIES_PIN), original_grade=grade)
        runtime_functions = (prediction.read_cases, massbank.label_data, fixed.original.compare, fixed.evaluate_orders,
                             choose_nominees, plan_rescue, trial_ranks, summarize_trials, grade_rescue)
        entry, slug, outputs = 'grade_rescue', SLUG, [REPORT, ROWS]
        if stage == 'sealed-score':
            blind_doc = prediction.REFS / '075-mist-msg-fixed-pool-rescue-blind-2026-11-30.json'
            receipt = json.loads(blind_doc.read_bytes())
            result = receipt['result']
            if (receipt['status'] != 'VERIFIED_BLIND' or receipt['kaggle_status'] != 'COMPLETE'
                    or receipt['ref'] != f'{fixed.OWNER}/{BLIND_SLUG}/1' or result['labels_mounted']
                    or result['competition_submission'] or result['cases'] != massbank.CASES
                    or result['inputs'] != {key: provenance[key] for key in result['inputs']}
                    or json.dumps(result['rule'], sort_keys=True) != json.dumps(RULE, sort_keys=True)):
                raise ValueError('Sealed grading requires the exact separately frozen candidate plan')
            config['blind_plan'] = dict(ref=receipt['ref'], seal_sha256=receipt['aggregate_sha256'], result=result)
            provenance['blind_plan'] = {key: config['blind_plan'][key] for key in ('ref', 'seal_sha256')}
            slug, outputs = SEALED_SCORE_SLUG, [REPORT]
    runtime = '\n\n'.join((bindings, common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in params.items()),
                          fixed.functions(here.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                          fixed.functions(here / 'c45_terminal_witness.py', ('molecular_formula',)),
                          fixed.functions(here / 'sim_pair_real_blind.py', ('checked', 'file_for', 'original_slates')),
                          *(getsource(fn) for fn in runtime_functions), f'{entry}(inputs,out,{config!r})\n'))
    compile(runtime, slug, 'exec')
    mounts = [entry['ref'] for entry in provenance.values()]
    meta = dict(id=f'{fixed.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                competition_sources=[], dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    settings = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(settings)
    return dict(ref=meta['id'] + '/1', mounts=mounts, outputs=outputs, rule=RULE, provenance=provenance,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(settings).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--stage', choices=('blind', 'score', 'sealed-score'), default='score')
    print(json.dumps(build(**vars(cli.parse_args()))))
