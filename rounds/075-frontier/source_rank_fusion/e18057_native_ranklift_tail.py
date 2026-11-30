"""Replay equally budgeted real, wrong and absolute-spectrum tail proposals on E18057."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SOURCE = '075-native-objective-e18057-slate-2026-11-29.json'
OWNER = 'jiyujia'
SLUG = 'enveda-075-e18057-native-ranklift-tail'
PARENT = 'jiyujia/enveda-075-native-objective-e18057-slate-adapt/1'
PARENT_SEAL = 'e18057_native_objective_slate_seal.json'
PARENT_ROWS = 'e18057_native_objective_slate_predictions.json'
BLIND_SEAL = 'e18057_native_ranklift_tail_seal.json'
BLIND_ROWS = 'e18057_native_ranklift_tail_predictions.json'
RESULT = 'e18057_native_ranklift_tail_score.json'
MODELS = ('adapt_all', 'adapt_head')
ROUTES = ('c34_mass_top5', 'catalog_top5', 'fiddle_top5', 'shifted_fiddle_top5')
PRIMARY_ROUTE = 'c34_mass_top5'
ARMS = ('stock', 'real_lift', 'wrong_lift', 'absolute_real')
HEAD, MAX_ADDITIONS, SUPPORT, RANK_CENSOR = 20, 5, 25, 101
CASES, MATCHED, SCANS = 57, 48, 159
POLICY = (
    'Use the sealed same-ion, same-collision-energy real/wrong paired scans and two frozen adapter models. '
    'An unseen candidate must be in the first 25 of each model for the positive view. To rank by lift, '
    'require positive rank gain in each model over the paired negative view, treating an unlisted top-100 '
    'identity as rank 101, then sort by worst-model gain and jointly supported absolute rank. '
    'Swap views for the symmetric wrong control. The absolute real arm uses the same positive-view eligibility '
    'and ranks by worst and summed positive ranks. Use the minimum available budget across all three arms, '
    'capped at five and the number of original slots after the first 20. Remove only the same number of '
    'last stock entries in each arm and protect the first 20. Unpaired cases retain stock. Grade each routed '
    'formula set separately; the primary route is original C34 mass top-five. The score is a mechanism diagnostic.'
)


def ranked_view(enclosure, view, identify):
    ordered = []
    for model in MODELS:
        literals = enclosure['by_model'][model][view]['neural']
        keys = list(map(identify, literals))
        if len(keys) >= RANK_CENSOR or len(set(keys)) != len(keys) or None in keys:
            raise ValueError('The sealed model view has invalid metric identities')
        ordered.append({key: (rank, literal) for rank, (key, literal) in enumerate(zip(keys, literals, strict=True), 1)})
    return ordered


def proposals(positive, negative, stock, lift):
    ranked = []
    for key in (positive[0].keys() & positive[1].keys()) - stock:
        positions = [pool[key][0] for pool in positive]
        if max(positions) > SUPPORT:
            continue
        prefix = ()
        if lift:
            gain = [pool.get(key, (RANK_CENSOR, ''))[0] - rank for pool, rank in zip(negative, positions, strict=True)]
            if min(gain) <= 0:
                continue
            prefix = (-min(gain),)
        ranked.append((*prefix, max(positions), sum(positions), positive[0][key][1]))
    return [item[-1] for item in sorted(ranked)]


def predict(out, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    if any(inputs.rglob('labels.parquet')):
        raise ValueError('The rank-lift replay is blind')
    path = mounted(PARENT.split('/')[1], PARENT_SEAL)
    proof = checked(path, pins['parent_seal'])
    if (proof['status'], proof['cases'], proof['scans'], proof['matched_queries'], proof['matched_scans'],
            proof['full_top'], proof['first_unchanged'], proof['labels_mounted'], proof['competition_submission'],
            proof['predictions_sha256']) != ('sealed', CASES, 201, MATCHED, SCANS, 100, HEAD, False, False, pins['parent_rows']):
        raise ValueError('Expected the exact frozen E18057 same-ion and same-energy replay')
    source = checked(path.with_name(PARENT_ROWS), pins['parent_rows'])
    if len(source) != CASES:
        raise ValueError('The parent slate roster changed')
    identify = identity_function()
    output, totals = {}, {route: Counter() for route in ROUTES}
    for query, item in sorted(source.items()):
        stock = item['stock']
        keys = set(map(identify, stock))
        if len(stock) > HEAD + MAX_ADDITIONS or not stock or any(not isinstance(literal, str) or not literal for literal in stock):
            raise ValueError('The archived stock slate has an invalid shape')
        if set(item['arms']) != set(ROUTES) or (query in item['wrong_donors']):
            raise ValueError('A sealed route or paired donor changed')
        routes = {}
        for route, enclosure in sorted(item['arms'].items()):
            pools = [[], [], []]
            if item['matched_scans']:
                real = ranked_view(enclosure, 'matched_real', identify)
                wrong = ranked_view(enclosure, 'matched_wrong', identify)
                pools = [proposals(real, wrong, keys, True), proposals(wrong, real, keys, True),
                         proposals(real, wrong, keys, False)]
            budget = min(MAX_ADDITIONS, max(0, len(stock) - HEAD), *(len(pool) for pool in pools))
            arms = {'stock': stock}
            for arm, pool in zip(ARMS[1:], pools, strict=True):
                arms[arm] = stock[:HEAD] + pool[:budget] + stock[HEAD:len(stock) - budget]
                totals[route][f'eligible_{arm}'] += len(pool)
            totals[route].update(active_queries=int(budget > 0), new_slots=budget)
            routes[route] = dict(budget=budget, rankings=arms)
        output[query] = dict(matched_scans=item['matched_scans'], routes=routes)
    if (sum(item['matched_scans'] > 0 for item in output.values()),
            sum(item['matched_scans'] for item in output.values())) != (MATCHED, SCANS):
        raise ValueError('The detached matched spectrum count changed')
    digest = emit(out / BLIND_ROWS, output)
    report = dict(status='sealed', competition_submission=False, no_labels=True, cases=CASES,
                  matched_cases=MATCHED, matched_scans=SCANS, source_ref=PARENT, parent_seal_sha256=pins['parent_seal'],
                  parent_rankings_sha256=pins['parent_rows'], predictions_sha256=digest, individual_labels_exported=False,
                  policy=POLICY, primary_route=PRIMARY_ROUTE, routes=totals)
    emit(out / BLIND_SEAL, report)


def summarize(rows):
    from math import fsum
    import numpy as np

    count = len(rows)
    if not count:
        return {'cases': 0}
    values, reciprocal = {}, {}
    for arm in ARMS:
        ranks = [row[arm] for row in rows]
        reciprocal[arm] = [1 / rank if rank else 0 for rank in ranks]
        values[arm] = dict(mrr25=fsum(reciprocal[arm]) / count, hits25=sum(rank > 0 for rank in ranks),
                           new_hits25=sum(rank > 0 and not row['stock'] for rank, row in zip(ranks, rows, strict=True)),
                           lost_hits25=sum(not rank and row['stock'] > 0 for rank, row in zip(ranks, rows, strict=True)))
    rng = np.random.default_rng(751130)
    samples = rng.integers(0, count, (4096, count))
    comparisons = {}
    for a, b in (('real_lift', 'wrong_lift'), ('real_lift', 'absolute_real'), ('real_lift', 'stock')):
        differences = np.subtract(reciprocal[a], reciprocal[b])
        comparisons[f'{a}_vs_{b}'] = dict(delta_mrr25=float(differences.mean()),
                                        paired_case_ci95=np.quantile(differences[samples].mean(axis=1), [.025, .975]).tolist())
    return dict(cases=count, active_cases=sum(row['budget'] > 0 for row in rows), slots=sum(row['budget'] for row in rows),
                arms=values, comparisons=comparisons)


def grade(out, pins):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    location = mounted(SLUG, BLIND_SEAL)
    seal = checked(location, pins['blind_seal'])
    if (seal['status'], seal['cases'], seal['matched_cases'], seal['matched_scans'], seal['no_labels'],
            seal['competition_submission'], seal['policy'], seal['source_ref'], seal['parent_seal_sha256'],
            seal['parent_rankings_sha256']) != ('sealed', CASES, MATCHED, SCANS, True, False, POLICY, PARENT,
                                                pins['parent_seal'], pins['parent_rows']):
        raise ValueError('Expected the exact blind paired-tail seal')
    predicted = checked(location.with_name(BLIND_ROWS), seal['predictions_sha256'])
    truth_path = mounted(pins['labels_ref'].split('/')[1], 'labels.parquet')
    if digest(truth_path) != pins['labels']:
        raise ValueError('The frozen independent score labels changed')
    labels = pq.read_table(truth_path, columns=['molecule_id', 'truth_smiles', 'truth_key', 'heavy',
                                               'generic_murcko']).to_pylist()
    if (len(labels) != CASES or len({row['generic_murcko'] for row in labels}) != CASES
            or set(predicted) != {row['molecule_id'] for row in labels}):
        raise ValueError('Each held query must carry its own scaffold')
    identify = identity_function()
    by_route, stock_hits = {route: [] for route in ROUTES}, 0
    observed_pairs = sum(item['matched_scans'] > 0 for item in predicted.values()), sum(
        item['matched_scans'] for item in predicted.values())
    if observed_pairs != (MATCHED, SCANS):
        raise ValueError('The frozen paired count changed at grading')
    for label in labels:
        truth = label['truth_key'], tuple(tuple(pair) for pair in json.loads(label['heavy']))
        if identify(label['truth_smiles']) != truth:
            raise ValueError('The independent truth identity cannot be reproduced')
        item = predicted[label['molecule_id']]
        if set(item['routes']) != set(ROUTES):
            raise ValueError('The frozen formula routes changed')
        alias_stocks = []
        for route, spec in item['routes'].items():
            budget, rankings = spec['budget'], spec['rankings']
            stock = rankings['stock']
            alias_stocks.append(stock)
            if (set(rankings) != set(ARMS) or not 0 <= budget <= min(MAX_ADDITIONS, max(0, len(stock) - HEAD))
                    or (not item['matched_scans'] and budget)):
                raise ValueError('An arm violated the fixed common budget')
            row = dict(budget=budget, matched=item['matched_scans'] > 0)
            stock_keys = set(map(identify, stock))
            for arm, literals in rankings.items():
                keys = list(map(identify, literals))
                if (len(keys) != len(stock) or literals[:HEAD] != stock[:HEAD]
                        or (arm != 'stock' and literals[HEAD + budget:] != stock[HEAD:len(stock) - budget])):
                    raise ValueError('A frozen arm changed original protected slots')
                if arm != 'stock':
                    added = set(keys[HEAD:HEAD + budget])
                    if len(added) != budget or None in added or added & stock_keys:
                        raise ValueError('A frozen arm proposed an invalid, repeated or already present identity')
                row[arm] = keys.index(truth) + 1 if truth in keys else 0
            by_route[route].append(row)
        if any(stock != alias_stocks[0] for stock in alias_stocks[1:]):
            raise ValueError('The original terminal list differs across routes')
        stock_hits += truth in set(map(identify, alias_stocks[0]))
    if stock_hits != 1:
        raise ValueError('Independent score must reproduce the one original terminal hit')
    result = {route: dict(all=summarize(rows), matched=summarize([row for row in rows if row['matched']]))
              for route, rows in by_route.items()}
    emit(out / RESULT, dict(status='scored', cases=CASES, matched_cases=MATCHED, matched_scans=SCANS,
                            competition_submission=False, no_individual_rows=True, original_terminal_hits25=stock_hits,
                            blind_seal_sha256=pins['blind_seal'], primary_route=PRIMARY_ROUTE, policy=POLICY,
                            routes=result))


def build(stage, out, blind_seal=None):
    receipt = json.loads((REFERENCES / SOURCE).read_bytes())
    prediction, original = receipt['adapted_prediction'], receipt['adapted_result']['result']
    if prediction['ref'] != PARENT or original['prediction_seal_sha256'] != prediction['sha256']:
        raise ValueError('Expected exact adapted replay receipt with independent score')
    pins = dict(parent_seal=prediction['sha256'], parent_rows=prediction['seal']['predictions_sha256'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    if stage == 'predict':
        if blind_seal is not None:
            raise ValueError('A blind run does not consume a second seal')
        slug, mounts, outputs = SLUG, [PARENT], [BLIND_SEAL, BLIND_ROWS]
        methods = ranked_view, proposals, predict
    else:
        if re.fullmatch('[a-f0-9]{64}', blind_seal or '') is None:
            raise ValueError('The grade requires the completed blind seal')
        labels = receipt['adapted_grade_package']['kernel_sources'][1]
        pins.update(blind_seal=blind_seal, labels_ref=labels, labels=original['labels_sha256'])
        slug, mounts, outputs = SLUG + '-score', [f'{OWNER}/{SLUG}/1', labels], [RESULT]
        methods = summarize, grade
    names = ('SLUG', 'PARENT', 'PARENT_SEAL', 'PARENT_ROWS', 'BLIND_SEAL', 'BLIND_ROWS', 'RESULT', 'MODELS', 'ROUTES',
             'PRIMARY_ROUTE', 'ARMS', 'HEAD', 'MAX_ADDITIONS', 'SUPPORT', 'RANK_CENSOR', 'CASES', 'MATCHED', 'SCANS', 'POLICY')
    helpers = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit'))
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
    entry = '\n\n'.join((
        'import json,sys,subprocess\nfrom collections import Counter\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'from pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={globals()[name]!r}' for name in names), helpers, identity,
        *map(getsource, methods), f'{stage}(out, {pins!r})',
    )) + '\n'
    compile(entry, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common['WHEEL']+'/1'], docker_image=common['IMAGE'])
    return write_package(out, metadata, entry.encode(), dict(device='CPU', outputs=outputs, pins=pins))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-seal')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
