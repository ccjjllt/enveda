"""Compare a frozen formula prior on the sealed E18057 PubChem C34 shortlists."""

import argparse
import json
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
from pathlib import Path
import re
from runpy import run_path

import los_full_fingerprint_rerank as source
import los_pubchem_full_source_fingerprint as full
from los_formula_reachability import neutral_formula
from los_prior_union_order import read_head
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-e18057-pubchem-formula-rrf'
SEAL = 'e18057_pubchem_formula_rank_fusion_seal.json'
PREDICTIONS = 'e18057_pubchem_formula_rank_fusion_predictions.json'
RESULT = 'e18057_pubchem_formula_rank_fusion_result.json'
ROWS = 'e18057_pubchem_formula_rank_fusion_rows.csv'
ARMS = ('c34', 'formula_rrf')
BUDGETS = ('top25', 'stock_head20_new5')
PRIMARY = 'native_10ppm/formula_rrf/top25'
RRF_K = 10
POLICY = (
    'Within each frozen formula or native-10-ppm view, pool only up to 100 officially unique archived structures '
    'from each of the four exact PubChem C34 proposal routes. Fix the literal of each official identity to its '
    'best original C34 score, with CID and literal tie-breaks. Compare unchanged global C34 order with equal '
    'reciprocal-rank fusion of the archived trained formula-only prior among represented formulas and each '
    'structure’s original C34 rank within its formula. Use k=10 for both ranks and original C34 order for ties. '
    'The formula model, prior order, candidate union, identity representatives and budget are frozen before '
    'grading. The only candidate inputs are the sealed shortlists. '
    'Primary is pure top25 in the native-10-ppm view. The head20/new5 arm holds the original first 20 and '
    'admits only identities absent from the entire original stock slate.'
)


def read_frozen(pins):
    path = mounted(pins['allfp'].split('/')[1], ALLFP_SEAL)
    seal = checked(path, pins['allfp_pin'])
    rankings = checked(path.with_name(ALLFP_ROWS), seal['rankings_sha256'])
    stock, stock_pin = original_stock()
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['source_rows'] != 856464
            or seal['full_bits'] != N_BITS or seal['native_ppm'] != PPM
            or seal['inputs']['strict_seal'] != pins['strict_pin']
            or seal['inputs']['proposal'] != pins['proposal_pin']
            or seal['inputs']['c34'] != C34_SEAL or seal['stock_payload_sha256'] != stock_pin):
        raise ValueError('The original all-source C34 rankings do not bind the expected blind source and stock')
    proposals_path = mounted(pins['proposal'].split('/')[1], PROPOSAL_SEAL)
    proposal_seal = checked(proposals_path, pins['proposal_pin'])
    proposals = checked(proposals_path.with_name(PROPOSAL_FILE), proposal_seal['proposal_sha256'])['per_query']
    if (proposal_seal['status'] != 'sealed' or proposal_seal['inputs']['query_manifest'] != QUERY_MANIFEST
            or proposal_seal['inputs']['koushik_seal'] != C34_SEAL):
        raise ValueError('The original formula proposals and stock use different anonymous queries')
    prior = read_head(pins)
    if not (len(rankings) == CASES and rankings.keys() == stock.keys() == proposals.keys() == prior.keys()):
        raise ValueError('The all-source C34, stock and prior query rosters differ')
    return rankings, stock, proposals, prior


@lru_cache(maxsize=30000)
def row_formula(literal):
    return neutral_formula(literal)


def rank_pool(routes, formulas, prior, stock, identify):
    from collections import Counter
    from fractions import Fraction
    from math import isfinite

    entries, route_sizes = {}, {}
    for name, lane in routes.items():
        records = lane['full_top100']
        if len(records) > FULL_LIMIT:
            raise ValueError('An archived proposal exceeds 100 C34 candidates')
        order, original = [], []
        identities = set()
        for candidate in records:
            score, cid, literal = (candidate[key] for key in ('full_score', 'source_ordinal', 'smiles'))
            formula, identity = row_formula(literal), identify(literal)
            if (not isfinite(score) or type(cid) is not int or cid < 1 or formula not in formulas[name]
                    or identity is None or identity in identities):
                raise ValueError('A sealed candidate does not have its published formula, C34 score and identity')
            identities.add(identity)
            tie_key = (-score, cid, literal)
            row = (tie_key, formula, identity)
            if entries.setdefault(literal, row) != row:
                raise ValueError('The same sequence literal has different frozen evidence across proposal routes')
            order.append(tie_key)
            original.append(literal)
        if (order != sorted(order) or lane['lots_top25'] != original[:STOCK_LIMIT]
                or lane['stock_head20_new5'] != conservative(stock, original, identify)):
            raise ValueError('An archived route does not replay the exact original C34 order and stock budget')
        route_sizes[name] = len(records)

    representatives = {}
    for row in sorted(entries.values()):
        representatives.setdefault(row[2], row)
    rows = list(representatives.values())
    available = {row[1] for row in rows}
    if len(prior) != len(set(prior)) or not available <= set(prior):
        raise ValueError('The formula-only prior does not cover the available fixed candidates')
    formula_ranks = {f: i for i, f in enumerate((f for f in prior if f in available), 1)}
    groups = Counter()
    rrf = []
    for tie_key, formula, _ in rows:
        groups[formula] += 1
        score = Fraction(1, RRF_K + formula_ranks[formula]) + Fraction(1, RRF_K + groups[formula])
        rrf.append((-score, tie_key))
    c34 = [row[0][2] for row in rows]
    reranked = [tie_key[2] for _, tie_key in sorted(rrf)]
    if len(c34) != len(set(c34)) or set(c34) != set(reranked):
        raise ValueError('Formula fusion changed the fixed physical candidate pool')
    orders = {arm: dict(top25=order[:STOCK_LIMIT], stock_head20_new5=conservative(stock, order, identify))
              for arm, order in zip(ARMS, (c34, reranked), strict=True)}
    return dict(pool=c34, arms=orders, represented_formulas=list(formula_ranks), route_sizes=route_sizes)


def predict(out, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    rankings, stock, proposals, prior = read_frozen(pins)
    rows = {}
    for q in sorted(stock):
        if (set(rankings[q]) != set(ROUTES) or set(proposals[q]) != set(ROUTES)
                or any(set(lane) != set(VIEWS) for lane in rankings[q].values())):
            raise ValueError(f'Unexpected original formula proposal routes or mass view for {q}')
        order = prior[q]['arms']['formula']
        if (len(order) != prior[q]['candidates'] or set(order) != set(prior[q]['arms']['mass'])
                or not all(set(route) <= set(order) for route in proposals[q].values())):
            raise ValueError(f'The prior order no longer covers the published proposal roster for {q}')
        views = {view: rank_pool({name: rankings[q][name][view] for name in ROUTES}, proposals[q], order, stock[q], identify)
                 for view in VIEWS}
        rows[q] = dict(stock=stock[q], views=views)
    pin = emit(out / PREDICTIONS, rows)
    seal = dict(status='sealed', cases=len(rows), policy=POLICY, primary=PRIMARY, inputs=pins,
                predictions_sha256=pin, new_model_requests=0, strict_source_rows_read=0,
                retained_union_slots={view: sum(len(row['views'][view]['pool']) for row in rows.values()) for view in VIEWS})
    emit(out / SEAL, seal)
    print(json.dumps(seal), flush=True)


def metrics(rows, key):
    ranks = [row[key] for row in rows]
    return dict(mrr25=sum(1 / rank for rank in ranks if rank) / len(ranks),
                top1=ranks.count(1), top5=sum(0 < rank <= 5 for rank in ranks), top25=sum(bool(rank) for rank in ranks))


def comparisons(rows):
    import numpy as np

    random = np.random.default_rng(18057)
    sample = random.integers(len(rows), size=(4000, len(rows)))
    result = dict(cases=len(rows), stock=metrics(rows, 'stock_rank'), views={})
    for view in VIEWS:
        result['views'][view] = arms = dict(archived_union_hits=sum(row[view + '__in_union'] for row in rows))
        for budget in BUDGETS:
            a, b = (f'{view}__{name}__{budget}' for name in ARMS)
            delta = np.asarray([(1 / row[b] if row[b] else 0.0) - (1 / row[a] if row[a] else 0.0) for row in rows])
            arms[budget] = dict(c34=metrics(rows, a), formula_rrf=metrics(rows, b), delta_mrr25=float(delta.mean()),
                                paired_scaffold_ci95=np.quantile(delta[sample].mean(axis=1), [.025, .975]).tolist(),
                                gained=[row['molecule_id'] for row in rows if row[b] and not row[a]],
                                lost=[row['molecule_id'] for row in rows if row[a] and not row[b]])
    return result


def grade(out, pins):
    import csv

    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    path = mounted(pins['predict'].split('/')[1], SEAL)
    seal = checked(path, pins['predict_pin'])
    choices = checked(path.with_name(PREDICTIONS), seal['predictions_sha256'])
    label_path = mounted(pins['label'].split('/')[1], 'labels.parquet')
    if digest(label_path) != pins['label_pin']:
        raise ValueError('The external E18057 label table changed')
    labels = pq.read_table(label_path, columns=['molecule_id', 'truth_smiles', 'truth_key', 'heavy', 'generic_murcko']).to_pylist()
    if (seal['status'] != 'sealed' or seal['policy'] != POLICY or seal['primary'] != PRIMARY
            or seal['inputs'] != pins['blind_inputs'] or seal['new_model_requests'] != 0 or seal['strict_source_rows_read'] != 0
            or not len(labels) == len(choices) == seal['cases'] == CASES
            or len({row['generic_murcko'] for row in labels}) != CASES
            or {row['molecule_id'] for row in labels} != choices.keys()):
        raise ValueError('The independent labels, unique scaffolds and blind ranking roster differ')
    rows = []
    for label in sorted(labels, key=lambda row: row['molecule_id']):
        q = label['molecule_id']
        key = (label['truth_key'], tuple(tuple(v) for v in json.loads(label['heavy'])))
        if identify(label['truth_smiles']) != key:
            raise ValueError(f'The held label is not its expected official identity for {q}')
        case = choices[q]
        stock = case['stock']
        stock_ids = {identify(s) for s in stock}
        if set(case['views']) != set(VIEWS):
            raise ValueError(f'The archived mass views changed for {q}')
        row = dict(molecule_id=q, stock_rank=first_rank(stock, key, identify))
        for view, frozen in case['views'].items():
            pool = frozen['pool']
            members = set(pool)
            if set(frozen['arms']) != set(ARMS) or len(members) != len(pool):
                raise ValueError(f'The archived rank arms or candidate identities changed for {q}')
            row[view + '__in_union'] = bool(first_rank(pool, key, identify))
            for arm, results in frozen['arms'].items():
                if set(results) != set(BUDGETS):
                    raise ValueError(f'The archived slot budgets changed for {q}')
                pure, tail = (results[budget] for budget in BUDGETS)
                novel = [s for s in tail[len(stock[:STOCK_HEAD]):] if identify(s) not in stock_ids]
                if (len(pure) != min(STOCK_LIMIT, len(pool)) or len(set(pure)) != len(pure) or not set(pure) <= members
                        or len(novel) > STOCK_LIMIT - STOCK_HEAD or not set(novel) <= members
                        or tail != stock[:STOCK_HEAD] + novel + stock[STOCK_HEAD:STOCK_LIMIT-len(novel)]):
                    raise ValueError(f'Candidate reachability or the frozen 25-slot budget changed for {q}')
                for budget, order in results.items():
                    row[f'{view}__{arm}__{budget}'] = first_rank(order, key, identify)
        rows.append(row)
    misses = [row for row in rows if not row['stock_rank']]
    if len(misses) != 56:
        raise ValueError('The original stock single-hit control did not reproduce')
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(status='scored', cases=CASES, inputs=pins, prediction_seal_sha256=pins['predict_pin'],
                  rows_sha256=digest(table), policy=POLICY, primary=PRIMARY,
                  groups=dict(all=comparisons(rows), stock_misses=comparisons(misses)))
    emit(out / RESULT, report)
    print(json.dumps(report['groups']['all']['views']['native_10ppm']), flush=True)


def build(stage, out, predict_ref=None, predict_pin=None):
    def receipt(stem):
        path, = REFS.glob(stem + '-2026*.json')
        return json.loads(path.read_bytes())

    model = receipt('075-e18057-complete-formula-head')
    exact = receipt('075-e18057-pubchem-full-source-fingerprint')
    confirmation = receipt('075-0511-e18057-confirmation')
    proposal = receipt('075-e180-los-blind-formula-prefix')
    if (model['prediction_status'] != 'COMPLETE' or exact['prediction']['status'] != 'sealed'
            or exact['prediction']['inputs']['proposal'] != proposal['proposal_seal_sha256']
            or exact['prediction']['inputs']['c34'] != confirmation['gpu']['seal_sha256']):
        raise ValueError('The exact blind predictions do not bind one original query and proposal source')
    blind = dict(allfp=exact['predict_ref'], allfp_pin=exact['prediction_pin'],
                 strict_pin=exact['prediction']['inputs']['strict_seal'], head=model['prediction'],
                 head_pin=model['prediction_seal_sha256'], proposal=proposal['proposal'],
                 proposal_pin=proposal['proposal_seal_sha256'])
    if stage == 'predict':
        if predict_ref or predict_pin:
            raise ValueError('No downstream prediction or grade sources enter blind ranking')
        pins = blind
        mounts = [blind['allfp'], blind['head'], blind['proposal'], confirmation['gpu']['ref']]
        methods = [source.original_stock, source.conservative, read_head, read_frozen, neutral_formula,
                   row_formula, rank_pool, predict]
        files = [SEAL, PREDICTIONS]
    else:
        if (not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', predict_ref or '')
                or not re.fullmatch(r'[0-9a-f]{64}', predict_pin or '')):
            raise ValueError('Provide the versioned blind ranking and exact seal hash')
        pins = dict(predict=predict_ref, predict_pin=predict_pin, blind_inputs=blind,
                    label=confirmation['selection'], label_pin=confirmation['labels_sha256'])
        mounts = [predict_ref, confirmation['selection']]
        methods = [source.first_rank, metrics, comparisons, grade]
        files = [RESULT, ROWS]
    namespace = {name: globals()[name] for name in ('SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'POLICY', 'PRIMARY',
                                                   'ARMS', 'BUDGETS', 'RRF_K')}
    namespace.update({name: getattr(source, name) for name in ('C34', 'C34_SEAL', 'N_BITS', 'PPM', 'QUERY_MANIFEST',
                                                               'STOCK_FILE', 'CASES', 'FULL_LIMIT', 'STOCK_LIMIT',
                                                               'STOCK_HEAD', 'VIEWS', 'PROPOSAL_FILE', 'PROPOSAL_SEAL')})
    namespace.update(ROUTES=source.ARMS, ALLFP_SEAL=full.PREDICTION_SEAL, ALLFP_ROWS=full.PREDICTIONS)
    bootstrap = run_path(str(HERE.parent / 'virtual_np/build.py'))
    helpers = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ['checked', 'mounted', 'digest', 'emit', 'hill'])
    metric = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ['identity_function'])
    imports = ('import json, re, subprocess, sys\nfrom collections import Counter\nfrom functools import lru_cache\n'
               'from hashlib import sha256\nfrom pathlib import Path\ninputs = Path("/kaggle/input")\n'
               'out = Path("/kaggle/working")')
    code = '\n\n'.join((imports, bootstrap['METRIC_BOOTSTRAP'], '\n'.join(f'{k} = {v!r}' for k, v in namespace.items()),
                        helpers, metric, *(getsource(fn) for fn in methods), f'{stage}(out, {pins!r})')) + '\n'
    slug = SLUG + ('-score' if stage == 'grade' else '')
    compile(code, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts, competition_sources=[],
                dataset_sources=[bootstrap['WHEEL'] + '/1'], docker_image=bootstrap['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], runtime_sha256=sha256(code.encode()).hexdigest(), mounts=mounts, artifacts=files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict','grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--predict-ref')
    parser.add_argument('--predict-pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
