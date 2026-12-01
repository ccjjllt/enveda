"""Compare equal-budget fragment rescues at unprotected leaderboard positions."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import mb110_fragment_inverse_retrieval as fragment
import mb110_maxsim_deep_grade as independent
import mb110_maxsim_deep_recall as pool
import mb110_mist_aug_preflight as plan
import mb110_mist_deep_reservoir as previous
import mb110_v80_deep_c34_score as stock
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-mb110-fragment-rescue-budget'
SEAL = 'mb110_fragment_rescue_budget_seal.json'
OFFERS = 'mb110_fragment_rescue_budget_offers.json'
GRADE = 'mb110_fragment_rescue_budget_score.json'
ARMS = ('coarse', 'direct_real', 'direct_shift', 'contrast_real', 'contrast_shift')
SLOTS = (3, 5, 8, 13, 21)
POLICY = (
    'Use the same outsiders from the union of the original C34, fragment-plus-C34, and peak-shift-plus-C34 '
    'top 25 lists. Each arm replaces up to three existing positions in the same order, at ranks 3, 5, 8, 13, 21 '
    'after protecting strong spectral-library rows, original ranks 1 and 2, the first three C41 identities '
    'and the top ten C34 identities. Compare coarse order, measured fusion, shifted fusion, and both directions '
    'of a spectral contrast: prefer candidates improving over both opposite and coarse ranks by the larger minimum '
    'rank ratio, and use coarse order for the other candidates. An absent short-list rank is its length plus one. '
    'Preserve the exact roster, candidate set, replacement count and positions between arms. No truth is mounted '
    'for prediction. Grade unchanged stock and sealed replacements independently.'
)


def rescue_orders(lists, identities, stock_keys):
    coarse, real, shift = (
        {rank: i for i, rank in enumerate(lists[arm], 1)} for arm in ('coarse', 'real', 'shift')
    )
    outsiders = {rank for rank in coarse.keys() | real.keys() | shift.keys() if identities[rank] not in stock_keys}
    end = len(coarse) + 1

    def order(primary=None, reference=None):
        def key(rank):
            c = coarse.get(rank, end)
            if primary is None:
                return c, rank
            p = primary.get(rank, end)
            if reference is None:
                return p, c, rank
            improvement = min(c, reference.get(rank, end)) / p
            return (0, -improvement, p, c, rank) if improvement > 1 else (1, 0., c, p, rank)
        return sorted(outsiders, key=key)

    return dict(coarse=order(), direct_real=order(real), direct_shift=order(shift),
                contrast_real=order(real, shift), contrast_shift=order(shift, real))


def blind():
    require_blind(inputs)
    source = file_for(inputs, GRAPH_REF, GRAPH_SEAL)
    graph = json.loads(checked(source, GRAPH_PIN))
    if ((graph['status'], graph['no_labels'], graph['cases'], graph['plan_sha256'], graph['pool_sha256'])
            != ('sealed', True, 53, PLAN_PIN, PINS['pool_sha256'])):
        raise ValueError('Wrong anonymous graph experiment')
    originals = json.loads(checked(source.with_name(GRAPH_ORDER), graph['order_sha256']))
    rules, _ = frozen_plan()
    archive = file_for(inputs, BASE_REF, 'koushik_stock.csv')
    stock = original_slates(checked(archive, BASE_STOCK_PIN))
    c41 = json.loads(checked(archive.with_name('pc_lists.json'), PC_PIN))
    if originals.keys() != rules.keys() or not originals.keys() <= stock.keys() or stock.keys() != c41.keys():
        raise ValueError('Graph, stock and candidate rosters differ')
    manifest, table = read_reservoir(inputs, PINS['pool_ref'], PINS['pool_sha256'])
    if manifest['output']['sha256'] != PINS['pool_rows_sha256']:
        raise ValueError('Normalized candidate reservoir changed')
    expected = {mid: row['normalized'] for mid, row in manifest['counts'].items()}
    identify = identity_function()
    offers = {}
    for mid, data in cases_from_row_groups(table, expected, ('molecule_id', 'rank', 'identity')):
        if mid not in originals:
            continue
        ids = {rank: key.hex() for rank, key in zip(data['rank'], data['identity'], strict=True)}
        case = originals[mid]
        lists = case['shortlist']
        if (set(lists) != set(GRAPH_ARMS) or case['candidate_count'] != sum(rules[mid]['deep_counts'].values())
                or any(len(set(items)) != len(items) or len(items) != min(25, case['candidate_count'])
                       or not set(items) <= ids.keys() for items in lists.values())):
            raise ValueError('Archived graph candidate identities differ from the original ranking')
        keys = [identify(literal) for literal in stock[mid]]
        if len(keys) != 25 or len(set(keys)) != 25 or None in keys:
            raise ValueError('Archived stock is not a valid 25-identity list')
        old = [identity_key(key).hex() for key in keys]
        protect = {identity_key(key).hex() for literal in c41[mid]['pc'][:3] if (key := identify(literal)) is not None}
        protect.update(ids[rank] for rank in lists['coarse'][:10])
        available = [] if case['protected'] or case['peaks'] < 4 else [
            slot for slot in SLOTS if old[slot - 1] not in protect
        ]
        orders = rescue_orders(lists, ids, set(old))
        slots = available[:min(3, len(orders['coarse']))]
        offers[mid] = dict(slots=slots,
                           shortlist={arm: [ids[rank] for rank in orders[arm][:len(slots)]] for arm in ARMS},
                           available_outsiders=len(orders['coarse']))
    if offers.keys() != originals.keys():
        raise ValueError('Expected all 53 exact MassBank cases')
    payload = (json.dumps(offers, sort_keys=True, allow_nan=False) + '\n').encode()
    (out / OFFERS).write_bytes(payload)
    emit(SEAL, dict(status='sealed', labels_mounted=False, competition_submission=False, graph_sha256=GRAPH_PIN,
                    offers_sha256=sha256(payload).hexdigest(), cases=len(offers), policy=POLICY,
                    slot_counts=dict(sorted(Counter(len(row['slots']) for row in offers.values()).items()))))


def emit(name, report):
    report['runtime_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
    (out / name).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'metrics'}), flush=True)


def summarize(rows):
    ranks = np.array([row[1] for row in rows], dtype=int)
    arms = ('stock', *ARMS)
    rr = np.divide(1., ranks, where=ranks > 0, out=np.zeros(ranks.shape, dtype=float))
    results = {arm: dict(mrr25=float(rr[:, i].mean()),
                         top1=int((ranks[:, i] == 1).sum()),
                         top5=int(((0 < ranks[:, i]) & (ranks[:, i] <= 5)).sum()),
                         top25=int((ranks[:, i] > 0).sum()))
               for i, arm in enumerate(arms)}
    cluster = defaultdict(list)
    for index, (scaffold, _) in enumerate(rows):
        cluster[scaffold].append(index)
    groups = [cluster[scaffold] for scaffold in sorted(cluster)]
    draws = np.random.default_rng(20261201).integers(0, len(groups), (4096, len(groups)))
    sizes = np.array([len(index) for index in groups])[draws].sum(1)
    contrasts = {}
    for a, b in (('contrast_real', 'stock'), ('contrast_real', 'contrast_shift'), ('contrast_real', 'coarse'),
                 ('contrast_real', 'direct_real'), ('direct_real', 'direct_shift'), ('coarse', 'stock')):
        i, j = arms.index(a), arms.index(b)
        deltas = rr[:, i] - rr[:, j]
        sums = np.array([deltas[group].sum() for group in groups])
        boot = sums[draws].sum(1) / sizes
        contrasts[f'{a}_vs_{b}'] = dict(delta_mrr25=float(deltas.mean()),
                                        scaffold_ci95=np.quantile(boot, [.025, .975]).tolist(),
                                        rank_gains=int((deltas > 0).sum()), rank_losses=int((deltas < 0).sum()))
    return dict(cases=len(rows), metrics=results, contrasts=contrasts)


def grade():
    path = file_for(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(path, BLIND_PIN))
    if ((seal['status'], seal['labels_mounted'], seal['graph_sha256'], seal['cases'])
            != ('sealed', False, GRAPH_PIN, 53)):
        raise ValueError('Unexpected source of sealed graph offers')
    offers = json.loads(checked(path.with_name(OFFERS), seal['offers_sha256']))
    truth, _ = grade_truths(inputs)
    if len(offers) != 53 or not offers.keys() <= truth.keys():
        raise ValueError('Detached labels lack the complete blind roster')
    rows = defaultdict(list)
    for mid, case in sorted(offers.items()):
        target, old, label = truth[mid]
        target = target.hex()
        old_rank = old.index(target) + 1 if target in old else 0
        slots = case['slots']
        if (len(slots) > 3 or slots != [slot for slot in SLOTS if slot in slots]
                or set(case['shortlist']) != set(ARMS)):
            raise ValueError('Invalid common replacement budget')
        ranks = [old_rank]
        for arm in ARMS:
            selected = case['shortlist'][arm]
            if len(selected) != len(slots) or len(set(selected)) != len(slots) or set(selected).intersection(old):
                raise ValueError('Replacement budget or identity uniqueness changed')
            ranks.append(slots[selected.index(target)] if target in selected else (0 if old_rank in slots else old_rank))
        item = (label['scaffold'], ranks)
        rows['all'].append(item)
        rows['stock_misses' if not old_rank else 'stock_hits'].append(item)
        rows['source_' + label['source']].append(item)
    emit(GRADE, dict(status='scored', blind_sha256=BLIND_PIN, graph_sha256=GRAPH_PIN,
                     competition_submission=False, individual_rows_exported=False, policy=POLICY,
                     metrics={scope: summarize(items) for scope, items in rows.items()}))


def build(stage, output, blind_pin=None, blind_version=1):
    receipt = json.loads((REFS / '075-mb110-fragment-inverse-retrieval-2026-12-01.json').read_bytes())
    preflight = json.loads((REFS / '075-mb110-mist-aug-preflight-2026-12-01.json').read_bytes())
    archive = json.loads((REFS / '075-jiyujia-mb110-c34-full-reservoir-v2-2026-11-30.json').read_bytes())
    graph = receipt['blind']
    if receipt['status'] != 'VERIFIED_SCORE' or not graph['readback_source_matches'] or graph['ref'].rsplit('/', 1)[1] != '2':
        raise ValueError('Expected the independently verified fixed original graph comparison')
    kit = run_path(str(HERE.parent / 'virtual_np/build.py'))
    common = dict(SEAL=SEAL, OFFERS=OFFERS, GRADE=GRADE, POLICY=POLICY, ARMS=ARMS, SLOTS=SLOTS,
                  GRAPH_REF=graph['ref'], GRAPH_PIN=graph['result_sha256'], GRAPH_SEAL=fragment.SEAL,
                  GRAPH_ORDER=fragment.ORDER, GRAPH_ARMS=fragment.ORDER_ARMS,
                  BASE_REF=stock.BASE_REF, BASE_STOCK_PIN=stock.BASE_STOCK_PIN)
    local = (emit,)
    if stage == 'blind':
        pins = previous.verified_pins()
        common.update(PLAN_REF=preflight['ref'], PLAN_PIN=preflight['result_sha256'], PLAN=plan.PLAN,
                      PLAN_SEAL=plan.SEAL, PINS=pins, PC_PIN=archive['result']['inputs']['pc_lists_sha256'],
                      **{k: getattr(pool, k) for k in ('PREP_FILE', 'PREP_SEAL', 'LIMIT', 'CASES', 'SCANS')})
        mounts = [graph['ref'], preflight['ref'], pins['pool_ref'], stock.BASE_REF]
        local += (pool.require_blind, pool.checked_parquet, pool.cases_from_row_groups, pool.read_reservoir,
                  fragment.frozen_plan, rescue_orders, blind)
        entry, product = 'blind()', SEAL
    else:
        if len(blind_pin or '') != 64:
            raise ValueError('Grade requires the verified blind seal checksum')
        common.update(BLIND_REF=f'{OWNER}/{SLUG}-blind/{blind_version}', BLIND_PIN=blind_pin, CONTROL=stock.frozen_control(),
                      **{k: getattr(stock, k) for k in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES', 'CASES')})
        mounts = [common['BLIND_REF'], stock.BASE_REF, stock.LABEL_REF]
        local += (stock.label_data, independent.grade_truths, summarize, grade)
        entry, product = 'grade()', GRADE
    code = '\n\n'.join((
        'import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import file_digest,sha256\n'
        'from io import BytesIO,StringIO\nfrom pathlib import Path\nimport numpy as np\nimport pyarrow.parquet as pq\n'
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        kit['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in common.items()),
        functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *map(getsource, (pool.identity_key, *local)), entry + '\n',
    ))
    slug = SLUG + '-' + stage
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[kit['WHEEL'] + '/1'], docker_image=kit['IMAGE'])
    return write_package(output, meta, code.encode(), dict(stage=stage, device='CPU', output=product),
                         version=blind_version if stage == 'blind' else 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--blind-pin')
    parser.add_argument('--blind-version', type=int, default=1)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
