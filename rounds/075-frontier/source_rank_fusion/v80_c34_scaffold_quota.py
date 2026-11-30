"""Transfer the frozen E18057 scaffold quota to the C34 top100 on NP60 and MB110."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import zlib

import e18057_scaffold_quota as frozen
import los_full_fingerprint_rerank as ranking
import mb110_v80_deep_c34_score as mb_score
import np60_c34_reserve_transfer as np_score
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-v80-c34-scaffold-quota'
PREDICTIONS = 'v80_c34_scaffold_quota_predictions.json'
SEAL = 'v80_c34_scaffold_quota_seal.json'
RESULT = 'v80_c34_scaffold_quota_result.json'
ROWS = 'v80_c34_scaffold_quota_rows.csv'
CASES = {'np60': 60, 'mb110': 110}
RAW_DEPTH = 100
BOTTOM_ONLY = (
    'Apply the unchanged E18057 calculation within each exact molecular-formula slot of an anonymous C34 top100. '
    'For MassBank preserve the authentic v80 C34 first 25 in order and append historical ranks 26–100 only after '
    'checking matched head identities and mass target. For NP60 accept only the sealed exported exact first-25 '
    'replays; keep original stock on all queries without such a depth export. '
    'Bind the exact original v80 terminal stock and use the same rank-only, scaffold quota and eight matched '
    'controls on a common official-identity candidate pool. Keep the stock first twenty and insert at most five '
    'previously absent identities per arm. No tuning, labels, spectra, or predictor requests in the blind stage.'
)


def read_inputs(pins, panel, identify):
    import math
    from rdkit import rdBase

    info = pins[panel]
    parent = mounted(info['archive_ref'].split('/')[1], info['archive_file'])
    archive = checked(parent, info['archive_pin'])
    if archive['status'] != 'sealed' or archive['queries'] != CASES[panel] or rdBase.rdkitVersion != '2026.03.3':
        raise ValueError(f'Changed original {panel} archive or official metric runtime')
    stock = stock_lists(checked_bytes(parent.with_name('koushik_stock.csv'), info['stock_pin']))
    prior = checked(parent.with_name('pc_lists.json'), info['head_pin'])
    dpath = mounted(info['depth_ref'].split('/')[1], info['depth_file'])
    depth = checked(dpath, info['depth_pin'])
    if len(stock) != CASES[panel] or stock.keys() != prior.keys() or not depth.keys() <= stock.keys():
        raise ValueError(f'Changed {panel} full query or candidate roster')
    if panel == 'mb110':
        if depth.keys() != stock.keys():
            raise ValueError('MassBank C34 depth must cover the full cohort')
        oldest = checked(mounted(info['head_ref'].split('/')[1], 'pc_lists.json'), info['historical_head_pin'])
        if oldest.keys() != stock.keys():
            raise ValueError('Historical MassBank first 25 do not cover the original cohort')
    else:
        dseal = checked(dpath.with_name('np60_c34_reserve_export_seal.json'), info['depth_seal'])
        if (dseal['status'] != 'sealed' or dseal['no_labels'] is not True or dseal['archive_ref'] != info['archive_ref']
                or dseal['archive_seal_sha256'] != info['archive_pin'] or dseal['depth_sha256'] != info['depth_pin']
                or dseal['original_pc_sha256'] != info['head_pin'] or dseal['cases'] != CASES[panel]
                or dseal['depth_limit'] != RAW_DEPTH or dseal['exported_cases'] != len(depth) or len(depth) != 55):
            raise ValueError('Changed bound NP60 depth export')
    for mid, slate in stock.items():
        if not 1 <= len(slate) <= STOCK_LIMIT or None in set(map(identify, slate)):
            raise ValueError(f'Invalid original v80 stock: {panel}/{mid}')
        if mid not in depth:
            yield mid, slate, []
            continue
        orig, deep = prior[mid], depth[mid]
        head, deep_head = orig['pc'], deep['pc'][:25]
        if len(deep['pc']) != RAW_DEPTH or len(head) != 25:
            raise ValueError(f'Unexpected raw C34 budget: {panel}/{mid}')
        if panel == 'mb110':
            old = oldest[mid]
            if (head != old['pc'] or set(map(identify, head)) != set(map(identify, deep_head))
                    or not all(math.isclose(orig['target'], entry['target'], abs_tol=1e-8, rel_tol=0.)
                               for entry in (old, deep))):
                raise ValueError(f'MassBank head or original mass target differs: {mid}')
        elif (head != deep_head or orig['pc_keys'] != deep['pc_keys'][:25] or orig['target'] != deep['target']):
            raise ValueError(f'NP60 candidate order changed from the sealed head: {mid}')
        yield mid, slate, head + deep['pc'][25:]


def nominee_pool(raw, identify):
    ranked, observed = [], set()
    for literal in raw:
        key = identify(literal)
        if key is not None and key not in observed:
            ranked.append(literal)
            observed.add(key)
    return ranked


def quota_panel(ranked, query):
    formulas, members = [], defaultdict(list)
    for i, literal in enumerate(ranked):
        formula, graph = structural_key(literal)
        formulas.append(formula)
        members[formula].append((i, graph))
    orders = {arm: list(range(len(ranked))) for arm in QUOTA_ARMS}
    repeated = 0
    for formula, items in members.items():
        indexes, groups = map(list, zip(*items, strict=True))
        families = set(groups)
        repeated += len(items) - len(families)
        if len(families) in (1, len(items)):
            continue
        changed = [groups, *(placebo_groups(groups, query, formula, seed) for seed in PERMUTATIONS)]
        for arm, group_order in zip(QUOTA_ARMS[1:], changed, strict=True):
            for slot, i in zip(indexes, quota_order(indexes, group_order), strict=True):
                orders[arm][slot] = i
    return formulas, orders, repeated


def predict(out, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    if any(inputs.rglob('labels.parquet')):
        raise ValueError('A blind job must not mount truth labels')
    identify = identity_function()
    panels, counts = {}, {}
    for panel in CASES:
        cases = {}
        quant = Counter()
        for mid, stock, raw in read_inputs(pins, panel, identify):
            ranked = nominee_pool(raw, identify)
            formulas, orders, repeated = quota_panel(ranked, mid)
            cases[mid] = dict(stock=stock, ranked=ranked, formulas=formulas, orders=orders,
                              raw_count=len(raw), repeated_scaffold_slots=repeated)
            quant['depth_cases'] += bool(raw)
            quant['raw_candidate_pairs'] += len(raw)
            quant['official_candidate_pairs'] += len(ranked)
            quant['repeated_scaffold_slots'] += repeated
        counts[panel] = dict(quant)
        panels[panel] = cases
    pin = emit(out / PREDICTIONS, panels)
    emit(out / SEAL, dict(status='sealed', cases=CASES, inputs=pins, policy=BOTTOM_ONLY, source_policy=SOURCE_POLICY,
                          no_labels=True, competition_submission=False, arms=QUOTA_ARMS, counts=counts,
                          predictions_sha256=pin))


def mean_permutation_delta(rows):
    import numpy as np

    def rr(rank):
        return 1 / rank if rank else 0.

    groups = defaultdict(list)
    for row in rows:
        groups[row['scaffold']].append(rr(row['scaffold_quota']) -
                                       fsum(rr(row[arm]) for arm in NULLS) / len(NULLS))
    sums = np.array([fsum(changes) for changes in groups.values()])
    sizes = np.array([len(changes) for changes in groups.values()])
    sample = np.random.default_rng(20261129).integers(0, len(groups), (4000, len(groups)))
    return dict(delta_mrr25=float(sums.sum() / len(rows)),
                paired_scaffold_ci95=np.quantile(sums[sample].sum(1)/sizes[sample].sum(1), [.025, .975]).tolist())


def grade(out, pins, independent_np, np_control, mb_control):
    import csv
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    parent = mounted(SLUG, SEAL)
    seal = checked(parent, pins['prediction_pin'])
    if (seal['status'] != 'sealed' or seal['cases'] != PANEL_CASES or tuple(seal['arms']) != QUOTA_ARMS
            or seal['inputs'] != pins['blind'] or seal['policy'] != BOTTOM_ONLY or seal['no_labels'] is not True
            or seal['source_policy'] != SOURCE_POLICY or seal['competition_submission']):
        raise ValueError('Independent score requires the exact frozen prediction and policy')
    data = checked(parent.with_name(PREDICTIONS), seal['predictions_sha256'])
    if sha256(independent_np).hexdigest() != NP_LABEL_PIN:
        raise ValueError('The independent NP60 labels changed')
    np_labels = pq.read_table(BytesIO(independent_np),
                              columns=['molecule_id', 'truth_key', 'truth_smiles', 'source', 'scaffold']).to_pylist()
    mb_labels = label_data(mounted(LABEL_REF.split('/')[1], 'labels.parquet').parent, checked_bytes)
    identify = identity_function()
    all_rows, results = [], {}
    for panel, labels, control in (('np60', np_labels, np_control), ('mb110', mb_labels, mb_control)):
        cases, rows = data[panel], []
        if len(labels) != PANEL_CASES[panel] or not {r['molecule_id'] for r in labels} == cases.keys() == control.keys():
            raise ValueError(f'Changed independently scored {panel} roster')
        for label in sorted(labels, key=lambda item: item['molecule_id']):
            mid = label['molecule_id']
            case = cases[mid]
            truth = identify(label['truth_smiles'])
            if truth is None or truth[0] != label['truth_key' if panel == 'np60' else 'candidate_id']:
                raise ValueError(f'Changed official truth identity: {panel}/{mid}')
            stock, ranked, formula, orders = (case[k] for k in ('stock', 'ranked', 'formulas', 'orders'))
            cand_idx = list(range(len(ranked)))
            if (set(orders) != set(QUOTA_ARMS) or orders['rank_only'] != cand_idx
                    or len(formula) != len(cand_idx) or len(set(map(identify, ranked))) != len(ranked)):
                raise ValueError(f'Changed common C34 candidates: {panel}/{mid}')
            stock_rank = first_rank(stock, truth, identify)
            r, source, scaffold = control[mid]
            if (stock_rank, label['source'], label['scaffold']) != (r, source, scaffold):
                raise ValueError(f'Original v80 independent stock judgement differs: {panel}/{mid}')
            row = dict(panel=panel, molecule_id=mid, source=source, scaffold=scaffold, stock=stock_rank,
                       raw_count=case['raw_count'], eligible=bool(ranked), candidate_count=len(ranked),
                       repeated_scaffold_slots=case['repeated_scaffold_slots'])
            for arm, order in orders.items():
                if sorted(order) != cand_idx or [formula[i] for i in order] != formula:
                    raise ValueError(f'Quota changed membership or formula slots: {panel}/{mid}/{arm}')
                protected = conservative(stock, [ranked[i] for i in order], identify)
                if protected[:STOCK_HEAD] != stock[:STOCK_HEAD] or len(protected) > STOCK_LIMIT:
                    raise ValueError(f'Quota changed the protected v80 first twenty: {panel}/{mid}/{arm}')
                row[arm] = first_rank(protected, truth, identify)
            _, best = best_possible(case, truth, identify, stock_rank)
            row['best_formula_protected'] = best
            if any(row[arm] and (not best or row[arm] < best) for arm in QUOTA_ARMS):
                raise ValueError(f'A protected result exceeded the fixed-formula ceiling: {panel}/{mid}')
            rows.append(row)
        results[panel] = dict(
            metrics={arm: summary(rows, arm, 'stock') for arm in ('stock', *QUOTA_ARMS, 'best_formula_protected')},
            quota_vs_rank=summary(rows, TREATMENT, 'rank_only'),
            quota_vs_matched_permutations=mean_permutation_delta(rows),
            no_op_cases=sum(not r['eligible'] for r in rows),
        )
        all_rows.extend(rows)
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    result = dict(status='scored', cases=PANEL_CASES, prediction_ref=pins['prediction_ref'],
                  prediction_pin=pins['prediction_pin'], stock_rank_parity=PANEL_CASES,
                  independent_labels={'np60': NP_LABEL_PIN, 'mb110': LABEL_PIN},
                  competition_submission=False, policy=BOTTOM_ONLY, arms=QUOTA_ARMS,
                  rows_sha256=digest(table), counts=seal['counts'], panels=results)
    emit(out / RESULT, result)
    print(json.dumps(result), flush=True)


def stock_lists(raw):
    import csv
    import io

    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    result = {row['molecule_id']: row['smiles'].split(';') for row in rows}
    if len(result) != len(rows):
        raise ValueError('Original stock has duplicate query IDs')
    return result


def checked_bytes(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Changed byte-bound input: {path.name}')
    return raw


def blind_inputs():
    def receipt(term):
        return json.loads((REFS / f'075-{term}-2026-11-29.json').read_bytes())

    method, np, mb = map(receipt, ('e18057-scaffold-quota', 'np60-c34-reserve-export',
                                   'mb110-v80-deep-c34-transfer'))
    if (method['status'] != 'VERIFIED' or method['result']['policy'] != frozen.POLICY
            or method['prediction']['policy'] != frozen.POLICY or tuple(method['prediction']['arms']) != frozen.ARMS
            or np['status'] != 'VERIFIED' or mb['status'] != 'SCORED'):
        raise ValueError('Require the scored source method and both independently verified C34 archives')
    n, m = np['result'], mb['predict']
    return {'np60': dict(archive_ref=n['archive_ref'], archive_file='np60_koushik_seal.json',
                         archive_pin=n['archive_seal_sha256'], stock_pin=n['source_pins']['koushik_stock.csv'],
                         head_pin=n['original_pc_sha256'], depth_ref=np['ref'], depth_seal=np['output_seal_sha256'],
                         depth_file='np60_pc_depth.json', depth_pin=n['depth_sha256']),
            'mb110': dict(archive_ref=m['stock_ref'], archive_file='mb110_koushik_seal.json',
                          archive_pin=m['stock_seal_sha256'], stock_pin=m['stock_sha256'],
                          head_pin=m['input_hashes']['pc_lists.json'], depth_ref=m['historical_depth_ref'],
                          depth_file='pc_depth.json', depth_pin=m['historical_depth_sha256'],
                          head_ref=m['historical_pc_head_ref'], historical_head_pin=m['historical_pc_head_sha256'])}


def build(stage, out, prediction_pin=None, score_version=1):
    blind = blind_inputs()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    symbols = {k: globals()[k] for k in ('SLUG', 'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'RAW_DEPTH', 'BOTTOM_ONLY')}
    symbols.update({k: getattr(frozen, k) for k in ('PERMUTATIONS', 'RANK_BAND', 'STOCK_LIMIT',
                                                    'STOCK_HEAD', 'NULLS', 'TREATMENT')})
    symbols.update(QUOTA_ARMS=frozen.ARMS, SOURCE_POLICY=frozen.POLICY, PANEL_CASES=CASES,
                   CASES=CASES if stage == 'predict' else mb_score.CASES)
    statistics = ''
    if stage == 'predict':
        if prediction_pin is not None:
            raise ValueError('The blind package does not accept labels or scored artifacts')
        mounts = list(dict.fromkeys(ref for entry in blind.values() for k, ref in entry.items() if k.endswith('_ref')))
        outputs, slug = (SEAL, PREDICTIONS), SLUG
        methods = (checked_bytes, stock_lists, read_inputs, nominee_pool, frozen.structural_key,
                   frozen.placebo_groups, frozen.quota_order, quota_panel, predict)
        call = f'predict(out, {blind!r})'
    else:
        if not re.fullmatch('[0-9a-f]{64}', prediction_pin or ''):
            raise ValueError('Independent scoring needs the actual detached prediction seal')
        ref = f'jiyujia/{SLUG}/1'
        pins = dict(blind=blind, prediction_ref=ref, prediction_pin=prediction_pin)
        np_control = {mid: (r, provider, scaffold)
                      for mid, (provider, scaffold, r, _, _) in np_score.controls().items()}
        mb_control = mb_score.frozen_control()
        labels = base64.b64encode(zlib.compress(np_score.label_bytes(np_score.LABEL_SOURCE), 9)).decode('ascii')
        symbols.update({k: getattr(mb_score, k) for k in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES')})
        symbols['NP_LABEL_PIN'] = np_score.LABEL_PIN
        mounts, outputs, slug = [ref, mb_score.LABEL_REF], (RESULT, ROWS), SLUG + '-score'
        methods = (checked_bytes, mb_score.label_data, ranking.first_rank, ranking.conservative, frozen.best_possible,
                   mean_permutation_delta, grade)
        statistics = functions(HERE / 'npx_head_protection.py', ('summary',))
        call = f'grade(out, {pins!r}, zlib.decompress(base64.b64decode({labels!r})), {np_control!r}, {mb_control!r})'
    helpers = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit'))
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
    runtime = '\n\n'.join((
        "import base64,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n"
        "from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO\n"
        "from math import fsum\nfrom pathlib import Path\nfrom random import Random\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in symbols.items()),
        helpers, identity, statistics, *(getsource(fn) for fn in methods), call + '\n',
    ))
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    competition_sources=[], dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(raw)
    version = score_version if stage == 'grade' else 1
    return dict(ref=f"{metadata['id']}/{version}", mounts=mounts, outputs=outputs,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prediction-pin')
    parser.add_argument('--score-version', type=int, default=1)
    print(json.dumps(build(**vars(parser.parse_args()))))
