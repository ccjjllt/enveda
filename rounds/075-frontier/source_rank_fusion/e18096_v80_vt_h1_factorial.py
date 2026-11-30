"""Package the exact E18096 VT and strict H1 factorial and its detached grade."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import e18096_v80_native_stage_grade as native_grade
import production_v80_archived_pooled_head_parity as parity
import v80_vt_score_only_diagnostic as vt
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-e18096-v80-vt-h1-factorial'
PANEL = 'e18096'
SEAL = 'e18096_v80_vt_h1_factorial_seal.json'
ORDERS = 'e18096_v80_vt_h1_factorial_orders.json'
RESULT = 'e18096_v80_vt_h1_factorial_score.json'
ARMS = ('stock', 'vt_only', 'h1_only', 'vt_then_h1')
TIMEOUT = 1500
POLICY = (
    'Use the exact E18096 native v80 stock and measured acquisitions for the four arms. '
    'The VT treatment only removes bulk fill from the original rule. Apply the same strict '
    'production H1 resolver separately to original stock and to score-only VT. Preserve '
    'the original candidate width and H1 protection, with zero new model calls. '
    'Freeze normalized order digests and the interaction protocol before mounting independent labels.'
)


def transpose(slate, slot):
    result = slate.copy()
    if slot:
        result[0], result[slot - 1] = result[slot - 1], result[0]
    return result


def blind(h1_code, vt_code):
    h1, vt = {}, {}
    exec(compile(h1_code, 'h1_parity.py', 'exec'), h1)
    exec(compile(vt_code, 'vt_parity.py', 'exec'), vt)
    from rdkit import rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the pinned official identity runtime')
    h1_cfg, comparator = h1['CONFIG'], h1['COMPARATOR']
    v_pin = VT_SOURCE['seal_sha256']
    v_path = file_for(inputs, VT_SOURCE['ref'], VT_SOURCE['seal_name'])
    v_seal = json.loads(checked(v_path, v_pin))
    if (v_seal['status'], v_seal['no_labels'], v_seal['new_model_requests'],
            v_seal['orders_sha256'], v_seal['panels'][PANEL]) != (
            'sealed', True, 0, VT_SOURCE['orders_sha256'], VT_SOURCE['panel']):
        raise ValueError('Expected the original independent blind VT control')
    verified_vt = json.loads(checked(v_path.with_name(VT_SOURCE['order_name']), v_seal['orders_sha256']))[PANEL]
    path = file_for(inputs, comparator['ref'], comparator['seal_name'])
    head_seal = json.loads(checked(path, comparator['seal']))
    if (head_seal['status'], head_seal['no_labels'], head_seal['new_model_requests'], head_seal['cases'],
            head_seal['plan_sha256'], head_seal['stock_sha256'], head_seal['archive_ref']) != (
            'sealed', True, 0, h1_cfg['cases'], comparator['plan'], h1_cfg['stock_pin'], h1_cfg['archive']):
        raise ValueError('Expected the original independent blind H1 control')
    positions = json.loads(checked(path.with_name(comparator['plan_name']), comparator['plan']))
    stock, early, archived_scans, protected, lanes, _ = h1['load_panel'](h1_cfg)
    guarded, measured, _ = h1['production_arguments'](stock, protected, lanes)
    before, vt_stock, records, active, *_ = vt['verify_panel'](VT_SOURCE['panel'])
    if (measured != archived_scans or stock != vt_stock
            or not stock.keys() == early.keys() == positions.keys() == verified_vt.keys()):
        raise ValueError('Original VT and H1 use different stock or acquisition rosters')

    identify = h1['identity_function']()
    no_fill = {name: value for name, value in vt['RULE'].items() if name != 'fill'}
    resolve = h1['archived_pooled_head_slot']
    ledger, scope = {}, Counter()
    changed = Counter(dict.fromkeys(ARMS, 0))
    reasons = {arm: Counter() for arm in ('h1_only', 'vt_then_h1')}
    for mid, original in stock.items():
        query = measured[mid]
        evidence = [(lanes[name][0].get(mid, {}), lanes[name][1].get(mid, {})) for name in h1['MODELS']]
        alternate = vt['merge'](before[mid], records[mid], no_fill) if mid in active and mid in records else before[mid]
        if len(alternate) != len(original):
            alternate = original
            scope['budget_abstentions'] += 1
        frozen = positions[mid]
        first, first_reason = resolve(original, early[mid], query, evidence, guarded[mid], identify)
        second, second_reason = resolve(alternate, early[mid], query, evidence, guarded[mid], identify)
        eligible = first_reason in ('swap', 'no_dual_margin')
        if (first != frozen['native'] or first != frozen['pooled'] or frozen['size'] != len(original)
                or eligible != (frozen['group'] == 'same_scans')):
            raise ValueError('Production H1 failed the previously frozen per-query position or eligibility')
        states = dict(zip(ARMS, (original, alternate, transpose(original, first), transpose(alternate, second)), strict=True))
        normalized = {arm: vt['keys'](slate, identify) for arm, slate in states.items()}
        digests = {arm: [vt['identity_digest'](identity) for identity in values]
                   for arm, values in normalized.items()}
        original_vt = verified_vt[mid]
        if (digests['stock'] != original_vt['stock'] or digests['vt_only'] != original_vt['score_only']
                or any(len(values) != len(original) for values in digests.values())
                or set(digests['stock']) != set(digests['h1_only'])
                or set(digests['vt_only']) != set(digests['vt_then_h1'])
                or not guarded[mid] and (first or second)):
            raise ValueError('A frozen single-factor control, candidate member set or protection changed')
        ledger[mid] = digests
        for arm, values in digests.items():
            changed[arm] += values != digests['stock']
        vt_changed = digests['vt_only'] != digests['stock']
        head_before = original[first - 1] if first else None
        head_after = alternate[second - 1] if second else None
        scope.update(vt_changed=vt_changed, vt_changed_top5=digests['vt_only'][:5] != digests['stock'][:5],
                     vt_changed_head=digests['vt_only'][0] != digests['stock'][0], h1_eligible=eligible,
                     h1_swaps=bool(first), h1_joint_swaps=bool(second), stock_h1_and_vt=vt_changed and bool(first),
                     joint_h1_gained=not first and bool(second), joint_h1_lost=bool(first) and not second,
                     joint_h1_different_literal=bool(first and second and head_before != head_after))
        reasons['h1_only'][first_reason] += 1
        reasons['vt_then_h1'][second_reason] += 1
    single = (scope['h1_eligible'], scope['h1_swaps'], scope['vt_changed'], scope['budget_abstentions'])
    if single != (comparator['eligible'], comparator['swaps'], VT_SOURCE['panel']['actions']['score_only'], 0):
        raise ValueError('Prior single-factor counts failed exact replay')
    orders = (json.dumps(ledger, sort_keys=True, separators=(',', ':')) + '\n').encode()
    (out / ORDERS).write_bytes(orders)
    result = dict(status='sealed', policy=POLICY, archive=h1_cfg['archive'], query_sha256=h1_cfg['query'],
                  stock_sha256=h1_cfg['stock_pin'], cases=len(ledger), scans=h1_cfg['scans'], arms=ARMS,
                  h1_blind_sha256=comparator['seal'], vt_blind_sha256=v_pin, scope=dict(scope),
                  reasons={arm: dict(counts) for arm, counts in reasons.items()}, actions=dict(changed),
                  orders_sha256=sha256(orders).hexdigest(), no_labels=True, new_model_requests=0,
                  competition_submission=False)
    raw = (json.dumps(result, allow_nan=False, indent=2) + '\n').encode()
    (out / SEAL).write_bytes(raw)
    print(json.dumps(dict(result_sha256=sha256(raw).hexdigest(), result=result)), flush=True)


def score_groups(rows):
    import numpy as np

    def rr(rank):
        return 1. / rank if rank else 0.

    metrics = {}
    for arm, base in (('stock', 'stock'), ('vt_only', 'stock'), ('h1_only', 'stock'),
                      ('vt_then_h1', 'stock'), ('vt_then_h1', 'vt_only'), ('vt_then_h1', 'h1_only')):
        value = summary(rows, arm, base)
        value['cutoffs'] = {str(k): dict(count=v['count'], gained=len(v['gained']), lost=len(v['lost']))
                            for k, v in value['cutoffs'].items()}
        metrics[f'{arm}_vs_{base}'] = value
    by_scaffold = defaultdict(list)
    for row in rows:
        interaction = rr(row['vt_then_h1']) - rr(row['h1_only']) - rr(row['vt_only']) + rr(row['stock'])
        by_scaffold[row['scaffold']].append(interaction)
    sums = np.array([sum(group) for group in by_scaffold.values()])
    sizes = np.array([len(group) for group in by_scaffold.values()])
    draw = np.random.default_rng(20261128).integers(0, len(sums), (4000, len(sums)))
    estimate = float(sums.sum() / len(rows))
    interval = np.quantile(sums[draw].sum(1) / sizes[draw].sum(1), [.025, .975]).tolist()
    return dict(comparisons=metrics, interaction=dict(delta_mrr25=estimate, paired_scaffold_ci95=interval))


def grade(truth_code, pin):
    path = file_for(inputs, BLIND, SEAL)
    seal = json.loads(checked(path, pin))
    if ((seal['status'], seal['policy'], seal['archive'], seal['stock_sha256'], seal['query_sha256'],
         seal['cases'], seal['scans'], tuple(seal['arms']), seal['no_labels'], seal['new_model_requests'],
         seal['competition_submission'], seal['vt_blind_sha256'], seal['h1_blind_sha256']) != (
         'sealed', POLICY, CONTROL['archive'], CONTROL['stock'], CONTROL['query'], 96, 241, ARMS, True, 0,
         False, CONTROL['vt_blind'], CONTROL['h1_blind'])):
        raise ValueError('Expected the exact blinded four-arm E18096 receipt')
    ledger = json.loads(checked(path.with_name(ORDERS), seal['orders_sha256']))
    namespace = {}
    exec(compile(truth_code, 'e18096_detached_labels.py', 'exec'), namespace)
    groups, _, labels, audit = namespace['load_partition']()
    if (audit['source_hashes'] != CONTROL['label_sources'] or audit['excluded']
            or (len(labels), sum(map(len, groups.values())), audit['both_scaffold_disjoint'],
                audit['prior_scaffold_disjoint']) != (96, 241, 7, 74)
            or not groups.keys() == labels.keys() == ledger.keys()):
        raise ValueError('Detached labels did not reproduce the verified E18096 partition')
    prior = file_for(inputs, CONTROL['grade_ref'], CONTROL['report_name'])
    report = json.loads(checked(prior, CONTROL['report_pin']))
    if (report['status'], report['archive']['ref'], report['rows_sha256']) != (
            'scored', CONTROL['archive'], CONTROL['rows_pin']):
        raise ValueError('Previously scored ranks do not bind the exact frozen archive')
    rank_rows = list(csv.DictReader(StringIO(checked(prior.with_name(CONTROL['rows_name']),
                                                    CONTROL['rows_pin']).decode())))
    ranks = {row['molecule_id']: int(row['terminal']) for row in rank_rows}
    if len(rank_rows) != len(labels) or ranks.keys() != labels.keys():
        raise ValueError('Prior independent stock ranks do not cover the frozen population')
    rows, actions = [], Counter(dict.fromkeys(ARMS, 0))
    for mid, arms in sorted(ledger.items()):
        label = labels[mid]
        key = namespace['identity_digest'](label['identity'])
        row = dict(molecule_id=mid, scaffold=label['scaffold'] or mid,
                   strict=label['train_scaffold_disjoint'] and label['prior_scaffold_disjoint'])
        width = len(arms['stock'])
        if set(arms) != set(ARMS) or not 1 <= width <= 25:
            raise ValueError('The four-arm ranking budget differs')
        for arm, candidates in arms.items():
            if (len(candidates) != width or len(set(candidates)) != width
                    or any(not re.fullmatch('[a-f0-9]{64}', digest) for digest in candidates)):
                raise ValueError('Invalid normalized candidate digest order')
            actions[arm] += candidates != arms['stock']
            row[arm] = candidates.index(key) + 1 if key in candidates else 0
        if row['stock'] != ranks[mid]:
            raise ValueError('Exact independent terminal truth rank failed parity')
        rows.append(row)
    if dict(actions) != seal['actions']:
        raise ValueError('Frozen actions did not reproduce')
    results = dict(all=score_groups(rows), scaffold_disjoint=score_groups([row for row in rows if row['strict']]))
    for name, expected in CONTROL['single_factor_metrics'].items():
        observed = results['all']['comparisons'][name]
        if (abs(observed['mrr25'] - expected['mrr25']) > 1e-12
                or abs(observed['delta_mrr25'] - expected['delta_mrr25']) > 1e-12
                or observed['cutoffs'] != expected['cutoffs']):
            raise ValueError('The matched single-factor results differ from independent prior scoring')
    result = dict(status='scored', policy=POLICY, blind_seal_sha256=pin, orders_sha256=seal['orders_sha256'],
                  cases=len(rows), actions=dict(actions), scope=seal['scope'], metrics=results,
                  exact_stock_rank_parity=len(rows), no_individual_rows=True, new_model_requests=0,
                  competition_submission=False)
    raw = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(raw)
    print(json.dumps(dict(result_sha256=sha256(raw).hexdigest(), result=result)), flush=True)


def read_receipt(name):
    return json.loads((REFS / f'075-{name}-2026-11-30.json').read_bytes())


def checked_code(at, package, previous, terminal):
    if any(package[key] != previous[key] for key in ('ref', 'runtime_sha256', 'metadata_sha256')):
        raise ValueError('Expected exact verified source package and mounts')
    raw = (at / 'run.py').read_text()
    body, marker, entry = raw.rstrip().rpartition(terminal)
    if not marker or '\n' in entry:
        raise ValueError('Unexpected standalone source entry')
    compile(body, at.name, 'exec')
    return body, json.loads((at / 'kernel-metadata.json').read_bytes())


def build(stage, destination, blind_pin=None):
    v_prior = read_receipt('v80-vt-score-only-blind')
    h_prior = read_receipt('e18096-v80-archived-pooled-head-blind')
    cfg = v_prior['result']['panels'][PANEL]
    if (v_prior['status'], h_prior['status'], v_prior['kaggle_status'], h_prior['kaggle_status']) != (
            'VERIFIED_BLIND', 'VERIFIED_BLIND', 'COMPLETE', 'COMPLETE') or (
            cfg['ref'], cfg['stock_sha256'], cfg['cases']) != (
            h_prior['result']['archive_ref'], h_prior['result']['stock_sha256'], h_prior['result']['cases']):
        raise ValueError('Expected the independently frozen H1 and VT single factors on the same archive')
    constants = dict(PANEL=PANEL, SEAL=SEAL, ORDERS=ORDERS, RESULT=RESULT, ARMS=ARMS, POLICY=POLICY)
    prelude = ('import csv,json,re\nfrom collections import Counter,defaultdict\nfrom hashlib import sha256\n'
               'from io import StringIO\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    shared = functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked'))
    with TemporaryDirectory(prefix='enveda-vt-h1-frozen-') as folder:
        root = Path(folder)
        if stage == 'blind':
            h1_at, vt_at = root / 'h1', root / 'vt'
            h1_code, h1_meta = checked_code(h1_at, parity.build(PANEL, h1_at, 3),
                                            read_receipt(f'{PANEL}-archived-pooled-production-parity-v3'), '\nparity()')
            vt_code, vt_meta = checked_code(vt_at, vt.build(vt_at), v_prior, '\nblind(out, ')
            constants['VT_SOURCE'] = dict(ref=v_prior['ref'], seal_sha256=v_prior['aggregate_sha256'],
                                          seal_name=vt.SEAL, orders_sha256=v_prior['result']['orders_sha256'],
                                          order_name=vt.ORDERS, panel=cfg)
            slug, mounts, datasets = SLUG, [*h1_meta['kernel_sources'], v_prior['ref']], vt_meta['dataset_sources']
            image, outputs = h1_meta['docker_image'], [SEAL, ORDERS]
            helpers, entry = [getsource(transpose), getsource(blind)], f'blind({h1_code!r}, {vt_code!r})'
        else:
            if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
                raise ValueError('Use the SHA-256 of the completed blind factorial seal')
            truth_prior = read_receipt(f'{PANEL}-v80-native-stage-score')['stages']['grade']
            h1_grade = read_receipt(f'{PANEL}-v80-archived-pooled-head-score')
            vt_grade = read_receipt('v80-vt-score-only-grade')
            if (truth_prior['status'], h1_grade['status'], vt_grade['status'], h1_grade['result']['blind_seal_sha256'],
                    vt_grade['result']['blind_sha256']) != ('VERIFIED', 'VERIFIED', 'VERIFIED',
                                                            h_prior['aggregate_sha256'], v_prior['aggregate_sha256']):
                raise ValueError('Detached single-factor grades are unavailable or from other experiments')
            truth_at = root / 'truth'
            truth_code, truth_meta = checked_code(truth_at, native_grade.build(truth_at),
                                                  truth_prior['package'], '\nscore(')
            single_metrics = dict(
                vt_only_vs_stock=vt_grade['result']['panels'][PANEL]['groups']['all']['score_only'],
                h1_only_vs_stock=h1_grade['result']['metrics']['all']['comparisons']['native_vs_stock'])
            control = dict(archive=cfg['ref'], stock=cfg['stock_sha256'], query=cfg['query_sha256'],
                           vt_blind=v_prior['aggregate_sha256'], h1_blind=h_prior['aggregate_sha256'],
                           label_sources=truth_prior['result']['archive']['label_inputs'],
                           grade_ref=truth_prior['ref'], report_name=native_grade.RESULT,
                           report_pin=truth_prior['result_sha256'], rows_name=native_grade.ROWS,
                           rows_pin=truth_prior['result']['rows_sha256'], single_factor_metrics=single_metrics)
            constants.update(CONTROL=control, BLIND=f'{OWNER}/{SLUG}/1')
            slug, datasets, image = SLUG + '-score', truth_meta['dataset_sources'], truth_meta['docker_image']
            mounts, outputs = [constants['BLIND'], truth_prior['ref'], *truth_meta['kernel_sources']], [RESULT]
            helpers = [functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(score_groups), getsource(grade)]
            entry = f'grade({truth_code!r}, {blind_pin!r})'
    constants_source = '\n'.join(f'{name}={value!r}' for name, value in constants.items())
    code = '\n\n'.join((prelude, constants_source, shared, *helpers, entry)) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], docker_image=image,
                kernel_sources=mounts, dataset_sources=datasets)
    return write_package(destination, meta, code.encode(), dict(device='CPU', outputs=outputs,
                         labels_mounted=stage == 'grade', new_model_requests=0, timeout_seconds=TIMEOUT))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    args = parser.parse_args()
    print(json.dumps(build(args.stage, args.out, args.blind_pin), allow_nan=False))
