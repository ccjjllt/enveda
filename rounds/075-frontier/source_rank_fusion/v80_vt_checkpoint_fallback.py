"""Isolate the public VT route-checkpoint fallback on two frozen v80 archives."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
from real_trace_build import functions
import v80_vt_score_only_diagnostic as stock
import v80_vt_score_only_grade as previous_grade


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-v80-vt-checkpoint-fallback'
BLIND = f'jiyujia/{SLUG}/1'
SEAL = 'v80_vt_checkpoint_fallback_seal.json'
ORDERS = 'v80_vt_checkpoint_fallback_orders.json'
RESULT = 'v80_vt_checkpoint_fallback_grade.json'
ARMS = ('stock', 'public_fallback', 'captured_pre_npx')
CHECKPOINTS = ('uniq', 'npx', 'e180x')
POLICY = (
    'Exact stock kmax=1, all frozen scores, tower slates and width held fixed. '
    'For the comparison head only, choose the first existing authored pre-UNIQ, '
    'pre-NPX or pre-E180X file, with terminal pre-VT as the final fallback. '
    'A separate diagnostic uses the captured pre-NPX when authored pre-UNIQ is absent. '
    'Retain original strong-reference routing and abstain on missing scored candidates or unequal width. '
    'Both archives contain only positive protonated cases. No labels in the replay, model requests or submission.'
)


def diagnose_panel(spec, originals, identify):
    before, stock_orders, records, active, strong, _, _ = originals
    root = mounted(BLIND_SEAL, spec['ref'].split('/')[1]).parent
    archive = checked_json(root / ARCHIVE, spec['gpu_archive_sha256'])
    pins = archive['hashes']
    pre_apex = archived_rankings(checked(root / PRE_APEX, pins[PRE_APEX]), stock_orders)
    backups = {}
    for stage in CHECKPOINTS:
        name = f'submission_pre_{stage}.csv'
        if (root / name).is_file() != (name in pins):
            raise ValueError('Actual authored backup availability changed after the archive was sealed')
        if name in pins:
            backups[stage] = archived_rankings(checked(root / name, pins[name]), stock_orders)
    if ('uniq' in backups) != archive['used_author_pre_uniq']:
        raise ValueError('The archived pre-UNIQ route does not match the authored backup')
    captured = 'pc_guard_pre_npx.csv'
    pre_npx = archived_rankings(checked(root / captured, pins[captured]), stock_orders)
    first = next(iter(backups), None)
    comparators = {'public_fallback': backups[first] if first else before,
                   'captured_pre_npx': backups.get('uniq', pre_npx)}
    counters = {arm: Counter(route_on=0, route_off=0, missing_score_abstentions=0,
                             width_abstentions=0, head_changes=0) for arm in comparators}
    changes = Counter(dict.fromkeys(ARMS, 0))
    ledger = {}
    if RULE['kmax'] != 1:
        raise ValueError('Expected the original kmax=1 merge')
    for mid, original in stock_orders.items():
        candidates = dict(stock=original)
        for arm, checkpoint in comparators.items():
            routed = strong[mid] or pre_apex[mid][0] != checkpoint[mid][0]
            slate = original
            if routed != (mid in active):
                stats = counters[arm]
                stats['route_on' if routed else 'route_off'] += 1
                record = records.get(mid)
                if routed and record is None:
                    stats['missing_score_abstentions'] += 1
                else:
                    proposed = merge(before[mid], record, RULE) if routed else before[mid]
                    if len(proposed) == len(original):
                        slate = proposed
                    else:
                        stats['width_abstentions'] += 1
                stats['head_changes'] += slate[0] != original[0]
            candidates[arm] = slate
        orders = {arm: [identity_digest(key) for key in keys(slate, identify)] for arm, slate in candidates.items()}
        if any(not 1 <= len(order) == len(original) <= 25 or len(set(order)) != len(order)
               for order in orders.values()):
            raise ValueError('A checkpoint variant changed the width or duplicated a metric identity')
        ledger[mid] = orders
        changes.update({arm: order != orders['stock'] for arm, order in orders.items()})
    return ledger, dict(spec, stock_csv_byte_parity=True, authored_backup=first or 'terminal_pre_vt',
                        available_authored_backups=list(backups), actions=dict(changes), route_counts=counters)


def summarize_panel(orders, truth, panel, disjoint):
    if orders.keys() != truth.keys() or len(truth) != panel['cases']:
        raise ValueError('Detached score roster differs')
    rows, changes = [], Counter(dict.fromkeys(ARMS, 0))
    for mid, (identity, scaffold, previous, _) in truth.items():
        by_arm = orders[mid]
        if set(by_arm) != set(ARMS):
            raise ValueError('Frozen comparison arms differ')
        target = identity_digest(identity)
        row = dict(molecule_id=mid, scaffold=scaffold)
        for arm, order in by_arm.items():
            if (not 1 <= len(order) == len(by_arm['stock']) <= 25 or len(order) != len(set(order))
                    or any(not re.fullmatch('[a-f0-9]{64}', key) for key in order)):
                raise ValueError('A frozen order has invalid width or identity digests')
            row[arm] = next((i for i, key in enumerate(order, 1) if key == target), 0)
            changes[arm] += order != by_arm['stock']
        if row['stock'] != previous:
            raise ValueError('Original stock rank failed independent parity')
        rows.append(row)
    if dict(changes) != panel['actions']:
        raise ValueError('Blind order changes disagree with the sealed counts')
    groups = {'all': rows}
    if disjoint:
        groups['scaffold_disjoint'] = [row for row in rows if row['molecule_id'] in disjoint]
    statistics = {}
    for name, group in groups.items():
        statistics[name] = dict(cases=len(group), metrics={})
        for arm in ARMS:
            stats = summary(group, arm, 'stock')
            stats['cutoffs'] = {k: dict(count=v['count'], gained=len(v['gained']), lost=len(v['lost']))
                                for k, v in stats['cutoffs'].items()}
            stats['changed_truth_ranks'] = sum(row[arm] != row['stock'] for row in group)
            statistics[name]['metrics'][arm] = stats
    return dict(cases=len(rows), stock_rank_parity=len(rows), authored_backup=panel['authored_backup'],
                actions=dict(changes), route_counts=panel['route_counts'], groups=statistics)


def build_blind(out):
    with TemporaryDirectory(prefix='vt-checkpoint-blind-') as directory:
        base = Path(directory) / 'base'
        stock.build(base)
        source = (base / 'run.py').read_text()
        meta = json.loads((base / 'kernel-metadata.json').read_bytes())
    start, anchor, _ = source.partition('\ndef diagnose_panel(')
    if not anchor:
        raise ValueError('The established stock blind harness changed')
    constants = '\n'.join(f'{key}={globals()[key]!r}' for key in ('ARMS', 'SEAL', 'ORDERS', 'POLICY', 'CHECKPOINTS'))
    run = '\n\n'.join((start, constants, getsource(diagnose_panel), getsource(stock.blind),
                       f'blind(out, {stock.inputs_from_verified_receipts()!r})')) + '\n'
    compile(run, SLUG, 'exec')
    meta.update(id=BLIND.rsplit('/', 1)[0], title=SLUG)
    return write_package(out, meta, run.encode(), dict(no_labels=True, outputs=[SEAL, ORDERS]))


def build_grade(out, seal_file):
    raw = seal_file.read_bytes()
    blind = json.loads(raw)
    if (blind['status'] != 'sealed' or blind['no_labels'] is not True or blind['policy'] != POLICY
            or tuple(blind['arms']) != ARMS or blind['new_model_requests'] or blind['competition_submission']
            or not re.fullmatch('[a-f0-9]{64}', blind['orders_sha256'])):
        raise ValueError('Expected the exact detached checkpoint seal')
    specs = stock.inputs_from_verified_receipts()
    if set(blind['panels']) != specs.keys() or any(
            not p['stock_csv_byte_parity'] or any(p[key] != value for key, value in specs[name].items())
            for name, p in blind['panels'].items()):
        raise ValueError('The blind replay diverged from the two frozen stock archives')

    riken = json.loads((REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
    e180 = json.loads((REFS / '075-e18096-v80-native-stage-score-2026-11-30.json').read_bytes())['stages']['grade']
    if riken['status'] != 'VERIFIED_RETROSPECTIVE' or e180['status'] != 'VERIFIED':
        raise ValueError('Independent rank evidence is missing')
    riken_code, e180_code, previous = previous_grade.verified_replays(riken, e180)
    cfg = dict(blind_sha256=sha256(raw).hexdigest(), blind=blind, riken_result_file=previous_grade.riken.RESULT,
               riken_result_sha256=riken['result_sha256'], e180_label_inputs=e180['result']['archive']['label_inputs'],
               e180_grade=dict(ref=e180['ref'], result_file=previous_grade.e180.RESULT,
                               rows_file=previous_grade.e180.ROWS, result_sha256=e180['result_sha256'],
                               rows_sha256=e180['result']['rows_sha256']))
    code = replace_once(getsource(previous_grade.grade),
                        "        raw = read_raw_pre_vt(inputs, panel, identify) if panel['strata']['budget_abstentions_pre_vt'] else None\n"
                        '        reports[name] = summarize_panel(ledger[name], truth, panel, disjoint, raw)',
                        '        reports[name] = summarize_panel(ledger[name], truth, panel, disjoint)')
    constants = '\n'.join(f'{key}={globals()[key]!r}' for key in ('ARMS', 'BLIND', 'SEAL', 'ORDERS', 'RESULT'))
    run = '\n\n'.join((
        'import csv,json,re\nfrom collections import Counter,defaultdict\nfrom hashlib import file_digest,sha256\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory', constants,
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        *map(getsource, (previous_grade.exact_input, previous_grade.riken_identity,
                         previous_grade.identity_digest, summarize_panel)), code,
        f'grade(Path("/kaggle/input"), Path("/kaggle/working"), {cfg!r}, {riken_code!r}, {e180_code!r})',
    )) + '\n'
    compile(run, SLUG + '-grade', 'exec')
    assets = {key: list(dict.fromkeys(item for old in previous for item in old[key]))
              for key in ('kernel_sources', 'dataset_sources', 'competition_sources')}
    assets['kernel_sources'].extend((BLIND, e180['ref']))
    ref = f'jiyujia/{SLUG}-grade'
    meta = dict(id=ref, title=SLUG + '-grade', code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=previous[0]['docker_image'], **assets)
    return write_package(out, meta, run.encode(), dict(labels_only_in_grade=True, outputs=[RESULT]))


def blind_e180121():
    archive = mounted(BLIND_SEAL, CONFIG['archive'].split('/')[1]).parent
    manifest = checked_json(archive / ARCHIVE, CONFIG['gpu'])
    spec = dict(ref=CONFIG['archive'], seal_sha256=CONFIG['seal'], gpu_archive_sha256=CONFIG['gpu'],
                query_sha256=CONFIG['query'], cases=CASES, scans=SCANS, stock_sha256=STOCK_SHA,
                pre_vt_sha256=manifest['hashes'][BEFORE])
    blind(out, {'e180121': spec})


def grade_e180121(pin, seal):
    sealed = checked(file_for(inputs, BLIND, CHECKPOINT_SEAL), pin)
    if json.loads(sealed.read_bytes()) != seal:
        raise ValueError('The exact blind seal changed')
    ledger = json.loads(checked(sealed.with_name(ORDERS), seal['orders_sha256']).read_bytes())['e180121']
    truth, binding, truth_pin = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                       TRUTH['compact_ref'], TRUTH['compact_sha256'])
    if (truth.keys() != ledger.keys() or len(truth) != CASES or truth_pin != TRUTH_SHA
            or binding != dict(exact_compact_scan_bindings=SCANS, distinct_peak_signatures=SCANS,
                               ambiguous_scan_signatures=0)):
        raise ValueError('The independent E180121 assignments differ')
    prior = json.loads(checked(file_for(inputs, C41['ref'], C41['file']), C41['pin']).read_bytes())
    if (prior['roster_truth_sha256'] != truth_pin or prior['matched_stock_orders'] != CASES
            or prior['pins']['stock_sha256'] != STOCK_SHA):
        raise ValueError('The previous E180121 stock result binds other inputs')
    labels = {}
    for mid, row in truth.items():
        identity = row['identity']
        target = identity_digest(identity)
        baseline = next((i for i, key in enumerate(ledger[mid]['stock'], 1) if key == target), 0)
        labels[mid] = (identity, row['scaffold'] or mid, baseline, None)
    report = summarize_panel(ledger, labels, seal['panels']['e180121'], set())
    control = report['groups']['all']['metrics']['stock']
    old = prior['metrics']['all']
    if (abs(control['mrr25'] - old['stock_mrr25']) > 1e-12
            or any(value['count'] != old['cutoffs'][str(k)]['count'] - old['cutoffs'][str(k)]['gained']
                   + old['cutoffs'][str(k)]['lost'] for k, value in control['cutoffs'].items())):
        raise ValueError('Independent E180121 stock aggregate failed parity')
    report['stock_rank_parity'] = None
    report['stock_aggregate_parity'] = True
    result = dict(status='scored', blind_ref=BLIND, blind_sha256=pin, panels={'e180121': report},
                  independent_stock_anchor=C41, individual_rows_exported=False, competition_submission=False)
    emit(out / RESULT, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def build_e180121(out, seal_file, blind_version, grade_version):
    import e180121_v80_vt_attribution as earlier

    blind = seal_file is None
    pin = None if blind else sha256(seal_file.read_bytes()).hexdigest()
    seal = None if blind else json.loads(seal_file.read_bytes())
    if not blind:
        panel = seal['panels']['e180121']
        if (seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['competition_submission']
                or seal['policy'] != POLICY or tuple(seal['arms']) != ARMS or not panel['stock_csv_byte_parity']
                or (panel['ref'], panel['cases'], panel['scans']) != (
                        'zhuating/enveda-075-e180121-v80-source-held/1', 121, 299)):
            raise ValueError('Expected the frozen independent E180121 checkpoint replay')
    with TemporaryDirectory(prefix='vt-checkpoint-e180121-') as directory:
        base = Path(directory) / 'base'
        earlier.build('blind' if blind else 'grade', base, pin)
        full = (base / 'run.py').read_text()
        meta = json.loads((base / 'kernel-metadata.json').read_bytes())
    stem = 'enveda-075-e180121-vt-checkpoint-fallback'
    blind_ref = f'zhuating/{stem}/{blind_version}'
    name = stem if blind else stem + '-grade'
    entry = '\ndef blind():' if blind else '\ndef grade(pin):'
    prefix, anchor, _ = full.partition(entry)
    if not anchor:
        raise ValueError('The proven E180121 source layout changed')
    names = ('ARMS', 'ORDERS', 'RESULT', 'POLICY', 'CHECKPOINTS') + (('SEAL',) if blind else ())
    constants = '\n'.join(f'{key}={globals()[key]!r}' for key in names)
    if blind:
        merge, = (ast.get_source_segment(full, node) for node in ast.parse(full).body
                  if isinstance(node, ast.FunctionDef) and node.name == 'merge')
        stage_code = (merge, getsource(diagnose_panel), getsource(stock.blind), getsource(blind_e180121),
                      'out = Path("/kaggle/working")\nblind_e180121()')
    else:
        holder = full.splitlines()
        legacy = next(line for line in holder if line.startswith('BLIND_REF='))
        legacy_ref = legacy.partition('=')[2].strip().strip("'\"")
        meta['kernel_sources'] = [blind_ref if ref == legacy_ref else ref for ref in meta['kernel_sources']]
        if blind_ref not in meta['kernel_sources']:
            raise ValueError('Missing expected blind mount replacement')
        stage_code = ('from collections import Counter\nfrom pathlib import Path',
                      f'BLIND={blind_ref!r}\nCHECKPOINT_SEAL={SEAL!r}',
                      getsource(summarize_panel), getsource(grade_e180121),
                      f'out = Path("/kaggle/working")\ngrade_e180121({pin!r}, {seal!r})')
    source = '\n\n'.join((prefix, constants, *stage_code)) + '\n'
    compile(source, name, 'exec')
    meta.update(id=f'zhuating/{name}', title=name)
    return write_package(out, meta, source.encode(), dict(no_labels=blind, outputs=[SEAL, ORDERS] if blind else [RESULT]),
                         version=blind_version if blind else grade_version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--grade-seal', type=Path)
    parser.add_argument('--e180121', action='store_true')
    parser.add_argument('--blind-version', type=int, choices=(1, 2), default=1)
    parser.add_argument('--grade-version', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.e180121:
        package = build_e180121(args.out, args.grade_seal, args.blind_version, args.grade_version)
    else:
        package = build_grade(args.out, args.grade_seal) if args.grade_seal else build_blind(args.out)
    print(json.dumps(package))
