"""Package a blind CPU crossover of frozen VT bulk-fill removal and the C45 head swap."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import c45_terminal_witness as c45
from pluskal_v80_acquisition_archive import write_package
import pluskal_v80_vt_score_only as pluskal
from real_trace_build import functions
import riken_c45_terminal_witness as riken
import v80_vt_score_only_diagnostic as vt
from v80_vt_score_only_grade import identity_digest


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
ATTRIBUTION = vt.attribution
BASELINE, C45_AUDIT, METRIC_PIN = riken.BASELINE, riken.C45_AUDIT, riken.METRIC_PIN
ARMS, BRANCHES, LOCK = c45.ARMS, c45.BRANCHES, c45.LOCK
REPLAY_ARMS = ('stock', 'score_only', 'c45_only', 'score_only_then_c45', 'c45_then_score_only')
REPORT = 'v80_vt_c45_crossover_blind.json'
POLICY = (
    'Use frozen model outputs and the exact original VT route. Remove only bulk fill; retain the original '
    'width. C45 uses the frozen original early head, finite library similarity below 0.825, and observed '
    'absence of APEX promotion. It swaps only same-formula slots 2–5. The forward arm applies C45 '
    'to the score-only terminal slate. The reverse diagnostic applies C45 to the pre-VT slate, permuting '
    'tower keys and fixed scores with their candidates before VT. No labels or per-case outputs.'
)


def native_inputs(spec):
    before, stock, scores, active, _, apex, actions = verify_panel(spec['archive'])
    seal = mounted(BLIND_SEAL, spec['archive']['ref'].split('/')[1])
    gpu = checked_json(seal.with_name(ARCHIVE), spec['archive']['gpu_archive_sha256'])
    hashes = gpu['hashes']
    audit_pin = spec['early_audit_sha256']
    early_pin = spec['early_sha256']
    audit = checked_json(seal.with_name(C45_AUDIT), audit_pin)
    if (hashes.get(C45_AUDIT, audit_pin) != audit_pin or hashes.get(BASELINE, early_pin) != early_pin
            or audit['baseline_sha256'] != early_pin
            or audit['metric_source_sha256'] != METRIC_PIN or audit['monotone_rank_assertions_passed'] is not True):
        raise ValueError('The original native C45 rank audit differs')
    early = archived_rankings(checked(seal.with_name(BASELINE), early_pin), stock)
    eligible = set()
    for mid, action in actions.items():
        strength = action['library_max']
        guarded = apex[mid] is False and strength is not None and isfinite(strength) and strength < LOCK
        if action['guarded_no_apex_weak'] is not guarded:
            raise ValueError('The original observed weak-library C45 guard differs')
        if guarded:
            eligible.add(mid)
    return before, stock, scores, active, early, eligible


def mb110_inputs(spec):
    import pandas as pd

    archive = spec['archive']
    path = mounted(archive['seal_file'], archive['ref'].split('/')[1])
    gpu = checked_json(path, archive['seal_sha256'])
    pins = spec['vt_inputs']
    before_path = checked(path.with_name(BEFORE), pins[BEFORE])
    stock_path = checked(path.with_name(STOCK), pins[STOCK])
    scores = checked_json(path.with_name(VT_RECORDS), pins[VT_RECORDS])
    library_name = 'final_top5_c41_provenance.json'
    library = checked_json(path.with_name(library_name), spec['library_sha256'])['library']
    apex = checked_json(path.with_name('apex_extlib_audit.json'), spec['apex_sha256'])
    replay = mounted('vt_fill_seal.json', spec['replay_ref'].split('/')[1])
    control = checked_json(replay, spec['replay_sha256'])
    previous = checked_json(replay.with_name('vt_fill_rankings.json'), spec['replay_orders_sha256'])
    if (gpu['status'] != 'sealed' or gpu['queries'] != spec['cases']
            or gpu['queries_sha256'] != spec['query_sha256'] or gpu['hashes'][STOCK] != pins[STOCK]
            or gpu['hashes'][BEFORE] != pins[BEFORE] or gpu['virtual']['failures']
            or gpu['virtual']['neural_weights'] != [.125, .375, .15] or gpu['virtual']['prior'] != .25
            or (apex['status'], sorted(apex['sources']), apex['molecules']) !=
               ('excluded by source', ['gnps', 'massbank'], spec['cases'])
            or control['status'] != 'sealed' or control['cohort'] != 'mb110' or control['source'] != archive['ref']
            or control['query_sha256'] != spec['query_sha256'] or control['input_sha256'] != pins
            or control['ranks_sha256'] != spec['replay_orders_sha256'] or len(previous) != spec['cases']
            or not previous.keys() == library.keys() == scores.keys()):
        raise ValueError('MB110 frozen rankings, original VT route or held-source APEX proof differ')
    before, stock, early = (archived_rankings(source, previous) for source in
                            (before_path, stock_path, checked(path.with_name(BASELINE), spec['early_sha256'])))
    no_fill = {key: value for key, value in RULE.items() if key != 'fill'}
    active, exact = set(), {}
    for mid, row in previous.items():
        if row['vt_enabled']:
            active.add(mid)
        full = merge(before[mid], scores[mid], RULE) if mid in active else before[mid]
        score_only = merge(before[mid], scores[mid], no_fill) if mid in active else before[mid]
        if (before[mid] != row['before'] or full != row['stock'] or full != stock[mid]
                or score_only != row['no_fill']):
            raise ValueError('MB110 original VT and no-fill slates failed literal parity')
        exact[mid] = ';'.join(full)
    frame = pd.read_csv(before_path, dtype=str, keep_default_na=False)
    frame['smiles'] = frame['molecule_id'].map(exact)
    if frame.to_csv(index=False).encode() != stock_path.read_bytes():
        raise ValueError('Released MB110 stock CSV failed byte parity')
    eligible = {mid for mid, value in library.items() if value is not None and isfinite(value) and value < LOCK}
    return before, stock, scores, active, early, eligible


def transpose(sequence, slot):
    result = list(sequence)
    if slot:
        result[0], result[slot - 1] = result[slot - 1], result[0]
    return result


def c45_choice(slate, early, eligible, identify):
    if not eligible:
        return 0, 'protected'
    try:
        result = nominate(slate, early, dict.fromkeys(BRANCHES, ()), False, identify)
    except ValueError:
        return 0, 'invalid_metric_identity'
    return result['slots']['early_only'], result['reason']


def crossover(spec, original, identify):
    before, stock, scores, active, early, eligible = original
    no_fill = {key: value for key, value in RULE.items() if key != 'fill'}
    changes, heads = (Counter(dict.fromkeys(REPLAY_ARMS, 0)) for _ in range(2))
    nomination_reasons = {arm: Counter() for arm in ('stock', 'score_only', 'pre_vt')}
    overlap, order = Counter(), {}
    for mid, slate in stock.items():
        seed, record = before[mid], scores.get(mid)
        routed = mid in active and record is not None
        guarded = mid in eligible
        vt_slate = merge(seed, record, no_fill) if routed else seed
        score_budget = len(vt_slate) == len(slate)
        score_only = vt_slate if score_budget else slate
        slots = {}
        for label, starting_slate in (('stock', slate), ('score_only', score_only), ('pre_vt', seed)):
            slot, reason = c45_choice(starting_slate, early[mid], guarded, identify)
            slots[label] = slot
            nomination_reasons[label][reason] += 1
        reversed_seed = transpose(seed, slots['pre_vt'])
        reverse = vt_slate if routed else reversed_seed
        if routed and slots['pre_vt']:
            if any(len(record.get(field, ())) != len(seed) for field in ('tower_keys', 'tower_fz')):
                raise ValueError('Cannot align frozen tower keys and scores to the reordered seed slate')
            aligned = {field: transpose(record[field], slots['pre_vt']) for field in ('tower_keys', 'tower_fz')}
            reverse = merge(reversed_seed, {**record, **aligned}, no_fill)
        reverse_budget = len(reverse) == len(slate)
        arms = dict(stock=slate, score_only=score_only,
                    c45_only=transpose(slate, slots['stock']),
                    score_only_then_c45=transpose(score_only, slots['score_only']),
                    c45_then_score_only=reverse if reverse_budget else slate)
        normalized = {arm: keys(rows, identify) for arm, rows in arms.items()}
        order[mid] = {arm: [identity_digest(value) for value in values] for arm, values in normalized.items()}
        for arm, candidate_order in normalized.items():
            changes[arm] += candidate_order != normalized['stock']
            heads[arm] += candidate_order[0] != normalized['stock'][0]
        vt_changed = normalized['score_only'] != normalized['stock']
        forward_changed = normalized['score_only_then_c45'] != normalized['score_only']
        reverse_changed = normalized['c45_then_score_only'] != normalized['score_only']
        overlap.update(vt_route=mid in active, guarded=guarded, vt_route_guarded=mid in active and guarded,
                       nofill_literal_changes=score_only != slate,
                       nofill_changed_guarded=vt_changed and guarded, stock_c45=int(bool(slots['stock'])),
                       stock_c45_and_nofill_changed=bool(slots['stock']) and vt_changed,
                       forward_c45_gained=forward_changed and not slots['stock'],
                       forward_c45_lost=bool(slots['stock']) and not forward_changed,
                       pre_vt_c45=int(bool(slots['pre_vt'])), forward_changed=forward_changed,
                       reverse_changed=reverse_changed, score_budget_abstentions=not score_budget,
                       reverse_budget_abstentions=not reverse_budget,
                       order_matters=normalized['c45_then_score_only'] != normalized['score_only_then_c45'])
        if not guarded and (normalized['c45_only'] != normalized['stock'] or forward_changed or reverse_changed):
            raise ValueError('C45 affected a protected slate')
    vt_count = overlap['nofill_literal_changes'] if spec.get('vt_literal_actions') else changes['score_only']
    if (len(order) != spec['cases'] or changes['c45_only'] != spec['c45_actions'] or vt_count != spec['vt_actions']
            or ('vt_route_guarded' in spec and overlap['vt_route_guarded'] != spec['vt_route_guarded'])):
        raise ValueError('Previously verified single interventions or guard overlap did not reproduce')
    return order, dict(spec=spec, stock_csv_byte_parity=True, order_changes=dict(changes),
                       head_changes=dict(heads), overlap=dict(overlap),
                       nomination_reasons={arm: dict(counts) for arm, counts in nomination_reasons.items()})


def blind(out, specs):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    orders, panels = {}, {}
    for name, spec in specs.items():
        frozen = mb110_inputs(spec) if name == 'mb110' else native_inputs(spec)
        orders[name], panels[name] = crossover(spec, frozen, identify)
    canonical = json.dumps(orders, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    report = dict(status='sealed', no_labels=True, new_model_requests=0, competition_submission=False,
                  individual_rows_exported=False, orders_sha256=sha256(canonical).hexdigest(),
                  arms=list(REPLAY_ARMS), panels=panels, policy=POLICY)
    raw = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    (out / REPORT).write_bytes(raw)
    print(json.dumps(dict(report_sha256=sha256(raw).hexdigest(), **report), allow_nan=False), flush=True)


def specs_for(cohort, with_riken):
    def read(name):
        return json.loads((REFS / name).read_bytes())

    if cohort == 'mb110':
        terminal = read('075-c45-terminal-witness-2026-11-29.json')['prediction']
        source = terminal['inputs'][cohort]
        replay = read('075-vt-fill-2026-11-28.json')['cohorts'][cohort]['replay']
        receipt = replay['receipt']
        pins, files = receipt['input_sha256'], source['files']
        if (not replay['complete'] or receipt['source'] != source['ref']
                or any(files[name] != pins[name] for name in (ATTRIBUTION.BEFORE, ATTRIBUTION.archived.STOCK))):
            raise ValueError('Different MB110 original VT and C45 stock provenance')
        return {cohort: dict(archive={key: source[key] for key in ('ref', 'seal_file', 'seal_sha256')},
                             cases=receipt['counts']['stock_exact'], vt_actions=receipt['counts']['no_fill_changed'],
                             vt_literal_actions=True,
                             c45_actions=terminal['counts'][cohort]['actions']['early_only'],
                             query_sha256=receipt['query_sha256'], early_sha256=files[BASELINE],
                             apex_sha256=source['apex_sha256'], library_sha256=files['final_top5_c41_provenance.json'],
                             replay_ref=replay['ref'], replay_sha256=replay['receipt_sha256'],
                             replay_orders_sha256=receipt['ranks_sha256'], vt_inputs=pins)}
    pluskal_spec, _ = pluskal.verified_inputs()
    pluskal_archive = read('075-pluskal-v80-source-held-2026-11-30.json')['stages']['archive']
    pluskal_c45 = read('075-pluskal-v80-c45-ft-replication-2026-11-30.json')['stages']['grade']['result']
    pluskal_vt = read('075-pluskal-v80-vt-score-only-jiyujia-blind-2026-11-30.json')['result']['panels'][cohort]
    if not pluskal_vt['stock_csv_byte_parity'] or any(pluskal_vt[key] != value for key, value in pluskal_spec.items()):
        raise ValueError('Pluskal VT and C45 must use the same original native archive')
    specs = {cohort: dict(archive=pluskal_spec, cases=pluskal_spec['cases'],
                          early_sha256=pluskal_archive['gpu_archive']['hashes'][BASELINE],
                          early_audit_sha256=pluskal_archive['gpu_archive']['hashes'][C45_AUDIT],
                          vt_actions=pluskal_vt['actions']['score_only'], c45_actions=pluskal_c45['actions']['c45_changed'])}
    if with_riken:
        spec = vt.inputs_from_verified_receipts()['riken80']
        original = read('075-riken-c45-terminal-witness-qingyu-2026-11-30.json')['prediction']
        earlier = read('075-v80-vt-score-only-blind-2026-11-30.json')['result']['panels']['riken80']
        if (not earlier['stock_csv_byte_parity'] or any(earlier[key] != value for key, value in spec.items())
                or original['stock_sha256'] != spec['stock_sha256']
                or original['inputs']['archive_sha256'] != spec['gpu_archive_sha256']):
            raise ValueError('RIKEN VT and C45 must use the same original native archive')
        specs['riken80'] = dict(archive=spec, cases=spec['cases'], early_sha256=original['baseline_sha256'],
                               early_audit_sha256=riken.C45_AUDIT_PIN,
                               vt_actions=earlier['actions']['score_only'], c45_actions=original['actions'],
                               vt_route_guarded=0)
    return specs


def render(cohort, owner, with_riken, author):
    if cohort == 'mb110' and with_riken:
        raise ValueError('Pair the native RIKEN control with the Pluskal batch')
    specs = specs_for(cohort, with_riken)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    author_merge = run_path(str(HERE.parent / 'vt_fill/build.py'))['auth_merge'](author).decode()
    constants = {key: globals()[key] for key in
                 ('BASELINE', 'C45_AUDIT', 'METRIC_PIN', 'ARMS', 'BRANCHES', 'LOCK', 'REPLAY_ARMS', 'REPORT', 'POLICY')}
    constants.update({key: getattr(ATTRIBUTION.archived, key) for key in
                      ('BLIND_SEAL', 'ARCHIVE', 'BLIND_FILE', 'ACTIONS', 'APEX', 'PRE_APEX', 'POST_APEX', 'STOCK')})
    constants.update({key: getattr(ATTRIBUTION, key) for key in ('BEFORE', 'VT_RECORDS', 'VT_ROUTE', 'PRE_UNIQ', 'RULE')})
    constants['AUTHOR_SHA'] = ATTRIBUTION.archived.V80_SHA
    header = ('import json,subprocess,sys\nfrom collections import Counter\nfrom functools import lru_cache\n'
              'from hashlib import sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    helpers = (
        functions(ATTRIBUTION.archived.SUPPORT / 'riken_fp_uniq.py', ('digest', 'mounted', 'checked')),
        functions(HERE / 'pc_guard_blind_score.py', ('checked_json', 'archived_rankings')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        getsource(identity_digest), getsource(ATTRIBUTION.keys), author_merge,
        *map(getsource, (c45.ranks, c45.molecular_formula, c45.nominate, vt.verify_panel,
                         native_inputs, mb110_inputs, transpose, c45_choice, crossover, blind)),
    )
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                           *helpers, f'blind(out,{specs!r})')) + '\n'
    compile(runtime, 'run.py', 'exec')
    slug = f'enveda-075-vt-c45-{cohort}-crossover'
    mounts = [spec['archive']['ref'] for spec in specs.values()]
    if cohort == 'mb110':
        mounts.append(specs['mb110']['replay_ref'])
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return meta, runtime.encode(), dict(device='CPU', outputs=[REPORT], labels_mounted=False,
                                       new_model_requests=0, panels=specs)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cohort', choices=('pluskal64', 'mb110'))
    cli.add_argument('--with-riken-control', action='store_true')
    cli.add_argument('--owner', required=True, choices=('jiyujia', 'qingyu1232', 'zhuating', 'ccjjllt'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--version', type=int, choices=(1, 2), default=1)
    cli.add_argument('--author', type=Path, default=ATTRIBUTION.AUTHOR)
    args = cli.parse_args()
    result = write_package(args.out, *render(args.cohort, args.owner, args.with_riken_control, args.author),
                           version=args.version)
    print(json.dumps(result, allow_nan=False))
