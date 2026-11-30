"""Replay the fixed dual-physical-score PubChem head guard on the RIKEN FT holdout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

import pc_guard_blind_score as base
import v4_pc_dual_margin_replay as dual
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-riken-pc-dual-margin'
ARCHIVE_REF = 'jiyujia/enveda-075-riken-pc-guard-v80-archive/1'
BRIDGE_REF = 'jiyujia/enveda-075-riken-pc-guard-acquisition-bridge/2'
PRIOR_REF = 'jiyujia/enveda-075-riken-pc-guard-blind-score/1'
PRIOR_RESULT, PRIOR_ROWS = base.RESULT, base.ROWS
SEAL = 'riken_pc_dual_margin_seal.json'
PREDICTIONS = 'riken_pc_dual_margin_predictions.json'
RESULT = 'riken_pc_dual_margin_result.json'
ROWS = 'riken_pc_dual_margin_rows.csv'
ARMS = ('stock', 'joint', 'locked', 'dual_positive', 'normalized_margin')
CASES, SCANS = 80, 212
POLICY = (
    'Starting from the originally sealed v4 joint rankings, consider only the previously locked C41 PubChem '
    'challenger in slots 2–5 of both stock and joint. Keep strong-reference and verified APEX protection. '
    'Require exact nonempty ordered ICEBERG and GLACIER native requests from the same immutable GPU version, '
    'each with the exact anonymous bridge peaks, intensity, precursor, adduct, polarity, instrument and collision '
    'energy records. Both finite literal challenger-minus-incumbent scores must be positive. The fixed secondary '
    'guard additionally requires both gaps to reach 5% of their p90–p10 range in a common finite literal pool '
    'with at least five entries. Freeze choices before scoring. Missing per-query evidence keeps the joint order.'
)
SCOPE = ('RIKEN FT acquisition and 80 generic scaffolds held out from the policy development cohorts. '
         'The official competition training table contains these spectra; weight-training exposure is unresolved. '
         'Reference-source masking does not establish a model-training or temporal holdout.')


def bridge_scans(bridge_path, bridge):
    import pyarrow.parquet as pq

    scans = defaultdict(list)
    source = checked(bridge_path.with_name('test.parquet'), bridge['output_sha256']['test.parquet'])
    for row in pq.read_table(source).to_pylist():
        if row['adduct'] != '[M+H]+' or row['ionization_mode'] != 'positive':
            raise ValueError('The acquisition bridge is not the frozen protonated RIKEN cohort')
        spectrum = dict(mz=row['ms2_mzs'], it=row['ms2_normalized_intensities'], prec=row['precursor_mz'],
                        adduct=row['adduct'], mode=row['ionization_mode'], instrument=row['instrument_type'],
                        ce_ev=row['collision_energy_ev'], ce_orig=row['collision_energy_orig'],
                        ce_units=row['collision_energy_orig_units'])
        scans[row['molecule_id']].append((row['spectrum_id'], spectrum))
    return scans


def read_lane(root, model, roster):
    files = [root / (model + '_work') / (model + suffix)
             for suffix in ('_in.json', '_out.json', '_out.json.meta.json')]
    absent = [str(f.relative_to(root)) for f in files if not f.is_file()]
    if absent:
        raise FileNotFoundError('Original GPU version lacks the zero-forward native files: ' + ', '.join(absent))
    payloads = [path.read_bytes() for path in files]
    native_rows, scores, meta = (json.loads(raw) for raw in payloads)
    request = {row['mid']: row for row in native_rows}
    if (len(request) != len(native_rows) or not scores.keys() <= request.keys() <= roster.keys()
            or meta['status'] not in ('ok', 'budget') or not str(meta['device']).startswith('cuda')
            or any(len(row['cands']) != len(set(row['cands'])) for row in request.values())
            or any(not isinstance(row, dict) or not row.keys() <= set(request[mid]['cands'])
                   for mid, row in scores.items())):
        raise ValueError(f'Malformed original CUDA {model} lane')
    finite = {mid: {literal: score for literal, score in row.items()
                    if type(score) in (int, float) and isfinite(score)}
              for mid, row in scores.items()}
    hashes = {str(path.relative_to(root)): sha256(raw).hexdigest()
              for path, raw in zip(files, payloads, strict=True)}
    return request, finite, dict(status=meta['status'], device=meta['device'], hashes=hashes)


def predict(out, pins):
    audit_path = mounted(AUDIT_SEAL, AUDIT_REF.split('/')[1])
    audit = checked_json(audit_path, AUDIT_SHA)
    roster_path = audit_path.with_name(ROSTER)
    roster = checked_json(roster_path, audit['output_sha256'][ROSTER])['roster']
    bridge_path = mounted(BRIDGE_SEAL, BRIDGE_REF.split('/')[1])
    bridge = checked_json(bridge_path, pins['bridge_pin'])
    if (audit['status'] != 'AUDITED' or audit['audited_80_official_id_overlaps']
            or audit['audited_generic_scaffold_overlaps'] or len(roster) != CASES
            or len({row['scaffold_sha256'] for row in roster.values()}) != CASES
            or audit['development'] != {'np60': 60, 'mb110': 110, 'e18057': 57}
            or bridge['status'] != 'BRIDGED' or bridge['identity_audit'] != AUDIT_REF
            or bridge['identity_audit_sha256'] != AUDIT_SHA or (bridge['cases'], bridge['scans']) != (CASES, SCANS)
            or bridge['audited_queries_sha256'] != audit['output_sha256'][ANONYMOUS]):
        raise ValueError('Unexpected RIKEN roster, bridge, or development isolation audit')
    scans = bridge_scans(bridge_path, bridge)
    scan_ids = {sid for rows in scans.values() for sid, _ in rows}
    if scans.keys() != roster.keys() or len(scan_ids) != SCANS or sum(map(len, scans.values())) != SCANS:
        raise ValueError('Incomplete original bridge query and scan population')

    original, stock, c41, old = read_predictions(
        ARCHIVE_REF, pins['archive_pin'], pins['bridge_pin'], bridge['output_sha256']['test.parquet'],
        bridge['audited_queries_sha256'], roster)
    archive_path = mounted(BLIND_SEAL, ARCHIVE_REF.split('/')[1])
    gpu = checked_json(archive_path.with_name(ARCHIVE), original['gpu_archive_sha256'])
    actions = checked_json(archive_path.with_name(ACTIONS), gpu['hashes'][ACTIONS])
    lanes = {model: read_lane(archive_path.parent, model, roster) for model in MODELS}
    identify = identity_function()
    results, counts = {}, Counter()
    for mid, row in sorted(old.items()):
        slot = next((i for i, (a, b) in enumerate(zip(row['joint'], row['locked'], strict=True), 1)
                     if i > 1 and a != b), 0)
        nominee = next((literal for literal in c41[mid]['pc'] if identify(literal) is not None), None)
        if row['challenger'] != nominee or row['stock'] != stock[mid]:
            raise ValueError(f'The archived nominee or stock order differs at {mid}')
        if slot and identify(row['locked'][0]) != identify(nominee):
            raise ValueError(f'The archived locked swap disagrees with original C41 at {mid}')

        bridge_order = [scan for _, scan in scans[mid]]
        same = all(lanes[model][0].get(mid, {}).get('spectra') == bridge_order for model in MODELS)
        counts['both_lanes_match_bridge'] += same
        energy = [{k: scan[k] for k in ('ce_ev', 'ce_orig', 'ce_units', 'instrument')} for scan in bridge_order]
        native = dict(stock=stock[mid], library=actions[mid]['library_max'],
                      scan_ids=[sid for sid, _ in scans[mid]] if same else [],
                      energy_sha256=sha256(json.dumps(energy, sort_keys=True, allow_nan=False).encode()).hexdigest()
                      if same else None,
                      scores={model: lanes[model][1].get(mid, {}) for model in MODELS} if same else {})
        adapted = dict(stock=stock[mid], joint=row['joint'], joint_pc_stock_near=row['locked'],
                       slots=[0, 0, slot], protected=row['protected'])
        decision = assess(mid, adapted, native, identify)
        paired = decision['reason'] == 'paired'
        both = paired and all(gap > 0 for gap in decision['gaps'].values())
        enough = both and len(decision['normalized']) == len(MODELS) and min(decision['normalized'].values()) >= MARGIN
        results[mid] = dict(stock=row['stock'], joint=row['joint'], locked=row['locked'], protected=row['protected'],
                            locked_slot=slot, dual_positive_slot=slot if both else 0,
                            normalized_margin_slot=slot if enough else 0, decision=decision)
        counts[decision['reason']] += 1
        counts.update(locked=bool(slot), dual_positive=both, normalized_margin=enough)
    outputs = dict(status='sealed', cases=CASES, scans=SCANS, no_labels=True, new_model_requests=0,
                   policy=POLICY, scope=SCOPE, inputs=pins, gpu_archive_sha256=original['gpu_archive_sha256'],
                   original_predictions_sha256=original['predictions_sha256'],
                   lane_artifacts={model: lane[2] for model, lane in lanes.items()}, counts=dict(counts),
                   predictions_sha256=write_json(out / PREDICTIONS, results))
    write_json(out / SEAL, outputs)
    print(json.dumps(counts), flush=True)


def rank_transposition(rank, slot):
    if slot and rank == 1:
        return slot
    return 1 if slot and rank == slot else rank


def grade(out, pins):
    import csv

    parent = mounted(SEAL, pins['predict_ref'].split('/')[1])
    seal = checked_json(parent, pins['predict_pin'])
    prior = mounted(PRIOR_RESULT, pins['prior_ref'].split('/')[1])
    previous = checked_json(prior, pins['prior_pin'])
    if (seal['status'] != 'sealed' or (seal['cases'], seal['scans']) != (CASES, SCANS)
            or seal['no_labels'] is not True or seal['new_model_requests'] or seal['policy'] != POLICY
            or previous['status'] != 'scored' or previous['blind_ref'] != ARCHIVE_REF
            or previous['blind_seal_sha256'] != seal['inputs']['archive_pin']
            or previous['bridge_sha256'] != seal['inputs']['bridge_pin']
            or previous['identity_audit_sha256'] != AUDIT_SHA
            or previous['predictions_sha256'] != seal['original_predictions_sha256']
            or previous['gpu_archive_sha256'] != seal['gpu_archive_sha256']):
        raise ValueError('The independently graded v4 original varies from the frozen guard input')
    choices = checked_json(parent.with_name(PREDICTIONS), seal['predictions_sha256'])
    with checked(prior.with_name(PRIOR_ROWS), previous['rows_sha256']).open(newline='') as stream:
        original = list(csv.DictReader(stream))
    if (not len(choices) == len(original) == CASES
            or {row['molecule_id'] for row in original} != choices.keys()
            or Counter(row['surrogate_reference_stratum'] for row in original) != {'weak': 64, 'strong': 16}):
        raise ValueError('Independent score roster differs from the anonymous guard')
    rows = []
    for control in original:
        mid = control['molecule_id']
        decision = choices[mid]
        locked = decision['locked_slot']
        if (locked != int(control['locked_swap_slot'])
                or str(decision['protected']) != control['protected']
                or (locked and (decision['protected'] or not 2 <= locked <= min(5, len(decision['joint']))))):
            raise ValueError(f'Original locked swap or protection disagrees at {mid}')
        joint = decision['joint']
        expected = joint.copy()
        if locked:
            expected[0], expected[locked - 1] = expected[locked - 1], expected[0]
        if expected != decision['locked'] or (decision['protected'] and joint != decision['stock']):
            raise ValueError(f'An archived arm changed fixed members or a protected query at {mid}')
        ranks = {arm: int(control[arm]) for arm in ('stock', 'joint', 'locked')}
        if (any(not 0 <= rank <= len(joint) for rank in ranks.values())
                or ranks['locked'] != rank_transposition(ranks['joint'], locked)):
            raise ValueError(f'Independent ranks do not reproduce original locked outcome at {mid}')
        row = dict(molecule_id=mid, scaffold=control['scaffold'], protected=decision['protected'],
                   surrogate_reference_stratum=control['surrogate_reference_stratum'],
                   reason=decision['decision']['reason'], locked_slot=locked, **ranks)
        evidence = decision['decision']
        both = (evidence['reason'] == 'paired' and set(evidence['gaps']) == set(MODELS)
                and all(isfinite(v) and v > 0 for v in evidence['gaps'].values()))
        enough = (both and set(evidence['normalized']) == set(MODELS) and evidence['support'] >= MIN_SUPPORT
                  and all(isfinite(v) and v >= MARGIN for v in evidence['normalized'].values()))
        for arm, allowed in zip(ARMS[-2:], (both, enough), strict=True):
            slot = decision[arm + '_slot']
            if slot != (locked if allowed else 0):
                raise ValueError(f'Physical evidence replay selected a different candidate at {mid}')
            row[arm + '_slot'] = slot
            row[arm] = rank_transposition(ranks['joint'], slot)
        rows.append(row)
    if any(sum(bool(row[arm + '_slot']) for row in rows) != seal['counts'][arm] for arm in ARMS[2:]):
        raise ValueError('Independent action counts differ from the sealed replay')
    groups = dict(all=rows, protected=[row for row in rows if row['protected']],
                  previously_locked=[row for row in rows if row['locked_slot']],
                  paired=[row for row in rows if row['reason'] == 'paired'])
    groups.update({name: [row for row in rows if row['surrogate_reference_stratum'] == name]
                   for name in ('weak', 'strong')})
    metrics = {group: dict(cases=len(items), arms={arm: summary(items, arm, 'joint') for arm in ARMS},
                           over_locked={arm: summary(items, arm, 'locked') for arm in ARMS[-2:]})
               if items else dict(cases=0) for group, items in groups.items()}
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / RESULT, dict(status='scored', cases=CASES, scope=SCOPE, policy=POLICY, metrics=metrics,
                                 prediction_seal_sha256=pins['predict_pin'], original_grade_sha256=pins['prior_pin'],
                                 original_grade_rows_sha256=previous['rows_sha256'], actions=seal['counts'],
                                 rows_sha256=digest(table)))


def build(args):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    starter = ('import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256\nfrom math import isfinite\n'
               'from pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    const = {key: globals()[key] for key in ('ARCHIVE_REF', 'BRIDGE_REF', 'PRIOR_REF', 'PRIOR_RESULT', 'PRIOR_ROWS',
                                             'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'ARMS', 'CASES', 'SCANS',
                                             'POLICY', 'SCOPE')}
    const.update({key: getattr(base, key) for key in ('AUDIT_REF', 'AUDIT_SHA', 'AUDIT_SEAL', 'BRIDGE_SEAL',
                                                      'BLIND_SEAL', 'BLIND_FILE', 'ARCHIVE', 'ANONYMOUS', 'ROSTER',
                                                      'STOCK', 'C41', 'APEX', 'ACTIONS', 'LIBRARY', 'PRE_APEX',
                                                      'POST_APEX', 'V80_SHA')})
    const.update({key: getattr(dual, key) for key in ('MODELS', 'MIN_SUPPORT', 'MARGIN')})
    bridge = json.loads((REFS / '075-riken-pc-guard-acquisition-bridge-2026-11-29.json').read_bytes())
    if bridge['status'] != 'BRIDGED' or bridge['kernel'] != BRIDGE_REF or bridge['identity_audit_sha256'] != base.AUDIT_SHA:
        raise ValueError('The frozen RIKEN acquisition bridge receipt changed')
    paths = HERE.parent / 'library_support/riken_fp_uniq.py'
    shared = [functions(paths, ('digest', 'mounted', 'checked', 'write_json')),
              functions(HERE / 'pc_guard_blind_score.py', ('checked_json',))]
    if args.stage == 'predict':
        require_pin(args.archive_pin)
        prefix = [common['METRIC_BOOTSTRAP'], f'FRAMES = set({sorted(base.FRAMES)!r})']
        shared += [functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                   functions(HERE / 'pc_guard_blind_score.py', ('archived_rankings', 'read_predictions')),
                   functions(HERE / 'v4_pc_dual_margin_replay.py', ('assess',)),
                   functions(Path(__file__), ('bridge_scans', 'read_lane', 'predict'))]
        pins = dict(archive_pin=args.archive_pin, bridge_pin=bridge['seal_sha256'])
        slug, mounts, datasets = SLUG, [ARCHIVE_REF, BRIDGE_REF, base.AUDIT_REF], [common['WHEEL'] + '/1']
    else:
        require_pin(args.predict_pin)
        require_pin(args.prior_score_pin)
        if args.predict_ref != f'jiyujia/{SLUG}/1':
            raise ValueError('Require the exact prospective prediction version')
        prefix = []
        shared += [functions(HERE / 'npx_head_protection.py', ('summary',)),
                   functions(Path(__file__), ('rank_transposition', 'grade'))]
        if not re.fullmatch(r'jiyujia/enveda-075-riken-pc-guard-blind-score/[1-9][0-9]*', args.prior_score_ref):
            raise ValueError('Require the exact independently graded v4 score version')
        pins = dict(predict_ref=args.predict_ref, predict_pin=args.predict_pin, prior_pin=args.prior_score_pin,
                    prior_ref=args.prior_score_ref)
        slug, mounts, datasets = SLUG + '-score', [args.predict_ref, args.prior_score_ref], []
    code = '\n\n'.join((starter, *prefix, *(f'{key} = {value!r}' for key, value in const.items()),
                        *shared, f'{args.stage}(out, {pins!r})')) + '\n'
    compile(code, slug, 'exec')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'run.py').write_text(code)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                competition_sources=[], dataset_sources=datasets, docker_image=common['IMAGE'])
    (args.out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], runtime_sha256=sha256(code.encode()).hexdigest(), mounts=mounts)


def require_pin(value):
    if not re.fullmatch(r'[a-f0-9]{64}', value or ''):
        raise ValueError('Provide the exact SHA-256 of the sealed parent artifact')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--archive-pin')
    cli.add_argument('--predict-ref')
    cli.add_argument('--predict-pin')
    cli.add_argument('--prior-score-pin')
    cli.add_argument('--prior-score-ref', default=PRIOR_REF)
    print(json.dumps(build(cli.parse_args())))
