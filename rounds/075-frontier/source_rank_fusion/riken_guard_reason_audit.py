"""Separate missing v4 guard evidence from confirmed RIKEN protections."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions
import riken_all_top_five as top_five
import riken_pc_dual_margin_replay as prior
import v4_pc_dual_margin_replay as dual


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-riken-guard-reason'
SEAL = 'riken_guard_reason_seal.json'
CASES_FILE = 'riken_guard_reason_cases.json'
RESULT = 'riken_guard_reason_result.json'
ROWS = 'riken_guard_reason_rows.csv'
AUDITABLE = ('missing_apex_observation', 'missing_downstream', 'missing_apex_and_downstream')
POLICY = (
    'Keep the exact v4 candidate slate. Catalog the cause of each protection. '
    'For a protected query with finite actual library_max below 0.825, '
    'unchanged original APEX head, and missing APEX or downstream evidence, '
    'measure literal candidate availability and a diagnostic same-formula swap. '
    'Require the exact ordered measured spectra in both original model requests, '
    'at least five common finite literals, and a gap of at least 5 percent of '
    'the p90-p10 span under each model. Compare rank two alone and ranks two to five. '
    'Keep confirmed APEX promotions, strong references and the original eligible '
    'queries fixed. No fit, new requests or deployment.'
)


def protection_reason(action, before_head, after_head, protected):
    flag = action['apex_promotion']
    reference = action['library_max']
    complete = action['complete_stages']
    changed = before_head != after_head
    finite = type(reference) in (float, int) and isfinite(reference)
    if (type(complete) is not bool or type(protected) is not bool
            or (flag is not None and (type(flag) is not bool or flag != changed))
            or (reference is not None and not finite)):
        raise ValueError('Malformed original protection evidence')
    guarded = flag is False and finite and reference < .825
    if action['guarded_no_apex_weak'] is not guarded or protected != (not (guarded and complete)):
        raise ValueError('Unable to reconstruct the original v4 protection')
    if not protected:
        return 'eligible_original'
    if changed:
        return 'apex_promotion'
    if not finite:
        return 'library_unavailable'
    if reference >= .825:
        return 'library_strong'
    if flag is None:
        return 'missing_apex_observation' if complete else 'missing_apex_and_downstream'
    return 'missing_downstream'


def predict(config):
    ref, pin, seal_name, name = config['previous']
    path = mounted(seal_name, ref.split('/')[1])
    previous = checked_json(path, pin)
    records = checked_json(path.with_name(name), previous['predictions_sha256'])
    if (previous['status'] != 'sealed' or (previous['cases'], previous['scans']) != (CASES, SCANS)
            or previous['no_labels'] is not True or previous['new_model_requests'] or len(records) != CASES):
        raise ValueError('Unexpected original dual replay or roster')
    bridge_ref, bridge_pin, bridge_name = config['bridge']
    path = mounted(bridge_name, bridge_ref.split('/')[1])
    bridge = checked_json(path, bridge_pin)
    scans = bridge_scans(path, bridge)
    if (previous['inputs']['bridge_pin'] != bridge_pin or bridge['status'] != 'BRIDGED'
            or (bridge['cases'], bridge['scans']) != (CASES, SCANS) or scans.keys() != records.keys()
            or len({sid for rows in scans.values() for sid, _ in rows}) != SCANS
            or sum(map(len, scans.values())) != SCANS):
        raise ValueError('Acquisition bridge and original ranking roster differ')
    archive_ref, archive_pin, archive_name = config['archive']
    path = mounted(archive_name, archive_ref.split('/')[1])
    archive = checked_json(path, archive_pin)
    if (previous['inputs']['archive_pin'] != archive_pin or archive['bridge_sha256'] != bridge_pin
            or archive['gpu_archive_sha256'] != previous['gpu_archive_sha256']):
        raise ValueError('Archive differs from the verified original replay')
    gpu = checked_json(path.with_name(ARCHIVE), archive['gpu_archive_sha256'])
    if gpu['status'] != 'sealed' or (gpu['cases'], gpu['scans']) != (CASES, SCANS):
        raise ValueError('Invalid original GPU archive')
    artifacts = gpu['hashes']
    before, after = (archived_rankings(checked(path.with_name(name), artifacts[name]), records)
                     for name in (PRE_APEX, POST_APEX))
    actions = checked_json(path.with_name(ACTIONS), artifacts[ACTIONS])
    if actions.keys() != records.keys():
        raise ValueError('No protection audit for some original queries')
    lanes = {m: read_lane(path.parent, m, records) for m in MODELS}
    if {m: lane[2] for m, lane in lanes.items()} != previous['lane_artifacts']:
        raise ValueError('Model request, score or metadata hashes differ')
    cases, reasons = {}, Counter()
    for mid, record in sorted(records.items()):
        order, protected = record['joint'], record['protected']
        if not 1 <= len(order) == len(set(order)) <= 25:
            raise ValueError('Invalid original slate')
        reason = protection_reason(actions[mid], before[mid][0], after[mid][0], protected)
        native = [scan for _, scan in scans[mid]]
        matched = bool(native) and all(lane[0].get(mid, {}).get('spectra') == native for lane in lanes.values())
        candidate = decide(order, reason not in AUDITABLE, matched, *(lanes[m][1].get(mid, {}) for m in MODELS))
        same = set(candidate['same_formula'])
        qualified = sorted(int(slot) for slot, gaps in candidate['margins'].items()
                           if int(slot) in same and min(gaps) >= MARGIN)
        cases[mid] = dict(
            reason=reason, protected=protected, size=len(order), comparable=candidate['reason'],
            matched=matched, same=sorted(same), paired=sorted(same.intersection(candidate['paired'])),
            qualified=qualified, rank2_slot=2 if 2 in qualified else 0,
            top5_slot=candidate['choices']['all_same_formula'])
        reasons[reason] += 1
    payload = write_json(out / CASES_FILE, cases)
    write_json(out / SEAL, dict(status='sealed', cases=CASES, scans=SCANS, scope=SCOPE, policy=POLICY,
                               inputs=config, cases_sha256=payload, reasons=dict(reasons), no_labels=True,
                               new_model_requests=0, competition_submission=False))


def score(config):
    ref, pin = config['prediction']
    path = mounted(SEAL, ref.split('/')[1])
    seal = checked_json(path, pin)
    cases = checked_json(path.with_name(CASES_FILE), seal['cases_sha256'])
    if (seal['status'] != 'sealed' or (seal['cases'], seal['scans']) != (CASES, SCANS)
            or seal['policy'] != POLICY or seal['no_labels'] is not True or seal['new_model_requests']):
        raise ValueError('The independent grade requires the exact no-forward blind seal')
    ref, control_pin, result_name, rows_name = config['control']
    path = mounted(result_name, ref.split('/')[1])
    control = checked_json(path, control_pin)
    if (control['status'] != 'scored' or control['cases'] != CASES
            or control['prediction_seal_sha256'] != seal['inputs']['previous'][1]):
        raise ValueError('The original independent ranks are out of scope')
    with checked(path.with_name(rows_name), control['rows_sha256']).open(newline='') as stream:
        original = list(csv.DictReader(stream))
    if not len(original) == len(cases) == CASES or cases.keys() != {row['molecule_id'] for row in original}:
        raise ValueError('Score-only ranks and blind query roster differ')
    rows = []
    for row in original:
        mid, rank = row['molecule_id'], int(row['joint'])
        case = cases[mid]
        same, paired, qualified = (set(case[k]) for k in ('same', 'paired', 'qualified'))
        eligible = case['reason'] in AUDITABLE
        r2, top5 = case['rank2_slot'], case['top5_slot']
        if (str(case['protected']) != row['protected'] or not 0 <= rank <= case['size']
                or not qualified <= paired <= same <= set(range(2, min(5, case['size']) + 1))
                or case['protected'] != (case['reason'] != 'eligible_original')
                or (not eligible and (same or r2 or top5)) or (top5 and top5 not in qualified)
                or (bool(qualified) != bool(top5)) or r2 != (2 if 2 in qualified else 0)):
            raise ValueError('Diagnostic action does not match the sealed protection limits')
        rows.append(dict(molecule_id=mid, scaffold=row['scaffold'], reason=case['reason'],
                         surrogate=row['surrogate_reference_stratum'], joint=rank, matched=case['matched'],
                         comparable=case['comparable'], rank2_slot=r2, top5_slot=top5,
                         rank2=rank_transposition(rank, r2), top5=rank_transposition(rank, top5),
                         same_formula_bound=1 if rank in same else rank,
                         paired_bound=1 if rank in paired else rank,
                         qualified_bound=1 if rank in qualified else rank))
    if dict(Counter(row['reason'] for row in rows)) != seal['reasons']:
        raise ValueError('Independent score has different protection counts')
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    reason_counts = {}
    for reason in seal['reasons']:
        subset = [r for r in rows if r['reason'] == reason]
        reason_counts[reason] = dict(cases=len(subset), first=sum(r['joint'] == 1 for r in subset),
                                     truth_at_two=sum(r['joint'] == 2 for r in subset),
                                     truth_in_2_to_5=sum(2 <= r['joint'] <= 5 for r in subset),
                                     matched=sum(r['matched'] for r in subset),
                                     admitted_rank2=sum(bool(r['rank2_slot']) for r in subset),
                                     admitted_top5=sum(bool(r['top5_slot']) for r in subset))
    metrics = {arm: summary(rows, arm, 'joint') for arm in
               ('rank2', 'top5', 'same_formula_bound', 'paired_bound', 'qualified_bound')}
    write_json(out / RESULT, dict(status='scored', cases=CASES, metrics=metrics, reasons=reason_counts,
                                  prediction_seal_sha256=pin, original_grade_sha256=control_pin,
                                  rows_sha256=digest(table), scope=SCOPE, policy=POLICY,
                                  stop_if_neutral_or_negative=True, competition_submission=False))


def build(args):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    receipt = json.loads((REFS / '075-riken-pc-dual-margin-2026-11-29.json').read_bytes())
    if receipt['status'] != 'VERIFIED':
        raise ValueError('The archived original dual-score replay must be verified')
    old = prior.base
    constants = dict(SEAL=SEAL, CASES_FILE=CASES_FILE, RESULT=RESULT, ROWS=ROWS, POLICY=POLICY,
                     AUDITABLE=AUDITABLE, CASES=prior.CASES, SCANS=prior.SCANS, SCOPE=prior.SCOPE,
                     MODELS=dual.MODELS, MIN_SUPPORT=dual.MIN_SUPPORT, MARGIN=dual.MARGIN,
                     ARMS=top_five.ARMS, ARCHIVE=old.ARCHIVE, ACTIONS=old.ACTIONS,
                     PRE_APEX=old.PRE_APEX, POST_APEX=old.POST_APEX)
    starter = ('import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from hashlib import sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    shared = [functions(HERE.parent / 'library_support/riken_fp_uniq.py', ('digest', 'mounted', 'checked', 'write_json')),
              functions(HERE / 'pc_guard_blind_score.py', ('checked_json', 'archived_rankings'))]
    if args.prediction_seal is None:
        archive, bridge = receipt['predict_mounts'][:2]
        pins = receipt['prediction']['inputs']
        config = dict(previous=(receipt['predict_ref'], receipt['prediction_seal_sha256'], prior.SEAL, prior.PREDICTIONS),
                      bridge=(bridge, pins['bridge_pin'], old.BRIDGE_SEAL),
                      archive=(archive, pins['archive_pin'], old.BLIND_SEAL))
        slug, mounts, data = SLUG, [receipt['predict_ref'], archive, bridge], [common['WHEEL'] + '/1']
        runtime = (common['METRIC_BOOTSTRAP'],
                   functions(HERE / 'riken_pc_dual_margin_replay.py', ('bridge_scans', 'read_lane')),
                   functions(HERE / 'riken_all_top_five.py', ('molecular_formula', 'decide')),
                   functions(Path(__file__), ('protection_reason', 'predict')), f'predict({config!r})')
    else:
        if not re.fullmatch('[a-f0-9]{64}', args.prediction_seal) or args.prediction_version < 1:
            raise ValueError('Supply an exact prediction seal and positive version number')
        prediction = f'jiyujia/{SLUG}/{args.prediction_version}'
        config = dict(prediction=(prediction, args.prediction_seal),
                      control=(receipt['grade_ref'], receipt['result_sha256'], prior.RESULT, prior.ROWS))
        slug, mounts, data = SLUG + '-score', [prediction, receipt['grade_ref']], []
        runtime = (functions(HERE / 'npx_head_protection.py', ('summary',)),
                   functions(HERE / 'riken_pc_dual_margin_replay.py', ('rank_transposition',)),
                   functions(Path(__file__), ('score',)), f'score({config!r})')
    source = '\n\n'.join((starter, *(f'{k} = {value!r}' for k, value in constants.items()), *shared, *runtime)) + '\n'
    compile(source, slug, 'exec')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'run.py').write_text(source)
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    competition_sources=[], dataset_sources=data, docker_image=common['IMAGE'])
    raw = json.dumps(metadata, indent=2) + '\n'
    (args.out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=metadata['id'], runtime_sha256=sha256(source.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), mounts=mounts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prediction-seal')
    parser.add_argument('--prediction-version', type=int, default=1)
    print(json.dumps(build(parser.parse_args())))
