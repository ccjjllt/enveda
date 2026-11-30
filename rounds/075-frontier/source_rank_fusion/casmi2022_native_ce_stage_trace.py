"""Package a blind paired trace of the two completed CASMI acquisition runs."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
from io import StringIO
import json
from math import fsum, isfinite
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as baseline
import casmi2022_v4_native_ce as native
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-v4-acq-stages'
TRACE = 'casmi2022_v4_acq_stage_trace.json'
SEAL = 'casmi2022_v4_acq_stage_seal.json'
RESULT = 'casmi2022_v4_acq_stage_score.json'
ROWS = 'casmi2022_v4_acq_stage_ranks.csv'
ARMS = ('missing', 'measured')
STAGES = ('c39_main', 'c34_pubchem', 'c41_pubchem', 'engine2', 'c43_prefusion', 'c45', 'pre_apex', 'v4')
BRANCHES = ('c39_main', 'c41_pubchem', 'engine2')
FROZEN_ROLE = 'paired acquisition stage archive, sha256 of official molecular identity, preserve raw rank slots'


def write_json(path, value):
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def roster(ids):
    return sha256(''.join(mid + '\n' for mid in sorted(ids)).encode()).hexdigest()


def fingerprint(identify, smiles):
    identity = identify(smiles)
    return sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest() if identity is not None else None


def branch_keys(raw, identify, strict=False):
    if not isinstance(raw, list) or any(not isinstance(smiles, str) for smiles in raw):
        raise ValueError('An archived stage is not an ordered SMILES list')
    values = [fingerprint(identify, smiles) for smiles in raw]
    if strict and (not 1 <= len(values) <= 25 or None in values or len(set(values)) != len(values)):
        raise ValueError('Invalid sealed v4 candidate list')
    return values


def candidate_union(row):
    return {key for stage in BRANCHES for key in row[stage] if key is not None}


def acquisition_arms(inputs, pins, arm, identify):
    config = pins[arm]
    path = file_for(inputs, config['ref'], BLIND_SEAL)
    seal = json.loads(checked(path, config['seal']))
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['scans'] != CASES
            or seal['no_labels'] is not True or seal['competition_submission'] is not False
            or seal['roster_sha256'] != ROSTER_PIN or seal['query_sha256'] != config['query']
            or seal['blind_manifest_sha256'] != BLIND_PIN):
        raise ValueError(f'Unexpected prediction provenance for {arm}')
    hashes = {BLIND_SEAL: config['seal']}

    def read(name):
        raw = path.with_name(name).read_bytes()
        digest = sha256(raw).hexdigest()
        accepted = config['files'].get(name, seal['hashes'].get(name))
        if accepted is not None and accepted != digest:
            raise ValueError(f'Wrong archived file for {arm}/{name}')
        hashes[name] = digest
        return raw

    def read_json(name):
        return json.loads(read(name))

    orders = read_json(PREDICTIONS)
    execution = read_json('v43_execution_receipt.json')
    full = read_json('execution_receipt.json')
    c41 = read_json('v80_nofill_c41_production_receipt.json')
    reference = read_json('four_reference_audit.json')
    inner = read_json('four_inner_reference.json')
    if (len(orders) != CASES or roster(orders) != ROSTER_PIN or set(execution['processed_ids']) != orders.keys()
            or execution['processed_test']['sha256'] != config['query'] or not execution['scoring_rerun']
            or execution['placeholder_rows'] or execution['main_errors'] or not full['is_full_run']
            or full['processed_molecules'] != CASES or c41['status'] != 'applied'
            or c41['processed'] != CASES or c41['output_sha256'] != seal['hashes']['casmi2022_v4.csv']):
        raise ValueError(f'Incomplete same-run stages for {arm}')
    changes = {}
    if arm == 'measured':
        overlay = read_json(JOIN)
        changes = overlay['changes']
        if (overlay['status'] != 'sealed' or overlay['source_ref'] != AUDIT_REF
                or overlay['source_sha256'] != pins['audit'] or overlay['original_query_sha256'] != QUERY_PIN
                or overlay['query_sha256'] != config['query'] or overlay['roster_sha256'] != ROSTER_PIN
                or hashes[JOIN] != pins['join'] or seal['native_metadata_sha256'] != hashes[JOIN]
                or overlay['cases'] != CASES or overlay['labels_read'] is not False or overlay['competition_submission']
                or changes.keys() != orders.keys() or (overlay['recorded_ev'], overlay['nce_only'],
                    overlay['instrument_verified']) != (172, 0, 172)):
            raise ValueError('The measured overlay does not bind the exact scan and acquisition manifest')
    elif seal['measured_ce'] or seal['unknown_instrument'] != CASES or config['query'] != QUERY_PIN:
        raise ValueError('The missing arm does not preserve the original blind query')

    sources = read_json('four_source_lists.json')
    pubchem = read_json('pc_lists.json')
    evidence = read_json('e004_candidate_inputs.json')
    c45 = rankings(read('baseline_submission.csv'))
    pre_apex = rankings(read('submission_pre_apex_extlib.csv'))
    terminal = rankings(read('casmi2022_v4.csv'))
    provenance = read_json('final_top5_c41_provenance.json')
    library = provenance['library']
    if (any(part.keys() != orders.keys() for part in (sources, pubchem, evidence['pubchem'], c45, pre_apex, terminal))
            or any(not part.keys() <= orders.keys() for part in (evidence['prefusion'], evidence['engine2'], library))
            or any(not isinstance(value, (int, float)) or not isfinite(value) for value in library.values())):
        raise ValueError(f'Broken stage roster for {arm}')

    raw_lanes = {}
    for model in ('ice', 'gl'):
        _, scores, status = load_native_lane(path.parent, model, provenance['file_sha256'])
        if not scores.keys() <= orders.keys():
            raise ValueError(f'Unexpected archived native score roster for {model}/{arm}')
        hashes.update({name: digest for name, digest in provenance['file_sha256'].items()
                       if name.startswith(model + '_work/')})
        raw_lanes[model] = (scores, status)

    rows = {}
    for mid in orders:
        branch = sources[mid]
        e2 = evidence['engine2'].get(mid, {}).get('smiles', [])
        if e2 != branch['engine2'] or terminal[mid] != orders[mid]['v4']:
            raise ValueError(f'Original candidate orders differ for {arm}/{mid}')
        slates = (branch['main'], pubchem[mid]['pc'], evidence['pubchem'][mid]['pc'], e2,
                  evidence['prefusion'].get(mid, []), c45[mid], pre_apex[mid], terminal[mid])
        stages = {stage: branch_keys(raw, identify, strict=stage == 'v4')
                  for stage, raw in zip(STAGES, slates, strict=True)}
        rows[mid] = dict(stages=stages, library=library.get(mid),
                         scores={model: {smiles: val for smiles, val in table.get(mid, {}).items()
                                         if isinstance(val, (int, float)) and isfinite(val)}
                                 for model, (table, _) in raw_lanes.items()})
    return rows, changes, dict(files=hashes, source_ref=config['ref'], reference=reference,
                               inner={k: v for k, v in inner.items() if k != 'path'},
                               lane_status={model: status for model, (_, status) in raw_lanes.items()})


def paired_changes(missing, measured):
    a = {key for key in missing if key is not None}
    b = {key for key in measured if key is not None}
    return dict(order_changed=missing != measured, head_changed=missing[:1] != measured[:1],
                membership_changed=a != b, reordered_only=a == b and missing != measured,
                candidate_gain=len(b - a), candidate_loss=len(a - b))


def blind(inputs, out, pins):
    from rdkit import RDLogger

    if any(inputs.rglob(LABEL_FILE)):
        raise ValueError('Stage alignment must run with no labels mounted')
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    missing, _, missing_receipt = acquisition_arms(inputs, pins, 'missing', identify)
    measured, changes, measured_receipt = acquisition_arms(inputs, pins, 'measured', identify)
    if (measured.keys() != missing.keys() or measured_receipt['reference'] != missing_receipt['reference']
            or measured_receipt['inner'] != missing_receipt['inner']):
        raise ValueError('The two arms do not share the scan roster and the reference audit')

    summary = {stage: Counter() for stage in STAGES}
    untouched = {stage: Counter() for stage in STAGES}
    frozen = {}
    for mid, prior in missing.items():
        actual = measured[mid]
        change = changes[mid]
        for stage in STAGES:
            diagnostics = paired_changes(prior['stages'][stage], actual['stages'][stage])
            summary[stage].update(diagnostics)
            if change['ev'] is None and change['nce'] is None and not change['instrument']:
                untouched[stage].update(diagnostics)
        raw_scores = {}
        for model, a in prior['scores'].items():
            b = actual['scores'][model]
            common = a.keys() & b.keys()
            raw_scores[model] = dict(missing=len(a), measured=len(b), common=len(common),
                                     value_changed=sum(a[key] != b[key] for key in common))
        frozen[mid] = dict(acquisition=change, missing=prior['stages'], measured=actual['stages'],
                           library={arm: row['library'] for arm, row in zip(ARMS, (prior, actual), strict=True)},
                           raw_native_scores=raw_scores)

    trace_sha = write_json(out / TRACE, frozen)
    write_json(out / SEAL, dict(status='sealed', role=FROZEN_ROLE, cases=CASES, roster_sha256=ROSTER_PIN,
                               no_labels=True, competition_submission=False, new_model_requests=0,
                               trace_sha256=trace_sha, sources={'missing': missing_receipt, 'measured': measured_receipt},
                               origins={arm: pins[arm]['seal'] for arm in ARMS}, stage_changes=summary,
                               unchanged_acquisition_stage_changes=untouched))
    print(json.dumps(summary), flush=True)


def score_stage(rows, stage):
    pairs = [(row['missing_' + stage], row['measured_' + stage]) for row in rows]
    n = len(pairs)
    result = {arm: dict(mrr25=fsum(1 / rank for rank in values if 0 < rank <= 25) / n,
                        full_coverage=sum(bool(rank) for rank in values))
              for arm, values in zip(ARMS, zip(*pairs, strict=True), strict=True)}
    result.update(rank_changes=sum(a != b for a, b in pairs),
                  gained_full_coverage=sum(a == 0 and b > 0 for a, b in pairs),
                  lost_full_coverage=sum(a > 0 and b == 0 for a, b in pairs),
                  delta_mrr25=result['measured']['mrr25'] - result['missing']['mrr25'])
    result['mrr25_contributions'] = dict(
        within_top25=fsum(1 / b - 1 / a for a, b in pairs if 0 < a <= 25 and 0 < b <= 25) / n,
        entering_top25=fsum(1 / b for a, b in pairs if not 0 < a <= 25 and 0 < b <= 25) / n,
        leaving_top25=-fsum(1 / a for a, b in pairs if 0 < a <= 25 and not 0 < b <= 25) / n,
    )
    for depth in (1, 5, 25):
        a, b = zip(*[(0 < a <= depth, 0 < b <= depth) for a, b in pairs], strict=True)
        metric = f'top{depth}'
        result[metric] = dict(missing=sum(a), measured=sum(b), gained=sum(y and not x for x, y in zip(a, b, strict=True)),
                              lost=sum(x and not y for x, y in zip(a, b, strict=True)))
    return result


def grade(inputs, out, pins, trace_ref, seal_pin):
    from rdkit import RDLogger

    path = file_for(inputs, trace_ref, SEAL)
    seal = json.loads(checked(path, seal_pin))
    frozen = json.loads(checked(path.with_name(TRACE), seal['trace_sha256']))
    if (seal['status'] != 'sealed' or seal['role'] != FROZEN_ROLE or seal['cases'] != CASES
            or seal['roster_sha256'] != ROSTER_PIN or roster(frozen) != ROSTER_PIN or len(frozen) != CASES
            or seal['no_labels'] is not True or seal['new_model_requests'] or seal['competition_submission']
            or seal['origins'] != {arm: pins[arm]['seal'] for arm in ARMS}):
        raise ValueError('Unexpected blind trace seal')

    exposure = file_for(inputs, pins['exposure_ref'], EXPOSURE_FILE)
    audit = json.loads(checked(exposure, pins['exposure']))
    eligible = audit['eligible_ids']
    ids = json.loads(checked(exposure.with_name(eligible['file']), pins['eligible']))
    labels_path = file_for(inputs, LABEL_REF, LABEL_MANIFEST)
    manifest = json.loads(checked(labels_path, LABEL_MANIFEST_PIN))
    labels = list(csv.DictReader(StringIO(checked(labels_path.with_name(LABEL_FILE), LABEL_PIN).decode())))
    if (audit['status'] != 'AUDITED' or audit['cases'] != CASES or audit['blind_roster_sha256'] != ROSTER_PIN
            or audit['assets']['blind'] != dict(ref=BLIND_REF, manifest_sha256=BLIND_PIN)
            or audit['assets']['labels'] != dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)
            or eligible['sha256'] != pins['eligible'] or len(ids) != 42 or len(set(ids)) != 42
            or not set(ids) <= frozen.keys() or manifest['status'] != 'sealed' or manifest['mode'] != 'labels'
            or not manifest['labels_exported'] or manifest['cohort_roster_sha256'] != ROSTER_PIN
            or manifest['cases'] != CASES or manifest['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN
            or [row['molecule_id'] for row in labels] != list(frozen)):
        raise ValueError('Labels and the original eligibility audit do not bind the same fixed 42 cases')

    previous = file_for(inputs, pins['grade_ref'], COMPARISON)
    reference = json.loads(checked(previous, pins['grade']))
    previous_rows = list(csv.DictReader(StringIO(checked(previous.with_name(PAIRED), pins['rank_control']).decode())))
    if (reference['status'] != 'scored' or reference['cases'] != 42 or reference['competition_submission']
            or reference['paired_sha256'] != pins['rank_control']
            or reference['measured']['eligible_ids_sha256'] != pins['eligible']
            or reference['measured']['prediction_seal_sha256'] != pins['measured']['seal']
            or reference['pins']['control_prediction'] != pins['missing']['seal']
            or len(previous_rows) != 42 or {row['molecule_id'] for row in previous_rows} != set(ids)):
        raise ValueError('Independent paired official ranks differ in scope')
    control_by_id = {row['molecule_id']: row for row in previous_rows}
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    rows, truths = [], set()
    held = set(ids)
    for label in labels:
        mid = label['molecule_id']
        if mid not in held:
            continue
        truth = fingerprint(identify, label['truth_smiles'])
        if truth is None or truth in truths:
            raise ValueError(f'Unresolved or duplicate held identity for {mid}')
        truths.add(truth)
        frozen_row = frozen[mid]
        row = dict(molecule_id=mid)
        for arm in ARMS:
            stages = frozen_row[arm]
            for stage in STAGES:
                slate = stages[stage]
                row[f'{arm}_{stage}'] = slate.index(truth) + 1 if truth in slate else 0
            row[f'{arm}_source_union_present'] = truth in candidate_union(stages)
            if row[f'{arm}_v4'] != int(control_by_id[mid][f'{arm}_v4']):
                raise ValueError(f'Independent official v4 rank mismatch for {arm}/{mid}')
        rows.append(row)

    stage_scores = {stage: score_stage(rows, stage) for stage in STAGES}
    union = [(row['missing_source_union_present'], row['measured_source_union_present']) for row in rows]
    top1_switches = [row for row in rows if (row['missing_v4'] == 1) != (row['measured_v4'] == 1)]
    expected = reference['profiles']['all']['metrics']['v4']
    final = stage_scores['v4']
    if (abs(expected['delta_mrr25'] - final['delta_mrr25']) > 1e-12
            or expected['changed_ranks'] != final['rank_changes']
            or any(expected[f'{direction}_top{depth}'] != final[f'top{depth}'][direction]
                   for direction in ('gained', 'lost') for depth in (1, 25))):
        raise ValueError('Paired v4 acquisition effect does not reproduce')
    with (out / ROWS).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / RESULT, dict(status='scored', role=FROZEN_ROLE, cases=len(rows), trace_ref=trace_ref,
                                 trace_seal_sha256=seal_pin, eligible_ids_sha256=pins['eligible'],
                                 official_rank_control_sha256=pins['rank_control'], official_v4_reproduced=True,
                                 stages=stage_scores, terminal_top1_switches=top1_switches, source_union_coverage=dict(
                                     missing=sum(a for a, _ in union), measured=sum(b for _, b in union),
                                     gained=sum(b and not a for a, b in union), lost=sum(a and not b for a, b in union)),
                                 rows_sha256=sha256((out / ROWS).read_bytes()).hexdigest(), competition_submission=False))
    print(json.dumps(stage_scores), flush=True)


def input_pins():
    def receipt(name):
        published = json.loads((REFS / f'075-casmi2022-v4-{name}-2026-11-29.json').read_bytes())
        if published['status'] != 'VERIFIED':
            raise ValueError(f'Original receipt for {name} has not been verified')
        return published

    missing, measured, tail = map(receipt, ('missing-ce', 'native-ce', 'fpnet-tail'))
    if (measured['same_input_except_acquisition'] is not True
            or tail['head_seal_sha256'] != missing['prediction_seal_sha256']):
        raise ValueError('Existing and paired archive receipts disagree')
    prior_files = tail['prediction']['source_artifacts_sha256']
    missing_files = {name: prior_files[name] for name in ('four_source_lists.json', 'pc_lists.json',
                     'e004_candidate_inputs.json', 'final_top5_c41_provenance.json', 'submission_pre_apex_extlib.csv')}
    missing_files['baseline_submission.csv'] = 'b60c5e76687adecf9129dda41218dc582201a998bfa81c0c64424fc850451123'
    return dict(missing=dict(ref=missing['predict_ref'], seal=missing['prediction_seal_sha256'],
                             query=missing['prediction']['query_sha256'], files=missing_files),
                measured=dict(ref=measured['ref'], seal=measured['prediction_seal_sha256'],
                              query=measured['prediction']['query_sha256'], files={}),
                audit=measured['audit_pin'], join=measured['join_sha256'], exposure_ref=missing['exposure_ref'],
                exposure=missing['exposure_sha256'], eligible=missing['result']['eligible_ids_sha256'],
                grade_ref=measured['score_package']['ref'], grade=measured['result_sha256'],
                rank_control=measured['result']['paired_sha256'])


def build(out, owner, trace_ref=None, seal_pin=None):
    pins = input_pins()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    definitions = ('BLIND_SEAL', 'BLIND_PIN', 'BLIND_REF', 'CASES', 'QUERY_PIN', 'ROSTER_PIN', 'PREDICTIONS',
                   'LABEL_REF', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_FILE', 'LABEL_PIN', 'EXPOSURE_FILE')
    constants = {name: getattr(baseline, name) for name in definitions}
    constants.update({name: getattr(native, name) for name in ('AUDIT_REF', 'JOIN', 'COMPARISON', 'PAIRED')})
    constants.update(TRACE=TRACE, SEAL=SEAL, RESULT=RESULT, ROWS=ROWS, ARMS=ARMS, STAGES=STAGES,
                     BRANCHES=BRANCHES, FROZEN_ROLE=FROZEN_ROLE)
    snippets = [
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'from io import StringIO\nfrom math import fsum, isfinite\nfrom pathlib import Path\n'
        'import csv, json, subprocess, sys\ninputs, out = Path("/kaggle/input"), Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        getsource(native.file_for), getsource(native.checked), getsource(write_json), getsource(roster),
        getsource(fingerprint), getsource(candidate_union),
    ]
    if trace_ref is None:
        slug, outputs = SLUG, [TRACE, SEAL]
        refs = [pins[arm]['ref'] for arm in ARMS]
        snippets.extend((functions(HERE / 'npf_transfer.py', ('rankings',)),
                         functions(HERE.parent / 'final_native_top5_production/route.source', ('load_native_lane',)),
                         getsource(branch_keys), getsource(acquisition_arms), getsource(paired_changes), getsource(blind),
                         f'blind(inputs, out, {pins!r})'))
    else:
        slug, outputs = SLUG + '-score', [RESULT, ROWS]
        refs = [trace_ref, pins['grade_ref'], pins['exposure_ref'], baseline.LABEL_REF]
        snippets.extend((getsource(score_stage), getsource(grade), f'grade(inputs, out, {pins!r}, {trace_ref!r}, {seal_pin!r})'))
    runtime = '\n\n'.join(snippets)
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common['WHEEL'] + '/1'],
                competition_sources=[], kernel_sources=refs, docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta_sha = write_json(out / 'kernel-metadata.json', meta)
    return dict(ref=f'{owner}/{slug}/1', outputs=outputs, mounts=refs, metadata_sha256=meta_sha,
                runtime_sha256=sha256(runtime.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--owner', default='jiyujia')
    parser.add_argument('--trace-ref')
    parser.add_argument('--seal-sha256')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9_-]+', args.owner):
        parser.error('An explicit Kaggle account name is required')
    if (bool(args.trace_ref) != bool(args.seal_sha256) or args.trace_ref and
            (not re.fullmatch(r'[a-z0-9_-]+/' + SLUG + r'/[1-9][0-9]*', args.trace_ref)
             or not re.fullmatch(r'[0-9a-f]{64}', args.seal_sha256))):
        parser.error('Scoring requires an exact blind trace version and its verified seal SHA256')
    print(json.dumps(build(args.out, args.owner, args.trace_ref, args.seal_sha256), indent=2))
