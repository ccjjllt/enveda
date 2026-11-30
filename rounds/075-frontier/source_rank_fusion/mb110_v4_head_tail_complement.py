"""Replay the two independently frozen MB110 v4 head and tail decisions together."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_v4_deep_direct as tail
import mb110_v4_deep_direct_score as tail_grade
import mb110_v80_deep_c34_score as baseline
import v4_pc_dual_margin_replay as head
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-mb110-v4-head-tail-complement'
PREDICTIONS = 'mb110_v4_head_tail_complement_predictions.json'
SEAL = 'mb110_v4_head_tail_complement_seal.json'
RESULT = 'mb110_v4_head_tail_complement_result.json'
ROWS = 'mb110_v4_head_tail_complement_rows.csv'
ARMS = ('stock', 'v4', 'head', 'tail', 'stack')
PAIRS = (('head', 'v4'), ('tail', 'v4'), ('stack', 'v4'), ('stack', 'head'), ('stack', 'tail'))
POLICY = (
    'Retrospective MB110 factorial replay. Use the exact 5%-normalized dual-model head swap and exact direct '
    'C34 rank-six nominee already frozen against the same original stock and v4 joint slate. Swap only rank '
    'one and the original rank 2–5 nominee, then insert at rank six while dropping the old rank 25. Check the '
    'equivalent tail-then-head order, exact literal equality and competition identities. No new fitting, '
    'nomination, scores, forward requests, or submission. Grades use separately mounted held labels.'
)


def write_json(path, value):
    raw = (json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def read_parents(inputs, pins):
    refs = pins['predictions']
    parents = {}
    for arm, control in refs.items():
        seal_path = mounted(inputs, control['ref'], control['seal_file'])
        seal = json.loads(checked(seal_path, control['seal_sha256']))
        field = 'prediction_sha256' if arm == 'joint' else 'predictions_sha256'
        if seal['status'] != 'sealed' or seal[field] != control['payload_sha256']:
            raise ValueError(f'Unexpected blind parent seal for {arm}')
        rows = json.loads(checked(seal_path.with_name(control['payload_file']), control['payload_sha256']))
        parents[arm] = seal, rows
    joint, joint_rows = parents['joint']
    head, head_rows = parents['head']
    tail, tail_rows = parents['tail']
    original = joint['source_pins']['mb110']
    head_input = head['inputs']['mb110']
    if (joint['cases']['mb110'] != CASES or joint['new_model_requests'] != 0
            or head['cases'] != 170 or head['panels']['mb110'] != CASES or head['new_model_requests'] != 0
            or head_input['ref'] != original['gpu_ref'] or head_input['seal_pin'] != original['gpu_seal']
            or tail['cases'] != CASES or tail['primary'] != 'direct_at6' or tail['candidate_budget'] != BUDGET
            or tail['model_forward_requests'] != 0 or tail['stock_sha256'] != BASE_STOCK_PIN
            or tail['inputs']['joint_ref'] != refs['joint']['ref']
            or tail['inputs']['joint'] != refs['joint']['seal_sha256']):
        raise ValueError('Head and tail controls are not tied to the same immutable MB110 v4 stock')
    heads, counts = head_rows['mb110']
    joint_cases, guards = (joint_rows[k]['mb110'] for k in ('predictions', 'actions'))
    if (counts != head['decisions']['mb110'] or len(joint_cases) != CASES
            or not joint_cases.keys() == guards.keys() == heads.keys() == tail_rows.keys()):
        raise ValueError('The MB110 blind parent rosters or the original head /2 wrapper differ')
    return joint_cases, guards, heads, tail_rows, counts['normalized_margin'], tail['inventory']['direct_actions']


def identify_orders(mid, orders, identify):
    if set(orders) != set(ARMS) or any(not isinstance(order, list) or len(order) != BUDGET for order in orders.values()):
        raise ValueError(f'The candidate budget changed at {mid}')
    keys = {arm: [identify(s) for s in order] for arm, order in orders.items()}
    if any(None in lane or len(set(lane)) != BUDGET for lane in keys.values()):
        raise ValueError(f'Invalid or repeated competition identity at {mid}')
    return keys


def compose(mid, joint, protected, head, tail, identify):
    stock, v4 = joint['stock'], joint['joint_unrestricted']
    if (type(protected) is not bool or tail['protected'] is not protected or tail['orders']['stock'] != stock
            or tail['orders']['v4'] != v4 or head['joint'] != v4):
        raise ValueError(f'The original stock literals, v4 literals or guard differ at {mid}')
    slot = head['normalized_margin_slot']
    if type(slot) is not int or (slot and (protected or slot not in range(2, 6)
                                            or slot != head['stock_near_slot'])):
        raise ValueError(f'Invalid archived head slot at {mid}')
    candidate = tail['nominee']
    if candidate is not None and (protected or not isinstance(candidate, str) or not candidate
                                   or tail['eligible'] is not True or tail['same_raw_spectra'] is not True):
        raise ValueError(f'Invalid archived tail nominee at {mid}')
    swapped = list(v4)
    if slot:
        swapped[0], swapped[slot - 1] = swapped[slot - 1], swapped[0]
    at6 = v4[:5] + [candidate] + v4[5:-1] if candidate is not None else v4
    if swapped != head['normalized_margin'] or at6 != tail['orders']['direct_at6']:
        raise ValueError(f'Head or tail replay differs from its sealed literal decisions at {mid}')
    stacked = swapped[:5] + [candidate] + swapped[5:-1] if candidate is not None else swapped
    reverse = list(at6)
    if slot:
        reverse[0], reverse[slot - 1] = reverse[slot - 1], reverse[0]
    if stacked != reverse:
        raise ValueError(f'Head and tail operations do not commute at {mid}')
    orders = dict(stock=stock, v4=v4, head=swapped, tail=at6, stack=stacked)
    keys = identify_orders(mid, orders, identify)
    if (slot and keys['head'][0] not in keys['stock'][1:5]
            or candidate is not None and keys['tail'][5] in set(keys['v4']) | set(keys['stock'])):
        raise ValueError(f'An action changes an ineligible competition identity at {mid}')
    return dict(orders=orders, protected=protected, head_slot=slot, tail_insert=candidate is not None)


def predict(inputs, out, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    joint, guards, heads, tails, head_count, tail_count = read_parents(inputs, pins)
    rows = {mid: compose(mid, order, guards[mid]['protected'], heads[mid], tails[mid], identify)
            for mid, order in sorted(joint.items())}
    head_actions = sum(bool(r['head_slot']) for r in rows.values())
    tail_actions = sum(r['tail_insert'] for r in rows.values())
    if (head_actions, tail_actions) != (head_count, tail_count):
        raise ValueError('New action counts differ from the two frozen blind policies')
    overlap = sum(bool(r['head_slot']) and r['tail_insert'] for r in rows.values())
    payload_sha = write_json(out / PREDICTIONS, rows)
    seal = dict(status='sealed', cases=len(rows), inputs=pins, predictions_sha256=payload_sha,
                policy=POLICY, new_model_requests=0, candidate_budget=BUDGET, no_labels=True,
                actions=dict(head=head_actions, tail=tail_actions, overlap=overlap,
                             either=head_actions + tail_actions - overlap))
    write_json(out / SEAL, seal)
    print(json.dumps(seal['actions']), flush=True)


def read_score_controls(inputs, controls):
    rows = {}
    for arm, expected in controls.items():
        result = json.loads(checked(mounted(inputs, expected['ref'], expected['result_file']), expected['result_sha256']))
        if (result['status'] != 'scored' or result['cases'] != expected['cases']
                or result['prediction_seal_sha256'] != expected['prediction_seal_sha256']
                or result['rows_sha256'] != expected['rows_sha256']):
            raise ValueError(f'Unexpected completed score binding for {arm}')
        raw = checked(mounted(inputs, expected['ref'], expected['rows_file']), expected['rows_sha256'])
        table = list(csv.DictReader(StringIO(raw.decode())))
        if len(table) != expected['cases']:
            raise ValueError(f'Unexpected completed score roster for {arm}')
        subset = [r for r in table if arm != 'head' or r['panel'] == 'mb110']
        rows[arm] = {r['molecule_id']: r for r in subset}
        if len(subset) != CASES or len(rows[arm]) != len(subset):
            raise ValueError(f'Missing or duplicate MassBank score rows for {arm}')
    return rows


def grade(inputs, out, ref, pin, pins, controls):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    path = mounted(inputs, ref, SEAL)
    seal = json.loads(checked(path, pin))
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['inputs'] != pins or seal['policy'] != POLICY
            or seal['new_model_requests'] != 0 or seal['no_labels'] is not True or seal['candidate_budget'] != BUDGET):
        raise ValueError('The factorial target does not match the frozen blind cohort')
    prediction = json.loads(checked(path.with_name(PREDICTIONS), seal['predictions_sha256']))
    prior = read_score_controls(inputs, controls)
    labels = label_data(mounted(inputs, LABEL_REF, 'labels.parquet').parent)
    if not prediction.keys() == prior['head'].keys() == prior['tail'].keys() == {r['molecule_id'] for r in labels}:
        raise ValueError('The blind cohort and independent grade rosters disagree')
    rows = []
    for label in labels:
        mid = label['molecule_id']
        row = prediction[mid]
        truth = identify(label['truth_smiles'])
        if truth is None or truth[0] != label['candidate_id']:
            raise ValueError(f'Changed original competition identity at {mid}')
        keys = identify_orders(mid, row['orders'], identify)
        ranks = {arm: next((i for i, key in enumerate(lane, 1) if key == truth), 0) for arm, lane in keys.items()}
        h, t = prior['head'][mid], prior['tail'][mid]
        scaffold = label['scaffold']
        if (h['scaffold'] not in (scaffold, scaffold or '__acyclic__') or t['scaffold'] != scaffold
                or h['source'] != label['source'] or t['source'] != label['source']
                or ranks['stock'] != int(t['stock']) or ranks['v4'] != int(t['v4']) or ranks['v4'] != int(h['joint'])
                or ranks['head'] != int(h['normalized_margin']) or ranks['tail'] != int(t['direct_at6'])
                or row['head_slot'] != int(h['normalized_margin_slot'])
                or t['active'] != str(row['tail_insert']) or t['protected'] != str(row['protected'])):
            raise ValueError(f'Prior independently scored true ranks or actions differ at {mid}')
        rows.append(dict(molecule_id=mid, source=label['source'], scaffold=scaffold, protected=row['protected'],
                         head_slot=row['head_slot'], tail_insert=row['tail_insert'],
                         active=bool(row['head_slot'] or row['tail_insert']), **ranks))
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    action_groups = dict(
        both=[r for r in rows if r['head_slot'] and r['tail_insert']],
        head_only=[r for r in rows if r['head_slot'] and not r['tail_insert']],
        tail_only=[r for r in rows if not r['head_slot'] and r['tail_insert']],
        neither=[r for r in rows if not r['active']],
    )
    overall = summarize(rows)
    result = dict(status='scored', cases=len(rows), policy=POLICY, prediction_ref=ref, prediction_seal_sha256=pin,
                  rows_sha256=sha256(table.read_bytes()).hexdigest(), prior_grades=controls,
                  label_ref=LABEL_REF, label_sha256=LABEL_PIN, actions=seal['actions'], overall=overall,
                  by_action={name: summarize(group) for name, group in action_groups.items() if group},
                  by_source={s: summarize([r for r in rows if r['source'] == s]) for s in SOURCES})
    write_json(out / RESULT, result)
    print(json.dumps(overall), flush=True)


def references():
    names = {'joint': '075-npx-vt-c41-joint-2026-11-28', 'head': '075-v4-pc-dual-margin-2026-11-29',
             'tail': '075-mb110-v4-deep-direct-2026-11-29'}
    joint, heads, tails = (json.loads((REFS / (stem + '.json')).read_bytes()) for stem in names.values())
    if (joint['status'] != 'SCORED' or joint['predict_status'] != 'COMPLETE' or heads['status'] != 'VERIFIED'
            or heads['kernel_status'] != 'COMPLETE' or tails['status'] != 'SCORED'):
        raise ValueError('All parent rankings require completed independent scores')
    spec = {'joint': (joint['predict'], joint, joint['prediction_seal']['prediction_sha256'], tail.JOINT_SEAL, tail.JOINT_PRED),
            'head': (heads['predict_ref'], heads, heads['prediction']['predictions_sha256'], head.SEAL, head.PREDICTIONS),
            'tail': (tails['predict_ref'], tails, tails['prediction']['predictions_sha256'], tail.SEAL, tail.PREDICTIONS)}
    expected = ('jiyujia/enveda-075-npx-vt-c41-joint/1', 'jiyujia/enveda-075-v4-pc-dual-margin/2',
                'jiyujia/enveda-075-mb110-v4-deep-direct/1')
    if tuple(entry[0] for entry in spec.values()) != expected:
        raise ValueError('Parent Kaggle versions changed')
    pins = dict(predictions={name: dict(ref=ref, seal_file=seal, seal_sha256=run['prediction_seal_sha256'],
                                        payload_file=payload, payload_sha256=sha)
                             for name, (ref, run, sha, seal, payload) in spec.items()})
    controls = {}
    for arm, run, result_file, rows_file in (
            ('head', heads, head.RESULT, head.ROWS), ('tail', tails, tail_grade.RESULT, tail_grade.ROWS)):
        score = run['result']
        scoreboard = (REFS / (names[arm] + '.csv')).read_bytes()
        if (score['prediction_seal_sha256'] != run['prediction_seal_sha256']
                or score['rows_sha256'] != sha256(scoreboard).hexdigest()):
            raise ValueError(f'Local grade receipt differs from the independent {arm} rows')
        controls[arm] = dict(ref=run['grade_ref'], result_file=result_file, result_sha256=run['result_sha256'],
                             rows_file=rows_file, rows_sha256=score['rows_sha256'], cases=score['cases'],
                             prediction_seal_sha256=score['prediction_seal_sha256'])
    if (controls['head']['ref'], controls['tail']['ref']) != (
            'jiyujia/enveda-075-v4-pc-dual-margin-score/2', 'jiyujia/enveda-075-mb110-v4-deep-direct-score/1'):
        raise ValueError('Independent parent score versions changed')
    return pins, controls


def package(stage, out, prediction_ref=None, prediction_seal=None):
    pins, controls = references()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('PREDICTIONS', 'SEAL', 'RESULT', 'ROWS', 'ARMS', 'PAIRS', 'POLICY')}
    constants.update({k: getattr(baseline, k) for k in ('CASES', 'BUDGET', 'SOURCES', 'BASE_STOCK_PIN', 'LABEL_REF',
                                                       'LABEL_PIN', 'QUERIES_PIN')})
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ['identity_function'])
    mounted_helpers = functions(HERE / 'deep_c34_pareto.py', ['mounted', 'checked'])
    shared = (write_json, identify_orders)
    if stage == 'predict':
        if prediction_ref or prediction_seal:
            raise ValueError('A blind prediction has no label or score arguments')
        slug = SLUG
        mounts = [v['ref'] for v in pins['predictions'].values()]
        items = (*shared, read_parents, compose, predict)
        call = f'predict(inputs,out,{pins!r})'
    else:
        if (not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', prediction_ref or '')
                or not re.fullmatch(r'[0-9a-f]{64}', prediction_seal or '')):
            raise ValueError('Pin an exact sealed prediction ref and SHA-256')
        slug = SLUG + '-score'
        mounts = [prediction_ref, baseline.LABEL_REF, *(c['ref'] for c in controls.values())]
        metric = functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ['reciprocal', 'paired_scaffold_interval'])
        identity += '\n\n' + metric
        items = (*shared, baseline.label_data, baseline.summarize, read_score_controls, grade)
        call = f'grade(inputs,out,{prediction_ref!r},{prediction_seal!r},{pins!r},{controls!r})'
    source = '\n\n'.join((
        'import csv,json,random,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\n'
        'from math import fsum\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
        identity, mounted_helpers, *(getsource(f) for f in items), call,
    )) + '\n'
    compile(source, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts, competition_sources=[],
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], runtime_sha256=sha256(source.encode()).hexdigest(), mounts=mounts,
                artifacts=[SEAL, PREDICTIONS] if stage == 'predict' else [RESULT, ROWS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--prediction-ref', '--predict-ref')
    cli.add_argument('--prediction-seal', '--predict-pin')
    print(json.dumps(package(**vars(cli.parse_args()))))
