"""Replay a same-slot C41 merge loss and the frozen C34 reserve on CASMI 2022."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as parent
from deep_c34_pareto import checked, mounted
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-v4-c41-reserve'
PREDICT_REF = f'jiyujia/{SLUG}/1'
PARENT_REF = f'jiyujia/{parent.SLUG}/1'
PARENT_SCORE_REF = f'jiyujia/{parent.SLUG}-score/1'
EXPOSURE_REF = 'jiyujia/enveda-075-casmi2022-holdout-exposure/3'
E004 = 'e004_candidate_inputs.json'
SEAL = 'casmi2022_c41_reserve_seal.json'
PREDICTIONS = 'casmi2022_c41_reserve_predictions.json'
RESULT = 'casmi2022_c41_reserve_result.json'
ROWS = 'casmi2022_c41_reserve_ranks.csv'
BUDGET = 25
HELD_CASES = 42
ARMS = ('v4', 'c34_at25', 'c41_at25', 'c34_then_c41_at25')
PRIMARY = 'c34_then_c41_at25'
POLICY = (
    'For original weak-library and APEX-eligible full slates, nominate the first official identity in the sealed '
    'original C41 order absent from both C43 prefusion and final v4. Compare with the same-parent sealed C34 '
    'nominee and give C34 precedence in the fallback arm. Each arm preserves literal v4 ranks 1–24 and permits '
    'only one original rank-25 replacement. No fit, forward requests, source thresholds or access to held labels.'
)


def write_json(path, value):
    raw = (json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def roster_digest(rows):
    return sha256(''.join(f'{mid}\n' for mid in rows).encode()).hexdigest()


def replay(inputs, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    path = mounted(inputs, PARENT_REF, BLIND_SEAL)
    seal = json.loads(checked(path, pins['parent']))
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['no_labels'] is not True
            or seal['competition_submission'] is not False or seal['roster_sha256'] != ROSTER_PIN
            or seal['query_sha256'] != QUERY_PIN or seal['tail_status'] != 'applied'):
        raise ValueError('Original v4 or C34 prediction lacks its full blind seal')
    rows = json.loads(checked(path.with_name(PARENT_PREDICTIONS), seal['hashes'][PARENT_PREDICTIONS]))
    captures = json.loads(checked(path.with_name(E004), pins['e004']))
    c41, c43 = captures['pubchem'], captures['prefusion']
    if (len(rows) != CASES or roster_digest(rows) != ROSTER_PIN or not rows.keys() == c41.keys() == c43.keys()
            or sum(r['guarded'] for r in rows.values()) != seal['actions']['guarded']):
        raise ValueError('Original independent branch and final v4 rosters do not match')
    results = {}
    for mid, row in rows.items():
        base, deep, guard = row['v4'], row['tail_nominee'], row['guarded']
        stock = list(map(identify, base))
        if type(guard) is not bool or not 1 <= len(base) == len(set(stock)) <= BUDGET or None in stock:
            raise ValueError(f'Invalid v4 candidate budget or protection at {mid}')
        full_guard = guard and len(base) == BUDGET
        deep_key = identify(deep) if deep is not None else None
        expected = base[:-1] + [deep] if deep is not None else base
        if (row['tail25'] != expected or (deep is not None and
                (not full_guard or deep_key is None or deep_key in stock))):
            raise ValueError(f'Frozen same-slot C34 control was invalid at {mid}')
        pc, prefusion = c41[mid]['pc'], c43[mid]
        if (not isinstance(pc, list) or not isinstance(prefusion, list)
                or any(not isinstance(s, str) or not s for s in pc + prefusion)):
            raise ValueError(f'Invalid original C41/C43 candidates at {mid}')
        excluded = set(stock) | set(map(identify, prefusion)) | {None}
        c41_rank, candidate = next(((i, s) for i, s in enumerate(pc, 1)
                                    if full_guard and identify(s) not in excluded), (0, None))
        c41_only = base[:-1] + [candidate] if candidate is not None else base
        orders = dict(v4=base, c34_at25=expected, c41_at25=c41_only,
                      c34_then_c41_at25=expected if deep is not None else c41_only)
        same_nominee = candidate is not None and identify(candidate) == deep_key
        if any(order[:-1] != base[:-1] or len(set(map(identify, order))) != len(base) for order in orders.values()):
            raise ValueError(f'An arm mutated a protected rank or candidate budget at {mid}')
        results[mid] = dict(orders=orders, eligible=full_guard, c41_rank=c41_rank, has_c34=deep is not None,
                            has_c41=candidate is not None, same_nominee=same_nominee)
    if sum(r['has_c34'] for r in results.values()) != seal['actions']['tail']:
        raise ValueError('C34 coverage differs from the same-run frozen action count')
    return results


def predict(inputs, out, pins):
    if any(inputs.rglob(LABEL_FILE)):
        raise ValueError('Holdout labels may only be mounted for independent scoring')
    rows = replay(inputs, pins)
    payload_pin = write_json(out / PREDICTIONS, rows)
    counts = {field: sum(row[field] for row in rows.values())
              for field in ('eligible', 'has_c34', 'has_c41', 'same_nominee')}
    counts['both'] = sum(row['has_c34'] and row['has_c41'] for row in rows.values())
    write_json(out / SEAL, dict(status='sealed', cases=CASES, pins=pins, primary=PRIMARY, arms=list(ARMS),
                               predictions_sha256=payload_pin, no_labels=True, competition_submission=False,
                               new_model_requests=0, candidate_budget=BUDGET, protected_prefix=BUDGET - 1,
                               counts=counts, policy=POLICY))
    print(json.dumps(counts), flush=True)


def summarize(rows):
    if not rows:
        return dict(cases=0, metrics={}, contrasts={})

    def reciprocal(rank):
        return 1 / rank if rank else 0

    metrics = {arm: dict(mrr25=fsum(reciprocal(row[arm]) for row in rows) / len(rows),
                         top25=sum(bool(row[arm]) for row in rows), top5=sum(0 < row[arm] <= 5 for row in rows),
                         top1=sum(row[arm] == 1 for row in rows)) for arm in ARMS}
    contrasts = {}
    for arm, control in (('c34_at25', 'v4'), ('c41_at25', 'v4'), (PRIMARY, 'v4'),
                         ('c41_at25', 'c34_at25'), (PRIMARY, 'c34_at25')):
        changes = [dict(scaffold=row['scaffold'], comparison_delta_rr=reciprocal(row[arm]) - reciprocal(row[control]))
                   for row in rows]
        contrasts[f'{arm}_vs_{control}'] = dict(
            delta_mrr25=fsum(row['comparison_delta_rr'] for row in changes) / len(rows),
            gained_top25=sum(bool(row[arm]) and not row[control] for row in rows),
            lost_top25=sum(bool(row[control]) and not row[arm] for row in rows),
            paired_scaffold=paired_scaffold_interval(changes, 'comparison'),
        )
    return dict(cases=len(rows), metrics=metrics, contrasts=contrasts)


def grade(inputs, out, pins, score_pins, prediction_pin):
    from rdkit import Chem

    seal_path = mounted(inputs, PREDICT_REF, SEAL)
    seal = json.loads(checked(seal_path, prediction_pin))
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['pins'] != pins or seal['policy'] != POLICY
            or seal['primary'] != PRIMARY or seal['arms'] != list(ARMS) or seal['no_labels'] is not True
            or seal['competition_submission'] is not False or seal['new_model_requests'] != 0):
        raise ValueError('Independent scoring requires the exact blind prediction seal')
    predictions = json.loads(checked(seal_path.with_name(PREDICTIONS), seal['predictions_sha256']))
    if predictions != replay(inputs, pins) or list(predictions) != sorted(predictions):
        raise ValueError('Sealed blind predictions do not replay against their exact sources')
    exposure_path = mounted(inputs, EXPOSURE_REF, EXPOSURE_FILE)
    exposure = json.loads(checked(exposure_path, score_pins['exposure']))
    eligible = exposure['eligible_ids']
    if (exposure['status'] != 'AUDITED' or exposure['cases'] != CASES or exposure['blind_roster_sha256'] != ROSTER_PIN
            or exposure['case_counts_by_first_exclusion']['eligible'] != HELD_CASES
            or exposure['assets']['blind'] != dict(ref=BLIND_REF, manifest_sha256=BLIND_PIN)
            or exposure['assets']['labels'] != dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)
            or eligible['sha256'] != score_pins['eligible']):
        raise ValueError('The original 42-case exposure audit changed')
    ids = json.loads(checked(exposure_path.with_name(eligible['file']), eligible['sha256']))
    if len(ids) != HELD_CASES or len(set(ids)) != HELD_CASES or not set(ids) <= predictions.keys():
        raise ValueError('The held population does not match the frozen audit')
    labels_path = mounted(inputs, LABEL_REF, LABEL_MANIFEST)
    label_seal = json.loads(checked(labels_path, LABEL_MANIFEST_PIN))
    if (label_seal['status'] != 'sealed' or label_seal['mode'] != 'labels' or label_seal['labels_exported'] is not True
            or label_seal['cases'] != CASES or label_seal['cohort_roster_sha256'] != ROSTER_PIN
            or label_seal['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN):
        raise ValueError('Changed independent holdout labels')
    labels = list(csv.DictReader(StringIO(checked(labels_path.with_name(LABEL_FILE), LABEL_PIN).decode())))
    if [r['molecule_id'] for r in labels] != list(predictions):
        raise ValueError('Label roster differs from the blind population')
    prior_path = mounted(inputs, PARENT_SCORE_REF, PARENT_SCORE_FILE)
    prior = json.loads(checked(prior_path, score_pins['prior_result']))
    if (prior['status'] != 'scored' or prior['cases'] != HELD_CASES or prior['prediction_seal_sha256'] != pins['parent']
            or prior['eligible_ids_sha256'] != eligible['sha256'] or prior['ranks_sha256'] != score_pins['prior_rows']
            or prior['tail_phase_complete'] is not True):
        raise ValueError('Original independent C34 score has changed')
    prior_ranks = {row['molecule_id']: row for row in csv.DictReader(StringIO(
        checked(prior_path.with_name(PARENT_RANKS), prior['ranks_sha256']).decode()))}
    if prior_ranks.keys() != set(ids):
        raise ValueError('Original independently scored comparison roster differs')
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label['molecule_id']
        if mid not in prior_ranks:
            continue
        row = predictions[mid]
        truth = identify(label['truth_smiles'])
        if truth is None:
            raise ValueError(f'Undefined competition-metric identity for {mid}')
        ranks = {arm: next((i for i, s in enumerate(slate, 1) if identify(s) == truth), 0)
                 for arm, slate in row['orders'].items()}
        if (ranks['v4'], ranks['c34_at25']) != tuple(int(prior_ranks[mid][k]) for k in ('v4', 'tail25')):
            raise ValueError(f'Recomputed truth differs from independently scored v4/C34 at {mid}')
        scaffold = min(generic_cores(Chem.MolFromSmiles(label['truth_smiles'])), default='__acyclic__')
        rows.append(dict(molecule_id=mid, scaffold=scaffold, **{k: v for k, v in row.items() if k != 'orders'}, **ranks))
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    cohorts = dict(all=rows, eligible=[r for r in rows if r['eligible']],
                   both_distinct=[r for r in rows if r['has_c34'] and r['has_c41'] and not r['same_nominee']],
                   c41_fallback=[r for r in rows if r['has_c41'] and not r['has_c34']])
    report = dict(status='scored', cases=len(rows), input_cases=CASES, prediction_ref=PREDICT_REF,
                  prediction_seal_sha256=prediction_pin, primary=PRIMARY, policy=POLICY, prior_score_ref=PARENT_SCORE_REF,
                  exposure_sha256=score_pins['exposure'], eligible_ids_sha256=eligible['sha256'],
                  rows_sha256=sha256(table.read_bytes()).hexdigest(), competition_submission=False,
                  new_model_requests=0, cohorts={name: summarize(group) for name, group in cohorts.items()})
    write_json(out / RESULT, report)
    print(json.dumps(report['cohorts']['all']), flush=True)


def build(out, prediction_seal=None):
    if prediction_seal is not None and not re.fullmatch('[a-f0-9]{64}', prediction_seal):
        raise ValueError('Use the exact independent blind prediction seal')
    prior, e004 = (json.loads((REFS / f'075-casmi2022-v4-{role}-2026-11-29.json').read_bytes())
                   for role in ('missing-ce', 'engine1-cpu-archive'))
    score = prior['result']
    archive = e004['audit']
    if (prior['status'] != 'VERIFIED' or e004['status'] != 'VERIFIED' or prior['predict_ref'] != PARENT_REF
            or prior['grade_ref'] != PARENT_SCORE_REF or prior['exposure_ref'] != EXPOSURE_REF
            or score['cases'] != HELD_CASES or score['prediction_seal_sha256'] != prior['prediction_seal_sha256']
            or score['tail_phase_complete'] is not True or archive['parent_seal_sha256'] != prior['prediction_seal_sha256']):
        raise ValueError('Expected the already verified CASMI v4 blind and C34 grading lineage')
    pins = dict(parent=prior['prediction_seal_sha256'], e004=archive['e004_sha256'])
    names = ('PREDICT_REF', 'PARENT_REF', 'PARENT_SCORE_REF', 'EXPOSURE_REF', 'E004', 'SEAL', 'PREDICTIONS',
             'RESULT', 'ROWS', 'BUDGET', 'HELD_CASES', 'ARMS', 'PRIMARY', 'POLICY')
    constants = {name: globals()[name] for name in names}
    constants.update({name: getattr(parent, name) for name in (
        'BLIND_SEAL', 'BLIND_REF', 'BLIND_PIN', 'QUERY_PIN', 'ROSTER_PIN', 'CASES', 'LABEL_REF', 'LABEL_MANIFEST',
        'LABEL_MANIFEST_PIN', 'LABEL_FILE', 'LABEL_PIN', 'EXPOSURE_FILE')})
    constants.update(PARENT_PREDICTIONS=parent.PREDICTIONS, PARENT_SCORE_FILE=parent.SCORE_FILE, PARENT_RANKS=parent.RANKS_FILE)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    block = ['import csv, json, random, subprocess, sys\nfrom collections import Counter, defaultdict\n'
             'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\n'
             'from math import fsum\nfrom pathlib import Path\ninputs = Path("/kaggle/input")\nout = Path("/kaggle/working")',
             common['METRIC_BOOTSTRAP'], '\n'.join(f'{k} = {v!r}' for k, v in constants.items()),
             functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
             *(getsource(f) for f in (mounted, checked, write_json, roster_digest, replay))]
    if prediction_seal is None:
        slug, mounts, outputs = SLUG, [PARENT_REF], [SEAL, PREDICTIONS]
        block.extend((getsource(predict), f'predict(inputs, out, {pins!r})'))
    else:
        slug = SLUG + '-score'
        mounts, outputs = [PREDICT_REF, PARENT_REF, PARENT_SCORE_REF, EXPOSURE_REF, parent.LABEL_REF], [RESULT, ROWS]
        score_pins = dict(exposure=prior['exposure_sha256'], eligible=score['eligible_ids_sha256'],
                          prior_result=prior['result_sha256'], prior_rows=score['ranks_sha256'])
        block.extend((functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
                      functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ('paired_scaffold_interval',)),
                      getsource(summarize), getsource(grade), f'grade(inputs, out, {pins!r}, {score_pins!r}, {prediction_seal!r})'))
    runtime = '\n\n'.join(block) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw_meta = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw_meta)
    return dict(ref=metadata['id'] + '/1', mounts=mounts, outputs=outputs, pins=pins,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw_meta).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prediction-seal')
    print(json.dumps(build(**vars(parser.parse_args()))))
