"""Fuse archived C34 and FPNet-A tails at fixed CASMI candidate budget."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as parent
import casmi2022_v4_fpnet_a_tail_score as fpnet
from casmi2022_v4_c41_reserve import roster_digest, write_json
from deep_c34_pareto import checked, mounted
from np60_main_fullwindow_transfer import tail_order
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-v4-two-tail'
PREDICT_REF = f'jiyujia/{SLUG}/1'
HEAD_REF = fpnet.HEAD_REF
FPNET_REF = fpnet.PREDICT_REF
HEAD_SCORE_REF = f'jiyujia/{parent.SLUG}-score/1'
FPNET_SCORE_REF = f'jiyujia/{fpnet.SLUG}/1'
EXPOSURE_REF = fpnet.EXPOSURE_REF
EXPOSURE_PIN = fpnet.EXPOSURE_PIN
ELIGIBLE_PIN = fpnet.ELIGIBLE_PIN
HELD_CASES = fpnet.HELD_CASES
HEAD = fpnet.HEAD
LIMIT = 25
PRIMARY = 'combined'
ARMS = ('head', 'c34_at25', 'head_fpnet', PRIMARY)
SEAL = 'casmi2022_v4_two_tail_seal.json'
PREDICTIONS = 'casmi2022_v4_two_tail_predictions.json'
RESULT = 'casmi2022_v4_two_tail_result.json'
ROWS = 'casmi2022_v4_two_tail_ranks.csv'
POLICY = (
    'Preserve literal B ranks 1–20 and the original candidate count. Retain the sealed FPNet-A order when no '
    'original C34 nominee can occupy rank 25. Otherwise keep the first four unique archived FPNet-A additions '
    'excluding the official C34 identity, then the original B suffix in order, with C34 at position 25. '
    'Honor the original weak-library and APEX no-fallback guard. No new model requests or target-label use in replay.'
)


def merge_tail(b, fpnet_slate, c34, identify):
    """Merge two original B continuations, receiving normalized identity lookup from the caller."""
    head, limit = 20, 25
    if not 1 <= len(b) == len(fpnet_slate) <= limit or fpnet_slate[:head] != b[:head]:
        raise ValueError('FPNet-A slate does not preserve the original B head and budget')
    if c34 is None:
        return fpnet_slate
    baseline_keys = set(map(identify, b))
    c34_key = identify(c34)
    if len(b) != limit or None in baseline_keys or c34_key is None or c34_key in baseline_keys:
        raise ValueError('C34 requires an unused official identity and a full original B slate')
    excluded = baseline_keys | {c34_key}
    additions = []
    for candidate in fpnet_slate[head:]:
        key = identify(candidate)
        if key is None:
            raise ValueError('FPNet-A supplied an invalid official identity')
        if key in excluded:
            continue
        additions.append(candidate)
        excluded.add(key)
        if len(additions) == limit - head - 1:
            break
    return b[:head] + additions + b[head:limit - len(additions) - 1] + [c34]


def join_tails(inputs, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    head_path = mounted(inputs, HEAD_REF, BLIND_SEAL)
    fpnet_path = mounted(inputs, FPNET_REF, FPNET_SEAL)
    head = json.loads(checked(head_path, pins['head']))
    fpnet = json.loads(checked(fpnet_path, pins['fpnet']))
    if any(seal.get('status') != 'sealed' or seal.get('cases') != CASES or seal.get('scans') != CASES
           or seal.get('query_sha256') != QUERY_PIN or seal.get('roster_sha256') != ROSTER_PIN
           or seal.get('no_labels') is not True or seal.get('competition_submission') is not False
           for seal in (head, fpnet)):
        raise ValueError('Predictor parents must be sealed on the same complete blind roster')
    if (head['tail_status'] != 'applied' or fpnet['head_ready'] is not True
            or fpnet['head_source_ref'] != HEAD_REF or fpnet['head_source_seal_sha256'] != pins['head']
            or fpnet['head_protected'] != HEAD or fpnet['new_ice_gl_requests'] != 0):
        raise ValueError('C34 and FPNet-A do not bind the same original B')
    head_rows = json.loads(checked(head_path.with_name(PARENT_PREDICTIONS), head['hashes'][PARENT_PREDICTIONS]))
    fpnet_rows = json.loads(checked(fpnet_path.with_name(FPNET_PREDICTIONS), fpnet['predictions_sha256']))
    if len(head_rows) != CASES or roster_digest(head_rows) != ROSTER_PIN or list(head_rows) != list(fpnet_rows):
        raise ValueError('The two ordered blind prediction rosters differ')
    identify = identity_function()
    output = {}
    for mid, source in head_rows.items():
        continuation = fpnet_rows[mid]
        b, added, fp_arm = (continuation[name] for name in ('head', 'added', 'head_fpnet'))
        c34, guard = source['tail_nominee'], source['guarded']
        if (type(guard) is not bool or any(source[k] != continuation[k] for k in ('v4', 'head', 'guarded'))
                or not all(candidate_literals(values) for values in (b, added, fp_arm, source['v4']))
                or not 1 <= len(source['v4']) == len(b) == len(fp_arm) <= LIMIT
                or len(added) > max(0, len(b) - HEAD) or fp_arm != tail_order(b, added)):
            raise ValueError(f'The sealed FPNet-A continuation changed the original B tail contract at {mid}')
        b_keys = list(map(identify, b))
        if (None in b_keys or len(set(b_keys)) != len(b) or set(b_keys) != set(map(identify, source['v4']))):
            raise ValueError(f'B does not bind the original candidate identity set at {mid}')
        added_keys = list(map(identify, added))
        if (None in added_keys or len(added_keys) != len(set(added_keys)) or set(b_keys).intersection(added_keys)
                or (not guard and (added or c34 is not None))):
            raise ValueError(f'A candidate addition duplicated a baseline member or covered a protected query at {mid}')
        combined = merge_tail(b, fp_arm, c34, identify)
        if c34 is None:
            c34_arm, retained, duplicate = b, len(added), False
            if source['stack25'] != b or source['tail25'] != source['v4']:
                raise ValueError(f'Unexpected C34 replacement without a sealed nominee at {mid}')
        else:
            c34_key = identify(c34)
            c34_arm = b[:-1] + [c34]
            if (len(b) != LIMIT or c34_key is None or c34_key in b_keys or source['stack25'] != c34_arm
                    or source['tail25'] != source['v4'][:-1] + [c34]):
                raise ValueError(f'The original C34 rank-25 nominee did not reproduce at {mid}')
            duplicate = c34_key in added_keys
            retained = sum(identify(s) in added_keys for s in combined[HEAD:-1])
        orders = dict(head=b, c34_at25=c34_arm, head_fpnet=fp_arm, combined=combined)
        if any(len(slate) != len(b) or slate[:HEAD] != b[:HEAD] or len(set(map(identify, slate))) != len(b)
               for slate in orders.values()):
            raise ValueError(f'Combined prediction does not preserve literal ranks, uniqueness, and exact budget at {mid}')
        output[mid] = dict(guarded=guard, has_c34=c34 is not None, fpnet_added=len(added),
                           retained_fpnet=retained, duplicate_nominee=duplicate, orders=orders)
    if (sum(r['guarded'] for r in output.values()) != head['actions']['guarded']
            or sum(r['has_c34'] for r in output.values()) != head['actions']['tail']
            or sum(r['fpnet_added'] > 0 for r in output.values()) != fpnet['counts']['changed']
            or sum(r['fpnet_added'] for r in output.values()) != fpnet['counts']['inserted']):
        raise ValueError('Replay counts differ from the two sealed nomination arms')
    return output


def predict(inputs, out, pins):
    if any(any(inputs.rglob(name)) for name in (LABEL_FILE, EXPOSURE_FILE, HEAD_RESULT, FPNET_RESULT)):
        raise ValueError('The archive replay cannot see independent labels or prior grades')
    rows = join_tails(inputs, pins)
    out.mkdir(parents=True, exist_ok=True)
    payload = write_json(out / PREDICTIONS, rows)
    counts = dict(guarded=sum(r['guarded'] for r in rows.values()),
                  c34=sum(r['has_c34'] for r in rows.values()),
                  fpnet=sum(r['fpnet_added'] > 0 for r in rows.values()),
                  both=sum(r['has_c34'] and r['fpnet_added'] > 0 for r in rows.values()),
                  same_nominee=sum(r['duplicate_nominee'] for r in rows.values()),
                  retained_fpnet=sum(r['retained_fpnet'] for r in rows.values()),
                  combined_changed=sum(r['orders'][PRIMARY] != r['orders']['head'] for r in rows.values()))
    seal = dict(status='sealed', cases=len(rows), pins=pins, policy=POLICY, primary=PRIMARY, arms=list(ARMS),
                no_labels=True, competition_submission=False, new_model_requests=0, protected_prefix=HEAD,
                max_candidates=LIMIT, roster_sha256=ROSTER_PIN, predictions_sha256=payload, counts=counts)
    print(json.dumps(dict(prediction_sha256=write_json(out / SEAL, seal), counts=counts)), flush=True)


def summarize(rows):
    def rr(rank):
        return 1 / rank if rank else 0.

    if not rows:
        return dict(cases=0, metrics={}, contrasts={})
    metrics = {}
    for arm in ARMS:
        ranks = [row[arm] for row in rows]
        metrics[arm] = dict(mrr25=fsum(map(rr, ranks)) / len(rows), top1=ranks.count(1),
                            top5=sum(0 < rank <= 5 for rank in ranks), top25=sum(bool(rank) for rank in ranks))
    contrasts = {}
    for arm, baseline in (('c34_at25', 'head'), ('head_fpnet', 'head'), (PRIMARY, 'head'),
                          (PRIMARY, 'c34_at25'), (PRIMARY, 'head_fpnet')):
        changes = [dict(scaffold=r['scaffold'], paired_delta_rr=rr(r[arm]) - rr(r[baseline])) for r in rows]
        contrasts[f'{arm}_vs_{baseline}'] = dict(
            delta_mrr25=fsum(r['paired_delta_rr'] for r in changes) / len(rows),
            paired_scaffold=paired_scaffold_interval(changes, 'paired'),
            improved=sum(r['paired_delta_rr'] > 0 for r in changes),
            worsened=sum(r['paired_delta_rr'] < 0 for r in changes),
            gained_top25=sum(not r[baseline] and bool(r[arm]) for r in rows),
            lost_top25=sum(bool(r[baseline]) and not r[arm] for r in rows),
        )
    return dict(cases=len(rows), metrics=metrics, contrasts=contrasts)


def score_rows(inputs, out, pins, score_pins, prediction_pin):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    seal_path = mounted(inputs, PREDICT_REF, SEAL)
    seal = json.loads(checked(seal_path, prediction_pin))
    expected = dict(status='sealed', cases=CASES, pins=pins, policy=POLICY, primary=PRIMARY, arms=list(ARMS),
                    no_labels=True, competition_submission=False, new_model_requests=0, protected_prefix=HEAD,
                    max_candidates=LIMIT, roster_sha256=ROSTER_PIN)
    if any(seal[k] != v for k, v in expected.items()):
        raise ValueError('Scoring requires the exact scope-bound blinded fusion')
    predictions = json.loads(checked(seal_path.with_name(PREDICTIONS), seal['predictions_sha256']))
    if len(predictions) != CASES or roster_digest(predictions) != ROSTER_PIN:
        raise ValueError('Wrong blind prediction roster')
    audit_path = mounted(inputs, EXPOSURE_REF, EXPOSURE_FILE)
    audit = json.loads(checked(audit_path, EXPOSURE_PIN))
    eligible = audit['eligible_ids']
    if (audit['status'] != 'AUDITED' or audit['cases'] != CASES or audit['blind_roster_sha256'] != ROSTER_PIN
            or audit['assets']['blind'] != dict(ref=BLIND_REF, manifest_sha256=BLIND_PIN)
            or audit['assets']['labels'] != dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)
            or audit['case_counts_by_first_exclusion']['eligible'] != HELD_CASES or eligible['sha256'] != ELIGIBLE_PIN):
        raise ValueError('The fixed independent 42-case exposure audit changed')
    held = json.loads(checked(audit_path.with_name(eligible['file']), ELIGIBLE_PIN))
    label_path = mounted(inputs, LABEL_REF, LABEL_MANIFEST)
    label_seal = json.loads(checked(label_path, LABEL_MANIFEST_PIN))
    if (len(held) != HELD_CASES or len(set(held)) != HELD_CASES or not set(held) <= predictions.keys()
            or label_seal['status'] != 'sealed' or label_seal['mode'] != 'labels'
            or label_seal['labels_exported'] is not True or label_seal['cases'] != CASES
            or label_seal['cohort_roster_sha256'] != ROSTER_PIN or label_seal['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN):
        raise ValueError('The score is outside the frozen holdout or truth roles')
    labels = list(csv.DictReader(StringIO(checked(label_path.with_name(LABEL_FILE), LABEL_PIN).decode())))
    if [r['molecule_id'] for r in labels] != list(predictions):
        raise ValueError('The frozen blind and label query rosters differ')

    def prior_rows(ref, result_file, rows_file, pin, pred_pin, rank_field):
        path = mounted(inputs, ref, result_file)
        result = json.loads(checked(path, pin))
        if (result['status'] != 'scored' or result['cases'] != HELD_CASES or result['input_cases'] != CASES
                or result['prediction_seal_sha256'] != pred_pin or result['eligible_ids_sha256'] != ELIGIBLE_PIN
                or result['exposure_sha256'] != EXPOSURE_PIN or result['labels_ref'] != LABEL_REF):
            raise ValueError(f'Prior score does not reconcile the independent controls: {ref}')
        prior = list(csv.DictReader(StringIO(checked(path.with_name(rows_file), result[rank_field]).decode())))
        expected_ids = set(held)
        if len(prior) != HELD_CASES or {r['molecule_id'] for r in prior} != expected_ids:
            raise ValueError(f'The paired control rows differ from the locked holdout: {ref}')
        return {r['molecule_id']: r for r in prior}

    c34_prior = prior_rows(HEAD_SCORE_REF, HEAD_RESULT, HEAD_ROWS, score_pins['head_score'], pins['head'], 'ranks_sha256')
    fpnet_prior = prior_rows(FPNET_SCORE_REF, FPNET_RESULT, FPNET_ROWS, score_pins['fpnet_score'], pins['fpnet'], 'rows_sha256')
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label['molecule_id']
        if mid not in fpnet_prior:
            continue
        truth = identify(label['truth_smiles'])
        record, old = predictions[mid], fpnet_prior[mid]
        if truth is None or re.fullmatch('[a-f0-9]{64}', old['scaffold']) is None:
            raise ValueError(f'Truth or previously audited scaffold key is invalid at {mid}')
        ranks = {}
        for arm in ARMS:
            slate = record['orders'][arm]
            keys = list(map(identify, slate))
            if None in keys or len(keys) != len(set(keys)) or slate[:HEAD] != record['orders']['head'][:HEAD]:
                raise ValueError(f'Protected or original normalized candidate list changed at {mid}/{arm}')
            ranks[arm] = keys.index(truth) + 1 if truth in keys else 0
        if (ranks['head'], ranks['c34_at25'], ranks['head_fpnet']) != (
                int(old['head']), int(c34_prior[mid]['stack25']), int(old['head_fpnet'])):
            raise ValueError(f'Recomputed baseline rank does not reproduce both independent prior grades at {mid}')
        rows.append(dict(molecule_id=mid, scaffold=old['scaffold'], **ranks,
                         **{k: v for k, v in record.items() if k != 'orders'}))
    if len(rows) != HELD_CASES:
        raise ValueError('The final score must grade every fixed held query')
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    groups = dict(all=rows, guarded=[r for r in rows if r['guarded']],
                  both=[r for r in rows if r['has_c34'] and r['fpnet_added']],
                  c34_only=[r for r in rows if r['has_c34'] and not r['fpnet_added']],
                  fpnet_only=[r for r in rows if r['fpnet_added'] and not r['has_c34']])
    result = dict(status='scored', cases=len(rows), input_cases=CASES, prediction_ref=PREDICT_REF,
                  prediction_seal_sha256=prediction_pin, policy=POLICY, primary=PRIMARY,
                  exposure_sha256=EXPOSURE_PIN, eligible_ids_sha256=ELIGIBLE_PIN, control_pins=score_pins,
                  rows_sha256=sha256(table.read_bytes()).hexdigest(), competition_submission=False,
                  new_model_requests=0, counts=seal['counts'], cohorts={k: summarize(v) for k, v in groups.items()})
    write_json(out / RESULT, result)
    print(json.dumps(result['cohorts']['all']), flush=True)


def build(out, prediction_seal=None):
    if prediction_seal is not None and not re.fullmatch('[a-f0-9]{64}', prediction_seal):
        raise ValueError('Use the exact successful new blind prediction seal')
    head, fp = [json.loads((REFS / f'075-casmi2022-v4-{key}-2026-11-29.json').read_bytes())
                for key in ('missing-ce', 'fpnet-tail')]
    head_result, fp_result = head['result'], fp['result']
    if (head['status'] != 'VERIFIED' or fp['status'] != 'VERIFIED' or head['predict_ref'] != HEAD_REF
            or fp['predict_ref'] != FPNET_REF or head['grade_ref'] != HEAD_SCORE_REF or fp['grade_ref'] != FPNET_SCORE_REF
            or head_result['head_phase_complete'] is not True or head_result['tail_phase_complete'] is not True
            or fp_result['head_ready'] is not True or fp_result['head_seal_sha256'] != head['prediction_seal_sha256']
            or any(x['eligible_ids_sha256'] != ELIGIBLE_PIN or x['exposure_sha256'] != EXPOSURE_PIN
                   or x['cases'] != HELD_CASES or x['input_cases'] != parent.CASES for x in (head_result, fp_result))):
        raise ValueError('Require both verified independent control grades of the same B and held population')
    pins = dict(head=head['prediction_seal_sha256'], fpnet=fp['prediction_seal_sha256'])
    score_pins = dict(head_score=head['result_sha256'], fpnet_score=fp['result_sha256'])
    if any(re.fullmatch('[a-f0-9]{64}', pin) is None for pin in (*pins.values(), *score_pins.values())):
        raise ValueError('A sealed source digest is not SHA-256')
    constants = {k: globals()[k] for k in ('PREDICT_REF', 'HEAD_REF', 'FPNET_REF', 'HEAD_SCORE_REF', 'FPNET_SCORE_REF',
                 'EXPOSURE_REF', 'EXPOSURE_PIN', 'ELIGIBLE_PIN', 'HELD_CASES', 'HEAD', 'LIMIT', 'PRIMARY', 'ARMS',
                 'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'POLICY')}
    constants.update({k: getattr(parent, k) for k in ('CASES', 'BLIND_SEAL', 'BLIND_REF', 'BLIND_PIN', 'QUERY_PIN',
                       'ROSTER_PIN', 'LABEL_REF', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_FILE', 'LABEL_PIN',
                       'EXPOSURE_FILE')})
    constants.update(PARENT_PREDICTIONS=parent.PREDICTIONS, FPNET_SEAL=fpnet.SEAL,
                     FPNET_PREDICTIONS=fpnet.TAIL_PREDICTIONS, HEAD_RESULT=parent.SCORE_FILE, HEAD_ROWS=parent.RANKS_FILE,
                     FPNET_RESULT=fpnet.RESULT, FPNET_ROWS=fpnet.ROWS)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    parts = ['import csv,json,random,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
             'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\n'
             'from math import fsum\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
             common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
             functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
             *(getsource(f) for f in (mounted, checked, write_json, roster_digest))]
    if prediction_seal is None:
        slug, mounts, outputs = SLUG, [HEAD_REF, FPNET_REF], [SEAL, PREDICTIONS]
        parts.extend((getsource(fpnet.candidate_literals), getsource(tail_order), getsource(merge_tail),
                      getsource(join_tails), getsource(predict),
                      f'predict(inputs, out, {pins!r})'))
    else:
        slug, outputs = SLUG + '-score', [RESULT, ROWS]
        mounts = [PREDICT_REF, HEAD_SCORE_REF, FPNET_SCORE_REF, EXPOSURE_REF, parent.LABEL_REF]
        parts.extend((functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ('paired_scaffold_interval',)),
                      getsource(summarize), getsource(score_rows), f'score_rows(inputs, out, {pins!r}, {score_pins!r}, {prediction_seal!r})'))
    runtime = '\n\n'.join(parts) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', mounts=mounts, outputs=outputs, pins=pins,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--prediction-seal')
    print(json.dumps(build(**vars(cli.parse_args()))))
