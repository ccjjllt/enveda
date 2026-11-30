"""Replay the frozen C45 terminal transposition on the independent RIKEN archive."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from c45_terminal_witness import ARMS, BRANCHES, LOCK, molecular_formula, nominate, ranks
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-riken-c45-terminal-witness'
OWNER = 'jiyujia'
PREDICT_VERSION = 2
V80 = '461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e'
BASELINE = 'baseline_submission.csv'
BASELINE_PIN = 'def8cfab0f3594a07aeeb8ef58fe445ebb97881c7b53870c8bb89a6d6486d06b'
C45_AUDIT = 'candidate_audit.json'
C45_AUDIT_PIN = 'aa0eda72d159c609daa374b449266b8a028e16669b41fce64d96fed921eaf115'
METRIC_PIN = 'c61d163f1bb768313fd0863822952f035f343924f37e3f5e4b5883ccef7e6201'
ARCHIVE = 'pc_guard_gpu_archive.json'
ARCHIVE_SEAL = 'pc_guard_blind_seal.json'
STOCK = 'koushik_stock.csv'
APEX = 'pc_guard_apex_provenance.json'
ACTIONS = 'pc_guard_blind_actions.json'
LIBRARY = 'frozen_candidate_evidence.parquet'
PRE = 'submission_pre_apex_extlib.csv'
POST = 'pc_guard_post_apex.csv'
SEAL = 'riken_c45_terminal_seal.json'
PREDICTIONS = 'riken_c45_terminal_predictions.json'
RESULT = 'riken_c45_terminal_result.json'
ROWS = 'riken_c45_terminal_rows.csv'
CASES, SCANS = 80, 212
POLICY = ('Use only the frozen early_only C45 terminal arm on the exact original v80 RIKEN stock. '
          'Allow a first-place transposition only with a same-formula original slot 2–5, finite same-run '
          'library similarity below 0.825, observed APEX result and verified zero APEX promotion. '
          'Preserve candidates, protect unverifiable observations and make zero new model requests.')


def predict(out, config):
    import pandas as pd
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = mounted(config['ref'].split('/')[1], ARCHIVE_SEAL)
    archive_seal = json.loads(payload(path, config['seal_sha256']))
    gpu = json.loads(payload(path.with_name(ARCHIVE), config['archive_sha256']))
    if (archive_seal['status'] != 'sealed' or gpu['status'] != 'sealed' or gpu['source_sha256'] != V80
            or archive_seal['gpu_archive_sha256'] != config['archive_sha256']
            or archive_seal['query_sha256'] != gpu['query_sha256'] or gpu['query_sha256'] != config['query_sha256']
            or (archive_seal['cases'], archive_seal['scans']) != (CASES, SCANS)
            or (gpu['cases'], gpu['scans']) != (CASES, SCANS) or archive_seal['new_model_requests']
            or archive_seal['stock_last'] is not True or 'Tesla T4' not in gpu['device']):
        raise ValueError('Wrong original v80 RIKEN GPU archive')

    def read(name):
        return payload(path.with_name(name), gpu['hashes'][name])

    c45_audit = json.loads(payload(path.with_name(C45_AUDIT), C45_AUDIT_PIN))
    if (c45_audit['baseline_sha256'] != BASELINE_PIN or c45_audit['metric_source_sha256'] != METRIC_PIN
            or c45_audit['monotone_rank_assertions_passed'] is not True):
        raise ValueError('C45 bytes were not verified by the same-run original candidate audit')
    early = rankings(payload(path.with_name(BASELINE), BASELINE_PIN))
    stock, before, after = [rankings(read(name)) for name in (STOCK, PRE, POST)]
    actions, apex = [json.loads(read(name)) for name in (ACTIONS, APEX)]
    archived = json.loads(read('pc_guard_blind_predictions.json'))
    pool = pd.read_parquet(BytesIO(read(LIBRARY)), columns=['molecule_id', 'library_max'])
    library = pool.groupby('molecule_id').library_max.max().to_dict()
    observed = apex['observed']
    if (len(stock) != CASES or any(x.keys() != stock.keys() for x in (early, before, after, actions, archived))
            or not library.keys() <= stock.keys() or apex['verified_both_sources'] is not True
            or not observed.keys() <= stock.keys() or apex['original_audit']['molecules'] != CASES
            or any(type(flag) is not bool or flag != (before[mid][0] != after[mid][0])
                   for mid, flag in observed.items())
            or apex['original_audit']['promoted'] != sum(observed.values())):
        raise ValueError('Original RIKEN library, literal slate or paired APEX evidence differs')
    identify = identity_function()
    rows, reasons = {}, Counter()
    empty_branches = dict.fromkeys(BRANCHES, ())
    for mid in sorted(stock):
        value = library.get(mid)
        reference = float(value) if value is not None and math.isfinite(value) else None
        action, flag = actions[mid], observed.get(mid)
        guarded = flag is False and reference is not None and reference < LOCK
        if (archived[mid]['stock'] != stock[mid] or action['apex_promotion'] is not flag
                or action['library_max'] != reference or action['guarded_no_apex_weak'] is not guarded):
            raise ValueError(f'Original stage audit differs at {mid}')
        reason, slot = 'protected', 0
        if guarded:
            try:
                choice = nominate(stock[mid], early[mid], empty_branches, False, identify)
                reason, slot = choice['reason'], choice['slots']['early_only']
            except ValueError:
                reason = 'invalid_metric_identity'
        rows[mid] = dict(size=len(stock[mid]), slot=slot, reason=reason, protected=not guarded,
                         apex_promotion=flag, library_strong=reference is not None and reference >= LOCK)
        reasons[reason] += 1
    pin = dump(out / PREDICTIONS, rows)
    dump(out / SEAL, dict(status='sealed', policy=POLICY, inputs=config, cases=CASES, scans=SCANS,
                          predictions_sha256=pin, stock_sha256=gpu['hashes'][STOCK], baseline_sha256=BASELINE_PIN,
                          stock_literal_parity=CASES, apex_observed=len(observed), apex_promoted=sum(observed.values()),
                          reasons=dict(reasons), actions=sum(bool(row['slot']) for row in rows.values()),
                          no_labels=True, new_model_requests=0, competition_submission=False))


def grade(out, prediction, pin, program, control, original):
    path = mounted(prediction.split('/')[1], SEAL)
    seal = json.loads(payload(path, pin))
    if (seal['status'] != 'sealed' or seal['inputs'] != program or seal['policy'] != POLICY
            or (seal['cases'], seal['scans']) != (CASES, SCANS) or seal['stock_literal_parity'] != CASES
            or seal['no_labels'] is not True or seal['new_model_requests'] or seal['competition_submission']):
        raise ValueError('Independent scoring requires the exact C45 treatment seal')
    decisions = json.loads(payload(path.with_name(PREDICTIONS), seal['predictions_sha256']))
    ref, report_pin, row_pin, factor_pin = control
    path = mounted(ref.split('/')[1], 'riken_v80_factorial_result.json')
    verified = json.loads(payload(path, report_pin))
    prior_ref, prior_pin, prior_rows_pin = original
    prior_path = mounted(prior_ref.split('/')[1], 'pc_guard_blind_result.json')
    prior = json.loads(payload(prior_path, prior_pin))
    if (verified['status'] != 'scored' or (verified['cases'], verified['scans']) != (CASES, SCANS)
            or verified['stocks_and_joint_truth_parity'] != CASES or verified['prediction_pin'] != factor_pin
            or verified['rows_sha256'] != row_pin or verified['competition_submission']
            or (verified['previous_grade_ref'], verified['previous_grade_pin']) != (prior_ref, prior_pin)
            or prior['status'] != 'scored' or prior['blind_ref'] != program['ref']
            or prior['blind_seal_sha256'] != program['seal_sha256'] or prior['gpu_archive_sha256'] != program['archive_sha256']
            or prior['rows_sha256'] != prior_rows_pin):
        raise ValueError('Official identity ranks were not independently scored on the exact original archive')
    gold = list(csv.DictReader(StringIO(payload(path.with_name('riken_v80_factorial_rows.csv'), row_pin).decode())))
    old = list(csv.DictReader(StringIO(payload(prior_path.with_name('pc_guard_blind_score_rows.csv'), prior_rows_pin).decode())))
    comparison = {r['molecule_id']: (r['stock'], r['scaffold']) for r in old}
    if (len(gold) != CASES or len(old) != CASES or len({r['scaffold'] for r in gold}) != CASES
            or len(decisions) != CASES or decisions.keys() != comparison.keys()
            or decisions.keys() != {r['molecule_id'] for r in gold}):
        raise ValueError('Frozen predictions and independently formed truth ranks have different rosters')
    rows = []
    for record in gold:
        mid, scaffold, stock = record['molecule_id'], record['scaffold'], int(record['stock'])
        case = decisions[mid]
        slot, protected = case['slot'], case['protected']
        if ((record['stock'], scaffold) != comparison[mid] or not 0 <= stock <= case['size'] <= 25
                or str(case['library_strong']) != record['library_strong']
                or str(case['apex_promotion'] is True) != record['apex_promoted']
                or (slot and (protected or not 2 <= slot <= min(5, case['size'])))):
            raise ValueError(f'Invalid official-rank parity or protected slot at {mid}')
        rank = 1 if slot and stock == slot else slot if slot and stock == 1 else stock
        rows.append(dict(molecule_id=mid, scaffold=scaffold, stock=stock, early_only=rank, swap_slot=slot,
                         protected=protected, reason=case['reason']))
    if sum(bool(row['swap_slot']) for row in rows) != seal['actions']:
        raise ValueError('Independent count differs from sealed transpositions')
    stock = summary(rows, 'stock', 'stock')
    if json.loads(json.dumps(stock)) != verified['groups']['all']['arms']['stock']:
        raise ValueError('Independent stock scoring does not reproduce the verified baseline metrics')
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    treatment = summary(rows, 'early_only', 'stock')
    dump(out / RESULT, dict(status='scored', cases=CASES, scans=SCANS, policy=POLICY,
                            prediction_ref=prediction, prediction_seal_sha256=pin,
                            independent_grade_ref=ref, independent_grade_sha256=report_pin,
                            original_grade_ref=prior_ref, original_grade_sha256=prior_pin,
                            stock_rank_parity=CASES, stock=stock, early_only=treatment, actions=seal['actions'],
                            rows_sha256=sha256(table.read_bytes()).hexdigest(), new_model_requests=0,
                            competition_submission=False,
                            scope='RIKEN acquisition holdout. Original reference source was masked; official-training '
                                  'query spectra and unresolved model pretraining exposure limit interpretation.'))
    print(json.dumps(treatment), flush=True)


def pins():
    archive = json.loads((REFS / '075-riken-pc-guard-v80-archive-2026-11-29.json').read_bytes())
    grade = json.loads((REFS / '075-riken-v80-factorial-2026-11-29.json').read_bytes())
    result, blind = grade['result'], grade['prediction']
    if (archive['status'] != 'SCORED' or archive['v80_source_sha256'] != V80
            or grade['status'] != 'VERIFIED' or blind['stock_parity'] != CASES
            or result['stocks_and_joint_truth_parity'] != CASES or result['competition_submission']
            or blind['inputs']['archive_ref'] != archive['gpu_ref']
            or blind['inputs']['archive_pin'] != archive['blind_seal_sha256']
            or blind['inputs']['gpu_archive_sha256'] != archive['blind_seal']['gpu_archive_sha256']
            or result['previous_grade_ref'] != archive['grade_ref'] or result['previous_grade_pin'] != archive['result_sha256']):
        raise ValueError('The verified RIKEN original archive and stock-independent score differ')
    program = dict(ref=archive['gpu_ref'], seal_sha256=archive['blind_seal_sha256'],
                   archive_sha256=archive['blind_seal']['gpu_archive_sha256'], query_sha256=archive['query_sha256'])
    return (program, (grade['score_ref'], grade['result_sha256'], result['rows_sha256'], grade['prediction_seal_sha256']),
            (archive['grade_ref'], archive['result_sha256'], archive['result']['rows_sha256']))


def build(stage, out, pin=None):
    program, control, original = pins()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    shared = HERE / 'npx_head_protection.py'
    constants = {k: globals()[k] for k in ('V80', 'BASELINE', 'BASELINE_PIN', 'C45_AUDIT', 'C45_AUDIT_PIN',
                                           'METRIC_PIN', 'ARCHIVE', 'ARCHIVE_SEAL', 'STOCK', 'APEX', 'ACTIONS',
                                           'LIBRARY', 'PRE', 'POST', 'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS',
                                           'CASES', 'SCANS', 'POLICY', 'ARMS', 'BRANCHES', 'LOCK')}
    prelude = ('import csv,json,math,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO,StringIO\n'
               'from pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    if stage == 'predict':
        version = PREDICT_VERSION
        slug, outputs, mounts = SLUG, [SEAL, PREDICTIONS], [program['ref']]
        datasets = [common['WHEEL'] + '/1']
        logic = (common['METRIC_BOOTSTRAP'], functions(shared, ('rankings',)),
                 functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                 *(getsource(fn) for fn in (ranks, molecular_formula, nominate, predict)), f'predict(out,{program!r})')
    elif re.fullmatch('[a-f0-9]{64}', pin or ''):
        version = 1
        prediction = f'{OWNER}/{SLUG}/{PREDICT_VERSION}'
        slug, outputs, mounts = SLUG + '-score', [RESULT, ROWS], [prediction, control[0], original[0]]
        datasets = []
        logic = (functions(shared, ('summary',)), getsource(grade),
                 f'grade(out,{prediction!r},{pin!r},{program!r},{control!r},{original!r})')
    else:
        raise ValueError('Independent grading requires the actual blind prediction seal SHA256')
    code = '\n\n'.join((prelude, '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                        functions(shared, ('payload', 'mounted', 'dump')), *logic)) + '\n'
    compile(code, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{OWNER}/{slug}/{version}', mounts=mounts, outputs=outputs,
                runtime_sha256=sha256(code.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prediction-pin')
    args = parser.parse_args()
    print(json.dumps(build(args.stage, args.out, args.prediction_pin)))
