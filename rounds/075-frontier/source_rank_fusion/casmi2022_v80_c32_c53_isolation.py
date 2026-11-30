"""Compare stock and finite-CE Engine2 heads at the original CASMI C53 overlay."""

import argparse
import ast
from base64 import b64decode
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_c34_formula_reachability as reach
import casmi2022_c34_msbuddy_same_account_score as public
import casmi2022_holdout_assets as acquisition
import casmi2022_native_ce_stage_trace as trace
import casmi2022_v4_blind_adapter as panel
import casmi2022_v80_c32_terminal_transfer as terminal
import casmi2022_v80_c34_formula_supply as supply
import casmi2022_v80_ce_guard as c32
from pluskal_v80_acquisition_archive import write_package
from production_v80_c45_terminal import PARENT_SHA256


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-v80-c32-c53-isolation'
BLIND = f'{public.OWNER}/{SLUG}/1'
SEAL = 'casmi2022_c32_c53_isolation_seal.json'
LEDGER = 'casmi2022_c32_c53_isolation_orders.json'
RESULT = 'casmi2022_c32_c53_isolation_score.json'
STOCK_FILES = {
    'e004_candidate_inputs.json': '8409bfefd0f61d8b3664ba5df0c6b968491ca0f6269f653320fd6e02f1fc5cc9',
    'experiment_verification.json': '317c997554fe09c62050b5b376a6192c6d2e4a1da49e54fb9fa8225025a15882',
    'rank2_overlay.json': 'e96b7c0a73a12a957175def8503746b30cdfcc261a3ed9563f24650380915951',
    'submission_e006_control.csv': '0bae55c140f2263a4ea1bf3241b1ba0e8b0e58e7a0afebaa10e19a3e8d849eee',
    'submission_baseline0465.csv': '195d71278adbd7aa55a3ddd67b91da3f9f2115c057f039678d5a55caa218660d',
}
C52_FILE, C53_FILE = 'submission_e006_control.csv', 'submission_baseline0465.csv'
ARMS = ('stock', 'guarded')
POLICY = (
    'Freeze the exact stock C52 E006 list for every query. Replay the original C53 rank-2 overlay '
    'with the original Engine2 order or the independently frozen finite-CE order. Reproduce the '
    'original C53 bytes and audit before treatment. No recomputation of C32 or any physical scores, '
    'upstream or outer stage. This only measures the C53 rank-2 path on the frozen C52 buffer.'
)


def overlay(baseline, engine, out):
    from os import chdir, getcwd

    previous = getcwd()
    with TemporaryDirectory(prefix='casmi-c53-overlay-', dir=out) as directory:
        path = Path(directory) / 'submission.csv'
        path.write_bytes(baseline)
        try:
            chdir(directory)
            report = _rank2_overlay(dict(metric_identity=metric_identity, ENG=engine))
        finally:
            chdir(previous)
        raw = path.read_bytes()
    if (report['status'] != 'ok' or report['rows'] != CASES
            or report['control_sha256'] != sha256(baseline).hexdigest()
            or report['submission_sha256'] != sha256(raw).hexdigest()):
        raise ValueError('Original rank-2 overlay failed')
    return raw, report


def blind(inputs, out):
    from rdkit import rdBase

    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob(LABEL_FILE)):
        raise ValueError('Expected the pinned chemistry runtime and label-free mounts')
    source = file_for(inputs, STOCK_REF, BLIND_SEAL)
    receipt = json.loads(checked(source, STOCK_SEAL))
    if ((receipt['status'], receipt['cases'], receipt['query_sha256'], receipt['roster_sha256'],
         receipt['no_labels'], receipt['competition_submission']) !=
            ('sealed', CASES, QUERY_PIN, ROSTER_PIN, True, False)):
        raise ValueError('Expected the exact missing-CE stock archive')
    paths = {name: checked(source.with_name(name), pin) for name, pin in STOCK_FILES.items()}
    e004 = json.loads(paths['e004_candidate_inputs.json'])
    e006 = json.loads(paths['experiment_verification.json'])
    rank2 = json.loads(paths['rank2_overlay.json'])
    engine = e004['engine2']
    if ((e006['experiment'], e006['submission_sha256'], roster(e006['processed_ids']),
         rank2['status'], rank2['rows'], rank2['inserted'], rank2['control_sha256'], rank2['submission_sha256']) !=
            ('E006', STOCK_FILES[C52_FILE], ROSTER_PIN, 'ok', CASES, 95, STOCK_FILES[C52_FILE], STOCK_FILES[C53_FILE])):
        raise ValueError('The stock C52 and C53 audit chain differs')
    prior = file_for(inputs, C32_REF, C32_SEAL)
    c32_seal = json.loads(checked(prior, C32_PIN))
    c32_rows = json.loads(checked(prior.with_name(C32_ORDERS), c32_seal['report_sha256']))
    if (c32_seal != C32_RECEIPT or len(c32_rows) != CASES or roster(c32_rows) != ROSTER_PIN
            or any(row['stock'] != engine[mid]['smiles'] or row['finite_logits'] != [False, True]
                   for mid, row in c32_rows.items())
            or sum(row['stock'] != row['guarded'] for row in c32_rows.values()) != c32_seal['changed_orders']):
        raise ValueError('The frozen C32 check did not reproduce all original Engine2 lists')
    stock, stock_report = overlay(paths[C52_FILE], engine, out)
    if stock != paths[C53_FILE] or stock_report != rank2:
        raise ValueError('The original 177-row C53 output did not reproduce byte for byte')
    guarded_engine = {mid: dict(engine[mid], smiles=row['guarded']) for mid, row in c32_rows.items()}
    guarded, guarded_report = overlay(paths[C52_FILE], guarded_engine, out)
    c52, c53, fixed = (read_slates(raw, sorted(c32_rows)) for raw in (paths[C52_FILE], stock, guarded))
    if any(c52[mid][0] != c53[mid][0] or c52[mid][0] != fixed[mid][0] for mid in c52):
        raise ValueError('C53 changed a protected rank one')
    frozen = {mid: dict(c52=branch_keys(base, metric_identity, strict=True),
                        stock=branch_keys(c53[mid], metric_identity, strict=True),
                        guarded=branch_keys(fixed[mid], metric_identity, strict=True),
                        c32_stock=branch_keys(c32_rows[mid]['stock'], metric_identity),
                        c32_guarded=branch_keys(c32_rows[mid]['guarded'], metric_identity)) for mid, base in c52.items()}
    report = dict(status='sealed', policy=POLICY, cases=len(frozen), roster_sha256=ROSTER_PIN, query_sha256=QUERY_PIN,
                  stock_files=STOCK_FILES, c32_seal_sha256=C32_PIN, c53_stock_byte_parity=True,
                  order_changes=sum(row['stock'] != row['guarded'] for row in frozen.values()),
                  stock_overlay=stock_report, guarded_overlay=guarded_report, no_labels=True, new_model_requests=0,
                  ledger_sha256=write_json(out / LEDGER, frozen), competition_submission=False)
    print(json.dumps(dict(report, seal_sha256=write_json(out / SEAL, report))), flush=True)


def grade(inputs, out):
    from rdkit import rdBase

    path = file_for(inputs, BLIND, SEAL)
    seal = json.loads(checked(path, BLIND_PIN_C53))
    orders = json.loads(checked(path.with_name(LEDGER), seal['ledger_sha256']))
    if ((seal['status'], seal['policy'], seal['cases'], seal['roster_sha256'], seal['query_sha256'], seal['stock_files'],
         seal['c32_seal_sha256'], seal['c53_stock_byte_parity'], seal['no_labels'], seal['new_model_requests'],
         seal['competition_submission']) != ('sealed', POLICY, CASES, ROSTER_PIN, QUERY_PIN, STOCK_FILES, C32_PIN,
                                            True, True, 0, False)
            or len(orders) != CASES or roster(orders) != ROSTER_PIN
            or sum(row['stock'] != row['guarded'] for row in orders.values()) != seal['order_changes']
            or rdBase.rdkitVersion != '2026.03.3'):
        raise ValueError('The independently frozen 177-case C53 run differs')
    exposure = file_for(inputs, GRADE['exposure_ref'], EXPOSURE_FILE)
    audit = json.loads(checked(exposure, GRADE['exposure']))
    witness = audit['eligible_ids']
    eligible = json.loads(checked(exposure.with_name(witness['file']), GRADE['eligible']))
    if (audit['status'] != 'AUDITED' or audit['cases'] != CASES or audit['blind_roster_sha256'] != ROSTER_PIN
            or audit['assets']['blind'] != dict(ref=ORIGINAL_BLIND_REF, manifest_sha256=BLIND_PIN)
            or audit['assets']['labels'] != dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)
            or witness['sha256'] != GRADE['eligible'] or (len(eligible), len(set(eligible))) != (42, 42)):
        raise ValueError('The independent CASMI scaffold holdout differs')
    labels = reproduce_labels(inputs, GRADE['public_release'])
    if labels.keys() != orders.keys() or not set(eligible) <= orders.keys():
        raise ValueError('The immutable external labels do not match the exact 177-case roster')
    comparisons = {}
    for pair in (('c32_stock', 'c32_guarded'), ('c52', 'stock'), ('c52', 'guarded'), ('stock', 'guarded')):
        rows = []
        for mid in eligible:
            truth = fingerprint(metric_identity, labels[mid])
            if truth is None:
                raise ValueError('A detached truth cannot be normalized')
            pair_ranks = [orders[mid][arm].index(truth) + 1 if truth in orders[mid][arm] else 0 for arm in pair]
            rows.append(dict(zip(('stock_rank', 'guarded_rank'), pair_ranks, strict=True)))
        comparisons['->'.join(pair)] = score_stage(rows, 'rank')
    if (comparisons['c32_stock->c32_guarded'] != GRADE['previous_c32']
            or comparisons['stock->guarded']['top1']['gained'] or comparisons['stock->guarded']['top1']['lost']):
        raise ValueError('The historical C32 rank buffer or fixed C53 top one did not reproduce')
    result = dict(status='scored', policy=POLICY, blind_seal_sha256=BLIND_PIN_C53, blind_cases=CASES, graded_cases=42,
                  exact_c53_stock_byte_parity=True, previous_c32_buffer_reproduced=True,
                  comparisons=comparisons, individual_rows_exported=False, competition_submission=False)
    print(json.dumps(dict(result, result_sha256=write_json(out / RESULT, result))), flush=True)


def author_cells(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PARENT_SHA256:
        raise ValueError('The exact public v80 author notebook is required')
    outer = json.loads(raw)
    source = ast.parse(''.join(outer['cells'][4]['source']))
    value, = (n.value for n in source.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'FROZEN_B64')
    inner = json.loads(b64decode(ast.literal_eval(value), validate=True))
    rank2 = ''.join(inner['cells'][53]['source'])
    func, = (n for n in ast.parse(rank2).body if isinstance(n, ast.FunctionDef) and n.name == '_rank2_overlay')
    return ''.join(inner['cells'][47]['source']), ast.get_source_segment(rank2, func)


def build(stage, out, author, blind_pin=None):
    stock = trace.input_pins()
    missing = stock['missing']
    release, _ = terminal.qingyu_evidence()
    status = json.loads((REFS / '075-casmi2022-v80-c32-ce-guard-score-qingyu-2026-11-30.json').read_bytes())
    if (missing['files']['e004_candidate_inputs.json'] != STOCK_FILES['e004_candidate_inputs.json']
            or release['seal_sha256'] != status['stages']['prediction']['seal_sha256']
            or release['result']['changed_orders'] != 172 or release['result']['recovered'] != panel.CASES):
        raise ValueError('The original stage evidence or sealed paired C32 evidence changed')
    values = {name: getattr(panel, name) for name in ('CASES', 'ROSTER_PIN', 'QUERY_PIN', 'BLIND_SEAL', 'BLIND_PIN',
             'LABEL_REF', 'LABEL_FILE', 'LABEL_PIN', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'EXPOSURE_FILE')}
    values.update({name: globals()[name] for name in ('BLIND', 'SEAL', 'LEDGER', 'RESULT', 'STOCK_FILES',
                                                     'C52_FILE', 'C53_FILE', 'POLICY', 'ARMS')})
    values.update(STOCK_REF=missing['ref'], STOCK_SEAL=missing['seal'], C32_REF=release['ref'],
                  C32_SEAL=c32.SEAL, C32_ORDERS=c32.REPORT, C32_PIN=release['seal_sha256'], C32_RECEIPT=release['result'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    metric, overlay_source = author_cells(author)
    header = ('from pathlib import Path\nfrom hashlib import sha256\nfrom tempfile import TemporaryDirectory\n'
              'from math import fsum\nimport csv, json, subprocess, sys\nfrom io import StringIO\n'
              'inputs = Path("/kaggle/input"); out = Path("/kaggle/working")')
    helpers = [*map(getsource, (reach.file_for, reach.checked, trace.roster, trace.write_json, trace.fingerprint)), metric]
    prefix = ''
    if stage == 'blind':
        mounts = [missing['ref'], release['ref']]
        helpers += [overlay_source, *map(getsource, (terminal.read_slates, trace.branch_keys, overlay, blind))]
        slug, names, entry = SLUG, [SEAL, LEDGER], 'blind(inputs,out)'
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Pass the exact completed blind seal SHA-256')
        source = json.loads((REFS / '075-casmi2022-msbuddy-public-grade-asset-2026-11-30.json').read_bytes())
        if source['status'] != 'VERIFIED' or source['ref'] != public.PUBLIC_REF:
            raise ValueError('The public detached CASMI reproduction witness is unavailable')
        grade_pins = {name: stock[name] for name in ('exposure_ref', 'exposure', 'eligible')}
        grade_pins.update(public_release=source['expected_archive'],
                          previous_c32=status['stages']['grade']['result']['paired']['all']['scores'])
        values.update(GRADE=grade_pins, BLIND_PIN_C53=blind_pin, ORIGINAL_BLIND_REF=panel.BLIND_REF, BLIND_FILE=panel.BLIND_FILE,
                      MIRROR=supply.MIRROR, PUBLIC_REF=public.PUBLIC_REF, PUBLIC_SEAL=public.PUBLIC_SEAL)
        prefix = Path(acquisition.__file__).read_text().split('\ndef package(destination):', 1)[0] + '\npublic_roster=roster'
        scorer = getsource(trace.score_stage).replace('missing', 'stock').replace('measured', 'guarded')
        helpers += [scorer, *map(getsource, (public.acquisition_key, public.reproduce_labels, grade))]
        mounts = [BLIND, supply.MIRROR, public.PUBLIC_REF, grade_pins['exposure_ref']]
        slug, names, entry = SLUG + '-score', [RESULT], 'grade(inputs,out)'
    runtime = '\n\n'.join((prefix, header, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{k}={v!r}' for k, v in values.items()), *helpers, entry)) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{public.OWNER}/{slug}', title=slug, code_file='run.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', outputs=names, labels_mounted=stage == 'grade',
                                                          timeout_seconds=1500, new_model_requests=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--author', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
