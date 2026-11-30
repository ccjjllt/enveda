"""Build the frozen C41 head replication and detached E180121 grade."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e18096_v80_c41_physical_head as frozen
import e180121_v80_bridge_exact_mirror as mirror
import e180121_v80_source_held_archive as source
from e18096_v80_native_stage_grade import identity_digest
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from riken_pc_dual_margin_replay import read_lane


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = 'zhuating'
SLUG = 'enveda-075-e180121-v80-c41-physical-head'
ARCHIVE_REF = f'{OWNER}/{source.ARCHIVE}/1'
BLIND_REF = f'{OWNER}/{SLUG}-blind/1'
SEAL = 'e180121_v80_c41_physical_head_seal.json'
PLAN = 'e180121_v80_c41_physical_head_sha256_order.json'
RESULT = 'e180121_v80_c41_physical_head_score.json'
RULE_SHA = '60d8455dabc0458062c0a0d1f40639b28e0fcd88da3aaa184ee037546ef162a3'
POLICY = (
    'Apply the unchanged E18096 C41 witness to the source-held, independently qualified E180121 v80 archive. '
    'Check the original NPX and E180X snapshots before using terminal stock. Keep unknown or promoted APEX '
    'and strong library results protected. The labels remain detached and the only candidate export is '
    'the original official identity hashes and fixed transposition slots.'
)


def native_phases(read_json, read_csv, status, ids):
    before_npx, before_e180x, before_vt = (read_csv(name) for name in (
        'pc_guard_pre_npx.csv', 'pc_guard_pre_e180x.csv', 'submission_before_vt.csv'))
    npx, e180x = (read_json(f'{name}_audit.json') for name in ('npx', 'e180x'))
    if (status['npx'] != npx['status'] or status['e180x'] != e180x['status']
            or e180x['status'] != 'applied' or npx['status'] not in ('applied', NPX_NOOP)
            or any(Counter(before_npx[mid]) != Counter(before_e180x[mid])
                   or Counter(before_e180x[mid]) != Counter(before_vt[mid]) for mid in ids)):
        raise ValueError('Unknown or inconsistent original NPX/E180X route')
    if npx['status'] == NPX_NOOP and before_npx != before_e180x:
        raise ValueError('The known original NPX no-op changed its rankings')
    for name, audit, before, after in (('NPX', npx, before_npx, before_e180x),
                                       ('E180X', e180x, before_e180x, before_vt)):
        if audit['status'] == 'applied' and (
                sum(before[mid] != after[mid] for mid in ids) != audit['changed_lists']
                or sum(before[mid][0] != after[mid][0] for mid in ids) != audit['top1_changed']):
            raise ValueError(f'The original {name} transitions did not reproduce')
    return npx['status'] == 'applied'


def predict(inputs, out, pins):
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('The blind replay requires the original chemistry runtime and no labels')
    RDLogger.DisableLog('rdApp.*')
    bridge_path = checked(mounted(inputs, pins['bridge_ref'], BRIDGE_SEAL), pins['bridge_sha256'])
    bridge = json.loads(bridge_path.read_bytes())
    archive = checked(mounted(inputs, pins['archive_ref'], 'pc_guard_blind_seal.json'), pins['archive_sha256'])
    seal = json.loads(archive.read_bytes())
    root = archive.parent
    gpu = json.loads(checked(root / 'pc_guard_gpu_archive.json', seal['gpu_archive_sha256']).read_bytes())
    files = gpu['hashes']
    expected = ('sealed', CASES, SCANS, QUERY_SHA)
    if (any((a['status'], a['cases'], a['scans'], a['query_sha256']) != expected for a in (seal, gpu))
            or bridge['status'] != 'BRIDGED' or (bridge['cases'], bridge['scans']) != (CASES, SCANS)
            or bridge['labels_exported'] or bridge['competition_submission']
            or bridge['output_sha256']['test.parquet'] != QUERY_SHA or bridge['scan_eV'] != ENERGIES
            or tuple(bridge['source_holdout']) != SOURCE_MASK
            or seal['bridge_sha256'] != pins['bridge_sha256'] or files[BRIDGE_SEAL] != pins['bridge_sha256']
            or bridge['identity_audit_sha256'] != seal['identity_audit_sha256']
            or bridge['audited_queries_sha256'] != seal['audited_queries_sha256']
            or gpu['identity_audit_sha256'] != bridge['identity_audit_sha256']
            or seal['predictions_sha256'] != files['pc_guard_blind_predictions.json']
            or gpu['source_sha256'] != BASE_SHA or 'Tesla T4' not in gpu['device']
            or seal['new_model_requests'] or seal['stock_last'] is not True):
        raise ValueError('The exact E180121 archive or prequalified bridge changed')

    def read_json(name):
        return json.loads(checked(root / name, files[name]).read_bytes())

    scans = bridge_scans(bridge_path, bridge)
    ids = scans.keys()
    records = [item for group in scans.values() for item in group]
    if len(ids) != CASES or len(records) != SCANS or len({sid for sid, _ in records}) != SCANS:
        raise ValueError('The anonymous E180121 roster changed')
    if measured_energies(records) != ENERGIES:
        raise ValueError('The exact E180121 acquisition energies changed')

    def read_csv(name):
        return pc_guard_rankings(checked(root / name, files[name]), ids)

    stock, early, pre_apex, post_apex = (read_csv(name) for name in (
        'koushik_stock.csv', 'baseline_submission.csv', 'submission_pre_apex_extlib.csv', 'pc_guard_post_apex.csv'))
    native = read_json('e004_candidate_inputs.json')
    c41, prefusion = native['pubchem'], native['prefusion']
    npx_applied = native_phases(read_json, read_csv, gpu['stage_status'], ids)
    if not npx_applied and files['pc_guard_pre_npx.csv'] != files['pc_guard_pre_e180x.csv']:
        raise ValueError('The original NPX no-op did not preserve exact archived CSV bytes')
    apex = read_json('pc_guard_apex_provenance.json')
    observed = apex['observed']
    actions = read_json('pc_guard_blind_actions.json')
    native_rows = read_json('pc_guard_blind_predictions.json')
    raw_vt = read_json('vt_lists.json')
    lib = pq.read_table(checked(root / 'frozen_candidate_evidence.parquet',
                               files['frozen_candidate_evidence.parquet']),
                        columns=['molecule_id', 'library_max']).to_pandas()
    maxima = lib.groupby('molecule_id').library_max.max().to_dict()
    if (apex['verified_both_sources'] is not True or not observed.keys() <= ids
            or any(type(flag) is not bool or flag != (pre_apex[mid][0] != post_apex[mid][0])
                   for mid, flag in observed.items())
            or any(table.keys() != ids for table in (c41, prefusion, actions, native_rows))
            or not raw_vt.keys() <= ids or not maxima.keys() <= ids):
        raise ValueError('Original candidate guards did not reproduce')
    lanes = {name: read_lane(root, name, stock) for name in MODELS}
    if any(lane[2]['hashes'] != {name: files[name] for name in lane[2]['hashes']} for lane in lanes.values()):
        raise ValueError('The frozen GPU physical evidence did not reproduce')

    identify, choices, counts = identity_function(), {}, Counter()
    for mid in sorted(ids):
        order, action = stock[mid], actions[mid]
        strength = maxima.get(mid)
        strength = strength if strength is not None and isfinite(strength) else None
        guarded = observed.get(mid) is False and strength is not None and strength < LOCK
        complete = npx_applied and raw_vt.get(mid) is not None
        if (action['library_max'] != strength or action['apex_promotion'] is not observed.get(mid)
                or action['guarded_no_apex_weak'] is not guarded or action['complete_stages'] is not complete
                or native_rows[mid]['stock'] != order):
            raise ValueError('The original complete-stage, library or APEX proof changed')
        protected = not guarded or (npx_applied and not complete)
        challenger = c41[mid]['pc'][0] if c41[mid]['pc'] else None
        measured = [scan for _, scan in scans[mid]]
        physical = [(requests.get(mid, {}).get('spectra'), scores.get(mid, {}))
                    for requests, scores, _ in (lanes[name] for name in MODELS)]
        decision = propose(order, challenger, prefusion[mid], early[mid], measured, physical, protected, identify)
        choices[mid] = dict(stock=[identity_digest(identify(smiles)) for smiles in order], slot=decision['slot'])
        counts[decision['reason']] += 1
        counts['matched_both_scan_lanes'] += decision['matched_both_lanes']
        counts['protected_c45_head_actions'] += bool(decision['c45_slot'])
        counts['protected_incomplete_applied_route'] += guarded and npx_applied and not complete

    plan_sha = emit(out / PLAN, choices)
    answer = dict(status='sealed', cases=CASES, scans=SCANS, pins=pins, policy=POLICY, frozen_rule_sha256=RULE_SHA,
                  decision_sha256=plan_sha, stock_csv_sha256=files['koushik_stock.csv'],
                  stage_status=gpu['stage_status'], counts=dict(counts), labels_mounted=False,
                  new_model_requests=0, competition_submission=False, individual_literals_exported=False)
    seal_sha = emit(out / SEAL, answer)
    print(json.dumps(dict(seal_sha256=seal_sha, counts=counts)), flush=True)


def grade(inputs, out, pins, qualification):
    seal_path = checked(mounted(inputs, pins['prediction_ref'], SEAL), pins['prediction_sha256'])
    seal = json.loads(seal_path.read_bytes())
    if ((seal['status'], seal['cases'], seal['scans'], seal['labels_mounted'], seal['new_model_requests'],
         seal['competition_submission'], seal['individual_literals_exported'], seal['policy'], seal['frozen_rule_sha256'])
            != ('sealed', CASES, SCANS, False, 0, False, False, POLICY, RULE_SHA)
            or seal['pins'] != pins['blind_inputs']):
        raise ValueError('The label-free plan or frozen C41 rule changed')
    plan = json.loads(checked(seal_path.with_name(PLAN), seal['decision_sha256']).read_bytes())
    bridge = json.loads(checked(mounted(inputs, pins['grade_bridge_ref'], BRIDGE_SEAL),
                                pins['blind_inputs']['bridge_sha256']).read_bytes())
    _, _, truth = read_inputs(inputs, qualification)
    if (plan.keys() != truth.keys() or len(plan) != CASES
            or any(row['train_overlap'] or row['e18096_overlap'] for row in truth.values())
            or bridge['identity_audit_sha256'] != qualification['labels_seal']):
        raise ValueError('Detached labels do not match the independent frozen population')
    rows = []
    for mid, decision in plan.items():
        stock, slot = decision['stock'], decision['slot']
        if (type(slot) is not int or not 1 <= len(stock) <= 25 or len(set(stock)) != len(stock)
                or any(not re.fullmatch('[a-f0-9]{64}', key) for key in stock)):
            raise ValueError('The blind plan changed the candidate budget or exported literal candidates')
        target = truth[mid]
        identity = identity_digest(target['identity'])
        variant = apply_slot(stock, slot)
        ranks = [slate.index(identity) + 1 if identity in slate else 0 for slate in (stock, variant)]
        rows.append(dict(molecule_id=mid, scaffold=target['scaffold'] or mid, stock=ranks[0], edited=ranks[1],
                         action=bool(slot), strict=target['train_scaffold_disjoint']
                         and target['e18096_scaffold_disjoint']))
    strict = [row for row in rows if row['strict']]
    if len(strict) != bridge['both_scaffold_disjoint'] or sum(row['action'] for row in rows) != seal['counts'].get('swap', 0):
        raise ValueError('Scaffold isolation or swap eligibility did not reproduce')
    metrics = {}
    for name, group in (('all', rows), ('strict_scaffold', strict)):
        report = summary(group, 'edited', 'stock')
        for values in report['cutoffs'].values():
            values.update(gained=len(values['gained']), lost=len(values['lost']))
        metrics[name] = dict(report, actions=sum(row['action'] for row in group),
                             stock_mrr25=sum(1. / row['stock'] for row in group if row['stock']) / len(group))
    result = dict(status='scored', cases=CASES, scans=SCANS, pins=pins, policy=POLICY, frozen_rule_sha256=RULE_SHA,
                  metrics=metrics, stock_csv_sha256=seal['stock_csv_sha256'], individual_rows_exported=False,
                  competition_submission=False, new_model_requests=0)
    result_sha = emit(out / RESULT, result)
    print(json.dumps(dict(result_sha256=result_sha, metrics=metrics)), flush=True)


def build_inputs():
    _, bridge_raw = mirror.qualified_bridge()
    bridge = json.loads((source.REFERENCES / '075-e180121-v80-acquisition-bridge-zhuating-2026-11-30.json').read_bytes())
    archive = json.loads((source.REFERENCES / '075-e180121-v80-source-held-zhuating-2026-11-30.json').read_bytes())
    bridge_ref = f'{OWNER}/{source.BRIDGE}/1'
    if (bridge['status'] != 'VERIFIED_BRIDGE' or bridge['kaggle_status'] != 'COMPLETE' or bridge['ref'] != bridge_ref
            or bridge['aggregate_sha256'] != mirror.BRIDGE_PIN or bridge['result'] != json.loads(bridge_raw)
            or archive['status'] != 'VERIFIED_ARCHIVE' or archive['kaggle_status'] != 'COMPLETE'
            or archive['ref'] != ARCHIVE_REF or archive['competition_submission']
            or not re.fullmatch('[a-f0-9]{64}', archive['aggregate_sha256'])
            or (archive['result']['cases'], archive['result']['scans'], archive['result']['bridge_sha256'],
                archive['result']['query_sha256']) != (source.CASES, source.SCANS, mirror.BRIDGE_PIN, source.QUERY_SHA)):
        raise ValueError('Wait for the exact label-free Z native archive and byte-identical bridge')
    return dict(archive_ref=ARCHIVE_REF, archive_sha256=archive['aggregate_sha256'],
                bridge_ref=bridge_ref, bridge_sha256=mirror.BRIDGE_PIN)


def build(stage, out, blind_pin=None):
    pins = build_inputs()
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    rule = '\n\n'.join(map(getsource, (frozen.formula, frozen.head_slot, frozen.measured_energies, frozen.propose)))
    if sha256(rule.encode()).hexdigest() != RULE_SHA or (frozen.MARGIN, frozen.MIN_SUPPORT, frozen.LOCK) != (.05, 5, .825):
        raise ValueError('The independently verified E18096 decision rule changed')
    constants = dict(BRIDGE_SEAL=source.SEAL, SEAL=SEAL, PLAN=PLAN, RESULT=RESULT, POLICY=POLICY,
                     RULE_SHA=RULE_SHA)
    definitions = '\n'.join(f'{key} = {value!r}' for key, value in constants.items())
    emit_code = functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('emit',))
    datasets = [common['WHEEL'] + '/1']
    if stage == 'blind':
        declarations = {name: getattr(source, name) for name in ('CASES', 'SCANS', 'ENERGIES', 'SOURCE_MASK',
                                                                 'BASE_SHA', 'QUERY_SHA')}
        declarations.update({name: getattr(frozen, name) for name in ('MARGIN', 'MIN_SUPPORT', 'MODELS', 'LOCK',
                                                                     'NPX_NOOP')})
        declarations.update(ARMS=('early_only', 'early_two_top3', 'early_two_first'), BRANCHES=('main', 'pc', 'engine2'))
        runtime = ('import json, subprocess, sys\nfrom collections import Counter, defaultdict\n'
                   'from functools import lru_cache\nfrom hashlib import file_digest, sha256\n'
                   'from math import isfinite\nfrom pathlib import Path\ninputs = Path("/kaggle/input")',
                   common['METRIC_BOOTSTRAP'], definitions,
                   '\n'.join(f'{key} = {value!r}' for key, value in declarations.items()),
                   functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
                   functions(HERE / 'pc_guard_riken_archive.source', ('pc_guard_rankings',)),
                   functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                   functions(HERE / 'c45_terminal_witness.py', ('ranks', 'molecular_formula', 'nominate')),
                   *map(getsource, (frozen.payload_file, frozen.bridge_scans, read_lane, native_phases, identity_digest)),
                   rule, emit_code, getsource(predict), f'predict(inputs, Path("/kaggle/working"), {pins!r})')
        owner, slug = OWNER, SLUG + '-blind'
        mounts, outputs = [pins['archive_ref'], pins['bridge_ref']], [SEAL, PLAN]
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('The detached grade requires the verified exact blind seal SHA256')
        qualification = source.qualification_pins()
        linked = dict(blind_inputs=pins, prediction_ref=BLIND_REF, prediction_sha256=blind_pin,
                      grade_bridge_ref=f'{source.OWNER}/{source.BRIDGE}/2')
        runtime = ('import re\nfrom collections import defaultdict', *source.qualification_runtime(common),
                   definitions, functions(HERE / 'npx_head_protection.py', ('summary',)),
                   *map(getsource, (identity_digest, frozen.apply_slot)), emit_code, getsource(grade),
                   f'grade(inputs, Path("/kaggle/working"), {linked!r}, {qualification!r})')
        owner, slug = source.OWNER, SLUG + '-grade'
        mounts = [qualification[key] for key in ('blind_ref', 'labels_ref', 'other_ref', 'other_qualification')]
        mounts.extend((linked['grade_bridge_ref'], BLIND_REF))
        datasets.extend((qualification['folds_ref'], qualification['compact_ref']))
        outputs = [RESULT]
    code = '\n\n'.join(runtime) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', kernel_type='script', language='python',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=datasets, kernel_sources=mounts, docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(device='CPU', outputs=outputs, frozen_rule_sha256=constants['RULE_SHA']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
