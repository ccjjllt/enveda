"""Replay the frozen E180121 pooled head policy without new model requests."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_public_grade as public_grade
import e180121_v80_public_truth_proof as proof
import e180121_v80_split_acquisition as held
import e18096_v80_archived_pooled_head as archived
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
OWNER = held.OWNER
SLUGS = {'blind': 'enveda-075-e180121-v80-archived-pooled-head',
         'grade': 'enveda-075-e180121-v80-archived-pooled-head-score'}
SEAL = 'e180121_v80_archived_pooled_head_seal.json'
PLAN = 'e180121_v80_archived_pooled_head_positions.json'
RESULT = 'e180121_v80_archived_pooled_head_score.json'
HEAD_CASES = 11


def frozen_pooled(cfg):
    ref, pin = held.verified_blind(cfg, held.DEFAULT_BLIND)
    report = json.loads(held.DEFAULT_BLIND.read_bytes())['result']
    counts = report['counts'][held.PANEL]
    workers, requests = report['workers'], report['requests']
    if (set(report['counts']) != {held.PANEL} or counts['head'] != HEAD_CASES
            or counts['head_common_support'] != HEAD_CASES or type(requests) is not int or requests <= 0
            or set(workers) != set(split.forward.MODELS)
            or not re.fullmatch('[a-f0-9]{64}', report['plan_sha256'])
            or not re.fullmatch('[a-f0-9]{64}', report['request_sha256'])
            or any(worker['device'] != 'cuda' or worker['n_mols'] != requests
                   or not requests <= worker['n_scored'] == worker['n_cands'] <= requests * 6
                   or worker['request_sha256'] != report['request_sha256'] for worker in workers.values())
            or len({worker['n_cands'] for worker in workers.values()}) != 1):
        raise ValueError('Expected the complete frozen E180121 selected-energy comparison')
    return dict(ref=ref, seal=pin, plan=report['plan_sha256'], counts=counts)


def grade(pin):
    path = file_for(inputs, BLIND_REF, COMPARATOR_SEAL)
    seal = json.loads(checked(path, pin).read_bytes())
    if ((seal['status'], seal['policy'], seal['cases'], seal['eligible'], seal['no_labels'],
         seal['competition_submission'], seal['new_model_requests'], seal['archive_ref'], seal['pooled'])
            != ('sealed', COMPARE_POLICY, CASES, POOLED['counts']['head_common_support'], True, False, 0,
                CONFIG['archive'], POOLED)):
        raise ValueError('The archived-score comparator seal differs from the frozen E180121 plan')
    plans = json.loads(checked(path.with_name(COMPARATOR_PLAN), seal['plan_sha256']).read_bytes())
    pooled_path = checked(file_for(inputs, POOLED['ref'], SPLIT_SEAL), POOLED['seal'])
    pooled = json.loads(checked(pooled_path.with_name(SPLIT_PLAN), POOLED['plan']).read_bytes())[PANEL]

    root, files = archive_manifest(inputs, CONFIG)
    stock_sha = files['koushik_stock.csv']
    stocks = original_slates(checked(root / 'koushik_stock.csv', stock_sha).read_bytes())
    truth, binding, truth_pin = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                       TRUTH['compact_ref'], TRUTH['compact_sha256'])
    if (seal['stock_sha256'] != stock_sha or truth_pin != TRUTH_SHA
            or binding != dict(exact_compact_scan_bindings=SCANS, distinct_peak_signatures=SCANS,
                               ambiguous_scan_signatures=0)
            or len(plans) != CASES or not (plans.keys() == pooled.keys() == truth.keys() == stocks.keys())):
        raise ValueError('The comparator, selected-energy plan, stock and independent truth rosters differ')

    identify = identity_function()
    rows = []
    for mid, case in sorted(plans.items()):
        slate, label = stocks[mid], truth[mid]
        limit = min(5, len(slate))
        group = case['group']
        if (case['size'] != len(slate) or pooled[mid]['size'] != len(slate)
                or group not in ('same_scans', 'dropped_scans', 'ineligible')
                or case['pooled'] != pooled[mid]['slots']['pooled_head']
                or any(type(case[arm]) is not int or case[arm] not in (0, *range(2, limit + 1))
                       for arm in ('native', 'pooled'))
                or (group == 'ineligible' and (case['native'] or case['pooled']))):
            raise ValueError('A sealed transposition changed the upstream pooled slot or original slate bounds')
        original = next((i for i, literal in enumerate(slate, 1) if identify(literal) == label['identity']), 0)
        rows.append(dict(molecule_id=mid, scaffold=label['scaffold'] or mid, group=group, stock=original,
                         native=moved(original, case['native']), pooled=moved(original, case['pooled'])))

    c41 = json.loads(checked(file_for(inputs, C41['ref'], C41['file']), C41['pin']).read_bytes())
    anchor = c41['metrics']['all']
    stock = aggregate(rows, 'stock', 'stock')
    if ((c41['status'], c41['cases'], c41['scans'], c41['matched_stock_orders'], c41['roster_truth_sha256'])
            != ('scored', CASES, SCANS, CASES, TRUTH_SHA)
            or (c41['pins']['archive_ref'], c41['pins']['archive_sha256'], c41['pins']['stock_sha256'])
            != (CONFIG['archive'], CONFIG['seal'], stock_sha)
            or abs(anchor['stock_mrr25'] - stock['mrr25']) > 1e-12
            or any(result['count'] != anchor['cutoffs'][str(k)]['count'] - anchor['cutoffs'][str(k)]['gained']
                   + anchor['cutoffs'][str(k)]['lost'] for k, result in stock['cutoffs'].items())):
        raise ValueError('The independent C41 stock commitment and stock scoring did not reproduce')

    groups = {name: [row for row in rows if row['group'] == name]
              for name in ('same_scans', 'dropped_scans', 'ineligible')}
    if (len(groups['same_scans']) + len(groups['dropped_scans']) != seal['eligible']
            or any(len(group) != seal['counts'].get(name, {}).get('cases', 0) for name, group in groups.items())):
        raise ValueError('The signed comparison strata did not reproduce')
    metrics = {}
    for name, group in dict(all=rows, head_eligible=groups['same_scans'] + groups['dropped_scans'], **groups).items():
        comparisons = {f'{arm}_vs_{base}': aggregate(group, arm, base)
                       for arm, base in (('stock', 'stock'), ('pooled', 'stock'),
                                         ('native', 'stock'), ('native', 'pooled'))} if group else {}
        metrics[name] = dict(cases=len(group), comparisons=comparisons)
    report = dict(status='scored', policy=COMPARE_POLICY, pooled=POOLED, metrics=metrics,
                  blind_seal_sha256=pin, archive_ref=CONFIG['archive'], stock_csv_sha256=stock_sha,
                  roster_truth_sha256=truth_pin, truth_proofs=TRUTH['truth_proofs'],
                  independent_c41_stock=dict(ref=C41['ref'], aggregate_sha256=C41['pin'], matching_stock_orders=CASES),
                  new_model_requests=0, competition_submission=False, labels_exported=False, individual_rows_exported=False)
    pin = emit(out / COMPARATOR_RESULT, report)
    print(json.dumps(dict(result_sha256=pin, result=report)), flush=True)


def build(stage, out, blind_pin=None):
    cfg = held.frozen_config()
    pooled = frozen_pooled(cfg)
    common = run_path(str(held.FRONTIER / 'virtual_np/build.py'))
    constants = dict(CONFIG=cfg, POOLED=pooled, PANEL=held.PANEL, SPLIT_SEAL=split.SEAL,
                     SPLIT_PLAN=split.PLAN, NATIVE_FILES=held.NATIVE_FILES)
    mounts = [cfg['archive'], cfg['bridge'], pooled['ref']]
    datasets = [common['WHEEL'] + '/1']
    files = HERE / 'sim_pair_real_blind.py'
    catalog = held.FRONTIER / 'formula_fiddle/catalog_prior.py'
    if stage == 'blind':
        constants.update(CASES=cfg['cases'], SEAL=SEAL, PLAN=PLAN, POLICY=archived.POLICY, MODELS=split.forward.MODELS)
        comparator = getsource(archived.blind)
        original = "CONFIG['stock_pin']"
        if comparator.count(original) != 1:
            raise ValueError('The shared archived comparator stock anchor changed')
        comparator = comparator.replace(original, "archive_manifest(inputs, CONFIG)[1]['koushik_stock.csv']")
        runtime = (
            'import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
            'from math import isfinite\nfrom pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")',
            common['METRIC_BOOTSTRAP'], held.declarations(constants),
            functions(files, ('file_for', 'checked', 'original_slates')),
            functions(held.FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            getsource(split.e180_head.formula),
            functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans', 'payload_file')),
            functions(catalog, ('digest',)), functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
            *map(getsource, (split.native.read_lane, split.load_panel)), 'load_configured_panel = load_panel',
            *map(getsource, (held.archive_manifest, held.load_panel, split.native_key, split.selected_scans,
                             split.matched_pairs, split.plan_panel, split.choose)), comparator, 'blind()',
        )
        outputs = [SEAL, PLAN]
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Grade requires the exact label-free comparator seal SHA-256')
        c41 = held.verified_c41(cfg, held.DEFAULT_C41)
        if c41 is None:
            raise ValueError('The verified independent C41 stock result is required')
        truth = public_grade.verified_truth()
        blind_ref = f'{OWNER}/{SLUGS["blind"]}/1'
        constants.update(BLIND_REF=blind_ref, COMPARATOR_SEAL=SEAL, COMPARATOR_PLAN=PLAN,
                         COMPARATOR_RESULT=RESULT, COMPARE_POLICY=archived.POLICY, C41=c41, TRUTH=truth,
                         TRUTH_SHA=public_grade.TRUTH_SHA)
        runtime = (
            'import csv,re\nfrom collections import defaultdict\nfrom io import StringIO',
            *proof.proof_runtime(common, 'public'), 'out = Path("/kaggle/working")', held.declarations(constants),
            functions(files, ('file_for', 'original_slates')),
            functions(HERE / 'npx_head_protection.py', ('summary',)), functions(catalog, ('emit',)),
            *map(getsource, (held.archive_manifest, archived.moved, split.aggregate, grade)), f'grade({blind_pin!r})',
        )
        mounts.extend((blind_ref, c41['ref']))
        datasets.append(truth['compact_ref'])
        outputs = [RESULT]
    slug = SLUGS[stage]
    code = '\n\n'.join(runtime) + '\n'
    compile(code, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                    competition_sources=[], kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, metadata, code.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=SLUGS)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
