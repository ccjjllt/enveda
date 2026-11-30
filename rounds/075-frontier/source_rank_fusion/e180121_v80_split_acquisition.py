"""Replay the frozen pooled-versus-split v80 policy on the separate E180121 cohort."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_physical_head as head
import e180121_v80_c41_public_grade as public_grade
import e180121_v80_public_truth_proof as proof
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = head.OWNER
PANEL = 'e180121'
SLUGS = {
    'blind': 'enveda-075-e180121-v80-split-acquisition',
    'grade': 'enveda-075-e180121-v80-split-acquisition-score',
}
DEFAULT_BLIND = public_grade.REFS / '075-e180121-v80-split-acquisition-2026-11-30.json'
DEFAULT_C41 = public_grade.REFS / '075-e180121-v80-c41-public-grade-2026-11-30.json'
NATIVE_FILES = tuple(f'{name}_work/{name}_{suffix}' for name in split.forward.MODELS
                     for suffix in ('in.json', 'out.json', 'out.json.meta.json'))


def frozen_config():
    inputs = head.build_inputs()
    receipt = json.loads((public_grade.REFS / '075-e180121-v80-source-held-zhuating-2026-11-30.json').read_bytes())
    original = receipt['result']
    if (original['status'], original['stock_last'], original['new_model_requests']) != ('sealed', True, 0):
        raise ValueError('Expected the completed exact E180121 stock archive')
    gpu = original['gpu_archive_sha256']
    if not re.fullmatch('[a-f0-9]{64}', gpu):
        raise ValueError('Expected the original native worker manifest digest')
    return dict(archive=inputs['archive_ref'], seal=inputs['archive_sha256'], gpu=gpu,
                bridge=inputs['bridge_ref'], bridge_pin=inputs['bridge_sha256'],
                cases=head.source.CASES, scans=head.source.SCANS, source=head.source.BASE_SHA,
                query=head.source.QUERY_SHA, early='e004_candidate_inputs.json')


def archive_manifest(inputs, cfg):
    archive = file_for(inputs, cfg['archive'], 'pc_guard_blind_seal.json')
    raw_seal = archive.read_bytes()
    raw_gpu = archive.with_name('pc_guard_gpu_archive.json').read_bytes()
    if (sha256(raw_seal).hexdigest(), sha256(raw_gpu).hexdigest()) != (cfg['seal'], cfg['gpu']):
        raise ValueError('The detached source-held archive or worker manifest changed')
    seal, gpu = json.loads(raw_seal), json.loads(raw_gpu)
    expected = ('sealed', cfg['cases'], cfg['scans'], cfg['query'])
    if (any((item['status'], item['cases'], item['scans'], item['query_sha256']) != expected for item in (seal, gpu))
            or (seal['bridge_sha256'], seal['gpu_archive_sha256'], seal['stock_last'], seal['new_model_requests'])
            != (cfg['bridge_pin'], cfg['gpu'], True, 0) or gpu['source_sha256'] != cfg['source']
            or 'Tesla T4' not in gpu['device']):
        raise ValueError('The exact native E180121 candidate roster or source path changed')
    files = gpu['hashes']
    expected_files = ('koushik_stock.csv', cfg['early'], 'acquisition_bridge_seal.json',
                      'pc_guard_apex_provenance.json', 'pc_guard_blind_actions.json',
                      'frozen_candidate_evidence.parquet', *NATIVE_FILES)
    if (any(not re.fullmatch('[a-f0-9]{64}', files.get(name, '')) for name in expected_files)
            or files['acquisition_bridge_seal.json'] != cfg['bridge_pin']):
        raise ValueError('The E180121 GPU seal must commit to the exact terminal slate and all native worker files')
    return archive.parent, files


def load_panel(cfg):
    _, files = archive_manifest(inputs, cfg)
    return load_configured_panel(dict(cfg, stock_pin=files['koushik_stock.csv'], early_pin=files[cfg['early']],
                                      native_pins={name: files[name] for name in NATIVE_FILES}))


def verified_blind(cfg, receipt_path):
    receipt = json.loads(receipt_path.read_bytes())
    result, pin = receipt['result'], receipt['aggregate_sha256']
    ref = f"{OWNER}/{SLUGS['blind']}/1"
    raw = (json.dumps(result, allow_nan=False) + '\n').encode()
    if (receipt['ref'] != ref or receipt['status'] != 'VERIFIED_BLIND' or receipt['kaggle_status'] != 'COMPLETE'
            or not re.fullmatch('[a-f0-9]{64}', pin) or sha256(raw).hexdigest() != pin
            or result['inputs'] != {PANEL: cfg} or result['policy'] != split.POLICY
            or (result['status'], result['no_labels'], result['competition_submission']) != ('sealed', True, False)):
        raise ValueError('The exact label-free E180121 result must be verified before independent scoring')
    return ref, pin


def verified_c41(cfg, receipt_path):
    if not receipt_path.exists():
        return None
    receipt = json.loads(receipt_path.read_bytes())
    if receipt['status'] != 'VERIFIED':
        return None
    report, pin = receipt['result'], receipt['aggregate_sha256']
    ref = f'{OWNER}/{public_grade.SLUG}/1'
    raw = (json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if (receipt['ref'] != ref or receipt['kaggle_status'] != 'COMPLETE' or sha256(raw).hexdigest() != pin
            or report['pins']['archive_sha256'] != cfg['seal']
            or report['roster_truth_sha256'] != public_grade.TRUTH_SHA
            or not re.fullmatch('[a-f0-9]{64}', report['pins']['stock_sha256'])):
        raise ValueError('The independent C41 stock comparison must use this exact archive and truth roster')
    return {'ref': ref, 'pin': pin, 'file': public_grade.SCORE}


def score_plan(pin):
    cfg = CONFIG[PANEL]
    blind_path = checked(mounted(inputs, BLIND_REF, BLIND_SEAL), pin)
    seal = json.loads(blind_path.read_bytes())
    if ((seal['status'], seal['no_labels'], seal['competition_submission'], seal['policy'], seal['inputs'])
            != ('sealed', True, False, SPLIT_POLICY, CONFIG)):
        raise ValueError('The detached plan does not match the frozen pooled-versus-split policy')
    requests, workers = seal['requests'], seal['workers']
    if (type(requests) is not int or not 0 <= requests <= 1258
            or (requests == 0 and (workers or seal['request_sha256'] != sha256(b'[]').hexdigest()))
            or (requests > 0 and (set(workers) != set(MODELS) or any(
                worker['device'] != 'cuda' or worker['n_mols'] != requests
                or not requests <= worker['n_cands'] <= requests * 6
                or worker['n_scored'] != worker['n_cands']
                or worker['request_sha256'] != seal['request_sha256'] for worker in workers.values())
                or len({worker['n_cands'] for worker in workers.values()}) != 1))):
        raise ValueError('The two native workers did not fully account for the same frozen request packet')
    plans = json.loads(checked(blind_path.with_name(PLAN), seal['plan_sha256']).read_bytes())
    if set(plans) != {PANEL} or set(seal['counts']) != {PANEL}:
        raise ValueError('Expected only the preregistered E180121 held cohort')
    plan = plans[PANEL]

    root, files = archive_manifest(inputs, cfg)
    stock_sha = files['koushik_stock.csv']
    stocks = original_slates(checked(root / 'koushik_stock.csv', stock_sha).read_bytes())
    truth, binding, truth_pin = read_public_assignment(inputs, cfg['bridge'], cfg['bridge_pin'],
                                                       TRUTH['compact_ref'], TRUTH['compact_sha256'])
    if (truth_pin != TRUTH_SHA or binding != dict(exact_compact_scan_bindings=SCANS,
                                                 distinct_peak_signatures=SCANS, ambiguous_scan_signatures=0)
            or len(plan) != CASES or plan.keys() != truth.keys() or stocks.keys() != plan.keys()):
        raise ValueError('The full-cohort blind, original stock, and independent truth rosters differ')

    identify = identity_function()
    rows = []
    allowed_arms = set(ARMS) | {f'wrong_{arm}' for arm in ARMS}
    for mid, case in sorted(plan.items()):
        slate, label = stocks[mid], truth[mid]
        donor = case['donor']
        if (case['size'] != len(slate) or set(case['slots']) != allowed_arms
                or set(case['wrong_support']) != {'head', 'five'}
                or any(type(value) is not bool for value in case['wrong_support'].values())
                or (donor is not None and (donor == mid or donor not in truth))
                or (donor is None and any(case['wrong_support'].values()))):
            raise ValueError('The sealed plan does not retain the original position roster')
        original = next((i for i, literal in enumerate(slate, 1)
                         if identify(literal) == label['identity']), 0)
        scaffold = label['scaffold']
        distinct = donor is not None and scaffold and truth[donor]['scaffold'] and scaffold != truth[donor]['scaffold']
        row = dict(molecule_id=mid, scaffold=scaffold or mid, stock=original,
                   wrong={name: supported and bool(distinct) for name, supported in case['wrong_support'].items()})
        for arm, slot in case['slots'].items():
            first = 1 if arm.endswith('head') else 5
            last = 5 if first == 1 else 10
            if type(slot) is not int or (slot and (
                    requests == 0 or case['reason'] != 'scored' or not first < slot <= min(len(slate), last)
                    or (arm.startswith('wrong_') and not case['wrong_support'][arm.rsplit('_', 1)[-1]]))):
                raise ValueError('A sealed transposition exceeds its original candidate positions or support')
            row[arm] = first if slot and original == slot else slot if slot and original == first else original
        rows.append(row)

    stock = aggregate(rows, 'stock', 'stock')
    parity = None
    if C41 is not None:
        c41_path = checked(mounted(inputs, C41['ref'], C41['file']), C41['pin'])
        c41 = json.loads(c41_path.read_bytes())
        c41_stock = c41['metrics']['all']
        c41_pins = c41['pins']
        if ((c41['status'], c41['cases'], c41['scans'], c41['matched_stock_orders'],
             c41['roster_truth_sha256'], c41_pins['stock_sha256'], c41_pins['archive_sha256']) !=
                ('scored', CASES, SCANS, CASES, TRUTH_SHA, stock_sha, cfg['seal'])
                or not isclose(c41_stock['stock_mrr25'], stock['mrr25'], rel_tol=0, abs_tol=1e-12)):
            raise ValueError('Independent C41 original stock order and rank score did not reproduce')
        parity = dict(ref=C41['ref'], aggregate_sha256=C41['pin'], matching_stock_orders=CASES)

    paired = {mode: [row for row in rows if row['wrong'][mode]] for mode in ('head', 'five')}
    group = dict(cases=len(rows), wrong_pairs={key: len(values) for key, values in paired.items()},
                 original_rank_parity=len(rows), stock=stock, arms={arm: aggregate(rows, arm, 'stock') for arm in ARMS},
                 split_vs_pooled={mode: aggregate(rows, 'split_' + mode, 'pooled_' + mode)
                                  for mode in ('head', 'five')},
                 real_vs_wrong={arm: aggregate(paired[mode], arm, 'wrong_' + arm) for arm in ARMS
                                if (mode := arm.rsplit('_', 1)[-1]) and paired[mode]})
    result = dict(status='scored', competition_submission=False, blind_seal_sha256=pin, requests=requests,
                  counts=seal['counts'], panels={PANEL: group}, policy=SPLIT_POLICY, stock_csv_sha256=stock_sha,
                  roster_truth_sha256=truth_pin, independent_c41_stock=parity, strict_e18096_scaffold_verified=False,
                  labels_exported=False, individual_rows_exported=False)
    result_sha = emit(out / SCORE, result)
    print(json.dumps(dict(result_sha256=result_sha, result=result)), flush=True)


def declarations(values):
    return '\n'.join(f'{key}={value!r}' for key, value in values.items())


def build(stage, out, blind_receipt, c41_receipt, version=1):
    cfg = frozen_config()
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    slug = SLUGS[stage]
    constants = dict(CONFIG={PANEL: cfg}, PANEL=PANEL, NATIVE_FILES=NATIVE_FILES, PLAN=split.PLAN,
                     MODELS=split.forward.MODELS, ARMS=split.ARMS)
    datasets = [common['WHEEL'] + '/1']
    mounts = [cfg['archive'], cfg['bridge']]
    files = HERE / 'sim_pair_real_blind.py'
    if stage == 'blind':
        constants.update(SEAL=split.SEAL, POLICY=split.POLICY, MODEL_PINS=split.forward.MODEL_PINS, REPLAY=None)
        forward = getsource(split.forward.run_forward)
        if forward.count('(5000, 3000)') != 1:
            raise ValueError('The original worker timeout declaration changed')
        forward = forward.replace('(5000, 3000)', '(1100, 850)')
        runtime = (
            'import csv,glob,json,os,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
            'from math import isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
            'inputs=Path("/kaggle/input");out=Path("/kaggle/working")',
            common['METRIC_BOOTSTRAP'], declarations(constants), functions(files, ('file_for', 'checked', 'original_slates')),
            functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            getsource(split.e180_head.formula),
            functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans', 'payload_file')),
            functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest',)),
            functions(HERE / 'v80_depth_forward.py', ('mounted_models', 'read_native')),
            functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
            functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
            functions(FRONTIER / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
            split.forward.installer(), forward, getsource(split.native.read_lane), getsource(split.load_panel),
            'load_configured_panel = load_panel',
            *map(getsource, (archive_manifest, load_panel, split.native_key, split.selected_scans, split.matched_pairs,
                             split.plan_panel, split.choose, split.supported_pair, split.predict)), 'predict()',
        )
        datasets.append(split.forward.ASSET)
        image, code_file, outputs = split.forward.GPU_IMAGE, 'experiment.ipynb', [split.SEAL, split.PLAN]
    else:
        blind_ref, blind_pin = verified_blind(cfg, blind_receipt)
        c41 = verified_c41(cfg, c41_receipt)
        truth = public_grade.verified_truth()
        constants.update(BLIND_REF=blind_ref, BLIND_SEAL=split.SEAL, SPLIT_POLICY=split.POLICY,
                         SCORE=split.RESULT, TRUTH=truth, TRUTH_SHA=public_grade.TRUTH_SHA, C41=c41)
        runtime = (
            'import csv,re\nfrom collections import defaultdict\nfrom io import StringIO\nfrom math import isclose',
            *proof.proof_runtime(common, 'public'), 'out = Path("/kaggle/working")', declarations(constants),
            functions(files, ('file_for', 'original_slates')),
            functions(HERE / 'npx_head_protection.py', ('summary',)),
            functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('emit',)),
            *map(getsource, (archive_manifest, split.aggregate, score_plan)), f'score_plan({blind_pin!r})',
        )
        mounts.append(blind_ref)
        if c41 is not None:
            mounts.append(c41['ref'])
        datasets.append(truth['compact_ref'])
        image, code_file, outputs = common['IMAGE'], 'run.py', [split.RESULT]
    code = '\n\n'.join(runtime) + '\n'
    compile(code, slug, 'exec')
    blind = stage == 'blind'
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file=code_file, language='python',
                    kernel_type='notebook' if blind else 'script', is_private=True, enable_gpu=blind,
                    enable_internet=False, competition_sources=[], kernel_sources=mounts,
                    dataset_sources=datasets, docker_image=image)
    if blind:
        metadata['machine_shape'] = 'NvidiaTeslaT4'
        notebook = dict(nbformat=4, nbformat_minor=5, metadata={'kernelspec': dict(
            name='python3', display_name='Python 3', language='python')}, cells=[
                dict(cell_type='code', id='e180121-v80-split', metadata={}, outputs=[], execution_count=None,
                     source=code.splitlines(keepends=True))])
        code = json.dumps(notebook) + '\n'
    return write_package(out, metadata, code.encode(), dict(
        outputs=outputs, labels_mounted=not blind, timeout_seconds=2400), version=version)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=SLUGS)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--blind-receipt', type=Path, default=DEFAULT_BLIND)
    cli.add_argument('--c41-receipt', type=Path, default=DEFAULT_C41)
    cli.add_argument('--version', type=int, choices=(1, 2), default=1)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
