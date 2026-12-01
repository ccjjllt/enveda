"""Build a paired Exp355 replication on the independent measured E180121 panel."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_physical_head as measured
import e180121_v80_c41_public_grade as public
import e180121_v80_public_truth_proof as proof
import exp355_terminal_fresh as fresh
import exp355_terminal_physical as cached
import mb110_v80_first_formula_physics as forward
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = measured.OWNER
SLUG = 'enveda-075-e180121-exp355-terminal-fresh'
SEAL = 'e180121_exp355_terminal_fresh_seal.json'
ORDERS = 'e180121_exp355_terminal_fresh_orders.json'
RESULT = 'e180121_exp355_terminal_fresh_grade.json'
POLICY = (
    'Use the original measured timsTOF scans and archived terminal top 25 for all 121 frozen E180121 '
    'identities. Recompute both authors’ scores for the same-formula groups with at least three positions '
    'using the exact native requests and a signed 0.073 Da fragment shift. Retain metadata, candidates and '
    'formula slots, and keep unmatched rows unchanged. Apply unchanged half-plus-half fusion only to '
    'groups complete in both models and both arms. Detach scoring on the independently proven exact '
    'public scan bindings.'
)


def archive(pins):
    path = checked(mounted(inputs, pins['archive_ref'], ARCHIVE_SEAL), pins['archive_sha256'])
    archive = json.loads(path.read_bytes())
    gpu = json.loads(checked(path.with_name(GPU_MANIFEST), GPU_SHA).read_bytes())
    expected = ('sealed', CASES, SCANS, QUERY_SHA)
    keys = ('status', 'cases', 'scans', 'query_sha256')
    files = gpu['hashes']
    if (any(tuple(item[key] for key in keys) != expected for item in (archive, gpu))
            or archive['new_model_requests'] or archive['stock_last'] is not True
            or archive['bridge_sha256'] != pins['bridge_sha256'] or archive['gpu_archive_sha256'] != GPU_SHA
            or files[BRIDGE_SEAL] != pins['bridge_sha256'] or files['koushik_stock.csv'] != STOCK_PIN
            or gpu['source_sha256'] != SOURCE_SHA or 'Tesla T4' not in gpu['device']):
        raise ValueError('The native archive provenance changed')
    stock_path = checked(path.with_name('koushik_stock.csv'), STOCK_PIN)
    stock = rankings(stock_path.read_bytes())
    if len(stock) != CASES:
        raise ValueError('The frozen terminal stock roster changed')
    return path.parent, files, stock


def blind(pins):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('Expected the original chemistry runtime and blind input mounts')
    RDLogger.DisableLog('rdApp.*')
    root, files, stock = archive(pins)
    source_path = checked(mounted(inputs, pins['bridge_ref'], BRIDGE_SEAL), pins['bridge_sha256'])
    bridge = json.loads(source_path.read_bytes())
    if ((bridge['status'], bridge['cases'], bridge['scans'], bridge['scan_eV']) != ('BRIDGED', CASES, SCANS, ENERGIES)
            or bridge['output_sha256']['test.parquet'] != QUERY_SHA or bridge['labels_exported']
            or bridge['competition_submission'] or tuple(bridge['source_holdout']) != SOURCE_MASK):
        raise ValueError('The qualified label-free acquisition bridge changed')
    observed = bridge_scans(source_path, bridge)
    scans = [item for group in observed.values() for item in group]
    if observed.keys() != stock.keys() or len({sid for sid, _ in scans}) != SCANS or len(scans) != SCANS:
        raise ValueError('The original full measured roster changed')
    if measured_energies(scans) != ENERGIES:
        raise ValueError('Expected reported timsTOF collision energies')
    lanes = {model: read_lane(root, model, stock) for model in MODELS}
    hashes = {name: digest for lane in lanes.values() for name, digest in lane[2]['hashes'].items()}
    if any(files[name] != value for name, value in hashes.items()):
        raise ValueError('A native physical lane differs from the pinned archive')
    old_runtime = {}
    for model in MODELS:
        filename = f'{model}_work/{model}_out.json.meta.json'
        old_runtime[model] = json.loads(checked(root / filename, hashes[filename]).read_bytes())

    requests, plans, coverage = [], {}, Counter()
    for mid, slate in sorted(stock.items()):
        events = [scan for _, scan in observed[mid]]
        exact = bool(events) and all(lanes[model][0].get(mid, {}).get('spectra') == events for model in MODELS)
        formulas = [CalcMolFormula(mol) if (mol := Chem.MolFromSmiles(literal)) is not None else ''
                    for literal in slate]
        counts = Counter(formulas)
        groups = {f: {literal for literal, formula in zip(slate, formulas, strict=True) if formula == f}
                  for f, size in counts.items() if exact and f and size >= 3}
        candidates = [literal for literal, formula in zip(slate, formulas, strict=True) if formula in groups]
        plans[mid] = formulas, groups, candidates, exact
        coverage.update(exact_requests=exact, unchanged_unmatched=not exact,
                        two_candidate_groups_proven_invariant=sum(size == 2 for f, size in counts.items() if f))
        if candidates:
            requests.extend((dict(mid=mid + ':real', cands=candidates, spectra=events),
                             dict(mid=mid + ':shift', cands=candidates, spectra=make_shift(mid, events))))
    if coverage['exact_requests'] != CASES:
        raise ValueError('The independent all-121 archived request proof did not reproduce')

    packages = mounted_models(inputs)
    helpers = {model: original_helper(packages[model], model) for model in MODELS}
    spectra = {row['mid']: json.dumps(row['spectra']).encode() for row in requests}
    with TemporaryDirectory(prefix='e180121-exp355-', dir=out) as folder:
        scores, runtime = run_forward(requests, spectra, packages, helpers, old_runtime, Path(folder))
    frozen = {}
    for mid, (formulas, groups, candidates, exact) in plans.items():
        slate = stock[mid]
        base = list(range(len(slate)))
        pair = {(arm, model): scores[model].get(mid + ':' + arm, {})
                for arm in ('real', 'shift') for model in MODELS}
        common = {literal for literal in candidates if all(finite_score(lane.get(literal)) for lane in pair.values())}
        complete = [group for group in groups.values() if group <= common]
        permitted = set().union(*complete)
        orders = {'stock': base}
        for arm in ('real', 'shift'):
            lanes_for_arm = [{s: pair[arm, model][s] for s in permitted} for model in MODELS]
            order = (helpers['gl'].rerank_multi(slate, None, [1. / i for i in range(1, len(slate) + 1)],
                                                formulas, lanes_for_arm, [.5, .5], top_n=25, min_covered=2)
                     if permitted else base)
            if sorted(order) != base or any(formulas[i] != formulas[j] for i, j in enumerate(order)):
                raise ValueError('Paired treatment changed a formula slot or candidate membership')
            orders[arm] = order
            coverage.update({arm + '_changed': order != base, arm + '_head': order[0] != base[0]})
        coverage.update(planned_case=bool(groups), full_case=bool(permitted), planned_groups=len(groups),
                        full_groups=len(complete), planned_candidates=len(candidates), full_candidates=len(permitted))
        frozen[mid] = dict(orders=orders, exact=exact, active=bool(permitted))
    report = dict(status='sealed', pins=pins, policy=POLICY, cases=CASES, scans=SCANS, instrument='timsTOF',
                  scan_eV=ENERGIES, coverage=dict(coverage), archive_lane_sha256=hashes, forward_rows=len(requests),
                  model_runs=runtime, weights=MODEL_PINS, stock_sha256=STOCK_PIN,
                  orders_sha256=write_json(out / ORDERS, frozen), labels_mounted=False,
                  competition_submission=False, runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(seal_sha256=write_json(out / BLIND_SEAL, report), **report)), flush=True)


def grade(pins, truth_source, blind_pin):
    path = checked(mounted(inputs, BLIND, BLIND_SEAL), blind_pin)
    seal = json.loads(path.read_bytes())
    if ((seal['status'], seal['pins'], seal['policy'], seal['cases'], seal['scans'], seal['stock_sha256'],
         seal['labels_mounted'], seal['competition_submission']) !=
            ('sealed', pins, POLICY, CASES, SCANS, STOCK_PIN, False, False)):
        raise ValueError('Detached grading requires the exact sealed paired experiment')
    frozen = json.loads(checked(path.with_name(ORDERS), seal['orders_sha256']).read_bytes())
    _, _, stock = archive(pins)
    truth, binding, truth_pin = read_public_assignment(
        inputs, pins['bridge_ref'], pins['bridge_sha256'], truth_source['compact_ref'], truth_source['compact_sha256'])
    if (truth_pin != TRUTH_PIN
            or binding != dict(exact_compact_scan_bindings=SCANS, distinct_peak_signatures=SCANS,
                               ambiguous_scan_signatures=0)
            or truth.keys() != stock.keys() or frozen.keys() != stock.keys()):
        raise ValueError('Exact public peaks did not reproduce the independent full-cohort truth')
    cohorts = defaultdict(list)
    identify = identity_function()
    for mid, slate in sorted(stock.items()):
        case = frozen[mid]
        arms = case['orders']
        base = list(range(len(slate)))
        if (set(arms) != {'stock', 'real', 'shift'} or arms['stock'] != base
                or any(sorted(order) != base for order in arms.values())
                or (not case['exact'] and (case['active'] or any(order != base for order in arms.values())))):
            raise ValueError('The frozen permutation changed membership or moved an unmatched case')
        identities = list(map(identify, slate))
        target = truth[mid]['identity']
        ranks = {arm: next((rank for rank, slot in enumerate(order, 1) if identities[slot] == target), 0)
                 for arm, order in arms.items()}
        item = dict(molecule_id=mid, scaffold=truth[mid]['scaffold'] or mid, **ranks)
        cohorts['all'].append(item)
        if case['active']:
            cohorts['complete_group'].append(item)
    pairs = (('stock', 'stock'), ('real', 'stock'), ('shift', 'stock'), ('real', 'shift'))
    metrics = {key: {f'{arm}_vs_{base}': summary(rows, arm, base) for arm, base in pairs}
               for key, rows in cohorts.items()}
    for cohort in metrics.values():
        for result in cohort.values():
            for hit in result['cutoffs'].values():
                hit.update(gained=len(hit['gained']), lost=len(hit['lost']))
    baseline = metrics['all']['stock_vs_stock']
    if ([baseline['cutoffs'][k]['count'] for k in (1, 5, 25)] != STOCK_COUNTS
            or abs(baseline['mrr25'] - STOCK_MRR) > 1e-12):
        raise ValueError('The original full terminal score did not reproduce')
    report = dict(status='scored', pins=pins, policy=POLICY, cases=CASES, scans=SCANS, instrument='timsTOF',
                  scan_eV=ENERGIES, blind_sha256=blind_pin, coverage=seal['coverage'], stock_sha256=STOCK_PIN,
                  metrics=metrics, truth_source=truth_source, roster_truth_sha256=truth_pin,
                  labels_exported=False, individual_rows_exported=False, competition_submission=False,
                  runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(result_sha256=write_json(out / SCORE_RESULT, report), **report)), flush=True)


def build(role, out, blind_pin=None):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    pins = measured.build_inputs()
    prior_path = measured.source.REFERENCES / '075-e180121-v80-c41-public-grade-2026-11-30.json'
    prior = json.loads(prior_path.read_bytes())
    historical = prior['result']
    if (prior['status'] != 'VERIFIED' or historical['roster_truth_sha256'] != public.TRUTH_SHA
            or any(historical['pins'][key] != v for key, v in pins.items())):
        raise ValueError('The independent archived E180121 custody chain changed')
    blind_prior = json.loads(public.DEFAULT_BLIND.read_bytes())
    if (blind_prior['result']['counts']['matched_both_scan_lanes'] != measured.source.CASES
            or blind_prior['result']['pins'] != pins or blind_prior['ref'] != historical['pins']['prediction_ref']
            or blind_prior['aggregate_sha256'] != historical['pins']['prediction_sha256']):
        raise ValueError('Expected independent exact scan qualification for every case')
    archive_ref_path = measured.source.REFERENCES / '075-e180121-v80-source-held-zhuating-2026-11-30.json'
    archive_receipt = json.loads(archive_ref_path.read_bytes())
    const = dict(BLIND_SEAL=SEAL, ARCHIVE_SEAL=cached.stage.ARCHIVE_SEAL, GPU_MANIFEST=cached.stage.GPU_MANIFEST,
                 SCORE_RESULT=RESULT, ORDERS=ORDERS, POLICY=POLICY, CASES=measured.source.CASES,
                 SCANS=measured.source.SCANS, SOURCE_SHA=measured.source.BASE_SHA,
                 SOURCE_MASK=measured.source.SOURCE_MASK, ENERGIES=measured.source.ENERGIES,
                 QUERY_SHA=measured.source.QUERY_SHA, BRIDGE_SEAL=measured.source.SEAL,
                 GPU_SHA=archive_receipt['result']['gpu_archive_sha256'], STOCK_PIN=historical['pins']['stock_sha256'])
    header = ('import csv,glob,json,os,subprocess,sys\nfrom collections import Counter,defaultdict\n'
              'from hashlib import file_digest,sha256\nfrom io import StringIO\nfrom math import isfinite\n'
              'from pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
              'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    tail = [functions(HERE / 'npx_head_protection.py', ('rankings',)), getsource(cached.write_json), getsource(archive)]
    mounts = [pins['archive_ref'], pins['bridge_ref']]
    datasets = [common['WHEEL'] + '/1']
    if role == 'blind':
        const.update(MODELS=('ice', 'gl'), MODEL_PINS=cached.MODEL_PINS)
        code = [header, common['METRIC_BOOTSTRAP'], forward.installer(),
                functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')), *tail,
                *map(getsource, (cached.native.bridge_scans, cached.native.payload_file, measured.frozen.measured_energies,
                                 cached.riken.read_lane, fresh.make_shift)),
                functions(FRONTIER / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
                functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
                functions(HERE / 'v80_depth_forward.py', ('mounted_models', 'read_native')),
                functions(HERE / 'v80_depth_apply.py', ('finite_score',)), getsource(forward.run_forward), getsource(blind)]
        datasets.append(forward.ASSET)
        extra, image, outputs = {'machine_shape': 'NvidiaTeslaT4'}, forward.GPU_IMAGE, [SEAL, ORDERS]
        entry = f'blind({pins!r})'
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Detached grading requires the verified exact blind result pin')
        truth_source = public.verified_truth()
        const.update(BLIND=f'{OWNER}/{SLUG}-blind/1', TRUTH_PIN=public.TRUTH_SHA,
                     STOCK_MRR=historical['metrics']['all']['stock_mrr25'],
                     STOCK_COUNTS=[historical['metrics']['all']['cutoffs'][str(k)]['count']
                                   - historical['metrics']['all']['cutoffs'][str(k)]['gained']
                                   + historical['metrics']['all']['cutoffs'][str(k)]['lost'] for k in (1, 5, 25)])
        code = [header, *proof.proof_runtime(common, 'public'), *tail,
                functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(grade)]
        mounts.append(const['BLIND'])
        datasets.append(truth_source['compact_ref'])
        extra, image, outputs = {}, common['IMAGE'], [RESULT]
        entry = f'grade({pins!r}, {truth_source!r}, {blind_pin!r})'
    runtime = '\n\n'.join((*code, '\n'.join(f'{name}={v!r}' for name, v in const.items()), entry)) + '\n'
    slug = SLUG + '-' + role
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=bool(extra), enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=image, **extra)
    return write_package(out, meta, runtime.encode(), dict(stage=role, device='NvidiaTeslaT4' if extra else 'CPU',
                         outputs=outputs, blind_pin=blind_pin))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('blind', 'grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--blind-pin')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
