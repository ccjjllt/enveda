"""Replicate the exact Exp355 real-versus-shift contrast on the sealed RIKEN80 panel."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import exp355_terminal_fresh as fresh
import exp355_terminal_physical as cached
import mb110_v80_first_formula_physics as forward
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = FRONTIER.parents[1] / 'data/references'
OWNER = 'qingyu1232'
SLUG = 'enveda-075-riken80-exp355-terminal-fresh'
SEAL = 'riken80_exp355_terminal_fresh_seal.json'
ORDERS = 'riken80_exp355_terminal_fresh_orders.json'
RESULT = 'riken80_exp355_terminal_fresh_grade.json'
EXPECTED_EXACT = 79
POLICY = ('Recompute both published forwards for the original terminal same-formula groups of at least three '
          'positions. Require byte-pinned acquisitions and exact equality of each measured event with both '
          'archived requests. Use original peaks and the same signed 0.073 Da shift as E18096, preserving '
          'other spectral metadata. Reorder only groups fully covered by both models in both arms. Keep '
          'formula slots, candidate membership, and the one unmatched case fixed. Grade in a detached job '
          'against exact pre-existing stock ranks; RIKEN spectra are present in the official training table.')


def blind(panel):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the exact competition chemistry runtime')
    RDLogger.DisableLog('rdApp.*')
    stock, observed, lanes, stock_pin = archived(panel)
    if stock_pin != STOCK_PIN:
        raise ValueError('The archive no longer reproduces the published stock custody chain')
    archive_path = mounted(inputs, panel['ref'], ARCHIVE_SEAL)
    old_runtime = {}
    for model in MODELS:
        name = f'{model}_work/{model}_out.json.meta.json'
        old_runtime[model] = json.loads(checked(archive_path.parent / name, panel['lane'][name]).read_bytes())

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
    if coverage['exact_requests'] != EXPECTED_EXACT or coverage['unchanged_unmatched'] != 1:
        raise ValueError('Exact measured request coverage differs from the independently verified 79 of 80')

    packages = mounted_models(inputs)
    helpers = {model: original_helper(packages[model], model) for model in MODELS}
    spectra = {r['mid']: json.dumps(r['spectra']).encode() for r in requests}
    with TemporaryDirectory(prefix='riken80-exp355-', dir=out) as folder:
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
                raise ValueError('The paired intervention changed fixed formula slots or candidate membership')
            orders[arm] = order
            coverage.update({arm + '_changed': order != base, arm + '_head': order[0] != base[0]})
        coverage.update(planned_case=bool(groups), full_case=bool(permitted), planned_groups=len(groups),
                        full_groups=len(complete), planned_candidates=len(candidates), full_candidates=len(permitted))
        frozen[mid] = dict(orders=orders, exact=exact, active=bool(permitted))
    report = dict(status='sealed', panel=panel, policy=POLICY, cases=len(stock), coverage=dict(coverage),
                  cached_proof=CACHED_PROOF, model_runs=runtime, weights=MODEL_PINS, stock_sha256=stock_pin,
                  orders_sha256=write_json(out / ORDERS, frozen), labels_mounted=False,
                  competition_submission=False, runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(seal_sha256=write_json(out / SEAL, report), **report)), flush=True)


def grade(panel, pin):
    path = checked(mounted(inputs, BLIND, SEAL), pin)
    seal = json.loads(path.read_bytes())
    if (seal['status'], seal['policy'], seal['panel'], seal['cases'], seal['stock_sha256'], seal['labels_mounted'],
        seal['competition_submission']) != ('sealed', POLICY, panel, panel['cases'], STOCK_PIN, False, False):
        raise ValueError('Detached grading requires the exact sealed paired intervention')
    frozen = json.loads(checked(path.with_name(ORDERS), seal['orders_sha256']).read_bytes())
    score_path = checked(mounted(inputs, panel['score'], panel['score_name']), panel['score_pin'])
    reference = json.loads(score_path.read_bytes())
    if (reference['status'], reference['blind_ref'], reference['blind_seal_sha256'], reference['gpu_archive_sha256'],
        reference['rows_sha256']) != ('scored', panel['ref'], panel['seal'], panel['gpu'], panel['rank_pin']):
        raise ValueError('The independent earlier ranks do not bind the frozen RIKEN80 archive')
    rank_path = checked(score_path.with_name(panel['rank_name']), panel['rank_pin'])
    with rank_path.open(newline='') as handle:
        stock = list(csv.DictReader(handle))
    if len(stock) != panel['cases'] or {r['molecule_id'] for r in stock} != frozen.keys():
        raise ValueError('The independent earlier rows do not cover every blind case')
    cohorts = defaultdict(list)
    for row in stock:
        mid, rank = row['molecule_id'], int(row[panel['rank_column']])
        case = frozen[mid]
        arms = case['orders']
        base = list(range(len(arms['stock'])))
        if (set(arms) != {'stock', 'real', 'shift'} or arms['stock'] != base or not 0 <= rank <= len(base)
                or any(sorted(order) != base for order in arms.values())
                or (not case['exact'] and (case['active'] or any(order != base for order in arms.values())))):
            raise ValueError('The frozen policy changed membership or moved the unmatched case')
        item = dict(molecule_id=mid, scaffold=row.get('scaffold', mid),
                    **{arm: order.index(rank - 1) + 1 if rank else 0 for arm, order in arms.items()})
        cohorts['all'].append(item)
        if case['exact']:
            cohorts['exact_requests'].append(item)
        if case['active']:
            cohorts['complete_group'].append(item)
    assert len(cohorts['exact_requests']) == EXPECTED_EXACT
    pairs = (('stock', 'stock'), ('real', 'stock'), ('shift', 'stock'), ('real', 'shift'))
    metrics = {cohort: {f'{arm}_vs_{base}': summary(rows, arm, base) for arm, base in pairs}
               for cohort, rows in cohorts.items()}
    for cohort in metrics.values():
        for result in cohort.values():
            for hit in result['cutoffs'].values():
                hit.update(gained=len(hit['gained']), lost=len(hit['lost']))
    report = dict(status='scored', policy=POLICY, cases=len(stock), blind_sha256=pin, coverage=seal['coverage'],
                  metrics=metrics, reference_mode='exact_kernel_mount', earlier_exact_score=panel['score'],
                  earlier_rank_sha256=panel['rank_pin'], competition_submission=False,
                  runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(result_sha256=write_json(out / RESULT, report), **report)), flush=True)


def build(role, out, blind_pin=None):
    panel = cached.panel_pins()['riken80']
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    source = json.loads((REFS / '075-exp355-terminal-physical-2026-12-01.json').read_bytes())['blind']
    if (source['status'], source['readback_source_matches'], source['result']['panels']['riken80'],
        source['result']['coverage']['riken80']['exact_requests']) != ('VERIFIED', True, panel, EXPECTED_EXACT):
        raise ValueError('The authenticated earlier RIKEN80 acquisition proof changed')
    constants = {name: globals()[name] for name in ('SEAL', 'ORDERS', 'RESULT', 'EXPECTED_EXACT', 'POLICY')}
    constants['STOCK_PIN'] = source['result']['stocks']['riken80']
    header = ('import csv,glob,json,os,subprocess,sys\nfrom collections import Counter,defaultdict\n'
              'from hashlib import file_digest,sha256\nfrom io import StringIO\nfrom math import isfinite\n'
              'from pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
              'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    code = [header, functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
            getsource(cached.write_json)]
    if role == 'blind':
        constants.update(ARCHIVE_SEAL=cached.stage.ARCHIVE_SEAL, GPU_MANIFEST=cached.stage.GPU_MANIFEST,
                         BRIDGE_SEAL=cached.riken.base.BRIDGE_SEAL, SOURCE_SHA=cached.riken.base.V80_SHA,
                         MODELS=('ice', 'gl'), MODEL_PINS=cached.MODEL_PINS,
                         CACHED_PROOF={'ref': source['ref'], 'sha256': source['result_sha256']})
        code.extend((common['METRIC_BOOTSTRAP'], forward.installer(),
                     functions(HERE / 'npx_head_protection.py', ('rankings',)),
                     *map(getsource, (cached.native.bridge_scans, cached.native.payload_file, cached.riken.read_lane,
                                      cached.archived, fresh.make_shift)),
                     functions(FRONTIER / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
                     functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
                     functions(HERE / 'v80_depth_forward.py', ('mounted_models', 'read_native')),
                     functions(HERE / 'v80_depth_apply.py', ('finite_score',)), getsource(forward.run_forward), getsource(blind)))
        mounts, datasets, outputs = [panel['ref'], panel['bridge']], [common['WHEEL'] + '/1', forward.ASSET], [SEAL, ORDERS]
        extra, image, body = {'machine_shape': 'NvidiaTeslaT4'}, forward.GPU_IMAGE, f'blind({panel!r})'
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Independent grade requires the exact verified blind seal')
        constants['BLIND'] = f'{OWNER}/{SLUG}-blind/1'
        code.extend((functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(grade)))
        mounts, datasets, outputs = [constants['BLIND'], panel['score']], [], [RESULT]
        extra, image, body = {}, common['IMAGE'], f'grade({panel!r}, {blind_pin!r})'
    runtime = '\n\n'.join((*code, '\n'.join(f'{name}={value!r}' for name, value in constants.items()), body)) + '\n'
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
