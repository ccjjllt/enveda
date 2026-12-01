"""Reacquire Exp355 forward scores on E18096 with real and shifted measured spectra."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import exp355_terminal_physical as cached
import e180121_v80_public_truth_proof as proof
import mb110_v80_first_formula_physics as forward
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from v80_c41_route_precedence import e96_truth_digest


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = FRONTIER.parents[1] / 'data/references'
OWNER = 'zhuating'
SLUG = 'enveda-075-e18096-exp355-terminal-fresh'
SEAL = 'e18096_exp355_terminal_fresh_seal.json'
ORDERS = 'e18096_exp355_terminal_fresh_orders.json'
RESULT = 'e18096_exp355_terminal_fresh_grade.json'
POLICY = ('Reuse the certified exact archived E18096 acquisitions and original terminal slates. Run both '
          'published forwards on all original same-formula groups with at least three positions, using exact '
          'measurements and a fixed 0.073 Da spectrum shift with signed query assignment. Two-candidate groups '
          'cannot change under the authors half-plus-half tie-preserving z fusion. Shift keeps the measured '
          'precursor, instrument, collision energy, number of peaks and intensities. Paired reranking is '
          'restricted to formula groups fully covered in both models and both arms. No candidate is added, '
          'and each stays in its original formula slot. Detached grading reads earlier exact stored ranks.')


def make_shift(mid, scans):
    direction = 1 if sha256(mid.encode()).digest()[0] & 1 else -1
    delta = direction * .073
    shifted = [dict(scan, mz=[mz + delta for mz in scan['mz']]) for scan in scans]
    if any(not all(isfinite(mz) and mz > 0 for mz in scan['mz']) for scan in shifted):
        raise ValueError('The matched shift must keep every measured peak in its array')
    return shifted


def blind(panel):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the exact competition chemistry runtime')
    RDLogger.DisableLog('rdApp.*')
    archive_path = checked(mounted(inputs, panel['ref'], ARCHIVE_SEAL), panel['seal'])
    archive = json.loads(archive_path.read_bytes())
    gpu = json.loads(checked(archive_path.with_name(GPU_MANIFEST), panel['gpu']).read_bytes())
    if (archive['query_sha256'], archive['gpu_archive_sha256'], archive['bridge_sha256'], archive['cases'],
        gpu['source_sha256'], gpu['cases'], gpu['scans']) != (
            panel['query'], panel['gpu'], panel['bridge_pin'], panel['cases'], SOURCE_SHA, panel['cases'], panel['scans']):
        raise ValueError('The previous independent bridge and archived acquisitions differ')
    stock_path = checked(archive_path.with_name('koushik_stock.csv'), gpu['hashes']['koushik_stock.csv'])
    stock = rankings(stock_path.read_bytes())
    lanes = {model: read_lane(archive_path.parent, model, stock) for model in MODELS}
    checks = {name: pin for lane in lanes.values() for name, pin in lane[2]['hashes'].items()}
    if (checks != panel['lane'] or any(lane[0].keys() != stock.keys() for lane in lanes.values())
            or len(stock) != panel['cases'] or sum(len(r['spectra']) for r in lanes['ice'][0].values()) != panel['scans']):
        raise ValueError('Only the original exact native acquisition lanes are allowed')
    old_runtime = {}
    for kind in MODELS:
        meta = archive_path.parent / f'{kind}_work/{kind}_out.json.meta.json'
        old_runtime[kind] = json.loads(checked(meta, checks[str(meta.relative_to(archive_path.parent))]).read_bytes())

    conditions, plans, skipped = [], {}, Counter()
    for mid, slate in sorted(stock.items()):
        scans = lanes['ice'][0][mid]['spectra']
        if not scans or scans != lanes['gl'][0][mid]['spectra']:
            raise ValueError('The certified requests must have the identical measured events in both lanes')
        formulas = [CalcMolFormula(mol) if (mol := Chem.MolFromSmiles(smi)) is not None else '' for smi in slate]
        frequency = Counter(formulas)
        groups = {formula: {smi for smi, label in zip(slate, formulas, strict=True) if label == formula}
                  for formula, count in frequency.items() if count >= 3 and formula}
        requested = [s for s, f in zip(slate, formulas, strict=True) if f in groups]
        plans[mid] = formulas, groups, requested
        skipped['two_candidate_groups_proven_invariant'] += sum(count == 2 for count in frequency.values())
        if not requested:
            continue
        conditions.extend((dict(mid=mid + ':real', cands=requested, spectra=scans),
                           dict(mid=mid + ':shift', cands=requested, spectra=make_shift(mid, scans))))
    packages = mounted_models(inputs)
    helpers = {model: original_helper(packages[model], model) for model in MODELS}
    wire = json.dumps(conditions).encode()
    exact_spectra = {row['mid']: json.dumps(row['spectra']).encode() for row in conditions}
    with TemporaryDirectory(prefix='exp355-fresh', dir=out) as folder:
        scores, run = run_forward(conditions, exact_spectra, packages, helpers, old_runtime, Path(folder))
    frozen, coverage = {}, Counter(skipped)
    fusion = helpers['gl']
    for mid, (formulas, groups, requested) in plans.items():
        slate = stock[mid]
        baseline = list(range(len(slate)))
        physical = {(arm, model): scores[model].get(mid + ':' + arm, {})
                    for arm in ('real', 'shift') for model in MODELS}
        all_scores = {s for s in requested if all(finite_score(lane.get(s)) for lane in physical.values())}
        allowed = set().union(*(group for group in groups.values() if group <= all_scores))
        orders = {'stock': baseline}
        for arm in ('real', 'shift'):
            lane = [{s: physical[arm, model][s] for s in allowed} for model in MODELS]
            order = fusion.rerank_multi(slate, None, [1. / i for i in range(1, len(slate) + 1)],
                                        formulas, lane, [.5, .5], top_n=25, min_covered=2)
            if sorted(order) != baseline or any(formulas[i] != formulas[j] for i, j in enumerate(order)):
                raise ValueError('The paired intervention changed the stock formula or candidate slots')
            orders[arm] = order
            coverage[f'{arm}_changed'] += order != baseline
            coverage[f'{arm}_head'] += order[0] != baseline[0]
        frozen[mid] = dict(orders=orders, active=bool(allowed))
        coverage.update(planned_case=bool(groups), full_case=bool(allowed), planned_groups=len(groups),
                        full_groups=sum(group <= all_scores for group in groups.values()),
                        planned_candidates=len(requested), full_candidates=len(allowed))
    report = dict(status='sealed', policy=POLICY, panel=panel, cases=len(stock), coverage=dict(coverage),
                  archive_bridge_proof=BRIDGE_PROOF, forward_rows=len(conditions),
                  request_sha256=sha256(wire).hexdigest(), model_runs=run, weights=MODEL_PINS,
                  stock_sha256=digest(stock_path), orders_sha256=write_json(out / ORDERS, frozen),
                  labels_mounted=False, competition_submission=False, runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(seal_sha256=write_json(out / SEAL, report), **report)), flush=True)


def read_public_acquisitions(inputs, scope, pin):
    path = checked(mounted(inputs, scope, ARCHIVE_SEAL), pin)
    seal = json.loads(path.read_bytes())
    if (seal['cases'], seal['scans'], seal['gpu_archive_sha256']) != (CASES, SCANS, PUBLIC_PROOF['gpu']):
        raise ValueError('Native archived acquisitions do not match the earlier independent scan proof')
    filename = 'ice_work/ice_in.json'
    request = json.loads(checked(path.parent / filename, PUBLIC_PROOF['lane'][filename]).read_bytes())
    acquisitions = {case['mid']: [{'precursor_mz': s['prec'], 'ms2_mzs': s['mz'],
                                  'ms2_normalized_intensities': s['it']} for s in case['spectra']]
                    for case in request}
    if len(acquisitions) != CASES or sum(map(len, acquisitions.values())) != SCANS:
        raise ValueError('The exact anonymous acquisition roster differs')
    return acquisitions


def prior_ranks(panel, stock_sha256):
    prior_path = checked(mounted(inputs, panel['score'], panel['score_name']), panel['score_pin'])
    prior = json.loads(prior_path.read_bytes())
    if (prior['status'], prior['rows_sha256'], prior['archive']['ref'],
        prior['archive']['stage_files']['koushik_stock.csv']) != (
            'scored', panel['rank_pin'], panel['ref'], stock_sha256):
        raise ValueError('The exact independent score does not bind the fresh stock ranking')
    rank_content = checked(prior_path.with_name(panel['rank_name']), panel['rank_pin']).read_text()
    return list(csv.DictReader(StringIO(rank_content)))


def public_ranks(panel, stock_sha256):
    truth, binding, truth_pin = read_public_assignment(inputs, panel['ref'], panel['seal'],
                                                       PUBLIC_PROOF['compact'], PUBLIC_PROOF['compact_pin'])
    if (truth_pin != PUBLIC_PROOF['truth_pin'] or binding != dict(exact_compact_scan_bindings=SCANS,
            distinct_peak_signatures=SCANS, ambiguous_scan_signatures=0)):
        raise ValueError('The anonymous spectra do not reproduce the previously independently verified public truth')
    archive = mounted(inputs, panel['ref'], ARCHIVE_SEAL)
    stock = rankings(checked(archive.with_name('koushik_stock.csv'), stock_sha256).read_bytes())
    identify = identity_function()
    frozen = []
    for mid, label in truth.items():
        identity = label['identity']
        rank = next((i for i, smi in enumerate(stock[mid], 1) if identify(smi) == identity), 0)
        frozen.append(dict(molecule_id=mid, terminal=rank, scaffold=label['scaffold'] or mid, scaffold_disjoint=False))
    original = PUBLIC_PROOF['original']
    ranks = [row['terminal'] for row in frozen]
    if (abs(sum(1 / r for r in ranks if r) / CASES - original['mrr25']) > 1e-12
            or [sum(0 < r <= k for r in ranks) for k in (1, 5, 25)] != original['cutoffs']):
        raise ValueError('The reconstructed public truth does not reproduce the independent stock score')
    return frozen


def grade(panel, pin):
    filename = checked(mounted(inputs, BLIND, SEAL), pin)
    shared = json.loads(filename.read_bytes())
    if (shared['status'], shared['policy'], shared['panel'], shared['cases'], shared['labels_mounted'],
        shared['competition_submission']) != ('sealed', POLICY, panel, panel['cases'], False, False):
        raise ValueError('Detached grade requires the exact prospective holdout ranking')
    result = json.loads(checked(filename.with_name(ORDERS), shared['orders_sha256']).read_bytes())
    frozen = baseline_ranks(panel, shared['stock_sha256'])
    if {r['molecule_id'] for r in frozen} != result.keys() or len(frozen) != panel['cases']:
        raise ValueError('Prior independent unique stock ranks must bind every query')
    outcomes = defaultdict(list)
    for row in frozen:
        mid, rank = row['molecule_id'], int(row[panel['rank_column']])
        case = result[mid]
        order = case['orders']
        baseline = list(range(len(order['stock'])))
        if order['stock'] != baseline or any(sorted(candidate) != baseline for candidate in order.values()):
            raise ValueError('The matched intervention changed original candidate membership')
        ranks = {arm: variant.index(rank - 1) + 1 if rank else 0 for arm, variant in order.items()}
        item = dict(molecule_id=mid, scaffold=row.get('scaffold', mid), **ranks)
        outcomes['all'].append(item)
        if case['active']:
            outcomes['complete_group'].append(item)
        if row['scaffold_disjoint'] in ('True', True):
            outcomes['prior_strict_scaffold'].append(item)
    metrics = {}
    for cohort, rows in outcomes.items():
        pairs = (('stock', 'stock'), ('real', 'stock'), ('shift', 'stock'), ('real', 'shift'))
        metrics[cohort] = {f'{arm}_vs_{base}': summary(rows, arm, base) for arm, base in pairs}
        for entry in metrics[cohort].values():
            if MOUNTED_REFERENCE:
                entry['paired_query_ci95'] = entry.pop('paired_scaffold_ci95')
            for values in entry['cutoffs'].values():
                values.update(gained=len(values['gained']), lost=len(values['lost']))
    payload = dict(status='scored', policy=POLICY, cases=len(frozen), blind_sha256=pin,
                   earlier_exact_score=panel['score'], earlier_rank_sha256=panel['rank_pin'],
                   reference_mode='exact_kernel_mount' if MOUNTED_REFERENCE else 'public_exact_full_scan_signatures',
                   coverage=shared['coverage'], metrics=metrics, competition_submission=False,
                   runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(result_sha256=write_json(out / RESULT, payload), **payload)), flush=True)


def build(role, out, blind_pin=None, grade_owner='jiyujia'):
    panel = cached.panel_pins()['e18096']
    shared = run_path(str(FRONTIER / 'virtual_np/build.py'))
    const = {key: globals()[key] for key in ('SEAL', 'ORDERS', 'RESULT', 'POLICY')}
    header = ('import csv,glob,json,os,subprocess,sys\nfrom collections import Counter,defaultdict\n'
              'from hashlib import file_digest,sha256\nfrom io import StringIO\nfrom math import isfinite\n'
              'from pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
              'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    code = [header, functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
            getsource(cached.write_json)]
    if role == 'blind':
        owner = OWNER
        source = json.loads((REFS / '075-exp355-terminal-physical-2026-12-01.json').read_bytes())['blind']
        if (source['status'], source['readback_source_matches'], source['result']['panels']['e18096'],
            source['result']['coverage']['e18096']['exact_requests']) != ('VERIFIED', True, panel, panel['cases']):
            raise ValueError('The official catalogue case scans must match the original physical requests')
        const.update(ARCHIVE_SEAL=cached.stage.ARCHIVE_SEAL, GPU_MANIFEST=cached.stage.GPU_MANIFEST,
                     SOURCE_SHA=cached.riken.base.V80_SHA, MODELS=('ice', 'gl'), MODEL_PINS=cached.MODEL_PINS,
                     BRIDGE_PROOF={'ref': source['ref'], 'sha256': source['result_sha256']})
        code.extend((shared['METRIC_BOOTSTRAP'], forward.installer(),
                    functions(HERE / 'npx_head_protection.py', ('rankings',)), getsource(cached.riken.read_lane),
                    functions(FRONTIER / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
                    functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
                    functions(HERE / 'v80_depth_forward.py', ('mounted_models', 'read_native')),
                    functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
                    *map(getsource, (forward.run_forward, make_shift, blind))))
        mounts, datasets, outputs = [panel['ref']], [shared['WHEEL'] + '/1', forward.ASSET], [SEAL, ORDERS]
        extra, entry, image = {'machine_shape': 'NvidiaTeslaT4'}, f'blind({panel!r})', forward.GPU_IMAGE
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Require the exact verified fresh blinded score seal')
        owner = grade_owner
        const.update(BLIND=f'{OWNER}/{SLUG}-blind/1', MOUNTED_REFERENCE=owner == 'jiyujia')
        mounts = [const['BLIND']]
        datasets = []
        if const['MOUNTED_REFERENCE']:
            mounts.append(panel['score'])
            rank_source = prior_ranks
        else:
            historical = json.loads((REFS / '075-e18096-v80-c41-recovery-score-2026-11-30.json').read_bytes())
            manifest = json.loads((REFS / '075-exp355-terminal-physical-2026-12-01.json').read_bytes())
            prior = manifest['grade']['result']['metrics']['e18096']['all']['stock']
            compact = cached.stage.panel.COMPACT
            if (historical['status'] != 'VERIFIED_SCORE' or manifest['status'] != 'VERIFIED_SCORE'
                    or historical['result']['stock_sha256'] != manifest['blind']['result']['stocks']['e18096']):
                raise ValueError('Independent public truth and exact earlier archived score must agree')
            const.update(CASES=panel['cases'], SCANS=panel['scans'], ARCHIVE_SEAL=cached.stage.ARCHIVE_SEAL,
                         COMPACT_NAME=proof.COMPACT_NAME, PUBLIC_PROOF={
                             'gpu': panel['gpu'], 'lane': panel['lane'], 'compact': compact,
                             'compact_pin': cached.stage.panel.PINS['compact'],
                             'truth_pin': historical['result']['truth_sha256'],
                             'original': dict(mrr25=prior['mrr25'],
                                              cutoffs=[prior['cutoffs'][str(k)]['count'] for k in (1, 5, 25)])})
            code.extend((shared['METRIC_BOOTSTRAP'],
                         'import numpy as np\nfrom functools import lru_cache\nfrom rdkit import Chem\n'
                         'from rdkit.Chem.Scaffolds import MurckoScaffold\n'
                         'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT=rdMolStandardize.TautomerEnumerator()',
                         functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                         functions(FRONTIER / 'e180_holdout/select.py', ('generic_mol', 'describe')),
                         *map(getsource, (read_public_acquisitions, e96_truth_digest, proof.peak_signature, proof.truth_row)),
                         'read_acquisitions = read_public_acquisitions',
                         getsource(proof.read_public_assignment).replace('roster_digest(by_alias, truth)', 'e96_truth_digest(truth)'),
                         functions(HERE / 'npx_head_protection.py', ('rankings',))))
            mounts.append(panel['ref'])
            datasets.extend((shared['WHEEL'] + '/1', compact))
            rank_source = public_ranks
        code.extend((functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(rank_source),
                     f'baseline_ranks = {rank_source.__name__}', getsource(grade)))
        outputs, extra = [RESULT], {}
        entry, image = f'grade({panel!r}, {blind_pin!r})', shared['IMAGE']
    slug = SLUG + '-' + role
    program = '\n\n'.join((*code, '\n'.join(f'{key}={value!r}' for key, value in const.items()), entry)) + '\n'
    compile(program, slug, 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=bool(extra), enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=image, **extra)
    return write_package(out, metadata, program.encode(), dict(stage=role, device='NvidiaTeslaT4' if extra else 'CPU',
                         outputs=outputs, label_rank_exported=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--blind-pin')
    cli.add_argument('--grade-owner', choices=('jiyujia', OWNER), default='jiyujia')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
