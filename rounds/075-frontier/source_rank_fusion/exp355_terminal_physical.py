"""Replay Exp355 terminal full-list ICEBERG and GLACIER ranking on sealed scans."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e18096_v80_c41_physical_head as native
import e18096_v80_native_stage_grade as stage
import riken_pc_dual_margin_replay as riken
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from v80_depth_forward import MODEL_PINS


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-exp355-terminal-physical'
SEAL = 'exp355_terminal_physical_seal.json'
PLAN = 'exp355_terminal_physical_orders.json'
RESULT = 'exp355_terminal_physical_grade.json'
ARMS = ('stock', 'author_cached', 'complete_dual', 'complete_top5', 'complete_ice', 'complete_gl', 'complete_inverted')
POLICY = (
    'For the frozen original terminal top 25, Exp355 fuses reciprocal rank with within-formula sample-z of '
    'each forward score, using weights 0.5 and 0.5 and minimum coverage two in at least one lane. '
    'Use exact matching native requests and scores. The author-cached arm uses original missing-score behavior. '
    'The complete-dual arm requires finite both-model coverage of every member in each formula group. '
    'Top-five, single-model and sign-inverted controls use only those fully covered groups. Candidate '
    'membership and original formula slots are fixed. Frozen permutations are scored in a separate job.'
)


def wrappers(folder):
    selected = {'ice': ('ice_candidates',), 'gl': ('_z', '_getter', '_clean', 'rerank_multi')}
    result, sources = [], {}
    for kind, (_, name, hashes) in MODEL_PINS.items():
        path = folder / name
        if sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f'Expected the exact Exp355 helper file {name}')
        sources[kind] = dict(ref=f'ahmedberatozer/casmi26-{"iceberg" if kind == "ice" else "glacier"}/1',
                             file=name, sha256=hashes[name])
        body = path.read_text()
        nodes = {node.name: ast.get_source_segment(body, node) for node in ast.parse(body).body
                 if isinstance(node, ast.FunctionDef)}
        result.extend(nodes[name] for name in selected[kind])
    return result, sources


def panel_pins():
    e96, _, _ = stage.verified_inputs(False)
    e96_input = json.loads((stage.REFERENCES / '075-e18096-v80-source-held-2026-11-30.json').read_bytes())
    e96_score = json.loads((stage.REFERENCES / '075-e18096-v80-native-stage-score-2026-11-30.json').read_bytes())['stages']['grade']
    r80 = json.loads((stage.REFERENCES / '075-riken-pc-guard-v80-archive-2026-11-29.json').read_bytes())
    r80_lanes = json.loads((stage.REFERENCES / '075-riken-pc-dual-margin-2026-11-29.json').read_bytes())
    if (e96_score['status'] != 'VERIFIED' or e96_score['result']['archive'] != e96
            or r80['status'] != 'SCORED' or r80_lanes['status'] != 'VERIFIED'
            or r80_lanes['prediction']['gpu_archive_sha256'] != r80['result']['gpu_archive_sha256']
            or r80['blind_seal']['new_model_requests'] or r80['result']['blind_ref'] != r80['gpu_ref']):
        raise ValueError('The previously verified stage and independent score receipts must agree')
    lane_names = [f'{kind}_work/{kind}{suffix}' for kind in ('ice', 'gl')
                  for suffix in ('_in.json', '_out.json', '_out.json.meta.json')]
    return {
        'e18096': dict(cases=stage.CASES, scans=stage.SCANS, ref=e96['ref'], seal=e96['seal_sha256'],
                       gpu=e96['gpu_archive_sha256'], bridge=e96_input['stages']['bridge']['ref'],
                       bridge_pin=e96['bridge_sha256'], query=e96['query_sha256'],
                       lane={name: e96['stage_files'][name] for name in lane_names},
                       score=e96_score['ref'], score_pin=e96_score['result_sha256'],
                       score_name=stage.RESULT, rank_name=stage.ROWS, rank_column='terminal',
                       rank_pin=e96_score['result']['rows_sha256']),
        'riken80': dict(cases=riken.CASES, scans=riken.SCANS, ref=r80['gpu_ref'], seal=r80['blind_seal_sha256'],
                        gpu=r80['result']['gpu_archive_sha256'], bridge=riken.BRIDGE_REF,
                        bridge_pin=r80['bridge_sha256'], query=r80['query_sha256'],
                        lane={name: pin for item in r80_lanes['prediction']['lane_artifacts'].values()
                              for name, pin in item['hashes'].items()},
                        score=r80['grade_ref'], score_pin=r80['result_sha256'], score_name=riken.PRIOR_RESULT,
                        rank_name=riken.PRIOR_ROWS, rank_column='stock', rank_pin=r80['result']['rows_sha256']),
    }


def write_json(path, result):
    content = (json.dumps(result, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
    path.write_bytes(content)
    return sha256(content).hexdigest()


def archived(panel):
    path = mounted(inputs, panel['ref'], ARCHIVE_SEAL)
    verified = json.loads(checked(path, panel['seal']).read_bytes())
    gpu = json.loads(checked(path.with_name(GPU_MANIFEST), panel['gpu']).read_bytes())
    proof_path = mounted(inputs, panel['bridge'], BRIDGE_SEAL)
    proof = json.loads(checked(proof_path, panel['bridge_pin']).read_bytes())
    fields = ('status', 'cases', 'scans', 'query_sha256')
    if (any(tuple(doc[key] for key in fields) != ('sealed', panel['cases'], panel['scans'], panel['query'])
            for doc in (verified, gpu)) or verified['gpu_archive_sha256'] != panel['gpu']
            or not verified['stock_last'] or verified['new_model_requests']
            or gpu['source_sha256'] != SOURCE_SHA or 'Tesla T4' not in gpu['device']
            or verified['bridge_sha256'] != panel['bridge_pin'] or proof['status'] != 'BRIDGED'
            or proof['output_sha256']['test.parquet'] != panel['query']):
        raise ValueError('Frozen stock, native CUDA evidence or measured query differs')
    stock = rankings(checked(path.with_name('koushik_stock.csv'), gpu['hashes']['koushik_stock.csv']).read_bytes())
    observed = bridge_scans(proof_path, proof)
    lanes = {name: read_lane(path.parent, name, stock) for name in MODELS}
    if (observed.keys() != stock.keys() or len(stock) != panel['cases']
            or sum(map(len, observed.values())) != panel['scans']
            or {name: pin for lane in lanes.values() for name, pin in lane[2]['hashes'].items()} != panel['lane']):
        raise ValueError('The measured roster or original physical request hash changed')
    return stock, observed, lanes, gpu['hashes']['koushik_stock.csv']


def replay_panel(panel):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    stock, observed, lanes, stock_pin = archived(panel)
    choices, coverage = {}, Counter()
    identify = identity_function()
    for mid, slate in sorted(stock.items()):
        identities = list(map(identify, slate))
        if not 1 <= len(slate) <= 25 or None in identities or len(set(identities)) != len(slate):
            raise ValueError('Expected unique competition identities in fixed stock')
        formulas = [CalcMolFormula(mol) if (mol := Chem.MolFromSmiles(smi)) is not None else '' for smi in slate]
        candidates = set(ice_candidates(slate, formulas, top_n=25))
        group_counts = Counter(formulas)
        groups = {f: [smi for smi, label in zip(slate, formulas, strict=True) if label == f]
                  for f, count in group_counts.items() if count >= 2}
        events = [scan for _, scan in observed[mid]]
        if set().union(*(set(group) for group in groups.values())) != candidates:
            raise ValueError('Exp355 candidate enumeration changed formula eligibility')
        exact = all(lanes[m][0].get(mid, {}).get('spectra') == events for m in MODELS)
        scores = [{smi: value for smi, value in lanes[m][1].get(mid, {}).items() if smi in candidates}
                  if exact else {} for m in MODELS]
        common = scores[0].keys() & scores[1].keys()
        complete = {s for group in groups.values() if set(group) <= common for s in group}
        both = [{s: lane[s] for s in complete} for lane in scores]
        inverse = [{s: -value for s, value in lane.items()} for lane in both]
        baseline = [1. / i for i in range(1, len(slate) + 1)]
        proposals = {'stock': list(range(len(slate)))}
        for arm, lane, top in (('author_cached', scores, 25), ('complete_dual', both, 25),
                               ('complete_top5', both, 5), ('complete_ice', [both[0], {}], 25),
                               ('complete_gl', [{}, both[1]], 25), ('complete_inverted', inverse, 25)):
            order = rerank_multi(slate, None, baseline, formulas, lane, [.5, .5], top_n=top, min_covered=2)
            if sorted(order) != proposals['stock'] or any(formulas[i] != formulas[j] for i, j in enumerate(order)):
                raise ValueError('The published rule did not maintain exact formula slots and candidate membership')
            proposals[arm] = order
            coverage[f'{arm}_changed'] += order != proposals['stock']
            coverage[f'{arm}_head'] += order[0] != 0
        choices[mid] = dict(arms=proposals, full_groups=bool(complete), weighted_candidates=len(candidates),
                            common_candidates=len(common), complete_candidates=len(complete))
        coverage.update(exact_requests=exact, rows_with_repeated_formula=bool(groups), rows_with_complete_groups=bool(complete),
                        candidates=len(candidates), candidates_ice=len(scores[0]), candidates_gl=len(scores[1]),
                        candidates_dual=len(common), candidates_complete_dual=len(complete),
                        repeated_groups=len(groups), complete_groups=sum(set(group) <= common for group in groups.values()),
                        requests_for_missing_candidates=len(candidates - common),
                        missing_candidate_spectra=len(candidates - common) * len(events))
    return choices, dict(coverage), stock_pin


def blind(panels):
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the exact competition chemistry runtime')
    RDLogger.DisableLog('rdApp.*')
    frozen, coverage, stocks = {}, {}, {}
    for name, panel in panels.items():
        frozen[name], coverage[name], stocks[name] = replay_panel(panel)
    plan = write_json(out / PLAN, frozen)
    report = dict(status='sealed', policy=POLICY, stocks=stocks, coverage=coverage, plan_sha256=plan,
                  sources=HELPERS, panels=panels, labels_mounted=False, competition_submission=False,
                  new_model_requests=0, runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(seal_sha256=write_json(out / SEAL, report), **report)), flush=True)


def grade(panels, blind_pin):
    seal_path = mounted(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(seal_path, blind_pin).read_bytes())
    if ((seal['status'], seal['policy'], seal['panels'], seal['labels_mounted'], seal['competition_submission'],
         seal['new_model_requests']) != ('sealed', POLICY, panels, False, False, 0)):
        raise ValueError('Unexpected blinded intervention')
    decisions = json.loads(checked(seal_path.with_name(PLAN), seal['plan_sha256']).read_bytes())
    metrics = {}
    for name, panel in panels.items():
        grade_path = mounted(inputs, panel['score'], panel['score_name'])
        reference = json.loads(checked(grade_path, panel['score_pin']).read_bytes())
        if reference['status'] != 'scored' or reference['rows_sha256'] != panel['rank_pin']:
            raise ValueError('The earlier independent score proof changed')
        if name == 'e18096':
            prior = reference['archive']
            if (prior['ref'], prior['seal_sha256'], prior['gpu_archive_sha256'], prior['stage_files']['koushik_stock.csv']) != (
                    panel['ref'], panel['seal'], panel['gpu'], seal['stocks'][name]):
                raise ValueError('The independent E18096 stock ranking does not bind the frozen archive')
        elif (reference['blind_ref'], reference['blind_seal_sha256'], reference['gpu_archive_sha256']) != (
                panel['ref'], panel['seal'], panel['gpu']):
            raise ValueError('The independent RIKEN rank proof does not bind the frozen archive')
        with checked(grade_path.with_name(panel['rank_name']), panel['rank_pin']).open(newline='') as handle:
            previous = list(csv.DictReader(handle))
        if (len(previous) != panel['cases'] or len(decisions[name]) != panel['cases']
                or {row['molecule_id'] for row in previous} != decisions[name].keys()):
            raise ValueError('The scored and blind populations differ')
        cohorts = defaultdict(list)
        for row in previous:
            mid, rank = row['molecule_id'], int(row[panel['rank_column']])
            frozen = decisions[name][mid]
            arms = frozen['arms']
            original = list(range(len(arms['stock'])))
            if arms['stock'] != original or any(sorted(order) != original for order in arms.values()) or not 0 <= rank <= len(original):
                raise ValueError('The frozen controls altered candidate membership')
            result = dict(molecule_id=mid, scaffold=row.get('scaffold', mid),
                          **{arm: order.index(rank - 1) + 1 if rank else 0 for arm, order in arms.items()})
            cohorts['all'].append(result)
            if frozen['full_groups']:
                cohorts['complete_group'].append(result)
            if row.get('scaffold_disjoint') == 'True':
                cohorts['prior_strict_scaffold'].append(result)
        metrics[name] = {}
        for cohort, results in cohorts.items():
            metrics[name][cohort] = {arm: summary(results, arm, 'stock') for arm in ARMS}
            for report in metrics[name][cohort].values():
                if name == 'e18096':
                    report['paired_query_ci95'] = report.pop('paired_scaffold_ci95')
                for values in report['cutoffs'].values():
                    values.update(gained=len(values['gained']), lost=len(values['lost']))
    report = dict(status='scored', policy=POLICY, blind_sha256=blind_pin, metrics=metrics, coverage=seal['coverage'],
                  provenance_scope={'e18096': 'official identity holdout; former two-panel scaffold status where available',
                                    'riken80': 'policy-development scaffold isolation; official train contains these spectra'},
                  interval_units={'e18096': 'queries; original grade exports scaffold isolation flags only',
                                  'riken80': 'prior independent exact scaffold groups'}, competition_submission=False,
                  new_model_requests=0, runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(result_sha256=write_json(out / RESULT, report), **report)), flush=True)


def build(role, out, helpers=None, blind_pin=None):
    pins = panel_pins()
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('SEAL', 'PLAN', 'RESULT', 'ARMS', 'POLICY')}
    sets = []
    code = ['import csv,json,math,subprocess,sys\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
            'from io import StringIO\nfrom math import isfinite\n'
            'from pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")',
            functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')), getsource(write_json)]
    if role == 'blind':
        algorithm, binding = wrappers(helpers)
        constants.update(ARCHIVE_SEAL=stage.ARCHIVE_SEAL, GPU_MANIFEST=stage.GPU_MANIFEST,
                         BRIDGE_SEAL=riken.base.BRIDGE_SEAL, SOURCE_SHA=riken.base.V80_SHA,
                         MODELS=('ice', 'gl'), HELPERS=binding)
        code.extend([common['METRIC_BOOTSTRAP'], *algorithm, getsource(native.bridge_scans), getsource(native.payload_file),
                     getsource(riken.read_lane), functions(HERE / 'npx_head_protection.py', ('rankings',)),
                     functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                     *map(getsource, (archived, replay_panel, blind))])
        mounts = [panel[field] for panel in pins.values() for field in ('ref', 'bridge')]
        sets = [common['WHEEL'] + '/1']
        outputs, entry = [SEAL, PLAN], f'blind({pins!r})'
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Require the exact terminal-verified prior blind seal')
        constants.update(BLIND_REF=f'{OWNER}/{SLUG}-blind/1')
        code.extend((functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(grade)))
        mounts = [constants['BLIND_REF'], *(panel['score'] for panel in pins.values())]
        outputs, entry = [RESULT], f'grade({pins!r}, {blind_pin!r})'
    slug = SLUG + '-' + role
    text = '\n\n'.join((*code, '\n'.join(f'{key}={value!r}' for key, value in constants.items()), entry)) + '\n'
    compile(text, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=sets, docker_image=common['IMAGE'])
    return write_package(out, metadata, text.encode(), dict(stage=role, device='CPU', outputs=outputs))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--helpers', type=Path)
    cli.add_argument('--blind-pin')
    args = cli.parse_args()
    print(json.dumps(build(**vars(args)), allow_nan=False))
