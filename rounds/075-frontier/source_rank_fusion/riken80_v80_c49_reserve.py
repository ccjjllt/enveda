"""Freeze and score a single same-formula input reserve before original C49 ranking."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

from pluskal_v80_acquisition_archive import write_package
from production_v80_c45_terminal import PARENT_SHA256
from real_trace_build import functions
import riken80_v80_archived_pooled_head as archive
import riken_v80_terminal_loss_map as truth_source
from riken_v80_vt_tail_detached_grade import inject
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
OWNER = split.OWNER
SLUG = 'enveda-075-riken80-v80-c49-reserve'
SEAL = 'riken80_c49_reserve_seal.json'
PLAN = 'riken80_c49_reserve_plan.json'
RESULT = 'riken80_c49_reserve_score.json'
ARMS = ('input_stock', 'same_score_reassign', 'c41_order', 'native_dual')
WIDTH, ORIGINAL_LIMIT, FROZEN_HEAD = 40, 25, 5
POLICY = (
    'Reconstruct the original C49 metric-identity fusion input. On observed no-APEX, weak-library queries, '
    'examine literal C41 top-25 donors excluded by the original C49 input, prior C45 output and final stock. '
    'Require original shared measured protonated requests and finite scores from both H1 workers. '
    'Exchange one common rear input slot, searching from 40 down to 26, for a donor of its neutral formula. '
    'All three proposal arms have identical feasible donors, position and width, including zero-action rows. '
    'Native dual minimizes the worse score rank; C41 order uses earlier precedence; same-score reassignment '
    'cyclically assigns the paired native scores within the same donor list before the same selection. '
    'The rank head is fixed. No outputs from C49 simulator rerank or downstream inference are changed here. '
    'Detached scoring measures input candidate membership rather than final MRR. No new model requests.'
)


def c49_reserve(stock, c45, early, merged, lane_scores, identify):
    if not isinstance(early, list) or len(early) > ORIGINAL_LIMIT:
        raise ValueError('Invalid original C41 ordering')
    if len(merged) != WIDTH:
        return 'stock_width', {}
    blocked = set(map(identify, stock + c45 + merged))
    seen, donors = set(), defaultdict(list)
    for rank, literal in enumerate(early, 1):
        key, composition = identify(literal), formula(literal)
        if key is None or key in blocked or key in seen or not composition:
            continue
        if not all(finite_score(lane.get(literal)) for lane in lane_scores):
            continue
        seen.add(key)
        donors[composition].append((rank, literal))
    if not donors:
        return 'no_finite_outside_c41', {}
    candidates = []
    for replacement in range(WIDTH, ORIGINAL_LIMIT, -1):
        candidates = donors.get(formula(merged[replacement - 1]), [])
        if len(candidates) >= 2:
            break
    if len(candidates) < 2:
        return 'no_shared_formula_choice', {}

    dual_ranks = []
    for scores in lane_scores:
        ranked = sorted(range(len(candidates)), key=lambda i: (-scores[candidates[i][1]], candidates[i][0]))
        dual_ranks.append({i: rank for rank, i in enumerate(ranked, 1)})

    def nominate(rotation):
        def priority(index):
            source_index = (index + rotation) % len(candidates)
            left, right = (ranks[source_index] for ranks in dual_ranks)
            return max(left, right), left + right, candidates[index][0]

        return min(range(len(candidates)), key=priority)

    picks = dict(same_score_reassign=nominate(1), c41_order=0, native_dual=nominate(0))
    return 'nominated', dict(slot=replacement,
                             donor_ranks={name: candidates[i][0] for name, i in picks.items()},
                             donors={name: candidates[i][1] for name, i in picks.items()},
                             pool=[rank for rank, _ in candidates])


def blind():
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    seal_path = file_for(inputs, CONFIG['archive'], 'pc_guard_blind_seal.json')
    gpu = json.loads(checked(seal_path.with_name('pc_guard_gpu_archive.json'), CONFIG['gpu']))
    hashes = {**CONFIG['native_pins'], **gpu['hashes']}
    raw = checked(seal_path.with_name(EARLY), hashes[EARLY])
    verification = json.loads(checked(seal_path.with_name(E004), hashes[E004]))
    if (verification['hashes'].get(EARLY) != hashes[EARLY]
            or any(verification['stages'].get(model) != json.loads(checked(
                seal_path.parent / f'{model}_work/{model}_out.json.meta.json',
                CONFIG['native_pins'][f'{model}_work/{model}_out.json.meta.json'])) for model in MODELS)):
        raise ValueError('The original C41 and H1 sources do not bind the original C49 input')
    stock, early, scans, protected, lanes, _ = load_panel(dict(CONFIG, early=EARLY, early_pin=hashes[EARLY]))
    e004 = json.loads(raw)
    if any(e004[key].keys() != stock.keys() for key in ('prefusion', 'engine2', 'pubchem')):
        raise ValueError('Unexpected original C49 input rosters')
    c45 = original_slates(checked(seal_path.with_name('baseline_submission.csv'), C45_SHA))
    before = original_slates(checked(seal_path.with_name('submission_pre_apex_extlib.csv'), APEX_BEFORE_SHA))
    after = original_slates(checked(seal_path.with_name('pc_guard_post_apex.csv'), APEX_AFTER_SHA))
    apex = json.loads(checked(seal_path.with_name('pc_guard_apex_provenance.json'),
                              hashes['pc_guard_apex_provenance.json']))
    if (not (stock.keys() == c45.keys() == before.keys() == after.keys())
            or apex['verified_both_sources'] is not True or not apex['observed'].keys() <= stock.keys()
            or any(flag is not (before[mid][0] != after[mid][0]) for mid, flag in apex['observed'].items())
            or apex['original_audit']['promoted'] != sum(apex['observed'].values())):
        raise ValueError('Observed APEX does not agree with the actual stage transition')

    identify = identity_function()
    rows, reasons = {}, Counter()
    for mid, terminal in sorted(stock.items()):
        first = [literal for literal in e004['prefusion'][mid] if literal and literal != 'CCO']
        second = e004['engine2'][mid].get('smiles', [])
        merged, scores, _ = metric_fusion(first, second, identify, alpha=.6, offset=3., limit=WIDTH)
        pair = [lanes[model] for model in MODELS]
        measured = [scan for _, scan in scans[mid]]
        reason, decision = 'protected', {}
        if not protected[mid]:
            if apex['observed'].get(mid) is not False:
                raise ValueError('The weak original library gate omitted observed APEX evidence')
            if (first and second and measured and all(scan['adduct'] == '[M+H]+' for scan in measured)
                    and all(lane[0].get(mid, {}).get('spectra') == measured for lane in pair)):
                reason, decision = c49_reserve(terminal, c45[mid], early[mid], merged,
                                               [lane[1].get(mid, {}) for lane in pair], identify)
            else:
                reason = 'no_exact_shared_h1'
        if len(merged) != len(scores) or len(set(map(identify, merged))) != len(merged):
            raise ValueError('Original C49 identity fusion cannot be represented exactly')
        rows[mid] = dict(input_stock=merged, rrf=scores, stock=terminal, c41=early[mid], c45=c45[mid],
                         reason=reason, selection=decision)
        reasons[reason] += 1

    pin = emit(out / PLAN, rows)
    counts = dict(sorted(reasons.items()))
    usable = [row for row in rows.values() if row['selection']]
    seal = dict(status='sealed', cases=len(rows), scans=CONFIG['scans'], config=CONFIG,
                policy=POLICY, width=WIDTH, retained_head=FROZEN_HEAD, counts=counts, plan_sha256=pin,
                early_sha256=hashes[EARLY], no_labels=True, new_model_requests=0, competition_submission=False,
                choices_vary_native_vs_c41=sum(row['selection']['donors']['native_dual'] !=
                                              row['selection']['donors']['c41_order'] for row in usable),
                choices_vary_native_vs_reassigned=sum(row['selection']['donors']['native_dual'] !=
                                                     row['selection']['donors']['same_score_reassign'] for row in usable))
    seal_pin = emit(out / SEAL, seal)
    print(json.dumps(dict(seal_sha256=seal_pin, report=seal), allow_nan=False), flush=True)


def stage_arms(case, identify):
    base = case['input_stock']
    arms = dict.fromkeys(ARMS, base)
    selection = case['selection']
    if selection:
        slot = selection['slot'] - 1
        if (len(base) != WIDTH or not ORIGINAL_LIMIT <= slot < WIDTH
                or set(selection['donors']) != set(ARMS) - {'input_stock'}):
            raise ValueError('The frozen reserve did not preserve the original position budget')
        block = set(map(identify, base + case['c45'] + case['stock']))
        for name, literal in selection['donors'].items():
            rank = selection['donor_ranks'][name]
            if (not 1 <= rank <= len(case['c41']) or case['c41'][rank - 1] != literal
                    or identify(literal) is None or identify(literal) in block
                    or formula(literal) != formula(base[slot])):
                raise ValueError('The selected donor did not retain its blinded evidence and formula')
            arms[name] = base[:slot] + [literal] + base[slot + 1:]
    return arms


def grade(pin, truth_code, truth_pin):
    sealed_path = file_for(inputs, BLIND_REF, SEAL)
    sealed = json.loads(checked(sealed_path, pin))
    plan = json.loads(checked(sealed_path.with_name(PLAN), sealed['plan_sha256']))
    if ((sealed['status'], sealed['policy'], sealed['cases'], sealed['scans'], sealed['config'],
         sealed['width'], sealed['retained_head'], sealed['no_labels'], sealed['competition_submission']) !=
            ('sealed', POLICY, CONFIG['cases'], CONFIG['scans'], CONFIG, WIDTH, FROZEN_HEAD, True, False)
            or len(plan) != sealed['cases'] or dict(Counter(row['reason'] for row in plan.values())) != sealed['counts']):
        raise ValueError('Unexpected blind candidate plan before accessing independent truth')

    rows = {}

    def capture_truth(mid, scaffold, final_rank, reconstructed, rank_at, identify):
        if mid in rows or mid not in plan:
            raise ValueError('The detached truth roster differs from the candidate plan')
        case = plan[mid]
        original = rank_at(list(map(identify, case['stock'])))
        if original != final_rank:
            raise ValueError('The independently verified original final rank did not reproduce')
        arms = stage_arms(case, identify)
        rows[mid] = dict(stock_rank=original, selected=bool(case['selection']),
                         matched={name: bool(rank_at(list(map(identify, slate)))) for name, slate in arms.items()})

    with TemporaryDirectory(prefix='riken-c49-reserve-truth-') as directory:
        scratch = Path(directory)
        context = dict(replay_out=scratch, capture_truth=capture_truth)
        exec(compile(truth_code, 'riken_truth_replay.py', 'exec'), context)
        if sha256((scratch / TRUTH_RESULT).read_bytes()).hexdigest() != truth_pin or rows.keys() != plan.keys():
            raise ValueError('The independently verified truth replay did not reproduce exactly')

    def table(cohort):
        arms = {}
        for name in ARMS:
            current = [row['matched'][name] for row in cohort]
            baseline = [row['matched']['input_stock'] for row in cohort]
            arms[name] = dict(hits=sum(current), gained=sum(a and not b for a, b in zip(current, baseline, strict=True)),
                              lost=sum(b and not a for a, b in zip(current, baseline, strict=True)))
        return dict(cases=len(cohort), arms=arms)

    groups = {'all': list(rows.values()), 'selected': [row for row in rows.values() if row['selected']],
              'stock_miss': [row for row in rows.values() if not row['stock_rank']]}
    report = dict(status='scored', cases=len(rows), scope='C49 input membership only', policy=POLICY,
                  plan_sha256=sealed['plan_sha256'], blind_seal_sha256=pin, truth_sha256=truth_pin,
                  reachability={name: table(group) for name, group in groups.items()},
                  no_individual_rows=True, new_model_requests=0, competition_submission=False)
    digest = emit(out / RESULT, report)
    print(json.dumps(dict(result_sha256=digest, report=report), allow_nan=False), flush=True)


def metric_source(author):
    raw = author.read_bytes()
    if sha256(raw).hexdigest() != PARENT_SHA256:
        raise ValueError('The exact public author notebook is required')
    cell = ''.join(json.loads(raw)['cells'][4]['source'])
    payload, = (node.value for node in ast.parse(cell).body if isinstance(node, ast.Assign)
                and getattr(node.targets[0], 'id', None) == 'FROZEN_B64')
    inner = json.loads(base64.b64decode(ast.literal_eval(payload), validate=True))
    source = ''.join(inner['cells'][49]['source'])
    function, = (node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
                 and node.name == 'metric_fusion')
    return ast.get_source_segment(source, function)


def truth_emitter(loss):
    with TemporaryDirectory(prefix='riken-c49-replay-code-') as directory:
        path = Path(directory) / 'replay'
        package = truth_source.build(path)
        source = (path / 'run.py').read_text()
        metadata = json.loads((path / 'kernel-metadata.json').read_bytes())
    if (package['ref'], package['runtime_sha256'], package['metadata_sha256']) != (
            loss['ref'], loss['runtime_sha256'], loss['metadata_sha256']):
        raise ValueError('Exact detached truth reproduction code is required')
    marker = "        if (ranks['stage12'], ranks['final']) != (early_rank, final_rank):\n"
    assertion = "            raise ValueError('Detached endpoint ranks did not reproduce exactly')\n"
    code = inject(source, (('out=Path("/kaggle/working")', 'out=replay_out'),
                           (marker + assertion, marker + assertion +
                            '        capture_truth(mid, scaffold, final_rank, mid in fallback, rank_at, identify)\n')))
    compile(code, 'riken_truth_replay.py', 'exec')
    return code, metadata


def build(stage, out, author=None, blind_pin=None):
    raw = split.frozen_inputs()['riken80']
    cfg = {key: val for key, val in raw.items() if key not in ('grade', 'early', 'early_pin')}
    loss = json.loads((split.REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
    common = run_path(str(split.FRONTIER / 'virtual_np/build.py'))
    if (loss['status'], loss['kernel_status'], loss['result']['archive_ref'], loss['result']['query_sha256']) != (
            'VERIFIED_RETROSPECTIVE', 'COMPLETE', cfg['archive'], cfg['query']):
        raise ValueError('The exact original RIKEN source and independent rank receipt are required')
    constants = {key: globals()[key] for key in ('SEAL', 'PLAN', 'RESULT', 'ARMS', 'POLICY', 'WIDTH',
                                                'ORIGINAL_LIMIT', 'FROZEN_HEAD')}
    constants.update(CONFIG=cfg, EARLY=archive.EARLY, E004=archive.E004, MODELS=split.forward.MODELS)
    prelude = ('import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
               'from math import isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    helpers = [functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked'))]
    if stage == 'blind':
        if author is None:
            raise ValueError('Pass the exact public notebook with --author for the frozen original C49 merge')
        pins = loss['result']['stage_hashes']
        constants.update(C45_SHA=pins['c45'], APEX_BEFORE_SHA=pins['pre_apex'], APEX_AFTER_SHA=pins['post_apex'])
        helpers.extend((functions(HERE / 'sim_pair_real_blind.py', ('original_slates',)),
                        functions(split.FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest',)),
                        functions(split.FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                        functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans', 'payload_file', 'formula')),
                        functions(HERE / 'v80_depth_apply.py', ('finite_score',)), metric_source(author),
                        *map(getsource, (split.native.read_lane, split.load_panel, archive.emit, c49_reserve, blind))))
        slug, filenames, entry = SLUG, [SEAL, PLAN], 'blind()'
        mounts, competitions = [cfg['archive'], cfg['bridge']], []
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Pass the received blind aggregate SHA-256 with --blind-pin')
        code, metadata = truth_emitter(loss)
        constants.update(BLIND_REF=f'{OWNER}/{SLUG}/1', TRUTH_RESULT=truth_source.RESULT)
        helpers.extend((functions(HERE / 'e18096_v80_c41_physical_head.py', ('formula',)),
                        *map(getsource, (archive.emit, stage_arms, grade))))
        slug, filenames = SLUG + '-score', [RESULT]
        mounts = [constants['BLIND_REF'], *metadata['kernel_sources']]
        competitions = metadata['competition_sources']
        entry = f'grade({blind_pin!r}, {code!r}, {loss["result_sha256"]!r})'

    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key}={val!r}' for key, val in constants.items()), *helpers, entry)) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competitions,
                    kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, metadata, runtime.encode(), dict(outputs=filenames, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--author', type=Path)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
