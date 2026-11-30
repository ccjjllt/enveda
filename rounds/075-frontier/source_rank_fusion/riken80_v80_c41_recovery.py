"""Transfer the frozen E180121 C41 recovery rule to the exact RIKEN80 archive."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from e180121_v80_c41_recovery import ARMS, COMPARISONS, STRATA, assess, common_decision, make_orders
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import riken80_v80_archived_pooled_head as h1
import riken80_v80_c49_reserve as detached
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
OWNER = split.OWNER
SLUG = 'enveda-075-riken80-v80-c41-recovery'
SEAL = 'riken80_v80_c41_recovery_seal.json'
PLAN = 'riken80_v80_c41_recovery_plan.json'
RESULT = 'riken80_v80_c41_recovery_score.json'
POLICY = (
    'Apply the unchanged E180121 C41 intervention to the reference-source-held RIKEN80. '
    'Retain the exact strict H1 decisions, which made no swaps in the previous RIKEN80 replay. '
    'Only consider an original C41 first identity at terminal ranks 6–25, at rank 2–5 with a '
    'different known formula, or absent. Keep original APEX and strong-library protections. '
    'Abstain on an incomplete applied route and require the same complete ordered, compatible native '
    'energy acquisitions in both original workers. Keep the frozen dual-model 5% q90–q10 margin, '
    'top-two and within-query paired score rotation rules. No fitting or new model requests.'
)


def read_sources(archive):
    root = file_for(inputs, CONFIG['archive'], 'pc_guard_blind_seal.json').parent
    source = json.loads(checked(root / 'pc_guard_gpu_archive.json', CONFIG['gpu']))
    pins = source['hashes']
    if (pins[EARLY], pins[E004]) != (H1['early_pin'], H1['verification_pin']):
        raise ValueError('Original RIKEN C41 and strict H1 stages no longer bind')
    receipt = json.loads(checked(root / E004, H1['verification_pin']))
    if (receipt['hashes'].get(EARLY) != H1['early_pin'] or any(
            receipt['stages'].get(model) != json.loads(checked(root / name, CONFIG['native_pins'][name]))
            for model in MODELS for name in (f'{model}_work/{model}_out.json.meta.json',))):
        raise ValueError('Original E004 and native stage metadata differ')
    h1_path = file_for(inputs, H1['ref'], H1_SEAL)
    sealed = json.loads(checked(h1_path, H1['pin']))
    slots = json.loads(checked(h1_path.with_name(H1_PLAN), H1['plan_pin']))
    if ((sealed['status'], sealed['input'], sealed['plan_sha256'], sealed['reasons'], sealed['no_labels'])
            != ('sealed', CONFIG, H1['plan_pin'], H1['reasons'], True)
            or len(slots) != CONFIG['cases'] or any(row['slot'] for row in slots.values())
            or dict(Counter(row['reason'] for row in slots.values())) != H1['reasons']):
        raise ValueError('Previous strict H1 must independently verify zero RIKEN80 swaps')
    if archive:
        return root, source, slots
    stock = original_slates(checked(root / 'koushik_stock.csv', CONFIG['stock_pin']))
    early = {mid: row['pc'] for mid, row in json.loads(checked(root / EARLY, H1['early_pin']))['pubchem'].items()}
    return stock, early, slots


def challenge(stock, early, identify):
    terminal = [identify(literal) for literal in stock]
    c41 = list(dict.fromkeys(identity for literal in early if (identity := identify(literal)) is not None))
    candidate = identify(early[0]) if early else None
    eligible_identity = len(set(terminal)) == len(terminal) and None not in terminal and candidate is not None
    slot, stratum = None, 'same_missing_or_local'
    if eligible_identity:
        slot = terminal.index(candidate) if candidate in terminal else None
        if slot is None:
            stratum = 'absent'
        elif slot >= 5:
            stratum = 'terminal_6_25'
        elif slot > 0:
            first, other = formula(stock[0]), formula(stock[slot])
            if first and other and first != other:
                stratum = 'different_formula_top5'
        if not c41 or c41[0] != candidate:
            raise ValueError('Original C41 head identity changed')
    return terminal, c41, slot, stratum


def blind():
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    root, source, h1_slots = read_sources(True)
    stock, early, scans, protected, lanes, _ = load_panel(dict(CONFIG, early=EARLY, early_pin=H1['early_pin']))
    actions = json.loads(checked(root / 'pc_guard_blind_actions.json',
                                 source['hashes']['pc_guard_blind_actions.json']))
    status = source['stage_status']
    if (not stock.keys() == early.keys() == actions.keys() == h1_slots.keys()
            or status['npx'] not in ('applied', 'gate failed: original bytes kept')
            or status['e180x'] != 'applied'
            or any(h1_slots[mid]['size'] != len(slate) for mid, slate in stock.items())):
        raise ValueError('The original RIKEN80 route or roster has changed')

    identify, plan, counts = identity_function(), {}, defaultdict(Counter)
    for mid, order in sorted(stock.items()):
        _, _, slot, stratum = challenge(order, early[mid], identify)
        guarded = (stratum in STRATA and not protected[mid]
                   and (status['npx'] != 'applied' or actions[mid]['complete_stages'] is True))
        measured = [scan for _, scan in scans[mid]]
        selected = selected_scans(scans[mid]) if guarded else []
        exact = bool(selected and selected == scans[mid] and all(
            lanes[model][0].get(mid, {}).get('spectra') == measured for model in MODELS))
        support, real, shuffled = None, False, False
        if exact:
            literal = early[mid][0] if slot is None else order[slot]
            ice, glacier = (lanes[model][1].get(mid, {}) for model in MODELS)
            support, real, shuffled = common_decision(mid, order[0], literal, ice, glacier)
        plan[mid] = dict(stratum=stratum, guarded=guarded, exact=exact, common=support, real=real, shuffled=shuffled)
        counts[stratum].update(cases=1, guarded=guarded, exact=exact, scoreable=support is not None,
                               real=real, shuffled=shuffled)
    if sum(case['exact'] for case in plan.values()) > 8 or sum(protected.values()) != 40:
        raise ValueError('The verified RIKEN80 strict acquisition and protection envelope changed')
    report = dict(status='sealed', policy=POLICY, cases=len(plan), scans=CONFIG['scans'], archive=CONFIG['archive'],
                  h1=H1, plan_sha256=emit(out / PLAN, plan), counts={name: dict(group) for name, group in counts.items()},
                  no_labels=True, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(aggregate_sha256=emit(out / SEAL, report), **report), allow_nan=False), flush=True)


def grade(blind_pin, truth_code, truth_pin):
    path = file_for(inputs, BLIND_REF, SEAL)
    sealed = json.loads(checked(path, blind_pin))
    plan = json.loads(checked(path.with_name(PLAN), sealed['plan_sha256']))
    stock, early, _ = read_sources(False)
    if ((sealed['status'], sealed['policy'], sealed['cases'], sealed['scans'], sealed['archive'], sealed['h1'],
         sealed['no_labels'], sealed['competition_submission'], sealed['new_model_requests']) != (
            'sealed', POLICY, CONFIG['cases'], CONFIG['scans'], CONFIG['archive'], H1, True, False, 0)
            or not stock.keys() == early.keys() == plan.keys()):
        raise ValueError('Expected one exact blind and independent RIKEN80 endpoint roster')

    rows, counts = {}, defaultdict(Counter)

    def capture_truth(mid, scaffold, final_rank, reconstructed, rank_at, identify):
        if mid in rows or mid not in plan:
            raise ValueError('The detached truth roster differs from the blind plan')
        choice = plan[mid]
        terminal, c41, _, stratum = challenge(stock[mid], early[mid], identify)
        if (stratum != choice['stratum'] or choice['guarded'] and stratum not in STRATA
                or choice['exact'] and not choice['guarded'] or choice['common'] is not None and not choice['exact']
                or (choice['real'] or choice['shuffled']) and not choice['common'] or rank_at(terminal) != final_rank):
            raise ValueError('Frozen C41 candidate and original truth rank did not reproduce')
        arms = make_orders(terminal, c41, 0, stratum, choice['exact'], choice['real'], choice['shuffled'])
        if any(len(arms[name]) != len(terminal) for name in ARMS if name != 'raw_c41'):
            raise ValueError('A treatment changed the original terminal ranking budget')
        counts[stratum].update(cases=1, guarded=choice['guarded'], exact=choice['exact'],
                               scoreable=choice['common'] is not None, real=choice['real'], shuffled=choice['shuffled'])
        rows[mid] = dict(molecule_id=mid, scaffold=scaffold, **{name: rank_at(slate) for name, slate in arms.items()},
                         changed={pair: arms[pair[0]] != arms[pair[1]] for pair in COMPARISONS},
                         c41_head_true=bool(c41 and rank_at(c41[:1])), stratum=stratum, guarded=choice['guarded'],
                         exact=choice['exact'], scoreable=choice['common'] is not None)

    with TemporaryDirectory(prefix='riken-c41-recovery-truth-') as directory:
        scratch = Path(directory)
        context = dict(replay_out=scratch, capture_truth=capture_truth)
        exec(compile(truth_code, 'riken_truth_replay.py', 'exec'), context)
        if sha256((scratch / TRUTH_RESULT).read_bytes()).hexdigest() != truth_pin or rows.keys() != plan.keys():
            raise ValueError('The independently verified truth replay did not reproduce exactly')
    if {name: dict(group) for name, group in counts.items()} != sealed['counts']:
        raise ValueError('The graded stratum counts did not reproduce the blind seal')
    panels = {'all': assess(list(rows.values()))} | {
        part: assess([row for row in rows.values() if row['stratum'] == part]) for part in STRATA}
    report = dict(status='scored', policy=POLICY, cases=len(rows), scans=CONFIG['scans'], original_rank_parity=len(rows),
                  strict_h1_verified=True, blind_seal_sha256=blind_pin, truth_sha256=truth_pin, panels=panels,
                  no_individual_rows=True, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(aggregate_sha256=emit(out / RESULT, report), **report), allow_nan=False), flush=True)


def build(stage, out, blind_pin=None):
    inputs = split.frozen_inputs()['riken80']
    cfg = {key: val for key, val in inputs.items() if key not in ('grade', 'early', 'early_pin')}
    receipt = json.loads((split.REFS / '075-riken80-v80-archived-pooled-head-blind-2026-11-30.json').read_bytes())
    loss = json.loads((split.REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
    result = receipt['result']
    reasons = dict(no_dual_margin=2, no_early_supported_challenge=6, no_exact_pooled_acquisitions=32, protected=40)
    if ((receipt['ref'], receipt['status'], receipt['kaggle_status'], result['input'], result['reasons'])
            != (f'{OWNER}/{h1.SLUG}/1', 'VERIFIED_BLIND', 'COMPLETE', cfg, reasons)
            or (loss['status'], loss['kernel_status'], loss['result']['archive_ref'], loss['result']['query_sha256'])
            != ('VERIFIED_RETROSPECTIVE', 'COMPLETE', cfg['archive'], cfg['query'])):
        raise ValueError('The original RIKEN80 strict H1 and independent rank receipts must agree')
    h1_spec = dict(ref=receipt['ref'], pin=receipt['aggregate_sha256'], plan_pin=result['plan_sha256'],
                   early_pin=result['early_c34_sha256'], verification_pin=result['e004_sha256'], reasons=reasons)
    common = run_path(str(split.FRONTIER / 'virtual_np/build.py'))
    constants = {key: globals()[key] for key in ('SEAL', 'PLAN', 'RESULT', 'POLICY', 'ARMS', 'STRATA', 'COMPARISONS')}
    constants.update(CONFIG=cfg, H1=h1_spec, EARLY=h1.EARLY, E004=h1.E004, H1_SEAL=h1.SEAL, H1_PLAN=h1.PLAN,
                     MODELS=split.forward.MODELS)
    helpers = [functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates')),
               functions(HERE / 'e18096_v80_c41_physical_head.py', ('formula',)),
               *map(getsource, (h1.emit, read_sources, challenge))]
    if stage == 'blind':
        if blind_pin is not None:
            raise ValueError('A blind run must not have a grade dependency')
        helpers.extend((functions(split.FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest',)),
                        functions(split.FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                        functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans', 'payload_file')),
                        functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
                        *map(getsource, (split.native.read_lane, split.load_panel, split.native_key, split.selected_scans,
                                         common_decision, blind))))
        slug, outputs, entry = SLUG + '-blind', [SEAL, PLAN], 'blind()'
        mounts, competitions = [cfg['archive'], cfg['bridge'], h1_spec['ref']], []
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Pass the exact detached blind seal digest')
        source, meta = detached.truth_emitter(loss)
        constants.update(BLIND_REF=f'{OWNER}/{SLUG}-blind/1', TRUTH_RESULT=detached.truth_source.RESULT)
        helpers.extend((functions(HERE / 'npx_head_protection.py', ('summary',)),
                        *map(getsource, (make_orders, assess, grade))))
        slug, outputs = SLUG + '-score', [RESULT]
        mounts = list(dict.fromkeys([cfg['archive'], h1_spec['ref'], constants['BLIND_REF'], *meta['kernel_sources']]))
        competitions = meta['competition_sources']
        entry = f'grade({blind_pin!r}, {source!r}, {loss["result_sha256"]!r})'
    prelude = ('import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
               'from math import isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key}={val!r}' for key, val in constants.items()), *helpers, entry)) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competitions,
                    kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, metadata, runtime.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
