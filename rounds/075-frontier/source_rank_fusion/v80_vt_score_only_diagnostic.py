"""Package a detached, label-free VT fill ablation on two exact v80 archives.

The ledger stores panel, anonymous molecule alias, arm, then ordered official
identity digests. Neither blind input has labels. For detached scoring, reuse
the exact label mounts of the verified RIKEN loss map and E18096 native grade
receipts. The latter establishes jiyujia's access to the ccjjllt archive.
"""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import e18096_v80_native_stage_grade as e180
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import riken_v80_vt_loss_attribution as attribution


HERE = Path(__file__).resolve().parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-v80-vt-score-only-blind'
SEAL = 'v80_vt_score_only_blind_seal.json'
ORDERS = 'v80_vt_score_only_digest_orders.json'
ARMS = ('stock', 'score_only', 'pre_vt', 'score_only_protected', 'pre_vt_protected')
PANELS = ('riken80', 'e18096')
POLICY = (
    'Replay the sealed native VT route, official v80 merge and exact original stock CSV before any alternative. '
    'Score-only removes only bulk fill. Pre-VT omits the entire interval as a diagnostic. '
    'Protected diagnostics additionally require archived observed false APEX promotion, completed earlier '
    'stages and a literal match to the original terminal head. All arms retain the original candidate count. '
    'The fixed RIKEN80 and E18096 archives contain no labels; only normalized identity digests are written.'
)


def verify_panel(spec):
    import pandas as pd

    name = spec['ref'].split('/')[1]
    seal_path = mounted(BLIND_SEAL, name)
    seal = checked_json(seal_path, spec['seal_sha256'])
    gpu = checked_json(seal_path.with_name(ARCHIVE), spec['gpu_archive_sha256'])
    shape = ('sealed', spec['cases'], spec['scans'], spec['query_sha256'])
    if (seal['gpu_archive_sha256'] != spec['gpu_archive_sha256'] or seal['new_model_requests'] != 0
            or seal['stock_last'] is not True or gpu['source_sha256'] != AUTHOR_SHA
            or gpu['original_vt_rule'] != RULE or type(gpu['used_author_pre_uniq']) is not bool
            or any((value['status'], value['cases'], value['scans'], value['query_sha256']) != shape
                   for value in (seal, gpu))):
        raise ValueError('The anonymous archive and its original v80 merge provenance differ')
    hashes = gpu['hashes']
    necessary = (BLIND_FILE, ACTIONS, VT_ROUTE, VT_RECORDS, APEX, PRE_APEX, POST_APEX, PRE_UNIQ, BEFORE, STOCK)
    if (any(key not in hashes for key in necessary) or hashes[BLIND_FILE] != seal['predictions_sha256']
            or hashes[BEFORE] != spec['pre_vt_sha256'] or hashes[STOCK] != spec['stock_sha256']):
        raise ValueError('The archive does not bind its frozen stages and independent stock controls')
    files = {key: checked(seal_path.with_name(key), hashes[key]) for key in necessary}
    blind, actions, route, records, apex = (json.loads(files[key].read_bytes())
                                           for key in (BLIND_FILE, ACTIONS, VT_ROUTE, VT_RECORDS, APEX))
    active, observed = set(route['active']), apex['observed']
    if (len(blind) != spec['cases'] or actions.keys() != blind.keys() or active - blind.keys()
            or len(active) != len(route['active']) or records.keys() - blind.keys()
            or observed.keys() - blind.keys() or route['failures']
            or route['neural_weights'] != [.125, .375, .15] or route['prior'] != .25
            or apex['verified_both_sources'] is not True
            or sum(flag is True for flag in observed.values()) != apex['original_audit']['promoted']):
        raise ValueError('Original roster, VT route or APEX proof differs')
    before, stock, pre_apex, post_apex, pre_uniq = (
        archived_rankings(files[key], blind) for key in (BEFORE, STOCK, PRE_APEX, POST_APEX, PRE_UNIQ))
    exact, strong_rows, apex_flags = {}, {}, {}
    for mid, slate in before.items():
        action = actions[mid]
        strength, flag = action['library_max'], observed.get(mid)
        strong = strength is not None and isfinite(strength) and strength >= LOCK
        comparator = pre_uniq[mid] if gpu['used_author_pre_uniq'] else slate
        routed = strong or pre_apex[mid][0] != comparator[0]
        if (type(action['complete_stages']) is not bool or action['apex_promotion'] is not flag
                or routed is not (mid in active) or action['stock_vt_active'] is not routed
                or (flag is not None and (type(flag) is not bool
                                         or flag != (pre_apex[mid][0] != post_apex[mid][0])))
                or blind[mid]['stock'] != stock[mid]
                or blind[mid]['eligible'] is not bool(action['guarded_no_apex_weak'] and action['complete_stages'])):
            raise ValueError('Original APEX observation, library strength or ranking differs')
        scores = records.get(mid)
        full = merge(slate, scores, RULE) if routed and scores is not None else slate
        if full != stock[mid]:
            raise ValueError('Original VT merge failed per-query literal parity')
        exact[mid] = ';'.join(full)
        strong_rows[mid], apex_flags[mid] = strong, flag
    frame = pd.read_csv(files[BEFORE], dtype=str, keep_default_na=False)
    frame['smiles'] = frame['molecule_id'].map(exact)
    if frame.to_csv(index=False).encode() != files[STOCK].read_bytes():
        raise ValueError('Original VT output failed exact stock CSV byte parity')
    return before, stock, records, active, strong_rows, apex_flags, actions


def diagnose_panel(spec, originals, identify):
    before, stock, records, active, strong_rows, apex_flags, actions = originals
    alternate = Counter(dict.fromkeys(ARMS, 0))
    strata = Counter(dict.fromkeys(('active', 'strong_library', 'apex_promoted', 'observed_no_apex',
                                  'unobserved_apex', 'budget_abstentions_score_only',
                                  'budget_abstentions_pre_vt'), 0))
    ledger = {}
    no_fill = {key: value for key, value in RULE.items() if key != 'fill'}
    for mid, slate in stock.items():
        prior, scores = before[mid], records.get(mid)
        used = mid in active
        score_only = merge(prior, scores, no_fill) if used and scores is not None else prior
        flag = apex_flags[mid]
        strata.update(active=used, strong_library=strong_rows[mid], apex_promoted=flag is True,
                      observed_no_apex=flag is False, unobserved_apex=flag is None,
                      budget_abstentions_score_only=len(score_only) != len(slate),
                      budget_abstentions_pre_vt=len(prior) != len(slate))
        score_only = score_only if len(score_only) == len(slate) else slate
        prior = prior if len(prior) == len(slate) else slate
        valid = flag is False and actions[mid]['complete_stages']
        controls = dict(stock=slate, score_only=score_only, pre_vt=prior,
                        score_only_protected=score_only if valid and score_only[0] == slate[0] else slate,
                        pre_vt_protected=prior if valid and prior[0] == slate[0] else slate)
        orders = {arm: [identity_digest(key) for key in keys(candidate, identify)]
                  for arm, candidate in controls.items()}
        ledger[mid] = orders
        for arm in ARMS:
            alternate[arm] += orders[arm] != orders['stock']
    return ledger, {**spec, 'stock_csv_byte_parity': True, 'actions': dict(alternate), 'strata': dict(strata)}


def blind(out, specs):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    originals = {name: verify_panel(spec) for name, spec in specs.items()}
    identify = identity_function()
    ledger, panels = {}, {}
    for name, spec in specs.items():
        ledger[name], panels[name] = diagnose_panel(spec, originals[name], identify)
    raw = json.dumps(ledger, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    (out / ORDERS).write_bytes(raw)
    result = dict(status='sealed', no_labels=True, new_model_requests=0, competition_submission=False,
                  individual_structures_exported=False, orders_sha256=sha256(raw).hexdigest(),
                  arms=list(ARMS), panels=panels, policy=POLICY)
    report = json.dumps(result, indent=2, allow_nan=False) + '\n'
    (out / SEAL).write_text(report)
    print(json.dumps(result, allow_nan=False), flush=True)


def inputs_from_verified_receipts():
    def read(name):
        return json.loads((attribution.archived.REFS / name).read_bytes())

    riken = read('075-riken-pc-guard-v80-archive-2026-11-29.json')
    loss = read('075-riken-v80-terminal-loss-map-2026-11-30.json')
    e180_source = read('075-e18096-v80-source-held-2026-11-30.json')['stages']['archive']
    e180_score = read('075-e18096-v80-native-stage-score-2026-11-30.json')['stages']['grade']
    riken_result, e180_result = loss['result'], e180_score['result']
    riken_ref, e180_ref = 'jiyujia/enveda-075-riken-pc-guard-v80-archive/1', 'ccjjllt/enveda-075-e18096-v80-source-held/1'
    e180_archive, e180_hashes = e180_result['archive'], e180_source['gpu_archive']['hashes']
    if (riken['status'] != 'SCORED' or loss['status'] != 'VERIFIED_RETROSPECTIVE'
            or riken['gpu_ref'] != riken_result['archive_ref'] or riken['gpu_ref'] != riken_ref
            or riken['query_sha256'] != riken_result['query_sha256'] or riken['cases'] != riken_result['cases']
            or riken['v80_source_sha256'] != attribution.archived.V80_SHA
            or e180_source['status'] != 'VERIFIED' or e180_score['status'] != 'VERIFIED'
            or e180_source['ref'] != e180_archive['ref'] or e180_source['ref'] != e180_ref
            or e180_ref not in e180_score['package']['mounts']
            or e180_archive['gpu_archive_sha256'] != e180_source['gpu_archive_sha256']
            or e180_archive['seal_sha256'] != e180_source['seal_sha256']
            or e180_hashes != e180_archive['stage_files']
            or e180_archive['query_sha256'] != e180_source['gpu_archive']['query_sha256']):
        raise ValueError('The two exact v80 archives or prior independent ranking evidence changed')
    return {
        'riken80': dict(ref=riken_ref, seal_sha256=riken['blind_seal_sha256'],
                        gpu_archive_sha256=riken['blind_seal']['gpu_archive_sha256'],
                        query_sha256=riken['query_sha256'], cases=riken['cases'], scans=riken['scans'],
                        stock_sha256=riken_result['stage_hashes']['final'],
                        pre_vt_sha256=riken_result['stage_hashes']['pre_vt']),
        'e18096': dict(ref=e180_ref, seal_sha256=e180_source['seal_sha256'],
                       gpu_archive_sha256=e180_source['gpu_archive_sha256'], query_sha256=e180_archive['query_sha256'],
                       cases=e180_result['cases'], scans=e180_result['scans'],
                       stock_sha256=e180_hashes[attribution.archived.STOCK], pre_vt_sha256=e180_hashes[attribution.BEFORE]),
    }


def build(out, author=attribution.AUTHOR):
    specs = inputs_from_verified_receipts()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    author_merge = run_path(str(HERE.parent / 'vt_fill/build.py'))['auth_merge'](author).decode()
    constants = {name: globals()[name] for name in ('SEAL', 'ORDERS', 'ARMS', 'POLICY')}
    constants.update({name: getattr(attribution.archived, name)
                      for name in ('BLIND_SEAL', 'ARCHIVE', 'BLIND_FILE', 'ACTIONS', 'APEX', 'PRE_APEX', 'POST_APEX', 'STOCK')})
    constants.update({name: getattr(attribution, name)
                      for name in ('BEFORE', 'VT_RECORDS', 'VT_ROUTE', 'PRE_UNIQ', 'LOCK', 'RULE')})
    constants['AUTHOR_SHA'] = attribution.archived.V80_SHA
    header = ('import json,subprocess,sys\nfrom collections import Counter\nfrom functools import lru_cache\n'
              'from hashlib import sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    helpers = (
        functions(attribution.archived.SUPPORT / 'riken_fp_uniq.py', ('digest', 'mounted', 'checked')),
        functions(HERE / 'pc_guard_blind_score.py', ('checked_json', 'archived_rankings')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        getsource(e180.identity_digest), getsource(attribution.keys), author_merge,
        *map(getsource, (verify_panel, diagnose_panel, blind)),
    )
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
                           *helpers, f'blind(out, {specs!r})')) + '\n'
    compile(runtime, 'run.py', 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[value['ref'] for value in specs.values()],
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', labels_mounted=False, outputs=[SEAL, ORDERS],
                              panels=specs, new_model_requests=0))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--author', type=Path, default=attribution.AUTHOR)
    print(json.dumps(build(**vars(cli.parse_args()))))
