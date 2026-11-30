"""Separate E180X from the exact downstream VT replay on held panels."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import c45_terminal_witness as c45
from npx_cascade_build import extract_author
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_split_acquisition_physics as split
import v80_vt_score_only_diagnostic as vt
import v80_vt_score_only_grade as detached


HERE = Path(__file__).resolve().parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-v80-e180x-vt-witness'
BLIND_REF = f'{OWNER}/{SLUG}-blind/1'
SEAL = 'v80_e180x_vt_witness_seal.json'
ORDERS = 'v80_e180x_vt_witness_orders.json'
RESULT = 'v80_e180x_vt_witness_grade.json'
TIER_ARM = 'tier_a_only'
TIER_SUFFIX = (' The separate tier-B ablation reconstructs the author tier tables from exact official train '
               'and released knowledge bytes, proves the original E180X permutation, then disables only tier B.')
PRE_EX = 'pc_guard_pre_e180x.csv'
ARMS = ('stock', 'no_e180x', 'spectral_witness')
POLICY = (
    'Reproduce the exact frozen E180X input, output and original terminal stock; then replay the same fixed VT '
    'route, virtual candidates, scores and author rules. The diagnostic bypasses the E180X permutation. '
    'The witness instead picks once, before scores, the earliest old rank 2–5 candidate demoted beyond rank 5; '
    'compare it to the new occupant of its old slot. Both structures must share one valid molecular formula '
    'and have unambiguous exact-structure scores from both original CUDA lanes on the identical observed '
    'acquisitions. Each archived score gap must be at least 5% of that lane’s original interdecile span. '
    'Transpose the pair only. Original first ranks, terminal membership and width, and known APEX-protected '
    'or unknown-APEX slates are conserved. Independent labels score stage loss and both interventions.'
)


def reorder_record(record, original, modified):
    if len(set(original)) != len(original) or set(original) != set(modified):
        raise ValueError('Cannot align an altered candidate inventory')
    old_position = {s: i for i, s in enumerate(original)}
    aligned = dict(record)
    for field in ('tower_keys', 'tower_fz'):
        values = record[field]
        if len(values) != len(original):
            raise ValueError('Incomplete frozen tower scoring')
        aligned[field] = [values[old_position[s]] for s in modified]
    return aligned


def terminal_replay(seed, original, stock, record, routed, identify):
    if seed == original:
        return stock, 'unchanged'
    if seed[0] != original[0]:
        return stock, 'pre_vt_head_guard'
    slate = merge(seed, reorder_record(record, original, seed), RULE) if routed and record is not None else seed
    old, new = list(map(identify, stock)), list(map(identify, slate))
    if not new or len(new) != len(old) or None in new or len(set(new)) != len(new) or set(new) != set(old):
        return stock, 'terminal_member_guard'
    if slate[0] != stock[0]:
        return stock, 'terminal_head_guard'
    return slate, 'changed' if new != old else 'same_order'


def witness(mid, pre, post, scans, lanes, identify):
    from numpy import quantile

    # One fixed pair per query. The archived E180X interval is a literal permutation.
    locations = {literal: i for i, literal in enumerate(post)}
    proposal = next(((i, literal) for i, literal in enumerate(pre[1:5], 1)
                     if locations[literal] >= 5), None)
    if proposal is None:
        return post, 'no_pair'
    old, newcomer = proposal
    rival = post[old]
    if not molecular_formula(newcomer) or molecular_formula(newcomer) != molecular_formula(rival):
        return post, 'formula'
    expected = [scan for _, scan in scans[mid]]
    if any(lane[0].get(mid, {}).get('spectra') != expected for lane in lanes.values()):
        return post, 'spectrum_coverage'
    for _, scores, _ in lanes.values():
        row = scores.get(mid, {})
        a, b = identify(newcomer), identify(rival)
        if a is None or b is None or a == b or len(row) < 2:
            return post, 'score_coverage'
        ca = [s for literal, s in row.items() if identify(literal) == a]
        cb = [s for literal, s in row.items() if identify(literal) == b]
        if len(ca) != 1 or len(cb) != 1:
            return post, 'score_coverage'
        lo, hi = quantile(tuple(row.values()), (.10, .90))
        if hi <= lo or (ca[0] - cb[0]) / (hi - lo) < .05:
            return post, 'margin'
    answer = list(post)
    current = locations[newcomer]
    answer[old], answer[current] = answer[current], answer[old]
    return answer, 'witness'


def phase(inputs, vt_spec, native_spec, tier_data=None):
    post, stock, scores, active, strong, apex, _ = verify_panel(vt_spec)
    native_stock, _, scans, _, lanes, _ = load_panel(native_spec)
    path = file_for(inputs, native_spec['archive'], BLIND_SEAL)
    manifest = checked_json(path.with_name(ARCHIVE), native_spec['gpu'])
    hashes = manifest['hashes']
    pre = archived_rankings(checked(path.with_name(PRE_EX), hashes[PRE_EX]), stock)
    audit_path = path.with_name('e180x_audit.json')
    audit = checked_json(audit_path, hashes[audit_path.name])
    if (native_stock != stock or manifest['stage_status']['e180x'] != 'applied'
            or (audit['status'], audit['molecules'], audit['use_tier_b']) != ('applied', len(stock), True)
            or pre.keys() != stock.keys() or post.keys() != stock.keys()
            or any(Counter(pre[mid]) != Counter(post[mid]) for mid in stock)
            or audit['changed_lists'] != sum(pre[mid] != post[mid] for mid in stock)
            or audit['top1_changed'] != sum(pre[mid][0] != post[mid][0] for mid in stock)):
        raise ValueError('The frozen E180X stage or original native requests did not reproduce')
    if tier_data is not None:
        tier_a, tier_b, source = tier_data
        counts = {name: val for name, val in source['counts'].items() if name != 'sets_s'}
        if any(audit[name] != val for name, val in counts.items()):
            raise ValueError('Archived E180X tier count differs from the exact released tables')
        key = ex_keyer()
        if any(ex_reorder(before, list(map(key, before)), tier_a, tier_b, True) != post[mid]
               for mid, before in pre.items()):
            raise ValueError('The combined author tiers did not reproduce every original E180X literal')
    identify = identity_function()
    rows, triggers = {}, Counter()
    for mid in stock:
        before, original, terminal = pre[mid], post[mid], stock[mid]
        permitted = apex[mid] is False and original[0] == before[0]
        controls = dict(stock=terminal, no_e180x=terminal, spectral_witness=terminal)
        triggers.update(phase_changed=before != original, phase_head=before[0] != original[0],
                        apex_guard=apex[mid] is not False, strong=strong[mid], phase_changed_guarded=bool(permitted and before != original))
        if permitted and before != original:
            controls['no_e180x'], why = terminal_replay(before, original, terminal, scores.get(mid), mid in active, identify)
            triggers['no_e180x_' + why] += 1
            candidate, why = witness(mid, before, original, scans, lanes, identify)
            triggers['physical_' + why] += 1
            if candidate != original:
                controls['spectral_witness'], why = terminal_replay(candidate, original, terminal, scores.get(mid), mid in active, identify)
                triggers['spectral_witness_' + why] += 1
        if tier_data is not None:
            tiers = ex_reorder(before, list(map(key, before)), tier_a, tier_b, False)
            controls['tier_a_only'], why = (terminal_replay(tiers, original, terminal, scores.get(mid), mid in active, identify)
                                             if permitted else (terminal, 'protected'))
            triggers['tier_a_only_' + why] += 1
        rows[mid] = {name: [identity_digest(key) if key else None for key in map(identify, slate)]
                     for name, slate in dict(pre_e180x=before, pre_vt=original, **controls).items()}
    return rows, dict(cases=len(rows), archive=native_spec['archive'], stock_csv_byte_parity=True,
                      input_hash=hashes[PRE_EX], output_hash=vt_spec['pre_vt_sha256'], counters=dict(triggers))


def blind(inputs, out, vt_specs, native_specs, tier_data=None):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    orders, stats = {}, {}
    for panel, spec in vt_specs.items():
        orders[panel], stats[panel] = phase(inputs, spec, native_specs[panel], tier_data)
    payload = (json.dumps(orders, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    (out / ORDERS).write_bytes(payload)
    report = dict(status='sealed', cases=sum(stat['cases'] for stat in stats.values()),
                  panels=stats, no_labels=True, new_model_requests=0, competition_submission=False,
                  individual_rows_exported=False, orders_sha256=sha256(payload).hexdigest(), policy=POLICY)
    if tier_data is not None:
        report['tier_source'] = tier_data[2]
    (out / SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, allow_nan=False), flush=True)


def grade_metrics(ledger, truth, panel, expected_ex):
    if ledger.keys() != truth.keys() or len(ledger) != panel['cases']:
        raise ValueError('The independently labelled cohort differs')
    rows = []
    for mid, slates in ledger.items():
        identity, scaffold, official, pre_vt = truth[mid]
        target = identity_digest(identity)
        if set(slates) != {*ARMS, 'pre_vt', 'pre_e180x'}:
            raise ValueError('Missing frozen arms or native stages')
        base = slates['stock']
        for arm in ARMS:
            slate = slates[arm]
            if not base or len(slate) != len(base) or set(slate) != set(base) or slate[0] != base[0]:
                raise ValueError('A terminal arm changed its membership or leader')
        row = {name: slate.index(target) + 1 if target in slate else 0 for name, slate in slates.items()}
        if (row['stock'], row['pre_vt']) != (official, pre_vt) or (expected_ex and row['pre_e180x'] != expected_ex[mid]):
            raise ValueError('Previously independently scored native phases did not reproduce')
        rows.append(dict(molecule_id=mid, scaffold=scaffold, **row))

    def compare(arm, baseline):
        stats = summary(rows, arm, baseline)
        stats['cutoffs'] = {key: dict(count=value['count'], gained=len(value['gained']), lost=len(value['lost']))
                            for key, value in stats['cutoffs'].items()}
        return stats

    return dict(cases=len(rows), original_rank_parity=len(rows), pre_vt_rank_parity=len(rows),
                phase=compare('pre_vt', 'pre_e180x'), arms={arm: compare(arm, 'stock') for arm in ARMS},
                witness_vs_no_e180x=compare('spectral_witness', 'no_e180x'))


def score(inputs, out, cfg, riken_code, e180_code):
    seal = json.loads(exact_input(inputs, BLIND_REF, SEAL, cfg['pin']).read_bytes())
    expected = ('sealed', 176, True, 0, False, POLICY)
    if tuple(seal[key] for key in ('status', 'cases', 'no_labels', 'new_model_requests',
                                   'competition_submission', 'policy')) != expected or set(seal['panels']) != {'riken80', 'e18096'}:
        raise ValueError('Expected the exact immutable blind seal')
    ledger = json.loads(exact_input(inputs, BLIND_REF, ORDERS, seal['orders_sha256']).read_bytes())
    riken_truth, riken_pre = {}, {}

    def capture(mid, scaffold, stock, pre_vt, label, pre_ex):
        if mid in riken_truth:
            raise ValueError('Duplicated RIKEN truth roster')
        riken_truth[mid] = (riken_identity(label), scaffold, stock, pre_vt)
        riken_pre[mid] = pre_ex

    with TemporaryDirectory(prefix='v80-e180x-truth-') as folder:
        namespace = dict(replay_out=Path(folder), capture_vt_truth=capture)
        exec(compile(riken_code, 'riken_e180x_truth.py', 'exec'), namespace)
        if sha256((Path(folder) / cfg['riken_result_file']).read_bytes()).hexdigest() != cfg['riken_result_sha256']:
            raise ValueError('The already independent RIKEN phase grades changed')

    namespace = {}
    exec(compile(e180_code, 'e18096_e180x_truth.py', 'exec'), namespace)
    groups, _, labels, audit = namespace['load_partition']()
    if (audit['source_hashes'] != cfg['e180_label_inputs'] or audit['excluded']
            or (len(labels), sum(map(len, groups.values()))) != (96, 241) or groups.keys() != labels.keys()):
        raise ValueError('Independent E18096 label roster changed')
    prior = cfg['e180_grade']
    accepted = json.loads(exact_input(inputs, prior['ref'], prior['result_file'], prior['result_sha256']).read_bytes())
    if accepted['rows_sha256'] != prior['rows_sha256'] or accepted['archive']['ref'] != seal['panels']['e18096']['archive']:
        raise ValueError('Independent E18096 rank receipt does not bind this archive')
    with exact_input(inputs, prior['ref'], prior['rows_file'], prior['rows_sha256']).open(newline='') as source:
        ranks = {row['molecule_id']: (int(row['terminal']), int(row['pre_VT'])) for row in csv.DictReader(source)}
    if ranks.keys() != labels.keys():
        raise ValueError('E18096 independently scored stock ranks changed')
    e180_truth = {mid: (row['identity'], row['scaffold'] or mid, *ranks[mid]) for mid, row in labels.items()}
    reports = {name: grade_metrics(ledger[name], truth, seal['panels'][name], original)
               for name, truth, original in (('riken80', riken_truth, riken_pre), ('e18096', e180_truth, None))}
    result = dict(status='scored', cases=176, original_rank_parity=176, blind_seal_sha256=cfg['pin'], panels=reports,
                  new_model_requests=0, individual_rows_exported=False, competition_submission=False)
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build(stage, out, author, blind_pin, tier_b_ablation=False):
    vt_specs, native_specs = vt.inputs_from_verified_receipts(), split.frozen_inputs()
    if any((vt_specs[name]['ref'], vt_specs[name]['stock_sha256'], vt_specs[name]['query_sha256']) !=
           (pin['archive'], pin['stock_pin'], pin['query']) for name, pin in native_specs.items()):
        raise ValueError('Exact VT and native physical archives differ')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: globals()[name] for name in ('BLIND_REF', 'SEAL', 'ORDERS', 'RESULT', 'ARMS', 'POLICY', 'PRE_EX')}
    slug = f'{SLUG}-tier-b' if tier_b_ablation else SLUG
    if tier_b_ablation:
        constants.update(BLIND_REF=f'{OWNER}/{slug}-blind/1', ARMS=(*ARMS, TIER_ARM), POLICY=POLICY + TIER_SUFFIX)
    if stage == 'blind':
        archive = vt.attribution.archived
        constants.update({name: getattr(archive, name) for name in
                          ('BLIND_SEAL', 'ARCHIVE', 'BLIND_FILE', 'ACTIONS', 'APEX', 'PRE_APEX', 'POST_APEX', 'STOCK')})
        constants.update({name: getattr(vt.attribution, name) for name in ('BEFORE', 'VT_RECORDS', 'VT_ROUTE', 'PRE_UNIQ', 'LOCK', 'RULE')})
        constants.update(AUTHOR_SHA=archive.V80_SHA, MODELS=split.forward.MODELS)
        author_src = extract_author(author).decode()
        imports = ('import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
                   'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
                   'from math import isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\ninputs=Path("/kaggle/input")\n'
                   'out=Path("/kaggle/working")')
        helper_src = (
            functions(archive.SUPPORT / 'riken_fp_uniq.py', ('digest', 'mounted', 'checked')),
            functions(HERE / 'pc_guard_blind_score.py', ('checked_json', 'archived_rankings')),
            functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'original_slates')),
            functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans', 'payload_file')),
            getsource(detached.identity_digest), getsource(c45.molecular_formula),
            getsource(split.native.read_lane), 'def checked_bytes(path,pin):\n    return checked(path,pin).read_bytes()',
            getsource(split.load_panel).replace('checked(', 'checked_bytes('),
            getsource(vt.verify_panel), author_src,
            *map(getsource, (reorder_record, terminal_replay, witness, phase, blind)),
        )
        assets = dict(kernel_sources=list(dict.fromkeys(pin for spec in native_specs.values() for pin in (spec['archive'], spec['bridge']))),
                      dataset_sources=[common['WHEEL'] + '/1'], competition_sources=[])
        run = f'blind(inputs,out,{vt_specs!r},{native_specs!r})'
        if tier_b_ablation:
            tier = json.loads((detached.REFS / '075-npx-vt-c41-joint-2026-11-28.json').read_bytes())['prediction_seal']['e180x']
            constants.update(TRAIN_SHA=tier['training_sha256'], POOL_SHA=tier['tables']['pool_meta'],
                             COMP='enveda-casmi26-molecule-id-mass-spectra')
            helper_src += ('def tier_mount(scope, name):\n    return mounted(name, scope)',
                           functions(HERE / 'npx_cascade.py', ('e180_sets',)).replace('mounted(', 'tier_mount('))
            run = ('with TemporaryDirectory(prefix="v80-exact-tier-") as folder:\n'
                   f'    tiers = e180_sets(Path(folder),{tier["counts"]!r})\n'
                   f'    if tiers[2]["tables"] != {tier["tables"]!r}:\n'
                   '        raise ValueError("Released E180X knowledge tables differ from their exact digests")\n'
                   f'    blind(inputs,out,{vt_specs!r},{native_specs!r},tiers)')
            assets['competition_sources'].append('enveda-CASMI26-molecule-id-mass-spectra')
            assets['dataset_sources'].extend(('dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9',
                                              'dmitriigluzdov/casmi26-natural-product-knowledge-table/10'))
        runtime = (imports, common['METRIC_BOOTSTRAP'],
                   '\n'.join(f'{name}={value!r}' for name, value in constants.items()), *helper_src, run)
        output_files = [SEAL, ORDERS]
    else:
        if not blind_pin or not re.fullmatch('[a-f0-9]{64}', blind_pin):
            raise ValueError('Need the exact independently witnessed blind seal')
        riken = json.loads((detached.REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
        efa = json.loads((detached.REFS / '075-e18096-v80-native-stage-score-2026-11-30.json').read_bytes())['stages']['grade']
        riken_code, e180_code, prior = detached.verified_replays(riken, efa)
        marker = "capture_vt_truth(mid, scaffold, final_rank, ranks['pre_vt'], expected)"
        if riken_code.count(marker) != 1:
            raise ValueError('Independent RIKEN phase callback changed')
        riken_code = riken_code.replace(marker, marker[:-1] + ", ranks['pre_e180x'])")
        prior_e180 = efa['result']
        cfg = dict(pin=blind_pin, riken_result_file=detached.riken.RESULT, riken_result_sha256=riken['result_sha256'],
                   e180_label_inputs=prior_e180['archive']['label_inputs'],
                   e180_grade=dict(ref=efa['ref'], result_file=detached.e180.RESULT, rows_file=detached.e180.ROWS,
                                   result_sha256=efa['result_sha256'], rows_sha256=prior_e180['rows_sha256']))
        runtime = ('import csv,json,re\nfrom collections import Counter,defaultdict\nfrom hashlib import file_digest,sha256\n'
                   'from pathlib import Path\nfrom tempfile import TemporaryDirectory',
                   '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
                   functions(HERE / 'npx_head_protection.py', ('summary',)),
                   *map(getsource, (detached.exact_input, detached.riken_identity, detached.identity_digest, grade_metrics, score)),
                   f'score(Path("/kaggle/input"),Path("/kaggle/working"),{cfg!r},{riken_code!r},{e180_code!r})')
        assets = {key: list(dict.fromkeys(value for item in prior for value in item[key]))
                  for key in ('kernel_sources', 'dataset_sources', 'competition_sources')}
        assets['kernel_sources'].extend((constants['BLIND_REF'], efa['ref']))
        output_files = [RESULT]
    src = '\n\n'.join(runtime) + '\n'
    compile(src, f'{slug}-{stage}', 'exec')
    meta = dict(id=f'{OWNER}/{slug}-{stage}', title=f'{slug}-{stage}', code_file='run.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                docker_image=common['IMAGE'], **assets)
    return write_package(out, meta, src.encode(), dict(device='CPU', outputs=output_files, new_model_requests=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'score'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--author', default=vt.attribution.AUTHOR, type=Path)
    parser.add_argument('--blind-pin')
    parser.add_argument('--tier-b-ablation', action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
