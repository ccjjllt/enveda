"""Build a label-free exact replay of the original RIKEN80 VT terminal interval."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import pc_guard_blind_score as archived
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
AUTHOR = Path('/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb')
SLUG = 'enveda-075-riken-v80-vt-loss-attribution'
RESULT = 'riken_v80_vt_loss_attribution.json'
BEFORE = 'submission_before_vt.csv'
VT_RECORDS = 'vt_lists.json'
VT_ROUTE = 'pc_guard_vt_route.json'
PRE_UNIQ = 'pc_guard_pre_uniq.csv'
LOCK = .825
HEAD_WITNESS_LIMIT = 5
RULE = dict(mode='score', c=1.0, c1=1.5, pmin=1, kmax=1, strat='notrestpos', fill=[3, 8], cmp1=True)
POLICY = (
    'Anonymous exact native VT parity with independent score insertion and batch fill ablations. '
    'The full author output must equal the archived terminal CSV at byte level. Inspect literal '
    'deduplication and 25-slot truncation before writing. Preserve both full-list strong/APEX guards '
    'in the historical trial. A separate strong, explicitly no-APEX diagnostic freezes the first 24 '
    'terminal positions and restores the first preceding candidate retained by score-only but removed '
    'by batch fill. Its stricter arm also requires an original C45 top-five witness. No diagnosis '
    'uses truth, and none authorizes deployment.'
)


def keys(slate, identify):
    if not 1 <= len(slate) <= 25 or any(not s or ';' in s for s in slate):
        raise ValueError('Original slate contains invalid literals or exceeds the scoring budget')
    normalized = tuple(map(identify, slate))
    if None in normalized or len(set(normalized)) != len(normalized):
        raise ValueError('Original slate contains invalid or repeated official identities')
    return normalized


def vt_views(tower, scores, active):
    if not active or scores is None:
        return dict(score_only=tower, fill_only=tower, full=tower, traces={})
    traces = {}

    def trace(name, value):
        traces[name] = tuple(value)

    no_fill = {name: value for name, value in RULE.items() if name != 'fill'}
    score_only = merge(tower, scores, no_fill)
    fill_only = merge(tower, scores, {**RULE, 'kmax': 0})
    full = merge(tower, scores, RULE)
    replay = traced_merge(tower, scores, RULE, trace)
    if replay != full or list(traces.get('score', tower)) != score_only:
        raise ValueError('Observed score and fill paths failed exact author parity')
    return dict(score_only=score_only, fill_only=fill_only, full=full, traces=traces)


def separated_views(tower, final, before_ids, after_ids):
    old, new = set(before_ids), set(after_ids)
    if len(tower) != len(final):
        raise ValueError('Original membership budget changed at VT')
    original = dict(zip(before_ids, tower, strict=True))
    rank_only = [original[key] for key in after_ids if key in old]
    rank_only.extend(s for s, key in zip(tower, before_ids, strict=True) if key not in new)
    appended = iter(s for s, key in zip(final, after_ids, strict=True) if key not in old)
    member_only = [s if key in new else next(appended) for s, key in zip(tower, before_ids, strict=True)]
    return rank_only, member_only


def tally_change(counter, before, after, identify):
    old, new = keys(before, identify), keys(after, identify)
    old_set, new_set = set(old), set(new)
    counter.update(cases=1, literal_changes=before != after, head_changes=old[0] != new[0],
                   membership_changes=old_set != new_set, identity_order_changes=old != new,
                   shared_order_changes=([key for key in old if key in new_set]
                                         != [key for key in new if key in old_set]),
                   introduced=len(new_set - old_set), removed=len(old_set - new_set))
    for cutoff in (5, 10, 20, 25):
        left, right = set(old[:cutoff]), set(new[:cutoff])
        counter[f'left_top{cutoff}'] += len(left - right)
        counter[f'entered_top{cutoff}'] += len(right - left)


def recovery(tower, score_only, final, c45, action, protected, active, identify):
    before_ids, score_ids, final_ids = (keys(slate, identify) for slate in (tower, score_only, final))
    retained_by_score, retained_after_fill = set(score_ids), set(final_ids)
    restored = [(smiles, key) for smiles, key in zip(tower, before_ids, strict=True)
                if key in retained_by_score and key not in retained_after_fill]
    weak = active and not protected
    reference = action['library_max']
    strong = (active and reference is not None and isfinite(reference) and reference >= LOCK
              and action['apex_promotion'] is False and action['complete_stages'])
    eligible = strong and len(final) == 25
    witness = set(map(identify, c45[:HEAD_WITNESS_LIMIT]))
    corroborated = [item for item in restored if item[1] in witness]
    controls = {
        'weak_full_rollback': tower if weak else final,
        'weak_no_fill': score_only if weak else final,
        'strong_fill_tail': final[:-1] + [restored[0][0]] if eligible and restored else final,
        'strong_fill_tail_c45_top5': final[:-1] + [corroborated[0][0]] if eligible and corroborated else final,
    }
    for arm, values in controls.items():
        if (len(values) != len(final) or action['apex_promotion'] is not False and values != final
                or arm.startswith('strong_') and values[:24] != final[:24]):
            raise ValueError('A diagnostic violated the APEX, head or slot budget protection')
    return controls, len(restored), len(corroborated), strong


def audit_panel(out, cfg):
    import pandas as pd
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    seal_path = mounted(BLIND_SEAL, cfg['ref'].split('/')[1])
    seal = checked_json(seal_path, cfg['seal'])
    gpu = checked_json(seal_path.with_name(ARCHIVE), cfg['archive'])
    if (seal['query_sha256'] != cfg['query'] or seal['gpu_archive_sha256'] != cfg['archive']
            or seal['new_model_requests'] != 0 or seal['stock_last'] is not True
            or gpu['query_sha256'] != cfg['query'] or gpu['source_sha256'] != AUTHOR_SHA
            or gpu['original_vt_rule'] != RULE
            or any((record['status'], record['cases'], record['scans']) != ('sealed', cfg['cases'], cfg['scans'])
                   for record in (seal, gpu))):
        raise ValueError('The exact original author/base archive is unavailable')
    if any(gpu['hashes'][name] != pin for name, pin in cfg['stage_pins'].items()):
        raise ValueError('Stage source pin differs from the independent loss map')

    def path(name):
        return checked(seal_path.with_name(name), cfg['c45_pin'] if name == C45 else gpu['hashes'][name])

    blind = checked_json(path(BLIND_FILE), seal['predictions_sha256'])
    actions, records, route = (checked_json(path(name), gpu['hashes'][name])
                               for name in (ACTIONS, VT_RECORDS, VT_ROUTE))
    provenance = checked_json(path(APEX), gpu['hashes'][APEX])
    if (route['failures'] or route['neural_weights'] != [.125, .375, .15] or route['prior'] != .25
            or provenance['verified_both_sources'] is not True):
        raise ValueError('The archived native VT/Apex route was not verified')
    active = set(route['active'])
    if (len(blind) != cfg['cases'] or blind.keys() != actions.keys()
            or active - blind.keys() or records.keys() - blind.keys() or len(active) != len(route['active'])):
        raise ValueError('Unexpected archived anonymous roster')
    before, final, pre_apex, post_apex, pre_uniq, c45 = (
        archived_rankings(path(name), blind) for name in (BEFORE, STOCK, PRE_APEX, POST_APEX, PRE_UNIQ, C45))
    identify = identity_function()
    contrasts, strata, diagnostics = defaultdict(Counter), defaultdict(Counter), Counter()
    exact_output, plan = {}, {}
    for mid, slate in before.items():
        target, action = final[mid], actions[mid]
        protected, eligible = blind[mid]['protected'], blind[mid]['eligible']
        library = action['library_max']
        strong = library is not None and isfinite(library) and library >= LOCK
        observed_apex = provenance['observed'].get(mid)
        comparator = pre_uniq[mid] if gpu['used_author_pre_uniq'] else slate
        routed = strong or pre_apex[mid][0] != comparator[0]
        if (target != blind[mid]['stock'] or action['stock_vt_active'] is not routed
                or routed is not (mid in active) or action['apex_promotion'] is not observed_apex
                or (observed_apex is not None and observed_apex is not (pre_apex[mid][0] != post_apex[mid][0]))
                or protected is eligible or eligible is not bool(action['guarded_no_apex_weak'] and action['complete_stages'])
                or eligible and (strong or observed_apex is not False)):
            raise ValueError('Archive action/route verification failed')
        stratum = ('apex' if observed_apex is True else 'strong' if strong
                   else 'weak_eligible' if eligible else 'other_protected')
        layer = strata[stratum]
        views = vt_views(slate, records.get(mid), routed)
        score_only, fill_only, full = (views[arm] for arm in ('score_only', 'fill_only', 'full'))
        if full != target:
            raise ValueError('Unmodified original VT merge failed literal terminal parity')
        exact_output[mid] = ';'.join(full)
        before_ids, target_ids = (keys(values, identify) for values in (slate, target))
        rank_only, member_only = separated_views(slate, target, before_ids, target_ids)
        trace = views['traces']
        raw_fill = trace.get('before_dedup')
        if raw_fill is not None:
            dedup = list(dict.fromkeys(raw_fill))
            if dedup[:25] != full:
                raise ValueError('Observed internal literal deduplication or truncation did not reproduce VT')
            layer.update(fill_path=1, internal_duplicate_literals=len(raw_fill) - len(dedup),
                         literal_dedup_changes_writable_top25=list(raw_fill[:25]) != full,
                         deduped_candidates_cut_at_25=max(0, len(dedup) - 25))
        controls, displaced, witnessed, protected_strong_trial = recovery(
            slate, score_only, full, c45[mid], action, protected, routed, identify)
        layer.update(cases=1, active=routed, protected=protected, score_record=mid in records,
                     original_actions=slate != full, original_head_changes=slate[0] != full[0],
                     no_fill_changes=score_only != full, eligible_strong_tail=protected_strong_trial,
                     fill_displaced_candidates=displaced, c45_top5_witnesses=witnessed)
        for name, start, end in (
            ('before_to_score_only', slate, score_only), ('before_to_fill_only', slate, fill_only),
            ('score_only_to_full', score_only, full), ('fill_only_to_full', fill_only, full),
            ('before_to_full', slate, full), ('before_to_rank_only', slate, rank_only),
            ('before_to_member_only', slate, member_only),
        ):
            tally_change(contrasts[name], start, end, identify)
        for name, treatment in controls.items():
            tally_change(contrasts[name], full, treatment, identify)
        plan[mid] = controls
        diagnostics.update(author_route_and_list_parity=1, protected=protected, strong=strong,
                           apex_promoted=observed_apex is True, active=routed,
                           weak_eligible=eligible, active_weak_eligible=routed and eligible)

    frame = pd.read_csv(path(BEFORE), dtype=str, keep_default_na=False)
    frame['smiles'] = frame['molecule_id'].map(exact_output)
    if frame.to_csv(index=False).encode() != path(STOCK).read_bytes():
        raise ValueError('The author worksheet serialization did not reproduce original terminal bytes')
    if any(diagnostics[key] != value for key, value in cfg['expected'].items()):
        raise ValueError('The historical full-list protection overlap did not reproduce')
    overall = contrasts['before_to_full']
    if any(overall[key] != value for key, value in cfg['expected_transitions'].items()):
        raise ValueError('The independent author transition census differs from the exact loss map')
    result = dict(status='verified', policy=POLICY, input=cfg, stock_csv_byte_parity=True,
                  cases=len(blind), diagnostics=dict(diagnostics), strata={k: dict(v) for k, v in strata.items()},
                  contrasts={k: dict(v) for k, v in contrasts.items()}, no_labels=True,
                  new_model_requests=0, competition_submission=False, individuals_exported=False,
                  frozen_action_plan_sha256=sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest())
    data = (json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(data)
    print(json.dumps(dict(status='verified', result_sha256=sha256(data).hexdigest(), strata=result['strata'],
                          contrasts=result['contrasts']), allow_nan=False), flush=True)


def observed_merge(source):
    def replace(text, old, new):
        if text.count(old) != 1:
            raise ValueError('Original native VT observation point changed')
        return text.replace(old, new)

    source = replace(source, 'def merge(tower, d, rule):', 'def traced_merge(tower, d, rule, observe):')
    marker = "        if rule.get('fill'): "
    source = replace(source, marker, "        observe('score', out)\n" + marker)
    marker = '            seen = set(); out = '
    return replace(source, marker, "            observe('before_dedup', out)\n" + marker)


def build(out, author):
    load = lambda name: json.loads((archived.REFS / name).read_bytes())
    archive = load('075-riken-pc-guard-v80-archive-2026-11-29.json')
    factorial = load('075-riken-v80-factorial-2026-11-29.json')
    loss = load('075-riken-v80-terminal-loss-map-2026-11-30.json')
    c45 = load('075-riken-c45-terminal-witness-qingyu-2026-11-30.json')
    older = factorial['prediction']
    recent = loss['result']
    counts = older['counts']
    transition = recent['adjacent']['pre_vt_to_final']
    audit_sha = archive['blind_seal']['gpu_archive_sha256']
    if (archive['status'] != 'SCORED' or archive['v80_source_sha256'] != archived.V80_SHA
            or loss['status'] != 'VERIFIED_RETROSPECTIVE' or recent['archive_ref'] != archive['gpu_ref']
            or recent['query_sha256'] != archive['query_sha256']
            or older['inputs']['gpu_archive_sha256'] != audit_sha
            or older['inputs']['archive_pin'] != archive['blind_seal_sha256']
            or c45['prediction']['baseline_sha256'] != recent['stage_hashes']['c45']
            or c45['prediction']['stock_sha256'] != recent['stage_hashes']['final']
            or factorial['result']['groups']['eligible_original_vt_active']['cases'] != 0):
        raise ValueError('Original archive, C45, historical factorial and independent loss map do not agree')
    reference = dict(ref=archive['gpu_ref'], seal=archive['blind_seal_sha256'], archive=audit_sha,
                     query=archive['query_sha256'], cases=archive['cases'], scans=archive['scans'],
                     stage_pins={BEFORE: recent['stage_hashes']['pre_vt'], archived.STOCK: recent['stage_hashes']['final']},
                     c45_pin=recent['stage_hashes']['c45'],
                     expected=dict(author_route_and_list_parity=older['stock_parity'], strong=counts['library_strong'],
                                   apex_promoted=counts['apex_promoted'], weak_eligible=counts['eligible'],
                                   protected=counts['protected'], active=counts['prior_vt_active'],
                                   active_weak_eligible=0),
                     expected_transitions=dict(head_changes=transition['head_changes'],
                                               membership_changes=transition['member_changes'],
                                               identity_order_changes=transition['slate_changes']))
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    verified = run_path(str(HERE.parent / 'vt_fill/build.py'))
    original = verified['auth_merge'](author).decode()
    constants = {name: getattr(archived, name) for name in ('BLIND_SEAL', 'ARCHIVE', 'BLIND_FILE', 'ACTIONS',
                                                            'APEX', 'PRE_APEX', 'POST_APEX', 'STOCK')}
    constants.update({name: globals()[name] for name in ('BEFORE', 'VT_RECORDS', 'VT_ROUTE', 'PRE_UNIQ', 'HEAD_WITNESS_LIMIT',
                                                         'LOCK', 'RULE', 'RESULT', 'POLICY')})
    constants.update(AUTHOR_SHA=archived.V80_SHA, C45=recent['stage_file_names']['c45'])
    helpers = (
        functions(archived.SUPPORT / 'riken_fp_uniq.py', ('digest', 'mounted', 'checked')),
        functions(HERE / 'pc_guard_blind_score.py', ('checked_json', 'archived_rankings')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        original, observed_merge(original),
        *(getsource(fn) for fn in (keys, vt_views, separated_views, tally_change, recovery, audit_panel)),
    )
    imports = ('from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import sha256\nimport json,subprocess,sys\nfrom math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    runtime = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{name}={value!r}' for name, value in constants.items()), *helpers,
                           f'audit_panel(out,{reference!r})')) + '\n'
    compile(runtime, 'run.py', 'exec')
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=[reference['ref']],
                dataset_sources=[common['WHEEL'] + '/1'], competition_sources=[], docker_image=common['IMAGE'])
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=meta['id'] + '/1', mounts=meta['kernel_sources'], outputs=[RESULT],
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(metadata).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--author', default=AUTHOR, type=Path)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
