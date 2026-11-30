"""Audit archived C34 candidates lost at v80 C45 fusion and test one-slot retention."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_public_grade as public_grade
import e180121_v80_public_truth_proof as proof
import e180121_v80_split_acquisition as held
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-e180121-v80-c34-fusion-loss'
PLAN = 'e180121_v80_c34_fusion_loss_plan.json'
PLAN_SEAL = 'e180121_v80_c34_fusion_loss_seal.json'
SCORE = 'e180121_v80_c34_fusion_loss_score.json'
STAGE_FILES = {
    'c34': 'pc_lists.json', 'c41': 'e004_candidate_inputs.json', 'c45': 'baseline_submission.csv',
    'pre_apex': 'submission_pre_apex_extlib.csv', 'post_apex': 'pc_guard_post_apex.csv',
    'pre_uniq': 'pc_guard_pre_uniq.csv', 'pre_npx': 'pc_guard_pre_npx.csv',
    'pre_e180x': 'pc_guard_pre_e180x.csv', 'pre_vt': 'submission_before_vt.csv',
    'stock': 'koushik_stock.csv',
}
SLOTS = (6, 25)
POLICY = (
    'Use each archived slate as observed and measure identity loss between snapshots. On an observed '
    'no-APEX, weak-library query with a unique 25-member stock, nominate the first original C34 identity '
    'that reached C41 and is absent from C45 and every later archived slate. The same-query control '
    'nominates the first original C34 identity absent from stock. Compare the two donors at slots 6 '
    'and 25, dropping stock 25 and preserving the first five and relative order of the retained stock. '
    'Abstain in all arms when the primary donor is unavailable. No labels or new predictions in the '
    'blind phase. Score full-cohort and paired results only against the detached public truth proof.'
)


def choose(stages, guard):
    stock = stages['stock']
    if not guard:
        return 'protected', None, None
    if len(stock) != 25 or None in stock or len(set(stock)) != 25:
        return 'unresolved_stock_budget', None, None
    late = {key for stage in list(STAGE_FILES)[2:] for key in stages[stage]}
    early = set(stages['c41'])
    broad = [key for key in stages['c34'] if key is not None and key not in stock]
    candidate = next((key for key in broad if key in early and key not in late), None)
    if candidate is None:
        return 'no_persistent_c45_loss', None, None
    return 'nominated', candidate, broad[0]


def fixed_offer(stock, candidate, slot):
    if candidate is None:
        return stock
    return stock[:slot - 1] + [candidate] + stock[slot - 1:24]


def blind():
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    root, pins = archive_manifest(inputs, CONFIG)
    file_names = tuple(STAGE_FILES.values()) + ('pc_guard_blind_actions.json', 'pc_guard_apex_provenance.json')
    paths = {name: checked(root / name, pins[name]) for name in file_names}
    if pins[STAGE_FILES['stock']] != STOCK_SHA:
        raise ValueError('The pinned archive terminal differs from the detached stock reference')
    actions = json.loads(paths['pc_guard_blind_actions.json'].read_bytes())
    apex = json.loads(paths['pc_guard_apex_provenance.json'].read_bytes())
    flags = apex['observed']
    if (len(actions) != CASES or apex['verified_both_sources'] is not True or flags.keys() - actions.keys()
            or any(type(flag) is not bool for flag in flags.values())
            or sum(flags.values()) != apex['original_audit']['promoted']):
        raise ValueError('The original archive lacks exact APEX observations')
    source = {stage: json.loads(paths[STAGE_FILES[stage]].read_bytes()) for stage in ('c34', 'c41')}
    source['c41'] = source['c41']['pubchem']
    ranks = {stage: pc_guard_rankings(paths[name], actions.keys()) for stage, name in STAGE_FILES.items()
             if stage not in source}
    for stage, table in source.items():
        if table.keys() != actions.keys() or any(not isinstance(row['pc'], list) or len(row['pc']) > 25
                                                for row in table.values()):
            raise ValueError(f'The sealed {stage} output uses a different roster or budget')
        ranks[stage] = {mid: row['pc'] for mid, row in table.items()}
    identify = identity_function()
    ledger, reasons = {}, Counter()
    for mid, action in sorted(actions.items()):
        flag, strength = flags.get(mid), action['library_max']
        if action['apex_promotion'] is not flag:
            raise ValueError('Conflicting observed APEX protection')
        guard = flag is False and strength is not None and isfinite(strength) and strength < .825
        if action['guarded_no_apex_weak'] is not guard:
            raise ValueError('The original weak-library protection differs')
        stages = {}
        for stage in STAGE_FILES:
            ids = [identify(s) for s in ranks[stage][mid]]
            stages[stage] = [identity_digest(key) if key is not None else None for key in ids]
        reason, primary, control = choose(stages, guard)
        reasons[reason] += 1
        ledger[mid] = dict(stages=stages, guard=guard, reason=reason, primary=primary, control=control)
    raw = (json.dumps(ledger, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / PLAN).write_bytes(raw)
    result = dict(status='sealed', config=CONFIG, policy=POLICY, cases=CASES, scans=SCANS,
                  stage_hashes={stage: pins[name] for stage, name in STAGE_FILES.items()},
                  stock_sha256=STOCK_SHA, reasons=dict(reasons), plan_sha256=sha256(raw).hexdigest(),
                  no_labels=True, new_model_requests=0, individual_structures_exported=False,
                  competition_submission=False)
    print(json.dumps(dict(aggregate_sha256=emit(out / PLAN_SEAL, result), cases=CASES, reasons=reasons)), flush=True)


def summarize_group(rows):
    def metrics(arm, baseline):
        result = summary(rows, arm, baseline)
        for counts in result['cutoffs'].values():
            counts.update(gained=len(counts['gained']), lost=len(counts['lost']))
        return result

    tail_losses, first_drop, last_present = Counter(), Counter(), Counter()
    for row in rows:
        if row['c34'] and not row['stock']:
            first_drop[next(stage for stage in STAGE_FILES if not row[stage])] += 1
            last_present[next(stage for stage in reversed(STAGE_FILES) if row[stage])] += 1
        for left, right in zip(tuple(STAGE_FILES), tuple(STAGE_FILES)[1:]):
            tail_losses[f'{left}_to_{right}'] += bool(row[left] and not row[right])
    return dict(cases=len(rows), actions=sum(row['action'] for row in rows),
                phase_ranks={stage: metrics(stage, 'stock') for stage in STAGE_FILES},
                adjacent_losses=dict(tail_losses), first_lost_stage=dict(first_drop), last_present_stage=dict(last_present),
                donor_arms={f'{name}_at{slot}': metrics(f'{name}_at{slot}', 'stock')
                            for name in ('primary', 'control') for slot in SLOTS},
                paired={f'primary_vs_control_at{slot}': metrics(f'primary_at{slot}', f'control_at{slot}') for slot in SLOTS})


def grade(pin):
    seal_path = checked(file_for(inputs, BLIND_REF, PLAN_SEAL), pin)
    seal = json.loads(seal_path.read_bytes())
    if ((seal['status'], seal['config'], seal['policy'], seal['cases'], seal['scans'], seal['stock_sha256'],
         seal['no_labels'], seal['new_model_requests'], seal['competition_submission'])
            != ('sealed', CONFIG, POLICY, CASES, SCANS, STOCK_SHA, True, 0, False)
            or seal['stage_hashes'].keys() != STAGE_FILES.keys()
            or any(not re.fullmatch('[a-f0-9]{64}', value) for value in seal['stage_hashes'].values())
            or seal['stage_hashes']['stock'] != STOCK_SHA):
        raise ValueError('The detached grade did not receive the frozen stage-loss plan')
    ledger = json.loads(checked(seal_path.with_name(PLAN), seal['plan_sha256']).read_bytes())
    truth, binding, truth_pin = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                       TRUTH['compact_ref'], TRUTH['compact_sha256'])
    if (truth.keys() != ledger.keys() or len(truth) != CASES or truth_pin != TRUTH_SHA
            or binding != dict(exact_compact_scan_bindings=SCANS, distinct_peak_signatures=SCANS,
                               ambiguous_scan_signatures=0)):
        raise ValueError('Public peaks did not reproduce the committed independent truth roster')
    rows, reasons = [], Counter()
    for mid, case in sorted(ledger.items()):
        stages, guard = case['stages'], case['guard']
        if (stages.keys() != STAGE_FILES.keys() or type(guard) is not bool
                or any(not isinstance(order, list) or len(order) > 25 or any(
                    key is not None and not re.fullmatch('[a-f0-9]{64}', key) for key in order)
                       for order in stages.values())):
            raise ValueError('The blinded candidates violate their frozen identity or budget')
        reason, primary, control = choose(stages, guard)
        if (reason, primary, control) != (case['reason'], case['primary'], case['control']):
            raise ValueError('The fixed primary and equal-activity control did not reproduce')
        reasons[reason] += 1
        target, stock = identity_digest(truth[mid]['identity']), stages['stock']
        orders = {**stages, **{f'{name}_at{slot}': fixed_offer(stock, candidate, slot)
                               for name, candidate in (('primary', primary), ('control', control)) for slot in SLOTS}}
        rows.append(dict(molecule_id=mid, scaffold=truth[mid]['scaffold'] or mid, action=primary is not None,
                         **{key: order.index(target) + 1 if target in order else 0 for key, order in orders.items()}))
    if reasons != seal['reasons']:
        raise ValueError('Action counts no longer match the sealed blind ledger')
    all_result = summarize_group(rows)
    baseline = all_result['phase_ranks']['stock']
    witness = json.loads(checked(file_for(inputs, C41['ref'], C41['file']), C41['pin']).read_bytes())
    prior = witness['metrics']['all']
    if (witness['roster_truth_sha256'] != truth_pin or witness['matched_stock_orders'] != CASES
            or witness['pins']['stock_sha256'] != STOCK_SHA or abs(prior['stock_mrr25'] - baseline['mrr25']) > 1e-12
            or any(values['count'] != prior['cutoffs'][str(k)]['count'] - prior['cutoffs'][str(k)]['gained']
                   + prior['cutoffs'][str(k)]['lost'] for k, values in baseline['cutoffs'].items())):
        raise ValueError('The detached score does not reproduce the independent original stock')
    acted = [row for row in rows if row['action']]
    report = dict(status='scored', policy=POLICY, cases=CASES, scans=SCANS, original_rank_parity=CASES,
                  blind_seal_sha256=pin, stock_sha256=STOCK_SHA, truth_sha256=truth_pin,
                  new_model_requests=0, competition_submission=False,
                  labels_exported=False, individual_rows_exported=False, reasons=dict(reasons),
                  all=all_result, nominated=summarize_group(acted) if acted else None)
    print(json.dumps(dict(aggregate_sha256=emit(out / SCORE, report), cases=CASES, actions=len(acted))), flush=True)


def build(stage, out, blind_pin=None):
    config = held.frozen_config()
    c41 = held.verified_c41(config, held.DEFAULT_C41)
    if c41 is None:
        raise ValueError('Expected the verified detached stock score')
    witness = json.loads(held.DEFAULT_C41.read_bytes())
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    values = dict(CONFIG=config, CASES=config['cases'], SCANS=config['scans'], C41=c41,
                  STOCK_SHA=witness['result']['pins']['stock_sha256'], POLICY=POLICY, NATIVE_FILES=held.NATIVE_FILES,
                  STAGE_FILES=STAGE_FILES, PLAN=PLAN, PLAN_SEAL=PLAN_SEAL, SCORE=SCORE, SLOTS=SLOTS)
    files = functions(HERE / 'sim_pair_real_blind.py', ('file_for',))
    ids = functions(HERE / 'v80_vt_score_only_grade.py', ('identity_digest',))
    emit = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('emit',))
    metric = functions(HERE / 'native_head_training_roster.py', ('digest', 'checked'))
    datasets = [common['WHEEL'] + '/1']
    if stage == 'blind':
        runtime = ('from collections import Counter\nfrom functools import lru_cache\n'
                   'from hashlib import file_digest,sha256\nimport json,re,subprocess,sys\n'
                   'from math import isfinite\nfrom pathlib import Path\ninputs=Path("/kaggle/input")',
                   common['METRIC_BOOTSTRAP'], metric, held.declarations(values), files, ids, emit,
                   functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                   functions(HERE / 'pc_guard_riken_archive.source', ('pc_guard_rankings',)),
                   *map(getsource, (held.archive_manifest, choose, blind)), 'blind()')
        mounts, outputs, slug = [config['archive']], [PLAN_SEAL, PLAN], SLUG
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Grade requires the exact observed blind seal SHA-256')
        truth = public_grade.verified_truth()
        values.update(TRUTH=truth, TRUTH_SHA=public_grade.TRUTH_SHA, BLIND_REF=f'{held.OWNER}/{SLUG}/1')
        runtime = (*proof.proof_runtime(common, 'public'), 'from collections import defaultdict\nimport re',
                   held.declarations(values), files, ids, emit, functions(HERE / 'npx_head_protection.py', ('summary',)),
                   *map(getsource, (choose, fixed_offer, summarize_group, grade)), f'grade({blind_pin!r})')
        datasets.append(truth['compact_ref'])
        mounts, outputs, slug = [config['bridge'], values['BLIND_REF'], c41['ref']], [SCORE], SLUG + '-score'
    program = '\n\n'.join((*runtime[:-1], 'out=Path("/kaggle/working")', runtime[-1])) + '\n'
    compile(program, slug, 'exec')
    metadata = dict(id=f'{held.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    dataset_sources=datasets, kernel_sources=mounts, docker_image=common['IMAGE'])
    return write_package(out, metadata, program.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                                                               new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
