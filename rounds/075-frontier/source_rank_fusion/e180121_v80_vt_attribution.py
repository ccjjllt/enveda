"""Blind four-arm attribution of the original VT terminal merge on E180121."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_public_grade as public_grade
import e180121_v80_public_truth_proof as proof
import e180121_v80_split_acquisition as held
import pc_guard_blind_score as archive
import riken_v80_vt_loss_attribution as vt
import v80_vt_score_only_diagnostic as diagnostic
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
SLUG = 'enveda-075-e180121-v80-vt-attribution'
SEAL = 'e180121_v80_vt_attribution_seal.json'
LEDGER = 'e180121_v80_vt_attribution_digests.json'
RESULT = 'e180121_v80_vt_attribution_score.json'
ARMS = ('stock', 'score_only', 'fill_only', 'pre_vt')
POLICY = (
    'Freeze stock, score-only, fill-only and pre-VT with the same candidate budget. Verify original '
    'CSV bytes and exact route. Separate additions, evictions and shared-candidate rank changes. '
    'Read truth only in the detached grade. Acquisition count and observed energy coverage are fixed '
    'label-free descriptors. All scans are protonated native timsTOF.'
)


def blind():
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    bridge_path = checked(file_for(inputs, CONFIG['bridge'], 'acquisition_bridge_seal.json'), CONFIG['bridge_pin'])
    bridge = json.loads(bridge_path.read_bytes())
    root = file_for(inputs, CONFIG['archive'], BLIND_SEAL).parent
    manifest = checked_json(root / ARCHIVE, CONFIG['gpu'])
    spec = dict(ref=CONFIG['archive'], seal_sha256=CONFIG['seal'], gpu_archive_sha256=CONFIG['gpu'],
                query_sha256=CONFIG['query'], cases=CASES, scans=SCANS, stock_sha256=STOCK_SHA,
                pre_vt_sha256=manifest['hashes'][BEFORE])
    before, stock, records, active, strong, apex, _ = verify_panel(spec)
    scans = bridge_scans(bridge_path, bridge)
    if scans.keys() != stock.keys() or sum(map(len, scans.values())) != SCANS:
        raise ValueError('The pinned measured acquisition roster differs')

    identify = identity_function()
    ledger, changes, strata = {}, Counter(), Counter()
    for mid, original in sorted(stock.items()):
        views = vt_views(before[mid], records.get(mid), mid in active)
        if views['full'] != original:
            raise ValueError('Traced VT merge did not reproduce the terminal ranking')
        arms = dict(stock=original, score_only=views['score_only'], fill_only=views['fill_only'], pre_vt=before[mid])
        matched = all(len(slate) == len(original) for slate in arms.values())
        if not matched:
            arms = dict.fromkeys(ARMS, original)
        orders = {arm: [identity_digest(key) for key in keys(slate, identify)] for arm, slate in arms.items()}
        energy = measured_energies(scans[mid])
        if energy.keys() - {'20.0', '40.0', '60.0'}:
            raise ValueError('Unexpected measured acquisition energy')
        profile = dict(vt_active=mid in active, strong_library=strong[mid], apex=apex[mid],
                       acquisition_count='1_or_2' if len(scans[mid]) < 3 else '3_or_more',
                       complete_energy=len(energy) == 3, matched_budget=matched)
        ledger[mid] = dict(profile=profile, orders=orders)
        changes.update({arm: order != orders['stock'] for arm, order in orders.items()})
        strata.update(cases=1, vt_active=mid in active, strong_library=strong[mid],
                      observed_apex_promotion=apex[mid] is True, apex_unknown=apex[mid] is None,
                      matched_budget=matched)
    raw = (json.dumps(ledger, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / LEDGER).write_bytes(raw)
    report = dict(status='sealed', policy=POLICY, config=CONFIG, arms=list(ARMS), cases=CASES, scans=SCANS,
                  no_labels=True, stock_csv_byte_parity=True, stock_sha256=STOCK_SHA, changes=dict(changes),
                  strata=dict(strata), orders_sha256=sha256(raw).hexdigest(), new_model_requests=0,
                  individual_structures_exported=False, competition_submission=False)
    pin = emit(out / VT_SEAL, report)
    print(json.dumps(dict(result_sha256=pin, result=report)), flush=True)


def losses(rows, arm, baseline):
    differences = {row['molecule_id']: (1 / row[arm] if row[arm] else 0)
                   - (1 / row[baseline] if row[baseline] else 0) for row in rows}
    mechanism = defaultdict(list)
    for row in rows:
        old, new = row[baseline], row[arm]
        if old == new:
            category = 'unchanged_rank'
        elif not old:
            category = 'added_by_arm'
        elif not new:
            category = 'evicted_by_arm'
        else:
            category = 'shared_promoted' if new < old else 'shared_demoted'
        mechanism[category].append(differences[row['molecule_id']])
    result = aggregate(rows, arm, baseline)
    result.update(gross_rr_gain=sum(d for d in differences.values() if d > 0),
                  gross_rr_loss=-sum(d for d in differences.values() if d < 0),
                  mechanisms={name: dict(cases=len(values), sum_delta_rr=sum(values))
                              for name, values in mechanism.items()})
    return result


def factorial_interaction(rows):
    weights = {'stock': 1, 'score_only': -1, 'fill_only': -1, 'pre_vt': 1}
    values = [sum(weight / row[arm] for arm, weight in weights.items() if row[arm]) for row in rows]
    return dict(gross_positive_rr=sum(value for value in values if value > 1e-12),
                gross_negative_rr=-sum(value for value in values if value < -1e-12),
                mean_rr=sum(values) / len(rows), positive_cases=sum(value > 1e-12 for value in values),
                negative_cases=sum(value < -1e-12 for value in values))


def grade(pin):
    seal_path = checked(file_for(inputs, BLIND_REF, VT_SEAL), pin)
    seal = json.loads(seal_path.read_bytes())
    expected = ('sealed', CONFIG, POLICY, list(ARMS), CASES, SCANS, True, True, STOCK_SHA, 0, False)
    fields = ('status', 'config', 'policy', 'arms', 'cases', 'scans', 'no_labels', 'stock_csv_byte_parity',
              'stock_sha256', 'new_model_requests', 'competition_submission')
    if tuple(seal[name] for name in fields) != expected:
        raise ValueError('The detached plan does not match the frozen E180121 design')
    ledger = json.loads(checked(seal_path.with_name(LEDGER), seal['orders_sha256']).read_bytes())
    truth, binding, truth_pin = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                       TRUTH['compact_ref'], TRUTH['compact_sha256'])
    if (truth.keys() != ledger.keys() or len(ledger) != CASES or truth_pin != TRUTH_SHA
            or binding != dict(exact_compact_scan_bindings=SCANS, distinct_peak_signatures=SCANS,
                               ambiguous_scan_signatures=0)):
        raise ValueError('Detached proof did not reproduce the qualified truth roster')
    rows, changes = [], Counter()
    for mid, case in sorted(ledger.items()):
        target = identity_digest(truth[mid]['identity'])
        orders, profile = case['orders'], case['profile']
        if (set(orders) != set(ARMS) or any(not 1 <= len(order) == len(orders['stock']) <= 25
                or len(set(order)) != len(order) or any(not re.fullmatch('[a-f0-9]{64}', key) for key in order)
                for order in orders.values())):
            raise ValueError('A sealed order violates the matched identity budget')
        changes.update({arm: order != orders['stock'] for arm, order in orders.items()})
        ranks = {arm: next((rank for rank, key in enumerate(order, 1) if key == target), 0)
                 for arm, order in orders.items()}
        rows.append(dict(molecule_id=mid, scaffold=truth[mid]['scaffold'] or mid, **profile, **ranks))
    if dict(changes) != seal['changes']:
        raise ValueError('Sealed identity order edits did not match the blind census')

    stock = aggregate(rows, 'stock', 'stock')
    anchor = json.loads(checked(file_for(inputs, C41['ref'], C41['file']), C41['pin']).read_bytes())
    prior = anchor['metrics']['all']
    if (anchor['roster_truth_sha256'] != truth_pin or anchor['matched_stock_orders'] != CASES
            or anchor['pins']['stock_sha256'] != STOCK_SHA or abs(prior['stock_mrr25'] - stock['mrr25']) > 1e-12
            or any(value['count'] != prior['cutoffs'][str(k)]['count'] - prior['cutoffs'][str(k)]['gained']
                   + prior['cutoffs'][str(k)]['lost'] for k, value in stock['cutoffs'].items())):
        raise ValueError('Original stock grading did not reproduce the prior independent C41 result')

    groups = {'all': rows}
    for field in ('vt_active', 'strong_library', 'apex', 'acquisition_count', 'complete_energy'):
        for value in {row[field] for row in rows}:
            groups[f'{field}/{value}'] = [row for row in rows if row[field] == value]
    comparisons = (('stock', 'score_only'), ('stock', 'fill_only'), ('score_only', 'pre_vt'), ('fill_only', 'pre_vt'))
    metrics = {name: dict(cases=len(group), stock=aggregate(group, 'stock', 'stock'),
                         contrasts={f'{arm}_vs_{base}': losses(group, arm, base) for arm, base in comparisons},
                         factorial_interaction=factorial_interaction(group))
               for name, group in sorted(groups.items())}
    report = dict(status='scored', policy=POLICY, cases=CASES, scans=SCANS, archive_ref=CONFIG['archive'],
                  blind_seal_sha256=pin, stock_csv_sha256=STOCK_SHA, stock_csv_byte_parity=True,
                  roster_truth_sha256=truth_pin, truth_proofs=TRUTH['truth_proofs'], independent_stock_anchor=C41,
                  changes=seal['changes'], strata=seal['strata'], metrics=metrics, labels_exported=False,
                  individual_rows_exported=False, new_model_requests=0, competition_submission=False)
    result_pin = emit(out / VT_RESULT, report)
    print(json.dumps(dict(result_sha256=result_pin, result=report)), flush=True)


def build(stage, out, blind_pin=None):
    config = held.frozen_config()
    c41 = held.verified_c41(config, held.DEFAULT_C41)
    if c41 is None:
        raise ValueError('The verified stock scoring commitment is required for both phases')
    prior = json.loads(held.DEFAULT_C41.read_bytes())
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants = dict(CONFIG=config, CASES=config['cases'], SCANS=config['scans'],
                     STOCK_SHA=prior['result']['pins']['stock_sha256'], VT_SEAL=SEAL, LEDGER=LEDGER, ARMS=ARMS,
                     POLICY=POLICY)
    files = functions(HERE / 'sim_pair_real_blind.py', ('file_for',))
    identity_digest = functions(HERE / 'v80_vt_score_only_grade.py', ('identity_digest',))
    emit = functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('emit',))
    mounts = [config['bridge']]
    datasets = [common['WHEEL'] + '/1']
    if stage == 'blind':
        constants.update({name: getattr(archive, name) for name in (
            'BLIND_SEAL', 'ARCHIVE', 'BLIND_FILE', 'ACTIONS', 'APEX', 'PRE_APEX', 'POST_APEX', 'STOCK')})
        constants.update({name: getattr(vt, name) for name in ('BEFORE', 'VT_RECORDS', 'VT_ROUTE', 'PRE_UNIQ',
                                                             'LOCK', 'RULE')})
        constants['AUTHOR_SHA'] = config['source']
        merge = run_path(str(FRONTIER / 'vt_fill/build.py'))['auth_merge'](vt.AUTHOR).decode()
        runtime = (
            'import json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import sha256\nfrom math import isfinite\n'
            'from pathlib import Path\ninputs = Path("/kaggle/input")',
            common['METRIC_BOOTSTRAP'], held.declarations(constants), files, emit, identity_digest,
            functions(FRONTIER / 'library_support/riken_fp_uniq.py', ('digest', 'mounted', 'checked')),
            functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            functions(HERE / 'e18096_v80_c41_physical_head.py', ('payload_file', 'bridge_scans', 'measured_energies')),
            *map(getsource, (archive.checked_json, archive.archived_rankings, vt.keys, vt.vt_views,
                             diagnostic.verify_panel, blind)),
            merge, vt.observed_merge(merge), 'blind()',
        )
        mounts.append(config['archive'])
        outputs = [SEAL, LEDGER]
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('The detached grade requires the observed E180121 blind seal digest')
        truth = public_grade.verified_truth()
        constants.update(TRUTH=truth, TRUTH_SHA=public_grade.TRUTH_SHA, C41=c41, VT_RESULT=RESULT,
                         BLIND_REF=f'{held.OWNER}/{SLUG}/1')
        runtime = (
            *proof.proof_runtime(common, 'public'), 'import re\nfrom collections import defaultdict',
            held.declarations(constants), files, emit, identity_digest,
            functions(HERE / 'npx_head_protection.py', ('summary',)),
            functions(HERE / 'v80_split_acquisition_physics.py', ('aggregate',)),
            *map(getsource, (losses, factorial_interaction, grade)), f'grade({blind_pin!r})',
        )
        mounts.extend((constants['BLIND_REF'], c41['ref']))
        datasets.append(truth['compact_ref'])
        outputs = [RESULT]
    slug = SLUG if stage == 'blind' else SLUG + '-score'
    code = '\n\n'.join((*runtime[:-1], 'out = Path("/kaggle/working")', runtime[-1])) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{held.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(device='CPU', outputs=outputs, labels_mounted=stage == 'grade',
                                                       new_model_requests=0, timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
