"""Isolate MassBank C41 acquisition support using the unchanged archived ranking rule."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_v80_c41_recovery as baseline
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = baseline.OWNER
SLUG = 'enveda-075-mb110-v80-c41-energy-support'
SEAL, PLAN, RESULT = (f'mb110_v80_c41_energy_support_{part}.json' for part in ('seal', 'plan', 'score'))
STRICT_REF = f'{OWNER}/{baseline.SLUG}-blind/1'
STRATA = baseline.STRATA
ARMS = baseline.ARMS
EXTRA = ('single_recorded_ev', 'single_no_recorded_ev', 'multiple_partial_or_missing_ev')
ACQUISITIONS = ('strict_multienergy', *EXTRA, 'other_unsupported')
RANKING_ARMS = ('real_rank1', 'shuffle_rank1', 'real_absent_rank2', 'shuffle_absent_rank2')
POLICY = (
    'Preserve the exact strict MassBank C41 plans and stock. Evaluate the same C41 head guard, paired archived '
    'ICEBERG/GLACIER scores, unchanged top-two and 5% q90–q10 margins, and the same circular score permutation '
    'only where the distinct-energy prerequisite failed but the complete native requests and anonymous acquisition '
    'mirror agree. Separate single measured eV, single without recorded eV, multiple scans with partial or missing '
    'recorded eV, and unsupported shapes. No energy imputation or new model request. Require consistent instrument, '
    'adduct, polarity, precursor within 10 ppm, and three distinct positive fragment peaks per scan. Mixed reported '
    'energy scales or malformed records abstain. The detached grader checks the original full raw scan arrays in order.'
)


def strict_config():
    receipt = json.loads((baseline.REFS / '075-mb110-v80-c41-recovery-blind-2026-11-30.json').read_bytes())
    result = receipt['result']
    if ((receipt['ref'], receipt['status'], receipt['kaggle_status']) != (STRICT_REF, 'VERIFIED_BLIND', 'COMPLETE')
            or (result['status'], result['no_labels'], result['competition_submission'], result['policy'],
                result['cases'], result['scans'], result['stock_sha256']) != (
                    'sealed', True, False, baseline.POLICY, 110, 170, baseline.massbank.BASE_STOCK_PIN)
            or result['config'] != baseline.source_config() or result['exact_peak_query_groups'] != 110):
        raise ValueError('Expected the exact verified strict MassBank C41 blind plan')
    return dict(pin=receipt['aggregate_sha256'], plan=result['plan_sha256'], counts=result['counts'])


def read_strict():
    path = file_for(inputs, STRICT_REF, STRICT_SEAL)
    seal = json.loads(checked(path, STRICT['pin']))
    if (seal['status'] != 'sealed' or not seal['no_labels'] or seal['competition_submission']
            or (seal['plan_sha256'], seal['counts'], seal['stock_sha256'], seal['config'], seal['cases'], seal['scans'])
            != (STRICT['plan'], STRICT['counts'], BASE_STOCK_PIN, CONFIG, CASES, SCANS)):
        raise ValueError('The mounted strict plan disagrees with its verified seal')
    return json.loads(checked(path.with_name(STRICT_PLAN), STRICT['plan']))


def missing_value(value):
    return value is None or (isinstance(value, str) and not value.strip()) or value == []


def recorded_scale(scan):
    from math import isclose

    ev = scan['ce_ev']
    if not missing_value(ev):
        original = ev
        if isinstance(ev, list):
            ev = ev[0] if len(ev) == 1 else None
        if not finite_score(ev) or ev <= 0:
            return None
    else:
        original = ev = None
    if missing_value(scan['ce_orig']):
        return 'ev' if ev is not None else 'missing'
    recorded = native_key(scan)
    if recorded is None:
        return None
    scale, value = recorded[0][-1], recorded[1]
    if scale == 'ev' and original is not None and not isclose(ev, value, rel_tol=1e-6, abs_tol=1e-6):
        return None
    return scale


def valid_fragments(scan):
    mz, intensity = scan['mz'], scan['it']
    if not isinstance(mz, list) or not isinstance(intensity, list) or len(mz) != len(intensity):
        return False
    pairs = list(zip(mz, intensity, strict=True))
    if any(not finite_score(x) or x <= 0 or not finite_score(y) or y < 0 for x, y in pairs):
        return False
    return len({x for x, y in pairs if y > 0}) >= 3


def acquisition_class(scans):
    if not scans or any(not valid_fragments(scan) for scan in scans):
        return 'other_unsupported', 'insufficient_or_malformed_fragments'
    signatures = {tuple(str(scan[name] or '').strip().casefold() for name in ('instrument', 'adduct', 'mode'))
                  for scan in scans}
    if len(signatures) != 1 or not all(next(iter(signatures))):
        return 'other_unsupported', 'missing_or_inconsistent_acquisition'
    masses = [scan['prec'] for scan in scans]
    if any(not finite_score(mass) or mass <= 0 for mass in masses) or max(masses) - min(masses) > min(masses) * 1e-5:
        return 'other_unsupported', 'invalid_or_inconsistent_precursor'
    entries = list(enumerate(scans))
    if selected_scans(entries) == entries:
        return 'strict_multienergy', 'strict_multienergy'
    scales = {recorded_scale(scan) for scan in scans}
    if None in scales:
        return 'other_unsupported', 'malformed_recorded_energy'
    if 'ev' in scales and 'nce' in scales:
        return 'other_unsupported', 'inconsistent_recorded_energy_scale'
    if len(scans) == 1:
        return (('single_recorded_ev', 'single_recorded_ev') if scales == {'ev'} else
                ('single_no_recorded_ev', 'recorded_nce' if scales == {'nce'} else 'missing_recorded_energy'))
    if scales == {'nce'}:
        return 'multiple_partial_or_missing_ev', 'recorded_nce_without_distinct_energy'
    if 'missing' in scales:
        return 'multiple_partial_or_missing_ev', 'partial_or_missing_ev'
    return 'other_unsupported', 'multiple_all_ev_without_distinct_energy'


def extra_orders(mid, strict, data, identify):
    stock, early = data['stock'][mid], data['c41'][mid]['pc']
    keys = [identify(literal) for literal in stock]
    early_keys = list(dict.fromkeys(key for literal in early if (key := identify(literal)) is not None))
    if not early or not early_keys or identity_digest(early_keys[0]) != strict['c41_head']:
        raise ValueError('The eligible C41 identity differs from the strict blind plan')
    key = early_keys[0]
    challenger = stock[keys.index(key)] if key in keys else early[0]
    ice, glacier = ({literal: score for literal, score in data['scores'][model][mid].items()
                     if finite_score(score)} for model in MODELS)
    common, real, shuffled = common_decision(mid, stock[0], challenger, ice, glacier)
    orders = make_orders(keys, early_keys, 0, strict['stratum'], True, real, shuffled)
    return {name: list(map(identity_digest, orders[name])) for name in RANKING_ARMS}, common


def build_rows(strict, data):
    if strict.keys() != data['stock'].keys() or len(strict) != CASES:
        raise ValueError('The archived workers and strict blind roster differ')
    identify = identity_function()
    rows = {}
    for mid, reference in strict.items():
        scans = data['requests']['ice'][mid]['spectra']
        shape, reason = acquisition_class(scans)
        guarded = reference['stratum'] in STRATA and data['library'][mid] < LIBRARY and mid not in data['proxies']
        entries = list(enumerate(scans))
        strict_exact = bool(guarded and entries and selected_scans(entries) == entries)
        if not reference['exact_peaks'] or reference['guarded'] is not guarded or reference['exact'] is not strict_exact:
            raise ValueError('Strict guard, physical parity or original acquisition eligibility changed')
        stock = [identity_digest(identify(literal)) for literal in data['stock'][mid]]
        if reference['orders']['stock'] != stock or len(stock) != 25 or len(set(stock)) != 25:
            raise ValueError('The original distinct 25-slot stock changed')
        extra_eligible = bool(guarded and not strict_exact and shape in EXTRA)
        if extra_eligible:
            orders, common = extra_orders(mid, reference, data, identify)
        else:
            orders = {name: reference['orders'][name] for name in RANKING_ARMS}
            common = reference['common']
        rows[mid] = dict(shape=shape, reason=reason, guarded=guarded, extra_eligible=extra_eligible,
                         common=common, expanded=orders)
    return rows


def blind():
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3' or any(any(inputs.rglob(name)) for name in ('labels.parquet', 'score_labels.parquet')):
        raise ValueError('Original RDKit and truth-free blind inputs are required')
    data, strict = verified_archive(), read_strict()
    plans = build_rows(strict, data)
    by_acquisition = defaultdict(Counter)
    for mid, plan in plans.items():
        reference = strict[mid]
        stock = reference['orders']['stock']
        by_acquisition[plan['shape']].update(cases=1, guarded=plan['guarded'], strict_exact=reference['exact'],
                                             extra_eligible=plan['extra_eligible'], scoreable=plan['common'] is not None,
                                             real_actions=plan['expanded']['real_rank1'] != stock,
                                             shuffle_actions=plan['expanded']['shuffle_rank1'] != stock)
    report = dict(status='sealed', cases=CASES, scans=SCANS, new_model_requests=0, no_labels=True,
                  competition_submission=False, policy=POLICY, stock_sha256=BASE_STOCK_PIN,
                  strict_seal_sha256=STRICT['pin'], strict_plan_parity=len(plans), plan_sha256=emit(out / PLAN, plans),
                  by_acquisition={name: dict(by_acquisition[name]) for name in ACQUISITIONS},
                  guarded_by_shape_reason=dict(Counter(plan['reason'] for plan in plans.values() if plan['guarded'])))
    print(json.dumps(dict(aggregate_sha256=emit(out / SEAL, report), cases=CASES)), flush=True)


def assess(group):
    if not group:
        return dict(cases=0)
    comparisons = [('stock', 'stock')]
    for arm in RANKING_ARMS:
        comparisons.extend(((f'strict_{arm}', 'stock'), (f'expanded_{arm}', 'stock'),
                            (f'expanded_{arm}', f'strict_{arm}')))
    comparisons.extend((('expanded_real_rank1', 'expanded_shuffle_rank1'),
                        ('expanded_real_absent_rank2', 'expanded_shuffle_absent_rank2')))
    metrics = {}
    for arm, control in comparisons:
        item = summary(group, arm, control)
        for value in item['cutoffs'].values():
            value.update(gained=len(value['gained']), lost=len(value['lost']))
        item['actions'] = sum(row['orders'][arm] != row['orders'][control] for row in group)
        metrics[f'{arm}_vs_{control}'] = item
    return dict(cases=len(group), extra_eligible=sum(row['extra_eligible'] for row in group),
                true_early_heads=sum(row['true_early_head'] for row in group), metrics=metrics)


def grade(pin):
    path = file_for(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(path, pin))
    if ((seal['status'], seal['policy'], seal['cases'], seal['scans'], seal['no_labels'], seal['competition_submission'])
            != ('sealed', POLICY, CASES, SCANS, True, False) or seal['new_model_requests']
            or (seal['stock_sha256'], seal['strict_seal_sha256'], seal['strict_plan_parity'])
            != (BASE_STOCK_PIN, STRICT['pin'], CASES)):
        raise ValueError('Expected the sealed exact isolated acquisition plan')
    plans = json.loads(checked(path.with_name(PLAN), seal['plan_sha256']))
    strict, data = read_strict(), verified_archive()
    raw = raw_audit(data)
    truths, stock = grade_truths(inputs)
    if (data['stock'] != stock or plans != build_rows(strict, data) or set(plans) != set(truths)
            or any(not raw[mid] for mid, plan in plans.items() if plan['extra_eligible'] or strict[mid]['exact'])):
        raise ValueError('Independent original scan order, plan or stock did not reproduce')
    identify = identity_function()
    rows = []
    for mid, plan in plans.items():
        reference = strict[mid]
        _, _, label = truths[mid]
        truth = identity_digest(identify(label['truth_smiles']))
        orders = {'stock': reference['orders']['stock']}
        for arm in RANKING_ARMS:
            orders[f'strict_{arm}'] = reference['orders'][arm]
            orders[f'expanded_{arm}'] = plan['expanded'][arm]
        if any(len(order) != 25 or len(set(order)) != 25 for order in orders.values()):
            raise ValueError('Unexpected ranking width or repeated candidate identity')
        ranks = {arm: values.index(truth) + 1 if truth in values else 0 for arm, values in orders.items()}
        if (ranks['stock'], label['source'], label['scaffold']) != CONTROL[mid]:
            raise ValueError('Independent baseline rank changed')
        rows.append(dict(molecule_id=mid, source=label['source'], scaffold=label['scaffold'], **ranks,
                         shape=plan['shape'], stratum=reference['stratum'], extra_eligible=plan['extra_eligible'],
                         true_early_head=reference['c41_head'] == truth, orders=orders))
    report = dict(status='scored', cases=CASES, scans=SCANS, no_individual_rows=True, competition_submission=False,
                  new_model_requests=0, policy=POLICY, original_rank_parity=len(rows), stock_sha256=BASE_STOCK_PIN,
                  blind_seal_sha256=pin, strict_seal_sha256=STRICT['pin'], strict_plan_parity=len(rows),
                  independent_full_order_raw_parity=sum(raw.values()), all_guard_eligible_raw_parity=True,
                  metrics=dict(all=assess(rows), extra_eligible=assess([row for row in rows if row['extra_eligible']]),
                               by_acquisition={name: assess([row for row in rows if row['shape'] == name])
                                               for name in ACQUISITIONS},
                               by_candidate={name: assess([row for row in rows if row['stratum'] == name])
                                             for name in STRATA}))
    print(json.dumps(dict(aggregate_sha256=emit(out / RESULT, report), cases=CASES)), flush=True)


def build(stage, out, blind_pin=None):
    common = run_path(str(baseline.FRONTIER / 'virtual_np/build.py'))
    physics, massbank = baseline.physics, baseline.massbank
    root = baseline.FRONTIER
    constants = {name: globals()[name] for name in ('SEAL', 'PLAN', 'RESULT', 'POLICY', 'STRATA', 'ARMS', 'STRICT_REF',
                                                   'EXTRA', 'ACQUISITIONS', 'RANKING_ARMS')}
    constants.update(CONFIG=baseline.source_config(), STRICT=strict_config(), STRICT_SEAL=baseline.SEAL,
                     STRICT_PLAN=baseline.PLAN, CASES=physics.CASES, SCANS=physics.SCANS, MODELS=physics.MODELS,
                     LIBRARY=physics.LIBRARY, BASE_REF=massbank.BASE_REF, STOCK_REF=massbank.BASE_REF,
                     BASE_STOCK_PIN=massbank.BASE_STOCK_PIN, STOCK_PIN=massbank.BASE_STOCK_PIN)
    shared = (functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates')),
              functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
              functions(HERE / 'v80_depth_forward.py', ('read_native',)),
              functions(root / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
              functions(root / 'virtual_np/c39_request_cache.py', ('identity_function',)),
              *map(getsource, (physics.load_archive, baseline.verified_archive, baseline.recovery.identity_digest,
                               baseline.emit, baseline.split.native_key, baseline.split.selected_scans,
                               baseline.recovery.common_decision, baseline.recovery.make_orders, read_strict,
                               missing_value, recorded_scale, valid_fragments, acquisition_class, extra_orders, build_rows)))
    if stage == 'blind':
        body = (getsource(blind), 'blind()')
        mounts, slug, outputs = [massbank.BASE_REF, STRICT_REF], SLUG + '-blind', [SEAL, PLAN]
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Scoring requires the exact completed blind digest')
        constants.update({name: getattr(massbank, name) for name in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES')})
        constants.update(BLIND_REF=f'{OWNER}/{SLUG}-blind/1', CONTROL=massbank.frozen_control(), SCAN_FIELDS=baseline.SCAN_FIELDS)
        body = (functions(HERE / 'npx_head_protection.py', ('summary',)),
                *map(getsource, (baseline.normalized.identity_key, massbank.label_data, baseline.detached.grade_truths,
                                 baseline.raw_audit, assess, grade)), f'grade({blind_pin!r})')
        mounts = [massbank.BASE_REF, STRICT_REF, constants['BLIND_REF'], massbank.LABEL_REF]
        slug, outputs = SLUG + '-score', [RESULT]
    prelude = ('import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
               'from io import BytesIO,StringIO\nfrom math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    code = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'],
                        '\n'.join(f'{name}={value!r}' for name, value in constants.items()), *shared, *body)) + '\n'
    compile(code, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, metadata, code.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=1400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
