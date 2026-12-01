"""Blindly test the archived C41 cross-formula challenger against the v80 head."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import cross_adduct_mass_coverage as precursor
import e180121_v80_c41_recovery as c41_recovery
import mb110_maxsim_deep_grade as detached
import mb110_maxsim_deep_recall as normalized
import mb110_v80_c41_recovery as archive
import mb110_v80_deep_c34_score as massbank
import mb110_v80_first_formula_physics as native
import sim_pair_real_blind as measured
import v80_split_acquisition_physics as split
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from riken80_v80_archived_pooled_head import emit


HERE = Path(__file__).resolve().parent
OWNER = archive.OWNER
SLUG = 'enveda-075-mb110-c41-cross-formula-swap'
BLIND_REF = f'{OWNER}/{SLUG}-blind/1'
SEAL, PLAN, RESULT = (f'mb110_c41_cross_formula_swap_{part}.json' for part in ('seal', 'plan', 'score'))
ARMS = ('stock', 'swap', 'mass_window', 'dual_score', 'shifted_score', 'other_cross_formula')
PPM = 10e-6
POLICY = (
    'On the frozen MassBank110 v80 stock, swap its first literal only with the original C41 head if that '
    'same metric identity already occupies stock positions 2–5 and has a different exact neutral formula. '
    'Allow only the measured-source verified weak-library, APEX exclusion, nonproxy and exact peak-mirror '
    'stratum. Preserve the entire literal multiset and width. Segment by original acquisition without '
    'imputing or excluding an energy shape from the primary arm. The separate mass-window arm requires '
    'the challenger to be within 10 ppm of every supported measured neutral precursor. Dual-score and '
    'circular pair-shifted variants reuse the original finite ICEBERG/GLACIER arrays. The same-slate '
    'negative comparator chooses the nearest other stock rank in 2–5 with a different formula. Report '
    'MAIN and Engine2 preferences independently of the action and separately grade source, acquisition '
    'and scaffold strata. This candidate was motivated by outcomes on this MassBank panel and E180121; '
    'the new blind plan prevents label input, while its grade is retrospective on this panel.'
)


def acquisition_segment(scans):
    groups = {(str(row['instrument']).casefold(), row['adduct'], row['mode']) for row in scans}
    energies = [native_key(row) for row in scans]
    if len(groups) != 1:
        return 'mixed_instrument_adduct_or_polarity'
    if all(energies) and len({item[0] for item in energies}) == 1:
        distinct = len({item[1] for item in energies})
        return 'distinct_measured_scalar' if distinct > 1 else 'one_recorded_scalar_setting'
    if all(energies):
        return 'mixed_recorded_energy_units'
    if any(isinstance(row['ce_ev'], (tuple, list)) and len(row['ce_ev']) > 1 for row in scans):
        return 'includes_multi_value_ev'
    if any(energies):
        return 'partial_parseable_scalar'
    return ('recorded_energy_other_encoding' if any(row['ce_orig'] is not None or row['ce_ev'] is not None
                                                     for row in scans) else 'no_recorded_energy')


def exchange(slates, slot, expected):
    order = slates.copy()
    if slot:
        if not 2 <= slot <= 5 or len(order) != expected:
            raise ValueError('A nomination is outside the frozen first-five window')
        order[0], order[slot - 1] = order[slot - 1], order[0]
    if Counter(order) != Counter(slates):
        raise ValueError('The literal candidate multiset changed')
    return order


def mass_window(smiles, scans):
    info = chemistry(smiles)
    if info is None:
        return False
    centers = [scan['prec'] - SHIFTS[scan['adduct']] for scan in scans if scan['adduct'] in SHIFTS
               and finite_score(scan['prec']) and scan['prec'] > SHIFTS[scan['adduct']]]
    return bool(centers) and all(abs(info[1] - center) <= PPM * center for center in centers)


def preference(order, incumbent, challenger, identify):
    ranks = {key: i for i, literal in reversed(list(enumerate(order, 1)))
             if (key := identify(literal)) is not None}
    old, new = ranks.get(incumbent), ranks.get(challenger)
    if old is None or new is None:
        return 'only_c41_challenger' if new else 'only_stock_head' if old else 'neither'
    return 'c41_challenger' if new < old else 'stock_head'


def nominate(mid, data, case, identify):
    stock = data['stock'][mid]
    original = data['c41'][mid]['pc']
    branches = data['branches'][mid]
    if (branches['pubchem'] != original or not set(original) <= set(data['c34'][mid]['pc'])
            or len(stock) != 25 or stock != case['stock']):
        raise ValueError('The original v80 candidate lineage or literal slate changed')
    keys = list(map(identify, stock))
    if None in keys or len(set(keys)) != len(keys):
        raise ValueError('The original stock has an invalid metric identity')
    scans = data['requests']['ice'][mid]['spectra']
    exact = measured_matches(scans, case['scans'])
    if (data['library'][mid] >= LIBRARY) is not case['protected']:
        raise ValueError('The independent APEX and library guard disagree')
    row = dict(slots=dict.fromkeys(ARMS, 0), same_peak_mirror=exact, scans=len(scans),
               acquisition=acquisition_segment(scans), main='not_applicable', engine2='not_applicable',
               candidate_in_precursor_window=False, scoreable=False, stratum='no_cross_formula_top5')
    if not original or (key := identify(original[0])) not in keys[1:5]:
        return dict(row, reason='c41_head_outside_stock_2_5')
    position = keys.index(key)
    old_formula, challenger_formula = (formula(stock[i]) for i in (0, position))
    if not old_formula or not challenger_formula or old_formula == challenger_formula:
        return dict(row, reason='same_or_unsupported_formula')
    row['stratum'] = 'different_formula_top5'
    row.update(main=preference(branches['main'], keys[0], key, identify),
               engine2=preference(branches['engine2'], keys[0], key, identify),
               candidate_in_precursor_window=mass_window(stock[position], scans))
    if case['protected'] or mid in data['proxies'] or not exact:
        return dict(row, reason='protected_library_proxy_or_peak_mirror')
    scores = [{literal: score for literal, score in data['scores'][name][mid].items() if finite_score(score)}
              for name in MODELS]
    common, native, wrong = common_decision(mid, stock[0], stock[position], *scores)
    other = min((i for i in range(1, 5) if i != position and formula(stock[i]) not in (None, old_formula)),
                key=lambda i: (abs(i - position), i), default=None)
    slot = position + 1
    row['slots'] = dict(stock=0, swap=slot, mass_window=slot if row['candidate_in_precursor_window'] else 0,
                        dual_score=slot if native else 0, shifted_score=slot if wrong else 0,
                        other_cross_formula=other + 1 if other is not None else 0)
    return dict(row, reason='eligible', scoreable=common is not None)


def blind():
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3' or any(any(inputs.rglob(name)) for name in ('labels.parquet', 'score_labels.parquet')):
        raise ValueError('The fixed replay requires metric RDKit and truth-free inputs')
    data, mirror = verified_archive(), load_measured()
    if data['stock'].keys() != mirror.keys() or len(mirror) != CASES:
        raise ValueError('The archive and measured mirror differ in membership')
    identify = identity_function()
    rows = {mid: nominate(mid, data, mirror[mid], identify) for mid in sorted(mirror)}
    action_counts, by_acquisition = Counter(), defaultdict(Counter)
    for mid, row in rows.items():
        stock = data['stock'][mid]
        for name, slot in row['slots'].items():
            ordered = exchange(stock, slot, len(stock))
            action_counts[name] += ordered != stock
        by_acquisition[row['acquisition']].update(cases=1, cross_formula=row['stratum'] == 'different_formula_top5',
                                                  swapped=bool(row['slots']['swap']))
    report = dict(status='sealed', cases=CASES, scans=SCANS, no_labels=True, new_model_requests=0,
                  competition_submission=False, policy=POLICY, stock_sha256=STOCK_PIN, config=CONFIG,
                  plan_sha256=emit(out / PLAN, rows), same_peak_mirror=sum(r['same_peak_mirror'] for r in rows.values()),
                  cross_formula_top5=sum(r['stratum'] == 'different_formula_top5' for r in rows.values()),
                  actions=dict(action_counts), acquisition={k: dict(v) for k, v in by_acquisition.items()})
    print(json.dumps(dict(aggregate_sha256=emit(out / SEAL, report), actions=dict(action_counts))), flush=True)


def assess(rows):
    if not rows:
        return dict(cases=0)
    result = dict(cases=len(rows), actions={arm: sum(bool(row['slots'][arm]) for row in rows) for arm in ARMS},
                  scaffold_groups=len({row['scaffold'] for row in rows}), metrics={})
    pairs = [(name, 'stock') for name in ARMS]
    pairs.append(('dual_score', 'shifted_score'))
    if all(row['slots']['other_cross_formula'] for row in rows):
        pairs.append(('swap', 'other_cross_formula'))
    for arm, reference in pairs:
        item = summary(rows, arm, reference)
        for cutoff in item['cutoffs'].values():
            cutoff.update(gained=len(cutoff['gained']), lost=len(cutoff['lost']))
        result['metrics'][f'{arm}_vs_{reference}'] = item
    return result


def grade(pin):
    path = file_for(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(path, pin))
    if ((seal['status'], seal['policy'], seal['cases'], seal['scans'], seal['no_labels'], seal['config'],
         seal['new_model_requests'], seal['competition_submission'], seal['stock_sha256'])
            != ('sealed', POLICY, CASES, SCANS, True, CONFIG, 0, False, STOCK_PIN)):
        raise ValueError('Expected the independent exact prediction seal')
    plans = json.loads(checked(path.with_name(PLAN), seal['plan_sha256']))
    data, mirror = verified_archive(), load_measured()
    source_parity = raw_audit(data)
    truths, stock = grade_truths(inputs)
    if not plans.keys() == truths.keys() == source_parity.keys() == mirror.keys() or data['stock'] != stock:
        raise ValueError('Original grade and blind cohorts differ in membership')
    labels = label_data(file_for(inputs, LABEL_REF, 'labels.parquet').parent, read_bytes=checked)
    target = {row['molecule_id']: row for row in labels}
    identify = identity_function()
    rows, action_counts = [], Counter()
    for mid, proposal in plans.items():
        if (proposal != nominate(mid, data, mirror[mid], identify)
                or any(proposal['slots'].values()) and not source_parity[mid]):
            raise ValueError('An action did not reproduce the sealed plan and original measured scan order')
        old = stock[mid]
        truth = identify(target[mid]['truth_smiles'])
        ranks = {}
        for name, slot in proposal['slots'].items():
            order = [identify(literal) for literal in exchange(old, slot, len(old))]
            ranks[name] = order.index(truth) + 1 if truth in order else 0
            action_counts[name] += bool(slot)
        label = target[mid]
        if (ranks['stock'], label['source'], label['scaffold']) != CONTROL[mid] or any(
                bool(rank) != bool(ranks['stock']) or (0 < rank <= 5) != (0 < ranks['stock'] <= 5)
                for rank in ranks.values()):
            raise ValueError('The detached baseline rank or protected top-five membership changed')
        rows.append(dict(molecule_id=mid, source=label['source'], scaffold=label['scaffold'], **proposal, **ranks))
    if dict(action_counts) != seal['actions']:
        raise ValueError('Plan and terminal action counts diverge')
    active = [row for row in rows if row['slots']['swap']]
    scaffold_sizes = Counter(row['scaffold'] for row in rows)
    groups = dict(all=rows, cross_formula=[r for r in rows if r['stratum'] == 'different_formula_top5'],
                  eligible=active, alternative_matched=[r for r in active if r['slots']['other_cross_formula']],
                  panel_unique_scaffold=[r for r in active if r['scaffold'] and scaffold_sizes[r['scaffold']] == 1])
    for column in ('source', 'acquisition', 'main', 'engine2'):
        for value in sorted({r[column] for r in active}):
            groups[f'{column}:{value}'] = [r for r in active if r[column] == value]
    report = dict(status='scored', cases=CASES, scans=SCANS, original_rank_parity=len(rows),
                  independent_full_order_raw_parity=sum(source_parity.values()), blind_seal_sha256=pin,
                  policy=POLICY, no_individual_rows=True, new_model_requests=0, competition_submission=False,
                  groups={name: assess(group) for name, group in groups.items()})
    print(json.dumps(dict(aggregate_sha256=emit(out / RESULT, report)), allow_nan=False), flush=True)


def build(stage, out, blind_pin=None, version=1):
    if (stage == 'blind' and version != 1) or version not in (1, 2):
        raise ValueError('Only a score-only retry may follow the original blind version')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('SEAL', 'PLAN', 'RESULT', 'ARMS', 'POLICY', 'PPM', 'BLIND_REF')}
    constants.update(CONFIG=archive.source_config(), CASES=native.CASES, SCANS=native.SCANS, MODELS=native.MODELS,
                     LIBRARY=native.LIBRARY, BASE_REF=massbank.BASE_REF, STOCK_REF=massbank.BASE_REF,
                     BASE_STOCK_PIN=massbank.BASE_STOCK_PIN, STOCK_PIN=massbank.BASE_STOCK_PIN,
                     MEASURED_SEAL=measured.SEAL, MEASURED_ROWS=measured.SPECTRA, SHIFTS=precursor.SHIFTS)
    shared = (
        functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates')),
        functions(HERE / 'v80_depth_apply.py', ('finite_score',)), functions(HERE / 'v80_depth_forward.py', ('read_native',)),
        functions(HERE.parent / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'e18096_v80_c41_physical_head.py', ('formula',)),
        *map(getsource, (native.load_archive, archive.verified_archive, normalized.case_digest, measured.acquisition,
                         archive.load_measured, archive.measured_matches, precursor.chemistry, split.native_key,
                         c41_recovery.common_decision, emit, acquisition_segment, exchange, mass_window, preference, nominate)),
    )
    mounts = [massbank.BASE_REF, archive.MEASURED_REF]
    if stage == 'blind':
        body, suffix, outputs = (getsource(blind), 'blind()'), '-blind', [SEAL, PLAN]
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Independent scoring requires the verified blind seal pin')
        constants.update({k: getattr(massbank, k) for k in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES')})
        constants.update(CONTROL=massbank.frozen_control(), SCAN_FIELDS=archive.SCAN_FIELDS)
        body = (functions(HERE / 'npx_head_protection.py', ('summary',)),
                *map(getsource, (normalized.identity_key, massbank.label_data, detached.grade_truths,
                                 archive.raw_audit, assess, grade)), f'grade({blind_pin!r})')
        mounts.extend((BLIND_REF, massbank.LABEL_REF))
        suffix, outputs = '-score', [RESULT]
    slug = SLUG + suffix
    prelude = ('import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
               'from io import BytesIO,StringIO\nfrom math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    code = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'],
                         '\n'.join(f'{k}={v!r}' for k, v in constants.items()), *shared, *body)) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=1200), version=version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    parser.add_argument('--version', type=int, default=1)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
