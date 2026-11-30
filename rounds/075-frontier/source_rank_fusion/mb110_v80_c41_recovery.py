"""Transfer the frozen E180121 C41 head rule to the original MassBank110 v80 terminal."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_recovery as recovery
import mb110_maxsim_deep_grade as detached
import mb110_maxsim_deep_recall as normalized
import mb110_v80_deep_c34_score as massbank
import mb110_v80_first_formula_physics as physics
import sim_pair_real_blind as measured
import v80_split_acquisition_physics as split
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from riken80_v80_archived_pooled_head import emit


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'qingyu1232'
SLUG = 'enveda-075-mb110-v80-c41-recovery'
SEAL, PLAN, RESULT = (f'mb110_v80_c41_recovery_{part}.json' for part in ('seal', 'plan', 'score'))
STRATA = recovery.STRATA
ARMS = recovery.ARMS
MEASURED_REF = f'{OWNER}/{normalized.BLIND_MIRROR_SLUG}/1'
POLICY = (
    'Apply the fixed E180121 C41-head strata, full distinct-energy acquisition guard, two-lane top-two and '
    '5% q90–q10 decision and paired circular control to the original source-masked MassBank110 v80 terminal. '
    'No comparable independent strict H1 plan exists on this panel, so preserve the original stock as the reference. '
    'Both APEX sources were masked by construction. Protect the original weak-library and nonproxy guard. '
    'Require exact agreement of original ordered native request bytes between the workers and the full anonymous '
    'acquisition mirror on physical peaks, precursor and recorded energy profile. Detached grading separately '
    'validates the original raw source order and all native fields. No new scorer requests and labels stay detached.'
)
SCAN_FIELDS = {
    'mz': 'ms2_mzs', 'it': 'ms2_normalized_intensities', 'prec': 'precursor_mz', 'adduct': 'adduct',
    'mode': 'ionization_mode', 'instrument': 'instrument_type', 'ce_ev': 'collision_energy_ev',
    'ce_orig': 'collision_energy_orig', 'ce_units': 'collision_energy_orig_units',
}


def source_config():
    source = json.loads((REFS / '075-mb110-v80-c43-restore-blind-2026-11-30.json').read_bytes())
    mirror = json.loads((REFS / '075-mb110-maxsim-deep-measured-2026-11-30.json').read_bytes())
    known = json.loads((REFS / '075-sim-pair-real-blind-2026-11-30.json').read_bytes())
    archived = physics.source_pins()
    if (source['status'], source['kaggle_status'], source['result']['config']['archive'], source['kernel_sources']) != (
            'VERIFIED_BLIND', 'COMPLETE', archived, [massbank.BASE_REF]):
        raise ValueError('Missing completed archive parity under the target owner')
    if ((mirror['status'], mirror['kernel_status'], mirror['ref'], mirror['source_ref'], mirror['source_query_sha256'],
         mirror['no_labels'], mirror['cases'], mirror['scans']) !=
            ('VERIFIED', 'COMPLETE', MEASURED_REF, massbank.BASE_REF, archived['query'], True, 110, 170)
            or known['status'] != 'VERIFIED' or known['result']['inputs']['mb110'] != known['package']['inputs']['mb110']):
        raise ValueError('Missing immutable measured mirror of the exact blind input bytes')
    return dict(archive=archived, lanes=source['result']['config']['lanes'], measured_ref=MEASURED_REF,
                measured_pin=mirror['seal_sha256'], measured_sha256=mirror['output_sha256'],
                measured_bytes=mirror['output_bytes'], measured_cases=mirror['case_sha256'],
                measured_sources=known['result']['inputs']['mb110'])


def load_measured():
    spot = file_for(inputs, CONFIG['measured_ref'], MEASURED_SEAL)
    seal = json.loads(checked(spot, CONFIG['measured_pin']))
    if ((seal['status'], seal['no_labels'], seal['competition_submission'], seal['new_model_requests'], seal['inputs'])
            != ('sealed', True, False, 0, {'mb110': CONFIG['measured_sources']})
            or seal['output'] != dict(file=MEASURED_ROWS, sha256=CONFIG['measured_sha256'], bytes=CONFIG['measured_bytes'])
            or (seal['counts']['mb110']['cases'], seal['counts']['mb110']['scans']) != (CASES, SCANS)):
        raise ValueError('The same-owner measured mirror no longer binds its exact v80 inputs')
    panels = json.loads(checked(spot.with_name(MEASURED_ROWS), CONFIG['measured_sha256']))
    if set(panels) != {'mb110'} or case_digest(panels['mb110']) != CONFIG['measured_cases']:
        raise ValueError('The original measured MassBank cases failed their SHA-256')
    return panels['mb110']


def measured_matches(scans, mirror):
    def native_signature(scan):
        return acquisition({'instrument_type': scan['instrument'], 'adduct': scan['adduct'],
                            'collision_energy_ev': scan['ce_ev'], 'collision_energy_orig': scan['ce_orig'],
                            'collision_energy_orig_units': scan['ce_units']})

    by_scan = [(sid, scan) for sid, scan in enumerate(scans)]
    raw = sorted((native_signature(scan), scan['prec'], scan['mz'], scan['it']) for _, scan in by_scan)
    frozen = sorted(((item['signature'][0], item['signature'][1], item['signature'][2], tuple(item['signature'][3])),
                     item['mass'], *item['peaks']) for item in mirror)
    return raw == frozen


def verified_archive():
    data = load_archive(inputs, CONFIG['archive'])
    folder = file_for(inputs, BASE_REF, 'mb110_koushik_seal.json').parent
    for lane in CONFIG['lanes'].values():
        for name, expected in lane.items():
            checked(folder / name, expected)
    return data


def propose(mid, literals, c41, archive, case, identify):
    incumbent, shortlist = literals[0], c41['pc']
    keys = [identify(literal) for literal in literals]
    early = list(dict.fromkeys(key for literal in shortlist if (key := identify(literal)) is not None))
    candidate = shortlist[0] if shortlist else None
    candidate_key = identify(candidate) if candidate else None
    if len(keys) != 25 or None in keys or len(set(keys)) != 25 or len(early) > 25:
        raise ValueError('Original terminal or raw C41 has an invalid identity budget')
    position, stratum = None, 'same_missing_or_local'
    if candidate_key is not None:
        position = keys.index(candidate_key) if candidate_key in keys else None
        if position is None:
            stratum = 'absent'
        elif position >= 5:
            stratum = 'terminal_6_25'
        elif position > 0 and (formula(incumbent) and formula(literals[position])
                               and formula(incumbent) != formula(literals[position])):
            stratum = 'different_formula_top5'
    if stratum in STRATA and (not early or early[0] != candidate_key):
        raise ValueError('Archived C41 candidate differs from original rank-one identity')
    observed = archive['requests']['ice'][mid]['spectra']
    exact_peaks = measured_matches(observed, case['scans'])
    if case['stock'] != literals or (archive['library'][mid] >= LIBRARY) is not case['protected']:
        raise ValueError('Measured mirror stock or weak-library classification disagrees with v80')
    guarded = stratum in STRATA and not case['protected'] and mid not in archive['proxies']
    entries = list(enumerate(observed))
    selected = selected_scans(entries) if guarded and exact_peaks else []
    exact = bool(selected and selected == entries)
    support, real, shuffled = None, False, False
    if exact:
        challenger = candidate if position is None else literals[position]
        ice, glacier = ({key: value for key, value in archive['scores'][model][mid].items() if finite_score(value)}
                        for model in MODELS)
        support, real, shuffled = common_decision(mid, incumbent, challenger, ice, glacier)
    return dict(orders={name: list(map(identity_digest, values)) for name, values in make_orders(
                    keys, early, 0, stratum, guarded and exact, real, shuffled).items() if name != 'h1'},
                c41_head=identity_digest(candidate_key) if candidate_key is not None else None,
                stratum=stratum, guarded=guarded, exact=exact, common=support, real=real, shuffled=shuffled,
                exact_peaks=exact_peaks)


def blind():
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3' or any(any(inputs.rglob(name)) for name in ('labels.parquet', 'score_labels.parquet')):
        raise ValueError('Original RDKit and truth-free blind mounts are required')
    data = verified_archive()
    measured = load_measured()
    if data['stock'].keys() != measured.keys() or len(data['stock']) != CASES:
        raise ValueError('The v80 and anonymous measured rosters do not match')
    identify = identity_function()
    rows, counts = {}, defaultdict(Counter)
    for mid, order in data['stock'].items():
        if (data['branches'][mid]['pubchem'] != data['c41'][mid]['pc']
                or not set(data['c41'][mid]['pc']) <= set(data['c34'][mid]['pc'])):
            raise ValueError('The original C41 order does not agree with the C34/fusion lineage')
        row = propose(mid, order, data['c41'][mid], data, measured[mid], identify)
        rows[mid] = row
        counts[row['stratum']].update(cases=1, guarded=row['guarded'], physical_exact=row['exact_peaks'],
                                     acquisition_exact=row['exact'], scoreable=row['common'] is not None,
                                     real=row['real'], shuffled=row['shuffled'])
    report = dict(status='sealed', cases=CASES, scans=SCANS, policy=POLICY, config=CONFIG, stock_sha256=BASE_STOCK_PIN,
                  plan_sha256=emit(out / PLAN, rows), counts={name: dict(item) for name, item in counts.items()},
                  exact_peak_query_groups=sum(row['exact_peaks'] for row in rows.values()),
                  no_labels=True, competition_submission=False, new_model_requests=0)
    print(json.dumps(dict(seal_sha256=emit(out / SEAL, report), report=report)), flush=True)


def raw_audit(data):
    import pyarrow.parquet as pq

    query = file_for(inputs, LABEL_REF, 'pipeline_queries.parquet')
    rows = pq.read_table(BytesIO(checked(query, QUERIES_PIN)), columns=['molecule_id', 'spectrum_id', *SCAN_FIELDS.values()])
    if rows.num_rows != SCANS or len(set(rows['spectrum_id'].to_pylist())) != SCANS:
        raise ValueError('Original MassBank source scan denominator changed')
    original = defaultdict(list)
    for row in rows.to_pylist():
        original[row['molecule_id']].append({field: row[column] for field, column in SCAN_FIELDS.items()})
    if original.keys() != data['requests']['ice'].keys():
        raise ValueError('Original independent source has a different query roster')
    return {mid: scans == data['requests']['ice'][mid]['spectra'] for mid, scans in original.items()}


def assess_group(rows):
    if not rows:
        return dict(cases=0)
    comparisons = [('stock', 'stock'), *((name, 'stock') for name in ARMS if name not in ('h1', 'stock')),
                   ('real_rank1', 'shuffle_rank1'), ('real_absent_rank2', 'shuffle_absent_rank2')]
    results = {}
    for arm, baseline in comparisons:
        item = summary(rows, arm, baseline)
        for value in item['cutoffs'].values():
            value.update(gained=len(value['gained']), lost=len(value['lost']))
        item.update(actions=sum(row['changed'][arm, baseline] for row in rows),
                    stock_miss_recovered=sum(not row['stock'] and bool(row[arm]) for row in rows))
        results[f'{arm}_vs_{baseline}'] = item
    reach = {}
    for name, group in (('all', rows), ('guarded', [row for row in rows if row['guarded']]),
                        ('exact', [row for row in rows if row['exact']]),
                        ('scoreable', [row for row in rows if row['scoreable']])):
        true_heads = [row for row in group if row['c41_head_true']]
        reach[name] = dict(cases=len(group), true_early_heads=len(true_heads),
                           stock_misses=sum(not row['stock'] for row in true_heads),
                           potential_mrr25_gain=sum(1. - (1. / row['stock'] if row['stock'] else 0.)
                                                    for row in true_heads) / len(rows))
    return dict(cases=len(rows), metrics=results, reach=reach)


def grade(pin):
    path = file_for(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(path, pin))
    if ((seal['status'], seal['policy'], seal['cases'], seal['scans'], seal['no_labels'], seal['config'])
            != ('sealed', POLICY, CASES, SCANS, True, CONFIG) or seal['competition_submission']
            or seal['new_model_requests'] or seal['stock_sha256'] != BASE_STOCK_PIN):
        raise ValueError('Detached scoring requires the completed exact blind proof')
    plans = json.loads(checked(path.with_name(PLAN), seal['plan_sha256']))
    data = verified_archive()
    exact = raw_audit(data)
    truths, stock = grade_truths(inputs)
    if plans.keys() != truths.keys() or data['stock'] != stock or any(row['exact'] and not exact[mid] for mid, row in plans.items()):
        raise ValueError('An eligible original lane did not reproduce all measured fields in source order')
    labels = label_data(file_for(inputs, LABEL_REF, 'labels.parquet').parent, read_bytes=checked)
    target = {row['molecule_id']: row for row in labels}
    identify = identity_function()
    rows = []
    arms = tuple(name for name in ARMS if name != 'h1')
    for mid, row in plans.items():
        slates = row['orders']
        if (set(slates) != set(arms) or slates['stock'] != [identity_digest(identify(literal)) for literal in stock[mid]]
                or any(len(values) != 25 or len(set(values)) != 25 for name, values in slates.items() if name != 'raw_c41')):
            raise ValueError('Unexpected fixed source candidate identities or detached slate widths')
        label = target[mid]
        truth = identity_digest(identify(label['truth_smiles']))
        ranks = {arm: values.index(truth) + 1 if truth in values else 0 for arm, values in slates.items()}
        if (ranks['stock'], label['source'], label['scaffold']) != CONTROL[mid]:
            raise ValueError('The original independent reference rank changed')
        rows.append(dict(molecule_id=mid, source=label['source'], scaffold=label['scaffold'], **ranks,
                         stratum=row['stratum'], guarded=row['guarded'], exact=row['exact'],
                         scoreable=row['common'] is not None, c41_head_true=row['c41_head'] == truth,
                         changed={(arm, other): slates[arm] != slates[other] for arm in arms for other in arms}))
    groups = dict(all=rows, **{name: [r for r in rows if r['stratum'] == name] for name in STRATA})
    groups.update({name: [r for r in rows if r['source'] == name] for name in SOURCES})
    report = dict(status='scored', cases=CASES, scans=SCANS, no_individual_rows=True, competition_submission=False,
                  new_model_requests=0, policy=POLICY, original_rank_parity=len(rows), stock_sha256=BASE_STOCK_PIN,
                  blind_seal_sha256=pin, independent_full_order_raw_parity=sum(exact.values()),
                  all_guard_eligible_raw_parity=all(exact[mid] for mid, plan in plans.items() if plan['exact']),
                  panels={name: assess_group(group) for name, group in groups.items()})
    print(json.dumps(dict(aggregate_sha256=emit(out / RESULT, report), cases=CASES)), flush=True)


def build(stage, out, blind_pin=None):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants = {name: globals()[name] for name in ('SEAL', 'PLAN', 'RESULT', 'POLICY', 'STRATA', 'ARMS', 'SCAN_FIELDS')}
    constants.update(CONFIG=source_config(), CASES=physics.CASES, SCANS=physics.SCANS, MODELS=physics.MODELS,
                     LIBRARY=physics.LIBRARY, BASE_REF=massbank.BASE_REF, STOCK_REF=massbank.BASE_REF,
                     BASE_STOCK_PIN=massbank.BASE_STOCK_PIN, STOCK_PIN=massbank.BASE_STOCK_PIN)
    shared = (functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates')),
              functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
              functions(HERE / 'v80_depth_forward.py', ('read_native',)),
              functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
              functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
              *map(getsource, (physics.load_archive, verified_archive, recovery.identity_digest, emit)))
    if stage == 'blind':
        constants.update(MEASURED_SEAL=measured.SEAL, MEASURED_ROWS=measured.SPECTRA)
        body = (functions(HERE / 'e18096_v80_c41_physical_head.py', ('formula',)),
                *map(getsource, (normalized.case_digest, measured.acquisition, load_measured, measured_matches,
                                  split.native_key, split.selected_scans, recovery.common_decision, recovery.make_orders,
                                  propose, blind)), 'blind()')
        mounts, slug, outputs = [massbank.BASE_REF, MEASURED_REF], SLUG + '-blind', [SEAL, PLAN]
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Scoring requires the signed completed blind digest')
        constants.update({n: getattr(massbank, n) for n in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES')})
        constants.update(BLIND_REF=f'{OWNER}/{SLUG}-blind/1', CONTROL=massbank.frozen_control())
        body = (functions(HERE / 'npx_head_protection.py', ('summary',)),
                *map(getsource, (normalized.identity_key, massbank.label_data, detached.grade_truths,
                                  raw_audit, assess_group, grade)), f'grade({blind_pin!r})')
        mounts, slug, outputs = [massbank.BASE_REF, constants['BLIND_REF'], massbank.LABEL_REF], SLUG + '-score', [RESULT]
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
                         new_model_requests=0, device='CPU', timeout_seconds=1200))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
