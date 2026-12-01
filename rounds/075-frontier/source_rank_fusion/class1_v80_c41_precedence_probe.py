"""Package a source-masked known-structure stress check for C41 priority."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

import class1_v4_rank_replay as class1
import production_v80_c41_precedence as production
from pluskal_v80_acquisition_archive import write_package
from production_v80_archived_pooled_head import PHYSICAL_FIELDS
from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-class1-v80-c41-precedence'
BLIND_VERSION = 2
SEAL = 'class1_v80_c41_precedence_seal.json'
ORDERS = 'class1_v80_c41_precedence_orders.json'
SCORE = 'class1_v80_c41_precedence_score.json'
POLICY = ('Known official-train structures, acquisition source enveda-np-examples. Use the archived v80 stock, '
          'original C41 and true source-masked APEX replay. Only change queries accepted by the production '
          'acquisition, effective-scan, APEX, library and candidate-width conditions. Stepped or range eV is '
          'counted for coverage only. No model call or competition submission. Source-masked known-structure '
          'stress check, with unresolved checkpoint exposure.')


def energy_shape(scan):
    if str(scan['ce_units']).strip().casefold() != 'ev':
        return 'missing_or_other_unit'
    key = native_key(scan)
    ev = scan['ce_ev']
    if key is not None and isinstance(ev, (list, tuple)) and list(ev) == [key[1]]:
        return 'scalar_20_40_60_ev' if key[1] in ENERGIES else 'scalar_other_ev'
    raw = str(scan['ce_orig'])
    if (len(re.findall(r'\d+(?:\.\d+)?', raw)) >= 2
            or isinstance(ev, (list, tuple)) and len(ev) >= 2):
        return 'stepped_or_range_ev'
    return 'unverified_scalar_ev'


def predict(out, pins):
    import pandas as pd

    if any(p.name in ('score_labels.parquet', 'class1_c41_frozen_labels.parquet')
           for p in Path('/kaggle/input').rglob('*.parquet')):
        raise ValueError('Blind replay cannot mount independent labels')
    archive = mounted(pins['gpu_ref'].split('/')[1], GPU_SEAL).parent
    gpu = json.loads(payload(archive / GPU_SEAL, pins['gpu_pin']))
    rank_path = mounted(pins['rank_ref'].split('/')[1], RANK_SEAL)
    rank = json.loads(payload(rank_path, pins['rank_pin']))
    apex_path = mounted(pins['apex_ref'].split('/')[1], APEX_SEAL)
    apex = json.loads(payload(apex_path, pins['apex_pin']))
    if ((gpu['status'], gpu['queries'], gpu['queries_sha256'], gpu['virtual']['failures'],
         rank['stock_exact'], rank['query_sha256'], rank['gpu_sha256'], rank['apex_sha256'],
         rank['both_sources_verified'], apex['status'], apex['gpu_ref'], apex['gpu_seal_sha256'],
         apex['queries_sha256'], apex['both_sources_verified'], apex['matched_original_heads'])
            != ('sealed', CASES, QUERY_SHA, 0, CASES, QUERY_SHA, pins['gpu_pin'], pins['apex_pin'],
                True, 'sealed', pins['gpu_ref'], pins['gpu_pin'], QUERY_SHA, True, CASES)):
        raise ValueError('Archived stock and dual-source APEX do not bind the same complete run')

    def archived(name):
        expected = {sources[name] for sources in (gpu['hashes'], rank['original_snapshots'],
                                                   apex['input_sha256'], pins['run_files']) if name in sources}
        if len(expected) != 1:
            raise ValueError(f'Missing or inconsistent seal for {name}')
        return payload(archive / name, expected.pop())

    stock_raw = archived('koushik_stock.csv')
    stock = rankings(stock_raw)
    ids = set(stock)
    before_apex = rankings(archived('submission_pre_apex_extlib.csv'))
    post_apex = rankings(payload(apex_path.with_name('class1_v4_apex_rankings.csv'), apex['rankings_sha256']))
    pre_vt = rankings(archived('submission_before_vt.csv'))
    c41 = json.loads(archived('e004_candidate_inputs.json'))['pubchem']
    engine = json.loads(archived('v43_execution_receipt.json'))
    verification = json.loads(archived('e004_verification.json'))
    run = json.loads(archived('execution_receipt.json'))
    actual = (run['source_sha256'], run['is_full_run'], run['processed_molecules'], engine['scoring_rerun'],
              engine['main_errors'], engine['placeholder_rows'], engine['test']['sha256'],
              engine['processed_test']['sha256'], len(engine['processed_ids']), verification['main_rdkit'])
    if (actual != (pins['inner_sha256'], True, CASES, True, 0, 0, QUERY_SHA, QUERY_SHA, CASES, '2026.03.3')
            or not ids == set(engine['processed_ids']) == before_apex.keys() == post_apex.keys()
            == pre_vt.keys() == c41.keys() or len(ids) != CASES
            or verification['hashes']['e004_candidate_inputs.json'] != rank['original_snapshots']['e004_candidate_inputs.json']):
        raise ValueError('Expected exact frozen full original C41 and stock rankings')
    actions = json.loads(payload(apex_path.with_name('class1_v4_apex_observed.json'), apex['observed_sha256']))
    observed = actions['observed']
    if (actions['both_sources_verified'] is not True or not observed.keys() <= ids
            or len(observed) != apex['observed_queries'] or sum(observed.values()) != apex['observed_promotions']
            or any(type(flag) is not bool or flag != (before_apex[mid][0] != post_apex[mid][0])
                   for mid, flag in observed.items())):
        raise ValueError('Dual-source original APEX calls no longer reproduce')
    stages = {stage: json.loads(archived(f'{stage}_audit.json')) for stage in ('uniq', 'npx', 'e180x')}
    if (stages['uniq']['status'] != 'applied' or stages['e180x']['status'] != 'applied'
            or stages['npx']['status'] != 'gate failed: original bytes kept'
            or (archive / 'submission_pre_npx.csv').is_file()):
        raise ValueError('Original Class1 postprocessing differs from its independently replayed path')
    fields_path = mounted(pins['query_ref'].split('/')[1], 'class1_anonymous_queries.parquet')
    payload(fields_path, QUERY_SHA)
    effective_path = archive / 'effective_query_spectra.parquet'
    effective_pin = pins['run_files']['effective_query_spectra.parquet']
    payload(effective_path, effective_pin)
    measured, effective = measured_scans(fields_path, ids), measured_scans(effective_path, ids)
    if measured.keys() != ids or effective.keys() != ids or sum(map(len, measured.values())) != SCANS:
        raise ValueError('The original and effective acquisition rosters differ')
    archived('frozen_candidate_evidence.parquet')
    evidence = pd.read_parquet(archive / 'frozen_candidate_evidence.parquet',
                               columns=['molecule_id', 'processed', 'library_max'])
    library = evidence.loc[evidence.processed].groupby('molecule_id').library_max.max().to_dict()
    identify = identity_function()
    rows, disposition, coverage = {}, Counter(), Counter()
    scan_instrument, scan_adduct, scan_energy, query_acquisition = Counter(), Counter(), Counter(), Counter()
    library_guard = Counter()
    for mid, current in sorted(stock.items()):
        domain = in_c41_domain(measured[mid])
        same = measured[mid] == effective[mid]
        scans = [scan for _, scan in measured[mid]]
        shapes = {energy_shape(scan) for scan in scans}
        instrument_ok = all(scan['instrument'] == DOMAIN[0] for scan in scans)
        adduct_ok = all(scan['adduct'] == DOMAIN[1] and scan['mode'] == DOMAIN[2] for scan in scans)
        step = 'stepped_or_range_ev' in shapes
        ramp_coverage = (instrument_ok and adduct_ok and step
                         and shapes <= {'scalar_20_40_60_ev', 'stepped_or_range_ev'})
        scan_instrument.update(str(scan['instrument']) for scan in scans)
        scan_adduct.update(str(scan['adduct']) for scan in scans)
        scan_energy.update(energy_shape(scan) for scan in scans)
        query_acquisition['instrument_outside_domain' if not instrument_ok else
                          'adduct_or_polarity_outside_domain' if not adduct_ok else
                          'mixed_energy_shapes' if len(shapes) > 1 else next(iter(shapes))] += 1
        if observed.get(mid) is None:
            protection = 'unobserved_apex'
        elif observed[mid] is True:
            protection = 'apex_promotion'
        elif not finite_score(library.get(mid)):
            protection = 'unobserved_library'
        elif library[mid] >= .825:
            protection = 'strong_library'
        else:
            protection = 'weak_library_no_apex'
        library_guard[protection] += 1
        weak = protection == 'weak_library_no_apex'
        coverage.update(native_domain=int(domain), native_effective_exact=int(domain and same),
                        apex_library_weak=int(weak), jointly_qualified=int(domain and same and weak),
                        stepped_or_range_additional_shape=int(ramp_coverage),
                        stepped_or_range_additional_effective_exact=int(ramp_coverage and same),
                        stepped_or_range_additional_joint_guard=int(ramp_coverage and same and weak))
        if not weak:
            decision, reason = current, 'protected_apex_or_library'
        elif not domain or not same:
            decision, reason = current, 'protected_acquisition'
        else:
            entry = c41[mid]
            slates = entry.get('pc') if isinstance(entry, dict) else None
            decision, reason = c41_first_order(current, slates, identify)
        if len(decision) != len(current):
            raise ValueError('Candidate budget changed')
        disposition[reason] += 1
        rows[mid] = dict(stock=current, c41_first=decision, reason=reason)
    order_pin = dump(out / ORDERS, rows)
    seal = dict(status='sealed', policy=POLICY, cases=CASES, scans=SCANS, coverage=dict(coverage),
                source='enveda-np-examples', official_train_structure_exclusion=False,
                checkpoint_exposure='unresolved', scan_instrument=dict(scan_instrument), scan_adduct=dict(scan_adduct),
                scan_energy=dict(scan_energy), query_acquisition=dict(query_acquisition), library_guard=dict(library_guard),
                counts=dict(disposition), changed=sum(row['c41_first'] != row['stock'] for row in rows.values()),
                orders_sha256=order_pin, stock_sha256=sha256(stock_raw).hexdigest(), effective_sha256=effective_pin,
                pins=pins, no_labels=True, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(aggregate_sha256=dump(out / SEAL, seal), **seal)), flush=True)


def grade(out, blind_pin, labels, guards, pins):
    import pyarrow.parquet as pq

    path = mounted(SLUG, SEAL)
    seal = json.loads(payload(path, blind_pin))
    if ((seal['status'], seal['policy'], seal['cases'], seal['scans'], seal['pins'], seal['no_labels'],
         seal['new_model_requests'], seal['competition_submission']) != ('sealed', POLICY, CASES, SCANS, pins, True, 0, False)
            or sha256(labels).hexdigest() != LABEL_SHA or sha256(guards).hexdigest() != pins['stock_score_rows']):
        raise ValueError('Expected exact blind replay and pre-existing detached labels and stock ranks')
    orders = json.loads(payload(path.with_name(ORDERS), seal['orders_sha256']))
    controls = {row['molecule_id']: row for row in csv.DictReader(StringIO(guards.decode()))}
    gold = pq.read_table(BytesIO(labels), columns=['molecule_id', 'scaffold', 'truth_smiles', 'truth_key']).to_pylist()
    if len(gold) != CASES or not orders.keys() == controls.keys() == {row['molecule_id'] for row in gold}:
        raise ValueError('Detached score roster differs')
    identify = identity_function()
    rows, dispositions = [], Counter()
    for row in gold:
        mid = row['molecule_id']
        truth = identify(row['truth_smiles'])
        stock, changed, reason = (orders[mid][field] for field in ('stock', 'c41_first', 'reason'))
        if (truth is None or truth[0] != row['truth_key'] or not 1 <= len(stock) == len(changed) <= 25
                or (reason != 'eligible' and stock != changed)):
            raise ValueError('Candidate budget, truth identity or abstention differs')
        ranks = {arm: next((i for i, smi in enumerate(order, 1) if identify(smi) == truth), 0)
                 for arm, order in (('stock', stock), ('c41_first', changed))}
        if ranks['stock'] != int(controls[mid]['stock']) or row['scaffold'] != controls[mid]['scaffold']:
            raise ValueError('Known detached Class1 stock does not reproduce per query')
        rows.append(dict(molecule_id=mid, scaffold=row['scaffold'] or mid, eligible=reason == 'eligible',
                         changed=stock != changed, **ranks))
        dispositions[reason] += 1
    if dict(dispositions) != seal['counts'] or sum(row['changed'] for row in rows) != seal['changed']:
        raise ValueError('Frozen guard and action counts differ')
    groups = dict(all=rows, eligible=[r for r in rows if r['eligible']], protected=[r for r in rows if not r['eligible']])
    metrics = {}
    for group, items in groups.items():
        if items:
            results = {arm: summary(items, arm, 'stock') for arm in ('stock', 'c41_first')}
            for scores in results.values():
                for counts in scores['cutoffs'].values():
                    counts.update(gained=len(counts['gained']), lost=len(counts['lost']))
            metrics[group] = results
    diagnostics = {key: seal[key] for key in ('source', 'official_train_structure_exclusion', 'checkpoint_exposure',
                                             'coverage', 'scan_instrument', 'scan_adduct', 'scan_energy',
                                             'query_acquisition', 'library_guard')}
    report = dict(status='scored', policy=POLICY, cases=CASES, scans=SCANS, original_rank_parity=CASES,
                  blind_seal_sha256=blind_pin, labels_sha256=LABEL_SHA, **diagnostics,
                  actions=seal['changed'], counts=seal['counts'], metrics=metrics, labels_exported=False,
                  individual_rows_exported=False, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(aggregate_sha256=dump(out / SCORE, report), **report)), flush=True)


def build(stage, out, blind_pin=None):
    base_path = REFS / '075-class1-v4-joint-replay-2026-11-29.json'
    base = json.loads(base_path.read_bytes())
    prior = json.loads((REFS / '075-0511-class1-guard-2026-11-28.json').read_bytes())
    if ((base['status'], base['gpu_status'], base['apex_status'], base['pred_status'], base['parent_gpu'],
         base['prediction']['stock_exact'], prior['manifest']['source'], prior['manifest']['truth_structure_exclusion'])
            != ('SCORED', 'COMPLETE', 'COMPLETE', 'COMPLETE', class1.GPU_REF, 48,
                'enveda-np-examples/timsTOF', False)):
        raise ValueError('Expected the completed known-structure source-masked replay')
    pins = dict(gpu_ref=class1.GPU_REF, gpu_pin=base['gpu_seal_sha256'], rank_ref=base['pred_ref'],
                rank_pin=base['pred_sha256'], apex_ref=base['apex_ref'], apex_pin=base['apex_sha256'],
                query_ref=class1.QUERY_REF, stock_score_rows=base['result']['rows_sha256'], run_files=RUN_FILES,
                inner_sha256='0f60b1b7c8bb02147387f339072affebdfdaa7c2672e0ac9ad9f391254883507')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = dict(SLUG=SLUG, SEAL=SEAL, ORDERS=ORDERS, SCORE=SCORE, POLICY=POLICY, CASES=48, SCANS=184,
                     GPU_SEAL=class1.GPU_SEAL, RANK_SEAL=class1.SEAL, APEX_SEAL=class1.APEX_SEAL,
                     QUERY_SHA=class1.QUERY_SHA, LABEL_SHA=class1.LABEL_SHA, PHYSICAL_FIELDS=PHYSICAL_FIELDS,
                     DOMAIN=production.DOMAIN, ENERGIES=production.ENERGIES)
    prelude = ('import base64,csv,json,re,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO,StringIO\n'
               'from math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    source = [prelude, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
              functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'dump', 'rankings', 'summary')),
              functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))]
    if stage == 'blind':
        mounts, suffix, observer = [pins[key] for key in ('gpu_ref', 'rank_ref', 'apex_ref', 'query_ref')], '', SEAL
        source.extend((functions(HERE / 'v80_split_acquisition_physics.py', ('native_key',)),
                       functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
                       functions(HERE / 'production_v80_archived_pooled_head.py', ('measured_scans',)),
                       functions(HERE / 'production_v80_c41_precedence.py', ('in_c41_domain', 'c41_first_order')),
                       functions(Path(__file__), ('energy_shape', 'predict')), f'predict(out,{pins!r})'))
    else:
        if not re.fullmatch(r'[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Supply the verified blind output seal SHA-256')
        labels, controls = CFG['class1'][2].read_bytes(), base_path.with_suffix('.csv').read_bytes()
        if sha256(labels).hexdigest() != class1.LABEL_SHA or sha256(controls).hexdigest() != pins['stock_score_rows']:
            raise ValueError('Independent labels or stock ranks changed')
        labels, controls = (base64_ for base64_, _ in map(common['pack'], (labels, controls)))
        mounts, suffix, observer = [f'{OWNER}/{SLUG}/{BLIND_VERSION}'], '-score', SCORE
        source.extend((functions(Path(__file__), ('grade',)),
                       f'grade(out,{blind_pin!r},zlib.decompress(base64.b64decode({labels!r})),'
                       f'zlib.decompress(base64.b64decode({controls!r})),{pins!r})'))
    slug = SLUG + suffix
    program = ('\n\n'.join(source) + '\n').encode()
    compile(program, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=mounts, docker_image=common['IMAGE'])
    version = BLIND_VERSION if stage == 'blind' else 1
    return write_package(out, metadata, program, dict(observer_output=observer, labels_mounted=stage == 'grade',
                                                       timeout_seconds=1800), version=version)


RUN_FILES = {
    'execution_receipt.json': '173ebf9210791856f895c181509710e239bded874444aecf96d1a21a5bb7bacb',
    'v43_execution_receipt.json': 'ea12ff47cb25380e9b80e493cf4b273daadf700e868e0acf40519fa41bde7b9a',
    'e004_verification.json': 'deec97401fccef8e7b0d57424fde93c5a3fe5c7916993eea6f3f8ae3a6ef9db1',
    'effective_query_spectra.parquet': '42d1c2e93b553c5bdca34ef50b39bf271f18eb0d411fd12e6ebed9240b649abd',
}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--blind-pin')
    print(json.dumps(build(**vars(cli.parse_args()))))
