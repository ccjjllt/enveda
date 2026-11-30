"""Seal and replay the original Pluskal64 pooled-head evidence on Kaggle CPU."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import pluskal_v80_acquisition_archive as pluskal
import pluskal_v80_c45_ft_replication as prior_ft
import pluskal_v80_vt_score_only as prior_vt
import production_v80_archived_pooled_head as production
from real_trace_build import functions
from riken80_v80_archived_pooled_head import emit
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-pluskal64-v80-pooled-head'
EARLY = 'e004_candidate_inputs.json'
E004 = 'e004_verification.json'
NATIVE = 'pluskal64_v80_pooled_native_seal.json'
SEAL = 'pluskal64_v80_pooled_blind_seal.json'
PLAN = 'pluskal64_v80_pooled_positions.json'
RESULT = 'pluskal64_v80_pooled_grade.json'
STOCK = 'koushik_stock.csv'
POLICY = (
    'Run the unchanged production zero-forward pooled-head selector on the original Pluskal64 slate. '
    'Keep the measured ordered spectra and reported native energy fields exactly as archived. A valid '
    'compatible energy group must contain every original scan and at least two distinct native values. '
    'Do not split arrays, use converted values as native energies, or impute missing energies. Require '
    'finite original library confidence below 0.825, observed no APEX promotion, and both original '
    'whole-query worker requests. Allow only a same-formula original early C34 top-five challenger '
    'from final positions 2–5, with both normalized margins at least 0.05. No new model requests, '
    'candidate insertions or competition submission.'
)


def frozen_inputs(owner):
    spec, control = prior_vt.verified_inputs()
    source = json.loads((pluskal.REFS / '075-pluskal-v80-source-held-2026-11-30.json').read_bytes())
    archive = source['stages']['archive']
    original = source['stages']['bridge']
    mirror = source['stages']['mirror']
    bridge = mirror if owner == 'qingyu1232' else original
    seal = original['seal']
    gpu = archive['gpu_archive']
    pins = gpu['hashes']
    if (original['ref'] != f'jiyujia/{pluskal.BRIDGE}/2'
            or mirror['ref'] != f'qingyu1232/{pluskal.BRIDGE}/1'
            or mirror['outputs'] != {**seal['output_sha256'], pluskal.BRIDGE_SEAL: original['seal_sha256']}
            or mirror['package']['labels_mounted'] is not False
            or bridge['kernel_status'] != 'COMPLETE'
            or (seal['source'], seal['instrument'], seal['source_holdout']) != ('pluskal_ms2', 'Orbitrap', ['pluskal'])
            or any(not re.fullmatch('[a-f0-9]{64}', pins.get(name, '')) for name in
                   (EARLY, E004, STOCK, 'v43_execution_receipt.json'))):
        raise ValueError('The original Pluskal acquisition or independent archive pins changed')
    config = dict(archive=spec['ref'], seal=spec['seal_sha256'], gpu=spec['gpu_archive_sha256'],
                  source=gpu['source_sha256'], query=spec['query_sha256'], stock_pin=spec['stock_sha256'],
                  bridge=bridge['ref'], bridge_pin=bridge['seal_sha256'], early=EARLY, early_pin=pins[EARLY],
                  e004_pin=pins[E004], sample_pin=seal['output_sha256']['sample_submission.csv'],
                  scans_pin=seal['opaque_scan_ids_sha256'], cases=spec['cases'], scans=spec['scans'])
    return config, control


def collect_native(inputs, config):
    import pyarrow.parquet as pq

    archive_path = file_for(inputs, config['archive'], 'pc_guard_blind_seal.json')
    seal = json.loads(checked(archive_path, config['seal']))
    root = archive_path.parent
    gpu = json.loads(checked(root / 'pc_guard_gpu_archive.json', config['gpu']))
    hashes = gpu['hashes']
    if ((seal['status'], seal['cases'], seal['scans'], seal['query_sha256'], seal['bridge_sha256'],
         seal['gpu_archive_sha256'], seal['stock_last'], seal['new_model_requests'])
            != ('sealed', config['cases'], config['scans'], config['query'], config['bridge_pin'],
                config['gpu'], True, 0)
            or (gpu['status'], gpu['cases'], gpu['scans'], gpu['source_sha256'], gpu['query_sha256'])
            != ('sealed', config['cases'], config['scans'], config['source'], config['query'])
            or hashes[STOCK] != config['stock_pin'] or hashes[EARLY] != config['early_pin']
            or hashes[E004] != config['e004_pin']):
        raise ValueError('The immutable original v80 archive and sealed E004 witness disagree')

    execution = json.loads(checked(root / 'v43_execution_receipt.json', hashes['v43_execution_receipt.json']))
    verification = json.loads(checked(root / E004, config['e004_pin']))
    if (execution['scoring_rerun'] is not True or execution['main_errors'] or execution['placeholder_rows']
            or execution['test']['sha256'] != config['query']
            or execution['processed_test']['sha256'] != config['query']
            or verification['main_rdkit'] != '2026.03.3'
            or verification['hashes'].get(EARLY) != config['early_pin']):
        raise ValueError('The original scoring route or E004 verification is incomplete')

    bridge_path = file_for(inputs, config['bridge'], BRIDGE_SEAL)
    bridge = json.loads(checked(bridge_path, config['bridge_pin']))
    if ((bridge['status'], bridge['source'], bridge['instrument'], bridge['source_holdout'], bridge['cases'],
         bridge['scans'], bridge['labels_exported'], bridge['competition_submission'], bridge['opaque_scan_ids_sha256'])
            != ('BRIDGED', 'pluskal_ms2', 'Orbitrap', ['pluskal'], config['cases'], config['scans'], False,
                False, config['scans_pin'])
            or bridge['output_sha256'] != {'test.parquet': config['query'], 'sample_submission.csv': config['sample_pin']}):
        raise ValueError('The Pluskal reference-masked acquisition bridge changed')
    sample = original_slates(checked(bridge_path.with_name('sample_submission.csv'), config['sample_pin']))
    query = payload_file(bridge_path.with_name('test.parquet'), config['query'])
    measured = pq.read_table(query, columns=['molecule_id', 'spectrum_id', 'adduct',
                                             'ionization_mode', 'instrument_type']).to_pylist()
    scan_digest = sha256(''.join(f"{r['molecule_id']}/{r['spectrum_id']}\n" for r in measured).encode()).hexdigest()
    ids = execution['processed_ids']
    if (len(measured) != config['scans'] or scan_digest != config['scans_pin']
            or set(sample) != {r['molecule_id'] for r in measured} or len(sample) != config['cases']
            or set(ids) != sample.keys() or len(ids) != len(sample)
            or any(not r['spectrum_id'] or (r['adduct'], r['ionization_mode'], r['instrument_type'])
                   != ('[M+H]+', 'positive', 'Orbitrap') for r in measured)):
        raise ValueError('The original ordered acquisition identities or processed roster changed')

    native = {name: artifact_hash(root / name) for name in NATIVE_FILES}
    for model in MODELS:
        name = f'{model}_work/{model}_out.json.meta.json'
        meta = json.loads(checked(root / name, native[name]))
        if verification['stages'].get(model) != meta:
            raise ValueError(f'The {model} metadata does not match original independent E004 verification')
    return native, sample


def blind(inputs, out, config):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the exact official identity runtime')
    native, sample = collect_native(inputs, config)
    stock, early, scans, protected, lanes, _ = load_panel(dict(config, native_pins=native))
    if set(sample) != stock.keys() or stock.keys() != early.keys():
        raise ValueError('Original slate, E004 and acquisition rosters disagree')
    full = {mid: [scan for _, scan in group] for mid, group in scans.items()}
    exact = {model: {mid for mid, request in lanes[model][0].items() if request.get('spectra') == full[mid]}
             for model in MODELS}
    dual_exact = exact[MODELS[0]] & exact[MODELS[1]]
    energies = Counter((str(scan['ce_units']).strip().casefold(), native_key(scan) is not None)
                       for group in scans.values() for _, scan in group)
    raw_energies = [{'units': unit, 'accepted_by_native_parser': accepted, 'scans': count}
                    for (unit, accepted), count in sorted(energies.items())]
    native_report = dict(status='sealed_native_inputs', archive_ref=config['archive'], archive_sha256=config['seal'],
                         gpu_archive_sha256=config['gpu'], bridge_sha256=config['bridge_pin'],
                         query_sha256=config['query'], observed_scan_ids_sha256=config['scans_pin'],
                         e004_sha256=config['e004_pin'], early_c34_sha256=config['early_pin'],
                         files=native, full_ordered_match={model: len(rows) for model, rows in exact.items()},
                         dual_full_ordered_match=len(dual_exact), raw_native_energies=raw_energies,
                         cases=config['cases'], scans=config['scans'], no_labels=True, new_model_requests=0,
                         competition_submission=False)
    native_pin = emit(out / NATIVE, native_report)

    identify = identity_function()
    reasons, plan = Counter(), {}
    guarded = {mid for mid in stock if not protected[mid]}
    full_group = {mid for mid, group in scans.items() if selected_scans(group) == group}
    eligible = guarded & full_group & dual_exact
    for mid, slate in sorted(stock.items()):
        evidence = [(lanes[model][0].get(mid, {}), lanes[model][1].get(mid, {})) for model in MODELS]
        slot, reason = archived_pooled_head_slot(slate, early[mid], scans[mid], evidence, mid in guarded, identify)
        if slot and (mid not in eligible or not 2 <= slot <= min(5, len(slate))):
            raise ValueError('The applied position does not follow the frozen production guard')
        reasons[reason] += 1
        plan[mid] = dict(size=len(slate), slot=slot, reason=reason)
    report = dict(status='sealed', input=config, policy=POLICY, cases=len(plan), scans=config['scans'],
                  native_seal_sha256=native_pin, plan_sha256=emit(out / PLAN, plan),
                  reasons=dict(reasons), complete_native_group=len(full_group), weak_no_apex=len(guarded),
                  complete_guarded_and_dual_exact=len(eligible),
                  no_labels=True, new_model_requests=0, competition_submission=False)
    pin = emit(out / SEAL, report)
    print(json.dumps(dict(seal_sha256=pin, report=report)), flush=True)


def grade(inputs, out, config, control, blind_pin):
    path = file_for(inputs, BLIND_REF, SEAL)
    blind = json.loads(checked(path, blind_pin))
    if ((blind['status'], blind['input'], blind['policy'], blind['cases'], blind['scans'],
         blind['no_labels'], blind['new_model_requests'], blind['competition_submission'])
            != ('sealed', config, POLICY, config['cases'], config['scans'], True, 0, False)):
        raise ValueError('Expected the exact previously sealed label-free production plan')
    native = json.loads(checked(path.with_name(NATIVE), blind['native_seal_sha256']))
    if ((native['archive_sha256'], native['gpu_archive_sha256'], native['bridge_sha256'], native['query_sha256'],
         native['e004_sha256'], native['early_c34_sha256'], native['status'], native['no_labels'])
            != (config['seal'], config['gpu'], config['bridge_pin'], config['query'], config['e004_pin'],
                config['early_pin'], 'sealed_native_inputs', True)
            or set(native['files']) != set(NATIVE_FILES)
            or any(not re.fullmatch('[a-f0-9]{64}', pin) for pin in native['files'].values())):
        raise ValueError('Native worker hashes are not bound to the frozen plan')
    decisions = json.loads(checked(path.with_name(PLAN), blind['plan_sha256']))
    prior_path = file_for(inputs, PRIOR_REF, PRIOR_RESULT)
    prior = json.loads(checked(prior_path, control['result_pin']))
    if ((prior['status'], prior['input_pins'], prior['labels_seal_sha256'], prior['rows_sha256'],
         prior['cases'], prior['scans'], prior['competition_submission'])
            != ('scored', control['pins'], control['labels_pin'], control['rows_pin'],
                config['cases'], config['scans'], False)):
        raise ValueError('The original detached Pluskal ranks do not bind the exact stock archive')
    old = list(csv.DictReader(StringIO(checked(prior_path.with_name(PRIOR_ROWS), control['rows_pin']).decode())))
    if (len(old) != len(decisions) or {row['molecule_id'] for row in old} != decisions.keys()
            or Counter(case['reason'] for case in decisions.values()) != blind['reasons']):
        raise ValueError('Frozen decisions and original rank ledger have different populations')
    rows = []
    for row in old:
        mid = row['molecule_id']
        case = decisions[mid]
        slot, stock = case['slot'], int(row['stock'])
        if (type(slot) is not int or slot not in (0, *range(2, min(5, case['size']) + 1))
                or not 0 <= stock <= case['size'] or bool(slot) != (case['reason'] == 'swap')):
            raise ValueError('A sealed transposition cannot apply to the original rank')
        rows.append(dict(molecule_id=mid, scaffold=row['scaffold'], stock=stock,
                         native=slot if slot and stock == 1 else 1 if slot and stock == slot else stock))
    stock = aggregate(rows, 'stock', 'stock')
    prior_stock = prior['metrics']['stock']
    if (abs(stock['mrr25'] - prior_stock['mrr25']) > 1e-12
            or any(row['count'] != prior_stock['cutoffs'][str(rank)]['count']
                   for rank, row in stock['cutoffs'].items())):
        raise ValueError('Independent stock MRR@25 and top counts did not reproduce')
    result = dict(status='scored', policy=POLICY, blind_ref=BLIND_REF, blind_seal_sha256=blind_pin,
                  native_seal_sha256=blind['native_seal_sha256'], prior_rank_sha256=control['rows_pin'],
                  cases=len(rows), stock=stock, native=aggregate(rows, 'native', 'stock'), reasons=blind['reasons'],
                  new_model_requests=0, individual_rows_exported=False, competition_submission=False)
    pin = emit(out / RESULT, result)
    print(json.dumps(dict(result_sha256=pin, result=result)), flush=True)


def build(stage, owner, out, blind_pin=None):
    config, control = frozen_inputs(owner)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = dict(CONFIG=config, POLICY=POLICY, STOCK=STOCK, EARLY=EARLY, E004=E004, NATIVE=NATIVE,
                     SEAL=SEAL, PLAN=PLAN, RESULT=RESULT, MODELS=production.MODELS, NATIVE_FILES=production.NATIVE_FILES,
                     BRIDGE_SEAL=pluskal.BRIDGE_SEAL)
    helpers = [functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked')), getsource(emit)]
    if stage == 'blind':
        helpers.extend((functions(HERE / 'sim_pair_real_blind.py', ('original_slates',)),
                        functions(split.FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest',)),
                        functions(split.FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                        functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans', 'payload_file', 'formula')),
                        functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
                        *map(getsource, (split.native.read_lane, split.load_panel, split.native_key,
                                         split.selected_scans, production.artifact_hash, production.archived_pooled_head_slot,
                                         collect_native, blind))))
        slug, mounts, outputs = SLUG, [config['archive'], config['bridge']], [SEAL, NATIVE, PLAN]
        entry = 'blind(inputs, out, CONFIG)'
    else:
        if owner != 'jiyujia' or not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Detached score requires the exact same-owner jiyujia blind seal SHA-256')
        constants.update(BLIND_REF=f'{owner}/{SLUG}/1', PRIOR_REF=prior_vt.PRIOR_REF, PRIOR_RESULT=prior_ft.RESULT,
                         PRIOR_ROWS=prior_ft.ROWS, CONTROL=control)
        helpers.extend((functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(split.aggregate), getsource(grade)))
        slug, mounts, outputs = SLUG + '-score', [constants['BLIND_REF'], constants['PRIOR_REF']], [RESULT]
        entry = f'grade(inputs, out, CONFIG, CONTROL, {blind_pin!r})'
    imports = ('import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
               'from math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    runtime = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key}={value!r}' for key, value in constants.items()), *helpers, entry)) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return pluskal.write_package(out, metadata, runtime.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--owner', choices=('qingyu1232', 'jiyujia'), default='jiyujia')
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--blind-pin')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
