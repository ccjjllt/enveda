"""Package label-free CPU parity for the exact archived pooled production resolver."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_archived_pooled_head as e180121
import e180121_v80_split_acquisition as held
import e18096_v80_archived_pooled_head as e18096
from pluskal_v80_acquisition_archive import write_package
import production_v80_archived_pooled_head as production
from real_trace_build import functions
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
RESULT = 'archived_pooled_production_parity.json'
PANELS = {'e18096': (e18096, 96, 19, 13), 'e180121': (e180121, 121, 11, 6)}


def frozen_inputs(panel):
    comparator, cases, eligible, swaps = PANELS[panel]
    if panel == 'e18096':
        cfg, pooled = e18096.frozen_inputs()
        cfg = {key: value for key, value in cfg.items() if key != 'grade'}
    else:
        cfg = held.frozen_config()
        pooled = e180121.frozen_pooled(cfg)
    filename = f'075-{panel}-v80-archived-pooled-head-blind-2026-11-30.json'
    receipt = json.loads((split.REFS / filename).read_bytes())
    seal = receipt['result']
    pin = receipt['aggregate_sha256']
    ref = f'{comparator.OWNER}/{comparator.SLUGS["blind"]}/1'
    same = seal['counts']['same_scans']
    if ((receipt['ref'], receipt['status'], receipt['kaggle_status']) != (ref, 'VERIFIED_BLIND', 'COMPLETE')
            or sha256((json.dumps(seal, allow_nan=False) + '\n').encode()).hexdigest() != pin
            or (seal['status'], seal['policy'], seal['no_labels'], seal['competition_submission'],
                seal['new_model_requests'], seal['cases'], seal['eligible'], seal['archive_ref'], seal['pooled'])
            != ('sealed', e18096.POLICY, True, False, 0, cases, eligible, cfg['archive'], pooled)
            or (same['cases'], same['native_swaps'], same['pooled_swaps'], same['exact_slot_agreement'])
            != (eligible, swaps, swaps, eligible) or seal['counts'].get('dropped_scans', {}).get('cases', 0)
            or any(not re.fullmatch('[a-f0-9]{64}', value) for value in (seal['plan_sha256'], seal['stock_sha256']))):
        raise ValueError('Expected the exact label-free comparator with individually frozen native positions')
    return comparator.OWNER, cfg, dict(ref=ref, seal=pin, plan=seal['plan_sha256'], stock=seal['stock_sha256'],
                                       seal_name=comparator.SEAL, plan_name=comparator.PLAN, eligible=eligible,
                                       swaps=swaps)


def production_arguments(stock, independent_protected, lanes):
    import pyarrow.parquet as pq

    root = file_for(inputs, CONFIG['archive'], 'pc_guard_blind_seal.json').parent
    gpu = json.loads(checked(root / 'pc_guard_gpu_archive.json', CONFIG['gpu']))
    pins = gpu['hashes']

    def stage(name):
        return checked(root / name, pins[name])

    run = json.loads(stage('execution_receipt.json'))
    engine = json.loads(stage('v43_execution_receipt.json'))
    verification = json.loads(stage('e004_verification.json'))
    processed = set(engine['processed_ids'])
    if ((run['source_sha256'], run['is_full_run'], run['processed_molecules']) != (
                SOURCE_HELD_INNER_SHA256, True, CONFIG['cases'])
            or engine['scoring_rerun'] is not True or engine['main_errors'] or engine['placeholder_rows']
            or processed != stock.keys() or len(engine['processed_ids']) != len(processed)
            or engine['test']['sha256'] != CONFIG['query'] or engine['processed_test']['sha256'] != CONFIG['query']
            or verification['main_rdkit'] != '2026.03.3'
            or pins['koushik_stock.csv'] != COMPARATOR['stock']
            or verification['hashes']['e004_candidate_inputs.json'] != pins[CONFIG['early']]
            or any(verification['stages'][model] != json.loads(stage(f'{model}_work/{model}_out.json.meta.json'))
                   for model in MODELS)):
        raise ValueError('The archived processed route does not bind the production native scoring arguments')
    status = {name: json.loads(stage(f'{name}_audit.json'))['status'] for name in ('npx', 'e180x', 'uniq')}
    if (status['npx'] not in ('applied', 'gate failed: original bytes kept') or status['e180x'] != 'applied'
            or status['uniq'] != 'applied' or any(gpu['stage_status'][name] != value for name, value in status.items())):
        raise ValueError('An original production downstream lane did not complete')
    vt = json.loads(stage('pc_guard_vt_route.json'))
    if vt['failures']:
        raise ValueError('The original VT overlays did not complete')

    apex = json.loads(stage('pc_guard_apex_provenance.json'))
    audit = json.loads(stage('apex_extlib_audit.json'))
    observed = apex['observed']
    before = original_slates(stage('submission_pre_apex_extlib.csv'))
    after = original_slates(stage('pc_guard_post_apex.csv'))
    if (apex['verified_both_sources'] is not True or apex['original_audit'] != audit
            or not before.keys() == after.keys() == stock.keys() or not observed.keys() <= stock.keys()
            or audit['molecules'] != len(stock) or audit['promoted'] != sum(observed.values())
            or any(type(flag) is not bool or flag != (before[mid][0] != after[mid][0])
                   for mid, flag in observed.items())):
        raise ValueError('The production APEX guard cannot be reconstructed from the archived stage transition')
    table = pq.read_table(BytesIO(stage('frozen_candidate_evidence.parquet')),
                          columns=['molecule_id', 'processed', 'library_max']).to_pandas()
    active = table.loc[table.processed].groupby('molecule_id').library_max.max().to_dict()
    guarded = {mid: observed.get(mid) is False and finite_score(strength) and strength < .825
               for mid, strength in active.items()}
    if (guarded.keys() != processed or any(guarded[mid] == independent_protected[mid] for mid in processed)
            or any(pins[name] != observed_pin for model in MODELS
                   for name, observed_pin in lanes[model][2]['hashes'].items())):
        raise ValueError('Production library/APEX eligibility or native worker hashes differ from the frozen comparator')

    bridge_path = file_for(inputs, CONFIG['bridge'], 'acquisition_bridge_seal.json')
    bridge = json.loads(checked(bridge_path, CONFIG['bridge_pin']))
    query = payload_file(bridge_path.with_name('test.parquet'), CONFIG['query'])
    roster_raw = checked(bridge_path.with_name('sample_submission.csv'), bridge['output_sha256']['sample_submission.csv'])
    roster = [row['molecule_id'] for row in csv.DictReader(StringIO(roster_raw.decode()))]
    if list(stock) != roster:
        raise ValueError('The archived production output order differs from the exact sample roster')
    measured = measured_scans(query, processed)
    if measured.keys() != processed:
        raise ValueError('The production spectrum projection did not retain the original roster')
    effective = root / 'effective_query_spectra.parquet'
    effective_digest = pins.get(effective.name)
    if effective_digest is not None and measured_scans(payload_file(effective, effective_digest), processed) != measured:
        raise ValueError('The same-run effective spectra projection differs from the original queries')
    return guarded, measured, dict(verified_apex=len(observed), verified_library=len(active), stage_status=status,
                                   effective_projection_sha256=effective_digest)


def parity():
    from rdkit import rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the exact official identity runtime')
    path = file_for(inputs, COMPARATOR['ref'], COMPARATOR['seal_name'])
    seal = json.loads(checked(path, COMPARATOR['seal']))
    if ((seal['status'], seal['no_labels'], seal['competition_submission'], seal['new_model_requests'],
         seal['cases'], seal['eligible'], seal['archive_ref'], seal['plan_sha256'], seal['stock_sha256'])
            != ('sealed', True, False, 0, CONFIG['cases'], COMPARATOR['eligible'], CONFIG['archive'],
                COMPARATOR['plan'], COMPARATOR['stock'])):
        raise ValueError('The mounted blind comparator seal differs from the committed positions')
    positions = json.loads(checked(path.with_name(COMPARATOR['plan_name']), COMPARATOR['plan']))
    stock, early, archived_measured, protected, lanes, _ = load_panel(CONFIG)
    guarded, measured, checks = production_arguments(stock, protected, lanes)
    if measured != archived_measured or not stock.keys() == positions.keys() == early.keys():
        raise ValueError('The production arguments and frozen comparator describe different cases or scans')

    identify = identity_function()
    reasons, slots = Counter(), {}
    eligible = swaps = 0
    original_out = StringIO(newline='')
    candidate_out = StringIO(newline='')
    original_writer, candidate_writer = (csv.writer(output, lineterminator='\n')
                                         for output in (original_out, candidate_out))
    for writer in (original_writer, candidate_writer):
        writer.writerow(('molecule_id', 'smiles'))
    for mid, slate in stock.items():
        row = positions[mid]
        pc = early[mid]
        if not isinstance(pc, list) or len(pc) > 25 or any(not isinstance(s, str) or not s or ';' in s for s in pc):
            raise ValueError('Invalid original early C34 candidates')
        evidence = [(lanes[model][0].get(mid, {}), lanes[model][1].get(mid, {})) for model in MODELS]
        slot, reason = archived_pooled_head_slot(slate, pc, measured[mid], evidence, guarded[mid], identify)
        actionable = reason in ('swap', 'no_dual_margin')
        if (row['size'] != len(slate) or row['group'] not in ('same_scans', 'ineligible')
                or type(row['native']) is not int or type(row['pooled']) is not int
                or slot != row['native'] or slot != row['pooled'] or actionable != (row['group'] == 'same_scans')
                or (reason == 'protected') != protected[mid]
                or (slot and (not guarded[mid] or not 2 <= slot <= min(5, len(slate))))):
            raise ValueError('Production resolver differs from the blind expected position, eligibility or protection')
        eligible += actionable
        swaps += bool(slot)
        slots[mid] = slot
        reasons[reason] += 1
        edited = slate.copy()
        if slot:
            edited[0], edited[slot - 1] = edited[slot - 1], edited[0]
        original_writer.writerow((mid, ';'.join(slate)))
        candidate_writer.writerow((mid, ';'.join(edited)))

    if (len(slots), eligible, swaps) != (CONFIG['cases'], COMPARATOR['eligible'], COMPARATOR['swaps']):
        raise ValueError('The eligible population or total swaps differ from the frozen comparator')
    roundtrip = sha256(original_out.getvalue().encode()).hexdigest()
    slot_bytes = json.dumps(slots, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    report = dict(status='parity_verified', panel=PANEL, cases=len(slots), scans=CONFIG['scans'], eligible=eligible,
                  swaps=swaps, all_slots_verified=len(slots), protected=sum(bool(flag) for flag in protected.values()),
                  reason_counts=dict(reasons), source_archive=CONFIG['archive'], comparator=COMPARATOR['ref'],
                  comparator_seal_sha256=COMPARATOR['seal'], stock_sha256=COMPARATOR['stock'],
                  stock_csv_roundtrip_same=roundtrip == COMPARATOR['stock'],
                  candidate_sha256=sha256(candidate_out.getvalue().encode()).hexdigest(),
                  slot_sha256=sha256(slot_bytes).hexdigest(), resolver_sha256=RESOLVER_SHA,
                  no_labels=True, new_model_requests=0, competition_submission=False, individual_rows_exported=False,
                  **checks)
    pin = emit(out / RESULT, report)
    print(json.dumps(dict(result_sha256=pin, result=report)), flush=True)


def build(panel, out, version=1):
    owner, cfg, comparator = frozen_inputs(panel)
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    resolver = functions(HERE / 'production_v80_archived_pooled_head.py', ('archived_pooled_head_slot',))
    values = dict(PANEL=panel, CONFIG=cfg, COMPARATOR=comparator, RESULT=RESULT,
                  MODELS=production.MODELS, NATIVE_FILES=production.NATIVE_FILES,
                  PHYSICAL_FIELDS=production.PHYSICAL_FIELDS,
                  SOURCE_HELD_INNER_SHA256='ad2e6e6538d542ef3a758719c3f75af9d45ecb4e13eff7aac0a40a9697630538',
                  RESOLVER_SHA=sha256(resolver.encode()).hexdigest())
    catalog = FRONTIER / 'formula_fiddle/catalog_prior.py'
    loaders = [getsource(split.load_panel)]
    if panel == 'e180121':
        loaders.extend(('load_configured_panel = load_panel', getsource(held.archive_manifest), getsource(held.load_panel)))
    code = '\n\n'.join((
        'import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO,StringIO\n'
        'from math import isfinite\nfrom pathlib import Path\n'
        'inputs=Path("/kaggle/input");out=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'], held.declarations(values),
        functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates')),
        functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(catalog, ('digest', 'emit')), getsource(split.e180_head.formula),
        functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans', 'payload_file')),
        functions(HERE / 'v80_depth_apply.py', ('finite_score',)), getsource(split.native.read_lane),
        functions(HERE / 'v80_split_acquisition_physics.py', ('native_key', 'selected_scans')),
        functions(HERE / 'production_v80_archived_pooled_head.py', ('measured_scans',)),
        resolver, *loaders, getsource(production_arguments), getsource(parity), 'parity()',
    )) + '\n'
    slug = f'enveda-075-{panel}-archived-pooled-prod-parity'
    compile(code, slug, 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=[cfg['archive'], cfg['bridge'], comparator['ref']],
                    dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, metadata, code.encode(), dict(outputs=[RESULT], labels_mounted=False,
                         new_model_requests=0, device='CPU', timeout_seconds=2400,
                         resolver_sha256=values['RESOLVER_SHA']), version=version)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('panel', choices=PANELS)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--version', type=int, choices=(1, 2, 3), default=1)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
