"""Replay frozen VT alternatives on the exact Pluskal64 source-held archive."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import pluskal_v80_acquisition_archive as pluskal
import pluskal_v80_c45_ft_replication as prior_ft
from real_trace_build import functions
import v80_vt_score_only_diagnostic as diagnostic
import v80_vt_score_only_grade as detached


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-pluskal-v80-vt-score-only'
BLIND_REF = f'qingyu1232/{SLUG}/1'
SCORE_REF = f'jiyujia/{SLUG}-grade/1'
ARCHIVE_REF = 'qingyu1232/enveda-075-pluskal-v80-source-held/1'
LABEL_REF = 'jiyujia/enveda-075-native-head-labels-validation/1'
PRIOR_REF = 'jiyujia/enveda-075-pluskal-v80-c45-ft-score/1'
SEAL = 'pluskal_v80_vt_score_only_blind_seal.json'
ORDERS = 'pluskal_v80_vt_score_only_digest_orders.json'
RESULT = 'pluskal_v80_vt_score_only_grade.json'
ARMS = diagnostic.ARMS
POLICY = (
    'Replay the sealed original VT route and exact terminal CSV on the 64 source-held Pluskal Orbitrap '
    'identities and 128 measured spectra. Score-only removes only bulk fill. Pre-VT omits the interval as '
    'a diagnostic. The protected arms additionally require observed no APEX promotion, complete earlier '
    'stages and the original literal terminal head. All five arms retain original per-case candidate widths.'
)


def verified_inputs():
    def read(name):
        return json.loads((pluskal.REFS / name).read_bytes())

    source = read('075-pluskal-v80-source-held-2026-11-30.json')
    archive, bridge = (source['stages'][stage] for stage in ('archive', 'bridge'))
    mirror = source['stages']['mirror']
    prior = read('075-pluskal-v80-c45-ft-replication-2026-11-30.json')
    prediction, grade = (prior['stages'][stage] for stage in ('predict', 'grade'))
    _, labels = pluskal.pinned_rosters()
    gpu, seal, bridge_seal = archive['gpu_archive'], archive['seal'], bridge['seal']
    pin = archive['seal_sha256']
    gpu_pin = archive['gpu_archive_sha256']
    query_pin = seal['query_sha256']
    bridge_pin = bridge['seal_sha256']
    roster_pin = bridge_seal['roster_sha256']
    expected = dict(archive_pin=pin, gpu_pin=gpu_pin, query_pin=query_pin, bridge_pin=bridge_pin,
                    roster_pin=roster_pin)
    if (source['status'] != 'VERIFIED' or archive['status'] != 'VERIFIED' or archive['ref'] != ARCHIVE_REF
            or archive['kaggle_status'] != 'COMPLETE' or bridge['status'] != 'VERIFIED'
            or mirror['status'] != 'VERIFIED' or mirror['seal_sha256'] != bridge_pin
            or (bridge_seal['cases'], bridge_seal['scans'], bridge_seal['source_holdout']) != (64, 128, ['pluskal'])
            or bridge_seal['labels_exported'] is not False or bridge_seal['competition_submission']
            or seal['bridge_sha256'] != bridge_pin or seal['gpu_archive_sha256'] != gpu_pin
            or bridge_seal['output_sha256']['test.parquet'] != query_pin
            or labels['ref'] != LABEL_REF or labels['seal_sha256'] != bridge_seal['identity_audit_sha256']
            or labels['seal']['source_roster_sha256'] != roster_pin
            or prior['status'] != 'VERIFIED' or prior['archive_ref'] != ARCHIVE_REF
            or prediction['status'] != 'VERIFIED' or prediction['kernel_status'] != 'COMPLETE'
            or grade['ref'] != PRIOR_REF or grade['status'] != 'VERIFIED' or grade['kernel_status'] != 'COMPLETE'
            or grade['result']['input_pins'] != expected
            or grade['result']['labels_seal_sha256'] != labels['seal_sha256']
            or grade['result']['prediction_ref'] != prediction['ref']
            or grade['result']['prediction_seal_sha256'] != prediction['seal_sha256']
            or grade['result']['rows_sha256'] != grade['rows_sha256']):
        raise ValueError('The Pluskal archive, acquisition roster and independent truth controls disagree')
    attribution = diagnostic.attribution
    if (gpu['source_sha256'] != attribution.archived.V80_SHA or gpu['original_vt_rule'] != attribution.RULE
            or gpu['used_author_pre_uniq'] is not False or gpu['query_sha256'] != query_pin
            or any(gpu['stage_status'].get(stage) != 'applied' for stage in ('npx', 'e180x', 'uniq'))
            or any((item['status'], item['cases'], item['scans']) != ('sealed', 64, 128) for item in (seal, gpu))):
        raise ValueError('Expected the original source-held v80 stage contract on Pluskal64')
    hashes = gpu['hashes']
    stock_pin = hashes[attribution.archived.STOCK]
    if prediction['seal']['stock_sha256'] != stock_pin:
        raise ValueError('The earlier independent grade did not use this exact stock CSV')
    spec = dict(ref=ARCHIVE_REF, seal_sha256=pin, gpu_archive_sha256=gpu_pin, query_sha256=query_pin,
                cases=64, scans=128, stock_sha256=stock_pin, pre_vt_sha256=hashes[attribution.BEFORE])
    control = dict(pins=expected, labels_pin=labels['seal_sha256'], result_pin=grade['result_sha256'],
                   rows_pin=grade['rows_sha256'])
    return spec, control


def blind(out, spec):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    originals = verify_panel(spec)
    identify = identity_function()
    orders, panel = diagnose_panel(spec, originals, identify)
    raw_pre_vt = {mid: [None if (key := identify(literal)) is None else identity_digest(key) for literal in slate]
                  for mid, slate in originals[0].items()}
    ledger = dict(orders=orders, raw_pre_vt=raw_pre_vt)
    raw = (json.dumps(ledger, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / ORDERS).write_bytes(raw)
    seal = dict(status='sealed', no_labels=True, new_model_requests=0, competition_submission=False,
                individual_structures_exported=False, orders_sha256=sha256(raw).hexdigest(),
                arms=list(ARMS), panels={'pluskal64': panel}, policy=POLICY)
    text = json.dumps(seal, indent=2, allow_nan=False) + '\n'
    (out / SEAL).write_text(text)
    print(json.dumps(dict(seal_sha256=sha256(text.encode()).hexdigest(), **seal), allow_nan=False), flush=True)


def grade(inputs, out, spec, control, blind_pin):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = checked(mounted(inputs, BLIND_REF, SEAL), blind_pin)
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['new_model_requests']
            or seal['competition_submission'] or seal['individual_structures_exported']
            or seal['arms'] != list(ARMS) or seal['policy'] != POLICY or set(seal['panels']) != {'pluskal64'}):
        raise ValueError('Not the exact label-free Pluskal VT plan')
    panel = seal['panels']['pluskal64']
    if panel['stock_csv_byte_parity'] is not True or any(panel[key] != value for key, value in spec.items()):
        raise ValueError('The VT plan disagrees with the independently scored archive provenance')
    ledger = json.loads(checked(path.with_name(ORDERS), seal['orders_sha256']).read_bytes())
    orders, raw_pre_vt = (ledger[key] for key in ('orders', 'raw_pre_vt'))

    path = checked(mounted(inputs, PRIOR_REF, PRIOR_RESULT), control['result_pin'])
    prior = json.loads(path.read_bytes())
    if (prior['status'] != 'scored' or prior['cases'] != 64 or prior['scans'] != 128
            or prior['input_pins'] != control['pins'] or prior['labels_seal_sha256'] != control['labels_pin']
            or prior['competition_submission'] or prior['new_model_requests'] or prior['rows_sha256'] != control['rows_pin']):
        raise ValueError('The previous independent score has different Pluskal control pins')
    with checked(path.with_name(PRIOR_ROWS), control['rows_pin']).open(newline='') as stream:
        previous = list(csv.DictReader(stream))
    prior_by_id = {row['molecule_id']: row for row in previous}
    labels = partition_labels(inputs, LABEL_REF, control['labels_pin'], control['pins']['roster_pin'])
    ids = {row['molecule_id'] for row in labels}
    if len(previous) != len(prior_by_id) or ids != prior_by_id.keys() or ids != orders.keys() or ids != raw_pre_vt.keys():
        raise ValueError('The prior control, blind ledgers and independent label rosters differ')

    identify = identity_function()
    truth = {}
    for label in labels:
        mid = label['molecule_id']
        identity = identify(label['truth_smiles'])
        scaffold = label['scaffold_component']
        original = prior_by_id[mid]
        if (identity is None or json.loads(json.dumps(identity)) != label['official_identity']
                or not scaffold or scaffold != original['scaffold']):
            raise ValueError('The independent Pluskal identity or scaffold did not reproduce')
        digest = identity_digest(identity)
        raw_rank = next((rank for rank, key in enumerate(raw_pre_vt[mid], 1) if key == digest), 0)
        truth[mid] = (identity, scaffold, int(original['stock']), raw_rank)

    report = summarize_panel(orders, truth, panel, set(), raw_pre_vt)
    report['pre_vt_replay_parity'] = report.pop('pre_vt_rank_parity')
    baseline = report['groups']['all']['stock']
    earlier = prior['metrics']['stock']
    if (abs(baseline['mrr25'] - earlier['mrr25']) > 1e-12
            or any(row['count'] != earlier['cutoffs'][str(k)]['count'] for k, row in baseline['cutoffs'].items())):
        raise ValueError('The aggregated independent stock control did not reproduce')
    result = dict(status='scored', blind_ref=BLIND_REF, blind_sha256=blind_pin, orders_sha256=seal['orders_sha256'],
                  prior_ref=PRIOR_REF, prior_sha256=control['result_pin'], labels_sha256=control['labels_pin'],
                  panels={'pluskal64': report}, new_model_requests=0, individual_rows_exported=False,
                  competition_submission=False)
    raw = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(raw)
    print(json.dumps(dict(result_sha256=sha256(raw).hexdigest(), **result), allow_nan=False), flush=True)


def render(stage, seal_sha256=None, blind_owner='qingyu1232'):
    spec, control = verified_inputs()
    if blind_owner not in ('qingyu1232', 'jiyujia'):
        raise ValueError('Use the archive owner or the authorized independent scoring account')
    blind_ref = f'{blind_owner}/{SLUG}/1'
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    attribution = diagnostic.attribution
    constants = {key: globals()[key] for key in ('ARMS', 'SEAL', 'ORDERS', 'POLICY', 'RESULT')}
    imports = ('import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
               'from math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
    if stage == 'blind':
        constants.update({key: getattr(attribution.archived, key) for key in
                          ('BLIND_SEAL', 'ARCHIVE', 'BLIND_FILE', 'ACTIONS', 'APEX', 'PRE_APEX', 'POST_APEX', 'STOCK')})
        constants.update({key: getattr(attribution, key) for key in
                          ('BEFORE', 'VT_RECORDS', 'VT_ROUTE', 'PRE_UNIQ', 'LOCK', 'RULE')})
        constants['AUTHOR_SHA'] = attribution.archived.V80_SHA
        author = run_path(str(HERE.parent / 'vt_fill/build.py'))['auth_merge'](attribution.AUTHOR).decode()
        helpers = (
            functions(attribution.archived.SUPPORT / 'riken_fp_uniq.py', ('digest', 'mounted', 'checked')),
            functions(HERE / 'pc_guard_blind_score.py', ('checked_json', 'archived_rankings')),
            identity, getsource(detached.identity_digest), getsource(attribution.keys), author,
            *map(getsource, (diagnostic.verify_panel, diagnostic.diagnose_panel, blind)),
        )
        mounts, outputs, ref = [ARCHIVE_REF], [SEAL, ORDERS], blind_ref
        entry = f'blind(out,{spec!r})'
    else:
        if not re.fullmatch('[a-f0-9]{64}', seal_sha256 or ''):
            raise ValueError('Detached score packaging requires the observed exact blind seal SHA-256')
        constants.update(BLIND_REF=blind_ref, LABEL_REF=LABEL_REF, PRIOR_REF=PRIOR_REF)
        constants.update({key: getattr(pluskal, key) for key in ('LABEL_SEAL', 'LABELS', 'SOURCE', 'INSTRUMENT', 'CASES')})
        constants.update(PRIOR_RESULT=prior_ft.RESULT, PRIOR_ROWS=prior_ft.ROWS)
        helpers = (functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
                   getsource(pluskal.partition_labels), identity,
                   functions(HERE / 'npx_head_protection.py', ('summary',)),
                   *map(getsource, (detached.identity_digest, detached.summarize_panel, grade)))
        mounts, outputs, ref = [blind_ref, LABEL_REF, PRIOR_REF], [RESULT], SCORE_REF
        entry = f'grade(inputs,out,{spec!r},{control!r},{seal_sha256!r})'
    source = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key}={value!r}' for key, value in constants.items()), *helpers, entry)) + '\n'
    compile(source, 'run.py', 'exec')
    kernel_id = ref.rsplit('/', 1)[0]
    meta = dict(id=kernel_id, title=kernel_id.split('/')[1], code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return meta, source.encode(), dict(device='CPU', outputs=outputs, labels_mounted=stage == 'grade',
                                       new_model_requests=0, panel=spec)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--seal-sha256')
    cli.add_argument('--blind-owner', choices=('qingyu1232', 'jiyujia'), default='qingyu1232')
    args = cli.parse_args()
    print(json.dumps(pluskal.write_package(args.out, *render(args.stage, args.seal_sha256, args.blind_owner)),
                     allow_nan=False))
