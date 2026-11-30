"""Replay the exact production pooled-head selector on the sealed RIKEN80 archive."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from pluskal_v80_acquisition_archive import write_package
import production_v80_archived_pooled_head as production
from real_trace_build import functions
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
OWNER = split.OWNER
SLUG = 'enveda-075-riken80-v80-archived-pooled-head'
EARLY = 'e004_candidate_inputs.json'
E004 = 'e004_verification.json'
SEAL = 'riken80_v80_archived_pooled_head_seal.json'
PLAN = 'riken80_v80_archived_pooled_head_positions.json'
RESULT = 'riken80_v80_archived_pooled_head_score.json'
POLICY = (
    'Use the exact production zero-forward head selector on the original source-held RIKEN80. '
    'Require the pinned original E004 early C34 PubChem list, exact ordered full measured H1 acquisitions '
    'in both original workers, at least two distinct compatible native energies without dropping a scan, '
    'observed absence of APEX promotion, and finite original library strength below 0.825. Change only '
    'the head versus a same-formula original slot 2–5 supported by the early top five and both physical '
    'margins of at least five percent. No new model requests, fitted thresholds or competition submission.'
)


def emit(path, value):
    data = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def blind():
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = file_for(inputs, CONFIG['archive'], 'pc_guard_blind_seal.json')
    archive = json.loads(checked(path.with_name('pc_guard_gpu_archive.json'), CONFIG['gpu']))
    hashes = archive['hashes']
    if any(not re.fullmatch('[a-f0-9]{64}', hashes.get(name, '')) for name in (EARLY, E004)):
        raise ValueError('The release did not bind the original E004 C34 list and verification')
    verification = json.loads(checked(path.with_name(E004), hashes[E004]))
    if (verification['hashes'].get(EARLY) != hashes[EARLY]
            or any(verification['stages'].get(model) != json.loads(checked(
                path.parent / f'{model}_work/{model}_out.json.meta.json',
                CONFIG['native_pins'][f'{model}_work/{model}_out.json.meta.json'])) for model in MODELS)):
        raise ValueError('Independent E004 C34 or H1 verification differs from the source archive')
    stock, early, scans, protected, lanes, _ = load_panel(dict(CONFIG, early=EARLY, early_pin=hashes[EARLY]))
    if early.keys() != stock.keys():
        raise ValueError('E004 early C34 does not cover the complete original roster')
    identify = identity_function()
    reasons, plan = Counter(), {}
    for mid, slate in sorted(stock.items()):
        paired = [(lanes[model][0].get(mid, {}), lanes[model][1].get(mid, {})) for model in MODELS]
        slot, reason = archived_pooled_head_slot(slate, early[mid], scans[mid], paired, not protected[mid], identify)
        reasons[reason] += 1
        plan[mid] = dict(size=len(slate), slot=slot, reason=reason)
    if len(plan) != CONFIG['cases'] or reasons['protected'] != 40:
        raise ValueError('The established RIKEN80 source or protection differs')
    plan_sha = emit(out / PLAN, plan)
    report = dict(status='sealed', policy=POLICY, input=CONFIG, cases=len(plan), scans=CONFIG['scans'],
                  plan_sha256=plan_sha, e004_sha256=hashes[E004], early_c34_sha256=hashes[EARLY],
                  reasons=dict(reasons), no_labels=True, competition_submission=False, new_model_requests=0)
    report_sha = emit(out / SEAL, report)
    print(json.dumps(dict(seal_sha256=report_sha, report=report)), flush=True)


def grade(blind_pin):
    path = file_for(inputs, BLIND_REF, SEAL)
    sealed = json.loads(checked(path, blind_pin))
    if ((sealed['status'], sealed['policy'], sealed['input'], sealed['no_labels'], sealed['competition_submission'],
         sealed['new_model_requests']) != ('sealed', POLICY, CONFIG, True, False, 0)
            or sealed['cases'] != CONFIG['cases'] or sealed['scans'] != CONFIG['scans']):
        raise ValueError('The exact prior label-free production comparison is required')
    plan = json.loads(checked(path.with_name(PLAN), sealed['plan_sha256']))
    ref, result_file, result_pin, rows_file, rows_pin, column = PRIOR
    result_path = file_for(inputs, ref, result_file)
    prior = json.loads(checked(result_path, result_pin))
    if ((prior['status'], prior['blind_seal_sha256'], prior['gpu_archive_sha256'],
         prior['query_sha256'], prior['rows_sha256']) != ('scored', CONFIG['seal'], CONFIG['gpu'], CONFIG['query'], rows_pin)):
        raise ValueError('Detached prior ranks do not bind the original RIKEN80 slate and truth')
    labels = list(csv.DictReader(StringIO(checked(result_path.with_name(rows_file), rows_pin).decode())))
    if (len(labels) != CONFIG['cases'] or set(plan) != {row['molecule_id'] for row in labels}
            or len(plan) != len(labels) or Counter(row['reason'] for row in plan.values()) != sealed['reasons']):
        raise ValueError('Detached RIKEN80 evidence differs from the fixed blind roster')
    rows = []
    for label in labels:
        mid = label['molecule_id']
        case = plan[mid]
        slot, original = case['slot'], int(label[column])
        if (type(slot) is not int or not 0 <= original <= case['size']
                or (slot != 0) != (case['reason'] == 'swap') or slot not in (0, *range(2, min(5, case['size']) + 1))):
            raise ValueError('A sealed position is invalid for its original slate')
        rows.append(dict(molecule_id=mid, scaffold=label['scaffold'], stock=original,
                         native=slot if slot and original == 1 else 1 if slot and original == slot else original))
    stock = aggregate(rows, 'stock', 'stock')
    previous_stock = prior['metrics']['all']['relative_to_stock']['stock']
    if (not isclose(previous_stock['mrr25'], stock['mrr25'], rel_tol=0, abs_tol=1e-12)
            or any(previous_stock['cutoffs'][str(k)]['count'] != value['count']
                   for k, value in stock['cutoffs'].items())):
        raise ValueError('The independent original rank score did not reproduce')
    report = dict(status='scored', policy=POLICY, cases=len(rows), blind_seal_sha256=blind_pin,
                  archived_stock_sha256=CONFIG['stock_pin'], early_c34_sha256=sealed['early_c34_sha256'],
                  prior_rank_sha256=rows_pin, stock_rank_parity=len(rows), reasons=sealed['reasons'],
                  stock=stock, native=aggregate(rows, 'native', 'stock'), no_individual_rows=True,
                  new_model_requests=0, competition_submission=False)
    report_sha = emit(out / RESULT, report)
    print(json.dumps(dict(result_sha256=report_sha, report=report)), flush=True)


def build(stage, out, blind_pin=None):
    original = split.frozen_inputs()['riken80']
    cfg = {key: value for key, value in original.items() if key not in ('grade', 'early', 'early_pin')}
    common = run_path(str(split.FRONTIER / 'virtual_np/build.py'))
    values = {name: globals()[name] for name in ('POLICY', 'EARLY', 'E004', 'SEAL', 'PLAN', 'RESULT')}
    values.update(CONFIG=cfg, MODELS=production.MODELS)
    helpers = [functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked'))]
    if stage == 'blind':
        mounts = [cfg['archive'], cfg['bridge']]
        helpers.extend((functions(HERE / 'sim_pair_real_blind.py', ('original_slates',)),
                        functions(split.FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest',)),
                        functions(split.FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                        functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans', 'payload_file', 'formula')),
                        functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
                        *map(getsource, (split.native.read_lane, split.load_panel, split.native_key, split.selected_scans,
                                         production.archived_pooled_head_slot, emit, blind))))
        slug, outputs, entry = SLUG, [SEAL, PLAN], 'blind()'
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Grade requires the exact RIKEN80 production blind seal')
        values.update(BLIND_REF=f'{OWNER}/{SLUG}/1', PRIOR=original['grade'])
        mounts = [values['BLIND_REF'], original['grade'][0]]
        helpers.extend((functions(HERE / 'npx_head_protection.py', ('summary',)),
                        *map(getsource, (split.aggregate, emit, grade))))
        slug, outputs, entry = SLUG + '-score', [RESULT], f'grade({blind_pin!r})'
    prelude = ('import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
               'from math import isclose,isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key}={value!r}' for key, value in values.items()), *helpers, entry)) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, metadata, runtime.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
