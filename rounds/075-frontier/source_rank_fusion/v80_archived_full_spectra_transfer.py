"""Compare strict acquisition gating with exact full-H1 replay on two source-held panels."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import pluskal64_v80_archived_pooled_head as pluskal
from pluskal_v80_acquisition_archive import write_package
import production_v80_archived_pooled_head as production
from real_trace_build import functions
import riken80_v80_archived_pooled_head as riken
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
OWNER = split.OWNER
SLUG = 'enveda-075-v80-full-h1-transfer'
SEAL = 'v80_full_h1_transfer_seal.json'
PLAN = 'v80_full_h1_transfer_positions.json'
RESULT = 'v80_full_h1_transfer_score.json'
PANELS = ('pluskal64', 'riken80')
POLICY = (
    'Exploratory source-held comparison. Both arms require the original ordered full ICE and GL H1 requests, '
    'finite original library confidence below 0.825, observed no APEX promotion, original C34 top-five evidence '
    'and both normalized score margins at least 0.05. Only an existing same-formula final position 2–5 may '
    'swap with the head. The strict control also requires the unchanged compatible multi-energy native scan group. '
    'The full-H1 arm reuses the original requests when nonempty without requiring distinct scalar energies. '
    'No fabricated energies, candidate insertions, model requests, training or competition submission.'
)


def frozen():
    pcfg, prior = pluskal.frozen_inputs(OWNER)
    original = split.frozen_inputs()['riken80']
    rcfg = {name: item for name, item in original.items() if name not in ('grade', 'early', 'early_pin')}
    refs = dict(pluskal64=f'{OWNER}/{pluskal.SLUG}/1', riken80=f'{OWNER}/{riken.SLUG}/1')
    settings = (('pluskal64', '075-pluskal64-v80-pooled-head-blind-2026-11-30.json', pluskal),
                ('riken80', '075-riken80-v80-archived-pooled-head-blind-2026-11-30.json', riken))
    controls = {}
    for panel, name, module in settings:
        receipt = json.loads((split.REFS / name).read_bytes())
        result = receipt['result']
        pin = receipt['aggregate_sha256']
        if ((receipt['ref'], receipt['status'], receipt['kaggle_status'], result['status'],
             result['no_labels'], result['new_model_requests'], result['competition_submission']) !=
                (refs[panel], 'VERIFIED_BLIND', 'COMPLETE', 'sealed', True, 0, False)
                or not re.fullmatch('[a-f0-9]{64}', pin) or sum(result['reasons'].values()) != result['cases']):
            raise ValueError('Expected the exact existing strict control')
        controls[panel] = dict(ref=refs[panel], seal=module.SEAL, plan=module.PLAN, pin=pin)
        if panel == 'pluskal64':
            native = receipt['native_seal']
            native_pin = result['native_seal_sha256']
            if (result['input'] != pcfg or set(native['files']) != set(production.NATIVE_FILES)
                    or not re.fullmatch('[a-f0-9]{64}', native_pin)
                    or sha256((json.dumps(native, sort_keys=True, separators=(',', ':'), allow_nan=False)
                               + '\n').encode()).hexdigest() != native_pin
                    or any(not re.fullmatch('[a-f0-9]{64}', value) for value in native['files'].values())):
                raise ValueError('Pluskal six-file native provenance changed')
            pcfg.update(native_pins=native['files'])
            controls[panel].update(native=pluskal.NATIVE, native_pin=native_pin)
        else:
            if (result['input'] != rcfg or any(not re.fullmatch('[a-f0-9]{64}', result[key]) for key in
                                              ('early_c34_sha256', 'e004_sha256'))):
                raise ValueError('RIKEN native and E004 source commitments changed')
            rcfg.update(early=riken.EARLY, early_pin=result['early_c34_sha256'], e004_pin=result['e004_sha256'])
    ledgers = dict(pluskal64=dict(ref=pluskal.prior_vt.PRIOR_REF, seal=pluskal.prior_ft.RESULT,
                                rows=pluskal.prior_ft.ROWS, **prior), riken80=original['grade'])
    return dict(pluskal64=pcfg, riken80=rcfg), controls, ledgers


def blind():
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The original detached identity runtime is required')
    plans, reports = {}, {}
    identify = identity_function()
    for panel in PANELS:
        cfg, control = CONFIG[panel], CONTROLS[panel]
        path = file_for(inputs, control['ref'], control['seal'])
        strict = json.loads(checked(path, control['pin']))
        prior = json.loads(checked(path.with_name(control['plan']), strict['plan_sha256']))
        if 'native' in control:
            native = json.loads(checked(path.with_name(control['native']), control['native_pin']))
            if strict['native_seal_sha256'] != control['native_pin'] or native['files'] != cfg['native_pins']:
                raise ValueError('Pluskal worker cache differs from the previously sealed native commitment')
        original = file_for(inputs, cfg['archive'], 'pc_guard_gpu_archive.json')
        manifest = json.loads(checked(original, cfg['gpu']))
        verification = json.loads(checked(original.with_name('e004_verification.json'), cfg['e004_pin']))
        if (manifest['hashes']['e004_verification.json'] != cfg['e004_pin']
                or verification['hashes'][cfg['early']] != cfg['early_pin']
                or any(verification['stages'][model] != json.loads(checked(original.parent / name, cfg['native_pins'][name]))
                       for model in MODELS for name in (f'{model}_work/{model}_out.json.meta.json',))):
            raise ValueError('The unchanged early C34 and H1 worker metadata must agree')
        stock, early, scans, protected, lanes, _ = load_panel(cfg)
        if (stock.keys() != prior.keys() or stock.keys() != early.keys()
                or len(stock) != cfg['cases'] or strict['cases'] != len(stock) or strict['scans'] != cfg['scans']):
            raise ValueError('Different evaluation cohort or original candidate slate')
        plans[panel], strict_counts, full_counts = {}, Counter(), Counter()
        for mid, slate in sorted(stock.items()):
            workers = [(lanes[model][0].get(mid, {}), lanes[model][1].get(mid, {})) for model in MODELS]
            a, reason_a = archived_pooled_head_slot(slate, early[mid], scans[mid], workers, not protected[mid], identify)
            b, reason_b = full_h1_head_slot(slate, early[mid], scans[mid], workers, not protected[mid], identify)
            if (prior[mid] != dict(size=len(slate), slot=a, reason=reason_a)
                    or (reason_a != 'no_exact_pooled_acquisitions' and (a, reason_a) != (b, reason_b))
                    or any(slot and not 2 <= slot <= min(5, len(slate)) for slot in (a, b))):
                raise ValueError('The strict arm or a protected and unaffected row changed')
            strict_counts[reason_a] += 1
            full_counts[reason_b] += 1
            plans[panel][mid] = dict(size=len(slate), strict=a, full_h1=b)
        if strict_counts != strict['reasons']:
            raise ValueError('The original strict reason counts did not reproduce')
        reports[panel] = dict(cases=len(stock), scans=cfg['scans'], strict=dict(strict_counts), full_h1=dict(full_counts),
                              strict_swaps=strict_counts['swap'], full_h1_swaps=full_counts['swap'],
                              strict_and_full_h1_differ=sum(v['strict'] != v['full_h1'] for v in plans[panel].values()))
    report = dict(status='sealed', policy=POLICY, cases=sum(row['cases'] for row in reports.values()),
                  controls=CONTROLS, inputs=CONFIG, panels=reports, plan_sha256=emit(out / PLAN, plans),
                  no_labels=True, new_model_requests=0, competition_submission=False)
    pin = emit(out / SEAL, report)
    print(json.dumps(dict(seal_sha256=pin, report=report)), flush=True)


def score_panel(panel, plan):
    cfg, ledger = CONFIG[panel], LEDGERS[panel]
    if panel == 'pluskal64':
        path = file_for(inputs, ledger['ref'], ledger['seal'])
        prior = json.loads(checked(path, ledger['result_pin']))
        rows_file, rows_pin, column = ledger['rows'], ledger['rows_pin'], 'stock'
        if (prior['input_pins'], prior['labels_seal_sha256'], prior['rows_sha256'], prior['cases'], prior['scans']) != (
                ledger['pins'], ledger['labels_pin'], rows_pin, cfg['cases'], cfg['scans']):
            raise ValueError('Pluskal score ledger does not match the original sealed archive')
        expected = prior['metrics']['stock']
    else:
        ref, filename, pin, rows_file, rows_pin, column = ledger
        path = file_for(inputs, ref, filename)
        prior = json.loads(checked(path, pin))
        if (prior['blind_seal_sha256'], prior['gpu_archive_sha256'], prior['query_sha256'], prior['rows_sha256']) != (
                cfg['seal'], cfg['gpu'], cfg['query'], rows_pin):
            raise ValueError('RIKEN score ledger does not match the original sealed archive')
        expected = prior['metrics']['all']['relative_to_stock']['stock']
    labels = list(csv.DictReader(StringIO(checked(path.with_name(rows_file), rows_pin).decode())))
    if (prior['status'] != 'scored' or len(plan) != cfg['cases'] or len(labels) != len(plan)
            or {row['molecule_id'] for row in labels} != plan.keys()):
        raise ValueError('The original rank ledger and blind decisions do not have the same roster')
    rows = []
    for label in labels:
        mid = label['molecule_id']
        original, choice = int(label[column]), plan[mid]
        if not 0 <= original <= choice['size']:
            raise ValueError('Invalid original rank')
        row = dict(molecule_id=mid, scaffold=label['scaffold'], stock=original)
        for arm in ('strict', 'full_h1'):
            slot = choice[arm]
            if type(slot) is not int or slot not in (0, *range(2, min(5, choice['size']) + 1)):
                raise ValueError('A sealed position escaped its original candidate window')
            row[arm] = slot if slot and original == 1 else 1 if slot and original == slot else original
        rows.append(row)
    stock = aggregate(rows, 'stock', 'stock')
    if (abs(stock['mrr25'] - expected['mrr25']) > 1e-12
            or any(value['count'] != expected['cutoffs'][str(rank)]['count'] for rank, value in stock['cutoffs'].items())):
        raise ValueError('The independent original score did not reproduce')
    return dict(stock=stock, strict=aggregate(rows, 'strict', 'stock'),
                full_h1=aggregate(rows, 'full_h1', 'stock'), full_h1_vs_strict=aggregate(rows, 'full_h1', 'strict'))


def grade(pin):
    path = file_for(inputs, BLIND_REF, SEAL)
    report = json.loads(checked(path, pin))
    plans = json.loads(checked(path.with_name(PLAN), report['plan_sha256']))
    if ((report['status'], report['no_labels'], report['new_model_requests'], report['competition_submission'],
         report['policy'], report['inputs'], report['controls']) != ('sealed', True, 0, False, POLICY, CONFIG, CONTROLS)
            or set(plans) != set(PANELS)):
        raise ValueError('Expected the exact frozen blind comparative position plan')
    panels = {}
    for panel in PANELS:
        plan, summary = plans[panel], report['panels'][panel]
        if (sum(bool(row['strict']) for row in plan.values()) != summary['strict_swaps']
                or sum(bool(row['full_h1']) for row in plan.values()) != summary['full_h1_swaps']):
            raise ValueError('Blind action counts do not agree with sealed positions')
        panels[panel] = dict(**summary, metrics=score_panel(panel, plan))
    result = dict(status='scored', policy=POLICY, blind_seal_sha256=pin, cases=report['cases'], panels=panels,
                  no_individual_rows=True, new_model_requests=0, competition_submission=False)
    result_pin = emit(out / RESULT, result)
    print(json.dumps(dict(result_sha256=result_pin, report=result)), flush=True)


def build(stage, out, blind_pin=None):
    config, controls, ledgers = frozen()
    common = run_path(str(split.FRONTIER / 'virtual_np/build.py'))
    values = {name: globals()[name] for name in ('PANELS', 'POLICY', 'SEAL', 'PLAN', 'RESULT')}
    values.update(CONFIG=config, CONTROLS=controls, MODELS=production.MODELS)
    helpers = [functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked')), getsource(riken.emit)]
    if stage == 'blind':
        selector = getsource(production.archived_pooled_head_slot)
        gate = "    selected = selected_scans(measured)\n    if not selected or selected != measured:\n"
        if selector.count(gate) != 1:
            raise ValueError('The exact production selector no longer has the prescribed single guard')
        alternate = selector.replace(gate, "    if not measured or any(scan['adduct'] != '[M+H]+' for _, scan in measured):\n")
        alternate = alternate.replace('def archived_pooled_head_slot(', 'def full_h1_head_slot(', 1)
        helpers.extend((functions(HERE / 'sim_pair_real_blind.py', ('original_slates',)),
                        functions(split.FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest',)),
                        functions(split.FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                        functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans', 'payload_file', 'formula')),
                        functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
                        *map(getsource, (split.native.read_lane, split.load_panel, split.native_key, split.selected_scans)),
                        selector, alternate, getsource(blind)))
        mounts = [value for panel in PANELS for value in
                  (config[panel]['archive'], config[panel]['bridge'], controls[panel]['ref'])]
        slug, outputs, entry = SLUG, [SEAL, PLAN], 'blind()'
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Independent scoring requires the exact previously sealed blind SHA-256')
        values.update(LEDGERS=ledgers, BLIND_REF=f'{OWNER}/{SLUG}/1')
        helpers.extend((functions(HERE / 'npx_head_protection.py', ('summary',)),
                        *map(getsource, (split.aggregate, score_panel, grade))))
        mounts = [values['BLIND_REF'], ledgers['pluskal64']['ref'], ledgers['riken80'][0]]
        slug, outputs, entry = SLUG + '-score', [RESULT], f'grade({blind_pin!r})'
    imports = ('import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
               'from math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    runtime = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{name}={value!r}' for name, value in values.items()), *helpers, entry)) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, metadata, runtime.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--blind-pin')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
