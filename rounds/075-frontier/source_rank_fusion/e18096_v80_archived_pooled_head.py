"""Replay the frozen E18096 pooled head policy on archived native scores."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
OWNER = split.OWNER
PANEL = 'e18096'
CASES = 96
SLUGS = {'blind': 'enveda-075-e18096-v80-archived-pooled-head',
         'grade': 'enveda-075-e18096-v80-archived-pooled-head-score'}
SEAL = 'e18096_v80_archived_pooled_head_seal.json'
PLAN = 'e18096_v80_archived_pooled_head_positions.json'
RESULT = 'e18096_v80_archived_pooled_head_score.json'
POLICY = (
    'Keep the exact frozen split experiment eligibility, same-formula top-five challenge, common score spans and '
    'five-percent dual margin. Compare pre-existing native ICEBERG and GLACIER scores on the full ordered measured '
    'spectrum list against the sealed selected-energy pooled positions. Report eligibility and swaps separately '
    'when selecting distinct measured energies preserves or drops acquisitions. No new model requests, candidates, '
    'threshold tuning or competition submission.'
)


def frozen_inputs():
    cfg = split.frozen_inputs()[PANEL]
    ref = f'{OWNER}/{split.SLUGS["blind"]}/1'
    receipt = json.loads((split.REFS / '075-v80-split-acquisition-jiyujia-blind-2026-11-30.json').read_bytes())
    result = receipt['result']
    pin = receipt['aggregate_sha256']
    if ((receipt['ref'], receipt['status'], receipt['kaggle_status']) != (ref, 'VERIFIED_BLIND', 'COMPLETE')
            or sha256((json.dumps(result, allow_nan=False) + '\n').encode()).hexdigest() != pin
            or (result['status'], result['no_labels'], result['competition_submission'], result['policy'])
               != ('sealed', True, False, split.POLICY)
            or result['inputs'][PANEL] != {key: val for key, val in cfg.items() if key != 'grade'}
            or result['counts'][PANEL]['head'] != result['counts'][PANEL]['head_common_support']
            or any(worker['n_scored'] != worker['n_cands'] for worker in result['workers'].values())):
        raise ValueError('The exact label-free selected-energy pooled positions are unavailable')
    return cfg, dict(ref=ref, seal=pin, plan=result['plan_sha256'], counts=result['counts'][PANEL])


def moved(position, slot):
    return slot if slot and position == 1 else 1 if slot and position == slot else position


def blind():
    upstream_path = file_for(inputs, POOLED['ref'], SPLIT_SEAL)
    upstream = json.loads(checked(upstream_path, POOLED['seal']))
    if (upstream['inputs'][PANEL] != CONFIG or upstream['plan_sha256'] != POOLED['plan']
            or upstream['counts'][PANEL] != POOLED['counts'] or upstream['no_labels'] is not True
            or upstream['competition_submission'] is not False):
        raise ValueError('The selected-energy positions are from another blind run')
    pooled = json.loads(checked(upstream_path.with_name(SPLIT_PLAN), POOLED['plan']))[PANEL]
    archive = load_panel(CONFIG)
    cases, _, planned_counts, _ = plan_panel(PANEL, archive)
    expected = {name: count for name, count in POOLED['counts'].items() if not name.endswith('_common_support')}
    if planned_counts != expected or cases.keys() != pooled.keys() or len(cases) != CASES:
        raise ValueError('Archived blind eligibility disagrees with the original selected-energy experiment')
    _, _, scans, _, lanes, _ = archive
    saved, counts = {}, defaultdict(Counter)
    for mid, case in cases.items():
        exact = pooled[mid]
        if case['reason'] != exact['reason'] or case['size'] != exact['size']:
            raise ValueError('Archived and pooled cases do not have the same frozen slate and reason')
        group, native_slot = 'ineligible', 0
        pooled_slot = exact['slots']['pooled_head']
        if 'head' in case.get('pools', {}):
            anchor, choices = case['pools']['head']
            if type(pooled_slot) is not int or pooled_slot not in (0, *choices):
                raise ValueError('The sealed pooled slot is outside the frozen native challenge set')
            selected = selected_scans(scans[mid])
            if not selected or len(selected) != case['energy_count'] or anchor != 1:
                raise ValueError('Frozen native scans or head position changed')
            group = 'same_scans' if selected == scans[mid] else 'dropped_scans'
            score = {model: {mid: lanes[model][1][mid]} for model in MODELS}
            native_slot = choose(case, (mid,), score, 'head')
        elif pooled_slot:
            raise ValueError('Selected-energy arm moved an ineligible case')
        counts[group].update(cases=1, native_swaps=bool(native_slot), pooled_swaps=bool(pooled_slot),
                             exact_slot_agreement=native_slot == pooled_slot,
                             both_swap_different=bool(native_slot and pooled_slot and native_slot != pooled_slot),
                             native_only=bool(native_slot and not pooled_slot),
                             pooled_only=bool(pooled_slot and not native_slot))
        saved[mid] = dict(group=group, size=case['size'], native=native_slot, pooled=pooled_slot)
    eligible = sum(counts[group]['cases'] for group in ('same_scans', 'dropped_scans'))
    if eligible != POOLED['counts']['head_common_support']:
        raise ValueError('The comparator did not retain frozen head eligibility')
    raw = (json.dumps(saved, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / PLAN).write_bytes(raw)
    report = dict(status='sealed', policy=POLICY, cases=len(saved), eligible=eligible, no_labels=True,
                  competition_submission=False, new_model_requests=0,
                  archive_ref=CONFIG['archive'], stock_sha256=CONFIG['stock_pin'], pooled=POOLED,
                  counts={name: dict(count) for name, count in counts.items()}, plan_sha256=sha256(raw).hexdigest())
    (out / SEAL).write_text(json.dumps(report, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)


def grade(pin):
    path = file_for(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(path, pin))
    if ((seal['status'], seal['policy'], seal['cases'], seal['eligible'], seal['no_labels'],
         seal['competition_submission'], seal['new_model_requests'], seal['pooled'], seal['stock_sha256'])
            != ('sealed', POLICY, CASES, POOLED['counts']['head_common_support'], True, False, 0, POOLED, STOCK_PIN)):
        raise ValueError('The expected label-free pooled/native comparator was not sealed')
    plans = json.loads(checked(path.with_name(PLAN), seal['plan_sha256']))
    grade_ref, report_name, report_pin, rows_name, rows_pin, column = ORIGINAL
    reference = file_for(inputs, grade_ref, report_name)
    prior = json.loads(checked(reference, report_pin))
    if (prior['status'], prior['archive']['seal_sha256'], prior['rows_sha256']) != ('scored', ARCHIVE_SEAL, rows_pin):
        raise ValueError('Original stock ranks do not bind the exact E18096 archive')
    labels = {row['molecule_id']: row for row in csv.DictReader(StringIO(checked(
        reference.with_name(rows_name), rows_pin).decode()))}
    _, _, truth, audit = load_partition()
    if (len(labels) != CASES or labels.keys() != plans.keys() or labels.keys() != truth.keys()
            or audit['excluded'] or audit['both_scaffold_disjoint'] != 7 or audit['source_hashes'] != E180_LABEL_PINS):
        raise ValueError('Detached labels and comparators use different E18096 rosters')
    rows = []
    for mid, case in plans.items():
        label, original = truth[mid], int(labels[mid][column])
        limit = min(5, case['size'])
        if (not 0 <= original <= case['size'] or case['group'] not in ('same_scans', 'dropped_scans', 'ineligible')
                or any(type(case[arm]) is not int or case[arm] not in (0, *range(2, limit + 1))
                       for arm in ('native', 'pooled'))
                or case['group'] == 'ineligible' and (case['native'] or case['pooled'])):
            raise ValueError('Invalid rank transposition in the sealed positions')
        rows.append(dict(molecule_id=mid, scaffold=label['scaffold'] or mid, group=case['group'], stock=original,
                         strict=label['train_scaffold_disjoint'] and label['prior_scaffold_disjoint'],
                         native=moved(original, case['native']), pooled=moved(original, case['pooled'])))

    masks = dict(all=rows, head_eligible=[row for row in rows if row['group'] != 'ineligible'],
                 same_scans=[row for row in rows if row['group'] == 'same_scans'],
                 dropped_scans=[row for row in rows if row['group'] == 'dropped_scans'],
                 strict_scaffold=[row for row in rows if row['strict']])
    metrics = {name: dict(cases=len(group), comparisons={f'{arm}_vs_{base}': aggregate(group, arm, base)
                for arm, base in (('stock', 'stock'), ('pooled', 'stock'), ('native', 'stock'), ('native', 'pooled'))}
                if group else {}) for name, group in masks.items()}
    pooled_comparison = json.loads(json.dumps(metrics['all']['comparisons']['pooled_vs_stock']))
    if (pooled_comparison != VERIFIED_POOLED
            or metrics['head_eligible']['cases'] != seal['eligible'] or metrics['strict_scaffold']['cases'] != 7
            or any(metrics[name]['cases'] != seal['counts'].get(name, {}).get('cases', 0)
                   for name in ('same_scans', 'dropped_scans'))):
        raise ValueError('Original pooled score or blind strata did not reproduce')
    result = dict(status='scored', blind_seal_sha256=pin, pooled=POOLED, policy=POLICY, metrics=metrics,
                  new_model_requests=0, competition_submission=False, labels_exported=False)
    (out / RESULT).write_text(json.dumps(result, allow_nan=False) + '\n')
    print(json.dumps(result), flush=True)


def build(stage, out, blind_pin=None):
    cfg, pooled = frozen_inputs()
    common = run_path(str(split.FRONTIER / 'virtual_np/build.py'))
    constants = dict(PANEL=PANEL, CASES=CASES, SEAL=SEAL, PLAN=PLAN, RESULT=RESULT, POLICY=POLICY, POOLED=pooled)
    prelude = ('import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
               'from math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    datasets = [common['WHEEL'] + '/1']
    helpers = [functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates'))]
    identity = functions(split.FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',))
    catalog = split.FRONTIER / 'formula_fiddle/catalog_prior.py'
    if stage == 'blind':
        constants.update(CONFIG={key: val for key, val in cfg.items() if key != 'grade'}, MODELS=split.forward.MODELS,
                         SPLIT_PLAN=split.PLAN, SPLIT_SEAL=split.SEAL)
        helpers.extend((identity, getsource(split.e180_head.formula),
                        functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans', 'payload_file')),
                        functions(catalog, ('digest',)), functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
                        *map(getsource, (split.native.read_lane, split.load_panel, split.native_key, split.selected_scans,
                                         split.matched_pairs, split.plan_panel, split.choose, blind))))
        refs = [cfg['archive'], cfg['bridge'], pooled['ref']]
        entry, outputs = 'blind()', [SEAL, PLAN]
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Grade requires the exact archived-native blind seal SHA-256')
        panel = split.panel
        record = json.loads((split.REFS / '075-v80-split-acquisition-score-2026-11-30.json').read_bytes())
        graded = record['result']
        if (record['status'], graded['status'], graded['blind_seal_sha256']) != ('VERIFIED', 'scored', pooled['seal']):
            raise ValueError('Independent selected-energy pooled score is unavailable')
        constants.update({key: getattr(panel, key) for key in ('PANEL', 'C41', 'PRIOR', 'FOLDS', 'COMPACT', 'PINS', 'SCAN_COLUMNS')})
        constants.update(E180_LABEL_PINS=split.e180.verified_inputs(False)[0]['label_inputs'], ORIGINAL=cfg['grade'],
                         BLIND_REF=f'{OWNER}/{SLUGS["blind"]}/1', ARCHIVE_SEAL=cfg['seal'], STOCK_PIN=cfg['stock_pin'],
                         VERIFIED_POOLED=graded['panels'][PANEL]['arms']['pooled_head'])
        helpers.extend((functions(catalog, ('hill', 'mounted', 'digest')),
                        'def checked_json(path, pin):\n    return json.loads(checked(path, pin))',
                        'from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
                        'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT=rdMolStandardize.TautomerEnumerator()',
                        functions(split.FRONTIER / 'e180_holdout/select.py', ('generic_mol', 'generic_scaffold', 'describe')),
                        identity, getsource(panel.load_partition).replace('checked(', 'checked_json('),
                        functions(HERE / 'npx_head_protection.py', ('summary',)),
                        *map(getsource, (split.aggregate, moved, grade))))
        refs = [constants['BLIND_REF'], cfg['grade'][0], panel.PANEL, panel.C41, panel.PRIOR]
        datasets.extend((panel.FOLDS, panel.COMPACT))
        entry, outputs = f'grade({blind_pin!r})', [RESULT]
    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={val!r}' for key, val in constants.items()),
                           *helpers, entry)) + '\n'
    slug = SLUGS[stage]
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=refs, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, metadata, runtime.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=SLUGS)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
