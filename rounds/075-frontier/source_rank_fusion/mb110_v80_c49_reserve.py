"""Freeze and score the C49 input reserve on the source-masked MassBank panel."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_maxsim_deep_grade as detached
import mb110_maxsim_deep_recall as deep
import mb110_v80_deep_c34_score as massbank
import mb110_v80_first_formula_physics as physics
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from riken80_v80_archived_pooled_head import emit
import riken80_v80_c49_reserve as reserve


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'qingyu1232'
SLUG = 'enveda-075-mb110-v80-c49-reserve'
POLICY = reserve.POLICY.replace('On observed no-APEX, weak-library queries,',
                                'On weak-library queries with both APEX sources masked,')
SEAL = 'mb110_c49_reserve_seal.json'
PLAN = 'mb110_c49_reserve_plan.json'
RESULT = 'mb110_c49_reserve_score.json'


def blind():
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    native = load_archive(inputs, CONFIG['archive'])
    archive = file_for(inputs, STOCK_REF, 'mb110_koushik_seal.json').parent
    e004 = json.loads(checked(archive / 'e004_candidate_inputs.json', CONFIG['archive']['files']['e004_candidate_inputs.json']))
    c45 = original_slates(checked(archive / 'baseline_submission.csv', CONFIG['c45']))
    stock = native['stock']
    if (any(e004[name].keys() != stock.keys() for name in ('prefusion', 'engine2', 'pubchem'))
            or stock.keys() != c45.keys()):
        raise ValueError('The original MassBank fusion and terminal rosters differ')
    for name, pins in CONFIG['lanes'].items():
        for filename, pin in pins.items():
            checked(archive / filename, pin)
        if native['requests'][name].keys() != stock.keys():
            raise ValueError('The original native model did not cover the same roster')

    identify = identity_function()
    plans, reasons = {}, Counter()
    for mid, terminal in sorted(stock.items()):
        first = [literal for literal in e004['prefusion'][mid] if literal and literal != 'CCO']
        second = e004['engine2'][mid].get('smiles', [])
        merged, scores, _ = metric_fusion(first, second, identify, alpha=.6, offset=3., limit=WIDTH)
        early = native['c41'][mid]['pc']
        observed = native['requests']['ice'][mid]['spectra']
        reason, decision = 'protected', {}
        if native['library'][mid] < LIBRARY and mid not in native['proxies']:
            reason = 'no_exact_shared_h1'
            if (first and second and observed and all(scan['adduct'] == '[M+H]+' for scan in observed)
                    and observed == native['requests']['gl'][mid]['spectra']):
                reason, decision = c49_reserve(terminal, c45[mid], early, merged,
                                               [native['scores'][model][mid] for model in MODELS], identify)
        if len(merged) != len(scores) or len(set(map(identify, merged))) != len(merged):
            raise ValueError('The original fusion candidate identities are inconsistent')
        plans[mid] = dict(input_stock=merged, rrf=scores, stock=terminal, c41=early, c45=c45[mid],
                          reason=reason, selection=decision)
        reasons[reason] += 1

    pin = emit(out / PLAN, plans)
    report = dict(status='sealed', cases=len(plans), scans=SCANS, comparison='source-masked APEX',
                  width=WIDTH, counts=dict(reasons), plan_sha256=pin, policy=POLICY, config=CONFIG,
                  no_labels=True, new_model_requests=0, competition_submission=False)
    report_pin = emit(out / SEAL, report)
    print(json.dumps(dict(seal_sha256=report_pin, report=report)), flush=True)


def grade(blind_pin):
    path = file_for(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(path, blind_pin))
    plan = json.loads(checked(path.with_name(PLAN), seal['plan_sha256']))
    if ((seal['status'], seal['config'], seal['policy'], seal['cases'], seal['scans'], seal['width'],
         seal['no_labels'], seal['competition_submission'], seal['new_model_requests'])
            != ('sealed', CONFIG, POLICY, CASES, SCANS, WIDTH, True, False, 0)
            or len(plan) != CASES or dict(Counter(row['reason'] for row in plan.values())) != seal['counts']):
        raise ValueError('Expected the exact source-masked, independently frozen plan')
    truths, stock = grade_truths(inputs)
    if truths.keys() != plan.keys() or any(row['stock'] != stock[mid] for mid, row in plan.items()):
        raise ValueError('The original ranked MassBank roster did not reproduce')
    identify = identity_function()
    rows = []
    for mid, case in plan.items():
        truth, _, label = truths[mid]
        arms = stage_arms(case, identify)
        hit = {name: any(identity_key(identify(s)) == truth for s in candidates)
               for name, candidates in arms.items()}
        rows.append(dict(stock=CONTROL[mid][0], selected=bool(case['selection']), source=label['source'], hit=hit))

    def counts(group):
        return dict(cases=len(group), nominated=sum(row['selected'] for row in group), arms={
            arm: dict(hits=sum(row['hit'][arm] for row in group),
                      gained=sum(row['hit'][arm] and not row['hit']['input_stock'] for row in group),
                      lost=sum(row['hit']['input_stock'] and not row['hit'][arm] for row in group))
            for arm in ARMS})

    misses = [row for row in rows if not row['stock']]
    groups = dict(all=rows, stock_miss=misses, nominated=[row for row in rows if row['selected']],
                  nominated_stock_miss=[row for row in misses if row['selected']],
                  eawag_stock_miss=[row for row in misses if row['source'] == 'Eawag'],
                  other_stock_miss=[row for row in misses if row['source'] != 'Eawag'])
    report = dict(status='scored', cases=len(rows), scope='C49 input membership only', policy=POLICY,
                  blind_seal_sha256=blind_pin, plan_sha256=seal['plan_sha256'],
                  groups={name: counts(group) for name, group in groups.items()},
                  no_individual_rows=True, new_model_requests=0, competition_submission=False)
    report_pin = emit(out / RESULT, report)
    print(json.dumps(dict(result_sha256=report_pin, report=report)), flush=True)


def build(stage, out, author, blind_pin=None):
    archived = physics.source_pins()
    witness = json.loads((REFS / '075-c45-terminal-witness-2026-11-29.json').read_bytes())['prediction']['inputs']['mb110']
    lanes = json.loads((REFS / '075-v4-pc-dual-margin-2026-11-29.json').read_bytes())['prediction']['lane_pins']['mb110']
    config = dict(archive=archived, c45=witness['files']['baseline_submission.csv'], lanes=lanes)
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    values = dict(CONFIG=config, CASES=physics.CASES, SCANS=physics.SCANS, LIBRARY=physics.LIBRARY,
                  STOCK_REF=massbank.BASE_REF, STOCK_PIN=massbank.BASE_STOCK_PIN, MODELS=physics.MODELS,
                  WIDTH=reserve.WIDTH, ORIGINAL_LIMIT=reserve.ORIGINAL_LIMIT, ARMS=reserve.ARMS,
                  POLICY=POLICY, SEAL=SEAL, PLAN=PLAN, RESULT=RESULT)
    shared = [functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates')),
              functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
              functions(HERE / 'e18096_v80_c41_physical_head.py', ('formula',)), getsource(emit)]
    mounts = [massbank.BASE_REF]
    if stage == 'blind':
        helpers = [functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
                   functions(HERE / 'v80_depth_forward.py', ('read_native',)),
                   functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
                   reserve.metric_source(author), *map(getsource, (physics.load_archive, reserve.c49_reserve, blind))]
        slug, output, entry = SLUG, [SEAL, PLAN], 'blind()'
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Independent grading requires the exact blind seal SHA-256')
        values.update({name: getattr(massbank, name) for name in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES',
                                                                'BASE_REF', 'BASE_STOCK_PIN')})
        values.update(CONTROL=massbank.frozen_control(), BLIND_REF=f'{OWNER}/{SLUG}/1')
        mounts.extend((values['BLIND_REF'], massbank.LABEL_REF))
        helpers = list(map(getsource, (massbank.label_data, deep.identity_key, detached.grade_truths,
                                       reserve.stage_arms, grade)))
        slug, output, entry = SLUG + '-score', [RESULT], f'grade({blind_pin!r})'
    header = ('import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
              'from io import StringIO,BytesIO\nfrom math import isfinite\nfrom pathlib import Path\n'
              'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'],
                           'from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula',
                           '\n'.join(f'{key}={value!r}' for key, value in values.items()),
                           *shared, *helpers, entry)) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(outputs=output, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--author', type=Path, default=Path('/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
