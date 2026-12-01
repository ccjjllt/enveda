"""Isolate Exp355's family prior on the native E180121 v80 archive."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_physical_head as archive
import e180121_v80_c41_public_grade as truth_grade
import e180121_v80_public_truth_proof as truth_proof
import npx_cascade_build
from e18096_v80_native_stage_grade import identity_digest
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-e180121-exp355-npf'
SEAL = 'e180121_exp355_npf_seal.json'
ORDERS = 'e180121_exp355_npf_orders.json'
GRADE = 'e180121_exp355_npf_grade.json'
ARMS = ('stock', 'author', 'table_only', 'inverted', 'terminal')
EXP355 = '9326d69adc78f1693b1581c0e99a4a2d050fb21d5cd5de971b82afc975137e77'
NPF = '04786b945bef317ceb18076bb776c62700ff1532c5bdff73e41b69a472ac61dc'
FAMILY_REF = 'dmitriigluzdov/casmi26-natural-product-knowledge-table/10'
POOL_REF = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
POLICY = (
    'Apply the exact Exp355 family prior before E180X on the anonymous source-held E180121 v80 slate. '
    'Reproduce original E180X, VT routing and terminal order on every case. Realign frozen VT logits '
    'to each alternate tower order and reuse the original scorer outputs and candidate budget. '
    'Compare author, table-only, inverted-family-ratio and terminal-order controls. '
    'Only a separate Kaggle job reconstructs and scores the independent labels. No competition submission.'
)


def author_source(book):
    raw = book.read_bytes()
    if sha256(raw).hexdigest() != EXP355:
        raise ValueError('Expected the verified original Exp355 v1 source')
    cells = [''.join(cell['source']) for cell in json.loads(raw)['cells'] if cell['cell_type'] == 'code']
    npf, = (cell for cell in cells if sha256(cell.encode()).hexdigest() == NPF)
    npx, = (cell for cell in cells if 'def npx_featurizer(' in cell)
    featurize, = (node for node in ast.parse(npx).body
                  if isinstance(node, ast.FunctionDef) and node.name == 'npx_featurizer')
    definitions = (node for node in ast.parse(npf).body if isinstance(node, (ast.Assign, ast.FunctionDef)))
    return '\n\n'.join((ast.get_source_segment(npx, featurize),
                        *(ast.get_source_segment(npf, node) for node in definitions)))


def emit(path, value):
    raw = (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def predict(inputs, out, pins):
    import pandas as pd
    from rdkit import rdBase

    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('Expected the official chemistry runtime and a label-free job')
    archive_path = checked(mounted(inputs, pins['archive_ref'], 'pc_guard_blind_seal.json'), pins['archive_sha256'])
    root = archive_path.parent
    sealed = json.loads(archive_path.read_bytes())
    gpu = json.loads(checked(root / 'pc_guard_gpu_archive.json', sealed['gpu_archive_sha256']).read_bytes())
    files = gpu['hashes']
    before_uniq = gpu['used_author_pre_uniq']
    if (sealed['status'], sealed['cases'], sealed['bridge_sha256'], sealed['query_sha256'],
        sealed['stock_last'], gpu['source_sha256'], gpu['stage_status']['e180x'], gpu['original_vt_rule']) != (
            'sealed', CASES, pins['bridge_sha256'], QUERY_SHA, True, SOURCE_SHA, 'applied', RULE):
        raise ValueError('The original fully processed v80 archive or VT rule changed')

    def read(name):
        return checked(root / name, files[name])

    actions = json.loads(read('pc_guard_blind_actions.json').read_bytes())
    roster = actions.keys()
    stock, old, tower, pre_apex, pre_uniq = (pc_guard_rankings(read(name), roster) for name in (
        'koushik_stock.csv', 'pc_guard_pre_e180x.csv', 'submission_before_vt.csv',
        'submission_pre_apex_extlib.csv', 'pc_guard_pre_uniq.csv'))
    vt = json.loads(read('vt_lists.json').read_bytes())
    route = json.loads(read('pc_guard_vt_route.json').read_bytes())
    library = (pd.read_parquet(read('frozen_candidate_evidence.parquet'), columns=['molecule_id', 'library_max'])
               .groupby('molecule_id').library_max.max().to_dict())
    if (len(roster) != CASES or route['failures'] or not vt.keys() <= roster
            or set(route['active']) != {mid for mid, row in actions.items() if row['stock_vt_active']}
            or route['neural_weights'] != [0.125, 0.375, 0.15] or route['prior'] != 0.25):
        raise ValueError('Incomplete or changed archived VT evidence')

    train = checked(mounted(inputs, COMP, 'train.parquet'), TRAIN_PIN)
    family = checked(mounted(inputs, FAMILY_REF, 'natural_products.parquet'), FAMILY_PIN)
    checked(mounted(inputs, POOL_REF, 'pool_meta.parquet'), POOL_PIN)
    audit = json.loads(read('e180x_audit.json').read_bytes())
    tier_a, tier_b, counts = ex_sets(train, inputs)
    if any(counts[key] != audit[key] for key in ('e180', 'other', 'natural', 'tier_a', 'tier_b', 'tables')):
        raise ValueError('E180X tier membership differs from the archive')

    def apply(mid, order):
        active = library.get(mid, 0.0) >= .825 or pre_apex[mid][0] != (pre_uniq[mid] if before_uniq else order)[0]
        scores = vt.get(mid)
        final = merge(order, align_overlay(scores, tower[mid], order), RULE) if active and scores is not None else order
        return final, bool(active)

    key = ex_keyer()
    for mid in roster:
        reference = ex_reorder(old[mid], list(map(key, old[mid])), tier_a, tier_b, audit['use_tier_b'])
        if reference != tower[mid] or apply(mid, reference) != (stock[mid], actions[mid]['stock_vt_active']):
            raise ValueError('Original E180X and VT must replay exactly')

    model, feature, families, ratios, family_of, info = npf_train(train, family.parent)
    if not info['gate_ok'] or info['examples_with_family'] != 204 or info['train'] != 27000:
        raise ValueError('The original family prior did not fit or certify on the pinned sources')
    candidates = {literal for slates in (old, stock) for slate in slates.values() for literal in slate[1:]}
    known, inferred = family_values(candidates, model, feature, families, ratios, family_of)
    reversed_ratios = {name: 1 / value for name, value in ratios.items()}
    reverse_known, reverse_inferred = family_values(candidates, model, feature, families, reversed_ratios, family_of)
    full, inverted = known | inferred, reverse_known | reverse_inferred
    identify = identity_function()
    report, changes = {}, Counter()
    for mid in sorted(roster):
        order = old[mid]
        slates = {'stock': stock[mid]}
        for name, values in (('author', full), ('table_only', known), ('inverted', inverted)):
            alternative = npf_reorder(order, [values.get(literal) for literal in order])
            if order[0] != alternative[0] or Counter(order) != Counter(alternative):
                raise ValueError('The family prior changed the pre-E180X leader or pool')
            revised = ex_reorder(alternative, list(map(key, alternative)), tier_a, tier_b, audit['use_tier_b'])
            slates[name], active = apply(mid, revised)
            changes[f'{name}_pre_e180x'] += alternative != order
            changes[f'{name}_route'] += active != actions[mid]['stock_vt_active']
        slates['terminal'] = npf_reorder(stock[mid], [full.get(literal) for literal in stock[mid]])
        allowed_literals = set(order) | set(vt.get(mid, {}).get('smiles', ()))
        report[mid] = {}
        for name, slate in slates.items():
            identities = list(map(identify, slate))
            if (len(slate) != len(stock[mid]) or None in identities or len(set(identities)) != len(identities)
                    or not set(slate) <= allowed_literals):
                raise ValueError('A slate changed the budget or introduced an unscored structure')
            report[mid][name] = list(map(identity_digest, identities))
            changes[f'{name}_last'] += slate != stock[mid]
            changes[f'{name}_r1'] += identities[0] != identify(stock[mid][0])

    plan_pin = emit(out / ORDERS, report)
    result = dict(status='sealed', policy=POLICY, cases=len(roster), pins=pins, author_gate=info,
                  plan_sha256=plan_pin, stock_sha256=files['koushik_stock.csv'], changed=dict(changes),
                  table_known=len(known), inferred=len(inferred), reference_stock_matches=len(roster),
                  labels_mounted=False, competition_submission=False, runtime_sha256=digest(Path(__file__)))
    result_pin = emit(out / NPF_SEAL, result)
    print(json.dumps(dict(result_sha256=result_pin, **result)), flush=True)


def grade(inputs, out, pins):
    source = checked(mounted(inputs, PREDICTION, NPF_SEAL), pins['blind_sha256'])
    seal = json.loads(source.read_bytes())
    if (seal['status'], seal['policy'], seal['cases'], seal['labels_mounted'], seal['competition_submission'],
        seal['reference_stock_matches'], seal['pins']) != ('sealed', POLICY, CASES, False, False, CASES, pins['blind']):
        raise ValueError('The detached blind intervention changed')
    plan = json.loads(checked(source.with_name(ORDERS), seal['plan_sha256']).read_bytes())
    bridge = pins['blind']
    truth, binding, truth_pin = read_public_assignment(inputs, bridge['bridge_ref'], bridge['bridge_sha256'],
                                                       pins['compact_ref'], pins['compact_sha256'])
    if (truth_pin != TRUTH_SHA or plan.keys() != truth.keys()
            or binding != dict(exact_compact_scan_bindings=SCANS, distinct_peak_signatures=SCANS,
                               ambiguous_scan_signatures=0)):
        raise ValueError('The independent assignment does not reproduce the preverified truth roster')
    root = mounted(inputs, bridge['archive_ref'], 'pc_guard_blind_seal.json').parent
    original = pc_guard_rankings(checked(root / 'koushik_stock.csv', seal['stock_sha256']), truth.keys())
    identify = identity_function()
    scores = []
    for mid, target in truth.items():
        orders = plan[mid]
        stock = list(map(identity_digest, map(identify, original[mid])))
        if orders.keys() != set(ARMS) or orders['stock'] != stock or any(len(slate) != len(stock) for slate in orders.values()):
            raise ValueError('The sealed experiment does not reproduce original candidates and widths')
        key = identity_digest(target['identity'])
        row = {name: slate.index(key) + 1 if key in slate else 0 for name, slate in orders.items()}
        scores.append(dict(molecule_id=mid, scaffold=target['scaffold'] or mid, **row))
    metrics = {}
    for arm in ARMS:
        metrics[arm] = summary(scores, arm, 'stock')
        for item in metrics[arm]['cutoffs'].values():
            item.update(gained=len(item['gained']), lost=len(item['lost']))
    result = dict(status='scored', policy=POLICY, pins=pins, metrics=metrics, cases=len(scores),
                  changed=seal['changed'], stock_sha256=seal['stock_sha256'], truth_sha256=truth_pin,
                  individual_rows_exported=False, competition_submission=False, runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(result_sha256=emit(out / GRADE, result), **result)), flush=True)


def build(stage, out, original, exp355, blind_sha256=None):
    pins = archive.build_inputs()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    owner = archive.OWNER
    declarations = dict(NPF_SEAL=SEAL, ORDERS=ORDERS, GRADE=GRADE, POLICY=POLICY, ARMS=ARMS,
                        PREDICTION=f'{owner}/{SLUG}-blind/1')
    helper = (functions(HERE / 'pc_guard_riken_archive.source', ('pc_guard_rankings',)),
              *map(getsource, (identity_digest, emit)))
    datasets = [common['WHEEL'] + '/1']
    if stage == 'blind':
        historical = json.loads((archive.source.REFERENCES / '075-npf-cascade-2026-11-28.json').read_bytes())
        if historical['status'] != 'SCORED':
            raise ValueError('Expected archived inputs for the earlier independently scored NPF replay')
        tiers = historical['blind']['e180x_tiers']
        declarations.update(CASES=archive.source.CASES, QUERY_SHA=archive.source.QUERY_SHA,
                            SOURCE_SHA=archive.source.BASE_SHA, COMP=COMP, TRAIN_PIN=tiers['training_sha256'],
                            FAMILY_REF=FAMILY_REF, POOL_REF=POOL_REF, POOL_PIN=tiers['tables']['pool_meta'],
                            FAMILY_PIN=tiers['tables']['natural_products'])
        family_values = functions(HERE / 'npf_transfer.py', ('family_values',))
        family_values = family_values.replace('    from author_npf import npf_score\n', '')
        prelude = ('from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest, sha256\n'
                   'import json, subprocess, sys\nfrom pathlib import Path\nimport numpy as np\n'
                   'inputs = Path("/kaggle/input")', common['METRIC_BOOTSTRAP'],
                   functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
                   functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                   author_source(exp355), npx_cascade_build.extract_author(original).decode(),
                   functions(HERE / 'npx_cascade.py', ('align_overlay',)), family_values)
        mounts, datasets = [pins['archive_ref']], datasets + [FAMILY_REF, POOL_REF]
        competition, output, entry = [COMP], SEAL, predict
    else:
        if not re.fullmatch(r'[0-9a-f]{64}', blind_sha256 or ''):
            raise ValueError('The independent grade needs the verified exact blind seal')
        declarations.update(TRUTH_SHA=truth_grade.TRUTH_SHA)
        pins = dict(blind=pins, blind_sha256=blind_sha256, **truth_grade.verified_truth())
        prelude = ('from collections import defaultdict', *truth_proof.proof_runtime(common, 'public'),
                   functions(HERE / 'npx_head_protection.py', ('summary',)))
        mounts = [declarations['PREDICTION'], pins['blind']['archive_ref'], pins['blind']['bridge_ref']]
        datasets.append(pins['compact_ref'])
        competition, output, entry = [], GRADE, grade
    constants = '\n'.join(f'{key} = {value!r}' for key, value in declarations.items())
    code = '\n\n'.join((*prelude, constants, *helper, getsource(entry),
                       f'{entry.__name__}(inputs, Path("/kaggle/working"), {pins!r})')) + '\n'
    slug = f'{SLUG}-{stage}'
    compile(code, slug, 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competition,
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, metadata, code.encode(), dict(stage=stage, device='CPU', output=output, pins=pins))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--original', type=Path)
    cli.add_argument('--exp355', type=Path)
    cli.add_argument('--blind-sha256')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
