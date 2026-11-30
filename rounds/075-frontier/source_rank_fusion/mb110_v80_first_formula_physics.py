"""Compare paired first-formula offers with the archived v80 ICEBERG and GLACIER route."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import zlib

import mb110_v80_deep_c34_score as baseline
import mb110_v80_first_formula_supply as supply
from real_trace_build import functions
from v80_depth_forward import MODEL_PINS


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = 'jiyujia'
GPU_OWNERS = (OWNER, 'qingyu1232', 'zhuating', 'ccjjllt')
SLUG = 'enveda-075-mb110-v80-first-formula-physics'
ASSET = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
GPU_IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'
SEAL, PREDICTIONS = 'mb110_v80_first_formula_physics_seal.json', 'mb110_v80_first_formula_physics.json'
RESULT, RANKS = 'mb110_v80_first_formula_physics_grade.json', 'mb110_v80_first_formula_physics_ranks.csv'
OFFER_ARMS = ('control', 'expanded')
ARMS = ('stock', *OFFER_ARMS)
MODELS = ('ice', 'gl')
CASES, SCANS, BUDGET, SLOT, LIBRARY = 110, 170, 25, 6, .825
POLICY = (
    'Use the sealed same-formula offers after reproducing the actual archived C41 order. '
    'Score the selected offers and shared anchors with the original two models and byte-identical measured [M+H]+ '
    'spectra. Reuse scores only for finite archived pairs. Protect the original C41 first and non-first-formula '
    'slots, and apply only on common complete score support. In a separate terminal overlay, protect the stock '
    'first five. Insert one selected original-source outsider at rank six when both physical scores exceed one '
    'same-formula stock top-five anchor. '
    'No labels in prediction, no end-to-end terminal replay, and no competition submission.'
)
COMPARISONS = {
    'control': (('control',), (('control', 'stock'),)),
    'expanded': (OFFER_ARMS, (('expanded', 'control'), ('expanded', 'stock'), ('control', 'stock'))),
}


def load_archive(inputs, pins):
    from io import BytesIO
    import pyarrow.parquet as pq

    seal_path = file_for(inputs, STOCK_REF, 'mb110_koushik_seal.json')
    seal = json.loads(checked(seal_path, pins['seal']))
    if (seal['status'], seal['queries'], seal['queries_sha256'], seal['hashes']['koushik_stock.csv'],
            seal['native']['provenance_sha256']) != ('sealed', CASES, pins['query'], STOCK_PIN,
                                                   pins['files']['final_top5_c41_provenance.json']):
        raise ValueError('Expected the exact v80 MassBank archive and original stock')
    root = seal_path.parent

    def read(name):
        return json.loads(checked(root / name, pins['files'][name]))

    stock = original_slates(checked(root / 'koushik_stock.csv', STOCK_PIN))
    prior = original_slates(checked(root / 'submission_before_vt.csv', pins['files']['submission_before_vt.csv']))
    c34 = read('pc_lists.json')
    c41 = read('e004_candidate_inputs.json')['pubchem']
    branches, vt = read('four_source_lists.json'), read('vt_lists.json')
    provenance = read('final_top5_c41_provenance.json')
    library, files = provenance['library'], provenance['file_sha256']
    apex = read('apex_extlib_audit.json')
    if (apex['status'], sorted(apex['sources']), apex['molecules']) != ('excluded by source', ['gnps', 'massbank'], CASES):
        raise ValueError('Original MassBank APEX source masking changed')
    evidence = pq.read_table(BytesIO(checked(root / 'frozen_candidate_evidence.parquet',
                                             pins['files']['frozen_candidate_evidence.parquet'])),
                             columns=['molecule_id', 'processed', 'proxy_gl']).to_pylist()
    if {r['molecule_id'] for r in evidence} != stock.keys() or any(r['processed'] is not True for r in evidence):
        raise ValueError('The archived GLACIER proxy audit lost original queries')
    proxies = {r['molecule_id'] for r in evidence if r['proxy_gl']}
    spectra, requests, scores, runtime = {}, {}, {}, {}
    for model in MODELS:
        folder = root / f'{model}_work'
        for name in ('in.json', 'out.json', 'out.json.meta.json'):
            relative = f'{model}_work/{model}_{name}'
            checked(root / relative, files[relative])
        request, scores[model], runtime[model] = read_native(model, folder)
        spectra[model] = spectral_array_bytes(request)
        requests[model] = {row['mid']: row for row in json.loads(request.read_bytes())}
    if (len(stock) != CASES or sum(len(r['spectra']) for r in requests['ice'].values()) != SCANS
            or any(part.keys() != stock.keys() for part in (prior, c34, c41, branches, library, *requests.values()))
            or not vt.keys() <= stock.keys() or spectra['ice'] != spectra['gl']
            or any(not finite_score(v) for v in library.values())):
        raise ValueError('The v80 stage rosters or accepted original spectral bytes differ')
    return dict(stock=stock, prior=prior, c34=c34, c41=c41, branches=branches, vt=vt, library=library,
                proxies=proxies, requests=requests, scores=scores, spectra=spectra['ice'], runtime=runtime)


def offer_rows(offer, expected_formula, identities, author_keys, identify, formula):
    first = offer['formula']
    if RELAY and OFFER_ARMS != ('control',):
        raise ValueError('Only the frozen original coarse offers can be relayed')
    paired_count = offer['paired_count'] if RELAY else len(offer['expanded'])
    if first != expected_formula or not 1 <= len(offer['control']) == paired_count <= BUDGET:
        raise ValueError('The first formula or frozen matched offer counts changed')
    arms = {}
    for arm in OFFER_ARMS:
        rows, seen, native = [], identities.copy(), author_keys.copy()
        for literal, author, metric, calibrated, raw, pop in offer[arm]:
            key = identify(literal)
            if (key is None or key[0] != metric or key in seen or not isinstance(author, str) or not author
                    or author in native or formula(literal) != first or not all(map(finite_score, (calibrated, raw, pop)))):
                raise ValueError('A frozen offer is invalid, duplicated, or inconsistent with the C34 calibration')
            rows.append((literal, author, calibrated, first))
            seen.add(key)
            native.add(author)
        arms[arm] = rows
    return arms


def plan(offers, archive, helpers, identify, formula):
    completed, pending, skipped, requests = {}, {}, {}, []
    for mid, slate in archive['stock'].items():
        start = archive['c34'][mid]
        literals, keys, fz = (start[n] for n in ('pc', 'pc_keys', 'pc_fz'))
        forms = [formula(s) for s in literals]
        archived = archive['c41'][mid]
        candidate_stock = archived['pc']
        branch, library = archive['branches'][mid], archive['library'][mid]
        completed[mid] = dict(c41=dict.fromkeys(ARMS, candidate_stock), terminal=dict.fromkeys(ARMS, slate),
                              c41_paired=False, nominees=dict.fromkeys(OFFER_ARMS), reproduced=False)
        if (not len(literals) == len(keys) == len(fz) <= BUDGET or not all(map(finite_score, fz))
                or len(set(keys)) != len(keys) or None in forms or branch['pubchem'] != candidate_stock):
            raise ValueError(f'The archived C34 and C41 branch snapshots are inconsistent at {mid}')
        original_scores = [archive['scores'][m][mid] for m in MODELS]
        order = c41_permutation((literals, keys, fz, forms if library < .9 else []), original_scores, helpers)
        if ([literals[i] for i in order] != candidate_stock or [keys[i] for i in order] != archived['pc_keys']
                or fz[:1] + [fz[i] for i in order][1:] != archived['pc_fz']):
            skipped[mid] = 'original_c41_not_reproduced'
            continue
        completed[mid]['reproduced'] = True
        if mid not in offers:
            skipped[mid] = 'not_in_equal_budget_supply'
            continue
        if library >= LIBRARY or mid in archive['proxies']:
            skipped[mid] = 'protected_or_proxy'
            continue
        first = forms[0]
        positions = [i for i, value in enumerate(forms) if value == first]
        if len(positions) < 2:
            skipped[mid] = 'first_formula_has_no_mutable_slot'
            continue
        native = archive['requests']
        scan = native['ice'][mid]['spectra']
        if any(s['adduct'] != '[M+H]+' or s['mode'] != 'positive' or not finite_score(s['prec'])
               or s['prec'] <= 0 or not s['mz'] or len(s['mz']) != len(s['it']) for s in scan):
            skipped[mid] = 'unsupported_native_scan'
            continue
        c34_ids = {identify(s) for s in literals}
        if None in c34_ids:
            skipped[mid] = 'unknown_metric_identity'
            continue
        tails = offer_rows(offers[mid], first, c34_ids, set(keys), identify, formula)
        original = list(zip(literals, keys, fz, forms, strict=True))
        group = [original[i] for i in positions]
        anchors = [s for s in slate[:SLOT - 1] if formula(s) == first]
        required = list(dict.fromkeys([*(r[0] for r in group), *(r[0] for a in OFFER_ARMS for r in tails[a]), *anchors]))
        archived_joint = {s for s in required if all(finite_score(row.get(s)) for row in original_scores)}
        new = [s for s in required if s not in archived_joint]
        if new:
            requests.append(dict(mid=mid, spectra=scan, cands=new))
        known = [slate, archive['prior'][mid], literals, *branch.values(), archive['vt'].get(mid, {}).get('smiles', []),
                 *(native[m][mid]['cands'] for m in MODELS)]
        blocked = {identify(s) for rows in known for s in rows}
        pending[mid] = dict(positions=positions, group=group, tails=tails, anchors=anchors, blocked=blocked,
                            required=required, reused=archived_joint, scan_n=len(scan))
    return completed, pending, skipped, requests


def run_forward(requests, raw_spectra, packages, helpers, stock_runtime, work):
    scores, receipt = {}, {}
    if not requests:
        return dict.fromkeys(MODELS, {}), receipt
    site = work / 'site'
    _claw_preseed_site(str(packages['ice']), str(site))
    expected = {r['mid']: raw_spectra[r['mid']] for r in requests}
    wire = json.dumps(requests).encode()
    for model, budget in zip(MODELS, (5000, 3000), strict=True):
        dest = work / model
        dest.mkdir()
        opts = dict(workdir=str(dest), device='cuda', site=str(site), budget_s=budget, grace_s=45,
                    extra_args=['--any-rdkit'])
        if model == 'ice':
            helpers[model].run_ice(str(packages[model]), requests, **opts)
        else:
            helpers[model].run_gl(str(packages[model]), requests, wheels=str(packages['ice'] / 'wheels'), **opts)
        path, scores[model], md = read_native(model, dest)
        if (path.read_bytes() != wire or spectral_array_bytes(path) != expected
                or any(md[lib] != stock_runtime[model][lib] for lib in ('rdkit', 'torch'))):
            raise ValueError(f'{model} did not use the original spectrum bytes, shared union, or runtime')
        receipt[model] = dict(**md, request_sha256=sha256(wire).hexdigest(), budget_seconds=budget)
    return scores, receipt


def rerank_pair(result, design, archived, scored, helper, identify):
    c41, stock = result['c41']['stock'], result['terminal']['stock']
    positions, group, tails = [design[k] for k in ('positions', 'group', 'tails')]
    scores = [{s: a[s] if s in design['reused'] else b.get(s) for s in design['required']}
              for a, b in zip(archived, scored, strict=True)]
    offers = {arm: group + tails[arm] for arm in OFFER_ARMS}
    if not all(finite_score(lane[row[0]]) for lane in scores for cohort in offers.values() for row in cohort):
        return False
    result['c41_paired'] = True
    anchor_scores = [(scores[0][s], scores[1][s]) for s in design['anchors']
                     if all(finite_score(lane[s]) for lane in scores)]
    old_head = next(row for row in group if row[0] == c41[0])
    for arm, cohort in offers.items():
        arguments = list(map(list, zip(*cohort, strict=True)))
        order = list(helper.rerank_multi(*arguments, scores, [1., 1.], top_n=len(cohort)))
        if sorted(order) != list(range(len(cohort))):
            raise ValueError('The original ICE/GL C41 fusion lost candidate positions')
        picks = [old_head] + [cohort[i] for i in order if cohort[i] != old_head]
        chosen = list(c41)
        for position, row in zip(positions, picks[:len(positions)], strict=True):
            chosen[position] = row[0]
        allowed = {row[0] for row in tails[arm]}
        seen = set(map(identify, c41))
        identities = list(map(identify, chosen))
        # Preserve historical identity aliases while disallowing any new collision from a supplement.
        if any(identities.count(k) > 1 for k in set(identities) - seen):
            raise ValueError('The exploration introduced a new duplicate identity')
        result['c41'][arm] = chosen
        for literal in chosen:
            if (literal in allowed and identify(literal) not in design['blocked']
                    and any(scores[0][literal] > ice and scores[1][literal] > gl for ice, gl in anchor_scores)):
                result['nominees'][arm] = literal
                result['terminal'][arm] = stock[:SLOT - 1] + [literal] + stock[SLOT - 1:-1]
                break
    return True


def sealed_pair(inputs, ref, seal_name, rows_name, seal_pin, rows_hash_field):
    if RELAY:
        raw_seal, raw_rows = (zlib.decompress(base64.b85decode(part)) for part in RELAY)
        if sha256(raw_seal).hexdigest() != seal_pin:
            raise ValueError('The relayed seal differs from the exact Kaggle output')
        seal = json.loads(raw_seal)
        if sha256(raw_rows).hexdigest() != (CONTROL_PROJECTION_SHA or seal[rows_hash_field]):
            raise ValueError('The relayed rows differ from the immutable package')
        return seal, json.loads(raw_rows)
    path = file_for(inputs, ref, seal_name)
    seal = json.loads(checked(path, seal_pin))
    return seal, json.loads(checked(path.with_name(rows_name), seal[rows_hash_field]))


def blind(inputs, out, pins, supply_pin):
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3' or any(any(inputs.rglob(name)) for name in ('labels.parquet', 'score_labels.parquet')):
        raise ValueError('Run the actual physical blind stage with metric RDKit and no labels')
    RDLogger.DisableLog('rdApp.*')
    seal, offers = sealed_pair(inputs, SUPPLY_REF, SUPPLY_SEAL, SUPPLY_ROWS, supply_pin, 'rows_sha256')
    if (seal['status'], seal['no_labels'], seal['competition_submission'], seal['cases'], seal['scans'], seal['policy']) != (
            'sealed', True, False, CASES, SCANS, SUPPLY_POLICY) or seal['pins']['archive_seal_sha256'] != pins['seal']:
        raise ValueError('The supply seal does not bind the original archived v80 query')
    archive = load_archive(inputs, pins)
    if (len(offers) != seal['active'] or sum(len(x['control']) for x in offers.values()) != seal['equal_budget']
            or offers.keys() & seal['excluded'].keys()
            or offers.keys() | seal['excluded'].keys() != archive['stock'].keys()):
        raise ValueError('Changed first-formula offer score budget or cohort')
    packages = mounted_models(inputs)
    helpers = {model: original_helper(package, model) for model, package in packages.items()}
    identify = identity_function()
    results, pending, skipped, requests = plan(offers, archive, helpers, identify, formula)
    with TemporaryDirectory(prefix='mb110-first-formula-physics-', dir=out) as folder:
        scored, receipt = run_forward(requests, archive['spectra'], packages, helpers, archive['runtime'], Path(folder))
    archived = archive['scores']
    for mid, design in pending.items():
        if not rerank_pair(results[mid], design, [archived[m][mid] for m in MODELS],
                           [scored[m].get(mid, {}) for m in MODELS], helpers['gl'], identify):
            skipped[mid] = 'incomplete_common_physical_support'
    counts = dict(c41_reproduced=sum(r['reproduced'] for r in results.values()),
                  c41_paired=sum(r['c41_paired'] for r in results.values()),
                  skips=dict(Counter(skipped.values())), planned=len(pending),
                  logical_offers_per_arm=sum(len(p['tails']['control']) for p in pending.values()),
                  logical_candidate_spectra_per_arm=sum(p['scan_n'] * len(p['tails']['control']) for p in pending.values()),
                  jointly_reused_candidates=sum(len(p['reused']) for p in pending.values()),
                  actual_shared_candidates_per_model=sum(len(r['cands']) for r in requests),
                  actual_shared_candidate_spectra_per_model=sum(len(r['cands']) * len(r['spectra']) for r in requests),
                  terminal_insertions={a: sum(r['nominees'][a] is not None for r in results.values()) for a in OFFER_ARMS})
    report = dict(status='sealed', policy=POLICY, no_labels=True, competition_submission=False, cases=CASES, scans=SCANS,
                  supply_ref=SUPPLY_REF, supply_seal_sha256=supply_pin, stock_ref=STOCK_REF, stock_sha256=STOCK_PIN,
                  slot=SLOT, asset=ASSET, native_archive=pins, model_runs=receipt, counts=counts,
                  predictions_sha256=write_json(out / PREDICTIONS, results))
    if CONTROL_PROJECTION_SHA:
        report.update(control_projection_sha256=CONTROL_PROJECTION_SHA, source_rows_sha256=seal['rows_sha256'])
    write_json(out / SEAL, report)
    print(json.dumps(counts), flush=True)


def score_summary(rows, stage):
    metrics, difference = {}, {}
    for arm in ARMS:
        selected = [row[f'{stage}_{arm}'] for row in rows]
        metrics[arm] = dict(mrr25=fsum(map(reciprocal, selected)) / len(rows), top1=selected.count(1),
                            top5=sum(0 < r <= 5 for r in selected), top25=sum(r > 0 for r in selected))
    for arm, control in PAIRED_ARMS:
        current, before = f'{stage}_{arm}', f'{stage}_{control}'
        paired = [dict(row, d_delta_rr=reciprocal(row[current]) - reciprocal(row[before])) for row in rows]
        difference[f'{arm}_vs_{control}'] = dict(delta_mrr25=fsum(r['d_delta_rr'] for r in paired) / len(rows),
                                                paired_scaffold_ci95=paired_scaffold_interval(paired, 'd'),
                                                gained_top25=sum(r[current] > 0 and not r[before] for r in rows),
                                                lost_top25=sum(r[before] > 0 and not r[current] for r in rows))
    return dict(metrics=metrics, comparisons=difference)


def grade(inputs, out, physical_ref, pin, control):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    seal, orders = sealed_pair(inputs, physical_ref, SEAL, PREDICTIONS, pin, 'predictions_sha256')
    if (seal['status'], seal['no_labels'], seal['competition_submission'], seal['cases'], seal['scans'],
            seal['stock_ref'], seal['stock_sha256'], seal['policy']) != ('sealed', True, False, CASES, SCANS,
                                                                        STOCK_REF, STOCK_PIN, POLICY):
        raise ValueError('The independent scorer requires the exact label-free physical arms')
    held = label_data(file_for(inputs, LABEL_REF, 'labels.parquet').parent)
    if orders.keys() != control.keys() or orders.keys() != {r['molecule_id'] for r in held}:
        raise ValueError('The physical and label rosters differ')
    rows, identify = [], identity_function()
    for label in held:
        mid, source, scaffold = (label[k] for k in ('molecule_id', 'source', 'scaffold'))
        truth = identify(label['truth_smiles'])
        if truth is None or truth[0] != label['candidate_id']:
            raise ValueError(f'The independent truth normalization changed for {mid}')
        record = orders[mid]
        row = dict(molecule_id=mid, source=source, scaffold=scaffold, c41_paired=record['c41_paired'])
        for stage in ('c41', 'terminal'):
            slate = record[stage]['stock']
            if set(record[stage]) != set(ARMS) or len(slate) > BUDGET:
                raise ValueError(f'Unexpected {stage} offer width for {mid}')
            forms = list(map(formula, slate)) if stage == 'c41' else []
            for arm, values in record[stage].items():
                keys = list(map(identify, values))
                if len(keys) != len(slate) or None in keys or values[:1] != slate[:1]:
                    raise ValueError(f'A terminal or C41 protected candidate changed at {mid}/{arm}')
                if stage == 'c41' and (list(map(formula, values)) != forms or any(
                        value != prior and form != forms[0] for value, prior, form in zip(values, slate, forms, strict=True))):
                    raise ValueError(f'C41 formula positions or out-of-scope candidates changed at {mid}/{arm}')
                if stage == 'terminal':
                    nominee = record['nominees'].get(arm)
                    if (len(slate) != BUDGET or len(set(keys)) != BUDGET or values != (
                            slate if nominee is None else slate[:SLOT - 1] + [nominee] + slate[SLOT - 1:-1])):
                        raise ValueError(f'A terminal edit exceeded its paired protected slot at {mid}/{arm}')
                    if nominee is not None and nominee not in record['c41'][arm]:
                        raise ValueError(f'Terminal nominee was never selected by C41 at {mid}/{arm}')
                row[f'{stage}_{arm}'] = next((i for i, value in enumerate(keys, 1) if value == truth), 0)
        if (row['terminal_stock'], source, scaffold) != tuple(control[mid]):
            raise ValueError(f'Original terminal ranks or held source changed at {mid}')
        rows.append(row)
    path = out / RANKS
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    groups = {'all': rows, 'common_c41_support': [r for r in rows if r['c41_paired']]}
    groups.update({source: [r for r in rows if r['source'] == source] for source in SOURCES})
    result = dict(status='scored', cases=CASES, competition_submission=False, blind_ref=physical_ref,
                  physical_seal_sha256=pin, supply_seal_sha256=seal['supply_seal_sha256'], stock_rank_parity=CASES,
                  policy=POLICY, counts=seal['counts'], ranks_sha256=sha256(path.read_bytes()).hexdigest(),
                  groups={name: dict(cases=len(items), **{stage: score_summary(items, stage) for stage in ('c41', 'terminal')})
                          for name, items in groups.items() if items})
    if seal.get('control_projection_sha256'):
        result.update(control_projection_sha256=seal['control_projection_sha256'], source_rows_sha256=seal['source_rows_sha256'])
    write_json(out / RESULT, result)
    print(json.dumps(result['groups']['all']), flush=True)


def source_pins():
    def receipt(name):
        return json.loads((ROOT / 'data/references' / name).read_bytes())

    v80 = receipt(baseline.BASE_RECEIPT)
    witness = receipt('075-c45-terminal-witness-2026-11-29.json')['prediction']['inputs']['mb110']
    supplement = receipt('075-0511-mb110-fr-transfer-2026-11-28.json')['planner_receipt']
    retained = v80['gpu_receipt']
    if (v80['gpu_status'] != 'COMPLETE' or v80['gpu_notebook'] != baseline.BASE_REF
            or witness['seal_sha256'] != supplement['source_seal_sha256']
            or retained['queries_sha256'] != v80['manifest']['output_sha256']['test.parquet']):
        raise ValueError('Expected the two verified native v80 archive witnesses')
    files = {name: supplement['source_input_sha256'][name] for name in (
        'pc_lists.json', 'four_source_lists.json', 'vt_lists.json', 'final_top5_c41_provenance.json',
        'frozen_candidate_evidence.parquet')}
    files['apex_extlib_audit.json'] = witness['apex_sha256']
    files['e004_candidate_inputs.json'] = witness['files']['e004_candidate_inputs.json']
    files['submission_before_vt.csv'] = retained['hashes']['submission_before_vt.csv']
    return dict(seal=witness['seal_sha256'], query=retained['queries_sha256'], files=files)


def installer():
    original, = (ROOT / 'rounds/068-n1c-lam035/068a').glob('*.ipynb')
    cell = ''.join(json.loads(original.read_bytes())['cells'][12]['source'])
    node, = [n for n in ast.parse(cell).body if isinstance(n, ast.Assign)
             and any(isinstance(k, ast.Name) and k.id == 'FROZEN_B64' for k in n.targets)]
    decoded = base64.b64decode(ast.literal_eval(node.value), validate=True)
    if sha256(decoded).hexdigest() != 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88':
        raise ValueError('The original offline simulator installer changed')
    cells = json.loads(decoded)['cells']
    extracts = []
    for i, name in ((26, 'simulator_rdkit_wheel'), (41, '_claw_preseed_site')):
        source = ''.join(cells[i]['source'])
        fn, = [f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == name]
        extracts.append(ast.get_source_segment(source, fn))
    return '\n\n'.join(extracts)


def render(stage, pin, physical_ref=None, comparison='expanded', relay=(), projection_sha=None):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    offer_arms, paired_arms = COMPARISONS[comparison]
    primary, reference = paired_arms[0]
    constants = {k: globals()[k] for k in ('CASES', 'SCANS', 'BUDGET', 'SLOT', 'LIBRARY',
                                         'MODELS', 'SEAL', 'PREDICTIONS', 'RESULT', 'RANKS', 'ASSET')}
    constants.update(OFFER_ARMS=offer_arms, ARMS=('stock', *offer_arms), PAIRED_ARMS=paired_arms,
                     POLICY=f'{POLICY} The primary estimate compares {primary} with {reference} on both lists.')
    constants.update(STOCK_REF=baseline.BASE_REF, STOCK_PIN=baseline.BASE_STOCK_PIN,
                     SUPPLY_REF=supply.REF, SUPPLY_SEAL=supply.SEAL, SUPPLY_ROWS=supply.ROWS, SUPPLY_POLICY=supply.POLICY)
    constants.update(RELAY=relay, CONTROL_PROJECTION_SHA=projection_sha)
    prelude = ('import base64, csv, glob, json, os, random, subprocess, sys, zlib\n'
               'from collections import Counter, defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest, sha256\nfrom io import StringIO\n'
               'from math import fsum, isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
               'inputs=Path("/kaggle/input"); out=Path("/kaggle/working")')
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json'))
    reader = functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates'))
    chemistry = ('from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula\n\n'
                 + functions(HERE.parent / 'virtual_np/final_native_top5.py', ('formula',)))
    if stage == 'blind':
        constants['MODEL_PINS'] = MODEL_PINS
        helpers = [installer(),
                   functions(HERE.parent / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
                   functions(HERE.parent / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
                   functions(HERE / 'casmi2022_c41_acquisition_cross.py', ('c41_permutation',)),
                   functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
                   functions(HERE / 'v80_depth_forward.py', ('mounted_models', 'read_native')),
                   *(getsource(x) for x in (load_archive, offer_rows, plan, run_forward, rerank_pair, blind)),
                   f'blind(inputs,out,{source_pins()!r},{pin!r})']
    else:
        constants.update({k: getattr(baseline, k) for k in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES')})
        helpers = [functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ('reciprocal', 'paired_scaffold_interval')),
                   *(getsource(x) for x in (baseline.label_data, score_summary, grade)),
                   f'grade(inputs,out,{physical_ref!r},{pin!r},{baseline.frozen_control()!r})']
    return '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'], identity, reader, chemistry,
                        '\n'.join(f'{k}={v!r}' for k, v in constants.items()), getsource(sealed_pair), *helpers)) + '\n'


def encode_relay(directory, seal_name, rows_name, pin, rows_hash_field, *, project=False):
    raw_seal = (directory / seal_name).read_bytes()
    seal = json.loads(raw_seal)
    raw_rows = (directory / rows_name).read_bytes()
    source_rows_sha = seal[rows_hash_field]
    if (sha256(raw_seal).hexdigest() != pin or sha256(raw_rows).hexdigest() != source_rows_sha
            or (seal['status'], seal['no_labels'], seal['competition_submission'], seal['cases'], seal['scans']) != (
                'sealed', True, False, CASES, SCANS)):
        raise ValueError('Relay requires the immutable label-free Kaggle artifacts')
    projection_sha = None
    if project:
        if seal['policy'] != supply.POLICY or seal['pins']['archive_seal_sha256'] != source_pins()['seal']:
            raise ValueError('The original first-formula supply does not bind the v80 archive')
        offers = json.loads(raw_rows)
        projected = {mid: dict(formula=offer['formula'], control=offer['control'], paired_count=len(offer['expanded']))
                     for mid, offer in offers.items()}
        if (len(projected) != seal['active'] or sum(len(x['control']) for x in projected.values()) != seal['equal_budget']
                or any(not 1 <= len(x['control']) == x['paired_count'] <= BUDGET for x in projected.values())):
            raise ValueError('The frozen paired budget changed during control projection')
        raw_rows = json.dumps(projected, separators=(',', ':'), allow_nan=False).encode()
        projection_sha = sha256(raw_rows).hexdigest()
    relay = tuple(base64.b85encode(zlib.compress(raw, 9)).decode('ascii') for raw in (raw_seal, raw_rows))
    return relay, source_rows_sha, projection_sha


def build(stage, out, receipt=None, physical_ref=None, physical_pin=None, comparison='expanded', owner=OWNER,
          relay_dir=None):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    if owner not in GPU_OWNERS or (stage == 'grade' and owner != OWNER):
        raise ValueError('Only the owner of the independent label asset can run the grade')
    if (stage == 'blind' and owner != OWNER) and (not relay_dir or comparison != 'control'):
        raise ValueError('Use the verified original control projection for an alternate GPU account')
    if relay_dir and comparison != 'control':
        raise ValueError('Only the original coarse-control comparison can be relayed')
    relay, source_rows_sha, projection_sha = (), None, None
    if stage == 'blind':
        manifest = json.loads(receipt.read_bytes())
        scored = manifest.get('result') or manifest['stages']['score']['result']
        pin = manifest['blind_sha256']
        membership_gain = (scored['stock_miss_hits']['control'] if comparison == 'control'
                           else len(scored['stock_miss_gained']))
        if (manifest['ref'] != supply.REF or manifest['status'] != 'VERIFIED' or scored['blind_ref'] != supply.REF
                or scored['blind_seal_sha256'] != pin or scored['status'] != 'scored' or scored['cases'] != CASES
                or not membership_gain):
            raise ValueError(f'Physical evaluation requires a verified stock-miss membership gain for {comparison}')
        mounts, datasets, image = [supply.REF, baseline.BASE_REF], [ASSET, common['WHEEL'] + '/1'], GPU_IMAGE
        name, artifacts = SLUG, [SEAL, PREDICTIONS]
        if relay_dir:
            relay, source_rows_sha, projection_sha = encode_relay(relay_dir, supply.SEAL, supply.ROWS, pin,
                                                                  'rows_sha256', project=True)
            mounts.remove(supply.REF)
    else:
        pin = physical_pin
        if not re.fullmatch(rf'(?:{"|".join(GPU_OWNERS)})/{SLUG}/[1-9][0-9]*', physical_ref or ''):
            raise ValueError('Pin the exact version of the completed physical predictions')
        mounts, datasets, image = [physical_ref, baseline.LABEL_REF], [common['WHEEL'] + '/1'], common['IMAGE']
        name, artifacts = SLUG + '-score', [RESULT, RANKS]
        if relay_dir:
            relay, source_rows_sha, projection_sha = encode_relay(relay_dir, SEAL, PREDICTIONS, pin, 'predictions_sha256')
            mounts.remove(physical_ref)
    if not re.fullmatch('[a-f0-9]{64}', pin or ''):
        raise ValueError('Pin the exact immutable input seal SHA-256')
    runtime = render(stage, pin, physical_ref, comparison, relay, projection_sha)
    if relay and len(runtime.encode()) > 900_000:
        raise ValueError('The compressed anonymous relay exceeds the Kaggle script upload budget')
    compile(runtime, name, 'exec')
    metadata = dict(id=f'{owner}/{name}', title=name, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=stage == 'blind', enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=image)
    if stage == 'blind':
        metadata['machine_shape'] = 'NvidiaTeslaT4'
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    manifest = dict(ref=f"{metadata['id']}/1", comparison=comparison, inputs=mounts, outputs=artifacts,
                    upstream_seal_sha256=pin, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                    metadata_sha256=sha256(raw).hexdigest())
    if relay:
        manifest.update(relay_source_rows_sha256=source_rows_sha, control_projection_sha256=projection_sha)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--receipt', type=Path,
                        default=ROOT / 'data/references/075-mb110-v80-first-formula-supply-2026-11-30.json')
    parser.add_argument('--physical-ref')
    parser.add_argument('--physical-pin')
    parser.add_argument('--comparison', choices=COMPARISONS, default='expanded')
    parser.add_argument('--owner', choices=GPU_OWNERS, default=OWNER)
    parser.add_argument('--relay-dir', type=Path)
    print(json.dumps(build(**vars(parser.parse_args()))))
