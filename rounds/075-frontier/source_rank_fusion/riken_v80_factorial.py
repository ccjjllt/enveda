"""Replay three independently switchable v4 changes on the frozen RIKEN v80 archive."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

import pc_guard_blind_score as original
from npx_cascade_build import extract_author
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-riken-v80-factorial'
AUTHOR = Path('/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb')
FACTOR_SEAL = 'riken_v80_factorial_seal.json'
FACTOR_PREDICTIONS = 'riken_v80_factorial_predictions.json'
FACTOR_RESULT = 'riken_v80_factorial_result.json'
FACTOR_ROWS = 'riken_v80_factorial_rows.csv'
FACTORS = ('npx_bypass', 'vt_no_fill', 'c41_fixed_slots')
MASKS = dict(stock=0, npx=1, no_fill=2, npx_no_fill=3, c41=4, npx_c41=5, no_fill_c41=6, joint=7)
POLICY = ('Full 2^3 factorial on the frozen v80 RIKEN author archive. Keep the exact shared v4 weak-library '
          'and verified no-APEX gate. Independently toggle NPX bypass, VT bulk-fill removal and fixed-slot C41 '
          'as in the production stage order. Replay the native VT routing predicate after each E180X order. '
          'Require exact original E180X, original active VT and terminal ranking, and prior full v4 joint parity. '
          'No new model requests, no labels in the predictor, no public scoring inference.')


def tier_mount(scope, name):
    return mounted(name, scope)


def predict_factorial(out, tmp, pins):
    from math import isfinite
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    path = mounted(BLIND_SEAL, pins['archive_ref'].split('/')[1])
    sealed = checked_json(path, pins['archive_pin'])
    if (len(sealed) == 0 or sealed['query_sha256'] != pins['query_sha256']
            or sealed['gpu_archive_sha256'] != pins['gpu_archive_sha256']):
        raise ValueError('The RIKEN acquisition or original GPU archive differs')
    archive = checked_json(path.with_name(ARCHIVE), pins['gpu_archive_sha256'])
    previous = checked_json(path.with_name(BLIND_FILE), sealed['predictions_sha256'])
    seal, stock, physical, checked_previous = read_predictions(
        pins['archive_ref'], pins['archive_pin'], pins['bridge_pin'], pins['query_sha256'],
        pins['audited_query_sha256'], previous)
    if (rdBase.rdkitVersion != '2026.03.3' or len(previous) != 80 or checked_previous != previous
            or archive['original_vt_rule'] != RULE or not archive['used_author_pre_uniq'] in (True, False)
            or archive['stage_status']['npx'] != 'applied' or archive['stage_status']['e180x'] != 'applied'):
        raise ValueError('The exact v80 RIKEN stages or original rule are unavailable')

    def read(name):
        return checked_json(path.with_name(name), archive['hashes'][name])

    e180 = read('e180x_audit.json')
    if e180['status'] != 'applied' or e180['use_tier_b'] is not True:
        raise ValueError('The original E180X audit did not enable both tiers')
    tier_a, tier_b, observed_tier = e180_sets(tmp, e180)
    expected_tier = pins['tier']
    if (observed_tier['training_sha256'] != expected_tier['training_sha256']
            or observed_tier['tables'] != expected_tier['tables']
            or {k: v for k, v in observed_tier['counts'].items() if k != 'sets_s'} != expected_tier['counts']):
        raise ValueError('Mounted E180X assets differ from the independently pinned source bytes or counts')

    names = (PRE_APEX, 'pc_guard_pre_uniq.csv', 'pc_guard_pre_npx.csv', 'pc_guard_pre_e180x.csv',
             'submission_before_vt.csv')
    pre_apex, pre_uniq, pre_npx, post_npx, tower = (
        archived_rankings(path.with_name(name), previous) for name in names)
    vt, route, actions = (read(name) for name in ('vt_lists.json', 'pc_guard_vt_route.json', ACTIONS))
    if (route['failures'] or route['neural_weights'] != [.125, .375, .15] or route['prior'] != .25
            or len(set(route['active'])) != len(route['active']) or set(route['active']) - stock.keys()):
        raise ValueError('Invalid original VT acquisition routing')
    identify, key = identity_function(), ex_keyer()
    no_fill = {name: value for name, value in RULE.items() if name != 'fill'}
    predictions = {}
    changes, counts = Counter(), Counter()
    for mid, original_order in sorted(stock.items()):
        action = actions[mid]
        protected = previous[mid]['protected']
        strong = action['library_max'] is not None and isfinite(action['library_max']) and action['library_max'] >= .825
        apex = action['apex_promotion'] is True
        if protected is not bool(strong or apex or not action['guarded_no_apex_weak'] or not action['complete_stages']):
            raise ValueError(f'Previous strong/reference protection did not reproduce for {mid}')
        # All eligible RIKEN scans are protonated positive, with frozen native routing.
        if not protected and not (action['guarded_no_apex_weak'] and action['complete_stages']):
            raise ValueError(f'Incomplete v4 evidence at {mid}')
        if not Counter(pre_npx[mid]) == Counter(post_npx[mid]) == Counter(tower[mid]):
            raise ValueError(f'Changed candidate budget before VT for {mid}')
        stock_tower = ex_reorder(post_npx[mid], list(map(key, post_npx[mid])), tier_a, tier_b, True)
        if stock_tower != tower[mid]:
            raise ValueError(f'Author E180X failed exact stock parity for {mid}')
        alternative = pre_npx[mid] if not protected else post_npx[mid]
        bypass_tower = ex_reorder(alternative, list(map(key, alternative)), tier_a, tier_b, True)
        record = vt.get(mid)

        def active(order):
            comparator = pre_uniq[mid] if archive['used_author_pre_uniq'] else order
            return strong or pre_apex[mid][0] != comparator[0]

        original_active, bypass_active = map(active, (stock_tower, bypass_tower))
        stock_overlay = merge(stock_tower, record, RULE) if original_active and record is not None else stock_tower
        if original_active != (mid in route['active']) or stock_overlay != original_order or previous[mid]['stock'] != original_order:
            raise ValueError(f'Author VT route or final stock order did not reproduce for {mid}')
        pc = physical[mid]['pc']
        if not isinstance(pc, list) or len(pc) > 25 or any(not isinstance(s, str) or not s or ';' in s for s in pc):
            raise ValueError(f'Invalid original C41 physical candidate list for {mid}')
        keys_pc = set(map(identify, pc)) - {None}
        allowed = set(stock_tower) | set(record['smiles'] if record is not None else ()) | set(pc)
        arms = {}
        overlay = {False: record, True: align_overlay(record, stock_tower, bypass_tower)
                   if record is not None and bypass_tower != stock_tower else record}
        for arm, mask in MASKS.items():
            if not mask or protected:
                final = original_order
            else:
                bypass = bool(mask & 1)
                before = bypass_tower if bypass else stock_tower
                is_active = bypass_active if bypass else original_active
                scores = overlay[bypass]
                vt_order = merge(before, scores, no_fill if mask & 2 else RULE) if is_active and scores is not None else before
                final = consensus_allocation(vt_order, dict(enumerate(pc, 1)), identify) if mask & 4 else vt_order
                if mask & 4 and any(a != b and (identify(a) not in keys_pc or identify(b) not in keys_pc)
                                    for a, b in zip(vt_order, final, strict=True)):
                    raise ValueError(f'C41 altered a position outside physical PubChem membership for {mid}/{arm}')
            if len(final) != len(original_order) or not set(final) <= allowed:
                raise ValueError(f'Candidate budget or request origin changed at {mid}/{arm}')
            checked_slate(final, identify, mid)
            arms[arm] = final
            changes[arm] += final != original_order
        if arms['joint'] != previous[mid]['joint']:
            raise ValueError(f'The complete combination disagrees with the exact archived v4 replay for {mid}')
        counts.update(eligible=not protected, protected=protected, library_strong=strong, apex_promoted=apex,
                      prior_vt_active=original_active, changed_npx_tower=bypass_tower != stock_tower,
                      changed_vt_routing=bypass_active != original_active)
        predictions[mid] = dict(arms=arms, protected=protected, library_strong=strong, apex_promoted=apex,
                                stock_vt_active=original_active, bypass_vt_active=bypass_active)

    if any(r['protected'] and any(v != r['arms']['stock'] for v in r['arms'].values()) for r in predictions.values()):
        raise ValueError('A treatment changed a protected ranking')
    data = write_json(out / FACTOR_PREDICTIONS, predictions)
    output = dict(status='sealed', cases=80, scans=212, no_labels=True, new_model_requests=0,
                  competition_submission=False, policy=POLICY, inputs=pins, prediction_sha256=data,
                  counts=dict(counts), changed=dict(changes), stock_parity=80, joint_parity=80)
    write_json(out / FACTOR_SEAL, output)
    print(json.dumps(output, ensure_ascii=False), flush=True)


def factorial_report(rows):
    from itertools import combinations

    if not rows:
        return dict(cases=0)
    contrasts = {}
    labels = {mask: arm for arm, mask in MASKS.items()}
    for size in range(1, len(FACTORS) + 1):
        for subset in combinations(range(len(FACTORS)), size):
            target = sum(1 << index for index in subset)
            name = '_x_'.join(FACTORS[index] for index in subset)
            for row in rows:
                def rr(rank):
                    return 1 / rank if rank else 0.

                row[name + '_delta_rr'] = sum((-1) ** (size - (mask & target).bit_count()) * rr(row[arm])
                                               for arm, mask in MASKS.items()) / (2 ** (len(FACTORS) - size))
            contrasts[name] = dict(delta_mrr25=sum(row[name + '_delta_rr'] for row in rows) / len(rows),
                                   paired_scaffold=paired_scaffold_interval(rows, name))
    return dict(cases=len(rows), arms={arm: summary(rows, arm, 'stock') for arm in MASKS},
                leave_one_out={factor: summary(rows, 'joint', labels[7 ^ (1 << index)])
                               for index, factor in enumerate(FACTORS)}, contrasts=contrasts)


def grade_factorial(out, options, treatment):
    import csv
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = mounted(FACTOR_SEAL, treatment['ref'].split('/')[1])
    seal = checked_json(path, treatment['pin'])
    records = checked_json(path.with_name(FACTOR_PREDICTIONS), seal['prediction_sha256'])
    if (seal['status'] != 'sealed' or (seal['cases'], seal['scans']) != (80, 212)
            or seal['policy'] != POLICY or seal['no_labels'] is not True or seal['new_model_requests']
            or seal['competition_submission'] is not False or seal['stock_parity'] != 80 or seal['joint_parity'] != 80
            or seal['inputs']['archive_pin'] != options['blind_pin'] or seal['inputs']['bridge_pin'] != options['bridge_pin']):
        raise ValueError('The independent scorer needs the exact anonymous factorial replay')
    panel, labels, query, audit = read_roster(options['query_ref'], options['query_pin'], options['expected'],
                                            options['bridge_ref'], options['bridge_pin'])
    blind, stock, c41, baseline = read_predictions(options['blind_ref'], options['blind_pin'], options['bridge_pin'],
                                                    query, audit, panel)
    if records.keys() != panel.keys() or (query, audit) != (seal['inputs']['query_sha256'], seal['inputs']['audited_query_sha256']):
        raise ValueError('The factorial and independently reconstructed labels differ')
    old = mounted(RESULT, treatment['original_grade_ref'].split('/')[1])
    control = checked_json(old, treatment['original_grade_pin'])
    if (control['status'] != 'scored' or control['blind_ref'] != options['blind_ref']
            or control['blind_seal_sha256'] != options['blind_pin'] or control['predictions_sha256'] != blind['predictions_sha256']):
        raise ValueError('The original grade is not from the same frozen stock and joint predictions')
    with checked(old.with_name(ROWS), control['rows_sha256']).open(newline='') as stream:
        prior_rows = list(csv.DictReader(stream))
    prior = {r['molecule_id']: (int(r['stock']), int(r['joint'])) for r in prior_rows}
    if len(prior_rows) != 80 or prior.keys() != panel.keys():
        raise ValueError('The independently scored original rank roster differs')
    identify = identity_function()
    rows = []
    for mid in sorted(records):
        entry = records[mid]
        arms = entry['arms']
        original = baseline[mid]
        truth = labels[mid][0]
        control = score_case(mid, original, stock[mid], c41[mid]['pc'], panel[mid], truth, identify)
        if ((control['stock'], control['joint']) != prior[mid] or arms.keys() != MASKS.keys()
                or arms['stock'] != original['stock'] or arms['joint'] != original['joint']
                or entry['protected'] is not original['protected']):
            raise ValueError(f'Literal or labelled stock/v4 parity differed at {mid}')
        row = dict(molecule_id=mid, scaffold=panel[mid]['scaffold_sha256'],
                   reference_stratum=panel[mid]['surrogate_reference_stratum'],
                   **{key: value for key, value in entry.items() if key != 'arms'})
        for arm, slate in arms.items():
            if len(slate) != len(stock[mid]) or entry['protected'] and slate != stock[mid]:
                raise ValueError(f'Membership budget or protected original ranking changed for {mid}/{arm}')
            keys = checked_slate(slate, identify, mid)
            row[arm] = next((index for index, (key, formula) in enumerate(keys, 1)
                             if f"{key}|{','.join(f'{atom}{count}' for atom, count in formula)}" == truth), 0)
            row['changed_' + arm] = slate != arms['stock']
        if (row['stock'], row['joint']) != prior[mid]:
            raise ValueError(f'Independent truth ranks do not reproduce archived stock and v4 for {mid}')
        rows.append(row)
    if any(sum(r['changed_' + arm] for r in rows) != seal['changed'][arm] for arm in MASKS):
        raise ValueError('Independently counted literal actions did not reproduce the sealed interventions')
    groups = dict(all=rows, eligible=[r for r in rows if not r['protected']],
                  protected=[r for r in rows if r['protected']],
                  eligible_original_vt_active=[r for r in rows if not r['protected'] and r['stock_vt_active']],
                  eligible_original_vt_inactive=[r for r in rows if not r['protected'] and not r['stock_vt_active']])
    report = {name: factorial_report(items) for name, items in groups.items()}
    table = out / FACTOR_ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    info = dict(status='scored', cases=80, scans=212, prediction_ref=treatment['ref'], prediction_pin=treatment['pin'],
                previous_grade_ref=treatment['original_grade_ref'], previous_grade_pin=treatment['original_grade_pin'],
                stocks_and_joint_truth_parity=80, no_new_predictions=True, competition_submission=False,
                rows_sha256=digest(table), policy=POLICY, changes=seal['changed'], counts=seal['counts'], groups=report,
                scope='RIKEN acquisition holdout with entire scaffold groups excluded from development panels. '
                      'These spectra are in the official competition training table. Weight-training exposure is unresolved.')
    write_json(out / FACTOR_RESULT, info)
    print(json.dumps({name: {arm: v['mrr25'] for arm, v in values.get('arms', {}).items()}
                      for name, values in report.items()}), flush=True)


def build(out, author, prediction_pin):
    reference = original.REFS
    archive = json.loads((reference / '075-riken-pc-guard-v80-archive-2026-11-29.json').read_bytes())
    history = json.loads((reference / '075-npx-vt-c41-joint-2026-11-28.json').read_bytes())
    if (archive['status'] != 'SCORED' or history['status'] != 'SCORED'
            or archive['v80_source_sha256'] != original.V80_SHA or archive['cases'] != 80 or archive['scans'] != 212):
        raise ValueError('The previous exact RIKEN archive and independent variant receipts are required')
    base = HERE.parent
    common = run_path(str(base / 'virtual_np/build.py'))
    constants = {name: globals()[name] for name in ('FACTOR_SEAL', 'FACTOR_PREDICTIONS', 'FACTOR_RESULT',
                                                   'FACTOR_ROWS', 'FACTORS', 'MASKS', 'POLICY')}
    declarations = '\n'.join(f'{name}={value!r}' for name, value in constants.items())
    if prediction_pin:
        if not re.fullmatch(r'[a-f0-9]{64}', prediction_pin):
            raise ValueError('Provide the exact anonymous factorial prediction seal SHA256')
        with TemporaryDirectory(prefix='riken-factorial-grade-') as tmp:
            path = Path(tmp) / 'original'
            template = original.build(path, archive['gpu_ref'], archive['blind_seal_sha256'])
            if template['runtime_sha256'] != archive['grade_package']['runtime_sha256']:
                raise ValueError('The audited independent truth-source reconstruction changed')
            prior = (path / 'run.py').read_text()
            metadata = json.loads((path / 'kernel-metadata.json').read_bytes())
        imports = ('import random', declarations,
                   functions(base / 'four_arm/retrieval_pilot_score.py', ('paired_scaffold_interval',)),
                   getsource(factorial_report), getsource(grade_factorial))
        split = "with tempfile.TemporaryDirectory(prefix='riken-pc-guard-score-') as directory:"
        before, after = prior.split(split, 1)
        tail, delimiter, previous = after.rpartition('\n    grade(out,')
        if not delimiter:
            raise ValueError('The verified original scorer entry point changed')
        chosen = dict(ref=f'jiyujia/{SLUG}/1', pin=prediction_pin, original_grade_ref=archive['grade_ref'],
                      original_grade_pin=archive['result_sha256'])
        runtime = '\n\n'.join((before.rstrip(), *imports,
                               split + tail + '\n    grade_factorial(out,' + previous.rstrip().removesuffix(')')
                               + f', {chosen!r})\n'))
        slug = SLUG + '-score'
        metadata.update(id=f'jiyujia/{slug}', title=slug)
        metadata['kernel_sources'].extend([chosen['ref'], chosen['original_grade_ref']])
        outputs = (FACTOR_RESULT, FACTOR_ROWS)
    else:
        if sha256(author.read_bytes()).hexdigest() != original.V80_SHA:
            raise ValueError('Require the original public 0.511 notebook source bytes')
        tier = history['prediction_seal']['e180x']
        tier['counts'].pop('sets_s', None)
        blind = archive['blind_seal']
        pins = dict(archive_ref=archive['gpu_ref'], archive_pin=archive['blind_seal_sha256'],
                    gpu_archive_sha256=blind['gpu_archive_sha256'], bridge_pin=archive['bridge_sha256'],
                    query_sha256=blind['query_sha256'], audited_query_sha256=blind['audited_queries_sha256'], tier=tier)
        names = ('V80_SHA', 'AUDIT_SHA', 'BRIDGE_SEAL', 'BLIND_SEAL', 'BLIND_FILE', 'ARCHIVE', 'STOCK',
                 'C41', 'APEX', 'ACTIONS', 'LIBRARY', 'PRE_APEX', 'POST_APEX')
        old_declarations = '\n'.join(f'{name}={getattr(original, name)!r}' for name in names)
        tiers = functions(HERE / 'npx_cascade.py', ('e180_sets', 'align_overlay')).replace('mounted(', 'tier_mount(')
        header = ('import json,subprocess,sys,tempfile\nfrom collections import Counter\nfrom functools import lru_cache\n'
                  'from hashlib import file_digest,sha256\nfrom pathlib import Path\n'
                  "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')")
        runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], declarations, old_declarations,
                               f'FRAMES=set({sorted(original.FRAMES)!r})\nTRAIN_SHA={tier["training_sha256"]!r}\n'
                               f'POOL_SHA={tier["tables"]["pool_meta"]!r}\nCOMP="enveda-casmi26-molecule-id-mass-spectra"',
                               functions(base / 'library_support/riken_fp_uniq.py', ('digest', 'mounted', 'checked', 'write_json')),
                               functions(base / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                               functions(HERE / 'pc_guard_blind_score.py', ('checked_json', 'archived_rankings',
                                                                           'read_predictions', 'checked_slate')),
                               getsource(tier_mount), tiers, extract_author(author).decode(),
                               functions(HERE / 'pc_positions.py', ('consensus_allocation',)), getsource(predict_factorial),
                               "with tempfile.TemporaryDirectory(prefix='riken-factorial-') as d:\n"
                               f'    predict_factorial(out,Path(d),{pins!r})\n'))
        slug = SLUG
        metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                        is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                        competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'], kernel_sources=[pins['archive_ref']],
                        dataset_sources=[common['WHEEL'] + '/1', 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9',
                                         'dmitriigluzdov/casmi26-natural-product-knowledge-table/10'])
        outputs = (FACTOR_SEAL, FACTOR_PREDICTIONS)
    compile(runtime, slug, 'exec')
    if len(runtime.encode()) >= 1_000_000:
        raise ValueError('The remote package exceeds the source limit')
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=metadata['id'] + '/1', mounts=metadata['kernel_sources'], outputs=outputs,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--author', type=Path, default=AUTHOR)
    parser.add_argument('--prediction-pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
