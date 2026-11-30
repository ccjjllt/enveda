"""Transfer a sealed Main Engine1 swap to the independent CASMI 2022 v4 slate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as parent
import casmi2022_v4_engine1_archive as archive
import native_head_main_e1_unpaired as fitted
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-v4-engine1-transfer'
PREDICT_REF = f'jiyujia/{SLUG}/1'
OVERLAP_SLUG = 'enveda-075-casmi2022-v4-engine1-overlap'
OVERLAP = False
PARENT_REF = archive.PARENT_REF
ARCHIVE_REF = f'jiyujia/{archive.CPU_SLUG}/1'
FIT_REF = f'jiyujia/{fitted.SLUG}/1'
EXPOSURE_REF = 'jiyujia/enveda-075-casmi2022-holdout-exposure/3'
CASES = archive.CASES
HELD_CASES = 42
SEAL = 'casmi2022_v4_engine1_transfer_seal.json'
PREDICTIONS = 'casmi2022_v4_engine1_transfer_predictions.json'
RESULT = 'casmi2022_v4_engine1_transfer_score.json'
ROWS = 'casmi2022_v4_engine1_transfer_ranks.csv'
PARENT_PREDICTIONS = parent.PREDICTIONS
FIT_SEAL, FIT_MODEL, FIT_POLICY = fitted.SEAL, fitted.MODEL, fitted.POLICY
FEATURES, WIDTHS = fitted.FEATURES, fitted.WIDTHS
HEAD, TAIL, ABSENT, LIBRARY_MAX, THRESHOLDS = fitted.HEAD, fitted.TAIL, fitted.ABSENT, fitted.LIBRARY_MAX, fitted.THRESHOLDS
ARM_FEATURES = {'source_oof': 'source', 'source_ranks_oof': 'source_ranks', 'rank_oof': 'rank'}
ARMS = ('stock', *ARM_FEATURES)
POLICY = 'CASMI 177 missing-CE parent guard, exact per-query C39 order and C45/v4 first five, frozen Main OOF thresholds, head transposition only'
OVERLAP_POLICY = ('CASMI 177 missing-CE parent guard and exact C39 order. Keep frozen Main proposal and threshold. '
                  'Transpose the v4 head only if it is the identical official Main leader and the originally chosen '
                  'challenger is identifiable in v4 slots 2 through 5.')
STATUSES = ('cpu_c39_order_mismatch', 'parent_guard_excluded', 'cpu_library_not_weak', 'c45_head_order_mismatch',
            'no_eligible_challenger', 'eligible')


def rebuild_main(first, second):
    e1, e2 = first['smiles'], second['smiles']
    if (not len(e1) == len(first['scores']) == len(first['c45_score_keys'])
            or len(e2) != len(second['keys'])):
        raise ValueError('Unexpected alignment of frozen C39 and Engine2 inputs')
    weights, literals = {}, {}
    eligible = [(s, k) for s, k in zip(e1[:25], first['c45_score_keys'][:25], strict=True) if s and s != 'CCO']
    # Same arithmetic and insertion-order tie behavior as the authored C45 fuse2.
    for rank, (literal, key) in enumerate(eligible, 1):
        weights[key] = weights.get(key, 0.) + 1.0 / (3.0 + rank)
        literals.setdefault(key, literal)
    for rank, (literal, key) in enumerate(zip(e2, second['keys'], strict=True), 1):
        if not key:
            continue
        weights[key] = weights.get(key, 0.) + .6 / (3.0 + rank)
        literals.setdefault(key, literal)
    keys = sorted(weights, key=lambda key: -weights[key])[:25]
    order = [literals[key] for key in keys]
    ranks1, ranks2 = ({s: i for i, s in enumerate(engine, 1)} for engine in (e1, e2))
    scores = dict(zip(e1, first['scores'], strict=True))
    return dict(main=order, engine1=e1, engine2=e2, library_similarity=first['library_similarity'],
                candidates=[dict(smiles=s, rrf_score=weights[k], engine1_rank=ranks1.get(s), engine2_rank=ranks2.get(s),
                                 engine1_score=scores.get(s)) for s, k in zip(order, keys, strict=True)])


def overlap_slots(main, final_keys, identify):
    main_keys = [identify(value) for value in main[:HEAD]]
    if not main_keys or main_keys[0] != final_keys[0]:
        return None
    final_slots = {key: slot for slot, key in enumerate(final_keys[1:HEAD], 2)}
    return {index: final_slots[key] for index, key in enumerate(main_keys[1:], 1) if key in final_slots}


def verified_model(inputs, pin, model_pin):
    path = mounted(inputs, FIT_SEAL, FIT_REF.split('/')[1])
    seal = checked_json(path, pin)
    if (seal['status'] != 'sealed' or (seal['fit_cases'], seal['cases']) != (256, 256)
            or seal['no_validation_labels'] is not True or seal['competition_submission'] is not False
            or seal['new_model_requests'] != 0 or seal['policy'] != FIT_POLICY
            or seal['read_native_artifacts'] != ['native_head_main_c41_seal.json', 'native_head_main_c41_rows.json']
            or seal['artifacts'][FIT_MODEL] != model_pin):
        raise ValueError('Expected the frozen Engine1-only model, fit before CASMI')
    model = checked_json(path.with_name(FIT_MODEL), model_pin)
    if (model['library_max_exclusive'] != LIBRARY_MAX or model['confidence'] != seal['confidence']
            or model['features'] != {arm: list(FEATURES[:width]) for arm, width in WIDTHS.items()}):
        raise ValueError('The fit calibration or feature layout changed')
    for arm, width in WIDTHS.items():
        item = model['models'][arm]
        coefficients = item['coefficients']
        if (item['status'] != 'fit' or len(coefficients) != width or not all(map(finite, coefficients))
                or model['confidence'][arm]['threshold'] not in THRESHOLDS):
            raise ValueError(f'Unexpected frozen coefficients or cutoff for {arm}')
    return model


def predict(inputs, out, pins):
    if any(any(inputs.rglob(name)) for name in (LABEL_FILE, LABEL_MANIFEST, EXPOSURE_FILE,
                                               'native_head_fit_labels.json', 'native_head_validation_labels.json',
                                               'native_head_training_labels.json')):
        raise ValueError('Blind CASMI prediction requires archived inputs and the frozen model without answer assets')
    parent_path = mounted(inputs, BLIND_SEAL, PARENT_REF.split('/')[1])
    archive_path = mounted(inputs, SEAL_FILE, ARCHIVE_REF.split('/')[1])
    parent_seal = checked_json(parent_path, pins['parent'])
    if (parent_seal['scans'] != CASES or parent_seal['measured_ce'] != 0 or parent_seal['unknown_instrument'] != CASES
            or parent_seal['query_sha256'] != QUERY_PIN):
        raise ValueError('The original CASMI run must have the same measured missing-energy cohort')
    verified = audit(archive_path.parent, pins['archive'], parent_path.parent, pins['parent'], pins['e004'])
    if verified['device'] != 'cpu' or verified['exact_order_cases'] != pins['exact_order_cases']:
        raise ValueError('Engine1 CPU order audit differs from its independently verified receipt')
    archive_rows = checked_json(archive_path.with_name(ROWS_FILE), verified['rows_sha256'])
    parent_rows = checked_json(parent_path.with_name(PARENT_PREDICTIONS), parent_seal['hashes'][PARENT_PREDICTIONS])
    engine2 = checked_json(parent_path.with_name(E004_FILE), pins['e004'])['engine2']
    if parent_rows.keys() != archive_rows.keys() or roster_pin(parent_rows) != ROSTER_PIN:
        raise ValueError('The final v4 stock and archived Engine1 frontiers must cover the same exact roster')
    model = verified_model(inputs, pins['fit'], pins['model'])
    identify = identity_function()
    mismatches = set(verified['order_mismatches'])
    predictions = {}
    for mid, original in parent_rows.items():
        stock, guarded = original['v4'], original['guarded']
        keys = list(map(identify, stock))
        if not 1 <= len(keys) == len(set(keys)) <= 25 or None in keys or type(guarded) is not bool:
            raise ValueError(f'Invalid sealed parent v4 slate at {mid}')
        first = archive_rows[mid]
        swaps = dict.fromkeys(ARMS, 0)
        slots = []
        if mid in mismatches:
            status = 'cpu_c39_order_mismatch'
        elif not guarded:
            status = 'parent_guard_excluded'
        elif library_guard(first['library_similarity']) != 'weak':
            status = 'cpu_library_not_weak'
        else:
            row = rebuild_main(first, engine2[mid])
            if OVERLAP:
                mapping = overlap_slots(row['main'], keys, identify)
                mismatch = 'main_v4_leader_mismatch'
            else:
                exact = len(stock) >= HEAD and row['main'][:HEAD] == stock[:HEAD]
                mapping = {i: i + 1 for i in range(1, HEAD)} if exact else None
                mismatch = 'c45_head_order_mismatch'
            if mapping is None:
                status = mismatch
            else:
                case = e1_case(row, identify)
                slots = sorted(mapping[i] for i in case['eligible'] if i in mapping)
                status = 'eligible' if slots else 'no_eligible_challenger'
                for arm, family in ARM_FEATURES.items():
                    slot, gain = proposal(case, model['models'][family], WIDTHS[family])
                    if slot and slot - 1 not in case['eligible']:
                        raise ValueError(f'Changing a protected slot is outside the fit contract at {mid}')
                    if gain > model['confidence'][family]['threshold']:
                        swaps[arm] = mapping.get(slot - 1, 0)
        predictions[mid] = dict(stock=stock, guarded=guarded, status=status, eligible_slots=slots, swaps=swaps)
    if sum(r['guarded'] for r in predictions.values()) != parent_seal['actions']['guarded']:
        raise ValueError('The parent APEX and library abstention mask did not remain exact')
    out.mkdir(parents=True, exist_ok=True)
    pred_pin = commit_json(out / PREDICTIONS, predictions)
    commit_json(out / SEAL, dict(status='sealed', cases=CASES, no_labels=True, competition_submission=False,
                                 new_model_requests=0, parent_ref=PARENT_REF, archive_ref=ARCHIVE_REF, fit_ref=FIT_REF,
                                 pins=pins, roster_sha256=ROSTER_PIN, predictions_sha256=pred_pin, policy=POLICY,
                                 complete_actions=dict(Counter(r['status'] for r in predictions.values())),
                                 complete_swaps={arm: sum(bool(row['swaps'][arm]) for row in predictions.values())
                                                 for arm in ARM_FEATURES},
                                 thresholds={a: model['confidence'][f]['threshold'] for a, f in ARM_FEATURES.items()}))


def score(inputs, out, pins):
    path = mounted(inputs, SEAL, PREDICT_REF.split('/')[1])
    seal = checked_json(path, pins['prediction'])
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['roster_sha256'] != ROSTER_PIN
            or seal['no_labels'] is not True or seal['competition_submission'] is not False
            or seal['new_model_requests'] != 0 or seal['policy'] != POLICY
            or (seal['parent_ref'], seal['archive_ref'], seal['fit_ref']) != (PARENT_REF, ARCHIVE_REF, FIT_REF)):
        raise ValueError('Expect blind CASMI rankings from the exact archive transfer role')
    predictions = checked_json(path.with_name(PREDICTIONS), seal['predictions_sha256'])
    if len(predictions) != CASES or roster_pin(predictions) != ROSTER_PIN:
        raise ValueError('The blind predictions must cover all original CASMI identities')
    exposure_path = mounted(inputs, EXPOSURE_FILE, EXPOSURE_REF.split('/')[1])
    exposure = checked_json(exposure_path, pins['exposure'])
    if (exposure['status'] != 'AUDITED' or exposure['cases'] != CASES or exposure['blind_roster_sha256'] != ROSTER_PIN
            or exposure['assets']['blind'] != dict(ref=BLIND_REF, manifest_sha256=BLIND_PIN)
            or exposure['assets']['labels'] != dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)
            or exposure['case_counts_by_first_exclusion']['eligible'] != HELD_CASES
            or exposure['eligible_ids']['sha256'] != pins['eligible_ids']):
        raise ValueError('The same exposure policy and held label pair are required')
    held = checked_json(exposure_path.with_name(exposure['eligible_ids']['file']), pins['eligible_ids'])
    if len(held) != HELD_CASES or len(set(held)) != HELD_CASES or not set(held) <= predictions.keys():
        raise ValueError('The audited CASMI held roster is incomplete or repeated')
    label_path = mounted(inputs, LABEL_MANIFEST, LABEL_REF.split('/')[1])
    labels = checked_json(label_path, LABEL_MANIFEST_PIN)
    if (labels['status'] != 'sealed' or labels['mode'] != 'labels' or labels['labels_exported'] is not True
            or labels['cases'] != CASES or labels['cohort_roster_sha256'] != ROSTER_PIN
            or labels['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN):
        raise ValueError('Unexpected independent CASMI label seal')
    label_csv = checked(label_path.with_name(LABEL_FILE), LABEL_PIN).read_text()
    targets = list(csv.DictReader(StringIO(label_csv)))
    if [row['molecule_id'] for row in targets] != list(predictions):
        raise ValueError('The label and prediction rosters differ in source order')
    held = set(held)
    rows, truth_keys = [], set()
    identify = identity_function()
    for label in targets:
        mid = label['molecule_id']
        if mid not in held:
            continue
        p = predictions[mid]
        slots, swaps, status = p['eligible_slots'], p['swaps'], p['status']
        keys = list(map(identify, p['stock']))
        if (not 1 <= len(keys) == len(set(keys)) <= 25 or None in keys or status not in STATUSES
                or set(swaps) != set(ARMS) or swaps['stock'] != 0 or (status == 'eligible') != bool(slots)
                or slots != sorted(set(slots)) or (slots and p['guarded'] is not True)
                or any(type(slot) is not int or not 2 <= slot <= min(HEAD, len(keys)) for slot in slots)
                or any(type(slot) is not int or (slot and slot not in slots) for slot in swaps.values())):
            raise ValueError(f'Invalid blinded transposition at {mid}')
        truth = identify(label['truth_smiles'])
        if truth is None or truth in truth_keys:
            raise ValueError(f'Invalid independently named molecule at {mid}')
        truth_keys.add(truth)
        rank = keys.index(truth) + 1 if truth in keys else 0
        row = dict(molecule_id=mid, status=status, guarded=p['guarded'], eligible_slots=len(slots))
        for arm, slot in swaps.items():
            row[arm] = slot if slot and rank == 1 else 1 if slot and rank == slot else rank
            row[arm + '_swap'] = slot
        rows.append(row)
    if len(rows) != HELD_CASES:
        raise ValueError('The independent grader must account for every audited held case')
    baseline = fsum(reciprocal_rank(row['stock']) for row in rows) / HELD_CASES
    metrics = {}
    for arm in ARMS:
        ranks = [row[arm] for row in rows]
        mrr = fsum(map(reciprocal_rank, ranks)) / HELD_CASES
        metrics[arm] = dict(mrr25=mrr, delta_mrr25=mrr - baseline, top1=ranks.count(1),
                            top5=sum(0 < r <= HEAD for r in ranks), top25=sum(r > 0 for r in ranks),
                            swaps=sum(bool(row[arm + '_swap']) for row in rows),
                            gained_correct_head=sum(row[arm] == 1 and row['stock'] != 1 for row in rows),
                            lost_correct_head=sum(row[arm] != 1 and row['stock'] == 1 for row in rows))
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    commit_json(out / RESULT, dict(status='scored', cases=HELD_CASES, input_cases=CASES,
                                   prediction_ref=PREDICT_REF, prediction_seal_sha256=pins['prediction'],
                                   exposure_ref=EXPOSURE_REF, exposure_sha256=pins['exposure'],
                                   eligible_ids_sha256=pins['eligible_ids'], labels_ref=LABEL_REF, ce='missing',
                                   held_actions=dict(Counter(r['status'] for r in rows)), complete_actions=seal['complete_actions'],
                                   complete_swaps=seal['complete_swaps'], thresholds=seal['thresholds'], metrics=metrics,
                                   ranks_sha256=sha256(table.read_bytes()).hexdigest(),
                                   competition_submission=False, new_model_requests=0))


def read_receipt(stem):
    return json.loads((REFS / f'075-{stem}-2026-11-29.json').read_bytes())


def predict_pins():
    main, source, v4 = (read_receipt(stem) for stem in (
        'native-head-main-e1-unpaired', 'casmi2022-v4-engine1-cpu-archive', 'casmi2022-v4-missing-ce'))
    if main['status'] != 'VERIFIED' or source['status'] != 'VERIFIED' or v4.get('prediction_seal_sha256') is None:
        raise ValueError('Waiting for the Main independent grade and exact CASMI CPU/GPU archives')
    results, seal, verified = main['result'], main['fit'], source['audit']
    groups = results['groups']['all']['arms']
    fit_pin, parent_pin = main['fit_seal_sha256'], v4['prediction_seal_sha256']
    archive_pin = source['archive_seal_sha256']
    if (main['fit_package']['ref'] != FIT_REF or results['predict_ref'] != FIT_REF or results['cases'] != 256
            or results['prediction_seal_sha256'] != fit_pin or results['competition_submission'] is not False
            or sha256((REFS / main['rows']).read_bytes()).hexdigest() != results['rows_sha256']
            or groups['source_oof']['mrr25'] <= groups['stock']['mrr25']
            or groups['source_oof']['mrr25'] <= groups['source_ranks_oof']['mrr25']
            or source['ref'] != ARCHIVE_REF or verified['status'] != 'verified_literal_order'
            or verified['device'] != 'cpu' or not 0 < verified['exact_order_cases'] <= CASES
            or verified['archive_seal_sha256'] != archive_pin or verified['parent_seal_sha256'] != parent_pin
            or v4['predict_ref'] != PARENT_REF
            or verified['rows_sha256'] != source['archive_seal']['rows_sha256']):
        raise ValueError('Main has no isolated positive E1 effect or the CASMI archives do not align')
    pins = dict(parent=parent_pin, archive=archive_pin, e004=verified['e004_sha256'], fit=fit_pin,
                model=seal['artifacts'][FIT_MODEL], exact_order_cases=verified['exact_order_cases'])
    require_hashes(pins, 'parent', 'archive', 'e004', 'fit', 'model')
    return pins


def score_pins(prediction_pin):
    exposure = read_receipt('casmi2022-holdout-exposure')
    if exposure['status'] != 'VERIFIED' or exposure['ref'] != EXPOSURE_REF:
        raise ValueError('Need the exact independent CASMI exposure audit')
    pins = dict(prediction=prediction_pin, exposure=exposure['result_sha256'], eligible_ids=exposure['eligible_ids_sha256'])
    require_hashes(pins, 'prediction', 'exposure', 'eligible_ids')
    return pins


def require_hashes(pins, *fields):
    if any(not re.fullmatch('[a-f0-9]{64}', pins[key] or '') for key in fields):
        raise ValueError('Exact stage SHA-256 pins are required')


def render(role, pins, overlap=False, prediction_version=1):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    population_slug = OVERLAP_SLUG if overlap else SLUG
    predict_ref = f'jiyujia/{population_slug}/{prediction_version}'
    fixed = {name: getattr(archive, name) for name in ('CASES', 'BLIND_SEAL', 'ROSTER_PIN', 'BLIND_PIN', 'BLIND_REF', 'QUERY_PIN')}
    fixed.update({name: globals()[name] for name in ('PARENT_REF', 'ARCHIVE_REF', 'FIT_REF', 'EXPOSURE_REF',
                 'HELD_CASES', 'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'HEAD', 'ARMS', 'POLICY', 'STATUSES')})
    fixed.update(PREDICT_REF=predict_ref, OVERLAP=overlap)
    if overlap:
        fixed.update(POLICY=OVERLAP_POLICY, STATUSES=(*STATUSES, 'main_v4_leader_mismatch'))
    labels = ('LABEL_REF', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_FILE', 'LABEL_PIN', 'EXPOSURE_FILE')
    fixed.update({name: getattr(parent, name) for name in labels})
    shared = [functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
              functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
              functions(Path(archive.__file__), ('checked_json', 'roster_pin', 'commit_json')),
              functions(HERE / 'native_head_main_auxiliary.py', ('reciprocal_rank',))]
    if role == 'predict':
        fixed.update({name: getattr(archive, name) for name in ('SEAL_FILE', 'ROWS_FILE', 'E004_FILE', 'INVENTORY_FILE',
                     'PARENT_SOURCE_PIN', 'INNER_PIN', 'LAST_CELL', 'SKIP_CELLS', 'SAMPLE_PIN')})
        fixed.update({name: globals()[name] for name in ('PARENT_PREDICTIONS', 'FIT_SEAL', 'FIT_MODEL', 'FIT_POLICY',
                     'TAIL', 'ABSENT', 'FEATURES', 'WIDTHS', 'LIBRARY_MAX', 'THRESHOLDS', 'ARM_FEATURES')})
        shared += [functions(Path(archive.__file__), ('audit',)),
                   functions(HERE / 'native_head_main_portable.py', ('finite', 'library_guard', 'portable_case')),
                   functions(Path(fitted.__file__), ('e1_case', 'design')),
                   functions(HERE / 'native_head_main_auxiliary.py', ('proposal',)),
                   functions(Path(__file__), ('rebuild_main', 'overlap_slots', 'verified_model', 'predict'))]
        mounts = [archive.PARENT_REF, ARCHIVE_REF, FIT_REF]
        slug, outputs = population_slug, [SEAL, PREDICTIONS]
    else:
        shared.append(functions(Path(__file__), ('score',)))
        mounts = [predict_ref, EXPOSURE_REF, parent.LABEL_REF]
        slug, outputs = population_slug + '-score', [RESULT, ROWS]
    source = '\n\n'.join((
        'import csv,json,subprocess,sys\nfrom collections import Counter\nfrom functools import lru_cache\n'
        'from hashlib import file_digest,sha256\nfrom io import StringIO\nfrom math import fsum,isfinite\nfrom pathlib import Path\n'
        'inputs = Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key} = {value!r}' for key, value in fixed.items()), *shared,
        f'{role}(inputs, Path("/kaggle/working"), {pins!r})\n',
    ))
    compile(source, slug, 'exec')
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                    dataset_sources=[f"{common['WHEEL']}/1"], docker_image=common['IMAGE'])
    raw_metadata = json.dumps(metadata, indent=2) + '\n'
    ref = predict_ref if role == 'predict' else f'jiyujia/{slug}/1'
    return source, raw_metadata, dict(ref=ref, runtime_sha256=sha256(source.encode()).hexdigest(),
                                     metadata_sha256=sha256(raw_metadata.encode()).hexdigest(), mounts=mounts, outputs=outputs,
                                     pins=pins)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--overlap', action='store_true', help='Map the original Main proposal into the v4 head by identity')
    cli.add_argument('--prediction-version', type=int, default=1)
    sub = cli.add_subparsers(dest='role', required=True)
    sub.add_parser('layout', help='Compile both roles in memory without writing or running a package')
    predict_parser = sub.add_parser('predict')
    predict_parser.add_argument('--out', type=Path, required=True)
    score_parser = sub.add_parser('score')
    score_parser.add_argument('--out', type=Path, required=True)
    score_parser.add_argument('--prediction-pin', required=True)
    args = cli.parse_args()
    if args.prediction_version < 1:
        cli.error('--prediction-version must be positive')
    if args.role == 'layout':
        print(json.dumps({role: render(role, None, args.overlap, args.prediction_version)[2]
                          for role in ('predict', 'score')}))
        return
    pins = predict_pins() if args.role == 'predict' else score_pins(args.prediction_pin)
    source, metadata, receipt = render(args.role, pins, args.overlap, args.prediction_version)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'run.py').write_text(source)
    (args.out / 'kernel-metadata.json').write_text(metadata)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
