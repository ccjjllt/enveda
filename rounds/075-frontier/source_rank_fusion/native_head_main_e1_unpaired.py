"""Ablate the physical-coverage feature while keeping archived Main Engine1 scores."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

from native_head_main_auxiliary import FEATURES as AUXILIARY_FEATURES, FOLDS, THRESHOLDS
from native_head_main_portable import ABSENT, HEAD, LIBRARY_MAX, MAIN_ROWS, MAIN_SEAL, ROLE_SEAL, TAIL
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-native-head-main-e1-unpaired'
NATIVE_REF = 'jiyujia/enveda-075-native-head-main-c41/1'
PRIOR_REF = 'jiyujia/enveda-075-native-head-main-gate-factorial-score/1'
PRIOR_RESULT = 'native_head_main_gate_factorial_result.json'
PRIOR_ROWS = 'native_head_main_gate_factorial_rows.csv'
STEM = 'native_head_main_e1_unpaired'
SEAL, PREDICTIONS, MODEL, RESULT = (f'{STEM}_{name}.json' for name in ('seal', 'predictions', 'model', 'result'))
ROWS = STEM + '_rows.csv'
FEATURES = AUXILIARY_FEATURES[:-1]
WIDTHS = {'rank': 4, 'source_ranks': 7, 'source': len(FEATURES)}
ARMS = ('stock', *(f'{arm}_{mode}' for arm in WIDTHS for mode in ('raw', 'oof')))
POLICY = (
    'Fit on weak-library archived Main stock with unique top-five alternatives. Fit position only, '
    'literal E1/E2 ranks plus archived RRF, and the same source columns plus original E1 score '
    'comparability and normalized score gap. Use the original ridged objective, four deterministic '
    'fit-only scaffold folds and confidence grid with a higher-threshold tie break. The predictor '
    'reads only the lightweight Main table and seal from the native archive. Physical request '
    'files, physical model scores and the finite native-pair feature do not enter any arm. '
    'The independent scorer compares the new swap ranks against the previously sealed weak-gate rows.'
)


def e1_case(row, identify):
    import numpy as np

    candidates = row['candidates']
    if [item['smiles'] for item in candidates] != row['main']:
        raise ValueError('Engine1 and RRF scores must follow the sealed stock order')
    for engine in ('engine1', 'engine2'):
        ranks = {s: i for i, s in enumerate(row[engine], 1)}
        if any(item[engine + '_rank'] != ranks.get(item['smiles']) for item in candidates):
            raise ValueError(f'Literal {engine} ranks differ from the sealed order')
    case = portable_case(row['main'], row['engine1'], row['engine2'], [item['rrf_score'] for item in candidates],
                         row['library_similarity'], identify)
    if not candidates:
        return dict(case, gaps=case['eligible'])
    scores = [item['engine1_score'] for item in candidates]
    if any(value is not None and (not finite(value) or item['engine1_rank'] is None)
           for item, value in zip(candidates, scores, strict=True)):
        raise ValueError('Invalid original Engine1 score')
    numeric = [value for value in scores if value is not None]
    lo, hi = np.quantile(numeric, [.1, .9]) if len(numeric) >= 2 else (0., 0.)
    head, span = scores[0], hi - lo
    expanded = []
    for features, score in zip(case['source'], scores[:HEAD], strict=True):
        comparable = head is not None and score is not None
        margin = float(np.clip((score - head) / span, -5., 5.)) if comparable and span > 0 else 0.
        expanded.append((*features, float(comparable), margin))
    return dict(case, source=expanded, gaps=case['eligible'])


def design(case, feature_count):
    import numpy as np

    matrix = np.zeros((ABSENT + 1, feature_count))
    for i, features in enumerate(case['source']):
        matrix[i, :2] = (1., reciprocal_rank(i + 1))
        matrix[i, 4:] = features[:feature_count - 4]
    matrix[TAIL, 2] = matrix[ABSENT, 3] = 1.
    allowed = np.zeros(ABSENT + 1, dtype=bool)
    allowed[:len(case['source'])] = True
    allowed[TAIL] = len(case['stock']) > HEAD
    allowed[ABSENT] = True
    return matrix, allowed


def predict(inputs, out, native, partition):
    if any(inputs.rglob('native_head_validation_labels.json')) or any(inputs.rglob('native_head_training_labels.json')):
        raise ValueError('Fitting cannot mount held or joined truth')
    identify = identity_function()
    labels = role_labels(inputs, partition, 'fit', identify)
    rows = read_main(inputs, native)
    if not labels.keys() <= rows.keys():
        raise ValueError('Fit labels are outside the exact blind roster')
    cases = {mid: e1_case(row, identify) for mid, row in rows.items()}
    fit_ids = [mid for mid in labels if cases[mid]['guard'] == 'weak']
    pairs = [(cases[mid], target_index(cases[mid], identify(labels[mid]['truth_smiles']))) for mid in fit_ids]
    groups = [labels[mid]['scaffold_component'] for mid in fit_ids]
    models = {arm: fit_model(pairs, width) for arm, width in WIDTHS.items()}
    confidence = {arm: crossfit_threshold(pairs, groups, width) for arm, width in WIDTHS.items()}
    held = {}
    for mid in sorted(cases.keys() - labels.keys()):
        case = cases[mid]
        swaps = {'stock': 0}
        for arm, width in WIDTHS.items():
            slot, gain = proposal(case, models[arm], width)
            swaps[f'{arm}_raw'] = slot
            swaps[f'{arm}_oof'] = slot if gain > confidence[arm]['threshold'] else 0
        held[mid] = dict(stock=case['stock'], guard=case['guard'], swaps=swaps,
                         eligible_slots=sorted(i + 1 for i in case['eligible'] if i))
    if len(held) != 256:
        raise ValueError('The blind fit complement must have exactly 256 held cases')
    counts = dict(library_guard=dict(Counter(cases[mid]['guard'] for mid in labels)),
                  comparable=sum(len(case['eligible']) > 1 for case, _ in pairs),
                  eligible_challenger_truth=sum(0 < y < HEAD and y in case['eligible'] for case, y in pairs),
                  fit_scaffolds=len(set(groups)))
    out.mkdir(parents=True, exist_ok=True)
    artifacts = {
        PREDICTIONS: write_json(out / PREDICTIONS, held),
        MODEL: write_json(out / MODEL, dict(models=models, confidence=confidence, fit_diagnostics=counts,
                                          features={arm: list(FEATURES[:width]) for arm, width in WIDTHS.items()},
                                          library_max_exclusive=LIBRARY_MAX)),
    }
    write_json(out / SEAL, dict(status='sealed', cases=256, fit_cases=len(labels), no_validation_labels=True,
                               competition_submission=False, new_model_requests=0, input_native=native,
                               read_native_artifacts=[MAIN_SEAL, MAIN_ROWS], fit_ref=partition['ref'],
                               fit_seal_sha256=partition['seal_sha256'], held_ids_sha256=ids_hash(held),
                               policy=POLICY, artifacts=artifacts, fit_diagnostics=counts, confidence=confidence))


def score_and_compare(inputs, out, prediction, partition, prior):
    expected = json.loads(checked(mounted(inputs, PRIOR_RESULT, prior['ref'].split('/')[1]), prior['result']).read_bytes())
    if (expected['status'] != 'scored' or expected['cases'] != 256 or expected['rows_sha256'] != prior['rows']
            or expected['competition_submission'] is not False or expected['new_model_requests'] != 0
            or expected['predict_ref'] != prior['predict_ref'] or expected['prediction_seal_sha256'] != prior['predict_pin']
            or expected['label_ref'] != partition['ref'] or expected['label_seal_sha256'] != partition['seal_sha256']):
        raise ValueError('Prior factorial scores must use the same isolated validation labels')
    old_path = checked(mounted(inputs, PRIOR_ROWS, prior['ref'].split('/')[1]), prior['rows'])
    with old_path.open(newline='') as stream:
        archive = list(csv.DictReader(stream))
    old = {row['molecule_id']: row for row in archive}
    if len(old) != 256 or len(archive) != 256 or ids_hash(sorted(old)) != partition['seal']['query_ids_sha256']:
        raise ValueError('Prior factorial rows do not exhaust the held query partition')

    seal = json.loads(checked(mounted(inputs, SEAL, prediction['ref'].split('/')[1]), prediction['pin']).read_bytes())
    if seal['read_native_artifacts'] != [MAIN_SEAL, MAIN_ROWS]:
        raise ValueError('Predictor did not bind the no-physical-artifact inputs')
    score(inputs, out, prediction, partition)
    with (out / ROWS).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 256 or {r['molecule_id'] for r in rows} != old.keys():
        raise ValueError('Scored held rows differ from the prior factorial roster')
    same_fields = ('split', 'source', 'scaffold', 'guard', 'stock')
    paired = []
    for row in rows:
        archived = old[row['molecule_id']]
        if (any(row[k] != archived[k] for k in same_fields) or row['eligible_slots'] != archived['weak_eligible']
                or row['truth_eligible_challenger'] != archived['weak_eligible_truth']):
            raise ValueError(f'Prior factorial stock, truth or weak eligibility differs at {row["molecule_id"]}')
        for arm in WIDTHS:
            if row[f'{arm}_oof_swap'] not in ('0', row[f'{arm}_raw_swap']):
                raise ValueError(f'Calibrated decision must retain its raw proposal at {row["molecule_id"]}/{arm}')
        paired.append(dict(molecule_id=row['molecule_id'], scaffold=row['scaffold'],
                           **{arm: int(row[arm]) for arm in ARMS},
                           **{arm: int(archived[arm]) for arm in ('full_weak_raw', 'full_weak_oof', 'portable_anchor_raw',
                                                               'portable_anchor_oof')}))
    contrasts = {name: summary(paired, arm, baseline) for name, (arm, baseline) in {
        'engine1_beyond_source_ranks_raw': ('source_raw', 'source_ranks_raw'),
        'engine1_beyond_source_ranks_oof': ('source_oof', 'source_ranks_oof'),
        'without_native_pair_feature_raw': ('source_raw', 'full_weak_raw'),
        'without_native_pair_feature_oof': ('source_oof', 'full_weak_oof'),
        'source_ranks_control_raw': ('source_ranks_raw', 'portable_anchor_raw'),
        'source_ranks_control_oof': ('source_ranks_oof', 'portable_anchor_oof'),
    }.items()}
    agreement = {mode: sum(row[f'source_{mode}_swap'] == old[row['molecule_id']][f'full_weak_{mode}_swap'] for row in rows)
                 for mode in ('raw', 'oof')}
    report = json.loads((out / RESULT).read_bytes())
    report.update(compare_prior=dict(**prior, same_stock_and_guard_rows=len(rows),
                                    engine1_swap_agreement=agreement, contrasts=contrasts))
    write_json(out / RESULT, report)


def build(out, role, input_ref, input_seal):
    roles = json.loads((REFS / '075-native-head-training-label-split-2026-11-29.json').read_bytes())
    main = json.loads((REFS / '075-native-head-main-listwise-2026-11-29.json').read_bytes())
    if roles['status'] != 'VERIFIED' or main['status'] != 'VERIFIED':
        raise ValueError('Need verified isolated Main and label receipts')
    fitting = role == 'predict'
    partition = roles['partitions']['fit' if fitting else 'validation']
    native = main['native_seal']
    expected_ref = NATIVE_REF if fitting else f'jiyujia/{SLUG}/1'
    if (input_ref != expected_ref or not re.fullmatch('[a-f0-9]{64}', input_seal)
            or (fitting and (input_ref, input_seal) != (main['native_ref'], main['native_seal_sha256']))
            or partition['seal']['source_roster_sha256'] != native['blind']['roster_sha256']):
        raise ValueError('Unexpected archive, source seal or isolated label partition')
    pins = dict(ref=input_ref, pin=input_seal)
    mounts = [input_ref, partition['ref']]
    if fitting:
        pins.update(blind=native['blind'], rows_sha256=native['artifacts'][MAIN_ROWS])
        invocation = f'predict(inputs, out, {pins!r}, {partition!r})'
    else:
        receipt = json.loads((REFS / '075-native-head-main-gate-factorial-2026-11-29.json').read_bytes())
        prior = receipt['result']
        if (receipt['status'] != 'VERIFIED' or receipt['score_ref'] != PRIOR_REF or prior['label_ref'] != partition['ref']
                or prior['label_seal_sha256'] != partition['seal_sha256'] or receipt['fit']['input_native']['pin'] != main['native_seal_sha256']
                or sha256((REFS / receipt['rows']).read_bytes()).hexdigest() != prior['rows_sha256']):
            raise ValueError('Require exact prior factorial result and rows from the same Main and held cohort')
        pins_prior = dict(ref=PRIOR_REF, result=receipt['result_sha256'], rows=prior['rows_sha256'],
                          predict_ref=prior['predict_ref'], predict_pin=prior['prediction_seal_sha256'])
        mounts.append(PRIOR_REF)
        invocation = f'score_and_compare(inputs, out, {pins!r}, {partition!r}, {pins_prior!r})'
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    auxiliary = HERE / 'native_head_main_auxiliary.py'
    portable = HERE / 'native_head_main_portable.py'
    listwise = HERE / 'native_head_listwise.py'
    shared = functions(listwise, ('ids_hash', 'role_labels')) + '\n\n' + functions(auxiliary, ('reciprocal_rank',))
    if fitting:
        fitting_helpers = '\n\n'.join((functions(listwise, ('target_index', 'fit_model')),
                                         functions(auxiliary, ('proposal', 'truth_change', 'crossfit_threshold'))))
        shared += '\n\n' + re.sub(r'\bphysics\b', 'feature_count', fitting_helpers)
        shared += '\n\n' + functions(portable, ('finite', 'library_guard', 'portable_case', 'read_main'))
    else:
        shared += '\n\n' + functions(HERE / 'npx_head_protection.py', ('summary',))
        shared += '\n\n' + functions(portable, ('score_group', 'score'))
    constants = ('ROLE_SEAL', 'MAIN_SEAL', 'MAIN_ROWS', 'SEAL', 'PREDICTIONS', 'MODEL', 'RESULT', 'ROWS',
                 'ARMS', 'HEAD', 'TAIL', 'ABSENT', 'FOLDS', 'THRESHOLDS', 'LIBRARY_MAX', 'FEATURES', 'WIDTHS',
                 'POLICY')
    if not fitting:
        constants += ('PRIOR_RESULT', 'PRIOR_ROWS')
    helpers = ('e1_case', 'design', 'predict') if fitting else ('score_and_compare',)
    slug = SLUG if fitting else SLUG + '-score'
    runtime = '\n\n'.join((
        'import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
        'from math import isfinite,fsum\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\n'
        'out=Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
        shared, functions(Path(__file__), helpers), invocation + '\n',
    ))
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=mounts, docker_image=common['IMAGE'])
    meta = out / 'kernel-metadata.json'
    meta.write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=metadata['id'] + '/1', mounts=mounts, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(meta.read_bytes()).hexdigest(),
                outputs=[SEAL, MODEL, PREDICTIONS] if fitting else [RESULT, ROWS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('predict', 'score'))
    cli.add_argument('--input-ref', required=True)
    cli.add_argument('--input-seal', required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
