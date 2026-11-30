"""Isolate the score features and action eligibility of the archived Main calibrator."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

from native_head_main_auxiliary import FEATURES, FOLDS, LANES, PHYSICS, THRESHOLDS
from native_head_main_portable import LIBRARY_MAX
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-native-head-main-gate-factorial'
NATIVE_REF = 'jiyujia/enveda-075-native-head-main-c41/1'
ROLE_SEAL = 'native_head_partition_seal.json'
SEAL = 'native_head_main_gate_factorial_seal.json'
PREDICTIONS = 'native_head_main_gate_factorial_predictions.json'
MODEL = 'native_head_main_gate_factorial_model.json'
RESULT = 'native_head_main_gate_factorial_result.json'
ROWS = 'native_head_main_gate_factorial_rows.csv'
HEAD, TAIL, ABSENT = 5, 5, 6
CELLS = {
    'full_strict': ('strict', True, True),
    'ranks_strict': ('strict', False, True),
    'full_weak': ('weak', True, True),
    'ranks_weak': ('weak', False, True),
    'portable_anchor': ('weak', False, False),
}
ARMS = ('stock', *(f'{cell}_{mode}' for cell in CELLS for mode in ('raw', 'oof')))
CONTRASTS = {
    'engine1_raw_under_strict_gate': ('full_strict', 'ranks_strict'),
    'engine1_raw_under_weak_gate': ('full_weak', 'ranks_weak'),
    'relax_gate_with_engine1_raw': ('full_weak', 'full_strict'),
    'relax_gate_without_engine1_raw': ('ranks_weak', 'ranks_strict'),
    'keep_native_pair_feature_under_weak_gate': ('ranks_weak', 'portable_anchor'),
}
POLICY = (
    'All arms use the same archived Main slate, RRF spans, and original literal E1/E2 ranks. '
    'The two-factor cells independently ablate the authentic E1 comparable-and-gap columns '
    'and replace strict native-pair proposal eligibility with weak-library unique identities. '
    'Keep the native-pair feature as measured on the original strict rule in all four cells. '
    'The portable anchor removes that feature as well as the raw E1 columns. '
    'Weak requires finite library similarity below .825. Protected and missing-library queries abstain. '
    'Use the original fit-only ridged listwise model, deterministic scaffold folds, threshold grid '
    'and swap gain. Held labels are available only to the separate scorer.'
)


def paired_cases(mid, row, wire, scores, identify):
    base = add_source_features(make_case(mid, row, 'main', wire, scores, identify), row)
    identities = base['identities']
    multiplicity = Counter(identities)
    guard = library_guard(row['library_similarity'])
    weak = {}
    if (guard == 'weak' and identities and identities[0] is not None
            and multiplicity[identities[0]] == 1):
        weak = {i: None for i, identity in enumerate(identities[:HEAD])
                if identity is not None and multiplicity[identity] == 1}
    strict = base['gaps'] if guard == 'weak' else {}
    if not strict.keys() <= weak.keys():
        raise ValueError(f'Strict native eligibility must be contained in weak unique eligibility at {mid}')
    eligibility = {'strict': strict, 'weak': weak}
    variants = {}
    for arm, (gate, e1, native) in CELLS.items():
        source = [(*features[:3], *(features[3:5] if e1 else (0., 0.)), features[5] if native else 0.)
                  for features in base['source']]
        variants[arm] = dict(stock=base['stock'], identities=identities, source=source, gaps=eligibility[gate])
    return dict(variants=variants, guard=guard,
                eligibility={gate: sorted(i + 1 for i in gaps if i) for gate, gaps in eligibility.items()})


def predict(inputs, out, native, partition):
    if any(inputs.rglob('native_head_validation_labels.json')) or any(inputs.rglob('native_head_training_labels.json')):
        raise ValueError('Fitting cannot mount held or joined truth')
    identify = identity_function()
    labels = role_labels(inputs, partition, 'fit', identify)
    rows, wire, scores, request_sha = read_native(inputs, native)
    if not labels.keys() <= rows.keys():
        raise ValueError('Fit labels are outside the exact blind roster')
    cases = {mid: paired_cases(mid, row, wire.get(mid), {m: scores[m].get(mid, {}) for m in LANES}, identify)
             for mid, row in rows.items()}
    fit_ids = [mid for mid in labels if cases[mid]['guard'] == 'weak']
    groups = [labels[mid]['scaffold_component'] for mid in fit_ids]
    targets = [(mid, target_index(cases[mid]['variants']['full_strict'], identify(labels[mid]['truth_smiles'])))
               for mid in fit_ids]
    models, confidence, fit = {}, {}, {}
    for arm in CELLS:
        pairs = [(cases[mid]['variants'][arm], target) for mid, target in targets]
        models[arm] = fit_model(pairs, False)
        confidence[arm] = crossfit_threshold(pairs, groups, False)
        fit[arm] = dict(comparable=sum(len(case['gaps']) > 1 for case, _ in pairs),
                        truth_challengers=sum(0 < y < HEAD and y in case['gaps'] for case, y in pairs),
                        fit_queries=len(fit_ids))
    for a, b in (('full_strict', 'full_weak'), ('ranks_strict', 'ranks_weak')):
        if models[a] != models[b]:
            raise ValueError('Switching only proposal eligibility unexpectedly changed the fit')
    held = {}
    for mid, case in sorted(cases.items()):
        if mid in labels:
            continue
        swaps = {'stock': 0}
        for arm, base in case['variants'].items():
            slot, gain = proposal(base, models[arm], False)
            swaps[f'{arm}_raw'] = slot
            swaps[f'{arm}_oof'] = slot if gain > confidence[arm]['threshold'] else 0
        held[mid] = dict(stock=case['variants']['full_strict']['stock'], swaps=swaps,
                         guard=case['guard'], eligibility=case['eligibility'])
    if len(held) != 256:
        raise ValueError('The blind fit complement is not the expected 256 queries')
    out.mkdir(parents=True, exist_ok=True)
    artifacts = {
        PREDICTIONS: write_json(out / PREDICTIONS, held),
        MODEL: write_json(out / MODEL, dict(models=models, confidence=confidence, features=list(FEATURES),
                                          cells=CELLS, fit=fit)),
    }
    write_json(out / SEAL, dict(status='sealed', cases=len(held), fit_cases=len(labels), no_validation_labels=True,
                               competition_submission=False, new_model_requests=0, input_native=native,
                               fit_ref=partition['ref'], fit_seal_sha256=partition['seal_sha256'],
                               model_request_sha256=request_sha, held_ids_sha256=ids_hash(held), policy=POLICY,
                               artifacts=artifacts, confidence=confidence, fit_diagnostics=fit,
                               fit_guard_counts=dict(Counter(cases[mid]['guard'] for mid in labels))))


def score_group(rows):
    return dict(queries=len(rows), library_guard=dict(Counter(r['guard'] for r in rows)),
                comparable={gate: sum(row[gate + '_eligible'] > 0 for row in rows) for gate in ('strict', 'weak')},
                gate_expanded_queries=sum(row['weak_eligible'] > row['strict_eligible'] for row in rows),
                extra_weak_challenger_slots=sum(row['weak_eligible'] - row['strict_eligible'] for row in rows),
                true_challengers={gate: sum(row[gate + '_eligible_truth'] for row in rows)
                                  for gate in ('strict', 'weak')},
                arms={arm: dict(summary(rows, arm, 'stock'), swaps=sum(bool(r[arm + '_swap']) for r in rows),
                                gained_correct_head=sum(r[arm] == 1 and r['stock'] != 1 for r in rows),
                                lost_correct_head=sum(r[arm] != 1 and r['stock'] == 1 for r in rows))
                      for arm in ARMS},
                contrasts={f'{contrast}_{mode}': summary(rows, f'{a}_{mode}', f'{b}_{mode}')
                           for contrast, (a, b) in CONTRASTS.items() for mode in ('raw', 'oof')})


def score(inputs, out, prediction, partition):
    if any(inputs.rglob('native_head_fit_labels.json')) or any(inputs.rglob('native_head_training_labels.json')):
        raise ValueError('Independent scoring cannot mount fit or joined truth')
    path = checked(mounted(inputs, SEAL, prediction['ref'].split('/')[1]), prediction['pin'])
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or (seal['cases'], seal['fit_cases']) != (256, 256)
            or seal['no_validation_labels'] is not True or seal['competition_submission'] is not False
            or seal['new_model_requests'] != 0 or seal['policy'] != POLICY
            or seal['held_ids_sha256'] != partition['seal']['query_ids_sha256']
            or seal['input_native']['blind']['roster_sha256'] != partition['seal']['source_roster_sha256']):
        raise ValueError('Blind predictions disagree with the independent validation custody')
    data = json.loads(checked(path.with_name(PREDICTIONS), seal['artifacts'][PREDICTIONS]).read_bytes())
    identify = identity_function()
    labels = role_labels(inputs, partition, 'validation', identify)
    if data.keys() != labels.keys():
        raise ValueError('Held labels and sealed predictions differ')
    rows = []
    for mid, label in labels.items():
        order, swaps, guards, guard = (data[mid][key] for key in ('stock', 'swaps', 'eligibility', 'guard'))
        if (len(set(order)) != len(order) or len(order) > 25 or set(swaps) != set(ARMS) or swaps['stock']
                or guard not in ('weak', 'missing', 'protected') or set(guards) != {'strict', 'weak'}
                or (guards['weak'] and guard != 'weak') or not set(guards['strict']) <= set(guards['weak'])
                or any(slots != sorted(set(slots)) or any(not 2 <= slot <= min(HEAD, len(order)) for slot in slots)
                       for slots in guards.values())):
            raise ValueError(f'Invalid sealed Main proposal eligibility at {mid}')
        identities = list(map(identify, order))
        counts = Counter(identities)
        if guards['weak'] and any(key is None or counts[key] != 1
                                  for key in (identities[0], *(identities[s - 1] for s in guards['weak']))):
            raise ValueError(f'Swap identities are not unique in the frozen stock at {mid}')
        for arm, (gate, _, _) in CELLS.items():
            raw, oof = swaps[f'{arm}_raw'], swaps[f'{arm}_oof']
            if (raw and raw not in guards[gate]) or oof not in (0, raw):
                raise ValueError(f'An action breaks its sealed arm eligibility at {mid}/{arm}')
        target = identify(label['truth_smiles'])
        stock_rank = identities.index(target) + 1 if target in identities else 0
        row = dict(molecule_id=mid, split=label['split'], source=label['source'],
                   scaffold=label['scaffold_component'], guard=guard,
                   strict_eligible=len(guards['strict']), weak_eligible=len(guards['weak']),
                   strict_eligible_truth=stock_rank in guards['strict'], weak_eligible_truth=stock_rank in guards['weak'])
        for arm, slot in swaps.items():
            row[arm] = slot if slot and stock_rank == 1 else 1 if slot and slot == stock_rank else stock_rank
            row[arm + '_swap'] = slot
        rows.append(row)
    groups = {'all': rows}
    for field in ('split', 'source', 'guard'):
        for row in rows:
            groups.setdefault(f'{field}/{row[field]}', []).append(row)
    out.mkdir(parents=True, exist_ok=True)
    target = out / ROWS
    with target.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / RESULT, dict(status='scored', cases=len(rows), predict_ref=prediction['ref'],
                                 prediction_seal_sha256=prediction['pin'], label_ref=partition['ref'],
                                 label_seal_sha256=partition['seal_sha256'], rows_sha256=digest(target),
                                 competition_submission=False, new_model_requests=0,
                                 groups={key: score_group(group) for key, group in groups.items()},
                                 confidence=seal['confidence'], fit_diagnostics=seal['fit_diagnostics']))


def build(out, role, input_ref, input_seal):
    roles = json.loads((REFS / '075-native-head-training-label-split-2026-11-29.json').read_bytes())
    reference = json.loads((REFS / '075-native-head-main-listwise-2026-11-29.json').read_bytes())
    if roles['status'] != 'VERIFIED' or reference['status'] != 'VERIFIED':
        raise ValueError('Need the exact isolated role and Main prediction receipts')
    fitting = role == 'predict'
    partition = roles['partitions']['fit' if fitting else 'validation']
    native = reference['native_seal']['blind']
    expected = reference['native_seal_sha256'] if fitting else input_seal
    if ((input_ref, input_seal) != ((NATIVE_REF if fitting else f'jiyujia/{SLUG}/1'), expected)
            or not re.fullmatch('[a-f0-9]{64}', input_seal)
            or partition['seal']['source_roster_sha256'] != native['roster_sha256']):
        raise ValueError('Unexpected exact Main input, archive seal or label roster')
    pins = dict(ref=input_ref, pin=input_seal)
    if fitting:
        pins.update(stem='native_head_main_c41', native_dir='native_head_main_c41_native', custody='blind',
                    blind=dict(ref=native['ref'], pin=native['seal_sha256'], scans_sha256=native['scans_sha256'],
                               roster_sha256=native['roster_sha256'], query_sha256=native['query_sha256']))
    slug = SLUG if fitting else SLUG + '-score'
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = ('ARMS', 'CELLS', 'CONTRASTS', 'HEAD', 'TAIL', 'ABSENT', 'FEATURES', 'PHYSICS', 'LANES', 'FOLDS',
                 'THRESHOLDS', 'LIBRARY_MAX', 'ROLE_SEAL', 'SEAL', 'PREDICTIONS', 'MODEL', 'RESULT', 'ROWS', 'POLICY')
    source = HERE / 'native_head_main_auxiliary.py'
    listwise = HERE / 'native_head_listwise.py'
    helper = functions(listwise, ('ids_hash', 'role_labels'))
    if fitting:
        helper += '\n\n' + functions(listwise, ('finite', 'read_native', 'make_case', 'target_index', 'fit_model'))
        helper += '\n\n' + functions(source, ('reciprocal_rank', 'add_source_features', 'design', 'proposal',
                                               'truth_change', 'crossfit_threshold'))
        helper += '\n\n' + functions(HERE / 'native_head_main_portable.py', ('library_guard',))
    else:
        helper += '\n\n' + functions(HERE / 'npx_head_protection.py', ('summary',))
    helpers = ('paired_cases', 'predict') if fitting else ('score_group', 'score')
    runtime = '\n\n'.join((
        'import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
        'from math import isfinite,fsum\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\n'
        'out=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
        helper, functions(Path(__file__), helpers), f'{role}(inputs, out, {pins!r}, {partition!r})\n',
    ))
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    mounts = [input_ref, partition['ref']]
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
