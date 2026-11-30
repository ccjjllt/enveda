"""Measure native physical margins beyond the existing Main source evidence."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFS = ROOT / 'data/references'
SLUG = 'enveda-075-native-head-main-aux'
MAIN_SOURCE = 'enveda-075-native-head-main-c41'
ROLE_SEAL = 'native_head_partition_seal.json'
SEAL = 'native_head_main_auxiliary_seal.json'
PREDICTIONS = 'native_head_main_auxiliary_predictions.json'
MODEL = 'native_head_main_auxiliary_model.json'
RESULT = 'native_head_main_auxiliary_result.json'
ROWS = 'native_head_main_auxiliary_rows.csv'
ARMS = ('stock', 'source_raw', 'source_physics_raw', 'source_oof', 'source_physics_oof')
LANES = ('ice', 'gl')
HEAD, TAIL, ABSENT = 5, 5, 6
FOLDS = 4
THRESHOLDS = (0., .025, .05, .1, .2, .4, 1.)
FEATURES = ('head_bias', 'stock_reciprocal_rank', 'tail_bias', 'absent_bias', 'rrf_span_gap',
            'engine1_reciprocal_rank_gap', 'engine2_reciprocal_rank_gap', 'engine1_score_comparable',
            'engine1_score_span_gap', 'finite_native_pair')
PHYSICS = ('ice_span_gap', 'gl_span_gap')
POLICY = (
    'Same immutable Main candidate slates and native-paired top-five slots across arms. '
    'Both ridged listwise models see the same source evidence and native completeness mask. '
    'The augmented model additionally sees matched ICEBERG and GLACIER differences. '
    'Source evidence uses literal source ranks and normalized score differences. '
    'Four deterministic scaffold-disjoint fit-only folds choose each confidence threshold '
    'by highest out-of-fold total reciprocal-rank gain, with ties favoring the higher threshold. '
    'Held labels never enter fitting, threshold selection or prediction. A swap requires strictly '
    'positive gain above its threshold and preserves the original candidate set.'
)


def reciprocal_rank(rank):
    return 1. / rank if rank else 0.


def add_source_features(case, row):
    import numpy as np

    candidates = row['candidates']
    if not candidates:
        return dict(case, source=[])
    stock = case['stock']
    if [item['smiles'] for item in candidates] != stock:
        raise ValueError('Main source features must be in the archived stock order')
    ranks = {arm: {smiles: i for i, smiles in enumerate(row[arm], 1)} for arm in ('engine1', 'engine2')}
    for item in candidates:
        if (not finite(item['rrf_score']) or
                (item['engine1_score'] is not None and not finite(item['engine1_score'])) or
                any(item[arm + '_rank'] != ranks[arm].get(item['smiles']) for arm in ranks)):
            raise ValueError('Main source evidence differs from its archived ranks')

    def gap(key, head, item):
        a, b = head[key], item[key]
        if a is None or b is None or spans[key] <= 0:
            return 0.
        return float(np.clip((b - a) / spans[key], -5., 5.))

    spans = {}
    for key in ('rrf_score', 'engine1_score'):
        values = [item[key] for item in candidates if finite(item[key])]
        lo, hi = np.quantile(values, [.1, .9]) if len(values) >= 2 else (0., 0.)
        spans[key] = hi - lo
    head = candidates[0]
    source = [
        (gap('rrf_score', head, item),
         reciprocal_rank(item['engine1_rank']) - reciprocal_rank(head['engine1_rank']),
         reciprocal_rank(item['engine2_rank']) - reciprocal_rank(head['engine2_rank']),
         float(head['engine1_score'] is not None and item['engine1_score'] is not None),
         gap('engine1_score', head, item),
         float(i in case['gaps']))
        for i, item in enumerate(candidates[:HEAD])
    ]
    return dict(case, source=source)


def design(case, physics):
    import numpy as np

    matrix = np.zeros((7, len(FEATURES) + (len(PHYSICS) if physics else 0)))
    allowed = np.zeros(7, dtype=bool)
    for i, source in enumerate(case['source']):
        matrix[i, :2] = (1., reciprocal_rank(i + 1))
        matrix[i, 4:len(FEATURES)] = source
        if physics and i in case['gaps']:
            matrix[i, len(FEATURES):] = case['gaps'][i]
    matrix[TAIL, 2] = 1.
    matrix[ABSENT, 3] = 1.
    allowed[:len(case['source'])] = True
    allowed[TAIL] = len(case['stock']) > HEAD
    allowed[ABSENT] = True
    return matrix, allowed


def proposal(case, params, physics):
    import numpy as np
    from scipy.special import softmax

    slots = sorted(set(case['gaps']) - {0})
    if not slots or params['coefficients'] is None:
        return 0, 0.
    x, allowed = design(case, physics)
    probability = softmax(np.where(allowed, x @ params['coefficients'], -np.inf))
    gains = {i: float((probability[i] - probability[0]) * (1. - reciprocal_rank(i + 1))) for i in slots}
    winner = max(gains, key=lambda i: (gains[i], -i))
    return (winner + 1, gains[winner]) if gains[winner] > 0. else (0, 0.)


def truth_change(target, slot):
    if not slot:
        return 0.
    if target == 0:
        return reciprocal_rank(slot) - 1.
    if target == slot - 1:
        return 1. - reciprocal_rank(slot)
    return 0.


def crossfit_threshold(pairs, groups, physics):
    ordered = sorted(set(groups), key=lambda value: (sha256(f'main-aux-v1/{value}'.encode()).hexdigest(), value))
    if len(ordered) < FOLDS:
        raise ValueError('Insufficient distinct fit scaffolds for the specified crossfit')
    fold_of = {group: i % FOLDS for i, group in enumerate(ordered)}
    oof = []
    sizes = []
    for fold in range(FOLDS):
        train = [pair for pair, group in zip(pairs, groups, strict=True) if fold_of[group] != fold]
        held = [pair for pair, group in zip(pairs, groups, strict=True) if fold_of[group] == fold]
        params = fit_model(train, physics)
        sizes.append(dict(train=len(train), held=len(held), status=params['status']))
        for case, target in held:
            slot, gain = proposal(case, params, physics)
            oof.append((slot, gain, truth_change(target, slot)))
    grid = []
    for threshold in THRESHOLDS:
        changes = [delta for slot, gain, delta in oof if slot and gain > threshold]
        grid.append(dict(threshold=threshold, swaps=len(changes), delta_mrr25=fsum(changes) / len(oof),
                         gained_correct_head=sum(d > 0. for d in changes),
                         lost_correct_head=sum(d < 0. for d in changes)))
    best = max(grid, key=lambda trial: (trial['delta_mrr25'], trial['threshold']))
    return dict(threshold=best['threshold'], fit_queries=len(oof), fold_sizes=sizes, grid=grid)


def predict(inputs, out, native, partition):
    if any(inputs.rglob('native_head_validation_labels.json')) or any(inputs.rglob('native_head_training_labels.json')):
        raise ValueError('Auxiliary calibration cannot mount validation or joined truth')
    identify = identity_function()
    labels = role_labels(inputs, partition, 'fit', identify)
    rows, wire, outputs, request_sha = read_native(inputs, native)
    if not labels.keys() <= rows.keys():
        raise ValueError('Fit identities are absent from the sealed Main candidate universe')
    cases = {
        mid: add_source_features(make_case(mid, row, 'main', wire.get(mid),
                                           {m: outputs[m].get(mid, {}) for m in LANES}, identify), row)
        for mid, row in rows.items()
    }
    pairs = [(cases[mid], target_index(cases[mid], identify(label['truth_smiles'])))
             for mid, label in labels.items()]
    groups = [label['scaffold_component'] for label in labels.values()]
    models, confidence = {}, {}
    for arm, physics in (('source', False), ('source_physics', True)):
        models[arm] = fit_model(pairs, physics)
        confidence[arm] = crossfit_threshold(pairs, groups, physics)
    held = {}
    for mid, case in sorted(cases.items()):
        if mid in labels:
            continue
        swaps = {'stock': 0}
        for arm, physics in (('source', False), ('source_physics', True)):
            slot, gain = proposal(case, models[arm], physics)
            swaps[arm + '_raw'] = slot
            swaps[arm + '_oof'] = slot if gain > confidence[arm]['threshold'] else 0
        held[mid] = dict(stock=case['stock'], swaps=swaps,
                         paired_slots=sorted(i + 1 for i in case['gaps'] if i > 0))
    if len(held) != 256:
        raise ValueError('Unexpected exact fit complement')
    fit = dict(head=sum(y < HEAD for _, y in pairs), tail=sum(y == TAIL for _, y in pairs),
               absent=sum(y == ABSENT for _, y in pairs),
               comparable=sum(len(case['gaps']) > 1 for case, _ in pairs),
               eligible_challenger_truth=sum(y in case['gaps'] and 0 < y < HEAD for case, y in pairs))
    out.mkdir(parents=True, exist_ok=True)
    files = {
        PREDICTIONS: write_json(out / PREDICTIONS, held),
        MODEL: write_json(out / MODEL, dict(models=models, confidence=confidence, training_counts=fit,
                                          features=list(FEATURES), additional_physics_features=list(PHYSICS))),
    }
    write_json(out / SEAL, dict(status='sealed', cases=256, fit_cases=len(labels), no_validation_labels=True,
                               competition_submission=False, new_model_requests=0, input_native=native,
                               fit_ref=partition['ref'], fit_seal_sha256=partition['seal_sha256'],
                               model_request_sha256=request_sha, held_ids_sha256=ids_hash(held),
                               policy=POLICY, artifacts=files, fit_diagnostics=fit, confidence=confidence))


def score_group(rows):
    targets = [r['stock'] for r in rows if r['truth_eligible_challenger']]
    comparisons = {
        'physics_beyond_source_raw': ('source_physics_raw', 'source_raw'),
        'physics_beyond_source_oof': ('source_physics_oof', 'source_oof'),
        'oof_beyond_source_raw': ('source_oof', 'source_raw'),
        'oof_beyond_physics_raw': ('source_physics_oof', 'source_physics_raw'),
    }
    return dict(queries=len(rows), comparable_queries=sum(r['paired_slots'] > 0 for r in rows),
                correct_incumbents_at_risk=sum(r['stock'] == 1 and r['paired_slots'] > 0 for r in rows),
                eligible_true_challengers=len(targets),
                oracle_delta_mrr25=fsum(1. - reciprocal_rank(rank) for rank in targets) / len(rows),
                arms={arm: dict(summary(rows, arm, 'stock'), swaps=sum(bool(r[arm + '_swap']) for r in rows),
                                gained_correct_head=sum(r[arm] == 1 and r['stock'] != 1 for r in rows),
                                lost_correct_head=sum(r[arm] != 1 and r['stock'] == 1 for r in rows))
                      for arm in ARMS},
                contrasts={name: summary(rows, arm, base) for name, (arm, base) in comparisons.items()})


def score(inputs, out, prediction, partition):
    if any(inputs.rglob('native_head_fit_labels.json')) or any(inputs.rglob('native_head_training_labels.json')):
        raise ValueError('Independent scoring cannot mount fit or joined truth')
    path = checked(mounted(inputs, SEAL, prediction['ref'].split('/')[1]), prediction['pin'])
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['cases'] != 256 or seal['fit_cases'] != 256
            or seal['no_validation_labels'] is not True or seal['competition_submission'] is not False
            or seal['new_model_requests'] != 0 or seal['policy'] != POLICY
            or seal['held_ids_sha256'] != partition['seal']['query_ids_sha256']
            or seal['input_native']['blind']['roster_sha256'] != partition['seal']['source_roster_sha256']):
        raise ValueError('Independent scoring does not match the exact auxiliary prediction custody')
    data = json.loads(checked(path.with_name(PREDICTIONS), seal['artifacts'][PREDICTIONS]).read_bytes())
    identify = identity_function()
    labels = role_labels(inputs, partition, 'validation', identify)
    if data.keys() != labels.keys():
        raise ValueError('Held labels and sealed auxiliary predictions differ')
    rows = []
    for mid, label in labels.items():
        order, swaps, slots = (data[mid][key] for key in ('stock', 'swaps', 'paired_slots'))
        if (len(set(order)) != len(order) or len(order) > 25 or set(swaps) != set(ARMS) or swaps['stock']
                or slots != sorted(set(slots)) or any(not 2 <= slot <= min(HEAD, len(order)) for slot in slots)
                or any(slot and slot not in slots for slot in swaps.values())):
            raise ValueError(f'Unsafe sealed auxiliary candidate permutation at {mid}')
        target = identify(label['truth_smiles'])
        keys = list(map(identify, order))
        multiplicity = Counter(keys)
        if slots and any(key is None or multiplicity[key] != 1 for key in [keys[0], *(keys[s - 1] for s in slots)]):
            raise ValueError(f'Native paired slots must be unique identities at {mid}')
        stock_rank = keys.index(target) + 1 if target in keys else 0
        row = dict(molecule_id=mid, split=label['split'], source=label['source'],
                   scaffold=label['scaffold_component'], paired_slots=len(slots),
                   truth_eligible_challenger=stock_rank in slots)
        for arm in ARMS:
            slot = swaps[arm]
            row[arm] = slot if slot and stock_rank == 1 else 1 if slot and slot == stock_rank else stock_rank
            row[arm + '_swap'] = slot
        rows.append(row)
    groups = {'all': rows}
    for field in ('split', 'source'):
        for value in sorted({row[field] for row in rows}):
            groups[f'{field}/{value}'] = [row for row in rows if row[field] == value]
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
    labels = json.loads((REFS / '075-native-head-training-label-split-2026-11-29.json').read_bytes())
    roster = json.loads((REFS / '075-native-head-training-roster-2026-11-29.json').read_bytes())
    if labels['status'] != 'VERIFIED' or roster['status'] != 'VERIFIED':
        raise ValueError('Require the exact independently verified roster and role receipts')
    fitting = role == 'predict'
    expected = MAIN_SOURCE if fitting else SLUG
    if not re.fullmatch(rf'jiyujia/{expected}/[1-9]\d*', input_ref) or not re.fullmatch('[a-f0-9]{64}', input_seal):
        raise ValueError(f'Expected a version-specific {expected} reference and SHA-256 seal')
    partition = labels['partitions']['fit' if fitting else 'validation']
    blind = roster['verified']['blind']
    if partition['seal']['source_roster_sha256'] != blind['seal']['roster_sha256']:
        raise ValueError('Label partition does not refer to the exact verified blind roster')
    pins = dict(ref=input_ref, pin=input_seal)
    if fitting:
        stem = MAIN_SOURCE.removeprefix('enveda-075-').replace('-', '_')
        pins.update(stem=stem, native_dir=stem + '_native', custody='blind', blind=dict(
            ref=blind['ref'], pin=blind['seal_sha256'], scans_sha256=blind['seal']['scans_sha256'],
            roster_sha256=blind['seal']['roster_sha256'], query_sha256=blind['seal']['outputs']['test.parquet']['sha256']))
    slug = SLUG if fitting else SLUG + '-score'
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = ('ROLE_SEAL', 'SEAL', 'PREDICTIONS', 'MODEL', 'RESULT', 'ROWS', 'ARMS', 'LANES',
                 'HEAD', 'TAIL', 'ABSENT', 'FOLDS', 'THRESHOLDS', 'FEATURES', 'PHYSICS', 'POLICY')
    reused = ('ids_hash', 'role_labels', 'finite', 'read_native', 'make_case', 'target_index', 'fit_model') if fitting else (
        'ids_hash', 'role_labels')
    helpers = ('add_source_features', 'design', 'proposal', 'truth_change', 'crossfit_threshold', 'predict') if fitting else (
        'score_group', 'score')
    runtime = '\n\n'.join((
        'import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
        'from math import isfinite,fsum\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
        functions(HERE / 'native_head_listwise.py', reused),
        functions(HERE / 'npx_head_protection.py', ('summary',)) if not fitting else '',
        functions(Path(__file__), ('reciprocal_rank', *helpers)),
        f'{role}(inputs, out, {pins!r}, {partition!r})\n',
    ))
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    mounts = [input_ref, partition['ref']]
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                    competition_sources=[], dataset_sources=[common['WHEEL'] + '/1'],
                    kernel_sources=mounts, docker_image=common['IMAGE'])
    meta = out / 'kernel-metadata.json'
    meta.write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=metadata['id'], mounts=mounts, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(meta.read_bytes()).hexdigest(),
                outputs=[SEAL, MODEL, PREDICTIONS] if fitting else [RESULT, ROWS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('predict', 'score'))
    cli.add_argument('--input-ref', required=True)
    cli.add_argument('--input-seal', required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
