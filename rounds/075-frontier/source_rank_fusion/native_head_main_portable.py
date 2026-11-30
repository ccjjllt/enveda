"""Fit and score a guarded Main re-ranker using only frozen ranks and RRF scores."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path

from native_head_main_auxiliary import reciprocal_rank
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-native-head-main-portable'
ROLE_SEAL = 'native_head_partition_seal.json'
MAIN_SEAL = 'native_head_main_c41_seal.json'
MAIN_ROWS = 'native_head_main_c41_rows.json'
SEAL = 'native_head_main_portable_seal.json'
PREDICTIONS = 'native_head_main_portable_predictions.json'
MODEL = 'native_head_main_portable_model.json'
RESULT = 'native_head_main_portable_result.json'
ROWS = 'native_head_main_portable_rows.csv'
ARMS = ('stock', 'rank_oof', 'source_raw', 'source_oof')
HEAD, TAIL, ABSENT = 5, 5, 6
FOLDS = 4
THRESHOLDS = (0., .025, .05, .1, .2, .4, 1.)
LIBRARY_MAX = .825
FEATURES = ('head_bias', 'stock_reciprocal_rank', 'tail_bias', 'absent_bias', 'rrf_span_gap',
            'engine1_reciprocal_rank_gap', 'engine2_reciprocal_rank_gap')
POLICY = (
    'Use archived Main stock, exact RRF scores, and literal ranks from the two full source orders. '
    'Fit on the finite library similarity < .825 domain. Calibrate using the existing four '
    'scaffold-disjoint fit folds and maximize OOF reciprocal-rank gain with a higher-threshold tie break. '
    'A proposal exchanges the head and one of the next four uniquely identified stock candidates. '
    'The rank-only anchor uses the same eligibility, fit, and confidence calibration.'
)


def finite(value):
    return type(value) in (float, int) and isfinite(value)


def library_guard(similarity):
    if not finite(similarity):
        return 'missing'
    return 'weak' if similarity < LIBRARY_MAX else 'protected'


def portable_case(stock, engine1, engine2, rrf_scores, library_similarity, identify):
    """Represent an exact source-fused slate without Engine1 confidence or model availability."""
    import numpy as np

    if len(stock) > 25 or len(set(stock)) != len(stock) or len(rrf_scores) != len(stock):
        raise ValueError('Invalid frozen Main candidate slate')
    if not all(map(finite, rrf_scores)):
        raise ValueError('Main requires an exact finite RRF score for every stock candidate')
    ranks1 = {s: i for i, s in enumerate(engine1, 1)}
    ranks2 = {s: i for i, s in enumerate(engine2, 1)}
    if any(s not in ranks1 and s not in ranks2 for s in stock):
        raise ValueError('Frozen stock candidate does not appear in either literal source order')
    identities = list(map(identify, stock))
    count = Counter(identities)
    guard = library_guard(library_similarity)
    eligible = set()
    source = []
    if stock:
        lo, hi = np.quantile(rrf_scores, [.1, .9])
        span = hi - lo
        head = stock[0]
        head_ranks = (reciprocal_rank(ranks1.get(head)), reciprocal_rank(ranks2.get(head)))
        for i, s in enumerate(stock[:HEAD]):
            gap = float(np.clip((rrf_scores[i] - rrf_scores[0]) / span, -5., 5.)) if span > 0 else 0.
            source.append((gap, reciprocal_rank(ranks1.get(s)) - head_ranks[0],
                           reciprocal_rank(ranks2.get(s)) - head_ranks[1]))
        if guard == 'weak' and identities[0] is not None and count[identities[0]] == 1:
            eligible = {i for i, key in enumerate(identities[:HEAD]) if key is not None and count[key] == 1}
    return dict(stock=stock, identities=identities, source=source, eligible=eligible, guard=guard)


def design(case, include_source):
    import numpy as np

    x = np.zeros((ABSENT + 1, len(FEATURES) if include_source else 4))
    for i, source in enumerate(case['source']):
        x[i, :2] = (1., reciprocal_rank(i + 1))
        if include_source:
            x[i, 4:] = source
    x[TAIL, 2] = x[ABSENT, 3] = 1.
    allowed = np.zeros(ABSENT + 1, dtype=bool)
    allowed[:len(case['source'])] = True
    allowed[TAIL] = len(case['stock']) > HEAD
    allowed[ABSENT] = True
    return x, allowed


def read_main(inputs, native):
    path = checked(mounted(inputs, MAIN_SEAL, native['ref'].split('/')[1]), native['pin'])
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or (seal['cases'], seal['scans']) != (512, 988)
            or seal['labels_exported'] is not False or seal['label_mounts'] != []
            or seal['competition_submission'] is not False or seal['blind'] != native['blind']
            or seal['artifacts'][MAIN_ROWS] != native['rows_sha256']):
        raise ValueError('Main ranks and scores do not match the exact blind 512-case receipt')
    rows = json.loads(checked(path.with_name(MAIN_ROWS), native['rows_sha256']).read_bytes())
    if len(rows) != 512 or ids_hash(sorted(rows)) != native['blind']['roster_sha256']:
        raise ValueError('Main candidate rows do not cover the exact blind roster')
    return rows


def predict(inputs, out, native, partition):
    if any(inputs.rglob('native_head_validation_labels.json')) or any(inputs.rglob('native_head_training_labels.json')):
        raise ValueError('Fitting cannot mount validation or joined truth')
    identify = identity_function()
    labels = role_labels(inputs, partition, 'fit', identify)
    rows = read_main(inputs, native)
    if not labels.keys() <= rows.keys():
        raise ValueError('Fit partition does not belong to the blind Main roster')
    cases = {}
    for mid, row in rows.items():
        candidates = row['candidates']
        if [item['smiles'] for item in candidates] != row['main']:
            raise ValueError(f'RRF scores do not follow stock order at {mid}')
        for engine in ('engine1', 'engine2'):
            ranks = {s: i for i, s in enumerate(row[engine], 1)}
            if any(item[engine + '_rank'] != ranks.get(item['smiles']) for item in candidates):
                raise ValueError(f'Literal source rank disagrees with the archive at {mid}/{engine}')
        cases[mid] = portable_case(row['main'], row['engine1'], row['engine2'],
                                   [item['rrf_score'] for item in candidates], row['library_similarity'], identify)
    pairs = [(cases[mid], target_index(cases[mid], identify(label['truth_smiles'])))
             for mid, label in labels.items() if cases[mid]['guard'] == 'weak']
    groups = [label['scaffold_component'] for mid, label in labels.items() if cases[mid]['guard'] == 'weak']
    models, confidence = {}, {}
    for arm, include_source in (('rank', False), ('source', True)):
        models[arm] = fit_model(pairs, include_source)
        confidence[arm] = (crossfit_threshold(pairs, groups, include_source) if len(set(groups)) >= FOLDS
                           else dict(threshold=1., fit_queries=len(pairs), status='insufficient_fit_scaffolds'))
    held = {}
    for mid, case in sorted(cases.items()):
        if mid in labels:
            continue
        rank_slot, rank_gain = proposal(case, models['rank'], False)
        source_slot, source_gain = proposal(case, models['source'], True)
        swaps = dict(stock=0, source_raw=source_slot,
                     source_oof=source_slot if source_gain > confidence['source']['threshold'] else 0,
                     rank_oof=rank_slot if rank_gain > confidence['rank']['threshold'] else 0)
        held[mid] = dict(stock=case['stock'], guard=case['guard'], swaps=swaps,
                         eligible_slots=sorted(i + 1 for i in case['eligible'] if i > 0))
    if len(held) != 256:
        raise ValueError('Fit complement does not have the expected 256 held cases')
    counts = dict(library_guard=dict(Counter(cases[mid]['guard'] for mid in labels)),
                  comparable=sum(len(case['eligible']) > 1 for case, _ in pairs),
                  eligible_challenger_truth=sum(0 < y < HEAD and y in case['eligible'] for case, y in pairs),
                  incumbent_truth=sum(y == 0 and len(case['eligible']) > 1 for case, y in pairs),
                  fit_scaffolds=len(set(groups)))
    out.mkdir(parents=True, exist_ok=True)
    artifacts = {
        PREDICTIONS: write_json(out / PREDICTIONS, held),
        MODEL: write_json(out / MODEL, dict(models=models, confidence=confidence, fit_diagnostics=counts,
                                          features=dict(rank=list(FEATURES[:4]), source=list(FEATURES)),
                                          library_max_exclusive=LIBRARY_MAX)),
    }
    write_json(out / SEAL, dict(status='sealed', cases=256, fit_cases=len(labels), no_validation_labels=True,
                               competition_submission=False, new_model_requests=0, input_native=native,
                               fit_ref=partition['ref'], fit_seal_sha256=partition['seal_sha256'],
                               held_ids_sha256=ids_hash(held), policy=POLICY, artifacts=artifacts,
                               fit_diagnostics=counts, confidence=confidence))


def score_group(rows):
    targets = [r['stock'] for r in rows if r['truth_eligible_challenger']]
    return dict(queries=len(rows), library_guard=dict(Counter(r['guard'] for r in rows)),
                comparable_queries=sum(r['eligible_slots'] > 0 for r in rows),
                correct_incumbents_at_risk=sum(r['stock'] == 1 and r['eligible_slots'] > 0 for r in rows),
                eligible_true_challengers=len(targets),
                oracle_delta_mrr25=fsum(1. - reciprocal_rank(rank) for rank in targets) / len(rows),
                arms={arm: dict(summary(rows, arm, 'stock'), swaps=sum(bool(r[arm + '_swap']) for r in rows),
                                gained_correct_head=sum(r[arm] == 1 and r['stock'] != 1 for r in rows),
                                lost_correct_head=sum(r[arm] != 1 and r['stock'] == 1 for r in rows)) for arm in ARMS},
                source_beyond_rank_oof=summary(rows, 'source_oof', 'rank_oof'))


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
        raise ValueError('Predictions do not belong to the exact independent validation partition')
    data = json.loads(checked(path.with_name(PREDICTIONS), seal['artifacts'][PREDICTIONS]).read_bytes())
    identify = identity_function()
    labels = role_labels(inputs, partition, 'validation', identify)
    if data.keys() != labels.keys():
        raise ValueError('Held labels and sealed predictions differ')
    rows = []
    for mid, label in labels.items():
        order, guard, swaps, slots = (data[mid][key] for key in ('stock', 'guard', 'swaps', 'eligible_slots'))
        if (len(set(order)) != len(order) or len(order) > 25 or set(swaps) != set(ARMS) or swaps['stock']
                or guard not in ('weak', 'missing', 'protected') or (slots and guard != 'weak')
                or slots != sorted(set(slots)) or any(not 2 <= slot <= min(HEAD, len(order)) for slot in slots)
                or any(slot and slot not in slots for slot in swaps.values())
                or swaps['source_oof'] not in (0, swaps['source_raw'])):
            raise ValueError(f'Invalid sealed stock permutation at {mid}')
        keys = list(map(identify, order))
        counts = Counter(keys)
        if slots and any(key is None or counts[key] != 1 for key in [keys[0], *(keys[s - 1] for s in slots)]):
            raise ValueError(f'Swap identities must be unique in the frozen stock at {mid}')
        target = identify(label['truth_smiles'])
        stock_rank = keys.index(target) + 1 if target in keys else 0
        row = dict(molecule_id=mid, split=label['split'], source=label['source'],
                   scaffold=label['scaffold_component'], guard=guard, eligible_slots=len(slots),
                   truth_eligible_challenger=stock_rank in slots)
        for arm in ARMS:
            slot = swaps[arm]
            row[arm] = slot if slot and stock_rank == 1 else 1 if slot and slot == stock_rank else stock_rank
            row[arm + '_swap'] = slot
        rows.append(row)
    groups = {'all': rows}
    for fields in (('split',), ('source',), ('guard',), ('guard', 'source')):
        for row in rows:
            group = '/'.join(value for field in fields for value in (field, row[field]))
            groups.setdefault(group, []).append(row)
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
    if roles['status'] != 'VERIFIED':
        raise ValueError('Exact independently verified role receipts are required')
    fitting = role == 'predict'
    partition = roles['partitions']['fit' if fitting else 'validation']
    native_seal = reference['native_seal']
    if partition['ref'] != 'jiyujia/enveda-075-native-head-labels-' + ('fit/1' if fitting else 'validation/1'):
        raise ValueError('Expected immutable fit and validation partitions at version 1')
    if partition['seal']['source_roster_sha256'] != native_seal['blind']['roster_sha256']:
        raise ValueError('Label partition does not refer to the exact Main blind roster')
    if fitting and ((input_ref, input_seal) != (reference['native_ref'], reference['native_seal_sha256'])
                    or input_ref != 'jiyujia/enveda-075-native-head-main-c41/1'):
        raise ValueError('Require the exact sealed Main source version 1')
    if not fitting and (input_ref != f'jiyujia/{SLUG}/1' or not re.fullmatch('[a-f0-9]{64}', input_seal)):
        raise ValueError('Require the exact portable prediction version 1 and its seal hash')
    pins = dict(ref=input_ref, pin=input_seal)
    if fitting:
        pins.update(blind=native_seal['blind'], rows_sha256=native_seal['artifacts'][MAIN_ROWS])
    slug = SLUG if fitting else SLUG + '-score'
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = ('ROLE_SEAL', 'MAIN_SEAL', 'MAIN_ROWS', 'SEAL', 'PREDICTIONS', 'MODEL', 'RESULT', 'ROWS',
                 'ARMS', 'HEAD', 'TAIL', 'ABSENT', 'FOLDS', 'THRESHOLDS', 'LIBRARY_MAX', 'FEATURES', 'POLICY')
    listwise = HERE / 'native_head_listwise.py'
    auxiliary = HERE / 'native_head_main_auxiliary.py'
    rank_helpers = functions(auxiliary, ('reciprocal_rank',))
    if fitting:
        rank_helpers += '\n\n' + functions(listwise, ('target_index', 'fit_model'))
        rank_helpers += '\n\n' + functions(auxiliary, ('proposal', 'truth_change', 'crossfit_threshold'))
        rank_helpers = rank_helpers.replace("case['gaps']", "case['eligible']").replace('physics', 'include_source')
    helpers = ('finite', 'library_guard', 'portable_case', 'design', 'read_main', 'predict') if fitting else (
        'score_group', 'score')
    runtime = '\n\n'.join((
        'import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
        'from math import isfinite,fsum\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
        functions(listwise, ('ids_hash', 'role_labels')),
        functions(HERE / 'npx_head_protection.py', ('summary',)) if not fitting else '',
        rank_helpers,
        functions(Path(__file__), helpers),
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
