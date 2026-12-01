"""Transfer a fit-only Engine1 score-margin rule to the frozen E180121 terminal five."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import e180121_v80_split_acquisition as held
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-e180121-terminal-e1-head'
SEAL = 'e180121_terminal_e1_seal.json'
CHOICES = 'e180121_terminal_e1_choices.json'
GRADE = 'e180121_terminal_e1_grade.json'
ROLE_SEAL = 'native_head_partition_seal.json'
MAIN_SEAL = 'native_head_main_c41_seal.json'
MAIN_ROWS = 'native_head_main_c41_rows.json'
GPU_SEAL = 'native_head_main_e180121_gpu_seal.json'
GPU_ROWS = 'native_head_main_e180121_gpu_rows.json'
STOCK = 'af85671c958f55e789450b07962a7695bc8a8e70eb69a8dbcb62efb6222e09f6'
ARMS = ('stock', 'fit_gate', 'permuted', 'rank_at_same_actions', 'ungated')
THRESHOLDS = (0., .05, .10, .20, .40)
POLICY = (
    'The sole evidence is the exact original Engine1 score. Keep the original terminal candidate '
    'membership and swap first with at most one same-neutral-formula literal already in positions 2–5. '
    'Require both literals unique under metric identity, finite original Engine1 and terminal library '
    'signals below .825, and observed no APEX promotion. Normalize a score gap by the 90th–10th '
    'percentile span of finite Engine1 scores among that slate. Select a threshold by '
    'reciprocal-rank gain on the original 256 fit-only Main labels, with at least five fit actions '
    'and higher-threshold ties. Independently permute original Engine1 values across compatible '
    'candidate identities under the same gate, and choose the closest original rank at the exact '
    'observed gate action count. A detached grade reports aggregate truth results and a same-candidate '
    'oracle. No Engine2 or fused scores, candidate insertions, new model requests or competition submission.'
)


def identity_digest(value):
    return sha256(json.dumps(value, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def receiving_candidates(order, scores, guard, identify):
    import numpy as np

    keys = list(map(identify, order))
    if not order or not guard or keys[0] is None or keys.count(keys[0]) != 1:
        return keys, {}
    values = [scores.get(literal) for literal in order]
    usable = [float(value) for value in values if type(value) in (int, float) and isfinite(value)]
    if type(values[0]) not in (int, float) or not isfinite(values[0]) or len(usable) < 2:
        return keys, {}
    low, high = np.quantile(usable, [.1, .9])
    head_formula = formula(order[0])
    if high <= low or head_formula is None:
        return keys, {}
    candidates = {i: float((values[i] - values[0]) / (high - low))
                  for i in range(1, min(5, len(order)))
                  if keys[i] is not None and keys.count(keys[i]) == 1
                  and type(values[i]) in (int, float) and isfinite(values[i])
                  and formula(order[i]) == head_formula}
    return keys, ({0: 0., **candidates} if candidates else {})


def choice(gaps, threshold):
    if not gaps or threshold is None:
        return 0
    slot = max((i for i in gaps if i), key=lambda i: (gaps[i], -i))
    return slot if gaps[slot] > threshold else 0


def move(rank, slot):
    if slot and rank in (1, slot + 1):
        return slot + 1 if rank == 1 else 1
    return rank


def fit_threshold(pins, fit, identify):
    labels = role_labels(inputs, fit, 'fit', identify)
    archive = read_main(inputs, pins)
    observations = []
    for mid, label in labels.items():
        item = archive[mid]
        signal = item['library_similarity']
        keys, gaps = receiving_candidates(
            item['main'], {entry['smiles']: entry['engine1_score'] for entry in item['candidates']},
            type(signal) in (int, float) and isfinite(signal) and signal < .825, identify)
        target = identify(label['truth_smiles'])
        rank = keys.index(target) + 1 if target in keys else 0
        observations.append((rank, gaps))
    grid = []
    for threshold in THRESHOLDS:
        assigned = [(rank, choice(gaps, threshold)) for rank, gaps in observations]
        change = sum((1 / move(rank, slot) - 1 / rank) for rank, slot in assigned if rank)
        grid.append(dict(threshold=threshold, actions=sum(bool(slot) for _, slot in assigned),
                         delta_mrr25=change / len(assigned)))
    approved = [x for x in grid if x['actions'] >= 5 and x['delta_mrr25'] > 0]
    threshold = max(approved, key=lambda x: (x['delta_mrr25'], x['threshold']))['threshold'] if approved else None
    return dict(threshold=threshold, cases=len(observations), grid=grid,
                comparable=sum(bool(gaps) for _, gaps in observations),
                reachable_true_challengers=sum(rank > 1 and rank - 1 in gaps for rank, gaps in observations))


def permute(mid, gaps):
    if not gaps:
        return gaps
    positions = sorted(gaps)
    shift = 1 + int(sha256(f'engine1-identity:{mid}'.encode()).hexdigest()[:12], 16) % (len(positions) - 1)
    values = [gaps[i] for i in positions]
    rotated = values[shift:] + values[:shift]
    return {i: val - rotated[0] for i, val in zip(positions, rotated, strict=True)}


def blind(cfg, native, fit, target):
    import pyarrow.parquet as pq

    if any(inputs.rglob('e180121_score_only_labels.json')) or any(inputs.rglob('native_head_validation_labels.json')):
        raise ValueError('Target truth must remain detached')
    root, files = archive_manifest(inputs, cfg)
    if files['koushik_stock.csv'] != STOCK:
        raise ValueError('Terminal stock does not match the published archive')
    orders = original_slates(read_raw(root / 'koushik_stock.csv', STOCK))
    library_path = root / 'frozen_candidate_evidence.parquet'
    evidence = pq.read_table(BytesIO(read_raw(library_path, files[library_path.name])),
                             columns=['molecule_id', 'library_max']).to_pandas().groupby('molecule_id').library_max.max()
    apex_path = root / 'pc_guard_apex_provenance.json'
    apex = json.loads(read_raw(apex_path, files[apex_path.name]))
    path = file_for(inputs, target['ref'], GPU_SEAL)
    worker = json.loads(read_raw(path, target['pin']))
    engine = json.loads(read_raw(path.with_name(GPU_ROWS), target['rows']))['e180121']['engine1']
    if (worker['status'] != 'sealed' or worker['label_mounts'] or worker['labels_exported']
            or worker['artifacts'][GPU_ROWS] != target['rows'] or worker['scopes']['e180121']['query_sha256'] != cfg['query']
            or orders.keys() != engine.keys() or len(orders) != cfg['cases'] or apex['verified_both_sources'] is not True):
        raise ValueError('The isolated Engine1 archive and original terminal roster differ')
    identify = identity_function()
    fit_stats = fit_threshold(native, fit, identify)
    threshold = fit_stats['threshold']
    rows, counts = {}, Counter()
    for mid, order in sorted(orders.items()):
        original, signal = engine[mid], evidence.get(mid)
        if len(original['smiles']) != len(original['scores']) or len(set(original['smiles'])) != len(original['smiles']):
            raise ValueError('The literal order or original scores changed')
        e1_library = original['library_similarity']
        protected = (signal is None or not isfinite(signal) or signal >= .825
                     or type(e1_library) not in (int, float) or not isfinite(e1_library) or e1_library >= .825
                     or apex['observed'].get(mid) is not False)
        keys, gaps = receiving_candidates(order, dict(zip(original['smiles'], original['scores'], strict=True)),
                                          not protected, identify)
        real = choice(gaps, threshold)
        swaps = dict(stock=0, fit_gate=real, permuted=choice(permute(mid, gaps), threshold),
                     rank_at_same_actions=min(i for i in gaps if i) if real else 0, ungated=choice(gaps, 0.))
        counts['cases_with_comparable_challenger'] += bool(gaps)
        counts['observed_no_apex_weak_library'] += not protected
        counts.update({arm: bool(slot) for arm, slot in swaps.items()})
        rows[mid] = dict(identity_digests=list(map(identity_digest, keys)), compatible=sorted(i for i in gaps if i),
                         swaps=swaps)
    raw_pin = write_json(out / CHOICES, rows)
    report = dict(status='sealed', cases=len(rows), stock_sha256=STOCK, target=target, fit=fit_stats, counts=counts,
                  choices_sha256=raw_pin, target_labels_mounted=False, competition_submission=False, policy=POLICY)
    write_json(out / SEAL, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def grade(label, blind_pin):
    path = file_for(inputs, f'{OWNER}/{SLUG}/1', SEAL)
    plan = json.loads(read_raw(path, blind_pin))
    rows = json.loads(read_raw(path.with_name(CHOICES), plan['choices_sha256']))
    label_path = file_for(inputs, label['ref'], 'e180121_score_only_labels_seal.json')
    proof = json.loads(read_raw(label_path, label['seal']))
    truth = json.loads(read_raw(label_path.with_name(label['name']), label['table']))
    if (plan['status'] != 'sealed' or plan['target_labels_mounted'] or plan['stock_sha256'] != STOCK
            or plan['policy'] != POLICY or proof['status'] != 'sealed' or proof['query_sha256'] != label['query']
            or proof['label_sha256'] != label['table'] or len(rows) != plan['cases'] or rows.keys() != truth.keys()):
        raise ValueError('Detached score does not match the exact candidate and truth rosters')
    identify = identity_function()
    ranked = []
    for mid, row in rows.items():
        entry = truth[mid]
        expected = identify(entry['smiles'])
        if expected is None or json.loads(json.dumps(expected)) != entry['official_identity']:
            raise ValueError('The detached identity cannot reproduce the official metric')
        wanted = identity_digest(expected)
        order = row['identity_digests']
        rank = order.index(wanted) + 1 if wanted in order else 0
        oracle_slot = rank - 1 if rank > 1 and rank - 1 in row['compatible'] else 0
        if any(slot != 0 and slot not in row['compatible'] for slot in row['swaps'].values()):
            raise ValueError('An action moved an absent or incompatible terminal candidate')
        results = dict(row['swaps'], same_candidate_oracle=oracle_slot)
        ranked.append(dict(molecule_id=mid, stock=rank, scaffold=entry['generic_scaffold'] or 'acyclic:' + expected[0],
                           **{arm: move(rank, slot) for arm, slot in results.items() if arm != 'stock'}))
    metrics = {}
    for arm in (*ARMS, 'same_candidate_oracle'):
        stats = summary(ranked, arm, 'stock')
        for cutoff in stats['cutoffs'].values():
            cutoff.update(gained=len(cutoff['gained']), lost=len(cutoff['lost']))
        metrics[arm] = stats
    stock = metrics['stock']
    if (tuple(stock['cutoffs'][k]['count'] for k in (1, 5, 25)) != (74, 97, 106)
            or abs(stock['mrr25'] - 0.6984893813041602) > 1e-12):
        raise ValueError('The detached stock failed the independent reference parity')
    paired = summary(ranked, 'fit_gate', 'permuted')
    for cutoff in paired['cutoffs'].values():
        cutoff.update(gained=len(cutoff['gained']), lost=len(cutoff['lost']))
    result = dict(status='scored', cases=len(rows), policy=POLICY, fit=plan['fit'], counts=plan['counts'],
                  metrics=metrics, fit_gate_vs_permuted=paired, target_truth_sha256=label['table'],
                  blind_seal_sha256=blind_pin, individual_rows_exported=False, competition_submission=False)
    write_json(out / GRADE, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def build(stage, out_dir, blind_pin=None):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: globals()[name] for name in (
        'OWNER', 'SLUG', 'SEAL', 'CHOICES', 'GRADE', 'ROLE_SEAL', 'MAIN_SEAL', 'MAIN_ROWS',
        'GPU_SEAL', 'GPU_ROWS', 'STOCK', 'ARMS', 'THRESHOLDS', 'POLICY')}
    helpers = [
        functions(HERE / 'sim_pair_real_blind.py', ('checked', 'file_for')).replace(
            'def checked(', 'def read_raw('),
        functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
        getsource(identity_digest), getsource(move),
    ]
    if stage == 'blind':
        cfg = held.frozen_config()
        reference = json.loads((REFS / '075-native-head-main-listwise-2026-11-29.json').read_bytes())
        native = dict(ref=reference['native_ref'], pin=reference['native_seal_sha256'],
                      blind=reference['native_seal']['blind'],
                      rows_sha256=reference['native_seal']['artifacts'][MAIN_ROWS])
        split = json.loads((REFS / '075-native-head-training-label-split-2026-11-29.json').read_bytes())
        roster = json.loads((REFS / '075-native-head-training-roster-2026-11-29.json').read_bytes())
        exclusion = roster['verified']['blind']['seal']['isolation']['e180121']
        if split['status'] != 'VERIFIED' or exclusion['cases'] != 121 or not exclusion['official_raw_and_core']:
            raise ValueError('The fit roster did not exclude the held raw identities and scaffolds')
        fit = split['partitions']['fit']
        worker = json.loads((REFS / '075-native-head-main-e180121-t4-v2-2026-11-30.json').read_bytes())
        parity = json.loads((REFS / '075-native-head-main-e180121-blind-v2-2026-11-30.json').read_bytes())['result']
        if (worker['status'] != 'VERIFIED_GPU' or parity['gpu_seal_sha256'] != worker['aggregate_sha256']
                or (parity['exact_main512_control']['engine1'], parity['control_cases']) != (16, 16)):
            raise ValueError('The prior exact Engine1 control failed')
        target = dict(ref=worker['ref'], pin=worker['aggregate_sha256'], rows=worker['result']['artifacts'][GPU_ROWS])
        constants.update(NATIVE_FILES=held.NATIVE_FILES)
        helpers += [
            functions(HERE / 'sim_pair_real_blind.py', ('original_slates',)),
            functions(HERE / 'native_head_listwise.py', ('ids_hash', 'role_labels')),
            functions(HERE / 'native_head_main_portable.py', ('read_main',)),
            *map(getsource, (held.archive_manifest, held.split.e180_head.formula, receiving_candidates, choice,
                             fit_threshold, permute, blind)),
        ]
        mounts = [cfg['archive'], native['ref'], fit['ref'], target['ref']]
        entry = f'blind({cfg!r},{native!r},{fit!r},{target!r})'
        slug, outputs = SLUG, [SEAL, CHOICES]
    else:
        if not isinstance(blind_pin, str) or len(blind_pin) != 64:
            raise ValueError('Need the verified detached prediction seal')
        pins = held.head.source.qualification_pins()
        label = dict(ref=pins['labels_ref'], seal=pins['labels_seal'], name='e180121_score_only_labels.json',
                     table=pins['labels'], query=held.head.source.QUERY_SHA)
        helpers += [functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(grade)]
        mounts = [f'{OWNER}/{SLUG}/1', label['ref']]
        entry = f'grade({label!r},{blind_pin!r})'
        slug, outputs = SLUG + '-grade', [GRADE]
    code = '\n\n'.join((
        'import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
        'from math import isfinite,fsum\nfrom pathlib import Path\n'
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
        *helpers, entry,
    )) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=mounts, docker_image=common['IMAGE'])
    return write_package(out_dir, meta, code.encode(), dict(stage=stage, device='CPU', outputs=outputs))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out-dir', type=Path, required=True)
    cli.add_argument('--blind-pin')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
