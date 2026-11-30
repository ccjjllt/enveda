"""Compare complete C41 and terminal candidate orders on protected prospective RIKEN64."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

import e18096_v80_c41_physical_head as acquisition
import pc_guard_blind_score as archived
import riken64_msg_truth_proof as truth
import riken_msg_prospective_v80_archive as prospective
import riken_pc_dual_margin_replay as dual
import riken_v80_ft_terminal_transfer as terminal
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from riken64_msg_onslate import identity_digest
from riken_c45_terminal_witness import V80


HERE = Path(__file__).resolve().parent
OWNER = 'zhuating'
SLUG = 'enveda-075-riken64-v80-c41-route-choice'
SEAL = 'riken64_v80_c41_route_choice_seal.json'
ORDERS = 'riken64_v80_c41_route_choice_orders.json'
RESULT = 'riken64_v80_c41_route_choice_score.json'
MODIFIED = ('c41_shared', 'c41_restore', 'misassigned_shared', 'misassigned_restore')
ARMS = ('stock', 'raw_c41', *MODIFIED)
MODELS = ('ice', 'gl')
POLICY = (
    'Use the exact prospective scaffold-separated source-masked RIKEN64 protonated v80 archive. '
    'Raw C41 is a diagnostic in its archived order. To arbitrate two routes, first preserve strong library, '
    'unobserved or promoted APEX and incomplete stages. Require both physical lanes to replay the ordered '
    'measured spectra exactly. In the union of both top-five cutoffs, both heads and at least two candidates '
    'per route must be covered by both models with at least four joint scores. The C41 head must be in '
    'each model top two and beat the terminal head by more than five percent of each score range. The models '
    'must agree on a majority of all non-tied jointly covered comparisons, and each must support a majority '
    'of opposed route comparisons shared by both head windows. Restore the entire C41 list before stock '
    'tail fill in one arm and reorder only shared terminal slots in another. Preserve terminal width. '
    'Rotate intact score pairs among the fixed covered identities for both matched controls. No labels '
    'in blind replay and no additional model requests or competition submission.'
)


def archive_mounted(slug, name):
    path, = [p for p in inputs.rglob(name) if slug in p.parts]
    return path


def load_routes(config):
    stock, _, _, protection, stock_pin = frozen_stock(config)
    archive = archive_mounted(config['archive_ref'].split('/')[1], ARCHIVE_SEAL).parent
    gpu = json.loads(payload(archive / ARCHIVE, config['gpu_pin']))
    c41 = json.loads(payload(archive / 'e004_candidate_inputs.json', gpu['hashes']['e004_candidate_inputs.json']))['pubchem']
    if stock.keys() != c41.keys() or len(stock) != CASES:
        raise ValueError('The exact original C41 candidates must cover the native roster')
    return stock, protection, stock_pin, c41, archive, gpu['hashes']


def normalized_orders(stock, c41, identify):
    terminal_order = list(map(identify, stock))
    if (not 1 <= len(terminal_order) <= 25 or None in terminal_order
            or len(terminal_order) != len(set(terminal_order))):
        raise ValueError('The native stock metric identities are invalid')
    c41_order = list(dict.fromkeys(key for s in c41 if (key := identify(s)) is not None))
    if len(c41_order) > 25:
        raise ValueError('Archived C41 exceeds original branch budget')
    return terminal_order, c41_order


def head_scores(stock, c41, lane_scores, identify):
    # Both original literal branches must agree if the archive scored multiple spellings of one identity.
    keys = {identify(s) for s in stock[:5] + c41[:5]}
    covered = {}
    for literal in sorted(lane_scores[0].keys() & lane_scores[1].keys()):
        key = identify(literal)
        if key not in keys or key is None:
            continue
        pair = tuple(lane[literal] for lane in lane_scores)
        if key in covered and covered[key] != pair:
            covered[key] = None
        elif key not in covered:
            covered[key] = pair
    return {key: pair for key, pair in covered.items() if pair is not None}


def choose(stock, c41, scores):
    if not c41 or stock[0] == c41[0]:
        return 'same_or_missing_head'
    if (len(scores) < 4 or any(head not in scores for head in (stock[0], c41[0]))
            or min(sum(key in scores for key in slate[:5]) for slate in (stock, c41)) < 2):
        return 'incomplete_joint_head_scores'
    for lane in range(2):
        values = [pair[lane] for pair in scores.values()]
        span = max(values) - min(values)
        chosen = scores[c41[0]][lane]
        if (not span or chosen - scores[stock[0]][lane] <= .05 * span
                or sum(v > chosen for v in values) > 1):
            return 'head_margin_or_support'
    directions = [(scores[left][0] - scores[right][0], scores[left][1] - scores[right][1])
                  for left, right in combinations(scores, 2)]
    signs = [a * b > 0 for a, b in directions if a and b]
    if 2 * sum(signs) <= len(signs):
        return 'model_pair_disagreement'
    old = {key: i for i, key in enumerate(stock[:5])}
    shared = [key for key in c41[:5] if key in old and key in scores]
    opposed = [(left, right) for left, right in combinations(shared, 2) if old[left] > old[right]]
    if not opposed or any(2 * sum(scores[a][lane] > scores[b][lane] for a, b in opposed) <= len(opposed)
                          for lane in range(2)):
        return 'no_opposed_shared_support'
    return 'selected'


def candidates(stock, c41):
    old = set(stock)
    shared = iter(key for key in c41 if key in old)
    selected = set(c41)
    return ([next(shared) if key in selected else key for key in stock],
            list(dict.fromkeys([*c41, *stock]))[:len(stock)])


def freeze(config):
    verify_runtime()
    if any(inputs.rglob('prospective_score_labels.json')) or any(inputs.rglob('train.parquet')):
        raise ValueError('The blind replay must exclude labels and official training rows')
    stock, routes, stock_pin, c41, archive, pins = load_routes(config)
    bridge_path = archive_mounted(config['bridge_ref'].split('/')[1], 'acquisition_bridge_seal.json')
    bridge = json.loads(payload(bridge_path, config['bridge_pin']))
    scans = bridge_scans(bridge_path, bridge)
    if (scans.keys() != stock.keys() or sum(map(len, scans.values())) != SCANS
            or bridge['output_sha256']['test.parquet'] != config['query_pin']):
        raise ValueError('The scoring archive and exact source bridge differ')
    lanes = [read_lane(archive, model, stock) for model in MODELS]
    if any(pins.get(path) != pin for _, _, lane in lanes for path, pin in lane['hashes'].items()):
        raise ValueError('A native lane differs from the original sealed archive')

    identify = identity_function()
    reason_counts, actions, orders = Counter(), Counter(), {}
    for mid in sorted(stock):
        old, early = normalized_orders(stock[mid], c41[mid]['pc'], identify)
        assignment = c41[mid]['pc']
        measured = [row for _, row in scans[mid]]
        scores = {}
        eligible = routes[mid]['eligible']
        exact = bool(measured) and all(lane[0].get(mid, {}).get('spectra') == measured for lane in lanes)
        if eligible and exact:
            scores = head_scores(stock[mid], assignment, tuple(lane[1].get(mid, {}) for lane in lanes), identify)
        keys = sorted(scores)
        rotated = {key: scores[keys[(i + 1) % len(keys)]] for i, key in enumerate(keys)}
        reason = 'protected' if not eligible else 'different_measured_requests' if not exact else None
        authentic, control = reason or choose(old, early, scores), reason or choose(old, early, rotated)
        shared, restored = candidates(old, early)
        arms = (old, early, shared if authentic == 'selected' else old, restored if authentic == 'selected' else old,
                shared if control == 'selected' else old, restored if control == 'selected' else old)
        orders[mid] = dict(arms={arm: list(map(identity_digest, slate)) for arm, slate in zip(ARMS, arms, strict=True)},
                           same_scans=exact, eligible=eligible, jointly_scored=len(scores),
                           authentic=authentic, control=control)
        reason_counts[authentic] += 1
        actions.update(arm for arm, slate in zip(ARMS, arms, strict=True) if slate != old)
    orders_pin = dump(out / ORDERS, orders)
    report = dict(status='sealed', policy=POLICY, config=config, stock_sha256=stock_pin, orders_sha256=orders_pin,
                  cases=CASES, scans=SCANS, counts=dict(reason_counts), actions=dict(actions),
                  exact_physical_requests=sum(row['same_scans'] for row in orders.values()),
                  no_labels=True, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(report, seal_sha256=dump(out / SEAL, report)), allow_nan=False), flush=True)


def score(config, grade_config, blind_pin):
    verify_runtime()
    path = archive_mounted(BLIND_REF.split('/')[1], SEAL)
    seal = json.loads(payload(path, blind_pin))
    if ((seal['status'], seal['policy'], seal['config'], seal['no_labels'], seal['new_model_requests'],
         seal['competition_submission'], seal['cases'], seal['scans']) !=
            ('sealed', POLICY, config, True, 0, False, CASES, SCANS)):
        raise ValueError('The independently sealed blind policy differs')
    plan = json.loads(payload(path.with_name(ORDERS), seal['orders_sha256']))
    stock, routes, stock_pin, c41, _, _ = load_routes(config)
    truth_rows, truth_pin = recover_source(inputs, read_bridge(inputs))
    if (truth_pin != grade_config['truth_pin'] or stock_pin != seal['stock_sha256']
            or stock.keys() != plan.keys() or {row['molecule_id'] for row in truth_rows} != plan.keys()):
        raise ValueError('The independent truth or stock archive does not reproduce the blind roster')
    identify, rows = identity_function(), []
    for label in truth_rows:
        mid = label['molecule_id']
        answer = identity_digest(identify(label['truth_smiles']))
        row, record = dict(molecule_id=mid, scaffold=label['scaffold_component']), plan[mid]
        terminal_keys, c41_keys = normalized_orders(stock[mid], c41[mid]['pc'], identify)
        shared, restored = candidates(terminal_keys, c41_keys)
        left = record['authentic'] == 'selected'
        right = record['control'] == 'selected'
        expected = (terminal_keys, c41_keys, shared if left else terminal_keys, restored if left else terminal_keys,
                    shared if right else terminal_keys, restored if right else terminal_keys)
        if (record['eligible'] != routes[mid]['eligible'] or (left or right) and not (record['eligible'] and record['same_scans'])
                or set(record['arms']) != set(ARMS)):
            raise ValueError('Protection or roster changed in the sealed decisions')
        for arm, slate in zip(ARMS, expected, strict=True):
            keys = list(map(identity_digest, slate))
            if record['arms'][arm] != keys or arm in MODIFIED and len(keys) != len(terminal_keys):
                raise ValueError('The archive ranks, fixed intervention budget or identity order changed')
            row[arm] = keys.index(answer) + 1 if answer in keys else 0
        rows.append(row)

    def assess(arm, anchor):
        report = summary(rows, arm, anchor)
        for cut in report['cutoffs'].values():
            cut.update(gained=len(cut['gained']), lost=len(cut['lost']))
        return report

    result = {arm: assess(arm, 'stock') for arm in ARMS}
    baseline = result['stock']
    if (abs(baseline['mrr25'] - grade_config['stock']['mrr25']) > 1e-12
            or [v['count'] for v in baseline['cutoffs'].values()] != grade_config['stock']['cutoffs']):
        raise ValueError('Could not reproduce the original independently scored stock endpoints')
    report = dict(status='scored', policy=POLICY, cases=CASES, scans=SCANS, stock_rank_parity=len(rows),
                  blind_seal_sha256=blind_pin, roster_truth_sha256=truth_pin, metrics=result,
                  paired=dict(real_restore_vs_control=assess('c41_restore', 'misassigned_restore'),
                              real_shared_vs_control=assess('c41_shared', 'misassigned_shared'),
                              restore_vs_shared=assess('c41_restore', 'c41_shared')),
                  no_individual_rows=True, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(report, result_sha256=dump(out / RESULT, report)), allow_nan=False), flush=True)


def build(stage, out, blind_pin=None):
    bridge = prospective.verified_bridge()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    archive = json.loads((prospective.REFS / '075-msg-prospective-riken-v80-source-held-2026-11-30.json').read_bytes())
    original = archive['result']
    if ((archive['status'], archive['kaggle_status'], archive['ref'], archive['competition_submission']) !=
            ('VERIFIED_ARCHIVE', 'COMPLETE', f'{OWNER}/{prospective.ARCHIVE_SLUG}/1', False)
            or (original['cases'], original['scans'], original['query_sha256'], original['bridge_sha256']) !=
            (prospective.CASE_LIMIT, prospective.SCANS, bridge['output_sha256']['test.parquet'], prospective.BRIDGE_PIN)):
        raise ValueError('The exact prospective RIKEN archive is unavailable')
    config = dict(archive_ref=archive['ref'], archive_pin=archive['aggregate_sha256'], gpu_pin=original['gpu_archive_sha256'],
                  bridge_ref=prospective.BRIDGE_REF, bridge_pin=prospective.BRIDGE_PIN, query_pin=original['query_sha256'])
    mounts = [config['archive_ref'], config['bridge_ref']]
    fixed = {name: globals()[name] for name in ('POLICY', 'ARMS', 'MODIFIED', 'MODELS', 'SEAL', 'ORDERS', 'RESULT', 'V80')}
    fixed.update(CASES=prospective.CASE_LIMIT, SCANS=prospective.SCANS, ARCHIVE=archived.ARCHIVE,
                 ARCHIVE_SEAL=archived.BLIND_SEAL, STOCK=archived.STOCK, PRE=archived.PRE_APEX, POST=archived.POST_APEX,
                 APEX=archived.APEX, ACTIONS=archived.ACTIONS, LIBRARY=archived.LIBRARY, BLIND_REF=f'{OWNER}/{SLUG}/1')
    prelude = ('import csv,json,math,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
               'from itertools import combinations\nfrom math import isfinite\nfrom pathlib import Path\n'
               'import pyarrow.parquet as pq\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    loader = functions(HERE / 'npx_head_protection.py', ('payload', 'rankings', 'dump', 'summary'))
    stock = getsource(terminal.frozen_stock).replace('path = mounted(', 'path = archive_mounted(')
    pieces = (loader, getsource(archive_mounted), stock, *map(getsource, (load_routes, normalized_orders, identity_digest, candidates)))
    competitions = []
    if stage == 'blind':
        pieces += (functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                   functions(HERE.parent / 'library_support/harmonized_msg_peaks.py', ('verify_runtime',)),
                   functions(HERE / 'native_head_training_roster.py', ('digest',)),
                   *map(getsource, (acquisition.payload_file, acquisition.bridge_scans, dual.read_lane, head_scores, choose, freeze)))
        prefix = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP']))
        slug, outputs, launch = SLUG, [SEAL, ORDERS], f'freeze({config!r})'
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Use the sealed exact blind SHA-256')
        source = json.loads((prospective.REFS / '075-riken64-msg-truth-source-v2-2026-11-30.json').read_bytes())
        baseline = json.loads((prospective.REFS / '075-riken64-msg-onslate-source-grade-2026-11-30.json').read_bytes())
        if (source['status'] != 'VERIFIED_PROOF' or source['kaggle_status'] != 'COMPLETE'
                or baseline['status'] != 'VERIFIED' or baseline['kaggle_status'] != 'COMPLETE'
                or source['result']['roster_truth_sha256'] != baseline['result']['truth_proof']['roster_truth_sha256']
                or source['result']['bridge_sha256'] != config['bridge_pin']):
            raise ValueError('Use the independently proven same-roster official truth commitment')
        with TemporaryDirectory() as temporary:
            package = Path(temporary) / 'source'
            previous = truth.build('source', package, version=2)
            if any(source[key] != previous[key] for key in ('ref', 'runtime_sha256', 'metadata_sha256')):
                raise ValueError('The detached RIKEN source recovery runtime changed')
            prefix, invocation = (package / 'run.py').read_text().rsplit('\nprove(', 1)
            if not invocation.startswith("out, 'source',"):
                raise ValueError('Unexpected detached source recovery entrypoint')
            competitions = json.loads((package / 'kernel-metadata.json').read_bytes())['competition_sources']
        prefix += '\nimport csv,math\nfrom io import BytesIO,StringIO'
        stock_metrics = baseline['result']['metrics']['stock']
        grade_config = dict(truth_pin=source['result']['roster_truth_sha256'], stock=dict(
            mrr25=stock_metrics['mrr25'], cutoffs=[row['count'] for row in stock_metrics['cutoffs'].values()]))
        pieces += (getsource(score),)
        mounts.append(fixed['BLIND_REF'])
        slug, outputs, launch = SLUG + '-score', [RESULT], f'score({config!r}, {grade_config!r}, {blind_pin!r})'
    declarations = '\n'.join(f'{name}={value!r}' for name, value in fixed.items())
    code = '\n\n'.join((prefix, declarations, *pieces, launch)) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competitions,
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
