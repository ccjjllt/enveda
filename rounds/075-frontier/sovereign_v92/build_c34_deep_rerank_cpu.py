"""Compare independent v90 scoring of the deep C34 catalogue channel."""

import argparse
import json
from pathlib import Path
import sys

from build_c34_formula_reserve_cpu import RUNNER as RESERVE_RUNNER, modify_worker
from build_c34_shortlist_trace_cpu import inject
from build_deep_attrition_cpu import REBASE, REBASE_SHA
from build_e217_paired_scan_cpu import HERE, PANEL_SOURCES, RUNNER as PAIR, SCORER_SOURCE, pick_functions
from build_negative_c34_complement_cpu import ODDS_RUNNER, native_c34_bundle
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

SLUG = 'enveda-075-wave52-c34-deep-rerank'
DEPTH = 200

RUNNER = r'''
from collections import Counter
from functools import lru_cache
from hashlib import file_digest, sha256
from tempfile import TemporaryDirectory
import torch

SOURCES = ('stock', 'formula', 'coarse_tail')
ARMS = ('c34', 'v90', 'rrf', 'matched_rrf', 'wrong_rrf')


@lru_cache(maxsize=40000)
def identity(literal):
    try:
        return official_digest_and_scaf(literal)[0]
    except (AssertionError, RuntimeError, ValueError):
        return None


def outside(literals, original):
    choices = {}
    for literal in literals:
        key = identity(literal)
        if key is not None and key not in original:
            choices.setdefault(key, literal)
    return choices


def neural_orders(choices, scores):
    values = {key: scores.get(key, np.nan) for key in choices}
    ranked = sorted((key for key in choices if np.isfinite(values[key])), key=lambda key: -values[key])
    if not ranked:
        return [], []
    c34 = {key: 1. / (10 + index) for index, key in enumerate(choices, 1)}
    fusion = {key: c34[key] + 1. / (10 + index) for index, key in enumerate(ranked, 1)}
    fused = sorted(ranked, key=fusion.__getitem__, reverse=True)
    return ranked, fused


def proposals(native, frozen, query_path, scorer):
    queries, bank = pair_queries(pd.read_parquet(query_path))
    rows = []
    for mid, item in frozen.items():
        base = item['stock']
        entry = native.get(mid, {})
        stock = entry.get('pc', [])
        reserve = entry.get('reserve_results', {})
        variants = {name: outside(reserve[name] if name != 'stock' and reserve.get('swaps') else stock, set(base))
                    for name in SOURCES}
        pool = {key: smi for choices in reversed(list(variants.values())) for key, smi in choices.items()}
        scans = queries.get(mid, [])[:6]
        real, wrong = matched(mid, scans, bank)
        views = dict(v90=[scan[-1] for scan in scans], matched_rrf=real, wrong_rrf=wrong)
        vectors = {name: dict(zip(pool, scorer.score_candidates(scan_list, list(pool.values())), strict=True))
                   if scan_list and pool else {} for name, scan_list in views.items()}
        orders = {}
        for name, choices in variants.items():
            direct, fused = neural_orders(choices, vectors['v90'])
            orders[name] = dict(c34=list(choices), v90=direct, rrf=fused,
                                matched_rrf=neural_orders(choices, vectors['matched_rrf'])[1],
                                wrong_rrf=neural_orders(choices, vectors['wrong_rrf'])[1])
        rows.append(dict(mid=mid, base=base, guarded=item['guard'], paired=len(wrong), orders=orders))
    return rows


def rr(slate, truth):
    return 1. / (slate.index(truth) + 1) if truth in slate else 0.


def grade(rows, source):
    if not rows:
        return dict(n=0)
    _, groups = np.unique([row['scaffold'] for row in rows], return_inverse=True)
    sizes = np.bincount(groups)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    den = sizes[draws].sum(axis=1)

    def metric(delta):
        counts = np.bincount(groups, weights=delta)
        return dict(delta=float(delta.mean()), ci95=np.quantile(counts[draws].sum(axis=1) / den, [.025, .975]).tolist())

    results, gain = {}, {}
    for arm in ARMS:
        slots, recovered, changes, recalls = 0, 0, [], Counter()
        for row in rows:
            base, truth = row['base'], row['truth']
            choices = row['orders'][source][arm]
            peer = row['orders'][source]['wrong_rrf' if arm == 'matched_rrf' else 'matched_rrf']
            paired = arm not in ('matched_rrf', 'wrong_rrf') or bool(peer)
            for k in (1, 5, 25, 100, DEPTH):
                recalls[k] += truth in choices[:k]
            active = bool(choices) and paired and not row['guarded'] and len(base) >= 5
            new = base[:4] + choices[:1] + base[4:24] if active else base
            slots += active
            recovered += truth not in base and truth in new
            changes.append(rr(new, truth) - rr(base, truth))
        gain[arm] = np.asarray(changes)
        results[arm] = dict(**metric(gain[arm]), insertions=slots, recovered=recovered, channel_recall=dict(recalls))
    return dict(n=len(rows), arms=results, paired_gain=metric(gain['matched_rrf'] - gain['wrong_rrf']),
                rrf_gain=metric(gain['rrf'] - gain['c34']))


archive = json.loads(checked(find_file(REBASE_MOUNT, 'deep_rebase_baseline_slates.json'), REBASE_SHA).read_bytes())[PANEL]
checkpoint = checked(find_file(V90_MOUNT, 'best_validation_model.pt'), V90_SHA)
module_dir = Path('/tmp/c34_deep_v90')
module_dir.mkdir(exist_ok=True)
for name, source in V90_MODULES.items():
    (module_dir / name).write_text(source)
sys.path.insert(0, str(module_dir))
from inference_v90 import ScorerV90
torch.set_num_threads(4)
scorer = ScorerV90(checkpoint.parent, checkpoint=checkpoint.name, device='cpu')

provenance = {}
with TemporaryDirectory(prefix='c34-deep-v90-') as folder:
    scratch = Path(folder)
    frozen, hint_path, query_path = freeze(PANEL, PANEL_MOUNT, archive, scratch)
    POP_ENV['EN_C34_FORMULA_HINTS'] = str(hint_path)
    native_path, native = c34(INPUT, scratch, scratch, query_path, AUTHORED, provenance)
    c34_pin = digest(native_path)
    rows = proposals(native, frozen, query_path, scorer)

payload = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'c34_deep_rerank_blind.json').write_bytes(payload)
print('[c34-deep-rerank] sealed', len(rows), sha256(payload).hexdigest(), flush=True)
'''

GRADE = r'''
truths = bind_e180_truth(PANEL_MOUNT, find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet'))
for row in rows:
    row['truth'], row['scaffold'] = truths[row['mid']]
subsets = dict(all=rows, absent=[row for row in rows if row['truth'] not in row['base']],
               matched=[row for row in rows if row['paired']])
report = dict(status='SCORED', competition_submission=False, panel=PANEL, depth=DEPTH, baseline_sha256=REBASE_SHA,
              blind_sha256=sha256(payload).hexdigest(), c34_sha256=c34_pin, v90_checkpoint_sha256=V90_SHA,
              inputs=provenance, blind_source=BLIND_SOURCE, results={name: {source: grade(part, source) for source in SOURCES}
                                         for name, part in subsets.items()}, elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'c34_deep_rerank_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[c34-deep-rerank] done', json.dumps(report['results']['all']), flush=True)
'''


def build(out, control, panel):
    sys.path.insert(0, str(HERE.parent / 'scorer_v92_graph'))
    from pack_terminal_eval_kaggle_v92 import RUNNER as TERMINAL, V90_SHA

    settings, helpers = native_c34_bundle(control)
    worker = settings['AUTHORED']
    modify_worker(worker)
    worker['probe_core2.py'] = inject(worker['probe_core2.py'], '\nK = 100\n', f'\nK = {DEPTH}\n')
    helpers += '\n\n' + pick_functions(EXCLUSIVE, ('candidate_identity', 'read_csv_rankings', 'resolve'))
    helpers += '\n\n' + pick_functions(PHASE6A_RUNNER, ('peak_signature', 'bind_e180_truth'))
    helpers += '\n\n' + pick_functions(RESERVE_RUNNER, ('freeze',))
    helpers += '\n\n' + pick_functions(TERMINAL, ('energy', 'pair_queries', 'matched'))
    modules = {f'{name}_v90.py': (HERE.parent / 'scorer_v90' / f'{name}_v90.py').read_text()
               for name in ('features', 'model', 'inference')}
    settings.update(HELPERS=helpers, PANEL=panel, PANEL_MOUNT=PANEL_SOURCES[panel].split('/')[1], DEPTH=DEPTH,
                    REBASE_MOUNT=REBASE.split('/')[1], REBASE_SHA=REBASE_SHA, V90_MOUNT=SCORER_SOURCE.split('/')[1],
                    V90_MODULES=modules, V90_SHA=V90_SHA, BLIND_SOURCE=None)
    preamble = ODDS_RUNNER.split('pool_identity =', 1)[0].replace('import torch\n', '')
    source = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + RUNNER + GRADE
    slug = f'{SLUG}-{panel}'
    compile(source, slug, 'exec')
    compile(helpers, 'c34_deep_rerank_helpers', 'exec')
    for name, body in worker.items():
        compile(body, name, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'qingyu1232/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=[settings[key] for key in ('ASSET', 'POPULARITY', 'FOLD', 'WHEEL')]
                + ['aryanawasthiteykik/casmi26-e180-not-in-train/2'], kernel_sources=[REBASE, SCORER_SOURCE, PANEL_SOURCES[panel]])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(source), out)


def build_grade(out, panel, blind_sha, blind_dataset):
    sys.path.insert(0, str(HERE.parent / 'scorer_v92_graph'))
    from pack_terminal_eval_kaggle_v92 import V90_SHA

    if len(blind_sha) != 64 or any(char not in '0123456789abcdef' for char in blind_sha):
        raise ValueError('Supply the full SHA-256 printed by the original Kaggle run')
    source_ref = f'qingyu1232/{SLUG}-{panel}/1'
    helpers = '\n'.join((pick_functions(PAIR, ('find_file',)), pick_functions(
        PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature', 'bind_e180_truth'))))
    settings = dict(HELPERS=helpers, PANEL=panel, PANEL_MOUNT=PANEL_SOURCES[panel].split('/')[1], DEPTH=DEPTH,
                    REBASE_SHA=REBASE_SHA, V90_SHA=V90_SHA, BLIND_SOURCE=source_ref, BLIND_SHA=blind_sha,
                    BLIND_DATASET=blind_dataset)
    header = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    preamble = ODDS_RUNNER.split('pool_identity =', 1)[0].replace('import torch\n', '')
    recovery = r'''
from collections import Counter
from hashlib import sha256

SOURCES = ('stock', 'formula', 'coarse_tail')
ARMS = ('c34', 'v90', 'rrf', 'matched_rrf', 'wrong_rrf')
payload = find_file(BLIND_DATASET.split('/')[1], 'c34_deep_rerank_blind.json').read_bytes()
if sha256(payload).hexdigest() != BLIND_SHA:
    raise ValueError('The blind output differs from the original sealed candidate orders')
rows = json.loads(payload)
expected = {'e180121': 121, 'e18096': 96}[PANEL]
if len(rows) != expected or len({row['mid'] for row in rows}) != expected:
    raise ValueError('Incorrect blind panel length or repeated molecule IDs')
c34_pin, provenance = None, {'verified_blind_sha256': BLIND_SHA, 'blind_relay': BLIND_DATASET}
'''
    code = '\n'.join((header, preamble, pick_functions(RUNNER, ('rr', 'grade')), recovery, GRADE))
    slug = f'enveda-075-wave52-c34-deep-grade-{panel}'
    compile(code, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    meta = dict(id=f'qingyu1232/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2', blind_dataset],
                kernel_sources=[PANEL_SOURCES[panel]])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--control', type=Path)
    inputs.add_argument('--blind-sha')
    parser.add_argument('--blind-dataset')
    parser.add_argument('--panel', choices=tuple(PANEL_SOURCES), required=True)
    args = parser.parse_args()
    if args.blind_sha:
        if not args.blind_dataset:
            parser.error('--blind-sha requires the private --blind-dataset relay')
        build_grade(args.out, args.panel, args.blind_sha, args.blind_dataset)
    else:
        build(args.out, args.control, args.panel)
