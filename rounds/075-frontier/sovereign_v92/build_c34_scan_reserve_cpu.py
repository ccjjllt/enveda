"""Test separate acquisition-condition nominations at the original C34 first-pass budget."""

import argparse
import json
from pathlib import Path

from build_c34_formula_reserve_cpu import RESERVE, RUNNER as FORMULA
from build_c34_shortlist_trace_cpu import SLUG as TRACE_SLUG, inject
from build_deep_attrition_cpu import REBASE, REBASE_SHA
from build_e217_paired_scan_cpu import PANEL_SOURCES, pick_functions
from build_negative_c34_complement_cpu import ODDS_RUNNER, native_c34_bundle
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

SLUG = 'enveda-075-wave54-c34-scan-reserve'
TRACE = f'qingyu1232/{TRACE_SLUG}/2'

BRANCHES = r'''
from itertools import zip_longest


def scan_logits(items, predictions):
    groups = {}
    for item, prediction in zip(items, predictions, strict=True):
        ce = int(round(item['ce'] / 5.)) if item['ce_known'] else None
        condition = (item['mode'], item['adduct_ix'], ce)
        groups.setdefault(condition, []).append(prediction)
    branches = [np.mean(values, axis=0) for values in groups.values()]
    return np.asarray(branches[:6], dtype=np.float32)


def equal_budget(E, branches, base, protected, sc1, valid, smis, pop, z, indices, scores):
    if len(branches) < 2:
        return dict(swaps=0, scan=[], coarse_tail=[])
    before = set(map(int, base))
    available = np.asarray([int(i) for i in np.flatnonzero(valid) if i not in before], dtype=np.int64)
    by_score = lambda i: (-sc1[i], i)
    removable = sorted(before - protected, key=by_score, reverse=True)
    reserve = min(len(base) // 5, len(removable), len(available))
    if not reserve:
        return dict(swaps=0, scan=[], coarse_tail=[])
    branch_scores = (E @ branches[:, _W['sel_e']].T)[available]
    by_branch = [available[np.argsort(-branch, kind='stable')[:reserve]] for branch in branch_scores.T]
    interleaved = dict.fromkeys(int(i) for row in zip_longest(*by_branch) for i in row if i is not None)
    scan = list(interleaved)[:reserve]
    tail = sorted(available.tolist(), key=by_score)[:reserve]
    if len(scan) != len(tail) or len(scan) != reserve:
        raise ValueError('Original and ablation arms must use the same first-pass budget')
    kept = before - set(removable[:reserve])
    cache = dict(zip(indices, scores, strict=True))
    new = {arm: list_at_budget(sorted(kept | set(nominees)), cache, smis, pop, z)
           for arm, nominees in (('scan', scan), ('coarse_tail', tail))}
    return dict(swaps=reserve, **new)
'''

RUNNER = r'''
from collections import Counter
from hashlib import file_digest, sha256
from tempfile import TemporaryDirectory

ARMS = ('stock_c34', 'scan', 'coarse_tail')


def create_query_table(scratch):
    query_tables, roster = [], {}
    for panel, mount in PANEL_MOUNTS.items():
        frame = pd.read_parquet(find_file(mount, 'effective_query_spectra.parquet'))
        archive = BASELINES[panel]
        frame['molecule_id'] = frame['molecule_id'].astype(str)
        if set(frame.molecule_id) != archive.keys() or set(frame.molecule_id) & roster.keys():
            raise ValueError('The registered spectra and candidate roster differ')
        query_tables.append(frame)
        for mid, record in archive.items():
            maximum = record['meta']['library_max']
            guard = bool(record['meta']['apex_hit'] or maximum is None or maximum >= .825)
            roster[mid] = dict(panel=panel, stock=record['slates']['vtchk_v90s2_e1'], protected=guard)
    query = pd.concat(query_tables, ignore_index=True)
    if len(roster) != 217 or not query.spectrum_id.is_unique:
        raise ValueError('Expected 217 unique measured structures')
    path = scratch / 'queries.parquet'
    query.to_parquet(path, index=False)
    return roster, path


def grade(rows):
    if not rows:
        return dict(n=0)
    _, groups = np.unique([row['scaffold'] for row in rows], return_inverse=True)
    sizes = np.bincount(groups)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    denominator = sizes[draws].sum(axis=1)
    results = {}
    for arm in ARMS:
        matches = [row['arms'][arm]['rank'] for row in rows]
        delta = np.asarray([row['arms'][arm]['delta'] for row in rows])
        totals = np.bincount(groups, weights=delta)
        results[arm] = dict(recall={str(k): sum(0 < r <= k for r in matches) for k in (1, 5, 25, 100)},
                            delta=float(delta.mean()), ci95=np.quantile(totals[draws].sum(axis=1) / denominator, [.025, .975]).tolist(),
                            recovered=sum(row['arms'][arm]['recovered'] for row in rows))
    return dict(n=len(rows), modified=sum(bool(row['reserve']) for row in rows), arms=results)


path = find_file(REBASE_MOUNT, 'deep_rebase_baseline_slates.json')
BASELINES = json.loads(checked(path, REBASE_SHA).read_bytes())
provenance = {}
with TemporaryDirectory(prefix='c34-scan-reserve-') as directory:
    scratch = Path(directory)
    roster, query_path = create_query_table(scratch)
    native_path, native = c34(INPUT, scratch, scratch, query_path, AUTHORED, provenance)
    seal = digest(native_path)
    print('[c34-scan-reserve] sealed', len(native), seal, flush=True)

trace = json.loads(checked(find_file(TRACE_MOUNT, 'c34_shortlist_trace_report.json'), TRACE_SHA).read_bytes())
initial_misses = {r['mid'] for r in trace['rows'] if r['stage'] == 'pass1_or_popularity_cut'}
truth_file = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truths = {panel: bind_e180_truth(mount, truth_file) for panel, mount in PANEL_MOUNTS.items()}
rows = []
for mid, record in roster.items():
    truth, scaffold = truths[record['panel']][mid]
    entry, stock = native.get(mid, {}), record['stock']
    stock_rank = rank(stock, truth)
    source = entry.get('pc', [])
    reserved = entry.get('reserve_results', {})
    choices = {arm: digests(reserved[arm] if arm != 'stock_c34' and reserved.get('swaps') else source, set(stock))
               for arm in ARMS}
    results = {}
    for arm, outside in choices.items():
        active = outside and not record['protected'] and len(stock) >= 5
        new = stock[:4] + outside[:1] + stock[4:24] if active else stock
        after = rank(new, truth)
        results[arm] = dict(rank=rank(outside, truth), delta=reciprocal(after)-reciprocal(stock_rank),
                            recovered=bool(after and not stock_rank))
    rows.append(dict(mid=mid, panel=record['panel'], scaffold=scaffold, reserve=reserved.get('swaps', 0),
                     initial_rank=stock_rank, arms=results))

subsets = {'all': rows, 'stock_absent': [r for r in rows if not r['initial_rank']],
           'initial_cut_misses': [r for r in rows if r['mid'] in initial_misses]}
subsets.update({panel: [r for r in rows if r['panel'] == panel] for panel in PANEL_MOUNTS})
report = dict(status='SCORED', competition_submission=False, prediction_sha256=seal, baseline_sha256=REBASE_SHA,
              trace_sha256=TRACE_SHA, inputs=provenance, slices={key: grade(part) for key, part in subsets.items()},
              elapsed_s=round(time.monotonic()-START, 3))
(OUT / 'c34_scan_reserve_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('[c34-scan-reserve] done', json.dumps(report['slices']), flush=True)
'''


def modify_worker(code):
    core, patch = code['probe_core2.py'].split('\n# ---- v17 patch:', 1)
    core = inject(core, '        return None\n    zs, _', '        return None, None\n    zs, _')
    original = '    return (1.5 * 0.5 * (zs.mean(0) + zm.mean(0))).astype(np.float32)'
    core = inject(core, original, original + ', scan_logits(items_s, zs)')
    patch = inject(patch, '    mid, target, z = task', '    mid, target, z, branches = task')
    patch = inject(patch, '    if use_pop and _POP_UNION > 0:\n',
                   '    protected = set()\n    if use_pop and _POP_UNION > 0:\n')
    original = '        top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])'
    patch = inject(patch, original,
                   '        pop_slots = np.argpartition(-pp, ku - 1)[:ku]\n'
                   '        protected = set(map(int, pop_slots))\n'
                   '        top1 = np.union1d(top1, pop_slots)')
    anchor = "    diag['top_pop'] = float(out_p[0]) if out_p else 0.0\n"
    patch = inject(patch, anchor, anchor + "    diag['reserve_results'] = equal_budget(\n"
                   '        E, branches, top1, protected, sc1, ok, smis, pop, z, idx, fz)\n')
    code['probe_core2.py'] = core + '\n# ---- v17 patch:' + patch + '\n' + pick_functions(RESERVE, ('list_at_budget',)) + BRANCHES
    runner = code['pc_runner.py']
    runner = inject(runner, '            z = pc.molecule_logits(bank, spectra)',
                    '            z, branches = pc.molecule_logits(bank, spectra)')
    runner = inject(runner, '        tasks.append((mid, target, z))', '        tasks.append((mid, target, z, branches))')
    anchor = "promotion_evidence=d.get('promotion_evidence', {}), **extra[mid])"
    code['pc_runner.py'] = inject(runner, anchor, "promotion_evidence=d.get('promotion_evidence', {}), "
                                  "reserve_results=d.get('reserve_results', {}), **extra[mid])")


def build(out, control, trace):
    settings, helpers = native_c34_bundle(control)
    modify_worker(settings['AUTHORED'])
    receipt = json.loads(trace.read_bytes())
    if receipt['ref'] != TRACE or receipt['stages']['pass1_or_popularity_cut'] != 8:
        raise ValueError('Expected the independent C34 first-pass trace')
    helpers += '\n\n' + pick_functions(PHASE6A_RUNNER, ('peak_signature', 'bind_e180_truth'))
    helpers += '\n\n' + pick_functions(FORMULA, ('digests', 'rank', 'reciprocal'))
    settings.update(HELPERS=helpers, PANEL_MOUNTS={p: v.split('/')[1] for p, v in PANEL_SOURCES.items()},
                    REBASE_MOUNT=REBASE.split('/')[1], REBASE_SHA=REBASE_SHA, TRACE_MOUNT=TRACE_SLUG,
                    TRACE_SHA=receipt['report_sha256'])
    preamble = ODDS_RUNNER.split('pool_identity =', 1)[0].replace('import torch\n', '')
    code = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + RUNNER
    compile(code, SLUG, 'exec')
    compile(helpers, 'c34_scan_reserve_helpers', 'exec')
    for name, contents in settings['AUTHORED'].items():
        compile(contents, name, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=[settings[key] for key in ('ASSET', 'POPULARITY', 'FOLD', 'WHEEL')]
                + ['aryanawasthiteykik/casmi26-e180-not-in-train/2'], kernel_sources=[REBASE, TRACE, *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(meta['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.control, args.trace)
