"""Stage a verified GraphSpec head swap on the pinned public 0.531 notebook."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib

from pack_stock_eval_kaggle_v92 import HERE, ODDS_RUNNER, RUNNER as STOCK, SCORER_SOURCE, V90_SHA
from pack_terminal_eval_kaggle_v92 import RUNNER as TERMINAL
from build_0531_negative_rrf_notebook import APEX_CELL, APEX_SHA, apex_capture
from build_deep_attrition_cpu import REBASE_SHA
from build_e217_paired_scan_cpu import RUNNER as PAIR, pick_functions
from build_paired_scan_notebook import CONTROL_C2, _source
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE


MODES = ('graph', 'mixed', 'both')
AUDIT = 'graph_overlay_audit.json'

WORKER = r'''
import csv
import io
from collections import Counter
import importlib.util

torch.set_num_threads(4)
candidate_identity = lru_cache(maxsize=16000)(candidate_identity)


def proposals(root, context):
    source = (root / 'submission.csv').read_bytes()
    if hashlib.sha256(source).hexdigest() != context['base_sha256']:
        raise ValueError('The 0.531 output changed before graph scoring')
    rows = csv.DictReader(io.StringIO(source.decode('utf-8')))
    stock = {str(row['molecule_id']): row['smiles'].split(';') for row in rows}
    if (rows.fieldnames != ['molecule_id', 'smiles'] or len(stock) != context['row_count'] or
            any(not 1 <= len(slate) <= 25 or not all(slate) for slate in stock.values())):
        raise ValueError('Unexpected 0.531 submission shape')
    v90, graph, found = load_models()
    if found != GRAPH_SHA:
        raise ValueError(f'GraphSpec checkpoint mismatch: {found}')
    query = pd.read_parquet(root / 'effective_query_spectra.parquet')
    query['molecule_id'] = query.molecule_id.astype(str)
    decisions, changes, counts = [], [], Counter()
    for mid, group in query.groupby('molecule_id', sort=False):
        if time.time() >= context['deadline']:
            raise TimeoutError('GraphSpec scoring exceeded the remaining inference budget')
        slate = stock[mid]
        library = context['library'].get(mid)
        reason = context['protected'].get(mid)
        if reason is None and (library is None or library >= .825):
            reason = 'library'
        if reason is not None:
            counts[reason] += 1
            continue
        lookup = []
        for literal in slate:
            try:
                lookup.append(candidate_identity(literal))
            except (RuntimeError, ValueError):
                lookup.append(None)
        if not lookup or lookup[0] is None:
            counts['head_unresolved'] += 1
            continue
        eligible = [i for i, item in enumerate(lookup[:5]) if item and item[1] == lookup[0][1]]
        if len(eligible) < 2:
            counts['no_same_formula_challenger'] += 1
            continue
        resolved = [i for i, item in enumerate(lookup) if item]
        identities = [lookup[i][0] for i in resolved]
        if len(set(identities)) != len(identities):
            counts['duplicate_canonical_identity'] += 1
            continue
        batch = [slate[i] for i in resolved]
        compact = {position: i for i, position in enumerate(resolved)}
        subset = [compact[position] for position in eligible]
        scans = group.to_dict('records')[:6]
        neural = scaled(graph.score_candidates(scans, batch), subset)
        base = None if MODE == 'graph' else scaled(v90.score_candidates(scans, batch), subset)
        advantage = neural if MODE == 'graph' else mix(base, neural)
        if MODE == 'both' and advantage is not None:
            advantage = np.where((base > 0) & (neural > 0), advantage, 0.)
        order = promote(slate, eligible, advantage)
        if order != slate:
            position = slate.index(order[0])
            changes.append([mid, position])
        else:
            position = None
        decisions.append(dict(mid=mid, compared=eligible, graph_margin=neural.tolist() if neural is not None else None,
                              v90_margin=base.tolist() if base is not None else None, swap=position,
                              forward_available=mid in context['forward']))
        counts['scored'] += 1
    return dict(status='verified', mode=MODE, guard_forward=PROTECT_FORWARD, checkpoint_sha256=GRAPH_SHA,
                base_sha256=context['base_sha256'], changes=changes, counts=dict(counts), rows=context['row_count'],
                evaluated=decisions, elapsed_s=round(time.monotonic() - START, 3))


config = Path(sys.argv[1])
context = json.loads(config.read_bytes())
result = proposals(Path(context['root']), context)
config.with_name('graph_result.json').write_text(json.dumps(result, allow_nan=False))
'''

PARENT = r'''
def _enveda_graph_overlay():
    import base64
    import csv
    import hashlib
    import io
    import json
    import math
    from pathlib import Path
    import subprocess
    import sys
    import tempfile
    import time
    import zlib

    root = Path(ROOT)
    target = root / 'submission.csv'
    before = target.read_bytes()
    pin = hashlib.sha256(before).hexdigest()
    report = dict(status='fallback', rerun=bool(IS_RERUN), base_sha256=pin, applied=0)
    try:
        state = _C2_E160_STATE
        if state['_audit']['status'] != 'applied':
            raise ValueError('Missing inherited native fusion state')
        apex = json.loads((root / 'apex_extlib_audit.json').read_bytes())
        protected = {str(mid): 'apex' for mid in apex['rrf_protected_mids']}
        c2 = json.loads((root / 'c2a_real_audit.json').read_bytes())
        c2_written = int(c2['written'])
        c2_ids = {str(row['mid']) for row in c2.get('fired', [])} if c2_written else set()
        if len(c2_ids) != c2_written or bool(c2['rerun']) != bool(IS_RERUN):
            raise ValueError('Unexpected inherited C2 swap audit')
        protected.update({mid: 'c2' for mid in c2_ids})
        forward = set()
        for key in ('_ice_out', '_gl_out'):
            for mid, scores in (state.get(key) or {}).items():
                if any(value is not None and math.isfinite(float(value)) for value in (scores or {}).values()):
                    forward.add(str(mid))
        if _ENVEDA_GRAPH_PROTECT_FORWARD:
            for mid in forward:
                protected.setdefault(mid, 'forward')
        library = {str(mid): float(value) for mid, value in _c2_libmax(str(root), globals()).items()
                   if math.isfinite(float(value))}
        rows = list(csv.DictReader(io.StringIO(before.decode('utf-8'))))
        ids = {row['molecule_id'] for row in rows}
        if len(ids) != len(rows) or not rows:
            raise ValueError('Invalid base molecule roster')
        deadline = NB_T0 + 9 * 3600 - 180
        if deadline - time.time() < 100.:
            raise TimeoutError('Insufficient time for GraphSpec scoring')
        with tempfile.TemporaryDirectory(prefix='graph_overlay_') as directory:
            script, config = (Path(directory, name) for name in ('score.py', 'config.json'))
            script.write_bytes(zlib.decompress(base64.b64decode(_ENVEDA_GRAPH_WORKER)))
            config.write_text(json.dumps(dict(root=str(root), base_sha256=pin, deadline=deadline - 60,
                                             row_count=len(rows), protected=protected, library=library,
                                             forward=sorted(forward))))
            subprocess.run([sys.executable, str(script), str(config)], check=True, timeout=max(1., deadline - time.time()))
            scored = json.loads(config.with_name('graph_result.json').read_bytes())
            if scored.get('base_sha256') != pin or scored.get('status') != 'verified':
                raise ValueError('GraphSpec result is not tied to the original output')
        changes = dict(scored['changes'])
        if len(changes) != len(scored['changes']) or not changes.keys() <= ids or changes.keys() & protected.keys():
            raise ValueError('GraphSpec result violates the original roster or first-place protections')
        if target.read_bytes() != before:
            raise RuntimeError('The original submission changed while GraphSpec scored')
        report.update(scored)
        if changes and IS_RERUN:
            for row in rows:
                if row['molecule_id'] in changes:
                    slot = changes[row['molecule_id']]
                    ordered = row['smiles'].split(';')
                    if not isinstance(slot, int) or not 1 <= slot < min(len(ordered), 5):
                        raise ValueError(f'GraphSpec requested an invalid swap: {slot}')
                    ordered[0], ordered[slot] = ordered[slot], ordered[0]
                    row['smiles'] = ';'.join(ordered)
            staged = target.with_name('submission_graph.tmp')
            with staged.open('w', newline='') as out:
                writer = csv.DictWriter(out, fieldnames=['molecule_id', 'smiles'])
                writer.writeheader()
                writer.writerows(rows)
            staged.replace(target)
            report['applied'] = len(changes)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, NameError, subprocess.SubprocessError) as exc:
        if target.read_bytes() != before:
            raise
        report.update(status='fallback', reason=type(exc).__name__, detail=str(exc)[:400])
    report['final_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    (root / _ENVEDA_GRAPH_AUDIT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('[graph-overlay]', json.dumps({k: v for k, v in report.items() if k not in ('evaluated', 'changes')}), flush=True)


_enveda_graph_overlay()
'''


def worker_source(trainer, checkpoint, mode, protect_forward):
    graph_eval = (HERE / 'eval_5panel_v92.py').read_text()
    baselines = ('features_v90.py', 'model_v90.py', 'inference_v90.py')
    modules = {name: (HERE.parent / 'scorer_v90' / name).read_text() for name in baselines}
    settings = dict(TRAINER_MOUNT=trainer.split('/')[1], V90_MOUNT=SCORER_SOURCE.split('/')[1], V90_SHA=V90_SHA,
                    V90_MODULES=modules, GRAPH_SHA=checkpoint, MODE=mode, PROTECT_FORWARD=protect_forward)
    preamble = ODDS_RUNNER.split('exec(HELPERS, globals())', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    helpers = '\n'.join((pick_functions(PAIR, ('find_file',)),
                         pick_functions(graph_eval, ('_load_v90_scorer',)),
                         pick_functions(EXCLUSIVE, ('candidate_identity',)),
                         pick_functions(STOCK, ('load_models',)),
                         pick_functions(TERMINAL, ('scaled', 'promote', 'mix'))))
    worker = '\n'.join(f'{key} = {value!r}' for key, value in settings.items()) + '\n' + preamble
    worker += '\n' + helpers + '\n' + WORKER
    compile(worker, 'graph_overlay_worker', 'exec')
    return worker


def build(control, out, report_path, mode, protect_forward, slug):
    report = json.loads(report_path.read_bytes())
    if report.get('status') != 'SCORED' or report.get('stock_sha256') != REBASE_SHA:
        raise ValueError('Expected a report from the fixed Wave-36 terminal evaluation')
    if mode not in report['results']['enveda']['arms'] or report['results']['all']['n'] != 391:
        raise ValueError('The selected arm has no result on the required frozen panels')
    trainer, checkpoint = report['trainer'], report['checkpoint_sha256']
    owner = trainer.split('/')[0]
    if mode not in MODES or owner not in ('qingyu1232', 'zhuating') or len(checkpoint) != 64:
        raise ValueError('Unexpected training checkpoint or comparison arm')
    metadata = json.loads((control / 'kernel-metadata.json').read_bytes())
    note = json.loads((control / metadata['code_file']).read_bytes())
    cells = note['cells']
    _source(cells, 41, CONTROL_C2)
    cells[APEX_CELL]['source'] = apex_capture(_source(cells, APEX_CELL, APEX_SHA))
    worker = worker_source(trainer, checkpoint, mode, protect_forward)
    payload = base64.b64encode(zlib.compress(worker.encode(), 9)).decode()
    entry = (f'_ENVEDA_GRAPH_WORKER = {payload!r}\n_ENVEDA_GRAPH_AUDIT = {AUDIT!r}\n'
             f'_ENVEDA_GRAPH_PROTECT_FORWARD = {protect_forward!r}\n' + PARENT)
    compile(entry, 'graph_overlay_entry', 'exec')
    cells.insert(42, dict(id='graph-overlay', cell_type='code', metadata={}, execution_count=None, outputs=[], source=entry))
    notebook = json.dumps(note, ensure_ascii=False, separators=(',', ':')).encode()
    if len(notebook) >= 1_000_000:
        raise ValueError(f'Package exceeds the Kaggle notebook source limit: {len(notebook)} bytes')
    metadata.update(id=f'{owner}/{slug}', title=slug, code_file='run.ipynb', is_private=True, enable_internet=False)
    wheel = 'metric/rdkit-2026-3-3-wheel/1'
    metadata['dataset_sources'] = [ref for ref in metadata['dataset_sources'] if not ref.startswith(wheel.rsplit('/', 1)[0])]
    metadata['dataset_sources'].append(wheel)
    metadata['kernel_sources'] = list(dict.fromkeys([*metadata['kernel_sources'], SCORER_SOURCE, trainer]))
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.ipynb').write_bytes(notebook)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(notebook), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--report-path', required=True, type=Path)
    parser.add_argument('--slug', required=True)
    parser.add_argument('--mode', required=True, choices=MODES)
    parser.add_argument('--protect-forward', action='store_true')
    build(**vars(parser.parse_args()))
