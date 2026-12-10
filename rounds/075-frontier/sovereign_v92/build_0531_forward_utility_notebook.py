"""Package the audited native-spectrum utility model on the pinned 0.531 pipeline."""

import argparse
import base64
import json
from pathlib import Path
import zlib

from build_0531_negative_rrf_notebook import APEX_CELL, APEX_SHA, apex_capture
from build_e217_paired_scan_cpu import RUNNER as PAIR, pick_functions
from build_native_forward_listwise_cpu import RUNNER as SLATE, SLUG as SLATE_SLUG
from build_native_forward_top5_cpu import RUNNER as NATIVE_RUNNER, model_settings
from build_native_forward_utility_cpu import DEPLOYABLE_SLUG, RUNNER as UTILITY
from build_negative_c34_complement_cpu import ODDS_RUNNER
from build_paired_scan_notebook import CONTROL_C2, _source
from build_top5_complement_cpu import RUNNER as COMPLEMENT
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from iceberg21_msg_all_sodium import NATIVE
from run_phase6a_5panel_cpu import PHASE6A_RUNNER

SLUG = 'enveda-075-wave56-0531-forward-utility'
SLATE_SUBMISSION_SLUG = 'enveda-075-wave60-0531-forward-listwise'
SLATE_PREDICTION_SHA = 'e8db3ef246a8c9d7019195cd61e5d899cb96be19c51d3693f8f2add02890e769'
RIDGE_FEATURES = ('inverse_candidate_rank', 'ice', 'glacier', 'mean_entropy_gap', 'min_entropy_gap',
                  'mean_challenger_entropy')
SLATE_FEATURES = ('inverse_candidate_rank', 'ice', 'glacier', 'mean_entropy', 'min_entropy', 'outside_slate')

WORKER = r'''
import csv
import io
from collections import Counter
from hashlib import file_digest

VIEWS = ('real', 'shift', 'paired_real', 'wrong')
OUTSIDE = 5
candidate_identity = lru_cache(maxsize=12000)(candidate_identity)


def read_model():
    path = pin(find_file(UTILITY_REF.split('/')[1], UTILITY_FILE), UTILITY_SHA)
    model = json.loads(path.read_bytes())
    if tuple(model['feature_names']) != FEATURE_NAMES or model['fraction'] != .10:
        raise ValueError('The validated utility features or budget changed')
    keys = ('scale', 'weights') if LISTWISE else ('scale', 'weights', 'mean')
    arrays = {key: np.asarray(model[key], dtype=float) for key in keys}
    if (any(x.shape != (len(FEATURE_NAMES),) or not np.isfinite(x).all() for x in arrays.values())
            or (arrays['scale'] <= 0).any()):
        raise ValueError('Invalid frozen feature coefficients')
    if not LISTWISE and not math.isfinite(model['intercept']):
        raise ValueError('Invalid frozen utility intercept')
    return model | arrays


def utility_values(row, model):
    if LISTWISE:
        probabilities, = slate_probabilities([row], 'real', model['scale'], model['weights'])
        return slate_gain(probabilities, np.asarray(row['rivals'][1:]))
    return ((features(row, 'real') - model['mean']) / model['scale']) @ model['weights'] + model['intercept']


def collect(root, stock, context):
    frame = pd.read_parquet(root / 'effective_query_spectra.parquet')
    mids = set(frame.molecule_id.astype(str))
    if not mids or not mids <= stock.keys():
        raise ValueError('The effective spectra do not align to the competition output')
    scans, _ = measured_scans(frame)
    jobs, requests, votes, counts = [], {}, {}, Counter()
    for mid in sorted(mids):
        library = context['library'].get(mid)
        reason = context['guard'].get(mid)
        if library is None or library >= .825:
            reason = reason or 'library'
        if reason:
            counts[reason] += 1
            continue
        selected = diverse_scans(scans.get(mid, []))
        if not selected:
            counts['no_native_proton_condition'] += 1
            continue
        prefix = stock[mid][:5]
        records = []
        for literal in prefix:
            try:
                records.append(candidate_identity(literal))
            except (AssertionError, RuntimeError, ValueError):
                records.append(None)
        if not records[0]:
            counts['unresolved_head'] += 1
            continue
        rivals = [i for i, item in enumerate(records) if item and item[1] == records[0][1]]
        if len(rivals) < 2:
            counts['no_same_formula_challenger'] += 1
            continue
        slate = [entry[0] if entry else None for entry in records]
        keys = [slate[i] for i in rivals]
        if len(set(keys)) != len(keys):
            counts['duplicate_candidate_identity'] += 1
            continue
        resolved = [(prefix[i], records[i][1]) for i in rivals]
        votes[mid] = {method: physical_vote(keys, resolved, context[method].get(mid, {})) for method in VOTE_NAMES}
        prepared = []
        for scan in selected:
            _, device, precursor, energy, _ = scan
            condition_keys = [(prefix[i], precursor, energy, device) for i in rivals]
            requests.update(dict.fromkeys(condition_keys))
            prepared.append((scan, None, condition_keys))
        jobs.append(('competition', mid, slate, rivals, prepared, selected[0][0]))
    return jobs, list(requests), votes, counts, len(mids)


def evaluate(root, context):
    source = (root / 'submission.csv').read_bytes()
    if hashlib.sha256(source).hexdigest() != context['base_sha256']:
        raise ValueError('The base output changed before utility scoring')
    reader = csv.DictReader(io.StringIO(source.decode('utf-8')))
    stock = {str(row['molecule_id']): row['smiles'].split(';') for row in reader}
    if (reader.fieldnames != ['molecule_id', 'smiles'] or len(stock) != context['rows'] or
            any(not 1 <= len(order) <= 25 or not all(order) for order in stock.values())):
        raise ValueError('Unexpected competition output shape')
    model = read_model()
    jobs, requests, votes, counts, measured = collect(root, stock, context)
    print('[forward-utility] effective queries', measured, 'eligible', len(jobs), 'conditions', len(requests), flush=True)
    predicted, runtime = author_spectra(INPUT, requests, deadline=context.get('deadline')) if requests else ({}, {})
    choices = []
    for row in score_jobs(jobs, predicted):
        mid = row['mid']
        if not row['scores']['real']:
            counts['unscored_author_conditions'] += 1
            continue
        row['votes'] = votes[mid]
        values = utility_values(row, model)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite predicted swap utility')
        best = int(values.argmax())
        choices.append((float(values[best]), mid, row['rivals'][best + 1]))
    budget = math.ceil(model['fraction'] * len(choices))
    moves = sorted(choices, key=lambda item: (-item[0], item[1]))[:budget]
    if LISTWISE:
        moves = [move for move in moves if move[0] > 0.]
    return dict(status='verified', base_sha256=context['base_sha256'], model_sha256=UTILITY_SHA, rows=len(stock),
                effective_molecules=measured, eligible=len(jobs), conditions=len(requests), scored=len(choices),
                budget=budget, positive_proposals=sum(score > 0. for score, _, _ in choices),
                policy='listwise_positive' if LISTWISE else 'ridge_fixed',
                counts=dict(counts), changes=[[mid, slot] for _, mid, slot in moves],
                selected_utility=[score for score, _, _ in moves], runtime=runtime,
                elapsed_s=round(time.monotonic()-START, 3))


config = Path(sys.argv[1])
context = json.loads(config.read_bytes())
result = evaluate(Path(context['root']), context)
config.with_name('utility_result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
'''

PARENT = r'''
def _enveda_forward_utility():
    import base64
    import csv
    import hashlib
    import io
    import json
    import math
    import os
    from pathlib import Path
    import signal
    import subprocess
    import sys
    import tempfile
    import time
    import zlib

    root = Path(ROOT)
    target = root / 'submission.csv'
    original = target.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    report = dict(status='fallback', rerun=bool(IS_RERUN), applied=0, base_sha256=digest)
    try:
        state = _C2_E160_STATE
        if state['_audit']['status'] != 'applied':
            raise ValueError('Missing inherited spectrum-fusion state')
        apex = json.loads((root / 'apex_extlib_audit.json').read_bytes())
        protection = {str(mid): 'apex' for mid in apex['rrf_protected_mids']}
        c2 = json.loads((root / 'c2a_real_audit.json').read_bytes())
        changed_c2 = {str(row['mid']) for row in c2.get('fired', [])} if c2['written'] else set()
        if len(changed_c2) != c2['written'] or bool(c2['rerun']) != bool(IS_RERUN):
            raise ValueError('Unexpected inherited C2 audit')
        protection.update({mid: 'c2' for mid in changed_c2})
        library = {str(mid): float(value) for mid, value in _c2_libmax(str(root), globals()).items()
                   if math.isfinite(float(value))}
        rows = list(csv.DictReader(io.StringIO(original.decode('utf-8'))))
        if len({row['molecule_id'] for row in rows}) != len(rows) or not rows:
            raise ValueError('Invalid competition submission row roster')
        deadline = NB_T0 + 9 * 3600 - 180
        context = dict(root=str(root), base_sha256=digest, rows=len(rows), guard=protection, library=library,
                       deadline=deadline)
        for model, key in (('ice', '_ice_out'), ('glacier', '_gl_out')):
            context[model] = {str(mid): {text: float(value) for text, value in scores.items()
                                       if value is not None and math.isfinite(float(value))}
                              for mid, scores in (state.get(key) or {}).items() if scores}
        with tempfile.TemporaryDirectory(prefix='native_utility_') as directory:
            script, config = (Path(directory, name) for name in ('score.py', 'config.json'))
            script.write_bytes(zlib.decompress(base64.b64decode(_ENVEDA_FORWARD_UTILITY_WORKER)))
            config.write_text(json.dumps(context, allow_nan=False))
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError('No inference time remains for the utility model')
            process = subprocess.Popen([sys.executable, str(script), str(config)], start_new_session=True)
            try:
                if status := process.wait(timeout=remaining):
                    raise subprocess.CalledProcessError(status, process.args)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise
            scored = json.loads(config.with_name('utility_result.json').read_bytes())
        if scored['base_sha256'] != digest or scored['status'] != 'verified' or target.read_bytes() != original:
            raise ValueError('The utility result does not match the frozen base output')
        changes = dict(scored['changes'])
        originals = {row['molecule_id']: row for row in rows}
        if len(changes) != len(scored['changes']) or not changes.keys() <= originals.keys() or changes.keys() & protection.keys():
            raise ValueError('The utility swap list violates the protected competition roster')
        for mid, slot in changes.items():
            if not isinstance(slot, int) or not 1 <= slot < min(len(originals[mid]['smiles'].split(';')), 5):
                raise ValueError('A proposed swap falls outside the registered top five')
        report.update(scored)
        if changes and IS_RERUN:
            for mid, slot in changes.items():
                row = originals[mid]
                slate = row['smiles'].split(';')
                slate[0], slate[slot] = slate[slot], slate[0]
                row['smiles'] = ';'.join(slate)
            staged = target.with_name('submission_forward_utility.tmp')
            with staged.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['molecule_id', 'smiles'])
                writer.writeheader()
                writer.writerows(rows)
            staged.replace(target)
            report['applied'] = len(changes)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, NameError, subprocess.SubprocessError) as exc:
        if target.read_bytes() != original:
            raise
        report.update(status='fallback', reason=type(exc).__name__, detail=str(exc)[:400])
    report['final_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    (root / 'forward_utility_submission_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('[forward-utility-submit]', json.dumps({key: value for key, value in report.items() if key != 'changes'}), flush=True)


_enveda_forward_utility()
'''


def build(control, out, receipt, bridge, listwise=False):
    report = json.loads(receipt.read_bytes())
    slug = SLATE_SUBMISSION_SLUG if listwise else SLUG
    ref = f'qingyu1232/{SLATE_SLUG}/2' if listwise else f'qingyu1232/{DEPLOYABLE_SLUG}/1'
    if report['ref'] != ref or report['status'] != 'SCORED':
        raise ValueError('Expected a completed receipt from the pinned utility evaluation')
    if listwise:
        if report['prediction_sha256'] != SLATE_PREDICTION_SHA:
            raise ValueError('Listwise coefficients did not reproduce the sealed holdout decisions')
    elif report['vote_names'] != ['ice', 'glacier']:
        raise ValueError('Ridge coefficients use unavailable prior features')
    settings = model_settings(bridge)
    settings.update(UTILITY_REF=ref, UTILITY_SHA=report['model_sha256'], VOTE_NAMES=('ice', 'glacier'),
                    LISTWISE=listwise, FEATURE_NAMES=SLATE_FEATURES if listwise else RIDGE_FEATURES,
                    UTILITY_FILE='native_forward_listwise_model.json' if listwise else 'native_forward_utility_model.json')
    helpers = '\n'.join((pick_functions(PAIR, ('find_file',)), pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf',)),
                         pick_functions(EXCLUSIVE, ('candidate_identity',)),
                         pick_functions(COMPLEMENT, ('physical_score_map', 'physical_vote')),
                         pick_functions(NATIVE_RUNNER, ('pin', 'kernel_file', 'scan_condition', 'measured_scans',
                                                        'diverse_scans', 'score_jobs')),
                         pick_functions(NATIVE.split('\ndef native_scores(', 1)[0], ('author_spectra', 'entropy_similarity')),
                         pick_functions(UTILITY, ('features',)),
                         pick_functions(SLATE, ('slate_features', 'slate_probabilities', 'slate_gain'))))
    preamble = ODDS_RUNNER.split('exec(HELPERS, globals())', 1)[0].replace('import torch\n', '')
    worker = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    worker += '\n' + preamble + helpers + WORKER
    compile(worker, 'forward_utility_worker', 'exec')
    metadata = json.loads((control / 'kernel-metadata.json').read_bytes())
    note = json.loads((control / metadata['code_file']).read_bytes())
    cells = note['cells']
    _source(cells, 41, CONTROL_C2)
    cells[APEX_CELL]['source'] = apex_capture(_source(cells, APEX_CELL, APEX_SHA))
    payload = base64.b64encode(zlib.compress(worker.encode(), 9)).decode()
    entry = f'_ENVEDA_FORWARD_UTILITY_WORKER = {payload!r}\n' + PARENT
    compile(entry, 'forward_utility_entry', 'exec')
    cells.insert(42, dict(id='forward-utility', cell_type='code', metadata={}, source=entry, execution_count=None, outputs=[]))
    data = json.dumps(note, ensure_ascii=False, separators=(',', ':')).encode()
    if len(data) >= 1_000_000:
        raise ValueError(f'Kaggle Notebook source limit exceeded: {len(data)} bytes')
    metadata.update(id=f'qingyu1232/{slug}', title=slug, code_file='run.ipynb', is_private=True, enable_internet=False)
    metadata['kernel_sources'] = list(dict.fromkeys([*metadata['kernel_sources'], ref, settings['MODEL_REF']]))
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.ipynb').write_bytes(data)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(metadata['id'], len(data), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--bridge', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--listwise', action='store_true')
    args = parser.parse_args()
    build(args.control, args.out, args.receipt, args.bridge, args.listwise)
