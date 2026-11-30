"""Build a same-run C39 source-score shadow on the exact guarded v4 notebook."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from textwrap import indent
import zlib

import native_head_main_e1_unpaired as fitted
from production_npx import replace_once
from production_v80_c34_depth import V4_META_SHA, V4_SOURCE_SHA, archived_literal, serialize
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-v80-engine1'
INNER_SHA = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
FIT_PIN = '3f7a81fb34f414bd58105e678127057b78ec012c92ac0de837f4d8c218d2b9fb'
MODEL_PIN = '47f68c32e5a98ab253bfc73e960cb95d3eadf1b2720fe765e22380eb5ec0c3fe'
MAIN_SCORE_PIN = 'f8eb86f61309d84f08ec635923187d4f88b608f2c517d6b5d120ea7c3a0f0f68'
SNAPSHOT = 'v80_engine1_c39_scores.json'
E1_RECEIPT = 'v80_engine1_receipt.json'
SHADOW = 'v80_engine1_shadow.csv'


def capture_engine1(scope, root):
    from math import isfinite
    from time import monotonic

    start = monotonic()
    bound = 35.
    path = root / SNAPSHOT
    scratch = path.with_suffix('.tmp')
    base = scope['BASE']
    tails = scope['BASE_TAIL_CANDIDATES']
    if scope['n_err'] or len(base) != len(tails) or scope['TOPN'] != 60:
        raise ValueError('The original C39 engine did not complete')
    collected = {}
    for mid, (smiles, keys, library, scores, formulas) in base.items():
        if monotonic() - start >= bound:
            raise TimeoutError('C39 snapshot budget exhausted')
        mid = str(mid)
        if not isfinite(library) or library >= .825:
            continue
        if not len(smiles) == len(keys) == len(scores) == len(formulas) <= 60 or smiles != tails[mid]:
            raise ValueError('C39 literal, rank or score alignment differs')
        head_keys = [scope['chem'].score_key(s) or s for s in smiles[:25]]
        collected[mid] = dict(library_similarity=float(library), c45_head_keys=head_keys,
                              order_sha256=hashlib.sha256(json.dumps(smiles).encode()).hexdigest(),
                              scores=[float(v) if isfinite(v) else None for v in scores])
    record = dict(source_sha256=INNER_SHA, cases=len(base), scores=collected,
                  capture_seconds=round(monotonic() - start, 3))
    try:
        scratch.write_text(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
        if monotonic() - start >= bound:
            raise TimeoutError('C39 snapshot budget exhausted before publication')
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def apply_engine1(work, started, apex, guarded, full):
    start = monotonic()
    path = work / 'submission.csv'
    receipt = dict(status='kept_v4', runtime_mode='apply' if APPLY and full else 'shadow',
                   processed=0, new_model_requests=0, model_sha256=MODEL_PIN,
                   main_score_sha256=MAIN_SCORE_PIN, casmi_score_sha256=CASMI_SCORE_PIN,
                   source_threshold=SOURCE_THRESHOLD, source_sha256=INNER_SHA)

    def within_budget():
        now = time()
        return (finite(started) and started <= now < started + 9 * 3600 - 120
                and monotonic() - start < 90)

    def commit(target, original, payload):
        with NamedTemporaryFile(dir=work, prefix='.v80-engine1-', delete=False, mode='wb') as stream:
            temporary = Path(stream.name)
            try:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
                if path.read_bytes() != original or not within_budget():
                    raise ValueError('The v4 bytes or remaining runtime changed')
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)

    try:
        original = path.read_bytes()
        v4_pin = sha256(original).hexdigest()
        receipt['v4_sha256'] = v4_pin
        if not within_budget():
            raise TimeoutError('No verified remaining runtime for Engine1')
        c41 = json.loads((work / 'v80_nofill_c41_production_receipt.json').read_bytes())
        run = json.loads((work / 'v43_execution_receipt.json').read_bytes())
        engine = json.loads((work / 'execution_receipt.json').read_bytes())
        apex_audit = json.loads((work / 'apex_extlib_audit.json').read_bytes())
        npx = json.loads((work / 'npx_audit.json').read_bytes())
        postflight = json.loads((work / 'e004_verification.json').read_bytes())
        reader = csv.DictReader(StringIO(original.decode('utf-8')))
        rows = list(reader)
        ids = {row['molecule_id'] for row in rows}
        processed = set(run['processed_ids'])
        if (reader.fieldnames != ['molecule_id', 'smiles'] or not rows or len(ids) != len(rows) or '' in ids
                or c41['status'] != 'applied' or c41['output_sha256'] != v4_pin or c41['rows'] != len(rows)
                or not processed or len(processed) != len(run['processed_ids']) or not processed <= ids
                or c41['processed'] != len(processed) or run['main_errors'] or engine['source_sha256'] != INNER_SHA
                or engine['processed_molecules'] != len(processed) or engine['is_full_run'] is not full
                or run['scoring_rerun'] is not full or (full and (processed != ids or run['placeholder_rows']))
                or processed != set(postflight['processed_ids']) or postflight['base_errors']):
            raise ValueError('The v4 and authored E004 outputs do not share the same completed roster')
        if (type(apex) is not dict or not apex.keys() <= ids or any(type(p) is not bool for p in apex.values())
                or apex_audit['molecules'] != len(rows) or apex_audit['promoted'] != sum(apex.values())
                or not isinstance(guarded, frozenset) or not guarded <= processed
                or any(apex.get(mid) is not False for mid in guarded) or npx['status'] != 'applied'
                or npx['weak_no_apex'] != len(guarded)):
            raise ValueError('The observed APEX and NPX guards are not verified')
        receipt.update(processed=len(processed), v4_guarded=len(guarded))
        raw = (work / SNAPSHOT).read_bytes()
        snapshot = json.loads(raw)
        scores = snapshot['scores']
        if (snapshot['source_sha256'] != INNER_SHA or snapshot['cases'] != len(processed)
                or not scores.keys() <= processed):
            raise ValueError('The original C39 score capture does not share the E004 roster')
        receipt.update(c39_snapshot_sha256=sha256(raw).hexdigest(), c39_snapshot_bytes=len(raw),
                       c39_capture_seconds=snapshot['capture_seconds'], c39_weak=len(scores))
        if not guarded:
            receipt['status'] = 'no_eligible_guarded_queries'
            return

        e004_raw = (work / 'e004_candidate_inputs.json').read_bytes()
        e004_pin = sha256(e004_raw).hexdigest()
        if postflight['hashes']['e004_candidate_inputs.json'] != e004_pin:
            raise ValueError('The same-run E004 Engine2 or C39 literal ranks differ')
        e004 = json.loads(e004_raw)
        tails, second = e004['base_tail'], e004['engine2']
        if tails.keys() != processed or second.keys() != processed:
            raise ValueError('The authored source ranks do not share the E004 roster')
        receipt['e004_sha256'] = e004_pin
        identify = identity_function()
        counts = Counter()
        swaps = {}
        for row in rows:
            if not within_budget():
                raise TimeoutError('Engine1 ranking budget exhausted before publication')
            mid = row['molecule_id']
            if mid not in guarded:
                counts['parent_guard_excluded'] += 1
                continue
            first = scores.get(mid)
            if first is None or library_guard(first['library_similarity']) != 'weak':
                counts['c39_no_verified_weak_library'] += 1
                continue
            order = tails[mid]
            if (sha256(json.dumps(order).encode()).hexdigest() != first['order_sha256']
                    or len(first['scores']) != len(order) or len(first['c45_head_keys']) != min(25, len(order))):
                raise ValueError('C39 score-to-literal alignment differs from E004')
            # The exact C45 reconstruction consumes keys only for the first 25 Engine1 literals.
            feature_row = rebuild_main(dict(first, smiles=order,
                                            c45_score_keys=first['c45_head_keys'] + [''] * max(0, len(order) - 25)),
                                       second[mid])
            stock = row['smiles'].split(';')
            if not HEAD <= len(stock) <= 25 or feature_row['main'][:HEAD] != stock[:HEAD]:
                counts['c45_head_order_mismatch'] += 1
                continue
            keys = list(map(identify, stock))
            if None in keys or len(set(keys)) != len(stock):
                counts['invalid_v4_literal_identity'] += 1
                continue
            case = e1_case(feature_row, identify)
            slot, gain = proposal(case, SOURCE_MODEL, SOURCE_WIDTH)
            if gain <= SOURCE_THRESHOLD:
                counts['model_abstained' if len(case['eligible']) > 1 else 'no_eligible_challenger'] += 1
                continue
            if not 2 <= slot <= HEAD or slot - 1 not in case['eligible']:
                raise ValueError('Engine1 proposal changed a protected position')
            stock[0], stock[slot - 1] = stock[slot - 1], stock[0]
            row['smiles'] = ';'.join(stock)
            swaps[mid] = dict(slot=slot, gain=gain)
            counts['swapped'] += 1

        receipt.update(actions=dict(counts), changed_queries=len(swaps), swaps=swaps, status='no_swaps')
        if swaps:
            stream = StringIO(newline='')
            writer = csv.DictWriter(stream, fieldnames=['molecule_id', 'smiles'], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
            payload = stream.getvalue().encode('utf-8')
            apply = receipt['runtime_mode'] == 'apply'
            commit(path if apply else work / SHADOW, original, payload)
            receipt.update(status='applied' if apply else 'shadow', candidate_sha256=sha256(payload).hexdigest())
    except Exception as exc:
        receipt.update(status='kept_v4', changed_queries=0, reason=f'{type(exc).__name__}: {str(exc)[:260]}')
        receipt.pop('swaps', None)
    finally:
        try:
            if path.is_file():
                receipt['submission_sha256'] = sha256(path.read_bytes()).hexdigest()
            receipt['seconds'] = round(monotonic() - start, 3)
            (work / E1_RECEIPT).write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
        except OSError as exc:
            print(f'Engine1 receipt unavailable: {type(exc).__name__}', flush=True)
        print({key: val for key, val in receipt.items() if key != 'swaps'}, flush=True)


def model_inputs(apply):
    main = json.loads((REFS / '075-native-head-main-e1-unpaired-2026-11-29.json').read_bytes())
    fit = main['fit']
    model = main['model']
    packed = json.dumps(model, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    grade = main['result']
    if (main['status'] != 'VERIFIED' or main['fit_seal_sha256'] != FIT_PIN
            or main['result_sha256'] != MAIN_SCORE_PIN or fit['artifacts'][fitted.MODEL] != MODEL_PIN
            or sha256(packed).hexdigest() != MODEL_PIN or fit['no_validation_labels'] is not True
            or main['fit_package']['ref'] != f'jiyujia/{fitted.SLUG}/1' or fit['policy'] != fitted.POLICY
            or grade['prediction_seal_sha256'] != FIT_PIN or grade['cases'] != 256
            or sha256((REFS / main['rows']).read_bytes()).hexdigest() != grade['rows_sha256']
            or grade['groups']['all']['arms']['source_oof']['delta_mrr25'] <= 0.):
        raise ValueError('The frozen Engine1 coefficients and disjoint Main grade do not match')
    source = model['models']['source']
    threshold = model['confidence']['source']['threshold']
    if (source['status'] != 'fit' or len(source['coefficients']) != fitted.WIDTHS['source']
            or model['features']['source'] != list(fitted.FEATURES) or threshold != .4):
        raise ValueError('Source feature layout or calibrated threshold changed')
    casmi_pin = None
    if apply:
        transfer = json.loads((REFS / '075-casmi2022-v4-engine1-transfer-2026-11-29.json').read_bytes())
        if transfer['status'] != 'VERIFIED':
            raise ValueError('Applying Engine1 requires a positive independent CASMI transfer')
        result = transfer['result']
        seal = transfer['prediction']
        if (seal['pins']['fit'] != FIT_PIN or seal['pins']['model'] != MODEL_PIN
                or result['prediction_seal_sha256'] != transfer['prediction_sha256'] or result['cases'] != 42
                or result['input_cases'] != 177 or result['thresholds']['source_oof'] != threshold
                or result['metrics']['source_oof']['delta_mrr25'] <= 0. or not result['metrics']['source_oof']['swaps']
                or sha256((REFS / transfer['rows']).read_bytes()).hexdigest() != result['ranks_sha256']):
            raise ValueError('Applying Engine1 requires a positive independent CASMI transfer')
        casmi_pin = transfer['result_sha256']
    return source, threshold, casmi_pin


def patch_runner(cell):
    _, expected = archived_literal(cell, 'FROZEN_SHA256')
    _, encoded = archived_literal(cell, 'FROZEN_B64')
    if expected != INNER_SHA or sha256(base64.b64decode(encoded, validate=True)).hexdigest() != INNER_SHA:
        raise ValueError('Original inner v4 bytes changed')
    tree = ast.parse(cell)
    runner_token, = [node.value for node in tree.body if isinstance(node, ast.Assign)
                     and len(node.targets) == 1 and isinstance(node.targets[0], ast.Subscript)
                     and getattr(node.targets[0].value, 'id', None) == 'MODULES'
                     and ast.literal_eval(node.targets[0].slice) == 'runner.py']
    original = ast.literal_eval(runner_token)
    array, = [node.value for node in tree.body if isinstance(node, ast.Assign)
              and len(node.targets) == 1 and getattr(node.targets[0], 'id', None) == 'MODULE_SHA256']
    pin, = [v for k, v in zip(array.keys, array.values, strict=True) if ast.literal_eval(k) == 'runner.py']
    old_pin = sha256(original.encode()).hexdigest()
    if old_pin != ast.literal_eval(pin):
        raise ValueError('Original runner pin differs')
    hook = "        print(f'PIPELINE CELL {i} DONE',flush=True)\n"
    script = replace_once(original, hook, hook + indent('''\
if i == 39:
    try:
        capture_engine1(scope, root)
    except Exception as error:
        print(f'Engine1 C39 sidecar unavailable: {type(error).__name__}', flush=True)
''', ' ' * 8))
    prelude = f'SNAPSHOT = {SNAPSHOT!r}\nINNER_SHA = {INNER_SHA!r}\n\n{getsource(capture_engine1)}\n'
    script = replace_once(script, "if __name__=='__main__':\n", prelude + "\nif __name__=='__main__':\n")
    compile(script, 'v80-engine1-runner.py', 'exec')
    next_pin = sha256(script.encode()).hexdigest()
    changed = replace_once(cell, ast.get_source_segment(cell, runner_token), repr(script))
    changed = replace_once(changed, ast.get_source_segment(cell, pin), repr(next_pin))
    if any(archived_literal(cell, key)[1] != archived_literal(changed, key)[1]
           for key in ('FROZEN_SHA256', 'FROZEN_B64')):
        raise ValueError('Optional capture may not alter the original inner notebook')
    return changed, old_pin, next_pin


def final_source(apply, source, threshold, casmi_pin):
    constants = dict(APPLY=apply, SOURCE_MODEL=source, SOURCE_WIDTH=fitted.WIDTHS['source'],
                     SOURCE_THRESHOLD=threshold, CASMI_SCORE_PIN=casmi_pin, HEAD=fitted.HEAD,
                     TAIL=fitted.TAIL, ABSENT=fitted.ABSENT, LIBRARY_MAX=fitted.LIBRARY_MAX,
                     MODEL_PIN=MODEL_PIN, MAIN_SCORE_PIN=MAIN_SCORE_PIN, INNER_SHA=INNER_SHA,
                     SNAPSHOT=SNAPSHOT, E1_RECEIPT=E1_RECEIPT, SHADOW=SHADOW)
    helpers = [(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
               (HERE / 'native_head_main_auxiliary.py', ('reciprocal_rank', 'proposal')),
               (HERE / 'native_head_main_portable.py', ('finite', 'library_guard', 'portable_case')),
               (HERE / 'native_head_main_e1_unpaired.py', ('e1_case', 'design')),
               (HERE / 'casmi2022_v4_engine1_transfer.py', ('rebuild_main',))]
    return '\n\n'.join((
        'from collections import Counter\nimport csv,json,os\nfrom functools import lru_cache\n'
        'from hashlib import sha256\nfrom io import StringIO\nfrom math import isfinite\n'
        'from pathlib import Path\nfrom tempfile import NamedTemporaryFile\nfrom time import monotonic,time',
        '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
        *(functions(path, names) for path, names in helpers), getsource(apply_engine1),
        'apply_engine1(Path("/kaggle/working"), globals().get("NB_T0"), globals().get("_v4_apex"), '
        'globals().get("_v4_guarded"), bool(globals().get("IS_RERUN")))\n',
    ))


def build(base, out, apply=False):
    raw = (base / 'experiment.ipynb').read_bytes()
    metadata = (base / 'kernel-metadata.json').read_bytes()
    if (sha256(raw).hexdigest(), sha256(metadata).hexdigest()) != (V4_SOURCE_SHA, V4_META_SHA):
        raise ValueError('The exact guarded v4 notebook and offline runtime are required')
    source, threshold, casmi_pin = model_inputs(apply)
    book, config = json.loads(raw), json.loads(metadata)
    before = [dict(cell) for cell in book['cells']]
    changed, old_runner, runner_pin = patch_runner(''.join(before[4]['source']))
    book['cells'][4]['source'] = changed.splitlines(keepends=True)
    terminal = final_source(apply, source, threshold, casmi_pin)
    compile(terminal, 'v80-engine1-terminal.py', 'exec')
    data = terminal.encode()
    terminal_pin = sha256(data).hexdigest()
    encoded = base64.b64encode(zlib.compress(data, level=9)).decode('ascii')
    wrapper = ('import base64 as _e1_base64, zlib as _e1_zlib\n'
               'from hashlib import sha256 as _e1_sha256\n'
               f'_e1_terminal = _e1_zlib.decompress(_e1_base64.b64decode({encoded!r}, validate=True))\n'
               f'assert _e1_sha256(_e1_terminal).hexdigest() == {terminal_pin!r}\n'
               'exec(compile(_e1_terminal, "v80-engine1-terminal.py", "exec"))\n')
    book['cells'].append(dict(id='v80-engine1-terminal', cell_type='code', metadata={}, execution_count=None,
                              outputs=[], source=wrapper.splitlines(keepends=True)))
    changed_cells = [i for i, (old, new) in enumerate(zip(before, book['cells'][:-1], strict=True)) if old != new]
    if changed_cells != [4]:
        raise ValueError('The original v4 cells must only differ in the archived runner')
    for i, cell in enumerate(book['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'{SLUG}:{i}', 'exec')
    notebook = serialize(book)
    if len(notebook) >= 1_000_000 or config['enable_internet'] or not config['is_private']:
        raise ValueError('Candidate exceeds the upload byte cap or changes privacy or internet')
    slug = SLUG + ('-candidate' if apply else '-shadow')
    config.update(id=f'jiyujia/{slug}', title=slug)
    packed_meta = (json.dumps(config, indent=2) + '\n').encode()
    seal = dict(status='packaged', candidate=config['id'], mode='apply' if apply else 'shadow',
                base_sha256=V4_SOURCE_SHA, inner_sha256=INNER_SHA,
                original_runner_sha256=old_runner, runner_sha256=runner_pin,
                main_score_sha256=MAIN_SCORE_PIN, model_sha256=MODEL_PIN, casmi_score_sha256=casmi_pin,
                terminal_sha256=terminal_pin, notebook_sha256=sha256(notebook).hexdigest(),
                metadata_sha256=sha256(packed_meta).hexdigest(), bytes=len(notebook), changed_outer_cells=changed_cells,
                added_outer_cells=[len(before)], changed_inner_cells=[], new_model_requests=0,
                new_mounts=[], internet=False, private=True, competition_submission=False)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'experiment.ipynb').write_bytes(notebook)
    (out / 'kernel-metadata.json').write_bytes(packed_meta)
    (out / 'candidate_seal.json').write_text(json.dumps(seal, indent=2) + '\n')
    return seal


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--apply', action='store_true')
    print(json.dumps(build(**vars(cli.parse_args()))))
