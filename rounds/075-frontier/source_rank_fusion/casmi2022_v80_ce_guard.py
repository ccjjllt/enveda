"""Package the v80 Engine2 finite-CE repair and a paired C32-only CASMI replay."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib

import casmi2022_native_ce_stage_trace as trace
import casmi2022_v4_blind_adapter as baseline
from casmi2022_v4_engine1_archive import INNER_PIN, PARENT_META_PIN, PARENT_SOURCE_PIN
from casmi2022_v4_native_ce import checked, file_for
from production_npx import replace_once
from production_v80_c34_depth import archived_literal, serialize
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-v80-c32-ce-guard'
REPORT = 'casmi2022_v80_c32_ce_guard.json'
SEAL = 'casmi2022_v80_c32_ce_guard_seal.json'
RESULT = 'casmi2022_v80_c32_ce_guard_score.json'
SOURCES = 'four_source_lists.json'
CE_RETURN = '        return float(a.mean()) if len(a) else 25.0'
CE_GUARD = ('        energy = float(a.mean()) if len(a) else 25.0\n'
            '        return energy if np.isfinite(energy) else 25.0')


def repair_engine(source):
    """The single production change, shared by exact author and CASMI C32."""
    return replace_once(source, CE_RETURN, CE_GUARD)


def write_trial_rows(path, engine, recs, scores):
    import numpy as np

    guarded_blend = engine.blend_scores(scores['guarded_pv'], scores['ours'], 0.88)
    trial = {}
    for r in recs:
        mid = r['mid']
        if 'guarded_zlog' not in r or mid not in guarded_blend:
            continue
        order = np.argsort(-guarded_blend[mid], kind='mergesort')[:80]
        smiles, seen = [], set()
        for c in r['cand'][order]:
            s = engine.POOL['smiles'][c]
            k = engine.canon_key(s)
            if k is None or k in seen:
                continue
            seen.add(k)
            smiles.append(s)
            if len(smiles) >= 40:
                break
        finite = lambda z: None if z is None else bool(np.isfinite(z).all())
        trial[str(mid)] = dict(smiles=smiles, ce_missing=r['ce_missing'], ce_mixed=r['ce_mixed'],
                               stock_finite=finite(r['zlog']), guarded_finite=finite(r['guarded_zlog']))
    payload = json.dumps(trial, allow_nan=False)
    with open(path + '.guarded.json', 'w') as f:
        f.write(payload)


def pair_engine(source):
    guarded = repair_engine(source)
    repair = guarded[guarded.index('def parse_ce(v):'):guarded.index('# ranking features:')]
    repair = repair.split('\n\n', 1)[0].replace('def parse_ce(v):', 'def parse_ce_guarded(v):')
    source = replace_once(source, 'def parse_ce(v):', repair + '\n\n\ndef parse_ce(v):')
    anchor = '            u, lmax, lmean, lsh, lcnt = lib'
    source = replace_once(source, anchor, '''            if not np.isfinite(ces).all():
                values = sub.collision_energy_ev.values
                fixed = np.array([parse_ce_guarded(v) for v in values], np.float32)
                rec.update(guarded_zlog=pv_fp.molecule_logits(
                    models, specs, sub.precursor_mz.values.astype(np.float32), list(sub.adduct.astype(str).values),
                    list(sub.instrument_type.astype(str).values), fixed, modes),
                    # Pandas represents null float64 acquisition fields as scalar NaN.
                    ce_missing=sum(bool(v is None or (np.isscalar(v) and pd.isna(v))) for v in values),
                    ce_mixed=sum(bool(v is not None and np.isfinite(np.asarray(v, float)).any())
                                 for v, stock_ce in zip(values, ces) if not np.isfinite(stock_ce)))
''' + anchor)
    source = replace_once(source, '    del pvr\n', '''    affected = [dict(r, zlog=r['guarded_zlog']) for r in recs if 'guarded_zlog' in r]
    guarded_pv = score_molecules(affected, pvr, ['base'], use_fp=True)
    del pvr
''')
    return replace_once(source, '    return subs, recs, {"pv": s_pv, "ours": s_ours}',
                        '    return subs, recs, {"pv": s_pv, "ours": s_ours, "guarded_pv": guarded_pv}')


def pair_runner(source):
    return replace_once(source, "    json.dump(res, open(out, 'w'))",
                        "    json.dump(res, open(out, 'w'))\n    write_trial_rows(out, E, recs, S)")


def export_trial(scope, root, input_root):
    if any(input_root.rglob(LABEL_FILE)):
        raise ValueError('The paired C32 run must be blind')
    prior = file_for(input_root, PINS['missing']['ref'], BLIND_SEAL)
    stock_seal = json.loads(checked(prior, PINS['missing']['seal']))
    archived = json.loads(checked(prior.with_name(SOURCES), PINS['missing']['files'][SOURCES]))
    stock = scope['ENG']
    fixed = json.loads((root / 'eng_lists.json.guarded.json').read_bytes())
    ids = scope['E004_PREFLIGHT']['input_ids']
    query = sha256((Path(scope['COMP']) / 'test.parquet').read_bytes()).hexdigest()
    if (not scope['IS_RERUN'] or query != QUERY_PIN or stock_seal['query_sha256'] != QUERY_PIN
            or stock_seal['roster_sha256'] != ROSTER_PIN or len(ids) != CASES
            or roster(ids) != ROSTER_PIN or set(archived) != set(ids) or not set(stock) <= set(ids)
            or not set(fixed) <= set(stock) or 'Tesla T4' not in scope['E004_PREFLIGHT']['gpu']
            or any(stock.get(mid, {}).get('smiles', []) != archived[mid]['engine2'] for mid in ids)
            or not fixed or any(r['ce_missing'] != 1 or r['ce_mixed'] != 0 for r in fixed.values())
            or (root / 'submission.csv').exists()):
        raise ValueError('Paired C32 replay failed archive ordering or missing-CE input parity')
    rows = {}
    for mid in ids:
        old = archived[mid]['engine2']
        guard = fixed.get(mid)
        rows[mid] = dict(stock=old, guarded=guard['smiles'] if guard else old,
                         finite_logits=None if guard is None else [guard['stock_finite'], guard['guarded_finite']])
    report = write_json(root / REPORT, rows)
    print(write_json(root / SEAL, dict(status='sealed', query_sha256=query, roster_sha256=ROSTER_PIN,
              stock_prediction_sha256=PINS['missing']['seal'], stock_source_sha256=PINS['missing']['files'][SOURCES],
              report_sha256=report, cases=CASES, recomputed=len(fixed),
              recovered=sum(r['stock_finite'] is False and r['guarded_finite'] is True for r in fixed.values()),
              changed_orders=sum(r['stock'] != r['guarded'] for r in rows.values()), stock_parity=True,
              no_labels=True, competition_submission=False)), flush=True)


def grade(inputs, out, ref, pin):
    from rdkit import RDLogger, rdBase

    path = file_for(inputs, ref, SEAL)
    seal = json.loads(checked(path, pin))
    rows = json.loads(checked(path.with_name(REPORT), seal['report_sha256']))
    if (seal['status'] != 'sealed' or seal['query_sha256'] != QUERY_PIN or seal['roster_sha256'] != ROSTER_PIN
            or seal['stock_prediction_sha256'] != PINS['missing']['seal'] or not seal['stock_parity']
            or seal['competition_submission'] or not seal['no_labels'] or len(rows) != CASES
            or roster(rows) != ROSTER_PIN or rdBase.rdkitVersion != '2026.03.3'):
        raise ValueError('The exact blind C32 trial must be sealed before grading')
    exposure = file_for(inputs, PINS['exposure_ref'], EXPOSURE_FILE)
    audit = json.loads(checked(exposure, PINS['exposure']))
    eligible = json.loads(checked(exposure.with_name(audit['eligible_ids']['file']), PINS['eligible']))
    label = file_for(inputs, LABEL_REF, LABEL_MANIFEST)
    manifest = json.loads(checked(label, LABEL_MANIFEST_PIN))
    labels = list(csv.DictReader(StringIO(checked(label.with_name(LABEL_FILE), LABEL_PIN).decode())))
    if (audit['status'] != 'AUDITED' or audit['blind_roster_sha256'] != ROSTER_PIN
            or manifest['cohort_roster_sha256'] != ROSTER_PIN
            or len(eligible) != 42 or len(set(eligible)) != 42 or not set(eligible) <= rows.keys()
            or [r['molecule_id'] for r in labels] != list(rows)):
        raise ValueError('The independently audited CASMI 42-case cohort differs')
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    pairs = []
    for label in labels:
        mid = label['molecule_id']
        if mid not in eligible:
            continue
        truth = identify(label['truth_smiles'])
        if truth is None:
            raise ValueError(f'Cannot resolve truth on {mid}')
        ranks = {}
        for arm in ARMS:
            ranks[f'{arm}_c32'] = next((i for i, s in enumerate(rows[mid][arm], 1) if identify(s) == truth), 0)
        pairs.append(dict(molecule_id=mid, **ranks))
    write_json(out / RESULT, dict(status='scored', scope='C32 only', cases=len(pairs), seal_sha256=pin,
               eligible_sha256=PINS['eligible'], scores=score_stage(pairs, 'c32'), ranks=pairs))


def build(out, owner, parent=None, prediction=None, pin=None):
    pins = trace.input_pins()
    constants = {n: getattr(baseline, n) for n in ('BLIND_SEAL', 'CASES', 'QUERY_PIN', 'ROSTER_PIN', 'EXPOSURE_FILE',
                                                  'LABEL_REF', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_FILE', 'LABEL_PIN')}
    constants.update(REPORT=REPORT, RESULT=RESULT, SEAL=SEAL, SOURCES=SOURCES, PINS=pins, ARMS=('stock', 'guarded'))
    shared = '\n\n'.join(('from hashlib import sha256\nfrom pathlib import Path\nimport json',
                         '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                         *(getsource(fn) for fn in (checked, file_for, trace.write_json, trace.roster))))
    slug = SLUG
    if parent is not None:
        parent_raw = checked(parent / 'experiment.ipynb', PARENT_SOURCE_PIN)
        book = json.loads(parent_raw)
        meta = json.loads(checked(parent / 'kernel-metadata.json', PARENT_META_PIN))
        inventory = json.loads((REFS / '075-v80-official-input-custody-2026-11-28.json').read_bytes())['catalog_observation']
        versions = inventory['dataset_versions']
        training = inventory['training_kernel']
        if (inventory['status'] != 'NO_CATALOG_UPDATE_AFTER_BASELINE_RUN' or set(meta['dataset_sources']) != versions.keys()
                or meta['kernel_sources'][0] != training['ref'] or not meta['is_private'] or meta['enable_internet']):
            raise ValueError('Cannot pin the original offline C32 inputs')
        meta['dataset_sources'] = [f"{ref}/{versions[ref]['version']}" for ref in meta['dataset_sources']]
        meta['kernel_sources'][0] = f"{training['ref']}/{training['current_version']}"
        bundle = ''.join(book['cells'][4]['source'])
        old_inner = zlib.decompress(base64.b64decode(archived_literal(bundle, 'FROZEN_B64')[1], validate=True))
        if sha256(old_inner).hexdigest() != INNER_PIN:
            raise ValueError('The paired replay needs the exact CASMI inner pipeline')
        inner = json.loads(old_inner)
        cell = ''.join(inner['cells'][32]['source'])
        token, modules = archived_literal(cell, 'ENG_FILES')
        modules['casmi_engine.py'] = pair_engine(modules['casmi_engine.py'])
        compile(modules['casmi_engine.py'], 'casmi_engine.py', 'exec')
        cell = replace_once(cell, token, repr(modules))
        expressions = [node.value.args[0] for node in ast.parse(cell).body if isinstance(node, ast.Expr)
                       and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                       and node.value.func.attr == 'write']
        runner, = expressions
        edited = pair_runner(ast.literal_eval(runner))
        insertion = '    write_trial_rows(out, E, recs, S)'
        helper = getsource(write_trial_rows)
        edited = replace_once(edited, "if __name__ == '__main__':", helper + "\n\nif __name__ == '__main__':")
        if insertion not in edited:
            raise ValueError('The paired C32 export hook is missing')
        compile(edited, 'eng_runner.py', 'exec')
        cell = replace_once(cell, ast.get_source_segment(cell, runner), repr(edited))
        compile(cell, 'inner:32', 'exec')
        inner['cells'][32]['source'] = cell.splitlines(keepends=True)
        raw = json.dumps(inner, ensure_ascii=False, separators=(',', ':')).encode()
        for name, value in (('FROZEN_B64', base64.b64encode(zlib.compress(raw, 9)).decode()),
                            ('FROZEN_SHA256', sha256(raw).hexdigest())):
            bundle = replace_once(bundle, archived_literal(bundle, name)[0], repr(value))
        book['cells'][4]['source'] = bundle.splitlines(keepends=True)
        original_runner, = [ast.literal_eval(n.value) for n in ast.parse(bundle).body if isinstance(n, ast.Assign)
                            and len(n.targets) == 1 and isinstance(n.targets[0], ast.Subscript)
                            and getattr(n.targets[0].value, 'id', None) == 'MODULES'
                            and ast.literal_eval(n.targets[0].slice) == 'runner.py']
        runtime = replace_once(original_runner, "enumerate(json.loads(source.read_text())['cells'])",
                               "enumerate(json.loads(source.read_text())['cells'][:33])")
        runtime = shared + '\n\n' + getsource(export_trial) + '\n\n' + runtime[:runtime.index(
            "    assert 'candidate_promotion_evidence'")] + "    export_trial(scope, root, Path('/kaggle/input'))\n"
        driver = (f"MODULES['runner.py'] = {runtime!r}\nMODULE_SHA256['runner.py'] = {sha256(runtime.encode()).hexdigest()!r}\n"
                  'materialise_sources()\n'
                  'run_stage([sys.executable, CODE / "runner.py", FROZEN, FROZEN_SHA256, ROOT],\n'
                  '          ROOT / "casmi2022_v80_c32_ce_guard.log", "Paired C32 collision energy guard")\n')
        compile(runtime, slug, 'exec')
        book['cells'] = book['cells'][:6] + [dict(id='casmi2022-v80-c32-ce', cell_type='code', execution_count=None,
                                              metadata={}, outputs=[], source=driver.splitlines(keepends=True))]
        for i, cell in enumerate(book['cells']):
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), f'{slug}:{i}', 'exec')
        meta['kernel_sources'].append(pins['missing']['ref'])
        code = serialize(book)
        if len(code) >= 1_000_000:
            raise ValueError('Kaggle notebook source is too large')
    else:
        slug += '-score'
        common = run_path(str(HERE.parent / 'virtual_np/build.py'))
        runtime = '\n\n'.join((shared, 'import csv, subprocess, sys\nfrom io import StringIO\nfrom math import fsum\n'
                               'from collections import Counter\nfrom functools import lru_cache', common['METRIC_BOOTSTRAP'],
                               functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                               getsource(trace.score_stage).replace('missing', 'stock').replace('measured', 'guarded'),
                               getsource(grade),
                               f'grade(Path("/kaggle/input"), Path("/kaggle/working"), {prediction!r}, {pin!r})'))
        compile(runtime, slug, 'exec')
        meta = dict(code_file='run.py', language='python', kernel_type='script', is_private=True,
                    enable_gpu=False, enable_internet=False, competition_sources=[], model_sources=[],
                    dataset_sources=[f"{common['WHEEL']}/1"], docker_image=common['IMAGE'],
                    kernel_sources=[prediction, pins['exposure_ref'], baseline.LABEL_REF])
        code = runtime.encode()
    meta.update(id=f'{owner}/{slug}', title=slug)
    options = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / meta['code_file']).write_bytes(code)
    (out / 'kernel-metadata.json').write_bytes(options)
    return dict(ref=meta['id'] + '/1', code_sha256=sha256(code).hexdigest(),
                metadata_sha256=sha256(options).hexdigest(), bytes=len(code), competition_submission=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    cli.add_argument('--owner', default='jiyujia')
    cli.add_argument('--parent', type=Path)
    cli.add_argument('--prediction')
    cli.add_argument('--seal-pin')
    arg = cli.parse_args()
    if bool(arg.parent) == bool(arg.prediction and arg.seal_pin):
        cli.error('Choose the parent notebook for the blind phase or an exact prediction ref and seal for grading')
    print(json.dumps(build(arg.out, arg.owner, arg.parent, arg.prediction, arg.seal_pin), indent=2))
