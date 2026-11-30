"""Replay the frozen RIKEN80 C49 reserve through original E006 and C53 on Kaggle CPU."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import dedent

from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import riken80_v80_c49_reserve as reserve
from v80_depth_forward import MODEL_PINS


HERE = Path(__file__).resolve().parent
SLUG = reserve.SLUG + '-stage-replay'
RESULT = 'riken80_c49_stage_replay.json'
ARMS_FILE = 'riken80_c49_stage_arms.json'
ASSET = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
E006_SHA = '2d81bd3309ee74186559a7085d7a9c2f413c2e3a795601f2c3daca5130f800dd'
C53_SHA = 'b4736fff5eacdd80110aa619237d6903b5e334ff059b2b88437e1c1eb5a0a22f'
AUDIT_PINS = {
    'rank2_overlay.json': 'e75faaf79bfffccba472131b606dad1632141c6399a611534e03579f527f1d1e',
    'experiment_verification.json': 'c7f8c2d60cd713967b88d24cfadd5e8e440687c207271ca062d29b636980594c',
    'experiment_audit_factorial.json': '1018b7fbf943ddeebb3696200d40ada83a495efa452f06304ec21232f69066a1',
}


def verified_module(name, folder, filename, pin):
    path, = {p.resolve() for p in inputs.rglob(filename) if ASSET.split('/')[1] in p.parts
             and folder in p.parts}
    checked(path, pin)
    sys.path.append(str(path.parent))
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_stage(path, pin):
    raw = checked(path, pin)
    frame = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False)
    if (list(frame.columns) != ['molecule_id', 'smiles'] or not frame.molecule_id.is_unique
            or not frame.smiles.map(lambda value: 1 <= len(value.split(';')) <= 25).all()):
        raise ValueError(f'Invalid archived stage table: {path.name}')
    return raw, {mid: answer.split(';') for mid, answer in frame.itertuples(index=False)}


def serialize(slates):
    return pd.DataFrame(((mid, ';'.join(slate)) for mid, slate in slates.items()),
                        columns=['molecule_id', 'smiles']).to_csv(index=False).encode()


def rank2(slates, scope):
    with TemporaryDirectory(prefix='c49-rank2-', dir=out) as temporary:
        root, previous = Path(temporary), Path.cwd()
        path = root / 'submission.csv'
        path.write_bytes(serialize(slates))
        try:
            os.chdir(root)
            report = _rank2_overlay(scope)
        finally:
            os.chdir(previous)
        if report['status'] != 'ok' or report['rows'] != len(slates):
            raise ValueError('The original C53 overlay did not succeed')
        return read_stage(path, report['submission_sha256'])


def source_scope(e004, lanes, audits):
    chem = verified_module('chem', 'casmi26-v3-models', 'chem.py', CHEM_PIN)
    models = {}
    for kind, (directory, filename, pins) in MODEL_PINS.items():
        models[kind + '_fuse'] = verified_module(kind + '_fuse', directory, filename, pins[filename])
    return dict(ENG=e004['engine2'], PREFUSION_LISTS=e004['prefusion'],
                ALPHA=ALPHA, KRR=KRR, ICE_LAM=ICE_LAM, GL_LAM=GL_LAM, chem=chem,
                ICE_SCORES=lanes['ice'], gl_of=gl_of, _form2=_form2,
                N1_GL_MIDS={mid for mid, audit in audits.items() if audit['n1_proxy']},
                metric_identity=metric_identity, metric_fusion=metric_fusion, safe_extend=safe_extend,
                **models)


def check_fusion(mid, plan, scope):
    engine = scope['ENG'].get(mid)
    if not engine or not engine.get('smiles') or mid not in scope['PREFUSION_LISTS']:
        return
    first = [s for s in scope['PREFUSION_LISTS'][mid] if s and s != 'CCO']
    candidates, scores, _ = metric_fusion(first, engine['smiles'], metric_identity,
                                          alpha=ALPHA, offset=KRR, limit=WIDTH)
    if candidates != plan['input_stock'] or scores != plan['rrf']:
        raise ValueError("The sealed C49 merge differs from the author's exact source")


def treatment_scope(scope, plan, replacement):
    def replace(first, second, identity, **kwargs):
        candidates, scores, collapsed = metric_fusion(first, second, identity, **kwargs)
        if candidates != plan['input_stock'] or scores != plan['rrf']:
            raise ValueError('The frozen slot replacement cannot reproduce its C49 origin')
        return replacement, scores, collapsed

    return dict(scope, metric_fusion=replace)


def run_replay():
    from rdkit import rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The exact competition chemistry is required')
    blind = file_for(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(blind, BLIND_PIN))
    if seal != BLIND_RECEIPT:
        raise ValueError('The frozen nomination receipt differs')
    plan = json.loads(checked(blind.with_name(PLAN), seal['plan_sha256']))
    archive = file_for(inputs, CONFIG['archive'], 'pc_guard_gpu_archive.json').parent
    manifest = json.loads(checked(archive / 'pc_guard_gpu_archive.json', CONFIG['gpu']))
    if (manifest['query_sha256'], manifest['cases'], manifest['scans']) != (
            CONFIG['query'], CONFIG['cases'], CONFIG['scans']):
        raise ValueError('The original frozen GPU run differs')

    e004_report = json.loads(checked(archive / E004, manifest['hashes'][E004]))
    early_pin = manifest['hashes'][EARLY]
    e004 = json.loads(checked(archive / EARLY, early_pin))
    if (e004_report['experiment'], e004_report['hashes'][EARLY], early_pin) != (
            'E004', seal['early_sha256'], seal['early_sha256']):
        raise ValueError('The original C49 input is not bound to E004')
    hashes = e004_report['hashes']
    reference_raw, reference = read_stage(archive / 'submission_reference.csv', hashes['submission_reference.csv'])
    c49_raw, c49 = read_stage(archive / 'submission_e004_control.csv', hashes['submission.csv'])
    c52_raw, c52 = read_stage(archive / 'submission_e006_control.csv', E006_SHA)
    receipts = {name: json.loads(checked(archive / name, pin)) for name, pin in AUDIT_PINS.items()}
    rank2_report = receipts['rank2_overlay.json']
    if (rank2_report['control_sha256'] != E006_SHA or rank2_report['status'] != 'ok'
            or rank2_report['submission_sha256'] != C53_SHA):
        raise ValueError('The archived C53 report differs from the original run')
    c53_raw, c53 = read_stage(archive / 'submission_baseline0465.csv', C53_SHA)
    experiment = receipts['experiment_verification.json']
    audit = receipts['experiment_audit_factorial.json']
    audit_rows = audit.pop('rows')
    audit_by_id = {row['molecule_id']: row for row in audit_rows}
    active = set(e004_report['processed_ids'])
    if (audit != experiment or experiment['experiment'] != 'E006' or experiment['window'] != WIDTH
            or experiment['ice_fallback'] is not True or experiment['same_run_control_reconstructed'] is not True
            or experiment['control_sha256'] != hashes['submission.csv']
            or experiment['submission_sha256'] != E006_SHA
            or set(experiment['processed_ids']) != active
            or not (list(reference) == list(c49) == list(c52) == list(c53) == list(audit_by_id))
            or not (reference.keys() == plan.keys() == e004['prefusion'].keys() == e004['engine2'].keys())
            or len(audit_rows) != len(reference) or len(reference) != seal['cases'] or not active <= plan.keys()
            or Counter(row['reason'] for row in plan.values()) != seal['counts']):
        raise ValueError('The pre-overlay, paired control and treatment records do not agree')

    global GL_SCORES
    lanes = {}
    for model in ('ice', 'gl'):
        names = [f'{model}_work/{model}_{suffix}' for suffix in ('in.json', 'out.json', 'out.json.meta.json')]
        request, scores, meta = [json.loads(checked(archive / name, CONFIG['native_pins'][name]))
                                 for name in names]
        if e004_report['stages'][model] != meta or meta['status'] != 'ok':
            raise ValueError(f'The original E004 receipt does not bind the {model} worker')
        requested = {row['mid']: set(row['cands']) for row in request}
        if len(request) != len(requested) or not scores.keys() <= requested.keys() <= plan.keys() or any(
                not isinstance(row, dict) or not row.keys() <= requested[mid] for mid, row in scores.items()):
            raise ValueError(f'The original {model} worker response is incomplete')
        lanes[model] = scores
    GL_SCORES = lanes['gl']
    scope = source_scope(e004, lanes, audit_by_id)
    if scope['N1_GL_MIDS'] or experiment['n1_challenger']['proxy_covered_molecules'] != 0:
        raise ValueError('The exact H1 run must have no N1 proxy scores')

    stock49, stock52, coverage = {}, {}, Counter()
    for mid, original in reference.items():
        audit = audit_by_id[mid]
        processed = mid in active
        if audit['processed'] is not processed:
            raise ValueError('The original active roster disagrees with the factorial audit')
        check_fusion(mid, plan[mid], scope)
        stock49[mid], _ = rerank_row(scope, mid, original, window=WIDTH, ice_fallback=False, processed=processed)
        if stock49[mid] != c49[mid]:
            raise ValueError('Original E004 row differs before any nomination is applied')
        if audit['branch'] == 'frag_gap':
            # The archived E006 row has the same order as the independently replayed E004 row.
            if stock49[mid] != c52[mid] or audit['changed'] or audit['changed_top1']:
                raise ValueError('The untouched C51 fragment-gap branch requires original transient scores')
            stock52[mid] = c52[mid]
            coverage['archived_fragment_gap'] += 1
        else:
            stock52[mid], replayed = rerank_row(scope, mid, original, window=WIDTH,
                                                ice_fallback=True, processed=processed)
            replayed.update(changed=stock52[mid] != stock49[mid],
                            changed_top1=stock52[mid][:1] != stock49[mid][:1])
            if replayed != audit:
                raise ValueError('Original C52 factorial row audit differs')
            coverage['replayed_c52'] += 1
    replay53, stock53 = rank2(stock52, scope)
    if serialize(stock49) != c49_raw or serialize(stock52) != c52_raw or replay53 != c53_raw:
        raise ValueError('Byte parity failed for original E004, E006 or the C53 baseline')

    treatments = {name: {'c49': dict(stock49), 'c52': dict(stock52)} for name in ARMS if name != 'input_stock'}
    for mid, row in plan.items():
        variants = stage_arms(row, metric_identity)
        if not row['selection']:
            continue
        audit = audit_by_id[mid]
        if not (audit['processed'] and not audit['n1_proxy'] and audit['branch'] == 'glacier'):
            raise ValueError('A frozen nomination lacks exact stock replay and paired H1 evidence')
        for name, stages in treatments.items():
            donor = row['selection']['donors'][name]
            if not all(finite_score(lane.get(mid, {}).get(donor)) for lane in lanes.values()):
                raise ValueError('A frozen nomination lacks its finite paired native scores')
            altered = treatment_scope(scope, row, variants[name])
            for stage, fallback in (('c49', False), ('c52', True)):
                changed, trace = rerank_row(altered, mid, reference[mid], window=WIDTH,
                                            ice_fallback=fallback, processed=True)
                identities = [metric_identity(literal) for literal in changed]
                if (trace['branch'] != 'glacier' or trace['candidate_count'] != WIDTH
                        or None in identities or len(identities) != len(set(identities))):
                    raise ValueError('The nominated row left the original H1 ranking branch')
                stages[stage][mid] = changed
    stock = dict(c49=stock49, c52=stock52, c53=stock53)
    summary = {}
    for name, stages in treatments.items():
        _, stages['c53'] = rank2(stages['c52'], scope)
        summary[name] = {}
        for stage, slates in stages.items():
            changes = [mid for mid in slates if slates[mid] != stock[stage][mid]]
            if any(not plan[mid]['selection'] for mid in changes):
                raise ValueError('The treatment touched a row outside the frozen nominations')
            summary[name][stage] = dict(changed=len(changes),
                                        top1_changed=sum(slates[mid][0] != stock[stage][mid][0] for mid in changes),
                                        nominee_retained=sum(metric_identity(row['selection']['donors'][name]) in
                                                             set(map(metric_identity, slates[mid]))
                                                             for mid, row in plan.items() if row['selection']))

    arms_pin = emit(out / ARMS_FILE, dict(input_stock=stock, **treatments))
    report = dict(status='sealed', scope='C49 E004, C52 E006 and C53 original rank-2 lists',
                  blind_seal_sha256=BLIND_PIN, blind_plan_sha256=seal['plan_sha256'], arm_lists_sha256=arms_pin,
                  archive=CONFIG['archive'], archive_manifest_sha256=CONFIG['gpu'], cases=len(reference),
                  nominations=seal['counts']['nominated'], stock_byte_parity=True,
                  stock_coverage=dict(coverage, replayed_c49=len(stock49), replayed_c53=len(stock53)),
                  stock_hashes=dict(c48=sha256(reference_raw).hexdigest(), c49=sha256(c49_raw).hexdigest(),
                                    c52=E006_SHA, c53=C53_SHA),
                  arms=summary, no_labels=True, new_model_requests=0, competition_submission=False)
    report_pin = emit(out / RESULT, report)
    print(json.dumps(dict(result_sha256=report_pin, report=report), allow_nan=False), flush=True)


def authored_source(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != reserve.PARENT_SHA256:
        raise ValueError('The exact published v80 notebook is required')
    outer = json.loads(raw)
    payload, = (node.value for node in ast.parse(''.join(outer['cells'][4]['source'])).body
                if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == 'FROZEN_B64')
    book = json.loads(base64.b64decode(ast.literal_eval(payload), validate=True))

    def read(cell):
        return ''.join(book['cells'][cell]['source'])

    def statements(cell, names):
        source = read(cell)
        selected = [ast.get_source_segment(source, node) for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name in names]
        if len(selected) != len(names):
            raise ValueError('The original ranking function signatures differ')
        return selected

    factorial = read(52)
    entry = ast.parse(factorial).body[0]
    row_source = [dedent('\n'.join(factorial.splitlines()[node.lineno - 1:node.end_lineno]))
                  for node in entry.body if isinstance(node, ast.FunctionDef)
                  and node.name in ('_finite_coverage', 'rerank_row')]
    if len(row_source) != 2:
        raise ValueError('The original E006 row path differs')
    formula_imports = [ast.get_source_segment(read(45), node) for node in ast.parse(read(45)).body
                       if isinstance(node, ast.ImportFrom) and any(a.asname in ('_CMF2', '_Ch2') for a in node.names)]
    return '\n\n'.join((read(47), *formula_imports, *statements(45, ('_form2',)),
                        *statements(41, ('gl_of',)), reserve.metric_source(path),
                        *row_source, *statements(53, ('_rank2_overlay',))))


def build(author, out):
    receipt = json.loads((reserve.split.REFS / '075-riken80-v80-c49-reserve-blind-2026-11-30.json').read_bytes())
    blind = receipt['result']
    if ((receipt['status'], receipt['kaggle_status'], receipt['ref'], blind['cases'], blind['scans'],
         blind['no_labels'], blind['policy']) != ('VERIFIED_BLIND', 'COMPLETE',
                                                  f'{reserve.OWNER}/{reserve.SLUG}/1', 80, 212, True, reserve.POLICY)
            or blind['counts'].get('nominated') != 31):
        raise ValueError('The received fixed C49 blind cohort is required')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: getattr(reserve, name) for name in ('ARMS', 'ORIGINAL_LIMIT', 'PLAN', 'SEAL', 'WIDTH')}
    constants.update(EARLY=reserve.archive.EARLY, E004=reserve.archive.E004, CONFIG=blind['config'],
                     ASSET=ASSET, E006_SHA=E006_SHA, C53_SHA=C53_SHA, AUDIT_PINS=AUDIT_PINS, RESULT=RESULT,
                     ARMS_FILE=ARMS_FILE, BLIND_REF=receipt['ref'], BLIND_PIN=receipt['aggregate_sha256'],
                     BLIND_RECEIPT=blind, MODEL_PINS=MODEL_PINS,
                     CHEM_PIN='99474f23d8a67040b0c0f8c70e73592a6f7f656f50103e350ca473451e2169f1',
                     ALPHA=0.6, KRR=3.0, ICE_LAM=1.0, GL_LAM=1.0)
    prelude = ('import json, math, os, subprocess, sys\nimport pandas as pd\nfrom collections import Counter\n'
               'from functools import lru_cache\nfrom hashlib import sha256\n'
               'from importlib.util import module_from_spec, spec_from_file_location\n'
               'from io import BytesIO\nfrom math import isfinite\nfrom pathlib import Path\n'
               'from tempfile import TemporaryDirectory\ninputs = Path("/kaggle/input")\n'
               'out = Path("/kaggle/working")')
    helpers = (functions(HERE / 'sim_pair_real_blind.py', ('checked', 'file_for')),
               functions(HERE / 'e18096_v80_c41_physical_head.py', ('formula',)),
               functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
               getsource(reserve.stage_arms), getsource(reserve.archive.emit))
    own = (verified_module, read_stage, serialize, rank2, source_scope, check_fusion, treatment_scope, run_replay)
    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
                           *helpers, authored_source(author), *map(getsource, own), 'run_replay()\n'))
    compile(runtime, SLUG, 'exec')
    metadata = dict(id=f'{reserve.OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                    competition_sources=[], kernel_sources=[blind['config']['archive'], receipt['ref']],
                    dataset_sources=[common['WHEEL'] + '/1', ASSET], docker_image=common['IMAGE'])
    return write_package(out, metadata, runtime.encode(),
                         dict(outputs=[RESULT, ARMS_FILE], labels_mounted=False,
                              new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--author', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
