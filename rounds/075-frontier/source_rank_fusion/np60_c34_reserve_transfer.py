"""Package blind NP60 C34 forward inference and its independent score on Kaggle CPU."""

import argparse
import ast
import base64
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from inspect import getsource
from io import BytesIO, StringIO
import json
from math import fsum, isfinite
from pathlib import Path
import re
from runpy import run_path
import zlib


HERE = Path(__file__).resolve().parent
VIRTUAL = HERE.parent / 'virtual_np'
REFS = HERE.parents[2] / 'data/references'
LABEL_SOURCE = Path('/private/tmp/enveda-075-0511-np60-top5-score/score.py')
LABEL_PIN = 'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'
SLUG = 'enveda-075-np60-c34-reserve-transfer'
ARCHIVE = 'jiyujia/enveda-075-0511-np60-native-top5/1'
JOINT = 'jiyujia/enveda-075-npx-vt-c41-joint/1'
ARCHIVE_SEAL = 'np60_koushik_seal.json'
JOINT_SEAL = 'npx_vt_c41_joint_seal.json'
JOINT_PREDICTIONS = 'npx_vt_c41_joint_predictions.json'
DEPTH_SEAL = 'np60_c34_reserve_export_seal.json'
DEPTH = 'np60_pc_depth.json'
PREDICTIONS = 'np60_c34_reserve_predictions.json'
SEAL = 'np60_c34_reserve_transfer_seal.json'
RESULT = 'np60_c34_reserve_transfer_result.json'
ROWS = 'np60_c34_reserve_transfer_rows.csv'
ASSETS = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
FROZEN_SOURCE = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
CASES, BUDGET = 60, 25
MODELS = ('ice', 'gl')
PRIMARY, TAIL = 'pareto_at6', 'pareto_at25'
ARMS = ('stock', 'v4', PRIMARY, TAIL)
LIBRARY = .825


def read_joint(inputs, pins):
    path = mounted(inputs, JOINT, JOINT_SEAL)
    seal = json.loads(checked(path, pins['joint']))
    source = seal['source_pins']['np60']
    if (seal['status'] != 'sealed' or seal['cases']['np60'] != CASES
            or seal['prediction_sha256'] != pins['joint_orders'] or source['gpu_ref'] != ARCHIVE
            or source['gpu_seal'] != pins['archive'] or source['query_sha256'] != pins['query']):
        raise ValueError('The NP60 v4 replay does not bind the original GPU archive')
    replay = json.loads(checked(path.with_name(JOINT_PREDICTIONS), pins['joint_orders']))
    orders = replay['predictions']['np60']
    actions = replay['actions']['np60']
    if (len(orders) != CASES or orders.keys() != actions.keys()
            or any(type(row.get('protected')) is not bool for row in actions.values())):
        raise ValueError('Unexpected NP60 v4 prediction or protection roster')
    return orders, actions


def read_original(inputs, pins):
    import pyarrow.parquet as pq

    path = mounted(inputs, ARCHIVE, ARCHIVE_SEAL)
    raw = path.parent
    seal = json.loads(checked(path, pins['archive']))
    if (seal['status'] != 'sealed' or seal['queries'] != CASES or seal['queries_sha256'] != pins['query']
            or {k: seal['hashes'][k] for k in pins['slates']} != pins['slates']):
        raise ValueError('Unexpected archived NP60 source receipt')
    stock, pre_vt = (submission_slates(checked(raw / name, pins['slates'][name]))
                     for name in ('koushik_stock.csv', 'submission_before_vt.csv'))
    pc, sources, vt, provenance = (json.loads(checked(raw / name, pins['inputs'][name])) for name in
                                    ('pc_lists.json', 'four_source_lists.json', 'vt_lists.json',
                                     'final_top5_c41_provenance.json'))
    features = pq.read_table(BytesIO(checked(raw / 'frozen_candidate_evidence.parquet',
                                             pins['inputs']['frozen_candidate_evidence.parquet'])),
                             columns=['molecule_id', 'library_max', 'proxy_gl', 'processed']).to_pylist()
    library, proxies = {}, set()
    for row in features:
        if row['processed'] is True:
            mid, value = row['molecule_id'], row['library_max']
            if type(value) in (int, float) and isfinite(value):
                library[mid] = max(value, library.get(mid, value))
            if row['proxy_gl'] is not False:
                proxies.add(mid)
    if (len(stock) != CASES or stock.keys() != pre_vt.keys() or stock.keys() != sources.keys()
            or stock.keys() != provenance['library'].keys() or not library.keys() <= stock.keys()
            or any(abs(value - provenance['library'][mid]) > 1e-7 for mid, value in library.items())):
        raise ValueError('Unexpected original candidate or library roster')
    known = {}
    for mid in stock:
        if set(sources[mid]) != {'main', 'prefusion', 'engine2', 'pubchem'} or mid not in vt:
            continue
        branches = [stock[mid], pre_vt[mid], vt[mid]['smiles'], *sources[mid].values()]
        if all(isinstance(branch, list) for branch in branches):
            known[mid] = [value for branch in branches for value in branch]
    requests, scores, metadata = {}, {}, {}
    for kind in MODELS:
        work = raw / f'{kind}_work'
        for name in (f'{kind}_in.json', f'{kind}_out.json', f'{kind}_out.json.meta.json'):
            artifact = work / name
            checked(artifact, provenance['file_sha256'][str(artifact.relative_to(raw))])
        requests[kind], scores[kind], metadata[kind] = read_native(kind, work)
    return stock, pc, known, library, proxies, requests, scores, metadata


def read_depth(inputs, ref, pin, pins, pc):
    path = mounted(inputs, ref, DEPTH_SEAL)
    seal = json.loads(checked(path, pin))
    depth = json.loads(checked(path.with_name(DEPTH), seal['depth_sha256']))
    if (seal['status'] != 'sealed' or seal['archive_ref'] != ARCHIVE or seal['archive_seal_sha256'] != pins['archive']
            or seal['original_pc_sha256'] != pins['inputs']['pc_lists.json'] or seal['query_sha256'] != pins['query']
            or seal['cases'] != CASES or seal['depth_limit'] != 100 or seal['no_labels'] is not True
            or seal['exported_cases'] != len(depth)
            or not depth.keys() <= pc.keys() or not len(depth) <= seal['exact_head_cases'] <= CASES
            or any(seal['source_pins'].get(name) != pin for name, pin in pins['inputs'].items())
            or seal['tail_candidates'] != sum(len(row['pc'][25:]) for row in depth.values())):
        raise ValueError('The depth export does not bind the exact original NP60 head')
    for mid, row in depth.items():
        original = pc[mid]
        if (len(original['pc']) != BUDGET or not 26 <= len(row['pc']) <= 100 or row['target'] != original['target']
                or any(row[key][:BUDGET] != original[key] for key in ('pc', 'pc_fz', 'pc_keys'))):
            raise ValueError(f'Depth export changed the original NP60 head at {mid}')
    return depth, seal


def forward(plan, inputs, out, spectra_bytes):
    from tempfile import TemporaryDirectory

    from native_cpu import predict
    from native_site import _claw_preseed_site
    from v80_depth_forward import mounted_models, wrapper_wire

    request = out / 'np60_c34_reserve_request.json'
    wire = wrapper_wire(plan, request, spectra_bytes)
    items = json.loads(wire)
    scores = {m: {} for m in MODELS}
    metadata = {}
    budget = dict(queries=len(items), anchors=sum(len(row['anchors']) for row in plan['queries'].values()),
                  candidates=sum(len(row['candidates']) for row in plan['queries'].values()),
                  candidate_spectra_per_model=sum(len(item['cands']) * len(item['spectra']) for item in items))
    if items:
        packages = mounted_models(inputs)
        with TemporaryDirectory(prefix='np60-c34-reserve-') as scratch:
            site = Path(scratch) / 'site'
            _claw_preseed_site(str(packages['ice']), str(site))
            for model in MODELS:
                scores[model], metadata[model] = predict(model, packages[model], packages['ice'], items, out, site)
                actual = out / f'{model}_work' / f'{model}_in.json'
                if actual.read_bytes() != wire:
                    raise ValueError(f'The sealed NP60 {model} spectra changed before physical scoring')
    return scores, metadata, budget, sha256(wire).hexdigest()


def predict_run(inputs, out, pins, depth_ref, depth_pin):
    from functools import partial

    from rdkit import RDLogger
    from v80_depth_apply import apply_depth_scores
    from v80_depth_requests import prepare_depth_requests

    RDLogger.DisableLog('rdApp.*')
    stock, pc, known, library, proxies, requests, archived, original_models = read_original(inputs, pins)
    joint, actions = read_joint(inputs, pins)
    depth, depth_seal = read_depth(inputs, depth_ref, depth_pin, pins, pc)
    if stock.keys() != joint.keys() or any(joint[mid]['stock'] != order for mid, order in stock.items()):
        raise ValueError('The original NP60 stock and v4 archive disagree about the control rows')
    base = {mid: row['joint_unrestricted'] for mid, row in joint.items()}
    guarded = {mid for mid in base if actions[mid]['protected'] is False and library.get(mid, 1) < LIBRARY}
    identify = identity_function()
    spectra_bytes = partial(spectral_array_bytes, allow_empty=True)
    plan = prepare_depth_requests(base, guarded, pc, depth, known, requests['ice'], requests['gl'], archived['ice'],
                                  archived['gl'], identify=identify, formula=formula, spectral_array_bytes=spectra_bytes,
                                  gl_proxy_mids=proxies)
    out.mkdir(parents=True, exist_ok=True)
    scores, models, budget, request_pin = forward(plan, inputs, out, spectra_bytes)
    ranked, counts, changes = apply_depth_scores(base, plan, scores['ice'], scores['gl'], guarded=guarded,
                                                 identify=identify, formula=formula)
    rows = {}
    for mid, v4 in base.items():
        details = changes.get(mid)
        reason = plan['skipped'].get(mid)
        if mid not in guarded:
            reason = 'protected_v4' if actions[mid]['protected'] else 'unverified_or_strong_library'
        nominee = details['nominee'] if details else None
        tail = v4[:-1] + [nominee] if nominee else v4
        rows[mid] = dict(orders={'stock': stock[mid], 'v4': v4, PRIMARY: ranked[mid], TAIL: tail},
                         protected=actions[mid]['protected'], guarded=mid in guarded, requested=mid in plan['queries'],
                         reason=reason, change=details, library_max=library.get(mid))
    fingerprint = write_json(out / PREDICTIONS, rows)
    report = dict(status='sealed', cases=CASES, candidate_budget=BUDGET, primary=PRIMARY, arms=list(ARMS),
                  predictions_sha256=fingerprint, archive_ref=ARCHIVE, archive_seal_sha256=pins['archive'],
                  joint_ref=JOINT, joint_seal_sha256=pins['joint'], depth_ref=depth_ref, depth_seal_sha256=depth_pin,
                  depth_sha256=depth_seal['depth_sha256'], exact_head_cases=depth_seal['exact_head_cases'],
                  model_device='cpu', models=models, original_models=original_models, budget=budget,
                  request_sha256=request_pin, guarded=len(guarded), changes=len(changes), disposition=counts,
                  request_skips=dict(Counter(plan['skipped'].values())))
    write_json(out / SEAL, report)
    print(json.dumps(report), flush=True)


def summarize(rows):
    metrics = {arm: dict(mrr25=fsum(reciprocal(r[arm]) for r in rows) / len(rows),
                         top1=sum(r[arm] == 1 for r in rows), top5=sum(0 < r[arm] <= 5 for r in rows),
                         top25=sum(r[arm] > 0 for r in rows)) for arm in ARMS}
    comparisons = {}
    for arm, base in (('v4', 'stock'), (PRIMARY, 'v4'), (TAIL, 'v4'), (PRIMARY, TAIL)):
        paired = [dict(r, change_delta_rr=reciprocal(r[arm]) - reciprocal(r[base])) for r in rows]
        comparisons[f'{arm}_vs_{base}'] = dict(delta_mrr25=fsum(r['change_delta_rr'] for r in paired) / len(rows),
                                               gained=[r['molecule_id'] for r in rows if r[arm] and not r[base]],
                                               lost=[r['molecule_id'] for r in rows if r[base] and not r[arm]],
                                               paired_scaffold=paired_scaffold_interval(paired, 'change'))
    return dict(cases=len(rows), metrics=metrics, comparisons=comparisons)


def grade(inputs, out, ref, pin, pins, labels_bytes, controls):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    if sha256(labels_bytes).hexdigest() != LABEL_PIN:
        raise ValueError('Changed independent NP60 labels')
    labels = pq.read_table(BytesIO(labels_bytes), columns=['molecule_id', 'truth_smiles', 'truth_key', 'source',
                                                          'scaffold']).to_pylist()
    path = mounted(inputs, ref, SEAL)
    seal = json.loads(checked(path, pin))
    rows = json.loads(checked(path.with_name(PREDICTIONS), seal['predictions_sha256']))
    joint, actions = read_joint(inputs, pins)
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['primary'] != PRIMARY
            or seal['arms'] != list(ARMS) or seal['candidate_budget'] != BUDGET or seal['model_device'] != 'cpu'
            or seal['joint_ref'] != JOINT or seal['joint_seal_sha256'] != pins['joint']
            or seal['archive_ref'] != ARCHIVE or seal['archive_seal_sha256'] != pins['archive']
            or rows.keys() != joint.keys() or rows.keys() != controls.keys() or len(labels) != CASES
            or rows.keys() != {r['molecule_id'] for r in labels} or len({r['truth_key'] for r in labels}) != CASES):
        raise ValueError('The blind prediction and independently sealed labels have different inputs or rosters')
    result = []
    for label in labels:
        mid = label['molecule_id']
        truth = identify(label['truth_smiles'])
        row = rows[mid]
        orders = row['orders']
        stock, v4 = joint[mid]['stock'], joint[mid]['joint_unrestricted']
        change = row['change']
        nominee = change['nominee'] if change else None
        if (truth is None or truth[0] != label['truth_key'] or set(orders) != set(ARMS)
                or orders['stock'] != stock or orders['v4'] != v4 or row['protected'] is not actions[mid]['protected']
                or len(v4) != len(stock) or not 1 <= len(v4) <= BUDGET):
            raise ValueError(f'NP60 stock, v4 or official identity changed at {mid}')
        if nominee and (row['protected'] or not row['guarded'] or not row['requested'] or row['library_max'] >= LIBRARY
                        or len(v4) != BUDGET or not 26 <= change['original_depth'] <= 100 or change['qualified'] < 1
                        or not formula(nominee) or formula(nominee) not in {formula(s) for s in v4[:5]}
                        or identify(nominee) in {identify(s) for s in stock + v4}):
            raise ValueError(f'NP60 selected an ineligible depth nominee at {mid}')
        for name, at in ((PRIMARY, 5), (TAIL, BUDGET - 1)):
            expected = v4[:at] + [nominee] + v4[at:-1] if nominee else v4
            if orders[name] != expected or orders[name][:5] != v4[:5]:
                raise ValueError(f'NP60 changed a protected slot or candidate budget at {mid}/{name}')
        keys = {arm: list(map(identify, order)) for arm, order in orders.items()}
        if any(None in values or len(set(values)) != len(values) for values in keys.values()):
            raise ValueError(f'Invalid or duplicate candidate identity at {mid}')
        ranks = {arm: next((index for index, key in enumerate(order, 1) if key == truth), 0)
                 for arm, order in keys.items()}
        source, scaffold = label['source'], label['scaffold']
        if (source, scaffold, ranks['stock'], ranks['v4'], row['protected']) != controls[mid]:
            raise ValueError(f'The original published NP60 control ranks differ at {mid}')
        result.append(dict(molecule_id=mid, source=source, scaffold=scaffold, protected=row['protected'],
                           requested=row['requested'], changed=bool(nominee), **ranks))
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)
    groups = {group: [r for r in result if r[field]] for group, field in (('requested', 'requested'),
                                                                         ('changed', 'changed'))}
    groups['v4_misses'] = [r for r in result if not r['v4']]
    report = dict(status='scored', cases=CASES, primary=PRIMARY, prediction_ref=ref, prediction_seal_sha256=pin,
                  labels_sha256=LABEL_PIN, rows_sha256=sha256(table.read_bytes()).hexdigest(), overall=summarize(result),
                  strata={name: summarize(items) for name, items in groups.items() if items},
                  by_source={source: summarize([r for r in result if r['source'] == source])
                             for source in sorted({r['source'] for r in result})})
    write_json(out / RESULT, report)
    print(json.dumps(report['overall']), flush=True)


def receipts():
    def read(name):
        return json.loads((REFS / f'075-{name}-2026-11-28.json').read_bytes())

    archived, joint, old_fr = map(read, ('0511-np60-native-top5', 'npx-vt-c41-joint', '0511-np60-fr-transfer'))
    if (archived['gpu_notebook'] != ARCHIVE or archived['gpu_status'] != 'COMPLETE' or joint['predict'] != JOINT
            or joint['predict_status'] != 'COMPLETE' or old_fr['gpu_input'] != ARCHIVE
            or old_fr['planner_receipt']['source_seal_sha256'] != archived['gpu_seal_sha256']):
        raise ValueError('Expected the original archived NP60 controls')
    native = archived['gpu_receipt']
    return dict(archive=archived['gpu_seal_sha256'], query=native['queries_sha256'], joint=joint['prediction_seal_sha256'],
                joint_orders=joint['prediction_seal']['prediction_sha256'],
                slates={name: native['hashes'][name] for name in ('koushik_stock.csv', 'submission_before_vt.csv')},
                inputs=old_fr['planner_receipt']['source_input_sha256'])


def label_bytes(path):
    original = path.read_bytes()
    if original.startswith(b'PAR1'):
        if sha256(original).hexdigest() == LABEL_PIN:
            return original
        raise ValueError('The independent NP60 label Parquet does not have the published SHA-256')
    for node in ast.walk(ast.parse(original)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 1000:
            try:
                raw = zlib.decompress(base64.b64decode(node.value, validate=True))
            except (ValueError, zlib.error):
                continue
            if raw.startswith(b'PAR1') and sha256(raw).hexdigest() == LABEL_PIN:
                return raw
    raise ValueError('Pinned NP60 label Parquet is missing from the archived score source')


def controls():
    receipt = json.loads((REFS / '075-npx-vt-c41-joint-2026-11-28.json').read_bytes())
    raw = (REFS / '075-npx-vt-c41-joint-2026-11-28.csv').read_bytes()
    if sha256(raw).hexdigest() != receipt['result']['rows_sha256']:
        raise ValueError('The NP60 reference ranks differ from the independent v4 receipt')
    rows = [row for row in csv.DictReader(StringIO(raw.decode())) if row['panel'] == 'np60']
    if len(rows) != CASES or len({r['molecule_id'] for r in rows}) != CASES:
        raise ValueError('Unexpected original NP60 control rows')
    return {row['molecule_id']: (row['source'], row['scaffold'], int(row['stock']), int(row['joint_unrestricted']),
                                 row['protected'] == 'True') for row in rows}


def site_source():
    from real_trace_build import functions

    baseline, = (HERE.parents[1] / '068-n1c-lam035' / '068a').glob('*.ipynb')
    cells = json.loads(baseline.read_bytes())['cells']
    cell = ''.join(cells[12]['source'])
    value, = (node.value for node in ast.parse(cell).body if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'FROZEN_B64' for t in node.targets))
    frozen = base64.b64decode(ast.literal_eval(value), validate=True)
    if sha256(frozen).hexdigest() != FROZEN_SOURCE:
        raise ValueError('Original offline native helper source changed')
    inner = json.loads(frozen)['cells']
    runtime = []
    for index, name in ((26, 'simulator_rdkit_wheel'), (41, '_claw_preseed_site')):
        raw = ''.join(inner[index]['source'])
        node, = (n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == name)
        runtime.append(ast.get_source_segment(raw, node))
    helpers = functions(VIRTUAL / 'build_mb110_fr_rank5_run.py', ('original_helper', 'predict'))
    return {'native_site.py': 'import glob, os, sys\n\n' + '\n\n'.join(runtime),
            'native_cpu.py': 'import json\n\n' + helpers}


def package(out, ref, pin, *, grading, labels=None):
    from real_trace_build import functions

    if not re.fullmatch(r'jiyujia/[a-z0-9-]+/[1-9][0-9]*', ref) or not re.fullmatch(r'[0-9a-f]{64}', pin):
        raise ValueError('Supply an exact mounted Kaggle version and SHA-256 output seal')
    if grading and ref.split('/')[1] != SLUG:
        raise ValueError('Expected the independently completed NP60 blind prediction')
    common = run_path(str(VIRTUAL / 'build.py'))
    constants = {k: globals()[k] for k in ('CASES', 'BUDGET', 'MODELS', 'ARCHIVE', 'ARCHIVE_SEAL', 'JOINT', 'JOINT_SEAL',
                                            'JOINT_PREDICTIONS', 'PRIMARY', 'TAIL', 'ARMS', 'SEAL', 'PREDICTIONS', 'LIBRARY')}
    src = ['import base64, csv, json, random, subprocess, sys, zlib\n'
           'from collections import Counter, defaultdict\nfrom functools import lru_cache\n'
           'from hashlib import sha256\nfrom io import BytesIO\nfrom math import fsum, isfinite\n'
           'from pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
           'inputs = Path("/kaggle/input")\nout = Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
           'from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula',
           functions(VIRTUAL / 'c39_request_cache.py', ('identity_function', 'write_json')),
           functions(VIRTUAL / 'final_native_top5.py', ('formula',)),
           functions(HERE / 'deep_c34_pareto.py', ('mounted', 'checked')), getsource(read_joint)]
    datasets = [common['WHEEL'] + '/1']
    mounts = [ref, JOINT]
    pins = receipts()
    modules = {}
    if grading:
        constants.update(LABEL_PIN=LABEL_PIN, RESULT=RESULT, ROWS=ROWS)
        label = common['pack'](label_bytes(labels or LABEL_SOURCE))[0]
        src.extend((functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ('reciprocal', 'paired_scaffold_interval')),
                    getsource(summarize), getsource(grade),
                    f'grade(inputs, out, {ref!r}, {pin!r}, {pins!r}, '
                    f'zlib.decompress(base64.b64decode({label!r})), {controls()!r})'))
    else:
        constants.update(DEPTH=DEPTH, DEPTH_SEAL=DEPTH_SEAL)
        datasets.append(ASSETS)
        mounts.append(ARCHIVE)
        modules = {f'{name}.py': (HERE / f'{name}.py').read_text()
                   for name in ('v80_depth_apply', 'v80_depth_forward', 'v80_depth_requests')}
        modules.update(site_source())
        modules['deep_c34_pareto.py'] = functions(HERE / 'deep_c34_pareto.py', ('dominates', 'decisions'))
        modules['c39_request_cache.py'] = 'import math\n\n' + functions(VIRTUAL / 'c39_request_cache.py', ('checked_scores',))
        src.extend((functions(VIRTUAL / 'build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
                    *(getsource(f) for f in (read_original, read_depth, forward, predict_run))))
        for name, source in modules.items():
            compile(source, name, 'exec')
        bundle = {name: common['pack'](source.encode()) for name, source in modules.items()}
        src.append(f'''with TemporaryDirectory(prefix='np60-depth-code-') as scratch:
    for name, (payload, expected) in {bundle!r}.items():
        raw = zlib.decompress(base64.b64decode(payload))
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f'Changed bundled NP60 dependency: {{name}}')
        (Path(scratch) / name).write_bytes(raw)
    sys.path.insert(0, scratch)
    from v80_depth_apply import submission_slates
    from v80_depth_forward import read_native
    predict_run(inputs, out, {pins!r}, {ref!r}, {pin!r})''')
    src.insert(1, '\n'.join(f'{k} = {v!r}' for k, v in constants.items()))
    slug = SLUG + '-score' if grading else SLUG
    program = '\n\n'.join(src) + '\n'
    compile(program, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=IMAGE)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(runtime_sha256=sha256(program.encode()).hexdigest(), mounts=mounts,
                artifacts=[RESULT, ROWS] if grading else [PREDICTIONS, SEAL])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('predict', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ref', required=True, help='Depth export for predict, blind prediction for grade')
    parser.add_argument('--seal', required=True)
    parser.add_argument('--labels', type=Path, help='Pinned label Parquet or archived score source containing it')
    args = parser.parse_args()
    print(json.dumps(package(args.out, args.ref, args.seal, grading=args.phase == 'grade', labels=args.labels)))
