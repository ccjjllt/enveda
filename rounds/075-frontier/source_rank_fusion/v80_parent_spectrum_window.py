"""Package the measured-source holdout replay of Ishan's full-window VT parent spectra."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from e18096_v80_source_held_archive import SOURCE_MASK
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_vt_score_only_diagnostic as original
import v80_vt_score_only_grade as detached


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
AUTHOR_SHA = '13b9660a2acce12c39f34fe5b84bed6d6d7ec5d88805343ed4572a165bc1f897'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
INDEX_SHA = '7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8'
BLIND_SLUG = 'enveda-075-v80-parent-spectrum-window-blind'
GRADE_SLUG = 'enveda-075-v80-parent-spectrum-window-grade'
SEAL = 'v80_parent_spectrum_window_seal.json'
ORDERS = 'v80_parent_spectrum_window_orders.json'
RESULT = 'v80_parent_spectrum_window_grade.json'
ARMS = ('stock', 'pre_vt', 'parent_spectrum')
SCORER = 'popwenman/casmi26-scorer-train-v80/1'
DATASETS = (
    'metric/rdkit-2026-3-3-wheel/1',
    'dmitriigluzdov/casmi26-natural-product-panel-benchmark/10',
    'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9',
    'dmitriigluzdov/casmi26-fold-safe-fpnet/5',
    'bgunshui/casmi26-scorer-v2-model/1',
    'ishankarnick/casmi-scorer-x1full/1',
    'ishankarnick/casmi26-vt0/1',
    'ishankarnick/casmi26-vtlp/2',
    'ishankarnick/casmi26-vtpid/1',
)
POLICY = (
    'Keep the native pre-VT slates and route and reexecute only the full VT mass window with all three published scorers. '
    'Use Ishan v1 preselection bonus w=1 at four matched peaks, then exclude it from the incumbent gate. '
    'Rebuild the original measured-source and near-copy holdout for the new parent spectra without reordering rows. '
    'Require the standalone no-parent control to reproduce the complete archived terminal CSV exactly. '
    'Export only identity digests for independent scoring.'
)


def data_file(pattern, mount):
    hits = {path.resolve() for path in inputs.glob(f'**/{pattern}') if mount.casefold() in
            {part.casefold() for part in path.parts}}
    if len(hits) != 1:
        raise ValueError(f'Expected one {pattern} in {mount}, found {len(hits)}')
    return hits.pop()


def original_parent_training(work, query, sources, mask_code, train, index):
    work.mkdir()
    (work / 'test.parquet').symlink_to(query)
    (work / 'mask.json').write_text(json.dumps(dict(keys=[], scaffolds=[], sources=list(sources), block_acyclic=False)))
    namespace = dict(parent_mask_root=work)
    exec(compile(mask_code, 'published_reference_mask.py', 'exec'), namespace)
    stats = namespace['filter_train'](train, index)
    if not stats['source'] or not stats['retained']:
        raise ValueError('The original measured-source holdout did not remove any reference rows')
    return work / 'train.parquet', stats


def runner_records(work, runner, arguments, query, submit, configuration, panel):
    destination = work / f'{panel}.json'
    command = [sys.executable, str(runner), *map(str, arguments), str(query), str(destination),
               str(os.cpu_count() or 4), json.dumps(configuration), str(submit)]
    with (work / f'{panel}.log').open('w') as log:
        run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False, timeout=6600)
    output = (work / f'{panel}.log').read_text(errors='replace')
    print(output, flush=True)
    eligible = re.search(r'^VT audit neural eligibility (\d+)/(\d+)$', output, re.M)
    executed = re.search(r'^neural rerank (\d+)/(\d+) molecules, top-1 changed \d+, 3 scorers, \d+s on cpu$', output, re.M)
    finished = re.search(r'^vt_runner done (\d+) failed 0 window ', output, re.M)
    if (run.returncode or 'NEURAL RERANK FAILED' in output or 'PARENT SPECTRA FAILED' in output
            or not (eligible and executed and finished) or eligible.groups() != executed.groups()
            or not 0 < int(executed[1]) <= int(executed[2]) or finished[1] != executed[2]):
        raise ValueError(f'The original 3-scorer CPU path failed for {panel}')
    if configuration.get('PS') and not re.search(r'parent-spectrum evidence non-zero for [1-9]\d*/', output):
        raise ValueError(f'The parent-spectrum branch did not score any measured query in {panel}')
    records = json.loads(destination.read_bytes())
    if len(records) != int(finished[1]):
        raise ValueError(f'The author VT runner output count differs for {panel}')
    return records


def full_window_panel(spec, module_dir, arguments, settings, reference, identify):
    import pandas as pd

    before, stock, records, active, _, _, _ = verify_panel(spec)
    source = spec['ref'].split('/')[1]
    submit = checked(mounted(BEFORE, source), spec['pre_vt_sha256'])
    terminal = checked(mounted(STOCK, source), spec['stock_sha256'])
    query = checked(mounted('test.parquet', spec['bridge'].split('/')[1]), spec['query_sha256'])
    with TemporaryDirectory(prefix='v80-parent-spectrum-') as scratch:
        work = Path(scratch)
        runner = module_dir / 'vt_runner.py'
        stock_records = runner_records(work, runner, arguments, query, submit, settings, 'stock')
        expected = active & records.keys()
        if (active & stock_records.keys()) != expected:
            raise ValueError(f'Native and reexecuted CPU controls scored different routed rows in {source}')

        def slates(scores):
            return {mid: merge(prior, scores[mid], RULE) if mid in expected else prior for mid, prior in before.items()}

        control = slates(stock_records)
        frame = pd.read_csv(submit, dtype=str, keep_default_na=False)
        frame['smiles'] = frame['molecule_id'].map({mid: ';'.join(slate) for mid, slate in control.items()})
        if control != stock or frame.to_csv(index=False).encode() != terminal.read_bytes():
            raise ValueError(f'No-parent CPU rerun did not reproduce the archived submission bytes in {source}')

        train, mask_stats = original_parent_training(work / 'masked', query, spec['excluded_sources'], *reference)
        parent = dict(pid=str(data_file('vt_pid.npy', 'casmi26-vtpid')), train=str(train), w=1.0,
                      minm=4, gate=False, loud=True)
        ps_records = runner_records(work, runner, arguments, query, submit, dict(settings, PS=parent), 'ps')
        if active & ps_records.keys() != expected:
            raise ValueError(f'Parent spectra changed the originally computed VT route in {source}')
        alternative = slates(ps_records)

    ledger, changes, coverage = {}, Counter(dict.fromkeys(ARMS, 0)), Counter()
    for mid, slate in stock.items():
        prior, ps = before[mid], alternative[mid]
        if len(ps) != len(slate):
            raise ValueError('Adding parent spectra changed the authored candidate budget')
        available = len(prior) == len(slate)
        controls = dict(stock=slate, pre_vt=prior if available else slate, parent_spectrum=ps)
        order = {name: [identity_digest(key) for key in keys(rank, identify)] for name, rank in controls.items()}
        if any(len(values) != len(set(values)) for values in order.values()):
            raise ValueError('Replay produced duplicate official identities')
        ledger[mid] = order
        changes.update({name: order[name] != order['stock'] for name in ARMS})
        ps_row = ps_records.get(mid, {})
        coverage.update(
            routed=mid in active, rerun_routed=mid in expected,
            positive_parent_score=mid in expected and any(value > 0 for value in ps_row.get('ps') or ()),
            changed_vt_order=mid in expected and ps_row['keys'] != stock_records[mid]['keys'],
            changed_vt_members=mid in expected and set(ps_row['keys']) != set(stock_records[mid]['keys']),
            changed_head=order['parent_spectrum'][0] != order['stock'][0],
            changed_members=set(order['parent_spectrum']) != set(order['stock']),
            budget_abstentions_pre_vt=not available,
        )
    return ledger, dict(spec, stock_csv_byte_parity=True, actions=dict(changes), strata=dict(coverage),
                        parent_reference_mask=mask_stats)


def blind(out, specs, modules, mask_code):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    train = checked(data_file('train.parquet', 'enveda-casmi26-molecule-id-mass-spectra'), TRAIN_SHA)
    index = checked(data_file('casmi26-identity-disjoint-validation-folds/**/structures.parquet',
                             'casmi26-natural-product-panel-benchmark'), INDEX_SHA)
    repro = 'casmi26-attributed-v4g-reproduction-assets'
    code = data_file('casmi26-v3-models/**/casmi/engine.py', repro).parent.parent
    models = data_file('casmi26-v3-models/**/ranker_0.pkl', repro).parent
    pool = data_file('pool_meta.parquet', repro).parent
    vt0 = data_file('vt_tfmask.npy', 'casmi26-vt0').parent
    fold = data_file('fpnet_fold0.pt', 'casmi26-fold-safe-fpnet')
    neural = [[str(data_file('final_model.pt', mount)), weight] for mount, weight in
              [('casmi26-scorer-v2-model', .125), ('casmi-scorer-x1full', .375)]]
    neural.append([str(data_file('casmi_spectrum_model_ours_v80/final_model.pt', 'casmi26-scorer-train-v80')), .15])
    prior = str(data_file('vt_lp_e1.npy', 'casmi26-vtlp'))
    settings = dict(BUDGET_S=6000, NEURAL=neural, W_TF=0, W_NP=0, W_LP=.25, LP_PATH=prior)
    module_dir = out / 'vt_parent_modules'
    module_dir.mkdir()
    for name, data in modules.items():
        (module_dir / name).write_bytes(base64.b64decode(data, validate=True))
    ledger, panels, identify = {}, {}, identity_function()
    for name, spec in specs.items():
        ledger[name], panels[name] = full_window_panel(spec, module_dir, (code, models, pool, vt0, fold), settings,
                                                       (mask_code, train, index), identify)
    raw = json.dumps(ledger, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    (out / ORDERS).write_bytes(raw)
    result = dict(status='sealed', no_labels=True, competition_submission=False, individual_structures_exported=False,
                  orders_sha256=sha256(raw).hexdigest(), arms=list(ARMS), panels=panels, vt_reexecutions=4, policy=POLICY)
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def author_modules(author):
    raw = author.read_bytes()
    if sha256(raw).hexdigest() != AUTHOR_SHA:
        raise ValueError('Supply the exact public Ishan v1 notebook bytes')
    source = ''.join([cell for cell in json.loads(raw)['cells'] if cell['cell_type'] == 'code'][-1]['source'])
    variables = {node.targets[0].id: node.value for node in ast.parse(source).body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    if ast.literal_eval(variables['VT_RULE']) != original.attribution.RULE:
        raise ValueError('Author VT merge differs from the archived control')
    assets = ast.literal_eval(variables['_VT_FILES'])
    runner = base64.b64decode(assets['vt_runner.py'], validate=True)
    anchor = b'            nre = top_moved = 0\n'
    if runner.count(anchor) != 1 or runner.count(b'if fpk is None or not recs or sum(okf) < 2:') != 1:
        raise ValueError('The published neural eligibility check changed')
    trace = (b'            eligible = sum(int(fpk is not None and bool(KREC.get(mid)) and sum(okf) >= 2)\n'
             b'                           for mid, (fpk, okf) in NF.items())\n'
             b"            print(f'VT audit neural eligibility {eligible}/{len(res)}', flush=True)\n")
    assets['vt_runner.py'] = base64.b64encode(runner.replace(anchor, trace + anchor)).decode()
    for name, encoded in assets.items():
        compile(base64.b64decode(encoded, validate=True), name, 'exec')
    return assets


def build_blind(out, author):
    specs = original.inputs_from_verified_receipts()
    riken = json.loads((REFS / '075-riken-pc-guard-v80-archive-2026-11-29.json').read_bytes())
    e180 = json.loads((REFS / '075-e18096-v80-source-held-2026-11-30.json').read_bytes())
    specs['riken80'].update(bridge=riken['bridge'], excluded_sources=('riken', 'nist'))
    specs['e18096'].update(bridge=e180['bridge_package']['ref'], excluded_sources=SOURCE_MASK)
    with TemporaryDirectory(prefix='v80-native-proof-') as scratch:
        prior = Path(scratch) / 'prior'
        original.build(prior)
        source = (prior / 'run.py').read_text()
        meta = json.loads((prior / 'kernel-metadata.json').read_bytes())
    setup = source[:source.index('\ndef diagnose_panel(')]
    setup += '\nimport base64, os, re\nfrom tempfile import TemporaryDirectory\n'
    setup += '\n'.join(f'{key}={globals()[key]!r}' for key in ('SEAL', 'ORDERS', 'ARMS', 'POLICY', 'TRAIN_SHA', 'INDEX_SHA'))
    mask = (HERE.parent / 'four_arm/baseline/reference_mask.py').read_text()
    anchor = "PANEL = Path('/tmp/four_arm_comp')"
    if mask.count(anchor) != 1:
        raise ValueError('Original source-holdout panel binding changed')
    mask = mask.replace(anchor, 'PANEL = parent_mask_root')
    modules = author_modules(author)
    entry = '\n\n'.join((setup, *map(getsource, (data_file, original_parent_training, runner_records, full_window_panel, blind)),
                           f'blind(out, {specs!r}, {modules!r}, {mask!r})')) + '\n'
    compile(entry, BLIND_SLUG, 'exec')
    meta.update(id=f'jiyujia/{BLIND_SLUG}', title=BLIND_SLUG, dataset_sources=list(DATASETS),
                kernel_sources=[*(value['ref'] for value in specs.values()),
                                *(value['bridge'] for value in specs.values()), SCORER],
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'])
    return write_package(out, meta, entry.encode(), dict(device='CPU', labels_mounted=False, outputs=[SEAL, ORDERS],
                         author_sha256=AUTHOR_SHA, panels=specs, vt_reexecutions=4))


def build_grade(out, blind_seal, blind_version=1):
    raw = blind_seal.read_bytes()
    blind = json.loads(raw)
    expected = original.inputs_from_verified_receipts()
    if (blind['status'] != 'sealed' or blind['no_labels'] is not True or blind['competition_submission']
            or blind['vt_reexecutions'] != 4 or tuple(blind['arms']) != ARMS or blind['panels'].keys() != expected.keys()
            or any(panel['stock_csv_byte_parity'] is not True or any(panel[k] != v for k, v in expected[name].items())
                   for name, panel in blind['panels'].items())):
        raise ValueError('Expected the completed source-held blind replay with both exact stock controls')
    riken = json.loads((REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
    e180 = json.loads((REFS / '075-e18096-v80-native-stage-score-2026-11-30.json').read_bytes())['stages']['grade']
    riken_code, e180_code, prior = detached.verified_replays(riken, e180)
    e180_result = e180['result']
    cfg = dict(blind_sha256=sha256(raw).hexdigest(), blind=blind, riken_result_file=detached.riken.RESULT,
               riken_result_sha256=riken['result_sha256'], e180_label_inputs=e180_result['archive']['label_inputs'],
               e180_grade=dict(ref=e180['ref'], result_file=detached.e180.RESULT, rows_file=detached.e180.ROWS,
                               result_sha256=e180['result_sha256'], rows_sha256=e180_result['rows_sha256']))
    grade = getsource(detached.grade).replace('new_model_requests=0,', "vt_reexecutions=seal['vt_reexecutions'],")
    blind_ref = f'jiyujia/{BLIND_SLUG}/{blind_version}'
    constants = {key: globals()[key] for key in ('ARMS', 'SEAL', 'ORDERS', 'RESULT')}
    constants['BLIND'] = blind_ref
    entry = '\n\n'.join((
        'import csv,json,re\nfrom collections import Counter,defaultdict\nfrom hashlib import file_digest,sha256\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory',
        '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        *map(getsource, (detached.exact_input, detached.riken_identity, detached.identity_digest,
                         detached.read_raw_pre_vt, detached.summarize_panel)), grade,
        f'grade(Path("/kaggle/input"),Path("/kaggle/working"),{cfg!r},{riken_code!r},{e180_code!r})',
    )) + '\n'
    compile(entry, GRADE_SLUG, 'exec')
    assets = {key: list(dict.fromkeys(value for item in prior for value in item[key]))
              for key in ('kernel_sources', 'dataset_sources', 'competition_sources')}
    assets['kernel_sources'].extend((blind_ref, e180['ref']))
    meta = dict(id=f'jiyujia/{GRADE_SLUG}', title=GRADE_SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=prior[0]['docker_image'], **assets)
    return write_package(out, meta, entry.encode(), dict(device='CPU', outputs=[RESULT], labels_mounted_only_in_grade=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    blind_stage = stages.add_parser('blind')
    blind_stage.add_argument('--author', type=Path, required=True)
    blind_stage.set_defaults(build=build_blind)
    grade_stage = stages.add_parser('grade')
    grade_stage.add_argument('--blind-seal', type=Path, required=True)
    grade_stage.add_argument('--blind-version', type=int, choices=(1, 2), default=1)
    grade_stage.set_defaults(build=build_grade)
    for stage in (blind_stage, grade_stage):
        stage.add_argument('--out', type=Path, required=True)
    options = vars(parser.parse_args())
    options.pop('stage')
    build = options.pop('build')
    print(json.dumps(build(**options), allow_nan=False))
