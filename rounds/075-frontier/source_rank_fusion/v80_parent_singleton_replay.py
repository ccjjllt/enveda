"""Score independent singleton-parent spectra on the two sealed native VT panels."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
from real_trace_build import functions
from v80_parent_index_windows import EXPECTED_ACTIVE, INDEX as INDEX_FILE, SEAL as INDEX_SEAL_FILE
from v80_parent_index_windows_grade import BLIND as INDEX_REF
import v80_parent_spectrum_window as window
import v80_vt_score_only_diagnostic as native
import v80_vt_score_only_grade as detached


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-v80-parent-singleton-blind'
GRADE_SLUG = 'enveda-075-v80-parent-singleton-grade'
BLIND = f'jiyujia/{SLUG}/1'
SEAL = 'v80_parent_singleton_seal.json'
ORDERS = 'v80_parent_singleton_orders.json'
RESULT = 'v80_parent_singleton_grade.json'
ARMS = ('stock', 'singleton_parent')
STOCK_BASIS = 'sealed_native_terminal_csv'
NO_PARENT_REF = f'jiyujia/{window.BLIND_SLUG}/2'
POLICY = (
    'The native terminal CSV is the stock comparator after byte-for-byte archive self-replay. '
    'Reexecute only the active VT queries, with the same whole mass windows, three neural weights, '
    'and measured-source and near-copy exclusions. The training-reference mask uses all queries in '
    'each panel. Parent IDs are limited to independently rebuilt training-linked singleton rows. '
    'An alternate slate with a changed width keeps stock. Other queries retain stock. '
    'Only normalized identity digests are sealed and labels are detached.'
)


def load_index(work, specs, asset, vt0):
    import numpy as np

    scope = INDEX_REF.split('/')[1]
    seal_file = checked(data_file(INDEX_SEAL_FILE, scope), asset['seal_sha256'])
    seal = json.loads(seal_file.read_bytes())
    if (seal['status'] != 'sealed' or seal['stock_csv_byte_parity'] is not True
            or seal['no_labels'] is not True or seal['original_pid_mounted'] is not False
            or seal['competition_submission'] or seal['model_requests']
            or seal['index_sha256'] != asset['index_sha256'] or seal['matched_rows'] != asset['matched_rows']
            or seal['archive_refs'] != {name: spec['ref'] for name, spec in specs.items()}
            or {name: len(rows) for name, rows in seal['windows'].items()} != EXPECTED_ACTIVE):
        raise ValueError('The input is not the independently audited singleton index')
    sparse = json.loads(checked(seal_file.with_name(INDEX_FILE), asset['index_sha256']).read_bytes())
    mass = np.load(checked(vt0 / 'vt_mass.npy', seal['vt_mass_sha256']), mmap_mode='r', allow_pickle=False)
    multiplicity = np.load(vt0 / 'vt_npar.npy', mmap_mode='r', allow_pickle=False)
    if (len(sparse) != seal['matched_rows'] or any(str(int(row)) != row or type(pid) is not int
           or not 0 <= pid <= np.iinfo(np.int32).max for row, pid in sparse.items())):
        raise ValueError('The independent index contains malformed coordinates')
    rows = np.fromiter(map(int, sparse), dtype=np.int64, count=len(sparse))
    pids = np.fromiter(sparse.values(), dtype=np.int32, count=len(sparse))
    ranges = np.asarray(seal['union_ranges'], dtype=np.int64)
    intervals = np.searchsorted(ranges[:, 0], rows, side='right') - 1
    if (mass.ndim != 1 or multiplicity.shape != mass.shape or np.any(np.diff(rows) <= 0)
            or np.any(rows < 0) or np.any(rows >= len(mass)) or np.any(intervals < 0)
            or np.any(rows >= ranges[intervals, 1]) or np.any(multiplicity[rows] != 1)):
        raise ValueError('Independent coordinates are not singleton rows within the sealed VT windows')
    path = work / 'vt_pid_singleton.npy'
    dense = np.lib.format.open_memmap(path, mode='w+', dtype='<i4', shape=mass.shape)
    dense.fill(-1)
    dense[rows] = pids
    dense.flush()
    del dense
    return path, seal['windows']


def singleton_panel(name, spec, module_dir, arguments, settings, reference, pid, windows, identify):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    before, stock, archived, active, _, _, _ = verify_panel(spec)
    if len(active) != EXPECTED_ACTIVE[name] or active - archived.keys():
        raise ValueError(f'Original active VT roster differs in {name}')
    by_alias = {sha256(f'{name}\0{mid}'.encode()).hexdigest(): archived[mid] for mid in active}
    if ({row['alias_sha256'] for row in windows} != by_alias.keys()
            or any((row['target_mass'], row['rows']) != (by_alias[row['alias_sha256']]['target'],
                                                        by_alias[row['alias_sha256']]['n_window'])
                   for row in windows)):
        raise ValueError(f'Independent index mass windows differ from the archived route in {name}')
    submit = checked(mounted(BEFORE, spec['ref'].split('/')[1]), spec['pre_vt_sha256'])
    query = checked(mounted('test.parquet', spec['bridge'].split('/')[1]), spec['query_sha256'])
    with TemporaryDirectory(prefix='v80-singleton-panel-') as directory:
        work = Path(directory)
        train, mask_stats = original_parent_training(work / 'masked', query, spec['excluded_sources'], *reference)
        observed = pq.read_table(query)
        aliases = observed['molecule_id']
        if set(aliases.to_pylist()) != stock.keys() or len(observed) != spec['scans']:
            raise ValueError(f'Original measured-query file differs in {name}')
        selected = pa.array(sorted(active), type=aliases.type)
        active_queries = observed.filter(pc.is_in(aliases, value_set=selected))
        active_path = work / 'active.parquet'
        pq.write_table(active_queries, active_path)
        parent = dict(pid=str(pid), train=str(train), w=1.0, minm=4, gate=False, loud=True)
        scores = runner_records(work, module_dir / 'vt_runner.py', arguments, active_path, submit,
                                dict(settings, PS=parent), 'singleton_parent')
    if scores.keys() != active or any((row['target'], row['n_window']) != (archived[mid]['target'], archived[mid]['n_window'])
                                     for mid, row in scores.items()):
        raise ValueError(f'The reexecuted VT windows differ from the archive in {name}')

    ledger = {}
    actions = Counter(dict.fromkeys(ARMS, 0))
    strata = Counter(dict.fromkeys(('routed', 'positive_parent_score', 'changed_head', 'changed_members',
                                    'budget_abstentions'), 0))
    for mid, current in stock.items():
        routed = mid in active
        alternate = merge(before[mid], scores[mid], RULE) if routed else current
        abstain = len(alternate) != len(current)
        if abstain:
            alternate = current
        ranks = dict(stock=current, singleton_parent=alternate)
        orders = {arm: [identity_digest(key) for key in keys(rank, identify)] for arm, rank in ranks.items()}
        if any(len(order) != len(set(order)) for order in orders.values()):
            raise ValueError('An arm produced duplicate official identities')
        ledger[mid] = dict(routed=routed, orders=orders)
        actions.update({arm: order != orders['stock'] for arm, order in orders.items()})
        strata.update(routed=routed, budget_abstentions=abstain,
                       positive_parent_score=routed and any(value > 0 for value in scores[mid].get('ps') or ()),
                       changed_head=orders['singleton_parent'][0] != orders['stock'][0],
                       changed_members=set(orders['singleton_parent']) != set(orders['stock']))
    return ledger, dict(spec, stock_csv_byte_parity=True, cpu_no_parent_reexecuted=False, actions=dict(actions),
                        strata=dict(strata), rerun_queries=len(scores), rerun_scans=len(active_queries),
                        parent_reference_mask=mask_stats)


def blind(out, specs, modules, mask_code, asset):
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
    settings = dict(BUDGET_S=6000, NEURAL=neural, W_TF=0, W_NP=0, W_LP=.25,
                    LP_PATH=str(data_file('vt_lp_e1.npy', 'casmi26-vtlp')))
    ledger, panels, identify = {}, {}, identity_function()
    with TemporaryDirectory(prefix='v80-singleton-index-') as directory:
        work = Path(directory)
        for module, data in modules.items():
            (work / module).write_bytes(base64.b64decode(data, validate=True))
        pid, windows = load_index(work, specs, asset, vt0)
        for name, spec in specs.items():
            ledger[name], panels[name] = singleton_panel(name, spec, work, (code, models, pool, vt0, fold), settings,
                                                         (mask_code, train, index), pid, windows[name], identify)
    orders = json.dumps(ledger, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    (out / ORDERS).write_bytes(orders)
    result = dict(status='sealed', no_labels=True, competition_submission=False, individual_structures_exported=False,
                  orders_sha256=sha256(orders).hexdigest(), arms=list(ARMS), panels=panels, policy=POLICY,
                  stock_basis=STOCK_BASIS, active_windows=sum(panel['rerun_queries'] for panel in panels.values()),
                  cases=sum(panel['cases'] for panel in panels.values()), parent_index_ref=INDEX_REF,
                  parent_index_sha256=asset['index_sha256'], vt_reexecutions=len(panels), original_pid_mounted=False)
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def index_asset():
    source = json.loads((REFS / '075-v80-parent-index-windows-blind-2026-11-30.json').read_bytes())
    grade = json.loads((REFS / '075-v80-parent-index-windows-grade-2026-11-30.json').read_bytes())
    seal, audit = source['result'], grade['result']
    group = audit['sections']['all']
    if (source['ref'] != INDEX_REF or source['status'] != 'VERIFIED_BLIND' or source['kaggle_status'] != 'COMPLETE'
            or grade['status'] != 'VERIFIED' or grade['kaggle_status'] != 'COMPLETE' or audit['blind_ref'] != INDEX_REF
            or audit['blind_seal_sha256'] != source['aggregate_sha256']
            or audit['independent_index_sha256'] != seal['index_sha256']
            or group['same_training_pid'] != group['published_training_singletons']
            or group['same_training_pid'] != group['mapped_rows'] or group['mapped_rows'] != seal['matched_rows']):
        raise ValueError('The released singleton index audit did not verify the exact independent input')
    return dict(seal_sha256=source['aggregate_sha256'], index_sha256=seal['index_sha256'], matched_rows=seal['matched_rows'])


def build_blind(out, author):
    specs = native.inputs_from_verified_receipts()
    riken = json.loads((REFS / '075-riken-pc-guard-v80-archive-2026-11-29.json').read_bytes())
    e180 = json.loads((REFS / '075-e18096-v80-source-held-2026-11-30.json').read_bytes())
    specs['riken80'].update(bridge=riken['bridge'], excluded_sources=('riken', 'nist'))
    specs['e18096'].update(bridge=e180['bridge_package']['ref'], excluded_sources=window.SOURCE_MASK)
    with TemporaryDirectory(prefix='v80-singleton-stock-proof-') as directory:
        path = Path(directory) / 'native'
        native.build(path)
        native_code, _, _ = (path / 'run.py').read_text().partition('\ndef diagnose_panel(')
        meta = json.loads((path / 'kernel-metadata.json').read_bytes())
    mask = (HERE.parent / 'four_arm/baseline/reference_mask.py').read_text()
    mask = replace_once(mask, "PANEL = Path('/tmp/four_arm_comp')", 'PANEL = parent_mask_root')
    runner = replace_once(getsource(window.runner_records), r'parent-spectrum evidence non-zero for [1-9]\d*/',
                          r'parent-spectrum evidence non-zero for \d+/')
    constants = {name: globals()[name] for name in ('SEAL', 'ORDERS', 'ARMS', 'POLICY', 'INDEX_REF', 'INDEX_FILE',
                 'INDEX_SEAL_FILE', 'EXPECTED_ACTIVE', 'STOCK_BASIS')}
    constants.update(TRAIN_SHA=window.TRAIN_SHA, INDEX_SHA=window.INDEX_SHA)
    asset = index_asset()
    entry = '\n\n'.join((native_code, 'import base64, os, re\nfrom tempfile import TemporaryDirectory',
                           '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
                           *map(getsource, (window.data_file, window.original_parent_training)), runner,
                           *map(getsource, (load_index, singleton_panel, blind)),
                           f'blind(out,{specs!r},{window.author_modules(author)!r},{mask!r},{asset!r})')) + '\n'
    compile(entry, SLUG, 'exec')
    datasets = [ref for ref in window.DATASETS if ref.split('/')[1] != 'casmi26-vtpid']
    meta.update(id=f'jiyujia/{SLUG}', title=SLUG, dataset_sources=datasets,
                kernel_sources=[*(value['ref'] for value in specs.values()),
                                *(value['bridge'] for value in specs.values()), window.SCORER, INDEX_REF],
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'])
    return write_package(out, meta, entry.encode(), dict(device='CPU', labels_mounted=False, outputs=[SEAL, ORDERS],
                         cases=sum(spec['cases'] for spec in specs.values()), active_windows=sum(EXPECTED_ACTIVE.values()),
                         stock_basis=STOCK_BASIS, vt_reexecutions=len(specs), original_pid_mounted=False))


def summarize_panel(orders, truth, panel, disjoint):
    if orders.keys() != truth.keys() or len(truth) != panel['cases']:
        raise ValueError('The blinded singleton replay roster differs from detached truth')
    rows, actions = [], Counter(dict.fromkeys(ARMS, 0))
    for mid, record in sorted(orders.items()):
        expected, scaffold, stock_rank, _ = truth[mid]
        arms = record['orders']
        routed = record['routed']
        if (set(arms) != set(ARMS) or type(routed) is not bool
                or (not routed and arms['stock'] != arms['singleton_parent'])):
            raise ValueError('Unexpected singleton replay routing or arms')
        row = dict(molecule_id=mid, scaffold=scaffold, routed=routed)
        expected_digest = identity_digest(expected)
        for arm, order in arms.items():
            if (not isinstance(order, list) or not 1 <= len(order) == len(arms['stock']) <= 25
                    or len(set(order)) != len(order) or any(not re.fullmatch('[a-f0-9]{64}', key) for key in order)):
                raise ValueError('Malformed identity ledger or ranking budget')
            row[arm] = next((rank for rank, key in enumerate(order, 1) if key == expected_digest), 0)
            actions[arm] += order != arms['stock']
        if row['stock'] != stock_rank:
            raise ValueError('The native stock ranking differs from the independently observed truth rank')
        rows.append(row)
    if dict(actions) != panel['actions'] or sum(row['routed'] for row in rows) != panel['rerun_queries']:
        raise ValueError('Detached order changes or routed counts differ from the blind seal')

    def report(selected):
        result = summary(selected, 'singleton_parent', 'stock')
        result['cutoffs'] = {key: dict(count=value['count'], gained=len(value['gained']), lost=len(value['lost']))
                             for key, value in result['cutoffs'].items()}
        return dict(cases=len(selected), singleton_parent_vs_stock=result)

    groups = dict(all=report(rows), active_vt=report([row for row in rows if row['routed']]))
    if disjoint:
        groups['both_scaffold_disjoint'] = report([row for row in rows if row['molecule_id'] in disjoint])
    return dict(cases=len(rows), stock_rank_parity=len(rows), groups=groups)


def verify_no_parent_cpu(inputs, proof, panels):
    if proof['status'] != 'verified':
        return proof
    external = json.loads(exact_input(inputs, proof['ref'], NO_PARENT_SEAL, proof['sha256']).read_bytes())
    names = ('ref', 'seal_sha256', 'gpu_archive_sha256', 'query_sha256', 'cases', 'scans',
             'stock_sha256', 'pre_vt_sha256', 'bridge', 'excluded_sources')
    if (external['status'] != 'sealed' or external['no_labels'] is not True or external['competition_submission']
            or external['vt_reexecutions'] != 4 or external['arms'] != ['stock', 'pre_vt', 'parent_spectrum']
            or external['panels'].keys() != panels.keys()
            or any(old['stock_csv_byte_parity'] is not True or any(old[key] != panels[name][key] for key in names)
                   for name, old in external['panels'].items())):
        raise ValueError('Detached no-parent CPU evidence differs from these exact archived controls')
    return proof


def no_parent_status():
    receipt = json.loads((REFS / '075-v80-parent-spectrum-window-blind-v2-2026-11-30.json').read_bytes())
    if receipt['ref'] != NO_PARENT_REF:
        raise ValueError('Unexpected independent no-parent CPU control reference')
    if receipt['status'] == 'VERIFIED_BLIND' and receipt['kaggle_status'] == 'COMPLETE':
        return dict(status='verified', ref=NO_PARENT_REF, sha256=receipt['aggregate_sha256'])
    return dict(status='not_verified_at_packaging', ref=NO_PARENT_REF,
                observed_status=receipt.get('kaggle_status') or receipt['status'])


def build_grade(out, blind_seal):
    raw = blind_seal.read_bytes()
    seal = json.loads(raw)
    specs = native.inputs_from_verified_receipts()
    if (seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['competition_submission']
            or seal['original_pid_mounted'] is not False or seal['stock_basis'] != STOCK_BASIS
            or seal['parent_index_ref'] != INDEX_REF or seal['parent_index_sha256'] != index_asset()['index_sha256']
            or seal['vt_reexecutions'] != len(specs) or tuple(seal['arms']) != ARMS or seal['panels'].keys() != specs.keys()
            or seal['cases'] != 176 or seal['active_windows'] != sum(EXPECTED_ACTIVE.values())
            or any(panel['stock_csv_byte_parity'] is not True or panel['cpu_no_parent_reexecuted'] is not False
                   or panel['rerun_queries'] != EXPECTED_ACTIVE[name]
                   or any(panel[key] != val for key, val in specs[name].items()) for name, panel in seal['panels'].items())):
        raise ValueError('The exact blind singleton arm has not been sealed')
    riken = json.loads((REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
    e180 = json.loads((REFS / '075-e18096-v80-native-stage-score-2026-11-30.json').read_bytes())['stages']['grade']
    riken_code, e180_code, prior = detached.verified_replays(riken, e180)
    proof = no_parent_status()
    cfg = dict(blind_sha256=sha256(raw).hexdigest(), blind=seal, riken_result_file=detached.riken.RESULT,
               riken_result_sha256=riken['result_sha256'], e180_label_inputs=e180['result']['archive']['label_inputs'],
               e180_grade=dict(ref=e180['ref'], result_file=detached.e180.RESULT, rows_file=detached.e180.ROWS,
                               result_sha256=e180['result_sha256'], rows_sha256=e180['result']['rows_sha256']),
               no_parent_cpu_proof=proof)
    scorer = getsource(detached.grade)
    scorer = replace_once(scorer, "    ledger = json.loads(",
                          "    cpu_proof = verify_no_parent_cpu(inputs, cfg['no_parent_cpu_proof'], seal['panels'])\n"
                          '    ledger = json.loads(')
    old = ("        raw = read_raw_pre_vt(inputs, panel, identify) if panel['strata']['budget_abstentions_pre_vt'] else None\n"
           '        reports[name] = summarize_panel(ledger[name], truth, panel, disjoint, raw)')
    scorer = replace_once(scorer, old, '        reports[name] = summarize_panel(ledger[name], truth, panel, disjoint)')
    scorer = replace_once(scorer, "    identify = namespace['identity_function']()\n", '')
    scorer = replace_once(scorer, 'panels=reports, new_model_requests=0,',
                          "panels=reports, vt_reexecutions=seal['vt_reexecutions'], stock_basis=seal['stock_basis'],\n"
                          "                  cases=seal['cases'], active_windows=seal['active_windows'], no_parent_cpu_proof=cpu_proof,")
    constants = {name: globals()[name] for name in ('ARMS', 'BLIND', 'SEAL', 'ORDERS', 'RESULT')}
    constants['NO_PARENT_SEAL'] = window.SEAL
    entry = '\n\n'.join((
        'import csv,json,re\nfrom collections import Counter,defaultdict\nfrom hashlib import file_digest,sha256\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory',
        '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        *map(getsource, (detached.exact_input, detached.riken_identity, detached.identity_digest,
                         verify_no_parent_cpu, summarize_panel)), scorer,
        f'grade(Path("/kaggle/input"),Path("/kaggle/working"),{cfg!r},{riken_code!r},{e180_code!r})',
    )) + '\n'
    compile(entry, GRADE_SLUG, 'exec')
    assets = {key: list(dict.fromkeys(value for item in prior for value in item[key]))
              for key in ('kernel_sources', 'dataset_sources', 'competition_sources')}
    assets['kernel_sources'].extend((BLIND, e180['ref']))
    if proof['status'] == 'verified':
        assets['kernel_sources'].append(proof['ref'])
    meta = dict(id=f'jiyujia/{GRADE_SLUG}', title=GRADE_SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=prior[0]['docker_image'], **assets)
    return write_package(out, meta, entry.encode(), dict(device='CPU', labels_mounted_only_in_grade=True,
                         outputs=[RESULT], stock_basis=STOCK_BASIS, no_parent_cpu_proof=proof))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    blind_stage = stages.add_parser('blind')
    blind_stage.add_argument('--author', type=Path, required=True)
    blind_stage.set_defaults(build=build_blind)
    grade_stage = stages.add_parser('grade')
    grade_stage.add_argument('--blind-seal', type=Path, required=True)
    grade_stage.set_defaults(build=build_grade)
    for stage in (blind_stage, grade_stage):
        stage.add_argument('--out', type=Path, required=True)
    options = vars(parser.parse_args())
    options.pop('stage')
    build = options.pop('build')
    print(json.dumps(build(**options), allow_nan=False))
