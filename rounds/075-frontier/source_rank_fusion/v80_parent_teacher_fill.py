"""Replay training-linked parents recovered where the released VT0 pointer is unlinked."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
from real_trace_build import functions
import v80_parent_multiple_audit as multiple
import v80_parent_singleton_replay as singleton
import v80_parent_spectrum_window as window
import v80_vt_score_only_diagnostic as native
import v80_vt_score_only_grade as detached


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = multiple.OWNER
INDEX_SLUG = 'enveda-075-v80-parent-teacher-fill-index'
TEACHER_REF = f'{OWNER}/{INDEX_SLUG}/1'
BLIND_SLUG = 'enveda-075-v80-parent-teacher-fill-blind'
GRADE_SLUG = 'enveda-075-v80-parent-teacher-fill-grade'
BLIND = f'{OWNER}/{BLIND_SLUG}/1'
GRADE = f'{OWNER}/{GRADE_SLUG}/1'
COORDINATES = 'v80_parent_teacher_fill_coordinates.json'
INDEX_SEAL = TEACHER_SEAL = 'v80_parent_teacher_fill_index_seal.json'
AUTHOR_REF = singleton.NO_PARENT_REF
AUTHOR_SEAL = window.SEAL
AUTHOR_ORDERS = window.ORDERS
SEAL = 'v80_parent_teacher_fill_seal.json'
ORDERS = 'v80_parent_teacher_fill_orders.json'
RESULT = 'v80_parent_teacher_fill_grade.json'
AUDIT_RECEIPT = '075-v80-parent-multiple-audit-2026-11-30.json'
INDEX_RECEIPT = '075-v80-parent-teacher-fill-index-2026-11-30.json'
BLIND_RECEIPT = '075-v80-parent-teacher-fill-blind-2026-11-30.json'
ARMS = ('stock', 'author', 'minimum', 'fill', 'shift')
SHIFT_DA = .375
POLICY = (
    'Keep the full native stock and prior author-spectrum arms. Use the independent training-linked singleton '
    'index plus minimum independently recovered parent for multiple-parent rows. In the fill arm, replace an '
    'author PID only if its training link is absent and there is a recovered training-linked alternative, '
    'always taking the smallest such alternative. In the matched control, shift only the supplemental '
    'library fragment masses by +0.375 Da, with identical rows, spectra, parent precursor, intensity and '
    'candidate width. Unaffected queries retain the pinned author ranking. Labels are detached.'
)


def build_coordinates(inputs, out, audit, audit_pin):
    RDLogger.DisableLog('rdApp.*')
    scope = WINDOWS.split('/')[1]
    source = locate(inputs, WINDOW_SEAL, scope)
    window = json.loads(checked(source, audit['windows_sha256']))
    if (window['status'] != 'sealed' or window['no_labels'] is not True
            or window['original_pid_mounted'] is not False or window['competition_submission']
            or window['multiple_parent_rows'] != audit['groups']['all']['counts']['rows']
            or rdBase.rdkitVersion != '2026.03.3'):
        raise ValueError('Expected the original blind multi-parent windows')
    by_panel, recovered, pool_order, linked = recover(inputs, window['windows'])
    payload = json.dumps(recovered, separators=(',', ':'), sort_keys=True).encode()
    if sha256(payload).hexdigest() != audit['recovered_sha256']:
        raise ValueError('Independent recovery did not reproduce the verified parent sets')
    pid_path = locate(inputs, 'vt_pid.npy', PID.split('/')[1])
    if load_public_contract()['file_hash'](pid_path) != audit['published_sha256']:
        raise ValueError('The original author PID vector changed')
    author = np.load(pid_path, mmap_mode='r', allow_pickle=False)
    if author.shape != (ROWS,) or author.dtype != np.dtype('<i4'):
        raise ValueError('The author parent vector must be aligned to VT0')
    groups = {name: summarize(rows, recovered, author, pool_order, linked) for name, rows in by_panel.items()}
    if groups != audit['groups']:
        raise ValueError('The author comparison differs from the verified aggregate audit')
    minimum, supplemental = [], []
    for row in by_panel['all']:
        expected, parents = recovered[row]
        if parents:
            minimum.append([row, min(parents)])
        original = int(author[row])
        if original in linked:
            continue
        alternatives = [pid for pid in parents if pid in linked]
        if alternatives:
            supplemental.append([row, original, sorted(alternatives)])
    stats = groups['all']['counts']
    if (len(minimum), len(supplemental)) != (
            stats['any_parent'], stats['additional_training_when_released_unlinked']):
        raise ValueError('Unexpected supplemental training-link count')
    coordinates = json.dumps(dict(minimum=minimum, supplemental=supplemental),
                             separators=(',', ':'), sort_keys=True).encode() + b'\n'
    (out / COORDINATES).write_bytes(coordinates)
    result = dict(status='sealed', no_labels=True, competition_submission=False,
                  source_windows_ref=WINDOWS, source_windows_sha256=audit['windows_sha256'],
                  multiple_audit_sha256=audit_pin, original_pid_sha256=audit['published_sha256'],
                  recovered_sha256=audit['recovered_sha256'], coordinates_sha256=sha256(coordinates).hexdigest(),
                  minimum_rows=len(minimum), supplemental_rows=len(supplemental),
                  unresolved_rows=stats['rows'] - stats['any_parent'],
                  multiplicity_mismatch_rows=stats['rows'] - stats['count_matches'],
                  policy='Minimum PID uses only independently recovered parents. Supplemental rows keep the '
                         'author vector unless its published parent has no training link. Seal all recovered '
                         'training-linked alternatives in increasing PID order.')
    (out / INDEX_SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build_index(out):
    evidence = json.loads((REFS / AUDIT_RECEIPT).read_bytes())
    audit = evidence['result']
    if ((evidence['ref'], evidence['status'], evidence['kaggle_status'], audit['status'], audit['no_labels'],
         audit['scored_spectra'], audit['competition_submission']) !=
            (f'{OWNER}/{multiple.SLUG}/1', 'VERIFIED_AUDIT', 'COMPLETE', 'audited', True, False, False)):
        raise ValueError('Expected the exact completed parent-set audit')
    with TemporaryDirectory() as scratch:
        base = Path(scratch) / 'original'
        multiple.build(base)
        meta = json.loads((base / 'kernel-metadata.json').read_bytes())
        original = (base / 'run.py').read_bytes()
    if sha256(original).hexdigest() != evidence['runtime_sha256']:
        raise ValueError('The original parent recovery implementation changed')
    prefix, _ = original.decode().rsplit('\naudit(Path(', 1)
    source = '\n\n'.join((
        prefix,
        f'COORDINATES={COORDINATES!r}\nINDEX_SEAL={INDEX_SEAL!r}',
        getsource(build_coordinates),
        f'build_coordinates(inputs, Path("/kaggle/working"), {audit!r}, {evidence["aggregate_sha256"]!r})',
    )) + '\n'
    compile(source, INDEX_SLUG, 'exec')
    meta.update(id=f'{OWNER}/{INDEX_SLUG}', title=INDEX_SLUG)
    return write_package(out, meta, source.encode(), dict(observer_output=INDEX_SEAL, labels_mounted=False,
                                                          outputs=[INDEX_SEAL, COORDINATES]))


def align_indices(work, specs, asset, teacher, vt0):
    import numpy as np

    minimum, windows = load_index(work, specs, asset, vt0)
    scope = TEACHER_REF.split('/')[1]
    seal_path = checked(data_file(TEACHER_SEAL, scope), teacher['seal_sha256'])
    seal = json.loads(seal_path.read_bytes())
    if seal != teacher['result']:
        raise ValueError('The supplemental parent index differs from the observed sealed result')
    coordinates = json.loads(checked(seal_path.with_name(COORDINATES), seal['coordinates_sha256']).read_bytes())
    mins = np.asarray(coordinates['minimum'], dtype=np.int64)
    changes = coordinates['supplemental']
    rows = np.asarray([row for row, _, _ in changes], dtype=np.int64)
    choices = np.asarray([pids[0] for _, _, pids in changes], dtype=np.int64)
    author = np.load(checked(data_file('vt_pid.npy', 'casmi26-vtpid'), seal['original_pid_sha256']),
                     mmap_mode='r', allow_pickle=False)
    multi = np.load(vt0 / 'vt_npar.npy', mmap_mode='r', allow_pickle=False)
    dense = np.load(minimum, mmap_mode='r+', allow_pickle=False)
    if (author.shape != dense.shape or author.dtype != dense.dtype or mins.shape != (seal['minimum_rows'], 2)
            or len(rows) != seal['supplemental_rows'] or np.any(np.diff(mins[:, 0]) <= 0)
            or np.any(np.diff(rows) <= 0) or np.any(mins[:, 0] < 0) or np.any(mins[:, 0] >= len(author))
            or not np.all(np.isin(rows, mins[:, 0])) or np.any(multi[mins[:, 0]] <= 1)
            or np.any(dense[mins[:, 0]] != -1) or np.any(mins[:, 1] < 0)
            or np.any(mins[:, 1] > np.iinfo(np.int32).max) or np.any(choices < 0)
            or np.any(choices > np.iinfo(np.int32).max)
            or not np.array_equal(author[rows], [pid for _, pid, _ in changes])
            or any(not pids or sorted(set(pids)) != pids or pid in pids for _, pid, pids in changes)):
        raise ValueError('Unexpected row or parent coordinates in the sealed reconstruction')
    dense[mins[:, 0]] = mins[:, 1]
    dense.flush()
    del dense
    fill = work / 'vt_pid_fill.npy'
    dense = np.lib.format.open_memmap(fill, mode='w+', dtype=author.dtype, shape=author.shape)
    np.copyto(dense, author, casting='no')
    dense[rows] = choices
    dense.flush()
    del dense, author, multi
    return minimum, fill, rows, windows


def load_author(asset, specs):
    scope = AUTHOR_REF.split('/')[1]
    path = checked(data_file(AUTHOR_SEAL, scope), asset['sha256'])
    seal = json.loads(path.read_bytes())
    if (seal != asset['result'] or seal['status'] != 'sealed' or seal['no_labels'] is not True
            or seal['competition_submission'] or seal['arms'] != ['stock', 'pre_vt', 'parent_spectrum']
            or seal['panels'].keys() != specs.keys() or seal['vt_reexecutions'] != 4
            or any(panel['stock_csv_byte_parity'] is not True or any(panel[k] != v for k, v in specs[name].items())
                   for name, panel in seal['panels'].items())):
        raise ValueError('Original full-window author arm failed its exact archived controls')
    orders = json.loads(checked(path.with_name(AUTHOR_ORDERS), seal['orders_sha256']).read_bytes())
    if orders.keys() != specs.keys():
        raise ValueError('Original author orders changed their blinded panels')
    return orders, seal['panels']


def replay_panel(name, spec, module_dir, arguments, settings, reference, minimum, fill, rows, windows,
                 author_orders, author_panel, identify):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    before, stock, archived, active, _, _, _ = verify_panel(spec)
    if (len(active) != EXPECTED_ACTIVE[name] or active - archived.keys() or stock.keys() != author_orders.keys()):
        raise ValueError(f'Original active VT roster differs in {name}')
    by_alias = {sha256(f'{name}\0{mid}'.encode()).hexdigest(): mid for mid in active}
    if ({row['alias_sha256'] for row in windows} != by_alias.keys()
            or any((row['target_mass'], row['rows']) != (archived[by_alias[row['alias_sha256']]]['target'],
                                                       archived[by_alias[row['alias_sha256']]]['n_window'])
                   for row in windows)):
        raise ValueError(f'Independent index mass windows differ from the archived route in {name}')
    impacted = {by_alias[row['alias_sha256']] for row in windows
                if rows.searchsorted(row['stop_row']) > rows.searchsorted(row['first_row'])}
    if not impacted:
        raise ValueError(f'None of the prespecified augmented parent coordinates intersects {name}')
    submit = checked(mounted(BEFORE, spec['ref'].split('/')[1]), spec['pre_vt_sha256'])
    query = checked(mounted('test.parquet', spec['bridge'].split('/')[1]), spec['query_sha256'])
    with TemporaryDirectory(prefix='v80-teacher-panel-') as directory:
        work = Path(directory)
        train, mask_stats = original_parent_training(work / 'masked', query, spec['excluded_sources'], *reference)
        if mask_stats != author_panel['parent_reference_mask']:
            raise ValueError(f'Parent-reference exclusion differs from the original arm in {name}')
        observed = pq.read_table(query)
        aliases = observed['molecule_id']
        if set(aliases.to_pylist()) != stock.keys() or len(observed) != spec['scans']:
            raise ValueError(f'Original measured-query file differs in {name}')
        scores = {}
        for arm, expected, vector in (('minimum', active, minimum), ('fill', impacted, fill), ('shift', impacted, fill)):
            path = work / f'{arm}.parquet'
            pq.write_table(observed.filter(pc.is_in(aliases, value_set=pa.array(sorted(expected), type=aliases.type))), path)
            parent = dict(pid=str(vector), train=str(train), w=1.0, minm=4, gate=False, loud=True)
            if arm in ('fill', 'shift'):
                parent.update(altered_rows=rows.tolist(), shift_da=SHIFT_DA if arm == 'shift' else 0.0)
            rerun = runner_records(work, module_dir / 'vt_runner.py', arguments, path, submit,
                                   dict(settings, PS=parent), arm)
            if rerun.keys() != expected or any((rec['target'], rec['n_window']) !=
                    (archived[mid]['target'], archived[mid]['n_window']) for mid, rec in rerun.items()):
                raise ValueError(f'The reexecuted {arm} windows differ from the archive in {name}')
            scores[arm] = rerun
    ledger, actions = {}, Counter(dict.fromkeys(ARMS, 0))
    widths = Counter(dict.fromkeys(ARMS[2:], 0))
    positive_rows = Counter(dict.fromkeys(('fill', 'shift'), 0))
    measured_rows = Counter(dict.fromkeys(('fill', 'shift'), 0))
    for mid, ranking in stock.items():
        pinned = author_orders[mid]
        present = [identity_digest(key) for key in keys(ranking, identify)]
        if (pinned['stock'] != present or (mid not in active and pinned['parent_spectrum'] != present)
                or len(pinned['parent_spectrum']) != len(present)):
            raise ValueError(f'Author and native stock archives disagree in {name}')
        order = dict(stock=present, author=pinned['parent_spectrum'])
        for arm, ran in scores.items():
            order[arm] = order['author']
            if mid not in ran:
                continue
            result = ran[mid]
            if arm in measured_rows:
                measured_rows[arm] += result.get('ps_altered_available', 0)
                positive_rows[arm] += result.get('ps_altered_positive', 0)
            slate = merge(before[mid], result, RULE)
            if len(slate) == len(ranking):
                order[arm] = [identity_digest(key) for key in keys(slate, identify)]
            else:
                widths[arm] += 1
        if any(len(ranks) != len(set(ranks)) for ranks in order.values()):
            raise ValueError('An arm produced duplicate official identities')
        ledger[mid] = dict(routed=mid in active, impacted=mid in impacted, orders=order)
        actions.update({arm: rank != present for arm, rank in order.items()})
    if measured_rows['fill'] != measured_rows['shift'] or actions['author'] != author_panel['actions']['parent_spectrum']:
        raise ValueError(f'Unequal supplemental-spectrum exposure or author proof failed in {name}')
    return ledger, dict(spec, stock_csv_byte_parity=True, actions=dict(actions), budget_abstentions=dict(widths),
                        routed=len(active), impacted=len(impacted), parent_reference_mask=mask_stats,
                        supplemental_row_query_exposures=dict(measured_rows),
                        positive_supplemental_row_query_exposures=dict(positive_rows))


def replay(out, specs, modules, mask_code, asset, teacher, original):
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
    originals, author_panels = load_author(original, specs)
    ledger, panels, identify = {}, {}, identity_function()
    with TemporaryDirectory(prefix='v80-teacher-files-') as directory:
        work = Path(directory)
        for module, data in modules.items():
            (work / module).write_bytes(base64.b64decode(data, validate=True))
        minimum, fill, rows, windows = align_indices(work, specs, asset, teacher, vt0)
        for name, spec in specs.items():
            ledger[name], panels[name] = replay_panel(
                name, spec, work, (code, models, pool, vt0, fold), settings, (mask_code, train, index),
                minimum, fill, rows, windows[name], originals[name], author_panels[name], identify)
    data = json.dumps(ledger, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    (out / ORDERS).write_bytes(data)
    result = dict(status='sealed', no_labels=True, competition_submission=False, individual_structures_exported=False,
                  orders_sha256=sha256(data).hexdigest(), arms=list(ARMS), panels=panels, policy=POLICY,
                  author_ref=AUTHOR_REF, author_sha256=original['sha256'], teacher_ref=TEACHER_REF,
                  teacher_sha256=teacher['seal_sha256'], supplemental_rows=teacher['result']['supplemental_rows'],
                  unresolved_rows=teacher['result']['unresolved_rows'],
                  multiplicity_mismatch_rows=teacher['result']['multiplicity_mismatch_rows'], shift_da=SHIFT_DA,
                  vt_reexecutions=3 * len(panels), cases=sum(panel['cases'] for panel in panels.values()))
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def author_modules(author):
    modules = window.author_modules(author)
    runner = base64.b64decode(modules['vt_runner.py'], validate=True).decode()
    runner = replace_once(runner, "            print(f'parent spectra: {len(PSQ)}",
                          "            vc._PS['altered_rows'] = np.asarray(PS.get('altered_rows', []), dtype=np.int64)\n"
                          "            vc._PS['shift_da'] = float(PS.get('shift_da', 0.0))\n"
                          "            print(f'parent spectra: {len(PSQ)}")
    core = base64.b64decode(modules['vt_core.py'], validate=True).decode()
    before, sep, after = core.partition('def ps_evidence(q, pids):')
    if not sep:
        raise ValueError('Parent-spectrum scoring entry changed')
    evidence, sep, remainder = after.partition('\ndef molecule_logits(')
    if not sep:
        raise ValueError('Parent-spectrum scoring interval changed')
    evidence = replace_once(evidence, '    for j, p in enumerate(pids):\n',
                            '    available = np.zeros(len(pids), dtype=bool)\n    for j, p in enumerate(pids):\n')
    evidence = replace_once(evidence, '        if k not in cache:\n',
                            '        shift = _PS[\'shift_da\'] if altered[j] else 0.0\n'
                            '        cache_key = (k, shift)\n'
                            '        available[j] = altered[j] and any((k, ad) in lib for ad in q)\n'
                            '        if cache_key not in cache:\n')
    evidence = replace_once(evidence, '                    sc, n = ps_modcos(qs, ls)\n',
                            '                    if shift:\n'
                            '                        ls = (ls[0], ls[1] + shift, ls[2])\n'
                            '                    sc, n = ps_modcos(qs, ls)\n')
    evidence = replace_once(evidence, '            cache[k] = best\n        e[j] = cache[k]\n    return e\n',
                            '            cache[cache_key] = best\n        e[j] = cache[cache_key]\n    return e, available\n')
    core = before + 'def ps_evidence(q, pids, altered):' + evidence + sep + remainder
    scoring = "            pse = ps_evidence(psq, np.concatenate([np.asarray(t['pid'][a:b]) if t.get('pid') is not None else np.full(b - a, -1) for t, a, b in parts]))\n"
    core = replace_once(core, scoring, '''            pids = np.concatenate([np.asarray(t['pid'][a:b]) if t.get('pid') is not None
                                   else np.full(b - a, -1) for t, a, b in parts])
            altered_rows = _PS['altered_rows']
            altered = np.zeros(n, dtype=bool)
            start = 0
            for tier, first, stop in parts:
                if tier.get('pid') is not None:
                    lo, hi = altered_rows.searchsorted([first, stop])
                    altered[start + altered_rows[lo:hi] - first] = True
                start += stop - first
            pse, available = ps_evidence(psq, pids, altered)
            out['ps_altered_available'] = int(available.sum())
            out['ps_altered_positive'] = int((altered & (pse > 0)).sum())
''')
    for name, patched in (('vt_core.py', core), ('vt_runner.py', runner)):
        compile(patched, name, 'exec')
        modules[name] = base64.b64encode(patched.encode()).decode()
    return modules


def observed_index():
    receipt = json.loads((REFS / INDEX_RECEIPT).read_bytes())
    seal = receipt['result']
    audit = json.loads((REFS / AUDIT_RECEIPT).read_bytes())
    if ((receipt['ref'], receipt['status'], receipt['kaggle_status']) != (TEACHER_REF, 'VERIFIED_BLIND', 'COMPLETE')
            or (seal['status'], seal['no_labels'], seal['competition_submission']) != ('sealed', True, False)
            or seal['multiple_audit_sha256'] != audit['aggregate_sha256']
            or (seal['minimum_rows'], seal['supplemental_rows'], seal['unresolved_rows'],
                seal['multiplicity_mismatch_rows']) != (3173, 134, 7, 567)):
        raise ValueError('Exact supplemental coordinates must be sealed before score replay')
    return dict(seal_sha256=receipt['aggregate_sha256'], result=seal)


def observed_author():
    proof = singleton.no_parent_status()
    if proof['status'] != 'verified' or proof['ref'] != AUTHOR_REF:
        raise ValueError('Expected the verified original author comparison')
    receipt = json.loads((REFS / '075-v80-parent-spectrum-window-blind-v2-2026-11-30.json').read_bytes())
    return dict(sha256=proof['sha256'], result=receipt['result'])


def build_blind(out, author):
    specs = native.inputs_from_verified_receipts()
    riken = json.loads((REFS / '075-riken-pc-guard-v80-archive-2026-11-29.json').read_bytes())
    e180 = json.loads((REFS / '075-e18096-v80-source-held-2026-11-30.json').read_bytes())
    specs['riken80'].update(bridge=riken['bridge'], excluded_sources=['riken', 'nist'])
    specs['e18096'].update(bridge=e180['bridge_package']['ref'], excluded_sources=list(window.SOURCE_MASK))
    with TemporaryDirectory(prefix='v80-parent-teacher-native-') as directory:
        path = Path(directory) / 'native'
        native.build(path)
        native_code, _, _ = (path / 'run.py').read_text().partition('\ndef diagnose_panel(')
        meta = json.loads((path / 'kernel-metadata.json').read_bytes())
    mask = (HERE.parent / 'four_arm/baseline/reference_mask.py').read_text()
    mask = replace_once(mask, "PANEL = Path('/tmp/four_arm_comp')", 'PANEL = parent_mask_root')
    runner = replace_once(getsource(window.runner_records), r'parent-spectrum evidence non-zero for [1-9]\d*/',
                          r'parent-spectrum evidence non-zero for \d+/')
    constants = {name: globals()[name] for name in ('SEAL', 'ORDERS', 'ARMS', 'POLICY', 'SHIFT_DA', 'TEACHER_REF',
                 'TEACHER_SEAL', 'COORDINATES', 'AUTHOR_REF', 'AUTHOR_SEAL', 'AUTHOR_ORDERS')}
    constants.update({key: getattr(singleton, key) for key in ('INDEX_REF', 'INDEX_FILE', 'INDEX_SEAL_FILE', 'EXPECTED_ACTIVE')})
    constants.update(TRAIN_SHA=window.TRAIN_SHA, INDEX_SHA=window.INDEX_SHA)
    asset, teacher, original = singleton.index_asset(), observed_index(), observed_author()
    source = '\n\n'.join((native_code, 'import base64, os, re\nfrom tempfile import TemporaryDirectory',
                            '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
                            *map(getsource, (window.data_file, window.original_parent_training)), runner,
                            *map(getsource, (singleton.load_index, align_indices, load_author, replay_panel, replay)),
                            f'replay(out,{specs!r},{author_modules(author)!r},{mask!r},{asset!r},{teacher!r},{original!r})')) + '\n'
    compile(source, BLIND_SLUG, 'exec')
    meta.update(id=f'{OWNER}/{BLIND_SLUG}', title=BLIND_SLUG, dataset_sources=list(window.DATASETS),
                kernel_sources=[*(value['ref'] for value in specs.values()), *(value['bridge'] for value in specs.values()),
                                window.SCORER, singleton.INDEX_REF, TEACHER_REF, AUTHOR_REF],
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'])
    return write_package(out, meta, source.encode(), dict(device='CPU', labels_mounted=False, outputs=[SEAL, ORDERS],
                         cases=sum(spec['cases'] for spec in specs.values()), vt_reexecutions=6))


def summarize_panel(orders, truth, panel, disjoint):
    if orders.keys() != truth.keys() or len(truth) != panel['cases']:
        raise ValueError('Detached sources and blinded parent orders differ in roster')
    rows, actions = [], Counter(dict.fromkeys(ARMS, 0))
    for mid, record in sorted(orders.items()):
        target, scaffold, stock_rank, _ = truth[mid]
        arms = record['orders']
        routed, impacted = record['routed'], record['impacted']
        if (set(arms) != set(ARMS) or type(routed) is not bool or type(impacted) is not bool
                or (impacted and not routed) or (not routed and any(rank != arms['stock'] for rank in arms.values()))
                or (not impacted and (arms['fill'] != arms['author'] or arms['shift'] != arms['author']))):
            raise ValueError('Detached parent arms have an unexpected route or comparison')
        row = dict(molecule_id=mid, scaffold=scaffold, routed=routed, impacted=impacted)
        expected = identity_digest(target)
        for arm, order in arms.items():
            if (not isinstance(order, list) or not 1 <= len(order) == len(arms['stock']) <= 25
                    or len(set(order)) != len(order) or any(not re.fullmatch('[a-f0-9]{64}', key) for key in order)):
                raise ValueError('Invalid identity ledger or unequal candidate width')
            row[arm] = next((rank for rank, key in enumerate(order, 1) if key == expected), 0)
            actions[arm] += order != arms['stock']
        if row['stock'] != stock_rank:
            raise ValueError('The sealed stock ranking differs from independently scored rank')
        rows.append(row)
    if (dict(actions) != panel['actions'] or sum(row['routed'] for row in rows) != panel['routed']
            or sum(row['impacted'] for row in rows) != panel['impacted']):
        raise ValueError('Detached reroute scopes differ from the blinded seal')

    def report(selected):
        result = dict(cases=len(selected))
        if not selected:
            return result
        pairs = [('author', 'stock'), ('minimum', 'author'), ('minimum', 'stock'), ('fill', 'stock'),
                 ('fill', 'author'), ('shift', 'author'), ('fill', 'shift')]
        for arm, baseline in pairs:
            stats = summary(selected, arm, baseline)
            stats['cutoffs'] = {k: dict(count=v['count'], gained=len(v['gained']), lost=len(v['lost']))
                                for k, v in stats['cutoffs'].items()}
            stats['digest_order_changes'] = sum(orders[row['molecule_id']]['orders'][arm] !=
                                                orders[row['molecule_id']]['orders'][baseline] for row in selected)
            result[f'{arm}_vs_{baseline}'] = stats
        return result

    groups = dict(all=report(rows), active_vt=report([row for row in rows if row['routed']]),
                  supplemental_windows=report([row for row in rows if row['impacted']]))
    if disjoint:
        groups['both_scaffold_disjoint'] = report([row for row in rows if row['molecule_id'] in disjoint])
        groups['supplemental_and_both_scaffold_disjoint'] = report(
            [row for row in rows if row['impacted'] and row['molecule_id'] in disjoint])
    return dict(cases=len(rows), stock_rank_parity=len(rows), groups=groups)


def build_grade(out):
    receipt = json.loads((REFS / BLIND_RECEIPT).read_bytes())
    seal = receipt['result']
    specs = native.inputs_from_verified_receipts()
    if ((receipt['ref'], receipt['status'], receipt['kaggle_status']) != (BLIND, 'VERIFIED_BLIND', 'COMPLETE')
            or (seal['status'], seal['no_labels'], seal['competition_submission']) != ('sealed', True, False)
            or tuple(seal['arms']) != ARMS or seal['policy'] != POLICY or seal['shift_da'] != SHIFT_DA
            or (seal['teacher_ref'], seal['teacher_sha256']) != (TEACHER_REF, observed_index()['seal_sha256'])
            or (seal['author_ref'], seal['author_sha256']) != (AUTHOR_REF, observed_author()['sha256'])
            or seal['vt_reexecutions'] != 6 or seal['cases'] != 176 or seal['panels'].keys() != specs.keys()
            or any(panel['stock_csv_byte_parity'] is not True or panel['routed'] != singleton.EXPECTED_ACTIVE[name]
                   or not 0 < panel['impacted'] <= panel['routed']
                   or any(panel[k] != v for k, v in specs[name].items()) for name, panel in seal['panels'].items())):
        raise ValueError('Expected the exact blinded measured-source replays before truth mount')
    riken = json.loads((REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
    e180 = json.loads((REFS / '075-e18096-v80-native-stage-score-2026-11-30.json').read_bytes())['stages']['grade']
    riken_code, e180_code, prior = detached.verified_replays(riken, e180)
    cfg = dict(blind_sha256=receipt['aggregate_sha256'], blind=seal, riken_result_file=detached.riken.RESULT,
               riken_result_sha256=riken['result_sha256'], e180_label_inputs=e180['result']['archive']['label_inputs'],
               e180_grade=dict(ref=e180['ref'], result_file=detached.e180.RESULT, rows_file=detached.e180.ROWS,
                               result_sha256=e180['result_sha256'], rows_sha256=e180['result']['rows_sha256']))
    scorer = getsource(detached.grade)
    old = ("        raw = read_raw_pre_vt(inputs, panel, identify) if panel['strata']['budget_abstentions_pre_vt'] else None\n"
           '        reports[name] = summarize_panel(ledger[name], truth, panel, disjoint, raw)')
    scorer = replace_once(scorer, old, '        reports[name] = summarize_panel(ledger[name], truth, panel, disjoint)')
    scorer = replace_once(scorer, "    identify = namespace['identity_function']()\n", '')
    scorer = replace_once(scorer, 'panels=reports, new_model_requests=0,',
                          "panels=reports, cases=seal['cases'], vt_reexecutions=seal['vt_reexecutions'],\n"
                          "                  author_ref=seal['author_ref'], teacher_ref=seal['teacher_ref'],")
    constants = {name: globals()[name] for name in ('ARMS', 'BLIND', 'SEAL', 'ORDERS', 'RESULT')}
    entry = '\n\n'.join((
        'import csv,json,re\nfrom collections import Counter,defaultdict\nfrom hashlib import file_digest,sha256\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory',
        '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        *map(getsource, (detached.exact_input, detached.riken_identity, detached.identity_digest, summarize_panel)),
        scorer, f'grade(Path("/kaggle/input"),Path("/kaggle/working"),{cfg!r},{riken_code!r},{e180_code!r})',
    )) + '\n'
    compile(entry, GRADE_SLUG, 'exec')
    assets = {key: list(dict.fromkeys(value for item in prior for value in item[key]))
              for key in ('kernel_sources', 'dataset_sources', 'competition_sources')}
    assets['kernel_sources'].extend((BLIND, e180['ref']))
    meta = dict(id=f'{OWNER}/{GRADE_SLUG}', title=GRADE_SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=prior[0]['docker_image'], **assets)
    return write_package(out, meta, entry.encode(), dict(device='CPU', labels_mounted_only_in_grade=True,
                                                        outputs=[RESULT]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for name, build in (('index', build_index), ('blind', build_blind), ('grade', build_grade)):
        stage = stages.add_parser(name)
        stage.add_argument('--out', type=Path, required=True)
        if name == 'blind':
            stage.add_argument('--author', type=Path, required=True)
        stage.set_defaults(build=build)
    options = vars(parser.parse_args())
    options.pop('stage')
    builder = options.pop('build')
    print(json.dumps(builder(**options), allow_nan=False))
