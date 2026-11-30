"""Replay parent-spectrum evidence over fixed v80 virtual-tier candidates on Kaggle."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_vt_score_only_diagnostic as stock_vt
import v80_vt_score_only_grade as detached


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-v80-parent-spectrum-fixed'
BLIND = f'{OWNER}/{SLUG}-blind/1'
SEAL = 'v80_parent_spectrum_fixed_seal.json'
ORDERS = 'v80_parent_spectrum_fixed_orders.json'
RESULT = 'v80_parent_spectrum_fixed_grade.json'
AUTHOR = 'ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence/1'
AUTHOR_SHA = '13b9660a2acce12c39f34fe5b84bed6d6d7ec5d88805343ed4572a165bc1f897'
CORE_SHA = '7f1c1b640dd676eb3bb99f667e337b1695dfdd455bf2ae4ea765b10eb6b73b31'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
VT = 'ishankarnick/casmi26-vt0/1'
PID = 'ishankarnick/casmi26-vtpid/1'
LP = 'ishankarnick/casmi26-vtlp/2'
POOL = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
N_VT = 47_702_392
ARMS = ('stock', 'real_parent', 'matched_real_parent', 'matched_wrong_parent')
POLICY = ('The archived stock route and merge reproduce all terminal rankings byte for byte. '
          'Freeze the original VT candidate set, first 40 scorer scores, and final merge gate. Add only '
          'the published weight-one parent-spectrum evidence before reordering those existing scores. '
          'Check exact row, precursor-window, learned-prior, and PubChem flag alignment before retrieving a parent. '
          'Official training references drop the held acquisition source and near copies of anonymous queries, '
          'then use the first six retained scans per parent and adduct. '
          'Wrong-spectrum controls use a different query in the same cohort with the same supported adduct and '
          'scan counts, within 10 Da for each matched precursor. Preserve the recipient precursor. '
          'No new VT candidates, model requests, preselection replay, or new scorer normalization. '
          'Source exposure may remain through independently collected training examples or the frozen models.')


def panel_inputs():
    known = stock_vt.inputs_from_verified_receipts()
    riken = json.loads((REFS / '075-riken-pc-guard-acquisition-bridge-2026-11-29.json').read_bytes())
    e180 = json.loads((REFS / '075-e18096-v80-source-held-2026-11-30.json').read_bytes())['stages']['bridge']
    for name, ref, pin, source_mask in (
        ('riken80', riken['kernel'], riken['seal_sha256'], 'riken'),
        ('e18096', e180['ref'], e180['seal_sha256'], 'enveda180'),
    ):
        known[name].update(bridge_ref=ref, bridge_sha256=pin, blocked_source=source_mask)
    return known


def author_functions(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != AUTHOR_SHA:
        raise ValueError('Expected the published Ishan version 1 notebook')
    cell = ''.join(json.loads(raw)['cells'][30]['source'])
    bundle, = (node for node in ast.parse(cell).body if isinstance(node, ast.Assign) and
               any(isinstance(key, ast.Name) and key.id == '_VT_FILES' for key in node.targets))
    core = base64.b64decode(ast.literal_eval(bundle.value)['vt_core.py'])
    if sha256(core).hexdigest() != CORE_SHA:
        raise ValueError('Published parent-spectrum implementation changed')
    code = core.decode()
    names = ('ps_consensus', 'ps_modcos', 'ps_evidence', 'merge')
    selected = {node.name: ast.get_source_segment(code, node) for node in ast.parse(code).body
                if isinstance(node, ast.FunctionDef) and node.name in names}
    return '\n\n'.join(selected[name] for name in names)


def locate(ref, name):
    slug = ref.split('/')[1].casefold() if '/' in ref else ref.casefold()
    matches = [path for path in inputs.rglob(name) if slug in {part.casefold() for part in path.parts}]
    if len(matches) != 1:
        raise ValueError(f'Expected one source file {name} from {ref}')
    return matches[0]


def measured_queries(spec):
    bridge = checked_json(locate(spec['bridge_ref'], 'acquisition_bridge_seal.json'), spec['bridge_sha256'])
    if (bridge['status'], bridge['cases'], bridge['scans'], bridge['output_sha256']['test.parquet']) != (
            'BRIDGED', spec['cases'], spec['scans'], spec['query_sha256']):
        raise ValueError('The anonymous held measurement bridge does not bind the archived VT records')
    path = checked(locate(spec['bridge_ref'], 'test.parquet'), spec['query_sha256'])
    cols = ['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    query = pq.read_table(path, columns=cols).to_pylist()
    all_ids = {row['molecule_id'] for row in query}
    if len(query) != spec['scans'] or len(all_ids) != spec['cases']:
        raise ValueError('Anonymous measured roster differs')
    groups = {mid: defaultdict(list) for mid in all_ids}
    for row in query:
        precursor = row['precursor_mz']
        if row['adduct'] in PS_ADD and precursor is not None and isfinite(precursor) and precursor > 0:
            groups[row['molecule_id']][row['adduct']].append(
                (float(precursor), row['ms2_mzs'], row['ms2_normalized_intensities']))
    scans, profiles, copies = {}, {}, []
    for mid, group in sorted(groups.items()):
        scans[mid] = {}
        profiles[mid] = []
        for ad, rows in sorted(group.items()):
            consensus = ps_consensus(rows)
            if consensus is not None:
                scans[mid][ad] = consensus
                profiles[mid].append((ad, len(rows)))
            copies.extend((precursor, *peaks(mz, intensity, precursor)) for precursor, mz, intensity in rows)
        profiles[mid] = tuple(profiles[mid])
    return scans, profiles, copies


def wrong_spectra(mid, queries, profiles):
    actual = queries[mid]
    if not actual:
        return {}
    available = [(max(abs(actual[ad][0] - donor[ad][0]) for ad in actual), other)
                 for other, donor in queries.items() if other != mid and profiles[other] == profiles[mid]]
    if not available:
        return {}
    error, other = min(available)
    if error > 10.:
        return {}
    return {ad: (actual[ad][0], *queries[other][ad][1:]) for ad in actual}


def tier_source():
    files = {name: locate(VT, f'vt_{name}.npy') for name in ('mass', 'off', 'smiles')}
    pc = files['mass'].with_name('vt_pc.npy')
    if pc.is_file():
        files['pc'] = pc
    files['pid'] = locate(PID, 'vt_pid.npy')
    files['lp'] = locate(LP, 'vt_lp_e1.npy')
    if files['pid'].stat().st_size != 190_809_696:
        raise ValueError('The versioned parent-id file changed size')
    arrays = {name: np.load(path, mmap_mode='r', allow_pickle=False) for name, path in files.items()}
    if (any(arrays[key].shape != (N_VT,) for key in ('mass', 'pid', 'lp'))
            or ('pc' in arrays and arrays['pc'].shape != (N_VT,))
            or arrays['off'].shape != (N_VT + 1,) or arrays['pid'].dtype != np.dtype('<i4')
            or int(arrays['off'][0]) != 0 or int(arrays['off'][-1]) != len(arrays['smiles'])):
        raise ValueError('Parent, learned prior and candidate rows are misaligned')
    return arrays, dict(parent_ids_sha256=digest(files['pid']), vt_mass_sha256=digest(files['mass']),
                        learned_prior_sha256=digest(files['lp']), rows=N_VT, pubchem_flags='pc' in files)


def row_ids(record, tier, counts):
    target = float(record['target'])
    start = int(np.searchsorted(tier['mass'], target / (1 + 4.6e-6), 'left'))
    end = int(np.searchsorted(tier['mass'], target / (1 - 3.0e-6), 'right'))
    if end - start != record['n_window']:
        raise ValueError('Published single-step tier did not reproduce the original VT mass window')
    length = len(record['sn'])
    selected = {literal.encode('ascii'): index for index, literal in enumerate(record['smiles'][:length])}
    if len(selected) != length:
        raise ValueError('Duplicate literal in the fixed archived neural slate')
    offsets = tier['off'][start:end + 1].astype(np.int64)
    base = int(offsets[0])
    encoded = bytes(tier['smiles'][base:int(offsets[-1])])
    pids = [set() for _ in range(length)]
    flags = tier.get('pc')
    for i, (left, right) in enumerate(zip(offsets[:-1], offsets[1:], strict=True), start):
        j = selected.get(encoded[int(left)-base:int(right)-base])
        if (j is not None and float(tier['lp'][i]) * .25 == record['prior'][j]
                and (1 if flags is None else int(flags[i])) == record['pc'][j]):
            pids[j].add(int(tier['pid'][i]))
    if any(not item for item in pids):
        raise ValueError('A fixed VT neural row disagrees with the released window, prior or PubChem flag')
    counts['candidate_rows_checked'] += len(pids)
    counts['ambiguous_parent_rows'] += sum(len(item) > 1 for item in pids)
    return [next(iter(item)) if len(item) == 1 else -1 for item in pids]


def original_parent_map(pids):
    pool = pq.read_table(locate(POOL, 'pool_meta.parquet'), columns=['pid', 'train_sid']).to_pandas()
    train = pq.read_table(locate(POOL, 'train_structs.parquet'), columns=['sid', 'inchikey14']).to_pandas()
    if pool['pid'].duplicated().any() or train['sid'].duplicated().any():
        raise ValueError('Stable parent ids or official structure ids are duplicated')
    rows = pool[pool['pid'].isin(pids) & pool['train_sid'].notna() & (pool['train_sid'] >= 0)]
    train_keys = train.set_index('sid')['inchikey14']
    parent_keys = {int(row.pid): train_keys.get(int(row.train_sid)) for row in rows.itertuples(index=False)}
    return {index: key for index, key in parent_keys.items() if isinstance(key, str) and len(key) == 14}


def is_copy(precursor, mz, intensity, copies):
    nearby = [(x, y) for mass, x, y in copies if abs(mass - precursor) <= max(.01, mass * 20e-6)]
    if not nearby:
        return False
    rx, ry = peaks(mz, intensity, precursor)
    if not len(rx):
        return False
    for x, y in nearby:
        if not len(x):
            continue
        a, b = np.where(np.abs(x[:, None] - rx) <= .01)
        weights = y[a] * ry[b]
        u, v, score = set(), set(), 0.
        for i in np.argsort(-weights, kind='stable'):
            if a[i] not in u and b[i] not in v:
                u.add(a[i]); v.add(b[i]); score += float(weights[i])
        if len(u) >= min(4, len(x), len(rx)) and score >= .98:
            return True
    return False


def reference_spectra(parent_keys, by_panel):
    train_path = checked(locate(COMP, 'train.parquet'), TRAIN_SHA)
    fields = ('inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'ingest_lib')
    desired = set(parent_keys.values())
    collected = {name: defaultdict(list) for name in by_panel}
    for batch in pq.ParquetFile(train_path).iter_batches(batch_size=100_000, columns=fields):
        keys, adduct, source = (batch.column(name).to_pylist() for name in ('inchikey14', 'adduct', 'ingest_lib'))
        for name, (spec, copies, counts) in by_panel.items():
            got = collected[name]
            indices = [index for index, (key, ad) in enumerate(zip(keys, adduct, strict=True))
                       if key in desired and ad in PS_ADD and len(got.get((key, ad), ())) < 6]
            for index in indices:
                group = keys[index], adduct[index]
                if len(got.get(group, ())) >= 6:
                    continue
                provenance = re.sub(r'[^a-z0-9]+', '', str(source[index]).lower())
                if spec['blocked_source'] in provenance or (name == 'riken80' and 'nist' in provenance):
                    counts['masked_source_rows'] += 1
                    continue
                m, mz, intensity = (batch.column(field)[index].as_py() for field in fields[2:5])
                if not (m is not None and isfinite(m) and m > 0 and mz and intensity and len(mz) == len(intensity)):
                    continue
                if is_copy(m, mz, intensity, copies):
                    counts['near_copy_rows'] += 1
                    continue
                got[group].append((m, np.asarray(mz, np.float64), np.asarray(intensity, np.float32)))
    return {name: {key: spec for key, rows in values.items() if (spec := ps_consensus(rows)) is not None}
            for name, values in collected.items()}


def apply_record(original, parent_scores, before):
    order = list(np.argsort(-np.asarray(original['sn']) - parent_scores, kind='stable'))
    n = len(order)
    revised = dict(original)
    for field in ('smiles', 'keys', 's'):
        values = original[field]
        revised[field] = [values[i] for i in order] + list(values[n:])
    if len(set(revised['keys'])) != len(original['keys']) or set(revised['keys']) != set(original['keys']):
        raise ValueError('Fixed parent-spectrum replay changed the VT candidate set')
    return merge(before, revised, RULE), order != list(range(n))


def blind(out, specs):
    global _PS
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    tier, sizes = tier_source()
    state, reference_specs, needed = {}, {}, set()
    for name, spec in specs.items():
        before, stock, records, active, _, _, _ = verify_panel(spec)
        queries, profiles, copies = measured_queries(spec)
        if queries.keys() != stock.keys():
            raise ValueError('The anonymous queries and the archive differ')
        counts = Counter(dict.fromkeys(('stock_vt_active', 'active_with_neural_records', 'candidate_rows_checked',
            'ambiguous_parent_rows', 'masked_source_rows', 'near_copy_rows', 'real_order_actions', 'real_nonzero',
            'matched_wrong_nonzero', 'matched', 'width_abstentions'), 0))
        counts['stock_vt_active'] = len(active)
        ids = {}
        for mid in sorted(active & records.keys()):
            row = records[mid]
            sn = row.get('sn') or []
            if not queries[mid] or len(sn) < 2:
                continue
            sizes_row = tuple(len(row[key]) for key in ('smiles', 'keys', 's', 'pc', 'prior'))
            if len(sn) > 40 or len(sn) > min(sizes_row) or len(set(sizes_row)) != 1 or not all(map(isfinite, sn)):
                raise ValueError('Invalid or incomplete archived neural ordering')
            if any(right > left for left, right in zip(sn, sn[1:])):
                raise ValueError('The archived combined neural scores are not sorted')
            ids[mid] = row_ids(row, tier, counts)
            needed.update(p for p in ids[mid] if p >= 0)
        counts['active_with_neural_records'] = len(ids)
        state[name] = (before, stock, records, queries, profiles, ids, counts)
        reference_specs[name] = (spec, copies, counts)
    parent_keys = original_parent_map(needed)
    libraries = reference_spectra(parent_keys, reference_specs)
    identify = identity_function()
    ledger, panels = {}, {}
    for name, (before, stock, scores, queries, profiles, ids, counts) in state.items():
        library = libraries[name]
        _PS = dict(lib=library, pk=parent_keys, minm=4)
        actions, by_query = Counter(dict.fromkeys(ARMS, 0)), {}
        for mid, original in stock.items():
            answer = dict.fromkeys(ARMS, original)
            paired = False
            if mid in ids:
                evidence = ps_evidence(queries[mid], ids[mid])
                real, changed = apply_record(scores[mid], evidence, before[mid])
                counts['real_nonzero'] += bool(np.any(evidence))
                counts['real_order_actions'] += changed
                if len(real) == len(original):
                    answer['real_parent'] = real
                else:
                    counts['width_abstentions'] += 1
                wrong = wrong_spectra(mid, queries, profiles)
                if wrong:
                    control = ps_evidence(wrong, ids[mid])
                    proposed, _ = apply_record(scores[mid], control, before[mid])
                    if len(real) == len(proposed) == len(original):
                        answer['matched_real_parent'], answer['matched_wrong_parent'] = real, proposed
                        paired = True
                        counts['matched_wrong_nonzero'] += bool(np.any(control))
            orders = {arm: [identity_digest(key) for key in keys(candidate, identify)] for arm, candidate in answer.items()}
            for arm in ARMS:
                actions[arm] += orders[arm] != orders['stock']
            counts['matched'] += paired
            by_query[mid] = dict(orders=orders, paired=paired)
        ledger[name] = by_query
        panels[name] = dict(**specs[name], stock_csv_byte_parity=True, candidate_sets_fixed=True,
                            parent_consensus_spectra=len(library), actions=dict(actions), counts=dict(counts))
    raw = json.dumps(ledger, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    (out / ORDERS).write_bytes(raw)
    report = dict(status='sealed', no_labels=True, archived_panels=len(panels), cases=sum(p['cases'] for p in panels.values()),
                  new_model_requests=0, competition_submission=False, individual_structures_exported=False,
                  orders_sha256=sha256(raw).hexdigest(), arms=list(ARMS), panels=panels, assets=sizes,
                  author_ref=AUTHOR, author_core_sha256=CORE_SHA, train_sha256=TRAIN_SHA, policy=POLICY)
    (out / SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, allow_nan=False), flush=True)


def summarize(orders, truth, panel, disjoint):
    if orders.keys() != truth.keys() or len(truth) != panel['cases']:
        raise ValueError('Frozen VT orders and detached truth do not share the same roster')
    rows, actions = [], Counter(dict.fromkeys(ARMS, 0))
    for mid, item in sorted(orders.items()):
        expected, scaffold, previous, _ = truth[mid]
        arms, paired = item['orders'], item['paired']
        if set(arms) != set(ARMS) or type(paired) is not bool:
            raise ValueError('Archive does not contain all frozen arms and the pairing flag')
        if not paired and (arms['matched_real_parent'] != arms['stock'] or arms['matched_wrong_parent'] != arms['stock']):
            raise ValueError('A paired arm operated outside the anonymous matched group')
        row = dict(molecule_id=mid, scaffold=scaffold, paired=paired)
        target = identity_digest(expected)
        for arm, keys in arms.items():
            if (not 1 <= len(keys) == len(arms['stock']) <= 25 or len(keys) != len(set(keys))
                    or any(not re.fullmatch('[0-9a-f]{64}', key) for key in keys)):
                raise ValueError('A frozen arm changed count, or wrote non-unique identities')
            row[arm] = next((rank for rank, key in enumerate(keys, 1) if key == target), 0)
            actions[arm] += keys != arms['stock']
        if row['stock'] != previous:
            raise ValueError('Independent stock rank did not reproduce')
        rows.append(row)
    if dict(actions) != panel['actions'] or sum(row['paired'] for row in rows) != panel['counts']['matched']:
        raise ValueError('Frozen effects or paired cases no longer match the blind receipt')

    def report(chosen):
        metrics = {}
        for arm, control in ((*((a, 'stock') for a in ARMS), ('matched_real_parent', 'matched_wrong_parent'))):
            if not chosen:
                continue
            item = summary(chosen, arm, control)
            item['cutoffs'] = {k: dict(count=v['count'], gained=len(v['gained']), lost=len(v['lost']))
                               for k, v in item['cutoffs'].items()}
            metrics[f'{arm}_vs_{control}'] = item
        return dict(cases=len(chosen), metrics=metrics)

    strata = dict(all=report(rows), matched=report([row for row in rows if row['paired']]))
    if disjoint:
        strata['both_scaffold_disjoint'] = report([row for row in rows if row['molecule_id'] in disjoint])
    return dict(cases=len(rows), stock_rank_parity=len(rows), strata=strata)


def build_blind(out, author):
    specs = panel_inputs()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    attribution = stock_vt.attribution
    constants = {name: globals()[name] for name in (
        'SEAL', 'ORDERS', 'ARMS', 'POLICY', 'COMP', 'VT', 'PID', 'LP', 'POOL', 'N_VT', 'TRAIN_SHA', 'AUTHOR', 'CORE_SHA')}
    constants.update({name: getattr(attribution.archived, name) for name in (
        'BLIND_SEAL', 'ARCHIVE', 'BLIND_FILE', 'ACTIONS', 'APEX', 'PRE_APEX', 'POST_APEX', 'STOCK')})
    constants.update({name: getattr(attribution, name) for name in ('BEFORE', 'VT_RECORDS', 'VT_ROUTE', 'PRE_UNIQ', 'LOCK', 'RULE')})
    constants.update(AUTHOR_SHA=attribution.archived.V80_SHA, PS_ADD=('[M+H]+', '[M-H]-'), PS_TOL=.02, PS_TOPK=60)
    header = ('import json,re,subprocess,sys\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n'
              'from hashlib import sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
              'import numpy as np\nimport pyarrow.parquet as pq\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")\n_PS=None')
    helpers = (functions(attribution.archived.SUPPORT / 'riken_fp_uniq.py', ('digest', 'mounted', 'checked')),
               functions(HERE / 'pc_guard_blind_score.py', ('checked_json', 'archived_rankings')),
               functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
               functions(HERE.parent / 'four_arm/baseline/reference_mask.py', ('peaks',)),
               getsource(stock_vt.e180.identity_digest), getsource(attribution.keys), author_functions(author),
               *map(getsource, (stock_vt.verify_panel, locate, measured_queries, wrong_spectra, tier_source, row_ids,
                                original_parent_map, is_copy, reference_spectra, apply_record, blind)))
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{k}={v!r}' for k, v in constants.items()), *helpers, f'blind(out,{specs!r})')) + '\n'
    compile(runtime, BLIND, 'exec')
    kernels = list(dict.fromkeys(value[key] for value in specs.values() for key in ('ref', 'bridge_ref')))
    meta = dict(id=BLIND.rsplit('/', 1)[0], title=SLUG+'-blind', code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[COMP], kernel_sources=kernels,
                dataset_sources=[common['WHEEL']+'/1', VT, PID, LP, POOL], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', labels_mounted=False, outputs=[SEAL, ORDERS],
                                                            panels=specs, new_model_requests=0))


def build_grade(out, blind_pin, blind_version=1):
    if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
        raise ValueError('Expected the verified blind seal SHA-256')
    specs = panel_inputs()
    riken = json.loads((REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
    e180 = json.loads((REFS / '075-e18096-v80-native-stage-score-2026-11-30.json').read_bytes())['stages']['grade']
    if riken['status'] != 'VERIFIED_RETROSPECTIVE' or e180['status'] != 'VERIFIED':
        raise ValueError('Expected verified independent original terminal ranks')
    riken_code, e180_code, previous = detached.verified_replays(riken, e180)
    grade = getsource(detached.grade)
    old = "    if seal != cfg['blind']:\n"
    new = ("    if (seal['status'] != 'sealed' or seal['policy'] != POLICY or seal['arms'] != list(ARMS)\n"
           "            or seal['no_labels'] is not True or seal['competition_submission'] or seal['new_model_requests']\n"
           "            or seal['train_sha256'] != TRAIN_SHA or seal['author_core_sha256'] != CORE_SHA\n"
           "            or set(seal['panels']) != set(cfg['panels'])\n"
           "            or any(any(p.get(k) != v for k, v in cfg['panels'][n].items())\n"
           "                   or p['stock_csv_byte_parity'] is not True or p['candidate_sets_fixed'] is not True\n"
           "                   for n, p in seal['panels'].items())):\n")
    anchor = "        raw = read_raw_pre_vt(inputs, panel, identify) if panel['strata']['budget_abstentions_pre_vt'] else None\n        reports[name] = summarize_panel(ledger[name], truth, panel, disjoint, raw)"
    if grade.count(old) != 1 or grade.count(anchor) != 1:
        raise ValueError('Verified independent scoring implementation changed')
    grade = grade.replace(old, new).replace(anchor, '        reports[name] = summarize(ledger[name], truth, panel, disjoint)')
    grade = grade.replace("orders_sha256=seal['orders_sha256'], panels=reports, new_model_requests=0,",
                          "orders_sha256=seal['orders_sha256'], blind_seal_sha256=cfg['blind_sha256'], panels=reports,\n"
                          "                  cases=sum(p['cases'] for p in reports.values()),\n"
                          "                  stock_rank_parity=sum(p['stock_rank_parity'] for p in reports.values()), new_model_requests=0,")
    cfg = dict(blind_sha256=blind_pin, panels=specs, riken_result_file=detached.riken.RESULT,
               riken_result_sha256=riken['result_sha256'], e180_label_inputs=e180['result']['archive']['label_inputs'],
               e180_grade=dict(ref=e180['ref'], result_file=detached.e180.RESULT, rows_file=detached.e180.ROWS,
                               result_sha256=e180['result_sha256'], rows_sha256=e180['result']['rows_sha256']))
    blind_ref = f'{OWNER}/{SLUG}-blind/{blind_version}'
    grade_constants = {key: globals()[key] for key in ('ARMS', 'SEAL', 'ORDERS', 'RESULT', 'POLICY', 'CORE_SHA', 'TRAIN_SHA')}
    grade_constants['BLIND'] = blind_ref
    runtime = '\n\n'.join((
        'import csv,json,re\nfrom collections import Counter,defaultdict\nfrom hashlib import file_digest,sha256\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory',
        '\n'.join(f'{key}={value!r}' for key, value in grade_constants.items()),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        *map(getsource, (detached.exact_input, detached.riken_identity, detached.identity_digest, summarize)),
        grade, f'grade(Path("/kaggle/input"),Path("/kaggle/working"),{cfg!r},{riken_code!r},{e180_code!r})',
    )) + '\n'
    compile(runtime, SLUG, 'exec')
    assets = {key: list(dict.fromkeys(value for item in previous for value in item[key]))
              for key in ('kernel_sources', 'dataset_sources', 'competition_sources')}
    assets['kernel_sources'].extend((blind_ref, e180['ref']))
    meta = dict(id=f'{OWNER}/{SLUG}-score', title=SLUG+'-score', code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=previous[0]['docker_image'], **assets)
    return write_package(out, meta, runtime.encode(), dict(device='CPU', outputs=[RESULT], labels_mounted_only_in_grade=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--author', type=Path, default=Path('/private/tmp/enveda-ishan-0512-audit-1130ah/1/source.ipynb'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    parser.add_argument('--blind-version', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    result = build_blind(args.out, args.author) if args.stage == 'blind' else build_grade(args.out, args.blind_pin, args.blind_version)
    if args.stage == 'blind':
        result['ref'] = f'{OWNER}/{SLUG}-blind/{args.blind_version}'
    print(json.dumps(result, allow_nan=False))
