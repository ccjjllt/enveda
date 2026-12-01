"""Measure the fixed-list and one-slot upper bounds on sealed Class1 and RIKEN80 ranks."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import class1_v4_rank_replay as class1
import pc_guard_blind_score as riken
import riken_v80_terminal_loss_map as loss_map
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-v80-acquisition-rank-budget'
BLIND_VERSION = 2
SEAL, ROWS, SCORE = (f'v80_acquisition_rank_budget_{name}.json' for name in ('seal', 'rows', 'score'))
STOCK = 'koushik_stock.csv'
LIBRARY_EVIDENCE = 'frozen_candidate_evidence.parquet'
LOCK = .825
EXPECTED = {'class1': (48, 184), 'riken80': (80, 212)}
POLICY = ('Measure retrospective ceilings on the exact baseline. The fixed-list oracle preserves membership. '
          'Its head-locked counterpart promotes at most one existing identity to second in an oracle scenario. '
          'An upstream-only oracle never changes an existing positive row and replaces at most its last slot. '
          'All oracle arms use truth only during scoring and are upper bounds, not selection rules. '
          'Class1 has unresolved model exposure. RIKEN80 was selected from official training references and is a FT acquisition control. '
          'No new model requests, source pooling across panels, or competition submission.')


def checked_json(path, pin):
    if not re.fullmatch(r'[a-f0-9]{64}', pin):
        raise ValueError(f'Missing original SHA for {path.name}')
    return json.loads(payload(path, pin))


def input_path(source, filename):
    return mounted(source.split('/')[1], filename)


def blind_panel(panel, spec):
    import math
    import pandas as pd
    import pyarrow.parquet as pq
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    count, scan_count = EXPECTED[panel]
    gpu_path = input_path(spec['gpu_ref'], spec['gpu_file'])
    gpu = checked_json(gpu_path, spec['gpu_pin'])
    gpu_root = gpu_path.parent
    if gpu['status'] != 'sealed':
        raise ValueError('Expected an original complete GPU archive')

    if panel == 'riken80':
        seal = checked_json(input_path(spec['gpu_ref'], spec['seal_file']), spec['seal_pin'])
        bridge_path = input_path(spec['query_ref'], spec['bridge_file'])
        bridge = checked_json(bridge_path, spec['bridge_pin'])
        if (seal['status'], seal['gpu_archive_sha256'], seal['query_sha256'], seal['bridge_sha256'],
                bridge['output_sha256']['test.parquet']) != (
                'sealed', spec['gpu_pin'], spec['query_pin'], spec['bridge_pin'], spec['query_pin']):
            raise ValueError('RIKEN stage and native acquisition archives differ')
        queries = bridge_path.with_name('test.parquet')
        apex = checked_json(gpu_root / spec['apex_file'], gpu['hashes'][spec['apex_file']])
        if apex['verified_both_sources'] is not True:
            raise ValueError('RIKEN did not verify original APEX sources')
        observed = apex['observed']
        sources = {stage: (gpu_root / filename, pin) for stage, (filename, pin) in spec['stages'].items()}
        if any(filename in gpu['hashes'] and gpu['hashes'][filename] != pin
               for filename, pin in spec['stages'].values()):
            raise ValueError('RIKEN stage audit pins do not match the GPU archive')
        evidence_pin = gpu['hashes'][LIBRARY_EVIDENCE]
    else:
        rank = checked_json(input_path(spec['rank_ref'], spec['rank_file']), spec['rank_pin'])
        apex_path = input_path(spec['apex_ref'], spec['apex_file'])
        apex = checked_json(apex_path, spec['apex_pin'])
        if (rank['stock_exact'], rank['both_sources_verified'], apex['both_sources_verified'],
                apex['matched_original_heads'], apex['gpu_seal_sha256'], apex['queries_sha256']) != (
                count, True, True, count, spec['gpu_pin'], spec['query_pin']):
            raise ValueError('Class1 exact archive and real APEX history differ')
        observed = checked_json(apex_path.with_name('class1_v4_apex_observed.json'), apex['observed_sha256'])['observed']
        sources = {}
        for stage, filename in spec['stage_files'].items():
            candidates = {pins[filename] for pins in (gpu['hashes'], rank['original_snapshots'], apex['input_sha256'])
                          if filename in pins}
            if len(candidates) != 1:
                raise ValueError(f'Class1 stage history has ambiguous pins: {filename}')
            sources[stage] = (gpu_root / filename, candidates.pop())
        sources['post_apex'] = (apex_path.with_name('class1_v4_apex_rankings.csv'), apex['rankings_sha256'])
        queries = input_path(spec['query_ref'], 'class1_anonymous_queries.parquet')
        evidence_pin = rank['original_snapshots'][LIBRARY_EVIDENCE]
        if apex['input_sha256'][LIBRARY_EVIDENCE] != evidence_pin or (
                LIBRARY_EVIDENCE in gpu['hashes'] and gpu['hashes'][LIBRARY_EVIDENCE] != evidence_pin):
            raise ValueError('Class1 rank and APEX snapshots disagree on the library evidence')

    order = {stage: rankings(payload(path, pin)) for stage, (path, pin) in sources.items()}
    ids = order['final'].keys()
    if (len(ids) != count or sources['final'][1] != spec['stock_pin'] or not observed.keys() <= ids
            or any(rows.keys() != ids for rows in order.values())
            or any(type(value) is not bool or value != (order['pre_apex'][mid][0] != order['post_apex'][mid][0])
                   for mid, value in observed.items())):
        raise ValueError('Order or original APEX provenance did not reproduce')
    columns = ['molecule_id', 'spectrum_id', 'adduct', 'instrument_type',
               'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units']
    measurements = pq.read_table(BytesIO(payload(queries, spec['query_pin'])), columns=columns).to_pylist()
    scans = defaultdict(list)
    for item in measurements:
        scans[item['molecule_id']].append(item)
    if (len(measurements) != scan_count or scans.keys() != ids
            or len({item['spectrum_id'] for item in measurements}) != scan_count):
        raise ValueError('Original acquisition inventory differs')

    evidence = pd.read_parquet(BytesIO(payload(gpu_root / LIBRARY_EVIDENCE, evidence_pin)),
                               columns=['molecule_id', 'processed', 'library_max'])
    strengths = evidence.loc[evidence.processed].groupby('molecule_id').library_max.max().to_dict()
    if not strengths.keys() <= ids:
        raise ValueError('Original candidate evidence has an unrelated query')
    identify = identity_function()

    @lru_cache(maxsize=20000)
    def formula(smiles):
        mol = Chem.MolFromSmiles(smiles)
        return CalcMolFormula(mol) if mol is not None else None

    rows = {}
    for mid in ids:
        original = order['final'][mid]
        original_keys = tuple(map(identify, original))
        if None in original_keys or len(set(original_keys)) != len(original):
            raise ValueError('Unexpected metric duplicate or invalid item in original final list')
        score = strengths.get(mid)
        apex = observed.get(mid)
        protection = ('apex_promoted' if apex is True else 'unknown' if apex is None or score is None
                      or not math.isfinite(score) else 'strong_no_apex' if score >= LOCK else 'weak_no_apex')
        instruments = {str(row['instrument_type']) for row in scans[mid]}
        adducts = {str(row['adduct']) for row in scans[mid]}
        pe = {tuple(str(row[key]) for key in columns[-3:]) for row in scans[mid]
              if row['collision_energy_ev'] is not None or row['collision_energy_orig'] is not None}
        rows[mid] = dict(slates={stage: slate[mid] for stage, slate in order.items()}, protection=protection,
                         adduct=next(iter(adducts)) if len(adducts) == 1 else 'mixed',
                         instrument=';'.join(sorted(instruments)), acquisition='repeated_settings' if len(pe) >= 2
                         else 'one_setting' if pe else 'not_recorded', scan_count=len(scans[mid]),
                         formula_with_head=[formula(item) == formula(original[0]) for item in original])
    return rows, {stage: pin for stage, (_, pin) in sources.items()}


def freeze(specs):
    if any(any(inputs.rglob(name)) for name in ('labels.parquet', 'score_labels.parquet', 'pc_guard_blind_score_rows.csv',
                                                'riken_v80_terminal_loss_rows.csv')):
        raise ValueError('The candidate-only job received detached scoring input')
    rows, binds = {}, {}
    for panel, spec in specs.items():
        rows[panel], binds[panel] = blind_panel(panel, spec)
    report = dict(status='sealed', scope=POLICY, cases={p: len(x) for p, x in rows.items()}, stock_hashes=binds,
                  scan_counts={p: sum(r['scan_count'] for r in x.values()) for p, x in rows.items()},
                  no_labels=True, new_model_requests=0, competition_submission=False,
                  rows_sha256=dump(out / ROWS, rows))
    print(json.dumps(dict(result_sha256=dump(out / SEAL, report), cases=report['cases'])), flush=True)


def ceiling_summary(rows):
    n = len(rows)
    buckets = dict.fromkeys(('first', '2_to_5', '6_to_10', '11_to_25', 'absent'), 0)
    by_stage = Counter()
    rr = fixed_list = head_lock = top5_only = same_formula_first = tail = 0.0
    for row in rows:
        rank = row['final']
        depth = 'absent' if rank == 0 else 'first' if rank == 1 else '2_to_5' if rank <= 5 else '6_to_10' if rank <= 10 else '11_to_25'
        buckets[depth] += 1
        if rank:
            reciprocal = 1 / rank
            rr += reciprocal
            fixed_list += 1
            head_lock += 1 if rank == 1 else .5
            top5_only += 1 if rank <= 5 else reciprocal
            same_formula_first += 1 if row['same_formula'] else reciprocal
        elif row['earlier']:
            tail += 1 / row['width']
            by_stage.update(row['earlier'])
    return dict(queries=n, stock_mrr25=rr / n, stock_rank_buckets=buckets,
                candidate_only_reorder_ceiling=fixed_list / n, candidate_only_reorder_delta=(fixed_list - rr) / n,
                existing_top5_only_first_delta=(top5_only - rr) / n,
                same_formula_existing_first_delta=(same_formula_first - rr) / n,
                locked_first_existing_candidate_delta=(head_lock - rr) / n,
                stock_miss_reachable=sum(not row['final'] and bool(row['earlier']) for row in rows),
                stock_miss_reachable_by_stage=dict(by_stage), locked_prefix_one_tail_slot_delta=tail / n)


def grade(spec, blind_pin, class_labels):
    import pyarrow.parquet as pq

    path = mounted(SLUG, SEAL)
    seal = checked_json(path, blind_pin)
    riken_loss = checked_json(input_path(spec['riken_loss_ref'], spec['riken_loss_file']), spec['riken_loss_pin'])
    riken_stock = checked_json(input_path(spec['riken_stock_ref'], spec['riken_stock_file']), spec['riken_stock_pin'])
    class_stock = checked_json(input_path(spec['class_stock_ref'], spec['class_stock_file']), spec['class_stock_pin'])
    if (seal['status'], seal['scope'], seal['no_labels'], seal['competition_submission'], seal['new_model_requests']) != (
            'sealed', POLICY, True, False, 0) or any(doc['status'] != 'scored' for doc in (riken_loss, riken_stock, class_stock)):
        raise ValueError('Independent archive and candidate-only result do not match')
    if (riken_loss['rows_sha256'] != spec['riken_loss_rows_pin'] or riken_stock['rows_sha256'] != spec['riken_stock_rows_pin']
            or class_stock['rows_sha256'] != spec['class_stock_rows_pin'] or sha256(class_labels).hexdigest() != spec['class_label_pin']):
        raise ValueError('Independent audited rank or label bytes differ')

    def gold(ref, filename, pin):
        data = csv.DictReader(StringIO(payload(input_path(ref, filename), pin).decode()))
        return {row['molecule_id']: row for row in data}

    riken_earlier = gold(spec['riken_loss_ref'], spec['riken_loss_rows'], spec['riken_loss_rows_pin'])
    riken_original = gold(spec['riken_stock_ref'], spec['riken_stock_rows'], spec['riken_stock_rows_pin'])
    class_original = gold(spec['class_stock_ref'], spec['class_stock_rows'], spec['class_stock_rows_pin'])
    labels = {row['molecule_id']: row for row in pq.read_table(BytesIO(class_labels),
                                                              columns=['molecule_id', 'truth_smiles', 'truth_key']).to_pylist()}
    cases = checked_json(path.with_name(ROWS), seal['rows_sha256'])
    identify = identity_function()
    report = {}
    for panel, assignments in cases.items():
        count, scans = EXPECTED[panel]
        original = class_original if panel == 'class1' else riken_original
        if (len(assignments), seal['cases'][panel], seal['scan_counts'][panel]) != (count, count, scans):
            raise ValueError('Sealed blind totals differ')
        if assignments.keys() != original.keys() or assignments.keys() != (labels if panel == 'class1' else riken_earlier).keys():
            raise ValueError('Independent label/reference roster does not reproduce')
        groups = defaultdict(list)
        for mid, row in assignments.items():
            slates = row['slates']
            if panel == 'class1':
                label = identify(labels[mid]['truth_smiles'])
                if label is None or label[0] != labels[mid]['truth_key']:
                    raise ValueError('Class1 official metric identity does not reproduce')
            else:
                historical = riken_earlier[mid]
                if historical['scaffold'] != original[mid]['scaffold']:
                    raise ValueError('RIKEN detached scaffold strata disagree')
                matches = {identify(slate[int(historical[stage]) - 1]) for stage, slate in slates.items() if int(historical[stage])}
                if len(matches) > 1 or None in matches:
                    raise ValueError('RIKEN independent stage hits identify conflicting structures')
                label = next(iter(matches), None)
            ranks = {stage: next((j for j, smiles in enumerate(slate, 1) if label is not None and identify(smiles) == label), 0)
                     for stage, slate in slates.items()}
            final = ranks['final']
            if final != int(original[mid]['stock']) or (panel == 'riken80' and any(
                    rank != int(historical[stage]) for stage, rank in ranks.items())):
                raise ValueError('Original independently scored ranks did not reproduce')
            item = dict(final=final, width=len(slates['final']), same_formula=bool(final and row['formula_with_head'][final - 1]),
                        earlier=[stage for stage, rank in ranks.items() if stage != 'final' and rank])
            groups['all'].append(item)
            for key in ('adduct', 'instrument', 'protection', 'acquisition'):
                groups[f'{key}:{row[key]}'].append(item)
            groups[f'adduct_protection:{row["adduct"]}/{row["protection"]}'].append(item)
        report[panel] = {key: ceiling_summary(items) for key, items in sorted(groups.items())}
    result = dict(status='scored', blind_seal_sha256=blind_pin, exact_stock_rank_parity=sum(x[0] for x in EXPECTED.values()),
                  scope=POLICY, metrics=report, no_labels_exported=True, no_individual_rows=True,
                  new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(result_sha256=dump(out / SCORE, result)), allow_nan=False), flush=True)


def build(stage, output, blind_pin=None):
    def receipt(name):
        return json.loads((REFS / name).read_bytes())

    c = receipt('075-class1-c41-cross-formula-control-blind-2026-11-30.json')
    cr = receipt('075-class1-v4-joint-replay-2026-11-29.json')
    r = receipt('075-riken-pc-guard-v80-archive-2026-11-29.json')
    lr = receipt('075-riken-v80-terminal-loss-map-2026-11-30.json')
    if (c['status'], r['status'], lr['status']) != ('VERIFIED_BLIND', 'SCORED', 'VERIFIED_RETROSPECTIVE'):
        raise ValueError('Require originally verified source inputs')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('SEAL', 'ROWS', 'SCORE', 'LOCK', 'EXPECTED', 'SLUG', 'POLICY', 'LIBRARY_EVIDENCE')}
    start = ('import base64,csv,json,re,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
             'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO,StringIO\n'
             'from pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    pieces = (start, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
              functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'dump', 'rankings')),
              functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
              getsource(input_path), getsource(checked_json))
    if stage == 'blind':
        cp = c['result']['pins']['source']
        histories = lr['result']
        selected = ('final', 'c45', 'stage12', 'pre_apex', 'post_apex', 'pre_vt')
        rp = dict(gpu_ref=r['gpu_ref'], gpu_file=riken.ARCHIVE, gpu_pin=r['blind_seal']['gpu_archive_sha256'],
                  seal_file=riken.BLIND_SEAL, seal_pin=r['blind_seal_sha256'], query_ref=r['bridge'], query_pin=r['query_sha256'],
                  apex_file=riken.APEX, bridge_file=riken.BRIDGE_SEAL, bridge_pin=r['bridge_sha256'],
                  stock_pin=histories['stage_hashes']['final'],
                  stages={name: (histories['stage_file_names'][name], histories['stage_hashes'][name]) for name in selected})
        specs = dict(riken80=rp, class1={**cp, 'gpu_file': class1.GPU_SEAL, 'rank_file': class1.SEAL,
                                        'apex_file': class1.APEX_SEAL, 'query_pin': class1.QUERY_SHA,
                                        'stock_pin': c['result']['stock_sha256'], 'stage_files': dict(
                                              final=STOCK, pre_apex='submission_pre_apex_extlib.csv', pre_vt='submission_before_vt.csv')})
        mounts = [rp['gpu_ref'], rp['query_ref'], *(cp[k] for k in ('gpu_ref', 'query_ref', 'rank_ref', 'apex_ref'))]
        pieces += (getsource(blind_panel), getsource(freeze), f'freeze({specs!r})')
        slug, observed = SLUG, SEAL
    else:
        if not re.fullmatch(r'[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('A signed blind result is required before detached grade packaging')
        labels = CFG['class1'][2].read_bytes()
        if sha256(labels).hexdigest() != class1.LABEL_SHA:
            raise ValueError('Original independent Class1 labels differ')
        label_blob = common['pack'](labels)[0]
        spec = dict(class_label_pin=class1.LABEL_SHA, class_stock_ref=cr['grade_ref'],
                    class_stock_pin=cr['result_sha256'], class_stock_file=class1.RESULT, class_stock_rows=class1.ROWS,
                    class_stock_rows_pin=cr['result']['rows_sha256'], riken_stock_ref=r['grade_ref'],
                    riken_stock_pin=r['result_sha256'], riken_stock_file=riken.RESULT, riken_stock_rows=riken.ROWS,
                    riken_stock_rows_pin=r['result']['rows_sha256'], riken_loss_ref=lr['ref'], riken_loss_pin=lr['result_sha256'],
                    riken_loss_file=loss_map.RESULT, riken_loss_rows=loss_map.ROWS, riken_loss_rows_pin=lr['result']['rows_sha256'])
        mounts = [f'jiyujia/{SLUG}/{BLIND_VERSION}', *(spec[k] for k in ('class_stock_ref', 'riken_stock_ref', 'riken_loss_ref'))]
        pieces += (getsource(ceiling_summary), getsource(grade),
                   f'grade({spec!r}, {blind_pin!r}, zlib.decompress(base64.b64decode({label_blob!r})))')
        slug, observed = SLUG + '-score', SCORE
    if not all(re.fullmatch(r'jiyujia/[^/]+/[1-9]\d*', ref) for ref in mounts):
        raise ValueError('All private research mounts must use the exact verified owner versions')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    content = ('\n\n'.join(pieces) + '\n').encode()
    compile(content, slug, 'exec')
    return write_package(output, meta, content, dict(observer_output=observed, detached_labels_encoded=stage != 'blind'),
                         version=BLIND_VERSION if stage == 'blind' else 1)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--blind-pin')
    print(json.dumps(build(**vars(cli.parse_args()))))
