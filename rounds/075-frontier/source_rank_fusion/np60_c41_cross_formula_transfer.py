"""Test the fixed C41 formula-crossing transposition on untouched NP60 source slates."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from zlib import decompress

import mb110_c41_cross_formula_swap as matched_rule
from np60_c34_reserve_transfer import ARCHIVE, ARCHIVE_SEAL, LABEL_PIN, LABEL_SOURCE, label_bytes
from pluskal_v80_acquisition_archive import write_package
from production_v80_archived_pooled_head import PHYSICAL_FIELDS
from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-np60-c41-cross-formula-transfer'
SEAL = 'np60_c41_cross_formula_transfer_seal.json'
ORDERS = 'np60_c41_cross_formula_transfer_orders.json'
SCORE = 'np60_c41_cross_formula_transfer_score.json'
ARMS = ('stock', 'swap', 'other_cross_formula')
POLICY = (
    'Negative/domain transfer of the fixed MB110 cross-formula C41 head swap into the original source-'
    'excluded NP60 full v80 archive. Preserve original width and literal candidate membership. Require both '
    'APEX libraries excluded, observed finite library strength below .825, no GLACIER proxy and unchanged '
    'ordered measured spectrum IDs, peaks and acquisition fields. Original C41 head must already be at '
    'terminal positions 2–5 with a different neutral formula. Use the next closest eligible different-'
    'formula position as a budget-matched comparator where available. Segment native acquisition without '
    'CE imputation. No model requests, labels in blind execution or competition submission.'
)


def anonymous_query(file, input_sha):
    book = json.loads(file.read_bytes())
    tree = ast.parse(''.join(book['cells'][1]['source']))
    node, = (item for item in tree.body if isinstance(item, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == '_four_blobs' for t in item.targets))
    blob, expected = ast.literal_eval(node.value)['test.parquet']
    raw = decompress(base64.b85decode(blob))
    if sha256(raw).hexdigest() != expected or expected != input_sha:
        raise ValueError('Archived anonymous NP60 input digest changed')
    return raw


def blind(pins, query_bytes):
    import pandas as pd
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3' or any(any(inputs.rglob(n)) for n in ('labels.parquet', 'score_labels.parquet', 'train.parquet')):
        raise ValueError('Blind transfer requires metric RDKit and label-free mounts')
    if sha256(query_bytes).hexdigest() != pins['query']:
        raise ValueError('The exact mounted physical query payload changed')
    origin = mounted(ARCHIVE.split('/')[1], ARCHIVE_SEAL)
    root = origin.parent
    seal = json.loads(payload(origin, pins['archive']))
    if ((seal['status'], seal['queries'], seal['queries_sha256'], seal['virtual']['failures'],
         seal['hashes']['koushik_stock.csv']) != ('sealed', CASES, pins['query'], 0, pins['files']['koushik_stock.csv'])):
        raise ValueError('The original stock does not match its complete archived run')
    stock_raw = payload(root / 'koushik_stock.csv', pins['files']['koushik_stock.csv'])
    stock = rankings(stock_raw)
    apex = json.loads(payload(root / 'apex_extlib_audit.json', pins['files']['apex_extlib_audit.json']))
    if (apex['status'], apex['molecules'], sorted(apex['sources'])) != ('excluded by source', CASES, ['gnps', 'massbank']):
        raise ValueError('Both archived APEX library exclusions must verify before testing weak heads')
    run = json.loads(payload(root / 'execution_receipt.json', pins['execution']))
    engine = json.loads(payload(root / 'v43_execution_receipt.json', pins['engine']))
    verify_bytes = (root / 'e004_verification.json').read_bytes()
    verify = json.loads(verify_bytes)
    if (not run['is_full_run'] or run['processed_molecules'] != CASES or engine['scoring_rerun'] is not True
            or engine['main_errors'] or engine['placeholder_rows'] or set(engine['processed_ids']) != set(stock)
            or engine['test']['sha256'] != pins['query'] or engine['processed_test']['sha256'] != pins['query']
            or verify['main_rdkit'] != rdBase.rdkitVersion):
        raise ValueError('Archived effective prediction or processed spectrum source differs')
    original_data = payload(root / 'e004_candidate_inputs.json', verify['hashes']['e004_candidate_inputs.json'])
    c41 = json.loads(original_data)['pubchem']
    effective = root / 'effective_query_spectra.parquet'
    effective_pin = sha256(payload(effective, pins['effective'])).hexdigest()
    measured, processed = measured_scans(BytesIO(query_bytes), set(stock)), measured_scans(effective, set(stock))
    evidence = pd.read_parquet(BytesIO(payload(root / 'frozen_candidate_evidence.parquet',
                                             pins['files']['frozen_candidate_evidence.parquet'])),
                               columns=['molecule_id', 'library_max', 'proxy_gl', 'processed'])
    evidence = evidence.loc[evidence.processed]
    strength = evidence.groupby('molecule_id').library_max.max().to_dict()
    proxies = set(evidence.loc[evidence.proxy_gl.ne(False), 'molecule_id'])
    if not (measured.keys() == processed.keys() == stock.keys() == c41.keys()) or len(stock) != CASES or sum(
            map(len, measured.values())) != SCANS or not strength.keys() <= stock.keys():
        raise ValueError('Original candidate, spectrum and observed library rosters differ')
    identify = identity_function()
    choices, actions, counts, acquisition = {}, Counter(dict.fromkeys(ARMS, 0)), Counter(), defaultdict(Counter)
    for mid, order in stock.items():
        early = c41[mid]['pc']
        keys = list(map(identify, order))
        if not 1 <= len(keys) <= 25 or None in keys or len(set(keys)) != len(keys):
            raise ValueError('Original NP60 candidate multiset has unresolved metric identities')
        eligible = 0
        head_formula = formula(order[0])
        if early and (key := identify(early[0])) in keys[1:5]:
            position = keys.index(key)
            challenger = formula(order[position])
            if head_formula and challenger and head_formula != challenger:
                eligible = position + 1
        same = measured[mid] == processed[mid]
        value = strength.get(mid)
        allowed = finite_score(value) and value < .825 and mid not in proxies
        slot = eligible if same and allowed else 0
        available = [i for i in range(2, min(len(order), 5) + 1)
                     if slot and i != slot and formula(order[i - 1]) not in (None, head_formula)]
        comparator = min(available, key=lambda i: (abs(i - slot), i)) if available else 0
        slots = dict(stock=0, swap=slot, other_cross_formula=comparator)
        segment = acquisition_segment([scan for _, scan in measured[mid]])
        counts.update(cross_formula_top5=bool(eligible), peak_parity=same, weak_no_apex=allowed,
                      actions=bool(slot), budget_matched_control=bool(comparator))
        acquisition[segment].update(cases=1, eligible=int(bool(eligible)), actions=int(bool(slot)))
        for arm, index in slots.items():
            actions[arm] += exchange(order, index, len(order)) != order
        choices[mid] = dict(stock=order, slots=slots, acquisition=segment, stratum=bool(eligible),
                            protected=not (same and allowed))
    report = dict(status='sealed', cases=CASES, scans=SCANS, no_labels=True, competition_submission=False,
                  new_model_requests=0, policy=POLICY, counts=dict(counts), actions=dict(actions),
                  acquisition={k: dict(v) for k,v in acquisition.items()}, pins=pins,
                  effective_sha256=effective_pin, c41_verification_sha256=sha256(verify_bytes).hexdigest(),
                  c41_candidate_sha256=sha256(original_data).hexdigest(),
                  orders_sha256=dump(out / ORDERS, choices), stock_sha256=sha256(stock_raw).hexdigest())
    print(json.dumps(dict(aggregate_sha256=dump(out / SEAL, report), counts=report['counts'])), flush=True)


def grade(blind_pin, label_bytes, controls):
    import pyarrow.parquet as pq

    path = mounted(SLUG, SEAL)
    seal = json.loads(payload(path, blind_pin))
    if ((seal['status'], seal['policy'], seal['cases'], seal['scans'], seal['no_labels'], seal['competition_submission'],
          seal['new_model_requests'], sha256(label_bytes).hexdigest(), sha256(controls).hexdigest()) != (
              'sealed', POLICY, CASES, SCANS, True, False, 0, LABEL_PIN, CONTROL_PIN)):
        raise ValueError('Detached scorer inputs did not verify')
    orders = json.loads(payload(path.with_name(ORDERS), seal['orders_sha256']))
    known = {r['molecule_id']: r for r in csv.DictReader(StringIO(controls.decode()))}
    gold = pq.read_table(BytesIO(label_bytes), columns=['molecule_id', 'scaffold', 'truth_smiles', 'truth_key', 'source']).to_pylist()
    if len(gold) != CASES or orders.keys() != known.keys() or orders.keys() != {r['molecule_id'] for r in gold}:
        raise ValueError('The sealed blind and independently held score rosters differ')
    identify = identity_function()
    rows = []
    for label in gold:
        mid = label['molecule_id']
        record = orders[mid]
        truth = identify(label['truth_smiles'])
        if truth is None or truth[0] != label['truth_key'] or (record['slots']['swap'] and (
                record['protected'] or not record['stratum'])):
            raise ValueError('Original truth identity or blind action conditions changed')
        base = record['stock']
        ranks = {arm: next((i for i, smi in enumerate(exchange(base, index, len(base)), 1)
                            if identify(smi) == truth), 0) for arm,index in record['slots'].items()}
        if ((ranks['stock'], label['scaffold'], label['source']) != (int(known[mid]['stock']), known[mid]['scaffold'], known[mid]['source'])
                or any((bool(rank), 0 < rank <= 5) != (bool(ranks['stock']), 0 < ranks['stock'] <= 5)
                       for rank in ranks.values())):
            raise ValueError('Original score or invariant membership differs')
        rows.append(dict(molecule_id=mid, scaffold=label['scaffold'] or mid, source=label['source'],
                         active=bool(record['slots']['swap']), comparator=bool(record['slots']['other_cross_formula']), **ranks))
    if sum(row['active'] for row in rows) != seal['actions']['swap']:
        raise ValueError('Sealed action summary did not reproduce')
    active = [row for row in rows if row['active']]
    non_eawag = [row for row in rows if 'eawag' not in row['source'].casefold()]
    groups = dict(primary_non_eawag=non_eawag, all_descriptive=rows, active_descriptive=active,
                  budget_matched=[r for r in active if r['comparator']])
    groups.update({f'source:{s}': [r for r in active if r['source'] == s] for s in sorted({x['source'] for x in active})})
    metrics = {}
    for name, subset in groups.items():
        if not subset:
            continue
        comparisons = [('swap', 'stock'), ('other_cross_formula', 'stock')]
        if all(row['comparator'] for row in subset):
            comparisons.append(('swap', 'other_cross_formula'))
        metrics[name] = {}
        for lhs, rhs in comparisons:
            stats = summary(subset, lhs, rhs)
            for cutoff in stats['cutoffs'].values():
                cutoff.update(gained=len(cutoff['gained']), lost=len(cutoff['lost']))
            metrics[name][f'{lhs}_vs_{rhs}'] = stats
    report = dict(status='scored', cases=CASES, scans=SCANS, original_rank_parity=CASES, blind_seal_sha256=blind_pin,
                  no_individual_rows=True, labels_exported=False, competition_submission=False,
                  new_model_requests=0, actions=seal['actions'], primary_non_eawag_actions=sum(r['active'] for r in non_eawag),
                  policy=POLICY, metrics=metrics)
    print(json.dumps(dict(result_sha256=dump(out / SCORE, report)), allow_nan=False), flush=True)


def build(stage, out, blind_pin=None):
    original = json.loads((REFS / '075-0511-np60-native-top5-2026-11-28.json').read_bytes())
    trace = json.loads((REFS / '075-np60-vt-apex-route-2026-11-28.json').read_bytes())
    control = REFS / '075-np60-real-stage-replay-2026-11-28.csv'
    control_meta = json.loads(control.with_suffix('.json').read_bytes())
    original_source = trace['prediction_seal']
    if (original['status'], original['gpu_status'], original['gpu_notebook'], trace['status'],
        original_source['stock_exact'], original_source['independently_audited_promotions'],
        original_source['original_gpu_seal_sha256'], original_source['queries_sha256'],
        original['result']['labels_sha256'], control_meta['result']['labels_sha256']) != (
            'SCORED', 'COMPLETE', ARCHIVE, 'SCORED', 60, 0, original['gpu_seal_sha256'], original['input_sha256'], LABEL_PIN, LABEL_PIN):
        raise ValueError('Require the two exact independently scored original NP60 lineages')
    pins = dict(archive=original['gpu_seal_sha256'], query=original['input_sha256'], files=original_source['input_sha256'],
                **ARCHIVE_FILES)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('SLUG', 'SEAL', 'SCORE', 'ORDERS', 'ARMS', 'POLICY', 'ARCHIVE',
                                          'ARCHIVE_SEAL', 'PHYSICAL_FIELDS', 'LABEL_PIN')}
    constants.update(CASES=60, SCANS=98, CONTROL_PIN=control_meta['result']['per_query_sha256'])
    source = ('import base64,csv,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO,StringIO\n'
              'from math import isfinite\nfrom pathlib import Path\n'
              'inputs=Path("/kaggle/input");out=Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
              '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
              functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'dump', 'rankings', 'summary')),
              functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)), getsource(matched_rule.exchange))
    if stage == 'blind':
        if blind_pin is not None:
            raise ValueError('Blind acquisition only accepts original frozen inputs')
        notebook = Path('/private/tmp/enveda-075-0511-np60-native-top5/experiment.ipynb')
        packed = common['pack'](anonymous_query(notebook, pins['query']))[0]
        source += (functions(HERE / 'e18096_v80_c41_physical_head.py', ('formula',)),
                   functions(HERE / 'production_v80_archived_pooled_head.py', ('measured_scans',)),
                   functions(HERE / 'v80_split_acquisition_physics.py', ('native_key',)),
                   functions(HERE / 'v80_depth_apply.py', ('finite_score',)), getsource(matched_rule.acquisition_segment),
                   getsource(blind), f'blind({pins!r}, zlib.decompress(base64.b64decode({packed!r})))')
        mounts, slug, output = [ARCHIVE], SLUG, SEAL
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Require the verified blind seal for independent scoring')
        path = CFG['np60'][2]
        labels = label_bytes(path if path.is_file() else LABEL_SOURCE)
        raw = control.read_bytes()
        if sha256(raw).hexdigest() != constants['CONTROL_PIN']:
            raise ValueError('Exact independently scored original rank control changed')
        a, b = (common['pack'](value)[0] for value in (labels, raw))
        source += (getsource(grade), f'grade({blind_pin!r}, zlib.decompress(base64.b64decode({a!r})), '
                                     f'zlib.decompress(base64.b64decode({b!r})))')
        mounts, slug, output = [f'{OWNER}/{SLUG}/1'], SLUG + '-score', SCORE
    code = ('\n\n'.join(source) + '\n').encode()
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, code, dict(observer_output=output, labels_mounted=stage == 'grade', timeout_seconds=1200))


ARCHIVE_FILES = dict(execution='ee0de1632fec02c93777fe860d970ae9893605317646708f42200257ee8b603f',
                     engine='916a35c1a6eae60a0719d8564dc93d1a5a3819791fee1d1d73bf76be37fed85c',
                     effective='1b1431a7ee13652fc037781dc05aa5284a0e52292ee57d5fa531764eb1511531')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
