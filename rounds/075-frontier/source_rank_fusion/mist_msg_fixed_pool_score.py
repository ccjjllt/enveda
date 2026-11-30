"""Independently score the sealed ScaledMIST orders on the original frozen pools."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import casmi2022_v4_blind_adapter as casmi
import mb110_v80_deep_c34_score as massbank
import mist_msg_fixed_pool as prediction
import sim_pair_evaluation_grade as original
import sim_pair_real_blind as blind
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = prediction.OWNER
SLUG = prediction.SLUG + '-score'
REF = f'{OWNER}/{prediction.SLUG}/1'
REPORT = 'mist_msg_fixed_pool_score.json'
ROWS = 'mist_msg_fixed_pool_score_rows.csv'
COMPARISONS = (('noaug_real', 'stock'), ('aug_real', 'stock'), ('noaug_real', 'noaug_shift'),
               ('aug_real', 'aug_shift'), ('aug_real', 'noaug_real'), ('aug_shift', 'noaug_shift'))


def evaluate_orders(output, slate, allowed, protected, scans):
    natural = list(range(len(slate)))
    if (set(output['orders']) != set(ARMS) or output['orders']['stock'] != natural
            or output['candidate_order_sha256'] != sha256(json.dumps(slate).encode()).hexdigest()):
        raise ValueError('The blind candidate bytes or original order changed')
    slots, pairs = output['slots'], output['n_scan_pairs']
    positions = set(slots)
    if (slots != sorted(positions) or any(type(slot) is not int or not 0 <= slot < len(slate) for slot in slots)
            or (allowed is not None and not positions <= set(allowed)) or protected and 0 in positions
            or not 0 <= pairs <= len(scans)):
        raise ValueError('The protected head or frozen same-formula slots changed')
    formula = molecular_formula(slate[0])
    if any(molecular_formula(slate[i]) != formula for i in slots):
        raise ValueError('A mutable candidate does not share the frozen head formula')
    if pairs and (len(slots) < 2 or any(len(output[key]) != pairs for key in ('assigned_actual', 'assigned_shift'))):
        raise ValueError('The prediction did not keep real and shifted scans paired')
    for order in output['orders'].values():
        if (sorted(order) != natural or any(order[i] != i for i in natural if i not in positions)
                or not pairs and order != natural):
            raise ValueError('A rerank introduced a new candidate or moved an unscored slot')
    return output['orders']


def summarize_pool(rows):
    count = len({row['scaffold'] for row in rows})
    draws = np.random.default_rng(20261130).integers(0, count, (4096, count))
    records = {}
    for arm in ARMS:
        ranks = [row[arm] for row in rows]
        records[arm] = dict(mrr25=fsum(1. / rank for rank in ranks if 0 < rank <= 25) / len(rows),
                            top1=ranks.count(1), top5=sum(0 < rank <= 5 for rank in ranks),
                            top25=sum(0 < rank <= 25 for rank in ranks), top100=sum(0 < rank <= 100 for rank in ranks))
    pairs = {}
    truncated = [{**row, **{arm: row[arm] if row[arm] <= 25 else 0 for arm in ARMS}} for row in rows]
    for arm, control in COMPARISONS:
        score = compare(truncated, arm, control, draws)
        for outcome in ('top1', 'top25'):
            score[outcome] = {key: val for key, val in score[outcome].items() if not key.endswith('_ids')}
        pairs[f'{arm}_vs_{control}'] = score
    return dict(cases=len(rows), scaffold_clusters=count, assays=records, comparisons=pairs)


def grade(inputs, out, config, controls):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the competition RDKit')
    location = file_for(inputs, config['prediction_ref'], SEAL)
    sealed = json.loads(checked(location, config['prediction_sha256']))
    if (sealed != config['expected_seal'] or not sealed['no_labels'] or sealed['competition_submission']
            or sealed['policy'] != POLICY or sealed['status'] != 'sealed'):
        raise ValueError('The detached score requires the exact verified ScaledMIST blind seal')
    result = json.loads(checked(location.with_name(PREDICTIONS), sealed['predictions_sha256']))
    path = file_for(inputs, BLIND_REF, BLIND_SEAL)
    frozen = json.loads(checked(path, sealed['pins']['blind_seal']))
    archival = json.loads(checked(path.with_name(BLIND_SPECTRA), sealed['pins']['blind_output']))
    identify = identity_function()
    pools = read_cases(inputs, sealed['pins'], identify)
    stocks = {}
    for panel, spec in controls.items():
        expected = frozen['inputs'][panel]
        if (expected['ref'] != spec['stock_ref'] or expected['seal_sha256'] != spec['stock_seal_sha256']
                or expected['files'][spec['stock_file']] != spec['stock_sha256']):
            raise ValueError('The previously scored stock lists have a different archive')
        stocks[panel] = original_slates(checked(file_for(inputs, spec['stock_ref'], spec['stock_file']), spec['stock_sha256']))
    if set(result) != set(stocks) or any(result[panel].keys() != cards.keys() for panel, cards in stocks.items()):
        raise ValueError('The blind result omitted part of the frozen query roster')

    verified, decoded = Counter(), {}
    for (panel, mid, lane), (slate, slots, protected, scans) in pools.items():
        if (lane == 'terminal' and slate != stocks[panel][mid]
                or set(result[panel][mid]) != ({'terminal', 'c34'} if panel == 'mb110' else {'terminal'})):
            raise ValueError('Blind pool does not reproduce original stock and lane coverage')
        item = result[panel][mid][lane]
        orders = evaluate_orders(item, slate, slots, protected, scans)
        verified[f'{panel}/{lane}/cases'] += 1
        if item['n_scan_pairs']:
            verified[f'{panel}/{lane}/changed_eligible'] += 1
            for arm in ARMS[1:]:
                verified[f'{panel}/{lane}/{arm}_changed'] += orders[arm] != orders['stock']
        keys = list(map(identify, slate))
        if None in keys or len(set(keys)) != len(keys):
            raise ValueError('A sealed slate has duplicate or invalid competition identities')
        decoded[panel, mid, lane] = (keys, orders, protected, item['n_scan_pairs'])
    if dict(verified) != sealed['summary']:
        raise ValueError('The blind run and independent reconstruction disagree on action counts')

    mb = label_data(file_for(inputs, LABEL_REF, 'labels.parquet').parent)
    ca, ca_ranks, ca_groups = casmi_labels(inputs, controls['casmi42'], archival['casmi42'])
    known = {'mb110': ({r['molecule_id']: r for r in mb}, controls['mb110']['expected'],
                       {r['molecule_id']: 'mb110:' + r['scaffold'] for r in mb}),
             'casmi42': ({r['molecule_id']: r for r in ca}, ca_ranks, ca_groups)}
    rows = []
    for (panel, mid, lane), (keys, orders, protected, pairs) in decoded.items():
        labels, ranks, groups = known[panel]
        if labels.keys() != stocks[panel].keys() or ranks.keys() != groups.keys():
            raise ValueError('The detached label manifests differ from the prediction roster')
        if mid not in ranks:
            continue
        label = labels[mid]
        truth = identify(label['truth_smiles'])
        if truth is None or panel == 'mb110' and truth[0] != label['candidate_id']:
            raise ValueError('A detached label identity could not be reproduced')
        position = keys.index(truth) if truth in keys else None
        values = {arm: order.index(position) + 1 if position is not None else 0 for arm, order in orders.items()}
        if lane == 'terminal':
            check = (values['stock'], label['source'], label['scaffold']) if panel == 'mb110' else values['stock']
            control = tuple(ranks[mid]) if panel == 'mb110' else ranks[mid]
            if check != control:
                raise ValueError('Original terminal truth rank did not reproduce')
        rows.append(dict(panel=panel, molecule_id=mid, lane=lane, scaffold=groups[mid], protected=protected,
                         paired_scans=pairs, **values))
    groups = {'mb110/terminal': 110, 'mb110/c34': 110, 'casmi42/terminal': 42}
    tables = {name: [row for row in rows if row['panel'] + '/' + row['lane'] == name] for name in groups}
    if {name: len(values) for name, values in tables.items()} != groups:
        raise ValueError('The independent score only accepts the originally frozen label groups')
    file = out / ROWS
    with file.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    report = dict(status='scored', competition_submission=False, prediction_ref=config['prediction_ref'],
                  prediction_seal_sha256=config['prediction_sha256'], original_terminal_rank_parity={'mb110': 110, 'casmi42': 42},
                  frozen_cases=groups, rows_sha256=sha256(file.read_bytes()).hexdigest(),
                  metrics={name: summarize_pool(group) for name, group in tables.items()}, scope=POLICY)
    summary = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    (out / REPORT).write_bytes(summary)
    print(json.dumps(dict(result_sha256=sha256(summary).hexdigest(), **report), allow_nan=False), flush=True)


def build(out):
    reference = json.loads((prediction.REFS / '075-mist-msg-fixed-pool-2026-11-30.json').read_bytes())
    state = reference['stages']['blind']
    sent = state['result']
    if (state['ref'] != REF or state['status'] != 'VERIFIED' or state['kaggle_status'] != 'COMPLETE'
            or sent['policy'] != prediction.POLICY or not sent['no_labels'] or sent['competition_submission']):
        raise ValueError('Only independently verified blind results may be scored')
    from sim_pair_evaluation_grade import controls
    specification = controls()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    params = {key: getattr(prediction, key) for key in ('SEAL', 'PREDICTIONS', 'POLICY', 'DEPTH_REF', 'DEPTH_SHA', 'ARMS')}
    params.update(REPORT=REPORT, ROWS=ROWS, COMPARISONS=COMPARISONS, BLIND_REF=blind.REF, BLIND_SEAL=blind.SEAL,
                  BLIND_SPECTRA=blind.SPECTRA, CASES=massbank.CASES, SOURCES=massbank.SOURCES, LABEL_REF=massbank.LABEL_REF,
                  LABEL_PIN=massbank.LABEL_PIN, QUERIES_PIN=massbank.QUERIES_PIN, CASMI_LABEL_REF=casmi.LABEL_REF,
                  CASMI_LABEL_PIN=casmi.LABEL_PIN, LABEL_FILE=casmi.LABEL_FILE, LABEL_MANIFEST=casmi.LABEL_MANIFEST,
                  LABEL_MANIFEST_PIN=casmi.LABEL_MANIFEST_PIN, ROSTER_PIN=casmi.ROSTER_PIN,
                  ORIGINAL_CASMI_BLIND=casmi.BLIND_REF, ORIGINAL_CASMI_BLIND_PIN=casmi.BLIND_PIN,
                  EXPOSURE_FILE=casmi.EXPOSURE_FILE, PANEL_CASES=original.PANEL_CASES, SCORING_CASES=original.SCORING_CASES)
    bindings = ('import csv,json,re,subprocess,sys\nimport numpy as np\nfrom collections import Counter,defaultdict\n'
                'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\n'
                'from math import fsum\nfrom pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    config = dict(prediction_ref=REF, prediction_sha256=state['result_sha256'], expected_seal=sent)
    runtime = '\n\n'.join((bindings, common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in params.items()),
                          functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                          functions(HERE / 'c45_terminal_witness.py', ('molecular_formula',)),
                          functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
                          functions(HERE / 'casmi2022_v4_acquisition_factorial.py', ('scaffold_groups',)),
                          functions(HERE / 'sim_pair_real_blind.py', ('checked', 'file_for', 'original_slates')),
                          *(getsource(fn) for fn in (prediction.read_cases, massbank.label_data, original.casmi_labels,
                                                     original.compare, evaluate_orders, summarize_pool, grade)),
                          f'grade(inputs,out,{config!r},{specification!r})\n'))
    compile(runtime, SLUG, 'exec')
    mounts = [REF, blind.REF, prediction.DEPTH_REF, massbank.LABEL_REF, casmi.LABEL_REF,
              specification['casmi42']['exposure_ref'], specification['casmi42']['reference_ref'],
              *(panel['stock_ref'] for panel in specification.values())]
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=list(dict.fromkeys(mounts)),
                competition_sources=[], dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    settings = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(settings)
    return dict(ref=meta['id'] + '/1', mounts=meta['kernel_sources'], outputs=[REPORT, ROWS],
                prediction_seal_sha256=state['result_sha256'], runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(settings).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(cli.parse_args().out)))
