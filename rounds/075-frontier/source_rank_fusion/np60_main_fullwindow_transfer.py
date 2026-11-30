"""Replay the sealed NP60 full-main FPNet-A shortlist on v4's last five slots."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import np60_c34_reserve_transfer as np60
from deep_c34_pareto import checked, mounted
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-np60-main-fullwindow-tail'
FP_REF = 'jiyujia/enveda-075-np-virtual-window-full-main-fpnet-a/1'
FP_RECEIPT = 'fpnet_a_score_receipt.json'
FP_SHORTLIST = 'fpnet_a_ranked25.parquet'
FP_PINS = {
    'receipt': 'f05054088941a0317cb7cc995b49f2707ec28f5180cbde1d5affa1831cd749cd',
    'shortlist': '3bbd119dac0f4302487fb9dc30e926ff8857a1e8482c86e3c6d1f0800f731a26',
    'scores': '53df8277fad638f7a978dbf9dfca6137f084f9b630553115a0d801a53738de91',
    'known_main': '7dbffa4be52d70dd19e34c57312a0e576e40f37cb5b2de6498a8f12780148140',
}
FP_ARMS = ('generated', 'native_c34')
FP_CAP = 24
FP_SLOTS = 1153
HEAD = 20
LIMIT = 25
LIBRARY = .825
PRIMARY = 'fpnet_a_tail'
PAIRED_MAIN = 'fpnet_a_paired_tail'
PAIRED_C34 = 'native_c34_paired_tail'
ARMS = ('stock', 'v4', PRIMARY, PAIRED_MAIN, PAIRED_C34)
PREDICTIONS = 'np60_main_fullwindow_predictions.json'
SEAL = 'np60_main_fullwindow_seal.json'
RESULT = 'np60_main_fullwindow_result.json'
ROWS = 'np60_main_fullwindow_rows.csv'


def read_shortlist(inputs, query_sha):
    import pyarrow.parquet as pq

    path = mounted(inputs, FP_REF, FP_RECEIPT)
    receipt = json.loads(checked(path, FP_PINS['receipt']))
    data = checked(path.with_name(FP_SHORTLIST), FP_PINS['shortlist'])
    budgets = {mid: row['candidate_budget'] for mid, row in receipt['cases'].items()}
    if (receipt['inputs']['query_sha256'] != query_sha or receipt['inputs']['device'] != 'cpu'
            or not receipt['inputs']['logits'].startswith('A-only under Pablo C34')
            or receipt['proposal_artifact'] != 'known_main.parquet' or receipt['proposals_sha256'] != FP_PINS['known_main']
            or receipt['output_sha256'] != {FP_SHORTLIST: FP_PINS['shortlist'],
                                            'fpnet_a_scores.parquet': FP_PINS['scores']}
            or receipt['cap'] != FP_CAP or len(budgets) != CASES
            or any(not 0 <= n <= FP_CAP for n in budgets.values()) or sum(budgets.values()) != FP_SLOTS):
        raise ValueError('The shortlist does not bind the sealed NP60 experiment')
    grouped = {(mid, arm): [] for mid in budgets for arm in FP_ARMS}
    for row in pq.read_table(BytesIO(data)).to_pylist():
        key = row['molecule_id'], row['arm']
        if key not in grouped or not row['smiles'] or not row['score_key'] or not isfinite(row['fpnet_a_fz']):
            raise ValueError('Unknown or invalid FPNet-A shortlist row')
        grouped[key].append(row)
    lists = {mid: {} for mid in budgets}
    for (mid, arm), rows in grouped.items():
        ranked = sorted(rows, key=lambda row: row['rank'])
        if [row['rank'] for row in ranked] != list(range(1, budgets[mid] + 1)):
            raise ValueError(f'Unexpected rank or per-query budget: {mid}/{arm}')
        if arm == 'generated':
            if (any(row['native_position'] is not None for row in ranked)
                    or ranked != sorted(ranked, key=lambda row: (-row['fpnet_a_fz'], row['smiles']))):
                raise ValueError(f'FPNet-A order changed: {mid}')
        elif (any(type(row['native_position']) is not int for row in ranked)
              or [row['native_position'] for row in ranked] != sorted({row['native_position'] for row in ranked})):
            raise ValueError(f'Archived native C34 order changed: {mid}')
        lists[mid][arm] = [row['smiles'] for row in ranked]
    return lists


def read_sources(inputs, pins):
    path = mounted(inputs, ARCHIVE, ARCHIVE_SEAL)
    archive = json.loads(checked(path, pins['archive']))
    if (archive['status'] != 'sealed' or archive['queries'] != CASES or archive['queries_sha256'] != pins['query']
            or {name: archive['hashes'][name] for name in pins['slates']} != pins['slates']):
        raise ValueError('The nearest-main arm requires the same original NP60 archive')
    stock, pre_vt = [submission_slates(checked(path.with_name(name), pins['slates'][name]))
                     for name in ('koushik_stock.csv', 'submission_before_vt.csv')]
    branches, pc, vt, provenance = (
        json.loads(checked(path.with_name(name), pins['inputs'][name]))
        for name in ('four_source_lists.json', 'pc_lists.json', 'vt_lists.json', 'final_top5_c41_provenance.json')
    )
    library = provenance['library']
    if (len(stock) != CASES or stock.keys() != pre_vt.keys() or stock.keys() != branches.keys()
            or stock.keys() != library.keys() or not pc.keys() <= stock.keys() or not vt.keys() <= stock.keys()):
        raise ValueError('The actual NP60 input rosters do not agree')
    sources = {}
    for mid in stock:
        if set(branches[mid]) != {'main', 'prefusion', 'engine2', 'pubchem'}:
            raise ValueError(f'Unexpected NP60 original branches at {mid}')
        lists = (*branches[mid].values(), stock[mid], pre_vt[mid], pc.get(mid, {}).get('pc', []),
                 vt.get(mid, {}).get('smiles', []))
        if any(not isinstance(values, list) or any(not isinstance(s, str) or not s for s in values)
               for values in lists):
            raise ValueError(f'Invalid archive candidate members at {mid}')
        sources[mid] = [s for values in lists for s in values]
    return stock, sources, library


def novel_prefix(ranked, blocked, identify, limit):
    picked, used = [], set(blocked)
    for literal in ranked:
        if len(picked) == limit:
            break
        key = identify(literal)
        if key is not None and key not in used:
            picked.append(literal)
            used.add(key)
    return picked


def tail_order(base, new):
    cut = len(base) - len(new)
    return base[:HEAD] + new + base[HEAD:cut]


def predict(inputs, out, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    stock, sources, library = read_sources(inputs, pins)
    joint, actions = read_joint(inputs, pins)
    shortlist = read_shortlist(inputs, pins['query'])
    if not shortlist.keys() == stock.keys() == joint.keys():
        raise ValueError('The three original NP60 rosters differ')
    identify = identity_function()
    rows, inventory = {}, Counter()
    for mid, slate in joint.items():
        old, base = slate['stock'], slate['joint_unrestricted']
        protected = actions[mid]['protected']
        base_keys = set(map(identify, base))
        if (old != stock[mid] or not 1 <= len(old) == len(base) <= LIMIT or len(base_keys) != len(base)
                or None in base_keys or (protected and old != base)):
            raise ValueError(f'Invalid actual v4 controls at {mid}')
        strength = library[mid]
        strong_or_unknown = type(strength) not in (int, float) or not isfinite(strength) or strength >= LIBRARY
        guard = protected or strong_or_unknown
        blocked = base_keys | set(map(identify, sources[mid]))
        limit = 0 if guard else max(0, len(base) - HEAD)
        main, control = (novel_prefix(shortlist[mid][arm], blocked, identify, limit) for arm in FP_ARMS)
        paired = min(len(main), len(control))
        orders = {'stock': old, 'v4': base, PRIMARY: tail_order(base, main),
                  PAIRED_MAIN: tail_order(base, main[:paired]), PAIRED_C34: tail_order(base, control[:paired])}
        rows[mid] = dict(orders=orders, protected=protected, strong_or_unknown=strong_or_unknown, slots=len(main), paired_slots=paired,
                         proposals={PRIMARY: main, PAIRED_MAIN: main[:paired], PAIRED_C34: control[:paired]})
        inventory.update(protected=int(protected), strong_or_unknown=int(strong_or_unknown), changed=int(bool(main)),
                         novel_slots=len(main), c34_available_rows=int(bool(control)), paired_rows=int(bool(paired)),
                         paired_slots_per_arm=paired)
    out.mkdir(parents=True, exist_ok=True)
    digest = write_json(out / PREDICTIONS, rows)
    write_json(out / SEAL, dict(status='sealed', cases=CASES, candidate_budget=LIMIT, protected_head=HEAD,
                               primary=PRIMARY, arms=list(ARMS), fpnet_ref=FP_REF, fpnet_pins=FP_PINS, source_pins=pins,
                               predictions_sha256=digest, model_forward_requests=0, inventory=dict(inventory)))
    print(dict(inventory), flush=True)


def summary(rows):
    metrics = {arm: dict(mrr25=fsum(reciprocal(row[arm]) for row in rows) / len(rows),
                         top1=sum(row[arm] == 1 for row in rows), top5=sum(0 < row[arm] <= 5 for row in rows),
                         top25=sum(row[arm] > 0 for row in rows)) for arm in ARMS}
    comparisons = {}
    for arm, base in ((PRIMARY, 'v4'), (PAIRED_MAIN, PAIRED_C34)):
        delta = [dict(row, tail_delta_rr=reciprocal(row[arm]) - reciprocal(row[base])) for row in rows]
        comparisons[f'{arm}_vs_{base}'] = dict(
            delta_mrr25=fsum(row['tail_delta_rr'] for row in delta) / len(rows),
            paired_scaffold=paired_scaffold_interval(delta, 'tail'),
            gained=[row['molecule_id'] for row in rows if row[arm] and not row[base]],
            lost=[row['molecule_id'] for row in rows if row[base] and not row[arm]],
        )
    return dict(cases=len(rows), metrics=metrics, comparisons=comparisons)


def grade(inputs, out, prediction_ref, pin, pins, label_blob, controls):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    if sha256(label_blob).hexdigest() != LABEL_PIN:
        raise ValueError('The original independent NP60 labels changed')
    label_rows = pq.read_table(BytesIO(label_blob),
                               columns=['molecule_id', 'truth_smiles', 'truth_key', 'scaffold', 'source']).to_pylist()
    path = mounted(inputs, prediction_ref, SEAL)
    receipt = json.loads(checked(path, pin))
    rows = json.loads(checked(path.with_name(PREDICTIONS), receipt['predictions_sha256']))
    joint, actions = read_joint(inputs, pins)
    if (receipt['status'] != 'sealed' or receipt['cases'] != CASES or receipt['arms'] != list(ARMS)
            or receipt['primary'] != PRIMARY or receipt['candidate_budget'] != LIMIT or receipt['protected_head'] != HEAD
            or receipt['fpnet_ref'] != FP_REF or receipt['fpnet_pins'] != FP_PINS or receipt['source_pins'] != pins
            or receipt['model_forward_requests'] != 0 or len(label_rows) != CASES
            or not rows.keys() == joint.keys() == controls.keys() == {row['molecule_id'] for row in label_rows}
            or len({row['truth_key'] for row in label_rows}) != CASES):
        raise ValueError('The blind rankings and labels do not describe the frozen study')
    result = []
    for label in label_rows:
        mid = label['molecule_id']
        row = rows[mid]
        base, stock = joint[mid]['joint_unrestricted'], joint[mid]['stock']
        truth = identify(label['truth_smiles'])
        orders, proposals = row['orders'], row['proposals']
        if (truth is None or truth[0] != label['truth_key'] or set(orders) != set(ARMS)
                or orders['stock'] != stock or orders['v4'] != base
                or row['protected'] is not actions[mid]['protected']
                or row['slots'] != len(proposals[PRIMARY]) or row['paired_slots'] != len(proposals[PAIRED_C34])
                or proposals[PAIRED_MAIN] != proposals[PRIMARY][:row['paired_slots']]
                or not 0 <= row['paired_slots'] <= row['slots'] <= max(0, len(base) - HEAD)
                or ((row['protected'] or row['strong_or_unknown']) and row['slots'])):
            raise ValueError(f'The controls or protected budget differ: {mid}')
        if any(orders[arm] != tail_order(base, proposals[arm]) for arm in (PRIMARY, PAIRED_MAIN, PAIRED_C34)):
            raise ValueError(f'The tail order differs from the registered rule: {mid}')
        keys = {arm: list(map(identify, orders[arm])) for arm in ARMS}
        if any(len(values) != len(base) or None in values or len(values) != len(set(values))
               for values in keys.values()):
            raise ValueError(f'Invalid or duplicate ranked identity: {mid}')
        ranks = {arm: next((i for i, key in enumerate(order, 1) if key == truth), 0) for arm, order in keys.items()}
        source, scaffold = label['source'], label['scaffold']
        if (source, scaffold, ranks['stock'], ranks['v4'], row['protected']) != controls[mid]:
            raise ValueError(f'The independent v4 control ranks differ: {mid}')
        result.append(dict(molecule_id=mid, source=source, scaffold=scaffold, protected=row['protected'],
                           strong_or_unknown=row['strong_or_unknown'], slots=row['slots'],
                           paired_slots=row['paired_slots'], **ranks))
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)
    strata = {
        'changed': [row for row in result if row['slots']],
        'paired_novel': [row for row in result if row['paired_slots']],
        'v4_misses': [row for row in result if not row['v4']],
    }
    report = dict(status='scored', cases=CASES, primary=PRIMARY, prediction_ref=prediction_ref,
                  prediction_seal_sha256=pin, labels_sha256=LABEL_PIN, rows_sha256=sha256(table.read_bytes()).hexdigest(),
                  inventory=receipt['inventory'], overall=summary(result),
                  strata={name: summary(group) for name, group in strata.items() if group},
                  by_source={source: summary([row for row in result if row['source'] == source])
                             for source in sorted({row['source'] for row in result})})
    write_json(out / RESULT, report)
    print(json.dumps(report['overall']), flush=True)


def package(out, *, grade_seal=None, labels=None):
    common = run_path(str(np60.VIRTUAL / 'build.py'))
    pins = np60.receipts()
    pins['inputs'] = {name: pins['inputs'][name] for name in (
        'four_source_lists.json', 'pc_lists.json', 'vt_lists.json', 'final_top5_c41_provenance.json')}
    names = ('FP_REF', 'FP_RECEIPT', 'FP_SHORTLIST', 'FP_PINS', 'FP_ARMS', 'FP_CAP', 'FP_SLOTS',
             'HEAD', 'LIMIT', 'LIBRARY', 'PRIMARY', 'PAIRED_MAIN', 'PAIRED_C34', 'ARMS', 'PREDICTIONS', 'SEAL')
    constants = {name: globals()[name] for name in names}
    constants.update({name: getattr(np60, name) for name in ('ARCHIVE', 'ARCHIVE_SEAL', 'JOINT', 'JOINT_SEAL',
                                                            'JOINT_PREDICTIONS', 'CASES')})
    code = [
        'import base64, csv, io, json, random, subprocess, sys, zlib\n'
        'from collections import Counter, defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'from io import BytesIO\nfrom math import fsum, isfinite\nfrom pathlib import Path\n'
        'inputs = Path("/kaggle/input")\nout = Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        functions(np60.VIRTUAL / 'c39_request_cache.py', ('identity_function', 'write_json')),
        *(getsource(fn) for fn in (mounted, checked, np60.read_joint, tail_order)),
    ]
    if grade_seal is not None:
        if not re.fullmatch(r'[a-f0-9]{64}', grade_seal):
            raise ValueError('Supply the exact blind prediction seal SHA-256')
        slug = SLUG + '-score'
        ref = f'jiyujia/{SLUG}/1'
        constants.update(RESULT=RESULT, ROWS=ROWS, LABEL_PIN=np60.LABEL_PIN)
        label64 = common['pack'](np60.label_bytes(labels or np60.LABEL_SOURCE))[0]
        code.extend((
            functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ('reciprocal', 'paired_scaffold_interval')),
            getsource(summary), getsource(grade),
            f'grade(inputs, out, {ref!r}, {grade_seal!r}, {pins!r}, '
            f'zlib.decompress(base64.b64decode({label64!r})), {np60.controls()!r})',
        ))
        mounts, outputs = [ref, np60.JOINT], [RESULT, ROWS]
    else:
        slug = SLUG
        code.extend((
            functions(HERE / 'v80_depth_apply.py', ('submission_slates',)),
            *(getsource(fn) for fn in (read_shortlist, read_sources, novel_prefix, predict)),
            f'predict(inputs, out, {pins!r})',
        ))
        mounts, outputs = [FP_REF, np60.ARCHIVE, np60.JOINT], [PREDICTIONS, SEAL]
    code.insert(1, '\n'.join(f'{name}={value!r}' for name, value in constants.items()))
    program = '\n\n'.join(code) + '\n'
    compile(program, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], runtime_sha256=sha256(program.encode()).hexdigest(), mounts=mounts, artifacts=outputs)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--grade-seal', help='Exact blind output seal for the independent score phase')
    cli.add_argument('--labels', type=Path, help='Optional pinned NP60 label Parquet or archived score source')
    print(json.dumps(package(**vars(cli.parse_args()))))
