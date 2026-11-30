"""Replay archived NP60 main-library fingerprint rankings on the exact v4 head."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from deep_c34_pareto import checked, mounted
import np60_c34_reserve_transfer as np60
from np60_main_fullwindow_transfer import FP_PINS, FP_RECEIPT, FP_REF
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-np60-v4-main-head-fp'
PARTITIONS = 'jiyujia/enveda-075-fp-partitions-np60/1'
PARTITION_SEAL = 'partition_blind.json'
PARTITION_ROWS = 'partition_ranks.parquet'
SEAL = 'np60_v4_main_head_fp_seal.json'
PREDICTIONS = 'np60_v4_main_head_fp_predictions.json'
RESULT = 'np60_v4_main_head_fp_result.json'
ROWS = 'np60_v4_main_head_fp_rows.csv'
ARMS = ('native', 'half', 'shuffled_half')
POLICY = (
    'Preserve the archived v4 library/APEX protections, roster, candidate set and positions 6–25. '
    'Compare the incumbent and original positions 2–5 with the same neutral formula, present in the '
    'actual Main branch and absent from original/polished PubChem. Each compared identity must have '
    'a verified rank within 25 in all three frozen Main exact-mass fingerprint arms. Each arm '
    'transposes first place with its highest-ranked eligible alternative only if it beats its own '
    'incumbent. The primary weighting is 1/sqrt(partition multiplicity); native ranks and fixed '
    'within-formula shuffled weights are controls. No fit, new spectra or model forwards.'
)


def formula(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
        return None
    return CalcMolFormula(mol)


def read_orders(inputs, pins, identify):
    import pyarrow.parquet as pq

    fp = mounted(inputs, FP_REF, FP_RECEIPT)
    model = json.loads(checked(fp, FP_PINS['receipt']))
    score_data = checked(fp.with_name('fpnet_a_scores.parquet'), FP_PINS['scores'])
    logits = fp.with_name('fpnet_a_query_logits.npz')
    descriptor = json.loads(logits.with_suffix('.json').read_bytes())
    checked(logits, pins['logits'])
    if (model['inputs']['query_sha256'] != pins['query'] or model['inputs']['device'] != 'cpu'
            or not model['inputs']['logits'].startswith('A-only under Pablo C34')
            or model['output_sha256']['fpnet_a_scores.parquet'] != FP_PINS['scores']
            or descriptor['inputs'] != model['inputs'] or descriptor['logits_sha256'] != pins['logits']):
        raise ValueError('Different archived measured queries or FPNet-A vectors')

    path = mounted(inputs, PARTITIONS, PARTITION_SEAL)
    seal = json.loads(checked(path, pins['partition']))
    if (seal['query_sha256'] != pins['query'] or seal['logits_sha256'] != pins['logits']
            or seal['output_sha256'] != pins['partition_rows'] or seal['arms'] != list(ARCHIVE_ARMS)
            or len(seal['queries']) != CASES or len(set(seal['queries'])) != CASES
            or set(seal['queries']) != set(model['cases'])):
        raise ValueError('Different archived fingerprint partition population')
    orders = {mid: {arm: {} for arm in seal['arms']} for mid in seal['queries']}
    for row in pq.read_table(BytesIO(checked(path.with_name(PARTITION_ROWS), pins['partition_rows']))).to_pylist():
        mid, arm, rank = row['molecule_id'], row['arm'], row['rank']
        if mid not in orders or arm not in orders[mid] or type(rank) is not int or rank < 1:
            raise ValueError('Invalid row in the sealed fingerprint partition archive')
        if rank > BUDGET:
            continue
        key = row['key'], normalize_heavy(row['heavy'])
        values = orders[mid][arm]
        if not isinstance(key[0], str) or len(key[0]) != 14 or key in values:
            raise ValueError('Non-unique competition identity in the fingerprint archive')
        values[key] = rank

    raw = {mid: {} for mid in orders}
    for row in pq.read_table(BytesIO(score_data), columns=['molecule_id', 'arm', 'smiles',
                             'fpnet_a_fz', 'score_key']).to_pylist():
        mid, arm, value = row['molecule_id'], row['arm'], row['fpnet_a_fz']
        if mid not in raw or arm not in ('generated', 'native_c34'):
            raise ValueError('Unknown query or branch in the archive of actual Main scores')
        if arm != 'generated' or value is None or not row['score_key']:
            continue
        literal = row['smiles']
        identity = identify(literal)
        if identity is None or identity[0] != row['score_key'] or not isfinite(value):
            raise ValueError('Unreproducible Main fingerprint candidate')
        sort_key = -value, literal
        if identity not in raw[mid] or sort_key < raw[mid][identity]:
            raw[mid][identity] = sort_key
    counts = {row['molecule_id']: row['candidates'] for row in seal['cases']}
    for mid, arms in orders.items():
        expected = sorted(raw[mid], key=raw[mid].get)[:BUDGET]
        if (counts.get(mid) != len(raw[mid])
                or arms['native'] != {key: rank for rank, key in enumerate(expected, 1)}
                or any(sorted(values.values()) != list(range(1, len(expected) + 1)) for values in arms.values())):
            raise ValueError(f'Native branch or exact population control differs for {mid}')
    return orders


def read_source_archives(inputs, pins):
    path = mounted(inputs, ARCHIVE, ARCHIVE_SEAL)
    archive = json.loads(checked(path, pins['archive']))
    if (archive['status'] != 'sealed' or archive['queries'] != CASES or archive['queries_sha256'] != pins['query']
            or archive['hashes']['koushik_stock.csv'] != pins['slates']['koushik_stock.csv']):
        raise ValueError('Different measured v80 roster or original stock')
    stock = submission_slates(checked(path.with_name('koushik_stock.csv'), pins['slates']['koushik_stock.csv']))
    branches, raw, c41, provenance = (
        json.loads(checked(path.with_name(name), pins['inputs'][name]))
        for name in ('four_source_lists.json', 'pc_lists.json',
                     'e004_candidate_inputs.json', 'final_top5_c41_provenance.json')
    )
    pc, library = c41['pubchem'], provenance['library']
    if (len(stock) != CASES or not stock.keys() == branches.keys() == library.keys()
            or not pc.keys() <= stock.keys() or not raw.keys() <= stock.keys()):
        raise ValueError('Actual stock, branch and library populations differ')
    return stock, branches, raw, pc, library


def select_slots(ranks):
    choices = dict.fromkeys(ARMS, 0)
    if 1 in ranks:
        for lane, arm in enumerate(ARMS):
            best = min(ranks, key=lambda pos: (ranks[pos][lane], pos))
            if ranks[best][lane] < ranks[1][lane]:
                choices[arm] = best
    return choices


def predict(inputs, out, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    original, actions = read_joint(inputs, pins)
    stock, branches, raw_pc, c41, library = read_source_archives(inputs, pins)
    rank_archive = read_orders(inputs, pins, identify)
    if not original.keys() == stock.keys() == rank_archive.keys():
        raise ValueError('Expected exactly the same measured NP60 queries across archives')
    rows, counts = {}, Counter()
    for mid, case in sorted(original.items()):
        base = case['joint_unrestricted']
        keys = list(map(identify, base))
        protected, similarity = actions[mid]['protected'], library[mid]
        guard = protected or type(similarity) not in (int, float) or not isfinite(similarity) or similarity >= LIBRARY
        if (case['stock'] != stock[mid] or not 1 <= len(base) == len(stock[mid]) <= BUDGET
                or len(set(keys)) != len(keys) or None in keys or (protected and base != stock[mid])):
            raise ValueError(f'Candidate slate or protected order differs from the exact v4 replay: {mid}')
        main = set(map(identify, branches[mid]['main']))
        pc = set(map(identify, branches[mid]['pubchem'] + raw_pc.get(mid, {}).get('pc', [])
                     + c41.get(mid, {}).get('pc', [])))
        f = formula(base[0])
        features = {}
        for pos, (identity, literal) in enumerate(zip(keys[:5], base[:5], strict=True), 1):
            if not guard and f and identity in main and identity not in pc and formula(literal) == f:
                features[pos] = [rank_archive[mid][arm].get(identity) for arm in ARMS]
        comparable = {pos: ranks for pos, ranks in features.items() if None not in ranks}
        choices = select_slots(comparable)
        rows[mid] = dict(stock=stock[mid], v4=base, protected=protected, guard=guard,
                         features=features, choices=choices)
        counts.update(guard=int(guard), formula_main_pairs=max(0, len(features) - 1) if 1 in features else 0,
                      matched_pairs=max(0, len(comparable) - 1) if 1 in comparable else 0,
                      matched_cases=int(1 in comparable and len(comparable) > 1))
        counts.update({arm: int(bool(slot)) for arm, slot in choices.items()})
    out.mkdir(parents=True, exist_ok=True)
    digest = write_json(out / PREDICTIONS, rows)
    write_json(out / SEAL, dict(status='sealed', cases=CASES, candidate_budget=BUDGET, policy=POLICY,
                               primary='half', arms=list(ARMS), source_pins=pins, no_labels=True,
                               competition_submission=False, model_forward_requests=0,
                               counts=dict(counts), predictions_sha256=digest))


def summarize(rows):
    metrics = {arm: dict(mrr25=fsum(reciprocal(row[arm]) for row in rows) / len(rows),
                         top1=sum(row[arm] == 1 for row in rows),
                         top5=sum(0 < row[arm] <= 5 for row in rows),
                         top25=sum(row[arm] > 0 for row in rows))
               for arm in ('stock', 'v4', *ARMS)}
    comparisons = {}
    baselines = [(arm, 'v4') for arm in ARMS] + [('half', 'native'), ('half', 'shuffled_half')]
    for arm, base in baselines:
        paired = [dict(row, pair_delta_rr=reciprocal(row[arm]) - reciprocal(row[base])) for row in rows]
        comparisons[arm + '_vs_' + base] = dict(
            delta_mrr25=fsum(row['pair_delta_rr'] for row in paired) / len(paired),
            paired_scaffold=paired_scaffold_interval(paired, 'pair'),
            gained_head=[r['molecule_id'] for r in rows if r[arm] == 1 and r[base] != 1],
            lost_head=[r['molecule_id'] for r in rows if r[base] == 1 and r[arm] != 1],
        )
    return dict(cases=len(rows), metrics=metrics, comparisons=comparisons,
                actions={arm: sum(bool(row[arm + '_slot']) for row in rows) for arm in ARMS})


def grade(inputs, out, ref, pin, pins, labels, controls):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    label_pin = sha256(labels).hexdigest()
    if label_pin != LABEL_PIN:
        raise ValueError('The original independent NP60 label bytes changed')
    source = pq.read_table(BytesIO(labels), columns=['molecule_id', 'truth_smiles', 'truth_key',
                                                    'source', 'scaffold']).to_pylist()
    path = mounted(inputs, ref, SEAL)
    seal = json.loads(checked(path, pin))
    predictions = json.loads(checked(path.with_name(PREDICTIONS), seal['predictions_sha256']))
    if (seal['status'] != 'sealed' or (seal['cases'], seal['candidate_budget']) != (CASES, BUDGET)
            or seal['policy'] != POLICY or seal['primary'] != 'half' or seal['arms'] != list(ARMS)
            or seal['source_pins'] != pins or seal['no_labels'] is not True
            or seal['competition_submission'] is not False or seal['model_forward_requests'] != 0
            or not len(source) == len(predictions) == CASES
            or not {row['molecule_id'] for row in source} == predictions.keys() == controls.keys()):
        raise ValueError('Unexpected prediction or independent roster seal')
    identify = identity_function()
    rows = []
    for item in source:
        mid = item['molecule_id']
        row = predictions[mid]
        truth = identify(item['truth_smiles'])
        stock, v4 = (list(map(identify, row[name])) for name in ('stock', 'v4'))
        ranks = {name: values.index(truth) + 1 if truth in values else 0
                 for name, values in [('stock', stock), ('v4', v4)]}
        comparable = {int(pos): values for pos, values in row['features'].items() if None not in values}
        choices = row['choices']
        if (truth is None or truth[0] != item['truth_key'] or set(choices) != set(ARMS)
                or not 1 <= len(v4) == len(stock) <= BUDGET or None in stock or None in v4
                or len(v4) != len(set(v4)) or len(stock) != len(set(stock))
                or (row['protected'] and (not row['guard'] or stock != v4))
                or (row['guard'] and row['features'])
                or any(not 1 <= pos <= min(5, len(v4)) or len(values) != len(ARMS)
                       or any(type(rank) is not int or not 1 <= rank <= BUDGET for rank in values)
                       or formula(row['v4'][pos - 1]) != formula(row['v4'][0])
                       for pos, values in comparable.items())
                or choices != select_slots(comparable)
                or (item['source'], item['scaffold'], ranks['stock'], ranks['v4'], row['protected']) != controls[mid]):
            raise ValueError(f'Protected rank, stock control, or legal transposition differs: {mid}')
        rank = ranks['v4']
        for arm, slot in choices.items():
            ranks[arm] = slot if slot and rank == 1 else 1 if slot and rank == slot else rank
        rows.append(dict(molecule_id=mid, source=item['source'], scaffold=item['scaffold'], guard=row['guard'],
                         comparable=1 in comparable and len(comparable) > 1, **ranks,
                         **{arm + '_slot': slot for arm, slot in choices.items()}))
    if any(seal['counts'][arm] != sum(bool(row[arm + '_slot']) for row in rows) for arm in ARMS):
        raise ValueError('Blind action counts differ from independent score replay')
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    sources = sorted({row['source'] for row in rows})
    comparable = [row for row in rows if row['comparable']]
    write_json(out / RESULT, dict(status='scored', cases=CASES, scope='NP60 development-panel exact v4 replay',
                                  prediction_ref=ref, prediction_seal_sha256=pin, labels_sha256=label_pin,
                                  rows_sha256=sha256(table.read_bytes()).hexdigest(), policy=POLICY,
                                  competition_submission=False, model_forward_requests=0, primary='half',
                                  counts=seal['counts'], overall=summarize(rows),
                                  comparable=summarize(comparable) if comparable else None,
                                  by_source={s: summarize([row for row in rows if row['source'] == s])
                                             for s in sources}))


def package(out, *, grade_seal=None, labels=None):
    common = run_path(str(np60.VIRTUAL / 'build.py'))
    pins = np60.receipts()
    prior = json.loads((np60.REFS / '075-fp-partitions-2026-11-28.json').read_bytes())
    part = prior['blind_seal']
    trace = json.loads((np60.REFS / '075-np60-real-stage-replay-2026-11-28.json').read_bytes())
    archived = trace['result']['blind']
    if (prior['blind_ref'] != PARTITIONS or prior['blind_status'] != 'COMPLETE'
            or part['query_sha256'] != pins['query'] or trace['status'] != 'SCORED'
            or archived['gpu_sha256'] != pins['archive']):
        raise ValueError('Need the completed and independently bound NP60 archives')
    pins['inputs'] = {name: pins['inputs'][name] for name in ('four_source_lists.json', 'pc_lists.json',
                                                             'final_top5_c41_provenance.json')}
    pins['inputs']['e004_candidate_inputs.json'] = archived['source_files']['e004_candidate_inputs.json']
    pins.update(partition=prior['blind_seal_sha256'], partition_rows=part['output_sha256'], logits=part['logits_sha256'])
    names = ('PARTITIONS', 'PARTITION_SEAL', 'PARTITION_ROWS', 'FP_REF', 'FP_RECEIPT', 'FP_PINS',
             'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'ARMS', 'POLICY')
    constants = {name: globals()[name] for name in names}
    constants.update({name: getattr(np60, name) for name in ('ARCHIVE', 'ARCHIVE_SEAL', 'JOINT', 'JOINT_SEAL',
                                                            'JOINT_PREDICTIONS', 'CASES', 'BUDGET', 'LIBRARY')})
    constants['ARCHIVE_ARMS'] = tuple(part['arms'])
    runtime = [
        'import base64,csv,io,json,random,re,subprocess,sys,zlib\n'
        'from collections import Counter,defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'from io import BytesIO, StringIO\nfrom math import fsum,isfinite\nfrom pathlib import Path\n'
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        functions(np60.VIRTUAL / 'c39_request_cache.py', ('identity_function', 'write_json')),
        *(getsource(fn) for fn in (mounted, checked, formula, select_slots)),
    ]
    slug = SLUG
    if grade_seal is None:
        mounts = [np60.ARCHIVE, np60.JOINT, FP_REF, PARTITIONS]
        artifacts = [SEAL, PREDICTIONS]
        runtime.extend((
            functions(HERE / 'v80_depth_apply.py', ('submission_slates',)),
            functions(HERE.parent / 'fingerprint_partitions/score.py', ('normalize_heavy',)),
            *(getsource(fn) for fn in (np60.read_joint, read_orders, read_source_archives, predict)),
            f'predict(inputs, out, {pins!r})',
        ))
    else:
        if not re.fullmatch(r'[0-9a-f]{64}', grade_seal):
            raise ValueError('Supply the exact prediction seal SHA-256')
        slug += '-score'
        ref = f'jiyujia/{SLUG}/1'
        mounts, artifacts = [ref], [RESULT, ROWS]
        constants['LABEL_PIN'] = np60.LABEL_PIN
        label64 = common['pack'](np60.label_bytes(labels or np60.LABEL_SOURCE))[0]
        runtime.extend((
            functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ('reciprocal', 'paired_scaffold_interval')),
            getsource(summarize), getsource(grade),
            f'grade(inputs, out, {ref!r}, {grade_seal!r}, {pins!r}, '
            f'zlib.decompress(base64.b64decode({label64!r})), {np60.controls()!r})',
        ))
    runtime.insert(1, '\n'.join(f'{name}={value!r}' for name, value in constants.items()))
    code = '\n\n'.join(runtime) + '\n'
    compile(code, slug, 'exec')
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    meta = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_text(meta)
    return dict(ref=metadata['id'] + '/1', runtime_sha256=sha256(code.encode()).hexdigest(),
                metadata_sha256=sha256(meta.encode()).hexdigest(), mounts=mounts, artifacts=artifacts)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--grade-seal')
    cli.add_argument('--labels', type=Path)
    print(json.dumps(package(**vars(cli.parse_args()))))
