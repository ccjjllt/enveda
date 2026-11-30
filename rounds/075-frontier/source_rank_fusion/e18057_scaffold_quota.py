"""Measure the reach of scaffold quotas on the frozen four-family shortlist."""

import argparse
import json
import re
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
from pathlib import Path
from runpy import run_path

import e18057_native_loss_union as origin
import los_full_fingerprint_rerank as ranking
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-e18057-scaffold-quota'
SEAL = 'e18057_scaffold_quota_seal.json'
PREDICTIONS = 'e18057_scaffold_quota_predictions.json'
RESULT = 'e18057_scaffold_quota_result.json'
ROWS = 'e18057_scaffold_quota_rows.csv'
CASES = 57
PAIRS = 19_930
CANDIDATE_CAP = 400
PERMUTATIONS = tuple(range(8))
RANK_BAND = 10
STOCK_HEAD, STOCK_LIMIT = ranking.STOCK_HEAD, ranking.STOCK_LIMIT
TREATMENT = 'scaffold_quota'
NULLS = tuple(f'permuted_{seed}' for seed in PERMUTATIONS)
ARMS = ('rank_only', TREATMENT, *NULLS)
POLICY = (
    'Use the exact anonymous 57-query four-family slate. Keep every candidate and every molecular-formula slot. '
    'Within a formula visit the first member of each generic Murcko scaffold in original rank order, then the '
    'second and so on. For acyclic structures use complete generic heavy-atom connectivity. Eight fixed '
    'permutations reassign scaffold labels only within each consecutive ten-rank band of the formula, preserving '
    'group size and scaffold counts per band. Compare the unchanged rank-only order. For each arm preserve the '
    'original first twenty where present and admit at most five identities absent from the entire original '
    'slate. No fitting, spectrum reading, candidate generation, or truth during prediction.'
)


@lru_cache(maxsize=30_000)
def structural_key(literal):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(literal)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError('Frozen source literal could not be parsed')
    formula = CalcMolFormula(mol)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    kind = 'cyclic' if core.GetNumAtoms() else 'acyclic'
    generic = MurckoScaffold.MakeScaffoldGeneric(core if kind == 'cyclic' else mol)
    graph = Chem.MolToSmiles(generic, isomericSmiles=False)
    if not formula or not graph:
        raise ValueError('The frozen candidate did not yield a formula and a generic graph')
    return formula, (kind, graph)


def quota_order(indexes, groups):
    seen = Counter()
    layered = []
    for i, group in zip(indexes, groups, strict=True):
        layered.append((seen[group], i))
        seen[group] += 1
    return [i for _, i in sorted(layered)]


def placebo_groups(groups, query, formula, seed):
    token = sha256(json.dumps([query, formula, seed], separators=(',', ':')).encode()).digest()
    rng = Random(int.from_bytes(token, 'big'))
    shuffled = []
    for start in range(0, len(groups), RANK_BAND):
        band = groups[start:start + RANK_BAND]
        rng.shuffle(band)
        shuffled.extend(band)
    return shuffled


def predict(out, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    if any(inputs.rglob('labels.parquet')):
        raise ValueError('Prediction must not mount score labels')
    path = mounted(pins['archive_ref'].split('/')[1], ARCHIVE_SEAL)
    seal = checked(path, pins['archive_pin'])
    if (seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['competition_submission']
            or seal['candidate_pairs'] != PAIRS or seal['cases'] != CASES
            or seal['predictions_sha256'] != pins['archive_predictions_sha256']):
        raise ValueError('Expected the exact anonymous four-family candidate archive')
    archive = checked(path.with_name(ARCHIVE_PREDICTIONS), seal['predictions_sha256'])
    if len(archive) != CASES:
        raise ValueError('Frozen query roster changed')
    identify = identity_function()
    records = {}
    for query, case in sorted(archive.items()):
        ranked = case['rankings']['rank_only']
        stock = case['stock']
        keys = set(map(identify, ranked))
        if (len(ranked) > CANDIDATE_CAP or None in keys or len(keys) != len(ranked)
                or not 1 <= len(stock) <= STOCK_LIMIT):
            raise ValueError('Frozen candidate or stock identity budget changed')
        formulas, members = [], defaultdict(list)
        for i, literal in enumerate(ranked):
            formula, group = structural_key(literal)
            formulas.append(formula)
            members[formula].append((i, group))
        orders = {arm: list(range(len(ranked))) for arm in ARMS}
        scaffold_count, largest_group, duplicates = 0, 0, 0
        for formula, items in members.items():
            indexes, groups = map(list, zip(*items, strict=True))
            family_sizes = Counter(groups)
            scaffold_count += len(family_sizes)
            largest_group = max(largest_group, max(family_sizes.values()))
            duplicates += len(items) - len(family_sizes)
            if len(family_sizes) < 2 or len(family_sizes) == len(items):
                continue
            changed_groups = [groups, *(placebo_groups(groups, query, formula, seed) for seed in PERMUTATIONS)]
            for arm, group_order in zip(ARMS[1:], changed_groups, strict=True):
                reranked = quota_order(indexes, group_order)
                for slot, i in zip(indexes, reranked, strict=True):
                    orders[arm][slot] = i
        records[query] = dict(stock=stock, ranked=ranked, formulas=formulas, orders=orders,
                              scaffold_count=scaffold_count, largest_group=largest_group, duplicates=duplicates)
    if sum(len(case['ranked']) for case in records.values()) != PAIRS:
        raise ValueError('A fixed candidate was lost')
    pin = emit(out / PREDICTIONS, records)
    report = dict(status='sealed', cases=CASES, candidate_pairs=PAIRS, no_labels=True, competition_submission=False,
                  inputs=pins, policy=POLICY, arms=ARMS, predictions_sha256=pin,
                  changed={arm: sum(case['orders'][arm] != case['orders']['rank_only'] for case in records.values())
                           for arm in ARMS[1:]},
                  repeated_scaffold_slots=sum(case['duplicates'] for case in records.values()))
    emit(out / SEAL, report)
    print(json.dumps(report), flush=True)


def best_possible(case, truth, identify, stock_rank):
    keys = [identify(value) for value in case['ranked']]
    if truth not in keys:
        return 0, stock_rank
    formulas = case['formulas']
    first_slot = formulas.index(formulas[keys.index(truth)])
    if stock_rank:
        return first_slot + 1, stock_rank
    stock = {identify(value) for value in case['stock']}
    skipped = Counter(formula for key, formula in zip(keys, formulas, strict=True) if key in stock)
    preceded = sum(max(0, count - skipped[formula]) for formula, count in Counter(formulas[:first_slot]).items())
    best_tail = min(STOCK_HEAD, len(case['stock'])) + preceded + 1 if preceded < STOCK_LIMIT - STOCK_HEAD else 0
    return first_slot + 1, best_tail


def contrast(rows, treatment, references):
    def reciprocal(rank):
        return 1 / rank if 0 < rank <= STOCK_LIMIT else 0.

    changes = [reciprocal(row[treatment]) - fsum(reciprocal(row[r]) for r in references) / len(references)
               for row in rows]
    n = len(changes)
    rng = Random(20261129)
    draws = sorted(fsum(rng.choices(changes, k=n)) / n for _ in range(4000))
    return dict(delta_mrr25=fsum(changes) / n, paired_interval95=[draws[100], draws[3900]],
                improved=sum(x > 0 for x in changes), worsened=sum(x < 0 for x in changes))


def grade(out, pins):
    import csv
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = mounted(pins['predict_ref'].split('/')[1], SEAL)
    seal = checked(path, pins['prediction_pin'])
    records = checked(path.with_name(PREDICTIONS), seal['predictions_sha256'])
    control_path = mounted(pins['prior_grade_ref'].split('/')[1], ARCHIVE_RESULT)
    control = checked(control_path, pins['prior_grade_sha256'])
    control_rows = control_path.with_name(ARCHIVE_ROWS)
    label_path = mounted(pins['labels_ref'].split('/')[1], 'labels.parquet')
    if (seal['status'] != 'sealed' or seal['policy'] != POLICY or tuple(seal['arms']) != ARMS
            or seal['inputs'] != pins['archive'] or seal['candidate_pairs'] != PAIRS or seal['cases'] != CASES
            or seal['no_labels'] is not True or seal['competition_submission']
            or control['status'] != 'scored' or control['cases'] != CASES
            or control['predictions'] != pins['archive']['archive_ref']
            or control['prediction_sha256'] != pins['archive']['archive_pin']
            or digest(control_rows) != control['rows_sha256'] or digest(label_path) != pins['labels_sha256']):
        raise ValueError('Prediction, independent labels or previous rank-only evaluation changed')
    with control_rows.open(newline='') as stream:
        prior = {row['molecule_id']: row for row in csv.DictReader(stream)}
    fields = ('molecule_id', 'truth_smiles', 'truth_key', 'heavy', 'generic_murcko', 'primary_adduct')
    labels = pq.read_table(label_path, columns=list(fields)).to_pylist()
    if (len(labels) != CASES or len({row['generic_murcko'] for row in labels}) != CASES
            or not {row['molecule_id'] for row in labels} == records.keys() == prior.keys()):
        raise ValueError('Independent label and anonymous candidate rosters differ')
    identify = identity_function()
    rows = []
    for label in sorted(labels, key=lambda row: row['molecule_id']):
        query = label['molecule_id']
        case, previous = records[query], prior[query]
        truth = label['truth_key'], tuple(tuple(pair) for pair in json.loads(label['heavy']))
        if identify(label['truth_smiles']) != truth:
            raise ValueError('Stored truth does not reproduce the official identity')
        ranked, formulas, orders, stock = (case[k] for k in ('ranked', 'formulas', 'orders', 'stock'))
        slots = list(range(len(ranked)))
        if (set(orders) != set(ARMS) or orders['rank_only'] != slots or len(formulas) != len(slots)
                or len({identify(s) for s in ranked}) != len(slots)):
            raise ValueError('The common rank-only candidate order changed')
        row = dict(molecule_id=query, ion=label['primary_adduct'], stock=first_rank(stock, truth, identify),
                   candidate_count=len(slots), scaffold_count=case['scaffold_count'], duplicates=case['duplicates'],
                   largest_group=case['largest_group'])
        for arm in ARMS:
            order = orders[arm]
            if sorted(order) != slots or [formulas[i] for i in order] != formulas:
                raise ValueError('A quota intervention changed membership, budget, or formula slots')
            current = [ranked[i] for i in order]
            protected = conservative(stock, current, identify)
            if len(protected) > STOCK_LIMIT or protected[:min(len(stock), STOCK_HEAD)] != stock[:STOCK_HEAD]:
                raise ValueError('An intervention changed the original protected head')
            row[arm + '_direct'] = first_rank(current, truth, identify)
            row[arm + '_protected'] = first_rank(protected, truth, identify)
        row['best_formula_direct'], row['best_formula_protected'] = best_possible(case, truth, identify, row['stock'])
        if (any(row[name] != int(previous[name]) for name in ('stock', 'rank_only_direct', 'rank_only_protected'))
                or bool(row['rank_only_direct']) != (previous['union_present'] == 'True')):
            raise ValueError('The rank-only arm differs from the exact independent control')
        for arm in ARMS:
            for view in ('direct', 'protected'):
                rank, bound = row[f'{arm}_{view}'], row[f'best_formula_{view}']
                if rank and (not bound or rank < bound):
                    raise ValueError('A measured rank exceeds the fixed formula and protected slots bound')
        rows.append(row)
    if any(sum(case['orders'][arm] != case['orders']['rank_only'] for case in records.values()) != seal['changed'][arm]
           for arm in ARMS[1:]):
        raise ValueError('Independent verification found different intervention counts')
    misses = [row for row in rows if not row['stock']]
    metrics_by_arm = {key: metrics(rows, key) for key in ('stock', 'best_formula_direct', 'best_formula_protected',
                      *(f'{arm}_{view}' for arm in ARMS for view in ('direct', 'protected')))}
    analysis = {}
    for view in ('direct', 'protected'):
        method = f'{TREATMENT}_{view}'
        analysis[view] = dict(vs_rank_only=contrast(rows, method, [f'rank_only_{view}']),
                              vs_matched_permutations=contrast(rows, method, [f'{arm}_{view}' for arm in NULLS]))
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    report = dict(status='scored', cases=CASES, competition_submission=False, prediction_ref=pins['predict_ref'],
                  prediction_seal_sha256=pins['prediction_pin'], labels_sha256=pins['labels_sha256'],
                  policy=POLICY, same_candidates=True, prior_rank_parity=CASES, rows_sha256=digest(table),
                  union_hits=sum(bool(row['rank_only_direct']) for row in rows),
                  union_stock_misses=sum(bool(row['rank_only_direct']) for row in misses),
                  formula_slot_stock_misses_at25=sum(0 < row['best_formula_protected'] <= STOCK_LIMIT for row in misses),
                  metrics=metrics_by_arm, contrasts=analysis)
    emit(out / RESULT, report)
    print(json.dumps(report), flush=True)


def build(stage, out, prediction_pin):
    measured = json.loads((REFERENCES / '075-e18057-native-loss-union-2026-11-29.json').read_bytes())
    archive = measured['prediction']
    if (measured['status'] != 'VERIFIED' or measured['ref'] != f'jiyujia/{origin.SLUG}/2'
            or archive['status'] != 'sealed' or archive['no_labels'] is not True
            or archive['candidate_pairs'] != PAIRS or archive['cases'] != CASES):
        raise ValueError('Require the independently verified anonymous four-family archive')
    pins = dict(archive_ref=measured['ref'], archive_pin=measured['prediction_seal_sha256'],
                archive_predictions_sha256=archive['predictions_sha256'])
    symbols = {k: globals()[k] for k in ('SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'CASES', 'PAIRS', 'CANDIDATE_CAP',
                                        'PERMUTATIONS', 'RANK_BAND', 'STOCK_HEAD', 'STOCK_LIMIT', 'TREATMENT',
                                        'NULLS', 'ARMS', 'POLICY')}
    symbols.update(ARCHIVE_SEAL=origin.PREDICTION_SEAL, ARCHIVE_PREDICTIONS=origin.PREDICTIONS,
                   ARCHIVE_RESULT=origin.RESULT, ARCHIVE_ROWS=origin.ROWS)
    if stage == 'predict':
        if prediction_pin is not None:
            raise ValueError('Blind prediction does not consume a grade or prediction hash')
        methods = (structural_key, quota_order, placebo_groups, predict)
        mounts, slug, outputs = [pins['archive_ref']], SLUG, [SEAL, PREDICTIONS]
    else:
        if not re.fullmatch(r'[0-9a-f]{64}', prediction_pin or ''):
            raise ValueError('Independent grade needs the exact blind prediction seal')
        labels = json.loads((REFERENCES / '075-0511-e18057-confirmation-2026-11-28.json').read_bytes())
        pins = dict(archive=pins, predict_ref=f'jiyujia/{SLUG}/1', prediction_pin=prediction_pin,
                    labels_ref=labels['selection'], labels_sha256=labels['labels_sha256'],
                    prior_grade_ref=measured['score_ref'], prior_grade_sha256=measured['result_sha256'])
        mounts = [pins['predict_ref'], pins['labels_ref'], pins['prior_grade_ref']]
        methods = (ranking.first_rank, ranking.conservative, origin.previous.metrics, best_possible, contrast, grade)
        slug, outputs = SLUG + '-score', [RESULT, ROWS]
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    helpers = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit'))
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
    code = '\n\n'.join((
        'import json, subprocess, sys\nfrom collections import Counter, defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import sha256\nfrom math import fsum\nfrom pathlib import Path\nfrom random import Random\n'
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in symbols.items()), helpers, identity,
        *(getsource(function) for function in methods), f'{stage}(out,{pins!r})\n',
    ))
    compile(code, slug, 'exec')
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    competition_sources=[], dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.dumps(metadata, indent=2) + '\n'
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_text(manifest)
    return dict(ref=metadata['id'] + '/1', mounts=mounts, outputs=outputs, runtime_sha256=sha256(code.encode()).hexdigest(),
                metadata_sha256=sha256(manifest.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--prediction-pin')
    print(json.dumps(build(**vars(cli.parse_args()))))
