"""Score the frozen MassBank FPNet residual prediction inside Kaggle."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_c34_spectral_residual as prediction
import mb110_maxsim_deep_grade as detached
import mb110_maxsim_deep_recall as deep
import mb110_v80_deep_c34_score as massbank
import sim_pair_evaluation_grade as paired
import sim_pair_real_blind as blind
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-mb110-c34-spectral-residual-score'
RESULT = 'mb110_c34_spectral_residual_score.json'


def summarize(rows):
    import numpy as np

    def ranking(name):
        ranks = [row[name] for row in rows]
        return dict(mrr25=fsum(1 / rank for rank in ranks if 0 < rank <= 25) / len(rows),
                    top25=sum(0 < rank <= 25 for rank in ranks), top100=sum(0 < rank <= 100 for rank in ranks))

    count = len({row['scaffold'] for row in rows})
    random = np.random.default_rng(20261130).integers(0, count, (4096, count))
    terminals = ['stock', *(f'{view}_at{slot}' for view in VIEWS for slot in SLOTS)]
    pairs = [(view, control) for view, control in (('measured', 'shifted'), ('residual', 'c34'), ('residual_rrf', 'c34'))]
    contrasts = [(f'{view}_at{slot}', f'{control}_at{slot}') for view, control in pairs for slot in SLOTS]
    contrasts += [(f'{view}_at6', 'stock') for view in VIEWS]
    differences = {}
    for treatment, control in contrasts:
        effect = compare(rows, treatment, control, random)
        for k in ('top1', 'top25'):
            effect[k].pop('gained_ids')
            effect[k].pop('lost_ids')
        differences[f'{treatment}_vs_{control}'] = effect
    return dict(cases=len(rows), retrieval={name: ranking(name) for name in VIEWS},
                deep_in_retrieval={name: {f'top{k}': sum(row['oracle_rank'] > TOP and 0 < row[name] <= k
                                                         for row in rows) for k in (25, TOP)} for name in VIEWS},
                terminal={name: ranking(name) for name in terminals}, comparisons=differences)


def score(inputs, out, pins):
    source = file_for(inputs, SOURCE_REF, PREDICTION_SEAL)
    receipt = json.loads(checked(source, pins['prediction']))
    raw = checked(source.with_name(PREDICTIONS), receipt['output']['sha256'])
    predicted = json.loads(raw)
    if (receipt['policy'] != POLICY or receipt['pins'] != pins['blind'] or receipt['status'] != 'sealed'
            or receipt['no_labels'] is not True or receipt['competition_submission'] is not False
            or len(raw) != receipt['output']['bytes'] or (receipt['cases'], receipt['scans']) != (CASES, SCANS)):
        raise ValueError('Unexpected label-free MassBank deep ranker seal')
    blind = pins['blind']
    source = file_for(inputs, blind['spectra'], BLIND_SEAL)
    measured = json.loads(checked(source, blind['spectra_seal']))
    recorded = json.loads(checked(source.with_name(BLIND_SPECTRA), blind['spectra_sha256']))['mb110']
    if (measured['no_labels'] is not True or case_digest(recorded) != blind['case_sha256']):
        raise ValueError('The scored roster does not share the same sealed anonymous measured spectra')
    reservoir, table = read_reservoir(inputs, blind['reservoir'], blind['reservoir_seal'])
    counts = {mid: row['normalized'] for mid, row in reservoir['counts'].items()}
    truths, stock = grade_truths(inputs)
    if not truths.keys() == recorded.keys() == predicted.keys():
        raise ValueError('All MassBank roles must represent exactly the same 110-query panel')
    originals = {}
    for mid, batch in cases_from_row_groups(table, counts, ('molecule_id', 'rank', 'identity')):
        target = truths[mid][0]
        ledger = dict(zip(batch['rank'], batch['identity'], strict=True))
        if len(ledger) != counts[mid]:
            raise ValueError('Duplicate original candidate ranks')
        emitted = predicted[mid]['members']
        if any(ledger[int(rank)].hex() != key for rank, key in emitted.items()):
            raise ValueError('Blind candidate rank or normalized identity is absent from the original reservoir')
        originals[mid] = next((rank for rank, key in ledger.items() if key == target), 0)

    rows = []
    for mid in sorted(truths):
        truth, keys, source_label = truths[mid]
        target = truth.hex()
        case, original = predicted[mid], recorded[mid]
        size, support = case['candidate_count'], case['scoreable']
        tops, offers, members = (case[key] for key in ('top100', 'deep', 'members'))
        all_ranks = set(offers.values()) | {rank for ranks in tops.values() for rank in ranks}
        if (stock[mid] != original['stock'] or keys != case['stock'] or original['protected'] is not case['protected']
                or size != counts.get(mid, 0) or not 0 <= support <= size or set(tops) != set(VIEWS)
                or offers and (set(offers) != set(VIEWS) or case['protected'] or not case['distinct_spectral_control'])
                or {str(rank) for rank in all_ranks} != members.keys() or len(members) != len(set(members.values()))
                or not size and all_ranks or any(len(set(ranks)) != len(ranks) or len(ranks) != min(TOP, support)
                                              for ranks in tops.values()) or tops['c34'] != sorted(tops['c34'])):
            raise ValueError('The sealed arms did not preserve the same stock, candidate budget and gate')
        row = dict(panel='mb110', molecule_id=mid, scaffold=source_label['scaffold'], stock=CONTROL[mid][0],
                   oracle_rank=originals.get(mid, 0), distinct=case['distinct_spectral_control'] is True)
        for name in VIEWS:
            top = [members[str(rank)] for rank in tops[name]]
            row[name] = top.index(target) + 1 if target in top else 0
            nominee = offers.get(name)
            key = members[str(nominee)] if nominee else None
            if nominee and (nominee <= TOP or key in keys):
                raise ValueError('The one deep offer was already in the original prefix or terminal slate')
            for slot in SLOTS:
                amended = keys[:slot - 1] + [key] + keys[slot - 1:24] if key else keys
                row[f'{name}_at{slot}'] = amended.index(target) + 1 if target in amended else 0
        rows.append(row)
    misses = [row for row in rows if not row['stock'] and row['molecule_id'] in counts]
    if (len(rows), len(misses), sum(bool(row['oracle_rank']) for row in misses),
            sum(row['oracle_rank'] > TOP for row in misses)) != (110, 52, 42, 16):
        raise ValueError('The independently verified MassBank reachability cohorts changed')
    cohorts = {'all': rows, 'stock_misses': misses, 'distinct_control': [row for row in rows if row['distinct']]}
    report = dict(status='scored', competition_submission=False, prediction_ref=SOURCE_REF,
                  prediction_seal_sha256=pins['prediction'], candidate_count=sum(counts.values()),
                  original_rank_parity=len(rows), metrics={name: summarize(group) for name, group in cohorts.items() if group})
    encoded = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(encoded)
    print(json.dumps(dict(report, result_sha256=sha256(encoded).hexdigest()), separators=(',', ':'), allow_nan=False), flush=True)


def build(out, prediction_seal):
    if not re.fullmatch('[a-f0-9]{64}', prediction_seal):
        raise ValueError('Pass the exact completed prediction seal hash')
    refdir = HERE.parents[2] / 'data/references'
    oracle = json.loads((refdir / '075-mb110-c34-deep-oracle-2026-11-30.json').read_bytes())
    measured = json.loads((refdir / '075-mb110-maxsim-deep-measured-2026-11-30.json').read_bytes())
    archive = json.loads((refdir / '075-0511-mb110-native-top5-2026-11-28.json').read_bytes())
    reservoir = oracle['stages']['normalized']
    if oracle['status'] != 'VERIFIED' or measured['status'] != 'VERIFIED':
        raise ValueError('The prior normalized reservoir and anonymous spectra are not verified')
    pins = dict(prediction=prediction_seal, blind=dict(reservoir=reservoir['ref'], reservoir_seal=reservoir['seal_sha256'],
                spectra=measured['ref'], spectra_seal=measured['seal_sha256'], spectra_sha256=measured['output_sha256'],
                case_sha256=measured['case_sha256'], candidates=reservoir['seal']['totals']['normalized'],
                public_notebook_sha256=prediction.PUBLIC_NOTEBOOK, author_helper_sha256=prediction.native.HELPER_PIN))
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    values = {key: getattr(massbank, key) for key in ('SOURCES', 'LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN',
                                                  'BASE_REF', 'BASE_STOCK_PIN')}
    values.update({key: getattr(deep, key) for key in ('PREP_FILE', 'PREP_SEAL', 'LIMIT', 'CASES', 'SCANS')})
    values.update(SOURCE_REF=prediction.REF, PREDICTION_SEAL=prediction.SEAL, PREDICTIONS=prediction.PREDICTIONS,
                  VIEWS=prediction.VIEWS, POLICY=prediction.POLICY, TOP=prediction.TOP, SLOTS=(6, 25), RESULT=RESULT,
                  BLIND_SEAL=blind.SEAL, BLIND_SPECTRA=blind.SPECTRA, CONTROL=massbank.frozen_control(),
                  BLIND_QUERY_PIN=archive['manifest']['output_sha256']['test.parquet'])
    helpers = (blind.checked, blind.file_for, blind.original_slates, deep.identity_key, massbank.label_data,
               detached.grade_truths, deep.checked_parquet, deep.cases_from_row_groups, deep.read_reservoir,
               deep.case_digest, paired.compare, summarize, score)
    runtime = '\n\n'.join((
        'import csv,json,re,subprocess,sys,pyarrow.parquet as pq\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import StringIO\n'
        'from math import fsum\nfrom pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in values.items()),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *(getsource(fn) for fn in helpers), f'score(inputs,out,{pins!r})',
    )) + '\n'
    mounts = [massbank.LABEL_REF, massbank.BASE_REF, prediction.REF, reservoir['ref'], measured['ref']]
    return deep.package(out, prediction.OWNER, SLUG, mounts, common, runtime, (RESULT,))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--prediction-seal', required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
