"""Independently score the sealed MassBank deep predictions or the reservoir's oracle bound."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import mb110_maxsim_deep_recall as deep
import mb110_v80_deep_c34_score as massbank
import sim_pair_evaluation_grade as paired
import sim_pair_real_blind as blind
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
GRADE_SLUG = 'enveda-075-mb110-maxsim-deep-score'
ORACLE_SLUG = 'enveda-075-mb110-c34-deep-oracle'
RESULT = 'mb110_maxsim_deep_grade.json'
ROWS = 'mb110_maxsim_deep_ranks.csv'
ORACLE = 'mb110_c34_deep_oracle.json'
ORACLE_ROWS = 'mb110_c34_deep_oracle_ranks.csv'
TOPS = ('c34_all', 'c34', *(f'{arm}_real' for arm in deep.ARMS))
WRONG = tuple(f'{arm}_wrong' for arm in deep.ARMS)
VIEWS = TOPS + WRONG
SLOTS = (6, 25)
ORACLE_POLICY = ('Measure structure coverage in the fixed original C34 coarse shortlist using official identities. '
                 'A truth from an author rank beyond 100 is a deep candidate. Oracle rows use labels and stay '
                 'separate from blind model inputs. This is availability, without scores from a new model.')


def grade_truths(inputs):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    label_path = file_for(inputs, LABEL_REF, 'labels.parquet')
    labels = {row['molecule_id']: row for row in label_data(label_path.parent, read_bytes=checked)}
    path = file_for(inputs, BASE_REF, 'koushik_stock.csv')
    stock = original_slates(checked(path, BASE_STOCK_PIN))
    if set(stock) != set(labels) or set(stock) != set(CONTROL) or len(stock) != CASES:
        raise ValueError('The independent MassBank source, labels and archive rosters differ')
    truths = {}
    for mid, label in labels.items():
        target = identify(label['truth_smiles'])
        keys = [identify(s) for s in stock[mid]]
        if None in keys or len(set(keys)) != 25 or len(keys) != 25 or target is None or target[0] != label['candidate_id']:
            raise ValueError('Original normalized chemical identities differ')
        rank = keys.index(target) + 1 if target in keys else 0
        if (rank, label['source'], label['scaffold']) != CONTROL[mid]:
            raise ValueError('Original v80 independently scored truth parity changed')
        truths[mid] = (identity_key(target), [identity_key(key).hex() for key in keys], label)
    return truths, stock


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return sha256(path.read_bytes()).hexdigest()


def grade_oracle(inputs, out, source_ref, source_pin):
    truths, _ = grade_truths(inputs)
    seal, table = read_reservoir(inputs, source_ref, source_pin)
    if (set(truths) != set(seal['counts']) | set(seal['abstained'])
            or seal['source']['inputs']['archive_ref'] != BASE_REF
            or seal['source']['inputs']['query_sha256'] != BLIND_QUERY_PIN):
        raise ValueError('Oracle uses the wrong official candidate or source roster')
    counts = {mid: entry['normalized'] for mid, entry in seal['counts'].items()}
    rows = {mid: dict(molecule_id=mid, stock=CONTROL[mid][0], accepted=mid in counts,
                      reservoir_size=counts.get(mid, 0), c34_author_rank=0, c34_normalized_rank=0)
            for mid in truths}
    for mid, data in cases_from_row_groups(table, counts, ('molecule_id', 'rank', 'identity')):
        rank = next((i for i, key in enumerate(data['identity'], 1) if key == truths[mid][0]), 0)
        if rank:
            rows[mid].update(c34_author_rank=data['rank'][rank - 1], c34_normalized_rank=rank)
    all_rows = [rows[mid] for mid in sorted(rows)]
    scopes = {'all': all_rows, 'exact_gpu_heads': [r for r in all_rows if r['accepted']],
              'stock_misses_with_exact_heads': [r for r in all_rows if r['accepted'] and not r['stock']]}
    summary = {scope: dict(cases=len(population), coverage=sum(bool(r['c34_author_rank']) for r in population),
                           source_top25=sum(0 < r['c34_author_rank'] <= 25 for r in population),
                           source_top100=sum(0 < r['c34_author_rank'] <= TOP for r in population),
                           source_beyond100=sum(r['c34_author_rank'] > TOP for r in population),
                           normalized_top100=sum(0 < r['c34_normalized_rank'] <= TOP for r in population))
               for scope, population in scopes.items()}
    result = dict(status='graded_oracle', policy=ORACLE_POLICY, competition_submission=False,
                  source=seal['source'], reservoir=dict(ref=source_ref, sha256=source_pin, totals=seal['totals']),
                  original_terminal_rank_parity=len(truths), metrics=summary,
                  rows_sha256=write_csv(out / ORACLE_ROWS, all_rows))
    (out / ORACLE).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary), flush=True)


def verified_views(case, original, stock, donor):
    size, support = case['pool_size'], case['scoreable']
    tops, deep, keys = (case[name] for name in ('top100', 'deep', 'members'))
    expected = set(VIEWS if donor is not None else TOPS)
    if (case['stock'] != stock or case['protected'] is not original['protected'] or case['donor'] != donor
            or type(size) is not int or type(support) is not int or not 0 <= support <= size <= LIMIT
            or set(tops) != expected or not set(deep) <= (expected - {'c34_all'})
            or (deep and (not support or case['protected'] or set(deep) != expected - {'c34_all'}))):
        raise ValueError('Changed measured roster, original terminal guard or equal candidate budgets')
    if (tops['c34_all'] != sorted(tops['c34_all']) or tops['c34'] != sorted(tops['c34'])
            or any(len(order) != min(TOP, size if name == 'c34_all' else support)
                   or len(order) != len(set(order)) for name, order in tops.items())):
        raise ValueError('Deep retrieval lists differ from the fixed per-arm cutoff')
    all_ranks = {rank for order in tops.values() for rank in order} | set(deep.values())
    if (set(keys) != {str(rank) for rank in all_ranks} or len(keys) != len(set(keys.values()))
            or any(type(rank) is not int or not 1 <= rank <= LIMIT for rank in all_ranks)
            or any(not re.fullmatch('[0-9a-f]{32}', key) for key in keys.values())):
        raise ValueError('Emitted author ranks are not a unique sealed subset of the reservoir')
    for name, rank in deep.items():
        if rank <= TOP or keys[str(rank)] in stock:
            raise ValueError('A purported deep outsider was already in the first 100 or terminal stock')
        known = next((index for index in tops[name] if index > TOP and keys[str(index)] not in stock), None)
        if known is not None and known != rank:
            raise ValueError('Deep proposal differs from the first qualifying top-list candidate')
    return tops, deep, keys


def scoped_metrics(rows, with_wrong=False):
    import numpy as np

    if not rows:
        return dict(cases=0, retrieval={}, terminal={}, comparisons={})
    retrieval = VIEWS if with_wrong else TOPS
    terminal = ['stock', *(f'{a}_at{slot}' for a in retrieval if a != 'c34_all' for slot in SLOTS)]
    metrics = {}
    for arm in (*retrieval, *terminal):
        values = [row[arm] for row in rows]
        metrics[arm] = dict(mrr25=fsum(1. / rank for rank in values if 1 <= rank <= 25) / len(rows),
                            **{f'top{k}': sum(0 < rank <= k for rank in values) for k in (1, 5, 25, TOP)})
        if arm in retrieval:
            metrics[arm].update(deep_hits_top25=sum(0 < r[arm] <= 25 and r[f'{arm}_author_rank'] > TOP for r in rows),
                                deep_hits_top100=sum(r[arm] > 0 and r[f'{arm}_author_rank'] > TOP for r in rows))
    comparisons = []
    for slot in SLOTS:
        suffix = f'_at{slot}'
        real, sim, c34 = (name + suffix for name in ('real_only_real', 'sim_to_real_real', 'c34'))
        comparisons.extend(((real, 'stock'), (sim, 'stock'), (c34, 'stock'), (sim, c34), (real, c34), (sim, real)))
        if with_wrong:
            comparisons.extend((f'{arm}_real{suffix}', f'{arm}_wrong{suffix}') for arm in ARMS)
    count = len({row['scaffold'] for row in rows})
    draws = np.random.default_rng(20261130).integers(0, count, (4096, count))
    for row in rows:
        if any(row[f'{a}_at25'] != row['stock'] for a in retrieval if a != 'c34_all' and 0 < row['stock'] <= 24):
            raise ValueError('Rank-25 insertion changed an original protected position')
    return dict(cases=len(rows), retrieval={a: metrics[a] for a in retrieval}, terminal={a: metrics[a] for a in terminal},
                comparisons={f'{arm}_vs_{control}': compare(rows, arm, control, draws) for arm, control in comparisons})


def grade_predictions(inputs, out, source_ref, source_pin, blind_ref, blind_pin, relay, input_relay_ref=None):
    if relay:
        seal_bytes, raw = (zlib.decompress(base64.b85decode(blob)) for blob in relay)
        if sha256(seal_bytes).hexdigest() != source_pin:
            raise ValueError('Relayed blind seal changed')
        seal = json.loads(seal_bytes)
    else:
        path = file_for(inputs, source_ref, PREDICTION_SEAL)
        seal = json.loads(checked(path, source_pin))
        raw = path.with_name(PREDICTIONS).read_bytes()
    if (seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['competition_submission'] is not False
            or (seal['cases'], seal['scans']) != (CASES, SCANS) or seal['policy'] != PREDICT_POLICY
            or seal['output'] != dict(file=PREDICTIONS, bytes=len(raw), sha256=sha256(raw).hexdigest())
            or not re.fullmatch('[a-f0-9]{64}', seal['blind']['sha256']) or seal['blind']['stock_sha256'] != BASE_STOCK_PIN
            or seal['source']['inputs']['query_sha256'] != BLIND_QUERY_PIN):
        raise ValueError('Expected the exact sealed deep retrieval and independent blind roster')
    if input_relay_ref and (seal['blind']['ref'] != blind_ref or seal['blind']['sha256'] != blind_pin
                            or seal['blind']['mounted_ref'] != input_relay_ref):
        raise ValueError('The prediction and grader must use the same original measured seal and relay version')
    predicted = json.loads(raw)
    path = file_for(inputs, input_relay_ref or blind_ref, BLIND_SEAL)
    frozen = json.loads(checked(path, blind_pin))
    peaks = checked(path.with_name(BLIND_SPECTRA), frozen['output']['sha256'])
    original = json.loads(peaks)['mb110']
    source = frozen['inputs']['mb110']
    if (frozen['status'] != 'sealed' or frozen['no_labels'] is not True or frozen['competition_submission'] is not False
            or frozen['output']['bytes'] != len(peaks) or source['ref'] != BASE_REF or source['query_sha256'] != BLIND_QUERY_PIN
            or seal['source']['inputs']['archive_sha256'] != source['seal_sha256']
            or seal['blind']['case_sha256'] != case_digest(original)):
        raise ValueError('Original measured archive and the sealed candidate predictions differ')
    truths, stock = grade_truths(inputs)
    scan_bank = pack_scans(original)
    if set(original) != set(truths) or set(predicted) != set(truths):
        raise ValueError('Stock, held labels and blind prediction molecule rosters differ')
    rows = []
    for mid in sorted(truths):
        truth, stock_keys, label = truths[mid]
        case, base = predicted[mid], original[mid]
        if base['stock'] != stock[mid]:
            raise ValueError('The blind archived stock literals changed')
        donor = base['donor']
        usable = [index for index, scan in enumerate(scan_bank[mid]) if scan is not None]
        if donor:
            other = donor['id']
            scans = scan_bank[other]
            if (other == mid or not 0 <= donor['mean_ppm'] <= donor['maximum_ppm'] <= 1000
                    or donor['strict'] is not (donor['maximum_ppm'] <= 10)):
                raise ValueError('The matched wrong spectrum changed acquisition pool')
            if (not usable or not case['pool_size'] or len(scans) != len(scan_bank[mid])
                    or any(scans[index] is None for index in usable)):
                donor = None
        group = 'none'
        if donor:
            other_truth, _, other_label = truths[donor['id']]
            if other_truth == truth or (label['scaffold'] and label['scaffold'] == other_label['scaffold']):
                group = 'same_structure_or_scaffold_excluded'
            else:
                group = 'strict10' if donor['strict'] else 'sensitivity10to1000'
        tops, proposals, keys = verified_views(case, base, stock_keys, donor)
        target = truth.hex()
        old_rank = CONTROL[mid][0]
        row = dict(panel='mb110', molecule_id=mid, source=label['source'], scaffold=label['scaffold'],
                   stock=old_rank, pool_size=case['pool_size'], scoreable=case['scoreable'], protected=case['protected'],
                   donor_group=group, donor=None if donor is None else donor['id'])
        for arm in VIEWS:
            if arm not in tops:
                row.update({arm: None, f'{arm}_author_rank': None})
                row.update({f'{arm}_at{slot}': None for slot in SLOTS})
                continue
            order = tops[arm]
            hit_index = next((i for i, rank in enumerate(order, 1) if keys[str(rank)] == target), 0)
            row[arm], row[f'{arm}_author_rank'] = hit_index, order[hit_index - 1] if hit_index else 0
            if arm == 'c34_all':
                continue
            new = proposals.get(arm)
            for slot in SLOTS:
                rank = None if not new else keys[str(new)]
                order = stock_keys[:slot - 1] + [rank] + stock_keys[slot - 1:24] if rank else stock_keys
                row[f'{arm}_at{slot}'] = order.index(target) + 1 if target in order else 0
        rows.append(row)
    if (sum(row['pool_size'] for row in rows) != seal['reservoir']['totals']['normalized']
            or sum(row['scoreable'] for row in rows) != seal['counts']['scoreable_candidates']):
        raise ValueError('Reported normalized and model-scoreable candidate counts do not reproduce')
    grouped = {'all': scoped_metrics(rows), 'nonempty_pool': scoped_metrics([r for r in rows if r['pool_size']]),
               'stock_misses': scoped_metrics([r for r in rows if not r['stock'] and r['pool_size']]),
               'wrong_strict_10ppm': scoped_metrics([r for r in rows if r['donor_group'] == 'strict10'], True),
               'wrong_sensitivity_10to1000ppm': scoped_metrics([
                   r for r in rows if r['donor_group'] == 'sensitivity10to1000'], True)}
    result = dict(status='scored', competition_submission=False, policy=PREDICT_POLICY, cases=len(rows),
                  prediction=dict(ref=source_ref, sha256=source_pin), blind=seal['blind'], fit=seal['fit'],
                  reservoir=seal['reservoir'], original_rank_parity=len(rows),
                  rows_sha256=write_csv(out / ROWS, rows), metrics=grouped)
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(grouped['all']['terminal']), flush=True)


def build(out, owner, stage, source_ref, source_pin, blind_ref=None, blind_pin=None, relay=None, input_relay_ref=None):
    import base64
    import zlib

    oracle = stage == 'oracle'
    if not deep.pinned(source_ref, deep.PREP_SLUG if oracle else deep.PREDICT_SLUG, source_pin):
        raise ValueError('Use an exact normalized reservoir or completed prediction and its seal hash')
    if input_relay_ref and (oracle or owner != deep.DEEP_RELAY_REF.split('/')[0] or input_relay_ref != deep.DEEP_RELAY_REF
                            or source_ref.split('/')[0] != owner or (blind_ref, blind_pin) != deep.DEEP_RELAY_BLIND):
        raise ValueError('The grader requires the same-owner prediction and exact original measured input relay')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    c34_source = json.loads((HERE.parents[2] / 'data/references/075-0511-mb110-native-top5-2026-11-28.json').read_bytes())
    constants = {key: globals()[key] for key in ('RESULT', 'ROWS', 'ORACLE', 'ORACLE_ROWS', 'TOPS', 'WRONG', 'VIEWS',
                                                'SLOTS', 'ORACLE_POLICY')}
    constants.update({key: getattr(deep, key) for key in ('PREDICT_POLICY', 'PREP_FILE', 'PREP_SEAL', 'PREDICTIONS',
                                                        'PREDICTION_SEAL', 'TOP', 'LIMIT', 'CASES', 'SCANS', 'ARMS')})
    constants.update({key: getattr(massbank, key) for key in ('SOURCES', 'LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN',
                                                            'BASE_REF', 'BASE_STOCK_PIN')})
    constants.update(BLIND_SEAL=blind.SEAL, BLIND_SPECTRA=blind.SPECTRA,
                     BLIND_QUERY_PIN=c34_source['manifest']['output_sha256']['test.parquet'],
                     CONTROL=massbank.frozen_control(), MAX_PEAKS=64)
    helpers = [blind.checked, blind.file_for, blind.original_slates, deep.identity_key, massbank.label_data,
               grade_truths, write_csv]
    mounts = [massbank.LABEL_REF, massbank.BASE_REF]
    datasets = ()
    if oracle:
        if relay or blind_ref or blind_pin:
            raise ValueError('The oracle needs only the remotely mounted reservoir and score-only labels')
        helpers.extend((deep.checked_parquet, deep.cases_from_row_groups, deep.read_reservoir, grade_oracle))
        args = source_ref, source_pin
        slug, outputs = ORACLE_SLUG, (ORACLE, ORACLE_ROWS)
        mounts.append(source_ref)
    else:
        if not deep.pinned_blind(blind_ref, blind_pin):
            raise ValueError('The original anonymous measured roster and exact seal are required')
        helpers.extend((deep.case_digest, deep.pack_scans, verified_views, paired.compare, scoped_metrics, grade_predictions))
        if input_relay_ref:
            datasets = (input_relay_ref,)
        else:
            mounts.append(blind_ref)
        if relay:
            seal_bytes = blind.checked(relay / deep.PREDICTION_SEAL, source_pin)
            seal = json.loads(seal_bytes)
            if (seal['no_labels'] is not True or seal['policy'] != deep.PREDICT_POLICY or seal['status'] != 'sealed'
                    or not deep.pinned_blind(seal['blind']['ref'], seal['blind']['sha256'])):
                raise ValueError('Only the expected anonymous ranking outputs can be relayed')
            raw = blind.checked(relay / deep.PREDICTIONS, seal['output']['sha256'])
            if len(raw) != seal['output']['bytes'] or len(raw) > 6 * 1024**2:
                raise ValueError('Unexpected anonymous prediction size')
            relay = tuple(base64.b85encode(zlib.compress(raw, 9)).decode('ascii') for raw in (seal_bytes, raw))
        else:
            mounts.append(source_ref)
        args = source_ref, source_pin, blind_ref, blind_pin, relay
        if input_relay_ref:
            args += (input_relay_ref,)
        slug, outputs = GRADE_SLUG, (RESULT, ROWS)
    runtime = '\n\n'.join((
        'import base64,csv,json,re,subprocess,sys,zlib\nimport numpy as np\nimport pyarrow.parquet as pq\n'
        'from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import file_digest,sha256\nfrom io import StringIO\nfrom math import fsum\nfrom pathlib import Path\n'
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'sim_pair_encoder.py', ('prepare_peaks',)),
        *(getsource(helper) for helper in helpers), f'{helpers[-1].__name__}(inputs,out,*{args!r})\n',
    ))
    return deep.package(out, owner, slug, mounts, common, runtime, outputs, datasets=datasets)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('oracle', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', default='jiyujia', choices=deep.OWNERS)
    parser.add_argument('--source-ref', required=True)
    parser.add_argument('--source-pin', required=True)
    parser.add_argument('--blind-ref')
    parser.add_argument('--blind-pin')
    parser.add_argument('--relay', type=Path)
    parser.add_argument('--input-relay-ref')
    print(json.dumps(build(**vars(parser.parse_args()))))
