"""Compare the sealed native objectives in the original MassBank110 C34 reservoir."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import cr1_official_train_inventory as inventory
import mb110_maxsim_deep_grade as independent
import mb110_maxsim_deep_recall as deep
import mb110_native_ce_input_rebuild as rebuild
import mb110_v80_deep_c34_score as massbank
import native_candidate_objective_fit as fit
import sim_pair_evaluation_grade as paired
import sim_pair_real_blind as blind
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-mb110-native-ce-deep'
PREDICTIONS = 'mb110_native_ce_deep_predictions.json'
SEAL = 'mb110_native_ce_deep_seal.json'
PROBE = 'mb110_native_ce_deep_mount_probe.json'
RESULT = 'mb110_native_ce_deep_score.json'
ROWS = 'mb110_native_ce_deep_ranks.csv'
FIT_REF = 'jiyujia/enveda-075-native-contrast-colab-weights/1'
ION = '[M+H]+'
TOP, SLOT, BLOCK = 100, 6, 512
ARMS = ('c34', 'bce_real', 'ce_real', 'bce_zero', 'ce_zero')
POLICY = (
    'Use verified MassBank110 measured protonated scans and the fixed original C34 coarse reservoir. '
    'Use the same valid neutral 1024-bit Morgan fingerprint candidates for each ranking. Compare the '
    'original author order and the archived fingerprint-BCE and candidate-cosine-CE models on measured '
    'and zero-peak inputs. Use original C34 order for ties. Preserve abstentions, the original protected '
    'cases and first five. Each arm may offer one candidate from original ranks beyond 100 that is absent '
    'from the authentic terminal 25, placed at rank six with the last position removed. Determine recall '
    'and terminal MRR against independent labels. Zero peaks measure spectral dependence; the strict '
    'acquisition-matched wrong-spectrum cohort is empty in this panel.'
)


def read_measured(inputs, pins, pool):
    ref, pin = pins['measured']
    path = file_for(inputs, ref, BLIND_SEAL)
    seal = json.loads(checked(path, pin))
    proof = seal['output']
    raw = checked(path.with_name(BLIND_SPECTRA), proof['sha256'])
    measured = json.loads(raw)['mb110']
    source = seal['inputs']['mb110']
    pool_source = pool['source']['inputs']
    if (seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['competition_submission'] is not False
            or proof['file'] != BLIND_SPECTRA or proof['bytes'] != len(raw)
            or set(measured) != (pool['counts'].keys() | pool['abstained'].keys())
            or (len(measured), sum(len(row['scans']) for row in measured.values())) != (CASES, SCANS)
            or case_digest(measured) != pins['case_sha256']
            or (source['ref'], source['seal_sha256'], source['query_sha256'])
            != (pool_source['archive_ref'], pool_source['archive_sha256'], pool_source['query_sha256'])):
        raise ValueError('The independent measured roster no longer matches the frozen C34 reservoir')
    return measured


def exact_reservoir(inputs, pins):
    pool, table = read_reservoir(inputs, *pins['reservoir'])
    if (pool['output']['sha256'] != pins['reservoir_parquet_sha256']
            or pool['totals'] != dict(original=355534, normalized=355534, invalid=0, aliases=0)
            or len(pool['counts']) != 101
            or pool.get('canonical_equivalence') != pins['reservoir_equivalence']):
        raise ValueError('The mounted candidate table does not reproduce the original C34 reservoir')
    return pool, table


def checkpoint_paths(inputs, pins):
    path = file_for(inputs, pins['fit_ref'], FIT_SEAL)
    payload = json.loads(checked(path, pins['fit_seal_sha256']))
    if (payload['status'] != 'sealed' or payload['scope'] != 'fit_only'
            or payload['competition_submission'] is not False or payload['data_ref'] != pins['train_ref']
            or payload['data_seal_sha256'] != pins['train_seal_sha256'] or payload['seed'] != SEED
            or payload['epochs'] != EPOCHS or tuple(payload['objectives']) != OBJECTIVES
            or payload['outputs'] != pins['checkpoints']):
        raise ValueError('Only the matching frozen BCE and CE artifacts can be mounted')
    return {name: check_file(path.with_name(name), proof) for name, proof in payload['outputs'].items()}


def prepared_scans(case):
    usable, protonated = [], 0
    for scan in case['scans']:
        if scan['signature'][1] == ION:
            protonated += 1
            mz, intensity = scan['peaks']
            if sum(isfinite(m) and isfinite(i) and m > 0 and i > 0 for m, i in zip(mz, intensity, strict=True)) >= 4:
                usable.append(binned(dict(ms2_mzs=mz, ms2_normalized_intensities=intensity,
                                          precursor_mz=scan['mass'])))
    return usable, protonated


def encode_queries(measured, models, device):
    import numpy as np
    import torch
    from torch.nn.functional import normalize

    scans = {mid: prepared_scans(case) for mid, case in measured.items()}
    positions = {}
    data = [(np.zeros(2 * PEAKS, dtype=np.int32), np.zeros(2 * PEAKS, dtype=np.float32))]
    for mid, (usable, _) in scans.items():
        positions[mid] = slice(len(data), len(data) + len(usable))
        data.extend(usable)
    ids, weights = (torch.from_numpy(np.stack(column)).to(device) for column in zip(*data, strict=True))
    by_case = {mid: {} for mid, (usable, _) in scans.items() if usable}
    for name, model in models.items():
        vec = torch.cat([normalize(model(a, b).sigmoid(), dim=1)
                         for a, b in zip(ids.split(BATCH), weights.split(BATCH), strict=True)])
        if not torch.isfinite(vec).all():
            raise ValueError('A frozen encoder returned nonfinite predictions')
        for mid, target in by_case.items():
            target[f'{name}_real'] = vec[positions[mid]].mean(0)
            target[f'{name}_zero'] = vec[0]
    return by_case, {mid: (len(usable), protonated) for mid, (usable, protonated) in scans.items()}


def candidate_orders(record, vectors, fingerprint, device):
    import numpy as np
    import torch
    from torch.nn.functional import normalize

    if not vectors:
        return [], {arm: [] for arm in ARMS}
    ranks, smiles = record['rank'], record['smiles']
    if len(set(record['identity'])) != len(smiles) or not all(isfinite(x) for x in record['c34_score']):
        raise ValueError('The original C34 candidates no longer have unique identities and valid scores')
    arms = ARMS[1:]
    features = torch.stack([vectors[arm] for arm in arms])
    support, blocks = [], []
    for offset in range(0, len(smiles), BLOCK):
        raw = [(rank, fingerprint(smi)) for rank, smi in zip(ranks[offset:offset + BLOCK],
                                                              smiles[offset:offset + BLOCK], strict=True)]
        kept = [(rank, fp) for rank, fp in raw if fp is not None]
        if kept:
            positions, bits = zip(*kept, strict=True)
            matrix = np.frombuffer(b''.join(bits), dtype=np.uint8).reshape(-1, FINGERPRINT // 8)
            matrix = np.unpackbits(matrix, axis=1, bitorder='little')
            normalized = normalize(torch.from_numpy(matrix).to(device=device, dtype=torch.float32), dim=1)
            blocks.append((features @ normalized.T).cpu().numpy())
            support.extend(positions)
    orders = {'c34': support, **{arm: [] for arm in arms}}
    if blocks:
        scores = np.concatenate(blocks, axis=1)
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite candidate cosine')
        for arm, row in zip(arms, scores, strict=True):
            values = dict(zip(support, row, strict=True))
            orders[arm] = sorted(support, key=lambda rank: (-values[rank], rank))
    return support, orders


def run_predict(inputs, out, pins, gpu, probe=False):
    import torch
    from rdkit import DataStructs, RDLogger

    require_blind(inputs)
    if any(inputs.rglob(TRAIN_SEAL_FILE)):
        raise ValueError('The blind job may mount only the fitted weights, not the training or validation role')
    started = monotonic()
    checkpoints = checkpoint_paths(inputs, pins)
    pool, table = exact_reservoir(inputs, pins)
    measured = read_measured(inputs, pins, pool)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if gpu and not torch.cuda.is_available():
        raise RuntimeError('The requested Kaggle GPU is unavailable')
    device = torch.device('cuda' if gpu else 'cpu')
    models = {}
    for name, objective in zip(('bce', 'ce'), OBJECTIVES, strict=True):
        model = network()
        model.load_state_dict(torch.load(checkpoints[objective + '.pt'], map_location='cpu', weights_only=True), strict=True)
        models[name] = model.to(device).eval()
    if probe:
        report = dict(status='direct_mounts_verified', pins=pins, measured_cases=len(measured),
                      candidates=pool['totals']['normalized'], competition_submission=False)
        (out / PROBE).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(report), flush=True)
        return

    RDLogger.DisableLog('rdApp.*')
    describe = nature()
    identify = identity_function()

    @lru_cache(maxsize=8192)
    def fingerprint(smiles):
        item = describe(smiles)
        return DataStructs.BitVectToBinaryText(item[-1]) if item and item[-1].GetNumOnBits() else None

    expected = {mid: row['normalized'] for mid, row in pool['counts'].items()}
    results = {}
    with torch.inference_mode():
        vectors, scan_counts = encode_queries(measured, models, device)
        for mid, case in measured.items():
            identities = [identify(s) for s in case['stock']]
            if len(identities) != 25 or len(set(identities)) != 25 or None in identities or type(case['protected']) is not bool:
                raise ValueError('The original protected terminal 25 changed')
            stock = [identity_key(key).hex() for key in identities]
            results[mid] = dict(stock=stock, protected=case['protected'], candidates=expected.get(mid, 0),
                                usable_scans=scan_counts[mid][0], protonated_scans=scan_counts[mid][1],
                                top100={arm: [] for arm in ARMS}, support=[], offers={})
        for mid, batch in cases_from_row_groups(table, expected, list(FIELDS)):
            result = results[mid]
            support, order = candidate_orders(batch, vectors.get(mid), fingerprint, device)
            result['support'] = support
            result['top100'] = {arm: ranks[:TOP] for arm, ranks in order.items()}
            if not result['protected']:
                stock = set(result['stock'])
                eligible = {rank for rank, key in zip(batch['rank'], batch['identity'], strict=True)
                            if rank > TOP and key.hex() not in stock}
                if eligible.intersection(support):
                    result['offers'] = {arm: next(rank for rank in ranks if rank in eligible) for arm, ranks in order.items()}
    raw = (json.dumps(results, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / PREDICTIONS).write_bytes(raw)
    report = dict(status='sealed', policy=POLICY, pins=pins, no_labels=True, competition_submission=False,
                  cases=len(results), protonated_queries=sum(r['protonated_scans'] > 0 for r in results.values()),
                  usable_queries=sum(r['usable_scans'] > 0 for r in results.values()),
                  scoreable_candidates=sum(len(r['support']) for r in results.values()),
                  proposals=sum(bool(r['offers']) for r in results.values()), elapsed_seconds=monotonic() - started,
                  device=torch.cuda.get_device_name() if gpu else 'CPU',
                  output=dict(file=PREDICTIONS, bytes=len(raw), sha256=sha256(raw).hexdigest()))
    (out / SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)
    print('seal_sha256', digest(out / SEAL), flush=True)


def score_case(mid, result, scans, stock, labels, ledger):
    truth, stock_keys, label = labels
    support, top, offers = (result[field] for field in ('support', 'top100', 'offers'))
    usable, protonated = prepared_scans(scans)
    if support != sorted(set(support)) or set(support) - ledger.keys():
        raise ValueError('Candidate support is missing from the authentic C34 reservoir')
    choices = {rank for rank in support if rank > TOP and ledger[rank] not in stock_keys}
    active = bool(choices) and not scans['protected']
    if (scans['stock'] != stock or result['stock'] != stock_keys or result['protected'] is not scans['protected']
            or result['candidates'] != len(ledger) or len(usable) != result['usable_scans']
            or protonated != result['protonated_scans'] or (not usable and support)
            or set(top) != set(ARMS) or top['c34'] != support[:TOP] or set(offers) != (set(ARMS) if active else set())):
        raise ValueError('Inconsistent independent candidate, spectral, or terminal budget')
    if active and offers['c34'] != min(choices):
        raise ValueError('Original C34 does not make the first eligible offer')
    valid = set(support)
    target = truth.hex()
    row = dict(panel='mb110', molecule_id=mid, source=label['source'], scaffold=label['scaffold'],
               stock=CONTROL[mid][0], oracle_rank=next((rank for rank, key in ledger.items() if key == target), 0),
               candidates=len(ledger), scoreable=len(support), usable_scans=len(usable))
    for arm, order in top.items():
        if len(order) != min(TOP, len(support)) or len(order) != len(set(order)) or set(order) - valid:
            raise ValueError('The packed retrieval arms differ in budget or candidate support')
        nominee = offers.get(arm)
        first = next((rank for rank in order if rank in choices), None)
        if active and (nominee not in choices or (first is not None and first != nominee)):
            raise ValueError('Ineligible deep offer or non-first ranking candidate')
        row[arm] = next((index for index, rank in enumerate(order, 1) if ledger[rank] == target), 0)
        revised = stock_keys[:SLOT - 1] + [ledger[nominee]] + stock_keys[SLOT - 1:24] if nominee else stock_keys
        row[f'{arm}_at6'] = revised.index(target) + 1 if target in revised else 0
    return row


def summarize(rows):
    import numpy as np

    def metrics(arm):
        hits = [row[arm] for row in rows]
        return dict(mrr25=fsum(1 / rank for rank in hits if 0 < rank <= 25) / len(rows),
                    **{f'top{k}': sum(0 < rank <= k for rank in hits) for k in (1, 25, 100)})

    def new_hits(arm, cutoff):
        return [row for row in rows if row['stock'] == 0 and row['oracle_rank'] > TOP and 0 < row[arm] <= cutoff]

    draws = len({row['scaffold'] for row in rows})
    bootstrap = np.random.default_rng(20261130).integers(0, draws, (4096, draws))
    terminals = ('stock', *(f'{arm}_at6' for arm in ARMS))
    controls = ('stock', 'c34_at6', 'bce_real_at6', 'bce_zero_at6', 'ce_zero_at6')
    moved = [row for row in new_hits('ce_real_at6', 25) if all(row[arm] == 0 for arm in controls)]
    return dict(cases=len(rows), retrieval={arm: metrics(arm) for arm in ARMS},
                deep_misses={arm: {f'top{k}': len(new_hits(arm, k)) for k in (25, 100)} for arm in ARMS},
                terminal={arm: metrics(arm) for arm in terminals},
                terminal_paired={f'ce_real_at6_vs_{arm}': compare(rows, 'ce_real_at6', arm, bootstrap) for arm in controls},
                ce_only_deep_rescues=dict(cases=len(moved), scaffolds=len({r['scaffold'] for r in moved if r['scaffold']})))


def run_grade(inputs, out, pins, prediction_ref, prediction_pin):
    path = file_for(inputs, prediction_ref, SEAL)
    seal = json.loads(checked(path, prediction_pin))
    raw = checked(path.with_name(PREDICTIONS), seal['output']['sha256'])
    if (seal['status'] != 'sealed' or seal['policy'] != POLICY or seal['pins'] != pins
            or seal['no_labels'] is not True or seal['competition_submission'] is not False
            or seal['cases'] != CASES or seal['output']['file'] != PREDICTIONS or len(raw) != seal['output']['bytes']):
        raise ValueError('Unexpected sealed blind prediction identity')
    results = json.loads(raw)
    pool, table = exact_reservoir(inputs, pins)
    measured = read_measured(inputs, pins, pool)
    labels, stock = grade_truths(inputs)
    if not measured.keys() == results.keys() == labels.keys():
        raise ValueError('Frozen prediction and independent label rosters differ')
    expected = {mid: row['normalized'] for mid, row in pool['counts'].items()}
    rows = {}
    for mid, batch in cases_from_row_groups(table, expected, ['molecule_id', 'rank', 'identity']):
        ledger = {rank: key.hex() for rank, key in zip(batch['rank'], batch['identity'], strict=True)}
        rows[mid] = score_case(mid, results[mid], measured[mid], stock[mid], labels[mid], ledger)
    for mid in pool['abstained']:
        rows[mid] = score_case(mid, results[mid], measured[mid], stock[mid], labels[mid], {})
    ordered = [rows[mid] for mid in sorted(rows)]
    misses = [r for r in ordered if r['candidates'] and not r['stock']]
    if (len(ordered), len(misses), sum(bool(r['oracle_rank']) for r in misses),
            sum(r['oracle_rank'] > TOP for r in misses)) != (110, 52, 42, 16):
        raise ValueError('Independent scoring failed to reproduce the original terminal and oracle')
    scopes = dict(all=ordered, stock_misses=misses, scored=[r for r in ordered if r['scoreable']],
                  scored_stock_misses=[r for r in misses if r['scoreable']])
    metrics = {name: summarize(scope) for name, scope in scopes.items() if scope}
    report = dict(status='scored', competition_submission=False, prediction_ref=prediction_ref,
                  prediction_seal_sha256=prediction_pin, original_rank_parity=len(rows),
                  scorer_fit_mount=False, candidates=pool['totals']['normalized'], metrics=metrics,
                  rows_sha256=write_csv(out / ROWS, ordered))
    (out / RESULT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({**report, 'metrics': {'all': metrics['all']}}, allow_nan=False), flush=True)


def build(stage, out, owner='qingyu1232', gpu=False, prediction_ref=None, prediction_pin=None,
          reservoir_ref=None, reservoir_pin=None, reservoir_seal_file=None, reference=None):
    grading, probe = stage == 'grade', stage == 'probe'
    if grading and (not re.fullmatch(rf'{owner}/{SLUG}/[1-9][0-9]*', prediction_ref or '')
                    or not re.fullmatch('[a-f0-9]{64}', prediction_pin or '')):
        raise ValueError('Grade the exact completed blind notebook version and output seal')
    if (probe or grading) and gpu:
        raise ValueError('Input preflight and independent scoring use CPU')
    if stage not in ('probe', 'predict', 'grade'):
        raise ValueError('Expected probe, predict or grade')

    receipt = json.loads((REFERENCES / '075-native-objective-colab-fallback-v2-2026-11-29.json').read_bytes())
    measured = json.loads((REFERENCES / '075-mb110-maxsim-deep-measured-2026-11-30.json').read_bytes())
    prior = json.loads((REFERENCES / '075-native-candidate-objective-2026-11-29.json').read_bytes())
    if (receipt['status'] != 'FIT_VERIFIED' or measured['status'] != 'VERIFIED'
            or sha256(Path(fit.__file__).read_bytes()).hexdigest() != prior['objective_source_sha256']):
        raise ValueError('The frozen fits, measured roster or original modeling source differ')
    measured_mount = [measured['ref'], measured['seal_sha256']]
    reservoir_mount = list(deep.DEEP_RELAY_POOL)
    artifact_sha, equivalence = rebuild.NORMALIZED_TABLE_PIN, None
    if owner == rebuild.OWNER:
        reservoir_ref = reservoir_ref or rebuild.NORMALIZED_REF
        if not (deep.pinned(reservoir_ref, deep.PREP_SLUG, reservoir_pin) and reservoir_ref.startswith(owner + '/')):
            raise ValueError('Supply the exact normalized owner-side C34 version and seal')
        native_measured = json.loads((REFERENCES / '075-sim-pair-real-blind-2026-11-30.json').read_bytes())
        mb = native_measured['result']
        if (native_measured['status'] != 'VERIFIED' or native_measured['ref'] != blind.REF or mb['no_labels'] is not True
                or mb['inputs']['mb110']['query_sha256'] != rebuild.QUERY_PIN or mb['counts']['mb110'] != measured['count']):
            raise ValueError('The owner-side original blind MassBank roster differs from the frozen mirror')
        reservoir_mount = [reservoir_ref, reservoir_pin]
        measured_mount = [native_measured['ref'], native_measured['result_sha256']]
        if reservoir_seal_file is not None or reference is not None:
            if reservoir_seal_file is None or reference is None:
                raise ValueError('Supply the exact owner-side normalization seal and independent witness together')
            pool = json.loads(blind.checked(reservoir_seal_file, reservoir_pin))
            base, artifact_sha = reference['normalized'], pool['output']['sha256']
            equivalence = pool.get('canonical_equivalence')
            expected = dict(witness_ref=reference['ref'], witness_sha256=reference['sha256'], reference=base,
                            encoding=rebuild.CANONICAL_FORMAT, parquet_bytes_equal=artifact_sha == base['parquet_sha256'],
                            **{name: base[name] for name in ('rows', 'queries', 'rows_sha256', 'rows_and_scores_sha256')})
            if (equivalence != expected or not re.fullmatch('[a-f0-9]{64}', artifact_sha)
                    or pool['source']['ref'] != f'{owner}/{deep.c34.SLUG}/2'
                    or pool['totals'] != dict(original=355534, normalized=355534, invalid=0, aliases=0)):
                raise ValueError('The owner-side normalized artifact lacks exact ordered-row and score proof')
    elif any(value is not None for value in (reservoir_ref, reservoir_pin, reservoir_seal_file, reference)):
        raise ValueError('An independently recomputed reservoir version is accepted only under jiyujia')
    pins = dict(reservoir=reservoir_mount, measured=measured_mount, reservoir_parquet_sha256=artifact_sha,
                reservoir_equivalence=equivalence,
                case_sha256=measured['case_sha256'], fit_ref=FIT_REF,
                fit_seal_sha256=receipt['fit_seal_sha256'], train_ref=receipt['training_input'],
                train_seal_sha256=receipt['input_seal_sha256'], checkpoints=receipt['fit']['outputs'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: globals()[name] for name in ('PREDICTIONS', 'SEAL', 'PROBE', 'RESULT', 'ROWS', 'ION',
                                                     'TOP', 'SLOT', 'BLOCK', 'ARMS', 'POLICY')}
    constants.update({name: getattr(deep, name) for name in ('FIELDS', 'LIMIT', 'CASES', 'SCANS', 'PREP_SEAL', 'PREP_FILE')})
    constants.update({name: getattr(fit, name) for name in ('FIT_SEAL', 'SEED', 'EPOCHS', 'OBJECTIVES',
                                                            'PEAKS', 'BINS', 'BIN_WIDTH', 'WIDTH', 'FINGERPRINT', 'BATCH')})
    constants.update(BLIND_SEAL=blind.SEAL, BLIND_SPECTRA=blind.SPECTRA, PILOT=inventory.PILOT, TRAIN_SEAL_FILE=fit.DATA_SEAL)
    helpers = (blind.checked, blind.file_for, deep.checked_parquet, deep.read_reservoir, deep.case_digest,
               deep.cases_from_row_groups, read_measured, exact_reservoir, fit.binned, prepared_scans)
    mounts = [pins['reservoir'][0], pins['measured'][0]]
    datasets = ()
    if grading:
        constants.update({name: getattr(massbank, name) for name in ('SOURCES', 'BASE_REF', 'BASE_STOCK_PIN',
                                                                     'LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN')})
        constants['CONTROL'] = massbank.frozen_control()
        helpers += (blind.original_slates, deep.identity_key, massbank.label_data, independent.grade_truths,
                    independent.write_csv, paired.compare, score_case, summarize, run_grade)
        mounts.extend((massbank.BASE_REF, massbank.LABEL_REF, prediction_ref))
        slug, outputs = SLUG + '-score', (RESULT, ROWS)
        call = f'run_grade(inputs, out, {pins!r}, {prediction_ref!r}, {prediction_pin!r})'
    else:
        helpers += (deep.require_blind, fit.digest, fit.check_file, deep.identity_key, fit.network, inventory.nature,
                    checkpoint_paths, encode_queries, candidate_orders, run_predict)
        datasets = (FIT_REF,)
        slug, outputs = (SLUG + '-probe', (PROBE,)) if probe else (SLUG, (SEAL, PREDICTIONS))
        call = f'run_predict(inputs, out, {pins!r}, {gpu!r}, probe={probe!r})'
    runtime = '\n\n'.join((
        'import csv,json,os,subprocess,sys\nimport pyarrow.parquet as pq\n'
        'from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import file_digest,sha256\nfrom io import StringIO\nfrom math import fsum,isfinite\n'
        'from pathlib import Path\nfrom time import monotonic\n'
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *(getsource(helper) for helper in helpers), call + '\n',
    ))
    package = deep.package(out, owner, slug, mounts, {**common, 'IMAGE': fit.IMAGE}, runtime, outputs, gpu, datasets)
    return {**package, 'dataset_mounts': [common['WHEEL'] + '/1', *datasets], 'pins': pins}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('probe', 'predict', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--owner', choices=deep.OWNERS, default='qingyu1232')
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--prediction-ref')
    cli.add_argument('--prediction-pin')
    cli.add_argument('--reservoir-ref')
    cli.add_argument('--reservoir-pin')
    cli.add_argument('--reservoir-seal-file', type=Path)
    cli.add_argument('--reference-witness', type=Path)
    cli.add_argument('--reference-witness-pin')
    args = vars(cli.parse_args())
    args['reference'] = rebuild.load_witness(args.pop('reference_witness'), args.pop('reference_witness_pin'))
    print(json.dumps(build(**args)))
