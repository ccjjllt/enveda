"""Blind replay of the published CR1 model on fixed E180121 PubChem candidates."""

import argparse
import csv
from hashlib import sha256
from inspect import getsource
from io import StringIO
import json
from pathlib import Path
from runpy import run_path
import sys
from textwrap import indent


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-cr1-e180121'
ASSET = 'prvsiyan/casmi26-cr1-contrastive-weights/1'
WEIGHTS = 'fb6fe74e36392da8dae0f8488674d971f45dd5d8be400932dc21f48513beed5a'
INFERENCE = '1efc1bb2558ed5913afe0d6c17369cfcd78ca2614e02fedb4cfb5e2e06b3bc92'
ORIGINAL = 'adityaraj0612/casmi26-exp346-sovereign-cr1-apex/1'
ORIGINAL_CELL = 'cf402b0530c0a302ae15af590c68eb5f7690dd1dd9cc9a4ccb2bd841ab805262'
PREDICTIONS = 'cr1_e180121_predictions.json'
SEAL = 'cr1_e180121_seal.json'
RESULT = 'cr1_e180121_result.json'
ROWS = 'cr1_e180121_rows.csv'
ARMS = ('stock', 'native', 'native_hold_head', 'same_formula_rrf', 'wrong_native', 'wrong_same_formula_rrf')
MATCH_DA = 10.0
POLICY = ('Author CR1 mean of normalized spectrum embeddings and published standardized-score reranker. '
          'Use all measured protonated timsTOF scans and the full 25 archived C41 PubChem members. '
          'Native first rank is challenged only by original ranks 2 or 3 at 1.85 standard deviations; '
          'remaining positions use reciprocal rank plus 0.30 times the standard score. '
          'Hold-head arm disables only the first-rank swap. Same-formula RRF uses offset ten and retains '
          'the exact C41 slots of the first archived C34 neutral formula. Wrong-spectra controls swap only '
          'MS2 peak lists from another identity with the same adduct and measured eV multiset, within 10 Da '
          'for every aligned scan, keeping the recipient precursor and polarity unchanged.')


def stock_control():
    reference = HERE.parents[2] / 'data/references/075-cr1-e180121-paired-2026-11-29'
    receipt = json.loads(reference.with_suffix('.json').read_bytes())
    raw = reference.with_suffix('.csv').read_bytes()
    result = receipt['result']
    if (receipt['status'] != 'SCORED' or receipt['grade_status'] != 'COMPLETE'
            or result['status'] != 'scored' or result['cases'] != 121
            or sha256(raw).hexdigest() != result['rows_sha256']):
        raise ValueError('The independently scored C41 control CSV differs from its archive')
    rows = list(csv.DictReader(StringIO(raw.decode())))
    values = {
        row['molecule_id']: (
            int(row['stock']), row['scaffold'], row['scaffold_disjoint'] == 'True',
            int(row['scans']), row['donor'] or None, row['donor_same_scaffold'] == 'True',
        )
        for row in rows
    }
    if (len(rows) != len(values) or len(rows) != 121
            or sum(row[0] > 0 for row in values.values()) != 108
            or sum(row[2] for row in values.values()) != 115
            or sum(row[4] is not None for row in values.values()) != 112):
        raise ValueError('Unexpected independently scored E180121 control roster')
    return values, result['rows_sha256']


def read_scans():
    from math import isfinite
    import pyarrow.parquet as pq

    columns = ('molecule_id', 'spectrum_id', 'adduct', 'ionization_mode', 'precursor_mz', 'instrument_type',
               'collision_energy_orig', 'collision_energy_orig_units', 'collision_energy_ev',
               'ms2_mzs', 'ms2_normalized_intensities')
    rows = pq.read_table(blind_query(), columns=list(columns)).to_pylist()
    groups, energy = defaultdict(list), Counter()
    for row in rows:
        ce = row['collision_energy_ev']
        if (row['adduct'] != ION or row['ionization_mode'].lower() not in ('positive', 'pos', '+')
                or row['instrument_type'] != 'timsTOF' or row['collision_energy_orig_units'] != 'eV'
                or len(ce) != 1 or ce[0] not in ENERGY_COUNTS or float(row['collision_energy_orig']) != ce[0]
                or not isfinite(row['precursor_mz']) or row['precursor_mz'] <= 1.007276466621
                or len(row['ms2_mzs']) < 4 or len(row['ms2_mzs']) != len(row['ms2_normalized_intensities'])):
            raise ValueError('Unexpected anonymous E180121 acquisition')
        energy[ce[0]] += 1
        groups[row['molecule_id']].append(row)
    if (len(rows) != SCANS or len({r['spectrum_id'] for r in rows}) != SCANS or len(groups) != CASES
            or energy != ENERGY_COUNTS):
        raise ValueError('Frozen measured spectra changed')
    return {q: sorted(group, key=lambda r: (r['collision_energy_ev'][0], r['precursor_mz'], r['spectrum_id']))
            for q, group in sorted(groups.items())}


def matching_donors(scans):
    signature = {q: tuple((r['adduct'], r['collision_energy_ev'][0]) for r in group) for q, group in scans.items()}
    donors = {}
    for q, group in scans.items():
        options = []
        for other, candidate in scans.items():
            if other == q or signature[other] != signature[q]:
                continue
            gaps = [abs(x['precursor_mz'] - y['precursor_mz']) for x, y in zip(group, candidate, strict=True)]
            if max(gaps) <= MATCH_DA:
                options.append((max(gaps), sum(gaps) / len(gaps), other))
        if options:
            worst_gap, mean_gap, other = min(options)
            donors[q] = dict(id=other, max_gap_da=worst_gap, mean_gap_da=mean_gap)
    return donors


def native_order(scores, challenge=True):
    import numpy as np

    values = np.asarray(scores, dtype=np.float32)
    finite = np.isfinite(values)
    order = list(range(len(values)))
    if len(values) < 3 or finite.sum() < 2:
        return order, False
    mean = float(values[finite].mean())
    std = float(values[finite].std())
    z = np.where(finite, (values - mean) / max(std, 1e-6), 0.0).tolist()
    best = max((1, 2), key=z.__getitem__)
    flip = challenge and z[best] - z[0] >= 1.85
    if flip:
        order[0], order[best] = order[best], order[0]
        z[0], z[best] = z[best], z[0]
    tail = sorted(range(1, len(order)), key=lambda i: (-(1.0 / (i + 1) + 0.30 * z[i]), i))
    return [order[0]] + [order[i] for i in tail], flip


def same_formula_order(scores, slots):
    native_ranks = {slot: index for index, slot in enumerate(slots, 1)}
    cr1_ranks = {slot: index for index, slot in enumerate(sorted(slots, key=lambda i: (-scores[i], i)), 1)}
    ranking = sorted(slots, key=lambda i: (-(1 / (10 + native_ranks[i]) + 1 / (10 + cr1_ranks[i])), i))
    order = list(range(len(scores)))
    for slot, source in zip(slots, ranking, strict=True):
        order[slot] = source
    return order


def orders(measured, wrong, slots):
    count = len(measured)
    native, flip = native_order(measured)
    wrong_native, wrong_flip = native_order(wrong) if wrong is not None else (list(range(count)), False)
    return (dict(stock=list(range(count)), native=native, native_hold_head=native_order(measured, False)[0],
                 same_formula_rrf=same_formula_order(measured, slots), wrong_native=wrong_native,
                 wrong_same_formula_rrf=(same_formula_order(wrong, slots) if wrong is not None else list(range(count)))),
            flip, wrong_flip)


def predict(out):
    import importlib.util
    from math import isfinite
    from time import monotonic
    import torch
    from rdkit import RDLogger, rdBase

    start = monotonic()
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected metric RDKit')
    torch.set_num_threads(2)
    slug = ASSET.split('/')[1]
    weight, inference = mounted(slug, 'weights.pt'), mounted(slug, 'inference.py')
    if (weight.stat().st_size, digest(weight), digest(inference)) != (17656931, WEIGHTS, INFERENCE):
        raise ValueError('The CR1 author weights or source changed')
    spec = importlib.util.spec_from_file_location('published_cr1', inference)
    library = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(library)
    scorer = library.CR1Scorer(str(weight), device='cpu')
    groups = read_scans()
    donors = matching_donors(groups)
    # Reuse the existing baseline audit, whose inputs include no reference labels.
    representative = {q: min(group, key=lambda r: (abs(r['collision_energy_ev'][0] - 40), r['spectrum_id']))
                      for q, group in groups.items()}
    baseline = first_formula_slots(representative)
    predictions = {}
    for q, group in groups.items():
        case = baseline[q]
        fixed = case['c41']
        measured = scorer.score(group, fixed).tolist()
        donor = donors.get(q)
        wrong = None
        if donor:
            controls = [dict(original, ms2_mzs=other['ms2_mzs'],
                             ms2_normalized_intensities=other['ms2_normalized_intensities'])
                        for original, other in zip(group, groups[donor['id']], strict=True)]
            wrong = scorer.score(controls, fixed).tolist()
        scores = [measured] + ([wrong] if wrong is not None else [])
        if any(len(vector) != BUDGET or not all(map(isfinite, vector)) for vector in scores):
            raise ValueError('Published CR1 did not score every fixed candidate')
        ranks, flip, wrong_flip = orders(measured, wrong, case['positions'])
        predictions[q] = dict(c41=fixed, positions=case['positions'], measured=measured, wrong=wrong, ranks=ranks,
                              energies=[r['collision_energy_ev'][0] for r in group],
                              scans=[r['spectrum_id'] for r in group], donor=donor,
                              native_flip=flip, wrong_flip=wrong_flip)
    pin = emit(out / PREDICTIONS, predictions)
    emit(out / SEAL, dict(status='sealed', source=ORIGINAL, original_cell_sha256=ORIGINAL_CELL,
                         query_sha256=QUERY, c41_sha256=C41, c34_sha256=C34, prediction_sha256=pin,
                         cases=CASES, scans=SCANS, candidate_budget=BUDGET, paired=len(donors), arms=ARMS,
                         live_head_flips=sum(r['native_flip'] for r in predictions.values()),
                         asset=ASSET, weights_sha256=WEIGHTS, inference_sha256=INFERENCE, policy=POLICY,
                         torch=torch.__version__, rdkit=rdBase.rdkitVersion, seconds=monotonic() - start))


def grade(out, prediction, prediction_pin, label_ref, label_pin, label_data):
    import csv
    from math import isclose, isfinite
    from rdkit import RDLogger, rdBase
    from c39_request_cache import identity_function

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected metric fingerprint identity runtime')
    parent = mounted(prediction.split('/')[1], SEAL)
    seal = checked(parent, prediction_pin)
    if (seal['status'], seal['cases'], seal['scans'], seal['query_sha256'], seal['c41_sha256'], seal['c34_sha256'],
            seal['asset'], seal['weights_sha256'], seal['inference_sha256'], tuple(seal['arms']), seal['policy']) != (
            'sealed', CASES, SCANS, QUERY, C41, C34, ASSET, WEIGHTS, INFERENCE, ARMS, POLICY):
        raise ValueError('Wrong blind CR1 execution seal')
    outcomes = checked(parent.with_name(PREDICTIONS), seal['prediction_sha256'])
    label_path = mounted(label_ref.split('/')[1], 'e180121_score_only_labels_seal.json')
    label_seal = checked(label_path, label_pin)
    if (label_seal['status'], label_seal['cases'], label_seal['query_sha256'], label_seal['label_sha256']) != (
            'sealed', CASES, QUERY, label_data):
        raise ValueError('Wrong independently frozen truth')
    labels = checked(label_path.with_name('e180121_score_only_labels.json'), label_data)
    groups = read_scans()
    donors = matching_donors(groups)
    representative = {q: min(group, key=lambda r: (abs(r['collision_energy_ev'][0] - 40), r['spectrum_id']))
                      for q, group in groups.items()}
    baseline = first_formula_slots(representative)
    if not (len(outcomes) == CASES and outcomes.keys() == labels.keys() == baseline.keys()
            and len(donors) == seal['paired'] and all(r['identity_disjoint'] for r in labels.values())):
        raise ValueError('Truth or acquisition roster changed')
    identify = identity_function()
    truth = {q: identify(r['smiles']) for q, r in labels.items()}
    if None in truth.values() or len(set(truth.values())) != CASES:
        raise ValueError('The 121 administered identities are not unique')
    rows = []
    for q, case in sorted(outcomes.items()):
        label = labels[q]
        key, atoms = label['official_identity']
        if truth[q] != (key, tuple(tuple(part) for part in atoms)):
            raise ValueError('Stored label identity differs from the official metric')
        donor = donors.get(q)
        if ((case['c41'], case['positions']) != (baseline[q]['c41'], baseline[q]['positions'])
                or case['donor'] != donor or case['wrong'] is None and donor or case['wrong'] is not None and not donor
                or case['scans'] != [r['spectrum_id'] for r in groups[q]]
                or case['energies'] != [r['collision_energy_ev'][0] for r in groups[q]]):
            raise ValueError('Candidate membership, acquisition order or wrong donor differs')
        scores = [case['measured']] + ([case['wrong']] if donor else [])
        if any(len(vector) != BUDGET or not all(map(isfinite, vector)) for vector in scores):
            raise ValueError('Inconsistent CR1 measured/counterfactual scores')
        ranks, flip, wrong_flip = orders(case['measured'], case['wrong'], case['positions'])
        if (ranks, flip, wrong_flip) != (case['ranks'], case['native_flip'], case['wrong_flip']):
            raise ValueError('Blind native rank transaction did not reproduce')
        identities = [identify(s) for s in case['c41']]
        row = dict(molecule_id=q, scaffold=label['generic_scaffold'] or 'acyclic:' + key,
                   scaffold_disjoint=label['scaffold_disjoint'], scans=len(case['scans']), native_flip=flip,
                   wrong_flip=wrong_flip, donor=donor['id'] if donor else None,
                   donor_max_gap_da=donor['max_gap_da'] if donor else None,
                   donor_same_scaffold=bool(donor and label['generic_scaffold'] and
                                            label['generic_scaffold'] == labels[donor['id']]['generic_scaffold']))
        for arm, order in ranks.items():
            if sorted(order) != list(range(BUDGET)):
                raise ValueError('CR1 changed the fixed candidate members')
            row[arm] = next((rank for rank, slot in enumerate(order, 1) if identities[slot] == truth[q]), 0)
        rows.append(row)
    only_disjoint = [r for r in rows if r['scaffold_disjoint']]
    paired = [r for r in rows if r['donor']]
    paired_disjoint = [r for r in paired if r['scaffold_disjoint'] and not r['donor_same_scaffold']]
    if len(only_disjoint) != 115 or sum(r['native_flip'] for r in rows) != seal['live_head_flips']:
        raise ValueError('Independent strict-pool census or replay head count differs')
    reports = {}
    pairs = (('native', 'wrong_native'), ('same_formula_rrf', 'wrong_same_formula_rrf'))
    for name, group in (('all', rows), ('identity_and_scaffold_disjoint', only_disjoint),
                        ('paired', paired), ('paired_distinct_scaffold', paired_disjoint)):
        if not group:
            reports[name] = dict(cases=0)
            continue
        use_arms = ARMS if name.startswith('paired') else ARMS[:4]
        reports[name] = dict(cases=len(group), metrics={arm: summary(group, arm, 'stock') for arm in use_arms},
                             paired={f'{a}_vs_{b}': summary(group, a, b) for a, b in pairs}
                             if name.startswith('paired') else {})
    stock = reports['all']['metrics']['stock']
    if (not isclose(stock['mrr25'], 0.7615172706081796, abs_tol=1e-12)
            or (stock['cutoffs'][1]['count'], stock['cutoffs'][25]['count']) != (85, 108)):
        raise ValueError('Frozen C41 baseline did not reproduce its independent score')
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    emit(out / RESULT, dict(status='scored', cases=CASES, seal_sha256=prediction_pin, label_sha256=label_pin,
                           prediction_sha256=seal['prediction_sha256'], rows_sha256=digest(table),
                           native_head_flips=seal['live_head_flips'], panels=reports,
                           scope='Archived E180121 C41 PubChem ranking only. Training asset card states competition train only, '
                                 'but exact CR1 training identities are unavailable. Not a leaderboard score.'))


def build(stage, out, prediction=None, pin=None):
    sys.path.insert(0, str(HERE.parent / 'formula_fiddle'))
    import catalog_e180121_pubchem as prior
    from real_trace_build import functions

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    image = run_path(str(HERE.parent / 'marlin/build.py'))['IMAGE']
    deps = [prior.BLIND, prior.BASE]
    datasets = [common['WHEEL'] + '/1']
    payload = common['pack']((HERE.parent / 'virtual_np/c39_request_cache.py').read_bytes())
    constants = ('ASSET', 'WEIGHTS', 'INFERENCE', 'ORIGINAL', 'ORIGINAL_CELL', 'PREDICTIONS', 'SEAL',
                 'RESULT', 'ROWS', 'ARMS', 'MATCH_DA', 'POLICY')
    baseline_constants = ('BASE', 'BLIND', 'CASES', 'ENERGY_COUNTS', 'MANIFEST', 'QUERY', 'SCANS', 'ION',
                          'C34', 'C41', 'BUDGET')
    defs = '\n'.join([*(f'{name}={globals()[name]!r}' for name in constants),
                      *(f'{name}={getattr(prior, name)!r}' for name in baseline_constants)])
    baseline = '\n\n'.join(getsource(getattr(prior, name)) for name in (
        'checked', 'digest', 'emit', 'hill', 'mounted', 'blind_query', 'first_formula_slots'))
    methods = '\n\n'.join(map(getsource, (read_scans, matching_donors, native_order, same_formula_order, orders)))
    if stage == 'predict':
        target = SLUG
        datasets.append(ASSET)
        body = getsource(predict) + '\npredict(out)'
    else:
        if not prediction or not prediction.startswith(f'jiyujia/{SLUG}/') or not pin or len(pin) != 64:
            raise ValueError('Score requires the exact sealed blind prediction version')
        prior_labels = json.loads((HERE.parents[2] / 'data/references/075-e180121-catalog-pool-2026-11-28.json').read_bytes())
        label_ref = prior_labels['scorer']
        label_pin = prior_labels['result']['score_only_label_seal_sha256']
        label_data = prior_labels['label_seal']['label_sha256']
        deps += [prediction, label_ref]
        target = SLUG + '-score'
        summary = functions(HERE / 'npx_head_protection.py', ['summary'])
        body = summary + '\n\n' + getsource(grade) + f'\ngrade(out,{prediction!r},{pin!r},{label_ref!r},{label_pin!r},{label_data!r})'
    header = '''import base64,json,os,re,subprocess,sys,tempfile,zlib
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
'''
    launch = f'''with tempfile.TemporaryDirectory(prefix='cr1-e180121-') as directory:
    tmp=Path(directory)
    blob,pin={payload!r}
    raw=zlib.decompress(base64.b64decode(blob))
    if sha256(raw).hexdigest()!=pin: raise ValueError('Invalid official metric helper')
    (tmp/'c39_request_cache.py').write_bytes(raw)
    sys.path.insert(0,directory)
'''
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], defs, baseline, methods,
                            launch + indent(body, '    ') + '\n'))
    compile(runtime, target, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta = dict(id=f'jiyujia/{target}', title=target, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, docker_image=image,
                competition_sources=[], dataset_sources=datasets, kernel_sources=deps)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), kernel_sources=deps, dataset_sources=datasets)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prediction')
    parser.add_argument('--pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
