"""Test equal-budget, exact-first-formula supply with the frozen V2 encoder on E18096."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import timstof_np_v2_e18096 as prior
from real_trace_build import functions


SLUG = 'enveda-075-timstof-np-v2-e18096-formula'
STEM = 'timstof_np_v2_e18096_formula'
TAIL_REF = 'jiyujia/enveda-075b-e180-d3-first-formula-recall/1'
PHYSICAL_REF = 'jiyujia/enveda-075b-e180-d3-first-formula-c41/1'
TAIL_NAME = 'e180_fresh_first_formula_added_locked.jsonl'
PHYSICAL_NAME = 'e180_fresh_first_formula_c41_locked.jsonl'
PHYSICAL_SUMMARY = 'e180_fresh_first_formula_c41_summary.json'
TAIL_PIN = '8b094dbc6bcb03116c04efeda7c08c7aeb68f93bda92e0a0bae68d51d9d0247c'
PHYSICAL_PIN = '0d8a5673f5854fca83fc0f40d7dac35c6354395a4dc5a079a0012b4d0d5eb6ff'
PHYSICAL_SUMMARY_PIN = '7aa60fdf45e269f20d726611f7c72e76339deaef0dee9eaa8e77b8993bc8cad3'
OLD_INPUT_PIN = 'ea4374c37e5cb8d996bfca1cad682aadec2647e3420329a7d50416fe9cf507e4'
ARMS = ('control', 'expanded')
PHYSICAL_BASELINES = ('baseline', 'control_protected', 'expanded_protected')
POLICY = ('E18096 historical development panel. Keep original C41 rank 1 and every slot outside the first '
          'C34 formula. Fill the remaining formula slots using the frozen Step B V2 SWA mean cosine over '
          'native measured scans, with original same-formula candidates and one of the two equally sized '
          'archived control or expanded pools. Same-acquisition wrong spectra are controls, and historical '
          'ICEBERG/GLACIER protected results are scored independently. No tuning or competition submission.')


def json_lines(path, pin, key):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Changed archived candidate bytes in {path.name}')
    rows = [json.loads(line) for line in raw.splitlines()]
    index = {row[key]: row for row in rows}
    if len(rows) != 96 or len(index) != 96:
        raise ValueError(f'Expected 96 unique archived queries in {path.name}')
    return index


def payload_sha(value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n'
    return sha256(raw.encode()).hexdigest()


def bind_archives():
    from rdkit.Chem import rdMolDescriptors

    groups, fixed, truth, audit = load_partition(include_provenance=True)
    if (len(truth), sum(map(len, groups.values())), payload_sha(dict(groups=groups, cases=fixed))) != (
            96, 241, OLD_INPUT_PIN):
        raise ValueError('The already verified anonymous E18096 qualification bytes did not reproduce')
    tail_path = mounted(TAIL_REF.split('/')[1], TAIL_NAME)
    physical_path = mounted(PHYSICAL_REF.split('/')[1], PHYSICAL_NAME)
    tails = json_lines(tail_path, TAIL_PIN, 'query_index')
    physical = json_lines(physical_path, PHYSICAL_PIN, 'query')
    reference = checked(physical_path.with_name(PHYSICAL_SUMMARY), PHYSICAL_SUMMARY_PIN)
    if (reference['complete_control'], reference['complete_expanded'], reference['locked_sha256']) != (96, 96, PHYSICAL_PIN):
        raise ValueError('The two historical physical arms are incomplete')
    if set(physical) != {label['source_query'] for label in truth.values()} or set(tails) != {
            row['query_index'] for row in physical.values()}:
        raise ValueError('Private candidate join does not cover the exact E18096 roster')
    identify = identity_function()

    @lru_cache(maxsize=10000)
    def formula(smiles):
        mol = Chem.MolFromSmiles(smiles)
        return hill(rdMolDescriptors.CalcMolFormula(mol)) if mol is not None and Chem.GetFormalCharge(mol) == 0 else None

    cases, physical_orders, budgets = {}, {}, Counter()
    for alias, label in truth.items():
        record = physical[label['source_query']]
        tail = tails[record['query_index']]
        stock = fixed[alias]['c41']
        first_formula = label['first_formula']
        formulas = list(map(formula, stock))
        slots = [i for i, form in enumerate(formulas) if i and form == first_formula]
        fixed_keys = set(map(identify, stock))
        if (len(stock) != 25 or len(fixed_keys) != 25 or None in fixed_keys
                or formulas[0] != first_formula or hill(tail['formula']) != first_formula
                or tail['extra_capacity'] or len(tail['control']) != len(tail['expanded'])):
            raise ValueError('Unmatched equal-budget candidates or nonmatching fixed stock')
        pools = {}
        for arm in ARMS:
            if not record[f'complete_{arm}']:
                raise ValueError('A historical physical arm did not finish')
            choices = tail[arm]
            literals = [r['smiles'] for r in choices]
            keys = list(map(identify, literals))
            if (None in keys or len(set(keys)) != len(literals) or fixed_keys.intersection(keys)
                    or [key[0] for key in keys] != [r['key'] for r in choices]
                    or set(map(formula, literals)) - {first_formula}):
                raise ValueError('An archived added slot is outside the first formula or duplicates another structure')
            budgets[arm] += len(literals)
            pools[arm] = [stock[i] for i in slots] + literals
        cases[alias] = dict(stock=stock, slots=slots, pools=pools)
        physical_orders[alias] = {arm: [r['smiles'] for r in record['ranks'][arm]] for arm in PHYSICAL_BASELINES}
        if physical_orders[alias]['baseline'] != stock:
            raise ValueError('First-formula history has a different original C41 slate')
        for arm in ARMS:
            order = physical_orders[alias][f'{arm}_protected']
            if (len(order) != 25 or len(set(map(identify, order))) != 25
                    or any(x != stock[i] for i, x in enumerate(order) if i not in slots)
                    or any(order[i] not in pools[arm] for i in slots)):
                raise ValueError('Historical protected ranking did not preserve the same allowed members and slots')

    if dict(budgets) != dict(control=2362, expanded=2362):
        raise ValueError('Expected the original equal 2,362 candidate budget in both arms')
    audit.update(added_candidates=dict(budgets), cohorts=len(cases), scans=241,
                 editable_cases=sum(bool(case['slots']) for case in cases.values()),
                 editable_slots=sum(len(case['slots']) for case in cases.values()))
    return dict(groups=groups, cases=cases), truth, physical_orders, reference['all96'], audit


def qualify():
    bundle, _, _, _, audit = bind_archives()
    pin = emit(out / f'{STEM}_inputs.json', bundle)
    report = dict(status='sealed', stage='qualification', cases=96, scans=241, policy=POLICY,
                  qualification_input_sha256=pin, historical_pins=dict(tail=TAIL_PIN, physical=PHYSICAL_PIN),
                  no_labels=True, competition_submission=False, audit=audit)
    emit(out / f'{STEM}_qualify_seal.json', report)
    print(json.dumps(report), flush=True)


def candidate_order(case):
    return list(dict.fromkeys(s for arm in ARMS for s in case['pools'][arm]))


def fill_slots(case, scores):
    candidates = candidate_order(case)
    if len(scores) != len(candidates) or not all(isfinite(score) for score in scores):
        raise ValueError('Frozen V2 scores do not cover all allowed candidates')
    by_smiles = dict(zip(candidates, scores, strict=True))
    orders = {}
    for arm in ARMS:
        result = case['stock'].copy()
        pool = case['pools'][arm]
        ordered = sorted(pool, key=by_smiles.__getitem__, reverse=True)[:len(case['slots'])]
        for dest, value in zip(case['slots'], ordered, strict=True):
            result[dest] = value
        orders[arm] = result
    return orders


def predict(source, pin):
    import torch
    from rdkit import RDLogger, rdBase

    if (rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('e180_fresh_d3_panel.parquet'))
            or any(inputs.rglob(TAIL_NAME)) or any(inputs.rglob(PHYSICAL_NAME))):
        raise ValueError('Use the anonymous qualification release only')
    RDLogger.DisableLog('rdApp.*')
    seal_file = mounted(source.split('/')[1], f'{STEM}_qualify_seal.json')
    parent = checked(seal_file, pin)
    bundle = checked(seal_file.with_name(f'{STEM}_inputs.json'), parent['qualification_input_sha256'])
    groups, cases = bundle['groups'], bundle['cases']
    if (parent['no_labels'], parent['policy'], len(groups), len(cases), sum(map(len, groups.values()))) != (
            True, POLICY, 96, 96, 241) or groups.keys() != cases.keys():
        raise ValueError('Anonymous qualification is outside the original scope')
    model, features, cfg, _ = load_scorer('cpu')
    donors = matching_donors(groups)
    outcomes = {}
    with torch.inference_mode():
        for alias, case in cases.items():
            donorspec = donors.get(alias)
            spectra = {'measured': groups[alias]}
            if donorspec:
                spectra['wrong'] = [dict(recipient, ms2_mzs=donor['ms2_mzs'],
                                         ms2_normalized_intensities=donor['ms2_normalized_intensities'])
                                    for recipient, donor in zip(groups[alias], groups[donorspec['id']], strict=True)]
            smiles = candidate_order(case)
            if smiles and case['slots']:
                fingerprints, valid = features.multifp_batch(smiles)
                if fingerprints.shape != (len(smiles), cfg['fp_bits']) or not valid.all():
                    raise ValueError('V2 does not cover the exact matched candidate pool')
                structures = model.encode_molecules(torch.as_tensor(fingerprints))
            scores = {}
            for arm, scans in spectra.items():
                if not case['slots']:
                    scores[arm] = None
                    continue
                used, tensors = spectrum_tensors(scans, features, cfg['max_peaks'], 'cpu')
                if tensors is None or used != [r['spectrum_id'] for r in scans]:
                    raise ValueError('V2 did not score all qualified scans')
                encoded, _ = model.encode_spectra(*tensors)
                scores[arm] = (encoded @ structures.T).mean(dim=0).cpu().tolist()
            outcomes[alias] = dict(donor=donorspec, scores=scores)
    prediction_sha = emit(out / f'{STEM}_predictions.json', outcomes)
    report = dict(status='sealed', stage='prediction', cases=96, scans=241, donors=len(donors), policy=POLICY,
                  qualification_sha256=parent['qualification_input_sha256'], qualification_seal_sha256=pin,
                  predictions_sha256=prediction_sha, assets=ASSET_PINS, no_labels=True,
                  competition_submission=False)
    emit(out / f'{STEM}_predict_seal.json', report)
    print(json.dumps(report), flush=True)


def grade(source, pin):
    import csv

    file = mounted(source.split('/')[1], f'{STEM}_predict_seal.json')
    witness = checked(file, pin)
    outcomes = checked(file.with_name(f'{STEM}_predictions.json'), witness['predictions_sha256'])
    bundle, truth, physical, historical, audit = bind_archives()
    if (witness['policy'], witness['assets'], witness['no_labels'], witness['qualification_sha256'],
            witness['cases'], witness['scans']) != (POLICY, ASSET_PINS, True, payload_sha(bundle), 96, 241) \
            or outcomes.keys() != truth.keys():
        raise ValueError('Independent grader did not reproduce the anonymous qualification')
    identify = identity_function()
    donors = matching_donors(bundle['groups'])
    rows = []
    for alias, label in truth.items():
        case = bundle['cases'][alias]
        order = dict(physical[alias])
        prediction = outcomes[alias]
        donor = donors.get(alias)
        if prediction['donor'] != donor or set(prediction['scores']) != ({'measured', 'wrong'} if donor else {'measured'}):
            raise ValueError('Acquisition-matched wrong-spectrum assignment changed')
        for signal, scores in prediction['scores'].items():
            if (scores is None) != (not case['slots']):
                raise ValueError('Unexpected V2 abstention')
            ranked = fill_slots(case, scores) if scores is not None else dict.fromkeys(ARMS, case['stock'])
            order.update({f'{signal}_{arm}': vals for arm, vals in ranked.items()})
        true_key = label['identity']
        ranks = {arm: next((pos for pos, s in enumerate(slate, 1) if identify(s) == true_key), 0)
                 for arm, slate in order.items()}
        if ranks['baseline'] != label['expected_rank'] or any((rank == 1) != (ranks['baseline'] == 1) for rank in ranks.values()):
            raise ValueError('Protected rankings changed the original first answer')
        scaffold = label['scaffold']
        distinct_donor = bool(donor and (not scaffold or scaffold != truth[donor['id']]['scaffold']))
        row = dict(molecule_id=alias, scaffold=scaffold or alias, editable=bool(case['slots']),
                   e180121_disjoint=label['prior_scaffold_disjoint'],
                   both_disjoint=label['prior_scaffold_disjoint'] and label['train_scaffold_disjoint'],
                   distinct_donor=distinct_donor, donor_10ppm=bool(distinct_donor and donor['max_gap_ppm'] <= 10),
                   wrong_control=None, wrong_expanded=None)
        row.update(ranks)
        rows.append(row)
    comparisons = [('control_protected', 'baseline'), ('expanded_protected', 'baseline'),
                   ('measured_control', 'baseline'), ('measured_expanded', 'baseline'),
                   ('measured_expanded', 'measured_control'), ('measured_expanded', 'expanded_protected')]
    cohorts = {'all': rows, **{k: [r for r in rows if r[k]] for k in (
        'editable', 'e180121_disjoint', 'both_disjoint', 'distinct_donor', 'donor_10ppm')}}
    reports = {}
    for name, scope in cohorts.items():
        pairs = comparisons
        if name in ('distinct_donor', 'donor_10ppm'):
            pairs += [('measured_control', 'wrong_control'), ('measured_expanded', 'wrong_expanded'),
                      ('wrong_expanded', 'wrong_control')]
        reports[name] = dict(cases=len(scope), comparisons={f'{x}_vs_{y}': summary(scope, x, y)
                                                           for x, y in pairs} if scope else {})
    for baseline in PHYSICAL_BASELINES:
        metric = summary(rows, baseline, 'baseline')
        old = historical[baseline]
        if (abs(metric['mrr25'] - old['mrr25']) > 1e-12
                or (metric['cutoffs'][1]['count'], metric['cutoffs'][25]['count']) != (old['top1'], old['recall25'])):
            raise ValueError('Historical physical-arm MRR and recall did not reproduce')
    csvpath = out / f'{STEM}_rows.csv'
    with csvpath.open('w', newline='') as stream:
        fieldnames = [name for name in rows[0] if name != 'scaffold']
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    report = dict(status='scored', stage='score', cases=96, scans=241, policy=POLICY, blind_ref=source,
                  blind_seal_sha256=pin, rows_sha256=digest(csvpath), history_reproduced=True,
                  qualification=audit, reports=reports, competition_submission=False)
    emit(out / f'{STEM}_result.json', report)
    print(json.dumps(report), flush=True)


def build(output, phase, source=None, pin=None):
    frontier = prior.FRONTIER
    common = run_path(str(frontier / 'virtual_np/build.py'))
    wheel = common['WHEEL'] + '/1'
    private_sources = [prior.PANEL, prior.C41, prior.PRIOR, TAIL_REF, PHYSICAL_REF]
    if phase != 'qualify' and (not re.fullmatch(r'[a-z0-9_-]+/[a-z0-9_-]+/[1-9]\d*', source or '')
                               or not re.fullmatch(r'[0-9a-f]{64}', pin or '')):
        raise ValueError('Prediction and score require a sealed exact prior release')
    header = ('from collections import Counter, defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
              'import json, re, subprocess, sys\nfrom math import isfinite\nfrom pathlib import Path\n'
              'inputs = Path("/kaggle/input")\nout = Path("/kaggle/working")')
    source_constants = ('TAIL_REF', 'PHYSICAL_REF', 'TAIL_NAME', 'PHYSICAL_NAME', 'PHYSICAL_SUMMARY', 'TAIL_PIN',
                        'PHYSICAL_PIN', 'PHYSICAL_SUMMARY_PIN', 'OLD_INPUT_PIN', 'ARMS', 'PHYSICAL_BASELINES',
                        'STEM', 'POLICY')
    constants = {name: globals()[name] for name in source_constants}
    constants.update({name: getattr(prior, name) for name in ('ASSET', 'ASSET_PINS', 'PANEL', 'C41', 'PRIOR',
                                                              'FOLDS', 'COMPACT', 'PINS', 'SCAN_COLUMNS')})
    utility = [functions(frontier / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit', 'hill'))]
    if phase == 'predict':
        mounts, datasets, call = [source, prior.ASSET], [wheel], f'predict({source!r}, {pin!r})'
        utility += list(map(getsource, (prior.load_scorer, prior.spectrum_tensors, prior.matching_donors, candidate_order, predict)))
    else:
        mounts, datasets, call = private_sources, [wheel, prior.FOLDS, prior.COMPACT], 'qualify()'
        utility += ['from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
                    'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT = rdMolStandardize.TautomerEnumerator()',
                    functions(frontier / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                    functions(frontier / 'e180_holdout/select.py', ('generic_mol', 'generic_scaffold', 'describe'))]
        utility += list(map(getsource, (prior.load_partition, json_lines, payload_sha, bind_archives)))
        if phase == 'qualify':
            utility.append(getsource(qualify))
        else:
            mounts.append(source)
            call = f'grade({source!r}, {pin!r})'
            utility.append(functions(Path(__file__).with_name('npx_head_protection.py'), ('summary',)))
            utility += list(map(getsource, (prior.matching_donors, candidate_order, fill_slots, grade)))
    slug = f'{SLUG}-{phase}'
    code = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k} = {v!r}' for k, v in constants.items()),
                        *utility, call)) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=datasets, kernel_sources=mounts,
                docker_image=run_path(str(frontier / 'marlin/build.py'))['IMAGE'])
    output.mkdir(parents=True, exist_ok=False)
    (output / 'run.py').write_text(code)
    (output / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=f"{meta['id']}/1", phase=phase, mounts=mounts, runtime_sha256=sha256(code.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('qualify', 'predict', 'score'), required=True)
    parser.add_argument('--source')
    parser.add_argument('--pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
