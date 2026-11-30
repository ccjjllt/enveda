"""Fit on the exact NP60 and MB110 v4 slates; transfer one head swap to strict CASMI."""

import argparse
import ast
import base64
import csv
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib

import casmi2022_v4_blind_adapter as casmi
from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-casmi2022-v4-listwise-sources'
FIT_PANELS = {'np60': 60, 'mb110': 110}
BRANCHES = ('pc', 'engine2', 'prefusion')
HEAD, BUDGET = 5, 25
FIT_SEAL = 'v4_listwise_source_fit_seal.json'
MODEL = 'v4_listwise_source_model.json'
PREDICTION_SEAL = 'v4_listwise_source_prediction_seal.json'
PREDICTIONS = 'v4_listwise_source_predictions.json'
RESULT = 'v4_listwise_source_result.json'
ROWS = 'v4_listwise_source_rows.csv'
HELD_N = 42
FAMILIES = {'position': 3, 'source': 3 + len(BRANCHES)}
POLICY = ('Exact v4 members only. Fit conditional probabilities on two development panels, including a no-hit outcome. '
          'Use inverse position, top-five membership and at most three nonnegative source-rank coefficients. '
          'Balance related development queries by connected truth identity and generic scaffold. '
          'Choose a single weak-reference top-five transposition using positive expected reciprocal rank. '
          'The complete strict CASMI label partition and its original scoring artifacts are reserved for score.')


def freeze_json(path, data):
    raw = (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def read_bound(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Different frozen input: {path.name}')
    return raw


def mounted(inputs, ref, name):
    slug = ref.split('/')[1]
    path, = {p.resolve() for p in inputs.rglob(name) if slug in p.parts}
    return path


def candidate_table(slate, evidence, protected, identify):
    import numpy as np

    keys = [identify(s) for s in slate]
    if (type(protected) is not bool or not 1 <= len(keys) <= BUDGET
            or len(set(keys)) != len(keys) or None in keys or set(evidence) != set(BRANCHES)):
        raise ValueError('Invalid v4 slate or source schema')
    table = np.zeros((BUDGET + 1, FAMILIES['source']), dtype=np.float64)
    allowed = np.zeros(BUDGET + 1, dtype=bool)
    available = np.zeros(BUDGET, dtype=bool)
    allowed[:len(keys)] = True
    allowed[BUDGET] = True
    for pos in range(len(keys)):
        table[pos, :3] = (1., 1. / (pos + 1), float(pos < HEAD))
    for column, source in enumerate(BRANCHES, 3):
        branch = evidence[source]
        if not isinstance(branch, list) or not all(isinstance(s, str) and s for s in branch):
            raise ValueError(f'Malformed source rank list: {source}')
        ranks = {}
        for pos, candidate in enumerate(branch[:BUDGET], 1):
            identity = identify(candidate)
            if identity is not None:
                ranks.setdefault(identity, pos)
        for pos, key in enumerate(keys):
            if key in ranks:
                table[pos, column] = 1. / ranks[key]
                available[pos] = True
    return dict(slate=slate, keys=keys, table=table, allowed=allowed, available=available, protected=protected)


def component_weights(nodes):
    import numpy as np

    parent = list(range(len(nodes)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, (identity, cores) in enumerate(nodes):
        for token in (('identity', identity), *(('scaffold', core) for core in cores)):
            parent[root(i)] = root(first.setdefault(token, i))
    component = [root(i) for i in range(len(nodes))]
    counts = Counter(component)
    weights = np.array([1. / counts[c] for c in component], dtype=np.float64)
    return weights * len(weights) / weights.sum(), dict(components=len(counts), largest=max(counts.values()))


def fit_family(cases, outcomes, weights, width):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    x = np.stack([c['table'][:, :width] for c in cases])
    mask = np.stack([c['allowed'] for c in cases])
    y = np.asarray(outcomes, dtype=np.int64)
    index = np.arange(len(y))
    if not mask[index, y].all() or not len(y):
        raise ValueError('Fit target lies outside the fixed candidate/MISS option set')

    def objective(w):
        logits = np.where(mask, x @ w, -np.inf)
        normalizer = logsumexp(logits, axis=1)
        diff = np.exp(logits - normalizer[:, None])
        diff[index, y] -= 1.
        loss = (np.dot(weights, normalizer - logits[index, y]) + .5 * np.dot(w, w)) / weights.sum()
        grad = (np.einsum('n,nk,nkd->d', weights, diff, x) + w) / weights.sum()
        return float(loss), grad

    result = minimize(objective, np.zeros(width), jac=True, method='L-BFGS-B',
                      bounds=[(None, None)] + [(0., None)] * (width - 1), options={'maxiter': 500, 'ftol': 1e-12})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f'Rank-only listwise fit did not converge: {result.message}')
    return dict(coefficients=result.x.tolist(), weighted_penalized_nll=float(result.fun), iterations=int(result.nit))


def fit(inputs, out, scratch, pins):
    from io import BytesIO

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog('rdApp.*')
    if any(inputs.rglob(CASMI_LABEL)):
        raise ValueError('A CASMI label artifact is mounted in the development fit')
    identify = identity_function()
    tautomer = rdMolStandardize.TautomerEnumerator()
    joint_path = mounted(inputs, pins['joint_ref'], 'npx_vt_c41_joint_seal.json')
    joint = json.loads(read_bound(joint_path, pins['joint_seal']))
    if (joint['status'] != 'sealed' or joint['cases'] != FIT_PANELS or joint['new_model_requests'] != 0
            or joint['prediction_sha256'] != pins['joint_predictions']):
        raise ValueError('Exact development v4 guards or snapshots changed')
    frozen = json.loads(read_bound(joint_path.with_name('npx_vt_c41_joint_predictions.json'), pins['joint_predictions']))
    np_path = mounted(inputs, pins['np_ref'], 'real_stage_predictions.json')
    original = json.loads(read_bound(np_path, pins['np_predictions']))
    sources = {'np60': {mid: {k: row['slates'][k] for k in BRANCHES} for mid, row in original.items()},
               'mb110': json.loads(read_bound(scratch / 'mb110_sources.json', pins['mb_projection']))}
    controls = json.loads(read_bound(scratch / 'fit_controls.json', pins['fit_controls']))
    cases, outcomes, nodes, census = [], [], [], {}
    for panel, count in FIT_PANELS.items():
        cols = ['molecule_id', 'truth_smiles', 'truth_key']
        labels = pq.read_table(BytesIO(read_bound(scratch / f'{panel}.parquet', pins['labels'][panel])), columns=cols)
        labels = labels.to_pylist()
        ranks, actions = frozen['predictions'][panel], frozen['actions'][panel]
        ids = {row['molecule_id'] for row in labels}
        if len(labels) != count or len(ids) != count or not ids == ranks.keys() == actions.keys() == sources[panel].keys() == controls[panel].keys():
            raise ValueError(f'Exact development roster changed for {panel}')
        by_outcome = census[panel] = Counter()
        for label in labels:
            mid = label['molecule_id']
            protected = actions[mid]['protected']
            slate = ranks[mid]['stock'] if protected else ranks[mid]['joint_unrestricted']
            case = candidate_table(slate, sources[panel][mid], protected, identify)
            identity = identify(label['truth_smiles'])
            if identity is None or identity[0] != label['truth_key']:
                raise ValueError(f'Unexpected development identity for {panel}/{mid}')
            rank = case['keys'].index(identity) + 1 if identity in case['keys'] else 0
            if rank != controls[panel][mid]:
                raise ValueError(f'Previously scored v4 truth rank differs at {panel}/{mid}')
            if protected:
                by_outcome['protected_retained'] += 1
                continue
            mol = Chem.MolFromSmiles(label['truth_smiles'])
            cores = generic_cores(mol) | generic_cores(tautomer.Canonicalize(mol))
            cases.append(case)
            outcomes.append(rank - 1 if rank else BUDGET)
            nodes.append((identity, cores))
            by_outcome['fit'] += 1
            by_outcome['miss' if not rank else 'rank1' if rank == 1 else 'ranks2_to5' if rank <= HEAD else 'ranks6_to25'] += 1
            by_outcome['supported_head_queries'] += bool(case['available'][1:HEAD].any())
    weights, components = component_weights(nodes)
    models = {name: fit_family(cases, outcomes, weights, width) for name, width in FAMILIES.items()}
    out.mkdir(parents=True, exist_ok=True)
    model_pin = freeze_json(out / MODEL, dict(models=models, branches=BRANCHES, policy=POLICY))
    fit_seal = dict(status='sealed', model_sha256=model_pin, policy=POLICY, cases=len(cases), census=census,
                    components=components, pins=pins, casmi_labels_read=False, new_model_requests=0,
                    competition_submission=False)
    freeze_json(out / FIT_SEAL, fit_seal)
    print(json.dumps(dict(census=census, components=components, models=models)), flush=True)


def probabilities_and_swap(case, model, width):
    import numpy as np
    from scipy.special import softmax

    p = softmax(np.where(case['allowed'], case['table'][:, :width] @ model['coefficients'], -np.inf))
    n = len(case['keys'])
    gains = [(float((p[index] - p[0]) * (1. - 1. / (index + 1))), index + 1)
             for index in range(1, min(HEAD, n))]
    gain, position = max(gains, default=(0., 0), key=lambda pair: (pair[0], -pair[1]))
    if case['protected'] or gain <= 0.:
        gain, position = 0., 0
    return dict(probabilities=[float(value) for value in (*p[:n], p[BUDGET])], position=position, expected_delta=gain)


def predict(inputs, out, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    if any(inputs.rglob(CASMI_LABEL)):
        raise ValueError('CASMI labels must be unmounted during blind prediction')
    fitted_path = mounted(inputs, pins['fit_ref'], FIT_SEAL)
    fitted = json.loads(read_bound(fitted_path, pins['fit_seal']))
    if (fitted['status'] != 'sealed' or fitted['policy'] != POLICY or fitted['casmi_labels_read'] is not False
            or fitted['new_model_requests'] != 0 or fitted['competition_submission'] is not False
            or fitted['cases'] != sum(FIT_PANELS.values())):
        raise ValueError('The sealed development fit changed')
    model = json.loads(read_bound(fitted_path.with_name(MODEL), fitted['model_sha256']))
    if model['branches'] != list(BRANCHES) or model['policy'] != POLICY or set(model['models']) != set(FAMILIES):
        raise ValueError('Different source model schema')
    parent_path = mounted(inputs, pins['parent_ref'], CASMI_SEAL)
    parent = json.loads(read_bound(parent_path, pins['parent_seal']))
    blind = json.loads(read_bound(parent_path.with_name(CASMI_ORDERS), parent['hashes'][CASMI_ORDERS]))
    archive = json.loads(read_bound(parent_path.with_name('e004_candidate_inputs.json'), pins['e004']))
    if (parent['cases'] != CASMI_N or parent['no_labels'] is not True or parent['competition_submission'] is not False
            or parent['roster_sha256'] != ROSTER or len(blind) != CASMI_N
            or sha256(''.join(f'{mid}\n' for mid in blind).encode()).hexdigest() != ROSTER
            or any(archive[key].keys() != blind.keys() for key in ('pubchem', 'engine2', 'prefusion'))):
        raise ValueError('Different frozen CASMI roster, candidate archive or guard')
    identify = identity_function()
    predictions, coverage = {}, Counter()
    for mid, row in blind.items():
        evidence = dict(pc=archive['pubchem'][mid]['pc'], engine2=archive['engine2'][mid]['smiles'],
                        prefusion=archive['prefusion'][mid])
        if type(row['guarded']) is not bool:
            raise ValueError(f'Unknown measured-reference protection at {mid}')
        case = candidate_table(row['v4'], evidence, not row['guarded'], identify)
        call = {name: probabilities_and_swap(case, model['models'][name], width) for name, width in FAMILIES.items()}
        predictions[mid] = dict(v4=case['slate'], protected=case['protected'], arms=call,
                                head_candidates_with_source=int(case['available'][1:HEAD].sum()))
        coverage['protected'] += case['protected']
        coverage['weak_queries_with_source_challenger'] += row['guarded'] and bool(case['available'][1:HEAD].any())
        for name, choice in call.items():
            coverage[f'{name}_swaps'] += bool(choice['position'])
    if CASMI_N - coverage['protected'] != parent['actions']['guarded']:
        raise ValueError('Same-run CASMI protection count changed')
    out.mkdir(parents=True, exist_ok=True)
    pin = freeze_json(out / PREDICTIONS, predictions)
    freeze_json(out / PREDICTION_SEAL, dict(status='sealed', cases=CASMI_N, predictions_sha256=pin, coverage=coverage,
                                            pins=pins, policy=POLICY, casmi_labels_read=False, new_model_requests=0,
                                            competition_submission=False))
    print(json.dumps(coverage), flush=True)


def score(inputs, out, pins):
    from io import StringIO
    from math import fsum, isfinite, log

    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    p = mounted(inputs, pins['predict_ref'], PREDICTION_SEAL)
    sealed = json.loads(read_bound(p, pins['predict_seal']))
    predictions = json.loads(read_bound(p.with_name(PREDICTIONS), sealed['predictions_sha256']))
    if (sealed['status'] != 'sealed' or sealed['cases'] != CASMI_N or len(predictions) != CASMI_N
            or sealed['casmi_labels_read'] is not False or sealed['competition_submission'] is not False
            or sealed['new_model_requests'] != 0 or sealed['policy'] != POLICY
            or sealed['pins']['parent_seal'] != pins['parent_seal']):
        raise ValueError('Unrecognized label-free candidate decisions')
    exposure_path = mounted(inputs, pins['exposure_ref'], CASMI_EXPOSURE)
    exposure = json.loads(read_bound(exposure_path, pins['exposure_seal']))
    eligible = exposure['eligible_ids']
    if (exposure['status'] != 'AUDITED' or exposure['blind_roster_sha256'] != ROSTER
            or exposure['case_counts_by_first_exclusion']['eligible'] != HELD_N
            or eligible['sha256'] != pins['eligible_ids']):
        raise ValueError('The strict CASMI exposure roster changed')
    held = json.loads(read_bound(exposure_path.with_name(eligible['file']), eligible['sha256']))
    label_path = mounted(inputs, pins['label_ref'], CASMI_LABEL_MANIFEST)
    manifest = json.loads(read_bound(label_path, LABEL_MANIFEST_PIN))
    if (manifest['status'] != 'sealed' or manifest['mode'] != 'labels' or manifest['labels_exported'] is not True
            or manifest['cohort_roster_sha256'] != ROSTER or exposure['assets']['labels'] != {
                'ref': pins['label_ref'], 'manifest_sha256': LABEL_MANIFEST_PIN}
            or manifest['outputs'][CASMI_LABEL]['sha256'] != LABEL_PIN):
        raise ValueError('The separately mounted answer manifest changed')
    labels = list(csv.DictReader(StringIO(read_bound(label_path.with_name(CASMI_LABEL), LABEL_PIN).decode())))
    prior_path = mounted(inputs, pins['baseline_ref'], CASMI_RESULT)
    prior = json.loads(read_bound(prior_path, pins['baseline_result']))
    baseline = {r['molecule_id']: int(r['v4']) for r in csv.DictReader(StringIO(
        read_bound(prior_path.with_name(CASMI_RANKS), prior['ranks_sha256']).decode()))}
    if (len(held) != HELD_N or len(set(held)) != HELD_N or set(held) != baseline.keys()
            or prior['prediction_seal_sha256'] != pins['parent_seal'] or prior['eligible_ids_sha256'] != eligible['sha256']
            or [r['molecule_id'] for r in labels] != list(predictions)):
        raise ValueError('The same original 42-score rows and label roster are required')
    held = set(held)
    identify = identity_function()
    rows, seen = [], set()
    for label in labels:
        mid = label['molecule_id']
        if mid not in held:
            continue
        item = predictions[mid]
        keys = [identify(s) for s in item['v4']]
        truth = identify(label['truth_smiles'])
        if (truth is None or truth in seen or None in keys or not 1 <= len(keys) == len(set(keys)) <= BUDGET
                or set(item['arms']) != set(FAMILIES) or type(item['protected']) is not bool):
            raise ValueError(f'Invalid held query or sealed official slate at {mid}')
        seen.add(truth)
        stock_rank = keys.index(truth) + 1 if truth in keys else 0
        if stock_rank != baseline[mid]:
            raise ValueError(f'Original v4 rank mismatch at {mid}')
        scaffold = min(generic_cores(Chem.MolFromSmiles(label['truth_smiles'])), default='__acyclic__')
        row = dict(molecule_id=mid, scaffold=scaffold, protected=item['protected'], stock=stock_rank,
                   head_candidates_with_source=item['head_candidates_with_source'])
        for name, arm in item['arms'].items():
            probabilities = arm['probabilities']
            slot, gain = arm['position'], arm['expected_delta']
            if (len(probabilities) != len(keys) + 1 or any(not isfinite(v) or not 0 <= v <= 1 for v in probabilities)
                    or abs(fsum(probabilities) - 1.) > 1e-9 or type(slot) is not int
                    or (slot and (not 2 <= slot <= min(HEAD, len(keys)) or item['protected']))
                    or (slot != 0) != (gain > 0.) or (slot and abs(gain - (probabilities[slot - 1] - probabilities[0]) * (1. - 1. / slot)) > 1e-10)):
                raise ValueError(f'Invalid guarded probability/transposition at {mid}/{name}')
            rank = slot if slot and stock_rank == 1 else 1 if slot and stock_rank == slot else stock_rank
            target = probabilities[stock_rank - 1 if stock_rank else -1]
            row.update({name: rank, f'{name}_slot': slot, f'{name}_nll': -log(max(target, 1e-15)),
                        f'{name}_delta_rr': (1. / rank if rank else 0.) - (1. / stock_rank if stock_rank else 0.),
                        f'{name}_expected_gain': gain, f'{name}_miss_brier': (probabilities[-1] - (stock_rank == 0)) ** 2})
        rows.append(row)
    cohorts = {'all': rows, 'weak': [r for r in rows if not r['protected']], 'protected': [r for r in rows if r['protected']]}
    result = {}
    for cohort, selected in cohorts.items():
        if not selected:
            result[cohort] = dict(cases=0)
            continue
        n = len(selected)
        metrics = {name: dict(mrr25=fsum(1. / row[name] for row in selected if row[name]) / n,
                              top1=sum(row[name] == 1 for row in selected), top5=sum(0 < row[name] <= HEAD for row in selected),
                              top25=sum(row[name] > 0 for row in selected)) for name in ('stock', *FAMILIES)}
        for name in FAMILIES:
            metrics[name].update(swaps=sum(bool(row[f'{name}_slot']) for row in selected),
                                 new_first=sum(row[name] == 1 and row['stock'] != 1 for row in selected),
                                 lost_first=sum(row[name] != 1 and row['stock'] == 1 for row in selected),
                                 mean_nll=fsum(row[f'{name}_nll'] for row in selected) / n,
                                 miss_brier=fsum(row[f'{name}_miss_brier'] for row in selected) / n,
                                 delta_mrr25=fsum(row[f'{name}_delta_rr'] for row in selected) / n,
                                 paired_scaffold=paired_scaffold_interval(selected, name))
        result[cohort] = dict(cases=n, current_head_rescues_available=sum(2 <= row['stock'] <= HEAD for row in selected),
                              head_source_coverage=sum(bool(row['head_candidates_with_source']) for row in selected),
                              metrics=metrics)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ROWS
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    freeze_json(out / RESULT, dict(status='scored', cases=HELD_N, input_cases=CASMI_N, prediction_coverage=sealed['coverage'],
                                  rows_sha256=sha256(path.read_bytes()).hexdigest(), pins=pins, policy=POLICY, cohorts=result,
                                  competition_submission=False, new_model_requests=0))
    print(json.dumps(result['all']), flush=True)


def local_receipt(stem, date):
    return json.loads((REFERENCES / f'075-{stem}-{date}.json').read_bytes())


def fit_artifacts(mb_trace, np_scorer, joint):
    controls = {p: {} for p in FIT_PANELS}
    raw = read_bound(REFERENCES / '075-npx-vt-c41-joint-2026-11-28.csv', joint['result']['rows_sha256'])
    for row in csv.DictReader(raw.decode().splitlines()):
        controls[row['panel']][row['molecule_id']] = int(row['joint_unrestricted'])
    if {p: len(ids) for p, ids in controls.items()} != FIT_PANELS:
        raise ValueError('Published v4 development grade is incomplete')
    scorer = ast.parse(np_scorer.read_text()).body[-1]
    carrier = ast.literal_eval(scorer.body[1].iter.func.value)['labels.parquet']
    labels = {p: CFG[p][1] for p in FIT_PANELS}
    sources = local_receipt('mb110-real-stage-replay', '2026-11-28')['result']['blind']
    archived = json.loads(read_bound(mb_trace, sources['prediction_sha256']))
    branches = {mid: {k: item['slates'][k] for k in BRANCHES} for mid, item in archived.items()}
    encode = lambda value: json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    embeds = {'mb110_sources.json': encode(branches), 'fit_controls.json': encode(controls),
              'np60.parquet': zlib.decompress(base64.b64decode(carrier[0])), 'mb110.parquet': CFG['mb110'][2].read_bytes()}
    if any(sha256(embeds[f'{p}.parquet']).hexdigest() != pin for p, pin in labels.items()):
        raise ValueError('The exact paired development label bytes changed')
    if len(branches) != FIT_PANELS['mb110'] or sources['prediction_sha256'] != joint['prediction_seal']['source_pins']['mb110']['source_trace_sha256']:
        raise ValueError('MB110 branch evidence must come from the exact original v4 input')
    return embeds, labels, sources['prediction_sha256']


def build(stage, out, mb_trace=None, np_scorer=None, fit_ref=None, fit_seal=None, predict_ref=None, predict_seal=None):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('FIT_PANELS', 'BRANCHES', 'HEAD', 'BUDGET', 'FIT_SEAL', 'MODEL', 'PREDICTION_SEAL',
                                          'PREDICTIONS', 'RESULT', 'ROWS', 'HELD_N', 'FAMILIES', 'POLICY')}
    constants.update(CASMI_LABEL=casmi.LABEL_FILE, CASMI_LABEL_MANIFEST=casmi.LABEL_MANIFEST,
                     LABEL_MANIFEST_PIN=casmi.LABEL_MANIFEST_PIN, LABEL_PIN=casmi.LABEL_PIN, CASMI_N=casmi.CASES,
                     CASMI_SEAL=casmi.BLIND_SEAL, CASMI_ORDERS=casmi.PREDICTIONS, ROSTER=casmi.ROSTER_PIN,
                     CASMI_EXPOSURE=casmi.EXPOSURE_FILE, CASMI_RESULT=casmi.SCORE_FILE, CASMI_RANKS=casmi.RANKS_FILE)
    kwargs, embedded = {}, {}
    helpers = [freeze_json, read_bound, mounted]
    extras = [functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))]
    cas = local_receipt('casmi2022-v4-missing-ce', '2026-11-29')
    if stage == 'fit':
        joint = local_receipt('npx-vt-c41-joint', '2026-11-28')
        np_trace = local_receipt('np60-real-stage-replay', '2026-11-28')
        if joint['status'] != 'SCORED' or np_trace['status'] != 'SCORED' or not mb_trace or not np_scorer:
            raise ValueError('Need exact full development v4 and branch archives')
        embedded, labels, mb_raw = fit_artifacts(mb_trace, np_scorer, joint)
        kwargs = dict(joint_ref=joint['predict'], joint_seal=joint['prediction_seal_sha256'],
                      joint_predictions=joint['prediction_seal']['prediction_sha256'], np_ref=np_trace['ref'],
                      np_predictions=np_trace['result']['blind']['prediction_sha256'], labels=labels, mb_source_sha256=mb_raw,
                      mb_projection=sha256(embedded['mb110_sources.json']).hexdigest(),
                      fit_controls=sha256(embedded['fit_controls.json']).hexdigest())
        mounts = [kwargs['joint_ref'], kwargs['np_ref']]
        extras.append(functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)))
        helpers += [candidate_table, component_weights, fit_family, fit]
        outputs, slug = [FIT_SEAL, MODEL], SLUG + '-fit'
    elif stage == 'predict':
        archive = local_receipt('casmi2022-v4-engine1-cpu-archive', '2026-11-29')
        if (not fit_ref or not fit_ref.startswith(f'{OWNER}/{SLUG}-fit/') or not fit_seal or len(fit_seal) != 64
                or cas['status'] != 'VERIFIED' or archive['status'] != 'VERIFIED'
                or archive['audit']['parent_seal_sha256'] != cas['prediction_seal_sha256']):
            raise ValueError('Need compatible CASMI parent/e004 and exact completed development fit')
        kwargs = dict(fit_ref=fit_ref, fit_seal=fit_seal, parent_ref=cas['predict_ref'], parent_seal=cas['prediction_seal_sha256'],
                      e004=archive['audit']['e004_sha256'])
        mounts = [fit_ref, kwargs['parent_ref']]
        helpers += [candidate_table, probabilities_and_swap, predict]
        outputs, slug = [PREDICTION_SEAL, PREDICTIONS], SLUG + '-predict'
    else:
        exposure = local_receipt('casmi2022-holdout-exposure', '2026-11-29')
        if (not predict_ref or not predict_ref.startswith(f'{OWNER}/{SLUG}-predict/') or not predict_seal or len(predict_seal) != 64
                or cas['status'] != 'VERIFIED' or exposure['status'] != 'VERIFIED'
                or exposure['ref'] != cas['exposure_ref'] or exposure['result_sha256'] != cas['result']['exposure_sha256']
                or exposure['result']['eligible_ids']['sha256'] != cas['result']['eligible_ids_sha256']):
            raise ValueError('Need exact anonymous predictions and the independently audited CASMI score roles')
        kwargs = dict(predict_ref=predict_ref, predict_seal=predict_seal, parent_seal=cas['prediction_seal_sha256'],
                      exposure_ref=exposure['ref'], exposure_seal=exposure['result_sha256'], label_ref=casmi.LABEL_REF,
                      eligible_ids=exposure['result']['eligible_ids']['sha256'], baseline_ref=cas['grade_ref'],
                      baseline_result=cas['result_sha256'])
        mounts = [predict_ref, kwargs['exposure_ref'], kwargs['label_ref'], kwargs['baseline_ref']]
        extras.extend((functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
                       functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ('paired_scaffold_interval',))))
        helpers += [score]
        outputs, slug = [RESULT, ROWS], SLUG + '-score'
    runtime = '\n\n'.join((
        'import base64, csv, json, random, subprocess, sys, tempfile, zlib\nfrom collections import Counter, defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n'
        'inputs = Path("/kaggle/input"); out=Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{key} = {value!r}' for key, value in constants.items()), *extras, *(getsource(helper) for helper in helpers),
    ))
    if embedded:
        compressed = {name: common['pack'](raw) for name, raw in embedded.items()}
        runtime += (f'\nwith tempfile.TemporaryDirectory(prefix="v4-listwise-source-fit-") as d:\n    scratch = Path(d)\n'
                    f'    for name, (payload, pin) in {compressed!r}.items():\n'
                    '        raw = zlib.decompress(base64.b64decode(payload))\n'
                    '        if sha256(raw).hexdigest() != pin: raise ValueError(name)\n'
                    f'        (scratch / name).write_bytes(raw)\n    fit(inputs, out, scratch, {kwargs!r})\n')
    else:
        runtime += f'\n{stage}(inputs, out, {kwargs!r})\n'
    compile(runtime, slug, 'exec')
    if len(runtime.encode()) >= 1_000_000:
        raise ValueError('Kaggle runtime exceeds 1 MB')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script', is_private=True,
                    enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                    dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=metadata['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest(),
                mounts=mounts, outputs=outputs, pins=kwargs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'predict', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    for name in ('mb-trace', 'np-scorer'):
        parser.add_argument('--' + name, type=Path)
    for name in ('fit-ref', 'fit-seal', 'predict-ref', 'predict-seal'):
        parser.add_argument('--' + name)
    print(json.dumps(build(**vars(parser.parse_args()))))
