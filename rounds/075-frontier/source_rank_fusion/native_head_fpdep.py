"""Test sparse fingerprint dependence on frozen Main head candidates, with isolated roles."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import native_head_c34_logits as capture
import native_head_main_e1_unpaired as e1
from los_e18057_fpnet_cache import ASSETS, BIT_PIN, CHECKPOINTS, N_BITS
from real_trace_build import functions


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
REFS = ROOT / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-native-head-fpdep'
CAPTURE_REF = f'{OWNER}/{capture.SLUG}/{capture.VERSION}'
MAIN_REF = e1.NATIVE_REF
ROLE_SEAL = 'native_head_partition_seal.json'
MAIN_SEAL, MAIN_ROWS = e1.MAIN_SEAL, e1.MAIN_ROWS
LOGIT_SEAL, LOGIT_ARRAY, LOGIT_PAIRS = capture.SEAL, capture.ARRAY, capture.PAIRS
ASSETS_REF = ASSETS + '/9'
STEM = 'native_head_fpdep'
PREDICTIONS = STEM + '_predictions.json'
MODEL = STEM + '_model.json'
SEAL = STEM + '_seal.json'
RESULT = STEM + '_result.json'
ROWS = STEM + '_rows.csv'
HEAD, TAIL, ABSENT = 5, 5, 6
LIBRARY_MAX = .825
FOLDS = 4
THRESHOLDS = (0., .025, .05, .1, .2, .4, 1.)
WIDTHS = {'e1': 9, 'marginal': 10, 'tree': 10}
ARMS = ('stock', 'e1', 'marginal_real', 'tree_real', 'marginal_zero', 'tree_zero', 'marginal_wrong', 'tree_wrong')
BIT_LIMIT, EDGE_LIMIT, MIN_BIT_COUNT = 48, 12, 4
EDGE_MIN, COV_PSEUDOCOUNT, PROB_EPS = .15, 128., .005
POLICY = (
    'Fixed Main membership and eligible top-five exchanges under the existing weak-library and unique-identity guard. '
    'The E1-only source features are shared by both spectral arms. Fit a positive shared marginal slope and '
    'ridge-anchored bit intercepts against true structure fingerprints using real spectra. Rank at most 48 '
    'within-query discriminating bits by fit reliability times candidate variance. Marginal and tree methods '
    'use exactly the same bits. A deterministic maximum-correlation forest with at most 12 edges uses fixed '
    'fit-compound truth and residual covariances, shrunk in sample size and constrained by Frechet bounds. '
    'Score the forest posterior relative to the fit prevalence forest, after conditioning each edge on its '
    'fitted marginal probabilities. The independent comparator drops the edge corrections. Neither is the '
    'authors’ original model. This sparse variant uses only frozen stock rather than the complete formula '
    'universe, and uses a fixed residual covariance estimator instead of the original predicted-property '
    'covariance models. Refit marginal and covariance estimates and swap model in each scaffold fold. '
    'Choose a gain threshold on real fit-fold predictions only, with higher-threshold ties and abstention '
    'when no alternative beats stock. Apply identical real-trained weights and threshold to zero and eligible '
    'wrong-peak views. Missing wrong pairs do not enter paired contrasts.'
)


def read_capture(inputs, native, evidence):
    import numpy as np

    path = checked(mounted(inputs, LOGIT_SEAL, evidence['ref'].split('/')[1]), evidence['pin'])
    seal = json.loads(path.read_bytes())
    source, model = seal['source'], seal['model_source']
    if ((seal['status'], seal['device'], seal['cases'], seal['scans']) != ('sealed', 'cpu', 512, 988)
            or seal['competition_submission'] is not False or seal['labels_exported'] is not False
            or seal['label_mounts'] != [] or seal['rdkit'] != '2026.03.3' or seal['vector_dtype'] != 'float32'
            or seal['vector_shape'] != [512, N_BITS] or source['blind'] != native['blind']
            or source['main'] != {'ref': native['ref'], 'seal_sha256': native['pin'], 'rows_sha256': native['rows_sha256']}
            or source['assets'] != ASSETS_REF or set(seal['artifacts']) != {LOGIT_ARRAY, LOGIT_PAIRS}
            or model != evidence['model_source'] or model['ordered_bits_sha256'] != BIT_PIN
            or model['checkpoints'] != CHECKPOINTS):
        raise ValueError('C34 tensors must be from the exact sealed acquisition and model basis')
    path_npz = checked(path.with_name(LOGIT_ARRAY), seal['artifacts'][LOGIT_ARRAY])
    with np.load(path_npz, allow_pickle=False) as data:
        fields = {'molecule_id', 'real_logits', 'zero_logits', 'wrong_logits', 'wrong_row', 'selected_raw_bits'}
        if set(data.files) != fields:
            raise ValueError('Unexpected C34 tensor keys')
        ids, real, zero, wrong, indices, bits = (data[k] for k in ('molecule_id', 'real_logits', 'zero_logits',
                                                                  'wrong_logits', 'wrong_row', 'selected_raw_bits'))
    ids = ids.tolist()
    if (len(ids) != 512 or ids != sorted(set(ids)) or ids_hash(ids) != native['blind']['roster_sha256']
            or bits.shape != (N_BITS,) or not np.issubdtype(bits.dtype, np.integer) or len(np.unique(bits)) != N_BITS
            or indices.shape != (seal['wrong_pairs'],) or not np.issubdtype(indices.dtype, np.integer)
            or indices.tolist() != sorted(set(indices.tolist())) or np.any(indices < 0) or np.any(indices >= 512)):
        raise ValueError('Fingerprint coordinates or sparse wrong-peak query keys are invalid')
    for matrix, rows in ((real, 512), (zero, 512), (wrong, len(indices))):
        if matrix.shape != (rows, N_BITS) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
            raise ValueError('Invalid native C34 tensor values')
    pairs = json.loads(checked(path.with_name(LOGIT_PAIRS), seal['artifacts'][LOGIT_PAIRS]).read_bytes())
    if ([row['molecule_id'] for row in pairs] != ids
            or [i for i, row in enumerate(pairs) if row['status'] == 'paired'] != indices.tolist()
            or any(pairs[i]['instrument'] != 'Orbitrap' or not 0 <= pairs[i]['max_precursor_ppm'] <= 10.
                   or pairs[i]['donor_molecule_id'] == ids[i] or pairs[i]['donor_molecule_id'] not in ids for i in indices)):
        raise ValueError('The exact wrong-peak proof does not align with its sparse matrix')
    axes = mounted(inputs, 'fp_bits.npy', ASSETS_REF.split('/')[1], 'casmi26-v2-pool')
    if not np.array_equal(bits, np.load(checked(axes, BIT_PIN), allow_pickle=False)):
        raise ValueError('C34 capture columns differ from the independently pinned bit array')
    return ids, real, zero, dict(zip(indices.tolist(), wrong, strict=True)), bits, seal


def fingerprint_encoder(inputs, bits, seal):
    import numpy as np
    from rdkit import RDLogger, rdBase

    source = mounted(inputs, 'chem.py', ASSETS_REF.split('/')[1], 'casmi26-v3-models', 'casmi')
    checked(source, seal['model_source']['runtime_source_sha256']['chem.py'])
    sys.path.insert(0, str(source.parent.parent))
    from casmi import chem

    if (Path(chem.__file__).resolve() != source.resolve() or rdBase.rdkitVersion != '2026.03.3'
            or bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS):
        raise ValueError('Invalid source chemistry or FPNet coordinate layout')
    RDLogger.DisableLog('rdApp.*')

    @lru_cache(maxsize=4096)
    def encode(smiles):
        raw = chem.raw_fingerprint(smiles)
        if raw is None:
            return None
        raw = np.asarray(raw)
        if raw.shape != (chem.FP_RAW_BITS,) or raw.dtype != np.uint8 or np.any(raw > 1):
            raise ValueError('Unexpected native molecular fingerprint encoding')
        return raw[bits]

    return encode


def fit_evidence(real, labels):
    import numpy as np
    from scipy.special import expit, logit

    n = len(labels)
    count = labels.sum(0, dtype=np.int32)
    prior = ((count + 1.) / (n + 2.)).astype(np.float32)
    center = real.mean(0)
    x = (real - center).clip(-15., 15.)
    z = (labels - labels.mean(0)).astype(np.float32)
    supported = (count >= MIN_BIT_COUNT) & (n - count >= MIN_BIT_COUNT)
    denom = np.sqrt(np.square(x).sum(0) * np.square(z).sum(0))
    quality = np.divide((x * z).sum(0), denom, out=np.zeros_like(denom), where=denom > 0).clip(0., 1.)
    reliability = np.where(supported, quality, 0.).astype(np.float32)
    bias = logit(prior)
    xs, ys = x[:, supported], labels[:, supported]
    slope = 1.
    slope_ridge = 8. * max(1, xs.shape[1])
    for _ in range(12):
        p = expit(bias[supported] + slope * xs)
        g = ((p - ys) * xs).sum(dtype=np.float64) + slope_ridge * (slope - 1.)
        h = (p * (1. - p) * np.square(xs)).sum(dtype=np.float64) + slope_ridge
        slope = float(np.clip(slope - g / h, 0., 4.))
    intercept = bias.copy()
    fixed = slope * x
    for _ in range(6):
        p = expit(intercept + fixed)
        g = (p - labels).sum(0) + 4. * (intercept - bias)
        h = (p * (1. - p)).sum(0) + 4.
        intercept -= np.clip(g / h, -2., 2.)
    error = labels - expit(intercept + fixed)
    error -= error.mean(0)
    if not all(np.isfinite(value).all() for value in (center, intercept, prior, reliability, z, error)):
        raise ValueError('Nonfinite fitted evidence model')
    return dict(prior=prior, intercept=intercept, center=center, slope=slope, reliability=reliability,
                truth_residual=z, model_residual=error, examples=n)


def cov_to_corr(cov):
    import numpy as np

    sd = np.sqrt(np.maximum(0., cov.diagonal()))
    denom = np.outer(sd, sd)
    return np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0).clip(-1., 1.)


def forest(members, state):
    import numpy as np

    alt = members.mean(0)
    importance = alt * (1. - alt) * state['reliability']
    possible = np.flatnonzero(importance > 0)
    take = np.lexsort((possible, -importance[possible]))[:BIT_LIMIT]
    bits = possible[take]
    if len(bits) < 2:
        return bits, [], [], []
    n = state['examples']
    truth, residual = (state[key][:, bits] for key in ('truth_residual', 'model_residual'))
    prior_cov, posterior_cov = (x.T @ x / (n - 1) for x in (truth, residual))
    weight = .5 * (np.abs(cov_to_corr(prior_cov)) + np.abs(cov_to_corr(posterior_cov)))
    candidates = sorted(((-float(weight[i, j]), i, j) for i in range(len(bits)) for j in range(i + 1, len(bits))
                         if weight[i, j] >= EDGE_MIN))
    parents = list(range(len(bits)))

    def root(vertex):
        while parents[vertex] != vertex:
            parents[vertex] = parents[parents[vertex]]
            vertex = parents[vertex]
        return vertex

    edges = []
    for _, i, j in candidates:
        a, b = root(i), root(j)
        if a == b:
            continue
        parents[b] = a
        edges.append((i, j))
        if len(edges) == EDGE_LIMIT:
            break
    shrink = n / (n + COV_PSEUDOCOUNT)
    return bits, edges, [shrink * prior_cov[i, j] for i, j in edges], [shrink * posterior_cov[i, j] for i, j in edges]


def edge_log_lift(p, fingerprints, edges, covariances):
    import numpy as np

    if not edges:
        return np.zeros(len(fingerprints))
    left, right = np.asarray(edges).T
    p0, p1 = p[left], p[right]
    lower = np.maximum(-p0 * p1, -(1. - p0) * (1. - p1))
    upper = np.minimum(p0 * (1. - p1), (1. - p0) * p1)
    covariance = np.clip(covariances, .9 * lower, .9 * upper)
    x, y = fingerprints[:, left], fingerprints[:, right]
    product = np.where(x, p0, 1. - p0) * np.where(y, p1, 1. - p1)
    joint = product + np.where(x == y, covariance, -covariance)
    return np.log(joint / product).sum(1)


def spectra_features(case, spectral_views, state):
    import numpy as np
    from scipy.special import expit, logit

    valid = sorted(case['gaps'])
    if len(valid) < 2:
        bits, edges = [], []
        zeros = np.zeros(len(case['source']))
        return {view: (zeros, zeros) for view in spectral_views}, (0, 0)
    fingerprints = case['fingerprints']
    bits, edges, cprior, cpost = forest(fingerprints[valid], state)
    if not len(bits):
        zeros = np.zeros(len(case['source']))
        return {view: (zeros, zeros) for view in spectral_views}, (0, 0)
    flags = fingerprints[:, bits].astype(bool)
    prior = state['prior'][bits].clip(PROB_EPS, 1. - PROB_EPS)
    prior_lift = edge_log_lift(prior, flags, edges, cprior)
    lr0 = logit(prior)
    scale = np.sqrt(len(bits))
    features = {}
    for view, values in spectral_views.items():
        z = (values[bits] - state['center'][bits]).clip(-15., 15.)
        p = expit(state['intercept'][bits] + state['slope'] * z).clip(PROB_EPS, 1. - PROB_EPS)
        independent = flags @ (logit(p) - lr0)
        dependent = independent + edge_log_lift(p, flags, edges, cpost) - prior_lift
        pair = [(x - x[0]) / scale for x in (independent, dependent)]
        for x in pair:
            x[[i for i in range(len(x)) if i not in case['gaps']]] = 0.
        features[view] = tuple(x.clip(-8., 8.) for x in pair)
    return features, (len(bits), len(edges))


def bind_case(row, identify, encode):
    import numpy as np

    case = e1_case(row, identify)
    encodings = [encode(s) for s in case['stock'][:HEAD]]
    available = {i for i, fp in enumerate(encodings) if fp is not None}
    gaps = set(case['gaps']) & available if 0 in available else set()
    zero = np.zeros(N_BITS, dtype=np.uint8)
    values = [zero if fp is None else fp for fp in encodings]
    case['gaps'] = gaps
    case['fingerprints'] = np.stack(values) if values else np.empty((0, N_BITS), dtype=np.uint8)
    return case


def assemble(case, evidence, arm):
    if arm == 'e1':
        return case
    rank = 0 if arm == 'marginal' else 1
    features = [(*values, float(score)) for values, score in zip(case['source'], evidence[rank], strict=True)]
    return dict(case, source=features)


def fit_views(ids, cases, by_id, calibration):
    ready = {}
    for mid in ids:
        features, selected = spectra_features(cases[mid], by_id[mid], calibration)
        ready[mid] = (features, selected)
    return ready


def fitted_rules(train, cases, prepared, targets):
    active = [q for q in train if cases[q]['guard'] == 'weak']
    return {arm: fit_model([(assemble(cases[q], prepared[q][0]['real'], arm), targets[q]) for q in active], width)
            for arm, width in WIDTHS.items()}


def hold_proposals(mid, cases, prepared, models, view):
    evidence = prepared[mid][0][view]
    arms = WIDTHS if view == 'real' else ('marginal', 'tree')
    return {arm: proposal(assemble(cases[mid], evidence, arm), models[arm], WIDTHS[arm]) for arm in arms}


def select_thresholds(out_of_fold, fit_ids, targets):
    from math import fsum

    result = {}
    for arm in WIDTHS:
        grid = []
        for cutoff in THRESHOLDS:
            decisions = [(mid, out_of_fold[mid][arm][0]) for mid in fit_ids
                         if out_of_fold[mid][arm][0] and out_of_fold[mid][arm][1] > cutoff]
            gains = [truth_change(targets[mid], slot) for mid, slot in decisions]
            grid.append(dict(threshold=cutoff, swaps=len(gains), delta_mrr25=fsum(gains) / len(fit_ids),
                             gained_correct_head=sum(g > 0 for g in gains), lost_correct_head=sum(g < 0 for g in gains)))
        result[arm] = dict(best=max(grid, key=lambda row: (row['delta_mrr25'], row['threshold'])), grid=grid)
    return result


def predict(inputs, out, native, evidence, partition):
    import numpy as np

    forbidden = ('native_head_validation_labels.json', 'native_head_training_labels.json')
    if any(any(inputs.rglob(name)) for name in forbidden):
        raise ValueError('Fit role must not mount held or complete labels')
    identify = identity_function()
    labels = role_labels(inputs, partition, 'fit', identify)
    candidates = read_main(inputs, native)
    ids, real, zero, wrong, bits, logit_seal = read_capture(inputs, native, evidence)
    if set(ids) != candidates.keys() or not labels.keys() < candidates.keys():
        raise ValueError('Capture, Main candidates and isolated labels disagree')
    encode = fingerprint_encoder(inputs, bits, logit_seal)
    cases = {mid: bind_case(candidates[mid], identify, encode) for mid in ids}
    fit_ids = sorted(labels)
    index = {mid: i for i, mid in enumerate(ids)}
    truth = {mid: encode(label['truth_smiles']) for mid, label in labels.items()}
    if any(value is None for value in truth.values()):
        raise ValueError('Failed to encode a structurally sealed fit truth')
    targets = {mid: target_index(cases[mid], identify(labels[mid]['truth_smiles'])) for mid in fit_ids}
    by_id = {mid: ({'real': real[i], 'zero': zero[i]} | ({'wrong': wrong[i]} if i in wrong else {}))
             for i, mid in enumerate(ids)}
    groups = sorted({labels[mid]['scaffold_component'] for mid in fit_ids},
                    key=lambda s: (sha256(f'main-aux-v1/{s}'.encode()).hexdigest(), s))
    group_fold = {s: i % FOLDS for i, s in enumerate(groups)}
    held_folds = {mid: group_fold[labels[mid]['scaffold_component']] for mid in fit_ids}
    if set(held_folds.values()) != set(range(FOLDS)):
        raise ValueError('Need all four scaffold folds')

    def fit_on(train):
        x = real[[index[q] for q in train]]
        y = np.stack([truth[q] for q in train])
        return fit_evidence(x, y)

    oof, folds = {}, []
    for fold in range(FOLDS):
        train = [q for q in fit_ids if held_folds[q] != fold]
        hold = [q for q in fit_ids if held_folds[q] == fold]
        calibration = fit_on(train)
        ready = fit_views(fit_ids, cases, by_id, calibration)
        models = fitted_rules(train, cases, ready, targets)
        oof.update({q: hold_proposals(q, cases, ready, models, 'real') for q in hold})
        folds.append(dict(fold=fold, train=len(train), held=len(hold), marginal_slope=calibration['slope']))
    confidence = select_thresholds(oof, fit_ids, targets)
    state = fit_on(fit_ids)
    ready = fit_views(ids, cases, by_id, state)
    fitted = fitted_rules(fit_ids, cases, ready, targets)
    held = {}
    for mid in ids:
        if mid in labels:
            continue
        case = cases[mid]
        views = ready[mid][0]
        candidate_swaps = dict.fromkeys(ARMS, None)
        candidate_swaps['stock'] = 0
        for view in views:
            for arm, (slot, gain) in hold_proposals(mid, cases, ready, fitted, view).items():
                name = arm if arm == 'e1' else f'{arm}_{view}'
                cutoff = confidence[arm]['best']['threshold']
                candidate_swaps[name] = slot if gain > cutoff else 0
        held[mid] = dict(stock=case['stock'], guard=case['guard'], swaps=candidate_swaps,
                         eligible=sorted(i + 1 for i in case['gaps'] if i), bits=ready[mid][1][0],
                         edges=ready[mid][1][1])
    if len(held) != 256 or len(set(held) & set(labels)) or any(not 0 <= p['edges'] <= EDGE_LIMIT for p in held.values()):
        raise ValueError('Fit and validation cases are not exactly disjoint')
    out.mkdir(parents=True, exist_ok=True)
    artifacts = {PREDICTIONS: write_json(out / PREDICTIONS, held),
                 MODEL: write_json(out / MODEL, dict(fitted=fitted, confidence=confidence, folds=folds,
                                                     marginal_slope=state['slope'], covariance_fit_cases=state['examples'],
                                                     reliable_bits=int(np.count_nonzero(state['reliability'])),
                                                     parameter_sha256={k: sha256(state[k].tobytes()).hexdigest()
                                                                       for k in ('prior', 'intercept', 'center', 'reliability')}))}
    write_json(out / SEAL, dict(status='sealed', cases=256, fit_cases=len(fit_ids), no_validation_labels=True,
                               label_mounts=[partition['ref']], competition_submission=False, new_model_requests=0,
                               input_native=native, input_logits=evidence, logit_artifacts=logit_seal['artifacts'],
                               held_ids_sha256=ids_hash(held), wrong_pairs=sum(p['swaps']['tree_wrong'] is not None for p in held.values()),
                               fit_ref=partition['ref'], fit_seal_sha256=partition['seal_sha256'], policy=POLICY,
                               confidence=confidence, artifacts=artifacts))


def score_groups(rows):
    metrics = {arm: summary([r for r in rows if r[arm] is not None], arm, 'stock')
               for arm in ARMS if any(r[arm] is not None for r in rows)}
    for arm, result in metrics.items():
        comparable = [r for r in rows if r[arm] is not None]
        result.update(swaps=sum(bool(r[arm + '_swap']) for r in comparable),
                      gained_correct_head=sum(r[arm] == 1 and r['stock'] != 1 for r in comparable),
                      lost_correct_head=sum(r[arm] != 1 and r['stock'] == 1 for r in comparable))
    matched = [r for r in rows if r['tree_wrong'] is not None]
    contrasts = {name: summary(group, arm, baseline) for name, group, arm, baseline in (
        ('tree_beyond_marginal_real', rows, 'tree_real', 'marginal_real'),
        ('marginal_beyond_e1_real', rows, 'marginal_real', 'e1'),
        ('tree_beyond_e1_real', rows, 'tree_real', 'e1'),
        ('tree_beyond_marginal_zero', rows, 'tree_zero', 'marginal_zero'),
        ('tree_real_vs_zero', rows, 'tree_real', 'tree_zero'),
        ('marginal_real_vs_zero', rows, 'marginal_real', 'marginal_zero'),
        ('tree_real_vs_wrong_matched', matched, 'tree_real', 'tree_wrong'),
        ('marginal_real_vs_wrong_matched', matched, 'marginal_real', 'marginal_wrong'),
        ('tree_beyond_marginal_wrong', matched, 'tree_wrong', 'marginal_wrong'),
    ) if group}
    return dict(queries=len(rows), matched_wrong=len(matched), metrics=metrics, contrasts=contrasts,
                guard=dict(Counter(r['guard'] for r in rows)), queries_with_edges=sum(r['edges'] > 0 for r in rows),
                bits_histogram=dict(Counter(r['bits'] for r in rows)), edges_histogram=dict(Counter(r['edges'] for r in rows)))


def score(inputs, out, prediction, partition):
    forbidden = ('native_head_fit_labels.json', 'native_head_training_labels.json', LOGIT_ARRAY, MAIN_ROWS)
    if any(any(inputs.rglob(name)) for name in forbidden):
        raise ValueError('Independent scoring may mount only sealed predictions and validation labels')
    source = checked(mounted(inputs, SEAL, prediction['ref'].split('/')[1]), prediction['pin'])
    seal = json.loads(source.read_bytes())
    if (seal['status'] != 'sealed' or seal['competition_submission'] is not False or seal['new_model_requests'] != 0
            or (seal['cases'], seal['fit_cases']) != (256, 256) or seal['no_validation_labels'] is not True
            or seal['label_mounts'] != [seal['fit_ref']] or seal['held_ids_sha256'] != partition['seal']['query_ids_sha256']
            or seal['input_native']['blind']['roster_sha256'] != partition['seal']['source_roster_sha256']
            or seal['policy'] != POLICY):
        raise ValueError('Prediction does not bind the exact isolated validation roster')
    predictions = json.loads(checked(source.with_name(PREDICTIONS), seal['artifacts'][PREDICTIONS]).read_bytes())
    identify = identity_function()
    labels = role_labels(inputs, partition, 'validation', identify)
    if predictions.keys() != labels.keys():
        raise ValueError('Missing exact held prediction coverage')
    rows = []
    for mid, label in labels.items():
        row = predictions[mid]
        stock, swaps, slots = row['stock'], row['swaps'], row['eligible']
        if (len(stock) > 25 or len(set(stock)) != len(stock) or set(swaps) != set(ARMS) or swaps['stock'] != 0
                or row['guard'] not in ('weak', 'protected', 'missing') or (slots and row['guard'] != 'weak')
                or slots != sorted(set(slots)) or any(not 2 <= s <= min(HEAD, len(stock)) for s in slots)
                or any((s is None and not arm.endswith('_wrong')) or (s is not None and s != 0 and s not in slots)
                       for arm, s in swaps.items())
                or (swaps['tree_wrong'] is None) != (swaps['marginal_wrong'] is None)
                or not 0 <= row['bits'] <= BIT_LIMIT or not 0 <= row['edges'] <= min(EDGE_LIMIT, max(0, row['bits'] - 1))):
            raise ValueError(f'Invalid candidate-conserving prediction at {mid}')
        keys = list(map(identify, stock))
        if slots and any(keys[s - 1] is None or keys.count(keys[s - 1]) != 1 for s in [1, *slots]):
            raise ValueError(f'Proposed slots are not unique official identities at {mid}')
        target = identify(label['truth_smiles'])
        stock_rank = keys.index(target) + 1 if target in keys else 0
        record = dict(molecule_id=mid, split=label['split'], source=label['source'], scaffold=label['scaffold_component'],
                      guard=row['guard'], bits=row['bits'], edges=row['edges'])
        for arm, slot in swaps.items():
            record[arm] = None if slot is None else slot if slot and stock_rank == 1 else 1 if slot and slot == stock_rank else stock_rank
            record[arm + '_swap'] = slot
        rows.append(record)
    if sum(r['tree_wrong'] is not None for r in rows) != seal['wrong_pairs']:
        raise ValueError('Held matched-wrong count differs')
    cohorts = {'all': rows}
    for field in ('split', 'source'):
        for row in rows:
            cohorts.setdefault(f'{field}/' + row[field], []).append(row)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / ROWS
    with destination.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / RESULT, dict(status='scored', cases=len(rows), competition_submission=False, new_model_requests=0,
                                 predict_ref=prediction['ref'], prediction_seal_sha256=prediction['pin'],
                                 label_ref=partition['ref'], label_seal_sha256=partition['seal_sha256'],
                                 rows_sha256=digest(destination), confidence=seal['confidence'],
                                 groups={g: score_groups(items) for g, items in cohorts.items()}))


def build(out, role, input_ref, input_seal):
    roles = json.loads((REFS / '075-native-head-training-label-split-2026-11-29.json').read_bytes())
    main = json.loads((REFS / '075-native-head-main-listwise-2026-11-29.json').read_bytes())
    features = json.loads((REFS / '075-e180-native-fpnet-features-full-2026-11-28.json').read_bytes())
    is_fit = role == 'predict'
    if (roles['status'] != 'VERIFIED' or main['status'] != 'VERIFIED' or features['status'] != 'SEALED'
            or main['native_ref'] != MAIN_REF or input_ref != (CAPTURE_REF if is_fit else f'{OWNER}/{SLUG}/1')
            or not re.fullmatch('[a-f0-9]{64}', input_seal or '')):
        raise ValueError('Require verified Main roles and exact input version/hash')
    partition = roles['partitions']['fit' if is_fit else 'validation']
    native_seal = main['native_seal']
    native = dict(ref=MAIN_REF, pin=main['native_seal_sha256'], blind=native_seal['blind'],
                  rows_sha256=native_seal['artifacts'][MAIN_ROWS])
    if partition['seal']['source_roster_sha256'] != native['blind']['roster_sha256']:
        raise ValueError('Label partition and immutable Main roster differ')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    pins = dict(ref=input_ref, pin=input_seal)
    mounts = [input_ref, MAIN_REF, partition['ref']] if is_fit else [input_ref, partition['ref']]
    datasets = [ASSETS_REF, common['WHEEL'] + '/1'] if is_fit else [common['WHEEL'] + '/1']
    constants = ('MAIN_SEAL', 'MAIN_ROWS', 'LOGIT_SEAL', 'LOGIT_ARRAY', 'LOGIT_PAIRS', 'ASSETS_REF', 'ROLE_SEAL',
                 'STEM', 'PREDICTIONS', 'MODEL', 'SEAL', 'RESULT', 'ROWS', 'HEAD', 'TAIL', 'ABSENT', 'LIBRARY_MAX',
                 'FOLDS', 'THRESHOLDS', 'WIDTHS', 'ARMS', 'BIT_LIMIT', 'EDGE_LIMIT', 'MIN_BIT_COUNT', 'EDGE_MIN',
                 'COV_PSEUDOCOUNT', 'PROB_EPS', 'POLICY', 'BIT_PIN', 'CHECKPOINTS', 'N_BITS')
    native_helpers = functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked'))
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json'))
    listwise = HERE / 'native_head_listwise.py'
    auxiliary = HERE / 'native_head_main_auxiliary.py'
    portable = HERE / 'native_head_main_portable.py'
    fits = functions(listwise, ('ids_hash', 'role_labels'))
    if is_fit:
        pins['model_source'] = features['result']['model_source']
        parts = (functions(auxiliary, ('reciprocal_rank',)),
                 functions(portable, ('finite', 'library_guard', 'portable_case', 'read_main')),
                 functions(HERE / 'native_head_main_e1_unpaired.py', ('e1_case', 'design')),
                 functions(listwise, ('target_index', 'fit_model')),
                 functions(auxiliary, ('proposal', 'truth_change')))
        fits += '\n\n' + re.sub(r'\bphysics\b', 'feature_count', '\n\n'.join(parts))
        methods = (read_capture, fingerprint_encoder, fit_evidence, cov_to_corr, forest, edge_log_lift,
                   spectra_features, bind_case, assemble, fit_views, fitted_rules, hold_proposals, select_thresholds, predict)
        invocation = f'predict(inputs, out, {native!r}, {pins!r}, {partition!r})'
        outputs = [SEAL, MODEL, PREDICTIONS]
    else:
        fits += '\n\n' + functions(HERE / 'npx_head_protection.py', ('summary',))
        methods = (score_groups, score)
        invocation = f'score(inputs, out, {pins!r}, {partition!r})'
        outputs = [RESULT, ROWS]
    runtime = '\n\n'.join((
        'import csv,json,os,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom pathlib import Path\nfrom hashlib import file_digest,sha256\n'
        'from math import isfinite\nfor k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k]="2"\n'
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants), native_helpers, identity, fits,
        *(getsource(method) for method in methods), invocation + '\n',
    ))
    slug = SLUG if is_fit else SLUG + '-score'
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=datasets, docker_image=common['IMAGE'])
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=meta['id'] + '/1', mounts=mounts, datasets=datasets, outputs=outputs,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(metadata).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('predict', 'score'))
    cli.add_argument('--input-ref', required=True)
    cli.add_argument('--input-seal', required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
