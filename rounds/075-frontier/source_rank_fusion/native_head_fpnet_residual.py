"""Test real-minus-zero marginal FPNet evidence on the existing Main holdout."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import native_head_fpdep as prior
from real_trace_build import functions


HERE, REFS = prior.HERE, prior.REFS
OWNER = prior.OWNER
SLUG = 'enveda-075-native-head-fpnet-residual'
CAPTURE_REF, MAIN_REF, ASSETS_REF = prior.CAPTURE_REF, prior.MAIN_REF, prior.ASSETS_REF
ANCHOR_REF = f'{OWNER}/{prior.SLUG}/1'
ANCHOR_SEAL, ANCHOR_MODEL, ANCHOR_PREDICTIONS = prior.SEAL, prior.MODEL, prior.PREDICTIONS
STEM = 'native_head_fpnet_residual'
SEAL = STEM + '_seal.json'
MODEL = STEM + '_model.json'
PREDICTIONS = STEM + '_predictions.json'
RESULT = STEM + '_result.json'
ROWS = STEM + '_rows.csv'
ANCHORS = ('stock', 'e1', 'marginal_real', 'marginal_zero')
ARMS = (*ANCHORS, 'residual', 'residual_zero')
WIDTHS = {'residual': prior.WIDTHS['marginal']}
POLICY = (
    'Exploratory follow-up on the same Main holdout, with no external efficacy claim. Keep the exact archived E1 and '
    'real-trained independent-marginal real/zero swap decisions. Using the same fit-only independent marginal '
    'calibration and candidate-discriminating bits, subtract the clipped zero-view candidate evidence from '
    'the corresponding clipped real-view evidence. Fit an E1-plus-residual classifier and select its cutoff '
    'only on the original fit-only scaffold folds. Apply the identical residual classifier and cutoff to a '
    'zero-minus-zero placebo to distinguish spectral evidence from reweighting the E1 features. Keep the original '
    'weak-library guard and eligible first-five swaps. No new spectral forwards or tree computation.'
)


def archived_anchors(inputs, binding, native, capture, partition):
    slug = binding['ref'].split('/')[1]
    path = checked(mounted(inputs, ANCHOR_SEAL, slug), binding['pin'])
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['competition_submission'] is not False
            or seal['no_validation_labels'] is not True or seal['new_model_requests'] != 0
            or (seal['cases'], seal['fit_cases']) != (256, 256)
            or seal['fit_ref'] != partition['ref'] or seal['fit_seal_sha256'] != partition['seal_sha256']
            or seal['label_mounts'] != [partition['ref']] or seal['input_native'] != native
            or seal['input_logits'] != capture or seal['logit_artifacts'] != binding['logit_artifacts']
            or seal['artifacts'] != binding['artifacts']):
        raise ValueError('Archived anchors were produced with a different panel, calibration scope or inputs')
    scores = json.loads(checked(path.with_name(ANCHOR_PREDICTIONS), seal['artifacts'][ANCHOR_PREDICTIONS]).read_bytes())
    model = json.loads(checked(path.with_name(ANCHOR_MODEL), seal['artifacts'][ANCHOR_MODEL]).read_bytes())
    if len(scores) != 256 or ids_hash(scores) != seal['held_ids_sha256']:
        raise ValueError('Archived anchor decisions do not cover the frozen 256 held cases')
    return scores, model, seal


def residual_feature(case, real, zero, state):
    import numpy as np
    from scipy.special import expit, logit

    slots = sorted(case['gaps'])
    evidence = np.zeros(len(case['source']))
    if len(slots) < 2:
        return evidence, 0
    fingerprints = case['fingerprints']
    # This is the marginal arm's deterministic bit-selection rule, without building its unused tree.
    prevalence = fingerprints[slots].mean(0)
    importance = prevalence * (1. - prevalence) * state['reliability']
    possible = np.flatnonzero(importance > 0.)
    bits = possible[np.lexsort((possible, -importance[possible]))[:BIT_LIMIT]]
    if not len(bits):
        return evidence, 0

    flags = fingerprints[:, bits].astype(bool)
    prior_logit = logit(state['prior'][bits].clip(PROB_EPS, 1. - PROB_EPS))
    scale = np.sqrt(len(bits))
    views = []
    for values in (real, zero):
        z = (values[bits] - state['center'][bits]).clip(-15., 15.)
        p = expit(state['intercept'][bits] + state['slope'] * z).clip(PROB_EPS, 1. - PROB_EPS)
        scores = flags @ (logit(p) - prior_logit)
        scores = (scores - scores[0]) / scale
        scores[[i for i in range(len(scores)) if i not in case['gaps']]] = 0.
        views.append(scores.clip(-8., 8.))
    return views[0] - views[1], len(bits)


def attach(case, evidence):
    return dict(case, source=[(*values, float(score)) for values, score in zip(case['source'], evidence, strict=True)])


def predict(inputs, out, native, capture, anchor, partition):
    import numpy as np

    forbidden = ('native_head_validation_labels.json', 'native_head_training_labels.json', ANCHOR_SCORER_RESULT)
    if any(any(inputs.rglob(name)) for name in forbidden):
        raise ValueError('The residual fit may mount the prior blind decisions and fit labels only')
    identify = identity_function()
    labels = role_labels(inputs, partition, 'fit', identify)
    candidates = read_main(inputs, native)
    ids, real, zero, _, bits, logit_seal = read_capture(inputs, native, capture)
    if set(ids) != candidates.keys() or not labels.keys() < candidates.keys():
        raise ValueError('The archive, capture and labels do not share the frozen roster')
    archived, anchor_model, anchor_seal = archived_anchors(inputs, anchor, native, capture, partition)
    if archived.keys() != candidates.keys() - labels.keys():
        raise ValueError('The previous blind outcomes do not cover the exact holdout')

    encode = fingerprint_encoder(inputs, bits, logit_seal)
    cases = {mid: bind_case(candidates[mid], identify, encode) for mid in ids}
    truth = {mid: encode(label['truth_smiles']) for mid, label in labels.items()}
    if any(value is None for value in truth.values()):
        raise ValueError('A frozen fit structure cannot be encoded')
    fit_ids = sorted(labels)
    targets = {mid: target_index(cases[mid], identify(labels[mid]['truth_smiles'])) for mid in fit_ids}
    positions = {mid: i for i, mid in enumerate(ids)}
    groups = sorted({labels[mid]['scaffold_component'] for mid in fit_ids},
                    key=lambda group: (sha256(f'main-aux-v1/{group}'.encode()).hexdigest(), group))
    group_fold = {group: i % FOLDS for i, group in enumerate(groups)}
    by_fold = {mid: group_fold[labels[mid]['scaffold_component']] for mid in fit_ids}
    if set(by_fold.values()) != set(range(FOLDS)):
        raise ValueError('Expected all four prior scaffold folds')
    width = WIDTHS['residual']

    def calibration(train):
        return fit_evidence(real[[positions[mid] for mid in train]], np.stack([truth[mid] for mid in train]))

    def residual(mid, state):
        i = positions[mid]
        return residual_feature(cases[mid], real[i], zero[i], state)

    def fit_rule(train, state):
        pairs = [(attach(cases[mid], residual(mid, state)[0]), targets[mid])
                 for mid in train if cases[mid]['guard'] == 'weak']
        return fit_model(pairs, width)

    oof, folds = {}, []
    for fold in range(FOLDS):
        train = [mid for mid in fit_ids if by_fold[mid] != fold]
        hold = [mid for mid in fit_ids if by_fold[mid] == fold]
        state = calibration(train)
        model = fit_rule(train, state)
        oof.update({mid: {'residual': proposal(attach(cases[mid], residual(mid, state)[0]), model, width)}
                    for mid in hold})
        folds.append(dict(fold=fold, train=len(train), held=len(hold), marginal_slope=state['slope']))
    if folds != anchor_model['folds']:
        raise ValueError('Previously sealed marginal calibration differs within a scaffold fold')
    confidence = select_thresholds(oof, fit_ids, targets)
    state = calibration(fit_ids)
    parameter_sha = {k: sha256(state[k].tobytes()).hexdigest()
                     for k in ('prior', 'intercept', 'center', 'reliability')}
    if parameter_sha != anchor_model['parameter_sha256'] or state['slope'] != anchor_model['marginal_slope']:
        raise ValueError('Previously sealed marginal calibration differs on the full fit role')
    fitted = fit_rule(fit_ids, state)
    cutoff = confidence['residual']['best']['threshold']
    held = {}
    for mid, previous in archived.items():
        case = cases[mid]
        feature, bit_count = residual(mid, state)
        eligible = sorted(i + 1 for i in case['gaps'] if i)
        if (previous['stock'] != case['stock'] or previous['guard'] != case['guard']
                or previous['eligible'] != eligible or previous['bits'] != bit_count):
            raise ValueError(f'Prior stock, guard or bit support changed at {mid}')
        swaps = {arm: previous['swaps'][arm] for arm in ANCHORS}
        for arm, vector in (('residual', feature), ('residual_zero', np.zeros_like(feature))):
            slot, gain = proposal(attach(case, vector), fitted, width)
            swaps[arm] = slot if gain > cutoff else 0
        if swaps['stock'] != 0 or any(slot and slot not in eligible for slot in swaps.values()):
            raise ValueError(f'A swap is outside the sealed first-five eligibility at {mid}')
        held[mid] = dict(stock=case['stock'], guard=case['guard'], eligible=eligible, bits=bit_count, swaps=swaps)

    out.mkdir(parents=True, exist_ok=True)
    artifacts = {PREDICTIONS: write_json(out / PREDICTIONS, held),
                 MODEL: write_json(out / MODEL, dict(fitted=fitted, confidence=confidence, folds=folds,
                                                     marginal_slope=state['slope'], parameter_sha256=parameter_sha))}
    write_json(out / SEAL, dict(status='sealed', cases=len(held), fit_cases=len(fit_ids), no_validation_labels=True,
                               competition_submission=False, new_model_requests=0, exploratory_same_holdout=True,
                               label_mounts=[partition['ref']], fit_ref=partition['ref'],
                               fit_seal_sha256=partition['seal_sha256'], held_ids_sha256=ids_hash(held),
                               input_native=native, input_logits=capture, logit_artifacts=logit_seal['artifacts'],
                               anchor_ref=anchor['ref'], anchor_seal_sha256=anchor['pin'],
                               anchor_artifact_sha256=anchor['artifacts'][ANCHOR_PREDICTIONS],
                               anchor_swap_agreement={arm: len(held) for arm in ANCHORS},
                               confidence=(anchor_seal['confidence'] | confidence), policy=POLICY, artifacts=artifacts))


def score_groups(rows):
    metrics = {}
    for arm in ARMS:
        metrics[arm] = summary(rows, arm, 'stock')
        metrics[arm].update(swaps=sum(bool(r[arm + '_swap']) for r in rows),
                            gained_correct_head=sum(r[arm] == 1 and r['stock'] != 1 for r in rows),
                            lost_correct_head=sum(r[arm] != 1 and r['stock'] == 1 for r in rows))
    contrasts = {name: summary(rows, arm, base) for name, (arm, base) in {
        'residual_beyond_e1': ('residual', 'e1'),
        'residual_vs_marginal_real': ('residual', 'marginal_real'),
        'residual_vs_marginal_zero': ('residual', 'marginal_zero'),
        'residual_vs_residual_zero': ('residual', 'residual_zero'),
        'residual_zero_vs_e1': ('residual_zero', 'e1'),
        'marginal_real_vs_zero': ('marginal_real', 'marginal_zero'),
    }.items()}
    return dict(queries=len(rows), metrics=metrics, contrasts=contrasts,
                guard=dict(Counter(row['guard'] for row in rows)))


def score(inputs, out, prediction, partition, anchor):
    forbidden = ('native_head_fit_labels.json', 'native_head_training_labels.json', LOGIT_ARRAY, MAIN_ROWS)
    if any(any(inputs.rglob(name)) for name in forbidden):
        raise ValueError('Score role may mount only frozen residual predictions and validation labels')
    source = checked(mounted(inputs, SEAL, prediction['ref'].split('/')[1]), prediction['pin'])
    seal = json.loads(source.read_bytes())
    if (seal['status'] != 'sealed' or (seal['cases'], seal['fit_cases']) != (256, 256)
            or seal['competition_submission'] is not False or seal['new_model_requests'] != 0
            or seal['no_validation_labels'] is not True or seal['exploratory_same_holdout'] is not True
            or seal['label_mounts'] != [seal['fit_ref']] or seal['held_ids_sha256'] != partition['seal']['query_ids_sha256']
            or seal['input_native']['blind']['roster_sha256'] != partition['seal']['source_roster_sha256']
            or seal['policy'] != POLICY or seal['anchor_artifact_sha256'] != anchor['prediction_artifact']
            or seal['anchor_ref'] != anchor['ref'] or seal['anchor_seal_sha256'] != anchor['pin']
            or seal['anchor_swap_agreement'] != dict.fromkeys(ANCHORS, 256)):
        raise ValueError('Residual predictions do not bind the frozen anchors or exact held role')
    predictions = json.loads(checked(source.with_name(PREDICTIONS), seal['artifacts'][PREDICTIONS]).read_bytes())
    identify = identity_function()
    labels = role_labels(inputs, partition, 'validation', identify)
    if predictions.keys() != labels.keys():
        raise ValueError('Incomplete coverage of the sealed validation roster')
    rows = []
    for mid, truth in labels.items():
        row = predictions[mid]
        stock, swaps, slots = row['stock'], row['swaps'], row['eligible']
        if (len(stock) > 25 or len(stock) != len(set(stock)) or slots != sorted(set(slots))
                or row['guard'] not in ('weak', 'protected', 'missing') or (slots and row['guard'] != 'weak')
                or any(not 2 <= slot <= min(HEAD, len(stock)) for slot in slots)
                or set(swaps) != set(ARMS) or swaps['stock'] != 0
                or any(type(slot) is not int or slot != 0 and slot not in slots for slot in swaps.values())):
            raise ValueError(f'Invalid fixed-membership candidate update at {mid}')
        keys = list(map(identify, stock))
        if slots and any(keys[i - 1] is None or keys.count(keys[i - 1]) != 1 for i in [1, *slots]):
            raise ValueError(f'Swaps do not have uniquely identified candidates at {mid}')
        key = identify(truth['truth_smiles'])
        rank = keys.index(key) + 1 if key in keys else 0
        record = dict(molecule_id=mid, split=truth['split'], source=truth['source'],
                      scaffold=truth['scaffold_component'], guard=row['guard'], bits=row['bits'])
        for arm, swap in swaps.items():
            record[arm] = swap if swap and rank == 1 else 1 if swap and rank == swap else rank
            record[arm + '_swap'] = swap
        rows.append(record)
    cohorts = {'all': rows}
    for field in ('split', 'source'):
        for row in rows:
            cohorts.setdefault(f'{field}/{row[field]}', []).append(row)
    groups = {key: score_groups(values) for key, values in cohorts.items()}
    reproduced = {key: {arm: group['metrics'][arm] for arm in ANCHORS} for key, group in groups.items()}
    if json.loads(json.dumps(reproduced)) != anchor['metrics']:
        raise ValueError('Archived E1 and marginal decisions do not independently reproduce their original score')
    out.mkdir(parents=True, exist_ok=True)
    destination = out / ROWS
    with destination.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / RESULT, dict(status='scored', cases=len(rows), competition_submission=False, new_model_requests=0,
                                 exploratory_same_holdout=True, predict_ref=prediction['ref'],
                                 prediction_seal_sha256=prediction['pin'], label_ref=partition['ref'],
                                 label_seal_sha256=partition['seal_sha256'], anchor_result_sha256=anchor['score_pin'],
                                 anchor_metrics_reproduced=True, anchor_swap_agreement=seal['anchor_swap_agreement'],
                                 rows_sha256=digest(destination), confidence=seal['confidence'], groups=groups))


def build(out, role, input_ref, input_seal):
    report = json.loads((REFS / '075-native-head-fpdep-2026-11-29.json').read_bytes())
    capture = json.loads((REFS / '075-native-head-c34-logits-2026-11-29.json').read_bytes())
    roles = json.loads((REFS / '075-native-head-training-label-split-2026-11-29.json').read_bytes())
    is_fit = role == 'predict'
    expected = CAPTURE_REF if is_fit else f'{OWNER}/{SLUG}/1'
    if (input_ref != expected or not re.fullmatch('[a-f0-9]{64}', input_seal or '')
            or report['status'] != 'VERIFIED' or capture['status'] != 'VERIFIED' or roles['status'] != 'VERIFIED'
            or report['capture_ref'] != CAPTURE_REF or report['capture_seal_sha256'] != capture['seal_sha256']
            or (is_fit and input_seal != capture['seal_sha256']) or report['predict_package']['ref'] != ANCHOR_REF
            or report['result']['prediction_seal_sha256'] != report['fit_seal_sha256']
            or sha256((REFS / report['rows']).read_bytes()).hexdigest() != report['result']['rows_sha256']):
        raise ValueError('Require verified frozen capture, fit predictions and previous scoring receipts')
    fit = report['fit']
    binding = dict(ref=ANCHOR_REF, pin=report['fit_seal_sha256'], artifacts=fit['artifacts'],
                   logit_artifacts=fit['logit_artifacts'])
    partition = roles['partitions']['fit' if is_fit else 'validation']
    if (partition['seal']['source_roster_sha256'] != fit['input_native']['blind']['roster_sha256']
            or (not is_fit and partition['seal_sha256'] != report['result']['label_seal_sha256'])):
        raise ValueError('Residual role must use the same original disjoint label partitions')

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    runtime_names = ('MAIN_SEAL', 'MAIN_ROWS', 'LOGIT_SEAL', 'LOGIT_ARRAY', 'LOGIT_PAIRS', 'ASSETS_REF',
                     'ROLE_SEAL', 'HEAD', 'TAIL', 'ABSENT', 'LIBRARY_MAX', 'FOLDS', 'THRESHOLDS',
                     'BIT_LIMIT', 'MIN_BIT_COUNT', 'PROB_EPS', 'BIT_PIN', 'CHECKPOINTS', 'N_BITS')
    runtime = {name: getattr(prior, name) for name in runtime_names}
    runtime.update({name: globals()[name] for name in ('SEAL', 'MODEL', 'PREDICTIONS', 'RESULT', 'ROWS', 'ARMS',
                   'ANCHORS', 'ANCHOR_SEAL', 'ANCHOR_MODEL', 'ANCHOR_PREDICTIONS', 'WIDTHS', 'POLICY')})
    runtime['ANCHOR_SCORER_RESULT'] = prior.RESULT
    helpers = [functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
               functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
               functions(HERE / 'native_head_listwise.py', ('ids_hash', 'role_labels'))]
    datasets = [common['WHEEL'] + '/1']
    if is_fit:
        evidence = fit['input_logits']
        model_helpers = (functions(HERE / 'native_head_main_auxiliary.py', ('reciprocal_rank', 'proposal', 'truth_change')),
                         functions(HERE / 'native_head_main_portable.py', ('finite', 'library_guard', 'portable_case', 'read_main')),
                         functions(HERE / 'native_head_main_e1_unpaired.py', ('e1_case', 'design')),
                         functions(HERE / 'native_head_listwise.py', ('target_index', 'fit_model')))
        helpers += [re.sub(r'\bphysics\b', 'feature_count', '\n\n'.join(model_helpers))]
        helpers += [getsource(fn) for fn in (prior.read_capture, prior.fingerprint_encoder, prior.fit_evidence,
                    prior.bind_case, prior.select_thresholds, archived_anchors, residual_feature, attach, predict)]
        invocation = f'predict(inputs, out, {fit["input_native"]!r}, {evidence!r}, {binding!r}, {partition!r})'
        mounts, datasets = [CAPTURE_REF, MAIN_REF, ANCHOR_REF, partition['ref']], [ASSETS_REF, *datasets]
        outputs, slug = [SEAL, MODEL, PREDICTIONS], SLUG
    else:
        anchor = dict(ref=ANCHOR_REF, pin=binding['pin'], prediction_artifact=binding['artifacts'][ANCHOR_PREDICTIONS],
                      score_pin=report['result_sha256'], metrics={key: {arm: group['metrics'][arm] for arm in ANCHORS}
                      for key, group in report['result']['groups'].items()})
        helpers += [functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(score_groups), getsource(score)]
        invocation = f'score(inputs, out, {dict(ref=input_ref, pin=input_seal)!r}, {partition!r}, {anchor!r})'
        mounts, outputs, slug = [input_ref, partition['ref']], [RESULT, ROWS], SLUG + '-score'
    source = '\n\n'.join((
        'import csv,json,os,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom pathlib import Path\nfrom hashlib import file_digest,sha256\n'
        'from math import isfinite\nfor k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k]="2"\n'
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {value!r}' for name, value in runtime.items()), *helpers, invocation + '\n',
    ))
    compile(source, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=datasets, docker_image=common['IMAGE'])
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=meta['id'] + '/1', mounts=mounts, datasets=datasets, outputs=outputs,
                runtime_sha256=sha256(source.encode()).hexdigest(), metadata_sha256=sha256(metadata).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('predict', 'score'))
    cli.add_argument('--input-ref', required=True)
    cli.add_argument('--input-seal', required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
