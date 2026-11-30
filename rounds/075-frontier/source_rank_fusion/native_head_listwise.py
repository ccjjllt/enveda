"""Fit a candidate-conserving head calibrator on the sealed native cohort."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFS = ROOT / 'data/references'
ROLE_SEAL = 'native_head_partition_seal.json'
PREDICTIONS = 'native_head_listwise_predictions.json'
MODEL = 'native_head_listwise_model.json'
SEAL = 'native_head_listwise_seal.json'
RESULT = 'native_head_listwise_result.json'
ROWS = 'native_head_listwise_rows.csv'
ARMS = ('stock', 'dual_margin', 'rank_fit', 'listwise', 'listwise_same_formula')
LANES = ('ice', 'gl')
HEAD = 5
TAIL, ABSENT = 5, 6
MIN_DUAL_MARGIN = .05
POLICY = (
    'Frozen top-five alternatives plus an unchanged tail class and an absent-from-shortlist class. '
    'Fit candidate-rank-only and rank-plus-paired-physics logits independently with fixed ridge. '
    'Select at most one original challenger by positive estimated reciprocal-rank gain. Exact '
    'same-request finite ICEBERG and GLACIER scores and unique identities for the pair are required. '
    'The dual control selects by minimum paired margin, each normalized by the common p90-p10 span.'
)
SOURCES = {
    'c34': ('enveda-075-native-head-c34-c41', 'native_head_c34_c41', 'native_head_c41_native', 'c41', 'release'),
    'main': ('enveda-075-native-head-main-c41', 'native_head_main_c41', 'native_head_main_c41_native', 'main', 'blind'),
}


def finite(value):
    return type(value) in (float, int) and isfinite(value)


def ids_hash(ids):
    return sha256(''.join(mid + '\n' for mid in ids).encode()).hexdigest()


def role_labels(inputs, item, role, identify):
    path = checked(mounted(inputs, ROLE_SEAL, item['ref'].split('/')[1]), item['seal_sha256'])
    seal = json.loads(path.read_bytes())
    name = f'native_head_{role}_labels.json'
    if (seal != item['seal'] or seal['status'] != 'sealed' or seal['scope'] != role
            or seal['cases'] != 256 or set(seal['outputs']) != {name}):
        raise ValueError(f'Unexpected sealed {role} label partition')
    source = checked(path.with_name(name), seal['outputs'][name]['sha256'])
    records = json.loads(source.read_bytes())
    ids = [row['molecule_id'] for row in records]
    if len(ids) != 256 or ids != sorted(set(ids)) or ids_hash(ids) != seal['query_ids_sha256']:
        raise ValueError(f'Invalid {role} query partition')
    for row in records:
        key = identify(row['truth_smiles'])
        if ((row['split'] == 'fit') != (role == 'fit') or key is None
                or json.loads(json.dumps(key)) != row['official_identity']):
            raise ValueError(f'Invalid independent {role} identity at {row["molecule_id"]}')
    return {row['molecule_id']: row for row in records}


def read_native(inputs, config):
    path = checked(mounted(inputs, config['stem'] + '_seal.json', config['ref'].split('/')[1]), config['pin'])
    seal = json.loads(path.read_bytes())
    blind = config['blind']
    custody = seal[config['custody']]
    if (seal['status'] != 'sealed' or (seal['cases'], seal['scans']) != (512, 988)
            or seal['labels_exported'] is not False or seal['label_mounts'] != []
            or seal['competition_submission'] is not False
            or custody['blind_ref' if config['custody'] == 'release' else 'ref'] != blind['ref']
            or custody['blind_seal_sha256' if config['custody'] == 'release' else 'seal_sha256'] != blind['pin']
            or any(custody[key] != blind[key] for key in ('scans_sha256', 'roster_sha256', 'query_sha256'))):
        raise ValueError('Native scores are not bound to the exact isolated roster')

    def artifact(name):
        return checked(path.parent / name, seal['artifacts'][name])

    rows = json.loads(artifact(config['stem'] + '_rows.json').read_bytes())
    if len(rows) != 512 or ids_hash(sorted(rows)) != blind['roster_sha256']:
        raise ValueError('Native candidate rows do not exhaust the blind roster')
    requests, outputs = [], {}
    for model in LANES:
        base = f'{config["native_dir"]}/{model}'
        requests.append(artifact(base + '_in.json').read_bytes())
        outputs[model] = json.loads(artifact(base + '_out.json').read_bytes())
    if requests[0] != requests[1]:
        raise ValueError('The physical models did not receive the same exact measured input')
    wire = json.loads(requests[0])
    by_mid = {str(row['mid']): row for row in wire}
    if (len(by_mid) != len(wire) or not set(by_mid) <= set(rows)
            or any(scores.keys() != by_mid.keys() for scores in outputs.values())):
        raise ValueError('Physical request and score populations disagree')
    return rows, by_mid, outputs, sha256(requests[0]).hexdigest()


def make_case(mid, row, order_field, wire, scores, identify):
    import numpy as np

    stock = row[order_field]
    details = {item['smiles']: item for item in row['candidates']}
    if not len(set(stock)) == len(stock) == len(details) == len(row['candidates']) <= 25 or set(stock) != set(details):
        raise ValueError(f'Native candidate literals differ at {mid}')
    requested = {literal for literal, item in details.items() if item['physical_requested']}
    if row['requested'] != (wire is not None):
        raise ValueError(f'Native request flag differs at {mid}')
    if wire is not None:
        spectrum = wire['spectra']
        if (not spectrum or len(spectrum) != row['measured_scans_accepted']
                or sha256(json.dumps(wire).encode()).hexdigest() != row['accepted_request_row_sha256']
                or sha256(json.dumps(spectrum).encode()).hexdigest() != row['accepted_spectra_sha256']
                or set(wire['cands']) != requested or len(wire['cands']) != len(requested)):
            raise ValueError(f'Archived measured request differs at {mid}')
    elif requested or row['measured_scans_accepted']:
        raise ValueError(f'Unexpected requested candidates at {mid}')
    for model in LANES:
        if set(scores[model]) != requested:
            raise ValueError(f'Archived physical candidate universe differs at {mid}/{model}')
        for literal, item in details.items():
            value = item[model]
            if value != scores[model].get(literal) or (value is not None and not finite(value)):
                raise ValueError(f'Candidate score loses exact request binding at {mid}/{model}')

    identities = [identify(literal) for literal in stock]
    multiplicity = Counter(identities)
    common = [literal for literal in stock if literal in requested and all(
        finite(details[literal][model]) for model in LANES)]
    gaps = {}
    if len(common) >= 2 and stock[0] in common and identities[0] is not None and multiplicity[identities[0]] == 1:
        values = [[details[literal][model] for model in LANES] for literal in common]
        lo, hi = np.quantile(values, [.10, .90], axis=0)
        if all(hi > lo):
            head = np.array([details[stock[0]][model] for model in LANES])
            for i, literal in enumerate(stock[:HEAD]):
                if literal in common and identities[i] is not None and multiplicity[identities[i]] == 1:
                    candidate = np.array([details[literal][model] for model in LANES])
                    raw = (candidate - head) / (hi - lo)
                    gaps[i] = tuple(float(x) for x in np.clip(raw, -5., 5.))
    formulas = [details[s]['formula'] for s in stock[:HEAD]]
    return dict(stock=stock, identities=identities, formulas=formulas, gaps=gaps, common=len(common))


def target_index(case, key):
    rank = next((i for i, identity in enumerate(case['identities']) if key == identity), None)
    return ABSENT if rank is None else TAIL if rank >= HEAD else rank


def design(case, physics):
    import numpy as np

    width = 7 if physics else 4
    matrix = np.zeros((7, width))
    allowed = np.zeros(7, dtype=bool)
    head = min(len(case['stock']), HEAD)
    for i in range(head):
        matrix[i, :2] = (1., 1. / (i + 1))
        if physics and i in case['gaps']:
            matrix[i, 4:] = (1., *case['gaps'][i])
    matrix[TAIL, 2] = 1.
    matrix[ABSENT, 3] = 1.
    allowed[:head] = True
    allowed[TAIL] = len(case['stock']) > HEAD
    allowed[ABSENT] = True
    return matrix, allowed


def fit_model(pairs, physics):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    if not any(y < HEAD and len(case['gaps']) > 1 and y in case['gaps'] for case, y in pairs):
        return dict(status='no_comparable_positive', coefficients=None)
    setups = [design(case, physics) for case, _ in pairs]
    x, mask = (np.stack(table) for table in zip(*setups, strict=True))
    y = np.array([y for _, y in pairs])
    n = len(y)
    index = np.arange(n)
    if not mask[index, y].all():
        raise ValueError('Fit target lies outside the fixed per-query domain')

    def objective(w):
        logits = np.where(mask, x @ w, -np.inf)
        normalizer = logsumexp(logits, axis=1)
        residual = np.exp(logits - normalizer[:, None])
        residual[index, y] -= 1.
        loss = (normalizer.sum() - logits[index, y].sum() + .5 * np.dot(w, w)) / n
        jac = (np.einsum('nk,nkd->d', residual, x) + w) / n
        return loss, jac

    result = minimize(objective, np.zeros(x.shape[2]), method='L-BFGS-B', jac=True,
                      options=dict(maxiter=500, ftol=1e-12))
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f'Native prior calibration did not converge: {result.message}')
    return dict(status='fit', coefficients=result.x.tolist(), penalized_mean_nll=float(result.fun),
                iterations=int(result.nit))


def learned_swap(case, params, physics, slots):
    import numpy as np
    from scipy.special import softmax

    if not slots or params['coefficients'] is None:
        return 0
    x, mask = design(case, physics)
    p = softmax(np.where(mask, x @ params['coefficients'], -np.inf))
    gains = {i: float((p[i] - p[0]) * (1. - 1. / (i + 1))) for i in slots}
    slot = max(gains, key=lambda i: (gains[i], -i))
    return slot + 1 if gains[slot] > 0 else 0


def choices(case, model):
    paired = sorted(set(case['gaps']) - {0})
    formula = case['formulas'][0] if paired else None
    same = [i for i in paired if formula and case['formulas'][i] == formula]
    physical = {i: min(case['gaps'][i]) for i in paired if min(case['gaps'][i]) >= MIN_DUAL_MARGIN}
    physical_slot = max(physical, key=lambda i: (physical[i], -i)) + 1 if physical else 0
    return dict(stock=0, dual_margin=physical_slot,
                rank_fit=learned_swap(case, model['rank_fit'], False, paired),
                listwise=learned_swap(case, model['listwise'], True, paired),
                listwise_same_formula=learned_swap(case, model['listwise'], True, same))


def predict(inputs, out, native, partition):
    if any(inputs.rglob('native_head_validation_labels.json')) or any(inputs.rglob('native_head_training_labels.json')):
        raise ValueError('Fitting cannot mount validation or the original joined truth')
    identify = identity_function()
    labels = role_labels(inputs, partition, 'fit', identify)
    rows, wires, scores, request_sha = read_native(inputs, native)
    if not labels.keys() <= rows.keys():
        raise ValueError('Fit role is absent from the sealed candidate universe')
    cases = {mid: make_case(mid, row, native['order'], wires.get(mid),
                            {m: scores[m].get(mid, {}) for m in LANES}, identify)
             for mid, row in rows.items()}
    pairs = [(cases[mid], target_index(cases[mid], identify(row['truth_smiles']))) for mid, row in labels.items()]
    fitted = dict(rank_fit=fit_model(pairs, False), listwise=fit_model(pairs, True))
    training_counts = dict(head=sum(y < HEAD for _, y in pairs), tail=sum(y == TAIL for _, y in pairs),
                           absent=sum(y == ABSENT for _, y in pairs),
                           paired_head=sum(y in case['gaps'] and len(case['gaps']) > 1 for case, y in pairs))
    held = {mid: dict(stock=case['stock'], swaps=choices(case, fitted), common=case['common'],
                      paired_slots=sorted(i + 1 for i in case['gaps'] if i > 0))
            for mid, case in sorted(cases.items()) if mid not in labels}
    if len(held) != 256:
        raise ValueError('Unexpected blind complement of the exact fit partition')
    out.mkdir(parents=True, exist_ok=True)
    art = {
        PREDICTIONS: write_json(out / PREDICTIONS, held),
        MODEL: write_json(out / MODEL, dict(models=fitted, training_counts=training_counts)),
    }
    write_json(out / SEAL, dict(status='sealed', cases=256, fit_cases=len(labels), no_validation_labels=True,
                               competition_submission=False, new_model_requests=0, input_native=native,
                               fit_ref=partition['ref'], fit_seal_sha256=partition['seal_sha256'], policy=POLICY,
                               model_request_sha256=request_sha, fit_diagnostics=training_counts,
                               fitted={key: model['status'] for key, model in fitted.items()},
                               held_ids_sha256=ids_hash(held), artifacts=art))


def score(inputs, out, prediction, partition):
    if any(inputs.rglob('native_head_fit_labels.json')) or any(inputs.rglob('native_head_training_labels.json')):
        raise ValueError('Scoring cannot mount fit or the original joined truth')
    path = checked(mounted(inputs, SEAL, prediction['ref'].split('/')[1]), prediction['pin'])
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['cases'] != 256 or seal['fit_cases'] != 256
            or seal['no_validation_labels'] is not True or seal['competition_submission'] is not False
            or seal['new_model_requests'] != 0 or seal['policy'] != POLICY
            or seal['held_ids_sha256'] != partition['seal']['query_ids_sha256']
            or seal['input_native']['blind']['roster_sha256'] != partition['seal']['source_roster_sha256']):
        raise ValueError('Independent evaluation does not match the prediction custody')
    data = json.loads(checked(path.with_name(PREDICTIONS), seal['artifacts'][PREDICTIONS]).read_bytes())
    identify = identity_function()
    labels = role_labels(inputs, partition, 'validation', identify)
    if data.keys() != labels.keys():
        raise ValueError('Independent score labels differ from frozen validation predictions')
    rows = []
    for mid, label in labels.items():
        order, swaps = data[mid]['stock'], data[mid]['swaps']
        if (set(swaps) != set(ARMS) or swaps['stock'] or len(set(order)) != len(order)
                or any(slot and (not 2 <= slot <= min(HEAD, len(order)) or slot not in data[mid]['paired_slots'])
                       for slot in swaps.values())):
            raise ValueError(f'Unsafe frozen slate permutation at {mid}')
        target = identify(label['truth_smiles'])
        keys = list(map(identify, order))
        counts = Counter(keys)
        row = dict(molecule_id=mid, split=label['split'], source=label['source'], scaffold=label['scaffold_component'])
        for arm, slot in swaps.items():
            slate = keys.copy()
            if slot:
                if any(key is None or counts[key] != 1 for key in (keys[0], keys[slot - 1])):
                    raise ValueError(f'Frozen swap changed a non-unique identity at {mid}')
                slate[0], slate[slot - 1] = slate[slot - 1], slate[0]
            row[arm] = slate.index(target) + 1 if target in slate else 0
            row[arm + '_swap'] = slot
        rows.append(row)
    groups = {'all': rows}
    for field in ('split', 'source'):
        for value in sorted({row[field] for row in rows}):
            groups[f'{field}/{value}'] = [row for row in rows if row[field] == value]
    out.mkdir(parents=True, exist_ok=True)
    target = out / ROWS
    with target.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / RESULT, dict(status='scored', cases=len(rows), predict_ref=prediction['ref'],
                                 prediction_seal_sha256=prediction['pin'], label_ref=partition['ref'],
                                 label_seal_sha256=partition['seal_sha256'], rows_sha256=digest(target),
                                 competition_submission=False, new_model_requests=0,
                                 groups={key: {arm: summary(value, arm, 'stock') for arm in ARMS}
                                         for key, value in groups.items()},
                                 contrasts={key: {arm: summary(value, 'listwise', arm) for arm in ('rank_fit', 'dual_margin')}
                                            for key, value in groups.items()}, fit_diagnostics=seal['fit_diagnostics']))


def build(out, kind, role, input_ref, input_seal):
    labels = json.loads((REFS / '075-native-head-training-label-split-2026-11-29.json').read_bytes())
    roster = json.loads((REFS / '075-native-head-training-roster-2026-11-29.json').read_bytes())
    if labels['status'] != 'VERIFIED' or roster['status'] != 'VERIFIED':
        raise ValueError('Require independently verified blind, fit and validation rosters')
    source_slug, stem, native_dir, order, custody = SOURCES[kind]
    slug = f'enveda-075-native-head-listwise-{kind}'
    expected = source_slug if role == 'predict' else slug
    if not re.fullmatch(rf'jiyujia/{expected}/[1-9]\d*', input_ref) or not re.fullmatch('[a-f0-9]{64}', input_seal):
        raise ValueError(f'Expected a version-specific {expected} reference and SHA-256 seal')
    fitting = role == 'predict'
    partition = labels['partitions']['fit' if fitting else 'validation']
    blind = roster['verified']['blind']
    pins = dict(ref=input_ref, pin=input_seal)
    if fitting:
        pins.update(stem=stem, native_dir=native_dir, order=order, custody=custody, blind=dict(
            ref=blind['ref'], pin=blind['seal_sha256'], scans_sha256=blind['seal']['scans_sha256'],
            roster_sha256=blind['seal']['roster_sha256'], query_sha256=blind['seal']['outputs']['test.parquet']['sha256']))
    else:
        slug += '-score'
    if partition['seal']['source_roster_sha256'] != blind['seal']['roster_sha256']:
        raise ValueError('Label partition does not refer to the verified blind roster')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = ('ROLE_SEAL', 'PREDICTIONS', 'MODEL', 'SEAL', 'RESULT', 'ROWS', 'ARMS', 'LANES',
                 'HEAD', 'TAIL', 'ABSENT', 'MIN_DUAL_MARGIN', 'POLICY')
    helpers = ('ids_hash', 'role_labels', 'score') if not fitting else (
        'finite', 'ids_hash', 'role_labels', 'read_native', 'make_case', 'target_index', 'design',
        'fit_model', 'learned_swap', 'choices', 'predict')
    runtime = '\n\n'.join((
        'import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
        'from math import isfinite\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
        functions(HERE / 'npx_head_protection.py', ('summary',)) if not fitting else '',
        functions(Path(__file__), helpers),
        f'{role}(inputs, out, {pins!r}, {partition!r})\n',
    ))
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    mounts = [input_ref, partition['ref']]
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                    competition_sources=[], dataset_sources=[common['WHEEL'] + '/1'],
                    kernel_sources=mounts, docker_image=common['IMAGE'])
    meta = out / 'kernel-metadata.json'
    meta.write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=metadata['id'], mounts=mounts, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(meta.read_bytes()).hexdigest(),
                outputs=[SEAL, MODEL, PREDICTIONS] if fitting else [RESULT, ROWS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('predict', 'score'))
    cli.add_argument('--kind', choices=SOURCES, required=True)
    cli.add_argument('--input-ref', required=True)
    cli.add_argument('--input-seal', required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
