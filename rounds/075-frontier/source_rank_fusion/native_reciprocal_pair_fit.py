"""Compare per-spectrum learning with reciprocal assignment on measured formula pairs."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re

import native_candidate_objective_fit as base
import native_objective_nonh_fit as warm_start


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
DATA_PREFIX = 'enveda-075-native-reciprocal-pairs'
FIT_SLUG = 'enveda-075-native-reciprocal-assignment-fit'
SCORE_SLUG = 'enveda-075-native-reciprocal-assignment-score'
HARD_DATA_PREFIX = 'enveda-075-native-hard-pairs-m060'
HARD_FIT_SLUG = HARD_DATA_PREFIX + '-fit'
HARD_SCORE_SLUG = HARD_DATA_PREFIX + '-score'
TEAM_OWNERS = ('jiyujia', 'ccjjllt', 'qingyu1232', 'zhuating')
DATA_SEAL = 'native_reciprocal_pair_seal.json'
STRUCTURES = 'native_reciprocal_pair_structures.parquet'
SCANS = 'native_reciprocal_pair_scans.parquet'
PAIRS = 'native_reciprocal_pair_pairs.parquet'
FIT_SEAL = 'native_reciprocal_assignment_fit.json'
RESULT = 'native_reciprocal_assignment_result.json'
ROWS = 'native_reciprocal_assignment_rows.json'
OBJECTIVES = ('per_scan', 'reciprocal')
SOURCE = 'enveda-180'
INSTRUMENT = 'timsTOF'
ADDUCT = '[M+H]+'
POLICY = ('Same measured formula, source, ion, instrument and recorded energy. Use one shared measured precursor for '
          'the two spectra. Compare mean endpoint logistic loss with the logistic loss of their mean margin. '
          'Both objectives use identical spectra, candidates, schedule and starting state.')


def load_json(path, pin):
    if digest(path) != pin:
        raise ValueError(f'Manifest bytes changed for {path.name}')
    return json.loads(path.read_bytes())


def read_pairs(inputs, ref, pin, role):
    import numpy as np
    import pyarrow.parquet as pq

    home = mounted(inputs, ref, DATA_SEAL)
    seal = load_json(home, pin)
    if (seal['status'] != 'sealed' or seal['role'] != role or seal['competition_submission'] is not False
            or set(seal['outputs']) != {STRUCTURES, SCANS, PAIRS}):
        raise ValueError('Pair data changed role or asset scope')
    structures, scans, pairs = [pq.read_table(check_file(home.with_name(name), seal['outputs'][name])).to_pylist()
                                 for name in (STRUCTURES, SCANS, PAIRS)]
    if not structures or not scans or not pairs or len({p['pair_id'] for p in pairs}) != len(pairs):
        raise ValueError('No unique sealed reciprocal matches')
    if ('-hard-pairs-m060-' in ref and (seal['threshold'] != .6 or seal['reciprocal_pairs'] != len(pairs)
                                      or any(not .6 <= pair['morgan_tanimoto'] < 1. for pair in pairs))):
        raise ValueError('The measured hard-isomer split changed its fixed fingerprint threshold')
    for index, item in enumerate(structures):
        if (item['structure_index'] != index or item['split'] != role or not item['neutral_formula']
                or not isinstance(item['morgan_r2_1024'], bytes) or len(item['morgan_r2_1024']) != FINGERPRINT // 8):
            raise ValueError('The exact physical structure role or candidate fingerprint changed')
    for index, item in enumerate(scans):
        structure = item['structure_index']
        if (item['scan_index'] != index or item['split'] != role or not 0 <= structure < len(structures)
                or item['molecule_id'] != structures[structure]['molecule_id'] or not isfinite(item['precursor_mz'])
                or item['precursor_mz'] <= 0 or (item['source'], item['instrument_type'], item['adduct'])
                != (SOURCE, INSTRUMENT, ADDUCT)):
            raise ValueError('The matched scans departed from the measured native MS2 role')
    tokens, intensities, candidates = [], [], []
    for pair in pairs:
        a, b = pair['scan_a'], pair['scan_b']
        ia, ib = pair['structure_a'], pair['structure_b']
        if (not 0 <= a < len(scans) or not 0 <= b < len(scans) or not 0 <= ia < len(structures)
                or not 0 <= ib < len(structures) or a == b or ia == ib or pair['split'] != role):
            raise ValueError('Malformed measured scan/structure correspondence')
        left, right = scans[a], scans[b]
        x, y = structures[ia], structures[ib]
        measured = pair['collision_energy_ev']
        midpoint = (left['precursor_mz'] + right['precursor_mz']) / 2
        ppm = 1e6 * abs(left['precursor_mz'] - right['precursor_mz']) / midpoint
        if (left['structure_index'] != ia or right['structure_index'] != ib or x['molecule_id'] == y['molecule_id']
                or x['neutral_formula'] != y['neutral_formula']
                or x['neutral_formula'] != pair['neutral_formula'] or not isfinite(measured)
                or left['collision_energy_ev'] != [measured] or right['collision_energy_ev'] != [measured]
                or ppm > 10.000001):
            raise ValueError('A reciprocal pair does not share its measured mass formula and collision energy')
        input_ids, input_weights = zip(*(binned(scan, precursor=midpoint) for scan in (left, right)), strict=True)
        tokens.append(input_ids)
        intensities.append(input_weights)
        candidates.append((ia, ib))
        pair['shared_scaffold'] = x['split_group'] == y['split_group']
    if sum(pair['shared_scaffold'] for pair in pairs) != seal['cohorts'][role]['same_scaffold_pairs']:
        raise ValueError('Within-pair scaffold frequencies differ from the exact source')
    bits = np.frombuffer(b''.join(x['morgan_r2_1024'] for x in structures), dtype=np.uint8)
    fingerprints = np.unpackbits(bits.reshape(len(structures), -1), axis=1, bitorder='little')
    if any(not row.any() for row in fingerprints):
        raise ValueError('A selected neutral structure has no candidate fingerprint bits')
    return seal, pairs, np.asarray(tokens), np.asarray(intensities), np.asarray(candidates), fingerprints


def tensors(inputs, spec, role, device):
    import torch
    from torch.nn.functional import normalize

    seal, pairs, ids, weights, candidates, fingerprints = read_pairs(inputs, spec['ref'], spec['sha256'], role)
    ids = torch.from_numpy(ids).to(device)
    weights = torch.from_numpy(weights).to(device)
    candidates = torch.from_numpy(candidates).to(device)
    fingerprints = normalize(torch.from_numpy(fingerprints).float().to(device), dim=-1)
    return seal, pairs, ids, weights, candidates, fingerprints


def paired_margins(model, ids, weights, candidates, fingerprints):
    import torch
    from torch.nn.functional import normalize

    spectra = model(ids.flatten(0, 1), weights.flatten(0, 1)).reshape(len(ids), 2, -1)
    scores = torch.einsum('bsd,bcd->bsc', normalize(spectra.sigmoid(), dim=-1), fingerprints[candidates])
    return torch.stack((scores[:, 0, 0] - scores[:, 0, 1], scores[:, 1, 1] - scores[:, 1, 0]), dim=1)


def initialize(inputs, spec, device):
    model = network().to(device)
    if spec is not None:
        model.load_state_dict(parent_state(inputs, spec['ref'], spec['sha256'], spec['train_sha256']), strict=True)
    return model


def fit(inputs, out, pins):
    import torch
    from torch.nn.functional import softplus

    if not torch.cuda.is_available():
        raise ValueError('Run the measured-pair fit in a Kaggle GPU job')
    started = monotonic()
    torch.set_num_threads(4)
    _, pairs, ids, weights, candidates, fingerprints = tensors(inputs, pins['train'], 'train', 'cuda')
    counts = Counter(p['neutral_formula'] for p in pairs)
    equal_formula = torch.tensor([1 / counts[p['neutral_formula']] for p in pairs], device='cuda')
    parents = {'cold': None}
    if pins['parent'] is not None:
        parents['warm'] = pins['parent']
    outputs, history = {}, {}
    out.mkdir(parents=True, exist_ok=True)
    for init, parent in parents.items():
        for objective in OBJECTIVES:
            arm = f'{init}_{objective}'
            torch.manual_seed(SEED)
            order_generator = torch.Generator().manual_seed(SEED)
            model = initialize(inputs, parent, 'cuda')
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
            history[arm] = []
            for _ in range(EPOCHS):
                order = torch.randperm(len(pairs), generator=order_generator)
                total = torch.zeros((), device='cuda')
                for group in order.split(BATCH):
                    i = group.to('cuda')
                    d = paired_margins(model, ids[i], weights[i], candidates[i], fingerprints) / TEMPERATURE
                    losses = softplus(-d).mean(dim=1) if objective == 'per_scan' else softplus(-d.mean(dim=1))
                    value = (losses * equal_formula[i]).sum()
                    optimizer.zero_grad(set_to_none=True)
                    (value / equal_formula[i].sum()).backward()
                    optimizer.step()
                    total += value.detach()
                history[arm].append(float(total / len(counts)))
            if not all(isfinite(x) for x in history[arm]):
                raise ValueError('A fit arm produced non-finite objective values')
            target = out / f'{arm}.pt'
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, target)
            outputs[target.name] = artifact(target)
            print(json.dumps(dict(arm=arm, losses=history[arm])), flush=True)
    result = dict(status='sealed', policy=POLICY, scope='fit_only', train=pins['train'], parent=pins['parent'],
                  train_pairs=len(pairs), formula_count=len(counts), epochs=EPOCHS, batch=BATCH, seed=SEED,
                  losses=history, outputs=outputs, seconds=round(monotonic() - started, 3),
                  device=torch.cuda.get_device_name(), competition_submission=False)
    (out / FIT_SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def pair_metrics(margins):
    left, right = margins

    def win(d):
        return float(d > 0) + .5 * (d == 0)

    return dict(assignment=win(left + right), mrr2=.5 + .25 * (win(left) + win(right)),
                both_correct=float(left > 0 and right > 0), average_margin=(left + right) / 2)


def compare(rows, key, controls):
    rng = Random(SEED)
    by_formula = defaultdict(list)
    for row in rows:
        y = pair_metrics(row[key])
        if controls is not None:
            x = pair_metrics(row[controls])
            y = {name: value - x[name] for name, value in y.items()}
        by_formula[row['formula']].append(y)
    groups = [{name: fsum(row[name] for row in values) / len(values) for name in values[0]}
              for values in by_formula.values()]
    metrics = {name: fsum(group[name] for group in groups) / len(groups) for name in groups[0]}
    assignment = [group['assignment'] for group in groups]
    draws = sorted(fsum(rng.choices(assignment, k=len(assignment))) / len(assignment) for _ in range(4000))
    return dict(pairs=len(rows), formula_count=len(groups), metrics=metrics,
                assignment_interval95=[draws[100], draws[3899]])


def score(inputs, out, pins):
    import torch

    torch.set_num_threads(4)
    path = mounted(inputs, pins['fit']['ref'], FIT_SEAL)
    fit_seal = load_json(path, pins['fit']['sha256'])
    if (fit_seal['status'] != 'sealed' or fit_seal['scope'] != 'fit_only' or fit_seal['policy'] != POLICY
            or fit_seal['competition_submission'] is not False or fit_seal['train']['sha256'] == pins['held']['sha256']
            or fit_seal['parent'] != pins['parent']):
        raise ValueError('Measured pair scoring requires an independent exact fit')
    _, pairs, ids, weights, candidates, fingerprints = tensors(inputs, pins['held'], 'validation', 'cpu')
    rows = [dict(pair_id=p['pair_id'], formula=p['neutral_formula'], ev=p['collision_energy_ev'],
                 similarity=p['morgan_tanimoto'], shared_scaffold=p['shared_scaffold']) for p in pairs]
    eval_models = {'parent': None} if pins['parent'] else {}
    eval_models.update({filename.removesuffix('.pt'): check_file(path.with_name(filename), pin)
                        for filename, pin in fit_seal['outputs'].items()})
    metrics = {}
    for arm, weight in eval_models.items():
        model = initialize(inputs, pins['parent'] if weight is None else None, 'cpu').eval()
        if weight is not None:
            model.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True), strict=True)
        with torch.inference_mode():
            for index in range(0, len(ids), BATCH):
                slot = slice(index, index + BATCH)
                token, strength, shapes = ids[slot], weights[slot], candidates[slot]
                real = paired_margins(model, token, strength, shapes, fingerprints)
                null = paired_margins(model, torch.zeros_like(token), torch.zeros_like(strength), shapes, fingerprints)
                for row, a, b, c in zip(rows[slot], real.tolist(), null.tolist(), (real - null).tolist(), strict=True):
                    row[f'{arm}_real'], row[f'{arm}_zero'], row[f'{arm}_residual'] = a, b, c
        metrics[arm] = {
            name: compare(rows, f'{arm}_{name}', None) for name in ('real', 'zero', 'residual')
        }
    contrasts = {arm: compare(rows, f'{arm}_real', f'{arm.removesuffix("reciprocal")}per_scan_real')
                 for arm in eval_models if arm.endswith('_reciprocal')}
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    table.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False) + '\n')
    result = dict(status='scored', held_pairs=len(rows), within_pair_shared_scaffold=sum(r['shared_scaffold'] for r in rows),
                  fits=pins['fit'], held=pins['held'], policy=POLICY,
                  metrics=metrics, contrasts=contrasts, rows=artifact(table), competition_submission=False,
                  scope='Paired real spectra and same-formula structures. Correct assignment vs swapped is conditional on these two candidates.')
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(contrasts), flush=True)


def frozen_parent():
    report = json.loads((REFERENCES / '075-native-objective-nonh-2026-11-29.json').read_bytes())
    parent = report['parent']
    if report['status'] != 'VERIFIED' or parent['ref'] != warm_start.PARENT_DATASET:
        raise ValueError('Expected the verified original protonated contrastive encoder')
    return {key: parent[key] for key in ('ref', 'sha256', 'train_sha256')}


def build(role, out, data_ref, data_pin, fit_ref=None, fit_pin=None, warm=False, owner=OWNER, hard=False):
    if owner not in TEAM_OWNERS or (hard and warm):
        raise ValueError('Expected an authorized team notebook or the cold-start hard split')
    data_prefix, fit_slug, score_slug = (HARD_DATA_PREFIX, HARD_FIT_SLUG, HARD_SCORE_SLUG) if hard else (
        DATA_PREFIX, FIT_SLUG, SCORE_SLUG)
    owners = '|'.join(TEAM_OWNERS)
    expected = 'train' if role == 'fit' else 'validation'
    if (not re.fullmatch(rf'(?:{owners})/{data_prefix}-{expected}/[1-9][0-9]*', data_ref)
            or not re.fullmatch('[a-f0-9]{64}', data_pin)):
        raise ValueError('Expected the immutable measured reciprocal split')
    spec = dict(ref=data_ref, sha256=data_pin)
    parent = frozen_parent() if warm else None
    datasets = [parent['ref']] if parent else []
    mounts = [data_ref]
    if role == 'fit':
        if fit_ref or fit_pin:
            raise ValueError('Fitting must mount only the original training pair role')
        pins = dict(train=spec, parent=parent)
        methods = [fit]
        slug, outputs = fit_slug, [FIT_SEAL]
    else:
        if (not re.fullmatch(rf'(?:{owners})/{fit_slug}/[1-9][0-9]*', fit_ref or '')
                or not re.fullmatch('[a-f0-9]{64}', fit_pin or '')):
            raise ValueError('Independent scoring needs exact frozen fit bytes')
        pins = dict(held=spec, fit=dict(ref=fit_ref, sha256=fit_pin), parent=parent)
        mounts.append(fit_ref)
        methods = [pair_metrics, compare, score]
        slug, outputs = score_slug, [RESULT, ROWS]
    own = ('DATA_SEAL', 'STRUCTURES', 'SCANS', 'PAIRS', 'FIT_SEAL', 'RESULT', 'ROWS', 'OBJECTIVES',
           'SOURCE', 'INSTRUMENT', 'ADDUCT', 'POLICY')
    common = ('PEAKS', 'BINS', 'BIN_WIDTH', 'WIDTH', 'FINGERPRINT', 'BATCH', 'EPOCHS', 'SEED', 'TEMPERATURE')
    constants = {name: globals()[name] for name in own} | {name: getattr(base, name) for name in common}
    constants.update({name: getattr(warm_start, name) for name in ('PARENT_SEAL', 'PARENT_TRAIN', 'PARENT_WEIGHT')})
    helpers = [base.digest, base.mounted, base.check_file, base.binned, base.network, base.artifact,
               warm_start.parent_state, load_json, read_pairs, tensors, paired_margins, initialize]
    runtime = '\n\n'.join((
        'from collections import Counter,defaultdict\nfrom hashlib import file_digest\nimport json\n'
        'from math import fsum,isfinite\nfrom pathlib import Path\nfrom random import Random\nfrom time import monotonic',
        '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
        *(getsource(fn) for fn in helpers + methods),
        f'{role}(Path("/kaggle/input"), Path("/kaggle/working"), {pins!r})\n',
    ))
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=role == 'fit', enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=base.IMAGE)
    if role == 'fit':
        meta['machine_shape'] = 'NvidiaTeslaT4'
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=meta['id'] + '/1', mounts=mounts, outputs=outputs, pins=pins,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(metadata).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('fit', 'score'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--data-ref', required=True)
    cli.add_argument('--data-pin', required=True)
    cli.add_argument('--fit-ref')
    cli.add_argument('--fit-pin')
    cli.add_argument('--warm', action='store_true')
    cli.add_argument('--owner', choices=TEAM_OWNERS, default=OWNER)
    cli.add_argument('--hard', action='store_true')
    print(json.dumps(build(**vars(cli.parse_args()))))
