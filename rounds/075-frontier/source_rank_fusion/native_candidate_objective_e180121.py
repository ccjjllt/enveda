"""Replay both native retrieval objectives on sealed E180121 stock C41 candidates."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import sys


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-native-objective-e180121'
TRAIN_REF = 'jiyujia/enveda-075-native-candidate-objective-train/2'
PREDICTIONS = 'native_candidate_objective_e180121_predictions.json'
SEAL = 'native_candidate_objective_e180121_seal.json'
RESULT = 'native_candidate_objective_e180121_result.json'
ROWS = 'native_candidate_objective_e180121_rows.csv'
LABELS = 'e180121_score_only_labels.json'
PAIRED = 112
VIEWS = ('real', 'wrong', 'zero')
ARMS = ('protected', 'raw')
POLICY = (
    'Use the exact archived C41 literal inventory with no truth inserted. Recreate the official-fit Morgan '
    'radius-2 1024-bit fingerprints from stereochemistry-stripped canonical tautomers. Only valid neutral '
    'single-component structures without isotopes receive a score. Average cosine by measured scan. '
    'The primary arm permutes the first neutral C34 formula only in stock positions 2–5, holding '
    'original position 1 and all other positions. The diagnostic all-25 arm sorts only scoreable slots. '
    'Missing scores leave their original slots intact. Matched wrong uses the fixed close-mass '
    'protonated donors with identical measured eV multiset and uses recipient precursors. '
    'Zero spectra are represented by zero IDs and weights. Preserve all 121 queries in primary metrics.'
)


def load_models(pins):
    import torch

    ref = pins['fit_ref']
    path = mounted(ref.split('/')[1], FIT_SEAL)
    seal = checked(path, pins['fit_seal_sha256'])
    if (seal['status'] != 'sealed' or seal['scope'] != 'fit_only' or seal['data_ref'] != TRAIN_REF
            or seal['data_seal_sha256'] != pins['train_seal_sha256'] or seal['objectives'] != list(OBJECTIVES)
            or seal['competition_submission'] is not False or seal['seed'] != SEED or seal['epochs'] != EPOCHS
            or set(seal['outputs']) != {f'{o}.pt' for o in OBJECTIVES}):
        raise ValueError('Fit-only objective checkpoint seal changed')
    for o in OBJECTIVES:
        path_model = path.with_name(f'{o}.pt')
        item = seal['outputs'][path_model.name]
        if (path_model.stat().st_size != item['bytes'] or digest(path_model) != item['sha256']):
            raise ValueError(f'Frozen model bytes changed for {o}')
        model = network()
        model.load_state_dict(torch.load(path_model, map_location='cpu', weights_only=True), strict=True)
        yield o, model.eval(), item['sha256']


def token_batches(scans, donors):
    import numpy as np
    import torch

    wire, row_tokens = {}, []
    for q, rows in scans.items():
        entry = {'real': [], 'wrong': [], 'zero': [0]}
        donor = donors.get(q)
        for row in rows:
            ids, weights = binned(row)
            entry['real'].append(len(row_tokens) + 1)
            row_tokens.append((ids, weights))
        if donor:
            for recipient, source in zip(rows, scans[donor['id']], strict=True):
                ids, weights = binned(source, precursor=recipient['precursor_mz'])
                entry['wrong'].append(len(row_tokens) + 1)
                row_tokens.append((ids, weights))
        wire[q] = entry
    pad = (np.zeros(2 * PEAKS, dtype=np.int32), np.zeros(2 * PEAKS, dtype=np.float32))
    ids, weights = zip(pad, *row_tokens, strict=True)
    return torch.from_numpy(np.stack(ids)), torch.from_numpy(np.stack(weights)), wire


def fingerprints(slate):
    import numpy as np
    from rdkit import DataStructs, RDLogger
    import torch

    RDLogger.DisableLog('rdApp.*')
    describe = nature()
    bank, slots = {}, {}
    for q, case in slate.items():
        slots[q] = []
        for index, smiles in enumerate(case['c41']):
            if smiles not in bank:
                entry = describe(smiles)
                bank[smiles] = None
                if entry:
                    raw = DataStructs.BitVectToBinaryText(entry[-1])
                    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder='little')
                    bank[smiles] = torch.from_numpy(bits).float()
            if bank[smiles] is not None:
                slots[q].append(index)
    return bank, slots


def orders(scores, eligible, controls):
    from math import isfinite

    stock = list(range(BUDGET))
    rows, support = {'c41': stock}, None
    if set(scores) != set(OBJECTIVES) or eligible != sorted(set(eligible)) or any(not 0 < i < 5 for i in eligible):
        raise ValueError('Unexpected objective names or eligible first-formula slots')
    for objective, values in scores.items():
        if set(values) != set(VIEWS):
            raise ValueError('Spectral control arms changed')
        for view, scores_by_slot in values.items():
            present = view in controls
            if not present:
                if scores_by_slot is not None:
                    raise ValueError('Unpaired query has wrong-spectrum scores')
                slots = []
            else:
                if (not isinstance(scores_by_slot, list) or len(scores_by_slot) != BUDGET or any(
                        x is not None and (type(x) not in (float, int) or not isfinite(x) or not -1.00001 <= x <= 1.00001)
                        for x in scores_by_slot)):
                    raise ValueError('Malformed candidate similarity vector')
                slots = [i for i, x in enumerate(scores_by_slot) if x is not None]
                if support is None:
                    support = slots
                if support != slots:
                    raise ValueError('Scoreable candidate slots differ between objectives or spectral controls')
            for arm, indices in (('protected', [i for i in eligible if i in slots]), ('raw', slots)):
                order = stock.copy()
                for dest, src in zip(indices, sorted(indices, key=lambda i: (-scores_by_slot[i], i)), strict=True):
                    order[dest] = src
                rows[f'{objective}_{view}_{arm}'] = order
    return rows, support


def predict(out, pins):
    import torch
    from torch.nn.functional import normalize

    if any(inputs.rglob(LABELS)) or any(inputs.rglob('e180_fresh_d3_panel.parquet')):
        raise ValueError('The frozen blind predictor cannot mount an answer-bearing artifact')
    torch.set_num_threads(4)
    scans = read_scans()
    donors = matching_donors(scans)
    slate = first_formula_slots(scans)
    if len(donors) != PAIRED:
        raise ValueError('Frozen matched donor count changed')
    ids, weights, wire = token_batches(scans, donors)
    bank, slots = fingerprints(slate)
    packed, members = {q: {} for q in scans}, {}
    with torch.inference_mode():
        for objective, model, pin in load_models(pins):
            members[objective] = pin
            features = torch.cat([normalize(model(a, b).sigmoid(), dim=1)
                                  for a, b in zip(ids.split(BATCH), weights.split(BATCH), strict=True)])
            if not torch.isfinite(features).all() or torch.equal(features[1:], features[:1].expand_as(features[1:])):
                raise ValueError('Model returned an invalid or spectrum-invariant feature vector')
            for q, case in slate.items():
                valid = slots[q]
                keys = normalize(torch.stack([bank[case['c41'][i]] for i in valid]), dim=1) if valid else None
                values = {}
                for view, indices in wire[q].items():
                    values[view] = None
                    if indices:
                        scores = (features[indices] @ keys.T).mean(0).tolist() if valid else []
                        result = [None] * BUDGET
                        for i, score in zip(valid, scores, strict=True):
                            result[i] = score
                        values[view] = result
                packed[q][objective] = values

    predictions = {}
    for q, case in slate.items():
        donor = donors.get(q)
        eligible = [i for i in case['positions'] if 0 < i < 5]
        variants, support = orders(packed[q], eligible, set(VIEWS if donor else ('real', 'zero')))
        if support != slots[q]:
            raise ValueError('Candidate chemistry support changed between encoding and prediction')
        predictions[q] = dict(stock=case['c41'], formula=case['formula'], eligible=eligible, scoreable=support,
                              scan_ids=[r['spectrum_id'] for r in scans[q]], donor=donor,
                              donor_scan_ids=[r['spectrum_id'] for r in scans[donor['id']]] if donor else [],
                              scores=packed[q], orders=variants)
    out.mkdir(parents=True, exist_ok=True)
    prediction_sha = emit(out / PREDICTIONS, predictions)
    emit(out / SEAL, dict(status='sealed', cases=CASES, scans=SCANS, paired_donors=PAIRED, budget=BUDGET, inputs=pins,
                          candidate_sha256=CANDIDATE_PIN, no_labels=True, competition_submission=False,
                          objectives=list(OBJECTIVES), model_sha256=members, prediction_sha256=prediction_sha,
                          fully_scoreable=sum(len(slots[q]) == BUDGET for q in scans),
                          protected_eligible=sum(len(set(v['eligible']) & set(v['scoreable'])) > 1
                                                 for v in predictions.values()),
                          torch=torch.__version__, device='cpu', policy=POLICY))


def group_report(rows):
    paired = [r for r in rows if r['donor']]
    metrics, contrasts = {}, {}
    for objective in OBJECTIVES:
        for arm in ARMS:
            for view in VIEWS:
                name = f'{objective}_{view}_{arm}'
                scope = paired if view == 'wrong' else rows
                if scope:
                    metrics[name] = summary(scope, name, 'c41')
                if view != 'real' and scope:
                    real = f'{objective}_real_{arm}'
                    contrasts[f'{real}_vs_{view}'] = summary(scope, real, name)
    for arm in ARMS:
        bce, contrast = (f'{o}_real_{arm}' for o in OBJECTIVES)
        contrasts[f'candidate_vs_bce_real_{arm}'] = summary(rows, contrast, bce)
    return dict(cases=len(rows), paired=len(paired), metrics=metrics, contrasts=contrasts)


def grade(out, pins, prediction, labels):
    path = mounted(prediction['ref'].split('/')[1], SEAL)
    seal = checked(path, prediction['pin'])
    if (seal['status'] != 'sealed' or (seal['cases'], seal['scans'], seal['paired_donors'], seal['budget'])
            != (CASES, SCANS, PAIRED, BUDGET) or seal['inputs'] != pins or seal['policy'] != POLICY
            or seal['candidate_sha256'] != CANDIDATE_PIN or seal['competition_submission']
            or seal['no_labels'] is not True or seal['device'] != 'cpu' or seal['objectives'] != list(OBJECTIVES)
            or set(seal['model_sha256']) != set(OBJECTIVES)):
        raise ValueError('The prediction does not match the objective and stock custody seals')
    frozen = checked(path.with_name(PREDICTIONS), seal['prediction_sha256'])
    label_path = mounted(labels['ref'].split('/')[1], 'e180121_score_only_labels_seal.json')
    label_seal = checked(label_path, labels['seal'])
    if (label_seal['status'], label_seal['cases'], label_seal['query_sha256'], label_seal['label_sha256']) != (
            'sealed', CASES, QUERY, labels['table']):
        raise ValueError('Independent score-only label seal changed')
    truth = checked(label_path.with_name(LABELS), labels['table'])
    slate = first_formula_slots(frozen)
    if not frozen.keys() == slate.keys() == truth.keys() == CONTROL.keys():
        raise ValueError('Blinded ranks and independently sealed label keys differ')
    unique_scans = {s for v in frozen.values() for s in v['scan_ids']}
    if len(unique_scans) != SCANS or sum(len(v['scan_ids']) for v in frozen.values()) != SCANS:
        raise ValueError('Sealed real acquisitions do not cover the exact scan count')

    identify, rows = identity_function(), []
    for q, case in frozen.items():
        donor = case['donor']
        donor_id = donor['id'] if donor else None
        if (case['stock'] != slate[q]['c41'] or case['formula'] != slate[q]['formula']
                or case['eligible'] != [i for i in slate[q]['positions'] if 0 < i < 5]
                or (donor and (donor_id == q or not 0 <= donor['mean_gap_da'] <= donor['max_gap_da'] <= MATCH_DA))
                or case['donor_scan_ids'] != (frozen[donor_id]['scan_ids'] if donor else [])):
            raise ValueError(f'Sealed candidate or spectral control geometry differs for {q}')
        variants, support = orders(case['scores'], case['eligible'], set(VIEWS if donor else ('real', 'zero')))
        if variants != case['orders'] or support != case['scoreable']:
            raise ValueError(f'Sealed objective rankings do not replay for {q}')
        label = truth[q]
        key, atoms = label['official_identity']
        target = key, tuple(tuple(atom) for atom in atoms)
        if identify(label['smiles']) != target or label['identity_disjoint'] is not True:
            raise ValueError(f'External score-only structure differs for {q}')
        identities = list(map(identify, case['stock']))
        ranks = {a: next((r for r, i in enumerate(order, 1) if identities[i] == target), 0)
                 for a, order in variants.items()}
        scaffold = label['generic_scaffold']
        shared = bool(donor and scaffold and scaffold == truth[donor_id]['generic_scaffold'])
        eligible = sorted(set(case['eligible']) & set(support))
        row = dict(molecule_id=q, scaffold=scaffold or 'acyclic:'+key, scaffold_disjoint=label['scaffold_disjoint'],
                   scans=len(case['scan_ids']), donor=donor_id, donor_same_scaffold=shared,
                   scoreable_slots=len(support), eligible_slots=len(eligible),
                   true_candidate_present=target in identities,
                   truth_protected_eligible=len(eligible) > 1 and any(identities[i] == target for i in eligible), **ranks)
        if (row['c41'], row['scaffold'], row['scaffold_disjoint'], row['scans'], donor_id, shared) != CONTROL[q]:
            raise ValueError(f'Baseline rank or matching donor changed for {q}')
        rows.append(row)
    coverage = dict(cases=len(rows), scoreable=sum(r['scoreable_slots'] > 0 for r in rows),
                    fully_scoreable=sum(r['scoreable_slots'] == BUDGET for r in rows),
                    protected_eligible=sum(r['eligible_slots'] > 1 for r in rows),
                    true_candidate_present=sum(r['true_candidate_present'] for r in rows),
                    true_protected_eligible=sum(r['truth_protected_eligible'] for r in rows))
    if (coverage['fully_scoreable'], coverage['protected_eligible']) != (
            seal['fully_scoreable'], seal['protected_eligible']):
        raise ValueError('Independent grade does not reproduce scoreability coverage')
    groups = dict(all=rows, protected_eligible=[r for r in rows if r['eligible_slots'] > 1],
                  paired_distinct_scaffold=[r for r in rows if r['donor'] and not r['donor_same_scaffold']],
                  cross_panel_scaffold_disjoint=[r for r in rows if r['scaffold_disjoint']])
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    emit(out / RESULT, dict(status='scored', cases=CASES, scans=SCANS, paired_donors=PAIRED,
                            prediction_ref=prediction['ref'], prediction_seal_sha256=prediction['pin'],
                            labels=labels, inputs=pins, rows_sha256=digest(table), c41_control_sha256=CONTROL_PIN,
                            competition_submission=False, coverage=coverage,
                            groups={name: group_report(group) for name, group in groups.items() if group}))


def build(out, fit_ref, fit_seal, train_seal, prediction_ref=None, prediction_seal=None,
          candidate_dir=Path('/private/tmp/enveda-e180-archive-check')):
    from base64 import b64encode
    import zlib

    sys.path[:0] = [str(FRONTIER / p) for p in ('formula_fiddle', 'source_rank_fusion', 'ultrams')]
    import catalog_e180121_pubchem as prior
    import cr1_e180121 as pairs
    import cr1_official_train_inventory as inventory
    import native_candidate_objective_fit as fit
    from e180121_score import stock_control
    from real_trace_build import functions

    def pinned(ref, slug, pin):
        return (re.fullmatch(rf'{OWNER}/{slug}/[1-9]\d*', ref or '')
                and re.fullmatch('[a-f0-9]{64}', pin or ''))

    scoring = prediction_ref is not None or prediction_seal is not None
    if (not pinned(fit_ref, fit.FIT_SLUG, fit_seal) or not re.fullmatch('[a-f0-9]{64}', train_seal)
            or (scoring and not pinned(prediction_ref, SLUG, prediction_seal))):
        raise ValueError('Supply exact fit, training-data and optional transfer prediction seal pins')
    study = json.loads((REFERENCES / '075-native-candidate-objective-2026-11-29.json').read_bytes())
    fit_source = sha256(Path(fit.__file__).read_bytes()).hexdigest()
    if fit_source != study['objective_source_sha256']:
        raise ValueError('The transfer source does not reproduce the pinned training transforms')
    raw = prior.checked(candidate_dir / 'pc_lists.json', prior.C34)
    native = prior.checked(candidate_dir / 'e004_candidate_inputs.json', prior.C41)['pubchem']
    if (raw.keys() != native.keys() or len(raw) != prior.CASES
            or any(len(r['pc']) != prior.BUDGET or not all(isinstance(s, str) and s for s in r['pc'])
                   for table in (raw, native) for r in table.values())):
        raise ValueError('Stock candidate archive does not match the fixed 121-by-25 panel')
    subset = json.dumps([{q: r['pc'] for q, r in table.items()} for table in (raw, native)],
                        sort_keys=True, separators=(',', ':')).encode()
    pins = dict(fit_ref=fit_ref, fit_seal_sha256=fit_seal, train_seal_sha256=train_seal, fit_source_sha256=fit_source,
                blind_ref=prior.BLIND,
                query_sha256=prior.QUERY, candidate_source=prior.BASE, c34_sha256=prior.C34, c41_sha256=prior.C41)
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    base = run_path(str(FRONTIER / 'metgenx/external_blind.py'))
    const = {name: getattr(prior, name) for name in ('BLIND', 'MANIFEST', 'QUERY', 'SCANS', 'CASES',
                                                      'ENERGY_COUNTS', 'BUDGET', 'ION')}
    const.update({name: globals()[name] for name in (
        'TRAIN_REF', 'PREDICTIONS', 'SEAL', 'RESULT', 'ROWS', 'LABELS', 'PAIRED', 'VIEWS', 'ARMS', 'POLICY')})
    const.update(MATCH_DA=pairs.MATCH_DA, CANDIDATE_PIN=sha256(subset).hexdigest(),
                 CANDIDATE_PAYLOAD=b64encode(zlib.compress(subset, level=9)).decode(), OBJECTIVES=fit.OBJECTIVES)
    identity = ('from collections import Counter\nfrom functools import lru_cache\n'
                + functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)))
    parts = [getsource(getattr(prior, n)) for n in ('checked', 'digest', 'emit', 'hill', 'mounted')]
    parts += [getsource(base['first_formula_slots']), getsource(orders)]
    if scoring:
        label = json.loads((REFERENCES / '075-e180121-catalog-pool-2026-11-28.json').read_bytes())
        if label['scorer_status'] != 'COMPLETE' or label['label_seal']['query_sha256'] != prior.QUERY:
            raise ValueError('Stock E180121 score-only label provenance changed')
        labels = dict(ref=label['scorer'], seal=label['result']['score_only_label_seal_sha256'],
                      table=label['label_seal']['label_sha256'])
        const['CONTROL'], const['CONTROL_PIN'] = stock_control()
        parts += [functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(group_report), getsource(grade)]
        mounts, slug = [prediction_ref, labels['ref']], SLUG+'-score'
        prediction = dict(ref=prediction_ref, pin=prediction_seal)
        call, artifacts = f'grade(out, {pins!r}, {prediction!r}, {labels!r})', [RESULT, ROWS]
    else:
        const.update({name: getattr(fit, name) for name in (
            'FIT_SEAL', 'SEED', 'EPOCHS', 'PEAKS', 'BINS', 'BIN_WIDTH', 'WIDTH', 'FINGERPRINT', 'BATCH')})
        const['PILOT'] = inventory.PILOT
        parts += [getsource(prior.blind_query), getsource(pairs.read_scans), getsource(pairs.matching_donors)]
        parts += [getsource(x) for x in (inventory.nature, fit.binned, fit.network, load_models, token_batches,
                                         fingerprints, predict)]
        mounts, slug = [prior.BLIND, fit_ref], SLUG
        call, artifacts = f'predict(out, {pins!r})', [PREDICTIONS, SEAL]
    header = ('import csv,json,re,subprocess,sys,tempfile,zlib\nfrom base64 import b64decode\n'
              'from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
              'from hashlib import sha256\nfrom pathlib import Path\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    launch = f"""with tempfile.TemporaryDirectory(prefix='native-objective-e180121-') as folder:
    (Path(folder)/'c39_request_cache.py').write_text({identity!r})
    sys.path.insert(0,folder)
    from c39_request_cache import identity_function
    {call}
"""
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{k}={v!r}' for k, v in const.items()), *parts, launch))
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=mounts, docker_image=fit.IMAGE)
    meta = out / 'kernel-metadata.json'
    meta.write_text(json.dumps(metadata, indent=2)+'\n')
    return dict(ref=metadata['id']+'/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(meta.read_bytes()).hexdigest(), mounts=mounts, artifacts=artifacts,
                candidate_payload_sha256=const['CANDIDATE_PIN'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--fit-ref', required=True)
    cli.add_argument('--fit-seal', required=True)
    cli.add_argument('--train-seal', required=True)
    cli.add_argument('--prediction-ref')
    cli.add_argument('--prediction-seal')
    cli.add_argument('--candidate-dir', type=Path, default=Path('/private/tmp/enveda-e180-archive-check'))
    print(json.dumps(build(**vars(cli.parse_args()))))
