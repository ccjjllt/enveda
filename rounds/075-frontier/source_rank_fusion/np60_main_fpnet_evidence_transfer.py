"""Transfer calibrated native fingerprint evidence to the exact NP60 v4 Main head."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import los_np60_fpnet_cache as np_input
import native_head_fpdep as fp
import np60_c34_reserve_transfer as np60
from np60_v4_main_head_partitions import formula
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-np60-main-fpnet-evidence'
STEM = 'np60_main_fpnet_evidence'
PROTOCOL = ('Same immutable v4 candidate order and protection. Only originally protonated-only queries and verified '
            'Main branch structures absent from archived C34/C41. Compare the head with candidates of the same neutral '
            'formula in original rank 2 or in ranks 2–5. Main256 fit-only labels rederive the original per-bit '
            'calibration. Freeze separate confidence cutoffs from out-of-fold Main residual evidence, without E1 '
            'features. Apply each cutoff unchanged to real, zero and real-minus-zero evidence. The primary decision '
            'is rank-2 real-minus-zero. Only transpose the original head and its chosen challenger.')
ARMS = tuple(f'{size}_{view}' for size in ('rank2', 'head') for view in ('residual', 'real', 'zero'))
GRID = (0., .05, .1, .2, .4, .8, 1.6, 3.2, 8., 17.)
PRIMARY = 'rank2_residual'
PRIOR_ARMS = ('native', 'half', 'shuffled_half')


def bound(inputs, ref, file, pin):
    return checked(mounted(inputs, file, ref.split('/')[1]), pin)


def digest_json(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def candidates(slates, encode):
    import numpy as np

    stock = slates[:HEAD]
    if not stock or stock[0] is None:
        return {}
    formula0 = formula(stock[0])
    bits = [encode(s) if s is not None and formula0 and formula(s) == formula0 else None for s in stock]
    if not bits or bits[0] is None:
        return {}
    return {i: value for i, value in enumerate(bits) if value is not None}


def evidence(eligible, real, zero, state, full):
    import numpy as np
    from scipy.special import expit, logit

    positions = sorted(eligible) if full else [i for i in (0, 1) if i in eligible]
    if len(positions) < 2:
        return {}, 0
    flags = np.stack([eligible[i] for i in positions])
    prevalence = flags.mean(0)
    importance = prevalence * (1. - prevalence) * state['reliability']
    possible = np.flatnonzero(importance > 0.)
    selected = possible[np.lexsort((possible, -importance[possible]))[:BIT_LIMIT]]
    if not len(selected):
        return {}, 0
    flags = flags[:, selected].astype(bool)
    prior_logit = logit(state['prior'][selected].clip(PROB_EPS, 1. - PROB_EPS))

    def view(logits):
        x = (logits[selected] - state['center'][selected]).clip(-15., 15.)
        posterior = expit(state['intercept'][selected] + state['slope'] * x).clip(PROB_EPS, 1. - PROB_EPS)
        score = flags @ (logit(posterior) - prior_logit)
        return ((score - score[0]) / np.sqrt(len(selected))).clip(-8., 8.)

    actual, empty = view(real), view(zero)
    return {name: {i + 1: float(value) for i, value in zip(positions[1:], values[1:], strict=True)}
            for name, values in (('real', actual), ('zero', empty), ('residual', actual - empty))}, len(selected)


def select(margin, threshold):
    if not margin:
        return 0
    slot = max(margin, key=lambda i: (margin[i], -i))
    return slot if margin[slot] > threshold else 0


def swapped(rank, slot):
    return slot if slot and rank == 1 else 1 if slot and slot == rank else rank


def rr(rank):
    return 1. / rank if rank else 0.


def calibrate(inputs, pins, identify):
    import numpy as np

    if any(any(inputs.rglob(name)) for name in ('native_head_validation_labels.json', 'native_head_training_labels.json',
                                               'np60_labels.parquet', 'score_labels.parquet')):
        raise ValueError('NP60 or Main-validation outcomes must not be mounted')
    fit = role_labels(inputs, pins['fit'], 'fit', identify)
    main = read_main(inputs, pins['main'])
    ids, real, zero, _, bits, seal = read_capture(inputs, pins['main'], pins['logits'])
    if not fit.keys() <= set(ids) or pins['main']['blind']['ref'] != seal['source']['blind']['ref']:
        raise ValueError('Calibration target and spectral roster differ')
    encode = fingerprint_encoder(inputs, bits, seal)
    index = {mid: i for i, mid in enumerate(ids)}
    groups = sorted({row['scaffold_component'] for row in fit.values()},
                    key=lambda group: (sha256(f'main-aux-v1/{group}'.encode()).hexdigest(), group))
    folds = {group: i % FOLDS for i, group in enumerate(groups)}
    fold_of = {mid: folds[row['scaffold_component']] for mid, row in fit.items()}
    truth = {mid: encode(row['truth_smiles']) for mid, row in fit.items()}
    if any(value is None for value in truth.values()):
        raise ValueError('Missing original fit-only fingerprint')
    slates = {mid: row['main'] for mid, row in main.items() if mid in fit}
    matrix = {}
    ranks = {}
    for mid, slate in slates.items():
        keys = [identify(s) for s in slate]
        target = identify(fit[mid]['truth_smiles'])
        ranks[mid] = keys.index(target) + 1 if target in keys else 0
        similarity = main[mid]['library_similarity']
        if isinstance(similarity, (int, float)) and isfinite(similarity) and similarity < LIBRARY_MAX:
            counts = Counter(keys)
            matrix[mid] = candidates([s if key is not None and counts[key] == 1 else None
                                      for s, key in zip(slate, keys, strict=True)], encode)

    def state_for(mids):
        return fit_evidence(real[[index[mid] for mid in mids]], np.stack([truth[mid] for mid in mids]))

    validation = {'rank2': {}, 'head': {}}
    for fold in range(FOLDS):
        state = state_for(sorted(mid for mid in fit if fold_of[mid] != fold))
        for mid, eligible in matrix.items():
            if fold_of[mid] != fold:
                continue
            i = index[mid]
            for size in validation:
                scores, _ = evidence(eligible, real[i], zero[i], state, size == 'head')
                validation[size][mid] = scores.get('residual', {})
    cutoffs, grids = {}, {}
    for size, control in validation.items():
        proposals = [(threshold, {mid: select(scores, threshold) for mid, scores in control.items()})
                     for threshold in GRID]
        grid = [dict(threshold=th, changes=sum(bool(slot) for slot in selected.values()),
                     delta=fsum(rr(swapped(ranks[mid], slot)) - rr(ranks[mid]) for mid, slot in selected.items()) / len(fit))
                for th, selected in proposals]
        cutoffs[size] = max(grid, key=lambda row: (row['delta'], row['threshold']))['threshold']
        grids[size] = grid
    state = state_for(sorted(fit))
    parameter_sha = {k: sha256(state[k].tobytes()).hexdigest() for k in ('prior', 'intercept', 'center', 'reliability')}
    anchor_path = bound(inputs, pins['anchor']['ref'], ANCHOR_SEAL, pins['anchor']['seal'])
    anchor = json.loads(anchor_path.read_bytes())
    model = json.loads(checked(anchor_path.with_name(ANCHOR_MODEL), anchor['artifacts'][ANCHOR_MODEL]).read_bytes())
    if (anchor['fit_seal_sha256'] != pins['fit']['seal_sha256'] or anchor['input_logits'] != pins['logits']
            or parameter_sha != model['parameter_sha256'] or state['slope'] != model['marginal_slope']):
        raise ValueError('Re-estimated native per-bit parameters do not match the published calibration')
    return state, cutoffs, grids, encode, bits, len(matrix), parameter_sha


def np60_archives(inputs, pins):
    pin = pins['np60']
    archive = bound(inputs, ARCHIVE, ARCHIVE_SEAL, pin['archive'])
    seal = json.loads(archive.read_bytes())
    if (seal['status'] != 'sealed' or seal['queries'] != CASES or seal['queries_sha256'] != pin['query']):
        raise ValueError('The archived GPU C34 peak/candidate roster differs')
    contents = {name: json.loads(checked(archive.with_name(name), value).read_bytes())
                for name, value in pin['inputs'].items()}
    replay = bound(inputs, JOINT, JOINT_SEAL, pin['joint'])
    joint = json.loads(replay.read_bytes())
    if (joint['status'] != 'sealed' or joint['cases']['np60'] != CASES
            or joint['source_pins']['np60']['gpu_seal'] != pin['archive']
            or joint['source_pins']['np60']['query_sha256'] != pin['query']
            or joint['prediction_sha256'] != pin['joint_orders']):
        raise ValueError('The NP60 terminal v4 orders differ from the original GPU archive')
    orders = json.loads(checked(replay.with_name(JOINT_PREDICTIONS), pin['joint_orders']).read_bytes())
    return contents, orders['predictions']['np60'], orders['actions']['np60']


def predict(inputs, out, pins, query):
    import torch

    torch.set_num_threads(4)
    identify = identity_function()
    state, cutoffs, grid, encode, bits, fit_eligible, parameters = calibrate(inputs, pins, identify)
    contents, terminal, actions = np60_archives(inputs, pins)
    raw = contents['pc_lists.json']
    branches = contents['four_source_lists.json']
    c41 = contents['e004_candidate_inputs.json']['pubchem']
    library = contents['final_top5_c41_provenance.json']['library']
    bank, coordinates, chem, _ = acquire_models(inputs, pins['logits']['model_source'], ASSETS_REF, pins['fold'])
    if not np.array_equal(bits, coordinates):
        raise ValueError('Target and calibration fingerprint coordinates differ')
    with TemporaryDirectory(prefix='np60-main-residual-') as scratch:
        path = Path(scratch) / 'test.parquet'
        path.write_bytes(zlib.decompress(base64.b85decode(query)))
        scans = observations(checked(path, pins['np60']['query']), raw, chem)
    if not (len(scans) == CASES and sum(map(len, scans.values())) == SCANS
            and set(scans) == set(terminal) == set(actions) == set(branches) == set(library)):
        raise ValueError('The original anonymous candidate, acquisitions, and v4 protection rosters disagree')
    predictions = {}
    counts = Counter()
    with torch.inference_mode():
        for mid, case in sorted(terminal.items()):
            slate = case['joint_unrestricted']
            ids = list(map(identify, slate))
            protected = actions[mid]['protected']
            if (not 1 <= len(slate) <= BUDGET or None in ids or len(set(ids)) != len(ids)
                    or type(protected) is not bool or (protected and slate != case['stock'])):
                raise ValueError(f'Invalid terminal membership or protection at {mid}')
            similarity = library[mid]
            guard = protected or not isinstance(similarity, (int, float)) or not isfinite(similarity) or similarity >= LIBRARY_MAX
            roles = {scan['adduct'] for scan in scans[mid]}
            native_main = {identify(s) for s in branches[mid]['main']}
            pubchem = {identify(s) for s in branches[mid]['pubchem'] + raw[mid].get('pc', []) + c41.get(mid, {}).get('pc', [])}
            eligible = {} if guard or roles != {'[M+H]+'} else candidates(
                [s if key in native_main and key not in pubchem else None
                 for s, key in zip(slate, ids, strict=True)], encode)
            counts.update(protected=int(guard), protonated_only=int(roles == {'[M+H]+'}),
                          full_candidate_views=int(len(eligible) >= 2), rank2_candidate_views=int(1 in eligible))
            choices = dict.fromkeys(ARMS, 0)
            diagnostics = {}
            if len(eligible) >= 2:
                measured = molecule_logits(bank, scans[mid])
                empty = zero_molecule_logits(bank, [dict(s, mz=np.empty(0), it=np.empty(0)) for s in scans[mid]])
                if not all(row.shape == (N_BITS,) and np.isfinite(row).all() for row in (measured, empty)):
                    raise ValueError(f'The three-checkpoint output changed at {mid}')
                for size in cutoffs:
                    scores, bit_count = evidence(eligible, measured, empty, state, size == 'head')
                    diagnostics[size] = dict(bits=bit_count, margins=scores)
                    for view, margin in scores.items():
                        arm = f'{size}_{view}'
                        choices[arm] = select(margin, cutoffs[size])
            for arm, slot in choices.items():
                counts[f'{arm}_actions'] += bool(slot)
            predictions[mid] = dict(v4=slate, guarded=guard, protonated_only=roles == {'[M+H]+'},
                                    choices=choices, eligible=[i + 1 for i in eligible if i > 0], diagnostics=diagnostics)
    out.mkdir(parents=True, exist_ok=True)
    body = write_json(out / (STEM + '_predictions.json'), predictions)
    write_json(out / (STEM + '_seal.json'), dict(status='sealed', cases=CASES, scans=SCANS, requested_models=3,
                                                competition_submission=False, no_target_labels=True,
                                                protocol=PROTOCOL, primary=PRIMARY, arms=list(ARMS), counts=counts,
                                                fit_only_rows=256, fit_eligible=fit_eligible,
                                                cutoff=cutoffs, cutoff_grid=grid, parameter_sha256=parameters,
                                                source_pins=pins, predictions_sha256=body))


def grade(inputs, out, ref, pin, label_bytes, controls, prior):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    if sha256(label_bytes).hexdigest() != LABEL_PIN:
        raise ValueError('Exact independent NP60 outcome labels changed')
    label = pq.read_table(BytesIO(label_bytes), columns=['molecule_id', 'truth_smiles', 'truth_key', 'scaffold', 'source']).to_pylist()
    source = bound(inputs, ref, STEM + '_seal.json', pin)
    seal = json.loads(source.read_bytes())
    rows = json.loads(checked(source.with_name(STEM + '_predictions.json'), seal['predictions_sha256']).read_bytes())
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['scans'] != SCANS or seal['requested_models'] != 3
            or seal['primary'] != PRIMARY or seal['arms'] != list(ARMS) or seal['protocol'] != PROTOCOL
            or seal['no_target_labels'] is not True or seal['competition_submission'] is not False
            or len(label) != CASES or set(rows) != set(controls) or set(rows) != set(prior)
            or {r['molecule_id'] for r in label} != set(rows)):
        raise ValueError('Expected the unchanged independent true-target grade roster')
    identify = identity_function()
    output = []
    for entry in label:
        mid = entry['molecule_id']
        record = rows[mid]
        keys = [identify(s) for s in record['v4']]
        target = identify(entry['truth_smiles'])
        rank = keys.index(target) + 1 if target in keys else 0
        if (None in keys or len(set(keys)) != len(keys) or target is None or target[0] != entry['truth_key']
                or rank != controls[mid][3] or (controls[mid][4] and not record['guarded']) or prior[mid]['v4'] != rank):
            raise ValueError(f'Exact independent v4 control failed at {mid}')
        result = dict(molecule_id=mid, source=entry['source'], scaffold=entry['scaffold'],
                      protonated_only=record['protonated_only'], covered=bool(record['eligible']), v4=rank)
        for arm, slot in record['choices'].items():
            if slot and (record['guarded'] or not record['protonated_only'] or slot not in record['eligible']
                         or not 2 <= slot <= HEAD or (arm.startswith('rank2') and slot != 2)):
                raise ValueError(f'A transposition escaped its fixed primary or sensitivity scope at {mid}/{arm}')
            result[arm], result[arm + '_slot'] = swapped(rank, slot), slot
        result.update({arm: prior[mid][arm] for arm in PRIOR_ARMS})
        output.append(result)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / (STEM + '_rows.csv')
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)

    def metrics(group):
        if not group:
            return None
        pairs = {arm: summary(group, arm, 'v4') for arm in ('v4', *ARMS, *PRIOR_ARMS)}
        for size in ('rank2', 'head'):
            pairs[size + '_residual_vs_zero'] = summary(group, size + '_residual', size + '_zero')
            pairs[size + '_real_vs_zero'] = summary(group, size + '_real', size + '_zero')
        return pairs

    write_json(out / (STEM + '_result.json'), dict(status='scored', cases=CASES, primary=PRIMARY, prediction_ref=ref,
                                                   prediction_seal_sha256=pin, policy=PROTOCOL, cutoff=seal['cutoff'],
                                                   competition_submission=False, candidate_count_unchanged=True,
                                                   rows_sha256=digest(csv_path), counts=seal['counts'], overall=metrics(output),
                                                   by_source={s: metrics([r for r in output if r['source'] == s])
                                                              for s in sorted({r['source'] for r in output})},
                                                   covered=metrics([r for r in output if r['covered']]),
                                                   limitations='Exact NP60 development replay, unitless collision energy retained as missing, '
                                                               'native C34 pretraining exposure unresolved. Zero peaks is a null, '
                                                               'not evidence about near-mass wrong spectra.'))


def build(out, donor, label_source, prediction_ref, prediction_seal):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('STEM', 'ARMS', 'GRID', 'PRIMARY', 'PROTOCOL', 'PRIOR_ARMS')}
    constants.update({k: getattr(np60, k) for k in ('ARCHIVE', 'ARCHIVE_SEAL', 'JOINT', 'JOINT_SEAL', 'JOINT_PREDICTIONS',
                                                    'CASES', 'BUDGET', 'LABEL_PIN')})
    constants.update({k: getattr(fp, k) for k in ('MAIN_SEAL', 'MAIN_ROWS', 'LOGIT_SEAL', 'LOGIT_ARRAY', 'LOGIT_PAIRS',
                                                 'ASSETS_REF', 'ROLE_SEAL', 'HEAD', 'FOLDS', 'BIT_LIMIT', 'LIBRARY_MAX',
                                                 'MIN_BIT_COUNT', 'PROB_EPS', 'BIT_PIN', 'CHECKPOINTS', 'N_BITS')})
    constants.update(SCANS=np_input.SCANS, ANCHOR_SEAL=fp.SEAL, ANCHOR_MODEL=fp.MODEL)
    prelude = ('import base64,csv,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO\n'
               'from math import fsum,isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
               'import numpy as np\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    parts = [functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
             functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
             *(getsource(f) for f in (bound, swapped, rr))]
    datasets = [common['WHEEL'] + '/1']
    if prediction_ref is None:
        def receipt(name):
            result = json.loads((REFS / f'075-{name}-2026-11-29.json').read_bytes())
            if result['status'] != 'VERIFIED':
                raise ValueError(f'Unverified prerequisite {name}')
            return result

        role, main, logits, anchor, prior = [receipt(name) for name in ('native-head-training-label-split',
                     'native-head-main-listwise', 'native-head-c34-logits', 'native-head-fpdep', 'np60-v4-main-head-fp')]
        partition = role['partitions']['fit']
        blind = main['native_seal']['blind']
        roster = receipt('native-head-training-roster')['verified']['blind']['seal']
        isolated = roster['isolation']['np60']
        if (roster['roster_sha256'] != blind['roster_sha256'] or isolated['sha256'] != np60.LABEL_PIN
                or isolated['official_raw_and_core'] is not True or isolated['cases'] != 60):
            raise ValueError('Require exact external target identity, alias and scaffold holdout')
        pins = dict(fit=partition, main=dict(ref=main['native_ref'], pin=main['native_seal_sha256'], blind=blind,
                                            rows_sha256=main['native_seal']['artifacts'][fp.MAIN_ROWS]),
                    logits=dict(ref=logits['ref'], pin=logits['seal_sha256'], model_source=logits['seal']['model_source']),
                    anchor=dict(ref=anchor['result']['predict_ref'], seal=anchor['fit_seal_sha256']),
                    fold=logits['seal']['source']['fold'], np60=prior['prediction']['source_pins'])
        query, helper = np_input.notebook_inputs(donor)
        merge = "mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])"
        if helper.count(merge) != 1:
            raise ValueError('Original native peak merge site moved')
        zero = helper.replace('def molecule_logits(', 'def zero_molecule_logits(', 1).replace(
            merge, 'mm, ii = np.empty(0, np.float64), np.empty(0, np.float64)', 1)
        constants['SPECTRUM_FIELDS'] = ('molecule_id', 'precursor_mz', 'adduct', 'ionization_mode',
                                        'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities')
        asset_source = HERE.parent / 'e180_holdout/native_adduct_fpnet_features.py'
        parts.extend((functions(asset_source, ('locate', 'acquire_models')),
                      functions(HERE / 'native_head_listwise.py', ('ids_hash', 'role_labels')),
                      functions(HERE / 'native_head_main_portable.py', ('read_main',)),
                      *(getsource(f) for f in (fp.read_capture, fp.fingerprint_encoder, fp.fit_evidence, formula,
                                               candidates, evidence, select, calibrate, np60_archives, predict)),
                      'import pandas as pd', functions(HERE.parent / 'virtual_np/score.py', ('observations',)),
                      helper, zero))
        mounts = [pins['fit']['ref'], pins['main']['ref'], pins['logits']['ref'], pins['anchor']['ref'], np60.ARCHIVE, np60.JOINT]
        datasets = [fp.ASSETS_REF, pins['fold'], *datasets]
        call = f'predict(inputs,out,{pins!r},{query!r})'
        slug, outputs = SLUG, [STEM + '_seal.json', STEM + '_predictions.json']
    else:
        import csv
        if (not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', prediction_ref)
                or not re.fullmatch('[0-9a-f]{64}', prediction_seal or '')):
            raise ValueError('Require the exact successful blind prediction role')
        packed = common['pack'](np60.label_bytes(label_source))[0]
        prior = json.loads((REFS / '075-np60-v4-main-head-fp-2026-11-29.json').read_bytes())
        previous = (REFS / prior['rows']).read_bytes()
        if sha256(previous).hexdigest() != prior['result']['rows_sha256']:
            raise ValueError('The independent historical FPNet placement audit differs')
        prior_rows = {r['molecule_id']: {arm: int(r[arm]) for arm in ('v4', *PRIOR_ARMS)}
                      for r in csv.DictReader(previous.decode().splitlines())}
        mounts = [prediction_ref]
        parts.extend((functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(grade)))
        call = (f'grade(inputs,out,{prediction_ref!r},{prediction_seal!r},zlib.decompress(base64.b64decode({packed!r})),'
                f'{np60.controls()!r},{prior_rows!r})')
        slug, outputs = SLUG + '-score', [STEM + '_result.json', STEM + '_rows.csv']
    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{k}={v!r}' for k, v in constants.items()), *parts, call)) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=datasets, docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', mounts=mounts, datasets=datasets, outputs=outputs,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--donor', type=Path, default=Path('/private/tmp/enveda-075-0511-np60-native-top5/experiment.ipynb'))
    cli.add_argument('--label-source', type=Path, default=np60.LABEL_SOURCE)
    cli.add_argument('--prediction-ref')
    cli.add_argument('--prediction-seal')
    print(json.dumps(build(**vars(cli.parse_args()))))
