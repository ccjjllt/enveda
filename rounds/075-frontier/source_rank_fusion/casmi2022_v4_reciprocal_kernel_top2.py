"""Transfer the frozen measured-spectrum kernel to the exact CASMI v4 top two."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as parent
from casmi2022_v4_native_ce import AUDIT, AUDIT_REF, AUDIT_ROWS
import cr1_official_train_inventory as inventory
import massformer_mona_casmi as physical
import messar_casmi_top2 as original_score
import native_reciprocal_kernel as kernel
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-v4-reciprocal-kernel-top2'
SCORE_SLUG = 'enveda-075-casmi22-v4-reciprocal-kernel-top2-score'
FIT_REF = f'jiyujia/{kernel.FIT_SLUG}/1'
SEAL = 'casmi2022_v4_reciprocal_kernel_top2_seal.json'
PREDICTION = 'casmi2022_v4_reciprocal_kernel_top2_predictions.json'
RESULT = 'casmi2022_v4_reciprocal_kernel_top2_result.json'
RANKS = 'casmi2022_v4_reciprocal_kernel_top2_ranks.csv'
PRIMARY = 'endpoint_002'
MARGIN = 0.02
ARMS = ('stock', PRIMARY, 'endpoint_0', 'endpoint_zero', 'endpoint_wrong_002',
        'reciprocal_002', 'shuffled_002')
POLICY = ('Fix the literal v4 first two of the same single-component neutral formula and the original weak-library '
          'guard. Require both candidate masses and a measured protonated precursor to agree within 10 ppm. '
          'Use the original fragment and loss binning and inventory Morgan R2 1024 after tautomer canonicalization. '
          'Kernel margin is score(second) minus score(first). Primary swap if endpoint margin is greater than 0.02. '
          'Controls are endpoint greater than zero, a zero-intensity spectrum, the reciprocal and shuffled fit arms, '
          'and actual distinct measured HF/HCD spectra with the same reported eV and within 10 ppm, when available. '
          'Fit on the separately sealed 665 pairs only. Grade the original strict 42 without tuning.')


def measured_spectra(rows, acquisitions):
    import numpy as np

    usable, energies, signatures = {}, {}, {}
    for row, acquisition in zip(rows, acquisitions, strict=True):
        mid, precursor = row['molecule_id'], row['precursor_mz']
        mz = np.asarray(row['ms2_mzs'], dtype=np.float64)
        intensity = np.asarray(row['ms2_normalized_intensities'], dtype=np.float64)
        if (not isfinite(precursor) or precursor <= 0 or mz.ndim != 1 or mz.shape != intensity.shape
                or np.count_nonzero(np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)) < 4):
            continue
        usable[mid] = row
        signatures[mid] = sha256(mz.tobytes() + intensity.tobytes()).hexdigest()
        energy = acquisition['mzml_collision_energy_electronvolt']
        if (acquisition['audit_status'] == 'verified' and acquisition['instrument_model_accession'] == 'MS:1002523'
                and acquisition['activation_accession'] == 'MS:1000422' and energy):
            normalized = float(energy)
            if isfinite(normalized) and normalized > 0:
                energies[mid] = normalized
    return usable, energies, signatures


def row_matrix(requests):
    import numpy as np
    from scipy.sparse import csr_matrix

    products = [binned(row, precursor) if row is not None else
                (np.zeros(2 * PEAKS, dtype=np.int32), np.zeros(2 * PEAKS, dtype=np.float32))
                for row, precursor in requests]
    ids = np.stack([row[0] for row in products])
    weights = np.stack([row[1] for row in products])
    i, j = np.nonzero(ids)
    physical = csr_matrix((weights[i, j], (i, ids[i, j] - 1)), shape=(len(ids), 2 * BINS), dtype=np.float64)
    norms = np.sqrt(physical.multiply(physical).sum(axis=1).A1)
    if any((row is None) != (norm == 0) or not np.isfinite(norm)
           for (row, _), norm in zip(requests, norms, strict=True)):
        raise ValueError('The authentic scan binning or explicit empty spectrum changed')
    return physical.multiply(np.divide(1., norms, out=np.zeros_like(norms), where=norms > 0)[:, None]).tocsr()


def blind(inputs, out, pins):
    import numpy as np
    from rdkit import DataStructs, RDLogger

    if list(inputs.rglob(LABEL_FILE)):
        raise ValueError('Blind CASMI predictions must not mount answer keys')
    RDLogger.DisableLog('rdApp.*')
    original = read_parent(inputs)
    rows = read_queries(inputs, original)
    acquisitions = read_acquisition(inputs, pins['audit_sha256'], rows)
    scans, energies, signatures = measured_spectra(rows, acquisitions)
    path = mounted(inputs, FIT_REF, MANIFEST)
    fitted = json.loads(checked(path, pins['fit_sha256']))
    if (fitted['status'] != 'sealed' or fitted['scope'] != 'fit_only' or fitted['train_pairs'] != 665
            or fitted['formula_count'] != 513 or fitted['policy'] != FIT_POLICY or fitted['ridge'] != RIDGE
            or fitted['weights']['sha256'] != pins['weights_sha256'] or fitted['competition_submission']):
        raise ValueError('Different frozen fitting scope or kernel')
    weights_path = path.with_name(WEIGHTS)
    if sha256(weights_path.read_bytes()).hexdigest() != pins['weights_sha256'] or weights_path.stat().st_size != fitted['weights']['bytes']:
        raise ValueError('Kernel weights differ from the verified fit')

    describe = nature()
    predictions, selected, requests, deltas = {}, [], [], []
    for mid, inherited in original.items():
        stock, guarded = inherited['v4'], inherited['guarded']
        record = predictions[mid] = dict(status='protected', guarded=guarded, donor=None,
                                         energy_ev=energies.get(mid), actions=dict.fromkeys(ARMS[1:], 0))
        if not guarded:
            continue
        if mid not in scans:
            record['status'] = 'unsupported_scan'
            continue
        precursor = scans[mid]['precursor_mz']
        pair = list(map(describe, stock[:2]))
        if (len(pair) != 2 or None in pair or pair[0][0] == pair[1][0] or pair[0][3] != pair[1][3]
                or any(abs(p[4] + PROTON - precursor) > precursor * 1e-5 for p in pair)):
            record['status'] = 'unsupported_head'
            continue
        chemistry = np.zeros((2, FINGERPRINT), dtype=np.float64)
        for dense, provider in zip(chemistry, pair, strict=True):
            DataStructs.ConvertToNumpyArray(provider[6], dense)
        norms = np.linalg.norm(chemistry, axis=1)
        if np.any(norms == 0):
            record['status'] = 'empty_fingerprint'
            continue
        chemistry /= norms[:, None]
        donor = None
        if mid in energies:
            allowed = [(abs(scans[other]['precursor_mz'] - precursor), other) for other in energies
                       if other != mid and signatures[other] != signatures[mid] and energies[mid] == energies[other]
                       and abs(scans[other]['precursor_mz'] - precursor) <= precursor * 1e-5]
            if allowed:
                donor = min(allowed)[1]
        record.update(status='scored', donor=donor)
        selected.append(mid)
        requests.extend(((scans[mid], precursor), (scans.get(donor), precursor)))
        deltas.append(chemistry[1] - chemistry[0])

    if selected:
        real = row_matrix(requests)
        chemistry = np.stack(deltas)
        with np.load(weights_path, allow_pickle=False) as weights:
            margins = predict_margins(real, chemistry, weights)
            empty = predict_margins(real * 0, chemistry, weights)
        if any(not np.isfinite(a).all() for a in margins.values()) or any(np.any(a) for a in empty.values()):
            raise ValueError('Real or empty spectrum kernel output is invalid')
        for i, mid in enumerate(selected):
            record = predictions[mid]
            endpoint = float(margins['endpoint'][i, 0])
            # The paired fit evaluator flips the sign for its second scan. Both CASMI scans use second minus first.
            wrong = -float(margins['endpoint'][i, 1]) if record['donor'] is not None else None
            reciprocal = float(margins['reciprocal'][i, 0])
            shuffled = float(margins['shuffled_alignment'][i, 0])
            record['margins'] = dict(endpoint=endpoint, wrong=wrong, reciprocal=reciprocal, shuffled=shuffled, zero=0.)
            record['actions'] = dict(endpoint_002=int(endpoint > MARGIN), endpoint_0=int(endpoint > 0.),
                                     endpoint_zero=0, endpoint_wrong_002=int(wrong is not None and wrong > MARGIN),
                                     reciprocal_002=int(reciprocal > MARGIN), shuffled_002=int(shuffled > MARGIN))
    counts = dict(status=dict(Counter(r['status'] for r in predictions.values())),
                  actions={arm: sum(r['actions'][arm] for r in predictions.values()) for arm in ARMS[1:]},
                  paired=sum(r['donor'] is not None for r in predictions.values()), verified_hf_ev=len(energies))
    payload = commit_json(out / PREDICTION, predictions)
    commit_json(out / SEAL, dict(status='sealed', cases=CASES, parent_pin=PARENT_PIN, query_pin=QUERY_PIN,
                                 pins=pins, no_labels=True, competition_submission=False, policy=POLICY,
                                 primary=PRIMARY, payload_sha256=payload, counts=counts))
    print(json.dumps(counts), flush=True)


def summarize(grades):
    if not grades:
        return dict(cases=0)
    metrics = {}
    for arm in ARMS:
        metrics[arm] = dict(mrr25=fsum(1 / row[arm] for row in grades if row[arm]) / len(grades),
                            top1=sum(row[arm] == 1 for row in grades), top25=sum(bool(row[arm]) for row in grades),
                            gains=sum(row[arm] == 1 and row['stock'] == 2 for row in grades),
                            losses=sum(row[arm] == 2 and row['stock'] == 1 for row in grades),
                            swaps=sum(row.get(arm + '_action', 0) for row in grades))
    intervals = {arm: paired_scaffold_interval(grades, arm) for arm in ARMS[1:]}
    if all(r['paired'] for r in grades):
        intervals['real_vs_wrong'] = paired_scaffold_interval(grades, 'real_vs_wrong')
    return dict(cases=len(grades), stock_top_two=sum(r['stock'] in (1, 2) for r in grades),
                stock_second=sum(r['stock'] == 2 for r in grades), metrics=metrics, paired_delta=intervals)


def grade(inputs, out, prediction_ref, prediction_pin, pins):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = mounted(inputs, prediction_ref, SEAL)
    seal = json.loads(checked(path, prediction_pin))
    expected = dict(status='sealed', cases=CASES, parent_pin=PARENT_PIN, query_pin=QUERY_PIN, pins=pins,
                    primary=PRIMARY, policy=POLICY, no_labels=True, competition_submission=False)
    if any(seal[key] != value for key, value in expected.items()):
        raise ValueError('Invalid independent measured kernel prediction')
    rows = json.loads(checked(path.with_name(PREDICTION), seal['payload_sha256']))
    original = read_parent(inputs)
    path = mounted(inputs, EXPOSURE, EXPOSURE_FILE)
    exposure = json.loads(checked(path, EXPOSURE_PIN))
    eligible = exposure['eligible_ids']
    held = set(json.loads(checked(path.with_name(eligible['file']), eligible['sha256'])))
    if (exposure['status'] != 'AUDITED' or len(held) != 42 or exposure['blind_roster_sha256'] != ROSTER_PIN):
        raise ValueError('Expected the fixed CASMI exposure roster')
    path = mounted(inputs, LABEL_REF, LABEL_MANIFEST)
    labels = json.loads(checked(path, LABEL_MANIFEST_PIN))
    if labels['status'] != 'sealed' or labels['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN:
        raise ValueError('Expected the independent CASMI answer asset')
    targets = list(csv.DictReader(StringIO(checked(path.with_name(LABEL_FILE), LABEL_PIN).decode())))
    if list(rows) != list(original) or [r['molecule_id'] for r in targets] != list(original):
        raise ValueError('The anonymous, prediction and grade rosters differ')
    path = mounted(inputs, BASE_SCORE_REF, SCORE_FILE)
    prior = json.loads(checked(path, BASE_SCORE_PIN))
    if (prior['prediction_seal_sha256'] != PARENT_PIN or prior['cases'] != 42
            or prior['eligible_ids_sha256'] != eligible['sha256']):
        raise ValueError('Different exact v4 scoring scope')
    baseline_rows = list(csv.DictReader(StringIO(checked(path.with_name(RANKS_FILE), prior['ranks_sha256']).decode())))
    baseline = {r['molecule_id']: int(r['v4']) for r in baseline_rows}
    if len(baseline_rows) != 42 or held != baseline.keys():
        raise ValueError('Different sealed v4 baseline roster')

    identify = identity_function()
    grades = []
    for target in targets:
        mid = target['molecule_id']
        if mid not in held:
            continue
        rec = rows[mid]
        inherited = original[mid]
        candidate_keys = list(map(identify, inherited['v4']))
        key = identify(target['truth_smiles'])
        rank = candidate_keys.index(key) + 1 if key in candidate_keys else 0
        if (key is None or rank != baseline[mid] or inherited['guarded'] != rec['guarded']
                or set(rec['actions']) != set(ARMS[1:]) or rec['actions']['endpoint_zero']):
            raise ValueError(f'Exact v4 rankings or controls changed at {mid}')
        paired = rec['donor'] is not None
        item = dict(molecule_id=mid, status=rec['status'], paired=paired, energy_ev=rec['energy_ev'],
                    scaffold=min(generic_cores(Chem.MolFromSmiles(target['truth_smiles'])), default='__acyclic__'),
                    stock=rank)
        for arm, action in rec['actions'].items():
            if (action not in (0, 1) or (action and (not rec['guarded'] or rec['status'] != 'scored'))
                    or (action and arm == 'endpoint_wrong_002' and not paired)):
                raise ValueError('A head move exceeded the original weak guard or available control')
            item[arm] = 3 - rank if action and rank in (1, 2) else rank
            item[arm + '_action'] = action
            item[arm + '_delta_rr'] = (1 / item[arm] if item[arm] else 0.) - (1 / rank if rank else 0.)
        item['real_vs_wrong_delta_rr'] = item[PRIMARY + '_delta_rr'] - item['endpoint_wrong_002_delta_rr']
        grades.append(item)
    if len(grades) != 42:
        raise ValueError('The independent grade has lost held molecules')
    target = out / RANKS
    with target.open('w', newline='') as handle:
        csv_stream = csv.DictWriter(handle, fieldnames=list(grades[0]), lineterminator='\n')
        csv_stream.writeheader()
        csv_stream.writerows(grades)
    cohorts = dict(all=summarize(grades), available=summarize([r for r in grades if r['status'] == 'scored']),
                   measured=summarize([r for r in grades if r['status'] == 'scored' and r['energy_ev'] is not None]),
                   paired=summarize([r for r in grades if r['paired']]))
    result = dict(status='scored', cases=len(grades), predict_ref=prediction_ref, predict_sha256=prediction_pin,
                  parent_pin=PARENT_PIN, primary=PRIMARY, pins=pins, counts=seal['counts'], cohorts=cohorts,
                  rows_sha256=sha256(target.read_bytes()).hexdigest(), competition_submission=False, policy=POLICY)
    commit_json(out / RESULT, result)
    print(json.dumps(cohorts), flush=True)


def build(out, prediction_pin):
    kernel_receipt = json.loads((REFS / '075-native-reciprocal-kernel-2026-11-29.json').read_bytes())
    audit_receipt = json.loads((REFS / '075-casmi2022-native-ce-audit-2026-11-29.json').read_bytes())
    if (kernel_receipt['status'] != 'VERIFIED' or kernel_receipt['ref'] != FIT_REF
            or kernel_receipt['fit_sha256'] != kernel_receipt['result']['fit']['sha256']
            or kernel_receipt['result']['held_pairs'] != 59 or audit_receipt['status'] != 'VERIFIED'
            or audit_receipt['ref'] != AUDIT_REF):
        raise ValueError('Require the exact measured-pair fit and CASMI acquisition receipts')
    pins = dict(fit_sha256=kernel_receipt['fit_sha256'], weights_sha256=kernel_receipt['fit']['weights']['sha256'],
                audit_sha256=audit_receipt['result_sha256'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: getattr(parent, name) for name in ('BLIND_SEAL', 'PREDICTIONS', 'BLIND_REF', 'BLIND_FILE',
                 'BLIND_PIN', 'QUERY_PIN', 'ROSTER_PIN', 'CASES', 'LABEL_REF', 'LABEL_FILE', 'LABEL_MANIFEST',
                 'LABEL_MANIFEST_PIN', 'LABEL_PIN', 'EXPOSURE_FILE', 'SCORE_FILE', 'RANKS_FILE')}
    constants.update({name: getattr(physical, name) for name in ('PARENT', 'PARENT_PIN', 'EXPOSURE', 'EXPOSURE_PIN', 'PROTON')})
    constants.update({name: getattr(original_score, name) for name in ('BASE_SCORE_REF', 'BASE_SCORE_PIN')})
    constants.update({name: globals()[name] for name in ('FIT_REF', 'SEAL', 'PREDICTION', 'RESULT', 'RANKS', 'ARMS',
                      'PRIMARY', 'MARGIN', 'POLICY', 'AUDIT', 'AUDIT_REF', 'AUDIT_ROWS')})
    constants.update({name: getattr(kernel.paired.base, name) for name in ('BINS', 'BIN_WIDTH', 'PEAKS', 'FINGERPRINT')})
    constants.update(MANIFEST=kernel.MANIFEST, WEIGHTS=kernel.WEIGHTS, RIDGE=kernel.RIDGE, FIT_POLICY=kernel.PROTOCOL,
                     PILOT=inventory.PILOT)
    old = HERE.parent / 'formula_fiddle/msbuddy_casmi_fixed.py'
    sections = [functions(old, ('mounted', 'checked', 'commit_json', 'read_parent'))]
    ref = f'jiyujia/{SLUG}/1'
    if prediction_pin is None:
        sections += [functions(old, ('read_queries',))]
        sections += [getsource(fn) for fn in (physical.read_acquisition, inventory.nature, kernel.paired.base.binned,
                     kernel.predict_margins, measured_spectra, row_matrix, blind)]
        call = f'blind(inputs, out, {pins!r})'
        slug, refs, outputs = SLUG, [FIT_REF, parent.BLIND_REF, physical.PARENT, AUDIT_REF], [SEAL, PREDICTION]
    else:
        sections += [functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                     functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
                     functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ('paired_scaffold_interval',)),
                     getsource(summarize), getsource(grade)]
        call = f'grade(inputs, out, {ref!r}, {prediction_pin!r}, {pins!r})'
        slug, refs, outputs = SCORE_SLUG, [ref, physical.PARENT, physical.EXPOSURE, parent.LABEL_REF,
                                               original_score.BASE_SCORE_REF], [RESULT, RANKS]
    header = ('import os\nos.environ["OPENBLAS_NUM_THREADS"]="4"\nos.environ["OMP_NUM_THREADS"]="4"\n'
              'from collections import Counter, defaultdict\nimport csv, json, random, subprocess, sys\n'
              'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO, StringIO\n'
              'from math import fsum, isfinite\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\n'
              'out=Path("/kaggle/working")')
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                          *sections, call + '\n'))
    compile(runtime, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common['WHEEL'] + '/1'],
                competition_sources=[], kernel_sources=refs, docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), outputs=outputs, mounts=refs, pins=pins)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--prediction-pin')
    args = cli.parse_args()
    if args.prediction_pin and not re.fullmatch('[a-f0-9]{64}', args.prediction_pin):
        cli.error('Supply the verified anonymous prediction SHA-256')
    print(json.dumps(build(**vars(args))))
