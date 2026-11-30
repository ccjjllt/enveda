"""Blind transfer of the frozen hard-isomer 40 eV endpoint kernel to E180121 C41."""

import argparse
from base64 import b64encode
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import sys
import zlib

import native_hard_energy_kernel as fitted
import native_hard_collision_energy as measured
import native_reciprocal_pair_fit as paired
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-hard-anchor-e180121'
SEAL = 'native_hard_anchor_e180121_seal.json'
PREDICTIONS = 'native_hard_anchor_e180121_predictions.json'
RESULT = 'native_hard_anchor_e180121_result.json'
ROWS = 'native_hard_anchor_e180121_rows.csv'
LABELS = 'e180121_score_only_labels.json'
ION_MASS = 1.007276466621
MARGIN = .02
PPM = 10.
ARMS = ('c41', 'measured', 'measured_sign', 'zero', 'wrong', 'wrong_sign')
POLICY = ('Keep literal C41 membership and positions 3–25. Score only its original first two when their distinct '
          'neutral identities have the same first C34 formula, their Morgan R2 1024 similarity is in [.60,1), '
          'and their neutral masses match a measured protonated timsTOF 40 eV scan within 10 ppm. Choose one '
          'valid scan by opaque spectrum ID. Use the frozen hard-fit anchor endpoint kernel to score second minus '
          'first. Swap at the historical fixed margin .02; report the zero-margin sensitivity separately. Choose '
          'the nearest 40 eV donor of another identity within 10 ppm with distinct peaks and use the recipient '
          'precursor. An empty spectrum must retain the stock order. Grade all 121 queries independently with the '
          'fit-excluded identity, alias and generic-scaffold label seal. The C41 archive is the PubChem branch, '
          'not the final ranker or a library guard. No fitting or threshold selection.')


def fit_scope(pins):
    import pyarrow.parquet as pq

    def open_role(spec, name):
        path = mounted(spec['ref'].split('/')[1], name)
        return path, checked(path, spec['sha256'])

    anchor, support = pins['train']['anchor'], pins['train']['sidecar']
    fit_path, fit = open_role(pins['fit'], FIT_MANIFEST)
    anchor_path, anchor_seal = open_role(anchor, DATA_SEAL)
    side_path, side_seal = open_role(support, SIDE_SEAL)
    if (fit['status'] != 'sealed' or fit['scope'] != 'fit_only' or fit['policy'] != FIT_POLICY
            or fit['train'] != pins['train'] or fit['ridge'] != .1 or fit['pairs'] != 336 or fit['formulas'] != 315
            or fit['competition_submission'] is not False or set(fit['outputs']) != {WEIGHTS}
            or fit['outputs'][WEIGHTS] != pins['weights'] or anchor_seal['status'] != 'sealed'
            or anchor_seal['role'] != 'train' or anchor_seal['threshold'] != .6 or anchor_seal['reciprocal_pairs'] != 337
            or anchor_seal['external_exclusion']['e180121'] != pins['external_exclusion']
            or side_seal['status'] != 'sealed' or side_seal['role'] != 'train' or side_seal['anchor'] != anchor
            or anchor_seal['pair_selection_sha256'] != fit['pair_selection_sha256']
            or side_seal['pair_selection_sha256'] != fit['pair_selection_sha256']
            or side_seal['coverage']['train'] != fit['coverage']):
        raise ValueError('Changed immutable fitting or external isolation role')
    pairs = pq.read_table(check_file(anchor_path.with_name(PAIRS), anchor_seal['outputs'][PAIRS]),
                          columns=['pair_id', 'neutral_formula', 'collision_energy_ev']).to_pylist()
    side_rows = pq.read_table(check_file(side_path.with_name(SIDECAR), side_seal['outputs'][SIDECAR]),
                              columns=['pair_id']).column(0).to_pylist()
    keep = set(side_rows)
    formula = {r['pair_id']: r['neutral_formula'] for r in pairs if r['collision_energy_ev'] == 40}
    if len(formula) != 337 or len(keep) != fit['pairs'] or keep.difference(formula):
        raise ValueError('The fitted pair subset cannot be verified from its own sealed roles')
    formulas = sorted({hill(formula[p]) for p in keep})
    if len(formulas) != fit['formulas'] or not all(formulas):
        raise ValueError('The fitted formula inventory differs from the fit seal')
    return check_file(fit_path.with_name(WEIGHTS), fit['outputs'][WEIGHTS]), formulas


def views(scans):
    return {q: [(r, sha256(json.dumps((r['ms2_mzs'], r['ms2_normalized_intensities']),
                                     separators=(',', ':')).encode()).hexdigest())
                for r in sorted(rows, key=lambda r: r['spectrum_id']) if r['collision_energy_ev'] == [40.]]
            for q, rows in scans.items()}


def actions(record):
    if record['status'] != 'scored':
        return dict.fromkeys(ARMS[1:], False)
    real, wrong, zero = (record['margins'][k] for k in ('real', 'wrong', 'zero'))
    if not isfinite(real) or (wrong is not None and not isfinite(wrong)) or zero != 0.:
        raise ValueError('Changed finite kernel margin or empty-spectrum behavior')
    return dict(measured=real > MARGIN, measured_sign=real > 0., zero=False,
                wrong=wrong is not None and wrong > MARGIN, wrong_sign=wrong is not None and wrong > 0.)


def predict(out, pins):
    import numpy as np
    from rdkit import DataStructs, RDLogger
    from scipy.sparse import csr_matrix

    if any(inputs.rglob(LABELS)) or any(inputs.rglob('e180_fresh_d3_panel.parquet')):
        raise ValueError('The predictor must not mount the E180121 answer role')
    RDLogger.DisableLog('rdApp.*')
    weights_path, fit_formulas = fit_scope(pins)
    fit_formula_set = set(fit_formulas)
    scans = read_scans()
    slate = first_formula_slots(scans)
    forty = views(scans)
    describe = nature()
    records = {}
    selected, requests, deltas = [], [], []
    for q, case in slate.items():
        record = records[q] = dict(stock=case['c41'], stock_formula=case['formula'], status='no_exact_40ev',
                                   forty_ev_scans=len(forty[q]), scan=None, donor=None, similarity=None,
                                   candidate_formula_seen=case['formula'] in fit_formula_set, margins=None)
        if not forty[q]:
            continue
        record['status'] = 'top2_not_first_formula'
        if not {0, 1}.issubset(case['positions']):
            continue
        record['status'] = 'invalid_or_aliased_pair'
        a, b = map(describe, case['c41'][:2])
        if (a is None or b is None or a[0] == b[0] or a[0][0] == b[0][0] or a[1] == b[1]
                or {a[0][0], a[1]} & {b[0][0], b[1]} or hill(a[3]) != case['formula'] or hill(b[3]) != case['formula']):
            continue
        similarity = float(DataStructs.TanimotoSimilarity(a[6], b[6]))
        record.update(status='below_hard_similarity', similarity=similarity)
        if not .6 <= similarity < 1.:
            continue
        record['status'] = 'outside_measured_precursor_window'
        compatible = [(r, sig) for r, sig in forty[q] if all(
            abs(r['precursor_mz'] - ION_MASS - item[4]) <= item[4] * PPM * 1e-6 for item in (a, b))]
        if not compatible:
            continue
        row, peak_signature = compatible[0]
        precursor = row['precursor_mz']
        options = [(abs(r['precursor_mz'] - precursor), other, r['spectrum_id'], r)
                   for other, candidates in forty.items() if other != q for r, sig in candidates
                   if sig != peak_signature and abs(r['precursor_mz'] - precursor) <= precursor * PPM * 1e-6]
        donor = min(options, key=lambda x: x[:3]) if options else None
        chemistry = np.zeros((2, FINGERPRINT), dtype=np.float64)
        for dense, item in zip(chemistry, (a, b), strict=True):
            DataStructs.ConvertToNumpyArray(item[6], dense)
        norm = np.linalg.norm(chemistry, axis=1, keepdims=True)
        if (norm <= 0).any():
            raise ValueError('Scoreable hard pair has an empty fingerprint')
        chemistry /= norm
        record.update(status='scored', scan=row['spectrum_id'], donor=dict(
            id=donor[1], scan=donor[2], ppm=1e6 * donor[0] / precursor) if donor else None)
        selected.append(q)
        requests.extend(((row, precursor), (donor[3] if donor else None, precursor), (None, precursor)))
        deltas.extend([chemistry[1] - chemistry[0]] * 3)
    if selected:
        spectra = row_matrix(requests)
        with np.load(weights_path, allow_pickle=False) as weights:
            train_delta, coefs = weights['delta'], weights['anchor_coef']
            train = csr_matrix(tuple(weights[f'anchor_{name}'] for name in ('data', 'indices', 'indptr')),
                               shape=(672, 2 * BINS))
            if train_delta.shape != (672, FINGERPRINT) or coefs.shape != (672,):
                raise ValueError('Frozen anchor endpoint weights changed shape')
            margins = (((spectra @ train.T).toarray() * (np.stack(deltas) @ train_delta.T)) @ coefs).reshape(-1, 3)
        for q, (real, wrong, zero) in zip(selected, margins.tolist(), strict=True):
            records[q]['margins'] = dict(real=real, wrong=wrong if records[q]['donor'] else None, zero=zero)
    for record in records.values():
        record['actions'] = actions(record)
    counts = dict(status=dict(Counter(r['status'] for r in records.values())),
                  valid_40ev=sum(bool(r['forty_ev_scans']) for r in records.values()),
                  paired=sum(r['donor'] is not None for r in records.values()),
                  actions={arm: sum(r['actions'][arm] for r in records.values()) for arm in ARMS[1:]})
    payload = emit(out / PREDICTIONS, dict(rows=records, fitted_formulas=fit_formulas))
    emit(out / SEAL, dict(status='sealed', cases=CASES, scans=SCANS, candidate_budget=BUDGET,
                          pins=pins, no_labels=True, competition_submission=False, policy=POLICY,
                          query_sha256=QUERY, candidate_sha256=CANDIDATE_PIN, predictions_sha256=payload, counts=counts))
    print(json.dumps(counts), flush=True)


def grade(out, pins, prediction_pin, labels):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = mounted(SLUG, SEAL)
    seal = checked(path, prediction_pin)
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['scans'] != SCANS or seal['candidate_budget'] != BUDGET
            or seal['pins'] != pins or seal['policy'] != POLICY or seal['query_sha256'] != QUERY
            or seal['candidate_sha256'] != CANDIDATE_PIN or seal['no_labels'] is not True or seal['competition_submission']):
        raise ValueError('Independent scorer did not receive the sealed anonymous candidate experiment')
    packed = checked(path.with_name(PREDICTIONS), seal['predictions_sha256'])
    predictions, forms = packed['rows'], set(packed['fitted_formulas'])
    label_path = mounted(labels['ref'].split('/')[1], 'e180121_score_only_labels_seal.json')
    label_seal = checked(label_path, labels['seal'])
    if (label_seal['status'] != 'sealed' or label_seal['cases'] != CASES
            or label_seal['query_sha256'] != QUERY or label_seal['label_sha256'] != labels['table']
            or pins['external_exclusion'] != dict(ref=labels['ref'], file=LABELS, sha256=labels['table'],
                                                  cases=CASES, official_raw_and_core=True)):
        raise ValueError('Detached labels differ from the original pre-fit isolation roster')
    truth = checked(label_path.with_name(LABELS), labels['table'])
    slate = first_formula_slots(predictions)
    if not predictions.keys() == slate.keys() == truth.keys() == CONTROL.keys() or len(forms) != 315:
        raise ValueError('Candidate, fitted formula, or independent label cohort changed')
    identify, describe = identity_function(), nature()
    rows = []
    for q, item in predictions.items():
        label, case = truth[q], slate[q]
        key, heavy = label['official_identity']
        target = key, tuple(tuple(x) for x in heavy)
        structural = describe(label['smiles'])
        if (structural is None or identify(label['smiles']) != target or label['identity_disjoint'] is not True
                or item['stock'] != case['c41'] or item['stock_formula'] != case['formula']
                or item['candidate_formula_seen'] != (case['formula'] in forms) or actions(item) != item['actions']
                or (item['status'] == 'scored' and (not item['scan'] or not .6 <= item['similarity'] < 1.))):
            raise ValueError(f'Candidate, isolation or action replay changed for {q}')
        donor = item['donor']
        if donor and (donor['id'] not in predictions or donor['id'] == q or not 0 <= donor['ppm'] <= PPM):
            raise ValueError('Wrong measured control is not a distinct mass-matched identity')
        stock = next((i for i, smi in enumerate(item['stock'], 1) if identify(smi) == target), 0)
        scaffold = label['generic_scaffold'] or 'acyclic:' + key
        if (stock, scaffold, label['scaffold_disjoint']) != tuple(CONTROL[q][:3]):
            raise ValueError(f'Original C41 rank differs from the independent archive for {q}')
        row = dict(molecule_id=q, scaffold=scaffold, status=item['status'], candidate_similarity=item['similarity'],
                   spectrum_id=item['scan'], donor=donor['id'] if donor else None,
                   donor_ppm=donor['ppm'] if donor else None, stock_formula=item['stock_formula'],
                   candidate_formula_seen=item['candidate_formula_seen'], truth_formula_seen=hill(structural[3]) in forms,
                   c41=stock, **{arm: 3 - stock if flip and stock in (1, 2) else stock
                                 for arm, flip in item['actions'].items()},
                   **{arm + '_action': int(flip) for arm, flip in item['actions'].items()})
        rows.append(row)
    cohorts = dict(all=rows, eligible=[r for r in rows if r['status'] == 'scored'],
                   paired=[r for r in rows if r['donor']],
                   eligible_unseen_truth_formula=[r for r in rows if r['status'] == 'scored' and not r['truth_formula_seen']])
    groups = {name: {arm: summary(subset, arm, 'c41') for arm in ARMS} for name, subset in cohorts.items() if subset}
    if cohorts['paired']:
        groups['paired']['measured_vs_wrong'] = summary(cohorts['paired'], 'measured', 'wrong')
        groups['paired']['measured_sign_vs_wrong_sign'] = summary(cohorts['paired'], 'measured_sign', 'wrong_sign')
    table = out / ROWS
    with table.open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    emit(out / RESULT, dict(status='scored', cases=len(rows), prediction_ref=f'jiyujia/{SLUG}/1',
                            prediction_seal_sha256=prediction_pin, policy=POLICY, rows_sha256=digest(table),
                            competition_submission=False, models_trained=0, fit=pins['fit'], groups=groups,
                            counts=seal['counts'], score_label_sha256=labels['table'],
                            formula_exposure={k: sum(r[k] for r in rows) for k in ('candidate_formula_seen', 'truth_formula_seen')},
                            eligible_stock_top2=sum(r['c41'] in (1, 2) for r in cohorts['eligible'])))


def build(out, prediction_pin, candidate_dir):
    sys.path[:0] = [str(FRONTIER / p) for p in ('formula_fiddle', 'ultrams')]
    import catalog_e180121_pubchem as prior
    import cr1_e180121 as e180
    import cr1_official_train_inventory as inventory
    from e180121_score import stock_control

    receipt = json.loads((REFS / '075-native-hard-energy-kernel-2026-11-29.json').read_bytes())
    training = json.loads((REFS / '075-native-hard-pairs-m060-2026-11-29.json').read_bytes())['data']['train']
    label = json.loads((REFS / '075-e180121-catalog-pool-2026-11-28.json').read_bytes())
    labels = dict(ref=label['scorer'], seal=label['result']['score_only_label_seal_sha256'],
                  table=label['label_seal']['label_sha256'])
    exclusion = dict(ref=labels['ref'], file=LABELS, sha256=labels['table'], cases=prior.CASES, official_raw_and_core=True)
    fit = receipt['fit']
    if (receipt['status'] != 'VERIFIED' or receipt['fit_package']['ref'] != f'jiyujia/{fitted.SLUG}-fit/1'
            or fit['policy'] != fitted.POLICY or fit['train']['anchor'] != {k: training[k] for k in ('ref', 'sha256')}
            or training['seal']['external_exclusion']['e180121'] != exclusion or label['scorer_status'] != 'COMPLETE'
            or label['label_seal']['query_sha256'] != prior.QUERY):
        raise ValueError('Require the verified exact anchor fit and pre-fit whole-panel exclusion')
    pins = dict(fit=dict(ref=receipt['fit_package']['ref'], sha256=receipt['fit_seal_sha256']), train=fit['train'],
                external_exclusion=exclusion, weights=fit['outputs'][fitted.WEIGHTS], spectra=prior.BLIND,
                c34_sha256=prior.C34, c41_sha256=prior.C41)
    raw = prior.checked(candidate_dir / 'pc_lists.json', prior.C34)
    native = prior.checked(candidate_dir / 'e004_candidate_inputs.json', prior.C41)['pubchem']
    if raw.keys() != native.keys() or len(raw) != prior.CASES or any(
            len(row['pc']) != prior.BUDGET for table in (raw, native) for row in table.values()):
        raise ValueError('Exact frozen 121-by-25 C41 archive missing')
    subset = json.dumps([{q: r['pc'] for q, r in table.items()} for table in (raw, native)],
                        sort_keys=True, separators=(',', ':')).encode()
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    const = {name: globals()[name] for name in ('SLUG', 'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'LABELS', 'ION_MASS',
                                               'MARGIN', 'PPM', 'ARMS', 'POLICY')}
    const.update({name: getattr(prior, name) for name in ('BLIND', 'MANIFEST', 'QUERY', 'SCANS', 'CASES', 'BUDGET',
                                                         'ION', 'ENERGY_COUNTS')})
    const.update(CANDIDATE_PIN=sha256(subset).hexdigest(), CANDIDATE_PAYLOAD=b64encode(zlib.compress(subset, 9)).decode(),
                 PILOT=inventory.PILOT)
    identity = ('from collections import Counter\nfrom functools import lru_cache\n'
                + functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)))
    extras = [getsource(getattr(prior, name)) for name in ('checked', 'digest', 'emit', 'hill', 'mounted')]
    extras += [functions(FRONTIER / 'metgenx/external_blind.py', ('first_formula_slots',)), getsource(inventory.nature),
               getsource(actions)]
    if prediction_pin is None:
        const.update(FIT_POLICY=fitted.POLICY, FIT_MANIFEST=fitted.MANIFEST, WEIGHTS=fitted.WEIGHTS,
                     DATA_SEAL=paired.DATA_SEAL, PAIRS=paired.PAIRS, SIDE_SEAL=measured.SIDE_SEAL, SIDECAR=measured.SIDECAR)
        const.update({name: getattr(paired.base, name) for name in ('PEAKS', 'BINS', 'BIN_WIDTH', 'FINGERPRINT')})
        extras += [getsource(prior.blind_query), getsource(e180.read_scans), getsource(paired.base.check_file),
                   getsource(paired.base.binned),
                   functions(HERE / 'casmi2022_v4_reciprocal_kernel_top2.py', ('row_matrix',)),
                   *(getsource(x) for x in (fit_scope, views, predict))]
        slug = SLUG
        mounts = [pins['spectra'], pins['fit']['ref'], *(x['ref'] for x in pins['train'].values())]
        call, outputs = f'predict(out, {pins!r})', [PREDICTIONS, SEAL]
    else:
        if not re.fullmatch('[a-f0-9]{64}', prediction_pin):
            raise ValueError('Pass the exact anonymous prediction seal SHA256')
        const['CONTROL'], _ = stock_control()
        extras += [functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(grade)]
        slug, mounts = SLUG + '-score', [f'jiyujia/{SLUG}/1', labels['ref']]
        call, outputs = f'grade(out, {pins!r}, {prediction_pin!r}, {labels!r})', [RESULT, ROWS]
    header = ('import os\nos.environ["OPENBLAS_NUM_THREADS"]="4"\nos.environ["OMP_NUM_THREADS"]="4"\n'
              'import csv,json,re,subprocess,sys,tempfile,zlib\nfrom base64 import b64decode\n'
              'from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
              'from hashlib import sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    launch = f'''with tempfile.TemporaryDirectory(prefix="enveda-hard-anchor-e180121-") as folder:
    (Path(folder)/"c39_request_cache.py").write_text({identity!r})
    sys.path.insert(0,folder)
    from c39_request_cache import identity_function
    {call}
'''
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key}={value!r}' for key, value in const.items()), *extras, launch))
    compile(runtime, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=mounts, docker_image=paired.base.IMAGE)
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), mounts=mounts, outputs=outputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prediction-pin')
    parser.add_argument('--candidate-dir', type=Path, default=Path('/private/tmp/enveda-e180-archive-check'))
    print(json.dumps(build(**vars(parser.parse_args()))))
