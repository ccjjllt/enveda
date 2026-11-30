"""Test the frozen RIKEN rank-2 concordance rule on the strict CASMI v4 archive."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as parent
import casmi2022_v4_fpnet_a_tail as archived_stock
import messar_casmi_top2 as controls
import riken_rank2_concordance as concordance
from real_trace_build import functions
from v4_pc_dual_margin_replay import MARGIN, MIN_SUPPORT, MODELS


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi22-v4-rank2-concordance'
PARENT = f'jiyujia/{parent.SLUG}/1'
EXPOSURE = 'jiyujia/enveda-075-casmi2022-holdout-exposure/3'
SEAL = 'casmi2022_rank2_concordance_seal.json'
PREDICTION = 'casmi2022_rank2_concordance_predictions.json'
RESULT = 'casmi2022_rank2_concordance_result.json'
RANKS = 'casmi2022_rank2_concordance_ranks.csv'
HEAD_RECEIPT = 'v80_dual_margin_receipt.json'
THRESHOLD = 0.5118469108328769
ARMS = ('v4', 'fixed_05', 'concordance_gate', 'matched_permutation', 'B', 'B_plus_concordance')
POLICY = ('Transfer the unchanged RIKEN threshold. Consider only the exact guarded original v4 rank 1 and 2, with '
          'the same neutral formula, both ordered native requests identical to the sealed measured scan, and the '
          'second candidate at least 0.05 p90–p10 units above the first in both finite original score maps. '
          'Kendall tau-b >= 0.5118469108328769 on at least five paired finite identities excluding the two contenders '
          'and aliases is the primary arm. Preserve B swaps in a secondary complement arm. Compare a fixed '
          'nomination-branch permutation that matches actions on the strict 42 eligibility roster before loading truth. '
          'No model forwards, fitting, energy correction, or candidate changes.')
ACQUISITION_POLICY = ('Require identical raw ICE and GL spectra and exact measured peak arrays, precursor, adduct, '
                      'ion mode, instrument, and energy-unit marker. Decode absent CE only: parquet null matches '
                      'native ce_ev null or []; parquet null matches native ce_orig null, empty string, None or nan.')


def matched_actions(rows):
    blocks = defaultdict(list)
    for mid, row in sorted(rows.items()):
        if row['fixed_05'] and row['concordance'] is not None:
            blocks[row['branch']].append(mid)
    sampler = Random(SEED)
    selected = set()
    for _, ids in sorted(blocks.items()):
        values = [rows[mid]['concordance'] for mid in ids]
        sampler.shuffle(values)
        selected.update(mid for mid, tau in zip(ids, values, strict=True) if tau >= THRESHOLD)
        if sum(mid in selected for mid in ids) != sum(rows[mid]['concordance_gate'] for mid in ids):
            raise ValueError('The matched control changed its nomination-branch action count')
    return selected, blocks


def matched_native_scan(mid, scan, lanes):
    ice, gl = (lane[0].get(mid, {}).get('spectra') for lane in lanes.values())
    if not ice or len(ice) != 1:
        return False
    try:
        if packed_json(ice) != packed_json(gl):
            return False
    except ValueError:
        return False
    record = ice[0]
    # Native input serialization can represent absent parquet CE as an empty
    # array and missing-value strings. Compare the raw lanes before decoding.
    if record.get('ce_ev') not in (None, []) or record.get('ce_orig') not in (None, '', 'None', 'nan'):
        return False
    expected = dict(mz=scan['ms2_mzs'], it=scan['ms2_normalized_intensities'], prec=scan['precursor_mz'],
                    adduct=scan['adduct'], mode=scan['ionization_mode'], instrument=scan['instrument_type'],
                    ce_ev=None, ce_orig=None, ce_units=scan['collision_energy_orig_units'])
    return dict(record, ce_ev=None, ce_orig=None) == expected and {'ce_ev', 'ce_orig'} <= record.keys()


def predict(inputs, out, pins):
    from rdkit import RDLogger

    if any(any(inputs.rglob(name)) for name in (LABEL_FILE, LABEL_MANIFEST, EXPOSURE_FILE)):
        raise ValueError('The predictor cannot see held identities or answer keys')
    RDLogger.DisableLog('rdApp.*')
    original = read_parent(inputs)
    queries = read_queries(inputs, original)
    source = mounted(inputs, PARENT, BLIND_SEAL)
    parent_seal = json.loads(checked(source, PARENT_PIN))
    receipt = json.loads(checked(source.with_name(HEAD_RECEIPT), parent_seal['hashes'][HEAD_RECEIPT]))
    if (receipt['status'] != 'applied' or receipt['processed'] != CASES
            or receipt['v4_sha256'] != parent_seal['hashes']['casmi2022_v4.csv']
            or receipt['submission_sha256'] != parent_seal['hashes']['casmi2022_head.csv']):
        raise ValueError('The pinned parent did not bind the complete original native stages')
    lanes = {model: load_native_lane(source.parent, model, receipt['lane_sha256']) for model in MODELS}
    if ({model: lane[2] for model, lane in lanes.items()} != receipt['lane_status']
            or any(not lane[0].keys() <= original.keys() for lane in lanes.values())):
        raise ValueError('Original native lane status or request population differs')

    stock_path = mounted(inputs, pins['stock_ref'], STOCK_SEAL)
    stock_seal = json.loads(checked(stock_path, pins['stock_pin']))
    if (stock_seal['status'] != 'sealed' or not stock_seal['no_labels'] or stock_seal['competition_submission']
            or not stock_seal['head_ready'] or stock_seal['query_sha256'] != QUERY_PIN
            or stock_seal['head_source_ref'] != PARENT or stock_seal['head_source_seal_sha256'] != PARENT_PIN):
        raise ValueError('Different fully frozen blind stock reconstruction')
    stock_rows = json.loads(checked(stock_path.with_name(STOCK_PREDICTIONS), stock_seal['predictions_sha256']))
    pc_path = source.with_name('e004_candidate_inputs.json')
    candidate_provenance = json.loads(checked(pc_path, stock_seal['source_artifacts_sha256'][pc_path.name]))['pubchem']
    library_path = source.with_name('final_top5_c41_provenance.json')
    native_provenance = json.loads(checked(library_path, stock_seal['source_artifacts_sha256'][library_path.name]))
    if (list(stock_rows) != list(original) or candidate_provenance.keys() != original.keys()
            or native_provenance['file_sha256'] != receipt['lane_sha256']):
        raise ValueError('The original stock, candidate and native provenance disagree')

    identify = identity_function()
    rows, counts, matched_encodings = {}, Counter(), Counter()
    for scan in queries:
        mid = scan['molecule_id']
        source_row, continuation = original[mid], stock_rows[mid]
        order, protected = source_row['v4'], not source_row['guarded']
        if (type(source_row['guarded']) is not bool or not 1 <= len(order) == len(set(order)) <= 25
                or any(source_row[key] != continuation[key] for key in ('v4', 'head', 'guarded'))):
            raise ValueError(f'Unexpected guarded original v4 slate at {mid}')
        matched = matched_native_scan(mid, scan, lanes)
        if matched:
            measured = lanes['ice'][0][mid]['spectra'][0]
            encoding = json.dumps([measured['ce_ev'], measured['ce_orig']], separators=(',', ':'))
            matched_encodings[encoding] += 1
        finite = [{smiles: value for smiles, value in lane[1].get(mid, {}).items()
                   if type(value) in (int, float) and isfinite(value)} for lane in lanes.values()]
        row = case_evidence(order, protected, matched, *finite, identify)
        original_stock = continuation['stock']
        branch = 'stock_unknown'
        if continuation['stock_verified']:
            if (not isinstance(original_stock, list) or len(original_stock) != len(order)
                    or sha256(packed_json(original_stock)).hexdigest() != receipt['stock_shadow_sha256_by_query'].get(mid)):
                raise ValueError(f'Original stock digest changed at {mid}')
            pc = candidate_provenance.get(mid, {}).get('pc', [])
            nominee = next((key for smiles in pc if (key := identify(smiles)) is not None), None)
            strength = native_provenance['library'].get(mid)
            try:
                near = (type(strength) in (int, float) and isfinite(strength) and strength < .825
                        and swap(original_stock, nominee, identify)[1] and swap(order, nominee, identify)[1] == 2)
                branch = 'c41_stock_near' if near else 'other'
            except ValueError:
                counts['stock_nomination_unresolved'] += 1
        tau = row['concordance']
        action = row['fixed_05'] and tau is not None and tau >= THRESHOLD
        rows[mid] = dict(row, matched_native_scan=matched, branch=branch, concordance_gate=action,
                         B_slot=source_row['head_slot'])
        counts.update([row['status']])
        counts.update(matched_native_scan=matched, fixed_05=row['fixed_05'], concordance_gate=action,
                      stock_verified=continuation['stock_verified'])
    matched_control, blocks = matched_actions(rows)
    counts['matched_permutation_full'] = len(matched_control)
    for mid, row in rows.items():
        row['matched_permutation_full'] = mid in matched_control
    output = commit_json(out / PREDICTION, rows)
    commit_json(out / SEAL, dict(status='sealed', cases=CASES, scans=CASES, no_labels=True,
                                 competition_submission=False, new_model_requests=0, query_sha256=QUERY_PIN,
                                 parent_pin=PARENT_PIN, threshold=THRESHOLD, policy=POLICY, pins=pins,
                                 acquisition_policy=ACQUISITION_POLICY, matched_ce_encodings=dict(matched_encodings),
                                 predictions_sha256=output, counts=dict(counts),
                                 branches={branch: len(ids) for branch, ids in sorted(blocks.items())}))
    print(json.dumps(dict(counts), sort_keys=True), flush=True)


def grade(inputs, out, pins, prediction_pin):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    source = mounted(inputs, PREDICTION_REF, SEAL)
    seal = json.loads(checked(source, prediction_pin))
    expected = dict(status='sealed', cases=CASES, scans=CASES, no_labels=True, competition_submission=False,
                    new_model_requests=0, query_sha256=QUERY_PIN, parent_pin=PARENT_PIN, threshold=THRESHOLD,
                    policy=POLICY, pins=pins)
    if PREDICTION_REF.endswith('/2'):
        expected['acquisition_policy'] = ACQUISITION_POLICY
    if any(seal[key] != value for key, value in expected.items()):
        raise ValueError('Different exact sealed prediction or frozen threshold')
    choices = json.loads(checked(source.with_name(PREDICTION), seal['predictions_sha256']))
    parent_rows = read_parent(inputs)
    roster_path = mounted(inputs, EXPOSURE, EXPOSURE_FILE)
    roster = json.loads(checked(roster_path, pins['exposure_pin']))
    eligible = roster['eligible_ids']
    held = set(json.loads(checked(roster_path.with_name(eligible['file']), eligible['sha256'])))
    if list(choices) != list(parent_rows) or len(held) != 42 or roster['status'] != 'AUDITED' or not held <= choices.keys():
        raise ValueError('The independent strict 42 roster differs')
    # Freeze exact held action counts without reading a truth structure or rank.
    matched, blocks = matched_actions({mid: choices[mid] for mid in held})
    full, _ = matched_actions(choices)
    if {mid for mid, row in choices.items() if row['matched_permutation_full']} != full:
        raise ValueError('The full unlabeled permutation no longer replays')

    label_path = mounted(inputs, LABEL_REF, LABEL_MANIFEST)
    labels = json.loads(checked(label_path, LABEL_MANIFEST_PIN))
    if labels['status'] != 'sealed' or labels['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN:
        raise ValueError('Expected the independent CASMI answer asset')
    truths = list(csv.DictReader(StringIO(checked(label_path.with_name(LABEL_FILE), LABEL_PIN).decode())))
    baseline_path = mounted(inputs, BASE_SCORE_REF, SCORE_FILE)
    baseline = json.loads(checked(baseline_path, BASE_SCORE_PIN))
    if (baseline['status'] != 'scored' or baseline['cases'] != 42 or baseline['prediction_seal_sha256'] != PARENT_PIN
            or baseline['eligible_ids_sha256'] != eligible['sha256'] or list(parent_rows) != [r['molecule_id'] for r in truths]):
        raise ValueError('The exact original v4 score does not bind these labels and predictions')
    baseline_ranks = list(csv.DictReader(StringIO(checked(baseline_path.with_name(RANKS_FILE), baseline['ranks_sha256']).decode())))
    if len(baseline_ranks) != 42 or held != {r['molecule_id'] for r in baseline_ranks}:
        raise ValueError('The exact original 42 ranks differ')
    baseline_ranks = {r['molecule_id']: r for r in baseline_ranks}
    identify = identity_function()
    rows = []
    for source in truths:
        mid = source['molecule_id']
        if mid not in held:
            continue
        row, inherited = choices[mid], parent_rows[mid]
        left = list(map(identify, inherited['v4']))
        B = list(map(identify, inherited['head']))
        truth = identify(source['truth_smiles'])
        v4_rank = left.index(truth) + 1 if truth in left else 0
        B_rank = B.index(truth) + 1 if truth in B else 0
        known = baseline_ranks[mid]
        gate = row['concordance_gate']
        tau = row['concordance']
        if (truth is None or v4_rank != int(known['v4']) or B_rank != int(known['head'])
                or row['protected'] == inherited['guarded'] or row['B_slot'] != inherited['head_slot']
                or gate != (row['fixed_05'] and tau is not None and tau >= THRESHOLD)
                or (row['fixed_05'] and (row['protected'] or not row['same_formula'] or not row['matched_native_scan']
                                         or not row['gaps'] or min(row['gaps']) < MARGIN))
                or (gate and (row['status'] != 'scored' or row['peers'] < MIN_PEERS))):
            raise ValueError(f'Exact v4 protection, evidence or truth ranks changed at {mid}')
        scaffold = sha256(min(generic_cores(Chem.MolFromSmiles(source['truth_smiles'])), default='__acyclic__').encode()).hexdigest()
        rows.append(dict(molecule_id=mid, scaffold=scaffold, v4=v4_rank, B=B_rank, protected=row['protected'],
                         reason=row['status'], branch=row['branch'], peers=row['peers'], concordance=tau,
                         fixed_05=rank_transposition(v4_rank, 2 if row['fixed_05'] else 0),
                         concordance_gate=rank_transposition(v4_rank, 2 if gate else 0),
                         matched_permutation=rank_transposition(v4_rank, 2 if mid in matched else 0),
                         B_plus_concordance=rank_transposition(B_rank, 2 if gate and not row['B_slot'] else 0),
                         fixed_05_action=row['fixed_05'], concordance_gate_action=gate,
                         matched_permutation_action=mid in matched, B_action=bool(row['B_slot']),
                         B_plus_concordance_action=gate and not row['B_slot']))
    if len(rows) != 42:
        raise ValueError('The replay lost members of the strict holdout')
    by_mid = {row['molecule_id']: row for row in rows}
    expected_rr = 0.
    permutation_blocks = {}
    for branch, ids in sorted(blocks.items()):
        n = sum(by_mid[mid]['concordance_gate_action'] for mid in ids)
        gains = [0.5 if by_mid[mid]['v4'] == 2 else -0.5 if by_mid[mid]['v4'] == 1 else 0. for mid in ids]
        expected_rr += n * sum(gains) / len(ids)
        permutation_blocks[branch] = dict(eligible=len(ids), actions=n, permutable=0 < n < len(ids))
    table = out / RANKS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status='scored', cases=len(rows), prediction_ref=PREDICTION_REF, prediction_pin=prediction_pin,
                  parent_pin=PARENT_PIN, threshold=THRESHOLD, policy=POLICY, new_model_requests=0, competition_submission=False,
                  rows_sha256=sha256(table.read_bytes()).hexdigest(), counts=seal['counts'],
                  held_actions={arm: sum(row[f'{arm}_action'] for row in rows) for arm in ARMS[1:]},
                  v4_top2=sum(0 < row['v4'] <= 2 for row in rows),
                  acquisition_policy=seal.get('acquisition_policy'), matched_ce_encodings=seal.get('matched_ce_encodings'),
                  metrics={arm: summary(rows, arm, 'v4') for arm in ARMS},
                  matched_control_comparison=summary(rows, 'concordance_gate', 'matched_permutation'),
                  B_complement=summary(rows, 'B_plus_concordance', 'B'),
                  permutation=dict(blocks=permutation_blocks, expected_delta_mrr25=expected_rr / len(rows)))
    commit_json(out / RESULT, result)
    print(json.dumps(result, sort_keys=True), flush=True)


def build(out, prediction_pin, prediction_version):
    names = ('casmi2022-v4-missing-ce', 'casmi2022-v4-fpnet-tail', 'riken-rank2-concordance')
    base, stock, frozen = (json.loads((REFERENCES / f'075-{name}-2026-11-29.json').read_bytes()) for name in names)
    if (any(record['status'] != 'VERIFIED' for record in (base, stock, frozen))
            or base['predict_ref'] != PARENT or base['result_sha256'] != controls.BASE_SCORE_PIN
            or stock['head_ref'] != PARENT or stock['head_seal_sha256'] != base['prediction_seal_sha256']
            or frozen['prediction']['calibration']['threshold'] != THRESHOLD
            or frozen['result']['calibration']['threshold'] != THRESHOLD):
        raise ValueError('Require the verified original v4, stock reconstruction and RIKEN calibration')
    pins = dict(stock_ref=stock['predict_ref'], stock_pin=stock['prediction_seal_sha256'], exposure_pin=base['exposure_sha256'],
                calibration_ref=frozen['ref'], calibration_sha256=frozen['prediction_seal_sha256'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: getattr(parent, name) for name in ('BLIND_SEAL', 'PREDICTIONS', 'BLIND_REF', 'BLIND_FILE', 'BLIND_PIN',
                 'QUERY_PIN', 'ROSTER_PIN', 'CASES', 'LABEL_REF', 'LABEL_FILE', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN',
                 'LABEL_PIN', 'EXPOSURE_FILE', 'SCORE_FILE', 'RANKS_FILE')}
    constants.update({key: globals()[key] for key in ('PARENT', 'EXPOSURE', 'SEAL', 'PREDICTION', 'RESULT', 'RANKS',
                      'HEAD_RECEIPT', 'THRESHOLD', 'ARMS', 'POLICY', 'ACQUISITION_POLICY', 'MARGIN', 'MIN_SUPPORT', 'MODELS')})
    prediction_ref = f'jiyujia/{SLUG}/{prediction_version}'
    constants.update(PARENT_PIN=base['prediction_seal_sha256'], BASE_SCORE_REF=controls.BASE_SCORE_REF,
                     BASE_SCORE_PIN=controls.BASE_SCORE_PIN, STOCK_SEAL=archived_stock.SEAL,
                     STOCK_PREDICTIONS=archived_stock.PREDICTIONS, MIN_PEERS=concordance.MIN_PEERS, SEED=concordance.SEED,
                     PREDICTION_REF=prediction_ref)
    older = HERE.parent / 'formula_fiddle/msbuddy_casmi_fixed.py'
    sections = [functions(older, ('mounted', 'checked', 'commit_json', 'read_parent')),
                functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)), getsource(matched_actions)]
    if prediction_pin is None:
        if prediction_version != 2:
            raise ValueError('The exact already-dispatched version 1 predictor used a separate package')
        sections += [functions(older, ('read_queries',)),
                     functions(HERE.parent / 'final_native_top5_production/route.source', ('load_native_lane',)),
                     functions(HERE / 'v4_pc_dual_margin_replay.py', ('packed_json',)),
                     functions(HERE / 'pc_near_factorial.py', ('swap',)), getsource(matched_native_scan),
                     getsource(concordance.neutral_formula), getsource(concordance.case_evidence), getsource(predict)]
        slug, mounts = SLUG, [PARENT, parent.BLIND_REF, pins['stock_ref']]
        call = f'predict(inputs, out, {pins!r})'
    else:
        if not re.fullmatch('[a-f0-9]{64}', prediction_pin):
            raise ValueError('Use the exact blind prediction seal SHA256')
        sections += [functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
                     functions(HERE / 'npx_head_protection.py', ('summary',)),
                     functions(HERE / 'riken_pc_dual_margin_replay.py', ('rank_transposition',)), getsource(grade)]
        slug, mounts = SLUG + '-score', [prediction_ref, PARENT, EXPOSURE, parent.LABEL_REF, controls.BASE_SCORE_REF]
        call = f'grade(inputs, out, {pins!r}, {prediction_pin!r})'
    header = ('from collections import Counter, defaultdict\nimport csv, json, subprocess, sys\n'
              'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO, StringIO\n'
              'from math import isfinite\nfrom pathlib import Path\nfrom random import Random\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                          *sections, call + '\n'))
    compile(runtime, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    manifest = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(manifest)
    return dict(ref=meta['id'] + f'/{1 if prediction_pin else prediction_version}', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(manifest).hexdigest(), mounts=mounts)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--prediction-pin')
    cli.add_argument('--prediction-version', choices=(1, 2), type=int, default=2)
    print(json.dumps(build(**vars(cli.parse_args())), sort_keys=True))
