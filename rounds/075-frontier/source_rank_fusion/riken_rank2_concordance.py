"""Grade leave-two-out ICEBERG/GLACIER concordance in one fixed head pair."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path

import riken_all_top_five as all_five
import riken_pc_dual_margin_replay as riken
from real_trace_build import functions
import v4_pc_dual_margin_replay as dual


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-riken-rank2-concordance'
PRED = 'riken_rank2_concordance_predictions.json'
SEAL = 'riken_rank2_concordance_seal.json'
RESULT = 'riken_rank2_concordance_result.json'
ROWS = 'riken_rank2_concordance_rows.csv'
ARMS = ('fixed_05', 'concordance_gate', 'matched_permutation')
MIN_PEERS = 5
MIN_DEVELOPMENT = 8
MIN_SOURCE = 3
SEED = 927219
POLICY = ('Keep the exact v4 guard, candidate members and all positions except rank 1 versus rank 2. '
          'Require the same neutral formula, identical ordered measured model inputs, and a dual p90–p10 margin >= 0.05. '
          'Compute Kendall tau-b on at least five paired finite identities excluding aliases of both contenders. '
          'Gate the fixed 5% swap with the median of usable development-source medians, using no development outcome. '
          'Match action counts by permuting available concordance among margin-qualified RIKEN rows within source and '
          'archived C41 nomination branch. Independent RIKEN answer ranks mount only for scoring.')


def neutral_formula(literal):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(literal)
    return CalcMolFormula(mol) if mol is not None and Chem.GetFormalCharge(mol) == 0 else None


def case_evidence(order, protected, scan_match, ice, gl, identify):
    from numpy import quantile
    from scipy.stats import kendalltau

    case = dict(protected=protected, same_formula=False, fixed_05=False, gaps=None, concordance=None, peers=0)
    if protected:
        return dict(case, status='protected')
    if len(order) < 2:
        return dict(case, status='short_order')
    left, right = order[:2]
    formula = neutral_formula(left)
    if formula is None or neutral_formula(right) != formula:
        return dict(case, status='different_formula')
    case['same_formula'] = True
    common = set(ice) & set(gl)
    if not scan_match or not {left, right} <= common:
        return dict(case, status='missing_common_pair')
    if len(common) < MIN_SUPPORT:
        return dict(case, status='small_common_pool')
    common = sorted(common)
    models = (ice, gl)
    lo, hi = quantile([[model[k] for k in common] for model in models], [.10, .90], axis=1)
    span = hi - lo
    if any(not isfinite(s) or s <= 0 for s in span):
        return dict(case, status='degenerate_common_pool')
    gaps = [float((model[right] - model[left]) / value) for model, value in zip(models, span, strict=True)]
    left_id, right_id = identify(left), identify(right)
    if left_id is None or right_id is None or left_id == right_id:
        return dict(case, gaps=gaps, status='undistinguished_pair')
    distinct = {}
    for literal in common:
        key = identify(literal)
        if key is not None and key not in (left_id, right_id):
            distinct.setdefault(key, literal)
    peers = list(distinct.values())
    case.update(gaps=gaps, fixed_05=min(gaps) >= MARGIN, peers=len(peers))
    if len(peers) < MIN_PEERS:
        return dict(case, status='small_peer_pool')
    tau = float(kendalltau([ice[k] for k in peers], [gl[k] for k in peers], variant='b').statistic)
    if not isfinite(tau):
        return dict(case, status='constant_peer_scores')
    return dict(case, status='scored', concordance=tau)


def exact_records(reference, seal_name, payload_name):
    ref, pin = reference
    path = find_mounted(seal_name, ref.split('/')[1])
    seal = checked_json(path, pin)
    if seal['status'] != 'sealed' or seal['new_model_requests'] != 0:
        raise ValueError('Different original no-forward experiment')
    return seal, checked_json(path.with_name(payload_name), seal['predictions_sha256'])


def development(pins, reference, identify):
    from statistics import median

    original, choices = exact_records(pins['development'], DEV_SEAL, DEV_PRED)
    if original['panels'] != PANEL_CASES or original['cases'] != sum(PANEL_CASES.values()):
        raise ValueError('Expected the exact 170 blind development rows')
    values = defaultdict(list)
    counts = {}
    for panel, n in PANEL_CASES.items():
        selected = choices[panel]
        if isinstance(selected, list):
            if (pins['development'][0] != DEV_WRAPPED_REF or len(selected) != 2
                    or not isinstance(selected[0], dict) or selected[1] != original['decisions'][panel]):
                raise ValueError(f'Unexpected archived development prediction wrapper in {panel}')
            selected = selected[0]
        config = original['inputs'][panel]
        root = find_mounted(config['seal_name'], config['ref'].split('/')[1]).parent
        archive = freeze_native(root, root, config)
        if (len(selected) != n or selected.keys() != archive['rows'].keys()
                or selected.keys() != reference[panel].keys() or archive['lanes'] != original['lane_pins'][panel]):
            raise ValueError(f'Unexpected blind development score provenance in {panel}')
        tally = Counter()
        for mid, row in sorted(selected.items()):
            evidence = archive['rows'][mid]
            library = evidence['library']
            protected = (row['decision']['reason'] == 'protected' or type(library) not in (float, int)
                         or not isfinite(library) or library >= .825)
            native_matches = bool(evidence['scan_ids'])
            item = case_evidence(row['joint'], protected, native_matches,
                                 *(evidence['scores'].get(model, {}) for model in MODELS), identify)
            if (item['same_formula'] and item['status'] != 'undistinguished_pair'
                    and row['normalized_margin_slot'] == 2 and not item['fixed_05']):
                raise ValueError(f'The old rank-2 margin is not reproduced in {panel}')
            tally.update([item['status']])
            tally.update(fixed_05=item['fixed_05'], concordance_available=item['concordance'] is not None)
            if item['concordance'] is not None:
                values[reference[panel][mid]].append(item['concordance'])
        counts[panel] = dict(tally)
    source_summary = {name: dict(pairs=len(group), median=median(group), usable=len(group) >= MIN_SOURCE)
                      for name, group in sorted(values.items())}
    usable = [g for g in source_summary.values() if g['usable']]
    threshold = (median([g['median'] for g in usable])
                 if len(usable) >= 2 and sum(g['pairs'] for g in usable) >= MIN_DEVELOPMENT else None)
    return dict(cases=sum(PANEL_CASES.values()), counts=counts, by_source=source_summary, threshold=threshold)


def predict(pins, reference):
    identify = identity_function()
    calibration = development(pins, reference, identify)
    prior, ranks = exact_records(pins['riken_dual'], RIKEN_DUAL_SEAL, RIKEN_DUAL_PRED)
    original, fixed = exact_records(pins['riken_top_five'], RIKEN_TOP_SEAL, RIKEN_TOP_PRED)
    ref, pin, name = pins['bridge']
    bridge_path = find_mounted(name, ref.split('/')[1])
    bridge = checked_json(bridge_path, pin)
    scans = bridge_scans(bridge_path, bridge)
    _, archive_pin, name = pins['archive']
    archive = checked(find_mounted(name, pins['archive'][0].split('/')[1]), archive_pin)
    if (ranks.keys() != fixed.keys() or ranks.keys() != scans.keys() or len(ranks) != CASES
            or any((seal['cases'], seal['scans']) != (CASES, SCANS) or seal['no_labels'] is not True
                   for seal in (prior, original))
            or sum(map(len, scans.values())) != SCANS or bridge['status'] != 'BRIDGED'
            or (bridge['cases'], bridge['scans']) != (CASES, SCANS)
            or prior['inputs']['bridge_pin'] != pin or prior['inputs']['archive_pin'] != archive_pin
            or original['inputs']['previous'][:2] != list(pins['riken_dual'])):
        raise ValueError('Different RIKEN acquisition bridge or anonymous head roster')
    lanes = {model: read_lane(archive.parent, model, ranks) for model in MODELS}
    if {model: lane[2] for model, lane in lanes.items()} != prior['lane_artifacts']:
        raise ValueError('Different RIKEN native forward files')
    threshold = calibration['threshold']
    rows, blocks, counts = {}, defaultdict(list), Counter()
    for mid, row in sorted(ranks.items()):
        order, protected = row['joint'], row['protected']
        if type(protected) is not bool or not 1 <= len(order) == len(set(order)) <= 25:
            raise ValueError('Unexpected archived RIKEN head order or guard')
        matched = all(lanes[model][0].get(mid, {}).get('spectra') == [scan for _, scan in scans[mid]] for model in MODELS)
        result = case_evidence(order, protected, matched, *(lanes[m][1].get(mid, {}) for m in MODELS), identify)
        previous = fixed[mid]
        if result['same_formula'] and 2 not in previous['same_formula']:
            raise ValueError('An otherwise eligible neutral formula differs from the original archive')
        gaps = previous['margins'].get('2') if result['same_formula'] else None
        if (previous['protected'] != protected or previous['size'] != len(order)
                or previous['locked_slot'] != row['locked_slot']
                or (gaps is None) != (result['gaps'] is None)
                or (gaps is not None and any(abs(a - b) > 1e-12 for a, b in zip(gaps, result['gaps'], strict=True)))):
            raise ValueError('The fixed original 5% rank-2 evidence did not replay')
        branch = 'c41_stock_near' if row['locked_slot'] == 2 else 'other'
        tau, fixed_05 = result['concordance'], result['fixed_05']
        result.update(size=len(order), branch=branch, source='RIKEN FT', eligible_permutation=fixed_05 and tau is not None,
                      concordance_gate=fixed_05 and threshold is not None and tau is not None and tau >= threshold,
                      matched_permutation=False)
        rows[mid] = result
        if result['eligible_permutation']:
            blocks[(result['source'], branch)].append(mid)
        counts.update([result['status']])
        counts.update(fixed_05=fixed_05, concordance_gate=result['concordance_gate'],
                      eligible_permutation=result['eligible_permutation'])
    rng = Random(SEED)
    for _, ids in sorted(blocks.items()):
        permuted = [rows[mid]['concordance'] for mid in ids]
        rng.shuffle(permuted)
        for mid, tau in zip(ids, permuted, strict=True):
            rows[mid]['matched_permutation'] = threshold is not None and tau >= threshold
    for ids in blocks.values():
        if sum(rows[m]['matched_permutation'] for m in ids) != sum(rows[m]['concordance_gate'] for m in ids):
            raise ValueError('The blocked permutation did not preserve the original action budget')
    counts['matched_permutation'] = sum(r['matched_permutation'] for r in rows.values())
    predictions_sha256 = write_json(out / PRED, rows)
    write_json(out / SEAL, dict(status='sealed', cases=CASES, scans=SCANS, pins=pins, calibration=calibration,
                               new_model_requests=0, no_target_labels=True, competition_submission=False, policy=POLICY,
                               scope=SCOPE, counts=dict(counts), predictions_sha256=predictions_sha256))
    print(json.dumps(dict(calibration=calibration, counts=dict(counts))), flush=True)


def grade(pins):
    prediction_ref, pin = pins['prediction']
    path = find_mounted(SEAL, prediction_ref.split('/')[1])
    seal = checked_json(path, pin)
    choices = checked_json(path.with_name(PRED), seal['predictions_sha256'])
    ref, grade_pin = pins['control']
    path = find_mounted(RIKEN_GRADE, ref.split('/')[1])
    prior_grade = checked_json(path, grade_pin)
    with checked(path.with_name(RIKEN_GRADE_ROWS), prior_grade['rows_sha256']).open(newline='') as stream:
        original = list(csv.DictReader(stream))
    if (seal['status'] != 'sealed' or seal['policy'] != POLICY or (seal['cases'], seal['scans']) != (CASES, SCANS)
            or seal['new_model_requests'] != 0 or seal['no_target_labels'] is not True
            or seal['competition_submission'] is not False or prior_grade['status'] != 'scored'
            or prior_grade['prediction_seal_sha256'] != seal['pins']['riken_dual'][1]
            or len(original) != CASES or choices.keys() != {row['molecule_id'] for row in original}):
        raise ValueError('Different blinded head experiment or independent original RIKEN grade')
    rows, blocks = [], defaultdict(list)
    for raw in original:
        mid, baseline = raw['molecule_id'], int(raw['joint'])
        case = choices[mid]
        if (not 0 <= baseline <= case['size'] or str(case['protected']) != raw['protected']
                or case['branch'] != ('c41_stock_near' if int(raw['locked_slot']) == 2 else 'other')
                or (case['fixed_05'] and (case['protected'] or not case['same_formula']
                                         or not case['gaps'] or min(case['gaps']) < MARGIN))
                or ((case['concordance_gate'] or case['matched_permutation']) and not case['eligible_permutation'])):
            raise ValueError('An archived RIKEN outcome or protection does not match the anonymous decisions')
        row = dict(molecule_id=mid, scaffold=raw['scaffold'], joint=baseline, protected=case['protected'],
                   branch=case['branch'], peers=case['peers'], concordance=case['concordance'],
                   reason=case['status'], same_formula=case['same_formula'],
                   **{arm: rank_transposition(baseline, 2 if case[arm] else 0) for arm in ARMS},
                   **{arm + '_action': case[arm] for arm in ARMS})
        rows.append(row)
        if case['eligible_permutation']:
            blocks[(case['source'], case['branch'])].append(row)
    expected_gain, block_summaries = 0., {}
    for (source, branch), group in sorted(blocks.items()):
        n = sum(row['concordance_gate_action'] for row in group)
        if n != sum(row['matched_permutation_action'] for row in group):
            raise ValueError('The independently scored permutation changed the action budget')
        gains = [0.5 if row['joint'] == 2 else -0.5 if row['joint'] == 1 else 0. for row in group]
        expected_gain += n * sum(gains) / len(group)
        block_summaries[f'{source}/{branch}'] = dict(eligible=len(group), actions=n, permutable=0 < n < len(group))
    if any(sum(row[arm + '_action'] for row in rows) != seal['counts'][arm] for arm in ARMS):
        raise ValueError('The original blind action count changed')
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / RESULT, dict(status='scored', cases=CASES, prediction_ref=prediction_ref,
                                  prediction_seal_sha256=pin, rows_sha256=sha256(table.read_bytes()).hexdigest(),
                                  calibration=seal['calibration'], actions=seal['counts'], scope=SCOPE, policy=POLICY,
                                  metrics={arm: summary(rows, arm, 'joint') for arm in ('joint', *ARMS)},
                                  coverage_only=seal['calibration']['threshold'] is None or not any(
                                      block['permutable'] for block in block_summaries.values()),
                                  permutation=dict(blocks=block_summaries, expected_delta_mrr25=expected_gain / CASES),
                                  new_model_requests=0, competition_submission=False))


def build(args):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    verified = {label: json.loads((REFS / f'075-{name}-2026-11-29.json').read_bytes()) for label, name in
                (('dev', 'v4-pc-dual-margin'), ('riken', 'riken-pc-dual-margin'), ('all', 'riken-all-top-five'))}
    if any(record['status'] != 'VERIFIED' for record in verified.values()):
        raise ValueError('Archived RIKEN and development scores must be verified')
    dev, prior, all_rows = (verified[name] for name in ('dev', 'riken', 'all'))
    imports = ('import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\nfrom math import isfinite\n'
               'from pathlib import Path\nfrom random import Random\n'
               'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    constants = {name: globals()[name] for name in ('PRED', 'SEAL', 'ROWS', 'RESULT', 'ARMS', 'POLICY',
                                                    'MIN_PEERS', 'MIN_DEVELOPMENT', 'MIN_SOURCE', 'SEED')}
    constants.update(CASES=riken.CASES, SCANS=riken.SCANS, SCOPE=riken.SCOPE, MODELS=dual.MODELS, MARGIN=dual.MARGIN,
                     MIN_SUPPORT=dual.MIN_SUPPORT, PANEL_CASES=dual.COUNTS, DEV_SEAL=dual.SEAL, DEV_PRED=dual.PREDICTIONS,
                     DEV_WRAPPED_REF=f'jiyujia/{dual.SLUG}/2',
                     RIKEN_DUAL_SEAL=riken.SEAL, RIKEN_DUAL_PRED=riken.PREDICTIONS, RIKEN_GRADE=riken.RESULT,
                     RIKEN_GRADE_ROWS=riken.ROWS, RIKEN_TOP_SEAL=all_five.SEAL, RIKEN_TOP_PRED=all_five.PREDICTIONS)
    helpers = functions(HERE.parent / 'library_support/riken_fp_uniq.py', ('digest', 'mounted', 'checked', 'write_json'))
    helpers = helpers.replace('def mounted(', 'def find_mounted(', 1)
    # freeze_native verifies byte hashes while bridge_scans and checked_json consume paths.
    dev_native = functions(HERE / 'v4_pc_dual_margin_replay.py', ('packed_json', 'freeze_native'))
    dev_native = dev_native.replace('digest(packed_json(', 'digest_bytes(packed_json(').replace('checked(', 'read_bound(')
    bound = ('def read_bound(path, expected):\n    return checked(path, expected).read_bytes()\n\n'
             'def digest_bytes(raw):\n    return sha256(raw).hexdigest()')
    shared = [helpers, bound, functions(HERE / 'pc_guard_blind_score.py', ('checked_json',))]
    if args.prediction_seal is None:
        src = (REFS / dev['rows']).read_bytes()
        if sha256(src).hexdigest() != dev['result']['rows_sha256']:
            raise ValueError('The exact development acquisition labels changed')
        source_by_panel = {panel: {} for panel in dual.COUNTS}
        for row in csv.DictReader(StringIO(src.decode())):
            source = 'Eawag' if row['source'] == 'MassBank_Eawag' else row['source']
            source_by_panel[row['panel']][row['molecule_id']] = source
        if {p: len(v) for p, v in source_by_panel.items()} != dual.COUNTS:
            raise ValueError('Incomplete development acquisition census')
        config = dict(development=(dev['predict_ref'], dev['prediction_seal_sha256']),
                      riken_dual=(prior['predict_ref'], prior['prediction_seal_sha256']),
                      riken_top_five=(all_rows['predict_ref'], all_rows['prediction_seal_sha256']),
                      development_source_sha256=sha256(src).hexdigest(),
                      bridge=all_rows['prediction']['inputs']['bridge'], archive=all_rows['prediction']['inputs']['archive'])
        mounts = [config[k][0] for k in ('development', 'riken_dual', 'riken_top_five', 'bridge', 'archive')]
        mounts += [dev['prediction']['inputs'][panel]['ref'] for panel in dual.COUNTS]
        slug = SLUG
        stages = [common['METRIC_BOOTSTRAP'], dev_native,
                  functions(HERE / 'riken_pc_dual_margin_replay.py', ('bridge_scans', 'read_lane')),
                  functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                  functions(Path(__file__), ('neutral_formula', 'case_evidence', 'exact_records', 'development', 'predict')),
                  f'predict({config!r}, {source_by_panel!r})']
        datasets = [common['WHEEL'] + '/1']
    else:
        if not re.fullmatch('[a-f0-9]{64}', args.prediction_seal):
            raise ValueError('Require the exact immutable blind prediction seal')
        prediction = f'jiyujia/{SLUG}/{args.prediction_version}'
        config = dict(prediction=(prediction, args.prediction_seal), control=(prior['grade_ref'], prior['result_sha256']))
        slug, mounts, datasets = SLUG + '-score', [prediction, prior['grade_ref']], []
        stages = [functions(HERE / 'npx_head_protection.py', ('summary',)),
                  functions(HERE / 'riken_pc_dual_margin_replay.py', ('rank_transposition',)),
                  functions(Path(__file__), ('grade',)), f'grade({config!r})']
    code = '\n\n'.join((imports, *(f'{k}={v!r}' for k, v in constants.items()), *shared, *stages)) + '\n'
    compile(code, slug, 'exec')
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    args.out.mkdir(parents=True)
    (args.out / 'run.py').write_text(code)
    (args.out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=metadata['id'] + '/1', runtime_sha256=sha256(code.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), mounts=mounts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prediction-seal')
    parser.add_argument('--prediction-version', type=int, default=1, choices=range(1, 1000), metavar='VERSION')
    print(json.dumps(build(parser.parse_args())))
