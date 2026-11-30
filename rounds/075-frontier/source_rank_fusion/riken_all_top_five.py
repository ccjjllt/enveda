"""Replay archived RIKEN v4 heads with the existing dual-model scores."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions
import riken_pc_dual_margin_replay as prior
import v4_pc_dual_margin_replay as dual


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-riken-all-top-five'
SEAL = 'riken_all_top_five_seal.json'
PREDICTIONS = 'riken_all_top_five_predictions.json'
RESULT = 'riken_all_top_five_result.json'
ROWS = 'riken_all_top_five_rows.csv'
ARMS = ('all_same_formula', 'all_formulas')
POLICY = (
    'Preserve the archived v4 protections. Compare positions 2–5 against the incumbent using '
    'finite literal scores from both model requests on the exact ordered measured spectra. '
    'Require a common pool of five or more literals and positive p90–p10 spans. Require both '
    'normalized gaps to reach 0.05. Choose the largest lower gap, breaking ties by earlier '
    'original rank. Compare challengers matching the incumbent formula and all challengers. '
    'Exchange the winning position with first place. No new model requests or fitting.'
)


def molecular_formula(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None else None


def decide(order, protected, spectra_match, ice, glacier):
    from numpy import quantile

    case = dict(reason='protected', same_formula=[], paired=[], margins={}, choices=dict.fromkeys(ARMS, 0))
    if protected:
        return case
    leader = order[0]
    formula = molecular_formula(leader)
    same = [slot for slot, literal in enumerate(order[1:5], 2)
            if formula is not None and molecular_formula(literal) == formula]
    case.update(reason='scan_or_incumbent_missing', same_formula=same)
    if not spectra_match or leader not in ice or leader not in glacier:
        return case
    common = sorted(ice.keys() & glacier.keys())
    paired = [slot for slot, literal in enumerate(order[1:5], 2) if literal in ice and literal in glacier]
    case.update(reason='common_pool_too_small', paired=paired)
    if len(common) < MIN_SUPPORT:
        return case
    models = (ice, glacier)
    lo, hi = quantile([[model[literal] for literal in common] for model in models], [.10, .90], axis=1)
    spans = hi - lo
    if any(not isfinite(span) or span <= 0 for span in spans):
        return dict(case, reason='degenerate_common_pool')
    margins = {str(slot): [float((model[order[slot - 1]] - model[leader]) / span)
                           for model, span in zip(models, spans, strict=True)] for slot in paired}
    qualified = {int(slot): min(gaps) for slot, gaps in margins.items() if min(gaps) >= MARGIN}
    choices = {
        arm: max(allowed, key=lambda slot: (qualified[slot], -slot), default=0)
        for arm, allowed in zip(ARMS, (qualified.keys() & set(same), qualified), strict=True)
    }
    return dict(case, reason='scored', margins=margins, choices=choices)


def predict(config):
    ref, pin, seal_name, name = config['previous']
    path = mounted(seal_name, ref.split('/')[1])
    previous = checked_json(path, pin)
    records = checked_json(path.with_name(name), previous['predictions_sha256'])
    if (previous['status'] != 'sealed' or (previous['cases'], previous['scans']) != (CASES, SCANS)
            or previous['no_labels'] is not True or previous['new_model_requests'] or len(records) != CASES):
        raise ValueError('Unexpected archived head predictions or roster')
    bridge_ref, bridge_pin, bridge_name = config['bridge']
    path = mounted(bridge_name, bridge_ref.split('/')[1])
    bridge = checked_json(path, bridge_pin)
    scans = bridge_scans(path, bridge)
    scan_ids = {sid for rows in scans.values() for sid, _ in rows}
    if (previous['inputs']['bridge_pin'] != bridge_pin or bridge['status'] != 'BRIDGED'
            or (bridge['cases'], bridge['scans']) != (CASES, SCANS) or scans.keys() != records.keys()
            or len(scan_ids) != SCANS or sum(map(len, scans.values())) != SCANS):
        raise ValueError('Measured acquisition bridge and ranking roster differ')
    archive_ref, archive_pin, archive_name = config['archive']
    archive = checked(mounted(archive_name, archive_ref.split('/')[1]), archive_pin)
    if previous['inputs']['archive_pin'] != archive_pin:
        raise ValueError('Archive differs from the sealed previous experiment')
    lanes = {model: read_lane(archive.parent, model, records) for model in MODELS}
    if {model: lane[2] for model, lane in lanes.items()} != previous['lane_artifacts']:
        raise ValueError('Model request, scores or metadata hashes differ')
    cases, counts = {}, Counter()
    for mid, record in sorted(records.items()):
        order, protected = record['joint'], record['protected']
        if type(protected) is not bool or not 1 <= len(order) == len(set(order)) <= 25:
            raise ValueError(f'Unexpected original candidate list for {mid}')
        native = [scan for _, scan in scans[mid]]
        matched = bool(native) and all(lane[0].get(mid, {}).get('spectra') == native for lane in lanes.values())
        case = decide(order, protected, matched, *(lanes[name][1].get(mid, {}) for name in MODELS))
        cases[mid] = dict(case, protected=protected, size=len(order), locked_slot=record['locked_slot'],
                          normalized_margin_slot=record['normalized_margin_slot'])
        counts.update([case['reason']])
        counts.update(matching_scan_queries=matched, paired_any_queries=bool(case['paired']),
                      same_formula_queries=bool(case['same_formula']),
                      paired_same_formula_queries=bool(set(case['same_formula']) & set(case['paired'])),
                      paired_candidates=len(case['paired']),
                      paired_same_formula_candidates=len(set(case['same_formula']) & set(case['paired'])))
        counts.update({arm: bool(case['choices'][arm]) for arm in ARMS})
    payload = write_json(out / PREDICTIONS, cases)
    write_json(out / SEAL, dict(status='sealed', cases=CASES, scans=SCANS, policy=POLICY, scope=SCOPE, inputs=config,
                               no_labels=True, new_model_requests=0, counts=dict(counts), predictions_sha256=payload))


def score(config):
    ref, pin = config['prediction']
    path = mounted(SEAL, ref.split('/')[1])
    seal = checked_json(path, pin)
    choices = checked_json(path.with_name(PREDICTIONS), seal['predictions_sha256'])
    if (seal['status'] != 'sealed' or (seal['cases'], seal['scans']) != (CASES, SCANS)
            or seal['no_labels'] is not True or seal['new_model_requests'] or seal['policy'] != POLICY):
        raise ValueError('Invalid no-forward prediction seal')
    ref, original_pin, result_name, rows_name = config['control']
    path = mounted(result_name, ref.split('/')[1])
    control = checked_json(path, original_pin)
    if (control['status'] != 'scored' or control['cases'] != CASES
            or control['prediction_seal_sha256'] != seal['inputs']['previous'][1]):
        raise ValueError('The original scores use a different RIKEN prediction version')
    with checked(path.with_name(rows_name), control['rows_sha256']).open(newline='') as stream:
        originals = list(csv.DictReader(stream))
    if not len(choices) == len(originals) == CASES or choices.keys() != {row['molecule_id'] for row in originals}:
        raise ValueError('Score-only ranks and prediction roster differ')
    rows = []
    for original in originals:
        mid = original['molecule_id']
        case = choices[mid]
        baseline = int(original['joint'])
        prior_slot = int(original['normalized_margin_slot'])
        old_nominee = rank_transposition(baseline, prior_slot)
        if (str(case['protected']) != original['protected'] or not 0 <= baseline <= case['size']
                or case['locked_slot'] != int(original['locked_slot']) or case['normalized_margin_slot'] != prior_slot
                or old_nominee != int(original['normalized_margin'])):
            raise ValueError('Archived mask, previous action or independent rank differs')
        slots = case['choices']
        paired, same = set(case['paired']), set(case['same_formula'])
        if (case['protected'] and (any(slots.values()) or paired or same)
                or any(slot and (slot not in paired or min(case['margins'][str(slot)]) < MARGIN)
                       for slot in slots.values())
                or (slots['all_same_formula'] and slots['all_same_formula'] not in same)):
            raise ValueError('Proposed action violates an original mask or margin')
        rows.append(dict(molecule_id=mid, scaffold=original['scaffold'], protected=case['protected'],
                         joint=baseline, old_nominee=old_nominee,
                         same_formula_oracle=1 if baseline in same else baseline,
                         paired_same_formula_oracle=1 if baseline in paired & same else baseline,
                         paired_any_formula_oracle=1 if baseline in paired else baseline,
                         **{arm: rank_transposition(baseline, slots[arm]) for arm in ARMS},
                         **{arm + '_slot': slots[arm] for arm in ARMS}))
    if any(sum(bool(row[arm + '_slot']) for row in rows) != seal['counts'][arm] for arm in ARMS):
        raise ValueError('Reported action counts differ from score-only replay')
    metrics = {arm: summary(rows, arm, 'joint') for arm in
               ('old_nominee', *ARMS, 'same_formula_oracle', 'paired_same_formula_oracle', 'paired_any_formula_oracle')}
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / RESULT, dict(status='scored', cases=CASES, metrics=metrics, actions=seal['counts'],
                                  prediction_seal_sha256=pin, original_grade_sha256=original_pin,
                                  rows_sha256=digest(table), scope=SCOPE, policy=POLICY))


def build(args):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    receipt = json.loads((REFS / '075-riken-pc-dual-margin-2026-11-29.json').read_bytes())
    if receipt['status'] != 'VERIFIED':
        raise ValueError('Require the exact verified original dual-score replay')
    starter = ('import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from hashlib import sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    constants = dict(SEAL=SEAL, PREDICTIONS=PREDICTIONS, RESULT=RESULT, ROWS=ROWS, ARMS=ARMS, POLICY=POLICY,
                     CASES=prior.CASES, SCANS=prior.SCANS, SCOPE=prior.SCOPE, MODELS=dual.MODELS,
                     MIN_SUPPORT=dual.MIN_SUPPORT, MARGIN=dual.MARGIN)
    shared = [functions(HERE.parent / 'library_support/riken_fp_uniq.py', ('digest', 'mounted', 'checked', 'write_json')),
              functions(HERE / 'pc_guard_blind_score.py', ('checked_json',))]
    if args.prediction_seal is None:
        archive, bridge = receipt['predict_mounts'][:2]
        pins = receipt['prediction']['inputs']
        config = dict(previous=(receipt['predict_ref'], receipt['prediction_seal_sha256'], prior.SEAL, prior.PREDICTIONS),
                      bridge=(bridge, pins['bridge_pin'], prior.base.BRIDGE_SEAL),
                      archive=(archive, pins['archive_pin'], prior.base.BLIND_SEAL))
        slug, mounts = SLUG, [receipt['predict_ref'], archive, bridge]
        runtime = (common['METRIC_BOOTSTRAP'],
                   functions(HERE / 'riken_pc_dual_margin_replay.py', ('bridge_scans', 'read_lane')),
                   functions(Path(__file__), ('molecular_formula', 'decide', 'predict')), f'predict({config!r})')
        datasets = [common['WHEEL'] + '/1']
    else:
        if not re.fullmatch('[a-f0-9]{64}', args.prediction_seal):
            raise ValueError('Require the exact prediction seal SHA-256')
        prediction = f'jiyujia/{SLUG}/{args.prediction_version}'
        config = dict(prediction=(prediction, args.prediction_seal),
                      control=(receipt['grade_ref'], receipt['result_sha256'], prior.RESULT, prior.ROWS))
        slug, mounts = SLUG + '-score', [prediction, receipt['grade_ref']]
        runtime = (functions(HERE / 'npx_head_protection.py', ('summary',)),
                   functions(HERE / 'riken_pc_dual_margin_replay.py', ('rank_transposition',)),
                   functions(Path(__file__), ('score',)), f'score({config!r})')
        datasets = []
    code = '\n\n'.join((starter, *(f'{key} = {value!r}' for key, value in constants.items()),
                        *shared, *runtime)) + '\n'
    compile(code, slug, 'exec')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'run.py').write_text(code)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                competition_sources=[], dataset_sources=datasets, docker_image=common['IMAGE'])
    metadata = json.dumps(meta, indent=2) + '\n'
    (args.out / 'kernel-metadata.json').write_text(metadata)
    return dict(ref=meta['id'], runtime_sha256=sha256(code.encode()).hexdigest(),
                metadata_sha256=sha256(metadata.encode()).hexdigest(), mounts=mounts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prediction-seal')
    parser.add_argument('--prediction-version', type=int, default=1, choices=range(1, 1000), metavar='VERSION')
    print(json.dumps(build(parser.parse_args())))
