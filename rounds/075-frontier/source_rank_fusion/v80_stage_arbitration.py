"""Fit a guarded pairwise head correction on exact, independent v80 source archives."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_physical_head as held
import e180121_v80_c41_public_grade as held_grade
import e180121_v80_public_truth_proof as proof
import exp355_terminal_physical as native
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-stage-arbitration'
SEAL = 'stage_arbitration_seal.json'
PLAN = 'stage_arbitration_slots.json'
GRADE = 'stage_arbitration_grade.json'
POLICY = (
    'Fit to historical terminal incumbent versus challenger disagreements on E18096 and RIKEN80. '
    'Hold the full E180121 domain blind and freeze all candidate membership and neutral formula slots. '
    'The only change is a same-formula exchange of the incumbent with a unique original top-five contender. '
    'Keep strong or missing reference support and APEX protected, as well as incomplete applied routes. '
    'Use exact earlier C41, prefusion, pre-APEX, pre-NPX and pre-VT ranks and optional paired ICEBERG/GLACIER '
    'margins on original scan arrays. Exclude fit truths sharing a generic scaffold or official identity '
    'with any held top-five candidate, and also enforce that exclusion inside leave-source-out calibration. '
    'Use a fixed ridge penalty, query-balanced binary labels on informative pairs, and choose a single '
    'threshold by average fit-only out-of-source reciprocal-rank gain subject to no worse source. '
    'Report stage-only, calibrated fusion and a sign-reversed physical-score control. No holdout truth '
    'during fit or prediction, no new forward requests, and no submission.'
)
FIT = ('e18096', 'riken80')
HELD = 'e180121'
ARMS = ('stock', 'stage', 'fusion', 'fusion_inverted')
MODELS = ('ice', 'gl')
THRESHOLDS = (.2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, 1.01)
LIBRARY_LOCK = .825


def stage_ranks(slate, identify):
    ranks = {}
    for i, literal in enumerate(slate, 1):
        key = identify(literal)
        if key is not None:
            ranks.setdefault(key, i)
    return ranks


def pairs(panel, inputs, identify):
    import numpy as np
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    stock, observed, lanes, stock_pin = archived(panel)
    path = checked(mounted(inputs, panel['ref'], ARCHIVE_SEAL), panel['seal'])
    manifest = json.loads(checked(path.with_name(GPU_MANIFEST), panel['gpu']).read_bytes())
    hashes = manifest['hashes']

    def source(name, reader):
        return reader(checked(path.with_name(name), hashes[name]).read_bytes())

    c41 = source('e004_candidate_inputs.json', json.loads)
    pre_apex = source('submission_pre_apex_extlib.csv', rankings)
    pre_npx = source('pc_guard_pre_npx.csv', rankings)
    prevt = source('submission_before_vt.csv', rankings)
    actions = source('pc_guard_blind_actions.json', json.loads)
    guards = source('pc_guard_apex_provenance.json', json.loads)
    native_stock = source('pc_guard_blind_predictions.json', json.loads)
    ids = stock.keys()
    if guards['verified_both_sources'] is not True or any(table.keys() != ids for table in
            (c41['pubchem'], c41['prefusion'], pre_apex, pre_npx, prevt, actions, native_stock)):
        raise ValueError('Archived source slates or protection roster changed')
    counts, output = Counter(), {}
    for mid, slate in sorted(stock.items()):
        if native_stock[mid]['stock'] != slate:
            raise ValueError('The sealed guard and terminal stock differ')
        candidates = [describe(literal) for literal in slate[:5]]
        head = candidates[0]
        key0 = identify(slate[0])
        if head is None or key0 is None or head[0] != key0[0]:
            raise ValueError('Unresolved terminal head identity')
        output[mid] = dict(size=len(slate), candidate_groups=[
            (row[0], row[3]) for row in candidates if row is not None], options={})
        action = actions[mid]
        strength = action['library_max']
        apex = guards['observed'].get(mid)
        weak = apex is False and strength is not None and isfinite(strength) and strength < LIBRARY_LOCK
        if (action['apex_promotion'] is not apex or action['guarded_no_apex_weak'] is not weak
                or native_stock[mid]['protected'] != (not weak or not action['complete_stages'])):
            raise ValueError('Historical APEX and weak-library proof changed')
        protected = not weak or (manifest['stage_status']['npx'] == 'applied' and not action['complete_stages'])
        counts['protected'] += protected
        if protected:
            continue
        scans = [scan for _, scan in observed[mid]]
        exact = bool(scans) and all(lanes[m][0].get(mid, {}).get('spectra') == scans for m in MODELS)
        counts['exact_scans'] += exact
        rank_maps = [stage_ranks(row, identify) for row in
                     (c41['pubchem'][mid]['pc'], c41['prefusion'][mid], pre_apex[mid], pre_npx[mid], prevt[mid])]
        formulas = [CalcMolFormula(mol) if (mol := Chem.MolFromSmiles(s)) is not None
                    and Chem.GetFormalCharge(mol) == 0 and len(Chem.GetMolFrags(mol)) == 1 else '' for s in slate]
        same_formula = [s for s, formula in zip(slate, formulas, strict=True) if formula == formulas[0]]
        scored = [lanes[m][1].get(mid, {}) if exact else {} for m in MODELS]
        scales = []
        for lane in scored:
            available = [lane[s] for s in same_formula if s in lane]
            scales.append(float(np.ptp(np.quantile(available, [.1, .9]))) if len(available) >= 2 else 0.)
        for slot, candidate in enumerate(candidates[1:], 2):
            literal = slate[slot - 1]
            key = identify(literal)
            if (candidate is None or key is None or candidate[0] != key[0] or key == key0
                    or not formulas[0] or formulas[slot - 1] != formulas[0]):
                continue
            source_gaps = [1. / ranks[key] if key in ranks else 0. for ranks in rank_maps]
            gains = [target - (1. / ranks[key0] if key0 in ranks else 0.)
                     for target, ranks in zip(source_gaps, rank_maps, strict=True)]
            paired = all(literal in lane and slate[0] in lane and scale > 0
                         for lane, scale in zip(scored, scales, strict=True))
            if not paired and not any(rank >= 1. / 3 for rank in source_gaps):
                continue
            physical = [max(-2., min(2., (lane[literal] - lane[slate[0]]) / scale))
                        for lane, scale in zip(scored, scales, strict=True)] if paired else [0., 0.]
            output[mid]['options'][slot] = (
                [1. / slot - 1., *gains], [float(paired), *physical])
            counts['pairs'] += 1
            counts['physical_pairs'] += paired
        counts['eligible'] += bool(output[mid]['options'])
    return output, stock_pin, dict(counts), stock


def rank_labels(panel, stock_pin, inputs):
    path = checked(mounted(inputs, panel['score'], panel['score_name']), panel['score_pin'])
    reference = json.loads(path.read_bytes())
    if reference['status'] != 'scored' or reference['rows_sha256'] != panel['rank_pin']:
        raise ValueError('The archived detached fitting ranks changed')
    if 'archive' in reference:
        prior = reference['archive']
        witness = (prior['ref'], prior['seal_sha256'], prior['gpu_archive_sha256'],
                   prior['stage_files']['koushik_stock.csv'])
        expected = (panel['ref'], panel['seal'], panel['gpu'], stock_pin)
    else:
        witness = tuple(reference[k] for k in ('blind_ref', 'blind_seal_sha256', 'gpu_archive_sha256'))
        expected = (panel['ref'], panel['seal'], panel['gpu'])
    if witness != expected:
        raise ValueError('Fit rank custody does not match the archived cohort')
    raw = checked(path.with_name(panel['rank_name']), panel['rank_pin']).read_text()
    return {row['molecule_id']: int(row[panel['rank_column']]) for row in csv.DictReader(StringIO(raw))}


def blocks(cases):
    groups = [group for case in cases.values() for group in case['candidate_groups']]
    return {key for key, _ in groups}, {scaffold for _, scaffold in groups}


def eligible_labels(labels, stock, blocked):
    keys, scaffolds = blocked
    selected = {}
    for mid, rank in labels.items():
        if not 0 <= rank <= len(stock[mid]):
            raise ValueError('Invalid legacy terminal target rank')
        if rank:
            row = describe(stock[mid][rank - 1])
            if row is None:
                raise ValueError('Missing fit scaffold or identity')
            if row[0] not in keys and row[3] not in scaffolds:
                selected[mid] = rank
    return selected


def design(option, arm):
    from math import copysign

    stage, (available, ice, gl) = option
    if arm == 'stage':
        return stage
    if arm == 'fusion_inverted':
        ice, gl = -ice, -gl
    agreement = copysign(min(abs(ice), abs(gl)), ice) if ice * gl > 0 else 0.
    return [*stage, available, ice, gl, agreement]


def fit_model(groups, arm):
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    features, target, weight = [], [], []
    for cases, ranks in groups:
        for mid, rank in sorted(ranks.items()):
            options = cases[mid]['options']
            relevant = [(slot, value) for slot, value in options.items() if rank in (1, slot)]
            for slot, value in relevant:
                features.append(design(value, arm))
                target.append(int(rank == slot))
                weight.append(1. / len(relevant))
    counts = {str(label): target.count(label) for label in (0, 1)}
    if min(counts.values()) < 3:
        return dict(counts=counts, intercept=0., coef=[])
    model = LogisticRegression(C=.25, max_iter=500)
    model.fit(np.asarray(features), target, sample_weight=weight)
    return dict(counts=counts, intercept=float(model.intercept_[0]), coef=model.coef_[0].tolist())


def proposal(case, model, arm):
    from math import exp

    if not model['coef'] or not case['options']:
        return 0, 0.
    logits = [(model['intercept'] + sum(w * x for w, x in zip(model['coef'], design(row, arm), strict=True)),
               -slot) for slot, row in case['options'].items()]
    logit, position = max(logits)
    return -position, 1. / (1. + exp(-logit))


def switch_rank(rank, slot):
    if not slot:
        return rank
    if rank == 1:
        return slot
    return 1 if rank == slot else rank


def calibrate(groups, stock, available, outer_blocked, arm):
    fold_predictions = {}
    for name in FIT:
        other, = (source for source in FIT if source != name)
        hidden = blocks(groups[name])
        combined = tuple(left | right for left, right in zip(outer_blocked, hidden, strict=True))
        labels = eligible_labels(available[other], stock[other], combined)
        model = fit_model([(groups[other], labels)], arm)
        fold_predictions[name] = {
            mid: (rank, *proposal(groups[name][mid], model, arm))
            for mid, rank in available[name].items()}

    frontier = []
    for threshold in THRESHOLDS:
        deltas, action_counts = {}, {}
        for name, rows in fold_predictions.items():
            revised = [(rank, slot if probability >= threshold else 0) for rank, slot, probability in rows.values()]
            deltas[name] = sum(1. / switch_rank(rank, slot) - 1. / rank for rank, slot in revised) / max(1, len(rows))
            action_counts[name] = sum(bool(slot) for _, slot in revised)
        frontier.append(dict(threshold=threshold, source_gain=deltas, actions=action_counts))
    no_loss = [row for row in frontier if all(delta >= -1e-12 for delta in row['source_gain'].values())]
    chosen = max(no_loss, key=lambda row: (sum(row['source_gain'].values()), row['threshold']))
    model = fit_model([(groups[name], available[name]) for name in FIT], arm)
    return dict(model=model, threshold=chosen['threshold'], oof=frontier)


def blind(panels):
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('Unexpected holdout labels or chemistry environment')
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    cases, stock_pins, coverage, stock, ranks = {}, {}, {}, {}, {}
    for name, panel in panels.items():
        cases[name], stock_pins[name], coverage[name], stock[name] = pairs(panel, inputs, identify)
        if name in FIT:
            ranks[name] = rank_labels(panel, stock_pins[name], inputs)
            if ranks[name].keys() != stock[name].keys():
                raise ValueError('Cross-cohort fit rank and frozen archive IDs differ')
    if stock_pins[HELD] != E121_STOCK:
        raise ValueError('The holdout stock differs from the exact independently graded output')
    outer_blocked = blocks(cases[HELD])
    available = {name: eligible_labels(ranks[name], stock[name], outer_blocked) for name in FIT}
    trained = {arm: calibrate(cases, stock, available, outer_blocked, arm) for arm in ('stage', 'fusion')}
    prediction = {}
    for mid, case in cases[HELD].items():
        slots = {'stock': 0}
        for arm in ARMS[1:]:
            fit = trained['fusion' if arm == 'fusion_inverted' else arm]
            slot, confidence = proposal(case, fit['model'], arm)
            slots[arm] = slot if confidence >= fit['threshold'] else 0
        prediction[mid] = dict(size=case['size'], eligible=list(case['options']), slots=slots)
    result = dict(status='sealed', policy=POLICY, panels=panels, stock_pins=stock_pins, coverage=coverage,
                  fit_counts={name: len(available[name]) for name in FIT}, fitted=trained,
                  held_actions={arm: sum(bool(row['slots'][arm]) for row in prediction.values()) for arm in ARMS},
                  held_labels_mounted=False, competition_submission=False, runtime_sha256=digest(Path(__file__)),
                  plan_sha256=write_json(out / PLAN, prediction))
    print(json.dumps(dict(seal_sha256=write_json(out / SEAL, result), **result)), flush=True)


def grade(panel, truth_source, blind_pin, arbitration_seal):
    path = checked(mounted(inputs, BLIND_REF, arbitration_seal), blind_pin)
    sealed = json.loads(path.read_bytes())
    if ((sealed['status'], sealed['policy'], sealed['stock_pins'][HELD], sealed['panels'][HELD],
         sealed['held_labels_mounted'], sealed['competition_submission'])
            != ('sealed', POLICY, E121_STOCK, panel, False, False)):
        raise ValueError('The held prediction was not frozen against the exact approved input')
    predictions = json.loads(checked(path.with_name(PLAN), sealed['plan_sha256']).read_bytes())
    archive, _, _, stock_pin = archived(panel)
    truth, binding, truth_pin = read_public_assignment(
        inputs, panel['bridge'], panel['bridge_pin'], truth_source['compact_ref'], truth_source['compact_sha256'])
    if (stock_pin != E121_STOCK or truth_pin != TRUTH_PIN or
            binding != dict(exact_compact_scan_bindings=SCANS, distinct_peak_signatures=SCANS, ambiguous_scan_signatures=0)
            or not (predictions.keys() == truth.keys() == archive.keys())):
        raise ValueError('The exact publicly reproduced independent scoring roster changed')
    identify = identity_function()
    groups = defaultdict(list)
    for mid, prediction in predictions.items():
        slate = archive[mid]
        keys = list(map(identify, slate))
        if (None in keys or len(set(keys)) != len(keys) or set(prediction['slots']) != set(ARMS)
                or prediction['size'] != len(keys) or prediction['slots']['stock']
                or any(slot and slot not in prediction['eligible'] for slot in prediction['slots'].values())):
            raise ValueError('The held action changed the original slate or violated eligibility')
        target = truth[mid]['identity']
        rank = keys.index(target) + 1 if target in keys else 0
        row = dict(molecule_id=mid, scaffold=truth[mid]['scaffold'] or mid,
                   **{arm: switch_rank(rank, slot) for arm, slot in prediction['slots'].items()})
        groups['all'].append(row)
        if prediction['eligible']:
            groups['eligible'].append(row)
    comparisons = [(arm, 'stock') for arm in ARMS] + [('fusion','stage'), ('fusion','fusion_inverted')]
    metrics = {name: {f'{arm}_vs_{base}': summary(rows, arm, base) for arm, base in comparisons}
               for name, rows in groups.items()}
    for table in metrics.values():
        for result in table.values():
            for hit in result['cutoffs'].values():
                hit.update(gained=len(hit['gained']), lost=len(hit['lost']))
    baseline = metrics['all']['stock_vs_stock']
    if (abs(baseline['mrr25'] - E121_MRR) > 1e-12
            or [baseline['cutoffs'][k]['count'] for k in (1, 5, 25)] != E121_CUTOFFS):
        raise ValueError('Earlier independent terminal baseline does not reproduce')
    result = dict(status='scored', policy=POLICY, blind_sha256=blind_pin, stock_sha256=stock_pin,
                  truth_sha256=truth_pin, coverage=sealed['coverage'], held_actions=sealed['held_actions'],
                  fitted=sealed['fitted'], fit_counts=sealed['fit_counts'], metrics=metrics,
                  individual_rows_exported=False, competition_submission=False, runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(result_sha256=write_json(out / GRADE, result), **result)), flush=True)


def pins():
    panels = native.panel_pins()
    e121 = held.build_inputs()
    bridge, _ = held.mirror.qualified_bridge()
    if bridge['aggregate_sha256'] != e121['bridge_sha256']:
        raise ValueError('The original owner bridge must match the verified archive byte for byte')
    receipt = json.loads((held.source.REFERENCES / '075-e180121-v80-source-held-zhuating-2026-11-30.json').read_bytes())
    archive = receipt['result']
    prior = json.loads((held.source.REFERENCES / '075-e180121-v80-c41-public-grade-2026-11-30.json').read_bytes())
    if prior['status'] != 'VERIFIED' or prior['result']['roster_truth_sha256'] != held_grade.TRUTH_SHA:
        raise ValueError('Detached E180121 truth is unverified')
    forward = json.loads((held.source.REFERENCES / '075-e180121-exp355-terminal-fresh-2026-12-01.json').read_bytes())['blind']
    verified = forward['result']
    if (forward['kaggle_status'] != 'COMPLETE' or forward['readback_source_matches'] is not True
            or verified['pins'] != e121 or verified['stock_sha256'] != prior['result']['pins']['stock_sha256']
            or verified['coverage']['exact_requests'] != held.source.CASES):
        raise ValueError('The exact acquired dual-lane proof changed')
    hashes = verified['archive_lane_sha256']
    panels[HELD] = dict(cases=held.source.CASES, scans=held.source.SCANS, ref=e121['archive_ref'],
                        seal=e121['archive_sha256'], gpu=archive['gpu_archive_sha256'], bridge=bridge['ref'],
                        bridge_pin=e121['bridge_sha256'], query=held.source.QUERY_SHA,
                        lane=dict(hashes))
    if len(panels[HELD]['lane']) != 6:
        raise ValueError('The exact physical source pair is incomplete')
    return panels, prior['result']['pins']['stock_sha256'], prior['result']['metrics']['all']['stock_mrr25']


def build(role, out, blind_pin=None, blind_version=2, grade_version=2):
    panels, stock_pin, baseline = pins()
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    const = {name:globals()[name] for name in ('SEAL', 'PLAN', 'GRADE', 'POLICY', 'FIT', 'HELD', 'ARMS',
                                               'MODELS', 'THRESHOLDS', 'LIBRARY_LOCK')}
    const.update(ARCHIVE_SEAL=native.stage.ARCHIVE_SEAL, GPU_MANIFEST=native.stage.GPU_MANIFEST,
                 BRIDGE_SEAL=native.riken.base.BRIDGE_SEAL, SOURCE_SHA=native.riken.base.V80_SHA,
                 E121_STOCK=stock_pin, E121_MRR=baseline, E121_CUTOFFS=[74, 97, 106],
                 TRUTH_PIN=held_grade.TRUTH_SHA, BLIND_REF=f'{OWNER}/{SLUG}-blind/{blind_version}')
    header = ('import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n'
              'from hashlib import file_digest,sha256\nfrom io import StringIO\nfrom math import isfinite\n'
              'from pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    pinned_code = (
        functions(HERE / 'npx_head_protection.py', ('rankings', 'summary')),
        *map(getsource, (native.native.payload_file, native.native.bridge_scans, native.riken.read_lane,
                         native.archived, native.write_json, switch_rank)),
    )
    datasets = [common['WHEEL'] + '/1']
    if role == 'blind':
        runtime = (
            header, common['METRIC_BOOTSTRAP'], 'from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
            'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT = rdMolStandardize.TautomerEnumerator()',
            functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
            functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            functions(FRONTIER / 'e180_holdout/select.py', ('generic_mol', 'describe')), *pinned_code,
            *map(getsource, (stage_ranks, pairs, rank_labels, blocks, eligible_labels, design, fit_model, proposal,
                             calibrate, blind)),
        )
        mounts = list(dict.fromkeys(ref for name, item in panels.items()
                                    for ref in (item['ref'], item['bridge'], item.get('score')) if ref))
        entry, outputs = f'blind({panels!r})', [SEAL, PLAN]
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Detached grade must be pinned to exact frozen blind output')
        truth = held_grade.verified_truth()
        arbitration_seal = const.pop('SEAL')
        runtime = (header, *proof.proof_runtime(common, 'public'), *pinned_code, getsource(grade))
        mounts = [const['BLIND_REF'], panels[HELD]['ref'], panels[HELD]['bridge']]
        datasets.append(truth['compact_ref'])
        entry, outputs = f'grade({panels[HELD]!r}, {truth!r}, {blind_pin!r}, {arbitration_seal!r})', [GRADE]
    code = '\n\n'.join((*runtime, '\n'.join(f'{k}={v!r}' for k, v in const.items()), entry)) + '\n'
    slug = f'{SLUG}-{role}'
    compile(code, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, metadata, code.encode(), dict(stage=role, outputs=outputs, device='CPU'),
                         version=blind_version if role == 'blind' else grade_version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    parser.add_argument('--blind-version', type=int, choices=(2,), default=2)
    parser.add_argument('--grade-version', type=int, choices=(2,), default=2)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
