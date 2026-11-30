"""Build the E18096 C41 head witness and a detached Kaggle CPU grade."""

import argparse
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e18096_v80_native_stage_grade as native
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import riken_pc_dual_margin_replay as physical
import timstof_np_v2_e18096 as panel
from v4_pc_dual_margin_replay import MARGIN, MIN_SUPPORT


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-e18096-v80-c41-physical-head'
SEAL = 'e18096_c41_physical_head_seal.json'
PLAN = 'e18096_c41_physical_head.json'
RESULT = 'e18096_c41_physical_head_score.json'
NPX_NOOP = 'gate failed: original bytes kept'
BEFORE = 'pc_guard_pre_e180x.csv'
MODELS = ('ice', 'gl')
LOCK = .825
POLICY = (
    'On the exact source-held protonated timsTOF E18096 v80 replay, reserve the original C41 PubChem head only. '
    'Keep APEX, strong library and the original C45 early-only head action protected. Require the original '
    'C41 head to already be at terminal positions 2–5, with the same neutral formula as its incumbent. '
    'Require pre-fusion or C45 to place the C41 identity ahead of the terminal head, with both identities '
    'observed in that same earlier list before outer priors. Require native ICEBERG and GLACIER on the exact '
    'same ordered measured scans to favor it by at least five percent of each p90–p10 common literal score '
    'span. Swap exactly the head and the incumbent slot. No new candidates, new model requests or tuning. '
    'For this isolated assay the sealed NPX no-op is verified by literal byte parity. The existing production '
    'completion and FT instrument guards are unchanged. C41 and these corroborating scores are dependent.'
)


@lru_cache(maxsize=8000)
def formula(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None and Chem.GetFormalCharge(mol) == 0 else None


def head_slot(order, challenger, prefusion, early, ice, glacier, identify):
    from numpy import quantile

    identity = identify(challenger) if challenger else None
    terminal = ranks(order, identify)
    incumbent = identify(order[0])
    position = terminal.get(identity, 0)
    if not 2 <= position <= 5:
        return 'c41_outside_terminal_2_to_5', 0, ()
    if (composition := formula(order[0])) is None or composition != formula(order[position - 1]):
        return 'different_neutral_formula', 0, ()
    witnesses = []
    for treatment, sequence in (('prefusion', prefusion), ('c45', early)):
        previous = ranks(sequence, identify)
        if identity in previous and incumbent in previous and previous[identity] < previous[incumbent]:
            witnesses.append(treatment)
    if not witnesses:
        return 'no_preprior_corroboration', 0, ()
    common = sorted(ice.keys() & glacier.keys())
    # Require exact representatives and avoid selecting arbitrary aliases by their scores.
    literal = order[position - 1]
    if len(common) < MIN_SUPPORT or order[0] not in common or literal not in common:
        return 'insufficient_common_scores', 0, witnesses
    lo, hi = quantile([[model[literal] for literal in common] for model in (ice, glacier)], [.10, .90], axis=1)
    spans = hi - lo
    if any(not isfinite(span) or span <= 0 for span in spans):
        return 'insufficient_common_scores', 0, witnesses
    support = min((model[literal] - model[order[0]]) / span
                  for model, span in zip((ice, glacier), spans, strict=True))
    if support < MARGIN:
        return 'no_dual_margin', 0, witnesses
    return 'swap', position, witnesses


def apply_slot(order, slot):
    if not slot:
        return order
    if not 2 <= slot <= min(5, len(order)):
        raise ValueError('Invalid same-formula C41 head swap')
    edited = list(order)
    edited[0], edited[slot - 1] = edited[slot - 1], edited[0]
    return edited


def bridge_scans(bridge_path, seal):
    import pyarrow.parquet as pq

    source = payload_file(bridge_path.with_name('test.parquet'), seal['output_sha256']['test.parquet'])
    scans = defaultdict(list)
    for row in pq.read_table(source).to_pylist():
        spectrum = dict(mz=row['ms2_mzs'], it=row['ms2_normalized_intensities'], prec=row['precursor_mz'],
                        adduct=row['adduct'], mode=row['ionization_mode'], instrument=row['instrument_type'],
                        ce_ev=row['collision_energy_ev'], ce_orig=row['collision_energy_orig'],
                        ce_units=row['collision_energy_orig_units'])
        scans[row['molecule_id']].append((row['spectrum_id'], spectrum))
    return scans


def measured_energies(scans):
    counts = Counter()
    for _, scan in scans:
        values = scan['ce_ev']
        if (scan['instrument'] != 'timsTOF' or scan['mode'] != 'positive' or scan['adduct'] != '[M+H]+'
                or scan['ce_units'] != 'eV' or len(values) != 1 or not isfinite(values[0]) or values[0] <= 0):
            raise ValueError('Expected original measured protonated timsTOF scan records')
        counts[str(float(values[0]))] += 1
    return dict(counts)


def propose(order, c41, prefusion, early, measured, lanes, protected, identify):
    if len(lanes) != len(MODELS):
        raise ValueError('Expected an ICEBERG and a GLACIER lane')
    c45 = nominate(order, early, dict.fromkeys(BRANCHES, ()), protected, identify)
    c45_slot = c45['slots']['early_only']
    exact = bool(measured) and all(request == measured for request, _ in lanes)
    if protected:
        reason, slot, witnesses = 'protected_library_or_apex', 0, ()
    elif c45_slot:
        reason, slot, witnesses = 'protected_c45_precedence', 0, ()
    elif not exact:
        reason, slot, witnesses = 'missing_exact_same_scans', 0, ()
    else:
        reason, slot, witnesses = head_slot(order, c41, prefusion, early, lanes[0][1], lanes[1][1], identify)
    return dict(slot=slot, reason=reason, witnesses=witnesses, c45_slot=c45_slot, matched_both_lanes=exact)


def predict(archive, bridge):
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Unexpected official identity runtime')
    RDLogger.DisableLog('rdApp.*')
    location = mounted(archive['ref'].split('/')[1], ARCHIVE_SEAL)
    root = location.parent
    slates = read_archived_slates(archive)
    pins = archive['stage_files']

    def read(name):
        return checked(root / name, pins[name])

    queries = mounted(bridge['ref'].split('/')[1], 'acquisition_bridge_seal.json')
    query_seal = checked(queries, bridge['sha256'])
    if ((query_seal['status'], query_seal['cases'], query_seal['scans'], query_seal['labels_exported'],
         query_seal['competition_submission'], query_seal['source_holdout'], query_seal['scan_eV'])
            != ('BRIDGED', CASES, SCANS, False, False, ['enveda180'], ENERGIES)
            or bridge['sha256'] != archive['bridge_sha256']
            or query_seal['output_sha256']['test.parquet'] != archive['query_sha256']):
        raise ValueError('Wrong anonymous E18096 acquisition bridge')
    scans = bridge_scans(queries, query_seal)
    stock, early, c41, post = (slates[name] for name in ('terminal', 'C45', 'C41', 'pre_VT'))
    prefusion = read('e004_candidate_inputs.json')['prefusion']
    ids = {f'E96_{i:04d}' for i in range(1, CASES + 1)}
    if any(value.keys() != ids for value in (stock, early, c41, post, scans, prefusion)):
        raise ValueError('Different measured stock, E180X or upstream roster')
    scan_records = [entry for rows in scans.values() for entry in rows]
    if (len(scan_records) != SCANS or len({sid for sid, _ in scan_records}) != SCANS
            or measured_energies(scan_records) != ENERGIES):
        raise ValueError('The sealed 241 native timsTOF scans changed')
    before = rankings(payload(root / BEFORE, pins[BEFORE]))
    if (before.keys() != ids or pins['pc_guard_pre_npx.csv'] != pins[BEFORE]
            or payload(root / 'pc_guard_pre_npx.csv', pins[BEFORE]) != payload(root / BEFORE, pins[BEFORE])
            or archive['stage_status']['npx'] != NPX_NOOP or read('npx_audit.json')['status'] != NPX_NOOP
            or archive['stage_status']['e180x'] != 'applied' or read('e180x_audit.json')['status'] != 'applied'
            or any(Counter(before[mid]) != Counter(post[mid]) for mid in ids)):
        raise ValueError('The known NPX no-op or exact E180X reorder changed')
    apex = read('pc_guard_apex_provenance.json')
    observed = apex['observed']
    actions = read('pc_guard_blind_actions.json')
    lib = pq.read_table(payload_file(root / 'frozen_candidate_evidence.parquet', pins['frozen_candidate_evidence.parquet']),
                        columns=['molecule_id', 'library_max']).to_pandas()
    maxima = lib.groupby('molecule_id').library_max.max().to_dict()
    if (apex['verified_both_sources'] is not True or not observed.keys() <= ids
            or any(type(flag) is not bool for flag in observed.values())
            or any(observed.values()) or apex['original_audit']['promoted']
            or pins['submission_pre_apex_extlib.csv'] != pins['pc_guard_post_apex.csv']
            or payload(root / 'submission_pre_apex_extlib.csv', pins['pc_guard_post_apex.csv'])
               != payload(root / 'pc_guard_post_apex.csv', pins['pc_guard_post_apex.csv'])
            or actions.keys() != ids or not maxima.keys() <= ids):
        raise ValueError('Different original APEX or library guard evidence')
    lanes = {name: read_lane(root, name, stock) for name in MODELS}
    if any(lane[2]['hashes'] != {fname: pins[fname] for fname in lane[2]['hashes']} for lane in lanes.values()):
        raise ValueError('ICEBERG or GLACIER lane differs from the exact GPU archive')

    identify, counts, choices = identity_function(), Counter(), {}
    for mid in sorted(ids):
        order, original_action = stock[mid], actions[mid]
        strength = maxima.get(mid)
        strength = None if strength is None or not isfinite(strength) else strength
        guard = observed.get(mid) is not False or strength is None or strength >= LOCK
        if (original_action['apex_promotion'] is not observed.get(mid) or original_action['library_max'] != strength
                or original_action['guarded_no_apex_weak'] is not (not guard)
                or original_action['complete_stages'] is not False):
            raise ValueError('Original APEX, weak-library or NPX abstention did not reproduce')
        challenger = c41[mid][0] if c41[mid] else None
        key = identify(challenger) if challenger else None
        measured = [scan for _, scan in scans[mid]]
        lane_rows = [(requests.get(mid, {}).get('spectra'), scores.get(mid, {}))
                     for requests, scores, _ in (lanes[model] for model in MODELS)]
        decision = propose(order, challenger, prefusion[mid], early[mid], measured, lane_rows, guard, identify)
        counts['matched_both_scan_lanes'] += decision['matched_both_lanes']
        counts['eligible_weak_no_apex'] += not guard
        if key is not None:
            counts['resolved_c41_head'] += 1
            for name, sequence in (('prefusion', prefusion[mid]), ('c45', early[mid]), ('terminal', order)):
                position = ranks(sequence, identify).get(key, 0)
                counts[f'c41_head_is_{name}_head'] += position == 1
                counts[f'c41_head_in_{name}_2_to_5'] += 2 <= position <= 5
                counts[f'c41_head_missing_in_{name}'] += position == 0
        counts['protected_c45_head_actions'] += bool(decision['c45_slot'])
        counts[decision['reason']] += 1
        for name in decision['witnesses']:
            counts[f'pair_corroborated_by_{name}'] += 1
        choices[mid] = dict(stock=order, **decision)
    decision_pin = emit(out / PLAN, choices)
    seal = dict(status='sealed', cases=CASES, scans=SCANS, no_labels=True, competition_submission=False,
                policy=POLICY, archive=archive, bridge=bridge, actions_sha256=decision_pin,
                new_model_requests=0, counts=dict(counts))
    seal_pin = emit(out / SEAL, seal)
    print(json.dumps(dict(seal_sha256=seal_pin, counts=counts)), flush=True)


def payload_file(path, pin):
    if digest(path) != pin:
        raise ValueError(f'Changed archived input {path.name}')
    return path


def grade(archive, predict_pin, answered):
    path = mounted(SLUG + '-blind', SEAL)
    seal = checked(path, predict_pin)
    if ((seal['status'], seal['cases'], seal['scans'], seal['no_labels'], seal['competition_submission'],
         seal['new_model_requests'], seal['policy'], seal['archive'])
            != ('sealed', CASES, SCANS, True, False, 0, POLICY, archive)):
        raise ValueError('The expected label-free pair plan was not sealed')
    decisions = checked(path.with_name(PLAN), seal['actions_sha256'])
    reference_path = mounted(answered['ref'].split('/')[1], answered['result_name'])
    reference = checked(reference_path, answered['result_sha256'])
    if (reference['status'] != 'scored' or reference['archive'] != archive or reference['cases'] != CASES
            or reference['scans'] != SCANS or reference['new_model_requests'] or reference['relay'] is not None):
        raise ValueError('The stock grade does not use the exact mounted native archive')
    raw = payload(reference_path.with_name(answered['row_name']), reference['rows_sha256'])
    prior_rows = {row['molecule_id']: int(row['terminal']) for row in csv.DictReader(StringIO(raw.decode()))}
    groups, _, truth, audit = load_partition()
    if (groups.keys() != truth.keys() or truth.keys() != decisions.keys() or decisions.keys() != prior_rows.keys()
            or len(truth) != CASES or sum(map(len, groups.values())) != SCANS or audit['excluded']
            or audit['source_hashes'] != archive['label_inputs'] or audit['both_scaffold_disjoint'] != 7):
        raise ValueError('The detached qualification, action or original stock roster changed')
    identify, outcome = identity_function(), []
    for mid, label in truth.items():
        target = label['identity']
        case = decisions[mid]
        stock, slot = case['stock'], case['slot']
        variant = apply_slot(stock, slot)
        original, edited = (next((i for i, s in enumerate(order, 1) if identify(s) == target), 0)
                            for order in (stock, variant))
        if (original != prior_rows[mid] or bool(slot) != (case['reason'] == 'swap')
                or (slot and (case['c45_slot'] or not case['matched_both_lanes'] or not case['witnesses']))
                or (0 < original <= 5) != (0 < edited <= 5)
                or bool(original) != bool(edited)):
            raise ValueError('The archived stock rank, top-five membership or candidate coverage differs')
        outcome.append(dict(molecule_id=mid, scaffold=label['scaffold'] or mid, stock=original, edited=edited,
                            action=bool(slot), strict=label['train_scaffold_disjoint'] and label['prior_scaffold_disjoint']))
    metrics = {name: dict(summary(entries, 'edited', 'stock'), actions=sum(row['action'] for row in entries))
               for name, entries in (('all', outcome), ('strict_scaffold', [r for r in outcome if r['strict']]))}
    for report in metrics.values():
        for values in report['cutoffs'].values():
            values.update(gained=len(values['gained']), lost=len(values['lost']))
    result = dict(status='scored', cases=CASES, scans=SCANS, policy=POLICY, archive=archive['ref'],
                  blind_sha256=predict_pin, stock_grade_sha256=answered['result_sha256'],
                  matched_stock_ranks=CASES, new_model_requests=0, competition_submission=False, metrics=metrics)
    result_pin = emit(out / RESULT, result)
    print(json.dumps(dict(result_sha256=result_pin, metrics=metrics)), flush=True)


def build(stage, out, predict_pin=None, blind_version=1):
    archive, _, _ = native.verified_inputs(False)
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants = {key: getattr(native, key) for key in ('ARCHIVE_SEAL', 'GPU_MANIFEST', 'REQUIRED', 'PRE_VT', 'CASES', 'SCANS')}
    constants.update({key: globals()[key] for key in ('SLUG', 'SEAL', 'PLAN', 'RESULT', 'NPX_NOOP', 'BEFORE',
                                                    'MODELS', 'LOCK', 'MARGIN', 'MIN_SUPPORT', 'POLICY')})
    header = ('import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\n'
              'from math import isfinite\nfrom pathlib import Path\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    helper = FRONTIER / 'formula_fiddle/catalog_prior.py'
    methods = [functions(helper, ('checked', 'mounted', 'digest', 'emit')),
               functions(HERE / 'npx_head_protection.py', ('payload', 'rankings')),
               functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',))]
    datasets = [common['WHEEL'] + '/1']
    if stage == 'blind':
        receipt = json.loads((native.REFERENCES / '075-e18096-v80-source-held-2026-11-30.json').read_bytes())
        bridge = dict(ref=receipt['stages']['bridge']['ref'], sha256=archive['bridge_sha256'])
        if bridge['ref'] != 'jiyujia/enveda-075-e18096-v80-acquisition-bridge/1':
            raise ValueError('Require the exact independently accessible bridge version')
        constants.update(ENERGIES=native.source.ENERGIES, ARMS=('early_only', 'early_two_top3', 'early_two_first'),
                         BRANCHES=('main', 'pc', 'engine2'))
        methods.extend((getsource(native.read_archived_slates), getsource(physical.read_lane),
                        functions(HERE / 'c45_terminal_witness.py', ('ranks', 'molecular_formula', 'nominate')),
                        *map(getsource, (formula, head_slot, payload_file, bridge_scans, measured_energies, propose, predict))))
        mounts, outputs = [archive['ref'], bridge['ref']], [SEAL, PLAN]
        entry = f'predict({archive!r}, {bridge!r})'
    else:
        if not re.fullmatch('[0-9a-f]{64}', predict_pin or ''):
            raise ValueError('Grade requires the exact preceding blind seal SHA256')
        report = json.loads((native.REFERENCES / '075-e18096-v80-native-stage-score-2026-11-30.json').read_bytes())
        prior = report['stages']['grade']
        if (prior['status'] != 'VERIFIED' or prior['ref'] != f'{OWNER}/{native.SLUG}/1'
                or prior['result']['archive'] != archive or prior['result']['relay'] is not None
                or not re.fullmatch('[0-9a-f]{64}', prior['result_sha256'])):
            raise ValueError('Wait for the exact independent stage scorer to verify the original ranking')
        reference = dict(ref=prior['ref'], result_sha256=prior['result_sha256'], result_name=native.RESULT, row_name=native.ROWS)
        constants.update({key: getattr(panel, key) for key in ('PANEL', 'C41', 'PRIOR', 'FOLDS', 'COMPACT', 'PINS', 'SCAN_COLUMNS')})
        methods.extend((functions(helper, ('hill',)), functions(HERE / 'npx_head_protection.py', ('summary',)),
                        'from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
                        'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT=rdMolStandardize.TautomerEnumerator()',
                        functions(FRONTIER / 'e180_holdout/select.py', ('generic_mol', 'generic_scaffold', 'describe')),
                        *map(getsource, (panel.load_partition, apply_slot, grade))))
        mounts = [f'{OWNER}/{SLUG}-blind/{blind_version}', reference['ref'], panel.PANEL, panel.C41, panel.PRIOR]
        datasets.extend((panel.FOLDS, panel.COMPACT))
        outputs = [RESULT]
        entry = f'grade({archive!r}, {predict_pin!r}, {reference!r})'
    name = SLUG + '-' + stage
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key}={value!r}' for key, value in constants.items()), *methods, entry)) + '\n'
    compile(runtime, name, 'exec')
    meta = dict(id=f'{OWNER}/{name}', title=name, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', archive=archive, outputs=outputs,
                         labels_mounted=stage == 'grade', new_model_requests=0),
                         version=blind_version if stage == 'blind' else 1)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--predict-pin')
    cli.add_argument('--blind-version', type=int, default=1)
    print(json.dumps(build(**vars(cli.parse_args()))))
