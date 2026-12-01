"""Challenge the v80 head with paired dual-model evidence on E180121."""

import argparse
import ast
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import exp355_terminal_e180121_fresh as base
from pluskal_v80_acquisition_archive import write_package


OWNER = base.OWNER
SLUG = 'enveda-075-e180121-exp355-paired-head'
SEAL = 'exp355_paired_head_seal.json'
ORDERS = 'exp355_paired_head_orders.json'
RESULT = 'exp355_paired_head_grade.json'
CONDITIONS = ('real', 'plus', 'minus')
ARM_NAMES = ('stock', 'consensus', 'real', 'plus', 'minus')
PAIRS = (('stock', 'stock'), ('real', 'stock'), ('consensus', 'stock'), ('real', 'consensus'),
         ('real', 'plus'), ('real', 'minus'), ('plus', 'stock'), ('minus', 'stock'))
POLICY = (
    'Use the exact measured native timsTOF requests and frozen v80 candidate sets. Protect original APEX '
    'and strong or unknown library matches. Compare the incumbent with its distinct same-formula challengers '
    'already in the first five, including two-candidate groups. Score the same candidate group in both models '
    'on unmodified input and on both signed 0.073 Da shifts. Require strict consensus over the incumbent. '
    'For the primary pair rule, require each model’s margin in candidate midranks to exceed both alternate '
    'conditions, then break ties by the weaker model margin and original position. Treat each shifted input '
    'as signal once under the same rule. Swap only the chosen challenger and original head. Report unchanged '
    'stock and the real-only consensus arm; no fitting, labels or edits to candidates during prediction.'
)


def paired_choice(values, center, *, contrast):
    def midranks(scores):
        return [sum(item > other for other in scores) - sum(item < other for other in scores)
                for item in scores]

    views = {arm: [midranks(scores) for scores in models] for arm, models in values.items()}
    size = len(views[center][0])
    choices = []
    for i in range(1, size):
        measured = [scores[i] - scores[0] for scores in views[center]]
        if min(measured) <= 0:
            continue
        residual = [rank - max(views[name][k][i] - views[name][k][0] for name in views if name != center)
                    for k, rank in enumerate(measured)] if contrast else measured
        if min(residual) > 0:
            choices.append((min(residual), min(measured), -i))
    return -max(choices)[-1] if choices else 0


def shift_peaks(events, delta):
    out = [dict(scan, mz=[mz + delta for mz in scan['mz']]) for scan in events]
    if any(not all(isfinite(mz) and mz > 0 for mz in scan['mz']) for scan in out):
        raise ValueError('The matched shifts must preserve the measured peak budget')
    return out


def archived_events(inputs, archive_ref, archive_pin):
    source = checked(mounted(inputs, archive_ref, ARCHIVE_SEAL), archive_pin)
    manifest = json.loads(source.read_bytes())
    gpu = json.loads(checked(source.with_name(GPU_MANIFEST), GPU_SHA).read_bytes())
    if ((manifest['cases'], manifest['scans'], manifest['query_sha256'], manifest['gpu_archive_sha256'])
            != (CASES, SCANS, QUERY_SHA, GPU_SHA)):
        raise ValueError('The certified archived native requests changed')
    by_model = {}
    for name in ('ice', 'gl'):
        file = f'{name}_work/{name}_in.json'
        pin = PROOF_LANES[file]
        if gpu['hashes'][file] != pin:
            raise ValueError('The archive no longer binds the previously qualified exact spectra')
        rows = json.loads(checked(source.parent / file, pin).read_bytes())
        by_model[name] = {row['mid']: row['spectra'] for row in rows}
        if len(by_model[name]) != len(rows) or len(rows) != CASES:
            raise ValueError('The original native request roster changed')
    events = by_model['ice']
    if by_model['gl'] != events or sum(map(len, events.values())) != SCANS:
        raise ValueError('The original paired acquisition scope changed')
    return events


def archived_truth_acquisitions(inputs, archive_ref, archive_pin):
    events = archived_events(inputs, archive_ref, archive_pin)
    return {mid: [dict(precursor_mz=scan['prec'], base_peak_intensity=1.0, adduct=scan['adduct'],
                       ionization_mode=scan['mode'], instrument_type=scan['instrument'],
                       collision_energy_orig=scan['ce_orig'], collision_energy_orig_units=scan['ce_units'],
                       collision_energy_ev=scan['ce_ev'], ms2_mzs=scan['mz'],
                       ms2_normalized_intensities=scan['it']) for scan in scans] for mid, scans in events.items()}


def blind(pins):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('Expected the specified chemistry runtime and anonymous candidate archive')
    RDLogger.DisableLog('rdApp.*')
    root, files, stock = archive(pins)
    if ARCHIVE_ONLY:
        events = archived_events(inputs, pins['archive_ref'], pins['archive_sha256'])
        observed = {mid: [(f'{mid}:{i}', scan) for i, scan in enumerate(scans)] for mid, scans in events.items()}
    else:
        path = checked(mounted(inputs, pins['bridge_ref'], BRIDGE_SEAL), pins['bridge_sha256'])
        bridge = json.loads(path.read_bytes())
        if ((bridge['status'], bridge['cases'], bridge['scans'], bridge['scan_eV'])
                != ('BRIDGED', CASES, SCANS, ENERGIES)
                or bridge['output_sha256']['test.parquet'] != QUERY_SHA or bridge['labels_exported']
                or bridge['competition_submission'] or tuple(bridge['source_holdout']) != SOURCE_MASK):
            raise ValueError('The qualified label-free acquisition bridge changed')
        observed = bridge_scans(path, bridge)
    scans = [item for group in observed.values() for item in group]
    if (stock.keys() != observed.keys() or len(scans) != SCANS or len({sid for sid, _ in scans}) != SCANS
            or measured_energies(scans) != ENERGIES):
        raise ValueError('The original terminal roster or collision energies changed')

    def original(name):
        return json.loads(checked(root / name, files[name]).read_bytes())

    actions = original('pc_guard_blind_actions.json')
    apex = original('pc_guard_apex_provenance.json')
    if (apex['verified_both_sources'] is not True or stock.keys() != actions.keys()
            or not apex['observed'].keys() <= stock.keys()):
        raise ValueError('The original APEX protection evidence does not cover the same roster')
    lanes = {model: read_lane(root, model, stock) for model in MODELS}
    hashes = {name: pin for lane in lanes.values() for name, pin in lane[2]['hashes'].items()}
    if any(files[name] != pin for name, pin in hashes.items()):
        raise ValueError('The two native models do not match the frozen request lanes')
    old = {model: original(f'{model}_work/{model}_out.json.meta.json') for model in MODELS}
    requests, plans, frozen, counts = [], {}, {}, Counter()
    for mid, slate in sorted(stock.items()):
        events = [scan for _, scan in observed[mid]]
        exact = bool(events) and all(lanes[model][0].get(mid, {}).get('spectra') == events for model in MODELS)
        strength = actions[mid]['library_max']
        weak = apex['observed'].get(mid) is False and strength is not None and isfinite(strength) and strength < .825
        if actions[mid]['guarded_no_apex_weak'] is not weak:
            raise ValueError('The archived library or APEX decision disagrees with the checked facts')
        orders = {arm: list(range(len(slate))) for arm in ARM_NAMES}
        frozen[mid] = dict(orders=orders, exact=exact, active=False)
        counts.update(exact_requests=exact, protected=not weak)
        if not exact or not weak:
            continue
        formulas = [CalcMolFormula(m) if (m := Chem.MolFromSmiles(smi)) else '' for smi in slate[:5]]
        slots = [i for i, formula in enumerate(formulas) if formula and formula == formulas[0]]
        if len(slots) < 2:
            continue
        candidates = [slate[i] for i in slots]
        if len(set(candidates)) != len(candidates):
            raise ValueError('The registered stock contains a duplicate candidate in the same formula group')
        plans[mid] = (slots, candidates)
        for arm, peaks in zip(CONDITIONS, (events, shift_peaks(events, .073), shift_peaks(events, -.073)), strict=True):
            requests.append(dict(mid=mid + ':' + arm, cands=candidates, spectra=peaks))
        counts.update(planned_cases=1, planned_two_candidates=len(slots) == 2, planned_positions=len(slots))
    if counts['exact_requests'] != CASES or not plans:
        raise ValueError('The complete independently qualified source no longer reproduces')
    packages = mounted_models(inputs)
    helpers = {model: original_helper(packages[model], model) for model in MODELS}
    spectra = {row['mid']: json.dumps(row['spectra']).encode() for row in requests}
    with TemporaryDirectory(prefix='exp355-paired-head-', dir=out) as folder:
        scores, runtime = run_forward(requests, spectra, packages, helpers, old, Path(folder))
    for mid, (slots, candidates) in plans.items():
        values = {arm: [[scores[model].get(mid + ':' + arm, {}).get(smi) for smi in candidates]
                        for model in MODELS] for arm in CONDITIONS}
        if not all(finite_score(value) for models in values.values() for row in models for value in row):
            continue
        counts.update(complete_cases=1, complete_two_candidates=len(slots) == 2)
        frozen[mid]['active'] = True
        for arm in ARM_NAMES[1:]:
            center = 'real' if arm == 'consensus' else arm
            position = slots[paired_choice(values, center, contrast=arm != 'consensus')]
            order = frozen[mid]['orders'][arm]
            order[0], order[position] = order[position], order[0]
            counts.update({arm + '_head_swaps': position != 0,
                           arm + '_head_swaps_from_two': position != 0 and len(slots) == 2})
    if not counts['complete_cases']:
        raise ValueError('Both score lanes must cover at least one planned group')
    report = dict(status='sealed', pins=pins, policy=POLICY, cases=CASES, scans=SCANS, instrument='timsTOF',
                  scan_eV=ENERGIES, coverage=dict(counts), forward_rows=len(requests), model_runs=runtime,
                  weights=MODEL_PINS, stock_sha256=STOCK_PIN, orders_sha256=write_json(out / ORDERS, frozen),
                  labels_mounted=False, competition_submission=False, runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(seal_sha256=write_json(out / BLIND_SEAL, report), **report)), flush=True)


def replace_once(code, before, after):
    if code.count(before) != 1:
        raise ValueError('The qualified parent package changed')
    return code.replace(before, after)


def build(role, out, blind_pin=None, owner=OWNER):
    with TemporaryDirectory(prefix='exp355-paired-head-template-') as path:
        folder = Path(path) / 'parent'
        template = base.build(role, folder, blind_pin)
        metadata = json.loads((folder / 'kernel-metadata.json').read_bytes())
        code = (folder / metadata['code_file']).read_text()
    if role == 'blind':
        runtime = '\n\n'.join(map(getsource, (paired_choice, shift_peaks, blind)))
        code = replace_once(code, getsource(base.blind), runtime + '\n')
        product = [SEAL, ORDERS]
    else:
        code = replace_once(code, "set(arms) != {'stock', 'real', 'shift'}", 'set(arms) != set(ARM_NAMES)')
        code = replace_once(code, "pairs = (('stock', 'stock'), ('real', 'stock'), ('shift', 'stock'), ('real', 'shift'))",
                            'pairs = PAIRS')
        parent = f'{OWNER}/{base.SLUG}-blind/1'
        intended = f'{owner}/{SLUG}-blind/1'
        metadata['kernel_sources'] = [intended if name == parent else name for name in metadata['kernel_sources']]
        if intended not in metadata['kernel_sources']:
            raise ValueError('The grade no longer mounts the exact parent prediction')
        code = replace_once(code, f"BLIND={parent!r}", f"BLIND={intended!r}")
        product = [RESULT]
    archive_only = owner == 'qingyu1232'
    proof_lanes = {}
    if archive_only:
        pins = base.measured.build_inputs()
        witness = json.loads((base.measured.source.REFERENCES /
                              '075-e180121-exp355-terminal-fresh-2026-12-01.json').read_bytes())['blind']
        verified = witness['result']
        if (witness['kaggle_status'] != 'COMPLETE' or not witness['readback_source_matches']
                or verified['pins'] != pins or verified['coverage']['exact_requests'] != base.measured.source.CASES
                or verified['scans'] != base.measured.source.SCANS):
            raise ValueError('Earlier byte-identical scan custody did not verify')
        proof_lanes = verified['archive_lane_sha256']
        metadata['kernel_sources'].remove(pins['bridge_ref'])
        if role == 'grade':
            code = replace_once(code, "inputs, pins['bridge_ref'], pins['bridge_sha256'],",
                                "inputs, pins['archive_ref'], pins['archive_sha256'],")
    elif owner != OWNER:
        pins = base.measured.build_inputs()
        bridge, _ = base.measured.mirror.qualified_bridge()
        if bridge['ref'].split('/')[0] != owner or bridge['aggregate_sha256'] != pins['bridge_sha256']:
            raise ValueError('The fallback owner lacks a byte-identical qualified acquisition bridge')
        original_ref, alternate_ref = pins['bridge_ref'], bridge['ref']
        code = replace_once(code, f"'bridge_ref': {original_ref!r}", f"'bridge_ref': {alternate_ref!r}")
        if metadata['kernel_sources'].count(original_ref) != 1:
            raise ValueError('The pinned acquisition mount changed')
        metadata['kernel_sources'] = [alternate_ref if ref == original_ref else ref for ref in metadata['kernel_sources']]
    for key, old, new in (('BLIND_SEAL', base.SEAL, SEAL), ('ORDERS', base.ORDERS, ORDERS),
                          ('SCORE_RESULT', base.RESULT, RESULT), ('POLICY', base.POLICY, POLICY)):
        code = replace_once(code, f'{key}={old!r}', f'{key}={new!r}')
    lines = code.splitlines(keepends=True)
    entry = ast.parse(code).body[-1]
    if not isinstance(entry, ast.Expr) or not isinstance(entry.value, ast.Call):
        raise ValueError('The qualified parent entry changed')
    names = dict(CONDITIONS=CONDITIONS, ARM_NAMES=ARM_NAMES, PAIRS=PAIRS,
                 ARCHIVE_ONLY=archive_only, PROOF_LANES=proof_lanes)
    declarations = ''.join(f'{key}={value!r}\n' for key, value in names.items())
    if role == 'blind' or archive_only:
        declarations += '\n' + getsource(archived_events)
    if role == 'grade' and archive_only:
        declarations += '\n' + getsource(archived_truth_acquisitions) + '\nread_acquisitions = archived_truth_acquisitions\n'
    lines.insert(entry.lineno - 1, declarations)
    slug = f'{SLUG}-{role}'
    metadata.update(id=f'{owner}/{slug}', title=slug)
    runtime = ''.join(lines)
    compile(runtime, slug, 'exec')
    return write_package(out, metadata, runtime.encode(),
                         dict(stage=role, device=template['device'], outputs=product, blind_pin=blind_pin))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('blind', 'grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--blind-pin')
    cli.add_argument('--owner', choices=(OWNER, 'jiyujia', 'qingyu1232'), default=OWNER)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
