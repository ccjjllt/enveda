"""Cross the archived C34 start and ICEBERG/GLACIER C41 scores on fixed support."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_native_ce_stage_trace as stage
from real_trace_build import functions
from v80_depth_forward import MODEL_PINS


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-casmi2022-c41-acq-cross'
FILES = ('casmi2022_c41_acq_cross_seal.json', 'casmi2022_c41_acq_cross.json')
SCORE = 'casmi2022_c41_acq_cross_score.json'
ROWS = 'casmi2022_c41_acq_cross_ranks.csv'
ASSET = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
ARMS = ('missing', 'measured')
MODELS = ('ice', 'gl')
ACQUISITION_FIELDS = {'ce_ev', 'ce_orig', 'ce_units', 'instrument'}
STUDY = ('Reproduce exact C41 PubChem order for both archived native C34 starts. '
         'Cross only on the same real [M+H]+ scan, ignoring only acquisition metadata on the request, '
         'with finite scores from both models in both runs for every candidate in a repeated-formula '
         'slot of the fixed start. Each start can abstain separately. No new model requests or changes '
         'to candidate sets, C32, any fusion, or the submitted order.')


def planner(pins, inputs, arm):
    info = pins['archives'][arm]
    files = info['files']
    sealed = file_for(inputs, info['source_ref'], BLIND_SEAL)
    seal = json.loads(checked(sealed, pins['origins'][arm]))
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['no_labels'] is not True
            or seal['roster_sha256'] != ROSTER_PIN or seal['competition_submission']):
        raise ValueError(f'Unexpected source prediction seal for {arm}')

    def read(name):
        return json.loads(checked(sealed.with_name(name), files[name]))

    provenance = read('final_top5_c41_provenance.json')
    lane_pins = {name: value for name, value in files.items() if name.startswith(('ice_work/', 'gl_work/'))}
    if provenance['file_sha256'] != lane_pins:
        raise ValueError(f'Physical archives and the stage trace disagree for {arm}')
    native = {model: load_native_lane(sealed.parent, model, lane_pins) for model in MODELS}
    pc = read('pc_lists.json')
    c41 = read('e004_candidate_inputs.json')['pubchem']
    library = provenance['library']
    if (len(pc) != CASES or roster(pc) != ROSTER_PIN or pc.keys() != c41.keys()
            or not library.keys() <= pc.keys() or any(not isfinite(x) for x in library.values())
            or any(not request.keys() <= pc.keys() or status != 'ok' for request, _, status in native.values())):
        raise ValueError(f'Unexpected C34, C41 or original physical coverage for {arm}')
    return dict(pc=pc, c41=c41, library=library, native=native)


def checked_helpers(inputs):
    helpers = {}
    for model, (dirname, name, pin) in WRAPPER_PINS.items():
        path, = [p for p in inputs.rglob(name) if dirname in p.parts and ASSET.split('/')[1] in p.parts]
        checked(path, pin)
        helpers[model] = original_helper(path.parent, model)
    return helpers


def scan_roster(record, mid):
    requests = [record['native'][model][0].get(mid, {}).get('spectra') for model in MODELS]
    if not requests[0] or requests[0] != requests[1] or len(requests[0]) != 1:
        return None
    scan, = requests[0]
    if scan.get('adduct') != '[M+H]+' or scan.get('mode') != 'positive':
        return None
    required = {'mz', 'it', 'prec', 'adduct', 'mode'}
    if not required <= scan.keys() or not scan['mz'] or len(scan['mz']) != len(scan['it']):
        return None
    return {key: value for key, value in scan.items() if key not in ACQUISITION_FIELDS}


def c41_permutation(start, scores, helpers):
    literals, keys, fz, forms = start
    ice, gl = scores
    order = list(range(len(literals)))
    if forms and ice:
        args = (literals, keys, fz, forms)
        order = list(helpers['ice'].rerank(*args, ice, lam=1.0, top_n=25))
        if gl and any(v is not None for v in gl.values()):
            order = list(helpers['gl'].rerank_multi(*args, [ice, gl], [1.0, 1.0], top_n=25))
    if (sorted(order) != list(range(len(literals))) or forms
            and any(forms[i] != forms[j] for i, j in enumerate(order))):
        raise ValueError('Author C41 changed the candidate roster or a formula slot')
    return order


def fixed_start(source, files, scores, helpers, mid, identify):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    input_list, actual = source['pc'][mid], source['c41'][mid]
    literal, keys, fz = (input_list['pc'], input_list['pc_keys'], input_list['pc_fz'])
    if (not len(literal) == len(keys) == len(fz) == len(set(literal)) == len(set(keys)) <= 25
            or any(not isfinite(value) for value in fz)):
        raise ValueError(f'Unexpected original C34 fields for {mid}')
    weak_library = source['library'].get(mid, 1.) < .9
    forms = [CalcMolFormula(Chem.MolFromSmiles(s)) for s in literal] if weak_library else []
    start = (literal, keys, fz, forms)
    order = c41_permutation(start, scores, helpers)
    replicated = [literal[i] for i in order]
    if ([keys[i] for i in order] != actual['pc_keys'] or replicated != actual['pc']
            or (fz[:1] + [fz[i] for i in order][1:]) != actual['pc_fz']):
        raise ValueError(f'Author C41 native replay differed for {mid}/{files}')
    form_counts = Counter(forms)
    repeated = {s for s, form in zip(literal, forms) if form_counts[form] > 1}
    return start, repeated, branch_keys(replicated, identify)


def finite_at(mapping, repeated):
    return all(type(mapping.get(s)) in (int, float) and isfinite(mapping[s]) for s in repeated)


def crossover(inputs, out, pins):
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3' or any(any(inputs.rglob(n)) for n in (LABEL_FILE, LABEL_MANIFEST,
                                                                               EXPOSURE_FILE)):
        raise ValueError('A C41 blind crossover requires the metric RDKit with no scoring artifacts')
    trace = file_for(inputs, pins['trace_ref'], STAGE_SEAL)
    stage = json.loads(checked(trace, pins['trace_sha256']))
    if (stage['status'] != 'sealed' or stage['no_labels'] is not True or stage['cases'] != CASES
            or stage['origins'] != pins['origins'] or stage['sources'] != pins['archives']
            or stage['roster_sha256'] != ROSTER_PIN or stage['new_model_requests']):
        raise ValueError('Expected the exact verified two-run stage trace')
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    records = {arm: planner(pins, inputs, arm) for arm in ARMS}
    helpers = checked_helpers(inputs)
    result = {}
    support = {arm: Counter() for arm in ARMS}
    for mid in sorted(records['missing']['pc']):
        spectra = [scan_roster(records[arm], mid) for arm in ARMS]
        matched_scan = spectra[0] is not None and spectra[0] == spectra[1]
        lanes = {a: [records[a]['native'][model][1].get(mid, {}) for model in MODELS] for a in ARMS}
        row = {}
        for name, other in (ARMS, ARMS[::-1]):
            start, repeated, native = fixed_start(records[name], name, lanes[name], helpers, mid, identify)
            status, cross = 'matched_support', None
            if not repeated:
                status = 'no_mutable_formula_slot'
            elif not matched_scan:
                status = 'scan_not_matched'
            elif not all(finite_at(mapping, repeated) for lane in lanes.values() for mapping in lane):
                status = 'score_support_incomplete'
            else:
                native_supported = c41_permutation(start, [{s: m[s] for s in repeated} for m in lanes[name]], helpers)
                if branch_keys([start[0][i] for i in native_supported], identify) != native:
                    raise ValueError(f'Author C41 changed when using only relevant scores {name}/{mid}')
                crossed = c41_permutation(start, [{s: m[s] for s in repeated} for m in lanes[other]], helpers)
                cross = branch_keys([start[0][i] for i in crossed], identify)
            support[name][status] += 1
            row[name] = dict(native=native, cross=cross, support=status,
                             raw=branch_keys(start[0], identify), repeated_formula_slots=len(repeated))
        result[mid] = row
    output_pin = write_json(out / FILES[1], result)
    write_json(out / FILES[0], dict(status='sealed', cases=CASES, roster_sha256=ROSTER_PIN,
                                   stage_trace_sha256=pins['trace_sha256'], source_seals=pins['origins'],
                                   native_exact_replay={arm: CASES for arm in ARMS}, no_labels=True,
                                   prediction_sha256=output_pin, support=support, study=STUDY,
                                   new_model_requests=0, competition_submission=False))
    print(json.dumps(support), flush=True)


def paired(rows, left, right):
    def reciprocal(rank):
        return 1 / rank if rank else 0.

    values = [(row[left], row[right]) for row in rows if row[left] is not None and row[right] is not None]
    if not values:
        return dict(cases=0, delta_mrr25=None)
    a, b = zip(*values, strict=True)
    differences = [reciprocal(y) - reciprocal(x) for x, y in values]
    return dict(cases=len(values), before_mrr25=fsum(map(reciprocal, a)) / len(a),
                after_mrr25=fsum(map(reciprocal, b)) / len(b), delta_mrr25=fsum(differences) / len(a),
                improved=sum(d > 0 for d in differences), regressed=sum(d < 0 for d in differences),
                top1_gained=sum(x != 1 and y == 1 for x, y in values),
                top1_lost=sum(x == 1 and y != 1 for x, y in values))


def grade(inputs, out, pins, blind_ref, blind_pin):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    prediction = file_for(inputs, blind_ref, FILES[0])
    seal = json.loads(checked(prediction, blind_pin))
    table = json.loads(checked(prediction.with_name(FILES[1]), seal['prediction_sha256']))
    if (seal['status'] != 'sealed' or seal['study'] != STUDY or seal['roster_sha256'] != ROSTER_PIN
            or seal['native_exact_replay'] != {arm: CASES for arm in ARMS} or len(table) != CASES
            or roster(table) != ROSTER_PIN or seal['source_seals'] != pins['origins']
            or seal['stage_trace_sha256'] != pins['trace_sha256'] or not seal['no_labels']
            or seal['competition_submission'] or seal['new_model_requests']):
        raise ValueError('Expected the exact detached C41 cross replay seal')
    source = file_for(inputs, pins['stage_score_ref'], STAGE_RESULT)
    prior = json.loads(checked(source, pins['stage_score_sha256']))
    native = list(csv.DictReader(StringIO(checked(source.with_name(STAGE_ROWS), prior['rows_sha256']).decode())))
    label_path = file_for(inputs, LABEL_REF, LABEL_MANIFEST)
    manifest = json.loads(checked(label_path, LABEL_MANIFEST_PIN))
    labels = list(csv.DictReader(StringIO(checked(label_path.with_name(LABEL_FILE), LABEL_PIN).decode())))
    exposure = file_for(inputs, pins['exposure_ref'], EXPOSURE_FILE)
    audit = json.loads(checked(exposure, pins['exposure']))
    holdout = json.loads(checked(exposure.with_name(audit['eligible_ids']['file']), pins['eligible']))
    control = {row['molecule_id']: row for row in native}
    if (set(holdout) != control.keys() or len(holdout) != len(native) or len(native) != 42
            or prior['trace_seal_sha256'] != pins['trace_sha256'] or prior['eligible_ids_sha256'] != pins['eligible']
            or not prior['official_v4_reproduced'] or set(table) != {r['molecule_id'] for r in labels}
            or len(labels) != CASES or manifest['cohort_roster_sha256'] != ROSTER_PIN
            or not manifest['labels_exported'] or manifest['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN):
        raise ValueError('C41 scoring failed to bind the individually verified 42-case scores')
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label['molecule_id']
        if mid not in control:
            continue
        truth = fingerprint(identify, label['truth_smiles'])
        if truth is None:
            raise ValueError(f'Unresolved independently held structure at {mid}')
        row = dict(molecule_id=mid)
        for a in ARMS:
            data = table[mid][a]
            for key in ('raw', 'native', 'cross'):
                slate = data[key]
                row[f'{a}_{key}'] = None if slate is None else slate.index(truth) + 1 if truth in slate else 0
            if (row[f'{a}_raw'] != int(control[mid][f'{a}_c34_pubchem'])
                    or row[f'{a}_native'] != int(control[mid][f'{a}_c41_pubchem'])):
                raise ValueError(f'C34 or C41 control truth rank differs at {mid}/{a}')
            row[f'{a}_support'] = data['support']
        rows.append(row)
    full = [row for row in rows if all(row[f'{a}_cross'] is not None for a in ARMS)]
    effects = dict(native_all_42=paired(rows, 'missing_native', 'measured_native'),
                   physical_on_missing=paired(rows, 'missing_native', 'missing_cross'),
                   physical_on_measured=paired(rows, 'measured_cross', 'measured_native'),
                   native_on_complete=paired(full, 'missing_native', 'measured_native'),
                   start_at_missing_physical=paired(full, 'missing_native', 'measured_cross'),
                   start_at_measured_physical=paired(full, 'missing_cross', 'measured_native'),
                   physical_at_missing_start=paired(full, 'missing_native', 'missing_cross'),
                   physical_at_measured_start=paired(full, 'measured_cross', 'measured_native'))
    interaction = (effects['physical_at_measured_start']['delta_mrr25']
                   - effects['physical_at_missing_start']['delta_mrr25']) if full else None
    with (out / ROWS).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / SCORE, dict(status='scored', cases=len(rows), complete_factorial=len(full), effects=effects,
                                 support={a: Counter(row[f'{a}_support'] for row in rows) for a in ARMS},
                                 interaction_mrr25=interaction, native_rank_parity={a: len(rows) for a in ARMS},
                                 eligible_ids_sha256=pins['eligible'], blind_ref=blind_ref, blind_sha256=blind_pin,
                                 rows_sha256=sha256((out / ROWS).read_bytes()).hexdigest(), study=STUDY,
                                 new_model_requests=0, competition_submission=False))
    print(json.dumps(effects), flush=True)


def verified_pins():
    prior = json.loads((stage.REFS / '075-casmi2022-v4-acquisition-stages-2026-11-30.json').read_bytes())
    if (prior['status'] != 'VERIFIED' or prior['prediction']['new_model_requests'] != 0
            or prior['result']['cases'] != 42 or not prior['result']['official_v4_reproduced']
            or set(prior['prediction']['sources']) != set(ARMS)):
        raise ValueError('The byte-bound stage trace has not been independently verified')
    control = stage.input_pins()
    return dict(trace_ref=prior['ref'], trace_sha256=prior['prediction_seal_sha256'],
                origins=prior['prediction']['origins'], archives=prior['prediction']['sources'],
                stage_score_ref=prior['grade_ref'], stage_score_sha256=prior['result_sha256'],
                **{key: control[key] for key in ('exposure_ref', 'exposure', 'eligible')})


def build(out, owner, blind_ref=None, blind_pin=None):
    pins = verified_pins()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {n: getattr(stage.baseline, n) for n in ('BLIND_SEAL', 'LABEL_REF', 'LABEL_MANIFEST',
                                                          'LABEL_MANIFEST_PIN', 'LABEL_FILE', 'LABEL_PIN',
                                                          'EXPOSURE_FILE', 'CASES', 'ROSTER_PIN')}
    constants.update({n: globals()[n] for n in ('ARMS', 'MODELS', 'FILES', 'SCORE', 'ROWS', 'ASSET',
                                               'ACQUISITION_FIELDS', 'STUDY')})
    constants.update(STAGE_SEAL=stage.SEAL, STAGE_RESULT=stage.RESULT, STAGE_ROWS=stage.ROWS,
                     WRAPPER_PINS={a: (d, n, files[n]) for a, (d, n, files) in MODEL_PINS.items()})
    sections = [
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'from io import StringIO\nfrom math import fsum, isfinite\nfrom pathlib import Path\n'
        'import csv,json,subprocess,sys\ninputs, out = Path("/kaggle/input"), Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *(getsource(f) for f in (stage.native.file_for, stage.native.checked, stage.write_json,
                                 stage.roster, stage.fingerprint)),
    ]
    assets = [common['WHEEL'] + '/1']
    if blind_ref is None:
        slug, outputs = SLUG, FILES
        refs = [pins['trace_ref'], *(pins['archives'][a]['source_ref'] for a in ARMS)]
        assets.append(ASSET)
        sections.extend((functions(HERE.parent / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
                         functions(HERE.parent / 'final_native_top5_production/route.source', ('load_native_lane',)),
                         *(getsource(f) for f in (stage.branch_keys, planner, checked_helpers, scan_roster,
                                                  c41_permutation, fixed_start, finite_at, crossover)),
                         f'crossover(inputs, out, {pins!r})'))
    else:
        slug, outputs = SLUG + '-score', (SCORE, ROWS)
        refs = [blind_ref, pins['stage_score_ref'], pins['exposure_ref'], stage.baseline.LABEL_REF]
        sections.extend((getsource(paired), getsource(grade), f'grade(inputs, out, {pins!r}, {blind_ref!r}, {blind_pin!r})'))
    runtime = '\n\n'.join(sections) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=assets,
                competition_sources=[], kernel_sources=refs, docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta_pin = stage.write_json(out / 'kernel-metadata.json', meta)
    return dict(ref=f'{owner}/{slug}/1', outputs=outputs, mounts=refs, datasets=assets,
                metadata_sha256=meta_pin, runtime_sha256=sha256(runtime.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--owner', default='jiyujia')
    parser.add_argument('--blind-ref')
    parser.add_argument('--blind-pin')
    args = parser.parse_args()
    if (not re.fullmatch(r'[a-z0-9_-]+', args.owner) or bool(args.blind_ref) != bool(args.blind_pin)
            or args.blind_ref and (not re.fullmatch(rf'[a-z0-9_-]+/{SLUG}/[1-9][0-9]*', args.blind_ref)
                                   or not re.fullmatch(r'[0-9a-f]{64}', args.blind_pin))):
        parser.error('Expected a valid owner and the exact paired blind version and seal if grading')
    print(json.dumps(build(**vars(args)), indent=2))
