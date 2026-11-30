"""Score the sealed CASMI v4 formula decoys with MSBuddy v5, then grade independently."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import sys

import msbuddy_assets as assets


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-msbuddy-casmi-fixed'
PARENT = 'jiyujia/enveda-075-casmi2022-v4-missing-ce/1'
PARENT_PIN = 'f2457b0ffc8afba846bbd495d3deabc7c62aadeb7734de223a0ea9a17a8beefb'
EXPOSURE = 'jiyujia/enveda-075-casmi2022-holdout-exposure/3'
EXPOSURE_PIN = '04949b3b7e2aaf36e890c3c3c2edff11f5091f17a62072dd2a82102bba27ed68'
ASSET_SEAL = assets.SEAL
PREDICTION_SEAL = 'msbuddy_casmi_fixed_prediction.json'
PREDICTION_ROWS = 'msbuddy_casmi_fixed_rows.json'
SCORE = 'msbuddy_casmi_fixed_score.json'
SCORE_ROWS = 'msbuddy_casmi_fixed_ranks.csv'
ARMS = ('stock', 'real', 'zero')
POLICY = ('Hold fixed the distinct supported neutral formulas of the original v4 top-25 literal structures. '
          'Preserve whole slates with an unsupported formula instead of scoring an incomplete decoy pool. '
          'Use exact CASMI [M+H]+ precursor and measured fragments, with missing instrument and collision '
          'energy retained. The zero arm omits fragments without changing metadata or candidate formulas. '
          'The published MSBuddy v5 Stage-1 generator contributes native database/stitching features but '
          'cannot add or remove any fixed formula. Score all with native Stages 2–4. Use the native '
          'highest-posterior formula only when it beats native ABSENT. Honor the exact v4 library and APEX '
          'guard, then swap its first original representative into rank one. No tuning on CASMI labels.')


def mounted(root, ref, name):
    slug = ref.split('/')[1]
    path, = {p.resolve() for p in root.rglob(name) if slug in p.parts}
    return path


def checked(path, pin):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != pin:
        raise ValueError(f'Unexpected frozen input: {path.name}')
    return payload


def commit_json(path, value):
    payload = json.dumps(value, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def formula(smi):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    mol = Chem.MolFromSmiles(smi)
    if (mol is None or Chem.GetFormalCharge(mol) != 0 or len(Chem.GetMolFrags(mol)) != 1
            or any(atom.GetIsotope() for atom in mol.GetAtoms())):
        return None
    return rdMolDescriptors.CalcMolFormula(mol)


def read_parent(inputs):
    path = mounted(inputs, PARENT, BLIND_SEAL)
    seal = json.loads(checked(path, PARENT_PIN))
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['scans'] != CASES or seal['measured_ce']
            or seal['unknown_instrument'] != CASES or seal['query_sha256'] != QUERY_PIN
            or seal['roster_sha256'] != ROSTER_PIN or seal['blind_manifest_sha256'] != BLIND_PIN
            or not seal['no_labels'] or seal['competition_submission']):
        raise ValueError('Expected the exact parent missing-acquisition v4 predictions')
    parent_path = path.with_name(PREDICTIONS)
    rows = json.loads(checked(parent_path, seal['hashes'][PREDICTIONS]))
    roster = sha256(''.join(mid + '\n' for mid in rows).encode()).hexdigest()
    if len(rows) != CASES or roster != ROSTER_PIN or sum(r['guarded'] for r in rows.values()) != seal['actions']['guarded']:
        raise ValueError('Unexpected parent formula/structure roster or guard')
    return rows


def read_queries(inputs, parents):
    import pyarrow.parquet as pq

    path = mounted(inputs, BLIND_REF, BLIND_FILE)
    seal = json.loads(checked(path, BLIND_PIN))
    if (seal['status'] != 'sealed' or seal['mode'] != 'blind' or seal['labels_exported']
            or seal['scans'] != CASES or seal['ce_missing'] != CASES or seal['instrument_unknown'] != CASES
            or seal['measured_ce_ev'] or seal['measured_ce_nce'] or seal['cohort_roster_sha256'] != ROSTER_PIN
            or seal['outputs']['test.parquet']['sha256'] != QUERY_PIN):
        raise ValueError('Wrong blind original CASMI measurement asset')
    queries = pq.read_table(BytesIO(checked(path.with_name('test.parquet'), QUERY_PIN))).to_pylist()
    if ([q['molecule_id'] for q in queries] != list(parents)
            or len({q['spectrum_id'] for q in queries}) != CASES
            or any(q['adduct'] != '[M+H]+' or q['ionization_mode'] != 'positive'
                   or q['instrument_type'] != 'unknown' or q['collision_energy_ev'] is not None
                   or q['collision_energy_orig'] is not None or q['collision_energy_orig_units'] != 'unknown'
                   for q in queries)):
        raise ValueError('Wrong measured query roster, adduct or missing-metadata semantics')
    return queries


def read_assets(inputs, asset_ref, asset_pin, site):
    from importlib.metadata import version

    path = mounted(inputs, asset_ref, ASSET_SEAL)
    seal = json.loads(checked(path, asset_pin))
    if (seal['status'] != 'verified' or seal['input_data'] or seal['competition_submission']
            or seal['python'] != list(sys.version_info[:2]) or seal['release'] != RELEASE
            or seal['provenance'] != PROVENANCE or seal['code_license'] != 'Apache-2.0'
            or seal['imported']['format_version'] != 5 or seal['imported']['msbuddy'] != VERSION
            or seal['wheels'][MSB_WHEEL]['sha256'] != WHEEL_PIN or set(seal['files']) != set(ASSETS)):
        raise ValueError('Expected the verified MSBuddy public-only v5 seal')
    payload = path.with_name(PREFIX)
    for name, (_, expected) in ASSETS.items():
        info = seal['files'][name]
        if info['sha256'] != expected or file_info(payload / name) != {k: info[k] for k in ('sha256', 'bytes')}:
            raise ValueError(f'Author payload changed: {name}')
    install_wheels(path.with_name(WHEELS), site, seal['wheels'])
    sys.path.insert(0, str(site))
    if version('msbuddy') != VERSION:
        raise ValueError('Wrong MSBuddy runtime version')
    return dict(common_db=payload / 'common_db_v0.4.0.msbdb', formula_db=payload / 'formula_db_v0.4.0.msbdb',
                ml_model=payload / 'ml_v2.0.0.joblib')


def fixed_stage1(native, mass_elements, electron_mass):
    """Use the vendored Stage-1 semantics with a per-query candidate backend."""
    from types import FunctionType
    import numpy as np

    generate = native.__globals__['generate_candidates_fast_numba']

    def stage1(feature, *args, **kwargs):
        target = feature.casmi_fixed_counts

        def fixed_generate(precursor, mzs, intensities, ppm, ms1_tol, ms2_tol,
                           adduct_net, multiplicity, charge, adduct_mass, *rest):
            found, in_db, explained, mass_error = generate(
                precursor, mzs, intensities, ppm, ms1_tol, ms2_tol,
                adduct_net, multiplicity, charge, adduct_mass, *rest)
            lookup = {tuple(row): idx for idx, row in enumerate(found)}
            db = np.zeros(len(target), dtype=np.int8)
            bottom = np.zeros(len(target), dtype=np.float32)
            theo = (target.astype(np.float64) @ mass_elements * multiplicity
                    + adduct_mass - charge * electron_mass) / abs(charge)
            delta = theo - precursor
            error = np.asarray(delta / precursor * 1e6 if ppm else delta, dtype=np.float32)
            mask = []
            for i, count in enumerate(target):
                hit = lookup.get(tuple(count))
                mask.append(hit is not None)
                if hit is not None:
                    db[i], bottom[i], error[i] = in_db[hit], explained[hit], mass_error[hit]
            feature.casmi_original_generation = mask
            return target, db, bottom, error

        adapted_globals = dict(native.__globals__, generate_candidates_fast_numba=fixed_generate)
        adapted = FunctionType(native.__code__, adapted_globals, native.__name__, native.__defaults__, native.__closure__)
        result = adapted(feature, *args, **kwargs)
        if result['n_gen'] != len(target) or not np.array_equal(result['c_arr'], target):
            raise ValueError('Stage-1 reordered, enlarged or pruned the fixed formula pool')
        return result

    return stage1


def same_pool_prediction(inputs, out, asset_ref, asset_pin):
    from math import fsum, isfinite
    from unittest.mock import patch

    if any(any(inputs.rglob(name)) for name in (LABEL_FILE, LABEL_MANIFEST, EXPOSURE_FILE)):
        raise ValueError('Blind prediction cannot see held labels or exposure IDs')
    parents = read_parent(inputs)
    with TemporaryDirectory(prefix='msbuddy-casmi-cpu-') as directory:
        dependencies = read_assets(inputs, asset_ref, asset_pin, Path(directory) / 'site')
        import numpy as np
        from msbuddy import MetaFeature, MsbuddyConfig, Spectrum
        from msbuddy import _v2_engine as engine
        from msbuddy.load import init_db, init_ml_models
        from msbuddy.utils import SUPPORTED_ELEMENTS, _composition_to_array, read_formula
        from rdkit import RDLogger, rdBase

        if rdBase.rdkitVersion != '2026.03.3':
            raise ValueError('Unexpected RDKit representation')
        RDLogger.DisableLog('rdApp.*')
        queries = read_queries(inputs, parents)
        config = MsbuddyConfig(ms_instr=None, ppm=True, ms1_tol=10, ms2_tol=20, halogen=True,
                               parallel=False, max_candidates=25, data_files=dependencies)
        global_data = init_ml_models(init_db(data_files=dependencies), data_files=dependencies)
        if engine._get_v2_runtime(global_data)['format_version'] != 5:
            raise ValueError('Wrong MSBuddy staged runtime model')
        predictions, features, formula_order = {}, [], {}
        identity = identity_function()
        for row in queries:
            mid = row['molecule_id']
            stock = parents[mid]['v4']
            keys = list(map(identity, stock))
            guarded = parents[mid]['guarded']
            if not 1 <= len(stock) == len(set(keys)) <= 25 or None in keys or type(guarded) is not bool:
                raise ValueError(f'Unexpected v4 stock or guard for {mid}')
            aligned = list(map(formula, stock))
            candidates = list(dict.fromkeys(aligned))
            pred = dict(stock=stock, guarded=guarded, formulas=aligned, arms={})
            predictions[mid] = pred
            if None in candidates:
                pred['status'] = 'unsupported_formula_in_slate'
                continue
            try:
                compositions = [read_formula(f) for f in candidates]
            except ValueError:
                pred['status'] = 'unsupported_formula_in_slate'
                continue
            if any(set(c) - set(SUPPORTED_ELEMENTS) for c in compositions):
                pred['status'] = 'unsupported_formula_in_slate'
                continue
            target = np.ascontiguousarray([_composition_to_array(c) for c in compositions], dtype=np.int16)
            if len({tuple(item) for item in target}) != len(candidates) or np.any(target < 0):
                raise ValueError(f'Formula aliases or atom count overflow at {mid}')
            precursor = float(row['precursor_mz'])
            peaks, intensities = row['ms2_mzs'], row['ms2_normalized_intensities']
            if (not isfinite(precursor) or precursor <= 0 or not peaks or len(peaks) != len(intensities)
                    or not all(isfinite(x) and x > 0 for x in peaks)
                    or not all(isfinite(x) and x >= 0 for x in intensities) or not any(intensities)):
                raise ValueError(f'Invalid experimental input for {mid}')
            formula_order[mid] = {tuple(count): f for f, count in zip(candidates, target, strict=True)}
            pred['status'] = 'scored'
            for arm in ARMS[1:]:
                measured = Spectrum(peaks, intensities) if arm == 'real' else None
                item = MetaFeature((mid, arm), precursor, charge=1, adduct='[M+H]+',
                                   ms1=None, ms2=measured, instrument=None, collision_energy=None)
                item.casmi_fixed_counts = target
                features.append(item)
        if not features:
            raise ValueError('No archived formula decoy pool is supported')
        stage = fixed_stage1(engine._stage1a_gen_and_prefilter, engine.ELEM_MASSES_F64, engine.MASS_E)
        with patch.object(engine, '_stage1a_gen_and_prefilter', stage):
            engine.annotate_batch_v2(features, config, global_data)
        for mf in features:
            mid, arm = mf.identifier
            pred = predictions[mid]
            formulas = formula_order[mid]
            scored = mf.candidate_formula_list
            probs = {formulas[tuple(c.formula.array)]: float(c.normed_estimated_prob) for c in scored}
            if (len(scored) != len(formulas) or len(probs) != len(formulas)
                    or not all(isfinite(x) and 0 <= x <= 1 for x in probs.values())):
                raise ValueError(f'The native model produced an incomplete/non-finite pool for {mid}/{arm}')
            absent = 1.0 - fsum(probs.values())
            if not -1e-10 <= absent <= 1.0:
                raise ValueError(f'The native probability mass differs for {mid}/{arm}')
            absent = max(0.0, absent)
            best = max(probs, key=probs.get)
            winner = best if probs[best] > absent else None
            slot = pred['formulas'].index(winner) + 1 if winner is not None and pred['guarded'] else 1
            pred['arms'][arm] = dict(probabilities=probs, absent=absent, winner=winner, slot=slot,
                                     generated_native=sum(mf.casmi_original_generation))

    payload_pin = commit_json(out / PREDICTION_ROWS, predictions)
    summary = dict(status='sealed', cases=CASES, score_cases=sum(r['status'] == 'scored' for r in predictions.values()),
                   arms=list(ARMS), policy=POLICY, parent_ref=PARENT, parent_pin=PARENT_PIN,
                   blind_ref=BLIND_REF, query_pin=QUERY_PIN, roster_pin=ROSTER_PIN, asset_ref=asset_ref,
                   asset_pin=asset_pin, payload_sha256=payload_pin, no_labels=True, competition_submission=False)
    commit_json(out / PREDICTION_SEAL, summary)
    print(json.dumps(summary), flush=True)


def grade(inputs, out, prediction_ref, prediction_pin):
    from rdkit import Chem, RDLogger

    path = mounted(inputs, prediction_ref, PREDICTION_SEAL)
    seal = json.loads(checked(path, prediction_pin))
    pins = (seal['parent_ref'], seal['parent_pin'], seal['query_pin'], seal['roster_pin'])
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['arms'] != list(ARMS) or seal['policy'] != POLICY
            or pins != (PARENT, PARENT_PIN, QUERY_PIN, ROSTER_PIN) or not seal['no_labels']
            or seal['competition_submission']):
        raise ValueError('Wrong frozen independent blind prediction')
    predictions = json.loads(checked(path.with_name(PREDICTION_ROWS), seal['payload_sha256']))
    parents = read_parent(inputs)
    if list(predictions) != list(parents):
        raise ValueError('Unexpected blind roster')
    exposure = mounted(inputs, EXPOSURE, EXPOSURE_FILE)
    audit = json.loads(checked(exposure, EXPOSURE_PIN))
    eligible = audit['eligible_ids']
    ids = json.loads(checked(exposure.with_name(eligible['file']), eligible['sha256']))
    if (audit['status'] != 'AUDITED' or audit['cases'] != CASES or audit['blind_roster_sha256'] != ROSTER_PIN
            or len(ids) != audit['case_counts_by_first_exclusion']['eligible'] or len(set(ids)) != 42
            or audit['assets']['blind'] != dict(ref=BLIND_REF, manifest_sha256=BLIND_PIN)
            or audit['assets']['labels'] != dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)):
        raise ValueError('Wrong CASMI exposure scope or target role')
    label_path = mounted(inputs, LABEL_REF, LABEL_MANIFEST)
    labels = json.loads(checked(label_path, LABEL_MANIFEST_PIN))
    if (labels['status'] != 'sealed' or labels['mode'] != 'labels' or not labels['labels_exported']
            or labels['cases'] != CASES or labels['cohort_roster_sha256'] != ROSTER_PIN
            or labels['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN):
        raise ValueError('Wrong independent labels')
    targets = list(csv.DictReader(StringIO(checked(label_path.with_name(LABEL_FILE), LABEL_PIN).decode())))
    if [r['molecule_id'] for r in targets] != list(predictions):
        raise ValueError('Labels do not bind the blind candidate order')
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    rows = []
    held = set(ids)
    for target in targets:
        mid = target['molecule_id']
        if mid not in held:
            continue
        pred, stock = predictions[mid], parents[mid]['v4']
        original = list(map(identify, stock))
        parsed = list(map(formula, stock))
        truth = identify(target['truth_smiles'])
        truth_formula = formula(target['truth_smiles'])
        if truth is None or pred['stock'] != stock or pred['guarded'] != parents[mid]['guarded'] or pred['formulas'] != parsed:
            raise ValueError(f'Candidate or true identity did not reconcile at {mid}')
        if (pred['status'] == 'scored') != (set(pred['arms']) == set(ARMS[1:])):
            raise ValueError(f'Unexpected same-pool output for {mid}')
        base = original.index(truth) + 1 if truth in original else 0
        scaffold = min(generic_cores(Chem.MolFromSmiles(target['truth_smiles'])), default='__acyclic__')
        row = dict(molecule_id=mid, scaffold=scaffold, guarded=pred['guarded'], stock=base,
                   status=pred['status'], truth_formula_recalled=truth_formula is not None and truth_formula in parsed,
                   stock_correct_formula=truth_formula is not None and parsed[0] == truth_formula)
        oracle_slot = (parsed.index(truth_formula) + 1
                       if (row['truth_formula_recalled'] and pred['guarded'] and pred['status'] == 'scored') else 1)
        row['formula_only_oracle'] = (1 if base == oracle_slot else base) if base else 0
        for arm in ARMS[1:]:
            item = pred['arms'].get(arm)
            slot = 1
            if item is not None:
                probs = item['probabilities']
                if set(probs) != set(parsed) or not probs:
                    raise ValueError(f'Formula pool changed for {mid}/{arm}')
                top = max(probs, key=probs.get)
                winner = top if probs[top] > item['absent'] else None
                slot = parsed.index(winner) + 1 if winner is not None and pred['guarded'] else 1
                if winner != item['winner'] or slot != item['slot']:
                    raise ValueError(f'Unexpected profile or displacement for {mid}/{arm}')
            value = slot if slot > 1 and base == 1 else 1 if slot > 1 and base == slot else base
            row[arm] = value
            row[f'{arm}_slot'] = slot
            row[f'{arm}_absent'] = item is not None and item['winner'] is None
            row[f'{arm}_correct_formula'] = truth_formula is not None and parsed[slot - 1] == truth_formula
            row[f'{arm}_delta_rr'] = (1 / value if value else 0) - (1 / base if base else 0)
        row['real_vs_zero_delta_rr'] = row['real_delta_rr'] - row['zero_delta_rr']
        rows.append(row)
    if len(rows) != 42:
        raise ValueError('Independent grading did not include the full audited 42')
    with (out / SCORE_ROWS).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    arms = {arm: dict(mrr25=fsum(1 / r[arm] for r in rows if r[arm]) / len(rows),
                      top1=sum(r[arm] == 1 for r in rows), top5=sum(0 < r[arm] <= 5 for r in rows),
                      top25=sum(bool(r[arm]) for r in rows), correct_formula=sum(r[f'{arm}_correct_formula'] for r in rows))
            for arm in ARMS}
    arms.update({arm: dict(arms[arm], moves=sum(r[f'{arm}_slot'] > 1 for r in rows),
                           absent=sum(r[f'{arm}_absent'] for r in rows),
                           gained_top1=sum(r[arm] == 1 and r['stock'] != 1 for r in rows),
                           lost_top1=sum(r[arm] != 1 and r['stock'] == 1 for r in rows)) for arm in ARMS[1:]})
    report = dict(status='scored', cases=len(rows), eligible=sum(r['guarded'] for r in rows),
                  supported_pools=sum(r['status'] == 'scored' for r in rows),
                  formula_recall=sum(r['truth_formula_recalled'] for r in rows),
                  opportunity=dict(
                      wrong_first_formula_structure_recalled=sum(bool(r['stock']) and not r['stock_correct_formula']
                                                                  and r['truth_formula_recalled'] for r in rows),
                      structure_absent_formula_present=sum(not r['stock'] and r['truth_formula_recalled'] for r in rows),
                      structure_and_formula_absent=sum(not r['stock'] and not r['truth_formula_recalled'] for r in rows),
                      reachable_promotions=sum(r['formula_only_oracle'] == 1 and r['stock'] != 1 for r in rows),
                      formula_only_oracle_mrr25=fsum(1 / r['formula_only_oracle'] for r in rows
                                                    if r['formula_only_oracle']) / len(rows),
                  ),
                  paired={arm: paired_scaffold_interval(rows, arm) for arm in ('real', 'zero', 'real_vs_zero')},
                  prediction_ref=prediction_ref, prediction_pin=prediction_pin, exposure_pin=EXPOSURE_PIN,
                  arms=arms, rows_sha256=sha256((out / SCORE_ROWS).read_bytes()).hexdigest(),
                  scope='MSBuddy v5 author reports public spectral libraries only; exact author training exposure is unverified.',
                  competition_submission=False)
    commit_json(out / SCORE, report)
    print(json.dumps(report), flush=True)


def build(out, asset_ref, asset_pin, prediction_ref, prediction_pin):
    from production import definition
    import casmi2022_v4_blind_adapter as primitive

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    names = ('PARENT', 'PARENT_PIN', 'EXPOSURE', 'EXPOSURE_PIN', 'ASSET_SEAL', 'PREDICTION_SEAL',
             'PREDICTION_ROWS', 'SCORE', 'SCORE_ROWS', 'ARMS', 'POLICY')
    parent_names = ('BLIND_SEAL', 'PREDICTIONS', 'BLIND_REF', 'BLIND_FILE', 'BLIND_PIN', 'QUERY_PIN', 'ROSTER_PIN',
                    'CASES', 'LABEL_REF', 'LABEL_FILE', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_PIN', 'EXPOSURE_FILE')
    constants = {n: globals()[n] for n in names} | {n: getattr(primitive, n) for n in parent_names}
    header = ('from collections import Counter, defaultdict\nimport csv\nfrom functools import lru_cache\n'
              'from hashlib import file_digest, sha256\nfrom io import BytesIO, StringIO\nimport json\nfrom math import fsum\n'
              'from pathlib import Path\nimport random\nimport subprocess\nimport sys\nfrom tempfile import TemporaryDirectory\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    sections = [getsource(f) for f in (mounted, checked, commit_json, formula, read_parent)]
    sections.append(definition(HERE.parent / 'virtual_np/c39_request_cache.py', 'identity_function'))
    if prediction_ref is None:
        if (not asset_ref or not re.fullmatch(r'jiyujia/enveda-075-msbuddy-201-assets/[1-9][0-9]*', asset_ref)
                or not re.fullmatch('[a-f0-9]{64}', asset_pin or '') or prediction_pin is not None):
            raise ValueError('Supply a completed exact public asset version and SHA-256')
        constants.update({n: getattr(assets, n) for n in ('PREFIX', 'WHEELS', 'RELEASE', 'PROVENANCE', 'VERSION',
                                                        'ASSETS', 'MSB_WHEEL', 'WHEEL_PIN')})
        sections += [getsource(f) for f in (assets.digest, assets.file_info, assets.install_wheels, read_queries,
                                            read_assets, fixed_stage1, same_pool_prediction)]
        call = f'same_pool_prediction(inputs, out, {asset_ref!r}, {asset_pin!r})'
        slug, refs, outputs = SLUG, [asset_ref, primitive.BLIND_REF, PARENT], [PREDICTION_SEAL, PREDICTION_ROWS]
    else:
        if (not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', prediction_ref)
                or not re.fullmatch('[a-f0-9]{64}', prediction_pin or '') or asset_ref or asset_pin):
            raise ValueError('Supply a completed sealed blind prediction for separate grading')
        sections += [definition(HERE.parent / 'source_rank_fusion/casmi2022_holdout_exposure.py', 'generic_cores'),
                     definition(HERE.parent / 'four_arm/retrieval_pilot_score.py', 'paired_scaffold_interval'), getsource(grade)]
        call = f'grade(inputs, out, {prediction_ref!r}, {prediction_pin!r})'
        slug, refs, outputs = SLUG + '-score', [prediction_ref, PARENT, EXPOSURE, primitive.LABEL_REF], [SCORE, SCORE_ROWS]
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k} = {v!r}' for k, v in constants.items()),
                          *sections, call + '\n'))
    compile(runtime, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common['WHEEL'] + '/1'],
                competition_sources=[], kernel_sources=refs, docker_image=assets.IMAGE)
    raw_meta = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(raw_meta)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw_meta.encode()).hexdigest(), outputs=outputs, refs=refs)


if __name__ == '__main__':
    sys.path.insert(0, str(HERE.parent / 'source_rank_fusion'))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--asset-ref')
    cli.add_argument('--asset-pin')
    cli.add_argument('--prediction-ref')
    cli.add_argument('--prediction-pin')
    print(json.dumps(build(**vars(cli.parse_args()))))
