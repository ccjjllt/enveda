"""Evaluate the public MassFormer demo on fixed CASMI Orbitrap candidates."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as parent
from casmi2022_v4_native_ce import AUDIT, AUDIT_REF, AUDIT_ROWS
import massformer_mona_assets as assets
from production import definition


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-massformer-mona-casmi'
ASSET_REF = 'jiyujia/enveda-075-massformer-mona-assets/1'
PREDICTION_VERSION = 3
PARENT = 'jiyujia/enveda-075-casmi2022-v4-missing-ce/1'
PARENT_PIN = 'f2457b0ffc8afba846bbd495d3deabc7c62aadeb7734de223a0ea9a17a8beefb'
EXPOSURE = 'jiyujia/enveda-075-casmi2022-holdout-exposure/3'
EXPOSURE_PIN = '04949b3b7e2aaf36e890c3c3c2edff11f5091f17a62072dd2a82102bba27ed68'
SEAL = 'massformer_mona_casmi_predictions_seal.json'
PREDICTION = 'massformer_mona_casmi_predictions.json'
RESULT = 'massformer_mona_casmi_result.json'
RANKS = 'massformer_mona_casmi_ranks.csv'
LIMIT = 48
PROTON = 1.007276466621
POLICY = ('Anonymous v4 head-5, same neutral formula and +-10 ppm, protection inherited. '
          'Only source-verified Q Exactive HF / HCD. Recorded NCE and converted author HCD NCE reported separately. '
          'Compare the author model fragment-only nominal bins on fixed candidates with real and each '
          'available <=10 ppm, same-energy wrong query. If the author parser rejects any candidate, retain that '
          'entire query in its original order. No labels in prediction. No rank thresholds fitted.')


def read_acquisition(inputs, audit_pin, queries):
    manifest = mounted(inputs, AUDIT_REF, AUDIT)
    seal = json.loads(checked(manifest, audit_pin))
    if (seal['status'] not in ('complete', 'partial') or seal['roster_rows'] != CASES
            or seal['cohort_roster_sha256'] != ROSTER_PIN or seal['labels_exported'] or seal['competition_submission']):
        raise ValueError('Expected the source-verified anonymous CASMI acquisition audit')
    artifact = seal['outputs'][AUDIT_ROWS]
    data = checked(manifest.with_name(AUDIT_ROWS), artifact['sha256'])
    rows = list(csv.DictReader(StringIO(data.decode())))
    if (len(data) != artifact['bytes'] or [(r['molecule_id'], r['spectrum_id']) for r in rows]
            != [(r['molecule_id'], r['spectrum_id']) for r in queries]):
        raise ValueError('Raw acquisition records do not match both original anonymous IDs in order')
    return rows


def physical_head(stock, precursor):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    def define(smi):
        mol = Chem.MolFromSmiles(smi)
        if (mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1
                or mol.GetNumAtoms() >= 128 or any(atom.GetIsotope() for atom in mol.GetAtoms())):
            return None
        mass = rdMolDescriptors.CalcExactMolWt(mol) + PROTON
        if abs(mass - precursor) > 1e-5 * precursor:
            return None
        return rdMolDescriptors.CalcMolFormula(mol)

    first = define(stock[0]) if stock else None
    return [i for i, smi in enumerate(stock[:5]) if define(smi) == first] if first else []


def experimental_bins(row):
    import numpy as np

    peaks = np.zeros(1000)
    cutoff = int(row['precursor_mz']) - 1
    for mz, peak in zip(row['ms2_mzs'], row['ms2_normalized_intensities'], strict=True):
        if not isfinite(mz) or not isfinite(peak) or mz < 0 or peak < 0:
            raise ValueError('Invalid measured product ion')
        index = int(mz)
        if index < min(cutoff, len(peaks)):
            peaks[index] = max(peaks[index], peak)
    return peaks


def sqrt_cos(sparse, measured, precursor):
    import numpy as np

    maximum_bin = int(precursor) - 1
    idx = [j for j, value in sparse if j < maximum_bin]
    sim = np.sqrt([value for j, value in sparse if j < maximum_bin])
    denom = float(np.linalg.norm(sim) * np.linalg.norm(np.sqrt(measured)))
    return float(sim @ np.sqrt(measured[idx]) / denom) if denom else 0.0


def energy_choice(acquisition, precursor, support):
    if (acquisition['audit_status'] != 'verified' or acquisition['instrument_model_accession'] != 'MS:1002523'
            or acquisition['activation_accession'] != 'MS:1000422'):
        return None
    ev = acquisition['mzml_collision_energy_electronvolt']
    nce = acquisition['mzml_normalized_collision_energy_percent']
    if nce:
        mode, value = 'recorded_nce', float(nce)
    elif ev:
        # The exact author data_utils.ace_to_nce_helper formula with charge factor 1.
        mode, value = 'author_hcd_ace_conversion', float(ev) * 500 / precursor
    else:
        return None
    return (mode, value) if isfinite(value) and max(1., support[0]) <= value <= min(100., support[1]) else None


def recovery_forward(entry, target):
    """Preflight author SMILES support in the exact pinned forward environment."""
    source = entry.read_text()
    edits = (
        ('    out = {}\n',
         """    # Both forms exercise the same author parser used by init_from_smiles.
    parser = scope['data_utils']
    probe = parser.par_apply_series(pd.Series(['CC(=O)NC1=CC=CC=C1', 'Oc1ccccc1']), parser.mol_from_smiles)
    if probe.isna().any():
        raise ValueError('The independently verified author parser positive control failed')
    out, rejected = {}, {}
"""),
        ("        _, loader = scope['init_from_smiles'](dataset, frames, [ion], [energy], run_options)\n",
         """        parsed = parser.par_apply_series(frames['smiles'], parser.mol_from_smiles)
        for i, mol in parsed.items():
            if not hasattr(mol, 'GetNumAtoms') or not mol.GetNumAtoms():
                rejected[group[i]['id']] = 'author_smiles_or_standardization'
            elif parser.mol_to_charge(mol) != 0:
                rejected[group[i]['id']] = 'author_non_neutral'
        frames = frames.loc[[row['id'] not in rejected for row in group]]
        if frames.empty:
            continue
        _, loader = scope['init_from_smiles'](dataset, frames, [ion], [energy], run_options)
"""),
        ("        if len(result['mol_id']) != len(group) or len(set(map(int, result['mol_id']))) != len(group):",
         "        if len(result['mol_id']) != len(frames) or set(map(int, result['mol_id'])) != set(frames['mol_id']):"),
        ("""    if len(out) != len(rows):
        raise ValueError('Repeated MassFormer request identifier')
    response.write_text(json.dumps(dict(spectra=out, metadata=metadata), allow_nan=False) + '\\n')
""",
         """    planned = {row['id'] for row in rows}
    if len(planned) != len(rows) or set(out) & set(rejected) or set(out) | set(rejected) != planned:
        raise ValueError('MassFormer request identifiers were lost or repeated')
    response.write_text(json.dumps(dict(spectra=out, rejected=rejected, metadata=metadata), allow_nan=False) + '\\n')
"""),
    )
    for original, replacement in edits:
        if source.count(original) != 1:
            raise ValueError('The pinned author forward changed at a SMILES support boundary')
        source = source.replace(original, replacement)
    compile(source, str(target), 'exec')
    target.write_text(source)


def author_parser_probe(python, source, env):
    """Isolate the author RDKit data path from the metric interpreter."""
    command = '''
import json, os
from pathlib import Path

start = os.environ.get('RDBASE')
import pandas as pd
from rdkit import Chem, RDConfig, rdBase
from massformer import data_utils

controls = ['CC(=O)NC1=CC=CC=C1', 'Oc1ccccc1']
results = []
for smiles in controls:
    mol = Chem.MolFromSmiles(smiles)
    result = {'parsed': mol is not None}
    try:
        result['standardized'] = bool(data_utils.rdkit_standardize(mol).GetNumAtoms())
    except Exception as error:
        result.update(standardized=False, error=type(error).__name__, detail=str(error)[:500])
    results.append(result)
parallel = data_utils.par_apply_series(pd.Series(controls), data_utils.mol_from_smiles)
print(json.dumps(dict(rdkit=rdBase.rdkitVersion, inherited_rdbase=start, rdbase=os.environ.get('RDBASE'),
                      data_dir=RDConfig.RDDataDir, data_dir_exists=Path(RDConfig.RDDataDir).is_dir(),
                      controls=results, parallel_accepted=int(parallel.notna().sum())), allow_nan=False))
'''
    isolated = dict(env)
    # Importing metric RDKit in the parent can set RDBASE to its own package data.
    # Let the pinned, older author wheel resolve its own data in the child and workers.
    isolated.pop('RDBASE', None)
    evidence = {}
    for mode, child_env in (('inherited', env), ('isolated', isolated)):
        try:
            result = subprocess.run([str(python), '-c', command], cwd=source, env=child_env,
                                    text=True, capture_output=True, timeout=180)
        except subprocess.TimeoutExpired:
            evidence[mode] = dict(status='timeout')
            continue
        if result.returncode:
            evidence[mode] = dict(status='error', returncode=result.returncode, detail=result.stderr[-1500:])
        else:
            evidence[mode] = json.loads(result.stdout.splitlines()[-1])
    print(json.dumps(dict(author_parser_probe=evidence), allow_nan=False), flush=True)
    result = evidence['isolated']
    if (result.get('rdkit') != '2021.03.3' or result.get('parallel_accepted') != 2
            or not all(row['parsed'] and row['standardized'] for row in result.get('controls', ()))):
        raise ValueError('Author RDKit parser positive controls failed after RDBASE isolation')
    return isolated, evidence


def blind(inputs, out, asset_pin, audit_pin):
    from rdkit import RDLogger

    if list(inputs.rglob(LABEL_FILE)):
        raise ValueError('Blind candidate predictions may not mount answer keys')
    RDLogger.DisableLog('rdApp.*')
    original = read_parent(inputs)
    rows = read_queries(inputs, original)
    audit = read_acquisition(inputs, audit_pin, rows)
    asset_path = mounted(inputs, ASSET_REF, ASSET_SEAL)
    author = json.loads(checked(asset_path, asset_pin))
    if (author['status'] != 'verified' or author['source_commit'] != AUTHOR or author['record'] != RECORD
            or author['demo']['bins_da'] != 1 or author['models_trained'] or author['input_data']):
        raise ValueError('The mounted checkpoint is not the exact author MoNA demo')
    for name in ASSETS:
        expected = author['files'][name]
        if (expected['upstream_digest'] != ASSETS[name][2]
                or file_record(asset_path.with_name(name)) != {k: expected[k] for k in ('bytes', 'sha256')}):
            raise ValueError(f'Exact publisher file differs: {name}')
    entry = asset_path.with_name(FORWARD_FILE)
    if file_record(entry) != author['forward']:
        raise ValueError('The offline author forward script was modified')
    dataset = author['demo']['dataset']
    support = (dataset['nce_min'], dataset['nce_max'])
    options, spectra, predictions = {}, {}, {}
    for row, observed in zip(rows, audit, strict=True):
        mid = row['molecule_id']
        precursor = row['precursor_mz']
        stock = original[mid]['v4']
        outcome = predictions[mid] = dict(status='unselected', stock=stock, guarded=original[mid]['guarded'],
                                           real_slot=0, wrong_slot=0, donor=None)
        energy = energy_choice(observed, precursor, support)
        if energy is None or not 0 < precursor < 1000:
            outcome['status'] = 'missing_or_unsupported_energy'
            continue
        spectrum = experimental_bins(row)
        if not spectrum.any():
            outcome['status'] = 'empty_fragment_bins'
            continue
        spectra[mid] = precursor, energy, spectrum
        slots = physical_head(stock, precursor) if outcome['guarded'] else []
        if len(slots) < 2:
            outcome['status'] = 'protected_or_no_same_formula_head'
            continue
        options[mid] = slots
    selected = sorted(options, key=lambda mid: (spectra[mid][1][0] != 'recorded_nce', mid))[:LIMIT]
    plans = []
    for mid in selected:
        _, (_, energy), _ = spectra[mid]
        for i in options[mid]:
            plans.append(dict(id=f'{mid}:{i}', smiles=original[mid]['v4'][i], adduct='[M+H]+', nce=energy))
    forwards, rejected, recovery, parser_probe = {}, {}, None, None
    if plans:
        with TemporaryDirectory(prefix='massformer-mona-casmi-', dir=out) as scratch:
            work, asset_root = Path(scratch), asset_path.parent
            python, source, data, checkpoint, env = prepare_environment(asset_root, work)
            subprocess.run([str(python), '-m', 'ensurepip'], env=env, check=True, timeout=240)
            install_wheels(python, asset_root / 'wheels', env, author['wheels'])
            env, parser_probe = author_parser_probe(python, source, env)
            request, response = work / 'request.json', work / 'response.json'
            request.write_text(json.dumps(plans, allow_nan=False))
            patched_entry = work / FORWARD_FILE
            recovery_forward(entry, patched_entry)
            recovery = file_record(patched_entry)
            subprocess.run([str(python), str(patched_entry), str(source), str(data), str(checkpoint),
                            str(request), str(response)],
                           cwd=source, env=env, check=True, timeout=2400)
            forward = json.loads(response.read_text())
        forwards, rejected = forward['spectra'], forward['rejected']
        if (forward['metadata'] != author['demo'] or set(forwards) & set(rejected)
                or set(forwards) | set(rejected) != {r['id'] for r in plans}
                or set(rejected.values()) - {'author_smiles_or_standardization', 'author_non_neutral'}):
            raise ValueError('Offline forward differs from the staged author demo ABI')
        for mid in selected:
            precursor, (mode, nce), real = spectra[mid]
            unsupported = {i: rejected[f'{mid}:{i}'] for i in options[mid] if f'{mid}:{i}' in rejected}
            if unsupported:
                predictions[mid].update(status='incomplete_author_candidate_support', energy_mode=mode,
                                        model_nce=nce, physical_slots=options[mid], unscored_slots=unsupported)
                continue

            def compare(vector):
                return {i: sqrt_cos(forwards[f'{mid}:{i}'], vector, precursor) for i in options[mid]}
            donors = [(abs(p - precursor), other) for other, (p, e, _) in spectra.items()
                      if other != mid and e[0] == mode and abs(e[1] - nce) <= 1
                      and abs(p - precursor) <= 1e-5 * precursor]
            donor = min(donors)[1] if donors else None
            scores = compare(real)
            wrong = compare(spectra[donor][2]) if donor else {}
            real_slot = max(scores, key=scores.get)
            wrong_slot = max(wrong, key=wrong.get) if wrong else 0
            predictions[mid].update(status='scored', energy_mode=mode, model_nce=nce, physical_slots=options[mid],
                                    real_scores=scores, wrong_scores=wrong, real_slot=real_slot, wrong_slot=wrong_slot,
                                    donor=donor)

    scored = [mid for mid in selected if predictions[mid]['status'] == 'scored']
    counts = dict(eligible=len(options), selected=len(selected), scored=len(scored), candidates=len(plans),
                  author_supported_candidates=len(forwards), author_rejected_candidates=len(rejected),
                  author_rejection_reasons=dict(Counter(rejected.values())),
                  paired=sum(bool(predictions[mid]['donor']) for mid in scored),
                  energy_state=dict(Counter(predictions[mid]['energy_mode'] for mid in scored)),
                  abstention=dict(Counter(r['status'] for r in predictions.values())))
    pin = commit_json(out / PREDICTION, predictions)
    seal = dict(status='sealed', cases=CASES, payload_sha256=pin, no_labels=True, competition_submission=False,
                model_requests=len(forwards), parent_pin=PARENT_PIN, query_pin=QUERY_PIN, asset_pin=asset_pin,
                audit_pin=audit_pin, policy=POLICY, counts=counts, original_forward=author['forward'],
                guarded_forward=recovery, author_parser_probe=parser_probe)
    commit_json(out / SEAL, seal)
    print(json.dumps(counts), flush=True)


def grade(inputs, out, prediction_ref, prediction_pin):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = mounted(inputs, prediction_ref, SEAL)
    seal = json.loads(checked(path, prediction_pin))
    if (seal['status'] != 'sealed' or seal['parent_pin'] != PARENT_PIN or seal['query_pin'] != QUERY_PIN
            or seal['policy'] != POLICY or not seal['no_labels'] or seal['competition_submission']):
        raise ValueError('Invalid independent blind prediction')
    rows = json.loads(checked(path.with_name(PREDICTION), seal['payload_sha256']))
    original = read_parent(inputs)
    source_path = mounted(inputs, EXPOSURE, EXPOSURE_FILE)
    exposure = json.loads(checked(source_path, EXPOSURE_PIN))
    eligible = exposure['eligible_ids']
    kept = set(json.loads(checked(source_path.with_name(eligible['file']), eligible['sha256'])))
    if (exposure['status'] != 'AUDITED' or len(kept) != 42 or exposure['blind_roster_sha256'] != ROSTER_PIN):
        raise ValueError('Expected the fixed CASMI exposure roster')
    path = mounted(inputs, LABEL_REF, LABEL_MANIFEST)
    labels = json.loads(checked(path, LABEL_MANIFEST_PIN))
    if labels['status'] != 'sealed' or labels['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN:
        raise ValueError('Expected the independent sealed CASMI label asset')
    targets = list(csv.DictReader(StringIO(checked(path.with_name(LABEL_FILE), LABEL_PIN).decode())))
    if list(rows) != list(original) or [r['molecule_id'] for r in targets] != list(original):
        raise ValueError('Original, predicted, and held identifiers differ')

    identity, grades = identity_function(), []
    for target in targets:
        mid = target['molecule_id']
        if mid not in kept:
            continue
        row, prev = rows[mid], original[mid]
        if row['stock'] != prev['v4'] or row['guarded'] != prev['guarded']:
            raise ValueError('The candidate universe or guard was modified')
        target_key = identity(target['truth_smiles'])
        keys = [identity(smi) for smi in row['stock']]
        if target_key is None:
            raise ValueError('Cannot normalize a reference structure')
        rank = keys.index(target_key) + 1 if target_key in keys else 0
        item = dict(molecule_id=mid, status=row['status'], energy_mode=row.get('energy_mode'), paired=bool(row['donor']),
                    stock=rank, real_slot=row['real_slot'], wrong_slot=row['wrong_slot'])
        for arm in ('real', 'wrong'):
            pos = row[f'{arm}_slot']
            if not (0 <= pos <= 4) or (pos and (not row['guarded'] or row['status'] != 'scored'
                                               or pos not in row['physical_slots'])):
                raise ValueError('Head changed without the original guard or eligible same-formula slot')
            item[arm] = pos + 1 if pos and rank == 1 else 1 if pos and rank == pos + 1 else rank
        grades.append(item)

    def summary(group):
        arms = ('stock', 'real', 'wrong')
        return dict(cases=len(group), metrics={arm: dict(
            mrr25=fsum(1 / r[arm] for r in group if r[arm]) / len(group), top1=sum(r[arm] == 1 for r in group),
            top25=sum(bool(r[arm]) for r in group), gained_top1=sum(r[arm] == 1 and r['stock'] != 1 for r in group),
            lost_top1=sum(r[arm] != 1 and r['stock'] == 1 for r in group)) for arm in arms} if group else {})

    groups = {'all': grades, 'scored': [r for r in grades if r['status'] == 'scored'],
              'recorded_nce': [r for r in grades if r['status'] == 'scored' and r['energy_mode'] == 'recorded_nce'],
              'author_hcd_ace_conversion': [r for r in grades if r['status'] == 'scored'
                                            and r['energy_mode'] == 'author_hcd_ace_conversion'],
              'paired': [r for r in grades if r['paired']]}
    target_path = out / RANKS
    with target_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(grades[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(grades)
    result = dict(status='scored', cases=len(grades), predictor_cases=seal['cases'], prediction_ref=prediction_ref,
                  prediction_pin=prediction_pin, pretraining_exposure='unresolved', cohorts={k: summary(v) for k, v in groups.items()},
                  rows_sha256=sha256(target_path.read_bytes()).hexdigest(), competition_submission=False)
    commit_json(out / RESULT, result)
    print(json.dumps(result['cohorts']), flush=True)


def build(out, asset_pin=None, audit_pin=None, prediction_pin=None, asset_ref=ASSET_REF,
          prediction_version=PREDICTION_VERSION):
    if not re.fullmatch(rf'jiyujia/{assets.SLUG}/[1-9][0-9]*', asset_ref):
        raise ValueError('Use an exact MassFormer asset version')
    if type(prediction_version) is not int or prediction_version < 2:
        raise ValueError('Use an exact prediction version supporting author parser abstention')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    primitive = ('BLIND_SEAL', 'PREDICTIONS', 'BLIND_REF', 'BLIND_FILE', 'BLIND_PIN', 'QUERY_PIN', 'ROSTER_PIN',
                 'CASES', 'LABEL_REF', 'LABEL_FILE', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_PIN', 'EXPOSURE_FILE')
    constants = {name: getattr(parent, name) for name in primitive}
    constants.update({name: globals()[name] for name in ('ASSET_REF', 'PARENT', 'PARENT_PIN', 'EXPOSURE', 'EXPOSURE_PIN',
                                                         'AUDIT_REF', 'AUDIT', 'AUDIT_ROWS', 'SEAL', 'PREDICTION',
                                                         'RESULT', 'RANKS', 'LIMIT', 'PROTON', 'POLICY')})
    constants['ASSET_REF'] = asset_ref
    old = HERE.parent / 'formula_fiddle/msbuddy_casmi_fixed.py'
    sections = [definition(old, name) for name in ('mounted', 'checked', 'commit_json', 'read_parent')]
    ref = f'jiyujia/{SLUG}/{prediction_version}'
    if prediction_pin is None:
        constants.update({name: getattr(assets, name) for name in ('AUTHOR', 'RECORD', 'ASSETS', 'FORWARD_FILE')})
        constants['ASSET_SEAL'] = assets.SEAL
        sections += [definition(old, 'read_queries')]
        sections += [getsource(fn) for fn in (assets.file_record, assets.extract, assets.prepare_environment,
                     assets.install_wheels, read_acquisition, physical_head, experimental_bins, sqrt_cos, energy_choice,
                     recovery_forward, author_parser_probe, blind)]
        call = f'blind(inputs, out, {asset_pin!r}, {audit_pin!r})'
        slug, refs, outputs = SLUG, [asset_ref, parent.BLIND_REF, PARENT, AUDIT_REF], [SEAL, PREDICTION]
    else:
        sections += [definition(HERE.parent / 'virtual_np/c39_request_cache.py', 'identity_function'), getsource(grade)]
        call = f'grade(inputs, out, {ref!r}, {prediction_pin!r})'
        slug, refs, outputs = SLUG + '-score', [ref, PARENT, EXPOSURE, parent.LABEL_REF], [RESULT, RANKS]
    header = ('from collections import Counter\nimport csv, gzip, json, os, shutil, subprocess, sys, tarfile\n'
              'from functools import lru_cache\nfrom hashlib import file_digest, sha256\nfrom io import BytesIO, StringIO\n'
              'from math import fsum, isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
              'inputs=Path("/kaggle/input"); out=Path("/kaggle/working")')
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k} = {v!r}' for k, v in constants.items()),
                          *sections, call + '\n'))
    compile(runtime, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common['WHEEL'] + '/1'],
                competition_sources=[], kernel_sources=refs, docker_image=assets.IMAGE)
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + f'/{prediction_version if prediction_pin is None else 1}',
                runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), outputs=outputs, refs=refs)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--asset-pin')
    cli.add_argument('--asset-ref', default=ASSET_REF)
    cli.add_argument('--audit-pin')
    cli.add_argument('--prediction-pin')
    cli.add_argument('--prediction-version', type=int, default=PREDICTION_VERSION)
    args = cli.parse_args()
    required = (args.prediction_pin,) if args.prediction_pin else (args.asset_pin, args.audit_pin)
    if any(not re.fullmatch('[a-f0-9]{64}', p or '') for p in required):
        cli.error('Supply the exact asset and acquisition seals or the sealed prediction digest')
    print(json.dumps(build(**vars(args))))
