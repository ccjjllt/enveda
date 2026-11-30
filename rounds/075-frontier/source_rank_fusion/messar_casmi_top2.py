"""Test published MESSAR feature-to-substructure rules on the fixed CASMI v4 top two."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as parent
from casmi2022_v4_native_ce import AUDIT, AUDIT_REF, AUDIT_ROWS
import massformer_mona_casmi as physical
import messar_rule_assets as assets
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-messar-casmi-top2'
ASSET_REF = f'jiyujia/{assets.SLUG}/1'
SEAL = 'messar_casmi_top2_predictions_seal.json'
PREDICTION = 'messar_casmi_top2_predictions.json'
RESULT = 'messar_casmi_top2_result.json'
RANKS = 'messar_casmi_top2_ranks.csv'
BASE_SCORE_REF = 'jiyujia/enveda-075-casmi2022-v4-missing-ce-score/1'
BASE_SCORE_PIN = '3647ba37c95732e79c59a365c5aeb0f55078af763c1bc1dfe7c059964cbff4a0'
ARMS = ('stock', 'real', 'wide', 'shifted', 'wrong')
POLICY = ('Keep the original v4 slate and protection. Only the first two candidates of the same neutral formula and '
          'within 10 ppm of an authentic protonated query precursor can swap. Score matched published positive MESSAR '
          'rules with training precision >=0.7 exclusively satisfied by either candidate. Aggregate recall weighted '
          'by precision over nonoverlapping rule feature values and distinct substructures, and require at least two '
          'such rules on the winning side. The permissive diagnostic allows one rule. Run the same main rule against '
          'a 600 ppm mass-axis dilation around the measured precursor and an actual wrong query within 10 ppm, same '
          'activation with verified eV within 1. Independent grades report the exact strict 42 and additionally '
          'exclude canonical/alias identities in the publisher GNPS training supplement.')


def read_asset(inputs, pin):
    path = mounted(inputs, ASSET_REF, ASSET_SEAL)
    data = json.loads(checked(path, pin))
    expected = dict(status='verified', citation=PAPER, license=LICENSE, rule_count=8378,
                    training_rows=3146, rdkit='2026.03.3', held_inputs=0, trained_models=0,
                    competition_submission=False, control=[1, 2])
    if any(data[k] != v for k, v in expected.items()):
        raise ValueError('Expected the verified published rules and independent training census')
    return path.parent, data


def preferred_rule_matches(rules, mol1, mol2, cache):
    from rdkit import Chem

    sides = [], []
    for rule in rules:
        structure = rule['structure']
        if structure not in cache:
            cache[structure] = Chem.MolFromSmiles(structure)
        motif = cache[structure]
        if motif is None:
            raise ValueError('A sealed motif could not be reparsed')
        first, second = mol1.HasSubstructMatch(motif), mol2.HasSubstructMatch(motif)
        if first != second:
            sides[int(second)].append(rule)

    def nonoverlapping(items):
        used, motifs, accepted = [], set(), []
        weight = lambda r: r['precision'] * r['recall']
        for rule in sorted(items, key=lambda r: (-weight(r), r['id'])):
            if rule['structure'] in motifs:
                continue
            if any(kind == prev_type and abs(mass - prev_mass) <= max(mass, prev_mass) * 40e-6
                   for kind, mass in rule['features'] for prev_type, prev_mass in used):
                continue
            accepted.append(rule)
            motifs.add(rule['structure'])
            used.extend(rule['features'])
        return dict(score=fsum(weight(r) for r in accepted), ids=[r['id'] for r in accepted])

    first, second = (nonoverlapping(items) for items in sides)
    return dict(first=first, second=second, preferred=int(second['score'] > first['score']),
                support=len(second['ids']))


def blind(inputs, out, asset_pin, audit_pin):
    from rdkit import Chem, RDLogger

    if list(inputs.rglob(LABEL_FILE)):
        raise ValueError('Blind MESSAR scoring must not mount answer keys')
    RDLogger.DisableLog('rdApp.*')
    original = read_parent(inputs)
    rows = read_queries(inputs, original)
    acquisitions = read_acquisition(inputs, audit_pin, rows)
    asset_root, author = read_asset(inputs, asset_pin)
    source = author['artifacts']['rules']
    rules = json.loads(checked(asset_root / source['file'], source['sha256']))
    if len(rules) != author['rule_count']:
        raise ValueError('Published MESSAR rule count differs')
    rules = [r for r in rules if r['precision'] >= .7 and r['structure'] is not None]
    peaks, valid_donors = {}, {}
    for row, acquisition in zip(rows, acquisitions, strict=True):
        mid, precursor = row['molecule_id'], row['precursor_mz']
        if (not isfinite(precursor) or precursor <= 0 or row['adduct'] != '[M+H]+'
                or not str(row['ionization_mode']).lower().startswith('pos')):
            continue
        mz, weights = row['ms2_mzs'], row['ms2_normalized_intensities']
        if sum(isfinite(x) and isfinite(w) and 20 <= x < precursor - 1.5 and w >= .01
               for x, w in zip(mz, weights, strict=True)) < 6:
            continue
        peaks[mid] = precursor, mz, weights
        raw_ev = acquisition['mzml_collision_energy_electronvolt']
        if (acquisition['audit_status'] == 'verified' and acquisition['instrument_model_accession'] == 'MS:1002523'
                and acquisition['activation_accession'] == 'MS:1000422' and raw_ev):
            ev = float(raw_ev)
            if isfinite(ev) and ev > 0:
                valid_donors[mid] = precursor, ev
    identity = identity_function()
    predictions, cache = {}, {}
    for mid, inherited in original.items():
        stock, guarded = inherited['v4'], inherited['guarded']
        record = predictions[mid] = dict(status='protected', stock=stock, guarded=guarded, donor=None,
                                         actions={arm: 0 for arm in ARMS[1:]})
        if not guarded:
            continue
        if mid not in peaks:
            record['status'] = 'unsupported_query'
            continue
        precursor, mz, weights = peaks[mid]
        if (physical_head(stock[:2], precursor) != [0, 1]
                or identity(stock[0]) == identity(stock[1])):
            record['status'] = 'not_same_formula_top2'
            continue
        mol1, mol2 = map(Chem.MolFromSmiles, stock[:2])
        if mid in valid_donors:
            _, ev = valid_donors[mid]
            donors = [(abs(ref - precursor), abs(e - ev), other) for other, (ref, e) in valid_donors.items()
                      if other != mid and abs(ref - precursor) <= 1e-5 * precursor and abs(e - ev) <= 1]
            if donors:
                record['donor'] = min(donors)[2]
        views = {'real': (mz, weights), 'shifted': ([precursor + 1.0006 * (x - precursor) for x in mz], weights)}
        if record['donor'] is not None:
            views['wrong'] = peaks[record['donor']][1:]
        margins = {kind: preferred_rule_matches(matching_rules(rules, a, b, precursor), mol1, mol2, cache)
                   for kind, (a, b) in views.items()}
        record['actions'].update({kind: int(score['preferred'] and score['support'] >= 2)
                                  for kind, score in margins.items()})
        record['actions']['wide'] = margins['real']['preferred']
        record.update(status='scored', evidence=margins)
    counts = dict(views=dict(Counter(r['status'] for r in predictions.values())),
                  available_paired=sum(r['donor'] is not None for r in predictions.values()),
                  rules_high_precision=len(rules),
                  actions={arm: sum(r['actions'][arm] for r in predictions.values()) for arm in ARMS[1:]})
    pin = commit_json(out / PREDICTION, predictions)
    commit_json(out / SEAL, dict(status='sealed', cases=CASES, payload_sha256=pin, no_labels=True,
                                 competition_submission=False, new_model_requests=0, parent_pin=PARENT_PIN,
                                 query_pin=QUERY_PIN, asset_ref=ASSET_REF, asset_pin=asset_pin, audit_pin=audit_pin,
                                 policy=POLICY, counts=counts))
    print(json.dumps(counts), flush=True)


def grade(inputs, out, prediction_ref, prediction_pin):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = mounted(inputs, prediction_ref, SEAL)
    seal = json.loads(checked(path, prediction_pin))
    expected = dict(status='sealed', cases=CASES, parent_pin=PARENT_PIN, query_pin=QUERY_PIN, policy=POLICY,
                    asset_ref=ASSET_REF,
                    no_labels=True, new_model_requests=0, competition_submission=False)
    if any(seal[k] != v for k, v in expected.items()):
        raise ValueError('Invalid independent MESSAR prediction')
    rows = json.loads(checked(path.with_name(PREDICTION), seal['payload_sha256']))
    original = read_parent(inputs)
    asset_root, author = read_asset(inputs, seal['asset_pin'])
    artifact = author['artifacts']['training_identities']
    exposure = json.loads(checked(asset_root / artifact['file'], artifact['sha256']))
    trained_keys = set(exposure['identities']) | set(exposure['aliases'])
    source_path = mounted(inputs, EXPOSURE, EXPOSURE_FILE)
    original_exposure = json.loads(checked(source_path, EXPOSURE_PIN))
    eligible = original_exposure['eligible_ids']
    kept = set(json.loads(checked(source_path.with_name(eligible['file']), eligible['sha256'])))
    if (original_exposure['status'] != 'AUDITED' or len(kept) != 42
            or original_exposure['blind_roster_sha256'] != ROSTER_PIN):
        raise ValueError('Expected the fixed CASMI exposure roster')
    path = mounted(inputs, LABEL_REF, LABEL_MANIFEST)
    labels = json.loads(checked(path, LABEL_MANIFEST_PIN))
    if labels['status'] != 'sealed' or labels['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN:
        raise ValueError('Expected the independent sealed CASMI label asset')
    targets = list(csv.DictReader(StringIO(checked(path.with_name(LABEL_FILE), LABEL_PIN).decode())))
    if list(rows) != list(original) or [r['molecule_id'] for r in targets] != list(original):
        raise ValueError('Original, predicted, and held identifiers differ')
    path = mounted(inputs, BASE_SCORE_REF, SCORE_FILE)
    score = json.loads(checked(path, BASE_SCORE_PIN))
    if (score['prediction_seal_sha256'] != PARENT_PIN or score['cases'] != 42
            or score['eligible_ids_sha256'] != eligible['sha256']):
        raise ValueError('The independent baseline has a different 42-query scope')
    baseline_rows = list(csv.DictReader(StringIO(checked(path.with_name(RANKS_FILE), score['ranks_sha256']).decode())))
    baseline_rank = {r['molecule_id']: int(r['v4']) for r in baseline_rows}
    if len(baseline_rows) != len(baseline_rank) or kept != baseline_rank.keys():
        raise ValueError('The independent baseline roster differs')
    identity, grades = identity_function(), []
    for target in targets:
        mid = target['molecule_id']
        if mid not in kept:
            continue
        row, prev = rows[mid], original[mid]
        if row['stock'] != prev['v4'] or row['guarded'] != prev['guarded'] or set(row['actions']) != set(ARMS[1:]):
            raise ValueError('A fixed candidate or the protection differs')
        key = identity(target['truth_smiles'])
        if key is None:
            raise ValueError('The sealed target cannot be normalized')
        mol = Chem.MolFromSmiles(target['truth_smiles'])
        alias = Chem.MolToInchiKey(mol)[:14]
        keys = list(map(identity, row['stock']))
        rank = keys.index(key) + 1 if key in keys else 0
        if rank != baseline_rank[mid]:
            raise ValueError(f'Expected the independently verified v4 rank at {mid}')
        item = dict(molecule_id=mid, status=row['status'], paired=bool(row['donor']),
                    scaffold=min(generic_cores(mol), default='__acyclic__'),
                    gnps_exposure=key[0] in trained_keys or alias in trained_keys, stock=rank)
        for arm in ARMS[1:]:
            action = row['actions'][arm]
            if (action not in (0, 1) or (action and (row['status'] != 'scored' or not row['guarded']))
                    or (action and arm == 'wrong' and not item['paired'])):
                raise ValueError('A rule exceeded the original protection or swap limit')
            item[arm] = 3 - rank if action and rank in (1, 2) else rank
            item[arm + '_delta_rr'] = (1 / item[arm] if item[arm] else 0.) - (1 / rank if rank else 0.)
        item['real_vs_wrong_delta_rr'] = item['real_delta_rr'] - item['wrong_delta_rr']
        grades.append(item)

    def summary(group):
        metrics = {arm: dict(
            mrr25=fsum(1 / r[arm] for r in group if r[arm]) / len(group), top1=sum(r[arm] == 1 for r in group),
            top25=sum(bool(r[arm]) for r in group), gained_top1=sum(r[arm] == 1 and r['stock'] != 1 for r in group),
            lost_top1=sum(r[arm] != 1 and r['stock'] == 1 for r in group)) for arm in ARMS} if group else {}
        intervals = {arm: paired_scaffold_interval(group, arm) for arm in ARMS[1:]} if group else {}
        if group and all(r['paired'] for r in group):
            intervals['real_vs_wrong'] = paired_scaffold_interval(group, 'real_vs_wrong')
        return dict(cases=len(group), metrics=metrics, paired_delta=intervals)

    groups = {'all': grades, 'unexposed': [r for r in grades if not r['gnps_exposure']],
              'scored_unexposed': [r for r in grades if r['status'] == 'scored' and not r['gnps_exposure']],
              'paired_unexposed': [r for r in grades if r['paired'] and not r['gnps_exposure']]}
    target_path = out / RANKS
    with target_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(grades[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(grades)
    result = dict(status='scored', cases=len(grades), predictor_cases=seal['cases'], prediction_ref=prediction_ref,
                  prediction_pin=prediction_pin, competition_submission=False, new_model_requests=0,
                  omitted_training_identities=exposure['spectra_without_identity'], counts=seal['counts'],
                  cohorts={k: summary(v) for k, v in groups.items()}, rows_sha256=sha256(target_path.read_bytes()).hexdigest())
    commit_json(out / RESULT, result)
    print(json.dumps(result['cohorts']), flush=True)


def build(out, asset_pin, audit_pin, prediction_pin, asset_ref=ASSET_REF):
    if not re.fullmatch(rf'jiyujia/{assets.SLUG}/[1-9][0-9]*', asset_ref):
        raise ValueError('Supply an exact MESSAR publisher asset version')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: getattr(parent, name) for name in ('BLIND_SEAL', 'PREDICTIONS', 'BLIND_REF', 'BLIND_FILE',
                 'BLIND_PIN', 'QUERY_PIN', 'ROSTER_PIN', 'CASES', 'LABEL_REF', 'LABEL_FILE', 'LABEL_MANIFEST',
                 'LABEL_MANIFEST_PIN', 'LABEL_PIN', 'EXPOSURE_FILE', 'SCORE_FILE', 'RANKS_FILE')}
    constants.update({name: getattr(physical, name) for name in ('PARENT', 'PARENT_PIN', 'EXPOSURE', 'EXPOSURE_PIN', 'PROTON')})
    constants.update({name: getattr(assets, name) for name in ('PAPER', 'LICENSE')})
    constants.update({name: globals()[name] for name in ('SEAL', 'PREDICTION', 'RESULT', 'RANKS', 'ARMS',
                      'POLICY', 'AUDIT', 'AUDIT_REF', 'AUDIT_ROWS', 'BASE_SCORE_REF', 'BASE_SCORE_PIN')})
    constants['ASSET_REF'] = asset_ref
    constants['ASSET_SEAL'] = assets.SEAL
    old = HERE.parent / 'formula_fiddle/msbuddy_casmi_fixed.py'
    id_source = HERE.parent / 'virtual_np/c39_request_cache.py'
    sections = [functions(old, ('mounted', 'checked', 'commit_json', 'read_parent')),
                functions(id_source, ('identity_function',)), getsource(read_asset)]
    ref = f'jiyujia/{SLUG}/1'
    if prediction_pin is None:
        sections += [functions(old, ('read_queries',))]
        sections += [getsource(fn) for fn in (physical.read_acquisition, physical.physical_head, assets.feature_present,
                     assets.matching_rules, preferred_rule_matches, blind)]
        call = f'blind(inputs, out, {asset_pin!r}, {audit_pin!r})'
        slug, refs, outputs = SLUG, [asset_ref, parent.BLIND_REF, physical.PARENT, AUDIT_REF], [SEAL, PREDICTION]
    else:
        sections += [functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
                     functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ('paired_scaffold_interval',)),
                     getsource(grade)]
        call = f'grade(inputs, out, {ref!r}, {prediction_pin!r})'
        slug = SLUG + '-score'
        refs = [ref, asset_ref, physical.PARENT, physical.EXPOSURE, parent.LABEL_REF, BASE_SCORE_REF]
        outputs = [RESULT, RANKS]
    header = ('from bisect import bisect_left\nfrom collections import Counter, defaultdict\nimport csv, json, random, subprocess, sys\n'
              'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO, StringIO\n'
              'from math import fsum, isfinite\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\n'
              'out=Path("/kaggle/working")')
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                          *sections, call + '\n'))
    compile(runtime, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common['WHEEL'] + '/1'],
                competition_sources=[], kernel_sources=refs, docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), outputs=outputs, mounts=refs)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--asset-pin')
    cli.add_argument('--asset-ref', default=ASSET_REF)
    cli.add_argument('--audit-pin')
    cli.add_argument('--prediction-pin')
    args = cli.parse_args()
    pins = (args.prediction_pin,) if args.prediction_pin else (args.asset_pin, args.audit_pin)
    if any(not re.fullmatch('[a-f0-9]{64}', pin or '') for pin in pins):
        cli.error('Supply the verified asset/acquisition or anonymous prediction SHA-256')
    print(json.dumps(build(**vars(args))))
