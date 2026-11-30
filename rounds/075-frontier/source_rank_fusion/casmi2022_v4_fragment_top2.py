"""Transfer the frozen Enveda fragment likelihood to the original CASMI v4 first two."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as parent
from casmi2022_v4_native_ce import AUDIT, AUDIT_REF, AUDIT_ROWS
from casmi2022_v4_reciprocal_kernel_top2 import measured_spectra, summarize
import cr1_official_train_inventory as inventory
import massformer_mona_casmi as physical
import messar_casmi_top2 as original_score
import native_reciprocal_fragment_likelihood as fragment
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi22-v4-fragment-top2'
SCORE_SLUG = SLUG + '-score'
FIT_REF = f'jiyujia/{fragment.FIT_SLUG}/1'
SEAL = 'casmi2022_v4_fragment_top2_seal.json'
PREDICTION = 'casmi2022_v4_fragment_top2_predictions.json'
RESULT = 'casmi2022_v4_fragment_top2_result.json'
RANKS = 'casmi2022_v4_fragment_top2_ranks.csv'
PRIMARY = 'bridge'
SENSITIVITY = 0.5
SWAP_RULES = dict(bridge=('bridge_likelihood', 0.), bridge_high=('bridge_likelihood', SENSITIVITY),
                  bridge_zero=('zero', 0.), bridge_wrong=('wrong', 0.),
                  count=('match_count', 0.), ring_and_bridge=('likelihood', 0.))
ARMS = ('stock', *SWAP_RULES)
POLICY = ('The original v4 weak-library guard and literal first two remain fixed. Both candidates must be different '
          'tautomer identities of the same neutral formula with measured [M+H]+ mass within 10 ppm. Require bridge '
          'proposals for both candidates. Primary swap only when frozen bridge likelihood for second minus first '
          'is strictly positive. Report fixed +0.5, all-cut likelihood, match count, and empty-spectrum controls. '
          'Use distinct measured spectra verified as the same HF/HCD/eV and within 10 ppm for the wrong-spectrum '
          'control when available. Fit on the separately sealed Enveda train role. Grade the original strict 42.')


def swap_actions(margins):
    return {arm: int(margins[key] is not None and margins[key] > threshold)
            for arm, (key, threshold) in SWAP_RULES.items()}


def spectrum_margins(graphs, peaks, fitted):
    measured = tuple(measure(graph, peaks) for graph in graphs)
    margins = {}
    for arm in FIT_ARMS:
        first, second = (score_fragments(item, fitted, arm) for item in measured)
        margins[arm] = second - first
    return margins


def blind(inputs, out, pins):
    from rdkit import RDLogger

    if list(inputs.rglob(LABEL_FILE)):
        raise ValueError('Blind CASMI predictions must not mount answer keys')
    RDLogger.DisableLog('rdApp.*')
    original = read_parent(inputs)
    queries = read_queries(inputs, original)
    acquisitions = read_acquisition(inputs, pins['audit_sha256'], queries)
    scans, energies, signatures = measured_spectra(queries, acquisitions)
    path = mounted(inputs, FIT_REF, MODEL)
    fitted = json.loads(checked(path, pins['fit_sha256']))
    expected = dict(status='sealed', scope='fit_only', train=pins['fit_train'], train_pairs=665,
                    train_formula_count=513, policy=FIT_POLICY, competition_submission=False)
    if any(fitted[k] != v for k, v in expected.items()):
        raise ValueError('Different independently sealed fragment-likelihood fit')

    @lru_cache(maxsize=CASES * 2)
    def graph(smiles, formula, neutral_mass):
        return fragments(smiles, formula, neutral_mass)

    describe = nature()
    predictions = {}
    for mid, inherited in original.items():
        stock, guarded = inherited['v4'], inherited['guarded']
        record = predictions[mid] = dict(status='protected', guarded=guarded, donor=None,
                                         energy_ev=energies.get(mid), actions=dict.fromkeys(SWAP_RULES, 0))
        if not guarded:
            continue
        if mid not in scans:
            record['status'] = 'unsupported_scan'
            continue
        precursor = scans[mid]['precursor_mz']
        pair = [describe(smi) for smi in stock[:2]]
        if (len(pair) != 2 or None in pair or pair[0][0] == pair[1][0] or pair[0][3] != pair[1][3]
                or any(abs(p[4] + PROTON - precursor) > precursor * 1e-5 for p in pair)):
            record['status'] = 'unsupported_head'
            continue
        graphs = [graph(p[5], p[3], p[4]) for p in pair]
        if any(not any(kind.startswith('bridge:') for _, kind in g) for g in graphs):
            record['status'] = 'unsupported_bridge_graph'
            continue

        measured = peak_ranks(scans[mid], precursor)
        if not measured[0]:
            record['status'] = 'no_usable_fragments_in_scan'
            continue
        donor_pool = [(abs(scans[other]['precursor_mz'] - precursor), other) for other in energies
                      if mid in energies and other != mid and signatures[other] != signatures[mid]
                      and energies[other] == energies[mid]
                      and abs(scans[other]['precursor_mz'] - precursor) <= precursor * 1e-5]
        donor, wrong = None, None
        for _, other in sorted(donor_pool):
            wrong_peaks = peak_ranks(scans[other], precursor)
            if wrong_peaks[0]:
                donor = other
                wrong = spectrum_margins(graphs, wrong_peaks, fitted['fitting'])['bridge_likelihood']
                break
        margins = spectrum_margins(graphs, measured, fitted['fitting'])
        empty = spectrum_margins(graphs, ((), {}), fitted['fitting'])
        if any(empty.values()) or any(not isfinite(v) for v in [*margins.values(), wrong] if v is not None):
            raise ValueError('Measured or empty-spectrum fragment margin is invalid')
        margins.update(wrong=wrong, zero=empty['bridge_likelihood'])
        record.update(status='scored', donor=donor, margins=margins, actions=swap_actions(margins))

    counts = dict(status=dict(Counter(r['status'] for r in predictions.values())),
                  actions={arm: sum(r['actions'][arm] for r in predictions.values()) for arm in SWAP_RULES},
                  paired=sum(r['donor'] is not None for r in predictions.values()), verified_hf_ev=len(energies))
    payload = commit_json(out / PREDICTION, predictions)
    commit_json(out / SEAL, dict(status='sealed', cases=CASES, parent_pin=PARENT_PIN, query_pin=QUERY_PIN,
                                 pins=pins, no_labels=True, competition_submission=False, policy=POLICY,
                                 primary=PRIMARY, payload_sha256=payload, counts=counts))
    print(json.dumps(counts), flush=True)


def grade(inputs, out, prediction_ref, prediction_pin, pins):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = mounted(inputs, prediction_ref, SEAL)
    seal = json.loads(checked(path, prediction_pin))
    expected = dict(status='sealed', cases=CASES, parent_pin=PARENT_PIN, query_pin=QUERY_PIN, pins=pins,
                    primary=PRIMARY, policy=POLICY, no_labels=True, competition_submission=False)
    if any(seal[k] != v for k, v in expected.items()):
        raise ValueError('Different frozen fragment-likelihood predictions')
    rows = json.loads(checked(path.with_name(PREDICTION), seal['payload_sha256']))
    original = read_parent(inputs)
    path = mounted(inputs, EXPOSURE, EXPOSURE_FILE)
    exposure = json.loads(checked(path, EXPOSURE_PIN))
    eligible = exposure['eligible_ids']
    held = set(json.loads(checked(path.with_name(eligible['file']), eligible['sha256'])))
    if exposure['status'] != 'AUDITED' or len(held) != 42 or exposure['blind_roster_sha256'] != ROSTER_PIN:
        raise ValueError('Expected the fixed CASMI exposure roster')
    path = mounted(inputs, LABEL_REF, LABEL_MANIFEST)
    labels = json.loads(checked(path, LABEL_MANIFEST_PIN))
    if labels['status'] != 'sealed' or labels['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN:
        raise ValueError('Expected the independent CASMI answer asset')
    targets = list(csv.DictReader(StringIO(checked(path.with_name(LABEL_FILE), LABEL_PIN).decode())))
    if list(rows) != list(original) or [r['molecule_id'] for r in targets] != list(original):
        raise ValueError('The anonymous, prediction and grade rosters differ')
    path = mounted(inputs, BASE_SCORE_REF, SCORE_FILE)
    prior = json.loads(checked(path, BASE_SCORE_PIN))
    if (prior['prediction_seal_sha256'] != PARENT_PIN or prior['cases'] != 42
            or prior['eligible_ids_sha256'] != eligible['sha256']):
        raise ValueError('Different exact v4 scoring scope')
    baseline_rows = list(csv.DictReader(StringIO(checked(path.with_name(RANKS_FILE), prior['ranks_sha256']).decode())))
    baseline = {r['molecule_id']: int(r['v4']) for r in baseline_rows}
    if len(baseline_rows) != 42 or held != baseline.keys():
        raise ValueError('Different sealed v4 baseline roster')

    identify = identity_function()
    grades = []
    for target in targets:
        mid = target['molecule_id']
        if mid not in held:
            continue
        rec = rows[mid]
        inherited = original[mid]
        candidate_keys = list(map(identify, inherited['v4']))
        key = identify(target['truth_smiles'])
        rank = candidate_keys.index(key) + 1 if key in candidate_keys else 0
        paired = rec['donor'] is not None
        margins = rec.get('margins')
        expected = swap_actions(margins) if margins is not None else dict.fromkeys(SWAP_RULES, 0)
        if (key is None or rank != baseline[mid] or inherited['guarded'] != rec['guarded']
                or rec['actions'] != expected or (margins is not None) != (rec['status'] == 'scored')
                or (margins is not None and (not rec['guarded'] or margins['zero'] != 0
                                             or paired != (margins['wrong'] is not None)))):
            raise ValueError(f'Exact v4 rankings or controls changed at {mid}')
        item = dict(molecule_id=mid, status=rec['status'], paired=paired, energy_ev=rec['energy_ev'],
                    scaffold=min(generic_cores(Chem.MolFromSmiles(target['truth_smiles'])), default='__acyclic__'),
                    stock=rank)
        for arm, action in rec['actions'].items():
            item[arm] = 3 - rank if action and rank in (1, 2) else rank
            item[arm + '_action'] = action
            item[arm + '_delta_rr'] = (1 / item[arm] if item[arm] else 0.) - (1 / rank if rank else 0.)
        item['real_vs_wrong_delta_rr'] = item[PRIMARY + '_delta_rr'] - item['bridge_wrong_delta_rr']
        grades.append(item)
    if len(grades) != 42:
        raise ValueError('The independent grade has lost held molecules')
    target = out / RANKS
    with target.open('w', newline='') as handle:
        csv_stream = csv.DictWriter(handle, fieldnames=list(grades[0]), lineterminator='\n')
        csv_stream.writeheader()
        csv_stream.writerows(grades)
    cohorts = dict(all=summarize(grades), available=summarize([r for r in grades if r['status'] == 'scored']),
                   measured=summarize([r for r in grades if r['status'] == 'scored' and r['energy_ev'] is not None]),
                   paired=summarize([r for r in grades if r['paired']]))
    result = dict(status='scored', cases=len(grades), predict_ref=prediction_ref, predict_sha256=prediction_pin,
                  parent_pin=PARENT_PIN, primary=PRIMARY, pins=pins, counts=seal['counts'], cohorts=cohorts,
                  rows_sha256=sha256(target.read_bytes()).hexdigest(), competition_submission=False, policy=POLICY)
    commit_json(out / RESULT, result)
    print(json.dumps(cohorts), flush=True)


def build(out, prediction_pin):
    fit = json.loads((REFS / '075-native-fragment-likelihood-2026-11-29.json').read_bytes())
    audit = json.loads((REFS / '075-casmi2022-native-ce-audit-2026-11-29.json').read_bytes())
    if (fit['status'] != 'VERIFIED' or fit['ref'] != FIT_REF or fit['fit']['scope'] != 'fit_only'
            or fit['result']['model'] != {'ref': FIT_REF, 'sha256': fit['fit_sha256']}
            or fit['result']['pairs'] != 59 or audit['status'] != 'VERIFIED' or audit['ref'] != AUDIT_REF):
        raise ValueError('Require the verified independent likelihood and acquisition receipts')
    pins = dict(fit_sha256=fit['fit_sha256'], fit_train=fit['fit']['train'], audit_sha256=audit['result_sha256'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: getattr(parent, name) for name in ('BLIND_SEAL', 'PREDICTIONS', 'BLIND_REF', 'BLIND_FILE',
                 'BLIND_PIN', 'QUERY_PIN', 'ROSTER_PIN', 'CASES', 'LABEL_REF', 'LABEL_FILE', 'LABEL_MANIFEST',
                 'LABEL_MANIFEST_PIN', 'LABEL_PIN', 'EXPOSURE_FILE', 'SCORE_FILE', 'RANKS_FILE')}
    constants.update({name: getattr(physical, name) for name in ('PARENT', 'PARENT_PIN', 'EXPOSURE', 'EXPOSURE_PIN')})
    constants.update({name: getattr(original_score, name) for name in ('BASE_SCORE_REF', 'BASE_SCORE_PIN')})
    constants.update({name: globals()[name] for name in ('FIT_REF', 'SEAL', 'PREDICTION', 'RESULT', 'RANKS', 'ARMS',
                      'PRIMARY', 'SWAP_RULES', 'POLICY', 'AUDIT', 'AUDIT_REF', 'AUDIT_ROWS')})
    constants.update({name: getattr(fragment, name) for name in ('MODEL', 'ELEMENT_MASS', 'PROTON', 'MAX_ATOMS',
                      'MAX_BRIDGES', 'MAX_RING_PAIRS', 'MAX_MASSES', 'MAX_PEAKS', 'ABSENT', 'MIN_FRAGMENT', 'MIN_LOSS',
                      'ABSENT_WEIGHT')})
    constants.update(FIT_POLICY=fragment.POLICY, FIT_ARMS=fragment.ARMS, PILOT=inventory.PILOT)
    old = HERE.parent / 'formula_fiddle/msbuddy_casmi_fixed.py'
    sections = [functions(old, ('mounted', 'checked', 'commit_json', 'read_parent')), getsource(swap_actions)]
    ref = f'jiyujia/{SLUG}/1'
    if prediction_pin is None:
        sections.append(functions(old, ('read_queries',)))
        sections.extend(getsource(fn) for fn in (physical.read_acquisition, inventory.nature, measured_spectra,
                        fragment.cut_class, fragment.disconnect, fragment.closed_shell, fragment.fragments,
                        fragment.peak_ranks, fragment.measure, fragment.score_fragments, spectrum_margins, blind))
        call = f'blind(inputs, out, {pins!r})'
        slug, refs, outputs = SLUG, [FIT_REF, parent.BLIND_REF, physical.PARENT, AUDIT_REF], [SEAL, PREDICTION]
    else:
        sections += [functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                     functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
                     functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ('paired_scaffold_interval',)),
                     getsource(summarize), getsource(grade)]
        call = f'grade(inputs, out, {ref!r}, {prediction_pin!r}, {pins!r})'
        slug = SCORE_SLUG
        refs = [ref, physical.PARENT, physical.EXPOSURE, parent.LABEL_REF, original_score.BASE_SCORE_REF]
        outputs = [RESULT, RANKS]
    header = ('from bisect import bisect_left, bisect_right\nfrom collections import Counter, defaultdict\n'
              'import csv, json, random, subprocess, sys\nfrom functools import lru_cache\n'
              'from hashlib import sha256\nfrom io import BytesIO, StringIO\nfrom itertools import combinations\n'
              'from math import fsum, isclose, isfinite, sqrt\nfrom pathlib import Path\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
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
                metadata_sha256=sha256(raw).hexdigest(), outputs=outputs, mounts=refs, pins=pins)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--prediction-pin')
    args = cli.parse_args()
    if args.prediction_pin and not re.fullmatch('[a-f0-9]{64}', args.prediction_pin):
        cli.error('Supply the verified anonymous prediction SHA-256')
    print(json.dumps(build(**vars(args))))
