"""Test whether measured product isotope satellites add evidence on frozen isomer lists."""

import argparse
import ast
import base64
import csv
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import zlib

import casmi2022_v4_blind_adapter as casmi
import e180121_fpnet_acquisition as energy
import mb110_v80_deep_c34_score as massbank
import native_reciprocal_fragment_likelihood as graph
import sim_pair_evaluation_grade as scored
import sim_pair_real_blind as blind
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-fragment-isotope-witness'
E180_SLUG = 'enveda-075-e180-c41-isotope'
OWNER = 'jiyujia'
OWNERS = ('jiyujia', 'qingyu1232', 'zhuating', 'ccjjllt')
SEAL = 'fragment_isotope_witness_seal.json'
ORDERS = 'fragment_isotope_witness_orders.json'
RESULT = 'fragment_isotope_witness_result.json'
ROWS = 'fragment_isotope_witness_rows.csv'
C13_SHIFT = 1.00335483507
SHIFTED = (C13_SHIFT - .029, C13_SHIFT + .029)
ARMS = ('stock', 'mass_only', 'measured_carbon', 'permuted_carbon')
PANEL_CASES = {'mb110': 110, 'casmi42': 177, 'e180121': 121}
SCORING_CASES = {'mb110': 110, 'casmi42': 42, 'e180121': 121}
EXPECTED_SCAN_COUNTS = {'mb110': 170, 'casmi42': 177, 'e180121': 299}
POLICY = ('Reuse the same frozen single- and two-bond cuts and monoisotopic product peaks. Use the '
          'observed residual precursor +1/M0 as a transmission anchor for a bounded product carbon estimate. '
          'Compare mass alone, isotope-constrained support and rotated carbon ranges on the same fragment peaks. '
          'Require a unique supported same-formula top-five winner and keep strong reference/APEX protection '
          'on the frozen full slates. E180121 is a native-timsTOF test within the original C41 branch, whose '
          'scores do not measure the full route. '
          'No inference from absence of an isotope satellite; nearby shifted anchors measure accidental occupancy.')


def closest(peaks, center, tolerance):
    left, right = bisect_left(peaks, (center - tolerance,)), bisect_right(peaks, (center + tolerance, float('inf')))
    return min(peaks[left:right], key=lambda row: (abs(row[0] - center), -row[1]), default=None)


def isotope_pairs(scan, carbon, predicted_precursor, shift):
    precursor = scan['mass']
    mzs, intensities = scan['peaks']
    if not isfinite(precursor) or precursor <= 0 or len(mzs) != len(intensities):
        raise ValueError('Malformed archived spectrum')
    peaks = sorted((m, value) for m, value in zip(mzs, intensities, strict=True)
                   if isfinite(m) and isfinite(value) and m > 0 and value > 0)
    if (scan['signature'][1] != '[M+H]+' or carbon < 5 or not peaks
            or abs(precursor - predicted_precursor) > max(.002, precursor * 10e-6)):
        return False, []
    maximum = max(value for _, value in peaks)
    parent = closest(peaks, precursor, max(.002, precursor * 5e-6))
    if parent is None or parent[1] < .05 * maximum:
        return False, []
    adjacent = closest(peaks, parent[0] + shift, .00175)
    if adjacent is None:
        return False, []
    parent_ratio = adjacent[1] / parent[1]
    if not .03 <= parent_ratio <= min(.55, .017 * carbon):
        return False, []
    signals = []
    for mass, value in peaks:
        if mass < 35 or precursor - mass < 15 or value < .03 * maximum:
            continue
        satellite = closest(peaks, mass + shift, .00175)
        if satellite is None or satellite[1] < .001 * maximum:
            continue
        if closest(peaks, mass - shift, .00175) is not None:
            continue
        ratio = satellite[1] / value
        if not .015 <= ratio < parent_ratio:
            continue
        # Bound the simple C13 model between full transmission and isolation of M0 and M+1.
        full = carbon * ratio / parent_ratio
        two_states = full * (1 + parent_ratio) / (1 + ratio)
        allowance = max(2., .2 * two_states)
        lower, upper = max(1, ceil(full - allowance)), min(carbon, floor(two_states + allowance))
        if 1 <= lower <= upper < carbon and upper - lower < .65 * carbon:
            signals.append((mass, lower, upper))
    return True, signals


@lru_cache(maxsize=2500)
def chemical_metadata(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0, '', 0.
    return sum(a.GetAtomicNum() == 6 for a in mol.GetAtoms()), CalcMolFormula(mol), CalcExactMolWt(mol)


@lru_cache(maxsize=2500)
def structures(smiles):
    _, formula, mass = chemical_metadata(smiles)
    return fragments(smiles, formula, mass) if formula else ()


def count_support(catalog, signals, constrain):
    witnesses = set()
    for mass, lower, upper in signals:
        tolerance = max(.002, mass * 10e-6)
        low = bisect_left(catalog, (mass - tolerance,))
        high = bisect_right(catalog, (mass + tolerance, float('inf')))
        if any(not constrain or lower <= carbon <= upper for _, carbon in catalog[low:high]):
            witnesses.add(round(mass, 2))
    return len(witnesses)


def orders_from_support(n, slots, counts):
    orders = {arm: list(range(n)) for arm in ARMS}
    for arm, values in counts.items():
        if values and (best := max(values)) >= 2 and values.count(best) == 1:
            pos = slots[values.index(best)]
            orders[arm][0], orders[arm][pos] = orders[arm][pos], orders[arm][0]
    return orders


def proposal(case, slots):
    stock = case['stock']
    head_carbon, _, neutral = chemical_metadata(stock[0])
    signals, permuted = [], []
    scans = Counter()
    for scan in case['scans']:
        anchored, peaks = isotope_pairs(scan, head_carbon, neutral + PROTON, C13_SHIFT)
        scans['anchored'] += anchored
        scans['multiple_fragments'] += len(peaks) >= 2
        for i, delta in enumerate(SHIFTED):
            ctrl_anchor, ctrl_peaks = isotope_pairs(scan, head_carbon, neutral + PROTON, delta)
            scans[f'shift_{i}_anchored'] += ctrl_anchor
            scans[f'shift_{i}_multiple_fragments'] += len(ctrl_peaks) >= 2
        if len(peaks) >= 2:
            signals.extend(peaks)
            rotated = peaks[1:] + peaks[:1]
            permuted.extend((a[0], b[1], b[2]) for a, b in zip(peaks, rotated, strict=True))
    counts = {arm: [] for arm in ARMS[1:]}
    if not case['protected'] and len(slots) > 1 and signals:
        catalogs = [structures(stock[i]) for i in slots]
        if all(catalogs):
            counts = {arm: [count_support(catalog, peaks, constrain) for catalog in catalogs]
                      for arm, peaks, constrain in (('mass_only', signals, False), ('measured_carbon', signals, True),
                                                     ('permuted_carbon', permuted, True))}
    audit = dict(scans, distinct_product_peaks=len({round(row[0], 2) for row in signals}))
    return orders_from_support(len(stock), slots, counts), audit, counts


def e180_stock():
    raw = zlib.decompress(b64decode(CANDIDATE_PAYLOAD, validate=True))
    if sha256(raw).hexdigest() != E180_CANDIDATE_SHA:
        raise ValueError('Original E180121 native C41 stock differs')
    return json.loads(raw)[1]


def same_formula_slots(stock):
    formulae = [molecular_formula(molecule) for molecule in stock[:5]]
    return [i for i, formula in enumerate(formulae) if formula and formula == formulae[0]]


def external_panels(inputs, pins):
    panels = {}
    for panel, spec in pins.items():
        stock, protects, scans = payload(inputs, spec, panel)
        grouped = defaultdict(list)
        for row in scans:
            grouped[row['molecule_id']].append(dict(mass=row['precursor_mz'], signature=acquisition(row),
                                                   peaks=(row['ms2_mzs'], row['ms2_normalized_intensities'])))
        panels[panel] = {}
        for mid, candidates in stock.items():
            panels[panel][mid] = dict(stock=candidates, scans=grouped[mid], protected=protects[mid],
                                      same_formula_top_five=same_formula_slots(candidates))
    return panels


def predict(inputs, out, pins, opaque):
    if any(inputs.rglob(E180_LABELS)) or any(inputs.rglob('labels.parquet')) or any(inputs.rglob(LABEL_FILE)):
        raise ValueError('The blind phase received score-only labels')
    c41 = e180_stock()
    groups = scan_groups(inputs)
    if c41.keys() != groups.keys() or len(c41) != 121:
        raise ValueError('Native timsTOF C41 coverage roster differs')
    opaque['e180121'] = {mid: dict(stock=stock, protected=False, same_formula_top_five=same_formula_slots(stock), scans=[
        dict(mass=r['precursor_mz'], signature=(r['instrument_type'], r['adduct']),
             peaks=(r['ms2_mzs'], r['ms2_normalized_intensities'])) for r in groups[mid]]) for mid, stock in c41.items()}
    output, summary = {}, {}
    if {key: len(obj) for key, obj in opaque.items()} != PANEL_CASES:
        raise ValueError('Frozen measured case roster differs')
    for cohort, cases in opaque.items():
        rows, totals = {}, Counter()
        for mid, case in cases.items():
            slots = case.get('same_formula_top_five', [])
            orders, audit, counts = proposal(case, slots)
            rows[mid] = dict(protected=case['protected'], slots=slots, orders=orders, audit=audit, counts=counts)
            totals['all_scans'] += len(case['scans'])
            totals.update({f'{key}_cases': int(bool(value)) for key, value in audit.items()})
            totals.update({f'{key}_scans': value for key, value in audit.items() if key != 'distinct_product_peaks'})
            totals['scoreable_weak_same_formula_cases'] += bool(counts['measured_carbon'])
            totals['guarded_measured_carbon_actions'] += orders['measured_carbon'] != orders['stock']
            totals['carbon_minus_mass_changes'] += orders['measured_carbon'] != orders['mass_only']
            totals['carbon_minus_permuted_changes'] += orders['measured_carbon'] != orders['permuted_carbon']
        output[cohort] = rows
        summary[cohort] = dict(totals)
    if {key: table['all_scans'] for key, table in summary.items()} != EXPECTED_SCAN_COUNTS:
        raise ValueError('Unexpected target scan counts')
    blob = (json.dumps(output, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / ORDERS).write_bytes(blob)
    (out / SEAL).write_text(json.dumps(dict(status='sealed', source_pins=pins,
                                           e180_blind=dict(ref=BLIND, query_sha256=QUERY_SHA, c41_sha256=E180_CANDIDATE_SHA),
                                           source_cases=PANEL_CASES, summary=summary, policy=POLICY,
                                           orders_sha256=sha256(blob).hexdigest(), no_labels=True,
                                           competition_submission=False), indent=2, allow_nan=False) + '\n')


def e180_labels(inputs, pin, stock, identify):
    path = file_for(inputs, pin['ref'], 'e180121_score_only_labels_seal.json')
    label_seal = json.loads(checked(path, pin['seal_sha256']))
    if (label_seal['status'], label_seal['cases'], label_seal['query_sha256'], label_seal['label_sha256']) != (
            'sealed', SCORING_CASES['e180121'], QUERY_SHA, pin['label_sha256']):
        raise ValueError('E180121 independent identity custody differs')
    data = json.loads(checked(path.with_name(E180_LABELS), pin['label_sha256']))
    if data.keys() != stock.keys() or data.keys() != pin['expected'].keys():
        raise ValueError('E180121 independent ranking or identity roster differs')
    labels, groups = [], {}
    for mid, label in data.items():
        key, atoms = label['official_identity']
        if label['identity_disjoint'] is not True or identify(label['smiles']) != (key, tuple(map(tuple, atoms))):
            raise ValueError('E180121 official identity or disjointness differs')
        labels.append(dict(molecule_id=mid, truth_smiles=label['smiles']))
        groups[mid] = label['generic_scaffold'] or f'acyclic:{key}'
    return labels, groups


def external_grading(inputs, source_pins, pins):
    frozen = {}
    for panel, spec in source_pins.items():
        stock = file_for(inputs, spec['ref'], pins[panel]['stock_file'])
        frozen[panel] = original_slates(checked(stock, pins[panel]['stock_sha256']))
    mb_labels = label_data(file_for(inputs, LABEL_REF, 'labels.parquet').parent)
    cs_labels, cs_control, cs_groups = casmi_labels(inputs, pins['casmi42'], frozen['casmi42'])
    return dict(
        mb110=(frozen['mb110'], mb_labels, {key: data[0] for key, data in pins['mb110']['expected'].items()},
               {row['molecule_id']: row['scaffold'] for row in mb_labels}),
        casmi42=(frozen['casmi42'], cs_labels, cs_control, cs_groups))


def read_predictions(seal_bytes, orders_bytes, self_pin):
    if sha256(seal_bytes).hexdigest() != self_pin:
        raise ValueError('The exact isotope blind seal differs')
    prediction = json.loads(seal_bytes)
    if sha256(orders_bytes).hexdigest() != prediction['orders_sha256']:
        raise ValueError('The exact isotope predictions differ from the blind seal')
    return prediction, json.loads(orders_bytes)


def grade(inputs, out, self_ref, self_pin, source_pins, pins, panels, snapshot=None):
    if snapshot is None:
        path = file_for(inputs, self_ref, SEAL)
        seal_bytes, orders_bytes = path.read_bytes(), path.with_name(ORDERS).read_bytes()
    else:
        seal_bytes, orders_bytes = (zlib.decompress(b64decode(blob, validate=True)) for blob in snapshot)
    prediction, records = read_predictions(seal_bytes, orders_bytes, self_pin)
    if (prediction['status'] != 'sealed' or prediction['source_cases'] != PANEL_CASES or prediction['policy'] != POLICY
            or prediction['source_pins'] != source_pins
            or prediction['e180_blind'] != dict(ref=BLIND, query_sha256=QUERY_SHA, c41_sha256=E180_CANDIDATE_SHA)
            or prediction['no_labels'] is not True or prediction['competition_submission'] is not False
            or {key: len(obj) for key, obj in records.items()} != PANEL_CASES):
        raise ValueError('Archived isotope study scope differs')
    identify = identity_function()
    c41 = e180_stock()
    ep_labels, ep_groups = e180_labels(inputs, pins['e180121'], c41, identify)
    panels['e180121'] = (c41, ep_labels, pins['e180121']['expected'], ep_groups)
    metrics, all_rows = {}, []
    for cohort, (candidates, labels, controls, groups) in panels.items():
        if candidates.keys() != records[cohort].keys():
            raise ValueError('Archived ranking roster differs')
        rows = []
        for label in labels:
            mid = label['molecule_id']
            if mid not in controls:
                continue
            stock, pred = candidates[mid], records[cohort][mid]
            keys = list(map(identify, stock))
            truth = identify(label['truth_smiles'])
            slots = same_formula_slots(stock)
            if (truth is None or None in keys or (cohort != 'e180121' and len(set(keys)) != len(keys))
                    or pred['slots'] != slots or (cohort == 'e180121' and pred['protected'])):
                raise ValueError('Candidate universe or protected positions differ')
            counts = pred['counts']
            if (set(counts) != set(ARMS[1:]) or type(pred['protected']) is not bool
                    or any(len(values) not in (0, len(slots)) or (len(slots) <= 1 and values)
                           or (pred['protected'] and values) or any(type(v) is not int or v < 0 for v in values)
                           for values in counts.values())
                    or pred['orders'] != orders_from_support(len(keys), slots, counts)):
                raise ValueError('Isotope arm changed protected positions or candidate membership')
            ranks = {arm: next((j for j, k in enumerate(order, 1) if keys[k] == truth), 0)
                     for arm, order in pred['orders'].items()}
            if (ranks['stock'] != controls[mid] or (cohort == 'mb110' and
                    (truth[0] != label['candidate_id'] or (ranks['stock'], label['source'], label['scaffold'])
                     != tuple(pins['mb110']['expected'][mid])))):
                raise ValueError('Original official ranks did not independently reproduce')
            eligible = bool(pred['counts']['measured_carbon']) and ranks['stock'] != 0 and ranks['stock'] - 1 in pred['slots']
            rows.append(dict(cohort=cohort, molecule_id=mid, scaffold=cohort + ':' + (groups[mid] or '__acyclic__'),
                             usable_isotope=bool(pred['counts']['measured_carbon']),
                             eligible_truth_promotion=eligible and ranks['stock'] != 1, **ranks))
        if len(rows) != SCORING_CASES[cohort]:
            raise ValueError('Independent measured scoring roster differs')
        metrics[cohort] = dict(
            metrics={f'{a}_vs_{b}': summary(rows, a, b) for a, b in (
                ('mass_only', 'stock'), ('measured_carbon', 'stock'), ('measured_carbon', 'mass_only'),
                ('measured_carbon', 'permuted_carbon'))},
            eligible_truth_at_2_to_5=sum(r['eligible_truth_promotion'] for r in rows),
            perfect_promotion_upper_delta=fsum(1 - 1/r['stock'] for r in rows if r['eligible_truth_promotion']) / len(rows))
        all_rows.extend(rows)
    output = out / ROWS
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(all_rows)
    result = dict(status='scored', competition_submission=False, prediction_ref=self_ref, prediction_seal_sha256=self_pin,
                  policy=POLICY, summary=prediction['summary'], panels=metrics, rows_sha256=sha256(output.read_bytes()).hexdigest())
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def build(out, mb_queries=None, e180_package=None, prediction_ref=None, prediction_pin=None, owner=OWNER, scope='all',
          snapshot=None):
    if owner not in OWNERS:
        raise ValueError('Choose an authorized Kaggle account')
    if scope not in ('all', 'e180121'):
        raise ValueError('Choose the complete experiment or the standalone E180121 C41 diagnostic')
    with_external = scope == 'all'
    prediction_slug = SLUG if with_external else E180_SLUG
    if (bool(prediction_ref) != bool(prediction_pin) or prediction_ref and (
            not re.fullmatch(rf'(?:{"|".join(OWNERS)})/{prediction_slug}/[1-9]\d*', prediction_ref)
            or not re.fullmatch('[0-9a-f]{64}', prediction_pin))):
        raise ValueError('Pin the exact completed isotope predictions')
    if e180_package is None or (with_external and prediction_pin is None and mb_queries is None):
        raise ValueError('Provide the existing E180121 FPNet package and the pinned anonymous MB110 parquet for prediction')
    if snapshot is not None and prediction_pin is None:
        raise ValueError('An anonymous prediction transfer requires the exact scored blind release')
    base = run_path(str(HERE.parent / 'virtual_np/build.py'))
    header = ('import base64,csv,json,re,subprocess,sys,zlib\nfrom base64 import b64decode\nfrom collections import Counter,defaultdict\n'
              'import pyarrow.parquet as pq\n'
              'from bisect import bisect_left,bisect_right\nfrom functools import lru_cache\nfrom hashlib import sha256,file_digest\n'
              'from io import BytesIO,StringIO\nfrom itertools import combinations\nfrom math import ceil,floor,fsum,isclose,isfinite\n'
              'from pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    common = {k: globals()[k] for k in ('SEAL', 'ORDERS', 'RESULT', 'ROWS', 'C13_SHIFT', 'SHIFTED', 'ARMS', 'PANEL_CASES',
                                       'SCORING_CASES', 'EXPECTED_SCAN_COUNTS', 'POLICY')}
    source_pins = {}
    if with_external:
        source_pins = json.loads((REFS / '075-sim-pair-real-blind-2026-11-30.json').read_bytes())['package']['inputs']
    else:
        for key in ('PANEL_CASES', 'SCORING_CASES', 'EXPECTED_SCAN_COUNTS'):
            common[key] = {'e180121': common[key]['e180121']}
    source_refs = [spec['ref'] for spec in source_pins.values()]
    earlier = json.loads((REFS / '075-e180121-fpnet-acquisition-2026-11-30.json').read_bytes())
    package = earlier['prediction_package']
    raw = blind.checked(e180_package / 'run.py', package['runtime_sha256'])
    constants = {'CANDIDATE_PAYLOAD', 'BLIND', 'QUERY_SEAL', 'QUERY_SHA', 'CASES', 'SCANS', 'ENERGY_COUNTS'}
    old = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(raw).body
           if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in constants}
    candidate_sha = package['pins']['candidate_payload_sha256']
    if sha256(zlib.decompress(base64.b64decode(old['CANDIDATE_PAYLOAD'], validate=True))).hexdigest() != candidate_sha:
        raise ValueError('Original E180121 C41 candidate payload differs')
    common.update(old)
    common.update(E180_CANDIDATE_SHA=candidate_sha, E180_LABELS=energy.LABELS, LABEL_FILE=casmi.LABEL_FILE)
    parts = [functions(HERE / 'sim_pair_real_blind.py', ('checked', 'file_for', 'original_slates')),
             functions(HERE / 'c45_terminal_witness.py', ('molecular_formula',)),
             *(getsource(fn) for fn in (orders_from_support, same_formula_slots, e180_stock))]
    slug = prediction_slug + '-score' if prediction_pin else prediction_slug
    if prediction_pin:
        pins = scored.controls() if with_external else {}
        old_grades = blind.checked(REFS / '075-e180121-fpnet-acquisition-2026-11-30.csv', earlier['result']['rows_sha256'])
        c41 = {row['molecule_id']: int(row['c41']) for row in csv.DictReader(old_grades.decode().splitlines())}
        if len(c41) != SCORING_CASES['e180121'] or [sum(0 < r <= k for r in c41.values()) for k in (1, 5, 25)] != [85, 105, 108]:
            raise ValueError('Archived E180121 C41 stock ranks differ')
        pins['e180121'] = dict(earlier['result']['labels'], expected=c41)
        mounts = [pins['e180121']['ref']]
        transferred = None
        if snapshot is None:
            mounts.insert(0, prediction_ref)
        else:
            seal_bytes, orders_bytes = ((snapshot / name).read_bytes() for name in (SEAL, ORDERS))
            sealed, records = read_predictions(seal_bytes, orders_bytes, prediction_pin)
            if (sealed['no_labels'] is not True or sealed['competition_submission'] is not False
                    or sealed['policy'] != POLICY or sealed['source_cases'] != common['PANEL_CASES']
                    or {key: len(value) for key, value in records.items()} != common['PANEL_CASES']):
                raise ValueError('Expected only the anonymous predictions of the exact isotope run')
            transferred = tuple(base['pack'](blob)[0] for blob in (seal_bytes, orders_bytes))
        external = '{}'
        if with_external:
            common.update(CASES=massbank.CASES, SOURCES=massbank.SOURCES, LABEL_REF=massbank.LABEL_REF,
                          LABEL_PIN=massbank.LABEL_PIN, QUERIES_PIN=massbank.QUERIES_PIN, CASMI_LABEL_REF=casmi.LABEL_REF,
                          CASMI_LABEL_PIN=casmi.LABEL_PIN, LABEL_FILE=casmi.LABEL_FILE, LABEL_MANIFEST=casmi.LABEL_MANIFEST,
                          LABEL_MANIFEST_PIN=casmi.LABEL_MANIFEST_PIN, ROSTER_PIN=casmi.ROSTER_PIN,
                          ORIGINAL_CASMI_BLIND=casmi.BLIND_REF, ORIGINAL_CASMI_BLIND_PIN=casmi.BLIND_PIN,
                          EXPOSURE_FILE=casmi.EXPOSURE_FILE)
            parts += [functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
                      functions(HERE / 'casmi2022_v4_acquisition_factorial.py', ('scaffold_groups',)),
                      *(getsource(fn) for fn in (massbank.label_data, scored.casmi_labels, external_grading))]
            mounts += [*source_refs, massbank.LABEL_REF, casmi.LABEL_REF,
                       pins['casmi42']['exposure_ref'], pins['casmi42']['reference_ref']]
            external = f'external_grading(inputs,{source_pins!r},{pins!r})'
        parts += [functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                  functions(HERE / 'npx_head_protection.py', ('summary',)),
                  *(getsource(fn) for fn in (e180_labels, read_predictions, grade))]
        call = f'grade(inputs,out,{prediction_ref!r},{prediction_pin!r},{source_pins!r},{pins!r},{external},{transferred!r})'
        outputs = [RESULT, ROWS]
    else:
        external = '{}'
        mounts = [old['BLIND']]
        if with_external:
            raw_mb = blind.checked(mb_queries, source_pins['mb110']['query_sha256'])
            common.update(FIELDS=blind.FIELDS, MB_QUERY=base64.b85encode(zlib.compress(raw_mb)).decode('ascii'))
            parts += [functions(HERE / 'sim_pair_real_blind.py', ('source_files', 'payload', 'acquisition')),
                      getsource(external_panels)]
            mounts += [*source_refs, source_pins['casmi42']['query_ref']]
            external = f'external_panels(inputs,{source_pins!r})'
        common.update({k: getattr(graph, k) for k in ('ELEMENT_MASS', 'PROTON', 'MAX_ATOMS', 'MAX_BRIDGES',
                                                       'MAX_RING_PAIRS', 'MAX_MASSES', 'MIN_FRAGMENT', 'MIN_LOSS')})
        # Keep the published ordering priority while attaching the product carbon count.
        fragment_fn = getsource(graph.fragments)
        for before, after in (('hypotheses[rounded] = priority', 'hypotheses[rounded] = (*priority, fragment["C"])'),
                              ('priority < hypotheses[rounded]', 'priority < hypotheses[rounded][:-1]'),
                              ('(hypotheses[mass], mass)', '(hypotheses[mass][:-1], mass)')):
            if fragment_fn.count(before) != 1:
                raise ValueError('Published fragment graph template differs')
            fragment_fn = fragment_fn.replace(before, after)
        parts += ['def mounted(inputs, filename, slug):\n    return file_for(inputs, "jiyujia/" + slug + "/1", filename)',
                  'def checked_scan(path, pin):\n    checked(path, pin)\n    return path',
                  getsource(energy.scan_groups).replace('checked(', 'checked_scan('),
                  *(getsource(fn) for fn in (graph.cut_class, graph.disconnect, graph.closed_shell)), fragment_fn,
                  *(getsource(fn) for fn in (closest, isotope_pairs, chemical_metadata, structures, count_support, proposal, predict))]
        call, outputs = f'predict(inputs,out,{source_pins!r},{external})', [SEAL, ORDERS]
    runtime = '\n\n'.join((header, base['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in common.items()),
                           *parts, call)) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                competition_sources=[], dataset_sources=[base['WHEEL'] + '/1'], docker_image=base['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta_raw = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(meta_raw)
    return dict(ref=f'{owner}/{slug}/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(meta_raw).hexdigest(), mounts=mounts, outputs=outputs,
                competition_submission=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--mb-queries', type=Path)
    cli.add_argument('--e180-package', type=Path)
    cli.add_argument('--prediction-ref')
    cli.add_argument('--prediction-pin')
    cli.add_argument('--snapshot', type=Path)
    cli.add_argument('--owner', choices=OWNERS, default=OWNER)
    cli.add_argument('--scope', choices=('all', 'e180121'), default='all')
    print(json.dumps(build(**vars(cli.parse_args()))))
