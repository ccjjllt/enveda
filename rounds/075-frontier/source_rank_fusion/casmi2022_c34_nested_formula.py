"""Blind test of fragment-to-fragment formula support on the exact CASMI C34 slate."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_c34_formula_reachability as reach
import casmi2022_c34_msbuddy_formula_supply as measured
import casmi2022_c34_msbuddy_same_account_score as public
import casmi2022_holdout_assets as acquisition
import casmi2022_v4_blind_adapter as panel
import casmi2022_v80_c34_formula_supply as supply
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-c34-nested-formula'
BLIND = f'{supply.OWNER}/{SLUG}/1'
SEAL = 'casmi2022_c34_nested_formula_seal.json'
ORDERS = 'casmi2022_c34_nested_formula_orders.json'
RESULT = 'casmi2022_c34_nested_formula_score.json'
ARMS = ('original', 'one_hop', 'nested', 'nested_offset')
ELEMENTS = dict(C=12.0, H=1.00782503223, N=14.00307400443, O=15.99491461957,
                S=31.9720711744, P=30.97376199842)
PROTON, OFFSET, MAX_COMBINATIONS = 1.007276466621, .035, 250_000
POLICY = (
    'Use all distinct neutral formulas represented by the exact archived C34 PubChem slate. '
    'Fix the original first formula and select at most one alternate per arm. For protonated '
    'CHONSP candidates independently match the same strongest thirty measured peaks against '
    'bounded elemental subcompositions. Give support only to uniquely assigned fragment '
    'formulas. Compare one-hop count, nested fragment-pair support, and nested support after '
    'a fixed signed 35 mDa peak shift. Keep C34 order for ties. Retain C34 alternate in every '
    'arm if a formula is unsupported. This is a formula coverage experiment without new '
    'structural candidates or spectral predictor calls. Inspired by Lynn, doi:10.1007/s11306-025-02379-0.'
)


def counts(formula):
    pieces = re.findall(r'([A-Z][a-z]?)(\d*)', formula)
    if (not pieces or ''.join(a + n for a, n in pieces) != formula
            or any(a not in ELEMENTS for a, _ in pieces)
            or len(set(a for a, _ in pieces)) != len(pieces)):
        return None
    atoms = {a: int(n or '1') for a, n in pieces}
    return tuple(atoms.get(a, 0) for a in ELEMENTS)


def compositions(parent):
    import numpy as np

    groups = [[], []]
    sizes = [1, 1]
    for index in sorted(range(len(parent)), key=parent.__getitem__, reverse=True):
        group = 0 if sizes[0] <= sizes[1] else 1
        groups[group].append(index)
        sizes[group] *= parent[index] + 1
    if max(sizes) > MAX_COMBINATIONS:
        return None
    masses = np.array(tuple(ELEMENTS.values()))
    left, right = (np.asarray(list(np.ndindex(*(parent[i] + 1 for i in group))), dtype=np.int16)
                   for group in groups)
    left_mass = left @ masses[groups[0]]
    right_mass = right @ masses[groups[1]]
    order = np.argsort(right_mass, kind='stable')
    return groups, left, left_mass, right[order], right_mass[order]


def fragment_support(mapping, peaks):
    import numpy as np

    groups, left, left_mass, right, right_mass = mapping
    unique = []
    for peak, tolerance in peaks:
        first = np.searchsorted(right_mass, peak - left_mass - tolerance, side='left')
        last = np.searchsorted(right_mass, peak - left_mass + tolerance, side='right')
        width = last - first
        if int(width.sum()) != 1:
            continue
        i = int(np.flatnonzero(width)[0])
        composition = np.empty(len(ELEMENTS), dtype=np.int16)
        composition[groups[0]] = left[i]
        composition[groups[1]] = right[first[i]]
        unique.append(composition)
    edges = sum(bool((child <= mother).all()) for i, mother in enumerate(unique) for child in unique[:i])
    return len(unique), edges


def views(scan):
    precursor = scan['precursor_mz']
    if scan['adduct'] != '[M+H]+' or scan['ionization_mode'] != 'positive' or not isfinite(precursor):
        raise ValueError('The exact CASMI protonated query contract changed')
    paired = [(x, y) for x, y in zip(scan['ms2_mzs'], scan['ms2_normalized_intensities'], strict=True)
              if isfinite(x) and isfinite(y) and PROTON + OFFSET < x < precursor - 2.0 - OFFSET and y > 0]
    if not paired:
        return (), ()
    cutoff = .005 * max(y for _, y in paired)
    selected = sorted(set(x for x, y in sorted(paired, key=lambda row: (-row[1], row[0]))[:30] if y >= cutoff))
    direction = (-1 if sha256(scan['molecule_id'].encode()).digest()[0] % 2 else 1) * OFFSET
    tolerance = [max(.0011, .000010 * x) for x in selected]
    return tuple(tuple((x - PROTON + shift, t) for x, t in zip(selected, tolerance, strict=True))
                 for shift in (0.0, direction))


def compare(history, scan):
    original = list(distinct_formulas(history['pc'], len(history['pc'])))
    stock = original[:2]
    by_arm = dict.fromkeys(ARMS, stock)
    if len(stock) < 2:
        return original, by_arm, 'no_alternate'
    parents = [counts(formula) for formula in original]
    if any(parent is None for parent in parents):
        return original, by_arm, 'unsupported_element'
    peak_real, peak_shift = views(scan)
    if len(peak_real) < 2:
        return original, by_arm, 'insufficient_peaks'
    real, shifted = {}, {}
    for formula, parent in zip(original, parents, strict=True):
        mapping = compositions(parent)
        if mapping is None:
            return original, by_arm, 'composition_cap'
        real[formula] = fragment_support(mapping, peak_real)
        shifted[formula] = fragment_support(mapping, peak_shift)
    alternates = original[1:]
    for arm, evidence, priority in (('one_hop', real, (0,)), ('nested', real, (1, 0)),
                                    ('nested_offset', shifted, (1, 0))):
        alternate = max(alternates, key=lambda formula: tuple(evidence[formula][i] for i in priority))
        if evidence[alternate][priority[0]] > 0:
            by_arm[arm] = [stock[0], alternate]
    return original, by_arm, 'compared'


def blind(inputs, out, pins):
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    if (rdBase.rdkitVersion != '2026.03.3'
            or any(any(inputs.rglob(name)) for name in (LABEL_FILE, EXPOSURE_FILE, STAGE_ROWS, ARCHIVE_NAME))):
        raise ValueError('The competition formula runtime and a label-free mount are required')
    RDLogger.DisableLog('rdApp.*')
    measured_pin = pins['measured']
    path = file_for(inputs, measured_pin['ref'], MEASURED_SEAL)
    witness = json.loads(checked(path, measured_pin['seal_sha256']))
    if witness != {k: v for k, v in measured_pin.items() if k != 'seal_sha256'}:
        raise ValueError('The canonical measured CASMI bridge changed')
    rows = pq.read_table(io.BytesIO(checked(path.with_name(MEASURED_PARQUET), measured_pin['query_sha256']))).to_pylist()
    scans = {row['molecule_id']: row for row in rows}
    archive = file_for(inputs, pins['archive_ref'], BLIND_SEAL)
    seal = json.loads(checked(archive, pins['archive_seal']))
    c34 = json.loads(checked(archive.with_name('pc_lists.json'), pins['pc']))
    if ((seal['status'], seal['no_labels'], seal['roster_sha256'], seal['query_sha256']) !=
            ('sealed', True, ROSTER_PIN, measured_pin['query_sha256'])
            or len(rows) != len(scans) or len(scans) != CASES or scans.keys() != c34.keys()
            or roster(scans) != ROSTER_PIN):
        raise ValueError('The exact measured scans and C34 candidate order no longer agree')
    results, reasons, changes = {}, Counter(), Counter()
    for mid, scan in sorted(scans.items()):
        original, offers, reason = compare(c34[mid], scan)
        if any(len(row) != len(original[:2]) or row[:1] != original[:1] or set(row) - set(original)
               for row in offers.values()):
            raise ValueError('An arm changed the frozen formula budget or primary formula')
        results[mid] = dict(c34=original, offers=offers, reason=reason)
        reasons[reason] += 1
        changes.update(arm for arm in ARMS if offers[arm] != offers['original'])
    order_pin = write_json(out / ORDERS, results)
    report = dict(status='sealed', cases=CASES, scope=POLICY, query_sha256=measured_pin['query_sha256'],
                  archive_sha256=pins['archive_seal'], c34_sha256=pins['pc'], orders_sha256=order_pin,
                  reasons=dict(reasons), changes=dict(changes), no_labels=True, competition_submission=False)
    print(json.dumps(dict(report, seal_sha256=write_json(out / SEAL, report))), flush=True)


def grade(inputs, out, pins, blind_pin):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The original competition metric runtime differs')
    RDLogger.DisableLog('rdApp.*')
    path = file_for(inputs, BLIND, SEAL)
    seal = json.loads(checked(path, blind_pin))
    orders = json.loads(checked(path.with_name(ORDERS), seal['orders_sha256']))
    if ((seal['status'], seal['cases'], seal['scope'], seal['c34_sha256'], seal['no_labels']) !=
            ('sealed', CASES, POLICY, pins['pc'], True) or len(orders) != CASES or roster(orders) != ROSTER_PIN):
        raise ValueError('The independently frozen blind prediction changed')
    exposure = file_for(inputs, pins['exposure_ref'], EXPOSURE_FILE)
    audit = json.loads(checked(exposure, pins['exposure']))
    held = json.loads(checked(exposure.with_name(audit['eligible_ids']['file']), pins['eligible']))
    if (audit['status'] != 'AUDITED' or audit['blind_roster_sha256'] != ROSTER_PIN
            or audit['eligible_ids']['sha256'] != pins['eligible'] or len(set(held)) != 42 or len(held) != 42):
        raise ValueError('The exact fixed evaluation cohort changed')
    labels = reproduce_labels(inputs, pins['public_release'])
    archived = file_for(inputs, pins['archive_ref'], BLIND_SEAL)
    checked(archived, pins['archive_seal'])
    source = json.loads(checked(archived.with_name('pc_lists.json'), pins['pc']))
    output = checked(archived.with_name('casmi2022_v4.csv'), pins['terminal']).decode()
    terminal = {row['molecule_id']: row['smiles'].split(';') for row in csv.DictReader(io.StringIO(output))}
    if not (source.keys() == terminal.keys() == labels.keys() == orders.keys()) or not set(held) <= labels.keys():
        raise ValueError('The stock candidates and independently reproduced truth rosters differ')
    identify, rows = identity_function(), []
    for mid in held:
        reference, record = labels[mid], orders[mid]
        atom_graph = Chem.MolFromSmiles(reference)
        truth = identify(reference)
        original = list(distinct_formulas(source[mid]['pc'], len(source[mid]['pc'])))
        if atom_graph is None or truth is None or record['c34'] != original or record['offers']['original'] != original[:2]:
            raise ValueError('The original C34 formula list or truth identity did not reproduce')
        formula = CalcMolFormula(atom_graph)
        matched = any(identify(smiles) == truth for smiles in terminal[mid])
        found = {arm: formula in record['offers'][arm] for arm in ARMS}
        rows.append(dict(matched=matched, eligible=record['reason'] == 'compared', primary=formula in original[:1],
                         available=formula in original, found=found, reason=record['reason']))
    if sum(not row['matched'] for row in rows) != 19:
        raise ValueError('The exact measured terminal miss count did not reproduce')

    def summarize(group):
        return dict(cases=len(group), original_primary=sum(row['primary'] for row in group),
                    available=sum(row['available'] for row in group), reasons=dict(Counter(row['reason'] for row in group)),
                    arms={arm: dict(hits=sum(row['found'][arm] for row in group),
                                    gains=sum(row['found'][arm] and not row['found']['original'] for row in group),
                                    losses=sum(row['found']['original'] and not row['found'][arm] for row in group))
                          for arm in ARMS})

    groups = dict(all=rows, compared=[r for r in rows if r['eligible']], terminal_misses=[r for r in rows if not r['matched']])
    report = dict(status='scored', blind_seal_sha256=blind_pin, comparisons={name: summarize(rows) for name, rows in groups.items()},
                  scope=POLICY, no_individual_rows=True, competition_submission=False)
    print(json.dumps(dict(report, result_sha256=write_json(out / RESULT, report))), flush=True)


def build(stage, out, blind_pin=None):
    prior = json.loads((REFS / '075-casmi2022-v80-c34-formula-supply-2026-11-30.json').read_bytes())
    canonical = json.loads((REFS / '075-casmi2022-c34-msbuddy-formula-supply-2026-11-30.json').read_bytes())['stages']['canonical_query']
    freeze = prior['stages']['blind']['seal']['inputs']
    expected, evaluation = supply.experiment_pins(freeze['native_chemistry'])
    witness = canonical['seal']
    if (prior['status'] != 'VERIFIED' or freeze != expected or canonical['status'] != 'VERIFIED'
            or (witness['ref'], witness['query_sha256'], witness['archive_ref']) !=
               (measured.MEASURED_REF, freeze['measured_query'], freeze['archive_ref'])):
        raise ValueError('No exact verified C34 order and measured spectrum input')
    pins = {name: freeze[name] for name in ('archive_ref', 'archive_seal', 'pc', 'terminal')}
    values = {name: globals()[name] for name in ('BLIND', 'SEAL', 'ORDERS', 'RESULT', 'POLICY', 'ARMS',
                                                 'ELEMENTS', 'PROTON', 'OFFSET', 'MAX_COMBINATIONS')}
    values.update({name: getattr(panel, name) for name in ('CASES', 'ROSTER_PIN', 'BLIND_SEAL', 'LABEL_FILE', 'EXPOSURE_FILE')})
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    header = ('import csv,io,json,re,subprocess,sys\nfrom collections import Counter\nfrom hashlib import sha256\n'
              'from functools import lru_cache\nfrom math import isfinite\nfrom pathlib import Path\n'
              'from tempfile import TemporaryDirectory\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    parts = [getsource(fn) for fn in (reach.checked, reach.file_for, reach.distinct_formulas, supply.roster, supply.write_json)]
    mounts = [pins['archive_ref']]
    prefix = ''
    if stage == 'blind':
        pins.update(measured=witness)
        values.update(MEASURED_SEAL=measured.MEASURED_SEAL, MEASURED_PARQUET=measured.MEASURED_PARQUET,
                      STAGE_ROWS=supply.trace.ROWS, ARCHIVE_NAME=acquisition.ARCHIVE_NAME)
        parts.extend(getsource(fn) for fn in (counts, compositions, fragment_support, views, compare, blind))
        mounts.append(witness['ref'])
        slug, outputs, entry = SLUG, [SEAL, ORDERS], f'blind(inputs,out,{pins!r})'
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Provide the observed SHA-256 of the immutable blind seal')
        raw = json.loads((REFS / '075-casmi2022-holdout-assets-2026-11-29.json').read_bytes())
        release = raw['verified_assets']['blind']['manifest']['archive']
        asset = json.loads((REFS / '075-casmi2022-msbuddy-public-grade-asset-2026-11-30.json').read_bytes())
        if raw['status'] != 'VERIFIED' or asset['status'] != 'VERIFIED' or asset['expected_archive'] != release:
            raise ValueError('The detached official external CASMI source is unverified')
        pins.update({name: evaluation[name] for name in ('exposure_ref', 'exposure', 'eligible')}, public_release=release)
        values.update({name: getattr(panel, name) for name in ('BLIND_FILE', 'BLIND_PIN', 'QUERY_PIN', 'LABEL_MANIFEST',
                                                              'LABEL_PIN', 'LABEL_MANIFEST_PIN')},
                      MIRROR=supply.MIRROR, PUBLIC_REF=public.PUBLIC_REF, PUBLIC_SEAL=public.PUBLIC_SEAL)
        prefix = Path(acquisition.__file__).read_text().split('\ndef package(destination):', 1)[0] + '\npublic_roster=roster'
        parts.append(functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)))
        parts.extend(getsource(fn) for fn in (public.acquisition_key, public.reproduce_labels, grade))
        mounts.extend((BLIND, supply.MIRROR, public.PUBLIC_REF, pins['exposure_ref']))
        slug, outputs, entry = SLUG + '-score', [RESULT], f'grade(inputs,out,{pins!r},{blind_pin!r})'
    runtime = '\n\n'.join((prefix, header, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{name}={value!r}' for name, value in values.items()), *parts, entry)) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{supply.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, metadata, runtime.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
