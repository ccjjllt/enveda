"""Compare anchored formula allocation on the full native CASMI mass window."""

import argparse
from base64 import b85encode
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import sys

import casmi2022_c34_bridge_supply as bridge
import casmi2022_c34_formula_reachability as reach
import casmi2022_v4_blind_adapter as panel
import casmi2022_v80_c34_formula_supply as supply
import native_reciprocal_fragment_likelihood as fragment
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
sys.path.insert(0, str(FRONTIER / 'formula_fiddle'))
import msbuddy_assets as assets
import msbuddy_casmi_fixed as msbuddy


SLUG = 'enveda-075-casmi2022-c34-msbuddy-formula-supply'
BLIND = f'{supply.OWNER}/{SLUG}/2'
GRADE = f'{supply.SCORE_OWNER}/{SLUG}-score/1'
ASSET_REF = f'{supply.OWNER}/{assets.SLUG}/1'
MEASURED_SLUG = 'enveda-075-casmi2022-msbuddy-measured'
MEASURED_REF = f'{supply.OWNER}/{MEASURED_SLUG}/1'
MEASURED_PARQUET = 'casmi2022_msbuddy_canonical_measured.parquet'
MEASURED_SEAL = 'casmi2022_msbuddy_canonical_measured.json'
SEAL = 'casmi2022_c34_msbuddy_formula_seal.json'
OFFERS = 'casmi2022_c34_msbuddy_formula_offers.json'
LEDGER = 'casmi2022_c34_msbuddy_formula_ledger.zlib'
RESULT = 'casmi2022_c34_msbuddy_formula_grade.json'
ARMS = ('c34_expanded', 'c34_multiple', 'msbuddy_real', 'msbuddy_offset')
OFFSET = bridge.OFFSET
POLICY = (
    'At the frozen native C34 target, enumerate all three physical catalogue stores in the original '
    'neutral ten ppm window. A neutral nonisotopic single-molecule formula enters the formula pool '
    'only if a new candidate passes the original library exclusion and official identity checks. '
    'No training, truth identity or held selection is used on the blind side. Hold the original '
    'C34 first formula and its frozen expanded structural list fixed. Compare frozen first-only '
    'offers, C34 distinct secondary formulas, and the complete supported MSBuddy v5 pool scored '
    'with measured or shifted fragments and unchanged acquisition. Respect ABSENT; fall back to '
    'C34 secondary order. Each secondary formula uses the same measured-fragment structural order '
    'in every arm. The original per-query budget is divided 15/7/3 at 25 offers, with empty secondary '
    'positions returned to the first formula. Compare separate formula coverage and structural '
    'offer coverage on the independent frozen 42, without physical-model inference or terminal edits.'
)


def viable(smiles, normalize, blocked, original, native_keys, identify):
    native = normalize(smiles)
    if not native or native in blocked or native in native_keys:
        return None
    identity = identify(smiles)
    key = identity_pin(identity) if identity is not None else None
    return key if key and key not in original else None


def catalog_groups(catalogs, history, normalize, blocked, identify):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    origin = list(map(identify, history['pc']))
    if None in origin or not isfinite(history['target']) or history['target'] <= 0:
        raise ValueError('The archived native head does not have a valid identity or target')
    original = set(map(identity_pin, origin))
    native_keys = set(history['pc_keys'])
    target = history['target']
    groups = defaultdict(list)
    seen = set()
    for _, smiles in window_rows(catalogs, target):
        if smiles in seen:
            continue
        seen.add(smiles)
        mol = Chem.MolFromSmiles(smiles)
        if (mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1
                or any(atom.GetIsotope() for atom in mol.GetAtoms())):
            continue
        mass = CalcExactMolWt(mol)
        if abs(mass - target) <= target * PPM * 1e-6:
            groups[CalcMolFormula(mol)].append(smiles)
    eligible = {formula: members for formula, members in groups.items()
                if any(viable(s, normalize, blocked, original, native_keys, identify) for s in members)}
    c34 = tuple(distinct_formulas(history['pc'], 3))
    return eligible, c34, original, native_keys, len(seen)


def full_fragment_views(scan, mid):
    size = scan['precursor_mz']
    mz = scan['ms2_mzs']
    intensity = scan['ms2_normalized_intensities']
    if (scan['adduct'] != '[M+H]+' or scan['ionization_mode'] != 'positive' or not isfinite(size)
            or size <= 0 or len(mz) != len(intensity)
            or any(not isfinite(x) or x <= 0 or not isfinite(y) or y < 0 for x, y in zip(mz, intensity, strict=True))):
        raise ValueError('Unexpected CASMI precursor or raw spectrum')
    direction = -1 if sha256(mid.encode()).digest()[0] % 2 else 1
    peaks = [(x, y) for x, y in zip(mz, intensity, strict=True) if OFFSET < x < size - OFFSET]
    if not peaks or not any(y for _, y in peaks):
        return None
    mass, strength = map(list, zip(*sorted(peaks), strict=True))
    return (mass, strength), ([x + direction * OFFSET for x in mass], strength)


def model_formulas(rows, scans, dependencies):
    from unittest.mock import patch

    import numpy as np
    from msbuddy import MetaFeature, MsbuddyConfig, Spectrum, _v2_engine as engine
    from msbuddy.load import init_db, init_ml_models
    from msbuddy.utils import SUPPORTED_ELEMENTS, _composition_to_array, read_formula

    if not hasattr(model_formulas, 'data'):
        model_formulas.data = init_ml_models(init_db(data_files=dependencies), data_files=dependencies)
    if engine._get_v2_runtime(model_formulas.data)['format_version'] != 5:
        raise ValueError('The pinned MSBuddy engine did not supply v5')
    features, backmaps = [], {}
    for mid, data in rows.items():
        scan, groups, first = scans[mid], data['groups'], data['c34'][0]
        views = full_fragment_views(scan, mid)
        if views is None:
            continue
        mapping = {}
        for formula in sorted(set(groups) | {first}):
            try:
                parsed = read_formula(formula)
            except ValueError:
                continue
            if set(parsed) - set(SUPPORTED_ELEMENTS):
                continue
            vector = tuple(_composition_to_array(parsed))
            if any(not 0 <= count <= 32767 for count in vector) or vector in mapping:
                raise ValueError('An ambiguous or overflowing formula representation entered the native pool')
            mapping[vector] = formula
        if not mapping:
            continue
        backmaps[mid] = mapping
        instrument = 'orbitrap' if scan['instrument_type'] == 'Orbitrap' else None
        energy = scan['collision_energy_ev'] if instrument else None
        for name, view in zip(ARMS[2:], views, strict=True):
            feature = MetaFeature((mid, name), scan['precursor_mz'], charge=1, adduct='[M+H]+', ms1=None,
                                  ms2=Spectrum(*view), instrument=instrument, collision_energy=energy,
                                  collision_energy_unit='ev' if energy is not None else None)
            feature.casmi_fixed_counts = np.ascontiguousarray(list(mapping), dtype=np.int16)
            features.append(feature)
    if not features:
        return {}
    maximum = max(len(formulas) for formulas in backmaps.values())
    if maximum > 10000:
        raise ValueError('The complete eligible formula slate exceeds the author engine limit')
    cfg = MsbuddyConfig(ms_instr=None, ppm=True, ms1_tol=10, ms2_tol=20, halogen=True,
                        parallel=False, max_candidates=maximum, data_files=dependencies)
    adapt = fixed_stage1(engine._stage1a_gen_and_prefilter, engine.ELEM_MASSES_F64, engine.MASS_E)
    with patch.object(engine, '_stage1a_gen_and_prefilter', adapt):
        engine.annotate_batch_v2(features, cfg, model_formulas.data)
    output = defaultdict(dict)
    for feature in features:
        mid, name = feature.identifier
        formulas = backmaps[mid]
        probabilities = {formulas[tuple(item.formula.array)]: float(item.normed_estimated_prob)
                         for item in feature.candidate_formula_list}
        if (len(probabilities) != len(formulas) or len(feature.candidate_formula_list) != len(formulas)
                or any(not isfinite(x) or not 0 <= x <= 1 for x in probabilities.values())):
            raise ValueError('The author model changed or truncated the fixed formula competition')
        absent = 1 - fsum(probabilities.values())
        if not -1e-10 <= absent <= 1:
            raise ValueError('The author model returned invalid ABSENT probability mass')
        output[mid][name] = dict(absent=max(absent, 0), formulas=probabilities)
    return output


def secondary_list(members, spectrum, normalize, blocked, original, native, identify, budget):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    graphs, density, matches = 0, Counter(), {}
    for smiles in members:
        mol = Chem.MolFromSmiles(smiles)
        graph = bridge_masses(mol, CalcExactMolWt(mol)) if mol is not None else ()
        if graph:
            graphs += 1
            peaks = match_peaks(graph, spectrum)
            density.update(peaks)
            if len(peaks) >= 2:
                matches[smiles] = peaks
    weights = {rank: log1p((graphs - count) / (1 + count)) / sqrt(rank) for rank, count in density.items()}

    def order(smiles):
        ranks = matches.get(smiles, ())
        return -fsum(weights[r] for r in ranks), -len(ranks), sha256(smiles.encode()).hexdigest()

    accepted = {}
    for smiles in sorted(members, key=order):
        key = viable(smiles, normalize, blocked, original, native, identify)
        if key:
            accepted.setdefault(key, smiles)
        if len(accepted) == budget:
            break
    return list(accepted.items())


def pack_positions(first, secondary, budget):
    primary = (15 * budget + 24) // 25
    second = min(budget - primary, (7 * budget + 24) // 25)
    widths = second, budget - primary - second
    # Each secondary is a distinct molecule formula. Retain first-formula molecules if one is unavailable.
    reserved = {key for key, _ in first}
    added = {}
    for slate, width in zip(secondary, widths):
        for key, smiles in slate:
            if width == 0:
                break
            if key not in reserved and key not in added:
                added[key] = smiles
                width -= 1
    return first[:budget - len(added)] + list(added.items())


def seal_measured_query(inputs, out, pins):
    if any(inputs.rglob(LABEL_FILE)) or any(inputs.rglob(EXPOSURE_FILE)) or any(inputs.rglob(STAGE_ROWS)):
        raise ValueError('Canonical measured-query replay must be sealed without held-side assets')
    query = out / MEASURED_PARQUET
    stock, query_sha = measured_query(inputs, query, pins)
    if query_sha != pins['measured_query'] or len(stock) != CASES or roster(stock) != ROSTER_PIN:
        raise ValueError('Canonical image did not reproduce the exact archived measured query bytes')
    receipt = dict(status='sealed', ref=MEASURED_REF, query_sha256=query_sha, query_bytes=query.stat().st_size,
                   roster_sha256=ROSTER_PIN, cases=CASES, no_labels=True, competition_submission=False,
                   archive_ref=pins['archive_ref'], join_sha256=pins['join'])
    receipt_sha = write_json(out / MEASURED_SEAL, receipt)
    print(json.dumps(dict(receipt, seal_sha256=receipt_sha), separators=(',', ':')), flush=True)


def blind(inputs, out, pins):
    from tempfile import TemporaryDirectory
    from time import monotonic

    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    started = monotonic()
    if (rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob(LABEL_FILE))
            or any(inputs.rglob(EXPOSURE_FILE)) or any(inputs.rglob(STAGE_ROWS))):
        raise ValueError('Blind selection requires the metric runtime without held-side assets')
    RDLogger.DisableLog('rdApp.*')
    old_ledger, old_candidates = old_offers(inputs, pins)
    catalogs, normalize, blocked = stores(inputs, dict(chemistry=pins['old_blind']['native_chemistry']))
    identify = identity_function()
    ledger = {mid: dict(parity=row['parity'], formulas={}, **{arm: [] for arm in ARMS})
              for mid, row in old_ledger.items()}
    counts, offered = Counter(), {}
    with TemporaryDirectory(prefix='msbuddy-casmi-formula-', dir=out) as folder:
        work = Path(folder)
        path = work / 'query.parquet'
        stock, regenerated_sha = measured_query(inputs, path, pins['old_blind'])
        witness = file_for(inputs, MEASURED_REF, MEASURED_SEAL)
        witness_raw = witness.read_bytes()
        witness_sha = sha256(witness_raw).hexdigest()
        report = json.loads(witness_raw)
        query_sha = pins['old_blind']['measured_query']
        expected = dict(status='sealed', ref=MEASURED_REF, query_sha256=query_sha,
                        roster_sha256=ROSTER_PIN, cases=CASES, no_labels=True, competition_submission=False,
                        archive_ref=pins['old_blind']['archive_ref'], join_sha256=pins['old_blind']['join'])
        if any(report.get(key) != value for key, value in expected.items()):
            raise ValueError('The frozen canonical measured-query provenance changed')
        canonical = witness.with_name(MEASURED_PARQUET)
        if canonical.stat().st_size != report['query_bytes'] or file_sha(canonical) != query_sha:
            raise ValueError('The mounted canonical measured-query bytes differ from the original archive')
        measured = pq.read_table(canonical)
        if not measured.equals(pq.read_table(path), check_metadata=True):
            raise ValueError('Local PyArrow replay changed the schema, row order or logical acquisition values')
        scans = {row['molecule_id']: row for row in measured.to_pylist()}
        if len(scans) != len(measured) or not scans.keys() == stock.keys() == ledger.keys():
            raise ValueError('The exact measured scan or archived candidate roster changed')
        dependencies = read_assets(inputs, pins['asset_ref'], pins['asset_pin'], work / 'pinned')
        ids = sorted(old_candidates)
        for start in range(0, len(ids), 6):
            batch = {}
            for mid in ids[start:start + 6]:
                groups, c34, original, native, size = catalog_groups(catalogs, stock[mid], normalize, blocked, identify)
                first = [(key, record[0]) for key, record in zip(old_ledger[mid]['expanded'], old_candidates[mid]['expanded'], strict=True)]
                identities = list(map(identify, (smiles for _, smiles in first)))
                if (not c34 or c34[0] != old_candidates[mid]['formula'] or any(key is None for key in identities)
                        or [key for key, _ in first] != list(map(identity_pin, identities))):
                    raise ValueError('The exact first-formula structural comparator changed')
                counts.update(dict(window_literals=size, selectable_formulas=len(groups)))
                batch[mid] = dict(groups=groups, c34=c34, original=original, native=native, first=first)
            evidence = model_formulas(batch, scans, dependencies)
            for mid, data in batch.items():
                first, groups, c34 = data['first'], data['groups'], data['c34']
                budget = len(first)
                frozen = [formula for formula in c34[1:] if formula in groups]
                choices = dict(c34_expanded=[], c34_multiple=frozen)
                for arm in ARMS[2:]:
                    record = evidence.get(mid, {}).get(arm, dict(absent=1, formulas={}))
                    posterior = record['formulas']
                    valid = sorted((f for f, p in posterior.items() if f != c34[0] and f in groups and p > record['absent']),
                                   key=lambda f: (-posterior[f], f))
                    choices[arm] = list(dict.fromkeys(valid + frozen))[:2]
                    counts[arm + '_modeled'] += mid in evidence
                    counts[arm + '_secondary_changed'] += choices[arm] != frozen
                spectrum, _ = spectrum_views(scans[mid], mid)
                secondary = {f: secondary_list(groups[f], spectrum, normalize, blocked, data['original'],
                                               data['native'], identify, budget)
                             for f in sorted({f for fs in choices.values() for f in fs})}
                membership = ledger[mid]
                membership['formulas'] = {arm: [c34[0], *choices[arm]] for arm in ARMS}
                offered[mid] = dict(formula_pool=len(groups), probabilities=evidence.get(mid, {}), formulas=membership['formulas'])
                for arm in ARMS:
                    slate = pack_positions(first, [secondary[f] for f in choices[arm]], budget)
                    membership[arm] = [key for key, _ in slate]
                    offered[mid][arm] = [smiles for _, smiles in slate]
                    if len(set(membership[arm])) != budget or set(membership[arm]) & data['original']:
                        raise ValueError('An allocated arm failed to preserve the frozen candidate budget')
            print(json.dumps(dict(processed=len(offered), elapsed_s=monotonic() - started, **counts)), flush=True)
    raw = json.dumps(ledger, separators=(',', ':'), allow_nan=False).encode()
    compressed = zlib.compress(raw, level=9)
    (out / LEDGER).write_bytes(compressed)
    seal = dict(status='sealed', pins=pins, policy=POLICY, no_labels=True, competition_submission=False,
                cases=len(ledger), active=len(offered), budget=sum(len(row['c34_expanded']) for row in ledger.values()),
                query_sha256=query_sha, canonical_query_seal_sha256=witness_sha, regenerated_query_sha256=regenerated_sha,
                query_logical_table_identical=True, ledger_sha256=sha256(raw).hexdigest(), compressed_sha256=sha256(compressed).hexdigest(),
                compressed_bytes=len(compressed), offers_sha256=write_json(out / OFFERS, offered), counts=dict(counts),
                elapsed_s=monotonic() - started)
    write_json(out / SEAL, seal)


def verified_ledger(seal_bytes, compressed, blind_pins):
    seal, raw = json.loads(seal_bytes), zlib.decompress(compressed)
    ledger = json.loads(raw)
    if (seal['status'] != 'sealed' or not seal['no_labels'] or seal['competition_submission'] or seal['pins'] != blind_pins
            or seal['policy'] != POLICY or seal['query_sha256'] != blind_pins['old_blind']['measured_query']
            or seal.get('query_logical_table_identical') is not True
            or sha256(raw).hexdigest() != seal['ledger_sha256'] or sha256(compressed).hexdigest() != seal['compressed_sha256']
            or len(compressed) != seal['compressed_bytes'] or roster(ledger) != ROSTER_PIN
            or (len(ledger), seal['cases'], seal['active'], seal['budget']) != (177, 177, 147, 3450)):
        raise ValueError('The exact hashed blind membership was not preserved')
    for mid, row in ledger.items():
        budget = len(row['c34_expanded'])
        formulas = row['formulas']
        if (budget > 25 or bool(budget) != bool(formulas) or (budget and row['parity'] != 'exact')
                or any(len(row[a]) != budget or len(set(row[a])) != budget for a in ARMS)
                or (formulas and (set(formulas) != set(ARMS) or len(formulas[ARMS[0]]) != 1
                                 or any(not 1 <= len(seq) == len(set(seq)) <= 3 or seq[0] != formulas[ARMS[0]][0]
                                        for seq in formulas.values())))):
            raise ValueError(f'Invalid paired allocation ledger at {mid}')
    return ledger


def grade(inputs, out, pins, seal_bytes, compressed):
    import csv
    from io import StringIO

    ledger = verified_ledger(seal_bytes, compressed, pins['blind'])
    exposure_path = file_for(inputs, pins['exposure_ref'], EXPOSURE_FILE)
    exposure = json.loads(checked(exposure_path, pins['exposure']))
    held = json.loads(checked(exposure_path.with_name(exposure['eligible_ids']['file']), pins['eligible']))
    label_path = file_for(inputs, LABEL_REF, LABEL_FILE)
    manifest = json.loads(checked(label_path.with_name(LABEL_MANIFEST), LABEL_MANIFEST_PIN))
    labels = {r['molecule_id']: r['truth_smiles'] for r in csv.DictReader(StringIO(checked(label_path, LABEL_PIN).decode()))}
    previous = json.loads(checked(file_for(inputs, PRIOR_GRADE_REF, PRIOR_RESULT), pins['prior_grade']))
    if (exposure['status'] != 'AUDITED' or exposure['blind_roster_sha256'] != ROSTER_PIN
            or exposure['eligible_ids']['sha256'] != pins['eligible'] or len(held) != 42 or set(held) != previous['rows'].keys()
            or labels.keys() != ledger.keys() or manifest['mode'] != 'labels' or not manifest['labels_exported']
            or manifest['cohort_roster_sha256'] != ROSTER_PIN or previous['status'] != 'scored'
            or previous['prediction_ref'] != PRIOR_REF or previous['prediction_seal_sha256'] != pins['blind']['prior_seal']):
        raise ValueError('Unexpected independent truth, original rank, or holdout comparator')
    compare_offers(out, seal_bytes, ledger, held, labels, previous['rows'])


def compare_offers(out, seal_bytes, ledger, held, labels, previous):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The independent grade requires the pinned metric runtime')
    RDLogger.DisableLog('rdApp.*')
    identify, rows = identity_function(), {}
    for mid in held:
        prior, proposed = previous[mid], ledger[mid]
        key = identity_pin(identify(labels[mid]))
        truth_formula = CalcMolFormula(Chem.MolFromSmiles(labels[mid]))
        budget = len(proposed['c34_expanded'])
        ranks = {arm: values.index(key) + 1 if key in values else 0 for arm in ARMS for values in (proposed[arm],)}
        formula_hit = {arm: truth_formula in proposed['formulas'].get(arm, ()) for arm in ARMS}
        if (budget, proposed['parity'], ranks['c34_expanded']) != (prior['budget'], prior['head_parity'], prior['expanded']):
            raise ValueError('The prior frozen first-formula comparator did not reproduce')
        rows[mid] = dict(budget=budget, terminal=prior['terminal_rank'], in_union=prior['previous_source_union'],
                         formula_hit=formula_hit, structural_offer=ranks)
    misses = [row for row in rows.values() if not row['terminal']]
    outside = [row for row in misses if not row['in_union']]
    if (len(misses), len(outside), sum(row['budget'] for row in rows.values()),
            sum(bool(row['budget']) for row in rows.values())) != (19, 12, 802, 36):
        raise ValueError('The independently fixed CASMI cohorts or budgets changed')
    cohorts = {}
    for name, group in (('all', list(rows.values())), ('terminal_misses', misses), ('outside_source_union', outside)):
        cohorts[name] = dict(cases=len(group), arms={arm: dict(
            correct_formula=sum(row['formula_hit'][arm] for row in group),
            offers=sum(bool(row['structural_offer'][arm]) for row in group),
            depth={d: sum(0 < row['structural_offer'][arm] <= d for row in group) for d in (5, 10, 25)},
            gained_vs_c34_multiple=sum(bool(row['structural_offer'][arm]) and not row['structural_offer']['c34_multiple']
                                        for row in group),
            lost_vs_c34_multiple=sum(bool(row['structural_offer']['c34_multiple']) and not row['structural_offer'][arm]
                                       for row in group),
        ) for arm in ARMS}, real_only_vs_offset=sum(row['structural_offer']['msbuddy_real'] > 0
                                                  and not row['structural_offer']['msbuddy_offset'] for row in group),
                             offset_only_vs_real=sum(row['structural_offer']['msbuddy_offset'] > 0
                                                  and not row['structural_offer']['msbuddy_real'] for row in group))
    write_json(out / RESULT, dict(status='scored', scope='coverage before physical scoring', competition_submission=False,
                                  prediction_ref=BLIND, prediction_seal_sha256=sha256(seal_bytes).hexdigest(),
                                  cohorts=cohorts, rows=rows))


def build(stage, output, seal=None, ledger=None, asset_seal=None):
    if stage == 'asset':
        package = assets.build(output)
        path = output / 'kernel-metadata.json'
        metadata = json.loads(path.read_bytes())
        metadata['id'] = ASSET_REF.rsplit('/', 1)[0]
        encoded = (json.dumps(metadata, indent=2) + '\n').encode()
        path.write_bytes(encoded)
        return dict(package, ref=ASSET_REF, metadata_sha256=sha256(encoded).hexdigest(), input_data=False)
    past = json.loads((REFS / '075-casmi2022-v80-c34-formula-supply-2026-11-30.json').read_bytes())
    old, previous = (past['stages'][key] for key in ('blind', 'grade'))
    artifact = json.loads((REFS / '075-msbuddy-201-assets-2026-11-29.json').read_bytes())
    frozen, grade_pins = supply.experiment_pins(old['seal']['inputs']['native_chemistry'])
    if (past['status'] != 'VERIFIED' or old['ref'] != supply.BLIND_REF or previous['ref'] != supply.SCORE_REF
            or old['seal']['inputs'] != frozen or artifact['status'] != 'VERIFIED'
            or artifact['ref'] != f'jiyujia/{assets.SLUG}/1' or artifact['result']['imported']['format_version'] != 5):
        raise ValueError('Expected the frozen C34 and official MSBuddy evidence pins')
    asset_pin = artifact['seal_sha256']
    if asset_seal is not None:
        raw_asset = asset_seal.read_bytes()
        verified = json.loads(raw_asset)
        if (verified['status'] != 'verified' or verified['input_data'] or verified['competition_submission']
                or verified['release'] != assets.RELEASE or verified['provenance'] != assets.PROVENANCE
                or verified['imported'] != artifact['result']['imported']
                or verified['files'] != artifact['result']['files']
                or verified['wheels'][assets.MSB_WHEEL]['sha256'] != assets.WHEEL_PIN):
            raise ValueError('The owner-local asset staging did not produce the same public MSBuddy payload')
        asset_pin = sha256(raw_asset).hexdigest()
    blind_pins = dict(old_blind=frozen, prior_seal=old['seal_sha256'], asset_ref=ASSET_REF, asset_pin=asset_pin)
    constants = {name: globals()[name] for name in ('POLICY', 'BLIND', 'SEAL', 'OFFERS', 'LEDGER', 'RESULT', 'OFFSET', 'ARMS',
                                                    'MEASURED_REF', 'MEASURED_PARQUET', 'MEASURED_SEAL')}
    constants.update({name: getattr(supply, name) for name in ('MIRROR', 'ARCHIVE', 'JOIN')},
                     PRIOR_REF=supply.BLIND_REF, PRIOR_SEAL=supply.SEAL, PRIOR_LEDGER=supply.LEDGER,
                     PRIOR_OFFERS=supply.OFFERS, PRIOR_GRADE_REF=supply.SCORE_REF, PRIOR_RESULT=supply.RESULT,
                     STAGE_ROWS=supply.trace.ROWS)
    constants.update({name: getattr(panel, name) for name in ('CASES', 'ROSTER_PIN', 'BLIND_SEAL', 'BLIND_FILE',
        'BLIND_PIN', 'QUERY_PIN', 'LABEL_REF', 'LABEL_FILE', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_PIN', 'EXPOSURE_FILE')})
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    identity = functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',))
    shared = (reach.checked, reach.file_for, supply.roster, supply.identity_pin, supply.write_json)
    version = 1
    if stage == 'query':
        procedures = (supply.checked_bytes, supply.measured_query, seal_measured_query)
        owner, slug = supply.OWNER, MEASURED_SLUG
        mounts = [supply.MIRROR, supply.ARCHIVE]
        datasets, outputs = [], [MEASURED_SEAL, MEASURED_PARQUET]
        entry = f'seal_measured_query(inputs,out,{frozen!r})'
    elif stage == 'blind':
        constants.update({name: getattr(reach, name) for name in ('ASSET', 'POPULARITY', 'POOL_SHA', 'PRIOR_HELPER_SHA', 'PPM')})
        constants.update({name: getattr(fragment, name) for name in ('ELEMENT_MASS', 'PROTON', 'MAX_ATOMS', 'MAX_PEAKS',
                                                                     'MIN_FRAGMENT', 'MIN_LOSS')})
        constants.update({name: getattr(assets, name) for name in ('PREFIX', 'WHEELS', 'RELEASE', 'PROVENANCE', 'VERSION',
                                                                   'ASSETS', 'MSB_WHEEL', 'WHEEL_PIN')}, ASSET_SEAL=assets.SEAL)
        procedures = (supply.checked_bytes, supply.measured_query, reach.stores, reach.file_sha, reach.window_rows,
                      reach.distinct_formulas, bridge.old_offers, fragment.closed_shell, fragment.peak_ranks, bridge.bridge_masses,
                      bridge.spectrum_views, bridge.match_peaks, assets.digest, assets.file_info, assets.install_wheels,
                      msbuddy.mounted, msbuddy.read_assets, msbuddy.fixed_stage1, viable, catalog_groups, full_fragment_views, model_formulas,
                      secondary_list, pack_positions, blind)
        owner, slug, version = supply.OWNER, SLUG, 2
        mounts = [supply.MIRROR, supply.ARCHIVE, supply.BLIND_REF, ASSET_REF, MEASURED_REF]
        datasets, outputs = [reach.ASSET, reach.POPULARITY, reach.WHEEL], [SEAL, OFFERS, LEDGER]
        entry = f'blind(inputs,out,{blind_pins!r})'
    else:
        if seal is None or ledger is None:
            raise ValueError('Grade needs the exact blind seal and hashed membership ledger')
        raw, compressed = seal.read_bytes(), ledger.read_bytes()
        manifest = json.loads(raw)
        if (manifest['status'] != 'sealed' or manifest['pins'] != blind_pins or manifest['policy'] != POLICY
                or manifest['compressed_sha256'] != sha256(compressed).hexdigest()):
            raise ValueError('The sealed exact blind ledger was changed')
        detached = {name: grade_pins[name] for name in ('exposure_ref', 'exposure', 'eligible')}
        detached.update(blind=blind_pins, prior_grade=previous['result_sha256'])
        owner, slug = supply.SCORE_OWNER, SLUG + '-score'
        mounts = [panel.LABEL_REF, grade_pins['exposure_ref'], supply.SCORE_REF]
        datasets, outputs = [reach.WHEEL], [RESULT]
        procedures = (verified_ledger, compare_offers, grade)
        entry = f'grade(inputs,out,{detached!r},b85decode({b85encode(raw)!r}),b85decode({b85encode(compressed)!r}))'
    head = ('from base64 import b85decode\nfrom bisect import bisect_left,bisect_right\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom math import fsum,isfinite,log1p,sqrt\n'
            'from pathlib import Path\nimport json,subprocess,sys,zlib\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    bootstrap = common['METRIC_BOOTSTRAP'] if stage != 'query' else ''
    runtime = '\n\n'.join((head, bootstrap, '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                           identity, *(getsource(fn) for fn in (*shared, *procedures)), entry)) + '\n'
    if len(runtime.encode()) >= 900_000:
        raise ValueError('The detached identity relay exceeds the Kaggle script budget')
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    dataset_sources=datasets, kernel_sources=mounts, docker_image=assets.IMAGE if stage == 'blind' else common['IMAGE'])
    raw_metadata = json.dumps(metadata, indent=2).encode() + b'\n'
    output.mkdir(parents=True, exist_ok=False)
    (output / 'run.py').write_text(runtime)
    (output / 'kernel-metadata.json').write_bytes(raw_metadata)
    return dict(ref=f'{owner}/{slug}/{version}', outputs=outputs, mounts=mounts, datasets=datasets, pins=blind_pins,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw_metadata).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('asset', 'query', 'blind', 'grade'))
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--seal', type=Path)
    cli.add_argument('--ledger', type=Path)
    cli.add_argument('--asset-seal', type=Path, help='Exact owner-local public model seal if it differs from its prior digest')
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
