"""Test a bridge-fragment supplement to the fixed CASMI C34 first-formula offers."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import casmi2022_c34_formula_reachability as reach
import casmi2022_v4_blind_adapter as panel
import casmi2022_v80_c34_formula_supply as supply
import native_reciprocal_fragment_likelihood as fragment
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-c34-bridge-supply'
BLIND = f'{supply.OWNER}/{SLUG}/1'
GRADE = f'{supply.SCORE_OWNER}/{SLUG}-score/1'
SEAL = 'casmi2022_c34_bridge_supply_seal.json'
OFFERS = 'casmi2022_c34_bridge_supply_offers.json'
LEDGER = 'casmi2022_c34_bridge_supply_ledger.zlib'
RESULT = 'casmi2022_c34_bridge_supply_grade.json'
OFFSET = .137
ARMS = ('c34_expanded', 'bridge_real', 'bridge_offset')
POLICY = (
    'Preserve the exact measured CASMI177 query bytes and the frozen v80 C34 first-formula expanded '
    'offers, active roster and per-query budgets. Search the original three PubChem stores and neutral '
    '10 ppm window for the same first formula. Weight supported measured peaks by strength rank and '
    'their scarcity among first-formula catalog structures. At least two distinct peaks must match '
    'closed-shell bridge fragments to replace frozen offers. Shift the same peaks by deterministic '
    'signed 0.137 Da as a control, preserving ranks and evaluating the same candidate graphs. Apply '
    'the original normalized main-library and C34 exclusions and official identity dedup. Grade the '
    'sealed memberships separately on the same 42 held structures. No model inference or terminal reranking.'
)


def bridge_masses(mol, neutral_mass):
    from rdkit import Chem

    if mol.GetNumAtoms() > MAX_ATOMS or len(Chem.GetMolFrags(mol)) != 1:
        return ()
    atoms = []
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if (atom.GetFormalCharge() or atom.GetIsotope() or atom.GetNumRadicalElectrons()
                or symbol == 'H' or symbol not in ELEMENT_MASS):
            return ()
        atoms.append(Counter({symbol: 1, 'H': atom.GetTotalNumHs()}))
    if not atoms:
        return ()
    adjacency = [[] for _ in atoms]
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bridge = not bond.IsInRing()
        adjacency[i].append((j, bridge))
        adjacency[j].append((i, bridge))
    parents = {0: (-1, False)}
    stack, order = [0], []
    while stack:
        i = stack.pop()
        order.append(i)
        for j, bridge in adjacency[i]:
            if j not in parents:
                parents[j] = (i, bridge)
                stack.append(j)
    total = sum(atoms, Counter())
    candidates = set()
    for i in reversed(order[1:]):
        parent, bridge = parents[i]
        part = atoms[i]
        atoms[parent].update(part)
        if not bridge:
            continue
        for side in (part, total - part):
            if not side['C']:
                continue
            base_h = side['H']
            side = side.copy()
            for shift in (-1, 1):
                side['H'] = base_h + shift
                if not 0 <= side['H'] <= total['H'] or not closed_shell(side) or not closed_shell(total - side):
                    continue
                mz = fsum(ELEMENT_MASS[element] * count for element, count in side.items()) + PROTON
                if mz >= MIN_FRAGMENT and neutral_mass + PROTON - mz >= MIN_LOSS:
                    candidates.add(round(mz, 6))
    return tuple(sorted(candidates))


def spectrum_views(scan, mid):
    precursor = scan['precursor_mz']
    if not isfinite(precursor) or precursor <= 0:
        raise ValueError('Invalid measured precursor in the frozen query')
    masses, ranks = peak_ranks(scan, precursor)
    direction = -1 if sha256(mid.encode()).digest()[0] % 2 else 1
    peaks = [(mz, ranks[mz]) for mz in masses if MIN_FRAGMENT + OFFSET <= mz <= precursor - MIN_LOSS - OFFSET]
    moved = [(mz + direction * OFFSET, rank) for mz, rank in peaks]
    return ((tuple(mz for mz, _ in peaks), tuple(rank for _, rank in peaks)),
            (tuple(mz for mz, _ in moved), tuple(rank for _, rank in moved)))


def match_peaks(graph, spectrum):
    masses, ranks = spectrum
    contenders = []
    for index, expected in enumerate(graph):
        tolerance = min(.015, max(.003, expected * 20e-6))
        lo, hi = bisect_left(masses, expected - tolerance), bisect_right(masses, expected + tolerance)
        for hit in range(lo, hi):
            contenders.append((abs(masses[hit] - expected) / tolerance, ranks[hit], index))
    peak_ids, fragment_ids = set(), set()
    for _, rank, index in sorted(contenders):
        if rank not in peak_ids and index not in fragment_ids:
            peak_ids.add(rank)
            fragment_ids.add(index)
    return tuple(sorted(peak_ids))


def proposals(catalogs, target, formula, scan, mid):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    spectra = spectrum_views(scan, mid)
    density = [Counter(), Counter()]
    signals = [[], []]
    unique, same_formula, graphs, window = set(), 0, 0, 0
    for _, smiles in window_rows(catalogs, target):
        window += 1
        if smiles in unique:
            continue
        unique.add(smiles)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or CalcMolFormula(mol) != formula:
            continue
        mass = CalcExactMolWt(mol)
        if abs(mass - target) > target * PPM * 1e-6:
            continue
        same_formula += 1
        graph = bridge_masses(mol, mass)
        if not graph:
            continue
        graphs += 1
        for counts, matches, spectrum in zip(density, signals, spectra, strict=True):
            peaks = match_peaks(graph, spectrum)
            counts.update(peaks)
            if len(peaks) >= 2:
                matches.append((smiles, peaks))

    weights = [{rank: log1p((graphs - count) / (1 + count)) / sqrt(rank)
                for rank, count in arm.items()} for arm in density]
    ranked = []
    for arm, rarity in zip(signals, weights, strict=True):
        values = [(smiles, fsum(rarity[rank] for rank in peaks), len(peaks)) for smiles, peaks in arm]
        ranked.append(sorted((item for item in values if item[1] > 0),
                             key=lambda item: (-item[1], -item[2], item[0])))
    return ranked, dict(window=window, unique_literals=len(unique), same_formula=same_formula, graphs=graphs,
                        spectra_peaks=len(spectra[0][0]), real_supported=len(ranked[0]), offset_supported=len(ranked[1]))


def select(ranked, prior, prior_keys, identify, normalize, blocked, original_keys, native_keys):
    accepted, keys, seen = [], [], set(original_keys)
    for smiles, score, peaks in ranked:
        native = normalize(smiles)
        identity = identify(smiles) if native and native not in blocked and native not in native_keys else None
        key = None if identity is None else identity_pin(identity)
        if key is None or key in seen:
            continue
        accepted.append(dict(smiles=smiles, fragment_score=score, peaks=peaks))
        keys.append(key)
        seen.add(key)
        if len(keys) == len(prior_keys):
            break
    for smiles, key in zip(prior, prior_keys, strict=True):
        if len(keys) == len(prior_keys):
            break
        if key not in seen:
            accepted.append(dict(smiles=smiles, fragment_score=None, peaks=None))
            keys.append(key)
            seen.add(key)
    if len(keys) != len(prior_keys):
        raise ValueError('The frozen per-query offer budget could not be preserved')
    return accepted, keys


def old_offers(inputs, pins):
    path = file_for(inputs, PRIOR_REF, PRIOR_SEAL)
    seal = json.loads(checked(path, pins['prior_seal']))
    compressed = checked(path.with_name(PRIOR_LEDGER), seal['compressed_ledger_sha256'])
    ledger_bytes = zlib.decompress(compressed)
    ledger = json.loads(ledger_bytes)
    offers = json.loads(checked(path.with_name(PRIOR_OFFERS), seal['offers_sha256']))
    if (seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['inputs'] != pins['old_blind']
            or seal['measured_query_bytes_identical'] is not True or len(compressed) != seal['compressed_ledger_bytes']
            or sha256(ledger_bytes).hexdigest() != seal['ledger_sha256'] or len(ledger) != CASES
            or roster(ledger) != ROSTER_PIN or set(offers) != {mid for mid, r in ledger.items() if r['expanded']}
            or (len(offers), sum(len(r['expanded']) for r in ledger.values()),
                sum(r['parity'] == 'exact' for r in ledger.values())) != (147, 3450, 168)):
        raise ValueError('The exact frozen first-formula expanded comparator changed')
    return ledger, offers


def blind(inputs, out, pins):
    from tempfile import TemporaryDirectory
    from time import monotonic

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    started = monotonic()
    if (rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob(LABEL_FILE))
            or any(inputs.rglob(EXPOSURE_FILE)) or any(inputs.rglob(STAGE_ROWS))):
        raise ValueError('Blind proposal generation requires the pinned runtime without any held assets')
    RDLogger.DisableLog('rdApp.*')
    old_ledger, old_candidates = old_offers(inputs, pins)
    with TemporaryDirectory(prefix='casmi-bridge-', dir=out) as temp:
        query = Path(temp) / 'test.parquet'
        stock, query_sha = measured_query(inputs, query, pins['old_blind'])
        scans = {r['molecule_id']: r for r in pq.read_table(query).to_pylist()}
    if query_sha != pins['old_blind']['measured_query'] or scans.keys() != stock.keys() or scans.keys() != old_ledger.keys():
        raise ValueError('The exact anonymous measured query did not reproduce')
    catalogs, normalize, blocked = stores(inputs, dict(chemistry=pins['old_blind']['native_chemistry']))
    identify = identity_function()
    results, new_ledger, counts = {}, {}, Counter()
    for mid, previous in sorted(old_ledger.items()):
        old = previous['expanded']
        membership = new_ledger[mid] = dict(parity=previous['parity'], **{arm: [] for arm in ARMS})
        if not old:
            continue
        candidates = old_candidates[mid]
        history = stock[mid]
        top = Chem.MolFromSmiles(history['pc'][0])
        orig = list(map(identify, history['pc']))
        fallback = [row[0] for row in candidates['expanded']]
        fallback_ids = list(map(identify, fallback))
        if (previous['parity'] != 'exact' or not 1 <= len(old) <= 25 or len(set(old)) != len(old)
                or top is None or CalcMolFormula(top) != candidates['formula'] or None in orig
                or None in fallback_ids or old != list(map(identity_pin, fallback_ids)) or set(orig) & set(fallback_ids)
                or len(history['pc']) != len(history['pc_keys']) or not isfinite(history['target']) or history['target'] <= 0):
            raise ValueError('Frozen C34 formula, eligibility, identity order or budget differs')
        ranking, stats = proposals(catalogs, history['target'], candidates['formula'], scans[mid], mid)
        chosen = dict(formula=candidates['formula'], target=history['target'], **stats)
        membership['c34_expanded'] = old
        chosen['c34_expanded'] = fallback
        original_keys, native_keys = set(map(identity_pin, orig)), set(history['pc_keys'])
        for arm, options in zip(ARMS[1:], ranking, strict=True):
            chosen[arm], membership[arm] = select(options, fallback, old, identify, normalize, blocked,
                                                   original_keys, native_keys)
            counts[arm + '_new'] += len(set(membership[arm]) - set(old))
        counts.update(stats)
        results[mid] = chosen
        if len(results) % 12 == 0:
            print(json.dumps(dict(active=len(results), elapsed_s=monotonic() - started, **counts)), flush=True)
    raw = json.dumps(new_ledger, separators=(',', ':'), allow_nan=False).encode()
    compressed = zlib.compress(raw, level=9)
    (out / LEDGER).write_bytes(compressed)
    record = dict(status='sealed', no_labels=True, competition_submission=False, policy=POLICY, pins=pins,
                  cases=CASES, active=len(results), exact_heads=sum(r['parity'] == 'exact' for r in new_ledger.values()),
                  budget=sum(len(r['c34_expanded']) for r in new_ledger.values()), query_sha256=query_sha,
                  ledger_sha256=sha256(raw).hexdigest(), compressed_sha256=sha256(compressed).hexdigest(),
                  compressed_bytes=len(compressed), offers_sha256=write_json(out / OFFERS, results), counts=dict(counts),
                  new_model_requests=0, elapsed_s=monotonic() - started)
    write_json(out / SEAL, record)
    print(json.dumps(record), flush=True)


def grade(inputs, out, pins, seal_bytes, compressed):
    import csv
    from io import StringIO

    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The frozen competition identity requires the pinned runtime')
    RDLogger.DisableLog('rdApp.*')
    seal = json.loads(seal_bytes)
    raw = zlib.decompress(compressed)
    ledger = json.loads(raw)
    if (seal['pins'] != pins['blind'] or seal['status'] != 'sealed' or seal['policy'] != POLICY
            or seal['no_labels'] is not True or seal['competition_submission'] is not False or seal['new_model_requests']
            or seal['query_sha256'] != pins['blind']['old_blind']['measured_query'] or seal['cases'] != len(ledger)
            or sha256(compressed).hexdigest() != seal['compressed_sha256']
            or sha256(raw).hexdigest() != seal['ledger_sha256'] or len(compressed) != seal['compressed_bytes']
            or roster(ledger) != ROSTER_PIN or (len(ledger), seal['active'], seal['budget'], seal['exact_heads']) != (177, 147, 3450, 168)):
        raise ValueError('The relayed blind bridge artifact does not match the frozen cohort and budget')
    for item in ledger.values():
        budget = len(item['c34_expanded'])
        if (budget > 25 or (budget and item['parity'] != 'exact') or set(item) != {'parity', *ARMS}
                or any(len(item[arm]) != budget or len(set(item[arm])) != budget
                       or any(len(key) != 64 or any(c not in '0123456789abcdef' for c in key) for key in item[arm])
                       for arm in ARMS)):
            raise ValueError('An anonymous row violates the paired budget or identity contract')

    exposure_path = file_for(inputs, pins['exposure_ref'], EXPOSURE_FILE)
    exposure = json.loads(checked(exposure_path, pins['exposure']))
    held = json.loads(checked(exposure_path.with_name(exposure['eligible_ids']['file']), pins['eligible']))
    label_path = file_for(inputs, LABEL_REF, LABEL_FILE)
    manifest = json.loads(checked(label_path.with_name(LABEL_MANIFEST), LABEL_MANIFEST_PIN))
    labels = {r['molecule_id']: r['truth_smiles'] for r in csv.DictReader(StringIO(checked(label_path, LABEL_PIN).decode()))}
    previous_path = file_for(inputs, PRIOR_GRADE_REF, PRIOR_RESULT)
    previous = json.loads(checked(previous_path, pins['prior_grade']))
    terminal_path = file_for(inputs, ARCHIVE, 'casmi2022_v4.csv')
    terminal = {r['molecule_id']: r['smiles'].split(';') for r in csv.DictReader(StringIO(
        checked(terminal_path, pins['blind']['old_blind']['terminal']).decode()))}
    c34 = json.loads(checked(terminal_path.with_name('pc_lists.json'), pins['blind']['old_blind']['pc']))
    if (exposure['status'] != 'AUDITED' or exposure['blind_roster_sha256'] != ROSTER_PIN
            or exposure['eligible_ids']['sha256'] != pins['eligible'] or len(held) != 42 or len(set(held)) != 42
            or set(held) != previous['rows'].keys() or not set(held) <= labels.keys()
            or not labels.keys() == terminal.keys() == c34.keys() == ledger.keys()
            or manifest['mode'] != 'labels' or manifest['labels_exported'] is not True
            or manifest['cohort_roster_sha256'] != ROSTER_PIN or previous['status'] != 'scored'
            or previous['prediction_ref'] != PRIOR_REF or previous['prediction_seal_sha256'] != pins['blind']['prior_seal']):
        raise ValueError('The exact prior detached comparator and independent truth cohort are required')

    identify = identity_function()
    rows = {}
    for mid in held:
        identity = identify(labels[mid])
        if identity is None:
            raise ValueError('The exact independent truth structure could not be normalized')
        frozen, proposed = previous['rows'][mid], ledger[mid]
        ranks = [next((i for i, smiles in enumerate(slate, 1) if identify(smiles) == identity), 0)
                 for slate in (c34[mid]['pc'], terminal[mid])]
        key = identity_pin(identity)
        results = {arm: next((i for i, candidate in enumerate(proposed[arm], 1) if candidate == key), 0) for arm in ARMS}
        budget = len(proposed['c34_expanded'])
        if ((ranks[0], ranks[1], budget, proposed['parity'], results['c34_expanded'])
                != tuple(frozen[k] for k in ('c34_rank', 'terminal_rank', 'budget', 'head_parity', 'expanded'))):
            raise ValueError('The fixed original C34, terminal and expanded offer ranks did not reproduce')
        rows[mid] = dict(c34_rank=ranks[0], terminal_rank=ranks[1], budget=budget, head_parity=proposed['parity'],
                         in_source_union=frozen['previous_source_union'], **results)
    terminal_misses = [row for row in rows.values() if not row['terminal_rank']]
    outside_union = [row for row in terminal_misses if not row['in_source_union']]
    active = sum(row['budget'] > 0 for row in rows.values())
    budget = sum(row['budget'] for row in rows.values())
    if (len(terminal_misses), len(outside_union), active, budget) != (19, 12, 36, 802):
        raise ValueError('The held primary cohorts, real comparator and request budget changed')

    cohorts = {}
    for name, cohort in (('all', rows.values()), ('terminal_misses', terminal_misses), ('outside_source_union', outside_union)):
        cohorts[name] = dict(cases=len(cohort), arms={arm: dict(
            offers=sum(row[arm] > 0 for row in cohort),
            at_depth={limit: sum(0 < row[arm] <= limit for row in cohort) for limit in (1, 5, 10, 25)},
            gained_vs_expanded=sum(row[arm] > 0 and not row['c34_expanded'] for row in cohort),
            lost_vs_expanded=sum(row['c34_expanded'] > 0 and not row[arm] for row in cohort),
        ) for arm in ARMS}, real_only_vs_offset=sum(row['bridge_real'] > 0 and not row['bridge_offset'] for row in cohort),
            offset_only_vs_real=sum(row['bridge_offset'] > 0 and not row['bridge_real'] for row in cohort))
    report = dict(status='scored', no_new_model_requests=True, competition_submission=False, coverage_only=True,
                  cases=len(rows), active=active, budget=budget, cohorts=cohorts, rows=rows,
                  prediction_ref=BLIND, prediction_seal_sha256=sha256(seal_bytes).hexdigest(), prior_grade_ref=PRIOR_GRADE_REF)
    write_json(out / RESULT, report)
    print(json.dumps(cohorts), flush=True)


def build(stage, output, seal=None, ledger=None):
    receipt = json.loads((REFS / '075-casmi2022-v80-c34-formula-supply-2026-11-30.json').read_bytes())
    old = receipt['stages']['blind']
    previous = receipt['stages']['grade']
    old_blind, grade_pins = supply.experiment_pins(old['seal']['inputs']['native_chemistry'])
    if (receipt['status'] != 'VERIFIED' or old['ref'] != supply.BLIND_REF or previous['ref'] != supply.SCORE_REF
            or old['seal']['inputs'] != old_blind or old['seal']['equal_budget'] != 3450
            or previous['result']['equal_budget'] != 802 or previous['result']['arm_hits']['expanded']['all']):
        raise ValueError('A complete verified first-formula negative baseline is required')
    blind_pins = dict(old_blind=old_blind, prior_seal=old['seal_sha256'])
    constants = {name: globals()[name] for name in ('POLICY', 'BLIND', 'SEAL', 'OFFERS', 'LEDGER', 'RESULT', 'OFFSET', 'ARMS')}
    constants.update({name: getattr(supply, name) for name in ('MIRROR', 'ARCHIVE', 'JOIN')},
                     PRIOR_REF=supply.BLIND_REF, PRIOR_SEAL=supply.SEAL, PRIOR_LEDGER=supply.LEDGER,
                     PRIOR_OFFERS=supply.OFFERS, PRIOR_GRADE_REF=supply.SCORE_REF, PRIOR_RESULT=supply.RESULT,
                     STAGE_ROWS=supply.trace.ROWS)
    constants.update({name: getattr(panel, name) for name in ('CASES', 'ROSTER_PIN', 'BLIND_SEAL', 'BLIND_FILE',
        'BLIND_PIN', 'QUERY_PIN', 'LABEL_REF', 'LABEL_FILE', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_PIN', 'EXPOSURE_FILE')})
    helper = functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',))
    common_helpers = (reach.checked, reach.file_for, supply.roster, supply.identity_pin, supply.write_json)
    if stage == 'blind':
        constants.update({name: getattr(reach, name) for name in ('ASSET', 'POPULARITY', 'POOL_SHA', 'PRIOR_HELPER_SHA', 'PPM')})
        constants.update({name: getattr(fragment, name) for name in ('ELEMENT_MASS', 'PROTON', 'MAX_ATOMS', 'MAX_PEAKS',
                                                                     'MIN_FRAGMENT', 'MIN_LOSS')})
        procedures = (supply.checked_bytes, supply.measured_query, reach.stores, reach.file_sha, reach.window_rows,
                      fragment.closed_shell, fragment.peak_ranks, bridge_masses, spectrum_views, match_peaks, proposals,
                      select, old_offers, blind)
        arguments = f'blind(inputs,out,{blind_pins!r})'
        owner, slug = supply.OWNER, SLUG
        mounts = [supply.MIRROR, supply.ARCHIVE, supply.BLIND_REF]
        datasets, outputs = [reach.ASSET, reach.POPULARITY, reach.WHEEL], [SEAL, OFFERS, LEDGER]
    else:
        if seal is None or ledger is None:
            raise ValueError('Exact sealed blind membership ledger is required for the independent grade')
        seal_bytes, compressed = seal.read_bytes(), ledger.read_bytes()
        pin = json.loads(seal_bytes)
        if (pin['status'] != 'sealed' or pin['policy'] != POLICY or pin['pins'] != blind_pins
                or pin['compressed_sha256'] != sha256(compressed).hexdigest()):
            raise ValueError('The exact bridged blind seal and membership ledger must agree')
        pins = {name: grade_pins[name] for name in ('exposure_ref', 'exposure', 'eligible')}
        pins.update(blind=blind_pins, prior_grade=previous['result_sha256'])
        from base64 import b85encode

        arguments = f'grade(inputs,out,{pins!r},b85decode({b85encode(seal_bytes)!r}),b85decode({b85encode(compressed)!r}))'
        procedures = (grade,)
        owner, slug = supply.SCORE_OWNER, SLUG + '-score'
        mounts = [supply.ARCHIVE, panel.LABEL_REF, grade_pins['exposure_ref'], supply.SCORE_REF]
        datasets, outputs = [reach.WHEEL], [RESULT]
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    header = ('from base64 import b85decode\nfrom bisect import bisect_left,bisect_right\nfrom collections import Counter\n'
              'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
              'from math import fsum,isfinite,log1p,sqrt\nfrom pathlib import Path\nimport json,subprocess,sys,zlib\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    source = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()), helper,
                           *(getsource(fn) for fn in (*common_helpers, *procedures)), arguments)) + '\n'
    if len(source.encode()) >= 900_000:
        raise ValueError('The sealed blind ledger relay is larger than the Kaggle script budget')
    compile(source, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script', is_private=True,
                enable_gpu=False, enable_internet=False, competition_sources=[], dataset_sources=datasets,
                kernel_sources=mounts, docker_image=common['IMAGE'])
    raw_meta = json.dumps(meta, indent=2).encode() + b'\n'
    output.mkdir(parents=True, exist_ok=False)
    (output / 'run.py').write_text(source)
    (output / 'kernel-metadata.json').write_bytes(raw_meta)
    return dict(ref=f'{owner}/{slug}/1', mounts=mounts, dataset_sources=datasets, outputs=outputs, pins=blind_pins,
                runtime_sha256=sha256(source.encode()).hexdigest(), metadata_sha256=sha256(raw_meta).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seal', type=Path)
    parser.add_argument('--ledger', type=Path)
    print(json.dumps(build(**vars(parser.parse_args()))))
