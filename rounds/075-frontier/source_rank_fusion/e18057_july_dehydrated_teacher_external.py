"""Measure the July single-water-loss correction in the frozen E18057 C34 shortlists."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e18057_ammonium_teacher_external as shared_replay
import e18057_c34_fragment_frequency as frequency
import e180_july_dehydrated_teacher_fit as july
import los_e18057_fpnet_cache as native
import los_full_fingerprint_rerank as original
import los_pubchem_full_source_fingerprint as full
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = native.OWNER
SLUG = 'enveda-075-e18057-july-dehydrated-shortlist'
SHARED_COMMON_SLUG = 'enveda-075-e18057-july-shared-common'
FIT_REF = f'{OWNER}/{july.SLUG}/1'
ROSTER_REF = f'{OWNER}/enveda-075-july-dehydrated-teacher-roster/1'
SEAL_EXTERNAL = 'e18057_july_dehydrated_external_seal.json'
RANKINGS = 'e18057_july_dehydrated_external_rankings.json'
REPORT = 'e18057_july_dehydrated_external_score.json'
NATIVE_SCANS = 91
MAX_DONOR_DA = 10.
BASE_VIEWS = ('c34', 'common_shift', 'paired')
MATCHED_VIEWS = ('matched_common', 'matched_paired', 'wrong_common', 'wrong_paired')
POLICY = (
    'Use every frozen E18057 query with a single-water-loss scan and an exact measured single eV. '
    'Keep all four original formula routes, the original mean-spectrum C34 vectors, the original 10 ppm '
    'neutral mass limit and each route’s fixed archived C34 top100. Apply half the July training-only '
    'common shift or paired rank-16 correction, averaged over the original number of scans. '
    'Unsupported scans contribute zero. A matched wrong input swaps only peaks from a different query '
    'matched within 10 Da and with identical instrument, native adduct and exact eV. The recipient '
    'precursor and base logits stay fixed. Read labels after sealing; report the primary native-ion subgroup, '
    'independent scaffold-matched controls, the 0.1 Da subset, and the existing gold coverage in the wider '
    'strict source without scoring expanded candidates.'
)


def load_fit(pin, bits, provenance):
    path = mounted(FIT_REF.split('/')[1], FIT_SEAL)
    seal = checked(path, pin)
    source = seal['source']
    source_code = seal['source_code']
    if (seal['status'], seal['competition_submission'], seal['external_holdout_scored'], seal['target_adduct'],
            seal['rank'], seal['relative_ridge'], seal['shrinkage'], seal['randomized_residual_controls'],
            seal['original_helper_sha256'], seal['weights_file'], source['roster_ref'], source['roster_seal'],
            source['july_sha256']) != ('sealed', False, False, NATIVE, 16, .5, .5, 127, HELPER_PIN, FIT_WEIGHTS,
                                      ROSTER_REF, ROSTER_PIN, JULY_SHA):
        raise ValueError('Expected the exact independent July water-loss fit, roster, and original C34 helper')
    for key in ('ordered_bits_sha256', 'checkpoints', 'runtime_source_sha256', 'helper_sha256'):
        if source_code[key] != provenance[key]:
            raise ValueError('July and E18057 do not share the original C34 provenance')
    path = path.with_name(FIT_WEIGHTS)
    if digest(path) != seal['weights_sha256']:
        raise ValueError('July correction weights differ from the seal')
    shapes = dict(center=(N_BITS,), common=(N_BITS,), basis=(N_BITS, 16), weights=(16, N_BITS))
    with np.load(path, allow_pickle=False) as loaded:
        coeff = {name: np.asarray(loaded[name], dtype=np.float32) for name in shapes}
        if not np.array_equal(loaded['selected_raw_bits'], bits) or loaded['shrinkage'].shape != () or float(loaded['shrinkage']) != .5:
            raise ValueError('July correction changed C34 bit order or scaling')
    if any(value.shape != shapes[name] or not np.isfinite(value).all() for name, value in coeff.items()):
        raise ValueError('Unexpected July correction coefficient layout')
    return coeff


def legacy_archive(pins, ids, cache, stock_pin):
    path = mounted(pins['legacy_ref'].split('/')[1], LEGACY_SEAL)
    seal = checked(path, pins['legacy_pin'])
    if (seal['status'] != 'sealed' or seal['inputs'] != pins['base'] or seal['cases'] != len(ids)
            or seal['cache_array_sha256'] != cache['logits_sha256'] or seal['stock_payload_sha256'] != stock_pin):
        raise ValueError('The frozen all-source ranking no longer agrees with the measured spectra')
    rankings = checked(path.with_name(LEGACY_RANKS), seal['rankings_sha256'])
    if set(rankings) != set(ids):
        raise ValueError('The legacy C34 and native query rosters differ')
    return seal, rankings


def make_vectors(bank, groups, metadata, ids, logits, coeff):
    pool, supported, dominant = [], defaultdict(list), set()
    native_count = 0
    for mid in ids:
        pairs = list(zip(groups[mid], metadata[mid], strict=True))
        counts = Counter(row.adduct for _, row in pairs)
        native_count += counts[NATIVE]
        if min(counts, key=lambda ion: (-counts[ion], ion)) == NATIVE:
            dominant.add(mid)
        for scan, row in pairs:
            if row.adduct != scan['adduct'] or float(row.precursor_mz) != scan['prec']:
                raise ValueError('Measured acquisition metadata are not aligned')
            energy = row.collision_energy_ev
            if row.adduct != NATIVE or energy is None or len(energy) != 1 or not math.isfinite(energy[0]) or energy[0] < 0:
                continue
            if scan['mode'] != 1 or scan['ce_n'] != 1 or scan['ce'] != float(energy[0]):
                raise ValueError('The replay model does not see the expected measured native energy')
            peak_hash = sha256(scan['mz'].astype('<f8').tobytes() + scan['it'].astype('<f8').tobytes()).digest()
            entry = (mid, str(row.spectrum_id), row.instrument_type, float(energy[0]), scan, peak_hash)
            pool.append(entry)
            supported[mid].append(entry)
    if native_count != NATIVE_SCANS or not pool:
        raise ValueError('Unexpected conserved E18057 single-water-loss scans')

    def adapt(base, inputs, n_scans):
        common = coeff['common']
        mean = np.stack(inputs).mean(axis=0)
        residual = ((mean - coeff['center']) @ coeff['basis']) @ coeff['weights']
        weight = np.float32(.5 * len(inputs) / n_scans)
        return base + weight * common, base + weight * (common + residual)

    vectors, support = {}, {}
    for mid, base in zip(ids, logits, strict=True):
        if mid not in supported:
            continue
        current, matched, wrong, records = [], [], [], []
        for _, sid, instrument, energy, scan, peak_hash in supported[mid]:
            real = molecule_logits(bank, [scan])
            current.append(real)
            donors = [(abs(scan['prec'] - other['prec']), other_sid, other_mid, other)
                      for other_mid, other_sid, other_instrument, other_energy, other, other_hash in pool
                      if other_mid != mid and other_instrument == instrument and other_energy == energy
                      and other_hash != peak_hash and abs(scan['prec'] - other['prec']) <= MAX_DONOR_DA]
            if donors:
                distance, donor_sid, donor_mid, donor = min(donors, key=lambda option: option[:3])
                wrong.append(molecule_logits(bank, [dict(scan, mz=donor['mz'], it=donor['it'])]))
                matched.append(real)
                records.append((sid, donor_sid, donor_mid, distance))
        n_scans = len(groups[mid])
        common, paired = adapt(base, current, n_scans)
        views = dict(c34=base, common_shift=common, paired=paired)
        if matched:
            matched_common, matched_paired = adapt(base, matched, n_scans)
            wrong_common, wrong_paired = adapt(base, wrong, n_scans)
            if not np.array_equal(matched_common, wrong_common):
                raise ValueError('Wrong-input control changed the common correction or scan budget')
            views.update(matched_common=matched_common, matched_paired=matched_paired,
                         wrong_common=wrong_common, wrong_paired=wrong_paired)
        if any(z.shape != (N_BITS,) or z.dtype != np.float32 or not np.isfinite(z).all() for z in views.values()):
            raise ValueError('Invalid July-corrected C34 logits')
        vectors[mid] = views
        support[mid] = dict(supported_scans=len(current), query_scans=n_scans, dominant=mid in dominant, matched=records)
    return vectors, support


def wider_budget(source, prior, proposals, selected):
    formulas = {f for mid in selected for values in proposals[mid].values() for f in values}
    matched = source['resolved_formula_matches']
    return dict(routed_source_rows=sum(matched.get(f, 0) for f in formulas),
                scoreable_route_slots={route: sum(prior[mid][route]['native_10ppm']['scoreable'] for mid in selected)
                                       for route in ARMS})


def rank_shared_common(candidates, scope, vectors, proposals, masses, bits, chem, prior):
    reduced = {}
    for mid, views in vectors.items():
        matched = 'matched_common' in views
        if matched != ('wrong_common' in views) or (
                matched and not np.array_equal(views['matched_common'], views['wrong_common'])):
            raise ValueError('Shared common ranking requires identical paired vectors')
        reduced[mid] = {name: value for name, value in views.items() if name != 'wrong_common'}

    rankings, timings = rank_pool(candidates, scope, reduced, proposals, masses, bits, chem, prior)
    aliases = 0
    for routes in rankings.values():
        for route in routes.values():
            fixed = route['fixed']
            if 'matched_common' in fixed:
                fixed['wrong_common'] = fixed['matched_common']
                aliases += 1
    timings['identical_common_route_aliases'] = aliases
    return rankings, timings


def predict(pins, scope):
    from rdkit import RDLogger, rdBase

    if any(inputs.rglob('labels.parquet')) or any(inputs.rglob('score_labels.parquet')) or any(inputs.rglob(ORACLE_ROWS)):
        raise ValueError('Keep independent labels and oracle ranks out of the blind Kaggle job')
    RDLogger.DisableLog('rdApp.*')
    ids, logits, bits, masses, proposals, cache = frozen_inputs(pins['base'])
    coeff = load_fit(pins['fit'], bits, cache['source'])
    _, stock_pin = original_stock()
    legacy, prior = legacy_archive(pins, ids, cache, stock_pin)
    path, = (path for path in inputs.rglob('chem.py') if path.parent.name == 'casmi'
             and ASSETS.split('/')[1] in path.parts and 'casmi26-v3-models' in path.parts)
    if (any(digest(path.parent / name) != pin for name, pin in cache['source']['runtime_source_sha256'].items())
            or rdBase.rdkitVersion != '2026.03.3'):
        raise ValueError('The original chemistry and native FPNet implementations changed')
    sys.path.insert(0, str(path.parent.parent))
    from casmi import chem

    bank, groups, metadata, replay_error = native_model_and_queries(cache, ids, logits, bits)
    vectors, support = make_vectors(bank, groups, metadata, ids, logits, coeff)
    source, candidates, _ = archived_candidates(pins, prior, vectors, lambda s: chem.mol_props(s)[0])
    if source['output_rows'] != 856464 or source['sha256'] != legacy['source_file_sha256']:
        raise ValueError('The strict PubChem archive does not reproduce the frozen C34 source')
    rank = rank_shared_common if pins.get('shared_common') else rank_pool
    rankings, timings = rank(candidates, scope, vectors, proposals, dict(zip(ids, masses, strict=True)), bits, chem, prior)
    ranks_pin = emit(out / RANKINGS, dict(rankings=rankings, support=support))
    report = dict(status='sealed', no_labels=True, competition_submission=False, policy=POLICY, scope=scope,
                  input_cases=len(ids), input_scans=201, native_scans=NATIVE_SCANS, cases=len(support),
                  source_file_sha256=source['sha256'], stock_payload_sha256=stock_pin, rankings_sha256=ranks_pin,
                  original_c34_top100_parity=len(support) * len(ARMS), original_logits_max_error=replay_error,
                  native_dominant_cases=sum(row['dominant'] for row in support.values()),
                  supported_scans=sum(row['supported_scans'] for row in support.values()),
                  blind_matched_cases=sum(bool(row['matched']) for row in support.values()),
                  blind_matched_scans=sum(len(row['matched']) for row in support.values()), pins=pins, runtime=timings,
                  broader_window=wider_budget(source, prior, proposals, support))
    emit(out / SEAL_EXTERNAL, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def summarize(rows, scope):
    main = [('paired', 'c34'), ('common_shift', 'c34'), ('paired', 'common_shift')]
    result = {a + '_vs_' + b: metric(rows, a, b, scope) for a, b in main}
    matched = [('matched_paired', 'matched_common'), ('wrong_paired', 'wrong_common'),
               ('matched_paired', 'wrong_paired')]
    for name, delta in (('independent_matched', MAX_DONOR_DA), ('independent_matched_0p1Da', .1)):
        subset = [row for row in rows if row['donor_max_delta'] is not None and row['donor_max_delta'] <= delta]
        result[name] = {a + '_vs_' + b: metric(subset, a, b, scope) for a, b in matched}
    result['candidate_reach'] = dict(cases=len(rows), c34_top100=sum(bool(row['c34'][0]) for row in rows),
                                    wider_10ppm=sum(row['present_in_wider_source'] for row in rows),
                                    extra_in_wider_10ppm=sum(row['present_in_wider_source'] and not row['c34'][0]
                                                             for row in rows))
    return result


def wider_oracle(pins, ids, label_pin, source_pin):
    import csv

    path = mounted(pins['oracle_ref'].split('/')[1], ORACLE_SEAL)
    oracle = checked(path, pins['oracle_pin'])
    if (oracle['status'] != 'scored' or oracle['cases'] != len(ids) or oracle['labels_sha256'] != label_pin
            or oracle['source_file_sha256'] != source_pin or oracle['inputs']['predict_ref'] != pins['legacy_ref']
            or oracle['inputs']['predict_seal'] != pins['legacy_pin']):
        raise ValueError('The wider-window oracle uses different candidates, ranker or labels')
    path = path.with_name(ORACLE_ROWS)
    if digest(path) != oracle['rows_sha256']:
        raise ValueError('The independent wider window oracle rows changed')
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row['molecule_id']: row for row in rows}
    if len(rows) != len(ids) or set(indexed) != set(ids):
        raise ValueError('The wider oracle does not reproduce the frozen independent holdout roster')
    return indexed


def grade(pins, scope, blind_pin):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the independent competition chemistry')
    path = mounted(pins['blind_ref'].split('/')[1], SEAL_EXTERNAL)
    seal = checked(path, blind_pin)
    expected = dict(status='sealed', no_labels=True, competition_submission=False, scope=scope, input_cases=57,
                    input_scans=201, native_scans=NATIVE_SCANS, policy=POLICY)
    if any(seal[key] != value for key, value in expected.items()) or any(
            seal['pins'][key] != pins[key] for key in ('base', 'legacy_ref', 'legacy_pin')):
        raise ValueError('The blind result no longer binds the exact upstream run')
    shared_common = pins.get('shared_common', False)
    if seal['pins'].get('shared_common', False) != shared_common or (
            shared_common and seal['pins']['fit'] != pins['fit']):
        raise ValueError('The detached grade must match the shared baseline mode and frozen fit')
    payload = checked(path.with_name(RANKINGS), seal['rankings_sha256'])
    selected = payload['support']
    ids, _, _, masses, proposals, cache = frozen_inputs(pins['base'])
    stock, stock_pin = original_stock()
    legacy, prior = legacy_archive(pins, ids, cache, stock_pin)
    source, _, indexed = archived_candidates(pins, prior, selected, lambda s: CalcMolFormula(Chem.MolFromSmiles(s)))
    if (source['sha256'] != seal['source_file_sha256'] or source['sha256'] != legacy['source_file_sha256']
            or stock_pin != seal['stock_payload_sha256'] or payload['rankings'].keys() != selected.keys()
            or seal['cases'] != len(selected) or not set(selected) <= set(ids)
            or seal['original_c34_top100_parity'] != len(selected) * len(ARMS)
            or seal['broader_window'] != wider_budget(source, prior, proposals, selected)):
        raise ValueError('The detached invocations differ in candidate coverage or freeze inputs')
    label_path = mounted(pins['label_ref'].split('/')[1], 'labels.parquet')
    if digest(label_path) != pins['label_pin']:
        raise ValueError('Incorrect independent label bytes')
    labels = pq.read_table(label_path, columns=['molecule_id', 'truth_smiles', 'truth_key', 'heavy',
                                                'generic_murcko']).to_pylist()
    truth = {row['molecule_id']: row for row in labels}
    if len(labels) != 57 or set(truth) != set(ids) or len({row['generic_murcko'] for row in labels}) != 57:
        raise ValueError('Changed ground truth or repeated held scaffold')
    oracle = wider_oracle(pins, ids, pins['label_pin'], source['sha256'])
    identify = identity_function()

    @lru_cache(maxsize=100000)
    def exact_mass(literal):
        return CalcExactMolWt(Chem.MolFromSmiles(literal))

    summaries = {route: [] for route in ARMS}
    stock_ranks = []
    common_score_checks = common_order_differences = shared_common_routes = 0
    common_max_abs_delta = 0.
    for mid, target in zip(ids, masses, strict=True):
        item = truth[mid]
        identity = item['truth_key'], tuple(tuple(p) for p in json.loads(item['heavy']))
        if identify(item['truth_smiles']) != identity:
            raise ValueError('The independent truth does not agree with the competition identity')
        stock_rank = first_rank(stock[mid], identity, identify)
        stock_ranks.append(stock_rank)
        if stock_rank != int(oracle[mid]['stock_rank']):
            raise ValueError('Recent grade differs from the frozen independent stock rank')
        if mid not in selected:
            continue
        support = selected[mid]
        controls = support['matched']
        matched = bool(controls) and all(donor != mid and donor in truth and
                  truth[donor]['generic_murcko'] != item['generic_murcko'] and
                  truth[donor]['truth_key'] != item['truth_key'] and 0. <= distance <= MAX_DONOR_DA
                  for _, _, donor, distance in controls)
        expected_views = set((*BASE_VIEWS, *MATCHED_VIEWS) if controls else BASE_VIEWS)
        for route in ARMS:
            ranked = payload['rankings'][mid][route]['fixed']
            reference = prior[mid][route]['native_10ppm']['full_top100']
            ordinals = [r['source_ordinal'] for r in reference]
            if set(ranked) != expected_views:
                raise ValueError('Sealed shortlist arms differ from the matched scan support')
            archived_order = [(r['source_ordinal'], r['smiles']) for r in reference]
            if ([(r['source_ordinal'], r['smiles']) for r in ranked['c34']] != archived_order
                    or any(not math.isclose(a['full_score'], b['full_score'], rel_tol=1e-6, abs_tol=1e-4)
                           for a, b in zip(ranked['c34'], reference, strict=True))):
                raise ValueError('The complete fixed C34 shortlist differs from its archived order or scores')
            if controls and shared_common:
                if ranked['matched_common'] != ranked['wrong_common']:
                    raise ValueError('The single-scored common ranking was not reused exactly')
                common_score_checks += len(ranked['matched_common'])
                shared_common_routes += 1
            elif controls:
                # The blind pass proved the common vectors identical. Separate matrix rows may round differently.
                real_common = {(r['source_ordinal'], r['smiles']): r['full_score'] for r in ranked['matched_common']}
                wrong_common = {(r['source_ordinal'], r['smiles']): r['full_score'] for r in ranked['wrong_common']}
                if real_common.keys() != wrong_common.keys():
                    raise ValueError('Matched common baselines used different candidate literals')
                for key, real_score in real_common.items():
                    wrong_score = wrong_common[key]
                    delta = abs(real_score - wrong_score)
                    if not math.isclose(real_score, wrong_score, rel_tol=1e-6, abs_tol=1e-4):
                        raise ValueError(f'Matched common scores exceed C34 numeric tolerance in {route}: {delta:.9g}')
                    common_max_abs_delta = max(common_max_abs_delta, delta)
                common_score_checks += len(real_common)
                common_order_differences += tuple(real_common) != tuple(wrong_common)
            prefix = f'{route}__native_10ppm__'
            wider = int(oracle[mid][prefix + 'strict_candidate_present'])
            row = dict(stock_rank=stock_rank, dominant=support['dominant'], present_in_wider_source=bool(wider),
                       donor_max_delta=max(r[3] for r in controls) if matched else None)
            for arm, records in ranked.items():
                names = [record['smiles'] for record in records]
                keys = set(map(identify, names))
                order = [(-record['full_score'], record['source_ordinal'], record['smiles']) for record in records]
                if (len(records) != len(ordinals) or sorted(order) != order or None in keys or len(keys) != len(names)
                        or {record['source_ordinal'] for record in records} != set(ordinals)):
                    raise ValueError('Candidate identity, fixed shortlist membership or order changed')
                for score, cid, literal in order:
                    formula, expected_cid = indexed.get(literal, (None, None))
                    if (formula not in proposals[mid][route] or cid != expected_cid or not math.isfinite(score)
                            or not within_native(exact_mass(literal), target)):
                        raise ValueError('A candidate falls outside its frozen formula, CID or parent mass bound')
                row[arm] = (first_rank(names, identity, identify),
                            first_rank(conservative(stock[mid], names, identify), identity, identify))
            if controls:
                row['wrong_common'] = row['matched_common']
            if (wider not in (0, 1) or row['c34'][0] != int(oracle[mid][prefix + 'full_top100_rank'])
                    or row['c34'][0] and not wider):
                raise ValueError('C34 shortlist reach conflicts with the independently scored full-source record')
            summaries[route].append(row)
    stock_rr = sum(1. / rank for rank in stock_ranks if rank) / len(stock_ranks)
    if shared_common and shared_common_routes != seal['runtime']['identical_common_route_aliases']:
        raise ValueError('The independently counted common route aliases do not reproduce the seal')
    if sum(bool(rank) for rank in stock_ranks) != 1 or not math.isclose(stock_rr, .0043859649122807015, abs_tol=1e-12):
        raise ValueError('Stock does not reproduce its independently scored held result')
    groups = {name: {route: summarize([row for row in rows if keep(row)], scope) for route, rows in summaries.items()}
              for name, keep in (('all_supported', lambda row: True),
                                 ('dominant_native', lambda row: row['dominant']),
                                 ('stock_misses', lambda row: not row['stock_rank']))}
    report = dict(status='scored', competition_submission=False, scope=scope, no_individual_rows=True,
                  policy=POLICY, cases=len(selected), original_rank_parity=len(ids), input_scans=201,
                  original_c34_top100_parity=seal['original_c34_top100_parity'], stock_mrr25=stock_rr,
                  blind_seal_sha256=blind_pin, fit_sha256=seal['pins']['fit'], broader_window=seal['broader_window'],
                  wider_oracle_sha256=pins['oracle_pin'], common_baseline_score_checks=common_score_checks,
                  common_baseline_max_abs_delta=common_max_abs_delta,
                  common_baseline_rounding_order_differences=common_order_differences, groups=groups)
    if shared_common:
        report['identical_common_route_aliases'] = shared_common_routes
    emit(out / REPORT, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def build(stage, scope, out, donor=None, fit_pin=None, blind_pin=None, shared_common=False):
    prior = json.loads((REFS / '075-e18057-pubchem-full-source-fingerprint-2026-11-29.json').read_bytes())
    stock = json.loads((REFS / '075-0511-e18057-confirmation-2026-11-28.json').read_bytes())
    roster = json.loads((REFS / '075-july-dehydrated-teacher-roster-2026-11-30.json').read_bytes())
    pins = dict(base=prior['prediction']['inputs'], legacy_ref=prior['predict_ref'], legacy_pin=prior['prediction_pin'])
    base = pins['base']
    if (scope != 'shortlist' or prior['status'] != 'SCORED' or stock['status'] != 'SCORED'
            or roster['status'] != 'VERIFIED' or roster['ref'] != ROSTER_REF
            or prior['prediction']['source_rows'] != 856464 or stock['gpu']['ref'] != native.C34 or base['c34'] != native.C34_SEAL):
        raise ValueError('The shortlist requires the verified strict source, held C34, and July training roster')
    versioned = rf'{OWNER}/[a-z0-9-]+/[1-9][0-9]*'
    mounts = [base['strict_ref'], base['cache_ref'], base['proposal_ref'], native.C34, pins['legacy_ref']]
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    datasets = [common['WHEEL'] + '/1']
    helper = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit'))
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
    source = {name: getattr(original, name) for name in (
        'ASSETS', 'C34', 'C34_SEAL', 'QUERY_MANIFEST', 'QUERY_PIN', 'ARRAY', 'BIT_PIN', 'N_BITS', 'SEAL',
        'E180_PINS', 'PROPOSAL_FILE', 'PROPOSAL_SEAL', 'CASES', 'ARMS', 'STOCK_LIMIT', 'STOCK_HEAD', 'PPM', 'STOCK_FILE')}
    source.update({name: globals()[name] for name in (
        'FIT_REF', 'ROSTER_REF', 'SEAL_EXTERNAL', 'RANKINGS', 'REPORT', 'NATIVE_SCANS', 'MAX_DONOR_DA', 'BASE_VIEWS',
        'MATCHED_VIEWS', 'POLICY')})
    source.update(FIT_SEAL=july.SEAL, FIT_WEIGHTS=july.WEIGHTS, NATIVE=july.NATIVE, JULY_SHA=july.JULY_SHA,
                  ROSTER_PIN=roster['aggregate_sha256'], HELPER_PIN=native.HELPER_PIN, CHECKPOINTS=native.CHECKPOINTS,
                  STRICT_SEAL_FILE=full.STRICT_SEAL_FILE, LEGACY_SEAL=full.PREDICTION_SEAL, LEGACY_RANKS=full.PREDICTIONS,
                  ORACLE_ROWS=full.ROWS, ORACLE_SEAL=full.RESULT, FULL_LIMIT=500)
    general = (original.frozen_inputs, original.original_stock, original.within_native, legacy_archive,
               shared_replay.archived_candidates, wider_budget)
    slug = SHARED_COMMON_SLUG if shared_common else SLUG
    if shared_common:
        fit = json.loads((REFS / '075-e180-july-dehydrated-teacher-fit-2026-11-30.json').read_bytes())
        if (fit['status'], fit['kaggle_status'], fit['ref']) != ('VERIFIED_FIT', 'COMPLETE', FIT_REF):
            raise ValueError('The shared common experiment requires the independently verified fit')
        pins.update(shared_common=True, fit=fit['aggregate_sha256'])
    hash_pattern = '[a-f0-9]{64}'
    if stage == 'predict':
        if donor is None or blind_pin is not None or not re.fullmatch(hash_pattern, fit_pin or ''):
            raise ValueError('Blind prediction requires the exact completed fit seal and original C34 notebook')
        if shared_common and fit_pin != pins['fit']:
            raise ValueError('The shared common prediction requires the verified fit seal')
        mounts.extend((native.BLIND, FIT_REF))
        datasets.extend((native.ASSETS + '/9', native.FOLD + '/5'))
        pins['fit'] = fit_pin
        source.update(BLIND=native.BLIND, FOLD=native.FOLD, C34_LISTS=native.C34_LISTS)
        observation_source = (HERE.parent / 'virtual_np/score.py').read_text()
        source.update(native.literals(observation_source, 'SPECTRUM_FIELDS'))
        body = (native.function(observation_source, 'observations'), frequency.native_helper(donor),
                *map(getsource, (*general, frequency.native_model_and_queries, original.best_unique,
                                 load_fit, make_vectors, shared_replay.rank_pool, rank_shared_common, predict)),
                f'predict({pins!r}, {scope!r})')
        terminal = SEAL_EXTERNAL
    elif stage == 'grade':
        if donor is not None or fit_pin is not None or not re.fullmatch(hash_pattern, blind_pin or ''):
            raise ValueError('Detached grade requires only the exact prediction seal')
        pins.update(blind_ref=f'{OWNER}/{slug}/1', label_ref=stock['selection'], label_pin=stock['labels_sha256'],
                    oracle_ref=prior['grade_ref'], oracle_pin=prior['result_sha256'])
        mounts.extend((pins['blind_ref'], pins['label_ref'], pins['oracle_ref']))
        body = (*map(getsource, (*general, original.first_rank, original.conservative, frequency.interval,
                                 shared_replay.metric, summarize, wider_oracle, grade)),
                f'grade({pins!r}, {scope!r}, {blind_pin!r})')
        slug += '-score'
        terminal = REPORT
    else:
        raise ValueError('Expected blind predict or detached grade')
    if any(not re.fullmatch(versioned, ref) for ref in mounts):
        raise ValueError('All private inputs must have exact versions and the same readable Kaggle account')
    program = '\n\n'.join((
        'import json,math,os,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom pathlib import Path\n'
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'",
        common['METRIC_BOOTSTRAP'], 'import numpy as np\nimport pandas as pd',
        '\n'.join(f'{name}={value!r}' for name, value in source.items()), helper, identity, *body, '',
    ))
    compile(program, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    dataset_sources=datasets, competition_sources=[], docker_image=common['IMAGE'])
    return write_package(out, metadata, program.encode(), dict(output=terminal, scope=scope, device='cpu',
                         remote_timeout_seconds=1200, labels_mounted=stage == 'grade'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--scope', choices=('shortlist',), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--donor', type=Path)
    parser.add_argument('--fit-pin')
    parser.add_argument('--blind-pin')
    parser.add_argument('--shared-common', action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())), ensure_ascii=False))
