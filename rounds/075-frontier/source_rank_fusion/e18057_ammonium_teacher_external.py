"""Replay frozen ammonium teacher residuals on the independent E18057 holdout."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e18057_c34_fragment_frequency as frequency
import los_e18057_fpnet_cache as native
import los_full_fingerprint_rerank as original
import los_pubchem_full_source_fingerprint as full
import los_pubchem_native_ammonium_full_predict as earlier_ammonium
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = native.OWNER
SLUG = 'enveda-075-e18057-nh4-teacher'
FIT_REF = f'{OWNER}/enveda-075-e18057-ammonium-teacher-fit/1'
FIT_SEAL = 'ammonium_teacher_fit_seal.json'
FIT_WEIGHTS = 'ammonium_teacher_fit_weights.npz'
SEAL_EXTERNAL = 'e18057_ammonium_teacher_external_seal.json'
RANKINGS = 'e18057_ammonium_teacher_external_rankings.json'
REPORT = 'e18057_ammonium_teacher_external_score.json'
NH4 = '[M+NH4]+'
CASES_NH4 = 15
SCAN_COUNT_NH4 = 53
RANK_LIMIT = 500
MAX_DONOR_DA = 10.
BASE_VIEWS = ('c34', 'teacher', 'reciprocal_teacher')
MATCHED_VIEWS = ('matched_teacher', 'matched_reciprocal', 'wrong_input_teacher', 'wrong_input_reciprocal')
POLICY = (
    'Use the 15 historically frozen dominant ammonium queries, the original four blind formula routes, '
    'the original mean-spectrum C34 logits and the original ±10 ppm neutral mass windows. Compare the '
    'correctly paired and reciprocal teacher mappings on exactly the same single-eV native inputs. Their '
    'frozen, half-strength logit residuals are averaged over all original query scans. Non-ammonium and '
    'unsupported scans contribute zero residual. Evaluate both the fixed archived C34 top100 membership '
    'and, in full scope, every fingerprintable literal routed to the 15 queries. For the input-peak control, '
    'swap only peaks from another identity with the same instrument, ammonium and measured eV within 10 Da. '
    'Apply both mappings to matched real and wrong inputs, retain the recipient precursor and the same C34 '
    'base, and report independently checked different-scaffold coverage and the 0.1 Da subset. Hold out labels '
    'until detached ranking and report top25/100/500 and original top20-protected retrieval.'
)


def load_teacher(pin, bits):
    path = mounted(FIT_REF.split('/')[1], FIT_SEAL)
    seal = checked(path, pin)
    if (seal['status'], seal['competition_submission'], seal['train_pairs']) != ('sealed', False, 226):
        raise ValueError('Expected the completed, fixed-budget teacher fit')
    if (seal['official_training_only'] is not True or seal['target_ions'] != [NH4]
            or seal['rank'] != 16 or seal['shrinkage'] != .5
            or seal['ordered_bits_sha256'] != BIT_PIN or seal['original_helper_sha256'] != HELPER_PIN
            or seal['original_checkpoints_sha256'] != CHECKPOINTS or seal['source']['supply_seal'] != SUPPLY_PIN):
        raise ValueError('The fit does not bind the original C34 models or the frozen teacher supply')
    test = seal['cohort_results']['test']
    if (test['matched_identities'], test['reciprocal_pairs']) != (106, 53):
        raise ValueError('The unseen structure and reciprocal match budget changed')
    weights = path.with_name(FIT_WEIGHTS)
    if digest(weights) != seal['weights_sha256']:
        raise ValueError('Teacher coefficients do not bind the fit seal')
    shapes = dict(center=(N_BITS,), basis=(N_BITS, 16), real_weights=(16, N_BITS), wrong_weights=(16, N_BITS),
                  real_bias=(N_BITS,), wrong_bias=(N_BITS,))
    with np.load(weights, allow_pickle=False) as pack:
        coeff = {name: np.asarray(pack[name], dtype=np.float32) for name in shapes}
        if not np.array_equal(pack['selected_raw_bits'], bits) or pack['shrinkage'].shape != () or float(pack['shrinkage']) != .5:
            raise ValueError('Different C34 bit order or teacher residual scale')
    if any(value.shape != shapes[name] or not np.isfinite(value).all() for name, value in coeff.items()):
        raise ValueError('Unexpected teacher coefficient layout')
    return coeff


def archives(pins, ids, cache, stock_pin):
    path = mounted(pins['legacy_ref'].split('/')[1], LEGACY_SEAL)
    legacy = checked(path, pins['legacy_pin'])
    earlier = checked(mounted(pins['ammonium_ref'].split('/')[1], EARLIER_SEAL), pins['ammonium_pin'])
    if (legacy['status'] != 'sealed' or legacy['inputs'] != pins['base'] or legacy['cases'] != len(ids)
            or legacy['stock_payload_sha256'] != stock_pin or legacy['cache_array_sha256'] != cache['logits_sha256']
            or earlier['status'] != 'sealed' or earlier['cases'] != CASES_NH4
            or earlier['stock_payload_sha256'] != stock_pin or earlier['source_file_sha256'] != legacy['source_file_sha256']
            or any(earlier['inputs'][key] != value for key, value in pins['base'].items())):
        raise ValueError('The original C34 and historical ammonium retrieval archives changed')
    old_ranks = checked(path.with_name(LEGACY_RANKS), legacy['rankings_sha256'])
    selection = checked(mounted(pins['ammonium_ref'].split('/')[1], EARLIER_SEAL).with_name(EARLIER_RANKS),
                        earlier['predictions_sha256'])
    if set(old_ranks) != set(ids) or len(selection) != CASES_NH4 or not selection.keys() <= old_ranks.keys():
        raise ValueError('Unexpected anonymous ammonium query roster')
    return legacy, old_ranks, set(selection)


def archived_candidates(pins, prior, selected, formula_for_literal):
    path = mounted(pins['base']['strict_ref'].split('/')[1], STRICT_SEAL_FILE)
    seal = checked(path, pins['base']['strict_seal'])
    candidates, by_literal = defaultdict(list), {}
    for mid in sorted(selected):
        for route in ARMS:
            for row in prior[mid][route]['native_10ppm']['full_top100']:
                cid, literal = row['source_ordinal'], row['smiles']
                if literal not in by_literal:
                    formula = formula_for_literal(literal)
                    by_literal[literal] = (formula, cid)
                    candidates[formula].append((cid, literal))
                elif cid != by_literal[literal][1]:
                    raise ValueError('Archived C34 literal changed its strict PubChem ordinal')
    return seal, candidates, by_literal


def make_vectors(bank, groups, metadata, logits, ids, selected, fit):
    pool, ordered = [], {}
    for mid in ids:
        pairs = list(zip(groups[mid], metadata[mid], strict=True))
        primary = Counter(row.adduct for _, row in pairs)
        if (min(primary, key=lambda ion: (-primary[ion], ion)) == NH4) != (mid in selected):
            raise ValueError('Dominant ammonium selection differs from the prior frozen query cohort')
        ordered[mid] = []
        for scan, row in pairs:
            if row.adduct != scan['adduct'] or float(row.precursor_mz) != scan['prec']:
                raise ValueError('Measured acquisition metadata are not aligned')
            if row.adduct != NH4:
                continue
            energy = row.collision_energy_ev
            if energy is None or len(energy) != 1 or not math.isfinite(energy[0]) or energy[0] < 0:
                continue
            peak_hash = sha256(scan['mz'].astype('<f8').tobytes() + scan['it'].astype('<f8').tobytes()).digest()
            item = (mid, str(row.spectrum_id), float(energy[0]), scan, peak_hash)
            ordered[mid].append(item)
            pool.append(item)
    if sum(row.adduct == NH4 for scans in metadata.values() for row in scans) != SCAN_COUNT_NH4:
        raise ValueError('Unexpected measured ammonium scan count')

    def corrected(base, views, denominator, arm):
        if not views:
            return base
        mean = np.stack(views).mean(axis=0)
        coordinates = (mean - fit['center']) @ fit['basis']
        residual = coordinates @ fit[arm + '_weights'] + fit[arm + '_bias']
        return base + np.float32(.5 * len(views) / denominator) * residual

    vectors, support = {}, {}
    for mid, base in zip(ids, logits, strict=True):
        if mid not in selected:
            continue
        all_real, matched_real, matched_wrong, info = [], [], [], []
        for _, sid, energy, scan, peak_hash in ordered[mid]:
            real = molecule_logits(bank, [scan])
            all_real.append(real)
            choices = [(abs(scan['prec'] - other['prec']), other_sid, other_mid, other)
                       for other_mid, other_sid, other_energy, other, other_hash in pool
                       if other_mid != mid and energy == other_energy and other_hash != peak_hash
                       and abs(scan['prec'] - other['prec']) <= MAX_DONOR_DA]
            if choices:
                distance, donor_sid, donor_mid, donor = min(choices, key=lambda option: option[:3])
                wrong = dict(scan, mz=donor['mz'], it=donor['it'])
                matched_real.append(real)
                matched_wrong.append(molecule_logits(bank, [wrong]))
                info.append((sid, donor_sid, donor_mid, distance))
        n = len(groups[mid])
        views = dict(c34=base, teacher=corrected(base, all_real, n, 'real'),
                     reciprocal_teacher=corrected(base, all_real, n, 'wrong'))
        if matched_real:
            views.update(matched_teacher=corrected(base, matched_real, n, 'real'),
                         matched_reciprocal=corrected(base, matched_real, n, 'wrong'),
                         wrong_input_teacher=corrected(base, matched_wrong, n, 'real'),
                         wrong_input_reciprocal=corrected(base, matched_wrong, n, 'wrong'))
        if any(value.shape != (N_BITS,) or value.dtype != np.float32 or not np.isfinite(value).all() for value in views.values()):
            raise ValueError('Unexpected corrected C34 query logits')
        vectors[mid] = views
        support[mid] = dict(supported_scans=len(all_real), query_scans=n, matched=info)
    return vectors, support


def rank_pool(candidates, scope, vectors, proposals, masses, bits, chem, prior):
    from time import monotonic

    started = monotonic()
    identify = identity_function()
    routes, fixed = defaultdict(list), {}
    ordinals, fixed_union = set(), {}
    for mid in vectors:
        for formula in sorted({f for values in proposals[mid].values() for f in values}):
            routes[formula].append(mid)
        fixed[mid] = {route: {row['source_ordinal'] for row in prior[mid][route]['native_10ppm']['full_top100']}
                      for route in ARMS}
        fixed_union[mid] = set.union(*fixed[mid].values())
        ordinals.update(fixed_union[mid])
    by_case = {mid: defaultdict(list) for mid in vectors}
    fixed_scores = defaultdict(dict)
    input_count = computed = eligible = 0
    for formula, queries in routes.items():
        candidates_in_formula = candidates.get(formula, ())
        input_count += len(candidates_in_formula)
        matrices = {mid: np.stack([value for key, value in vectors[mid].items() if key != 'c34']) for mid in queries}
        formula_rows = {mid: [] for mid in queries}
        for cid, literal in candidates_in_formula:
            if scope == 'shortlist' and cid not in ordinals:
                continue
            props = chem.mol_props(literal)
            if props is None or props[0] != formula or not math.isfinite(props[1]):
                raise ValueError('Strict PubChem formula differs from original chemistry')
            use = [mid for mid in queries if within_native(props[1], masses[mid])]
            if not use:
                continue
            raw = chem.raw_fingerprint(literal)
            computed += 1
            if raw is None:
                continue
            if raw.shape != (chem.FP_RAW_BITS,) or raw.dtype != np.uint8:
                raise ValueError('Original fingerprint layout changed')
            active = raw[bits].astype(np.float32)
            for mid in use:
                scores = (float(active @ vectors[mid]['c34']), *map(float, matrices[mid] @ active))
                if not all(map(math.isfinite, scores)):
                    raise ValueError('Nonfinite ammonium retrieval scores')
                formula_rows[mid].append((cid, literal, scores))
                if cid in fixed_union[mid]:
                    fixed_scores[mid][cid] = (literal, scores, formula)
                eligible += 1
        for mid, rows in formula_rows.items():
            orders = {view: best_unique(((score[j], cid, literal) for cid, literal, score in rows), identify)[0]
                      for j, view in enumerate(vectors[mid])}
            by_case[mid][formula] = dict(width=len(rows), orders=orders)
        print(json.dumps(dict(formula=formula, fingerprinted=computed, query_candidate_pairs=eligible)), flush=True)
    if (scope == 'full' and input_count != 286521) or not computed:
        raise ValueError('The routed full-source candidate budget changed')
    output = {}
    for mid in vectors:
        output[mid] = {}
        for route, formulas in proposals[mid].items():
            reference = prior[mid][route]['native_10ppm']
            fixed_rank = {}
            for j, view in enumerate(vectors[mid]):
                slate = []
                for record in reference['full_top100']:
                    literal, score, formula = fixed_scores[mid][record['source_ordinal']]
                    if literal != record['smiles'] or formula not in formulas or not math.isclose(score[0], record['full_score'], rel_tol=1e-6, abs_tol=1e-4):
                        raise ValueError('The frozen top100 literal, formula or C34 score changed')
                    slate.append((score[j], record['source_ordinal'], literal))
                fixed_rank[view] = best_unique(slate, identify)[0]
            width = sum(by_case[mid][formula]['width'] for formula in formulas)
            result = dict(fixed=fixed_rank, scoreable=width)
            if scope == 'full':
                if width != reference['scoreable']:
                    raise ValueError('The common full-source 10 ppm candidate width changed')
                result['full'] = {view: best_unique(
                    ((entry['full_score'], entry['source_ordinal'], entry['smiles']) for formula in formulas
                     for entry in by_case[mid][formula]['orders'][view]), identify)[0] for view in vectors[mid]}
            expected = [(row['smiles'], row['source_ordinal']) for row in reference['full_top100']]
            for key in ('fixed', 'full') if scope == 'full' else ('fixed',):
                observed = [(row['smiles'], row['source_ordinal']) for row in result[key]['c34'][:100]]
                if observed != expected:
                    raise ValueError('The original C34 top100 failed exact ranking parity')
            output[mid][route] = result
    return output, dict(routed_literals=input_count, fingerprinted_literals=computed, candidate_query_pairs=eligible,
                        rank_seconds=monotonic() - started)


def predict(pins, scope):
    from rdkit import RDLogger, rdBase

    if any(inputs.rglob('labels.parquet')) or any(inputs.rglob('score_labels.parquet')):
        raise ValueError('The blind external experiment must keep independent labels detached')
    RDLogger.DisableLog('rdApp.*')
    ids, logits, bits, masses, proposals, cache = frozen_inputs(pins['base'])
    fit = load_teacher(pins['fit'], bits)
    stock, stock_pin = original_stock()
    legacy, prior, selected = archives(pins, ids, cache, stock_pin)
    path, = (path for path in inputs.rglob('chem.py') if path.parent.name == 'casmi'
             and ASSETS.split('/')[1] in path.parts and 'casmi26-v3-models' in path.parts)
    if (any(digest(path.parent / name) != pin for name, pin in cache['source']['runtime_source_sha256'].items())
            or rdBase.rdkitVersion != '2026.03.3'):
        raise ValueError('Changed source chemistry or frozen C34 implementation')
    sys.path.insert(0, str(path.parent.parent))
    from casmi import chem

    bank, groups, metadata, replay_error = native_model_and_queries(cache, ids, logits, bits)
    vectors, support = make_vectors(bank, groups, metadata, logits, ids, selected, fit)
    if scope == 'full':
        source, candidates, literals = read_candidates(pins['base'], proposals)
    else:
        source, candidates, literals = archived_candidates(pins, prior, selected, lambda literal: chem.mol_props(literal)[0])
    del literals
    if source['output_rows'] != 856464 or source['sha256'] != legacy['source_file_sha256']:
        raise ValueError('The sealed common PubChem file no longer matches the original full-source replay')
    rankings, timings = rank_pool(candidates, scope, vectors, proposals, dict(zip(ids, masses, strict=True)), bits, chem, prior)
    rankings_sha = emit(out / RANKINGS, dict(rankings=rankings, support=support))
    report = dict(status='sealed', no_labels=True, competition_submission=False, policy=POLICY, scope=scope,
                  input_cases=len(ids), input_scans=201, ammonium_scans=SCAN_COUNT_NH4, cases=len(selected),
                  source_file_sha256=source['sha256'], stock_payload_sha256=stock_pin, rankings_sha256=rankings_sha,
                  original_c34_top100_parity=len(selected) * len(ARMS), original_logits_max_error=replay_error,
                  supported_cases=sum(bool(row['supported_scans']) for row in support.values()),
                  supported_scans=sum(row['supported_scans'] for row in support.values()),
                  blind_matched_cases=sum(bool(row['matched']) for row in support.values()),
                  blind_matched_scans=sum(len(row['matched']) for row in support.values()), pins=pins, runtime=timings)
    emit(out / SEAL_EXTERNAL, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def metric(rows, arm, control, mode):
    if not rows:
        return dict(cases=0)
    limits = (25, 100, 500) if mode == 'full' else (25, 100)
    result = dict(cases=len(rows))
    for limit in limits:
        left = np.array([0 < row[arm][0] <= limit for row in rows])
        right = np.array([0 < row[control][0] <= limit for row in rows])
        rr = np.array([1. / row[arm][0] if ok else 0. for row, ok in zip(rows, left, strict=True)])
        base = np.array([1. / row[control][0] if ok else 0. for row, ok in zip(rows, right, strict=True)])
        result[f'top{limit}'] = dict(hits=int(left.sum()), baseline_hits=int(right.sum()),
                                     gained=int((left & ~right).sum()), lost=int((right & ~left).sum()))
        result[f'mrr{limit}'] = float(rr.mean())
        result[f'delta_mrr{limit}'] = float((rr - base).mean())
        result[f'paired_scaffold_ci95_mrr{limit}'] = interval(rr - base)
    left = np.array([1. / row[arm][1] if row[arm][1] else 0. for row in rows])
    right = np.array([1. / row[control][1] if row[control][1] else 0. for row in rows])
    result['protected_top25'] = dict(hits=int((left > 0.).sum()), baseline_hits=int((right > 0.).sum()),
                                     gained=int(((left > 0.) & (right == 0.)).sum()),
                                     lost=int(((right > 0.) & (left == 0.)).sum()))
    result['protected_delta_mrr25'] = float((left - right).mean())
    result['protected_paired_scaffold_ci95_mrr25'] = interval(left - right)
    return result


def summarize(rows, mode):
    contrasts = [('teacher', 'c34'), ('reciprocal_teacher', 'c34'), ('teacher', 'reciprocal_teacher')]
    result = {arm + '_vs_' + prior: metric(rows, arm, prior, mode) for arm, prior in contrasts}
    matched = [('matched_teacher', 'matched_reciprocal'), ('wrong_input_teacher', 'wrong_input_reciprocal'),
               ('matched_teacher', 'wrong_input_teacher'), ('matched_reciprocal', 'wrong_input_reciprocal')]
    for result_name, short in (('independent_matched', False), ('independent_matched_0p1Da', True)):
        paired = [row for row in rows if row['paired'] and (not short or row['control_exact_mass'])]
        slot = {arm + '_vs_' + prior: metric(paired, arm, prior, mode) for arm, prior in matched}
        if paired:
            delta = []
            limit = 500 if mode == 'full' else 100
            for row in paired:
                real, shuffled, wrong, shuffled_wrong = (row[view][0] for view in MATCHED_VIEWS)
                rr = [1. / rank if 0 < rank <= limit else 0. for rank in (real, shuffled, wrong, shuffled_wrong)]
                delta.append((rr[0] - rr[1]) - (rr[2] - rr[3]))
            slot['teacher_pairing_by_real_peak_interaction'] = dict(cases=len(paired), limit=limit,
                                                                  mean_rr_delta=float(np.mean(delta)),
                                                                  paired_ci95=interval(np.array(delta)))
        result[result_name] = slot
    return result


def grade(pins, scope, blind_pin):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the independent competition RDKit')
    path = mounted(pins['blind_ref'].split('/')[1], SEAL_EXTERNAL)
    seal = checked(path, blind_pin)
    expected = dict(status='sealed', no_labels=True, competition_submission=False, scope=scope, cases=CASES_NH4,
                    input_cases=57, input_scans=201, original_c34_top100_parity=CASES_NH4 * len(ARMS), policy=POLICY)
    if any(seal[key] != value for key, value in expected.items()) or any(
            seal['pins'][key] != pins[key] for key in ('base', 'legacy_ref', 'legacy_pin', 'ammonium_ref', 'ammonium_pin')):
        raise ValueError('Exact blind teacher prediction seal differs from the frozen earlier pipeline')
    payload = checked(path.with_name(RANKINGS), seal['rankings_sha256'])
    ids, _, _, masses, proposals, cache = frozen_inputs(pins['base'])
    stock, stock_pin = original_stock()
    legacy, prior, selected = archives(pins, ids, cache, stock_pin)
    if scope == 'full':
        source, _, indexed = read_candidates(pins['base'], proposals)
    else:
        source, _, indexed = archived_candidates(pins, prior, selected,
                                                 lambda literal: CalcMolFormula(Chem.MolFromSmiles(literal)))
    if (source['sha256'] != seal['source_file_sha256'] or source['sha256'] != legacy['source_file_sha256']
            or stock_pin != seal['stock_payload_sha256'] or payload['rankings'].keys() != selected
            or payload['support'].keys() != selected):
        raise ValueError('Independent scoring sources do not reproduce the original blind run')
    labels_path = mounted(pins['label_ref'].split('/')[1], 'labels.parquet')
    if digest(labels_path) != pins['label_pin']:
        raise ValueError('Independent scoring label bytes changed')
    labels = pq.read_table(labels_path, columns=['molecule_id', 'truth_smiles', 'truth_key', 'heavy',
                                                'generic_murcko']).to_pylist()
    truth = {row['molecule_id']: row for row in labels}
    if len(labels) != 57 or truth.keys() != stock.keys() or len({row['generic_murcko'] for row in labels}) != 57:
        raise ValueError('An independent identity/scaffold group repeated or the held roster changed')
    identify = identity_function()

    @lru_cache(maxsize=100000)
    def exact_mass(literal):
        return CalcExactMolWt(Chem.MolFromSmiles(literal))

    modes = ('fixed', 'full') if scope == 'full' else ('fixed',)
    summaries = {mode: {route: [] for route in ARMS} for mode in modes}
    stock_ranks, target_count = [], 0
    for mid, target in zip(ids, masses, strict=True):
        item = truth[mid]
        identity = item['truth_key'], tuple(tuple(p) for p in json.loads(item['heavy']))
        if identify(item['truth_smiles']) != identity:
            raise ValueError('Independent identity truth disagrees with the metric')
        rank = first_rank(stock[mid], identity, identify)
        stock_ranks.append(rank)
        if mid not in selected:
            continue
        target_count += bool(rank)
        support = payload['support'][mid]
        controls = support['matched']
        paired = bool(controls) and all(donor in truth and donor != mid and
                   truth[donor]['generic_murcko'] != item['generic_murcko'] and
                   truth[donor]['truth_key'] != item['truth_key'] and 0. <= distance <= MAX_DONOR_DA
                   for _, _, donor, distance in controls)
        exact = paired and max(distance for _, _, _, distance in controls) <= .1
        expected_views = set((*BASE_VIEWS, *MATCHED_VIEWS) if controls else BASE_VIEWS)
        for route in ARMS:
            packed = payload['rankings'][mid][route]
            baseline = prior[mid][route]['native_10ppm']
            baseline_ids = [row['source_ordinal'] for row in baseline['full_top100']]
            if scope == 'full' and packed['scoreable'] != baseline['scoreable']:
                raise ValueError('Full-source case budget differs from the old C34 rank seal')
            for mode in modes:
                views = packed[mode]
                if set(views) != expected_views or [row['source_ordinal'] for row in views['c34'][:100]] != baseline_ids:
                    raise ValueError('Ranking scope or original C34 ordinal order changed')
                row = dict(stock_rank=rank, paired=paired, control_exact_mass=exact)
                for arm, records in views.items():
                    names = [record['smiles'] for record in records]
                    keys = set(map(identify, names))
                    order = [(-record['full_score'], record['source_ordinal'], record['smiles']) for record in records]
                    if (len(records) > min(packed['scoreable'], RANK_LIMIT) or None in keys or len(keys) != len(names)
                            or sorted(order) != order or (mode == 'fixed' and
                            {record['source_ordinal'] for record in records} != set(baseline_ids))):
                        raise ValueError('Invalid ranking or changed frozen shortlist membership')
                    for score, cid, literal in order:
                        formula, expected_cid = indexed.get(literal, (None, None))
                        if (formula not in proposals[mid][route] or cid != expected_cid or not math.isfinite(score)
                                or not within_native(exact_mass(literal), target)):
                            raise ValueError('Candidate outside the original formula, CID or 10 ppm window')
                    protected = conservative(stock[mid], names, identify)
                    row[arm] = first_rank(names, identity, identify), first_rank(protected, identity, identify)
                summaries[mode][route].append(row)
    rr = sum(1. / rank for rank in stock_ranks if rank) / len(stock_ranks)
    if sum(bool(rank) for rank in stock_ranks) != 1 or not math.isclose(rr, .0043859649122807015, abs_tol=1e-12):
        raise ValueError('Independent ranks differ from the old full-stock scoring of E18057')
    report = dict(status='scored', no_individual_rows=True, competition_submission=False, scope=scope,
                  policy=POLICY, cases=len(selected), original_rank_parity=len(ids), input_scans=201,
                  original_c34_top100_parity=seal['original_c34_top100_parity'], stock_mrr25=rr,
                  ammonium_stock_hits=target_count, blind_seal_sha256=blind_pin, fit_sha256=seal['pins']['fit'],
                  groups={mode: {route: summarize(rows, mode) for route, rows in routes.items()}
                          for mode, routes in summaries.items()})
    emit(out / REPORT, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def build(stage, scope, out, donor=None, fit_pin=None, blind_pin=None):
    prior = json.loads((REFS / '075-e18057-pubchem-full-source-fingerprint-2026-11-29.json').read_bytes())
    historical = json.loads((REFS / '075-e18057-pubchem-native-ammonium-full-2026-11-29.json').read_bytes())
    stock = json.loads((REFS / '075-0511-e18057-confirmation-2026-11-28.json').read_bytes())
    supply = json.loads((REFS / '075-cross-adduct-teacher-supply-2026-11-30.json').read_bytes())
    pins = dict(base=prior['prediction']['inputs'], legacy_ref=prior['predict_ref'], legacy_pin=prior['prediction_pin'],
                ammonium_ref=historical['predict_ref'], ammonium_pin=historical['prediction_sha256'])
    base = pins['base']
    mounts = [base['strict_ref'], base['cache_ref'], base['proposal_ref'], native.C34, pins['legacy_ref'], pins['ammonium_ref']]
    versioned = rf'{OWNER}/[a-z0-9-]+/[1-9][0-9]*'
    hash_pattern = '[a-f0-9]{64}'
    if (prior['status'] != 'SCORED' or historical['status'] != 'SCORED' or stock['status'] != 'SCORED'
            or prior['prediction']['source_rows'] != 856464 or historical['prediction']['routed_literals'] != 286521
            or supply['status'] != 'VERIFIED' or supply['kaggle_status'] != 'COMPLETE'
            or stock['gpu']['ref'] != native.C34 or base['c34'] != native.C34_SEAL):
        raise ValueError('Earlier independent candidate, teacher supply or stock evidence changed')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    shared = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit'))
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
    constants = {name: getattr(original, name) for name in (
        'ASSETS', 'C34', 'C34_SEAL', 'QUERY_MANIFEST', 'QUERY_PIN', 'ARRAY', 'BIT_PIN', 'N_BITS', 'SEAL',
        'E180_PINS', 'PROPOSAL_FILE', 'PROPOSAL_SEAL', 'CASES', 'ARMS', 'STOCK_LIMIT', 'STOCK_HEAD', 'PPM', 'STOCK_FILE')}
    constants.update({name: getattr(full, name) for name in (
        'CORPUS_SHA', 'MAX_CID', 'SOURCE_ROWS', 'HEADER', 'MAX_ROW_BYTES', 'OUTPUT', 'STRICT_SEAL_FILE')})
    constants.update({name: globals()[name] for name in (
        'FIT_REF', 'FIT_SEAL', 'FIT_WEIGHTS', 'SEAL_EXTERNAL', 'RANKINGS', 'REPORT', 'NH4', 'CASES_NH4',
        'SCAN_COUNT_NH4', 'RANK_LIMIT', 'MAX_DONOR_DA', 'BASE_VIEWS', 'MATCHED_VIEWS', 'POLICY')})
    constants.update(FULL_LIMIT=RANK_LIMIT, LEGACY_SEAL=full.PREDICTION_SEAL, LEGACY_RANKS=full.PREDICTIONS,
                     EARLIER_SEAL=earlier_ammonium.PREDICTION_SEAL, EARLIER_RANKS=earlier_ammonium.PREDICTIONS,
                     SUPPLY_PIN=supply['aggregate_sha256'], HELPER_PIN=native.HELPER_PIN, CHECKPOINTS=native.CHECKPOINTS)
    general = (full.DigestReader, original.frozen_inputs, full.read_candidates, original.original_stock,
               original.within_native, archives, archived_candidates)
    datasets = [common['WHEEL'] + '/1']
    slug = f'{SLUG}-{scope}'
    if stage == 'predict':
        if donor is None or blind_pin or not re.fullmatch(hash_pattern, fit_pin or ''):
            raise ValueError('Blind prediction requires the original notebook source and exact completed fit seal')
        mounts.extend((native.BLIND, FIT_REF))
        datasets.extend((native.ASSETS + '/9', native.FOLD + '/5'))
        pins['fit'] = fit_pin
        constants.update(BLIND=native.BLIND, FOLD=native.FOLD, C34_LISTS=native.C34_LISTS)
        observation_source = (HERE.parent / 'virtual_np/score.py').read_text()
        constants.update(native.literals(observation_source, 'SPECTRUM_FIELDS'))
        body = (native.function(observation_source, 'observations'), frequency.native_helper(donor),
                *map(getsource, (*general, frequency.native_model_and_queries, original.best_unique,
                                 load_teacher, make_vectors, rank_pool, predict)), f'predict({pins!r}, {scope!r})')
        terminal, timeout = SEAL_EXTERNAL, (2800 if scope == 'full' else 1200)
    elif stage == 'grade':
        if donor is not None or fit_pin or not re.fullmatch(hash_pattern, blind_pin or ''):
            raise ValueError('Independent grade requires the exact completed blind seal')
        pins.update(blind_ref=f'{OWNER}/{slug}/1', label_ref=stock['selection'], label_pin=stock['labels_sha256'])
        mounts.extend((pins['blind_ref'], pins['label_ref']))
        body = (*map(getsource, (*general, original.first_rank, original.conservative, frequency.interval,
                                 metric, summarize, grade)), f'grade({pins!r}, {scope!r}, {blind_pin!r})')
        slug += '-score'
        terminal, timeout = REPORT, (1600 if scope == 'full' else 1200)
    else:
        raise ValueError('Unknown ammonium teacher external stage')
    if any(not re.fullmatch(versioned, ref) for ref in mounts):
        raise ValueError('All private inputs must be exact versions on the same account')
    program = '\n\n'.join((
        'import io,json,math,os,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom pathlib import Path\n'
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'",
        common['METRIC_BOOTSTRAP'], 'import numpy as np\nimport pandas as pd',
        '\n'.join(f'{name}={value!r}' for name, value in constants.items()), shared, identity, *body, '',
    ))
    compile(program, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    dataset_sources=datasets, competition_sources=[], docker_image=common['IMAGE'])
    return write_package(out, metadata, program.encode(), dict(output=terminal, scope=scope, device='cpu',
                         remote_timeout_seconds=timeout, labels_mounted=stage == 'grade'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--scope', choices=('shortlist', 'full'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--donor', type=Path)
    parser.add_argument('--fit-pin')
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), ensure_ascii=False))
