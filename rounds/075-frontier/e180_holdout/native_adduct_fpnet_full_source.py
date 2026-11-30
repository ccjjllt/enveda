"""Compare frozen FPNet views on the complete strict E18057 PubChem candidate universe."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import sys


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-e18057-native-head-full-source'
HEAD_REF = 'jiyujia/enveda-075-e180-native-fpnet-head-views/1'
BASE_REF = 'jiyujia/enveda-075-pubchem-e18057-allfp/1'
BASE_GRADE_REF = 'jiyujia/enveda-075-pubchem-e18057-allfp-score/1'
HEAD_RECEIPT = '075-e180-native-fpnet-head-views-2026-11-29.json'
BASE_RECEIPT = '075-e18057-pubchem-full-source-fingerprint-2026-11-29.json'
HEAD_SEAL = 'e180_native_fpnet_head_views_seal.json'
HEAD_VECTORS = 'e18057_native_fpnet_head_views.npz'
BASE_SEAL = 'e18057_pubchem_allfp_seal.json'
BASE_ORDERS = 'e18057_pubchem_allfp_predictions.json'
BASE_RESULT = 'e18057_pubchem_allfp_result.json'
BASE_ROWS = 'e18057_pubchem_allfp_rows.csv'
PREDICTIONS = 'e18057_native_head_full_source_predictions.json'
PREDICTION_SEAL = 'e18057_native_head_full_source_seal.json'
RESULT = 'e18057_native_head_full_source_result.json'
ROWS = 'e18057_native_head_full_source_rows.csv'
EXPECTED_SOURCE_ROWS = 856_464
EXPECTED_LITERALS = 856_463
MAX_WRONG_DA = 10.
METHODS = ('c34', 'native', 'wrong')
POLICY = (
    'Use a trained per-ion selection only where its fixed native-bag validation MRR exceeds both '
    'the original balanced C34 and the wrong-spectrum control. Never select a configuration using '
    'E18057 labels. Evaluate the same dominant measured ion using a blind nearest distinct query '
    'with matching ion and scan count within 10 Da. Where a qualified ion or equal-scan donor is '
    'absent, both treatments retain the original frozen C34 without recomputation. All three arms '
    'share the entire strict PubChem resolver, original proposal formula routes and target neutral '
    'mass. Compute one full C34 fingerprint per literal in the paired queries’ formula routes. '
    'Reproduce the frozen C34 top 100 and both final candidate budgets on all recomputed routes.'
)


def heldout_ions(seal):
    """Select supported ions from sealed validation metrics, without external labels."""
    from math import isfinite

    if (seal['status'] != 'sealed' or seal['cases'] != 57 or seal['spectra'] != 201
            or seal['no_e18057_labels'] is not True or seal['external_vector_shape'] != [64, 3, 5, 10226]
            or seal['native_bags'] != 172 or set(seal['selector_training_only']) != set(IONS)
            or any(v['max'] > .05 or v['mean'] > .002 for v in seal['original_model_parity'].values())):
        raise ValueError('Unexpected sealed training, vector or C34 parity scope')
    choices = {}
    for ion, arm in seal['selector_training_only'].items():
        if arm not in ('c34', *HEADS, 'low_ce', 'high_ce'):
            raise ValueError('Unknown frozen train-fold selection')
        v = seal['fixed_bag_holdout'].get(ion)
        if arm == 'c34' or not v or not v['paired']:
            continue
        selected = v['validation']['training_selected']
        paired = v['real_vs_wrong']
        if not isfinite(selected['delta_mrr']) or not isfinite(paired['delta_mrr']):
            raise ValueError('Nonfinite held-out comparison')
        if selected['delta_mrr'] > 0 and paired['delta_mrr'] > 0:
            choices[ion] = arm
    return choices


def select_pairs(ids, index, ions, masses, scans, allowed, view_budgets):
    """Match the original dominant ion on equal measured scan count before ranking."""
    by_query = dict(zip(ids, masses, strict=True))
    result = {}
    for q, ion in zip(ids, ions, strict=True):
        left = index[q, ion]
        if ion not in allowed:
            continue
        arm = allowed[ion]
        budget = view_budgets[q, ion][arm]
        matches = [(abs(by_query[q] - by_query[other]), other)
                   for other, adduct in index if other != q and adduct == ion
                   and scans[index[other, adduct]] == scans[left]
                   and view_budgets[other, adduct][arm] == budget]
        distance, other = min(matches, default=(float('inf'), None))
        if distance <= MAX_WRONG_DA:
            result[q] = dict(ion=ion, donor=other, scans=int(scans[left]), gap=float(distance), arm=arm,
                             view_budget=list(budget))
    return result


def variants(pins, ids, bits, masses, cache):
    from collections import Counter, defaultdict
    from math import isfinite

    import numpy as np
    import pyarrow.parquet as pq

    path = mounted(pins['head_ref'].split('/')[1], HEAD_SEAL)
    seal = checked(path, pins['head_pin'])
    allowed = heldout_ions(seal)
    if not allowed or allowed != pins['qualified_ions']:
        raise ValueError('No qualifying held-out native view or changed admission')
    source = path.with_name(HEAD_VECTORS)
    if digest(source) != seal['outputs'][HEAD_VECTORS]:
        raise ValueError('Changed native head/view vector file')
    with np.load(source, allow_pickle=False) as archive:
        fields = {name: archive[name] for name in ('all_ids', 'target_mass', 'bits', 'logits', 'heads', 'views',
                                                  'molecule_id', 'adduct', 'scans', 'dominant_adduct')}
    keys = list(zip(fields['molecule_id'].tolist(), fields['adduct'].tolist(), strict=True))
    index = {key: i for i, key in enumerate(keys)}
    ions = fields['dominant_adduct'].tolist()
    x, scans = fields['logits'], fields['scans']
    if (list(ids) != fields['all_ids'].tolist() or not np.array_equal(masses, fields['target_mass'])
            or not np.array_equal(bits, fields['bits']) or x.shape != (64, 3, 5, N_BITS)
            or x.dtype != np.float32 or not np.isfinite(x).all() or scans.shape != (64,)
            or not np.issubdtype(scans.dtype, np.integer) or not (scans > 0).all() or scans.sum() != 201
            or tuple(fields['heads'].tolist()) != HEADS or tuple(fields['views'].tolist()) != HEAD_VIEWS
            or len(index) != 64 or set(q for q, _ in keys) != set(ids)
            or any((q, ion) not in index for q, ion in zip(ids, ions, strict=True))):
        raise ValueError('The original anonymous masses, bit order, query roster and native vector identities differ')
    for q, ion in zip(ids, ions, strict=True):
        dominant = min((a for key, a in keys if key == q), key=lambda a: (-scans[index[q, a]], a))
        if ion != dominant:
            raise ValueError('The predeclared dominant ion differs from the frozen scan counts')
    manifest = mounted(pins['blind_ref'].split('/')[1], 'blind_manifest.json')
    query = manifest.with_name('test.parquet')
    if (seal['sources']['blind'] != pins['blind_ref'] or seal['sources']['cache'] != pins['cache_ref']
            or digest(query) != cache['source']['query_sha256']
            or digest(manifest) != cache['source']['query_manifest_sha256']):
        raise ValueError('Recorded collision energy source differs from the sealed views')
    counted = defaultdict(list)
    for row in pq.read_table(query, columns=['molecule_id', 'adduct', 'collision_energy_ev']).to_pylist():
        energy = np.atleast_1d(np.asarray(row['collision_energy_ev'], dtype=float))
        if not len(energy) or not all(map(isfinite, energy)):
            raise ValueError('Expected recorded finite collision energies per sealed scan')
        counted[row['molecule_id'], row['adduct']].append(float(energy.mean()))
    if counted.keys() != index.keys() or any(len(counted[key]) != scans[i] for key, i in index.items()):
        raise ValueError('Recorded source spectra and frozen view scan counts differ')
    budgets = {}
    for key, energy in counted.items():
        counts = Counter(energy)
        baseload = ('balanced', len(energy))
        budgets[key] = {**{a: baseload for a in HEADS},
                        'low_ce': ('single', counts[min(counts)]) if len(counts) > 1 else baseload,
                        'high_ce': ('single', counts[max(counts)]) if len(counts) > 1 else baseload}
    pairs = select_pairs(ids, index, ions, masses, scans, allowed, budgets)
    selected = arm_logits(x)
    vectors = {q: selected[[index[q, row['ion']], index[row['donor'], row['ion']]],
                           HEAD_ARMS.index(row['arm'])] for q, row in pairs.items()}
    return vectors, pairs, seal['outputs'][HEAD_VECTORS]


def original_ranks(pins, strict, cache, stock_pin):
    p = mounted(pins['base_ref'].split('/')[1], BASE_SEAL)
    seal = checked(p, pins['base_pin'])
    names = ('strict_ref', 'strict_seal', 'cache_ref', 'cache', 'proposal_ref', 'proposal', 'c34')
    if (seal['status'] != 'sealed' or seal['inputs'] != {key: pins[key] for key in names}
            or seal['source_rows'] != strict['output_rows'] or seal['source_file_sha256'] != strict['sha256']
            or seal['source_raw_tsv_sha256'] != strict['raw_tsv_sha256']
            or seal['cache_array_sha256'] != cache['logits_sha256'] or seal['stock_payload_sha256'] != stock_pin):
        raise ValueError('Baseline all-source ranks do not bind the original cohort and strict resolver')
    return seal, checked(p.with_name(BASE_ORDERS), seal['rankings_sha256'])


def observed_ranks(scores, formulas, mass, exact, stock, identify):
    full = [row for f in formulas for row in scores.get(f, ())]
    result = {}
    for view in VIEWS:
        eligible = full if view == 'formula' else [row for row in full if within_native(exact[row[2]], mass)]
        order, audit = best_unique(eligible, identify)
        names = [row['smiles'] for row in order]
        result[view] = dict(full_top100=order, lots_top25=names[:STOCK_LIMIT],
                            stock_head20_new5=conservative(stock, names, identify),
                            scoreable=len(eligible), identity_audit=audit)
    return result


def compare_c34(observed, frozen):
    for view in VIEWS:
        a, b = observed[view], frozen[view]
        order_a, order_b = a['full_top100'], b['full_top100']
        if (a['scoreable'] != b['scoreable'] or a['lots_top25'] != b['lots_top25']
                or a['stock_head20_new5'] != b['stock_head20_new5'] or len(order_a) != len(order_b)
                or any((l['smiles'], l['source_ordinal']) != (r['smiles'], r['source_ordinal'])
                       or abs(l['full_score'] - r['full_score']) > .002 for l, r in zip(order_a, order_b, strict=True))):
            raise ValueError('Recomputed original C34 decisions differ from the frozen complete control')


def predict(out, pins):
    from collections import defaultdict
    import math
    from time import monotonic

    import numpy as np
    from rdkit import RDLogger, rdBase
    from official_identity import identity_function

    began = monotonic()
    RDLogger.DisableLog('rdApp.*')
    ids, pooled, bits, masses, proposals, cache = frozen_inputs(pins)
    strict, candidates, literals = read_candidates(pins, proposals)
    stock, stock_pin = original_stock()
    base, baseline = original_ranks(pins, strict, cache, stock_pin)
    native, pairs, vector_pin = variants(pins, ids, bits, masses, cache)
    if (set(ids) != stock.keys() or set(ids) != baseline.keys() or len(literals) != EXPECTED_LITERALS
            or strict['output_rows'] != EXPECTED_SOURCE_ROWS or pooled.dtype != np.float32
            or not np.isfinite(pooled).all() or not np.issubdtype(bits.dtype, np.integer)
            or len(np.unique(bits)) != N_BITS):
        raise ValueError('The complete original resolver or model coordinate roster changed')
    chem_path, = (p for p in inputs.rglob('chem.py') if p.parent.name == 'casmi'
                  and ASSETS.split('/')[1] in p.parts and 'casmi26-v3-models' in p.parts)
    chem_pin = cache['source']['runtime_source_sha256']['chem.py']
    if digest(chem_path) != chem_pin or rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Original production chemistry or official RDKit changed')
    sys.path.insert(0, str(chem_path.parent.parent))
    from casmi import chem

    if bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS:
        raise ValueError('Invalid archived selected fingerprint bits')
    routes = defaultdict(list)
    for i, q in enumerate(ids):
        if q not in pairs:
            continue
        for f in sorted({f for values in proposals[q].values() for f in values}):
            routes[f].append(i)
    scores = {q: {key: defaultdict(list) for key in METHODS} for q in pairs}
    exact = {}
    computed = base_calls = native_calls = failed = 0
    for formula, targets in routes.items():
        rows = candidates.get(formula, ())
        for cid, literal in rows:
            props = chem.mol_props(literal)
            if props is None or props[0] != formula or not math.isfinite(props[1]):
                raise ValueError('A strict source literal changed its original neutral formula')
            raw = chem.raw_fingerprint(literal)
            computed += 1
            if raw is None:
                failed += 1
                continue
            if raw.shape != (chem.FP_RAW_BITS,) or raw.dtype != np.uint8:
                raise ValueError('Unexpected native raw fingerprint width or dtype')
            exact[literal] = props[1]
            x = raw[bits].astype(np.float32)
            for i in targets:
                q = ids[i]
                values = (float(x @ pooled[i]), *(float(x @ weights) for weights in native[q]))
                native_calls += 2
                if not all(map(math.isfinite, values)):
                    raise ValueError('Nonfinite comparison dot product')
                for key, score in zip(METHODS, values, strict=True):
                    scores[q][key][formula].append((score, cid, literal))
                base_calls += 1
            if computed % 50_000 == 0:
                print(json.dumps(dict(distinct_literals=computed, base_calls=base_calls, native_calls=native_calls)), flush=True)
    if (computed != sum(len(candidates.get(formula, ())) for formula in routes) or len(exact) != computed - failed
            or native_calls != 2 * base_calls):
        raise ValueError('Strict matched-route fingerprint and score coverage differ across arms')
    identify = identity_function()
    comparison = {}
    for i, q in enumerate(ids):
        arms = {}
        if q in pairs:
            for arm, formulas in proposals[q].items():
                original = observed_ranks(scores[q]['c34'], formulas, masses[i], exact, stock[q], identify)
                compare_c34(original, baseline[q][arm])
                arms[arm] = {key: observed_ranks(scores[q][key], formulas, masses[i], exact, stock[q], identify)
                             for key in METHODS[1:]}
                if any(entry[view]['scoreable'] != original[view]['scoreable'] or
                       len(entry[view]['full_top100']) != len(original[view]['full_top100'])
                       for entry in arms[arm].values() for view in VIEWS):
                    raise ValueError('An arm changed the eligible source or candidate budget')
        comparison[q] = dict(pair=pairs.get(q), arms=arms)
    out_pin = emit(out / PREDICTIONS, comparison)
    result = dict(status='sealed' if pairs else 'abstained', cases=len(ids), matched_cases=len(pairs), inputs=pins, policy=POLICY,
                  rankings_sha256=out_pin, source_rows=strict['output_rows'], source_file_sha256=strict['sha256'],
                  source_raw_tsv_sha256=strict['raw_tsv_sha256'], source_distinct_literals=len(literals),
                  distinct_literals_recomputed=computed, unscoreable_recomputed=failed,
                  qualified_ions=pins['qualified_ions'], native_vector_sha256=vector_pin,
                  c34_control_rankings_sha256=base['rankings_sha256'], c34_replay_cases=len(pairs),
                  c34_cached_cases=len(ids)-len(pairs),
                  c34_query_literal_scores=base_calls, real_and_wrong_query_literal_scores=native_calls,
                  original_chemistry_sha256=chem_pin, seconds=monotonic()-began)
    emit(out / PREDICTION_SEAL, result)
    print(json.dumps({key: result[key] for key in ('status', 'matched_cases', 'seconds')}), flush=True)


def validate_ranked(result, stock, allowed, literal_index, exact_mass, mass, identify, view):
    from math import isfinite

    rows = result['full_top100']
    names = [row['smiles'] for row in rows]
    keys = [identify(smiles) for smiles in names]
    order = [(-row['full_score'], row['source_ordinal'], row['smiles']) for row in rows]
    if (len(names) > FULL_LIMIT or None in keys or len(set(keys)) != len(keys) or order != sorted(order)
            or result['lots_top25'] != names[:STOCK_LIMIT]
            or result['stock_head20_new5'] != conservative(stock, names, identify)):
        raise ValueError('A prediction breaks official identity deduplication, C34 order or the original slot budget')
    for row in rows:
        candidate = row['smiles']
        formula, cid = literal_index.get(candidate, (None, None))
        if (formula not in allowed or cid != row['source_ordinal'] or not isfinite(row['full_score'])
                or (view == 'native_10ppm' and not within_native(exact_mass(candidate), mass))):
            raise ValueError('A retained candidate falls outside the original file, formula proposal or mass window')


def pair_metrics(left, right):
    import numpy as np

    left, right = np.asarray(left), np.asarray(right)
    before = np.divide(1., right, out=np.zeros(len(right)), where=(right > 0) & (right <= 25))
    after = np.divide(1., left, out=np.zeros(len(left)), where=(left > 0) & (left <= 25))
    delta = after - before
    draws = np.random.default_rng(20261128).integers(0, len(delta), (5000, len(delta)))
    return dict(mrr25=float(after.mean()), delta_mrr25=float(delta.mean()),
                paired_scaffold_ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
                cutoffs={k: dict(hits=int((a := (left > 0) & (left <= k)).sum()),
                                 gained=int((a & ~(b := (right > 0) & (right <= k))).sum()),
                                 lost=int((b & ~a).sum())) for k in (1, 5, 25, 100)})


def grade_baseline(pins, strict, expected, rows):
    import csv

    path = mounted(pins['base_grade_ref'].split('/')[1], BASE_RESULT)
    result = checked(path, pins['base_grade_pin'])
    if (result['status'] != 'scored' or result['cases'] != CASES or result['labels_sha256'] != pins['labels']
            or result['source_file_sha256'] != strict['sha256'] or result['source_rows'] != EXPECTED_SOURCE_ROWS
            or result['inputs']['predict_ref'] != pins['base_ref'] or result['inputs']['predict_seal'] != pins['base_pin']
            or result['inputs']['label_ref'] != pins['label_ref'] or result['policy'] != expected):
        raise ValueError('Independent C34 grading provenance differs from the present cohort and candidate source')
    table = path.with_name(BASE_ROWS)
    if digest(table) != result['rows_sha256']:
        raise ValueError('Changed original independent grades CSV')
    with table.open(newline='') as stream:
        old = {row['molecule_id']: row for row in csv.DictReader(stream)}
    if old.keys() != {row['molecule_id'] for row in rows}:
        raise ValueError('Original C34 grade has different query membership')
    for row in rows:
        ref = old[row['molecule_id']]
        if row['stock_rank'] != int(ref['stock_rank']):
            raise ValueError('Original stock did not reproduce independent ranks')
        for arm in ARMS:
            for view in VIEWS:
                prefix = f'{arm}__{view}__'
                if any(int(ref[prefix + key]) != val for key, val in row['ranks'][arm][view]['c34'].items()):
                    raise ValueError('Original C34 did not reproduce independent ranks')
    return old, result['rows_sha256']


def grade(out, pins):
    import csv
    from functools import lru_cache

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    from official_identity import identity_function

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Unexpected competition metric version')
    ids, _, bits, masses, proposals, cache = frozen_inputs(pins)
    strict, _, literals = read_candidates(pins, proposals)
    stock, stock_pin = original_stock()
    base, baseline = original_ranks(pins, strict, cache, stock_pin)
    _, pairs, vector_pin = variants(pins, ids, bits, masses, cache)
    predict_path = mounted(pins['predict_ref'].split('/')[1], PREDICTION_SEAL)
    sealed = checked(predict_path, pins['predict_pin'])
    pred = checked(predict_path.with_name(PREDICTIONS), sealed['rankings_sha256'])
    grade_keys = {'predict_ref', 'predict_pin', 'label_ref', 'labels', 'base_grade_ref', 'base_grade_pin'}
    if (sealed['status'] != ('sealed' if pairs else 'abstained') or sealed['policy'] != POLICY
            or sealed['inputs'] != {k: v for k, v in pins.items() if k not in grade_keys}
            or sealed['matched_cases'] != len(pairs) or sealed['cases'] != CASES
            or sealed['c34_replay_cases'] != len(pairs) or sealed['c34_cached_cases'] != CASES-len(pairs)
            or sealed['c34_control_rankings_sha256'] != base['rankings_sha256']
            or sealed['native_vector_sha256'] != vector_pin or sealed['source_rows'] != strict['output_rows']
            or sealed['source_file_sha256'] != strict['sha256'] or sealed['source_raw_tsv_sha256'] != strict['raw_tsv_sha256']
            or sealed['real_and_wrong_query_literal_scores'] != 2 * sealed['c34_query_literal_scores']
            or not set(ids) == pred.keys() == baseline.keys() == stock.keys()):
        raise ValueError('Incomplete full-source native transfer output or unchanged C34 evidence')

    truth_file = mounted(pins['label_ref'].split('/')[1], 'labels.parquet')
    if digest(truth_file) != pins['labels']:
        raise ValueError('Changed independent E18057 label release')
    truths = pq.read_table(truth_file, columns=['molecule_id', 'truth_smiles', 'truth_key', 'heavy', 'generic_murcko']).to_pylist()
    if (len(truths) != CASES or {r['molecule_id'] for r in truths} != set(ids)
            or len({r['generic_murcko'] for r in truths}) != CASES):
        raise ValueError('Independent E18057 label or scaffold roster differs')
    scaffolds = {r['molecule_id']: r['generic_murcko'] for r in truths}
    if any(scaffolds[q] == scaffolds[pair['donor']] for q, pair in pairs.items()):
        raise ValueError('A blind wrong-spectrum match shares the labelled scaffold')
    identify = identity_function()

    @lru_cache(maxsize=30_000)
    def exact_mass(literal):
        return CalcExactMolWt(Chem.MolFromSmiles(literal))

    targets = dict(zip(ids, masses, strict=True))
    rows = []
    for label in sorted(truths, key=lambda r: r['molecule_id']):
        q = label['molecule_id']
        mass = targets[q]
        identity = (label['truth_key'], tuple(tuple(part) for part in json.loads(label['heavy'])))
        if identify(label['truth_smiles']) != identity or pred[q]['pair'] != pairs.get(q):
            raise ValueError('Changed official truth or blind donor assignment')
        treatment = pred[q]['arms']
        if set(treatment) != (set(ARMS) if q in pairs else set()):
            raise ValueError('Matched and abstained queries do not have the expected arm roster')
        entry = dict(molecule_id=q, stock_rank=first_rank(stock[q], identity, identify), pair=pairs.get(q), ranks={})
        for arm, formulas in proposals[q].items():
            entry['ranks'][arm] = {}
            for view in VIEWS:
                control = baseline[q][arm][view]
                replays = {method: treatment[arm][method][view] if q in pairs else control for method in METHODS[1:]}
                ranks = {}
                for key, ranked in dict(c34=control, **replays).items():
                    if (ranked['scoreable'] != control['scoreable'] or
                            len(ranked['full_top100']) != len(control['full_top100'])):
                        raise ValueError('Candidate source or sample count differs across measured and wrong views')
                    validate_ranked(ranked, stock[q], formulas, literals, exact_mass, mass, identify, view)
                    names = [item['smiles'] for item in ranked['full_top100']]
                    ranks[key] = dict(full_top100_rank=first_rank(names, identity, identify),
                                      lots_top25_rank=first_rank(ranked['lots_top25'], identity, identify),
                                      stock_head20_new5_rank=first_rank(ranked['stock_head20_new5'], identity, identify))
                entry['ranks'][arm][view] = ranks
        rows.append(entry)
    if sum(row['stock_rank'] > 0 for row in rows) != 1:
        raise ValueError('Original public pipeline control should reproduce a one-hit independent stock result')
    old, old_pin = grade_baseline(pins, strict, BASE_POLICY, rows) if 'base_grade_ref' in pins else ({}, None)
    groups = dict(all=rows, matched=[r for r in rows if r['pair']], stock_misses=[r for r in rows if not r['stock_rank']],
                  matched_stock_misses=[r for r in rows if r['pair'] and not r['stock_rank']])
    summary = {}
    for name, items in groups.items():
        arms = {}
        for arm in ARMS:
            if not items:
                break
            arms[arm] = {}
            for view in VIEWS:
                contrast = {}
                for method in ('lots_top25_rank', 'stock_head20_new5_rank'):
                    ranks = {key: [item['ranks'][arm][view][key][method] for item in items] for key in METHODS}
                    orig = [r['stock_rank'] for r in items]
                    contrast[method] = dict(c34_vs_stock=pair_metrics(ranks['c34'], orig),
                                            native_vs_c34=pair_metrics(ranks['native'], ranks['c34']),
                                            native_vs_wrong=pair_metrics(ranks['native'], ranks['wrong']),
                                            wrong_vs_c34=pair_metrics(ranks['wrong'], ranks['c34']))
                if old:
                    contrast['strict_candidate_present'] = sum(int(old[r['molecule_id']][f'{arm}__{view}__strict_candidate_present'])
                                                               for r in items)
                arms[arm][view] = contrast
        summary[name] = dict(cases=len(items), arms=arms)
    flat = [dict(molecule_id=row['molecule_id'], stock_rank=row['stock_rank'], paired=row['pair'] is not None,
                 donor=row['pair']['donor'] if row['pair'] else '',
                 **{f'{arm}__{view}__{key}__{name}': value for arm, views in row['ranks'].items()
                    for view, models in views.items() for key, ranks in models.items() for name, value in ranks.items()})
            for row in rows]
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(flat)
    result = dict(status='scored', cases=CASES, matched_cases=len(pairs), inputs=pins, policy=POLICY,
                  prediction_seal_sha256=pins['predict_pin'], rows_sha256=digest(table), label_sha256=pins['labels'],
                  base_grade_rows_sha256=old_pin, groups=summary)
    emit(out / RESULT, result)
    print(json.dumps(dict(status=result['status'], cases=CASES, matched_cases=len(pairs))), flush=True)


def pack(stage, out, predict_ref=None, predict_pin=None, base_grade_pin=None):
    sys.path.insert(0, str(FRONTIER / 'source_rank_fusion'))
    import los_pubchem_full_source_fingerprint as full
    import native_adduct_fpnet_head_views as head
    from real_trace_build import functions

    state = json.loads((REFS / HEAD_RECEIPT).read_bytes())
    baseline = json.loads((REFS / BASE_RECEIPT).read_bytes())
    stock = json.loads((REFS / '075-0511-e18057-confirmation-2026-11-28.json').read_bytes())
    cache = json.loads((REFS / '075-e18057-c34-query-cache-2026-11-28.json').read_bytes())
    pin = lambda value: bool(re.fullmatch(r'[0-9a-f]{64}', value or ''))
    if (state['ref'] != HEAD_REF or state['status'] != 'VERIFIED' or not pin(state['output_sha256'])
            or baseline['predict_ref'] != BASE_REF or not pin(baseline['prediction_pin'])
            or baseline['prediction']['status'] != 'sealed'
            or baseline['prediction']['source_rows'] != EXPECTED_SOURCE_ROWS
            or baseline['prediction']['distinct_literals'] != EXPECTED_LITERALS
            or baseline['prediction']['inputs']['cache'] != cache['seal_sha256']
            or baseline['prediction']['inputs']['c34'] != stock['gpu']['seal_sha256']):
        raise ValueError('Use exactly the completed parent head-view, C34 cache, and all-source sealed ranks')
    globals().update(IONS=head.IONS, HEADS=head.HEADS)
    accepted = heldout_ions(state['result'])
    if not accepted:
        raise ValueError('Neither the original C34 nor the same-budget wrong-spectrum control was beaten on any held-out ion')
    pins = dict(**baseline['prediction']['inputs'], head_ref=HEAD_REF, head_pin=state['output_sha256'],
                qualified_ions=accepted, base_ref=BASE_REF, base_pin=baseline['prediction_pin'],
                blind_ref=cache['seal']['source']['blind'])
    mounts = [pins[k] for k in ('strict_ref','cache_ref','proposal_ref','head_ref','base_ref','blind_ref')]
    mounts.append(full.reference.C34)
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    methods = [full.DigestReader, full.reference.frozen_inputs, full.read_candidates, full.reference.original_stock,
               full.reference.within_native, full.reference.conservative, heldout_ions, select_pairs,
               variants, original_ranks]
    dataset = [common['WHEEL']]
    if stage == 'grade':
        if not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', predict_ref or '') or not pin(predict_pin):
            raise ValueError('Grade requires the exact blind native-view prediction version and seal')
        pins.update(predict_ref=predict_ref, predict_pin=predict_pin, label_ref=stock['selection'], labels=stock['labels_sha256'])
        mounts.extend([predict_ref, stock['selection']])
        if base_grade_pin:
            if not pin(base_grade_pin):
                raise ValueError('Invalid independent original C34 grade seal pin')
            pins.update(base_grade_ref=BASE_GRADE_REF, base_grade_pin=base_grade_pin)
            mounts.append(BASE_GRADE_REF)
        methods.extend([full.reference.first_rank, validate_ranked, pair_metrics, grade_baseline, grade])
    elif stage == 'predict':
        if any((predict_ref, predict_pin, base_grade_pin)):
            raise ValueError('Prediction may not mount external labels or grading outputs')
        dataset.append(full.reference.ASSETS)
        methods.extend([full.reference.best_unique, observed_ranks, compare_c34, predict])
    else:
        raise ValueError('Unknown study stage')
    parent_constants = ('ASSETS','C34','C34_SEAL','QUERY_MANIFEST','QUERY_PIN','ARRAY','BIT_PIN','N_BITS','SEAL',
                        'E180_PINS','PROPOSAL_FILE','PROPOSAL_SEAL','CASES','ARMS','VIEWS','FULL_LIMIT','STOCK_LIMIT',
                        'STOCK_HEAD','PPM','STOCK_FILE')
    constants = {k: getattr(full.reference, k) for k in parent_constants}
    constants.update({k: getattr(full,k) for k in ('CORPUS_SHA','MAX_CID','SOURCE_ROWS','HEADER','MAX_ROW_BYTES',
                                                  'OUTPUT','STRICT_SEAL_FILE')})
    constants.update({k: globals()[k] for k in ('HEAD_SEAL','HEAD_VECTORS','BASE_SEAL','BASE_ORDERS','BASE_RESULT',
                                               'BASE_ROWS','PREDICTIONS','PREDICTION_SEAL','RESULT','ROWS',
                                               'EXPECTED_SOURCE_ROWS','EXPECTED_LITERALS','MAX_WRONG_DA','METHODS','POLICY')})
    constants.update(HEADS=head.HEADS, HEAD_VIEWS=head.VIEWS, HEAD_ARMS=head.ARMS, IONS=head.IONS, BASE_POLICY=full.STRICT_SCOPE)
    helpers = functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ['checked','mounted','digest','emit'])
    identity = ('from collections import Counter\nfrom functools import lru_cache\n' +
                functions(FRONTIER / 'virtual_np/c39_request_cache.py', ['identity_function']))
    header = ('import io,json,os,re,subprocess,sys,tempfile\nfrom hashlib import sha256\nfrom pathlib import Path\n'
              "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
              "for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'")
    runtime = '\n\n'.join([header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k,v in constants.items()), helpers,
                           getsource(head.arm_logits).replace('len(VIEWS)', 'len(HEAD_VIEWS)'),
                           *(getsource(m) for m in methods),
                           "with tempfile.TemporaryDirectory(prefix='e180-native-view-full-') as tmp:\n"
                           f"    Path(tmp,'official_identity.py').write_text({identity!r})\n    sys.path.insert(0,tmp)\n"
                           f"    {stage}(out,{pins!r})\n"])
    slug = SLUG + ('-score' if stage == 'grade' else '')
    compile(runtime, slug, 'exec')
    compile(identity, 'official_identity.py', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                docker_image=common['IMAGE'], is_private=True, enable_gpu=False, enable_internet=False,
                dataset_sources=dataset, kernel_sources=mounts, competition_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    return dict(ref=meta['id'], runtime_sha256=sha256(runtime.encode()).hexdigest(), qualified_ions=accepted,
                outputs=[RESULT, ROWS] if stage == 'grade' else [PREDICTION_SEAL, PREDICTIONS], mounts=mounts)


if __name__ == '__main__':
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument('stage', choices=('predict','grade'))
    command.add_argument('--out', type=Path, required=True)
    command.add_argument('--predict-ref')
    command.add_argument('--predict-pin')
    command.add_argument('--base-grade-pin')
    print(json.dumps(pack(**vars(command.parse_args()))))
