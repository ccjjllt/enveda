"""Replay library-only and disabled UNIQ through the archived NP60 cascade."""

from collections import Counter
import csv
from functools import lru_cache
from io import BytesIO
import json
import math
from pathlib import Path

from npx_helpers import dump, mounted, payload, rankings, summary


OUT = Path('/kaggle/working')
SEAL = 'uniq_cascade_seal.json'
PREDICTIONS = 'uniq_cascade_predictions.json'
ARMS = ('stock', 'library_only', 'without_uniq')
ORIGINAL = 'enveda-075-0511-np60-native-top5'
RESEAL = 'enveda-075-np-recall-reseal'
MODEL_SHA = '8c636d0d71ff72db7971eb6aa1a11be57b7797f85104b7b2e7f883d92f73dc64'
INDEX_SHA = '7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8'


def unique_references(tmp, train, heads, queries, mask):
    import pandas as pd
    import pyarrow.parquet as pq
    from time import monotonic
    from author_uniq import _uniq_evidence, _uniq_queries, _uniq_references

    structure_index, = (p for p in Path('/kaggle/input').rglob('structures.parquet')
                        if {'casmi26-natural-product-panel-benchmark', 'casmi26-identity-disjoint-validation-folds'} <= set(p.parts))
    payload(structure_index, INDEX_SHA)
    subset = [('inchikey14', 'in', sorted(heads))]
    ref_cols = ['inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'ingest_lib']
    selected = pq.read_table(train, columns=ref_cols, filters=subset)
    mapping = pq.read_table(structure_index, columns=['inchikey14', 'scorer_key', 'scaffold'], filters=subset)
    raw_slice = tmp / 'affected_reference_rows.parquet'
    key_slice = tmp / 'affected_reference_keys.parquet'
    pq.write_table(selected, raw_slice)
    pq.write_table(mapping, key_slice)
    counts = mask.filter_train(raw_slice, key_slice)
    test = pd.read_parquet(tmp / 'test.parquet', columns=['molecule_id', *ref_cols[1:-1]])
    query_spectra = _uniq_queries(test, queries)
    adducts = {a for row in query_spectra.values() for a in row}
    deadline = monotonic() + 120
    references = _uniq_references(tmp / 'train.parquet', heads, adducts, 48, deadline)

    @lru_cache(maxsize=None)
    def evidence(mid, key):
        return _uniq_evidence(query_spectra.get(mid, {}), references[key], 4, deadline) if key in references else None

    return evidence, dict(counts, candidate_heads=len(heads), query_spectra=len(query_spectra), leaders_with_references=len(references),
                          index_sha256=INDEX_SHA)


def archive_np_model(lists, audit, reference):
    import pickle

    import numpy as np
    from rdkit import Chem
    from author_uniq import npx_featurizer, npx_reorder

    cache = mounted(RESEAL, 'shared_npx_model.pickle')
    bundle = pickle.loads(payload(cache, MODEL_SHA))
    fields = ('train', 'auc_holdout', 'np_examples', 'np_examples_median_p', 'np_examples_share_p_gt_0_5', 'gate_ok', 'table_keys')
    if (audit['status'] != 'applied' or bundle['reference_counts'] != reference
            or any(audit[k] != bundle['fit'][k] for k in fields) or not bundle['fit']['gate_ok']):
        raise ValueError('Reusable NPX model does not match the original query mask and fit statistics')
    unique = sorted({s for order in lists.values() for s in order})
    features = npx_featurizer()
    usable = [(s, vector) for s in unique if (vector := features(s)) is not None]
    if len(usable) != audit['scored'] or len(unique) - len(usable) != audit['unscored']:
        raise ValueError('Reusable NPX model does not cover the exact original score population')
    scores = bundle['model'].predict_proba(np.stack([vector for _, vector in usable]))[:, 1]
    probabilities = {s: float(score) for (s, _), score in zip(usable, scores, strict=True)}
    if any(not math.isfinite(v) for v in probabilities.values()):
        raise ValueError('Nonfinite NPX score')
    in_table = {}
    for s in unique:
        molecule = Chem.MolFromSmiles(s)
        key = Chem.MolToInchiKey(molecule)[:14] if molecule is not None else None
        in_table[s] = key in bundle['table']

    def apply(order):
        return npx_reorder(order, [probabilities.get(s) for s in order], [in_table[s] for s in order])

    return apply, {k: audit[k] for k in fields}


def predict(tmp, pins, source):
    from functools import partial
    from hashlib import sha256

    import pandas as pd
    import pyarrow.parquet as pq
    import four_reference_mask as mask
    from author_cascade import RULE, ex_keyer, ex_reorder, merge
    from author_uniq import _uniq_keys, uniq_resolve
    from c39_request_cache import identity_function
    from npx_cascade import COMP, align_overlay, e180_sets

    src = mounted(ORIGINAL, 'np60_koushik_seal.json')
    gpu = json.loads(payload(src, pins['np60_koushik_seal.json']))
    if gpu['status'] != 'sealed' or gpu['queries'] != 60 or gpu['queries_sha256'] != source['query_sha256']:
        raise ValueError('Unexpected frozen Koushik NP60 source')

    def read(name):
        return payload(src.with_name(name), pins[name])

    raw_train, = (p for p in Path('/kaggle/input').rglob('train.parquet') if COMP in {s.lower() for s in p.parts})
    before = rankings(read('submission_pre_uniq.csv'))
    actual_post_uniq = rankings(read('submission_pre_npx.csv'))
    actual_post_npx = rankings(read('submission_pre_e180x.csv'))
    actual_tower = rankings(read('submission_before_vt.csv'))
    actual_stock = rankings(read('koushik_stock.csv'))
    before_apex = rankings(read('submission_pre_apex_extlib.csv'))
    original_audit = json.loads(read('uniq_audit.json'))
    npx_audit = json.loads(read('npx_audit.json'))
    fingerprint = json.loads(read('uniq_fp_out.json'))
    requests = json.loads(read('uniq_fp_request.json'))
    if (original_audit['status'] != 'applied' or not original_audit['changed_lists'] or not requests
            or set(requests) != set(fingerprint['evidence'])
            or any(v != before[q][:3] for q, v in requests.items())
            or any(len(rows) != 60 or rows.keys() != before.keys() for rows in (
                actual_post_uniq, actual_post_npx, actual_tower, actual_stock, before_apex))):
        raise ValueError('Missing aligned UNIQ and downstream stage controls')
    if sha256((tmp / 'test.parquet').read_bytes()).hexdigest() != source['query_sha256']:
        raise ValueError('The original anonymous native query spectra changed')
    e180_audit = json.loads(read('e180x_audit.json'))
    if e180_audit['status'] != 'applied' or e180_audit['use_tier_b'] is not True:
        raise ValueError('Original E180X must have applied both tiers')
    a, b, e180_pins = e180_sets(tmp, e180_audit)

    keys = _uniq_keys(before)
    heads = {v[0] for v in keys.values() if v[0] is not None}
    evidence, spectra = unique_references(tmp, raw_train, heads, before, mask)
    if spectra['leaders_with_references'] != original_audit['leaders_with_references'] or len(heads) != original_audit['leaders']:
        raise ValueError('Subset reference masking does not reproduce original UNIQ head coverage')
    fp = {}
    for q, raw in fingerprint['evidence'].items():
        for smiles, key in zip(before[q][:3], keys[q][:3], strict=True):
            if smiles in raw and key is not None:
                fp[q, key] = float(raw[smiles])
    if any(not math.isfinite(v) for v in fp.values()):
        raise ValueError('Invalid archived UNIQ fingerprint score')
    resolve = partial(uniq_resolve, before, keys, evidence)
    frozen_uniq, stats = resolve(fp_evidence=lambda q,k: fp.get((q,k)), delta_fp=0.0)
    library_only, measured_only = resolve(fp_evidence=None)
    if frozen_uniq != actual_post_uniq or any(stats[k] != original_audit[k] for k in stats):
        raise ValueError('Saved fingerprints and measured spectra did not replay the original UNIQ')

    apply_npx, fit = archive_np_model(actual_post_uniq, npx_audit, gpu['reference'])
    post_replay = {q: apply_npx(order) for q, order in actual_post_uniq.items()}
    if post_replay != actual_post_npx:
        raise ValueError('The shared NPX model did not reproduce every original candidate order')
    key = ex_keyer()
    vt = json.loads(read('vt_lists.json'))
    modes = pq.read_table(tmp / 'test.parquet', columns=['molecule_id', 'ionization_mode']).to_pandas()
    positives = modes['ionization_mode'].astype(str).str.lower().str.startswith('pos').groupby(modes['molecule_id'].astype(str)).all().to_dict()
    library_path = src.with_name('frozen_candidate_evidence.parquet')
    payload(library_path, pins[library_path.name])
    lib = pd.read_parquet(library_path, columns=['molecule_id', 'library_max']).groupby('molecule_id')['library_max'].max().to_dict()
    if positives.keys() != before.keys() or vt.keys() != before.keys():
        raise ValueError('VT inputs do not cover the original query roster')
    c34 = json.loads(read('pc_lists.json'))
    c41 = json.loads(read('e004_candidate_inputs.json'))['pubchem']
    identify = identity_function()
    actions = {}
    predictions = {}
    for q, old in before.items():
        active = lib.get(q, 0.0) >= .825 or not positives[q] or before_apex[q][0] != old[0]

        def continue_cascade(post):
            tower = ex_reorder(post, list(map(key, post)), a, b)
            final = merge(tower, align_overlay(vt[q], actual_tower[q], tower), RULE) if active else tower
            return tower, final

        tower, stock = continue_cascade(post_replay[q])
        if tower != actual_tower[q] or stock != actual_stock[q]:
            raise ValueError('Original E180X or VT slate does not reproduce for ' + q)
        orders = dict(stock=stock)
        decisions = {'vt_active': bool(active), 'original_uniq_head_changed': old[0] != frozen_uniq[q][0]}
        for arm, alternative in (('library_only', library_only[q]), ('without_uniq', old)):
            if Counter(alternative) != Counter(old):
                raise ValueError('UNIQ arm changed the candidate inventory')
            later = apply_npx(alternative)
            new_tower, result = continue_cascade(later)
            if len(set(result)) != len(result) or len(result) != len(stock):
                raise ValueError('A terminal arm changed the candidate budget or contains duplicates')
            orders[arm] = result
            decisions[arm] = dict(uniq=alternative != frozen_uniq[q], npx=later != post_replay[q],
                                  e180x=new_tower != tower, vt=result != stock)
        if decisions['original_uniq_head_changed']:
            leaders = (old[0], frozen_uniq[q][0])
            identities = list(map(identify, leaders))
            branches = [list(map(identify,data[q].get('pc', []))) for data in (c34, c41)]
            decisions.update(fp_only=q in stats['demoted_fp_ids'],
                             fp_values=[fp.get((q, k)) for k in _uniq_keys({q: list(leaders)})[q]],
                             c34_c41_ranks=[[lane.index(s)+1 if s in lane else 0 for s in identities] for lane in branches])
        actions[q] = decisions
        predictions[q] = orders
    pred = dump(OUT / PREDICTIONS, dict(predictions=predictions, actions=actions))
    dump(OUT / SEAL, dict(status='sealed', cases=60, prediction_sha256=pred, pins=pins, source=source,
                         candidate_budget=25, original_exact=dict(uniq=60, npx=60, e180x=60, vt=60),
                         model_sha256=MODEL_SHA, fit=fit, subset_references=spectra, e180x=e180_pins,
                         uniq_original=stats, uniq_library_only=measured_only, timing_scope='No candidate model refit or new spectral prediction. The cached NPX model reproduces the complete observed NPX lists; original weights were not separately exported.'))


def grade(tmp, slug, seal_sha, label_sha):
    from hashlib import sha256

    import pyarrow.parquet as pq
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    RDLogger.DisableLog('rdApp.*')
    file = mounted(slug, SEAL)
    seal = json.loads(payload(file, seal_sha))
    result = json.loads(payload(file.with_name(PREDICTIONS), seal['prediction_sha256']))
    labels = pq.read_table(BytesIO(payload(tmp / 'labels.parquet', label_sha)),
                           columns=['molecule_id', 'truth_key', 'truth_smiles', 'scaffold', 'source']).to_pylist()
    if seal['status'] != 'sealed' or seal['original_exact'] != dict(uniq=60, npx=60, e180x=60, vt=60):
        raise ValueError('The full original cascade was not reproduced')
    if len(labels) != 60 or {r['molecule_id'] for r in labels} != result['predictions'].keys():
        raise ValueError('Incomplete frozen evaluation population')
    identify = identity_function()
    rows = []
    controls = json.loads((tmp / 'controls.json').read_bytes())
    for label in labels:
        q = label['molecule_id']
        truth = identify(label['truth_smiles'])
        if truth is None or truth[0] != label['truth_key']:
            raise ValueError('Unexpected official normalized label')
        order = result['predictions'][q]
        ranks = {k: next((i for i, s in enumerate(slate, 1) if identify(s) == truth), 0) for k, slate in order.items()}
        if ranks['stock'] != controls[q]:
            raise ValueError('Baseline rank did not match independent original scoring')
        rows.append(dict(molecule_id=q, scaffold=label['scaffold'], source=label['source'], **ranks))
    file = OUT / 'uniq_cascade_rows.csv'
    with file.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {'all': {arm: summary(rows, arm, 'stock') for arm in ARMS}}
    for name in sorted({r['source'] for r in rows}):
        selected = [r for r in rows if r['source'] == name]
        groups[name] = {arm: summary(selected, arm, 'stock') for arm in ARMS}
    events = {q: row for q, row in result['actions'].items() if row['original_uniq_head_changed']
              or any(row[arm]['vt'] for arm in ARMS[1:])}
    dump(OUT / 'uniq_cascade_result.json', dict(status='scored', cases=60, prediction_seal_sha256=seal_sha,
         label_sha256=label_sha, rows_sha256=sha256(file.read_bytes()).hexdigest(), groups=groups, events=events,
         known_panel_scope='The original NP60 failure was known before the two fixed policies were evaluated. No NP60 fitting threshold or transfer claim.'))
