"""Compare fixed fragment-frequency weighting across the complete frozen C34 candidate pool."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import zlib

import los_e18057_fpnet_cache as cache_source
import los_full_fingerprint_rerank as original
import los_pubchem_full_source_fingerprint as full_pool
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = cache_source.OWNER
SLUG = 'enveda-075-e18057-c34-fragment-frequency'
BLIND_REF = f'{OWNER}/{SLUG}/1'
INVENTORY = f'{OWNER}/enveda-075-e180-native-adduct-train-inventory/1'
INVENTORY_SPECTRA = 'native_training_spectra.parquet'
BG_SEAL = 'e18057_c34_fragment_frequency_seal.json'
RANKINGS = 'e18057_c34_fragment_frequency_rankings.json'
REPORT = 'e18057_c34_fragment_frequency_score.json'
MIN_DOCS = 12
BIN_DA = .02
MAX_WRONG_DELTA_DA = 10.
VIEWS = ('raw', 'frequency', 'permuted')
MATCHED = ('matched_raw', 'matched_raw_wrong', 'matched_frequency', 'matched_frequency_wrong')
POLICY = (
    'Freeze the exact E18057 original C34 fingerprint coordinates, three models, query mass, '
    'full strict PubChem source, and the original four formula routes. Read peak lists only from identity/scaffold '
    'isolated timsTOF fitting scans. Count fragment presence once per fitting molecule in the same native adduct '
    'and rounded 5 eV band using 0.02 Da bins. Single measured eV and at least twelve fitting molecules are required. '
    'Multiply fragment intensity by a fixed logarithmic weight in [0.5,1] from these molecule counts without changing '
    'm/z, metadata or peak count. The randomized control permutes the exact weights within four intensity strata '
    'per scan with a fixed spectrum-keyed seed. The paired wrong spectrum comes from a different anonymous query '
    'at the exact same adduct and measured eV within 10 Da, with receiving precursor and all other metadata fixed. '
    'Evaluate raw and weighted real-minus-wrong on precisely the same scans. Independently report full-pool top100 '
    'and top25, original top20 plus five new identities, isolated donor controls, and original stock rank parity.'
)


def acquisition_band(adduct, energy):
    if energy is None or len(energy) != 1 or not math.isfinite(energy[0]) or energy[0] < 0:
        return None
    return adduct, int(math.floor(energy[0] / 5. + .5)) * 5


def peak_bins(mz, strength, precursor):
    usable = np.flatnonzero(np.isfinite(mz) & np.isfinite(strength) & (mz > 0) & (strength > 0)
                            & (mz < precursor - BIN_DA))
    return usable, np.floor(mz[usable] / BIN_DA + .5).astype(np.int64)


def background(pins):
    import pyarrow.parquet as pq

    manifest = mounted(INVENTORY.split('/')[1], 'native_training_inventory.json')
    inventory = checked(manifest, pins['inventory'])
    exclusions = inventory['output_asset_exclusion_audit']['E18057']
    if (inventory['status'] != 'inventoried' or inventory['official_rdkit'] != '2026.03.3'
            or (inventory['eligible_native_queries'], inventory['eligible_native_spectra']) != (902, 2424)
            or exclusions != dict(nonempty_generic_scaffold=0, official_identity=0, raw_connectivity=0)
            or inventory['file_hashes'][INVENTORY_SPECTRA] != pins['inventory_spectra']):
        raise ValueError('The background bank does not bind the disjoint measured E180 inventory')
    path = manifest.with_name(INVENTORY_SPECTRA)
    if digest(path) != pins['inventory_spectra']:
        raise ValueError('The measured fitting spectra changed')
    columns = ['molecule_id', 'split', 'adduct', 'instrument_type', 'collision_energy_ev', 'precursor_mz',
               'ms2_mzs', 'ms2_normalized_intensities']
    table = pq.read_table(path, columns=columns).to_pylist()
    if (len(table) != 2424 or len({row['molecule_id'] for row in table}) != 902
            or any(row['instrument_type'] != 'timsTOF' for row in table)):
        raise ValueError('Unexpected measured timsTOF background sample')
    docs = defaultdict(lambda: defaultdict(set))
    for row in table:
        band = acquisition_band(row['adduct'], row['collision_energy_ev'])
        if row['split'] != 'train' or band is None:
            continue
        mz = np.asarray(row['ms2_mzs'], dtype=np.float64)
        it = np.asarray(row['ms2_normalized_intensities'], dtype=np.float64)
        _, bins = peak_bins(mz, it, row['precursor_mz'])
        if len(bins):
            docs[band][row['molecule_id']].update(bins.tolist())
    frequencies = {}
    for band, members in sorted(docs.items()):
        count = Counter(bin_id for membership in members.values() for bin_id in membership)
        frequencies[band] = len(members), count
    return frequencies


def reweight(scan, background_item, permutation_seed=None):
    n_docs, frequency = background_item
    if n_docs < MIN_DOCS:
        return scan, False, 0
    it = scan['it']
    use, bins = peak_bins(scan['mz'], it, scan['prec'])
    weights = 1. - .5 * np.log1p([frequency.get(k, 0) for k in bins]) / math.log1p(n_docs)
    affected = int(np.count_nonzero(weights < 1.))
    if not affected:
        return scan, True, 0
    if permutation_seed is not None:
        rng = np.random.default_rng(permutation_seed)
        for stratum in np.array_split(np.argsort(it[use], kind='stable'), 4):
            weights[stratum] = rng.permutation(weights[stratum])
    weighted = it.copy()
    weighted[use] *= weights
    return dict(scan, it=weighted), True, affected


def native_model_and_queries(cache, ids, original_logits, bits):
    import torch
    from casmi import fpnet, chem

    model, = (path for path in inputs.rglob('fpnet_0.pt') if path.parent.name == 'casmi26-v3-models'
              and ASSETS.split('/')[1] in path.parts)
    fold = mounted(FOLD.split('/')[1], 'fpnet_fold0.pt')
    checkpoints = [model, model.with_name('fpnet_1.pt'), fold]
    if (any(digest(path) != cache['source']['checkpoints'][path.name] for path in checkpoints)
            or digest(fold.with_name('fp_bits.npy')) != cache['source']['fold_ordered_bits_sha256']
            or not np.array_equal(bits, np.load(fold.with_name('fp_bits.npy'), allow_pickle=False))):
        raise ValueError('Native C34 FPNet weights or coordinate order changed')
    torch.set_num_threads(4)
    bank = fpnet.ModelBank(list(map(str, checkpoints)), device='cpu')
    if bank.nbits != N_BITS or any(model.nbits != N_BITS for model in bank.models):
        raise ValueError('Native C34 weights have a different feature width')
    blind = mounted(BLIND.split('/')[1], 'blind_manifest.json')
    manifest = checked(blind, QUERY_MANIFEST)
    queries = blind.with_name('test.parquet')
    source = mounted(C34.split('/')[1], 'e180_confirm_seal.json')
    source_seal = checked(source, C34_SEAL)
    archive = checked(source.with_name('pc_lists.json'), C34_LISTS)
    if (manifest['files']['test.parquet'] != QUERY_PIN or digest(queries) != QUERY_PIN
            or manifest['molecules'] != len(ids) or manifest['spectra'] != 201
            or source_seal['blind_manifest_sha256'] != QUERY_MANIFEST):
        raise ValueError('Original native C34 anonymous source changed')
    groups = observations(queries, archive, chem)
    extra = pd.read_parquet(queries, columns=['molecule_id', 'spectrum_id', 'instrument_type', 'adduct',
                                             'collision_energy_ev', 'precursor_mz'])
    metadata = {}
    for mid, group in extra.groupby('molecule_id', sort=False):
        metadata[mid] = list(group.itertuples(index=False))
    if (list(groups) != ids or list(metadata) != ids or sum(map(len, groups.values())) != 201
            or len(extra) != 201 or extra.spectrum_id.nunique() != 201
            or set(extra.instrument_type) != {'timsTOF'}):
        raise ValueError('The labelling-free queries, ordered spectra or instruments changed')
    recomputed = np.stack([molecule_logits(bank, groups[mid]) for mid in ids])
    difference = float(np.max(np.abs(recomputed - original_logits)))
    if not math.isfinite(difference) or difference > 5e-5:
        raise ValueError('CPU recomputation failed untouched native C34 query vector parity')
    return bank, groups, metadata, difference


def vectors_for_queries(bank, groups, metadata, frequencies, original_logits, ids):
    entries = []
    for mid in ids:
        for scan, row in zip(groups[mid], metadata[mid], strict=True):
            if scan['adduct'] != row.adduct or scan['prec'] != float(row.precursor_mz):
                raise ValueError('Native query rows changed order')
            blob = sha256(scan['mz'].astype('<f8').tobytes() + scan['it'].astype('<f8').tobytes()).digest()
            entries.append((mid, scan, row.spectrum_id, row.collision_energy_ev, blob))
    vectors, support = {}, {}
    by = defaultdict(list)
    for item in entries:
        by[item[0]].append(item)
    for i, mid in enumerate(ids):
        scans = defaultdict(list)
        bands, donors = Counter(), set()
        pairs, changed, permuted_peaks = [], 0, 0
        for _, scan, sid, energy, blob in by[mid]:
            band = acquisition_band(scan['adduct'], energy)
            bank_entry = frequencies.get(band, (0, {}))
            weighted, enabled, count = reweight(scan, bank_entry)
            seed = int.from_bytes(sha256(('enveda-bg-v1/' + str(sid)).encode()).digest()[:8], 'big')
            permuted, _, _ = reweight(scan, bank_entry, seed)
            scans['frequency'].append(weighted)
            scans['permuted'].append(permuted)
            if not enabled:
                continue
            bands[f'{band[0]}@{band[1]}eV'] += 1
            changed += count
            permuted_peaks += int(np.count_nonzero(weighted['it'] != permuted['it']))
            options = [(abs(other['prec'] - scan['prec']), other_sid, other_mid, other)
                       for other_mid, other, other_sid, other_energy, other_blob in entries
                       if other_mid != mid and other['adduct'] == scan['adduct'] and other_energy is not None
                       and tuple(other_energy) == tuple(energy) and other_blob != blob
                       and abs(other['prec'] - scan['prec']) <= MAX_WRONG_DELTA_DA]
            if options:
                delta, _, other_mid, other = min(options, key=lambda item: item[:3])
                wrong = dict(scan, mz=other['mz'], it=other['it'])
                wrong_weighted, _, _ = reweight(wrong, bank_entry)
                scans['matched_raw'].append(scan)
                scans['matched_raw_wrong'].append(wrong)
                scans['matched_frequency'].append(weighted)
                scans['matched_frequency_wrong'].append(wrong_weighted)
                donors.add(other_mid)
                pairs.append(delta)
        vectors[mid] = {'raw': original_logits[i]}
        for view in (*VIEWS[1:], *MATCHED):
            if scans[view]:
                logits = (original_logits[i] if view in VIEWS and not changed else molecule_logits(bank, scans[view]))
                if logits.shape != (N_BITS,) or not np.isfinite(logits).all():
                    raise ValueError('Native C34 returned an invalid query vector')
                vectors[mid][view] = logits
        if set(vectors[mid]) != set((*VIEWS, *MATCHED) if pairs else VIEWS):
            raise ValueError('Paired acquisitions were not used symmetrically')
        support[mid] = dict(scans=len(by[mid]), supported_scans=sum(bands.values()),
                            bands=dict(sorted(bands.items())), reweighted_peaks=changed,
                            permuted_peaks=permuted_peaks, matched_scans=len(pairs),
                            matched_within_point1Da=sum(delta <= .1 for delta in pairs),
                            max_wrong_delta_Da=max(pairs, default=0.), donors=sorted(donors))
    return vectors, support


def rank_all(candidates, ids, masses, proposals, weights, bits, chem):
    from time import monotonic

    started = monotonic()
    identify = identity_function()
    active_routes = defaultdict(list)
    for i, mid in enumerate(ids):
        for formula in sorted({formula for names in proposals[mid].values() for formula in names}):
            active_routes[formula].append(i)
    matrices = {mid: np.stack([val for key, val in weights[mid].items() if key != 'raw']) for mid in ids}
    spectra_views = {mid: tuple(weights[mid]) for mid in ids}
    buckets = {mid: defaultdict(lambda: defaultdict(list)) for mid in ids}
    scope = dict(distinct_literals=0, query_literal_scores=0, unscoreable_distinct_literals=0)
    for formula, literal_rows in candidates.items():
        for cid, literal in literal_rows:
            props = chem.mol_props(literal)
            raw = chem.raw_fingerprint(literal)
            scope['distinct_literals'] += 1
            if props is None or props[0] != formula or not math.isfinite(props[1]):
                raise ValueError('Strict PubChem candidate differs from the original C34 chemistry')
            if raw is None:
                scope['unscoreable_distinct_literals'] += 1
                continue
            if raw.shape != (chem.FP_RAW_BITS,) or raw.dtype != np.uint8:
                raise ValueError('Changed original raw fingerprint dimensions')
            active = raw[bits].astype(np.float32)
            for i in active_routes[formula]:
                if not within_native(props[1], masses[i]):
                    continue
                mid = ids[i]
                raw_score = float(active @ weights[mid]['raw'])
                variants = matrices[mid] @ active
                scores = (raw_score, *map(float, variants))
                if not all(map(math.isfinite, scores)):
                    raise ValueError('Nonfinite C34 views for the common native candidate')
                for view, score in zip(spectra_views[mid], scores, strict=True):
                    buckets[mid][formula][view].append((score, cid, literal))
                scope['query_literal_scores'] += 1
            if scope['distinct_literals'] % 100_000 == 0:
                print(json.dumps(scope, allow_nan=False), flush=True)
    rankings = {}
    for mid in ids:
        cases = {}
        for arm, formulas in proposals[mid].items():
            per_view = {}
            for view in spectra_views[mid]:
                joined = [row for formula in formulas for row in buckets[mid][formula][view]]
                ranked, _ = best_unique(joined, identify)
                per_view[view] = ranked
            width = sum(len(buckets[mid][formula]['raw']) for formula in formulas)
            cases[arm] = dict(scoreable=width, views=per_view)
        rankings[mid] = cases
    return rankings, dict(scope, feature_and_rank_seconds=monotonic() - started)


def predict(pins):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    ids, original_logits, bits, masses, proposals, cache = frozen_inputs(pins['base'])
    source, candidates, literals = read_candidates(pins['base'], proposals)
    stock, stock_pin = original_stock()
    if set(stock) != set(ids) or rdBase.rdkitVersion != '2026.03.3' or not np.isfinite(original_logits).all():
        raise ValueError('Unexpected baseline chemistry, frozen roster or raw vectors')
    chem_path, = (path for path in inputs.rglob('chem.py') if path.parent.name == 'casmi'
                  and ASSETS.split('/')[1] in path.parts and 'casmi26-v3-models' in path.parts)
    source_code = chem_path.parent
    if (source_code.name != 'casmi'
            or any(digest(source_code / name) != pin for name, pin in cache['source']['runtime_source_sha256'].items())):
        raise ValueError('The original C34 code sources changed')
    sys.path.insert(0, str(source_code.parent))
    from casmi import chem

    if len(bits) != N_BITS or bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS:
        raise ValueError('Exact C34 fingerprint coordinates do not match chemistry')
    bank, groups, metadata, difference = native_model_and_queries(cache, ids, original_logits, bits)
    background_bank = background(pins)
    vectors, support = vectors_for_queries(bank, groups, metadata, background_bank, original_logits, ids)
    rankings, runtime = rank_all(candidates, ids, masses, proposals, vectors, bits, chem)
    if runtime['distinct_literals'] != len(literals) or source['output_rows'] != 856464:
        raise ValueError('The full C34 PubChem source was not scored')
    pin = emit(out / RANKINGS, dict(rankings=rankings, support=support))
    strata = {f'{ion}@{ev}eV': dict(molecules=n, bins=len(count), eligible=n >= MIN_DOCS)
              for (ion, ev), (n, count) in sorted(background_bank.items())}
    summary = dict(status='sealed', competition_submission=False, no_labels=True, cases=len(ids), scans=201,
                   policy=POLICY, inputs=pins, original_stock_sha256=stock_pin,
                   source_file_sha256=source['sha256'], source_rows=source['output_rows'],
                   raw_vector_max_error=difference, rankings_sha256=pin, strata=strata, runtime=runtime,
                   weighted_cases=sum(bool(item['supported_scans']) for item in support.values()),
                   weighted_scans=sum(item['supported_scans'] for item in support.values()),
                   matched_cases=sum(bool(item['matched_scans']) for item in support.values()),
                   matched_scans=sum(item['matched_scans'] for item in support.values()),
                   impacted_peaks=sum(item['reweighted_peaks'] for item in support.values()),
                   shuffled_peaks=sum(item['permuted_peaks'] for item in support.values()))
    emit(out / BG_SEAL, summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


def compare(rows, variant, baseline):
    if not rows:
        return dict(cases=0)
    left = np.asarray([row[variant] for row in rows], dtype=np.int32)
    right = np.asarray([row[baseline] for row in rows], dtype=np.int32)
    gain = {}
    for label, column, cutoff in (('top25', 0, 25), ('top100', 0, 100), ('protected_top25', 1, 25)):
        chosen = (left[:, column] > 0) & (left[:, column] <= cutoff)
        control = (right[:, column] > 0) & (right[:, column] <= cutoff)
        gain[label] = dict(hits=int(chosen.sum()), baseline_hits=int(control.sum()),
                           gained=int((chosen & ~control).sum()), lost=int((control & ~chosen).sum()))
    left_rr = reciprocal(left)
    right_rr = reciprocal(right)
    paired = left_rr - right_rr
    return dict(cases=len(rows), **gain, mrr25=float(left_rr[:, 0].mean()),
                baseline_mrr25=float(right_rr[:, 0].mean()), delta_mrr25=float(paired[:, 0].mean()),
                paired_scaffold_ci95=interval(paired[:, 0]), protected_mrr25=float(left_rr[:, 1].mean()),
                protected_delta_mrr25=float(paired[:, 1].mean()),
                protected_paired_scaffold_ci95=interval(paired[:, 1]))


def reciprocal(array):
    return np.where((array > 0) & (array <= 25), 1. / np.maximum(array, 1), 0.)


def interval(paired):
    draw = np.random.default_rng(20261130).integers(0, len(paired), size=(2000, len(paired)))
    return np.quantile(paired[draw].mean(1), [.025, .975]).tolist()


def matched_scores(group):
    contrasts = (('matched_raw', 'matched_raw_wrong'), ('matched_frequency', 'matched_frequency_wrong'),
                 ('matched_frequency', 'matched_raw'), ('matched_frequency_wrong', 'matched_raw_wrong'))
    scored = {real + '_vs_' + wrong: compare(group, real, wrong) for real, wrong in contrasts}
    if group:
        columns = np.array([[item[view][0] for view in MATCHED] for item in group], dtype=np.int32)
        raw, raw_wrong, weighted, weighted_wrong = reciprocal(columns).T
        gap = (weighted - weighted_wrong) - (raw - raw_wrong)
        scored['extra_real_vs_wrong_signal'] = dict(cases=len(group), delta_mrr25=float(gap.mean()),
                                                   paired_scaffold_ci95=interval(gap))
    return scored


def grade(pins, blind_pin):
    from functools import lru_cache

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The independent grade must use the competition metric RDKit')
    prediction_path = mounted(BLIND_REF.split('/')[1], BG_SEAL)
    prediction = checked(prediction_path, blind_pin)
    kept = {key: pins[key] for key in ('base', 'inventory', 'inventory_spectra')}
    if (prediction['status'] != 'sealed' or prediction['policy'] != POLICY or prediction['inputs'] != kept
            or prediction['cases'] != 57 or prediction['scans'] != 201 or not prediction['no_labels']
            or prediction['competition_submission'] is not False):
        raise ValueError('The detached grade must use the completed exact blind prediction')
    pack = checked(prediction_path.with_name(RANKINGS), prediction['rankings_sha256'])
    ids, _, _, masses, proposals, cache = frozen_inputs(pins['base'])
    source, _, candidates = read_candidates(pins['base'], proposals)
    legacy_path = mounted(pins['baseline_ref'].split('/')[1], LEGACY_SEAL)
    legacy = checked(legacy_path, pins['baseline_pin'])
    previous = checked(legacy_path.with_name(LEGACY_RANKINGS), legacy['rankings_sha256'])
    stock, stock_pin = original_stock()
    if (legacy['inputs'] != pins['base'] or legacy['cache_array_sha256'] != cache['logits_sha256']
            or stock_pin != prediction['original_stock_sha256'] or stock_pin != legacy['stock_payload_sha256']
            or source['sha256'] != prediction['source_file_sha256'] or source['sha256'] != legacy['source_file_sha256']
            or prediction['source_rows'] != 856464 or prediction['runtime']['distinct_literals'] != len(candidates)
            or any(set(ids) != set(group) for group in (stock, previous, pack['support'], pack['rankings']))):
        raise ValueError('Legacy full-pool control, source bytes, and sealed new rankings must align')
    label_path = mounted(pins['label_ref'].split('/')[1], 'labels.parquet')
    if digest(label_path) != pins['label_pin']:
        raise ValueError('Independent truth changed')
    labels = pq.read_table(label_path, columns=['molecule_id', 'truth_smiles', 'truth_key', 'heavy',
                                               'generic_murcko']).to_pylist()
    lookup = {item['molecule_id']: item for item in labels}
    if len(labels) != 57 or lookup.keys() != set(ids) or len({r['generic_murcko'] for r in labels}) != 57:
        raise ValueError('The independent label roster must remain one case per scaffold')
    identify = identity_function()

    @lru_cache(maxsize=100_000)
    def exact_mass(name):
        mol = Chem.MolFromSmiles(name)
        return float(CalcExactMolWt(mol)) if mol is not None else np.nan

    rows = {route: [] for route in ARMS}
    old_rr, scoreable, paired_cases, stock_hits = [], Counter(), 0, 0
    for i, mid in enumerate(ids):
        item, support = lookup[mid], pack['support'][mid]
        expected = (item['truth_key'], tuple(tuple(p) for p in json.loads(item['heavy'])))
        if identify(item['truth_smiles']) != expected:
            raise ValueError('Canonical independent truth does not bind the archived key')
        stock_rank = first_rank(stock[mid], expected, identify)
        stock_hits += bool(stock_rank)
        old_rr.append(1. / stock_rank if stock_rank else 0.)
        donors = support['donors']
        treatment = set((*VIEWS, *MATCHED)) if support['matched_scans'] else set(VIEWS)
        paired = bool(donors) and all(
            other != mid and other in lookup and lookup[other]['truth_key'] != item['truth_key']
            and lookup[other]['generic_murcko'] != item['generic_murcko'] for other in donors)
        paired_cases += paired
        if set(pack['rankings'][mid]) != set(ARMS):
            raise ValueError('The original formulas changed during blind ranking')
        for route in ARMS:
            route_item, legacy_item = pack['rankings'][mid][route], previous[mid][route]['native_10ppm']
            width = route_item['scoreable']
            archived = legacy_item['full_top100']
            raw = route_item['views']['raw']
            raw_order = [(record['smiles'], record['source_ordinal']) for record in raw]
            old_order = [(record['smiles'], record['source_ordinal']) for record in archived]
            if (width != legacy_item['scoreable'] or set(route_item['views']) != treatment
                    or raw_order != old_order or any(not math.isclose(now['full_score'], then['full_score'],
                        rel_tol=1e-6, abs_tol=1e-4) for now, then in zip(raw, archived, strict=True))):
                raise ValueError('The untouched original raw C34 pool and ordering did not reproduce exactly')
            scoreable[route] += width
            result = dict(covered=bool(support['reweighted_peaks']), paired=paired, stock_rank=stock_rank,
                          strict_pair=paired and support['max_wrong_delta_Da'] <= .1)
            allowed = set(proposals[mid][route])
            for variant, records in route_item['views'].items():
                names = [rec['smiles'] for rec in records]
                keys = {identify(name) for name in names}
                order = [(-record['full_score'], record['source_ordinal'], record['smiles']) for record in records]
                if (len(records) > min(FULL_LIMIT, width) or None in keys or len(keys) != len(records)
                        or order != sorted(order)):
                    raise ValueError('Candidate scores or normalized identities became invalid')
                for record in records:
                    literal, cid, score = record['smiles'], record['source_ordinal'], record['full_score']
                    formula, ref_cid = candidates.get(literal, (None, None))
                    if (formula not in allowed or cid != ref_cid or not math.isfinite(score)
                            or not within_native(exact_mass(literal), masses[i])):
                        raise ValueError('A ranked literal is outside the pinned native mass and formula source')
                protected = conservative(stock[mid], names, identify)
                result[variant] = (first_rank(names, expected, identify), first_rank(protected, expected, identify))
            rows[route].append(result)
    if stock_hits != 1 or not math.isclose(sum(old_rr) / 57, 0.0043859649122807015, rel_tol=0., abs_tol=1e-12):
        raise ValueError('Independent stock truth must reproduce the original terminal MRR@25')
    by_route = {}
    for route, items in rows.items():
        groups = dict(all=items, stock_misses=[i for i in items if not i['stock_rank']],
                      reweighted_misses=[i for i in items if not i['stock_rank'] and i['covered']])
        groups = {name: {val + '_vs_' + control: compare(group, val, control)
                         for val, control in (('frequency', 'raw'), ('permuted', 'raw'), ('frequency', 'permuted'))}
                  for name, group in groups.items()}
        groups['matched'] = matched_scores([row for row in items if row['paired']])
        groups['matched_all_at_most_point1Da'] = matched_scores([row for row in items if row['strict_pair']])
        by_route[route] = groups
    result = dict(status='scored', competition_submission=False, no_individual_rows=True, policy=POLICY,
                  cases=57, scans=201, original_rank_parity=57, stock_hits=stock_hits, stock_misses=57-stock_hits,
                  stock_mrr25=sum(old_rr) / 57, baseline_rankings_parity=57 * len(ARMS),
                  weighted_cases=prediction['weighted_cases'], weighted_scans=prediction['weighted_scans'],
                  matched_cases=paired_cases, scoreable_query_literals_by_route=dict(scoreable),
                  blind_seal_sha256=blind_pin, groups=by_route)
    emit(out / REPORT, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def native_helper(donor):
    notebook = json.loads(cache_source.checked(donor, cache_source.DONOR_PIN).read_bytes())
    wrapper = cache_source.literals(''.join(notebook['cells'][4]['source']), 'FROZEN_B64', 'FROZEN_SHA256')
    inner = zlib.decompress(base64.b64decode(wrapper['FROZEN_B64']))
    if sha256(inner).hexdigest() != wrapper['FROZEN_SHA256']:
        raise ValueError('The exact original C34 notebook failed its inner source seal')
    cell = ''.join(json.loads(inner)['cells'][34]['source'])
    native = cache_source.function(cache_source.literals(cell, 'CORE')['CORE'], 'molecule_logits')
    if (sha256(cell.encode()).hexdigest(), sha256(native.encode()).hexdigest()) != (
            cache_source.CELL_PIN, cache_source.HELPER_PIN):
        raise ValueError('The original C34 helper source changed')
    return native


def build(stage, out, donor=None, blind_pin=None, blind_version=1):
    refs = ROOT / 'data/references'
    prior = json.loads((refs / '075-e18057-pubchem-full-source-fingerprint-2026-11-29.json').read_bytes())
    bank = json.loads((refs / '075-e180-native-adduct-train-inventory-2026-11-28.json').read_bytes())
    control = json.loads((refs / '075-0511-e18057-confirmation-2026-11-28.json').read_bytes())
    base = prior['prediction']['inputs']
    mounts = [base['strict_ref'], base['cache_ref'], base['proposal_ref'], cache_source.C34]
    if (prior['status'] != 'SCORED' or prior['prediction']['distinct_literals'] != 856463
            or prior['prediction']['source_rows'] != 856464 or bank['job'] != INVENTORY
            or bank['status'] != 'INVENTORIED' or bank['job_status'] != 'COMPLETE'
            or bank['result']['output_asset_exclusion_audit']['E18057'] != dict(
                nonempty_generic_scaffold=0, official_identity=0, raw_connectivity=0)
            or control['gpu']['ref'] != cache_source.C34 or base['c34'] != cache_source.C34_SEAL
            or any(not re.fullmatch(rf'{OWNER}/[a-z0-9-]+/[1-9][0-9]*', ref) for ref in mounts)):
        raise ValueError('One of the exact same-account frozen inputs is not verified')
    pins = dict(base=base, inventory=bank['result_sha256'],
                inventory_spectra=bank['result']['file_hashes'][INVENTORY_SPECTRA])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    shared = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit'))
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
    constants = {name: getattr(original, name) for name in (
        'ASSETS', 'C34', 'C34_SEAL', 'QUERY_MANIFEST', 'QUERY_PIN', 'ARRAY', 'BIT_PIN', 'N_BITS', 'SEAL',
        'E180_PINS', 'PROPOSAL_FILE', 'PROPOSAL_SEAL', 'CASES', 'ARMS', 'FULL_LIMIT', 'STOCK_LIMIT', 'STOCK_HEAD',
        'PPM', 'STOCK_FILE')}
    constants.update({name: getattr(full_pool, name) for name in (
        'CORPUS_SHA', 'MAX_CID', 'SOURCE_ROWS', 'HEADER', 'MAX_ROW_BYTES', 'OUTPUT', 'STRICT_SEAL_FILE')})
    constants.update({name: globals()[name] for name in (
        'BLIND_REF', 'INVENTORY', 'INVENTORY_SPECTRA', 'BG_SEAL', 'RANKINGS', 'REPORT', 'MIN_DOCS', 'BIN_DA',
        'MAX_WRONG_DELTA_DA', 'VIEWS', 'MATCHED', 'POLICY')})
    constants['BLIND_REF'] = f'{OWNER}/{SLUG}/{blind_version}'
    common_functions = (full_pool.DigestReader, original.frozen_inputs, full_pool.read_candidates,
                        original.original_stock, original.within_native)
    datasets = [common['WHEEL'] + '/1']
    if stage == 'predict':
        if donor is None or blind_pin:
            raise ValueError('Blind prediction requires only the original notebook source')
        mounts.extend((cache_source.BLIND, INVENTORY))
        datasets.extend((cache_source.ASSETS + '/9', cache_source.FOLD + '/5'))
        constants.update(BLIND=cache_source.BLIND, FOLD=cache_source.FOLD, C34_LISTS=cache_source.C34_LISTS)
        observation_source = (HERE.parent / 'virtual_np/score.py').read_text()
        constants.update(cache_source.literals(observation_source, 'SPECTRUM_FIELDS'))
        body = (cache_source.function(observation_source, 'observations'), native_helper(donor),
                *map(getsource, (*common_functions, acquisition_band, peak_bins, background, reweight,
                                 native_model_and_queries, vectors_for_queries, original.best_unique, rank_all, predict)),
                f'predict({pins!r})')
        slug, terminal, timeout = SLUG, BG_SEAL, 5000
    elif stage == 'grade':
        if donor is not None or not re.fullmatch(r'[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Independent grade requires only the exact completed blind seal')
        pins.update(baseline_ref=prior['predict_ref'], baseline_pin=prior['prediction_pin'],
                    label_ref=control['selection'], label_pin=control['labels_sha256'])
        mounts.extend((constants['BLIND_REF'], pins['baseline_ref'], pins['label_ref']))
        constants.update(LEGACY_SEAL=full_pool.PREDICTION_SEAL, LEGACY_RANKINGS=full_pool.PREDICTIONS)
        body = (*map(getsource, (*common_functions, original.first_rank, original.conservative, reciprocal, interval,
                                 compare, matched_scores, grade)),
                f'grade({pins!r}, {blind_pin!r})')
        slug, terminal, timeout = SLUG + '-score', REPORT, 1600
    else:
        raise ValueError('Unknown fragment-frequency experiment stage')
    program = '\n\n'.join((
        "import io,json,math,os,subprocess,sys\nfrom collections import Counter,defaultdict\n"
        "from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'",
        common['METRIC_BOOTSTRAP'], 'import numpy as np\nimport pandas as pd',
        '\n'.join(f'{name}={value!r}' for name, value in constants.items()), shared, identity, *body, '',
    ))
    compile(program, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    dataset_sources=datasets, competition_sources=[], docker_image=common['IMAGE'])
    report = write_package(out, metadata, program.encode(), dict(output=terminal, remote_timeout_seconds=timeout,
                                                                 labels_mounted=stage == 'grade'))
    if stage == 'predict':
        report['ref'] = constants['BLIND_REF']
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--donor', type=Path)
    parser.add_argument('--blind-pin')
    parser.add_argument('--blind-version', type=int, choices=(1, 2), default=1)
    print(json.dumps(build(**vars(parser.parse_args())), ensure_ascii=False))
