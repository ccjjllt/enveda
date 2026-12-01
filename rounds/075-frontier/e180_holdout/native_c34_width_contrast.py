"""Learn a spectrum contrast on complete, scaffold-disjoint C34 development windows."""

import argparse
import base64
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
import zlib


OWNER = 'jiyujia'
SLUG = 'enveda-075-native-c34-width-contrast'
CHANNELS = ('[M+NH4]+', '[M-H2O+H]+')
PILOT_SEED = 'enveda-075-native-c34-fullwidth-hard-decoys'
PER_TERTILE = {'train': 10, 'validation': 4}
NEGATIVE_SLICE = 24
OUTPUT = 'native_c34_width_contrast.json'
DECK = 'native_c34_width_contrast_weights.json'
POLICY = (
    'On two native measured ions, skip the two pilot windows in each frozen fold/adduct/width tertile. '
    'Scan all PubChem index rows in each new 10 ppm window, applying the exact development formula, '
    'official metric identity and inherited historical, benchmark, raw-alias and scaffold exclusions. '
    'Use one deterministic first fingerprintable PubChem representation per accepted identity, independent '
    'of spectrum; an exact PubChem witness is required for the true candidate. Remove validation formula '
    'overlap with selected training. Keep a common candidate universe under the true and a measured wrong '
    'same-fold/adduct spectrum from another formula and scaffold group within 10 Da. Learn nonnegative '
    'weights for prevalence-banded signed and clipped C34 evidence. Train on the union of raw true-spectrum '
    'top 24, raw wrong-spectrum top 24, and hash-selected 24 negatives, with equal query weighting. Compare '
    'an authentic-only paired loss with one adding a true-minus-wrong gap loss. Report both on the entire '
    'eligible validation candidate set. Candidate membership is conditional on the measured neutral formula, '
    'with no benchmark labels used for training or candidate choice. This is a development experiment.'
)


class WindowBytes:
    """Read a slice of one contiguous mapped window by its original byte offsets."""

    def __init__(self, encoded, start, stop):
        self.start = start
        self.stop = stop
        self.data = memoryview(encoded[start:stop].tobytes())

    def __getitem__(self, item):
        if item.step not in (None, 1) or not self.start <= item.start <= item.stop <= self.stop:
            raise ValueError('The SMILES offset escaped the physical window')
        return self.data[item.start-self.start:item.stop-self.start]


def scan_window(row, stores, formula):
    from native_pool import scan_sample

    buffers = []
    for (tier, masses, offsets, encoded), span in zip(stores, row['positions'], strict=True):
        if not isinstance(span, range) or span.step != 1:
            raise ValueError('A scheduled window is not a complete contiguous index range')
        if span:
            encoded = WindowBytes(encoded, int(offsets[span.start]), int(offsets[span.stop]))
        buffers.append((tier, masses, offsets, encoded))
    counts = Counter()
    return scan_sample(row, buffers, formula, {}, counts, float('inf')), counts


def init_scan_worker(stores):
    global _scan_stores
    _scan_stores = stores


def scan_worker(task):
    row, formula = task
    return scan_window(row, _scan_stores, formula)


def schedule(windows, feature_rows, stores, shifts, pool):
    from native_pool import stable

    grouped = defaultdict(list)
    for row in windows:
        key = row['molecule_id'], row['adduct']
        if key not in feature_rows or key[1] not in CHANNELS or not row['truth_in_10ppm']:
            continue
        feature = feature_rows[key][1]
        if (feature['split'], feature['neutral_formula']) != (row['split'], pool[key[0]]['neutral_formula']):
            raise ValueError('Frozen query and feature strata disagree')
        center = row['measured_neutral_mass_da']
        tolerance = (center + shifts[key[1]]) * 1e-5
        lower, upper = center - tolerance, center + tolerance
        spans = [(int(mass.searchsorted(lower)), int(mass.searchsorted(upper, side='right')))
                 for _, mass, _, _ in stores]
        count = sum(stop - start for start, stop in spans)
        if count:
            grouped[row['split'], key[1]].append(dict(row, lower=lower, upper=upper, raw_count=count,
                                                       positions=[range(a, b) for a, b in spans]))
    expected = {(split, ion) for split in PER_TERTILE for ion in CHANNELS}
    if grouped.keys() != expected:
        raise ValueError('Missing frozen native fold or ion')

    selected, exclusions = [], Counter()
    train_formulas = set()
    for split in PER_TERTILE:
        for ion in CHANNELS:
            rows = sorted(grouped[split, ion], key=lambda r: (r['raw_count'], r['molecule_id']))
            for tertile in range(3):
                part = rows[len(rows)*tertile//3:len(rows)*(tertile+1)//3]
                ranked = sorted(part, key=lambda row: stable(PILOT_SEED, row['molecule_id'], row['adduct']))
                fresh = ranked[2:]
                if split == 'validation':
                    fresh = [row for row in fresh if feature_rows[row['molecule_id'], ion][1]['neutral_formula']
                             not in train_formulas]
                    exclusions['validation_shared_training_formula'] += len(ranked[2:]) - len(fresh)
                for row in fresh[:PER_TERTILE[split]]:
                    meta = feature_rows[row['molecule_id'], ion][1]
                    selected.append(dict(row, width_tertile=tertile))
                    if split == 'train':
                        train_formulas.add(meta['neutral_formula'])
    return selected, dict(exclusions)


def donor_index(roster, meta, qualified):
    distance, index = min(
        ((abs(float(meta['measured_neutral_mass_da']) - float(peer['measured_neutral_mass_da'])), i)
         for i, peer in enumerate(roster)
         if (peer['molecule_id'], peer['adduct']) in qualified
         and peer['adduct'] == meta['adduct'] and peer['split'] == meta['split']
         and peer['neutral_formula'] != meta['neutral_formula'] and peer['split_group'] != meta['split_group']),
        default=(float('inf'), None),
    )
    return index if distance <= 10 else None


def spectrum_features(packed, n_bits, spectra):
    import numpy as np

    counts = np.zeros(n_bits, np.float64)
    batches = [slice(i, i + 512) for i in range(0, len(packed), 512)]
    for batch in batches:
        counts += np.unpackbits(packed[batch], axis=1, count=n_bits, bitorder='big').sum(axis=0)
    prevalence = counts / len(packed)
    bands = np.digitize(prevalence, [.05, .25, .75])
    projections = []
    for spectrum in spectra:
        values = spectrum.astype(np.float64)
        clip = 2. * np.median(np.abs(values))
        matrix = np.stack([np.where(bands == b, v, 0.) for v in (values, np.clip(values, -clip, clip))
                           for b in range(4)], axis=1)
        constant = prevalence @ matrix
        evidence = np.concatenate([
            np.unpackbits(packed[batch], axis=1, count=n_bits, bitorder='big') @ matrix - constant
            for batch in batches
        ])
        raw = evidence[:, :4].sum(axis=1)
        scale = max(float(raw.std()), 1e-8)
        projections.append((raw / scale, evidence / scale))
    return projections


def fit_weights(examples, contrast):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    def losses(margin, features):
        return float(np.logaddexp(0., -margin).mean()), -(expit(-margin) @ features) / len(margin)

    def value(weights):
        cost = 0.
        gradient = np.zeros(8)
        for real, relative in examples:
            raw, parts = real
            term, grad = losses(raw + parts @ weights, parts)
            if contrast and relative is not None:
                wrong_raw, wrong_parts = relative
                gap_parts = parts - wrong_parts
                aux, extra = losses(raw - wrong_raw + gap_parts @ weights - .25, gap_parts)
                term += .35 * aux
                grad += .35 * extra
            cost += term
            gradient += grad
        penalty = .12
        return cost / len(examples) + penalty * (weights @ weights), (
            gradient / len(examples) + 2. * penalty * weights)

    result = minimize(value, np.zeros(8), jac=True, bounds=[(0., 2.)] * 8, method='L-BFGS-B')
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f'No finite development fit: {result.message}')
    return result.x, int(result.nit)


def summarize(scored, weights):
    import numpy as np

    def rank(view, correction):
        raw, parts = view
        scores = raw if correction is None else raw + parts @ correction
        return 1 + int(np.count_nonzero(scores[1:] >= scores[0]))

    def stats(ranks):
        return dict(queries=len(ranks), mrr=float(np.mean(1. / np.array(ranks))) if ranks else None,
                    top1=sum(x == 1 for x in ranks), top10=sum(x <= 10 for x in ranks),
                    top25=sum(x <= 25 for x in ranks))

    result = {}
    for ion in CHANNELS:
        subset = [item for item in scored if item[0] == ion]
        pairs = [item for item in subset if item[2] is not None]
        result[ion] = {}
        for label, correction in weights.items():
            live = [rank(item[1], correction) for item in subset]
            real_paired = [rank(item[1], correction) for item in pairs]
            wrong = [rank(item[2], correction) for item in pairs]
            differences = [1. / a - 1. / b for a, b in zip(real_paired, wrong, strict=True)]
            result[ion][label] = dict(real=stats(live), real_on_pairs=stats(real_paired), wrong=stats(wrong),
                                     paired_real_minus_wrong=float(np.mean(differences)) if differences else None)
    return result


def run(inputs, output, scratch):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import os
    import sys
    import inventory as original
    import native_census as census
    import numpy as np
    import pyarrow.parquet as pq
    from native_pool import CHEM_PIN, load_safe_inventory, scan_sample, stable
    from precursor_shifts import SHIFTS
    from rdkit import RDLogger, rdBase

    started = monotonic()
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Exact metric version required')
    feature_path = original.mounted(inputs, FEATURE_REF, 'native_fpnet_features_seal.json', FEATURE_PIN)
    features = json.loads(feature_path.read_bytes())
    if (features['status'], features['inventory_ref'], features['base_bits_sha256'], features['packed_bitorder']) != (
            'sealed', census.INVENTORY, census.BIT_PIN, 'big'):
        raise ValueError('Unexpected C34 development reference')
    roster_name, array_name = 'native_fpnet_groups.parquet', 'native_fpnet_features.npz'
    roster = pq.read_table(original.verified(feature_path.with_name(roster_name),
                                            features['output_files'][roster_name])).to_pylist()
    feature_rows = {(row['molecule_id'], row['adduct']): (index, row) for index, row in enumerate(roster)}
    with np.load(original.verified(feature_path.with_name(array_name), features['output_files'][array_name]),
                 allow_pickle=False) as data:
        bits, logits = data['bits'], data['logit']
    helper = census.locate(inputs, 'chem.py', census.ASSETS.split('/')[1], 'casmi26-v3-models', 'casmi')
    original.verified(helper, CHEM_PIN)
    bit_path = census.locate(inputs, 'fp_bits.npy', census.ASSETS.split('/')[1], 'casmi26-v2-pool')
    if (not np.array_equal(bits, np.load(original.verified(bit_path, census.BIT_PIN), allow_pickle=False))
            or logits.shape != (len(roster), census.N_BITS) or len(feature_rows) != len(roster)
            or not np.isfinite(logits).all()):
        raise ValueError('Changed measured views or ordered feature basis')
    sys.path.insert(0, str(helper.parents[1]))
    from casmi import chem

    panels, historical, pool, windows, compact_raw, panel_audit, _ = load_safe_inventory(inputs, scratch)
    stores = list(census.read_stores(inputs))
    selected, exclusions = schedule(windows, feature_rows, stores, SHIFTS, pool)
    counters, variants = Counter(), defaultdict(set)
    print(json.dumps(dict(selected=len(selected), raw_rows=sum(r['raw_count'] for r in selected))), flush=True)
    probe = min(selected, key=lambda row: row['raw_count'])
    probe_formula = pool[probe['molecule_id']]['neutral_formula']
    reference_counters = Counter()
    reference = scan_sample(probe, stores, probe_formula, {}, reference_counters, float('inf'))
    replay, replay_counters = scan_window(probe, stores, probe_formula)
    if replay != reference or replay_counters != reference_counters:
        raise ValueError('The contiguous reader changed identities, literal order or physical row counts')
    validation = dict(probe_raw_rows=probe['raw_count'], probe_identities=len(reference), exact_match=True)
    del reference, replay
    workers = max(1, min(4, len(os.sched_getaffinity(0))))
    tasks = ((row, pool[row['molecule_id']]['neutral_formula']) for row in selected)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('fork'),
                             initializer=init_scan_worker, initargs=(stores,)) as executor:
        for number, (row, (hits, counts)) in enumerate(zip(selected, executor.map(scan_worker, tasks), strict=True), 1):
            counters.update(counts)
            row['hits'] = hits
            for key, forms in hits.items():
                variants[key].update((raw, cores) for _, _, _, _, raw, cores in forms)
            if number % 5 == 0:
                print(json.dumps(dict(windows_scanned=number, physical_rows=counters['index_rows_read'])), flush=True)
    if counters['index_rows_read'] != sum(row['raw_count'] for row in selected):
        raise ValueError('At least one physical window was incomplete')
    accepted, folds, candidate_audit = census.candidate_folds(variants, pool, panels, historical, counters)

    def fingerprint(forms):
        for _, _, literal, _, _, _ in sorted(forms, key=lambda item: (item[0], item[1])):
            fp = chem.raw_fingerprint(literal)
            if fp is not None:
                return np.packbits(fp[bits], bitorder='big')
        return None

    qualified = {(row['molecule_id'], row['adduct']) for row in windows if row['truth_in_10ppm']}
    profiles, train, evaluation = defaultdict(Counter), [], []
    for number, row in enumerate(selected, 1):
        mid, ion, split = row['molecule_id'], row['adduct'], row['split']
        tally = profiles[split, ion]
        tally.update(physical_windows=1, physical_rows=row['raw_count'])
        index, meta = feature_rows[mid, ion]
        true_key = original.describe(pool[mid]['smiles'])[0]
        hits = row.pop('hits')
        if true_key not in hits:
            continue
        tally['exact_pubchem_witness'] += 1
        positive = fingerprint(hits.pop(true_key))
        if positive is None:
            continue
        entries = [(true_key, positive)]
        for key, forms in sorted(hits.items()):
            if key in accepted and folds[key] == split and not compact_raw & accepted[key]['raw_connectivities']:
                encoded = fingerprint(forms)
                if encoded is not None:
                    entries.append((key, encoded))
        if len(entries) < 2:
            continue
        tally.update(rankable_windows=1, eligible_negatives=len(entries)-1)
        donor = donor_index(roster, meta, qualified)
        tally['matched_wrong'] += donor is not None
        spectra = [logits[index]] + ([logits[donor]] if donor is not None else [])
        computed = spectrum_features(np.stack([fp for _, fp in entries]), census.N_BITS, spectra)
        real, wrong = computed[0], computed[1] if donor is not None else None
        if split == 'validation':
            evaluation.append((ion, real, wrong))
        else:
            universe = list(range(1, len(entries)))
            raw = real[0]
            picks = set(sorted(universe, key=lambda i: (-raw[i], i))[:NEGATIVE_SLICE])
            if wrong is not None:
                raw = wrong[0]
                picks.update(sorted(universe, key=lambda i: (-raw[i], i))[:NEGATIVE_SLICE])
            picks.update(sorted(universe, key=lambda i: stable(SLUG, mid, ion, entries[i][0]))[:NEGATIVE_SLICE])
            fixed = np.array(sorted(picks))

            def differences(view):
                return tuple(array[0] - array[fixed] for array in view)

            train.append((differences(real), differences(wrong) if wrong is not None else None))
            tally['training_negatives'] += len(fixed)
        if number % 5 == 0:
            print(json.dumps(dict(windows_encoded=number, training=len(train), validation=len(evaluation))), flush=True)

    weights = {'raw_c34': None}
    weight_file = None
    if len(train) >= 16 and len(evaluation) >= 8 and sum(pair is not None for _, pair in train) >= 8:
        measured, iter_real = fit_weights(train, False)
        contrast, iter_contrast = fit_weights(train, True)
        weights.update(real_only=measured, paired_contrast=contrast)
        trace = dict(real_only=measured.tolist(), paired_contrast=contrast.tolist(),
                     iterations=dict(real_only=iter_real, paired_contrast=iter_contrast))
        (output / DECK).write_text(json.dumps(trace, indent=2, allow_nan=False) + '\n')
        weight_file = original.digest(output / DECK)
    result = dict(status='verified_development' if weight_file else 'coverage_only', policy=POLICY,
                  no_individual_labels_exported=True, competition_submission=False,
                  feature_sha256=FEATURE_PIN, pubchem_index=INDEX_REF, completed_windows=len(selected),
                  full_index_rows=counters['index_rows_read'], schedule_exclusions=exclusions,
                  scan_validation=validation, scan_workers=workers,
                  by_fold_ion=[dict(split=split, adduct=ion, **counts) for (split, ion), counts in sorted(profiles.items())],
                  evaluation=summarize(evaluation, weights), weights_sha256=weight_file,
                  panel_exclusions=candidate_audit, measured_exclusions=panel_audit, elapsed=monotonic()-started)
    (output / OUTPUT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def build(out, source_package):
    refs = Path(__file__).resolve().parents[3] / 'data/references'
    census = json.loads((refs / '075-e180-native-adduct-pubchem-decoy-pool-2026-11-28.json').read_bytes())
    features = json.loads((refs / '075-e180-native-fpnet-features-full-2026-11-28.json').read_bytes())
    original = (source_package / 'run.py').read_bytes()
    metadata = (source_package / 'kernel-metadata.json').read_bytes()
    if (sha256(original).hexdigest(), sha256(metadata).hexdigest()) != (census['runtime_sha256'], census['metadata_sha256']):
        raise ValueError('The pre-existing source isolation package differs')
    runtime, previous = original.decode().rsplit('    from native_pool import run\n', 1)
    if not previous.startswith('    run(inputs, Path('):
        raise ValueError('Unexpected companion runtime')
    worker = Path(__file__).read_bytes()
    payload = base64.b64encode(zlib.compress(worker)).decode('ascii')
    runtime += f"""    payload = zlib.decompress(base64.b64decode({payload!r}))
    if sha256(payload).hexdigest() != {sha256(worker).hexdigest()!r}:
        raise ValueError('Development contrast worker differs')
    (scratch / 'native_contrast.py').write_bytes(payload)
    import native_contrast
    native_contrast.FEATURE_REF = {features['feature']!r}
    native_contrast.FEATURE_PIN = {features['result_sha256']!r}
    native_contrast.INDEX_REF = {census['pubchem_index']!r}
    native_contrast.run(inputs, Path('/kaggle/working'), scratch)
"""
    compile(runtime, 'run.py', 'exec')
    meta = json.loads(metadata)
    meta.update(id=f'{OWNER}/{SLUG}', title=SLUG)
    meta['kernel_sources'].append(features['feature'])
    out.mkdir(parents=True, exist_ok=False)
    serialized = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'run.py').write_bytes(runtime.encode())
    (out / 'kernel-metadata.json').write_bytes(serialized)
    return dict(ref=f'{OWNER}/{SLUG}/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(serialized).hexdigest(), observer_output=OUTPUT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--source-package', type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(build(args.out, args.source_package)))
