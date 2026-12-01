"""Audit and seal genuine C34 false positives across complete native PubChem windows."""

import argparse
import base64
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
import zlib


OWNER = 'jiyujia'
SLUG = 'enveda-075-native-c34-width-decoys'
WINDOW_SEED = 'enveda-075-native-c34-fullwidth-hard-decoys'
CHANNELS = ('[M+NH4]+', '[M-H2O+H]+')
WINDOWS_PER_STRATUM = 6
HARD_PER_WINDOW = 48
OUTPUT = 'native_c34_fullwidth_hard_decoys.json'
DECK = 'native_c34_fullwidth_hard_decoys.parquet'
POLICY = (
    'Choose six development windows per split and ion before ranking, with two hash-selected windows in each '
    'tertile of unfiltered PubChem mass-window width. Scan all index rows in the chosen windows. Use '
    'single-component recalculated mass and exact neutral formula, deduplicate by metric identity, and '
    'apply the previously sealed benchmark, historical, raw alias and train/validation scaffold restrictions. '
    'The query is an observed native development ion. Rank all eligible exact decoy identities by the original '
    'signed C34 bit dot product. Compare the same identities with a same-fold same-adduct measured C34 donor '
    'within 10 Da, with another identity and formula. Only seal hard examples if a true PubChem structure '
    'witness occurs in the complete window. Evaluation labels are used only for structural exclusion.'
)


def plan(windows, feature_rows, stores, shifts, pool):
    from native_pool import stable

    strata = defaultdict(list)
    for row in windows:
        key = row['molecule_id'], row['adduct']
        if key not in feature_rows or key[1] not in CHANNELS or not row['truth_in_10ppm']:
            continue
        feature = feature_rows[key][1]
        if (feature['split'], feature['neutral_formula']) != (row['split'], pool[key[0]]['neutral_formula']):
            raise ValueError('Frozen query and feature strata disagree')
        center = row['measured_neutral_mass_da']
        tolerance = (center + shifts[key[1]]) * 1.e-5
        low, high = center - tolerance, center + tolerance
        spans = [(int(mass.searchsorted(low)), int(mass.searchsorted(high, side='right')))
                 for _, mass, _, _ in stores]
        count = sum(stop - start for start, stop in spans)
        if count:
            strata[row['split'], key[1]].append(dict(row, lower=low, upper=high, raw_count=count,
                                                     positions=[range(a, b) for a, b in spans]))
    selected = []
    for stratum in sorted(strata):
        rows = sorted(strata[stratum], key=lambda row: (row['raw_count'], row['molecule_id']))
        if len(rows) < WINDOWS_PER_STRATUM:
            raise ValueError('Too few frozen measured examples in a required group')
        for part in range(3):
            tier = rows[len(rows)*part//3:len(rows)*(part+1)//3]
            choices = sorted(tier, key=lambda row: stable(WINDOW_SEED, row['molecule_id'], row['adduct']))
            selected.extend(dict(row, width_tertile=part) for row in choices[:WINDOWS_PER_STRATUM//3])
    if len(selected) != len(CHANNELS)*2*WINDOWS_PER_STRATUM:
        raise ValueError('Both adducts need both exact folds')
    return selected, {str(key): len(rows) for key, rows in strata.items()}


def run(inputs, output, scratch):
    import sys
    import inventory as original
    import native_census as census
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from massbank_scope import candidate_id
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
    roster = pq.read_table(original.verified(feature_path.with_name(roster_name), features['output_files'][roster_name])).to_pylist()
    feature_rows = {(row['molecule_id'], row['adduct']): (i, row) for i, row in enumerate(roster)}
    with np.load(original.verified(feature_path.with_name(array_name), features['output_files'][array_name]),
                 allow_pickle=False) as data:
        bits, logits, positive = data['bits'], data['logit'], data['true_fp']
    helper = census.locate(inputs, 'chem.py', census.ASSETS.split('/')[1], 'casmi26-v3-models', 'casmi')
    original.verified(helper, CHEM_PIN)
    bit_path = census.locate(inputs, 'fp_bits.npy', census.ASSETS.split('/')[1], 'casmi26-v2-pool')
    if (not np.array_equal(bits, np.load(original.verified(bit_path, census.BIT_PIN), allow_pickle=False))
            or logits.shape != (len(roster), census.N_BITS) or len(feature_rows) != len(roster)
            or positive.shape != (len(roster), (census.N_BITS + 7)//8) or not np.isfinite(logits).all()):
        raise ValueError('Changed feature basis or missing measured rows')
    sys.path.insert(0, str(helper.parents[1]))
    from casmi import chem

    panels, historical, pool, windows, compact_raw, panel_audit, _ = load_safe_inventory(inputs, scratch)
    stores = list(census.read_stores(inputs))
    selected, available = plan(windows, feature_rows, stores, SHIFTS, pool)
    counts, physical, variants = Counter(), {}, defaultdict(set)
    print(json.dumps(dict(selected=len(selected), raw_rows=sum(row['raw_count'] for row in selected))), flush=True)
    for number, row in enumerate(selected, 1):
        hits = scan_sample(row, stores, pool[row['molecule_id']]['neutral_formula'], physical, counts, float('inf'))
        row['hits'] = hits
        for key, forms in hits.items():
            variants[key].update((raw, cores) for _, _, _, _, raw, cores in forms)
        print(json.dumps(dict(window=number, raw_rows=row['raw_count'], formula_identities=len(hits))), flush=True)
    if counts['index_rows_read'] != sum(row['raw_count'] for row in selected):
        raise ValueError('At least one physical window was incomplete')
    accepted, folds, candidate_audit = census.candidate_folds(variants, pool, panels, historical, counts)
    summaries, decks = defaultdict(list), []
    for row in selected:
        mid, ion, split = row['molecule_id'], row['adduct'], row['split']
        index, meta = feature_rows[mid, ion]
        key = original.describe(pool[mid]['smiles'])[0]
        witness = key in row['hits']
        donors = [(abs(float(meta['measured_neutral_mass_da']) - float(peer['measured_neutral_mass_da'])), ordinal)
                  for ordinal, peer in enumerate(roster) if peer['adduct'] == ion and peer['split'] == split
                  and peer['neutral_formula'] != meta['neutral_formula'] and peer['molecule_id'] != mid
                  and peer['molecule_id'] in pool and peer['split_group'] != meta['split_group']]
        distance, donor = min(donors, default=(float('inf'), None))
        donor = donor if distance <= 10. else None
        live = logits[index]
        wrong = logits[donor] if donor is not None else None
        actual = np.unpackbits(positive[index], count=census.N_BITS, bitorder='big').astype(np.float32)
        target = float(actual @ live)
        target_wrong = float(actual @ wrong) if wrong is not None else None
        pairs = []
        for other, hits in row.pop('hits').items():
            if other == key or other not in accepted or folds[other] != split or compact_raw & accepted[other]['raw_connectivities']:
                continue
            possible = []
            for tier, ordinal, literal, _, _, _ in hits:
                fp = chem.raw_fingerprint(literal)
                if fp is None:
                    continue
                vector = fp[bits].astype(np.float32)
                possible.append((float(vector @ live), tier, int(ordinal), np.packbits(vector.astype(np.uint8), bitorder='big').tobytes(),
                                 float(vector @ wrong) if wrong is not None else None))
            if possible:
                real, tier, ordinal, packed, _ = max(possible, key=lambda item: (item[0], -item[2], item[1]))
                wrong_score = max(item[4] for item in possible) if wrong is not None else None
                pairs.append((real, candidate_id(other), tier, ordinal, packed, wrong_score))
        pairs.sort(key=lambda entry: (-entry[0], entry[1]))
        wins = sum(value[0] >= target for value in pairs)
        wrong_wins = sum(value[5] >= target_wrong for value in pairs) if wrong is not None else None
        metrics = dict(tertile=row['width_tertile'], physical_rows=row['raw_count'], strict_truth_witness=witness,
                       exact_eligible_decoys=len(pairs), decoys_at_or_above= wins,
                       wrong_decoys_at_or_above=wrong_wins, wrong_paired=wrong is not None)
        summaries[split, ion].append(metrics)
        if witness and len(pairs) >= HARD_PER_WINDOW:
            for position, (score, identity, tier, ordinal, packed, wrong_score) in enumerate(pairs[:HARD_PER_WINDOW], 1):
                decks.append(dict(query=mid, adduct=ion, split=split, ordinal=position, candidate_id=identity,
                                  pubchem_tier=tier, pubchem_index_row=ordinal, packed_c34_fp=packed,
                                  c34_score=score, wrong_c34_score=wrong_score, positive_c34_score=target))
    deck_sha = None
    if decks:
        pq.write_table(pa.Table.from_pylist(decks), output / DECK, compression='zstd')
        deck_sha = original.digest(output / DECK)
    result = dict(status='sealed', policy=POLICY, no_individual_labels_exported=True, competition_submission=False,
                  pubchem_index=INDEX_REF, feature_source=FEATURE_REF, feature_sha256=FEATURE_PIN,
                  completed_windows=len(selected), full_index_rows=counts['index_rows_read'], available_windows=available,
                  windows_by_adduct=[dict(split=split, adduct=adduct, windows=values) for (split, adduct), values in sorted(summaries.items())],
                  staged_decks=len(decks)//HARD_PER_WINDOW, staged_hard_decoys=len(decks), hard_decoys_sha256=deck_sha,
                  panel_exclusions=candidate_audit, retained_measured_exclusions=panel_audit, elapsed=monotonic()-started)
    (output / OUTPUT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def build(out, source_package):
    refs = Path(__file__).resolve().parents[3] / 'data/references'
    census = json.loads((refs / '075-e180-native-adduct-pubchem-decoy-pool-2026-11-28.json').read_bytes())
    features = json.loads((refs / '075-e180-native-fpnet-features-full-2026-11-28.json').read_bytes())
    index = census['pubchem_index']
    original = (source_package / 'run.py').read_bytes()
    metadata = (source_package / 'kernel-metadata.json').read_bytes()
    if (sha256(original).hexdigest(), sha256(metadata).hexdigest()) != (census['runtime_sha256'], census['metadata_sha256']):
        raise ValueError('The pre-existing source-isolation stage changed')
    source, previous = original.decode().rsplit('    from native_pool import run\n', 1)
    if not previous.startswith('    run(inputs, Path('):
        raise ValueError('Unexpected companion runtime')
    code = Path(__file__).read_bytes()
    payload = base64.b64encode(zlib.compress(code)).decode('ascii')
    source += f"""    payload = zlib.decompress(base64.b64decode({payload!r}))
    if sha256(payload).hexdigest() != {sha256(code).hexdigest()!r}:
        raise ValueError('Full-width diagnostic source differs')
    (scratch / 'native_fullwidth.py').write_bytes(payload)
    import native_fullwidth
    native_fullwidth.FEATURE_REF = {features['feature']!r}
    native_fullwidth.FEATURE_PIN = {features['result_sha256']!r}
    native_fullwidth.INDEX_REF = {index!r}
    native_fullwidth.run(inputs, Path('/kaggle/working'), scratch)
"""
    compile(source, 'run.py', 'exec')
    meta = json.loads(metadata)
    meta.update(id=f'{OWNER}/{SLUG}', title=SLUG)
    meta['kernel_sources'].append(features['feature'])
    out.mkdir(parents=True, exist_ok=False)
    serialized = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'run.py').write_bytes(source.encode())
    (out / 'kernel-metadata.json').write_bytes(serialized)
    return dict(ref=f'{OWNER}/{SLUG}/1', runtime_sha256=sha256(source.encode()).hexdigest(),
                metadata_sha256=sha256(serialized).hexdigest(), observer_output=OUTPUT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--source-package', type=Path, required=True,
                     help='Byte-exact run.py and kernel-metadata.json from the prior PubChem isolation job.')
    args = cli.parse_args()
    print(json.dumps(build(args.out, args.source_package)))
