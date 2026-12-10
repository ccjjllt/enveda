"""Learn substructure evidence after removing within-formula nuisance means."""

import numba
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

import features_v90 as fv


FEATURES = 1024
BITS = fv.M2_BITS


@numba.njit(cache=True)
def _spectrum_features(out, peak_row, length, parent):
    for k in range(length):
        mz, intensity = peak_row[k]
        if not (intensity > 0 and 15.0 <= mz < parent - 0.5):
            continue
        weight = np.sqrt(intensity)
        loss = parent - mz
        for channel in range(4):
            value = mz if channel < 2 else loss
            res = 10 if channel % 2 == 0 else 2
            raw = int(value * res + 0.5)
            hashed = (raw * 2654435761 + channel * 2246822519) & 0xffffffff
            index = channel * 256 + (hashed >> 24)
            sign = 1 if hashed & (1 << 23) else -1
            out[index] += weight * sign


@numba.njit(cache=True, parallel=True)
def _encode_rows(raw, lengths, parent, chosen):
    encoded = np.zeros((len(chosen), FEATURES), dtype=np.float32)
    for i in numba.prange(len(chosen)):
        block = np.zeros(FEATURES, dtype=np.float32)
        valid = 0
        for row in chosen[i]:
            if row < 0:
                continue
            block[:] = 0
            _spectrum_features(block, raw[row], lengths[row], parent[row])
            norm = np.sqrt(np.sum(block * block))
            if norm > 0:
                encoded[i] += block / norm
                valid += 1
        if valid:
            encoded[i] /= np.float32(valid)
    return encoded


def query_features(scans):
    out = np.zeros(FEATURES, dtype=np.float32)
    observed = 0
    for scan in scans[:6]:
        parent = float(scan['precursor_mz'])
        try:
            peaks, count, _ = fv.extract_peaks_raw(scan['ms2_mzs'], scan['ms2_normalized_intensities'], parent)
        except (ValueError, TypeError):
            continue
        block = np.zeros(FEATURES, dtype=np.float32)
        _spectrum_features(block, peaks, count, parent)
        norm = np.linalg.norm(block)
        if norm:
            observed += 1
            out += block / norm
    return out / observed if observed else None


def load_training(root):
    mol = pd.read_parquet(root / 'molecules.parquet', columns=['key', 'formula', 'split', 'has_spec'])
    scans = pd.read_parquet(root / 'spectra.parquet', columns=['mol_idx', 'length', 'adduct_id', 'ce_bin'])
    packed = np.load(root / 'mol_fp_packed.npy', mmap_mode='r')[:, :BITS // 8]
    sid = scans.mol_idx.to_numpy()
    order = np.argsort(sid, kind='stable')
    offsets = np.searchsorted(sid[order], np.arange(len(mol) + 1))
    acquisitions = scans.adduct_id.to_numpy(dtype=np.int32) * 10 + scans.ce_bin.to_numpy(dtype=np.int32)
    kept = []
    for _, group in mol[mol.has_spec].groupby('split', sort=False):
        sizes = group.groupby('formula').formula.transform('size')
        kept.extend(group.loc[sizes >= 2].index.tolist())
    kept = np.asarray(sorted(kept), dtype=np.int64)
    chosen = np.full((len(kept), 4), -1, dtype=np.int64)
    for i, molecule in enumerate(kept):
        rows = order[offsets[molecule]:offsets[molecule + 1]]
        _, first = np.unique(acquisitions[rows], return_index=True)
        # Spread a capped set across available acquisition groups.
        use = first[np.linspace(0, len(first) - 1, min(4, len(first)), dtype=int)]
        chosen[i, :len(use)] = rows[use]
    raw_file = root / 'peaks_raw.bin'
    max_peaks, residue = divmod(raw_file.stat().st_size, len(scans) * 8)
    if residue or max_peaks < int(scans.length.max()):
        raise ValueError('Prepared peaks do not match the spectrum table')
    raw = np.memmap(raw_file, mode='r', dtype='<f4', shape=(len(scans), max_peaks, 2))
    meta = np.memmap(root / 'meta_v90.bin', mode='r', dtype='<f4', shape=(len(scans), fv.META_DIM))
    parent = np.ascontiguousarray(meta[:, 0] * 1000.0)
    encoded = _encode_rows(raw, scans.length.to_numpy(), parent, chosen)
    keep = np.linalg.norm(encoded, axis=1) > 0
    fp = np.unpackbits(packed[kept[keep]], axis=1, count=BITS).astype(np.float32)
    return mol.iloc[kept[keep]].reset_index(drop=True), encoded[keep], fp


def _fit_centered(x, y, groups, group_count):
    count = np.bincount(groups, minlength=group_count).astype(np.float32)
    mean_x = np.zeros((group_count, x.shape[1]), dtype=np.float32)
    mean_y = np.zeros((group_count, y.shape[1]), dtype=np.float32)
    np.add.at(mean_x, groups, x)
    np.add.at(mean_y, groups, y)
    mean_x /= np.maximum(count, 1)[:, None]
    mean_y /= np.maximum(count, 1)[:, None]
    gram = np.zeros((x.shape[1], x.shape[1]), dtype=np.float32)
    target = np.zeros((x.shape[1], y.shape[1]), dtype=np.float32)
    for i in range(0, len(x), 4096):
        block = slice(i, i + 4096)
        centered_x = x[block] - mean_x[groups[block]]
        centered_y = y[block] - mean_y[groups[block]]
        gram += centered_x.T @ centered_x
        target += centered_x.T @ centered_y
    ridge = max(1e-6, float(np.trace(gram)) / len(gram) * 0.05)
    gram.flat[::len(gram) + 1] += ridge
    return mean_x, cho_solve(cho_factor(gram, overwrite_a=True), target, overwrite_b=True), ridge


def fit_models(mol, x, y):
    train = mol.split.eq('train').to_numpy()
    labels = mol.loc[train, 'formula'].to_numpy()
    unique, groups = np.unique(labels, return_inverse=True)
    x_train, y_train = x[train], y[train]
    if len(x_train) < 1000 or np.bincount(groups).max() < 2:
        raise ValueError('Insufficient held-out training formulas')
    absolute = _fit_centered(x_train, y_train, np.zeros(len(groups), dtype=int), 1)
    residual = _fit_centered(x_train, y_train, groups, len(unique))
    return dict(absolute=absolute, residual=residual, formula_row={f: i for i, f in enumerate(unique.tolist())},
                train_count=int(train.sum()))


def evidence(models, features, formula, fingerprints):
    abs_mean, abs_w, _ = models['absolute']
    res_mean, res_w, _ = models['residual']
    row = models['formula_row'].get(formula)
    evidence_abs = (features - abs_mean[0]) @ abs_w
    evidence_res = (features - (res_mean[row] if row is not None else abs_mean[0])) @ res_w
    centered = fingerprints - fingerprints.mean(axis=0)
    norms = np.maximum(np.linalg.norm(centered, axis=1), 1e-6)
    return (centered @ evidence_abs) / norms, (centered @ evidence_res) / norms


def validation_summary(models, mol, x, y):
    rng = np.random.default_rng(20261209)
    eligible = {i: g.index.to_numpy() for i, g in mol[mol.split.eq('validation')].groupby('formula', sort=False)
                if len(g) >= 2}
    roster = [(formula, int(index)) for formula, group in eligible.items() for index in group]
    indices = rng.choice(len(roster), min(1600, len(roster)), replace=False)
    all_margins, correct = [[], []], [[], []]
    for index in indices:
        formula, truth = roster[index]
        decoys = eligible[formula][eligible[formula] != truth]
        decoys = rng.choice(decoys, min(15, len(decoys)), replace=False)
        candidate_ids = np.r_[truth, decoys]
        for i, scores in enumerate(evidence(models, x[truth], formula, y[candidate_ids])):
            rank = 1 + np.count_nonzero(scores[1:] >= scores[0])
            correct[i].append(1 / rank)
            all_margins[i].extend(np.abs(scores[0] - scores[1:]).tolist())
    if not len(indices):
        raise ValueError('The validation split contains no same-formula decoys')
    return {name: dict(queries=int(len(indices)), mrr=float(np.mean(correct[i])),
                       score_margin=float(np.quantile(all_margins[i], .50)))
            for i, name in enumerate(('absolute', 'residual'))}
