"""Candidate-centered measured-spectrum support from a held-out graph corpus."""

from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import DataStructs

import features_v90 as fv
from reference_cosine import modcos, top_peaks


NEIGHBOURS = 32
MIN_TANIMOTO = 0.25
MAX_MASS_GAP_DA = 180.0
MIN_MATCHED_PEAKS = 4
MIN_COSINE = 0.35
MIN_SCORE_MARGIN = 0.04


class DonorLibrary:
    def __init__(self, root):
        mol = pd.read_parquet(root / 'molecules.parquet', columns=['key', 'mass', 'has_spec'])
        scans = pd.read_parquet(root / 'spectra.parquet', columns=[
            'mol_idx', 'length', 'adduct_id', 'instrument_id', 'ce_bin'])
        packed = np.load(root / 'mol_fp_packed.npy', mmap_mode='r')[:, :fv.M2_BITS // 8]
        if len(packed) != len(mol):
            raise ValueError('Donor fingerprint rows do not match the structure inventory')
        self.fp = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in packed]
        self.mass = mol.mass.to_numpy()
        self.key = mol.key.to_numpy()
        self.has_spec = mol.has_spec.to_numpy()
        self.adduct = scans.adduct_id.to_numpy()
        self.energy = scans.ce_bin.to_numpy().astype(np.int16)
        self.instrument = scans.instrument_id.to_numpy()
        self.length = scans.length.to_numpy()
        peaks_file = root / 'peaks_raw.bin'
        spectrum_count = len(scans)
        max_peaks, extra = divmod(peaks_file.stat().st_size, 8 * spectrum_count)
        if extra or max_peaks < max(self.length):
            raise ValueError('Unexpected donor peak storage shape')
        self.peaks = np.memmap(peaks_file, mode='r', dtype='<f4', shape=(spectrum_count, max_peaks, 2))
        self.precursor = np.memmap(root / 'meta_v90.bin', mode='r', dtype='<f4', shape=(spectrum_count, fv.META_DIM))[:, 0]
        molecule = scans.mol_idx.to_numpy()
        self.row_index = np.argsort(molecule, kind='stable')
        self.offsets = np.searchsorted(molecule[self.row_index], np.arange(len(mol) + 1))

    @lru_cache(maxsize=4096)
    def neighbours(self, smiles):
        m = fv.structure_v90(smiles, need_scaffolds=False)
        fp = DataStructs.CreateFromBinaryText(m['fp_packed'][:fv.M2_BITS // 8].tobytes())
        tanimoto = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, self.fp), dtype=np.float32)
        permitted = np.flatnonzero((self.key != m['key']) & self.has_spec
                                   & (np.abs(self.mass - m['mass']) <= MAX_MASS_GAP_DA)
                                   & (tanimoto >= MIN_TANIMOTO))
        preferred = permitted[np.lexsort((permitted, -tanimoto[permitted]))[:NEIGHBOURS]]
        return list(zip(preferred.tolist(), tanimoto[preferred].tolist()))

    @lru_cache(maxsize=32768)
    def donor_peaks(self, row):
        parent = float(self.precursor[row]) * 1000.0
        mz, intensity = self.peaks[row, :self.length[row]].T
        return (*top_peaks(mz, intensity, parent), parent)

    def compatible_scans(self, donor, acquisition):
        _, _, _, adduct, instrument, energy = acquisition
        ix = self.row_index[self.offsets[donor]:self.offsets[donor + 1]]
        ix = ix[self.adduct[ix] == adduct]
        energies = self.energy[ix]
        compatible = (np.abs(energies - energy) <= 1) | (energies == 0) | (energy == 0)
        ix = ix[compatible]
        e_gap = np.abs(self.energy[ix] - energy)
        e_gap[(self.energy[ix] == 0) | (energy == 0)] = 2
        return ix[np.lexsort((ix, self.instrument[ix] != instrument, e_gap))[:4]]

    def observed_support(self, donor, observations):
        peak_match = 0.0
        eligible = False
        for scan in observations:
            qm, qi, query_parent, *_ = scan
            for row in self.compatible_scans(donor, scan).tolist():
                rm, ri, reference_parent = self.donor_peaks(row)
                if len(rm) < MIN_MATCHED_PEAKS:
                    continue
                eligible = True
                cosine, matches = modcos(qm, qi, rm, ri, query_parent - reference_parent, 0.02)
                if matches >= MIN_MATCHED_PEAKS and cosine >= MIN_COSINE:
                    peak_match = max(peak_match, min(1.0, float(cosine)))
        return peak_match if eligible else None


def acquisition_rows(records):
    out = []
    for row in records:
        adduct, _, _, _, _ = fv.parse_adduct(row.get('adduct'))
        if not adduct:
            continue
        parent = float(row['precursor_mz'])
        mz, intensity = top_peaks(row['ms2_mzs'], row['ms2_normalized_intensities'], parent)
        if len(mz) >= MIN_MATCHED_PEAKS:
            out.append((mz, intensity, parent, adduct, fv.parse_instrument(row.get('instrument_type')),
                        fv.normalize_ce_bin(row.get('collision_energy_ev'))))
        if len(out) == 6:
            break
    return out


def _top_three(values):
    return sum(sorted(values, reverse=True)[:3]) / 3


def score_candidates(library, candidates, observations):
    neighborhoods = [library.neighbours(s) for s in candidates]
    donor_ids = {donor for neighborhood in neighborhoods for donor, _ in neighborhood}
    supports = {donor: library.observed_support(donor, observations) for donor in sorted(donor_ids)}
    result = []
    for neighborhood in neighborhoods:
        observed = [(weight * weight, supports[donor]) for donor, weight in neighborhood if supports[donor] is not None]
        result.append(dict(joint=_top_three([weight * cosine for weight, cosine in observed]),
                           structure=_top_three([weight for weight, _ in observed]),
                           matched=sum(cosine > 0 for _, cosine in observed), eligible=len(observed)))
    return result


def promotions(ranks, supports):
    result = dict.fromkeys(('joint_rank2', 'joint_top5', 'structure_top5'), 0)
    if not ranks or supports[0]['eligible'] < 2:
        return result
    for index, rank in enumerate(ranks[1:], 1):
        candidate, incumbent = supports[index], supports[0]
        if candidate['eligible'] < 2:
            continue
        if candidate['matched'] >= 2 and candidate['joint'] - incumbent['joint'] >= MIN_SCORE_MARGIN:
            if rank == 2:
                result['joint_rank2'] = rank
            if not result['joint_top5']:
                result['joint_top5'] = rank
        if not result['structure_top5'] and candidate['structure'] - incumbent['structure'] >= MIN_SCORE_MARGIN:
            result['structure_top5'] = rank
    return result
