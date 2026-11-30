"""Shared atom and peak token encoders for the paired sim-to-real pilot."""

from hashlib import blake2s

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MAX_PEAKS = 64
MAX_ATOMS = 64
WIDTH = 128
N_LAYERS = 2
ENVIRONMENT_BINS = 4096
ELEMENT, DEGREE, CHARGE, HYDROGENS, AROMATIC, RING, HYBRIDIZATION, ENV1, ENV2 = (
    119, 9, 9, 9, 2, 2, 10, ENVIRONMENT_BINS, ENVIRONMENT_BINS,
)
ATOM_VOCABS = (ELEMENT, DEGREE, CHARGE, HYDROGENS, AROMATIC, RING, HYBRIDIZATION, ENV1, ENV2)
N_ATOM_FEATURES = len(ATOM_VOCABS)


def prepare_peaks(mz, intensity):
    masses = np.asarray(mz, dtype=np.float64)
    heights = np.asarray(intensity, dtype=np.float64)
    if masses.ndim != 1 or masses.shape != heights.shape:
        raise ValueError('m/z and intensity arrays must be aligned one-dimensional arrays')
    peaks = np.zeros((MAX_PEAKS, 2), dtype=np.float32)
    mask = np.zeros(MAX_PEAKS, dtype=np.bool_)
    if not len(masses):
        return peaks, mask
    valid = np.isfinite(masses) & np.isfinite(heights) & (masses > 0) & (heights > 0)
    masses, heights = masses[valid], heights[valid]
    if len(masses) < 4:
        raise ValueError('A nonempty spectrum must have at least four finite positive peaks')
    top = np.lexsort((masses, -heights))[:MAX_PEAKS]
    chosen = top[np.argsort(masses[top], kind='stable')]
    size = len(chosen)
    peaks[:size, 0] = masses[chosen]
    peaks[:size, 1] = heights[chosen] / heights[chosen].max()
    if not np.isfinite(peaks).all():
        raise ValueError('Selected peaks exceed the float32 input range')
    mask[:size] = True
    return peaks, mask


def environment_hash(value):
    return int.from_bytes(blake2s(repr(value).encode('ascii'), digest_size=4).digest(), 'little')


def prepare_atoms(smiles):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not 1 <= mol.GetNumAtoms() <= MAX_ATOMS:
        raise ValueError(f'Expected a valid SMILES with at most {MAX_ATOMS} explicit atoms')
    Chem.RemoveStereochemistry(mol)
    atoms = list(mol.GetAtoms())
    properties = [(
        a.GetAtomicNum(), min(a.GetDegree(), DEGREE - 1), min(max(a.GetFormalCharge() + 4, 0), CHARGE - 1),
        min(a.GetTotalNumHs(includeNeighbors=True), HYDROGENS - 1), int(a.GetIsAromatic()), int(a.IsInRing()),
        min(int(a.GetHybridization()), HYBRIDIZATION - 1),
    ) for a in atoms]
    bonds = [[(int(2 * b.GetBondTypeAsDouble()), b.GetOtherAtomIdx(a.GetIdx())) for b in a.GetBonds()]
             for a in atoms]
    states = [environment_hash(p) for p in properties]
    environments = []
    for _ in range(2):
        states = [environment_hash((states[i], tuple(sorted((kind, states[j]) for kind, j in neighbours))))
                  for i, neighbours in enumerate(bonds)]
        environments.append([value % ENVIRONMENT_BINS for value in states])
    features = np.zeros((MAX_ATOMS, N_ATOM_FEATURES), dtype=np.int64)
    features[:len(atoms), :7] = properties
    features[:len(atoms), 7:] = np.transpose(environments)
    return features, np.arange(MAX_ATOMS) < len(atoms)


class LateInteraction(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('frequencies', torch.logspace(-2, 1.4, 24), persistent=False)
        self.register_buffer('atom_offsets', torch.tensor(np.cumsum((0, *ATOM_VOCABS[:-1]))), persistent=False)
        self.peak_embedding = nn.Linear(51, WIDTH)
        self.atom_embedding = nn.Embedding(sum(ATOM_VOCABS), WIDTH)
        self.spectrum_encoder = self.token_encoder()
        self.molecule_encoder = self.token_encoder()

    @staticmethod
    def token_encoder():
        layer = nn.TransformerEncoderLayer(WIDTH, nhead=4, dim_feedforward=2 * WIDTH,
                                           activation='gelu', dropout=.1, batch_first=True, norm_first=True)
        return nn.TransformerEncoder(layer, N_LAYERS, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False)

    @staticmethod
    def encode(tokens, valid, encoder):
        # Retain a temporary attention token for empty spectra, then remove it from the result.
        allow = valid.clone()
        allow[:, 0] |= ~valid.any(dim=1)
        encoded = encoder(tokens, src_key_padding_mask=~allow)
        return F.normalize(encoded, dim=-1, eps=1e-6).masked_fill(~valid[..., None], 0.)

    def encode_spectrum(self, peaks, mask):
        mz, intensity = peaks.float().unbind(dim=-1)
        phase = mz[..., None] * self.frequencies
        scalar = torch.stack((mz.log1p() / 8., intensity, intensity.sqrt()), dim=-1)
        tokens = self.peak_embedding(torch.cat((phase.sin(), phase.cos(), scalar), dim=-1))
        return self.encode(tokens, mask, self.spectrum_encoder)

    def encode_molecule(self, atoms, mask):
        tokens = self.atom_embedding(atoms + self.atom_offsets).sum(dim=-2) / N_ATOM_FEATURES ** .5
        return self.encode(tokens, mask, self.molecule_encoder)

    @staticmethod
    def score(spectrum_tokens, molecule_tokens, spectrum_mask, molecule_mask, aligned=False):
        if aligned:
            similarities = spectrum_tokens @ molecule_tokens.transpose(-2, -1)
        else:
            n, p, _ = spectrum_tokens.shape
            m, a, _ = molecule_tokens.shape
            similarities = (spectrum_tokens.flatten(0, 1) @ molecule_tokens.flatten(0, 1).T)
            similarities = similarities.reshape(n, p, m, a).permute(0, 2, 1, 3)
            spectrum_mask, molecule_mask = spectrum_mask[:, None, :], molecule_mask[None, :, :]
        peak_best = similarities.masked_fill(~molecule_mask[..., None, :], -2.).max(dim=-1).values
        atom_best = similarities.masked_fill(~spectrum_mask[..., :, None], -2.).max(dim=-2).values
        n_peaks, n_atoms = spectrum_mask.sum(dim=-1), molecule_mask.sum(dim=-1)
        spectrum_score = (peak_best * spectrum_mask).sum(dim=-1, dtype=torch.float32) / n_peaks.clamp_min(1)
        molecule_score = (atom_best * molecule_mask).sum(dim=-1, dtype=torch.float32) / n_atoms.clamp_min(1)
        return ((spectrum_score + molecule_score) * .5).masked_fill((n_peaks == 0) | (n_atoms == 0), 0.)
