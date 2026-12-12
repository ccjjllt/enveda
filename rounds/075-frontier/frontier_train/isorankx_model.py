"""IsoRankX: Physics-Informed Cross-Candidate Set-Transformer for Isomer Identification.

Orthogonal Model Family 3:
- Pairwise-Delta Spectrum Transformer (m/z, neutral loss, |dmz_i - dmz_j| ladder bias)
- Multi-Scale 4096-bit Fingerprint + 32-dim Physicochemical Descriptor Encoder
- Vectorized Analytical Bond-Cleavage & Neutral-Loss Peak Matcher (float32, 0.015 Da)
- Spectrum-to-Molecule Cross-Attention + Permutation-Equivariant Cross-Candidate Set Transformer

Pure PyTorch + NumPy + RDKit 2026.03.3 (zero PyG/DGL dependency; offline Kaggle T4 safe).
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Descriptors, MACCSkeys, QED, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# Exact adduct vocabulary aligned with Wave-170 & SpecGraphX (25 classes: 0..23 known + 24 unk)
ADDUCT_SPECS: list[str] = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+CH2O2-H]-", "[M+NH4]+", "[M+Cl]-",
    "[M-H2O+H]+", "[M+K]+", "[2M+Na]+", "[2M+H]+", "[2M-H]-",
    "[M+C2H4O2-H]-", "[M+2H]2+", "[M+Na-2H]-", "[M+]", "[M-]",
    "[M+H-H2O]+", "[M+H-2H2O]+", "[2M+NH4]+", "[2M+K]+", "[2M+CH2O2-H]-",
    "[M+C2H3N+H]+", "[M+K-2H]-", "[M+Br]-", "<UNK>",
]
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_SPECS)}
ADDUCT_UNK_ID = len(ADDUCT_SPECS) - 1

ADDUCT_ALIASES = {
    "M+H": "[M+H]+", "[M+H]": "[M+H]+", "(M+H)+": "[M+H]+", "MH+": "[M+H]+", "[M+H]1+": "[M+H]+",
    "M-H": "[M-H]-", "[M-H]": "[M-H]-", "(M-H)-": "[M-H]-", "M-H-": "[M-H]-", "[M-H]1-": "[M-H]-",
    "M+Na": "[M+Na]+", "[M+Na]": "[M+Na]+", "(M+Na)+": "[M+Na]+",
    "M+NH4": "[M+NH4]+", "[M+NH4]": "[M+NH4]+", "(M+NH4)+": "[M+NH4]+",
    "M+K": "[M+K]+", "[M+K]": "[M+K]+", "(M+K)+": "[M+K]+",
    "M+Cl": "[M+Cl]-", "[M+Cl]": "[M+Cl]-", "(M+Cl)-": "[M+Cl]-",
    "M+FA-H": "[M+CH2O2-H]-", "[M+FA-H]-": "[M+CH2O2-H]-", "[M+HCOO]-": "[M+CH2O2-H]-", "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "[M+HAc-H]-": "[M+C2H4O2-H]-", "[M+CH3COO]-": "[M+C2H4O2-H]-", "[M+AcO]-": "[M+C2H4O2-H]-",
    "[M-H2O+H]+": "[M-H2O+H]+", "[M+H-H2O]+": "[M-H2O+H]+",
}

INSTRUMENTS = [
    "", "qtof", "orbitrap", "timstof", "fticr", "qqq", "iontrap", "tof", "unknown"
]
INST_TO_ID = {k: i for i, k in enumerate(INSTRUMENTS)}

ELEMENT_ORDER = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si")
ELEM_TO_IDX = {Chem.GetPeriodicTable().GetAtomicNumber(e): i for i, e in enumerate(ELEMENT_ORDER)}
MASS_H = 1.00782503223
MASS_E = 0.000548579909
_PT = Chem.GetPeriodicTable()

# Neutral loss rules: (mass_da, element_requirements {elem_idx: min_count})
_NL_RULES: list[tuple[float, tuple[tuple[int, int], ...]]] = [
    (18.0105647, ((3, 1), (1, 2))),        # H2O
    (17.0265491, ((2, 1), (1, 3))),        # NH3
    (27.9949146, ((0, 1), (3, 1))),        # CO
    (43.9898292, ((0, 1), (3, 2))),        # CO2
    (15.0234751, ((0, 1), (1, 3))),        # CH3
    (32.0262148, ((0, 1), (1, 4), (3, 1))),# CH3OH
    (28.0313001, ((0, 2), (1, 4))),        # C2H4
    (42.0105647, ((0, 2), (1, 2), (3, 1))),# C2H2O
    (46.0054793, ((0, 1), (1, 2), (3, 2))),# HCOOH
    (79.9568149, ((4, 1), (3, 3))),        # SO3
    (79.9663309, ((5, 1), (3, 3), (1, 1))),# HPO3
    (162.052823, ((0, 6), (1, 10), (3, 5))),# C6H10O5 (hexose)
]

# Thread/process-local lazy RDKit FP generators (safe across ProcessPoolExecutor workers)
_FP_GENS = None


def _get_fp_gens():
    global _FP_GENS
    if _FP_GENS is None:
        _FP_GENS = (
            rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=False),
            rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024, includeChirality=False),
            rdFingerprintGenerator.GetMorganGenerator(
                radius=2, fpSize=512, includeChirality=False,
                atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
            ),
            rdFingerprintGenerator.GetAtomPairGenerator(fpSize=512, includeChirality=False),
            rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=512, includeChirality=False),
            rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=345),
        )
    return _FP_GENS


def parse_adduct(adduct: str | None) -> int:
    if not adduct:
        return ADDUCT_UNK_ID
    s = str(adduct).strip()
    if s in ADDUCT_TO_ID:
        return ADDUCT_TO_ID[s]
    if s in ADDUCT_ALIASES:
        return ADDUCT_TO_ID.get(ADDUCT_ALIASES[s], ADDUCT_UNK_ID)
    return ADDUCT_UNK_ID


def parse_instrument(inst: str | None) -> int:
    if not inst:
        return 0
    s = str(inst).strip().lower().replace("-", "").replace(" ", "")
    if "tims" in s:
        return INST_TO_ID["timstof"]
    if "orbitrap" in s or "exactive" in s or "lumos" in s or "velos" in s:
        return INST_TO_ID["orbitrap"]
    if "qtof" in s or "q-tof" in str(inst).lower():
        return INST_TO_ID["qtof"]
    if "ft" in s or "icr" in s:
        return INST_TO_ID["fticr"]
    if "qqq" in s or "triple" in s:
        return INST_TO_ID["qqq"]
    if "trap" in s:
        return INST_TO_ID["iontrap"]
    if "tof" in s:
        return INST_TO_ID["tof"]
    return INST_TO_ID.get(s, INST_TO_ID["unknown"])


def parse_ion_mode(mode: str | None, adduct_id: int) -> int:
    if mode:
        s = str(mode).strip().lower()
        if s.startswith("p") or "+" in s:
            return 1
        if s.startswith("n") or "-" in s:
            return 2
    name = ADDUCT_SPECS[adduct_id]
    if name.endswith("+"):
        return 1
    if name.endswith("-"):
        return 2
    return 0


def ce_bspline_6(ce_ev: float) -> np.ndarray:
    """Smooth 6-bin triangular/B-spline basis for collision energy [0..100 eV]."""
    out = np.zeros(6, dtype=np.float32)
    if ce_ev is None or not math.isfinite(float(ce_ev)) or float(ce_ev) <= 0:
        out[5] = 1.0  # missing-CE indicator channel
        return out
    x = min(max(float(ce_ev), 0.0), 100.0) / 25.0  # [0..4] across 5 centers [0,1,2,3,4]
    for i in range(5):
        w = max(0.0, 1.0 - abs(x - i))
        out[i] = w
    return out


def _cleavage_fragments(mol: Chem.Mol, exact_mass: float, elem_counts: np.ndarray, max_frags: int = 48) -> np.ndarray:
    """Fast atom-graph BFS cleavage masses (no sanitization) + common neutral losses."""
    n_atoms = mol.GetNumAtoms()
    masses = []
    if n_atoms > 1:
        atom_mass = [0.0] * n_atoms
        for i in range(n_atoms):
            at = mol.GetAtomWithIdx(i)
            z = at.GetAtomicNum()
            iso = at.GetIsotope()
            m0 = float(at.GetMass()) if iso else float(_PT.GetMostCommonIsotopeMass(z))
            atom_mass[i] = m0 + float(at.GetTotalNumHs()) * MASS_H

        adj: list[list[int]] = [[] for _ in range(n_atoms)]
        brics_pairs = set()
        try:
            for (a_idx, b_idx), _ in BRICS.FindBRICSBonds(mol):
                brics_pairs.add((min(a_idx, b_idx), max(a_idx, b_idx)))
        except Exception:
            pass

        cand_bonds_pri = []
        cand_bonds_sec = []
        for bond in mol.GetBonds():
            u = bond.GetBeginAtomIdx()
            v = bond.GetEndAtomIdx()
            adj[u].append(v)
            adj[v].append(u)
            if (not bond.IsInRing()) and abs(bond.GetBondTypeAsDouble() - 1.0) < 1e-3:
                pair = (min(u, v), max(u, v))
                if pair in brics_pairs:
                    cand_bonds_pri.append(pair)
                else:
                    cand_bonds_sec.append(pair)

        cut_bonds = (cand_bonds_pri + cand_bonds_sec)[:24]
        for u, v in cut_bonds:
            # Tiny iterative BFS on integer indices from u without crossing (u, v)
            seen = [False] * n_atoms
            seen[u] = True
            stack = [u]
            mu = atom_mass[u]
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if not seen[nxt] and not ((cur == u and nxt == v) or (cur == v and nxt == u)):
                        seen[nxt] = True
                        mu += atom_mass[nxt]
                        stack.append(nxt)
            mv = exact_mass - mu
            if 14.0 < mu < exact_mass - 1.0:
                masses.append(mu)
            if 14.0 < mv < exact_mass - 1.0:
                masses.append(mv)

    # Neutral loss fragments & residual ions allowed by molecular composition
    for nl_m, reqs in _NL_RULES:
        if all(elem_counts[idx] >= cnt for idx, cnt in reqs):
            if 14.0 < nl_m < exact_mass - 1.0:
                masses.append(nl_m)
            res = exact_mass - nl_m
            if 14.0 < res < exact_mass - 1.0:
                masses.append(res)

    out = np.zeros(max_frags, dtype=np.float32)
    if not masses:
        return out
    masses.sort()
    dedup = []
    last = -1.0
    for m in masses:
        if m - last >= 0.005:
            dedup.append(m)
            last = m
            if len(dedup) >= max_frags:
                break
    out[: len(dedup)] = np.asarray(dedup, dtype=np.float32)
    return out


def featurize_molecule(smiles: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Return (fp_u8[512], desc_f32[32], frag_f32[48], exact_mass) for one SMILES."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)

    g_m2, g_m3, g_fm2, g_ap, g_tt, g_rk = _get_fp_gens()
    a1 = g_m2.GetFingerprintAsNumPy(mol)
    a2 = g_m3.GetFingerprintAsNumPy(mol)
    a3 = g_fm2.GetFingerprintAsNumPy(mol)
    a4 = g_ap.GetFingerprintAsNumPy(mol)
    a5 = g_tt.GetFingerprintAsNumPy(mol)
    a6 = g_rk.GetFingerprintAsNumPy(mol)
    a7 = np.zeros(167, dtype=np.uint8)
    Chem.DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), a7)

    # Order: [Morgan_r2 (1024), Morgan_r3 (1024), FeatMorgan_r2 (512), AtomPair (512),
    #         Torsion (512), RDKitFP (345), MACCS (167)] == 4096 bits == 512 bytes
    bits = np.concatenate([a1, a2, a3, a4, a5, a6, a7]).astype(np.uint8)
    fp_u8 = np.packbits(bits, bitorder="big")  # uint8[512]

    exact_mass = float(Descriptors.ExactMolWt(mol))
    mol_h = Chem.AddHs(mol)
    elem_counts = np.zeros(13, dtype=np.float32)
    for atom in mol_h.GetAtoms():
        z = atom.GetAtomicNum()
        idx = ELEM_TO_IDX.get(z, 12)
        elem_counts[idx] += 1.0

    try:
        qed_val = float(QED.qed(mol))
    except Exception:
        qed_val = 0.0

    desc = np.zeros(32, dtype=np.float32)
    desc[0] = exact_mass / 500.0
    desc[1] = float(Descriptors.MolLogP(mol)) / 5.0
    desc[2] = float(rdMolDescriptors.CalcTPSA(mol)) / 100.0
    desc[3] = float(rdMolDescriptors.CalcNumHBD(mol)) / 5.0
    desc[4] = float(rdMolDescriptors.CalcNumHBA(mol)) / 10.0
    desc[5] = float(rdMolDescriptors.CalcNumRotatableBonds(mol)) / 10.0
    desc[6] = float(rdMolDescriptors.CalcNumRings(mol)) / 5.0
    desc[7] = float(rdMolDescriptors.CalcNumAromaticRings(mol)) / 5.0
    desc[8] = float(rdMolDescriptors.CalcNumAliphaticRings(mol)) / 5.0
    desc[9] = float(rdMolDescriptors.CalcFractionCSP3(mol))
    desc[10] = float(mol.GetNumHeavyAtoms()) / 30.0
    desc[11] = float(rdMolDescriptors.CalcNumHeteroatoms(mol)) / 10.0
    desc[12] = float(Descriptors.BertzCT(mol)) / 1000.0
    desc[13] = float(rdMolDescriptors.CalcLabuteASA(mol)) / 200.0
    desc[14] = qed_val
    desc[15] = float(Chem.GetFormalCharge(mol))
    desc[16] = float(Descriptors.NumRadicalElectrons(mol))
    desc[17] = float(rdMolDescriptors.CalcNumSpiroAtoms(mol)) / 2.0
    desc[18] = float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol)) / 2.0
    desc[19:32] = elem_counts / 10.0
    desc = np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)

    frags = _cleavage_fragments(mol, exact_mass, elem_counts, max_frags=48)
    return fp_u8, desc, frags, exact_mass


def unpack_fp_gpu(fp_u8: torch.Tensor, bit_masks: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Fast GPU bit unpack: [..., 512] uint8 -> [..., 4096] float/bf16."""
    unpacked = (fp_u8.unsqueeze(-1) & bit_masks).ne(0)
    return unpacked.to(dtype).flatten(start_dim=-2)


def extract_aux_fp_1191(bits_4096: torch.Tensor) -> torch.Tensor:
    """Slice Morgan r=2 [0:1024] + MACCS [3929:4096] == 1191 target bits."""
    return torch.cat([bits_4096[..., :1024], bits_4096[..., 3929:4096]], dim=-1)


class FourierEncoding(nn.Module):
    """Multi-scale log-frequency Fourier features evaluated strictly in float32."""

    def __init__(self, n_freqs: int = 32, min_period: float = 0.01, max_period: float = 1500.0):
        super().__init__()
        freqs = 2.0 * math.pi / np.geomspace(min_period, max_period, n_freqs).astype(np.float32)
        self.register_buffer("freqs", torch.from_numpy(freqs), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            ang = x.float().unsqueeze(-1) * self.freqs
            return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


def compute_analytical_match(
    peak_mz: torch.Tensor,        # [B, P]
    peak_int: torch.Tensor,       # [B, P]
    peak_mask: torch.Tensor,      # [B, P] bool
    precursor_mz: torch.Tensor,   # [B]
    cand_exact_mass: torch.Tensor,# [B, K]
    frag_masses: torch.Tensor,    # [B, K, F]
    frag_mask: torch.Tensor,      # [B, K, F] bool
    cand_mask: torch.Tensor,      # [B, K] bool
    k_chunk: int = 32,
) -> torch.Tensor:
    """Vectorized float32 analytical bond-cleavage + neutral-loss matcher -> [B, K, 16]."""
    with torch.amp.autocast("cuda", enabled=False):
        pmz = peak_mz.float()
        pint = peak_int.float().clamp(min=0.0) * peak_mask.float()
        pmask = peak_mask
        prec = precursor_mz.float()
        emass = cand_exact_mass.float()
        fmass = frag_masses.float()
        fmask = frag_mask
        cmask = cand_mask

        B, P = pmz.shape
        K = fmass.shape[1]
        sum_int = pint.sum(dim=1, keepdim=True).clamp(min=1e-6)  # [B, 1]
        n_peaks = pmask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        # Top-5 peaks mask (peaks are stored descending by intensity, still do explicit topk safely)
        k_top = min(5, P)
        top_idx = pint.topk(k_top, dim=1).indices
        top5_w = torch.zeros_like(pint)
        top5_w.scatter_(1, top_idx, pint.gather(1, top_idx))
        sum_top5 = top5_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        high_w = pint * (pmz > (0.5 * prec[:, None])).float()
        sum_high = high_w.sum(dim=1, keepdim=True).clamp(min=1e-6)

        feats_list = []
        frag_shifts_const = (-MASS_H, 0.0, MASS_H, MASS_H - MASS_E)
        nl_shifts_const = (-MASS_H, 0.0, MASS_H)

        for k0 in range(0, K, k_chunk):
            k1 = min(K, k0 + k_chunk)
            fm_c = fmass[:, k0:k1, :]           # [B, kc, F]
            fmask_c = fmask[:, k0:k1, :]        # [B, kc, F]
            adduct_shift = (prec[:, None] - emass[:, k0:k1]).unsqueeze(-1)  # [B, kc, 1]
            # Broadcast targets against peaks [B, 1, 1, P]
            pz_b = pmz[:, None, None, :]
            valid_fp = fmask_c.unsqueeze(-1) & pmask[:, None, None, :]  # [B, kc, F, P]

            min_frag = torch.full((B, k1 - k0, P), 1e4, device=pmz.device, dtype=torch.float32)
            for s in frag_shifts_const:
                ion = (fm_c + s).unsqueeze(-1)
                diff = torch.where(valid_fp, (ion - pz_b).abs(), 1e4)
                min_frag = torch.minimum(min_frag, diff.min(dim=2).values)
            # Adduct-shifted ion (e.g. fragment retaining adduct metal/NH4)
            ion_add = (fm_c + adduct_shift).unsqueeze(-1)
            diff_add = torch.where(valid_fp, (ion_add - pz_b).abs(), 1e4)
            min_frag = torch.minimum(min_frag, diff_add.min(dim=2).values)

            min_nl = torch.full((B, k1 - k0, P), 1e4, device=pmz.device, dtype=torch.float32)
            base_nl = prec[:, None, None] - fm_c
            for s in nl_shifts_const:
                ion_nl = (base_nl + s).unsqueeze(-1)
                diff_nl = torch.where(valid_fp, (ion_nl - pz_b).abs(), 1e4)
                min_nl = torch.minimum(min_nl, diff_nl.min(dim=2).values)

            pmask_bk = pmask[:, None, :].float()
            m_frag_t = torch.exp(-0.5 * (min_frag / 0.015).square()) * pmask_bk
            m_frag_m = torch.exp(-0.5 * (min_frag / 0.050).square()) * pmask_bk
            m_nl_t = torch.exp(-0.5 * (min_nl / 0.015).square()) * pmask_bk
            m_nl_m = torch.exp(-0.5 * (min_nl / 0.050).square()) * pmask_bk
            m_any_t = torch.maximum(m_frag_t, m_nl_t)
            m_any_m = torch.maximum(m_frag_m, m_nl_m)

            pint_bk = pint[:, None, :]
            f0 = (pint_bk * m_frag_t).sum(dim=2) / sum_int
            f1 = (pint_bk * m_frag_m).sum(dim=2) / sum_int
            f2 = (pint_bk * m_nl_t).sum(dim=2) / sum_int
            f3 = (pint_bk * m_any_t).sum(dim=2) / sum_int
            f4 = m_any_t.sum(dim=2) / n_peaks
            f5 = m_any_m.sum(dim=2) / n_peaks
            f6 = (top5_w[:, None, :] * m_any_m).sum(dim=2) / sum_top5
            f7 = (high_w[:, None, :] * m_any_m).sum(dim=2) / sum_high
            feats_list.append(torch.stack([f0, f1, f2, f3, f4, f5, f6, f7], dim=-1))

        base8 = torch.cat(feats_list, dim=1) * cmask.unsqueeze(-1).float()  # [B, K, 8]
        denom = cmask.float().sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        mean8 = base8.sum(dim=1, keepdim=True) / denom
        delta8 = (base8 - mean8) * cmask.unsqueeze(-1).float()
        return torch.cat([base8, delta8], dim=-1)


class _DeltaAttnBlock(nn.Module):
    """Pre-LN Transformer block supporting additive pairwise attention bias."""

    def __init__(self, d_model: int = 384, n_heads: int = 6, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor, key_valid: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Construct float additive mask combining pairwise bias & padding mask
        bias = attn_bias.to(q.dtype)
        pad_mask = (~key_valid)[:, None, None, :]  # [B, 1, 1, L]
        bias = bias.masked_fill(pad_mask, -1e4 if q.dtype in (torch.float16, torch.bfloat16) else -1e9)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.drop.p if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.proj(y))
        x = x + self.ff(self.norm2(x))
        return x * key_valid.unsqueeze(-1).to(x.dtype)


class SpectrumDeltaTransformer(nn.Module):
    """Pairwise-delta MS2 spectrum + metadata Transformer."""

    def __init__(self, d_model: int = 384, n_layers: int = 4, n_heads: int = 6, d_peak_out: int = 256, dropout: float = 0.1):
        super().__init__()
        self.mz_enc = FourierEncoding(24, 0.005, 1500.0)     # 48
        self.nl_enc = FourierEncoding(16, 0.01, 1200.0)      # 32
        self.ratio_enc = FourierEncoding(8, 0.01, 4.0)       # 16
        # peak scalars: sqrt_int, log1p_100int, rel_rank, prec_ratio, nl_neg_flag (5)
        self.peak_in = nn.Sequential(
            nn.Linear(48 + 32 + 16 + 5, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.adduct_emb = nn.Embedding(len(ADDUCT_SPECS), 32)
        self.ion_emb = nn.Embedding(4, 16)
        self.inst_emb = nn.Embedding(len(INSTRUMENTS) + 2, 16)
        self.cls_proj = nn.Sequential(
            nn.Linear(32 + 16 + 16 + 6 + 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.dmz_enc = FourierEncoding(16, 0.005, 1000.0)    # 32
        self.dmz_mlp = nn.Sequential(
            nn.Linear(32, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )

        self.blocks = nn.ModuleList([_DeltaAttnBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_model)
        self.spec_proj = nn.Linear(2 * d_model, d_model)
        self.peak_proj = nn.Linear(d_model, d_peak_out)

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        peak_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        ion_mode: torch.Tensor,
        inst_id: torch.Tensor,
        ce_vec: torch.Tensor,
        n_peaks_orig: torch.Tensor,
        is_pooled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, P = peak_mz.shape
        # Guard empty spectrum defensively
        safe_pmask = peak_mask.clone()
        empty = ~safe_pmask.any(dim=1)
        if empty.any():
            safe_pmask[empty, 0] = True

        with torch.amp.autocast("cuda", enabled=False):
            mz_f = peak_mz.float()
            int_f = peak_int.float().clamp(min=0.0)
            prec_f = precursor_mz.float().clamp(min=1.0)
            nl_f = prec_f[:, None] - mz_f
            ratio_f = mz_f / prec_f[:, None]

            f_mz = self.mz_enc(mz_f)
            f_nl = self.nl_enc(nl_f.abs())
            f_rat = self.ratio_enc(ratio_f.clamp(max=4.0))
            ranks = torch.arange(P, device=mz_f.device, dtype=torch.float32)[None, :].expand(B, P) / float(P)
            scalars = torch.stack([
                torch.sqrt(int_f),
                torch.log1p(100.0 * int_f) / 4.62,
                ranks,
                ratio_f.clamp(max=2.0),
                (nl_f < -0.5).float(),
            ], dim=-1)
            peak_feat = torch.cat([f_mz, f_nl, f_rat, scalars], dim=-1)

            dmz = (mz_f.unsqueeze(2) - mz_f.unsqueeze(1)).abs()  # [B, P, P]
            f_dmz = self.dmz_enc(dmz)

            cls_num = torch.stack([
                torch.log1p(prec_f) / 7.0,
                torch.log1p(n_peaks_orig.float().clamp(min=0.0)) / 6.0,
                is_pooled.float(),
            ], dim=-1)

        peak_tok = self.peak_in(peak_feat.to(self.peak_in[0].weight.dtype))
        cls_in = torch.cat([
            self.adduct_emb(adduct_id),
            self.ion_emb(ion_mode),
            self.inst_emb(inst_id),
            ce_vec.to(peak_tok.dtype),
            cls_num.to(peak_tok.dtype),
        ], dim=-1)
        cls_tok = self.cls_proj(cls_in).unsqueeze(1)  # [B, 1, D]

        x = torch.cat([cls_tok, peak_tok], dim=1)  # [B, 1+P, D]
        key_valid = torch.cat([torch.ones((B, 1), device=x.device, dtype=torch.bool), safe_pmask], dim=1)

        pair_bias_pp = self.dmz_mlp(f_dmz.to(self.dmz_mlp[0].weight.dtype)).permute(0, 3, 1, 2)  # [B, H, P, P]
        attn_bias = F.pad(pair_bias_pp, (1, 0, 1, 0), value=0.0)  # [B, H, 1+P, 1+P]

        for blk in self.blocks:
            x = blk(x, attn_bias, key_valid)

        x = self.norm_out(x)
        cls_out = x[:, 0, :]
        peaks_out = x[:, 1:, :]
        # Intensity-weighted global pool over contextual peak tokens
        w = (peak_int.clamp(min=0.0) * safe_pmask.to(peak_int.dtype)).to(peaks_out.dtype)
        w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        peak_pool = (peaks_out * w.unsqueeze(-1)).sum(dim=1)
        z_spec = self.spec_proj(torch.cat([cls_out, peak_pool], dim=-1))
        H_peaks = self.peak_proj(peaks_out)
        return z_spec, H_peaks


class _SwiGLUResBlock(nn.Module):
    def __init__(self, d_model: int = 384, mult: float = 2.0, dropout: float = 0.1):
        super().__init__()
        hidden = int(d_model * mult)
        self.norm = nn.LayerNorm(d_model)
        self.w_up = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, v = self.w_up(h).chunk(2, dim=-1)
        h = F.silu(u) * v
        return x + self.drop(self.w_down(h))


class MolMultiScaleEncoder(nn.Module):
    """4096-bit Multi-Scale FP + 32-dim Physicochemical Descriptor Encoder."""

    def __init__(self, d_model: int = 384, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(4096 + 32, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res1 = _SwiGLUResBlock(d_model, mult=2.0, dropout=dropout)
        self.res2 = _SwiGLUResBlock(d_model, mult=2.0, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, fp_bits: torch.Tensor, desc: torch.Tensor) -> torch.Tensor:
        x = torch.cat([fp_bits, desc.to(fp_bits.dtype)], dim=-1)
        h = self.in_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.norm(h)


class _SetAttnBlock(nn.Module):
    """Pre-LN Permutation-Equivariant Self-Attention across K candidates (no positional emb)."""

    def __init__(self, d_model: int = 384, n_heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        safe_cm = cand_mask.clone()
        empty = ~safe_cm.any(dim=1)
        if empty.any():
            safe_cm[empty, 0] = True
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, K, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        mask = torch.zeros((B, 1, 1, K), device=x.device, dtype=q.dtype)
        mask = mask.masked_fill(~safe_cm[:, None, None, :], -1e4 if q.dtype in (torch.float16, torch.bfloat16) else -1e9)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop.p if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, K, D)
        x = x + self.drop(self.proj(y))
        x = x + self.ff(self.norm2(x))
        return x * cand_mask.unsqueeze(-1).to(x.dtype)


class IsoRankXNet(nn.Module):
    """Complete IsoRankX Physics-Informed Cross-Candidate Set-Transformer."""

    def __init__(self, d_model: int = 384, n_spec_layers: int = 4, n_set_layers: int = 3, dropout: float = 0.1, n_heads: int = 6):
        super().__init__()
        self.d_model = d_model
        bit_masks = (1 << torch.arange(7, -1, -1, dtype=torch.uint8)).view(1, 8)
        self.register_buffer("bit_masks", bit_masks, persistent=False)

        self.spec_enc = SpectrumDeltaTransformer(d_model=d_model, n_layers=n_spec_layers, n_heads=n_heads, d_peak_out=256, dropout=dropout)
        self.mol_enc = MolMultiScaleEncoder(d_model=d_model, dropout=dropout)

        self.cross_q = nn.Linear(d_model, 256)
        self.cross_attn = nn.MultiheadAttention(embed_dim=256, num_heads=4, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(256)

        # Pair input: [z_mol(D), z_spec*z_mol(D), |z_spec-z_mol|(D), z_cross(256), z_mol_centered(D), a_match(16)]
        in_pair = d_model * 4 + 256 + 16
        self.cand_in = nn.Sequential(
            nn.Linear(in_pair, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.set_blocks = nn.ModuleList([_SetAttnBlock(d_model=d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_set_layers)])
        self.set_norm = nn.LayerNorm(d_model)
        self.set_head = nn.Sequential(
            nn.Linear(d_model, 192),
            nn.GELU(),
            nn.Linear(192, 1),
        )

        # Dual-encoder projection & learnable temperature + auxiliary FP head (1191 = Morgan r=2 1024 + MACCS 167)
        self.spec_bi = nn.Linear(d_model, d_model, bias=False)
        self.mol_bi = nn.Linear(d_model, d_model, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))
        self.fp_head = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 1191),
        )

    def encode_spectra(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        peak_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        ion_mode: torch.Tensor,
        inst_id: torch.Tensor,
        ce_vec: torch.Tensor,
        n_peaks_orig: torch.Tensor,
        is_pooled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_spec, H_peaks = self.spec_enc(
            peak_mz, peak_int, peak_mask, precursor_mz, adduct_id, ion_mode, inst_id, ce_vec, n_peaks_orig, is_pooled
        )
        fp_logits = self.fp_head(z_spec)
        return z_spec, H_peaks, fp_logits

    def score_candidates(
        self,
        z_spec: torch.Tensor,        # [B, D]
        H_peaks: torch.Tensor,       # [B, P, 256]
        peak_mz: torch.Tensor,       # [B, P]
        peak_int: torch.Tensor,      # [B, P]
        peak_mask: torch.Tensor,     # [B, P]
        precursor_mz: torch.Tensor,  # [B]
        cand_fp_u8: torch.Tensor,    # [B, K, 512]
        cand_desc: torch.Tensor,     # [B, K, 32]
        cand_frag: torch.Tensor,     # [B, K, 48]
        cand_exact_mass: torch.Tensor,# [B, K]
        cand_mask: torch.Tensor,     # [B, K] bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (set_logits [B, K], bi_logits [B, K], z_spec_norm [B, D], z_mol_norm [B, K, D])."""
        dtype = z_spec.dtype
        fp_bits = unpack_fp_gpu(cand_fp_u8, self.bit_masks, dtype)  # [B, K, 4096]
        z_mol = self.mol_enc(fp_bits, cand_desc)                    # [B, K, 384]

        # Spectrum-to-molecule cross-attention from each candidate to peak tokens
        safe_pmask = peak_mask.clone()
        empty = ~safe_pmask.any(dim=1)
        if empty.any():
            safe_pmask[empty, 0] = True
        q = self.cross_q(z_mol)  # [B, K, 256]
        z_cross, _ = self.cross_attn(q, H_peaks, H_peaks, key_padding_mask=~safe_pmask, need_weights=False)
        z_cross = self.cross_norm(z_cross + q)

        with torch.no_grad():
            frag_mask = cand_frag > 0.0
            a_match = compute_analytical_match(
                peak_mz, peak_int, peak_mask, precursor_mz, cand_exact_mass, cand_frag, frag_mask, cand_mask
            ).to(dtype)

        # Candidate-set-centered molecule embedding (permutation equivariant)
        cm_f = cand_mask.unsqueeze(-1).to(dtype)
        denom = cm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        z_mol_mean = (z_mol * cm_f).sum(dim=1, keepdim=True) / denom
        z_mol_centered = (z_mol - z_mol_mean) * cm_f

        zs_k = z_spec.unsqueeze(1).expand_as(z_mol)
        pair_feat = torch.cat([
            z_mol,
            zs_k * z_mol,
            (zs_k - z_mol).abs(),
            z_cross,
            z_mol_centered,
            a_match,
        ], dim=-1)

        u = self.cand_in(pair_feat) * cm_f
        for blk in self.set_blocks:
            u = blk(u, cand_mask)
        u = self.set_norm(u)
        set_logits = self.set_head(u).squeeze(-1)

        # Bi-encoder similarity logits
        zs_bi = F.normalize(self.spec_bi(z_spec.float()), dim=-1)
        zm_bi = F.normalize(self.mol_bi(z_mol.float()), dim=-1)
        scale = self.logit_scale.clamp(max=math.log(50.0)).exp()
        bi_logits = (zs_bi.unsqueeze(1) * zm_bi).sum(dim=-1) * scale

        neg_inf = torch.finfo(set_logits.dtype).min / 2.0
        set_logits = set_logits.masked_fill(~cand_mask, neg_inf)
        bi_logits = bi_logits.masked_fill(~cand_mask, neg_inf)
        return set_logits, bi_logits, zs_bi, zm_bi

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        peak_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        ion_mode: torch.Tensor,
        inst_id: torch.Tensor,
        ce_vec: torch.Tensor,
        n_peaks_orig: torch.Tensor,
        is_pooled: torch.Tensor,
        cand_fp_u8: torch.Tensor,
        cand_desc: torch.Tensor,
        cand_frag: torch.Tensor,
        cand_exact_mass: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z_spec, H_peaks, fp_logits = self.encode_spectra(
            peak_mz, peak_int, peak_mask, precursor_mz, adduct_id, ion_mode, inst_id, ce_vec, n_peaks_orig, is_pooled
        )
        set_logits, bi_logits, zs_bi, zm_bi = self.score_candidates(
            z_spec, H_peaks, peak_mz, peak_int, peak_mask, precursor_mz,
            cand_fp_u8, cand_desc, cand_frag, cand_exact_mass, cand_mask
        )
        return {
            "set_logits": set_logits,
            "bi_logits": bi_logits,
            "fp_logits": fp_logits,
            "zs_bi": zs_bi,
            "zm_bi": zm_bi,
        }
