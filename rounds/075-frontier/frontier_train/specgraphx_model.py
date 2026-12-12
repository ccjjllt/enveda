"""SpecGraphX-AllAdduct: Multi-Adduct Multi-CE 2D Graph + Cross-Attention + Sparse Forward MS/MS Scorer.

Pure PyTorch + RDKit 2026.03.3 (zero torch_geometric / dgl dependency).
Designed for:
  1) All 25 canonical adducts (covering all 11 major CASMI26 adducts + dimers/formate/chloride/etc.)
  2) Smooth 6-basis B-spline collision energy (CE) curve encoding (scalar, stepped list, or missing)
  3) 64-peak Peak Transformer + 4-layer Residual GINEConv + Virtual Node 2D Graph Encoder
     (padded-batch tensor layout for effortless DataParallel across Kaggle T4x2 & FP16 AMP)
  4) Dual Complementary Heads:
     - 4-head 128-dim Peak-to-Atom Bidirectional Cross-Attention + Bilinear/FP/Composition LLR head
     - Sparse Forward Fragment (512 bins, 20..600 Da) + Neutral-Loss (256 bins, 0..350 Da) head
       scored by sqrt(I) cosine + root JS spectral entropy similarity.
"""
from __future__ import annotations

import ast
import json
import math
import re
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# Canonical Vocabularies & Physical Constants
# ---------------------------------------------------------------------------
ADDUCT_SPECS: dict[str, tuple[int, int, float, int, int]] = {
    "[M+H]+": (1, 1, +1.007276, 1, +1),
    "[M-H]-": (2, 1, -1.007276, 1, -1),
    "[2M+Na]+": (3, 2, +22.989218, 1, +1),
    "[M+Na]+": (4, 1, +22.989218, 1, +1),
    "[2M+H]+": (5, 2, +1.007276, 1, +1),
    "[M+CH2O2-H]-": (6, 1, +44.998201, 1, -1),
    "[2M-H]-": (7, 2, -1.007276, 1, -1),
    "[M+NH4]+": (8, 1, +18.033823, 1, +1),
    "[M+Cl]-": (9, 1, +34.969402, 1, -1),
    "[M-H2O+H]+": (10, 1, -17.003288, 1, +1),
    "[M+K]+": (11, 1, +38.963158, 1, +1),
    "[M]+": (12, 1, -0.000549, 1, +1),
    "[M+C2H4O2-H]-": (13, 1, +59.013851, 1, -1),
    "[M-2H2O+H]+": (14, 1, -35.013853, 1, +1),
    "[M+2H]2+": (15, 1, +2.014552, 2, +1),
    "[2M+Na-2H]-": (16, 2, +20.974666, 1, -1),
    "[2M+CH2O2-H]-": (17, 2, +44.998201, 1, -1),
    "[M-H2O]+": (18, 1, -18.011113, 1, +1),
    "[M-CH3]-": (19, 1, -15.022927, 1, -1),
    "[M-2H]2-": (20, 1, -2.014552, 2, -1),
    "[M]-": (21, 1, +0.000549, 1, -1),
    "[2M+NH4]+": (22, 2, +18.033823, 1, +1),
    "[M-H2O-H]-": (23, 1, -19.017841, 1, -1),
    "[M+C2H4N]+": (24, 1, +42.033825, 1, +1),
}

ADDUCT_ALIASES: dict[str, str] = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M+HCO2]-": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M+HAc-H]-": "[M+C2H4O2-H]-",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+NH3+H]+": "[M+NH4]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M-2H]-": "[M-2H]2-",
    "[M+ACN+H]+": "[M+C2H4N]+",
    "M+H": "[M+H]+",
    "M-H": "[M-H]-",
    "M+Na": "[M+Na]+",
    "M+NH4": "[M+NH4]+",
    "M+K": "[M+K]+",
    "M+Cl": "[M+Cl]-",
    "2M+Na": "[2M+Na]+",
    "2M+H": "[2M+H]+",
    "2M-H": "[2M-H]-",
}

NUM_ADDUCTS = 25
NUM_INSTRUMENTS = 8
MAX_ATOMS = 96
MAX_EDGES = 128  # undirected bonds
MAX_PEAKS = 64
FRAG_BINS = 512
NL_BINS = 256
FWD_BINS = FRAG_BINS + NL_BINS  # 768

NODE_CAT_DIMS = (12, 7, 5, 5, 6)
NODE_CONT_DIM = 16
EDGE_FEAT_DIM = 12
COMP_DIM = 14
FP_BITS = 2048 + 167  # Morgan2(2048) + MACCS(167) = 2215 (compact & fast)
CE_BASIS_DIM = 6
META_DIM = 12 + CE_BASIS_DIM  # 18

_ATOM_NUM_MAP = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4, 9: 5, 17: 6, 35: 7, 53: 8, 14: 9, 5: 10}
_ATOM_EXACT_MASS = {
    1: 1.007825, 5: 11.009305, 6: 12.0, 7: 14.003074, 8: 15.994915, 9: 18.998403,
    14: 27.976927, 15: 30.973762, 16: 31.972071, 17: 34.968853, 35: 78.918338, 53: 126.904473,
}
DIAG_NL_MASSES = (
    15.023475, 17.026549, 18.010565, 27.994915, 28.031300, 30.010565,
    32.026215, 36.021129, 42.010565, 43.989829, 46.005479, 60.021129,
    79.956815, 79.966331, 97.976895, 132.042259, 146.057909, 162.052823, 176.032088, 203.079373,
)


def parse_adduct(adduct: Any) -> tuple[int, int, float, int, int]:
    s = re.sub(r"\s+", "", str(adduct or ""))
    if s.lower() in ("", "none", "nan", "null", "unknown"):
        s = ""
    s = ADDUCT_ALIASES.get(s, s)
    if s in ADDUCT_SPECS:
        return ADDUCT_SPECS[s]
    pol = +1 if s.endswith("+") else (-1 if s.endswith("-") else 0)
    n_mer = 2 if (s.startswith("[2M") or s.startswith("2M")) else 1
    charge = 2 if ("2+" in s or "2-" in s or "+2" in s or "-2" in s) else 1
    off = 1.007276 if pol >= 0 else -1.007276
    return (0, n_mer, off, charge, pol)


def parse_instrument(instrument: Any) -> int:
    s = str(instrument or "").strip().lower()
    if not s or s in ("none", "nan", "null", "unknown", "na", "n/a"):
        return 0
    if "timstof" in s:
        return 1
    if any(k in s for k in ("orbitrap", "exactive", "exploris", "lumos", "qft", "itft", "astral")):
        return 2
    if any(k in s for k in ("qtof", "q-tof", "tof", "maxis", "impact", "synapt", "xevo")):
        return 3
    if any(k in s for k in ("fticr", "ft-icr", "ftms")):
        return 4
    if any(k in s for k in ("ion trap", "trap", "ltq", "qit")):
        return 5
    if any(k in s for k in ("qqq", "triple quad", "qtrap", "qq")):
        return 6
    return 7


def _parse_float_array(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x.astype(np.float32, copy=False).reshape(-1)
    if isinstance(x, (list, tuple)):
        return np.asarray(x, dtype=np.float32).reshape(-1)
    if isinstance(x, (int, float, np.number)):
        v = float(x)
        return np.asarray([v], dtype=np.float32) if math.isfinite(v) else np.empty(0, dtype=np.float32)
    if isinstance(x, str):
        s = x.strip()
        if not s or s.lower() in ("none", "nan", "null", "unknown"):
            return np.empty(0, dtype=np.float32)
        try:
            return np.asarray(json.loads(s), dtype=np.float32).reshape(-1)
        except Exception:
            pass
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
        return np.asarray([float(n) for n in nums], dtype=np.float32) if nums else np.empty(0, dtype=np.float32)
    return np.empty(0, dtype=np.float32)


def ce_bspline_6(ce_raw: Any, ce_f64: float | None = None) -> tuple[np.ndarray, float, float, float, float]:
    """Smooth 6-basis cubic-like Gaussian B-spline encoding over [5..95] eV for single or stepped CEs."""
    centers = np.array([10.0, 22.0, 35.0, 50.0, 70.0, 95.0], dtype=np.float32)
    sigma = 14.0
    arr = _parse_float_array(ce_raw)
    arr = arr[np.isfinite(arr) & (arr > 0.0) & (arr <= 200.0)]
    if len(arr) == 0 and ce_f64 is not None and math.isfinite(float(ce_f64)) and float(ce_f64) > 0.0:
        arr = np.asarray([min(float(ce_f64), 200.0)], dtype=np.float32)
    if len(arr) == 0:
        return np.zeros(CE_BASIS_DIM, dtype=np.float32), 0.0, 0.0, 0.0, 0.0
    # Average basis responses over stepped CEs so multi-CE curves blend cleanly
    d2 = (arr[:, None] - centers[None, :]) ** 2
    w = np.exp(-0.5 * d2 / (sigma ** 2))
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-6)
    basis = w.mean(axis=0).astype(np.float32)
    mean_ev = float(arr.mean()) / 100.0
    std_ev = float(arr.std()) / 50.0 if len(arr) > 1 else 0.0
    cnt = min(float(len(arr)), 8.0) / 5.0
    return basis, mean_ev, 1.0, std_ev, cnt


def extract_spectrum_features(
    mzs: Any,
    ints: Any,
    precursor: float,
    adduct: Any,
    mode: Any,
    ce_raw: Any,
    ce_f64: float | None = None,
    instrument: Any = "",
    max_peaks: int = MAX_PEAKS,
) -> tuple[np.ndarray, int, np.ndarray, int, int, np.ndarray]:
    """Return (peaks[64,2], n_kept, meta[18], adduct_id, instr_id, fwd_target[768])."""
    mz = _parse_float_array(mzs)
    it = _parse_float_array(ints)
    n = min(len(mz), len(it))
    mz, it = mz[:n], it[:n]
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    mz, it = mz[keep], it[keep]
    prec = float(precursor) if (precursor is not None and math.isfinite(float(precursor)) and float(precursor) > 0.0) else 250.0

    in_win = mz <= (prec + 50.0)
    if int(in_win.sum()) >= 2:
        mz, it = mz[in_win], it[in_win]
    n_raw = len(mz)
    peaks = np.zeros((max_peaks, 2), dtype=np.float32)
    if n_raw > 0:
        ix = np.argsort(-it, kind="stable")[:max_peaks]
        ix = ix[np.argsort(mz[ix], kind="stable")]
        mz_s, it_s = mz[ix], it[ix]
        it_s = it_s / max(float(it_s.max()), 1e-8)
        n_kept = len(mz_s)
        peaks[:n_kept, 0] = mz_s
        peaks[:n_kept, 1] = it_s
        tic = float(it_s.sum()) + 1e-8
        pstats = (math.log1p(n_raw) / 6.0, float((mz_s > prec - 0.5).sum()) / max(n_kept, 1), 1.0 / tic)
    else:
        n_kept = 0
        mz_s, it_s = np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
        pstats = (0.0, 0.0, 0.0)

    aid, n_mer, off, charge, ad_pol = parse_adduct(adduct)
    iid = parse_instrument(instrument)
    neut = max(1.0, (charge * prec - off) / n_mer)
    mode_s = str(mode or "").strip().lower()
    pol = 1.0 if mode_s.startswith("pos") else (-1.0 if mode_s.startswith("neg") else float(ad_pol))
    ce_basis, ce_mean, ce_known, ce_std, ce_cnt = ce_bspline_6(ce_raw, ce_f64)

    meta = np.concatenate([
        np.array([
            prec / 1000.0, neut / 1000.0, math.log1p(neut) / 7.0,
            ce_mean, ce_known, ce_std, ce_cnt, pol, float(n_mer > 1),
            pstats[0], pstats[1], pstats[2],
        ], dtype=np.float32),
        ce_basis,
    ])

    # Build sparse binned forward target [FRAG_BINS(512) + NL_BINS(256)] using sqrt(intensity)
    fwd_tgt = np.zeros(FWD_BINS, dtype=np.float32)
    if n_kept > 0:
        w = np.sqrt(it_s)
        # Exclude uninformative precursor peak region (+/- 0.8 Da) from fragment/NL bins
        frag_mask = np.abs(mz_s - prec) > 0.8
        if frag_mask.any():
            fmz = mz_s[frag_mask]
            fw = w[frag_mask]
            f_idx = np.clip(((fmz - 20.0) / 580.0 * (FRAG_BINS - 1)).astype(np.int64), 0, FRAG_BINS - 1)
            np.add.at(fwd_tgt[:FRAG_BINS], f_idx, fw)
            nl_da = np.clip(prec - fmz, 0.0, 350.0)
            valid_nl = (prec - fmz) > 1.0
            if valid_nl.any():
                nl_idx = np.clip((nl_da[valid_nl] / 350.0 * (NL_BINS - 1)).astype(np.int64), 0, NL_BINS - 1)
                np.add.at(fwd_tgt[FRAG_BINS:], nl_idx, fw[valid_nl])
            s_f = float(np.linalg.norm(fwd_tgt[:FRAG_BINS]))
            if s_f > 1e-8:
                fwd_tgt[:FRAG_BINS] /= s_f
            s_n = float(np.linalg.norm(fwd_tgt[FRAG_BINS:]))
            if s_n > 1e-8:
                fwd_tgt[FRAG_BINS:] /= s_n

    return peaks, n_kept, meta, aid, iid, fwd_tgt


# ---------------------------------------------------------------------------
# Pure-RDKit Padded 2D Graph Featurizer (compact CPU cache compatible)
# ---------------------------------------------------------------------------
_RK: dict[str, Any] = {}


def _rk():
    if _RK:
        return _RK
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    _RK.update(
        Chem=Chem, AllChem=AllChem, MACCSkeys=MACCSkeys, rdmd=rdMolDescriptors,
        pt=Chem.GetPeriodicTable(),
        hyb={
            Chem.HybridizationType.SP: 0, Chem.HybridizationType.SP2: 1,
            Chem.HybridizationType.SP3: 2, Chem.HybridizationType.SP3D: 3,
            Chem.HybridizationType.SP3D2: 4,
        },
        bond={
            Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1,
            Chem.BondType.TRIPLE: 2, Chem.BondType.AROMATIC: 3,
        },
        m2=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False),
    )
    return _RK


def featurize_molecule(smiles: str) -> dict[str, np.ndarray]:
    """Return fixed-size padded molecule graph arrays + packed FP + composition."""
    rk = _rk()
    Chem, rdmd, pt = rk["Chem"], rk["rdmd"], rk["pt"]
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None or mol.GetNumAtoms() <= 0:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    n_orig = mol.GetNumAtoms()
    v_keep = min(n_orig, MAX_ATOMS)

    crippen = rdmd._CalcCrippenContribs(mol)
    try:
        rk["AllChem"].ComputeGasteigerCharges(mol)
        has_g = True
    except Exception:
        has_g = False

    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    ring_sizes = [set() for _ in range(n_orig)]
    for rng in atom_rings:
        for a in rng:
            ring_sizes[a].add(len(rng))
    chiral = {i for i, _ in Chem.FindMolChiralCenters(mol, includeUnassigned=True)}

    atoms = list(mol.GetAtoms())
    degs = [a.GetDegree() for a in atoms]
    z_nums = [a.GetAtomicNum() for a in atoms]
    aroms = [a.GetIsAromatic() for a in atoms]

    has_co = [False] * n_orig
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE:
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if (z_nums[u] == 6 and z_nums[v] == 8) or (z_nums[v] == 6 and z_nums[u] == 8):
                has_co[u if z_nums[u] == 6 else v] = True

    node_cats = np.zeros((MAX_ATOMS, 5), dtype=np.uint8)
    node_cont = np.zeros((MAX_ATOMS, NODE_CONT_DIM), dtype=np.float16)
    node_mask = np.zeros(MAX_ATOMS, dtype=np.bool_)
    edge_uv = np.zeros((MAX_EDGES, 2), dtype=np.uint8)
    edge_feats = np.zeros((MAX_EDGES, EDGE_FEAT_DIM), dtype=np.uint8)
    edge_mask = np.zeros(MAX_EDGES, dtype=np.bool_)
    cleave_ep = np.zeros(v_keep, dtype=np.float32)

    e_cnt = 0
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u >= v_keep or v >= v_keep or e_cnt >= MAX_EDGES:
            continue
        bt = b.GetBondType()
        in_r = int(b.IsInRing())
        conj = int(b.GetIsConjugated())
        rot = int((not in_r) and (bt == Chem.BondType.SINGLE) and (degs[u] > 1) and (degs[v] > 1))
        exo = int((not in_r) and (bt == Chem.BondType.SINGLE) and ((degs[u] == 1) or (degs[v] == 1)))
        zu, zv = z_nums[u], z_nums[v]
        chet = int((zu == 6 and zv != 6) or (zv == 6 and zu != 6))
        hhet = int((zu != 6) or (zv != 6))
        lab = int(chet and (bt == Chem.BondType.SINGLE) and (has_co[u] or has_co[v] or aroms[u] or aroms[v]))
        if rot or (chet and not in_r and bt == Chem.BondType.SINGLE):
            cleave_ep[u] = 1.0
            cleave_ep[v] = 1.0
        bi = rk["bond"].get(bt, 4)
        edge_uv[e_cnt] = (u, v)
        edge_feats[e_cnt] = [bi == 0, bi == 1, bi == 2, bi == 3, bi == 4, conj, in_r, rot, exo, chet, hhet, lab]
        edge_mask[e_cnt] = True
        e_cnt += 1

    el = {6: 0, 1: 0, 7: 0, 8: 0, 16: 0, 15: 0, 9: 0, 17: 0, 35: 0, 53: 0}
    n_arom = 0
    for idx in range(n_orig):
        z = z_nums[idx]
        if z in el:
            el[z] += 1
        nhs = int(atoms[idx].GetTotalNumHs())
        el[1] += nhs
        if aroms[idx]:
            n_arom += 1
        if idx >= v_keep:
            continue
        node_mask[idx] = True
        fq = int(atoms[idx].GetFormalCharge())
        node_cats[idx] = [
            _ATOM_NUM_MAP.get(z, 11), min(degs[idx], 6), max(0, min(4, fq + 2)),
            min(nhs, 4), rk["hyb"].get(atoms[idx].GetHybridization(), 5),
        ]
        rsz = ring_sizes[idx]
        lp, mr = crippen[idx]
        gq = 0.0
        if has_g:
            try:
                gq = float(atoms[idx].GetProp("_GasteigerCharge"))
                if not math.isfinite(gq):
                    gq = 0.0
            except Exception:
                gq = 0.0
        amass = _ATOM_EXACT_MASS.get(z) or float(pt.GetAtomicWeight(z))
        node_cont[idx] = np.array([
            float(aroms[idx]), float(atoms[idx].IsInRing()), float(3 in rsz), float(4 in rsz),
            float(5 in rsz), float(6 in rsz), float(any(s >= 7 for s in rsz)), float(idx in chiral),
            max(-5.0, min(5.0, float(lp))) / 2.0, max(0.0, min(30.0, float(mr))) / 10.0,
            max(-2.0, min(2.0, gq)), max(-2.0, min(2.0, float(fq))),
            amass / 100.0, (amass + nhs * 1.007825) / 100.0, min(degs[idx], 6) / 4.0, cleave_ep[idx],
        ], dtype=np.float16)

    hal = el[9] + el[17] + el[35] + el[53]
    rdb = max(0.0, el[6] - 0.5 * (el[1] + hal) + 0.5 * (el[7] + el[15]) + 1.0)
    comp = np.array([
        el[6] / 40.0, el[1] / 60.0, el[7] / 10.0, el[8] / 15.0, el[16] / 4.0, el[15] / 4.0,
        el[9] / 5.0, el[17] / 4.0, el[35] / 4.0, el[53] / 4.0,
        n_orig / 50.0, len(atom_rings) / 8.0, n_arom / 24.0, rdb / 20.0,
    ], dtype=np.float32)

    m2 = rk["m2"].GetFingerprintAsNumPy(mol).astype(np.uint8)
    maccs = np.asarray(rk["MACCSkeys"].GenMACCSKeys(mol), dtype=np.uint8)
    fp_packed = np.packbits(np.concatenate([m2, maccs]))
    return {
        "node_cats": node_cats, "node_cont": node_cont, "node_mask": node_mask,
        "edge_uv": edge_uv, "edge_feats": edge_feats, "edge_mask": edge_mask,
        "comp": comp, "fp_packed": fp_packed,
    }


# ---------------------------------------------------------------------------
# Padded Neural Architecture (DataParallel-safe, AMP-safe)
# ---------------------------------------------------------------------------
class RelBiasTransformer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.10):
        super().__init__()
        self.nhead = nhead
        self.hd = d_model // nhead
        self.drop_p = dropout
        self.n1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)
        self.d1 = nn.Dropout(dropout)
        self.n2 = nn.LayerNorm(d_model)
        hid = d_model * 2
        self.ff1 = nn.Linear(d_model, hid * 2)
        self.ff2 = nn.Linear(hid, d_model)
        self.d2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, T, 3, self.nhead, self.hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        m = attn_mask.to(q.dtype) if attn_mask is not None else None
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=m, dropout_p=self.drop_p if self.training else 0.0)
        x = x + self.d1(self.out(out.transpose(1, 2).contiguous().view(B, T, D)))
        a, b = self.ff1(self.n2(x)).chunk(2, dim=-1)
        return x + self.d2(self.ff2(F.silu(a) * b))


class PaddedGINE2D(nn.Module):
    """4-layer residual GINEConv + Virtual Node on padded graphs [M, V, ...], DataParallel-safe."""
    def __init__(self, gnn_dim: int = 256, n_layers: int = 4, cross_d: int = 128, dropout: float = 0.10):
        super().__init__()
        self.gnn_dim = gnn_dim
        self.n_layers = n_layers
        emb_dims = (64, 16, 16, 16, 16)
        self.cat_embs = nn.ModuleList([nn.Embedding(nc, ed) for nc, ed in zip(NODE_CAT_DIMS, emb_dims)])
        self.cont_proj = nn.Sequential(nn.Linear(NODE_CONT_DIM, 128), nn.LayerNorm(128), nn.SiLU())
        self.node_in = nn.Sequential(nn.Linear(sum(emb_dims) + 128, gnn_dim), nn.LayerNorm(gnn_dim), nn.SiLU())
        self.vn_init = nn.Parameter(torch.zeros(1, gnn_dim))
        self.eps = nn.Parameter(torch.zeros(n_layers))
        self.node_norms = nn.ModuleList([nn.LayerNorm(gnn_dim) for _ in range(n_layers)])
        self.edge_projs = nn.ModuleList([nn.Sequential(nn.Linear(EDGE_FEAT_DIM, gnn_dim), nn.LayerNorm(gnn_dim)) for _ in range(n_layers)])
        self.node_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(gnn_dim, gnn_dim * 2), nn.LayerNorm(gnn_dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(gnn_dim * 2, gnn_dim))
            for _ in range(n_layers)
        ])
        self.vn_norms = nn.ModuleList([nn.LayerNorm(gnn_dim) for _ in range(n_layers)])
        self.vn_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(gnn_dim, gnn_dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(gnn_dim * 2, gnn_dim))
            for _ in range(n_layers)
        ])
        self.drop = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(gnn_dim)
        self.pool_attn = nn.Sequential(nn.Linear(gnn_dim, gnn_dim // 2), nn.Tanh(), nn.Linear(gnn_dim // 2, 1))
        self.readout_fuse = nn.Sequential(nn.Linear(gnn_dim * 3, gnn_dim), nn.LayerNorm(gnn_dim), nn.SiLU())
        self.atom_cross_proj = nn.Sequential(nn.Linear(gnn_dim, cross_d), nn.LayerNorm(cross_d))

    def forward(
        self, node_cats: torch.Tensor, node_cont: torch.Tensor, node_mask: torch.Tensor,
        edge_uv: torch.Tensor, edge_feats: torch.Tensor, edge_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Trim to active max nodes/edges in this replica batch for ~2.5x speedup
        v_max = max(int(node_mask.sum(dim=1).max().item()), 1)
        e_max = max(int(edge_mask.sum(dim=1).max().item()), 1)
        node_cats = node_cats[:, :v_max]
        node_cont = node_cont[:, :v_max]
        node_mask = node_mask[:, :v_max]
        edge_uv = edge_uv[:, :e_max]
        edge_feats = edge_feats[:, :e_max]
        edge_mask = edge_mask[:, :e_max]
        M, V, _ = node_cats.shape
        nc = node_cats.long()
        cf = node_cont.float()
        cats = [emb(nc[:, :, i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.cat_embs)]
        h = self.node_in(torch.cat(cats + [self.cont_proj(cf)], dim=-1)) * node_mask[:, :, None].to(cf.dtype)

        u = edge_uv[:, :, 0].long().clamp(0, V - 1)
        v = edge_uv[:, :, 1].long().clamp(0, V - 1)
        em = edge_mask[:, :, None].to(h.dtype)
        ef = edge_feats.float()

        # 1-hop atom mass features [M, V, 6]
        with torch.no_grad():
            m0 = cf[:, :, 13] * 100.0
            m1 = m0.clone()
            em_f = edge_mask.float()
            m0_u = torch.gather(m0, 1, u) * em_f
            m0_v = torch.gather(m0, 1, v) * em_f
            m1.scatter_add_(1, v, m0_u)
            m1.scatter_add_(1, u, m0_v)
            atom_m_feat = torch.stack([
                m0 / 100.0, m1.clamp(0.0, 1000.0) / 200.0,
                cf[:, :, 1], cf[:, :, 15], cf[:, :, 0], cf[:, :, 14],
            ], dim=-1)

        vn = self.vn_init.expand(M, self.gnn_dim).to(h.dtype)
        cnt = node_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        nm_f = node_mask[:, :, None].to(h.dtype)

        for l in range(self.n_layers):
            h_in = self.node_norms[l](h + vn[:, None, :]) * nm_f
            e_l = self.edge_projs[l](ef.to(h_in.dtype)) * em
            hu = torch.gather(h_in, 1, u[:, :, None].expand(-1, -1, self.gnn_dim))
            hv = torch.gather(h_in, 1, v[:, :, None].expand(-1, -1, self.gnn_dim))
            msg_uv = F.silu(hu + e_l) * em
            msg_vu = F.silu(hv + e_l) * em
            agg = torch.zeros_like(h_in)
            agg.scatter_add_(1, v[:, :, None].expand(-1, -1, self.gnn_dim), msg_uv)
            agg.scatter_add_(1, u[:, :, None].expand(-1, -1, self.gnn_dim), msg_vu)
            h = h + self.drop(self.node_mlps[l]((1.0 + self.eps[l].to(h_in.dtype)) * h_in + agg)) * nm_f
            g_mean = (h.float().sum(dim=1) / cnt).to(h.dtype)
            vn = vn + self.drop(self.vn_mlps[l](self.vn_norms[l](vn + g_mean)))

        h_fin = self.final_norm(h) * nm_f
        aw = torch.softmax(self.pool_attn(h_fin).squeeze(-1).masked_fill(~node_mask, -1e4), dim=1)
        g_attn = (h_fin.float() * aw[:, :, None]).sum(dim=1).to(h_fin.dtype)
        g_mean = (h_fin.float().sum(dim=1) / cnt).to(h_fin.dtype)
        h_mol = self.readout_fuse(torch.cat([g_attn, g_mean, vn], dim=-1))
        H_atom = self.atom_cross_proj(h_fin)
        return h_mol, H_atom, atom_m_feat, node_mask


class SpecGraphXAllAdduct(nn.Module):
    """Unified Multi-Adduct Multi-CE Graph Cross-Attention + Sparse Forward MS/MS Scorer."""
    def __init__(self, width: int = 256, gnn_dim: int = 256, cross_d: int = 128, cross_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        self.d = width
        self.heads = 8
        self.cross_d = cross_d
        self.cross_heads = cross_heads
        self.cross_hd = cross_d // cross_heads
        n_freq = 16
        wavelengths = torch.logspace(math.log10(2000.0), math.log10(0.015), n_freq, dtype=torch.float32)
        self.register_buffer("omega", (2.0 * math.pi) / wavelengths)
        self.register_buffer("diag_nl", torch.tensor(DIAG_NL_MASSES, dtype=torch.float32))
        self.mz_gate = nn.Parameter(torch.linspace(1.0, 0.35, n_freq))
        self.nl_gate = nn.Parameter(torch.linspace(1.0, 0.35, n_freq))

        in_dim = 10 + 4 * n_freq + len(DIAG_NL_MASSES) * 2
        self.peak_in = nn.Sequential(nn.Linear(in_dim, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width))
        self.pair_proj = nn.Linear(2, self.heads, bias=False)
        self.meta_enc = nn.Sequential(nn.Linear(META_DIM, width), nn.LayerNorm(width), nn.SiLU())
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, width)
        self.instr_emb = nn.Embedding(NUM_INSTRUMENTS, width)
        self.cls_peak = nn.Parameter(torch.zeros(1, 1, width))
        self.peak_layers = nn.ModuleList([RelBiasTransformer(width, self.heads, dropout=dropout) for _ in range(3)])
        self.peak_norm = nn.LayerNorm(width)
        self.peak_pool = nn.Sequential(nn.Linear(width, width // 2), nn.Tanh(), nn.Linear(width // 2, 1))
        self.peak_tok_cross = nn.Sequential(nn.Linear(width, cross_d), nn.LayerNorm(cross_d), nn.SiLU())
        self.pk_cross_pool = nn.Sequential(nn.Linear(cross_d, cross_d // 2), nn.Tanh(), nn.Linear(cross_d // 2, 1))

        self.spec_proj = nn.Linear(width, 256)
        self.cross_q_proj = nn.Sequential(nn.Linear(width, cross_d), nn.LayerNorm(cross_d))
        self.comp_head = nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, COMP_DIM))
        self.spec_fp_proj = nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96))

        self.mol_gnn = PaddedGINE2D(gnn_dim=gnn_dim, n_layers=4, cross_d=cross_d, dropout=dropout)
        self.mol_proj = nn.Linear(gnn_dim, 256)
        self.cross_g_proj = nn.Sequential(nn.Linear(gnn_dim, cross_d), nn.LayerNorm(cross_d))
        self.mol_fp_proj = nn.Sequential(nn.Linear(FP_BITS, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.20), nn.Linear(128, 96))

        # Peak-to-Atom Cross-Attention
        self.q_cross = nn.Linear(cross_d, cross_d, bias=False)
        self.k_cross = nn.Linear(cross_d, cross_d, bias=False)
        self.v_spec = nn.Linear(cross_d, cross_d)
        self.v_atom = nn.Linear(cross_d, cross_d)
        self.pk_mb_proj = nn.Linear(6, cross_heads * 4)
        self.at_mb_proj = nn.Linear(6, cross_heads * 4)
        self.cross_temp = nn.Parameter(torch.full((cross_heads,), 8.0))
        self.cross_mlp = nn.Sequential(nn.Linear(cross_d * 4 + 2, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(dropout), nn.Linear(160, 1))
        self.bilin_mlp = nn.Sequential(nn.Linear(cross_d * 2, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, 1))

        # Sparse Forward Fragment (512) + Neutral-Loss (256) Head conditioned on (h_mol, cond)
        self.fwd_cond_net = nn.Sequential(
            nn.Linear(gnn_dim + width, 384), nn.LayerNorm(384), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(384, 384), nn.LayerNorm(384), nn.SiLU(),
        )
        self.fwd_frag_head = nn.Linear(384, FRAG_BINS)
        self.fwd_nl_head = nn.Linear(384, NL_BINS)

        # Calibrated Head Weights (per-adduct bias + global scales)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))
        self.fp_scale = nn.Parameter(torch.tensor(-0.5))
        self.fwd_scale = nn.Parameter(torch.tensor(1.5))
        self.comp_scale = nn.Parameter(torch.tensor(-1.0))
        self.adduct_bias = nn.Embedding(NUM_ADDUCTS, 1)
        nn.init.zeros_(self.adduct_bias.weight)

    def encode_spectrum(
        self, raw_peaks: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor,
        adduct: torch.Tensor, instr: torch.Tensor, augment: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, L, _ = raw_peaks.shape
        device = raw_peaks.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            valid = torch.arange(L, device=device)[None, :] < lengths[:, None]
            mz = raw_peaks[:, :, 0].float()
            it = raw_peaks[:, :, 1].float().clamp_min(0.0)
            if augment and self.training:
                mz = mz * (1.0 + 4e-6 * torch.randn_like(mz))
                it = it * torch.exp(0.10 * torch.randn_like(it))
                keep = (torch.rand_like(it) > 0.08) | (it >= 0.99 * it.max(dim=1, keepdim=True).values)
                valid = torch.where((valid & keep).sum(dim=1, keepdim=True) >= 2, valid & keep, valid)
                it = (it * valid.float())
                it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)

            prec = (meta[:, 0:1].float() * 1000.0).clamp_min(1.0)
            neut = (meta[:, 1:2].float() * 1000.0).clamp_min(1.0)
            pol = meta[:, 7:8].float()
            loss_da = (prec - mz).clamp_min(0.0)
            nl_M = (neut - (mz - pol * 1.007276)).clamp_min(0.0)
            sqrt_it = it.sqrt()
            log_it = torch.log1p(100.0 * it) / math.log(101.0)
            tic_it = it / (it * valid.float()).sum(dim=1, keepdim=True).clamp_min(1e-8)
            order = torch.argsort(-it.masked_fill(~valid, -1.0), dim=1)
            ranks = torch.empty_like(order, dtype=torch.float32)
            ranks.scatter_(1, order, torch.arange(L, device=device, dtype=torch.float32)[None, :].expand(B, L))
            rank_norm = ranks / lengths.float().clamp_min(1.0)[:, None]
            abs_diff = (prec - mz).abs()
            with torch.no_grad():
                d_min = torch.minimum(
                    (loss_da.unsqueeze(-1) - self.diag_nl[None, None, :]).square(),
                    (nl_M.unsqueeze(-1) - self.diag_nl[None, None, :]).square(),
                )
                diag_rbf = torch.cat([torch.exp(-d_min / (2 * 0.015 ** 2)), torch.exp(-d_min / (2 * 0.08 ** 2))], dim=-1)
                dmz = (mz[:, :, None] - mz[:, None, :]).abs()
                km = mz * (14.0 / 14.01565)
                kmd = km - torch.round(km)
                pair_f = torch.stack([torch.log1p(dmz) / 7.0, (kmd[:, :, None] - kmd[:, None, :]).abs()], dim=-1)
            mg, ng = self.mz_gate.float()[None, None, :], self.nl_gate.float()[None, None, :]
            mz_ang = mz.unsqueeze(-1) * self.omega
            nl_ang = loss_da.unsqueeze(-1) * self.omega
            pk_cont = torch.stack([
                mz / 1000.0, loss_da / 1000.0, nl_M / 1000.0, (mz / prec).clamp(0.0, 2.0),
                sqrt_it, log_it, tic_it, rank_norm, abs_diff.lt(0.05).float(), kmd,
            ], dim=-1)
            peak_x = torch.cat([
                pk_cont, torch.sin(mz_ang) * mg, torch.cos(mz_ang) * mg,
                torch.sin(nl_ang) * ng, torch.cos(nl_ang) * ng, diag_rbf,
            ], dim=-1) * valid.unsqueeze(-1).float()
            pk_m = torch.stack([mz / 1000.0, abs_diff / 1000.0, nl_M / 1000.0, (mz / prec).clamp(0.0, 2.0), sqrt_it, torch.log1p(abs_diff) / 7.0], dim=-1)

        cond = self.meta_enc(meta.float()) + self.adduct_emb(adduct.clamp(0, NUM_ADDUCTS - 1)) + self.instr_emb(instr.clamp(0, NUM_INSTRUMENTS - 1))
        pb = self.pair_proj(pair_f).permute(0, 3, 1, 2)
        fb = torch.zeros((B, self.heads, L + 1, L + 1), device=device, dtype=pb.dtype)
        fb[:, :, 1:, 1:] = pb
        kpad = torch.cat([torch.zeros((B, 1), device=device, dtype=torch.bool), ~valid], dim=1)
        fb = fb.masked_fill(kpad[:, None, None, :], -1e4)

        seq = torch.cat([self.cls_peak.expand(B, -1, -1) + cond[:, None, :], self.peak_in(peak_x.to(cond.dtype))], dim=1)
        for layer in self.peak_layers:
            seq = layer(seq, attn_mask=fb)
        seq = self.peak_norm(seq)
        h_cls, h_tok = seq[:, 0], seq[:, 1:]
        pw = torch.softmax(self.peak_pool(h_tok).squeeze(-1).masked_fill(~valid, -1e4), dim=1)
        h_q = h_cls + torch.einsum("bl,bld->bd", pw, h_tok) + cond

        H_spec = self.peak_tok_cross(h_tok)
        P = min(48, L)
        _, top_ix = torch.topk((sqrt_it + 0.1 * log_it).masked_fill(~valid, -1e4), k=P, dim=1)
        H_s = torch.gather(H_spec, 1, top_ix[:, :, None].expand(B, P, self.cross_d))
        pm_s = torch.gather(pk_m, 1, top_ix[:, :, None].expand(B, P, 6))
        val_s = torch.gather(valid, 1, top_ix)

        tau_s = F.softplus(self.cross_temp).clamp(0.5, 30.0).sqrt().view(1, 1, self.cross_heads, 1).to(H_s.dtype)
        qc = F.normalize(self.q_cross(H_s).view(B, P, self.cross_heads, self.cross_hd), dim=-1)
        q_aug = torch.cat([qc * tau_s, self.pk_mb_proj(pm_s.to(qc.dtype)).view(B, P, self.cross_heads, 4)], dim=-1)
        wp = torch.softmax(self.pk_cross_pool(H_s).squeeze(-1).masked_fill(~val_s, -1e4), dim=1)

        return {
            "cond": cond, "h_q": h_q, "z_q": F.normalize(self.spec_proj(h_q), dim=-1),
            "u_q": self.cross_q_proj(h_q), "z_fp_q": F.normalize(self.spec_fp_proj(h_q), dim=-1),
            "pred_comp": self.comp_head(h_q), "H_spec": H_s, "q_aug": q_aug,
            "v_spec": self.v_spec(H_s).view(B, P, self.cross_heads, self.cross_hd),
            "spec_mask": val_s, "w_p": wp,
        }

    def encode_molecules(
        self, node_cats: torch.Tensor, node_cont: torch.Tensor, node_mask: torch.Tensor,
        edge_uv: torch.Tensor, edge_feats: torch.Tensor, edge_mask: torch.Tensor,
        fp_bits: torch.Tensor, comp_vec: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h_mol, H_atom, atom_m_feat, trimmed_mask = self.mol_gnn(node_cats, node_cont, node_mask, edge_uv, edge_feats, edge_mask)
        M, V, _ = H_atom.shape
        kc = F.normalize(self.k_cross(H_atom).view(M, V, self.cross_heads, self.cross_hd), dim=-1)
        tau_s = F.softplus(self.cross_temp).clamp(0.5, 30.0).sqrt().view(1, 1, self.cross_heads, 1).to(kc.dtype)
        k_aug = torch.cat([kc * tau_s, self.at_mb_proj(atom_m_feat.to(kc.dtype)).view(M, V, self.cross_heads, 4)], dim=-1)
        return {
            "h_m": h_mol, "z_m": F.normalize(self.mol_proj(h_mol), dim=-1),
            "u_m": self.cross_g_proj(h_mol), "z_fp_m": F.normalize(self.mol_fp_proj(fp_bits.float()), dim=-1),
            "comp": comp_vec.float(), "H_atom": H_atom, "k_aug": k_aug,
            "v_atom": self.v_atom(H_atom).view(M, V, self.cross_heads, self.cross_hd), "atom_mask": trimmed_mask,
        }

    def forward(
        self,
        raw_peaks: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor, instr: torch.Tensor,
        node_cats: torch.Tensor, node_cont: torch.Tensor, node_mask: torch.Tensor,
        edge_uv: torch.Tensor, edge_feats: torch.Tensor, edge_mask: torch.Tensor,
        fp_bits: torch.Tensor, comp_vec: torch.Tensor, cand_mask: torch.Tensor | None = None,
        fwd_target: torch.Tensor | None = None, augment: bool = False,
    ) -> dict[str, torch.Tensor]:
        """DataParallel-compatible candidate list forward: [B, K, ...] candidate graphs."""
        B, K = node_cats.shape[:2]
        sp = self.encode_spectrum(raw_peaks, lengths, meta, adduct, instr, augment=augment)
        flat_n = lambda t: t.reshape(B * K, *t.shape[2:])
        mo = self.encode_molecules(
            flat_n(node_cats), flat_n(node_cont), flat_n(node_mask),
            flat_n(edge_uv), flat_n(edge_feats), flat_n(edge_mask),
            flat_n(fp_bits), flat_n(comp_vec),
        )
        unflat = lambda t: t.reshape(B, K, *t.shape[1:])
        h_m = unflat(mo["h_m"])
        z_m = unflat(mo["z_m"])
        u_m = unflat(mo["u_m"])
        z_fp_m = unflat(mo["z_fp_m"])
        comp_m = unflat(mo["comp"])
        H_atom_c = unflat(mo["H_atom"])
        k_aug_c = unflat(mo["k_aug"])
        v_atom_c = unflat(mo["v_atom"])
        amask_c = unflat(mo["atom_mask"])

        inv_temp = torch.exp(self.logit_scale.clamp(math.log(5.0), math.log(30.0)))
        s_bi = inv_temp * torch.einsum("bd,bkd->bk", sp["z_q"].float(), z_m.float())
        uq_e = sp["u_q"][:, None, :].expand_as(u_m)
        s_bil = self.bilin_mlp(torch.cat([uq_e * u_m, (uq_e - u_m).abs()], dim=-1)).squeeze(-1).float()

        with torch.amp.autocast(device_type=raw_peaks.device.type, enabled=False):
            logits = torch.einsum("bphd,bkvhd->bkhpv", sp["q_aug"].float(), k_aug_c.float())
            lp2a = logits.masked_fill(~amask_c[:, :, None, None, :], -1e4)
            Ap = torch.einsum("bkhpv,bkvhd->bkphd", torch.softmax(lp2a, dim=-1), v_atom_c.float()).reshape(B, K, sp["H_spec"].shape[1], self.cross_d)
            la2p = logits.masked_fill(~sp["spec_mask"][:, None, None, :, None], -1e4)
            Sv = torch.einsum("bkhpv,bphd->bkvhd", torch.softmax(la2p, dim=-2), sp["v_spec"].float()).reshape(B, K, H_atom_c.shape[2], self.cross_d)
            wp = sp["w_p"].float()[:, None, :, None]
            wv = (amask_c.float() / amask_c.float().sum(dim=-1, keepdim=True).clamp_min(1.0))[:, :, :, None]
            cf = torch.cat([
                (wp * (Ap * sp["H_spec"].float()[:, None, :, :])).sum(dim=2),
                (wp * Ap).sum(dim=2),
                (wv * (Sv * H_atom_c.float())).sum(dim=2),
                (wv * Sv).sum(dim=2),
                (sp["w_p"].float()[:, None, :] * lp2a.max(dim=-1).values.mean(dim=2)).sum(dim=-1, keepdim=True) / 10.0,
                (wv.squeeze(-1) * la2p.max(dim=-2).values.mean(dim=2)).sum(dim=-1, keepdim=True) / 10.0,
            ], dim=-1)
        s_cross = self.cross_mlp(cf.to(self.cross_mlp[0].weight.dtype)).squeeze(-1).float()
        s_fp = 0.30 * F.softplus(self.fp_scale).clamp_max(6.0) * torch.einsum("bd,bkd->bk", sp["z_fp_q"].float(), z_fp_m.float())
        s_comp = -F.softplus(self.comp_scale) * (sp["pred_comp"].float()[:, None, :] - comp_m.float()).square().mean(dim=-1)

        # Forward binned spectrum prediction conditioned on (h_m, cond)
        cond_e = sp["cond"][:, None, :].expand(B, K, -1)
        fh = self.fwd_cond_net(torch.cat([h_m, cond_e], dim=-1))
        pf_frag = F.softplus(self.fwd_frag_head(fh).float())
        pf_nl = F.softplus(self.fwd_nl_head(fh).float())
        pf_frag_n = pf_frag / pf_frag.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        pf_nl_n = pf_nl / pf_nl.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        if fwd_target is not None:
            tf = fwd_target[:, None, :FRAG_BINS].float()
            tn = fwd_target[:, None, FRAG_BINS:].float()
            cos_f = (pf_frag_n * tf).sum(dim=-1)
            cos_n = (pf_nl_n * tn).sum(dim=-1)
            # Root spectral JS similarity
            pa = pf_frag / pf_frag.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            tb = tf / tf.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            m_ab = 0.5 * (pa + tb)
            js_f = 0.5 * ((pa * torch.log((pa + 1e-7) / (m_ab + 1e-7))).sum(dim=-1) + (tb * torch.log((tb + 1e-7) / (m_ab + 1e-7))).sum(dim=-1)) / math.log(2.0)
            s_fwd = F.softplus(self.fwd_scale) * (0.5 * cos_f + 0.3 * (1.0 - js_f.clamp(0.0, 1.0)) + 0.2 * cos_n)
        else:
            s_fwd = torch.zeros_like(s_bi)

        total = s_bi + s_bil + s_cross + s_fp + s_comp + s_fwd + self.adduct_bias(adduct.clamp(0, NUM_ADDUCTS - 1)).float()
        if cand_mask is not None:
            total = total.masked_fill(~cand_mask, -1e4)
        return {
            "total": total, "s_bi": s_bi, "s_cross": s_cross, "s_fwd": s_fwd,
            "pred_comp": sp["pred_comp"].float(),
            "pos_frag_norm": pf_frag_n[:, 0], "pos_nl_norm": pf_nl_n[:, 0],
            "pos_frag_prob": pf_frag[:, 0] / pf_frag[:, 0].sum(dim=-1, keepdim=True).clamp_min(1e-6),
        }
