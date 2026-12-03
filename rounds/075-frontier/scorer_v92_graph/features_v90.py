"""Scorer v92-GraphSpec spectrum & pure-RDKit 2D molecular graph feature extraction (RDKit 2026.03.3).

Drop-in compatible with Scorer v90/v91 spectrum/metadata contract while replacing the
pure-fingerprint molecule tower with a rich 2D Molecular Graph representation
(node features, bond/cleavage edge features, heavy-atom composition, cleavage motifs)
plus a compact Morgan2+RDKit+MACCS residual fingerprint vector.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Canonical Adduct & Instrument Vocabularies (25 adducts, 8 instrument families)
# Tuple: (id, n_mer, mass_offset_da, charge, polarity)
# ---------------------------------------------------------------------------
ADDUCT_SPECS: dict[str, tuple[int, int, float, int, int]] = {
    "[M+H]+":          (1,  1,  +1.007276, 1, +1),
    "[M-H]-":          (2,  1,  -1.007276, 1, -1),
    "[2M+Na]+":        (3,  2, +22.989218, 1, +1),
    "[M+Na]+":         (4,  1, +22.989218, 1, +1),
    "[2M+H]+":         (5,  2,  +1.007276, 1, +1),
    "[M+CH2O2-H]-":    (6,  1, +44.998201, 1, -1),
    "[2M-H]-":         (7,  2,  -1.007276, 1, -1),
    "[M+NH4]+":        (8,  1, +18.033823, 1, +1),
    "[M+Cl]-":         (9,  1, +34.969402, 1, -1),
    "[M-H2O+H]+":      (10, 1, -17.003288, 1, +1),
    "[M+K]+":          (11, 1, +38.963158, 1, +1),
    "[M]+":            (12, 1,  -0.000549, 1, +1),
    "[M+C2H4O2-H]-":   (13, 1, +59.013851, 1, -1),
    "[M-2H2O+H]+":     (14, 1, -35.013853, 1, +1),
    "[M+2H]2+":        (15, 1,  +2.014552, 2, +1),
    "[2M+Na-2H]-":     (16, 2, +20.974666, 1, -1),
    "[2M+CH2O2-H]-":   (17, 2, +44.998201, 1, -1),
    "[M-H2O]+":        (18, 1, -18.011113, 1, +1),
    "[M-CH3]-":        (19, 1, -15.022927, 1, -1),
    "[M-2H]2-":        (20, 1,  -2.014552, 2, -1),
    "[M]-":            (21, 1,  +0.000549, 1, -1),
    "[2M+NH4]+":       (22, 2, +18.033823, 1, +1),
    "[M-H2O-H]-":      (23, 1, -19.017841, 1, -1),
    "[M+C2H4N]+":      (24, 1, +42.033825, 1, +1),
}

ADDUCT_ALIASES: dict[str, str] = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+HCO2]-": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M-H4O2+H]+": "[M-2H2O+H]+",
    "[M+HAc-H]-": "[M+C2H4O2-H]-",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M+CH3COOH-H]-": "[M+C2H4O2-H]-",
    "[M+H3N+H]+": "[M+NH4]+",
    "[M+NH3+H]+": "[M+NH4]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M-2H]-": "[M-2H]2-",
    "[M-2H]--": "[M-2H]2-",
    "[M-H2]2-": "[M-2H]2-",
    "[M+2H]++": "[M+2H]2+",
    "[M+ACN+H]+": "[M+C2H4N]+",
    "[M+CH3CN+H]+": "[M+C2H4N]+",
    "[M+C2H3N+H]+": "[M+C2H4N]+",
    "M+H": "[M+H]+",
    "M+H+": "[M+H]+",
    "[M+H]1+": "[M+H]+",
    "M-H": "[M-H]-",
    "M-H-": "[M-H]-",
    "[M-H]1-": "[M-H]-",
    "M+Na": "[M+Na]+",
    "M+Na+": "[M+Na]+",
    "[M+Na]1+": "[M+Na]+",
    "M+NH4": "[M+NH4]+",
    "M+NH4+": "[M+NH4]+",
    "[M+NH4]1+": "[M+NH4]+",
    "M+K": "[M+K]+",
    "M+K+": "[M+K]+",
    "[M+K]1+": "[M+K]+",
    "M+Cl": "[M+Cl]-",
    "M+Cl-": "[M+Cl]-",
    "[M+Cl]1-": "[M+Cl]-",
    "M+H-H2O": "[M-H2O+H]+",
    "M+H-H2O+": "[M-H2O+H]+",
    "[M-H2O+H]1+": "[M-H2O+H]+",
    "[M+H-H2O]1+": "[M-H2O+H]+",
    "[M-2H2O+H]1+": "[M-2H2O+H]+",
    "[M+H-2H2O]1+": "[M-2H2O+H]+",
    "M+FA-H": "[M+CH2O2-H]-",
    "[M+FA-H]1-": "[M+CH2O2-H]-",
    "[M+HCOO]1-": "[M+CH2O2-H]-",
    "[M+CH2O2-H]1-": "[M+CH2O2-H]-",
    "M+Ac-H": "[M+C2H4O2-H]-",
    "M+HAc-H": "[M+C2H4O2-H]-",
    "[M+HAc-H]1-": "[M+C2H4O2-H]-",
    "[M+C2H4O2-H]1-": "[M+C2H4O2-H]-",
    "2M+H": "[2M+H]+",
    "2M+H+": "[2M+H]+",
    "[2M+H]1+": "[2M+H]+",
    "2M+Na": "[2M+Na]+",
    "2M+Na+": "[2M+Na]+",
    "[2M+Na]1+": "[2M+Na]+",
    "2M-H": "[2M-H]-",
    "2M-H-": "[2M-H]-",
    "[2M-H]1-": "[2M-H]-",
    "[2M+NH4]1+": "[2M+NH4]+",
    "[M+2H]+2": "[M+2H]2+",
    "M+2H": "[M+2H]2+",
    "[M-2H]-2": "[M-2H]2-",
    "[M]+*": "[M]+",
    "[M].+": "[M]+",
    "[M]+.": "[M]+",
    "[M]1+": "[M]+",
    "M+": "[M]+",
    "[M]-.": "[M]-",
    "[M].-": "[M]-",
    "[M]1-": "[M]-",
    "M-": "[M]-",
    "[M-H-H2O]1-": "[M-H2O-H]-",
    "[M-H2O-H]1-": "[M-H2O-H]-",
    "[M+ACN+H]1+": "[M+C2H4N]+",
}

NUM_ADDUCTS = 25
NUM_INSTRUMENTS = 8

V80_ADDUCTS = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+",
    "[M+Cl]-", "[M+FA-H]-", "[M+H-H2O]+", "[M+2H]2+", "[M-2H]2-",
]

# 2D Graph dimensions & Compact FP residual dims
MAX_ATOMS = 96
NODE_CAT_DIMS = (12, 7, 5, 5, 6)   # atom_type, degree, formal_q+2, total_h, hyb
NODE_CAT_DIM = 5
NODE_CONT_DIM = 16
EDGE_FEAT_DIM = 12
COMP_DIM = 14
MOTIF_DIM = 16
META_DIM = 12

M2_BITS = 2048
RD_BITS = 1024
MACCS_BITS = 167
FP_BITS = M2_BITS + RD_BITS + MACCS_BITS   # 3239
FP_PACKED_BYTES = (FP_BITS + 7) // 8       # 405

_ATOM_NUM_MAP = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4, 9: 5, 17: 6, 35: 7, 53: 8, 14: 9, 5: 10}
_ATOM_EXACT_MASS = {
    1: 1.007825,
    5: 11.009305,
    6: 12.000000,
    7: 14.003074,
    8: 15.994915,
    9: 18.998403,
    14: 27.976927,
    15: 30.973762,
    16: 31.972071,
    17: 34.968853,
    35: 78.918338,
    53: 126.904473,
}


def parse_adduct(adduct: Any) -> tuple[int, int, float, int, int]:
    s = re.sub(r"\s+", "", str(adduct)) if adduct is not None else ""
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
    if instrument is None:
        return 0
    s = str(instrument).strip().lower()
    if not s or s in ("none", "nan", "null", "unknown", "na", "n/a"):
        return 0
    if "timstof" in s:
        return 1
    if any(k in s for k in ("orbitrap", "exactive", "qexactive", "qe focus", "exploris", "lumos", "velos", "fusion", "astral", "qft", "itft")):
        return 2
    if any(k in s for k in ("qtof", "q-tof", "tof", "maxis", "impact", "synapt", "xevo", "tripletof", "zenotof", "agilent 65", "sciex")):
        return 3
    if any(k in s for k in ("fticr", "ft-icr", "ftms", "hybrid ft", "esi-ft")):
        return 4
    if any(k in s for k in ("ion trap", "iontrap", "trap", "ltq", "hct", "amazon", "qit", "esi-it")):
        return 5
    if any(k in s for k in ("qqq", "triple quad", "tsq", "qtrap", "qq", "api3000")):
        return 6
    return 7


def array_value(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x.astype(np.float32, copy=False).reshape(-1)
    if isinstance(x, (list, tuple)):
        return np.asarray(x, dtype=np.float32).reshape(-1)
    if isinstance(x, (int, float, np.number)):
        return np.asarray([float(x)], dtype=np.float32)
    if isinstance(x, str):
        s = x.strip()
        if not s or s.lower() in ("none", "nan", "null", "unknown"):
            return np.empty(0, dtype=np.float32)
        try:
            v = json.loads(s)
            return np.asarray(v, dtype=np.float32).reshape(-1)
        except (ValueError, TypeError):
            pass
        try:
            v = ast.literal_eval(s)
            return np.asarray(v, dtype=np.float32).reshape(-1)
        except (ValueError, SyntaxError):
            pass
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
        return np.asarray([float(n) for n in nums], dtype=np.float32) if nums else np.empty(0, dtype=np.float32)
    return np.asarray(x, dtype=np.float32).reshape(-1)


def extract_peaks_raw(
    mzs: Any,
    intensities: Any,
    precursor: float,
    max_peaks: int = 128,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Return exact float32 (mz, norm_intensity) pairs [max_peaks, 2], n_valid, and 4 peak stats."""
    mz = array_value(mzs)
    it = array_value(intensities)
    if len(mz) != len(it):
        raise ValueError("Peak and intensity lengths differ")
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    mz, it = mz[keep], it[keep]
    n_raw = len(mz)
    if n_raw == 0:
        raise ValueError("No valid peaks")
    prec = float(precursor)
    if not math.isfinite(prec) or prec <= 0.0:
        raise ValueError("Invalid precursor")
    in_range = mz <= (prec + 50.0)
    if int(in_range.sum()) >= 3:
        mz_use, it_use = mz[in_range], it[in_range]
    else:
        mz_use, it_use = mz, it
    ix = np.argsort(-it_use, kind="stable")[:max_peaks]
    ix = ix[np.argsort(mz_use[ix], kind="stable")]
    mz_sel = mz_use[ix]
    it_sel = it_use[ix]
    it_max = float(it_sel.max())
    if it_max <= 0.0 or not math.isfinite(it_max):
        raise ValueError("Invalid intensities")
    it_norm = it_sel / it_max
    out = np.zeros((max_peaks, 2), dtype=np.float32)
    n_kept = len(mz_sel)
    out[:n_kept, 0] = mz_sel
    out[:n_kept, 1] = it_norm
    tic = float(it_norm.sum()) + 1e-8
    frac_above = float((mz_sel > prec - 0.5).sum()) / max(n_kept, 1)
    base_frac = 1.0 / tic
    med_mz_ratio = float(np.median(mz_sel)) / max(prec, 1.0)
    pstats = np.array(
        [math.log1p(n_raw) / 6.0, frac_above, base_frac, min(med_mz_ratio, 2.0)],
        dtype=np.float32,
    )
    return out, n_kept, pstats


def parse_ce(ce: Any) -> tuple[float, float, float, float]:
    if ce is None:
        return 0.0, 0.0, 0.0, 0.0
    try:
        a = array_value(ce)
        a = a[np.isfinite(a) & (a >= 0.0)]
        if len(a) == 0:
            return 0.0, 0.0, 0.0, 0.0
        a = np.clip(a, 0.0, 500.0)
        mean_ev = float(a.mean()) / 100.0
        std_ev = float(a.std()) / 50.0 if len(a) > 1 else 0.0
        cnt = min(float(len(a)), 8.0) / 5.0
        return mean_ev, 1.0, std_ev, cnt
    except (ValueError, TypeError):
        return 0.0, 0.0, 0.0, 0.0


def normalize_ce_bin(ce: Any) -> int:
    ce_mean, ce_known, _, _ = parse_ce(ce)
    if ce_known < 0.5:
        return 0
    ev = ce_mean * 100.0
    if ev < 15.0:
        return 1
    if ev < 30.0:
        return 2
    if ev < 50.0:
        return 3
    return 4


def extract_metadata(
    precursor: float,
    adduct: Any,
    mode: Any,
    ce: Any,
    instrument: Any = "",
    pstats: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    prec = float(precursor)
    aid, n_mer, off, charge, ad_pol = parse_adduct(adduct)
    iid = parse_instrument(instrument)
    neut = max(1.0, (charge * prec - off) / n_mer)
    mode_s = str(mode).strip().lower() if mode is not None else ""
    if mode_s in ("positive", "pos", "1", "+", "p"):
        pol = 1.0
    elif mode_s in ("negative", "neg", "-1", "-", "n"):
        pol = -1.0
    else:
        pol = float(ad_pol)
    ce_mean, ce_known, ce_std, ce_cnt = parse_ce(ce)
    if pstats is None:
        ps = (0.0, 0.0, 0.0, 0.0)
    else:
        ps = (float(pstats[0]), float(pstats[1]), float(pstats[2]), float(pstats[3]))
    meta = np.array(
        [
            prec / 1000.0,
            neut / 1000.0,
            math.log1p(neut) / 7.0,
            ce_mean,
            ce_known,
            ce_std,
            ce_cnt,
            pol,
            float(n_mer > 1),
            ps[0],
            ps[1],
            ps[2],
        ],
        dtype=np.float32,
    )
    return meta, aid, iid


# ---------------------------------------------------------------------------
# RDKit Molecule Canonicalization, Generic Murcko Scaffolds, 2D Graph Extractor
# ---------------------------------------------------------------------------
_RDKIT_CACHE: dict[str, Any] = {}


def _init_rdkit(max_tautomers: int = 200):
    if _RDKIT_CACHE:
        return _RDKIT_CACHE
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    _RDKIT_CACHE["Chem"] = Chem
    _RDKIT_CACHE["AllChem"] = AllChem
    _RDKIT_CACHE["MACCSkeys"] = MACCSkeys
    _RDKIT_CACHE["rdMolDescriptors"] = rdMolDescriptors
    _RDKIT_CACHE["MurckoScaffold"] = MurckoScaffold
    _RDKIT_CACHE["pt"] = Chem.GetPeriodicTable()
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(max_tautomers)
    te.SetMaxTransforms(max_tautomers)
    _RDKIT_CACHE["taut"] = te
    _RDKIT_CACHE["hyb_map"] = {
        Chem.HybridizationType.SP: 0,
        Chem.HybridizationType.SP2: 1,
        Chem.HybridizationType.SP3: 2,
        Chem.HybridizationType.SP3D: 3,
        Chem.HybridizationType.SP3D2: 4,
    }
    _RDKIT_CACHE["bond_map"] = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3,
    }
    _RDKIT_CACHE["m2"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=M2_BITS, includeChirality=False)
    _RDKIT_CACHE["rd"] = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=5, fpSize=RD_BITS)
    return _RDKIT_CACHE


def generic_core_strings(mol) -> set[str]:
    rk = _init_rdkit()
    Chem = rk["Chem"]
    murcko = rk["MurckoScaffold"]
    core = murcko.GetScaffoldForMol(mol)
    if not core.GetNumAtoms():
        return set()
    generic = murcko.MakeScaffoldGeneric(core)
    stripped = murcko.GetScaffoldForMol(generic)
    return {Chem.MolToSmiles(m, isomericSmiles=False) for m in (generic, stripped)} - {""}


def generic_core_hashes(mol) -> set[str]:
    return {hashlib.sha256(c.encode()).hexdigest() for c in generic_core_strings(mol)}


def extract_mol_graph_2d(mol, max_atoms: int = MAX_ATOMS) -> dict[str, Any]:
    """Extract pure-RDKit 2D molecular graph tensors, formula composition, and cleavage motifs."""
    rk = _init_rdkit()
    Chem = rk["Chem"]
    rdmd = rk["rdMolDescriptors"]
    pt = rk["pt"]
    hyb_map = rk["hyb_map"]
    bond_map = rk["bond_map"]

    n_orig = mol.GetNumAtoms()
    if n_orig <= 0:
        raise ValueError("Empty molecule")

    # Compute Crippen & Gasteiger on the full molecule before any truncation
    crippen = rdmd._CalcCrippenContribs(mol)
    try:
        rk["AllChem"].ComputeGasteigerCharges(mol)
        has_gasteiger = True
    except Exception:
        has_gasteiger = False

    chiral_set = {idx for idx, _ in Chem.FindMolChiralCenters(mol, includeUnassigned=True)}
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    n_rings = len(atom_rings)

    ring_sizes: list[set[int]] = [set() for _ in range(n_orig)]
    for ring in atom_rings:
        rsz = len(ring)
        for aidx in ring:
            ring_sizes[aidx].add(rsz)

    # Precompute full-molecule element composition, RDB, and motif flags
    el = {6: 0, 1: 0, 7: 0, 8: 0, 16: 0, 15: 0, 9: 0, 17: 0, 35: 0, 53: 0}
    n_arom_atoms = 0
    has_charged = False
    has_c_double_o = [False] * n_orig
    has_oh = False
    has_nh = False
    has_cooh_ester = False
    has_amide = False
    has_ether = False
    has_ketone_ald = False
    has_heterocycle = False
    has_rot_cleavage = False
    has_sugar_ring = False

    atoms_list = list(mol.GetAtoms())
    degs = [a.GetDegree() for a in atoms_list]
    z_nums = [a.GetAtomicNum() for a in atoms_list]
    aroms = [a.GetIsAromatic() for a in atoms_list]

    for idx, atom in enumerate(atoms_list):
        z = z_nums[idx]
        if z in el:
            el[z] += 1
        nhs = int(atom.GetTotalNumHs())
        el[1] += nhs
        if aroms[idx]:
            n_arom_atoms += 1
        if atom.GetFormalCharge() != 0:
            has_charged = True
        if z == 8 and nhs >= 1 and degs[idx] == 1:
            # Wait: check single-bonded OH (neighbor check below or degree==1 & valence)
            pass
        if z == 7 and nhs >= 1:
            has_nh = True

    # Inspect bonds for carbonyls, cleavage bonds, and functional motifs
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bt = bond.GetBondType()
        zu, zv = z_nums[u], z_nums[v]
        if bt == Chem.BondType.DOUBLE:
            if (zu == 6 and zv == 8) or (zv == 6 and zu == 8):
                c_idx = u if zu == 6 else v
                has_c_double_o[c_idx] = True

    for ring in atom_rings:
        if any(z_nums[i] != 6 for i in ring):
            has_heterocycle = True
        if len(ring) in (5, 6):
            o_in_ring = sum(1 for i in ring if z_nums[i] == 8)
            o_subst = 0
            for i in ring:
                for nb in atoms_list[i].GetNeighbors():
                    ni = nb.GetIdx()
                    if ni not in ring and z_nums[ni] == 8:
                        o_subst += 1
            if o_in_ring == 1 and o_subst >= 2:
                has_sugar_ring = True

    for idx, atom in enumerate(atoms_list):
        z = z_nums[idx]
        nhs = int(atom.GetTotalNumHs())
        if z == 8 and degs[idx] == 1 and nhs >= 1:
            has_oh = True
        if z == 8 and degs[idx] == 2 and not aroms[idx]:
            nbs = [nb.GetIdx() for nb in atom.GetNeighbors()]
            if all(z_nums[ni] == 6 for ni in nbs):
                if any(has_c_double_o[ni] for ni in nbs):
                    has_cooh_ester = True
                else:
                    has_ether = True
        if z == 7 and not aroms[idx]:
            if any(has_c_double_o[nb.GetIdx()] for nb in atom.GetNeighbors()):
                has_amide = True
        if has_c_double_o[idx]:
            nbs = [nb.GetIdx() for nb in atom.GetNeighbors()]
            has_o_single = any(z_nums[ni] == 8 and mol.GetBondBetweenAtoms(idx, ni).GetBondType() == Chem.BondType.SINGLE for ni in nbs)
            has_n_single = any(z_nums[ni] == 7 and mol.GetBondBetweenAtoms(idx, ni).GetBondType() == Chem.BondType.SINGLE for ni in nbs)
            if has_o_single:
                has_cooh_ester = True
            elif has_n_single:
                has_amide = True
            else:
                has_ketone_ald = True

    # Check aliphatic C4 chain motif cleanly (4+ connected non-aromatic sp3 carbons)
    aliph_c = [i for i in range(n_orig) if z_nums[i] == 6 and not aroms[i] and not atoms_list[i].IsInRing()]
    has_aliph_c4 = False
    if len(aliph_c) >= 4:
        aliph_set = set(aliph_c)
        seen_c: set[int] = set()
        for start in aliph_c:
            if start in seen_c:
                continue
            stack = [start]
            comp = 0
            while stack:
                cur = stack.pop()
                if cur in seen_c:
                    continue
                seen_c.add(cur)
                comp += 1
                for nb in atoms_list[cur].GetNeighbors():
                    ni = nb.GetIdx()
                    if ni in aliph_set and ni not in seen_c:
                        stack.append(ni)
            if comp >= 4:
                has_aliph_c4 = True
                break

    # Graph tensors (truncated cleanly to max_atoms only if n_orig > max_atoms at inference)
    v_keep = min(n_orig, max_atoms)
    node_cats = np.zeros((v_keep, NODE_CAT_DIM), dtype=np.uint8)
    node_cont = np.zeros((v_keep, NODE_CONT_DIM), dtype=np.float32)
    cleave_endpoint = np.zeros(v_keep, dtype=np.float32)

    edge_pairs: list[tuple[int, int]] = []
    edge_feats_list: list[list[int]] = []

    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bt = bond.GetBondType()
        b_in_ring = int(bond.IsInRing())
        b_conj = int(bond.GetIsConjugated())
        b_rot_cleave = int((not b_in_ring) and (bt == Chem.BondType.SINGLE) and (degs[u] > 1) and (degs[v] > 1))
        b_exo_term = int((not b_in_ring) and (bt == Chem.BondType.SINGLE) and ((degs[u] == 1) or (degs[v] == 1)))
        zu, zv = z_nums[u], z_nums[v]
        b_c_het = int((zu == 6 and zv != 6) or (zv == 6 and zu != 6))
        b_has_het = int((zu != 6) or (zv != 6))
        b_labile = int(b_c_het and (bt == Chem.BondType.SINGLE) and (has_c_double_o[u] or has_c_double_o[v] or aroms[u] or aroms[v]))
        if b_rot_cleave:
            has_rot_cleavage = True
        if u < v_keep and v < v_keep:
            if b_rot_cleave or (b_c_het and not b_in_ring and bt == Chem.BondType.SINGLE):
                cleave_endpoint[u] = 1.0
                cleave_endpoint[v] = 1.0
            b_idx = bond_map.get(bt, 4)
            ef = [
                int(b_idx == 0),
                int(b_idx == 1),
                int(b_idx == 2),
                int(b_idx == 3),
                int(b_idx == 4),
                b_conj,
                b_in_ring,
                b_rot_cleave,
                b_exo_term,
                b_c_het,
                b_has_het,
                b_labile,
            ]
            edge_pairs.append((u, v))
            edge_feats_list.append(ef)

    for idx in range(v_keep):
        atom = atoms_list[idx]
        z = z_nums[idx]
        nhs = int(atom.GetTotalNumHs())
        fq = int(atom.GetFormalCharge())
        node_cats[idx, 0] = _ATOM_NUM_MAP.get(z, 11)
        node_cats[idx, 1] = min(degs[idx], 6)
        node_cats[idx, 2] = max(0, min(4, fq + 2))
        node_cats[idx, 3] = min(nhs, 4)
        node_cats[idx, 4] = hyb_map.get(atom.GetHybridization(), 5)

        rsz = ring_sizes[idx]
        logp_i, mr_i = crippen[idx]
        gq = 0.0
        if has_gasteiger:
            try:
                gq = float(atom.GetProp("_GasteigerCharge"))
                if not math.isfinite(gq):
                    gq = 0.0
            except Exception:
                gq = 0.0
        amass = _ATOM_EXACT_MASS.get(z)
        if amass is None:
            try:
                amass = float(pt.GetMostCommonIsotopeMass(z))
            except Exception:
                amass = float(pt.GetAtomicWeight(z))

        node_cont[idx, 0] = 1.0 if aroms[idx] else 0.0
        node_cont[idx, 1] = 1.0 if atom.IsInRing() else 0.0
        node_cont[idx, 2] = 1.0 if 3 in rsz else 0.0
        node_cont[idx, 3] = 1.0 if 4 in rsz else 0.0
        node_cont[idx, 4] = 1.0 if 5 in rsz else 0.0
        node_cont[idx, 5] = 1.0 if 6 in rsz else 0.0
        node_cont[idx, 6] = 1.0 if any(s >= 7 for s in rsz) else 0.0
        node_cont[idx, 7] = 1.0 if idx in chiral_set else 0.0
        node_cont[idx, 8] = max(-5.0, min(5.0, float(logp_i))) / 2.0
        node_cont[idx, 9] = max(0.0, min(30.0, float(mr_i))) / 10.0
        node_cont[idx, 10] = max(-2.0, min(2.0, gq))
        node_cont[idx, 11] = max(-2.0, min(2.0, float(fq)))
        node_cont[idx, 12] = amass / 100.0
        node_cont[idx, 13] = (amass + nhs * 1.007825) / 100.0
        node_cont[idx, 14] = min(degs[idx], 6) / 4.0
        node_cont[idx, 15] = cleave_endpoint[idx]

    if edge_pairs:
        edge_uv = np.asarray(edge_pairs, dtype=np.uint8)
        edge_feats = np.asarray(edge_feats_list, dtype=np.uint8)
    else:
        edge_uv = np.zeros((0, 2), dtype=np.uint8)
        edge_feats = np.zeros((0, EDGE_FEAT_DIM), dtype=np.uint8)

    c_cnt = float(el[6])
    h_cnt = float(el[1])
    n_cnt = float(el[7])
    o_cnt = float(el[8])
    s_cnt = float(el[16])
    p_cnt = float(el[15])
    f_cnt = float(el[9])
    cl_cnt = float(el[17])
    br_cnt = float(el[35])
    i_cnt = float(el[53])
    hal_cnt = f_cnt + cl_cnt + br_cnt + i_cnt
    rdb = max(0.0, c_cnt - 0.5 * (h_cnt + hal_cnt) + 0.5 * (n_cnt + p_cnt) + 1.0)

    comp = np.array(
        [
            c_cnt / 40.0,
            h_cnt / 60.0,
            n_cnt / 10.0,
            o_cnt / 15.0,
            s_cnt / 4.0,
            p_cnt / 4.0,
            f_cnt / 5.0,
            cl_cnt / 4.0,
            br_cnt / 4.0,
            i_cnt / 4.0,
            float(n_orig) / 50.0,
            float(n_rings) / 8.0,
            float(n_arom_atoms) / 24.0,
            rdb / 20.0,
        ],
        dtype=np.float32,
    )
    motif = np.array(
        [
            float(has_oh),
            float(has_nh),
            float(has_cooh_ester),
            float(has_amide),
            float(has_ether),
            float(has_ketone_ald),
            float(n_arom_atoms > 0),
            float(has_heterocycle),
            float(n_cnt > 0),
            float(s_cnt > 0),
            float(p_cnt > 0),
            float(hal_cnt > 0),
            float(has_rot_cleavage),
            float(has_sugar_ring),
            float(has_aliph_c4),
            float(has_charged),
        ],
        dtype=np.float32,
    )

    return {
        "node_cats": node_cats,
        "node_cont": node_cont.astype(np.float16),
        "edge_uv": edge_uv,
        "edge_feats": edge_feats,
        "comp": comp,
        "motif": motif,
        "n_atoms": int(v_keep),
    }


def structure_v92(
    smiles: str,
    need_scaffolds: bool = False,
    max_heavy_atoms: int = MAX_ATOMS,
    truncate_graph_at: int = MAX_ATOMS,
) -> dict[str, Any]:
    """Canonicalize SMILES (RDKit 2026.03.3 metric identity) and compute 2D graph + compact FP."""
    rk = _init_rdkit()
    Chem = rk["Chem"]
    rdmd = rk["rdMolDescriptors"]
    smi_s = str(smiles).strip()
    if not smi_s or len(smi_s) > 700:
        raise ValueError("Invalid or oversized SMILES")
    mol = Chem.MolFromSmiles(smi_s)
    if mol is None:
        raise ValueError("Invalid structure")
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy <= 0 or (max_heavy_atoms > 0 and n_heavy > max_heavy_atoms):
        raise ValueError("Empty or oversized molecule")
    Chem.RemoveStereochemistry(mol)
    raw_ik14 = Chem.MolToInchiKey(mol)[:14]
    raw_cores = generic_core_hashes(mol) if need_scaffolds else set()
    can = rk["taut"].Canonicalize(mol)
    ik14 = Chem.MolToInchiKey(can)[:14]
    if not ik14:
        raise ValueError("No InChIKey")
    can_smi = Chem.MolToSmiles(can)
    formula = rdmd.CalcMolFormula(can)
    mass = float(rdmd.CalcExactMolWt(can))

    graph = extract_mol_graph_2d(can, max_atoms=truncate_graph_at)
    m2_fp = rk["m2"].GetFingerprintAsNumPy(can).astype(np.uint8)
    rd_fp = rk["rd"].GetFingerprintAsNumPy(can).astype(np.uint8)
    maccs = np.asarray(rk["MACCSkeys"].GenMACCSKeys(can), dtype=np.uint8)
    fp_packed = np.packbits(np.concatenate([m2_fp, rd_fp, maccs]))

    out: dict[str, Any] = {
        "key": ik14,
        "raw_key": raw_ik14,
        "smiles": can_smi,
        "formula": formula,
        "mass": mass,
        "fp_packed": fp_packed,
        **graph,
    }
    if need_scaffolds:
        out["core_hashes"] = raw_cores | generic_core_hashes(can)
        scaf_strs = generic_core_strings(can)
        out["primary_core"] = min(scaf_strs) if scaf_strs else f"ACYCLIC:{ik14}"
    return out


# Drop-in alias for v90 compatibility checks
def structure_v90(smiles: str, need_scaffolds: bool = False, max_heavy_atoms: int = 128) -> dict[str, Any]:
    return structure_v92(smiles, need_scaffolds=need_scaffolds, max_heavy_atoms=max_heavy_atoms, truncate_graph_at=MAX_ATOMS)
