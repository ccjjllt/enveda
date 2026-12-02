"""Scorer v91 shared spectrum & molecule feature extraction (RDKit 2026.03.3).

100% drop-in compatible with Scorer v90 / build_mega_v90_submission.py, with expanded
MassBank/GNPS adduct & instrument normalization and CE-bin helper for 3-source dedup.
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
# Neutral mass M = (charge * precursor_mz - mass_offset_da) / n_mer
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
    # Standard v90 aliases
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
    # MassBank / GNPS bracket & charge-digit variants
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

NUM_ADDUCTS = 25     # 0 = unknown, 1..24 = known
NUM_INSTRUMENTS = 8  # 0=unk, 1=timsTOF, 2=Orbitrap, 3=QTOF/TOF, 4=FT, 5=IonTrap, 6=QQQ, 7=other

V80_ADDUCTS = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+",
    "[M+Cl]-", "[M+FA-H]-", "[M+H-H2O]+", "[M+2H]2+", "[M-2H]2-",
]

M1_BITS = 1024
M2_BITS = 2048
M3_BITS = 1024
AP_BITS = 1024
RD_BITS = 1024
MACCS_BITS = 167
RD_MACCS_BITS = RD_BITS + MACCS_BITS      # 1191
RD_MACCS_PACKED_BYTES = (RD_MACCS_BITS + 7) // 8  # 149
AUX_FP_BITS = M2_BITS + M1_BITS + MACCS_BITS      # 3239
DESC_DIM = 48
META_DIM = 12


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
    """Return (ce_mean_scaled, ce_known, ce_std_scaled, ce_count_scaled)."""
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
    """Coarse collision energy bucket for cross-source deduplication: 0=unk, 1:<15, 2:15-30, 3:30-50, 4:>50 eV."""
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
    """Return (meta[12] float32, adduct_id, instrument_id)."""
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
# RDKit Molecule Canonicalization, Generic Murcko Scaffolds, Rich Features
# ---------------------------------------------------------------------------
_RDKIT_CACHE: dict[str, Any] = {}

_FG_SMARTS = (
    "[CX3](=O)[OX2H1]",
    "[OX2H][cX3]:[c]",
    "[OX2H][CX4]",
    "[NX3;H2;!$(NC=O)]",
    "[NX3;H1;!$(NC=O);!$(N=C)]",
    "[NX3;H0;!$(NC=O);!$(N=O);!$([n])]",
    "[nX2,nX3]",
    "[NX3][CX3](=[OX1])",
    "[#6][CX3](=O)[OX2H0][#6]",
    "[#6][CX3](=O)[#6]",
    "[CX3H1](=O)[#6]",
    "[OD2]([#6])[#6]",
    "[OX2]([CH3])[#6]",
    "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "[SX4,SX3](=O)",
    "[PX4](=O)",
    "[CX4]([OX2])[OX2]",
    "[NX4+]",
)


def _init_rdkit():
    if _RDKIT_CACHE:
        return _RDKIT_CACHE
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    _RDKIT_CACHE["Chem"] = Chem
    _RDKIT_CACHE["Descriptors"] = Descriptors
    _RDKIT_CACHE["MACCSkeys"] = MACCSkeys
    _RDKIT_CACHE["rdMolDescriptors"] = rdMolDescriptors
    _RDKIT_CACHE["MurckoScaffold"] = MurckoScaffold
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(200)
    te.SetMaxTransforms(200)
    _RDKIT_CACHE["taut"] = te
    _RDKIT_CACHE["m1"] = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=M1_BITS, includeChirality=False)
    _RDKIT_CACHE["m2"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=M2_BITS, includeChirality=False)
    _RDKIT_CACHE["m3"] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=M3_BITS, includeChirality=False)
    _RDKIT_CACHE["ap"] = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=AP_BITS, includeChirality=False)
    _RDKIT_CACHE["rd"] = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=5, fpSize=RD_BITS)
    _RDKIT_CACHE["smarts"] = [Chem.MolFromSmarts(s) for s in _FG_SMARTS]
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


def compute_descriptors(mol) -> np.ndarray:
    rk = _init_rdkit()
    Descriptors = rk["Descriptors"]
    rdmd = rk["rdMolDescriptors"]
    murcko = rk["MurckoScaffold"]

    mw = float(rdmd.CalcExactMolWt(mol))
    n_heavy = max(float(mol.GetNumHeavyAtoms()), 1.0)
    el = {6: 0, 1: 0, 7: 0, 8: 0, 15: 0, 16: 0, 9: 0, 17: 0, 35: 0, 53: 0}
    formal_q = 0
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z in el:
            el[z] += 1
        el[1] += int(atom.GetTotalNumHs())
        formal_q += int(atom.GetFormalCharge())
    c_cnt = float(el[6])
    h_cnt = float(el[1])
    n_cnt = float(el[7])
    o_cnt = float(el[8])
    p_cnt = float(el[15])
    s_cnt = float(el[16])
    hal_cnt = float(el[9] + el[17] + el[35] + el[53])
    c_div = max(c_cnt, 1.0)
    rdb = max(0.0, c_cnt - 0.5 * (h_cnt + hal_cnt) + 0.5 * (n_cnt + p_cnt) + 1.0)

    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    max_ring = float(max((len(r) for r in atom_rings), default=0))
    scaf = murcko.GetScaffoldForMol(mol)
    scaf_frac = float(scaf.GetNumAtoms()) / n_heavy

    tpsa = float(rdmd.CalcTPSA(mol))
    logp = float(Descriptors.MolLogP(mol))
    hbd = float(rdmd.CalcNumHBD(mol))
    hba = float(rdmd.CalcNumHBA(mol))
    rot = float(rdmd.CalcNumRotatableBonds(mol))
    fsp3 = float(rdmd.CalcFractionCSP3(mol))
    n_rings = float(rdmd.CalcNumRings(mol))
    n_arom = float(rdmd.CalcNumAromaticRings(mol))
    n_aliph = float(rdmd.CalcNumAliphaticRings(mol))
    n_het = float(rdmd.CalcNumHeterocycles(mol))
    n_spiro = float(rdmd.CalcNumSpiroAtoms(mol))
    n_bridge = float(rdmd.CalcNumBridgeheadAtoms(mol))
    try:
        bertz = math.log1p(max(0.0, float(Descriptors.BertzCT(mol))))
    except Exception:
        bertz = 0.0

    fg = [math.log1p(len(mol.GetSubstructMatches(pat))) if pat is not None else 0.0 for pat in rk["smarts"]]

    vec = [
        mw / 1000.0,
        math.log1p(n_heavy) / 5.0,
        rdb / 20.0,
        fsp3,
        c_cnt / 40.0,
        h_cnt / 60.0,
        n_cnt / 10.0,
        o_cnt / 15.0,
        p_cnt / 4.0,
        s_cnt / 4.0,
        float(el[9]) / 5.0,
        float(el[17] + el[35] + el[53]) / 5.0,
        min(h_cnt / c_div, 4.0) / 4.0,
        min(o_cnt / c_div, 2.0) / 2.0,
        min(n_cnt / c_div, 2.0) / 2.0,
        (n_cnt + o_cnt + s_cnt + p_cnt) / n_heavy,
        float(formal_q),
        tpsa / 200.0,
        max(-5.0, min(10.0, logp)) / 10.0,
        hbd / 10.0,
        hba / 15.0,
        rot / 15.0,
        n_rings / 8.0,
        n_arom / 6.0,
        n_aliph / 6.0,
        n_het / 6.0,
        (n_spiro + n_bridge) / 4.0,
        max_ring / 12.0,
        scaf_frac,
        bertz / 8.0,
        *fg,
    ]
    arr = np.asarray(vec, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=5.0, neginf=-5.0)
    return arr


def structure_v90(smiles: str, need_scaffolds: bool = False, max_heavy_atoms: int = 128) -> dict[str, Any]:
    """Canonicalize SMILES (RDKit 2026.03.3 metric identity) and compute rich v90/v91 features."""
    rk = _init_rdkit()
    Chem = rk["Chem"]
    rdmd = rk["rdMolDescriptors"]
    smi_s = str(smiles).strip()
    if not smi_s or len(smi_s) > 600:
        raise ValueError("Invalid or oversized SMILES")
    mol = Chem.MolFromSmiles(smi_s)
    if mol is None:
        raise ValueError("Invalid structure")
    if max_heavy_atoms > 0 and mol.GetNumHeavyAtoms() > max_heavy_atoms:
        raise ValueError("Oversized polymer/peptide molecule")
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

    m1 = np.clip(rk["m1"].GetCountFingerprintAsNumPy(can), 0, 255).astype(np.uint8)
    m2 = np.clip(rk["m2"].GetCountFingerprintAsNumPy(can), 0, 255).astype(np.uint8)
    m3 = np.clip(rk["m3"].GetCountFingerprintAsNumPy(can), 0, 255).astype(np.uint8)
    ap = np.clip(rk["ap"].GetCountFingerprintAsNumPy(can), 0, 255).astype(np.uint8)
    rd_fp = rk["rd"].GetFingerprintAsNumPy(can).astype(np.uint8)
    maccs = np.asarray(rk["MACCSkeys"].GenMACCSKeys(can), dtype=np.uint8)
    rd_maccs_packed = np.packbits(np.concatenate([rd_fp, maccs]))
    desc = compute_descriptors(can)

    out: dict[str, Any] = {
        "key": ik14,
        "raw_key": raw_ik14,
        "smiles": can_smi,
        "formula": formula,
        "mass": mass,
        "m1": m1,
        "m2": m2,
        "m3": m3,
        "ap": ap,
        "rd_maccs": rd_maccs_packed,
        "desc": desc,
    }
    if need_scaffolds:
        out["core_hashes"] = raw_cores | generic_core_hashes(can)
        scaf_strs = generic_core_strings(can)
        out["primary_core"] = min(scaf_strs) if scaf_strs else f"ACYCLIC:{ik14}"
    return out


# ---------------------------------------------------------------------------
# Drop-in Compatibility Aliases
# ---------------------------------------------------------------------------
def peaks(mzs, intensities, precursor, max_peaks=128):
    raw, n, pstats = extract_peaks_raw(mzs, intensities, precursor, max_peaks=max_peaks)
    return (raw, pstats), n


def metadata(precursor, adduct, mode, ce, instrument="", pstats=None):
    return extract_metadata(precursor, adduct, mode, ce, instrument=instrument, pstats=pstats)


def structure(smiles, nbits=2048):
    d = structure_v90(smiles, need_scaffolds=False)
    return d["key"], d["smiles"], d["formula"], d["mass"], d


def v80_peaks_from_raw(raw_mz_it: np.ndarray, length: int, precursor: float, max_peaks: int = 96) -> tuple[np.ndarray, int]:
    n = min(int(length), max_peaks)
    out = np.zeros((max_peaks, 4), dtype=np.float32)
    if n <= 0:
        return out, 0
    mz = raw_mz_it[: int(length), 0]
    it = raw_mz_it[: int(length), 1]
    if len(mz) > max_peaks:
        ix = np.argsort(-it, kind="stable")[:max_peaks]
        ix = ix[np.argsort(mz[ix], kind="stable")]
        mz, it = mz[ix], it[ix]
        it = it / (it.max() + 1e-8)
    out[:n, 0] = mz / 1000.0
    out[:n, 1] = np.sqrt(np.clip(it, 0.0, None))
    out[:n, 2] = np.log1p(100.0 * np.clip(it, 0.0, None)) / math.log(101.0)
    out[:n, 3] = (float(precursor) - mz) / 1000.0
    return out, n
