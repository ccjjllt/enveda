"""Analog channel core v2: 3-source NIST-clean open donor library, mass-shift neighbours, analog generation & features.

100% drop-in API compatible with `analog_core.py` (v1), extended with:
  - Source 1: Competition `train.parquet` (skip `enveda-180`), identical to v1.
  - Source 2: NIST-clean `samartalwar/casmi-2026-spectral-library-massbankharmonized`
              (`ms_type == 'MS2'`, non-CASMI, non-NIST, non-GC-EI/CI/FAB).
  - Source 3: NIST-clean `taeyangg4/casmi26-extlib-gnps-full`
              (non-NIST, non-CASMI, zero-pad stripped, linear intensity `ext_in ** 2`).
  - Canonical adduct normalization for MassBank/GNPS variants, cross-source coarse peak deduplication,
    and per-(struct, adduct) external spectrum capping so memory & 400-query runtime stay well under 18 min.
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from pathlib import Path

import numba
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

from analog_gen import all_deltas, edit_paths, generate

RDLogger.DisableLog("rdApp.*")

ADDUCT_MASS = {
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": -17.003289,
    "[M-2H2O+H]+": -35.013854,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H]-": -1.007276,
    "[M-H2O-H]-": -19.01784,
    "[M+CH2O2-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}

ADDUCT_ALIASES = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+HCO2]-": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "M+FA-H": "[M+CH2O2-H]-",
    "[M+FA-H]1-": "[M+CH2O2-H]-",
    "[M+HCOO]1-": "[M+CH2O2-H]-",
    "[M+CH2O2-H]1-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "M+H-H2O": "[M-H2O+H]+",
    "M+H-H2O+": "[M-H2O+H]+",
    "[M-H2O+H]1+": "[M-H2O+H]+",
    "[M+H-H2O]1+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M-H4O2+H]+": "[M-2H2O+H]+",
    "[M-2H2O+H]1+": "[M-2H2O+H]+",
    "[M+H-2H2O]1+": "[M-2H2O+H]+",
    "[M+H3N+H]+": "[M+NH4]+",
    "[M+NH3+H]+": "[M+NH4]+",
    "M+NH4": "[M+NH4]+",
    "M+NH4+": "[M+NH4]+",
    "[M+NH4]1+": "[M+NH4]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M-H-H2O]1-": "[M-H2O-H]-",
    "[M-H2O-H]1-": "[M-H2O-H]-",
    "M+H": "[M+H]+",
    "M+H+": "[M+H]+",
    "[M+H]1+": "[M+H]+",
    "M-H": "[M-H]-",
    "M-H-": "[M-H]-",
    "[M-H]1-": "[M-H]-",
    "M+Na": "[M+Na]+",
    "M+Na+": "[M+Na]+",
    "[M+Na]1+": "[M+Na]+",
    "M+K": "[M+K]+",
    "M+K+": "[M+K]+",
    "[M+K]1+": "[M+K]+",
    "M+Cl": "[M+Cl]-",
    "M+Cl-": "[M+Cl]-",
    "[M+Cl]1-": "[M+Cl]-",
}

_MB_DROP_INSTR_SUBSTRS = ("ei-b", "gc-ei", "ci-b", "fd-b", "fab-", "gc-fi", "gc-apci")

TOPK = 30
FRAG_TOL = 0.02
PREC_TOL = 0.012
MIN_SCORE = 0.5
MIN_MATCH = 4
TOP_NEIGHBOURS = 8
MAX_QUERY_SPECTRA = 6
FEATS = [
    "n_nb", "max_sc", "sum_sc", "min_rank", "max_nm", "min_steps", "n_alt", "frag", "frag_rank",
    "frag_gap", "n_cands", "path_code", "q_best_sc", "sc_gap", "atoms",
]
PATH_CODES = [
    "+Ac", "+C-Hex", "+Caff", "+Coum", "+Fer", "+Gall", "+GlcA", "+H2", "+H2O", "+Hex", "+Mal", "+Me",
    "+O-Prenyl", "+OH", "+OMe", "+Pen", "+Prenyl", "+SO3", "+dHex", "-Ac", "-Caff", "-Coum", "-Fer",
    "-Gall", "-GlcA", "-H2", "-H2O", "-Hex", "-Mal", "-Me", "-OH", "-OMe", "-Pen", "-Prenyl", "-SO3",
    "-dHex",
]


def normalize_adduct(ad: object) -> str | None:
    if ad is None:
        return None
    s = str(ad).strip().replace(" ", "")
    if not s:
        return None
    if s in ADDUCT_MASS:
        return s
    mapped = ADDUCT_ALIASES.get(s)
    if mapped in ADDUCT_MASS:
        return mapped
    return None


def top_peaks(mzs, its, prec):
    if mzs is None or its is None:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    mzs = np.atleast_1d(np.asarray(mzs, dtype=np.float64)).ravel()
    its = np.atleast_1d(np.asarray(its, dtype=np.float64)).ravel()
    n = min(len(mzs), len(its))
    mzs, its = mzs[:n], its[:n]
    keep = np.isfinite(mzs) & np.isfinite(its) & (mzs > 0.0) & (its > 0.0) & (mzs < prec - 0.5)
    mzs, its = mzs[keep], its[keep]
    if len(mzs) > TOPK:
        idx = np.argpartition(-its, TOPK)[:TOPK]
        mzs, its = mzs[idx], its[idx]
    order = np.argsort(mzs)
    mzs, its = mzs[order], np.sqrt(its[order])
    norm = np.linalg.norm(its)
    return mzs.astype(np.float32), (its / norm if norm > 0 else its).astype(np.float32)


def _coarse_sig(struct_id: int, add_id: int, mz: np.ndarray, it: np.ndarray) -> tuple:
    k = min(6, len(mz))
    top_ix = np.argsort(-it, kind="stable")[:k]
    q_mz = tuple(sorted(int(round(float(mz[i]) * 50.0)) for i in top_ix))  # 0.02 Da bins
    return (struct_id, add_id, q_mz)


@numba.njit(cache=True)
def modcos(mz1, it1, mz2, it2, shift, tol):
    n1, n2 = len(mz1), len(mz2)
    sc = np.empty(n1 * n2)
    ii = np.empty(n1 * n2, np.int64)
    jj = np.empty(n1 * n2, np.int64)
    k = 0
    for i in range(n1):
        for j in range(n2):
            if abs(mz1[i] - mz2[j]) <= tol or abs(mz1[i] - mz2[j] - shift) <= tol:
                sc[k] = it1[i] * it2[j]
                ii[k] = i
                jj[k] = j
                k += 1
    order = np.argsort(-sc[:k])
    u1 = np.zeros(n1, np.bool_)
    u2 = np.zeros(n2, np.bool_)
    tot = 0.0
    nm = 0
    for o in order:
        if not u1[ii[o]] and not u2[jj[o]]:
            u1[ii[o]] = True
            u2[jj[o]] = True
            tot += sc[o]
            nm += 1
    return tot, nm


@dataclass
class Library:
    prec: np.ndarray
    struct: np.ndarray
    adduct: np.ndarray
    off: np.ndarray
    mz: np.ndarray
    it: np.ndarray
    structs: pd.DataFrame  # ik14, smiles, mass
    add_codes: dict
    by_adduct: dict = field(default_factory=dict)
    source_stats: dict = field(default_factory=dict)

    def __post_init__(self):
        for a in np.unique(self.adduct):
            rows = np.where(self.adduct == a)[0]
            rows = rows[np.argsort(self.prec[rows])]
            self.by_adduct[int(a)] = (rows, self.prec[rows])

    def peaks(self, r):
        return self.mz[self.off[r]:self.off[r + 1]], self.it[self.off[r]:self.off[r + 1]]


def struct_masses(smiles) -> np.ndarray:
    out = np.full(len(smiles), np.nan)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out[i] = ExactMolWt(m)
    return out


def library_from_npz(prefix: str) -> Library:
    z = np.load(prefix + ".npz")
    structs = pd.read_parquet(prefix + "_structs.parquet")
    structs["mass"] = struct_masses(structs.smiles)
    adds = pd.read_parquet(prefix + "_adducts.parquet")
    return Library(
        z["prec"], z["struct"], z["adduct"], z["off"], z["mz"], z["it"], structs,
        dict(zip(adds.name, adds.code)),
    )


def _find_ext_path(input_root: Path, mount_substr: str, filename: str) -> Path | None:
    if not input_root.exists():
        return None
    hits = [p for p in input_root.rglob(filename) if mount_substr.lower() in str(p).lower()]
    if not hits:
        return None
    hits.sort(key=lambda p: len(p.parts))
    return hits[0]


def _parse_unique_ext_smiles(unique_smiles: set[str]) -> dict[str, tuple[str, str, float]]:
    """Map raw SMILES -> (ik14, canonical_smiles, exact_mass) once per unique external SMILES."""
    out: dict[str, tuple[str, str, float]] = {}
    for smi in unique_smiles:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        mw = float(ExactMolWt(m))
        if not (math.isfinite(mw) and 50.0 <= mw <= 2000.0):
            continue
        try:
            ik = Chem.MolToInchiKey(m)[:14]
            can_smi = Chem.MolToSmiles(m)
        except Exception:
            continue
        if ik and can_smi and "." not in can_smi:
            out[smi] = (ik, can_smi, mw)
    return out


def library_from_3sources(
    train_path: str,
    mb_path: str | Path | None = None,
    gnps_dir: str | Path | None = None,
    skip_libs=("enveda-180",),
    max_ext_per_existing: int = 2,
    max_ext_per_new: int = 6,
    existing_train_thresh: int = 8,
    dedup_peaks: bool = True,
) -> Library:
    """Build 3-source NIST-clean open donor Library (`train.parquet` + MassBank-harmonized + GNPS-full)."""
    import pyarrow.parquet as pq

    stats: dict[str, int] = collections.Counter()
    cols = [
        "ingest_lib", "inchikey14", "normalized_smiles", "adduct",
        "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    pf = pq.ParquetFile(train_path)
    sidx: dict[str, int] = {}
    aidx: dict[str, int] = {}
    smiles: list[str] = []
    masses_known: dict[int, float] = {}
    prec: list[float] = []
    struct: list[int] = []
    add: list[int] = []
    offs: list[int] = [0]
    mzl: list[np.ndarray] = []
    itl: list[np.ndarray] = []
    train_sa_counts: collections.Counter = collections.Counter()
    seen_sigs: set[tuple] = set()

    # Source 1: competition train.parquet (exact v1 parity)
    for g in range(pf.num_row_groups):
        df = pf.read_row_group(g, columns=cols).to_pandas()
        df = df[~df.ingest_lib.isin(skip_libs)]
        for r in df.itertuples(index=False):
            m, i = top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if len(m) < 3:
                continue
            s = sidx.get(r.inchikey14)
            if s is None:
                s = sidx[r.inchikey14] = len(sidx)
                smiles.append(r.normalized_smiles)
            a = aidx.setdefault(r.adduct, len(aidx))
            prec.append(float(r.precursor_mz))
            struct.append(s)
            add.append(a)
            mzl.append(m)
            itl.append(i)
            offs.append(offs[-1] + len(m))
            train_sa_counts[(s, a)] += 1
            if dedup_peaks and r.adduct in ADDUCT_MASS:
                seen_sigs.add(_coarse_sig(s, a, m, i))
            stats["train_specs"] += 1
        del df

    n_train_structs = len(sidx)
    stats["train_structs"] = n_train_structs

    # Collect clean external candidate spectra (prioritize peak-richness before capping per (struct, adduct))
    ext_records: list[tuple[int, str, str, float, float, str, np.ndarray, np.ndarray, str]] = []
    # tuple: (n_peaks, ik14, can_smi, exact_mass, prec_mz, adduct, mz, it, src_tag)

    # Source 2: NIST-clean MassBank-harmonized MS2
    if mb_path is not None and Path(mb_path).is_file():
        mb_df = pd.read_parquet(
            mb_path,
            columns=[
                "source", "smiles", "precursor_mz", "adduct",
                "ms_type", "instrument_type", "mzs", "intensities", "is_casmi_subset",
            ],
        )
        stats["mb_raw_rows"] = int(len(mb_df))
        is_ms2 = mb_df["ms_type"].fillna("").astype(str).str.upper() == "MS2"
        is_casmi = mb_df["is_casmi_subset"].fillna(False).astype(bool)
        is_nist = mb_df["source"].fillna("").astype(str).str.lower().str.contains("nist", na=False)
        ins_low = mb_df["instrument_type"].fillna("").astype(str).str.lower()
        is_gc_ei = ins_low.apply(lambda s: any(bad in s for bad in _MB_DROP_INSTR_SUBSTRS))
        prec_num = pd.to_numeric(mb_df["precursor_mz"], errors="coerce")
        prec_ok = prec_num.notna() & np.isfinite(prec_num) & (prec_num > 0.0)
        smi_ok = mb_df["smiles"].notna() & (mb_df["smiles"].astype(str).str.len() > 0)
        stats["mb_dropped_nist"] = int(is_nist.sum())
        keep = is_ms2 & (~is_casmi) & (~is_nist) & (~is_gc_ei) & prec_ok & smi_ok
        mb_clean = mb_df.loc[keep].copy()
        mb_clean["adduct_norm"] = mb_clean["adduct"].map(normalize_adduct)
        mb_clean = mb_clean.loc[mb_clean["adduct_norm"].notna()]
        smi_info = _parse_unique_ext_smiles(set(mb_clean["smiles"].astype(str).tolist()))
        for r in mb_clean.itertuples(index=False):
            info = smi_info.get(str(r.smiles))
            if info is None:
                continue
            ik, can_smi, mw = info
            p_mz = float(r.precursor_mz)
            ad_norm = str(r.adduct_norm)
            # Precursor-mass consistency check against adduct + exact_mass (25 mDa sanity)
            if abs((p_mz - ADDUCT_MASS[ad_norm]) - mw) > max(0.025, 3e-5 * mw):
                stats["mb_dropped_mass_mismatch"] += 1
                continue
            m, i = top_peaks(r.mzs, r.intensities, p_mz)
            if len(m) < 3:
                continue
            ext_records.append((len(m), ik, can_smi, mw, p_mz, ad_norm, m, i, "massbank"))
        del mb_df, mb_clean

    # Source 3: NIST-clean GNPS-full (zero-pad stripped, linear intensity = ext_in ** 2)
    if gnps_dir is not None and Path(gnps_dir).is_dir():
        g_dir = Path(gnps_dir)
        g_meta_p = g_dir / "ext_meta.parquet"
        g_mz_p = g_dir / "ext_mz.npy"
        g_in_p = g_dir / "ext_in.npy"
        if g_meta_p.is_file() and g_mz_p.is_file() and g_in_p.is_file():
            gdf = pd.read_parquet(g_meta_p)
            gmz = np.load(g_mz_p, mmap_mode="r")
            gin = np.load(g_in_p, mmap_mode="r")
            stats["gnps_raw_rows"] = int(len(gdf))
            src_low = gdf["source_library"].fillna("").astype(str).str.lower()
            lic_low = (
                gdf["licence"].fillna("").astype(str).str.lower()
                if "licence" in gdf.columns
                else pd.Series("", index=gdf.index)
            )
            is_nist = src_low.str.contains("nist", na=False) | lic_low.str.contains("nist", na=False)
            is_casmi = src_low.str.contains("casmi", na=False)
            stats["gnps_dropped_nist"] = int(is_nist.sum())
            prec_num = pd.to_numeric(gdf["precursor_mz"], errors="coerce")
            prec_ok = prec_num.notna() & np.isfinite(prec_num) & (prec_num > 0.0)
            smi_ok = gdf["normalized_smiles"].notna() & (gdf["normalized_smiles"].astype(str).str.len() > 0)
            keep = (~is_nist) & (~is_casmi) & prec_ok & smi_ok
            gdf["orig_idx"] = np.arange(len(gdf), dtype=np.int64)
            gdf = gdf.loc[keep].copy()
            gdf["adduct_norm"] = gdf["adduct"].map(normalize_adduct)
            gdf = gdf.loc[gdf["adduct_norm"].notna()]
            smi_info = _parse_unique_ext_smiles(set(gdf["normalized_smiles"].astype(str).tolist()))
            for r in gdf.itertuples(index=False):
                info = smi_info.get(str(r.normalized_smiles))
                if info is None:
                    continue
                ik, can_smi, mw = info
                p_mz = float(r.precursor_mz)
                ad_norm = str(r.adduct_norm)
                if abs((p_mz - ADDUCT_MASS[ad_norm]) - mw) > max(0.025, 3e-5 * mw):
                    stats["gnps_dropped_mass_mismatch"] += 1
                    continue
                idx0 = int(r.orig_idx)
                mz_row = np.asarray(gmz[idx0], dtype=np.float64)
                in_sqrt = np.asarray(gin[idx0], dtype=np.float64)
                # BUILD.json verified: ext_in = sqrt(intensity/max); square recovers linear intensity, strip 0-pad
                valid = (mz_row > 0.0) & (in_sqrt > 0.0) & np.isfinite(mz_row) & np.isfinite(in_sqrt)
                if int(valid.sum()) < 3:
                    continue
                m, i = top_peaks(mz_row[valid], np.square(in_sqrt[valid]), p_mz)
                if len(m) < 3:
                    continue
                ext_records.append((len(m), ik, can_smi, mw, p_mz, ad_norm, m, i, "gnps"))
            del gdf, gmz, gin

    # Sort external spectra by peak richness descending so capping keeps the richest MS/MS scans
    ext_records.sort(key=lambda x: (-x[0], x[8], x[1], x[4]))
    ext_sa_added: collections.Counter = collections.Counter()
    for _, ik, can_smi, mw, p_mz, ad_norm, m, i, src_tag in ext_records:
        s = sidx.get(ik)
        is_new_struct = s is None
        a = aidx.setdefault(ad_norm, len(aidx))
        if not is_new_struct:
            cap = max_ext_per_existing if train_sa_counts[(s, a)] >= existing_train_thresh else max_ext_per_new
            if ext_sa_added[(s, a)] >= cap:
                stats[f"{src_tag}_cap_skipped"] += 1
                continue
            if dedup_peaks:
                sig = _coarse_sig(s, a, m, i)
                if sig in seen_sigs:
                    stats[f"{src_tag}_dedup_skipped"] += 1
                    continue
                seen_sigs.add(sig)
        else:
            s = sidx[ik] = len(sidx)
            smiles.append(can_smi)
            masses_known[s] = mw
            stats[f"{src_tag}_new_structs"] += 1
            if dedup_peaks:
                seen_sigs.add(_coarse_sig(s, a, m, i))

        ext_sa_added[(s, a)] += 1
        prec.append(p_mz)
        struct.append(s)
        add.append(a)
        mzl.append(m)
        itl.append(i)
        offs.append(offs[-1] + len(m))
        stats[f"{src_tag}_specs_added"] += 1

    structs = pd.DataFrame({"ik14": list(sidx), "smiles": smiles})
    # Compute ExactMolWt for train structures; reuse already-computed exact masses for external new structures
    masses = np.full(len(smiles), np.nan, dtype=np.float64)
    for idx_s in range(n_train_structs):
        mol = Chem.MolFromSmiles(smiles[idx_s])
        if mol is not None:
            masses[idx_s] = ExactMolWt(mol)
    for idx_s, mw in masses_known.items():
        masses[idx_s] = mw
    structs["mass"] = masses

    stats["total_specs"] = len(prec)
    stats["total_structs"] = len(sidx)
    stats["net_new_structs_over_train"] = len(sidx) - n_train_structs

    return Library(
        np.array(prec, dtype=np.float64),
        np.array(struct, dtype=np.int32),
        np.array(add, dtype=np.int16),
        np.array(offs, dtype=np.int64),
        np.concatenate(mzl),
        np.concatenate(itl),
        structs,
        aidx,
        source_stats=dict(stats),
    )


def library_from_parquet(
    path: str,
    skip_libs=("enveda-180",),
    include_ext: bool = True,
    input_root: str = "/kaggle/input",
) -> Library:
    """Drop-in replacement for v1 `library_from_parquet`: auto-appends NIST-clean MassBank + GNPS when mounted."""
    mb_path = None
    gnps_dir = None
    if include_ext:
        root = Path(input_root)
        mb_path = _find_ext_path(root, "massbankharmonized", "spectra.parquet")
        g_meta = _find_ext_path(root, "extlib-gnps-full", "ext_meta.parquet")
        gnps_dir = g_meta.parent if g_meta is not None else None
    return library_from_3sources(
        train_path=path,
        mb_path=mb_path,
        gnps_dir=gnps_dir,
        skip_libs=skip_libs,
    )


DELTAS = all_deltas()
_DELTAS_ARR = np.asarray(DELTAS, dtype=np.float64)


@numba.njit(cache=True)
def _scan_adduct_numba(
    rows,
    precs,
    lib_prec,
    lib_struct,
    lib_off,
    lib_mz,
    lib_it,
    smass,
    deltas_arr,
    p,
    mt,
    mass_tol,
    prec_tol,
    frag_tol,
    min_match,
    min_score,
    qm,
    qi,
    exclude_struct,
    exclude_arr,
):
    n_d = len(deltas_arr)
    n_ex = len(exclude_arr)
    cap = 256
    out_s = np.empty(cap, np.int64)
    out_sc = np.empty(cap, np.float64)
    out_nm = np.empty(cap, np.int64)
    cnt = 0
    for idx_d in range(n_d):
        d = deltas_arr[idx_d]
        lo = np.searchsorted(precs, p - d - prec_tol)
        hi = np.searchsorted(precs, p - d + prec_tol)
        for pos in range(lo, hi):
            ri = rows[pos]
            s = lib_struct[ri]
            if s == exclude_struct:
                continue
            if n_ex > 0:
                skip = False
                for ei in range(n_ex):
                    if exclude_arr[ei] == s:
                        skip = True
                        break
                if skip:
                    continue
            sm = smass[s]
            if abs((mt - sm) - d) > mass_tol:
                continue
            o0 = lib_off[ri]
            o1 = lib_off[ri + 1]
            sc, nm = modcos(qm, qi, lib_mz[o0:o1], lib_it[o0:o1], p - lib_prec[ri], frag_tol)
            if nm >= min_match and sc >= min_score:
                if cnt == cap:
                    new_cap = cap * 2
                    ns = np.empty(new_cap, np.int64)
                    nsc = np.empty(new_cap, np.float64)
                    nnm = np.empty(new_cap, np.int64)
                    ns[:cap] = out_s
                    nsc[:cap] = out_sc
                    nnm[:cap] = out_nm
                    out_s, out_sc, out_nm = ns, nsc, nnm
                    cap = new_cap
                out_s[cnt] = s
                out_sc[cnt] = sc
                out_nm[cnt] = nm
                cnt += 1
    return out_s[:cnt], out_sc[:cnt], out_nm[:cnt]


def warmup_numba():
    """Precompile modcos & _scan_adduct_numba once before forking workers."""
    z_f32 = np.array([100.0, 150.0, 200.0], dtype=np.float32)
    z_i32 = np.array([0], dtype=np.int32)
    z_i64 = np.array([0], dtype=np.int64)
    z_off = np.array([0, 3], dtype=np.int64)
    z_f64 = np.array([250.0], dtype=np.float64)
    z_d = np.array([0.0], dtype=np.float64)
    z_ex = np.empty(0, dtype=np.int64)
    _scan_adduct_numba(
        z_i64, z_f64, z_f64, z_i32, z_off, z_f32, z_f32, z_f64, z_d,
        250.0, 249.0, 0.01, 0.012, 0.02, 4, 0.5, z_f32, z_f32, -1, z_ex,
    )


def neighbours(
    lib: Library,
    qspecs,
    exclude_struct: int = -1,
    deltas=None,
    exclude_structs: set[int] | None = None,
):
    """Top neighbour structures by modified cosine whose mass shift matches an edit path.

    Returns [(struct, score, n_matched, delta_mass)], best first.
    """
    if deltas is None:
        deltas_arr = _DELTAS_ARR
    else:
        deltas_arr = np.asarray(deltas, dtype=np.float64)
    exclude_arr = (
        np.array(sorted(exclude_structs), dtype=np.int64)
        if exclude_structs
        else np.empty(0, dtype=np.int64)
    )
    smass = lib.structs.mass.to_numpy()
    best: dict[int, tuple[float, int, float]] = {}
    for adduct, p, qm, qi in qspecs[:MAX_QUERY_SPECTRA]:
        a = lib.add_codes.get(adduct)
        if adduct not in ADDUCT_MASS or a not in lib.by_adduct:
            continue
        mt = float(p) - ADDUCT_MASS[adduct]
        mass_tol = max(0.006, 1e-5 * mt)
        rows, precs = lib.by_adduct[a]
        hs, hsc, hnm = _scan_adduct_numba(
            rows,
            precs,
            lib.prec,
            lib.struct,
            lib.off,
            lib.mz,
            lib.it,
            smass,
            deltas_arr,
            float(p),
            mt,
            mass_tol,
            PREC_TOL,
            FRAG_TOL,
            MIN_MATCH,
            MIN_SCORE,
            qm,
            qi,
            int(exclude_struct),
            exclude_arr,
        )
        for i_h in range(len(hs)):
            s = int(hs[i_h])
            sc = float(hsc[i_h])
            if sc > best.get(s, (0.0, 0, 0.0))[0]:
                best[s] = (sc, int(hnm[i_h]), mt - float(smass[s]))
    return [(s, *v) for s, v in sorted(best.items(), key=lambda kv: -kv[1][0])[:TOP_NEIGHBOURS]]


def direct_match(lib: Library, qspecs, exclude_struct: int = -1, exclude_structs: set[int] | None = None):
    """Best plain cosine against library spectra of the same adduct and precursor (class-1 evidence)."""
    nb = neighbours(lib, qspecs, exclude_struct, deltas=[0.0], exclude_structs=exclude_structs)
    return (nb[0][1], nb[0][0]) if nb else (0.0, -1)


def ik14(smi: str):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def generate_candidates(lib: Library, nb) -> pd.DataFrame:
    rows, cache = [], {}
    for rank, (ns, sc, nm, d) in enumerate(nb):
        for path in edit_paths(d, 0.006):
            for smi in generate(lib.structs.smiles[ns], path):
                if smi not in cache:
                    cache[smi] = ik14(smi)
                if cache[smi] is not None and cache[smi] != lib.structs.ik14[ns]:
                    rows.append((cache[smi], smi, rank, sc, nm, int(ns), "/".join(path), len(path)))
    return pd.DataFrame(rows, columns=["ik14", "smiles", "nb_rank", "nb_sc", "nb_nm", "nb", "path", "steps"])


def frag_spectra(qspecs):
    return [
        dict(mz=m.astype(float), it=i.astype(float) ** 2, adduct=a, prec=float(p), mode=1 if a.endswith("+") else -1)
        for a, p, m, i in qspecs[:MAX_QUERY_SPECTRA]
    ]


def features(cands: pd.DataFrame, qspecs, frag_cache=None) -> pd.DataFrame:
    """One row per candidate ik14 of a single query, with the FEATS columns."""
    import frag_rescore as fr

    g = cands.groupby("ik14")
    f = g.agg(
        smiles=("smiles", "first"),
        n_nb=("nb", "nunique"),
        max_sc=("nb_sc", "max"),
        sum_sc=("nb_sc", "sum"),
        min_rank=("nb_rank", "min"),
        max_nm=("nb_nm", "max"),
        min_steps=("steps", "min"),
        path=("path", "first"),
    ).reset_index()
    alt = cands.groupby(["nb", "path"]).ik14.transform("nunique")
    f = f.merge(cands.assign(alt=alt).groupby("ik14").alt.min().rename("n_alt").reset_index(), on="ik14")
    sc = fr.score_molecule(frag_spectra(qspecs), list(f.smiles), cache=frag_cache)
    f["frag"] = [np.nan if v is None else v for v in sc]
    f["frag_rank"] = f.frag.rank(ascending=False)
    f["frag_gap"] = f.frag - f.frag.max()
    f["n_cands"] = len(f)
    f["q_best_sc"] = f.max_sc.max()
    f["sc_gap"] = f.max_sc - f.q_best_sc
    f["atoms"] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in f.smiles]
    f["path_code"] = pd.Categorical(
        f.path.str.split("/").str[0].str.replace(r"\(.*\)", "", regex=True),
        categories=PATH_CODES,
    )
    return f


# ---- FPNet fingerprint agreement (z-score / rank of f.z within one molecule's analogs) ----
FP_FEATS = ["fp_ab_z", "fp_ab_rank", "fp_f0_z", "fp_f0_rank"]
_FPG = {}


def fp_vector(smi: str, bits: np.ndarray):
    """The PubChem channel's fingerprint (ecfp4/6, fcfp4, rdk6, ap, tt, MACCS) restricted to `bits`."""
    from rdkit.Chem import MACCSkeys
    from rdkit.Chem import rdFingerprintGenerator as g

    if not _FPG:
        _FPG["gens"] = [
            g.GetMorganGenerator(radius=2, fpSize=4096),
            g.GetMorganGenerator(radius=3, fpSize=4096),
            g.GetMorganGenerator(
                radius=2, fpSize=2048, atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen()
            ),
            g.GetRDKitFPGenerator(fpSize=2048, maxPath=6),
            g.GetAtomPairGenerator(fpSize=2048),
            g.GetTopologicalTorsionGenerator(fpSize=2048),
        ]
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    parts = [x.GetFingerprintAsNumPy(m).astype(np.uint8) for x in _FPG["gens"]]
    parts.append(np.array(list(MACCSkeys.GenMACCSKeys(m)), np.uint8))
    return np.concatenate(parts)[bits]


def add_fp_features(f: pd.DataFrame, z_ab, z_f0, bits) -> pd.DataFrame:
    f = f.copy()
    if z_ab is None or z_f0 is None:
        for c in FP_FEATS:
            f[c] = np.nan
        return f
    vecs = [fp_vector(s, bits) for s in f.smiles]
    for name, z in (("ab", z_ab), ("f0", z_f0)):
        zz = np.asarray(z, np.float32)
        raw = pd.Series([np.nan if v is None else float(v.astype(np.float32) @ zz) for v in vecs], index=f.index)
        f[f"fp_{name}_z"] = (raw - raw.mean()) / (raw.std() + 1e-6)
        f[f"fp_{name}_rank"] = raw.rank(ascending=False)
    return f
