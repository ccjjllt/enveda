"""Analog channel core: spectral library, mass-shift neighbours, analog generation and ranker features.

Shared by the offline tools (analog_eval / analog_rank) and the Kaggle overlay cell, so both run identical code.
A query is a list of spectra `(adduct, precursor_mz, mz[], it[])` with peaks from `top_peaks`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numba
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from analog_gen import all_deltas, edit_paths, generate

ADDUCT_MASS = {"[M+H]+": 1.007276, "[M+NH4]+": 18.033823, "[M-H2O+H]+": -17.003289,
               "[M-2H2O+H]+": -35.013854, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
               "[M-H]-": -1.007276, "[M-H2O-H]-": -19.01784, "[M+CH2O2-H]-": 44.998201,
               "[M+Cl]-": 34.969402}
TOPK = 30
FRAG_TOL = 0.02
PREC_TOL = 0.012
MIN_SCORE = 0.5
MIN_MATCH = 4
TOP_NEIGHBOURS = 8
MAX_QUERY_SPECTRA = 6
FEATS = ["n_nb", "max_sc", "sum_sc", "min_rank", "max_nm", "min_steps", "n_alt", "frag", "frag_rank",
         "frag_gap", "n_cands", "path_code", "q_best_sc", "sc_gap", "atoms"]
PATH_CODES = ["+Ac", "+C-Hex", "+Caff", "+Coum", "+Fer", "+Gall", "+GlcA", "+H2", "+H2O", "+Hex", "+Mal", "+Me",
              "+O-Prenyl", "+OH", "+OMe", "+Pen", "+Prenyl", "+SO3", "+dHex", "-Ac", "-Caff", "-Coum", "-Fer",
              "-Gall", "-GlcA", "-H2", "-H2O", "-Hex", "-Mal", "-Me", "-OH", "-OMe", "-Pen", "-Prenyl", "-SO3",
              "-dHex"]


def top_peaks(mzs, its, prec):
    mzs = np.asarray(mzs, dtype=np.float64)
    its = np.asarray(its, dtype=np.float64)
    keep = mzs < prec - 0.5
    mzs, its = mzs[keep], its[keep]
    if len(mzs) > TOPK:
        idx = np.argpartition(-its, TOPK)[:TOPK]
        mzs, its = mzs[idx], its[idx]
    order = np.argsort(mzs)
    mzs, its = mzs[order], np.sqrt(its[order])
    n = np.linalg.norm(its)
    return mzs.astype(np.float32), (its / n if n > 0 else its).astype(np.float32)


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
    return Library(z["prec"], z["struct"], z["adduct"], z["off"], z["mz"], z["it"], structs,
                   dict(zip(adds.name, adds.code)))


def library_from_parquet(path: str, skip_libs=("enveda-180",)) -> Library:
    import pyarrow.parquet as pq

    cols = ["ingest_lib", "inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ms2_mzs",
            "ms2_normalized_intensities"]
    pf = pq.ParquetFile(path)
    sidx, aidx, smiles = {}, {}, []
    prec, struct, add, offs, mzl, itl = [], [], [], [0], [], []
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
            prec.append(r.precursor_mz)
            struct.append(s)
            add.append(aidx.setdefault(r.adduct, len(aidx)))
            mzl.append(m)
            itl.append(i)
            offs.append(offs[-1] + len(m))
        del df
    structs = pd.DataFrame({"ik14": list(sidx), "smiles": smiles})
    structs["mass"] = struct_masses(structs.smiles)
    return Library(np.array(prec), np.array(struct, np.int32), np.array(add, np.int16), np.array(offs, np.int64),
                   np.concatenate(mzl), np.concatenate(itl), structs, aidx)


DELTAS = all_deltas()


def neighbours(lib: Library, qspecs, exclude_struct: int = -1, deltas=None):
    """Top neighbour structures by modified cosine whose mass shift matches an edit path.

    Returns [(struct, score, n_matched, delta_mass)], best first.
    """
    deltas = DELTAS if deltas is None else deltas
    smass = lib.structs.mass.to_numpy()
    best = {}
    for adduct, p, qm, qi in qspecs[:MAX_QUERY_SPECTRA]:
        a = lib.add_codes.get(adduct)
        if adduct not in ADDUCT_MASS or a not in lib.by_adduct:
            continue
        mt = p - ADDUCT_MASS[adduct]
        rows, precs = lib.by_adduct[a]
        for d in deltas:
            lo, hi = np.searchsorted(precs, [p - d - PREC_TOL, p - d + PREC_TOL])
            for r in rows[lo:hi]:
                s = int(lib.struct[r])
                if s == exclude_struct or abs((mt - smass[s]) - d) > max(0.006, 1e-5 * mt):
                    continue
                lm, li = lib.peaks(r)
                sc, nm = modcos(qm, qi, lm, li, p - lib.prec[r], FRAG_TOL)
                if nm >= MIN_MATCH and sc >= MIN_SCORE and sc > best.get(s, (0, 0, 0))[0]:
                    best[s] = (sc, nm, mt - smass[s])
    return [(s, *v) for s, v in sorted(best.items(), key=lambda kv: -kv[1][0])[:TOP_NEIGHBOURS]]


def direct_match(lib: Library, qspecs, exclude_struct: int = -1):
    """Best plain cosine against library spectra of the same adduct and precursor (class-1 evidence)."""
    nb = neighbours(lib, qspecs, exclude_struct, deltas=[0.0])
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
    return [dict(mz=m.astype(float), it=i.astype(float) ** 2, adduct=a, prec=float(p),
                 mode=1 if a.endswith("+") else -1) for a, p, m, i in qspecs[:MAX_QUERY_SPECTRA]]


def features(cands: pd.DataFrame, qspecs, frag_cache=None) -> pd.DataFrame:
    """One row per candidate ik14 of a single query, with the FEATS columns."""
    import frag_rescore as fr

    g = cands.groupby("ik14")
    f = g.agg(smiles=("smiles", "first"), n_nb=("nb", "nunique"), max_sc=("nb_sc", "max"),
              sum_sc=("nb_sc", "sum"), min_rank=("nb_rank", "min"), max_nm=("nb_nm", "max"),
              min_steps=("steps", "min"), path=("path", "first")).reset_index()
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
    f["path_code"] = pd.Categorical(f.path.str.split("/").str[0].str.replace(r"\(.*\)", "", regex=True),
                                    categories=PATH_CODES)
    return f


# ---- FPNet fingerprint agreement (z-score / rank of f.z within one molecule's analogs) ----
FP_FEATS = ["fp_ab_z", "fp_ab_rank", "fp_f0_z", "fp_f0_rank"]
_FPG = {}


def fp_vector(smi: str, bits: np.ndarray):
    """The PubChem channel's fingerprint (ecfp4/6, fcfp4, rdk6, ap, tt, MACCS) restricted to `bits`."""
    from rdkit.Chem import MACCSkeys
    from rdkit.Chem import rdFingerprintGenerator as g

    if not _FPG:
        _FPG["gens"] = [g.GetMorganGenerator(radius=2, fpSize=4096), g.GetMorganGenerator(radius=3, fpSize=4096),
                        g.GetMorganGenerator(radius=2, fpSize=2048,
                                             atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen()),
                        g.GetRDKitFPGenerator(fpSize=2048, maxPath=6), g.GetAtomPairGenerator(fpSize=2048),
                        g.GetTopologicalTorsionGenerator(fpSize=2048)]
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
