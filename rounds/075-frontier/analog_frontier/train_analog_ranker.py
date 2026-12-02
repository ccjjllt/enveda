"""End-to-end reproducible CPU trainer for the Class-3 Biotransformation Analog Ranker.

100% attributable, zero-NIST, zero external unattributed weights:
  - Builds the exact production donor library via `analog_core.library_from_parquet(train.parquet, skip_libs=('enveda-180',))`.
  - Samples ~2,200 multi-spectrum / high-quality natural-product structures balanced across the 7 non-enveda-180
    libraries strictly from `casmi26-fold-safe-fpnet/split.parquet` (fold 0 + panel NPs, 100% unseen by `fpnet_fold0.pt`).
  - Splits 85% train / 15% val strictly by RDKit 2026.03.3 generic Murcko scaffold connected components.
  - Computes FPNet logits (`z_ab` and `z_f0`) via the exact `analog_fpnet.py` subprocess (plus true 2-model OOF
    `fpnet_fold1+fold2` on the panel-NP subset to calibrate OOF SNR without memorization leakage).
  - Generates analog candidates strictly excluding self (`exclude_struct=s_i` and canonical tautomer self-match),
    computes the exact 19 production features (`analog_core.FEATS + analog_core.FP_FEATS`), and labels hits using
    RDKit 2026.03.3 tautomer-canonicalized InChIKey-14.
  - Trains & compares LightGBM LambdaRank models (`raw_ab_f0` vs `oof_calibrated`), evaluates on strictly OOF
    scaffold-isolated validation against `max_sc` / `frag` / `fp_f0_z` / `fp_ab_z` baselines, selects the OOF winner,
    verifies reload & feature parity, and exports `/kaggle/working/analog_bundle/`.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

T0 = time.time()
TARGET_LIBS = (
    "enveda-np-examples",
    "gnps",
    "massbank",
    "mona",
    "pluskal_ms2",
    "riken",
    "spectraverse",
)
SEED = 20261202
TARGET_TOTAL_MOLECULES = 2200
MAX_QUERY_SPECS_SAVE = 6
VAL_FRACTION = 0.15
MAX_FEAT_SECONDS = 45 * 60  # generous safety cap; 2,200 mols on 4 CPU cores takes ~10-18 min


def log(*args: Any) -> None:
    print(f"[{time.time() - T0:7.1f}s]", *args, flush=True)


def find_one(root: Path, pattern: str, must_contain: str = "") -> Path:
    hits = [
        p for p in root.rglob(pattern)
        if not must_contain or must_contain.lower() in str(p).lower()
    ]
    hits.sort(key=lambda p: (len(p.parts), str(p)))
    assert hits, f"Required input not found under {root}: {pattern} ({must_contain})"
    return hits[0]


def find_all(root: Path, pattern: str) -> list[Path]:
    hits = sorted(root.rglob(pattern), key=lambda p: (len(p.parts), str(p)))
    assert hits, f"Required inputs not found under {root}: {pattern}"
    return hits


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


# Globals populated in parent before fork() so 4 CPU workers share memory copy-on-write
_G_LIB = None
_G_BITS = None
_G_QSPECS: dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]] = {}
_G_TRUTH_META: dict[str, dict[str, Any]] = {}
_G_LOGITS_PROD: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_G_LOGITS_OOF: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_G_SID_TO_CANON: dict[int, str] = {}

_W_TAUT = None
_W_FRAG_CACHE: dict[Any, Any] = {}


def _worker_init() -> None:
    global _W_TAUT, _W_FRAG_CACHE
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    _W_TAUT = rdMolStandardize.TautomerEnumerator()
    _W_FRAG_CACHE = {}


def _canon_ik14_and_formula(smi: str, taut) -> tuple[str | None, str | None]:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None
    formula = rdMolDescriptors.CalcMolFormula(m)
    try:
        m2 = Chem.Mol(m)
        Chem.RemoveStereochemistry(m2)
        can = taut.Canonicalize(m2)
        ck = Chem.MolToInchiKey(can)[:14]
    except Exception:
        ck = Chem.MolToInchiKey(m)[:14]
    return ck, formula


def _add_fp_cols_from_vecs(
    f: pd.DataFrame,
    vecs: list[np.ndarray | None],
    z_ab: np.ndarray | None,
    z_f0: np.ndarray | None,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if z_ab is None or z_f0 is None:
        n = len(f)
        for c in ("fp_ab_z", "fp_ab_rank", "fp_f0_z", "fp_f0_rank"):
            out[c] = np.full(n, np.nan, dtype=np.float32)
        return out
    for name, z in (("ab", z_ab), ("f0", z_f0)):
        zz = np.asarray(z, dtype=np.float32)
        raw = pd.Series(
            [np.nan if v is None else float(v.astype(np.float32) @ zz) for v in vecs],
            index=f.index,
            dtype=np.float64,
        )
        zscore = (raw - raw.mean()) / (raw.std() + 1e-6)
        rank = raw.rank(ascending=False)
        out[f"fp_{name}_z"] = zscore.to_numpy(dtype=np.float32)
        out[f"fp_{name}_rank"] = rank.to_numpy(dtype=np.float32)
    return out


def _process_one_query(ik14: str) -> dict[str, Any]:
    global _W_FRAG_CACHE
    import analog_core as ac
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    meta = _G_TRUTH_META[ik14]
    sid = int(meta["sid"])
    truth_raw_ik14 = str(meta["raw_ik14"])
    truth_canon_ik14 = str(meta["canon_ik14"])
    truth_formula = str(meta["formula"])
    split = str(meta["split"])

    qspecs = _G_QSPECS.get(ik14, [])
    if not qspecs:
        return {"ik14": ik14, "split": split, "status": "no_qspecs"}

    nb = ac.neighbours(_G_LIB, qspecs, exclude_struct=sid)
    # Also exclude any tautomer-identical structure in lib to guarantee strict Class-3 simulation
    nb_clean = []
    for item in nb:
        ns = int(item[0])
        if _G_LIB.structs.ik14[ns] == truth_raw_ik14:
            continue
        c_ns = _G_SID_TO_CANON.get(ns)
        if c_ns is None:
            m_ns = Chem.MolFromSmiles(_G_LIB.structs.smiles[ns])
            if m_ns is not None and rdMolDescriptors.CalcMolFormula(m_ns) == truth_formula:
                c_ns, _ = _canon_ik14_and_formula(_G_LIB.structs.smiles[ns], _W_TAUT)
        if c_ns == truth_canon_ik14:
            continue
        nb_clean.append(item)
    nb = nb_clean
    if not nb:
        return {"ik14": ik14, "split": split, "status": "no_nb"}

    cands = ac.generate_candidates(_G_LIB, nb)
    if cands is None or cands.empty:
        return {"ik14": ik14, "split": split, "status": "no_cands", "n_nb": len(nb)}

    # Check positive hit BEFORE computing expensive frag/fp for train-only queries with 0 positives?
    # Wait: for val queries we keep ALL non-empty cands to compute exact unconditional Recall@25 & MRR@25;
    # for train queries LambdaRank only uses groups with >=1 positive and >=1 negative.
    uniq = cands[["ik14", "smiles"]].drop_duplicates("ik14")
    cand_ik14s = uniq["ik14"].tolist()
    cand_smis = uniq["smiles"].tolist()
    pos_ik14s: set[str] = set()
    for ck, cs in zip(cand_ik14s, cand_smis):
        if ck == truth_raw_ik14:
            pos_ik14s.add(ck)
            continue
        m = Chem.MolFromSmiles(cs)
        if m is not None and rdMolDescriptors.CalcMolFormula(m) == truth_formula:
            can_k, _ = _canon_ik14_and_formula(cs, _W_TAUT)
            if can_k == truth_canon_ik14:
                pos_ik14s.add(ck)

    has_pos = len(pos_ik14s) > 0
    if split == "train" and (not has_pos or len(uniq) < 2):
        return {
            "ik14": ik14,
            "split": split,
            "status": "train_no_pos" if not has_pos else "train_single_cand",
            "n_nb": len(nb),
            "n_cands": len(uniq),
        }

    if len(_W_FRAG_CACHE) > 20000:
        _W_FRAG_CACHE.clear()

    f = ac.features(cands, qspecs, frag_cache=_W_FRAG_CACHE)
    y = np.array([1 if k in pos_ik14s else 0 for k in f["ik14"].tolist()], dtype=np.int8)

    vecs = [ac.fp_vector(s, _G_BITS) for s in f["smiles"].tolist()]
    z_prod = _G_LOGITS_PROD.get(ik14)
    z_oof = _G_LOGITS_OOF.get(ik14)
    fp_prod = _add_fp_cols_from_vecs(f, vecs, z_prod[0] if z_prod else None, z_prod[1] if z_prod else None)
    fp_oof = _add_fp_cols_from_vecs(f, vecs, z_oof[0] if z_oof else None, z_oof[1] if z_oof else None)

    base = f[ac.FEATS].copy()
    base["ik14"] = f["ik14"].to_numpy()
    base["query_id"] = ik14
    base["y"] = y
    for c, arr in fp_prod.items():
        base[c + "_prod"] = arr
    for c, arr in fp_oof.items():
        base[c + "_oof"] = arr

    return {
        "ik14": ik14,
        "split": split,
        "status": "ok",
        "has_pos": bool(has_pos),
        "n_pos": int(y.sum()),
        "n_nb": len(nb),
        "n_cands": len(f),
        "df": base,
    }


def load_fold0_exclusions(input_root: Path) -> tuple[set[str], set[str]]:
    """Return (all_fold0_and_np_ik14s, panel_np_ik14s) from casmi26-fold-safe-fpnet/split.parquet."""
    split_p = find_one(input_root, "split.parquet", must_contain="fold-safe-fpnet")
    sp = pd.read_parquet(split_p)
    if "inchikey14" not in sp.columns:
        ts_p = find_one(input_root, "train_structs.parquet", must_contain="v2-pool")
        ts = pd.read_parquet(ts_p, columns=["sid", "inchikey14"])
        sp = sp.merge(ts, on="sid", how="left", validate="one_to_one")
    assert "inchikey14" in sp.columns and sp["inchikey14"].notna().all(), sp.columns.tolist()
    all_excl = set(sp["inchikey14"].astype(str).tolist())
    np_excl = set(sp.loc[sp["fold"] == "np", "inchikey14"].astype(str).tolist())
    return all_excl, np_excl


def sample_balanced_queries(
    train_parquet: Path,
    lib,
    fold0_all: set[str],
    fold0_np: set[str],
    target_total: int = TARGET_TOTAL_MOLECULES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Scan train.parquet metadata once and draw a balanced ~2,200-structure sample strictly inside fold0+np."""
    ik14_to_sid = {str(k): i for i, k in enumerate(lib.structs.ik14.tolist())}
    masses = lib.structs.mass.to_numpy()
    import analog_core as ac

    valid_adducts = set(ac.ADDUCT_MASS.keys())
    pf = pq.ParquetFile(train_parquet)
    target_set = set(TARGET_LIBS)

    # Track per (ik14, lib) spectrum count and unique adducts
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    adducts: dict[str, set[str]] = collections.defaultdict(set)
    smiles_map: dict[str, str] = {}

    for g in range(pf.num_row_groups):
        df = pf.read_row_group(
            g, columns=["ingest_lib", "inchikey14", "normalized_smiles", "adduct"]
        ).to_pandas()
        m = (
            df["ingest_lib"].isin(target_set)
            & df["inchikey14"].isin(fold0_all)
            & df["adduct"].isin(valid_adducts)
        )
        sub = df.loc[m]
        for lib_name, ik, smi, ad in zip(
            sub["ingest_lib"].tolist(),
            sub["inchikey14"].tolist(),
            sub["normalized_smiles"].tolist(),
            sub["adduct"].tolist(),
        ):
            sid = ik14_to_sid.get(ik)
            if sid is None:
                continue
            mw = float(masses[sid])
            if not (math.isfinite(mw) and 120.0 <= mw <= 1000.0):
                continue
            counts[ik][lib_name] += 1
            adducts[ik].add(ad)
            if ik not in smiles_map:
                smiles_map[ik] = str(smi)

    rows = []
    for ik, c in counts.items():
        if "enveda-np-examples" in c:
            primary_lib = "enveda-np-examples"
        else:
            primary_lib = max(sorted(c.keys()), key=lambda k: c[k])
        n_specs = int(sum(c.values()))
        n_add = len(adducts[ik])
        h = hashlib.sha256(f"{SEED}:sample:{ik}".encode()).hexdigest()
        rows.append(
            {
                "ik14": ik,
                "sid": ik14_to_sid[ik],
                "smiles": smiles_map[ik],
                "primary_lib": primary_lib,
                "is_np_panel": bool(ik in fold0_np),
                "n_specs": n_specs,
                "n_adducts": n_add,
                "mass": float(masses[ik14_to_sid[ik]]),
                "hash_key": h,
            }
        )
    cand_df = pd.DataFrame(rows)
    avail_by_lib = cand_df["primary_lib"].value_counts().to_dict()
    log("Eligible fold0+np structures by library:", json.dumps(avail_by_lib))

    # Balanced allocation across TARGET_LIBS (smaller libs take all, remainder distributed evenly)
    remaining_libs = [l for l in TARGET_LIBS if l in avail_by_lib]
    remaining_budget = target_total
    quotas: dict[str, int] = {}
    while remaining_libs:
        per = math.ceil(remaining_budget / len(remaining_libs))
        capped = [l for l in remaining_libs if avail_by_lib[l] <= per]
        if not capped:
            # Distribute exact remainder across remaining_libs
            base_q = remaining_budget // len(remaining_libs)
            extra = remaining_budget - base_q * len(remaining_libs)
            for idx, l in enumerate(remaining_libs):
                quotas[l] = base_q + (1 if idx < extra else 0)
            break
        for l in capped:
            quotas[l] = avail_by_lib[l]
            remaining_budget -= avail_by_lib[l]
        remaining_libs = [l for l in remaining_libs if l not in quotas]

    selected_parts = []
    for l in TARGET_LIBS:
        q = quotas.get(l, 0)
        if q <= 0:
            continue
        sub = cand_df.loc[cand_df["primary_lib"] == l].copy()
        # Prefer multi-spectrum & multi-adduct structures, deterministically shuffled within tier
        sub["tier_specs"] = (sub["n_specs"] >= 2).astype(int) + (sub["n_specs"] >= 4).astype(int)
        sub["tier_adducts"] = (sub["n_adducts"] >= 2).astype(int)
        sub = sub.sort_values(
            ["tier_specs", "tier_adducts", "hash_key"], ascending=[False, False, True], kind="mergesort"
        )
        selected_parts.append(sub.head(q))

    sel = pd.concat(selected_parts, ignore_index=True)
    sel_by_lib = sel["primary_lib"].value_counts().to_dict()
    log(
        f"Selected {len(sel):,} fold0+np structures (np_panel={int(sel['is_np_panel'].sum())}):",
        json.dumps(sel_by_lib),
    )
    return sel, {"eligible_by_lib": avail_by_lib, "selected_by_lib": sel_by_lib}


def build_scaffold_split(sel: pd.DataFrame) -> pd.DataFrame:
    """Compute tautomer-canonical ik14 & generic Murcko scaffolds and perform 85/15 scaffold-isolated split."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()

    canon_ik14s, formulas, scafs = [], [], []
    for ik, smi in zip(sel["ik14"].tolist(), sel["smiles"].tolist()):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            canon_ik14s.append(ik)
            formulas.append("")
            scafs.append(f"INVALID:{ik}")
            continue
        formulas.append(rdMolDescriptors.CalcMolFormula(m))
        try:
            m2 = Chem.Mol(m)
            Chem.RemoveStereochemistry(m2)
            can = taut.Canonicalize(m2)
        except Exception:
            can = m
        ck = Chem.MolToInchiKey(can)[:14]
        canon_ik14s.append(ck)
        core = MurckoScaffold.GetScaffoldForMol(can)
        if core.GetNumAtoms() > 0:
            gen = MurckoScaffold.MakeScaffoldGeneric(core)
            sc = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(gen), isomericSmiles=False) or f"RING:{ck}"
        else:
            sc = f"ACYCLIC:{ck}"
        scafs.append(sc)

    sel = sel.copy()
    sel["canon_ik14"] = canon_ik14s
    sel["formula"] = formulas
    sel["generic_scaffold"] = scafs

    # Connected components unifying shared generic_scaffold OR shared canon_ik14
    n = len(sel)
    uf = UnionFind(n)
    owner_scaf: dict[str, int] = {}
    owner_ck: dict[str, int] = {}
    for i, (ck, sc) in enumerate(zip(canon_ik14s, scafs)):
        if sc in owner_scaf:
            uf.union(owner_scaf[sc], i)
        else:
            owner_scaf[sc] = i
        if ck in owner_ck:
            uf.union(owner_ck[ck], i)
        else:
            owner_ck[ck] = i

    comp_rows: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(n):
        comp_rows[uf.find(i)].append(i)

    # Stratify components by whether they contain any panel-NP molecule so both train & val have true-OOF panel NPs
    np_comps, hold_comps = [], []
    for cid, idxs in comp_rows.items():
        min_ik = min(sel["ik14"].iloc[j] for j in idxs)
        h = hashlib.sha256(f"{SEED}:comp:{min_ik}".encode()).hexdigest()
        has_np = any(bool(sel["is_np_panel"].iloc[j]) for j in idxs)
        (np_comps if has_np else hold_comps).append((h, cid, idxs))
    np_comps.sort()
    hold_comps.sort()

    val_mask = np.zeros(n, dtype=bool)
    for group in (np_comps, hold_comps):
        total_g = sum(len(idxs) for _, _, idxs in group)
        target_v = max(1, int(round(total_g * VAL_FRACTION)))
        picked = 0
        for _, _, idxs in group:
            if picked >= target_v:
                break
            for j in idxs:
                val_mask[j] = True
            picked += len(idxs)

    sel["split"] = np.where(val_mask, "val", "train")
    tr_sc = set(sel.loc[sel["split"] == "train", "generic_scaffold"])
    va_sc = set(sel.loc[sel["split"] == "val", "generic_scaffold"])
    tr_ck = set(sel.loc[sel["split"] == "train", "canon_ik14"])
    va_ck = set(sel.loc[sel["split"] == "val", "canon_ik14"])
    assert not (tr_sc & va_sc), f"Scaffold overlap: {len(tr_sc & va_sc)}"
    assert not (tr_ck & va_ck), f"Canonical ik14 overlap: {len(tr_ck & va_ck)}"
    log(
        f"Scaffold-isolated split: train={int((sel['split']=='train').sum())} "
        f"(np={int(((sel['split']=='train') & sel['is_np_panel']).sum())}, scafs={len(tr_sc)}), "
        f"val={int((sel['split']=='val').sum())} "
        f"(np={int(((sel['split']=='val') & sel['is_np_panel']).sum())}, scafs={len(va_sc)})"
    )
    return sel


def extract_query_spectra(
    train_parquet: Path,
    sel: pd.DataFrame,
    out_all: Path,
    out_np: Path,
) -> dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]]:
    """Extract raw query spectra parquet for analog_fpnet.py AND pre-built top_peaks qspecs for analog_core."""
    import analog_core as ac

    selected_set = set(sel["ik14"].tolist())
    np_set = set(sel.loc[sel["is_np_panel"], "ik14"].tolist())
    valid_adducts = set(ac.ADDUCT_MASS.keys())

    pf = pq.ParquetFile(train_parquet)
    schema_cols = set(pf.schema_arrow.names)
    cols = [
        "ingest_lib",
        "inchikey14",
        "adduct",
        "ionization_mode",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_ev",
    ]
    has_bpi = "base_peak_intensity" in schema_cols
    if has_bpi:
        cols.append("base_peak_intensity")

    per_mol_rows: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    selected_pa = pa.array(sorted(selected_set))
    valid_add_pa = pa.array(sorted(valid_adducts))
    for batch in pf.iter_batches(batch_size=32768, columns=cols):
        mask = pc.and_(
            pc.and_(
                pc.not_equal(batch.column("ingest_lib"), "enveda-180"),
                pc.is_in(batch.column("inchikey14"), value_set=selected_pa),
            ),
            pc.is_in(batch.column("adduct"), value_set=valid_add_pa),
        )
        if not pc.any(mask).as_py():
            continue
        sub = batch.filter(mask).to_pandas()
        for r in sub.itertuples(index=False):
            mz_tp, it_tp = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if len(mz_tp) < 3:
                continue
            ce = r.collision_energy_ev
            if ce is None:
                ce_clean: list[float] = []
            else:
                arr = np.atleast_1d(np.asarray(ce, dtype=float))
                ce_clean = [float(x) for x in arr if math.isfinite(x)]
            bpi = float(r.base_peak_intensity) if (has_bpi and r.base_peak_intensity is not None and math.isfinite(float(r.base_peak_intensity))) else float(len(mz_tp))
            per_mol_rows[str(r.inchikey14)].append(
                {
                    "molecule_id": str(r.inchikey14),
                    "adduct": str(r.adduct),
                    "ionization_mode": str(r.ionization_mode),
                    "precursor_mz": float(r.precursor_mz),
                    "ms2_mzs": np.asarray(r.ms2_mzs, dtype=np.float64),
                    "ms2_normalized_intensities": np.asarray(r.ms2_normalized_intensities, dtype=np.float64),
                    "collision_energy_ev": ce_clean,
                    "_sort_bpi": bpi,
                    "_sort_n": int(len(mz_tp)),
                    "_tp": (str(r.adduct), float(r.precursor_mz), mz_tp, it_tp),
                }
            )

    all_rows, np_rows = [], []
    qspecs: dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]] = {}
    for ik in sel["ik14"].tolist():
        lst = per_mol_rows.get(ik, [])
        if not lst:
            continue
        lst.sort(key=lambda d: (-d["_sort_bpi"], -d["_sort_n"], d["adduct"], d["precursor_mz"]))
        kept = lst[:MAX_QUERY_SPECS_SAVE]
        qspecs[ik] = [d["_tp"] for d in kept[: ac.MAX_QUERY_SPECTRA]]
        for d in kept:
            rec = {k: v for k, v in d.items() if not k.startswith("_")}
            all_rows.append(rec)
            if ik in np_set:
                np_rows.append(rec)

    pd.DataFrame(all_rows).to_parquet(out_all, index=False)
    pd.DataFrame(np_rows).to_parquet(out_np, index=False)
    log(
        f"Extracted query spectra: {len(all_rows):,} specs for {len(qspecs):,} mols "
        f"(panel_np={len(np_rows):,} specs)"
    )
    return qspecs


def run_fpnet_subproc(
    src_dir: Path,
    spectra_pq: Path,
    out_npz: Path,
    code_dir: Path,
    fold0: Path,
    ab_paths: list[Path],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    t_s = time.time()
    cmd = [
        sys.executable,
        str(src_dir / "analog_fpnet.py"),
        str(spectra_pq),
        str(out_npz),
        str(code_dir),
        str(fold0),
        *[str(p) for p in ab_paths],
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    tail = (r.stdout + "\n" + r.stderr).strip().splitlines()[-8:]
    log(f"analog_fpnet ({out_npz.name}) rc={r.returncode} in {time.time() - t_s:.1f}s | tail:", tail)
    assert r.returncode == 0, f"analog_fpnet failed:\n{r.stdout}\n{r.stderr}"
    z = np.load(out_npz)
    return {str(k): (a.astype(np.float32), b.astype(np.float32)) for k, a, b in zip(z["keys"], z["ab"], z["f0"])}


def eval_ranking(
    df: pd.DataFrame,
    scores: np.ndarray,
    total_val_queries: int,
) -> dict[str, Any]:
    """Compute conditional (on recallable val queries) and unconditional (all val queries) Top-1/5/25/200 & MRR@25."""
    tmp = pd.DataFrame(
        {
            "query_id": df["query_id"].to_numpy(),
            "y": df["y"].to_numpy(dtype=np.int8),
            "s": np.asarray(scores, dtype=np.float64),
        }
    )
    # NaN scores sort to the bottom deterministically
    tmp["s"] = np.where(np.isfinite(tmp["s"]), tmp["s"], -1e18)

    n_recallable = 0
    top1 = top5 = top25 = top200 = 0
    mrr25_sum = 0.0
    ranks = []
    for _, g in tmp.groupby("query_id", sort=False):
        if g["y"].sum() <= 0:
            continue
        n_recallable += 1
        order = np.argsort(-g["s"].to_numpy(), kind="mergesort")
        ys = g["y"].to_numpy()[order]
        pos = np.flatnonzero(ys > 0)
        r = int(pos[0] + 1)
        ranks.append(r)
        if r == 1:
            top1 += 1
        if r <= 5:
            top5 += 1
        if r <= 25:
            top25 += 1
            mrr25_sum += 1.0 / r
        if r <= 200:
            top200 += 1

    denom_c = max(1, n_recallable)
    denom_u = max(1, total_val_queries)
    return {
        "n_val_total": int(total_val_queries),
        "n_val_recallable": int(n_recallable),
        "cond_top1": round(top1 / denom_c, 6),
        "cond_top5": round(top5 / denom_c, 6),
        "cond_recall25": round(top25 / denom_c, 6),
        "cond_recall200": round(top200 / denom_c, 6),
        "cond_mrr25": round(mrr25_sum / denom_c, 6),
        "uncond_top1": round(top1 / denom_u, 6),
        "uncond_top5": round(top5 / denom_u, 6),
        "uncond_recall25": round(top25 / denom_u, 6),
        "uncond_recall200": round(top200 / denom_u, 6),
        "uncond_mrr25": round(mrr25_sum / denom_u, 6),
        "median_rank_cond": float(np.median(ranks)) if ranks else None,
        "hits_top1": int(top1),
        "hits_top5": int(top5),
        "hits_top25": int(top25),
    }


def make_feature_frame(df: pd.DataFrame, suffix: str, all_feats: list[str], path_codes: list[str]) -> pd.DataFrame:
    import analog_core as ac

    X = df[ac.FEATS].copy()
    X["path_code"] = pd.Categorical(X["path_code"], categories=path_codes)
    for c in ac.FP_FEATS:
        X[c] = df[c + suffix].to_numpy(dtype=np.float32)
    return X[all_feats]


def make_groups(df: pd.DataFrame) -> np.ndarray:
    # df must be grouped contiguously by query_id
    return df.groupby("query_id", sort=False).size().to_numpy(dtype=np.int32)


def train_one_ranker(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    g_va: np.ndarray,
):
    import lightgbm as lgb

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[1, 5, 10],
        lambdarank_truncation_level=25,
        num_leaves=31,
        learning_rate=0.05,
        n_estimators=400,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=4,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        group=g_tr,
        eval_set=[(X_va, y_va)],
        eval_group=[g_va],
        eval_at=[1, 5, 10],
        callbacks=[lgb.early_stopping(stopping_rounds=50, first_metric_only=False, verbose=False)],
    )
    return model


def pred_distribution(df: pd.DataFrame, preds: np.ndarray) -> dict[str, Any]:
    p = np.asarray(preds, dtype=np.float64)
    top1_preds = []
    for _, g in pd.DataFrame({"q": df["query_id"].to_numpy(), "p": p}).groupby("q", sort=False):
        top1_preds.append(float(g["p"].max()))
    t1 = np.asarray(top1_preds, dtype=np.float64)
    return {
        "all_min": round(float(np.min(p)), 4),
        "all_p10": round(float(np.percentile(p, 10)), 4),
        "all_p50": round(float(np.percentile(p, 50)), 4),
        "all_p90": round(float(np.percentile(p, 90)), 4),
        "all_max": round(float(np.max(p)), 4),
        "top1_p10": round(float(np.percentile(t1, 10)), 4),
        "top1_p50": round(float(np.percentile(t1, 50)), 4),
        "top1_p90": round(float(np.percentile(t1, 90)), 4),
        "top1_frac_ge_minus1": round(float((t1 >= -1.0).mean()), 4),
    }


def main() -> None:
    global _G_LIB, _G_BITS, _G_QSPECS, _G_TRUTH_META, _G_LOGITS_PROD, _G_LOGITS_OOF

    input_root = Path("/kaggle/input")
    work = Path("/tmp/analog_train_work")
    work.mkdir(parents=True, exist_ok=True)
    src_dir = Path(__file__).resolve().parent
    bundle_dir = Path("/kaggle/working/analog_bundle")
    bundle_dir.mkdir(parents=True, exist_ok=True)

    os.environ["NUMBA_CACHE_DIR"] = str(work / "numba_cache")
    (work / "numba_cache").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(src_dir))

    from rdkit import rdBase
    import lightgbm as lgb
    import analog_core as ac
    import frag_rescore as fr

    assert rdBase.rdkitVersion == "2026.03.3", f"Expected RDKit 2026.03.3, got {rdBase.rdkitVersion}"
    log(f"ENV RDKit={rdBase.rdkitVersion} | LightGBM={lgb.__version__} | CPUs={os.cpu_count()}")

    # Locate all required inputs
    train_parquet = find_one(input_root, "train.parquet")
    fpnet_py = find_one(input_root, "casmi26-v3-models/code/casmi/fpnet.py")
    code_dir = fpnet_py.parent.parent
    ab_paths = find_all(input_root, "casmi26-v3-models/fpnet_*.pt")
    assert len(ab_paths) == 2, f"Expected 2 fpnet_*.pt, got {ab_paths}"
    fold0_pt = find_one(input_root, "fpnet_fold0.pt")
    fold1_pt = find_one(input_root, "fpnet_fold1.pt")
    fold2_pt = find_one(input_root, "fpnet_fold2.pt")
    bits_path = find_one(input_root, "casmi26-v2-pool/fp_bits.npy")
    bits = np.load(bits_path)
    log(f"Inputs verified: train={train_parquet}, code={code_dir}, ab={[p.name for p in ab_paths]}, bits={bits.shape}")

    # Step 1: Build exact production donor library
    t_lib = time.time()
    lib = ac.library_from_parquet(str(train_parquet), skip_libs=("enveda-180",))
    lib_s = round(time.time() - t_lib, 1)
    log(f"Donor library built: {len(lib.prec):,} spectra / {len(lib.structs):,} structures in {lib_s}s")

    # Step 2: Balanced fold0+np sampling & scaffold-isolated 85/15 split
    fold0_all, fold0_np = load_fold0_exclusions(input_root)
    log(f"Loaded fold-safe split.parquet: total_excl={len(fold0_all):,}, np_panel={len(fold0_np):,}")

    sel, sample_stats = sample_balanced_queries(train_parquet, lib, fold0_all, fold0_np, TARGET_TOTAL_MOLECULES)
    sel = build_scaffold_split(sel)

    # Step 3: Extract query spectra & compute FPNet logits in subprocesses (BEFORE fork!)
    q_all_pq = work / "query_spectra.parquet"
    q_np_pq = work / "panel_np_spectra.parquet"
    qspecs = extract_query_spectra(train_parquet, sel, q_all_pq, q_np_pq)

    logits_prod = run_fpnet_subproc(src_dir, q_all_pq, work / "logits_prod.npz", code_dir, fold0_pt, ab_paths)
    logits_np_oof = run_fpnet_subproc(
        src_dir, q_np_pq, work / "logits_np_oof.npz", code_dir, fold0_pt, [fold1_pt, fold2_pt]
    )

    # Parity check against published panel_logits.npz if mounted
    panel_logit_check: dict[str, Any] = {}
    try:
        pl_p = find_one(input_root, "panel_logits.npz")
        pl = np.load(pl_p)
        corrs_ab, corrs_f0 = [], []
        for i, k in enumerate(pl["keys"]):
            k = str(k)
            if k in logits_prod:
                za, zf = logits_prod[k]
                corrs_ab.append(float(np.corrcoef(pl["ab"][i], za)[0, 1]))
                corrs_f0.append(float(np.corrcoef(pl["fold0"][i], zf)[0, 1]))
        if corrs_ab:
            panel_logit_check = {
                "n_matched": len(corrs_ab),
                "median_corr_ab": round(float(np.median(corrs_ab)), 5),
                "median_corr_f0": round(float(np.median(corrs_f0)), 5),
            }
            log("Panel logit parity check:", json.dumps(panel_logit_check))
    except Exception as exc:
        panel_logit_check = {"warning": repr(exc)}

    # Calibrate empirical unseen (2-model ab vs 1-model f0) logit std on 100%-unseen panel NPs
    diffs = []
    for k, (za_oof, zf_oof) in logits_np_oof.items():
        diffs.append((za_oof - zf_oof).astype(np.float64))
    sigma_pair = float(np.std(np.concatenate(diffs))) if diffs else 0.35
    log(f"Empirical true-OOF logit diff std (fold1+fold2 vs fold0 on {len(diffs)} panel NPs): {sigma_pair:.4f}")

    # Build OOF-calibrated logits dict:
    # - panel NPs (`fold=='np'`): LITERAL true unseen 2-model (fold1+fold2) as ab, unseen fold0 as f0
    # - fold0 non-panel (`fold=='hold'`): symmetric calibrated OOF perturbation around unseen fold0
    logits_oof: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k, (_, zf_oof) in logits_prod.items():
        if k in logits_np_oof:
            logits_oof[k] = logits_np_oof[k]
        else:
            seed_k = int(hashlib.sha256(f"{SEED}:oof:{k}".encode()).hexdigest()[:8], 16)
            rng_k = np.random.default_rng(seed_k)
            za_cal = (zf_oof + rng_k.normal(0.0, 0.70 * sigma_pair, size=zf_oof.shape)).astype(np.float32)
            zf_cal = (zf_oof + rng_k.normal(0.0, 0.75 * sigma_pair, size=zf_oof.shape)).astype(np.float32)
            logits_oof[k] = (za_cal, zf_cal)

    # Step 4: Warm up numba kernels BEFORE fork, keep ac._FPG empty for fork-safe worker init
    ac._FPG.clear()
    _ = fr.warmup()
    _ = ac.modcos(
        np.array([100.0, 150.0, 200.0], dtype=np.float32),
        np.array([0.5, 0.6, 0.6], dtype=np.float32),
        np.array([100.0, 150.0, 200.0], dtype=np.float32),
        np.array([0.5, 0.6, 0.6], dtype=np.float32),
        0.0,
        0.02,
    )
    log("Numba kernels warmed up; launching 4-core analog candidate generation & 19-feature extraction...")

    _G_LIB = lib
    _G_BITS = bits
    _G_QSPECS = qspecs
    _G_LOGITS_PROD = logits_prod
    _G_LOGITS_OOF = logits_oof
    _G_TRUTH_META = {
        str(r.ik14): {
            "sid": int(r.sid),
            "raw_ik14": str(r.ik14),
            "canon_ik14": str(r.canon_ik14),
            "formula": str(r.formula),
            "split": str(r.split),
            "is_np_panel": bool(r.is_np_panel),
            "primary_lib": str(r.primary_lib),
        }
        for r in sel.itertuples(index=False)
    }

    # Process validation queries first so val is always 100% complete even if wall-clock cap ever triggers
    ordered_iks = (
        sel.loc[sel["split"] == "val", "ik14"].tolist()
        + sel.loc[sel["split"] == "train", "ik14"].tolist()
    )

    t_feat = time.time()
    status_counts = collections.Counter()
    train_dfs: list[pd.DataFrame] = []
    val_dfs: list[pd.DataFrame] = []
    val_total_processed = 0
    train_total_processed = 0

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    ctx = mp.get_context("fork")
    n_workers = min(4, os.cpu_count() or 1)
    with ctx.Pool(processes=n_workers, initializer=_worker_init) as pool:
        for done, res in enumerate(pool.imap_unordered(_process_one_query, ordered_iks, chunksize=4), 1):
            sp = res["split"]
            st = res["status"]
            status_counts[f"{sp}:{st}"] += 1
            if sp == "val":
                val_total_processed += 1
            else:
                train_total_processed += 1
            if st == "ok":
                if sp == "val":
                    val_dfs.append(res["df"])
                else:
                    train_dfs.append(res["df"])
            if done % 200 == 0 or done == len(ordered_iks):
                log(
                    f"Featurized {done}/{len(ordered_iks)} ({time.time() - t_feat:.1f}s) | "
                    f"train_pos_groups={len(train_dfs)} val_groups={len(val_dfs)}"
                )
            if (time.time() - t_feat) > MAX_FEAT_SECONDS and val_total_processed >= int((sel["split"] == "val").sum()):
                log(f"Hit MAX_FEAT_SECONDS={MAX_FEAT_SECONDS}s after {done} queries; stopping cleanly.")
                pool.terminate()
                break

    feat_s = round(time.time() - t_feat, 1)
    log(f"Featurization complete in {feat_s}s | status={dict(status_counts)}")

    assert len(train_dfs) >= 50, f"Too few positive train groups: {len(train_dfs)}"
    assert len(val_dfs) >= 15, f"Too few val groups: {len(val_dfs)}"

    # Deterministically sort groups by query_id so LambdaRank grouping is reproducible
    train_dfs.sort(key=lambda d: str(d["query_id"].iloc[0]))
    val_dfs.sort(key=lambda d: str(d["query_id"].iloc[0]))

    tr_df = pd.concat(train_dfs, ignore_index=True)
    va_all_df = pd.concat(val_dfs, ignore_index=True)

    # For LambdaRank eval_set, keep only val queries with >=1 positive and >=2 candidates
    val_pos_dfs = [d for d in val_dfs if int(d["y"].sum()) >= 1 and len(d) >= 2]
    assert len(val_pos_dfs) >= 10, f"Too few positive val groups: {len(val_pos_dfs)}"
    va_pos_df = pd.concat(val_pos_dfs, ignore_index=True)

    all_feats = list(ac.FEATS) + list(ac.FP_FEATS)
    assert len(all_feats) == 19, all_feats

    X_tr_raw = make_feature_frame(tr_df, "_prod", all_feats, ac.PATH_CODES)
    X_tr_oof = make_feature_frame(tr_df, "_oof", all_feats, ac.PATH_CODES)
    y_tr = tr_df["y"].to_numpy(dtype=np.int32)
    g_tr = make_groups(tr_df)

    X_va_pos_raw = make_feature_frame(va_pos_df, "_prod", all_feats, ac.PATH_CODES)
    X_va_pos_oof = make_feature_frame(va_pos_df, "_oof", all_feats, ac.PATH_CODES)
    y_va_pos = va_pos_df["y"].to_numpy(dtype=np.int32)
    g_va_pos = make_groups(va_pos_df)

    X_va_all_raw = make_feature_frame(va_all_df, "_prod", all_feats, ac.PATH_CODES)
    X_va_all_oof = make_feature_frame(va_all_df, "_oof", all_feats, ac.PATH_CODES)

    log(
        f"Training matrix: train_rows={len(tr_df):,} ({len(g_tr)} groups, pos={int(y_tr.sum())}), "
        f"val_pos_rows={len(va_pos_df):,} ({len(g_va_pos)} groups), val_total_queries={val_total_processed}"
    )

    # Step 5: Train Model A (raw_ab_f0), Model B (oof_calibrated), and Model C (no_fp ablation)
    model_raw = train_one_ranker(X_tr_raw, y_tr, g_tr, X_va_pos_raw, y_va_pos, g_va_pos)
    model_oof = train_one_ranker(X_tr_oof, y_tr, g_tr, X_va_pos_oof, y_va_pos, g_va_pos)

    X_tr_nofp = X_tr_oof.copy()
    X_va_pos_nofp = X_va_pos_oof.copy()
    X_va_all_nofp = X_va_all_oof.copy()
    for c in ac.FP_FEATS:
        X_tr_nofp[c] = np.nan
        X_va_pos_nofp[c] = np.nan
        X_va_all_nofp[c] = np.nan
    model_nofp = train_one_ranker(X_tr_nofp, y_tr, g_tr, X_va_pos_nofp, y_va_pos, g_va_pos)

    # Step 6: Rigorous evaluation on STRICTLY OOF scaffold-isolated validation set!
    baselines_oof = {
        "max_sc": eval_ranking(va_all_df, X_va_all_oof["max_sc"].to_numpy(), val_total_processed),
        "sum_sc": eval_ranking(va_all_df, X_va_all_oof["sum_sc"].to_numpy(), val_total_processed),
        "frag": eval_ranking(va_all_df, X_va_all_oof["frag"].to_numpy(), val_total_processed),
        "fp_f0_z_oof": eval_ranking(va_all_df, X_va_all_oof["fp_f0_z"].to_numpy(), val_total_processed),
        "fp_ab_z_oof": eval_ranking(va_all_df, X_va_all_oof["fp_ab_z"].to_numpy(), val_total_processed),
        "fp_ab_z_raw_memorized_diag": eval_ranking(va_all_df, X_va_all_raw["fp_ab_z"].to_numpy(), val_total_processed),
    }

    best_raw = int(model_raw.best_iteration_ or model_raw.n_estimators)
    best_oof = int(model_oof.best_iteration_ or model_oof.n_estimators)
    best_nofp = int(model_nofp.best_iteration_ or model_nofp.n_estimators)

    p_raw_on_oof = model_raw.predict(X_va_all_oof, num_iteration=best_raw)
    p_raw_on_raw = model_raw.predict(X_va_all_raw, num_iteration=best_raw)
    p_oof_on_oof = model_oof.predict(X_va_all_oof, num_iteration=best_oof)
    p_nofp_on_oof = model_nofp.predict(X_va_all_nofp, num_iteration=best_nofp)

    models_eval = {
        "model_oof_calibrated_on_val_oof": {
            "best_iteration": best_oof,
            **eval_ranking(va_all_df, p_oof_on_oof, val_total_processed),
            "pred_dist": pred_distribution(va_all_df, p_oof_on_oof),
        },
        "model_raw_ab_f0_on_val_oof": {
            "best_iteration": best_raw,
            **eval_ranking(va_all_df, p_raw_on_oof, val_total_processed),
            "pred_dist": pred_distribution(va_all_df, p_raw_on_oof),
        },
        "model_raw_ab_f0_on_val_raw_diag": {
            "best_iteration": best_raw,
            **eval_ranking(va_all_df, p_raw_on_raw, val_total_processed),
        },
        "model_no_fp_ablation_on_val_oof": {
            "best_iteration": best_nofp,
            **eval_ranking(va_all_df, p_nofp_on_oof, val_total_processed),
        },
    }

    # Also evaluate specifically on the 100%-true-unseen panel-NP validation subset (fold1+fold2 vs fold0)
    np_val_iks = set(sel.loc[(sel["split"] == "val") & sel["is_np_panel"], "ik14"].tolist())
    va_np_mask = va_all_df["query_id"].isin(np_val_iks).to_numpy()
    panel_np_val_eval: dict[str, Any] = {"n_val_np_total": len(np_val_iks)}
    if va_np_mask.any():
        va_np_df = va_all_df.loc[va_np_mask]
        panel_np_val_eval["max_sc"] = eval_ranking(va_np_df, X_va_all_oof.loc[va_np_mask, "max_sc"].to_numpy(), len(np_val_iks))
        panel_np_val_eval["fp_ab_z_true_oof"] = eval_ranking(
            va_np_df, X_va_all_oof.loc[va_np_mask, "fp_ab_z"].to_numpy(), len(np_val_iks)
        )
        panel_np_val_eval["model_oof_calibrated"] = eval_ranking(va_np_df, p_oof_on_oof[va_np_mask], len(np_val_iks))
        panel_np_val_eval["model_raw_ab_f0"] = eval_ranking(va_np_df, p_raw_on_oof[va_np_mask], len(np_val_iks))

    # Select production winner strictly by OOF scaffold-isolated validation MRR@25 (tie-break: oof_calibrated)
    mrr_oof = models_eval["model_oof_calibrated_on_val_oof"]["cond_mrr25"]
    mrr_raw = models_eval["model_raw_ab_f0_on_val_oof"]["cond_mrr25"]
    if mrr_oof >= mrr_raw:
        winner_name = "oof_calibrated"
        winner = model_oof
        winner_best_it = best_oof
        winner_preds = p_oof_on_oof
    else:
        winner_name = "raw_ab_f0"
        winner = model_raw
        winner_best_it = best_raw
        winner_preds = p_raw_on_oof

    log(f"Validation OOF MRR@25 (cond): oof_calibrated={mrr_oof:.6f} vs raw_ab_f0={mrr_raw:.6f} -> winner={winner_name}")
    log("Baselines OOF:", json.dumps({k: v["cond_mrr25"] for k, v in baselines_oof.items()}))
    log("Winner OOF full metrics:", json.dumps(models_eval[f"model_{winner_name}_on_val_oof"]))

    # Feature importance breakdown (gain share) for both models
    def feat_gain_pct(m) -> dict[str, float]:
        g = m.booster_.feature_importance(importance_type="gain")
        tot = float(np.sum(g)) or 1.0
        return {f: round(100.0 * float(v) / tot, 2) for f, v in zip(all_feats, g)}

    # Step 7: Save bundle & verify reload parity
    model_path = bundle_dir / "analog_ranker_ours.txt"
    winner.booster_.save_model(str(model_path), num_iteration=winner_best_it)
    assert model_path.is_file() and model_path.stat().st_size > 10_000, "Model file missing or too small"

    reloaded = lgb.Booster(model_file=str(model_path))
    assert reloaded.feature_name() == all_feats, f"Feature mismatch: {reloaded.feature_name()}"
    reloaded_preds = reloaded.predict(X_va_all_oof[all_feats])
    max_reload_diff = float(np.max(np.abs(reloaded_preds - winner_preds)))
    assert max_reload_diff < 1e-5, f"Reload prediction mismatch: {max_reload_diff}"
    log(f"Reload check PASSED: {model_path.name} ({model_path.stat().st_size:,} bytes), max_diff={max_reload_diff:.2e}")

    for py_name in ("analog_core.py", "analog_gen.py", "analog_fpnet.py", "frag_rescore.py"):
        shutil.copy2(src_dir / py_name, bundle_dir / py_name)

    metrics = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compliance": {
            "nist_free": True,
            "external_unattributed_weights": False,
            "data_source": "enveda-CASMI26-molecule-id-mass-spectra/train.parquet (skip enveda-180)",
            "fpnet_sources": [
                "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets (casmi26-v3-models/fpnet_0.pt, fpnet_1.pt)",
                "dmitriigluzdov/casmi26-fold-safe-fpnet (fpnet_fold0.pt, fold1/fold2 for panel-NP OOF calibration)",
            ],
            "rdkit_version": rdBase.rdkitVersion,
            "lightgbm_version": lgb.__version__,
        },
        "donor_library": {
            "n_spectra": int(len(lib.prec)),
            "n_structures": int(len(lib.structs)),
            "build_seconds": lib_s,
        },
        "sampling_and_split": {
            "seed": SEED,
            "target_total_molecules": TARGET_TOTAL_MOLECULES,
            "sampled_molecules": int(len(sel)),
            "fold0_exclusion_enforced": True,
            "train_molecules_sampled": int((sel["split"] == "train").sum()),
            "val_molecules_sampled": int((sel["split"] == "val").sum()),
            "train_molecules_processed": int(train_total_processed),
            "val_molecules_processed": int(val_total_processed),
            "train_positive_groups": int(len(g_tr)),
            "train_rows": int(len(tr_df)),
            "val_groups_with_cands": int(len(val_dfs)),
            "val_positive_groups": int(len(g_va_pos)),
            "val_rows": int(len(va_all_df)),
            "val_positive_coverage_rate": round(len(g_va_pos) / max(1, val_total_processed), 5),
            "status_counts": dict(status_counts),
            "sample_stats": sample_stats,
            "panel_logit_check": panel_logit_check,
            "empirical_oof_logit_diff_std": round(sigma_pair, 5),
        },
        "winner": {
            "name": winner_name,
            "model_file": "analog_ranker_ours.txt",
            "model_bytes": int(model_path.stat().st_size),
            "best_iteration": winner_best_it,
            "feature_names": all_feats,
            "reload_max_abs_diff": max_reload_diff,
            "val_oof_metrics": models_eval[f"model_{winner_name}_on_val_oof"],
        },
        "baselines_val_oof": baselines_oof,
        "models_val_eval": models_eval,
        "panel_np_true_oof_val_subset": panel_np_val_eval,
        "feature_gain_pct": {
            "oof_calibrated": feat_gain_pct(model_oof),
            "raw_ab_f0": feat_gain_pct(model_raw),
        },
        "timing": {
            "library_s": lib_s,
            "featurize_s": feat_s,
            "total_s": round(time.time() - T0, 1),
        },
    }
    (bundle_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    sha_map = {}
    for p in sorted(bundle_dir.iterdir()):
        if p.is_file() and p.name != "sha256.json":
            sha_map[p.name] = {"bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
    (bundle_dir / "sha256.json").write_text(json.dumps(sha_map, indent=2) + "\n", encoding="utf-8")

    log("BUNDLE_EXPORTED:", json.dumps(sha_map, indent=2))
    log("ANALOG_TRAIN_DONE")


if __name__ == "__main__":
    main()
