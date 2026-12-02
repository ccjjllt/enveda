"""3-Source Open-Corpus, Zero-NIST, Scaffold-Disjoint Data Preparation for Scorer v91.

Permitted sources ONLY (100% reproducible, zero NIST, zero unattributed dumps):
  1) Competition train.parquet (enveda-CASMI26-molecule-id-mass-spectra)
  2) MassBank-harmonized MS2 (samartalwar/casmi-2026-spectral-library-massbankharmonized):
     strictly filtered to ms_type=='MS2', is_casmi_subset==False, non-NIST, non-GC-EI/CI/FAB
  3) GNPS-full (taeyangg4/casmi26-extlib-gnps-full):
     strictly filtered to non-NIST & non-CASMI source_library/licence, linear intensity = ext_in**2

Supports:
  - zero_leak_exclude=True: strictly excludes E180121, E18096, E18057, Pluskal64, RIKEN80,
    MB110, and BioExtract-MA200 by BOTH raw/canonical InChIKey14 AND generic Murcko scaffold
    connected components across ALL 3 corpora.
  - zero_leak_exclude=False: full 100% 3-source open-corpus production fit.
  - Reusable RDKit molecule feature cache (mol_cache_dir) so benchmark + full prep share
    the expensive RDKit 2026.03.3 canonicalization & fingerprint pass.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import features_v90 as fv

INGEST_LIBS = [
    "enveda-180",
    "pluskal_ms2",
    "riken",
    "gnps",
    "massbank",
    "mona",
    "spectraverse",
    "msdial",
    "drug_plus",
    "enveda-np-examples",
    "masaryk",
    "ext_massbank",
    "ext_gnps_mpx",
    "ext_gnps_np",
]
LIB_TO_ID = {name: i for i, name in enumerate(INGEST_LIBS)}

# Source IDs stored in spectra.parquet
SRC_TRAIN = 0
SRC_MASSBANK = 1
SRC_GNPS_MPX = 2
SRC_GNPS_NP = 3

# Non-ESI / GC-EI / low-compat instruments to drop from MassBank MS2
_MB_DROP_INSTR_SUBSTRS = ("ei-b", "gc-ei", "ci-b", "fd-b", "fab-", "gc-fi", "gc-apci")


def _find_input_file(input_root: Path, mount_substr: str, filename: str) -> Path | None:
    hits = [
        p
        for p in input_root.rglob(filename)
        if mount_substr.lower() in str(p).lower()
    ]
    if not hits:
        return None
    hits.sort(key=lambda p: len(p.parts))
    return hits[0]


def _peak_signature(precursor: float, mzs: Any, intensities: Any) -> str | None:
    m = np.asarray(mzs, dtype="<f8")
    it = np.asarray(intensities, dtype="<f8")
    if (
        not math.isfinite(precursor)
        or precursor <= 0
        or m.ndim != 1
        or m.shape != it.shape
        or len(m) < 3
        or not np.isfinite(m).all()
        or not np.isfinite(it).all()
    ):
        return None
    h = hashlib.sha256(np.asarray(precursor, dtype="<f8").tobytes())
    h.update(m.tobytes())
    h.update(it.tobytes())
    return h.hexdigest()


def _bind_e180_panel_smiles(compact_path: Path, panel_query_path: Path) -> set[str]:
    qdf = pd.read_parquet(
        panel_query_path,
        columns=["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    )
    wanted: set[str] = set()
    for prec, mz, it in zip(
        qdf["precursor_mz"].tolist(),
        qdf["ms2_mzs"].tolist(),
        qdf["ms2_normalized_intensities"].tolist(),
    ):
        sig = _peak_signature(float(prec), mz, it)
        if sig is not None:
            wanted.add(sig)
    cdf = pd.read_parquet(compact_path, columns=["precursor_mz", "mzs", "intensities", "smiles"])
    matched: set[str] = set()
    for prec, mz, it, smi in zip(
        cdf["precursor_mz"].tolist(),
        cdf["mzs"].tolist(),
        cdf["intensities"].tolist(),
        cdf["smiles"].tolist(),
    ):
        sig = _peak_signature(float(prec), mz, it)
        if sig in wanted and smi:
            matched.add(str(smi))
    return matched


def _exclude_smiles_to_keys_and_cores(smiles_set: set[str]) -> tuple[set[str], set[str]]:
    rk = fv._init_rdkit()
    Chem = rk["Chem"]
    taut = rk["taut"]
    keys: set[str] = set()
    cores: set[str] = set()
    for smi in smiles_set:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        raw_k = Chem.MolToInchiKey(mol)[:14]
        if raw_k:
            keys.add(raw_k)
        cores.update(fv.generic_core_hashes(mol))
        can = taut.Canonicalize(mol)
        can_k = Chem.MolToInchiKey(can)[:14]
        if can_k:
            keys.add(can_k)
        cores.update(fv.generic_core_hashes(can))
    return keys, cores


def collect_exclusions(input_root: Path) -> tuple[set[str], set[str], dict[str, Any]]:
    """Build exact zero-leak exclusion sets across all 7 panels (InChIKey14 + generic Murcko SHA256)."""
    denied_keys: set[str] = set()
    denied_cores: set[str] = set()
    audit: dict[str, Any] = {}

    compact = _find_input_file(input_root, "casmi26-e180-not-in-train", "e180_not_in_train.parquet")
    assert compact is not None, "Missing casmi26-e180-not-in-train mount for zero-leak exclusion"
    cdf = pd.read_parquet(compact, columns=["ik14", "smiles", "adduct"])
    all_e180_ik14 = {str(x)[:14] for x in cdf["ik14"].dropna().tolist() if len(str(x)) >= 14}
    denied_keys.update(all_e180_ik14)
    e180_all_k, _ = _exclude_smiles_to_keys_and_cores(set(cdf["smiles"].dropna().astype(str).tolist()))
    denied_keys.update(e180_all_k)
    audit["e180_not_in_train_all_keys"] = len(all_e180_ik14 | e180_all_k)

    e121_q = _find_input_file(input_root, "e180121-v80-source-held", "effective_query_spectra.parquet")
    e96_q = _find_input_file(input_root, "e18096-v80-source-held", "effective_query_spectra.parquet")
    if e121_q is not None and e96_q is not None:
        s121 = _bind_e180_panel_smiles(compact, e121_q)
        k121, c121 = _exclude_smiles_to_keys_and_cores(s121)
        denied_keys.update(k121)
        denied_cores.update(c121)
        audit["e180121"] = {"matched_smiles": len(s121), "keys": len(k121), "cores": len(c121)}

        s96 = _bind_e180_panel_smiles(compact, e96_q)
        k96, c96 = _exclude_smiles_to_keys_and_cores(s96)
        denied_keys.update(k96)
        denied_cores.update(c96)
        audit["e18096"] = {"matched_smiles": len(s96), "keys": len(k96), "cores": len(c96)}
    else:
        # Conservative superset fallback: exclude ALL e180_not_in_train cores (covers E180121 + E18096 + E18057!)
        k_sup, c_sup = _exclude_smiles_to_keys_and_cores(set(cdf["smiles"].dropna().astype(str).tolist()))
        denied_keys.update(k_sup)
        denied_cores.update(c_sup)
        audit["e180_all_superset_cores"] = {"keys": len(k_sup), "cores": len(c_sup)}

    non_h_smis = set(cdf.loc[cdf["adduct"] != "[M+H]+", "smiles"].dropna().astype(str).tolist())
    k57_sup, _ = _exclude_smiles_to_keys_and_cores(non_h_smis)
    denied_keys.update(k57_sup)
    audit["e18057_nonprotonated_superset"] = {"smiles": len(non_h_smis), "keys": len(k57_sup)}

    nh_labels = _find_input_file(input_root, "native-head-training-roster-labels", "native_head_training_labels.json")
    assert nh_labels is not None, "Missing native-head-training-roster-labels mount"
    nh_rows = json.loads(nh_labels.read_bytes())
    pluskal_smis = {str(r["truth_smiles"]) for r in nh_rows if r.get("source") == "pluskal_ms2"}
    k_pk, c_pk = _exclude_smiles_to_keys_and_cores(pluskal_smis)
    denied_keys.update(k_pk)
    denied_cores.update(c_pk)
    audit["pluskal64"] = {"cases": len(pluskal_smis), "keys": len(k_pk), "cores": len(c_pk)}

    rk_roster = _find_input_file(input_root, "riken-pc-guard-identity-audit", "riken_pc_guard_roster.json")
    assert rk_roster is not None, "Missing riken-pc-guard-identity-audit mount"
    rk_obj = json.loads(rk_roster.read_bytes())
    rk_cores = {str(v["scaffold_sha256"]) for v in rk_obj["roster"].values() if v.get("scaffold_sha256")}
    denied_cores.update(rk_cores)
    audit["riken80"] = {"cases": int(rk_obj.get("cases", len(rk_cores))), "cores": len(rk_cores)}

    mb_labels = _find_input_file(input_root, "external-massbank-202611", "labels.parquet")
    assert mb_labels is not None, "Missing external-massbank-202611 mount"
    mb_df = pd.read_parquet(mb_labels, columns=["truth_smiles"])
    mb_smis = set(mb_df["truth_smiles"].dropna().astype(str).tolist())
    k_mb, c_mb = _exclude_smiles_to_keys_and_cores(mb_smis)
    denied_keys.update(k_mb)
    denied_cores.update(c_mb)
    audit["mb110"] = {"cases": len(mb_smis), "keys": len(k_mb), "cores": len(c_mb)}

    bema_labels = _find_input_file(input_root, "bioextract-ma200-labels", "labels.parquet")
    assert bema_labels is not None, "Missing bioextract-ma200-labels mount"
    bema_df = pd.read_parquet(bema_labels, columns=["truth_smiles", "canonical_ik14", "raw_ik14"])
    bema_smis = set(bema_df["truth_smiles"].dropna().astype(str).tolist())
    k_bm, c_bm = _exclude_smiles_to_keys_and_cores(bema_smis)
    k_bm |= {str(x)[:14] for x in bema_df["canonical_ik14"].dropna().tolist() if len(str(x)) >= 14}
    k_bm |= {str(x)[:14] for x in bema_df["raw_ik14"].dropna().tolist() if len(str(x)) >= 14}
    denied_keys.update(k_bm)
    denied_cores.update(c_bm)
    audit["bioextract_ma200"] = {"cases": len(bema_smis), "keys": len(k_bm), "cores": len(c_bm)}

    audit["total_denied_keys"] = len(denied_keys)
    audit["total_denied_cores"] = len(denied_cores)
    return denied_keys, denied_cores, audit


def _worker_featurize_chunk(smiles_list: list[str]) -> list[tuple[str, dict[str, Any] | None]]:
    out = []
    for s in smiles_list:
        try:
            d = fv.structure_v90(s, need_scaffolds=True, max_heavy_atoms=128)
            out.append((s, d))
        except Exception:
            out.append((s, None))
    return out


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _load_clean_massbank_df(input_root: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    mb_path = _find_input_file(input_root, "massbankharmonized", "spectra.parquet")
    assert mb_path is not None, "Missing casmi-2026-spectral-library-massbankharmonized/spectra.parquet"
    df = pd.read_parquet(
        mb_path,
        columns=[
            "source",
            "smiles",
            "precursor_mz",
            "adduct",
            "ion_mode",
            "ms_type",
            "instrument_type",
            "collision_energy",
            "mzs",
            "intensities",
            "is_casmi_subset",
        ],
    )
    stats = {"raw_rows": int(len(df))}
    is_ms2 = df["ms_type"].fillna("").astype(str).str.upper() == "MS2"
    stats["dropped_non_ms2"] = int((~is_ms2).sum())
    is_casmi = df["is_casmi_subset"].fillna(False).astype(bool)
    stats["dropped_casmi_subset"] = int(is_casmi.sum())
    is_nist = df["source"].fillna("").astype(str).str.lower().str.contains("nist", na=False)
    stats["dropped_nist"] = int(is_nist.sum())
    ins_low = df["instrument_type"].fillna("").astype(str).str.lower()
    is_gc_ei = ins_low.apply(lambda s: any(bad in s for bad in _MB_DROP_INSTR_SUBSTRS))
    stats["dropped_gc_ei_non_esi"] = int((is_ms2 & is_gc_ei).sum())
    prec_ok = pd.to_numeric(df["precursor_mz"], errors="coerce")
    prec_ok = prec_ok.notna() & np.isfinite(prec_ok) & (prec_ok > 0.0)
    smi_ok = df["smiles"].notna() & (df["smiles"].astype(str).str.len() > 0)

    keep = is_ms2 & (~is_casmi) & (~is_nist) & (~is_gc_ei) & prec_ok & smi_ok
    clean = df.loc[keep].reset_index(drop=True)
    stats["clean_ms2_rows"] = int(len(clean))
    return clean, stats


def _load_clean_gnps_meta(input_root: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, int]]:
    g_meta_p = _find_input_file(input_root, "extlib-gnps-full", "ext_meta.parquet")
    g_mz_p = _find_input_file(input_root, "extlib-gnps-full", "ext_mz.npy")
    g_in_p = _find_input_file(input_root, "extlib-gnps-full", "ext_in.npy")
    assert g_meta_p is not None and g_mz_p is not None and g_in_p is not None, "Missing casmi26-extlib-gnps-full files"
    df = pd.read_parquet(g_meta_p)
    mz_arr = np.load(g_mz_p, mmap_mode="r")
    in_arr = np.load(g_in_p, mmap_mode="r")
    assert mz_arr.shape == in_arr.shape == (len(df), 128), f"Unexpected GNPS shape {mz_arr.shape}"

    stats = {"raw_rows": int(len(df))}
    src_low = df["source_library"].fillna("").astype(str).str.lower()
    lic_low = df["licence"].fillna("").astype(str).str.lower() if "licence" in df.columns else pd.Series("", index=df.index)
    is_nist = src_low.str.contains("nist", na=False) | lic_low.str.contains("nist", na=False)
    is_casmi = src_low.str.contains("casmi", na=False)
    stats["dropped_nist"] = int(is_nist.sum())
    stats["dropped_casmi"] = int(is_casmi.sum())

    prec = pd.to_numeric(df["precursor_mz"], errors="coerce")
    prec_ok = prec.notna() & np.isfinite(prec) & (prec > 0.0)
    smi_ok = df["normalized_smiles"].notna() & (df["normalized_smiles"].astype(str).str.len() > 0)
    keep = (~is_nist) & (~is_casmi) & prec_ok & smi_ok
    df = df.copy()
    df["orig_idx"] = np.arange(len(df), dtype=np.int64)
    df["is_mpx"] = src_low.str.contains("multiplex-synthesis", na=False)
    clean = df.loc[keep].reset_index(drop=True)
    stats["clean_rows"] = int(len(clean))
    stats["clean_multiplex_rows"] = int(clean["is_mpx"].sum())
    stats["clean_np_ref_rows"] = int((~clean["is_mpx"]).sum())
    return clean, mz_arr, in_arr, stats


def _featurize_all_unique_smiles(
    unique_smiles: list[str],
    n_workers: int,
    mol_cache_dir: Path | None,
    t0: float,
) -> tuple[dict[str, str], dict[str, dict[str, Any]], int]:
    """Parallel RDKit 2026.03.3 featurization with optional disk cache keyed by SMILES set hash."""
    cache_file: Path | None = None
    if mol_cache_dir is not None:
        mol_cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        h.update(f"v91_rdkit2026.03.3_n={len(unique_smiles)}:".encode())
        for s in unique_smiles:
            h.update(s.encode("utf-8", errors="ignore"))
            h.update(b"\n")
        cache_file = mol_cache_dir / f"mol_cache_{h.hexdigest()[:16]}.pkl"
        if cache_file.is_file():
            print(f"[prep] Loading cached RDKit molecule features from {cache_file}...", flush=True)
            with cache_file.open("rb") as f:
                cached = pickle.load(f)
            print(
                f"[prep] Cache loaded: unique_ik14={len(cached['key_to_mol']):,}, "
                f"invalid={cached['invalid_smiles']:,} ({time.time()-t0:.1f}s)",
                flush=True,
            )
            return cached["raw_smi_to_key"], cached["key_to_mol"], cached["invalid_smiles"]

    chunk_size = max(256, len(unique_smiles) // (n_workers * 16) + 1)
    chunks = [unique_smiles[i : i + chunk_size] for i in range(0, len(unique_smiles), chunk_size)]
    raw_smi_to_key: dict[str, str] = {}
    key_to_mol: dict[str, dict[str, Any]] = {}
    invalid_smiles = 0

    ctx = mp.get_context("fork")
    with ctx.Pool(n_workers) as pool:
        for done_idx, chunk_res in enumerate(pool.imap_unordered(_worker_featurize_chunk, chunks)):
            for raw_s, d in chunk_res:
                if d is None:
                    invalid_smiles += 1
                    continue
                k = d["key"]
                raw_smi_to_key[raw_s] = k
                if k not in key_to_mol:
                    d["all_raw_keys"] = {d["raw_key"]} if d["raw_key"] else set()
                    key_to_mol[k] = d
                else:
                    key_to_mol[k]["core_hashes"] |= d["core_hashes"]
                    if d["raw_key"]:
                        key_to_mol[k]["all_raw_keys"].add(d["raw_key"])
            if (done_idx + 1) % max(1, len(chunks) // 8) == 0 or (done_idx + 1) == len(chunks):
                print(
                    f"[prep] RDKit chunks {done_idx+1}/{len(chunks)} unique_ik14={len(key_to_mol):,} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    if cache_file is not None:
        tmp = cache_file.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(
                {"raw_smi_to_key": raw_smi_to_key, "key_to_mol": key_to_mol, "invalid_smiles": invalid_smiles},
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        os.replace(tmp, cache_file)
        print(f"[prep] Saved reusable RDKit molecule cache to {cache_file} ({time.time()-t0:.1f}s)", flush=True)

    return raw_smi_to_key, key_to_mol, invalid_smiles


def _coarse_peak_fingerprint(raw_pk: np.ndarray, length: int) -> bytes:
    """Quantize top-8 most intense peaks to 0.01 Da for cross-source duplicate detection."""
    mz = raw_pk[:length, 0]
    it = raw_pk[:length, 1]
    k = min(8, length)
    top_ix = np.argsort(-it, kind="stable")[:k]
    top_mz = np.sort(np.round(mz[top_ix] * 100.0).astype(np.int32))
    return top_mz.tobytes()


def prepare_v91(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    work = Path(cfg["work"])
    work.mkdir(parents=True, exist_ok=True)
    input_root = Path(cfg.get("input_root", "/kaggle/input"))
    train_path = Path(cfg["train_path"])
    assert train_path.is_file(), train_path

    include_massbank = bool(cfg.get("include_massbank", True))
    include_gnps = bool(cfg.get("include_gnps", True))
    zero_leak_exclude = bool(cfg.get("zero_leak_exclude", True))
    mol_cache_dir = Path(cfg["mol_cache_dir"]) if cfg.get("mol_cache_dir") else None

    # Step 1: Collect strict zero-leak exclusions across all 7 panels
    if zero_leak_exclude:
        denied_keys, denied_cores, excl_audit = collect_exclusions(input_root)
        print(f"[prep] exclusions collected in {time.time()-t0:.1f}s: {json.dumps(excl_audit)}", flush=True)
    else:
        denied_keys, denied_cores = set(), set()
        excl_audit = {"mode": "full_3source_open_corpus_100pct", "zero_leak_exclude": False}
        print("[prep] full 100% 3-source permitted open-corpus mode (zero NIST)", flush=True)

    # Step 2: Gather unique SMILES & provenance sets across all 3 permitted sources
    pf_train = pq.ParquetFile(train_path)
    meta_df = pd.read_parquet(train_path, columns=["normalized_smiles", "ingest_lib"])
    tr_smis = set(meta_df["normalized_smiles"].dropna().astype(str).unique().tolist())
    tr_np_smis = set(
        meta_df.loc[meta_df["ingest_lib"] != "enveda-180", "normalized_smiles"].dropna().astype(str).unique().tolist()
    )
    del meta_df
    print(f"[prep] train.parquet unique raw SMILES: {len(tr_smis):,} (NP={len(tr_np_smis):,})", flush=True)

    mb_df = None
    mb_stats: dict[str, int] = {}
    mb_smis: set[str] = set()
    if include_massbank:
        mb_df, mb_stats = _load_clean_massbank_df(input_root)
        mb_smis = set(mb_df["smiles"].dropna().astype(str).unique().tolist())
        print(f"[prep] MassBank-harmonized clean MS2: {mb_stats}, unique raw SMILES={len(mb_smis):,}", flush=True)

    gnps_df = None
    gnps_mz = gnps_in = None
    gnps_stats: dict[str, int] = {}
    gnps_mpx_smis: set[str] = set()
    gnps_np_smis: set[str] = set()
    if include_gnps:
        gnps_df, gnps_mz, gnps_in, gnps_stats = _load_clean_gnps_meta(input_root)
        gnps_mpx_smis = set(gnps_df.loc[gnps_df["is_mpx"], "normalized_smiles"].dropna().astype(str).unique().tolist())
        gnps_np_smis = set(gnps_df.loc[~gnps_df["is_mpx"], "normalized_smiles"].dropna().astype(str).unique().tolist())
        print(
            f"[prep] GNPS-full clean zero-NIST: {gnps_stats}, "
            f"unique raw SMILES mpx={len(gnps_mpx_smis):,} np_ref={len(gnps_np_smis):,}",
            flush=True,
        )

    all_unique_smis = sorted(tr_smis | mb_smis | gnps_mpx_smis | gnps_np_smis)
    print(f"[prep] Union unique raw SMILES across 3 sources: {len(all_unique_smis):,}", flush=True)

    # Step 3: Parallel RDKit 2026.03.3 canonicalization & rich feature extraction (cached across runs!)
    n_workers = min(int(cfg.get("prep_workers", os.cpu_count() or 4)), 12)
    raw_smi_to_key, key_to_mol, invalid_smiles = _featurize_all_unique_smiles(
        all_unique_smis, n_workers=n_workers, mol_cache_dir=mol_cache_dir, t0=t0
    )

    # Track per-canonical-key provenance flags
    key_in_train = {raw_smi_to_key[s] for s in tr_smis if s in raw_smi_to_key}
    key_tr_np = {raw_smi_to_key[s] for s in tr_np_smis if s in raw_smi_to_key}
    key_in_mb = {raw_smi_to_key[s] for s in mb_smis if s in raw_smi_to_key}
    key_in_gnps_mpx = {raw_smi_to_key[s] for s in gnps_mpx_smis if s in raw_smi_to_key}
    key_in_gnps_np = {raw_smi_to_key[s] for s in gnps_np_smis if s in raw_smi_to_key}
    # Natural product flag: train non-enveda180 OR MassBank MS2 OR GNPS non-multiplex reference libraries
    key_is_np = key_tr_np | key_in_mb | key_in_gnps_np

    corpus_overlap = {
        "train_canonical_keys": len(key_in_train),
        "massbank_canonical_keys": len(key_in_mb),
        "massbank_new_vs_train": len(key_in_mb - key_in_train),
        "gnps_mpx_canonical_keys": len(key_in_gnps_mpx),
        "gnps_np_ref_canonical_keys": len(key_in_gnps_np),
        "gnps_all_new_vs_train": len((key_in_gnps_mpx | key_in_gnps_np) - key_in_train),
        "union_canonical_keys": len(key_to_mol),
        "net_new_keys_over_train": len(set(key_to_mol.keys()) - key_in_train),
    }
    print(f"[prep] 3-source canonical overlap: {json.dumps(corpus_overlap)}", flush=True)

    # Step 4: Build generic Murcko scaffold connected components across ALL 3-source molecules
    all_keys = sorted(key_to_mol.keys())
    n_all = len(all_keys)
    uf = UnionFind(n_all)
    core_first_owner: dict[str, int] = {}
    for idx, k in enumerate(all_keys):
        for ch in key_to_mol[k]["core_hashes"]:
            prev = core_first_owner.get(ch)
            if prev is None:
                core_first_owner[ch] = idx
            else:
                uf.union(prev, idx)

    denied_comps: set[int] = set()
    direct_key_hits = 0
    direct_core_hits = 0
    for idx, k in enumerate(all_keys):
        d = key_to_mol[k]
        raw_ks = d.get("all_raw_keys", {d["raw_key"]})
        hit_key = (k in denied_keys) or bool(raw_ks & denied_keys)
        hit_core = bool(d["core_hashes"] & denied_cores)
        if hit_key:
            direct_key_hits += 1
        if hit_core:
            direct_core_hits += 1
        if hit_key or hit_core:
            denied_comps.add(uf.find(idx))

    kept_keys = [k for idx, k in enumerate(all_keys) if uf.find(idx) not in denied_comps]
    excluded_total = n_all - len(kept_keys)
    print(
        f"[prep] zero-leak filter: kept={len(kept_keys):,}/{n_all:,}, excluded={excluded_total:,} "
        f"(direct_key={direct_key_hits:,}, direct_core={direct_core_hits:,}, denied_comps={len(denied_comps):,})",
        flush=True,
    )

    # Step 5: Deterministic scaffold-disjoint 90% train / 10% validation split on kept components
    seed_str = str(cfg["seed"])
    comp_to_kept: dict[int, list[str]] = collections.defaultdict(list)
    for idx, k in enumerate(all_keys):
        comp = uf.find(idx)
        if comp not in denied_comps:
            comp_to_kept[comp].append(k)

    comp_list = sorted(
        comp_to_kept.keys(),
        key=lambda c: hashlib.sha256(f"{seed_str}:v91comp:{min(comp_to_kept[c])}".encode()).hexdigest(),
    )
    target_val = int(len(kept_keys) * float(cfg.get("val_fraction", 0.10)))
    val_keys: set[str] = set()
    for c in comp_list:
        if len(val_keys) >= target_val:
            break
        val_keys.update(comp_to_kept[c])

    # Build contiguous molecule arrays
    kept_keys.sort()
    key_to_mol_idx = {k: i for i, k in enumerate(kept_keys)}
    n_mol = len(kept_keys)
    m1_arr = np.empty((n_mol, fv.M1_BITS), dtype=np.uint8)
    m2_arr = np.empty((n_mol, fv.M2_BITS), dtype=np.uint8)
    m3_arr = np.empty((n_mol, fv.M3_BITS), dtype=np.uint8)
    ap_arr = np.empty((n_mol, fv.AP_BITS), dtype=np.uint8)
    rm_arr = np.empty((n_mol, fv.RD_MACCS_PACKED_BYTES), dtype=np.uint8)
    desc_arr = np.empty((n_mol, fv.DESC_DIM), dtype=np.float32)

    mol_rows = []
    for i, k in enumerate(kept_keys):
        d = key_to_mol[k]
        m1_arr[i] = d["m1"]
        m2_arr[i] = d["m2"]
        m3_arr[i] = d["m3"]
        ap_arr[i] = d["ap"]
        rm_arr[i] = d["rd_maccs"]
        desc_arr[i] = d["desc"]
        split = "validation" if k in val_keys else "train"
        mol_rows.append(
            (
                k,
                d["smiles"],
                d["formula"],
                d["mass"],
                d["primary_core"],
                split,
                bool(k in key_is_np),
                bool(k in key_in_train),
                bool(k in key_tr_np),
                bool(k in key_in_mb),
                bool(k in key_in_gnps_mpx),
                bool(k in key_in_gnps_np),
            )
        )

    np.save(work / "mol_m1.npy", m1_arr)
    np.save(work / "mol_m2.npy", m2_arr)
    np.save(work / "mol_m3.npy", m3_arr)
    np.save(work / "mol_ap.npy", ap_arr)
    np.save(work / "mol_rd_maccs.npy", rm_arr)
    np.save(work / "mol_desc.npy", desc_arr)
    del m1_arr, m2_arr, m3_arr, ap_arr, rm_arr, desc_arr, key_to_mol

    mol_df = pd.DataFrame(
        mol_rows,
        columns=[
            "key",
            "smiles",
            "formula",
            "mass",
            "primary_core",
            "split",
            "is_np",
            "in_train",
            "is_train_np",
            "in_massbank",
            "in_gnps_mpx",
            "in_gnps_np",
        ],
    )
    tr_cores = set(mol_df.loc[mol_df["split"] == "train", "primary_core"])
    va_cores = set(mol_df.loc[mol_df["split"] == "validation", "primary_core"])
    assert not (tr_cores & va_cores), f"Scaffold leak between train and val: {len(tr_cores & va_cores)}"

    raw_smi_to_idx = {s: key_to_mol_idx[k] for s, k in raw_smi_to_key.items() if k in key_to_mol_idx}

    # Step 6: Stream spectra from ALL 3 sources with cross-source deduplication
    max_peaks = int(cfg.get("max_peaks", 128))
    min_peaks = int(cfg.get("min_peaks", 3))
    reject = collections.Counter()
    seen_exact: set[bytes] = set()
    seen_cross: set[bytes] = set()
    spec_rows = []
    source_accepted = collections.Counter()

    px_file = open(work / "peaks_raw.bin", "wb")
    mx_file = open(work / "meta_v90.bin", "wb")

    def _try_add_spectrum(
        midx: int | None,
        prec: Any,
        mz: Any,
        it: Any,
        ad: Any,
        mo: Any,
        ce: Any,
        ins: Any,
        lib_id: int,
        src_id: int,
        px_buf: list,
        mx_buf: list,
    ) -> bool:
        if midx is None:
            reject[f"s{src_id}_excluded_or_invalid_mol"] += 1
            return False
        try:
            prec_f = float(prec)
        except (ValueError, TypeError):
            reject[f"s{src_id}_invalid_precursor"] += 1
            return False
        if not math.isfinite(prec_f) or prec_f <= 0.0:
            reject[f"s{src_id}_invalid_precursor"] += 1
            return False
        try:
            raw_pk, length, pstats = fv.extract_peaks_raw(mz, it, prec_f, max_peaks=max_peaks)
            if length < min_peaks:
                reject[f"s{src_id}_too_few_peaks"] += 1
                return False
            meta_v, aid, iid = fv.extract_metadata(prec_f, ad, mo, ce, ins, pstats=pstats)
            ce_bin = fv.normalize_ce_bin(ce)
        except (ValueError, TypeError, OverflowError):
            reject[f"s{src_id}_invalid_spectrum"] += 1
            return False

        # 1) Exact scan dedup
        h = hashlib.blake2b(digest_size=16)
        h.update(midx.to_bytes(4, "little"))
        h.update(raw_pk[:length].tobytes())
        h.update(meta_v[:8].tobytes())
        h.update(bytes([aid, iid]))
        dig = h.digest()
        if dig in seen_exact:
            reject[f"s{src_id}_dup_exact"] += 1
            return False
        seen_exact.add(dig)

        # 2) Cross-source dedup by (InChIKey14, adduct, instrument, CE_bin, top8_peaks_0.01Da)
        hc = hashlib.blake2b(digest_size=16)
        hc.update(midx.to_bytes(4, "little"))
        hc.update(bytes([aid, iid, ce_bin]))
        hc.update(_coarse_peak_fingerprint(raw_pk, length))
        cdig = hc.digest()
        if src_id != SRC_TRAIN and cdig in seen_cross:
            reject[f"s{src_id}_dup_cross_source"] += 1
            return False
        seen_cross.add(cdig)

        px_buf.append(raw_pk)
        mx_buf.append(meta_v)
        ad_s = str(ad).strip() if ad is not None else ""
        v80_aid = (fv.V80_ADDUCTS.index(ad_s) + 1) if ad_s in fv.V80_ADDUCTS else 0
        spec_rows.append((midx, length, aid, iid, v80_aid, lib_id, src_id, ce_bin))
        source_accepted[src_id] += 1
        return True

    train_rows_seen = 0
    try:
        # 6A. Stream competition train.parquet
        read_cols = [
            "normalized_smiles",
            "ingest_lib",
            "adduct",
            "ionization_mode",
            "instrument_type",
            "precursor_mz",
            "ms2_mzs",
            "ms2_normalized_intensities",
            "collision_energy_ev",
        ]
        for batch_i, batch in enumerate(pf_train.iter_batches(batch_size=16384, columns=read_cols)):
            smis = batch.column("normalized_smiles").to_pylist()
            libs = batch.column("ingest_lib").to_pylist()
            adds = batch.column("adduct").to_pylist()
            modes = batch.column("ionization_mode").to_pylist()
            insts = batch.column("instrument_type").to_pylist()
            precs = batch.column("precursor_mz").to_pylist()
            mzs_l = batch.column("ms2_mzs").to_pylist()
            its_l = batch.column("ms2_normalized_intensities").to_pylist()
            ces_l = batch.column("collision_energy_ev").to_pylist()
            px_buf, mx_buf = [], []
            for smi, lib, ad, mo, ins, prec, mz, it, ce in zip(
                smis, libs, adds, modes, insts, precs, mzs_l, its_l, ces_l
            ):
                train_rows_seen += 1
                midx = raw_smi_to_idx.get(str(smi)) if smi is not None else None
                lib_id = LIB_TO_ID.get(str(lib), len(INGEST_LIBS))
                _try_add_spectrum(midx, prec, mz, it, ad, mo, ce, ins, lib_id, SRC_TRAIN, px_buf, mx_buf)
            if px_buf:
                np.stack(px_buf).astype("<f4", copy=False).tofile(px_file)
                np.stack(mx_buf).astype("<f4", copy=False).tofile(mx_file)
            if (batch_i + 1) % 40 == 0:
                print(
                    f"[prep] train.parquet streamed {train_rows_seen:,} -> accepted {source_accepted[SRC_TRAIN]:,} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        # 6B. Stream MassBank-harmonized clean MS2
        if mb_df is not None and len(mb_df) > 0:
            mb_lib_id = LIB_TO_ID["ext_massbank"]
            px_buf, mx_buf = [], []
            for idx_r, row in enumerate(mb_df.itertuples(index=False)):
                midx = raw_smi_to_idx.get(str(row.smiles))
                _try_add_spectrum(
                    midx,
                    row.precursor_mz,
                    row.mzs,
                    row.intensities,
                    row.adduct,
                    row.ion_mode,
                    row.collision_energy,
                    row.instrument_type,
                    mb_lib_id,
                    SRC_MASSBANK,
                    px_buf,
                    mx_buf,
                )
                if len(px_buf) >= 16384:
                    np.stack(px_buf).astype("<f4", copy=False).tofile(px_file)
                    np.stack(mx_buf).astype("<f4", copy=False).tofile(mx_file)
                    px_buf, mx_buf = [], []
            if px_buf:
                np.stack(px_buf).astype("<f4", copy=False).tofile(px_file)
                np.stack(mx_buf).astype("<f4", copy=False).tofile(mx_file)
            print(
                f"[prep] MassBank MS2 accepted: {source_accepted[SRC_MASSBANK]:,}/{len(mb_df):,} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        # 6C. Stream GNPS-full clean zero-NIST (exact linear intensity = ext_in ** 2!)
        if gnps_df is not None and len(gnps_df) > 0:
            lib_mpx = LIB_TO_ID["ext_gnps_mpx"]
            lib_np = LIB_TO_ID["ext_gnps_np"]
            px_buf, mx_buf = [], []
            for row in gnps_df.itertuples(index=False):
                midx = raw_smi_to_idx.get(str(row.normalized_smiles))
                orig_i = int(row.orig_idx)
                is_mpx = bool(row.is_mpx)
                mz_row = np.asarray(gnps_mz[orig_i], dtype=np.float32)
                in_sqrt = np.asarray(gnps_in[orig_i], dtype=np.float32)
                # BUILD.json verified: ext_in = sqrt(intensity/max) -> square recovers linear intensity/max!
                it_lin = np.square(in_sqrt)
                _try_add_spectrum(
                    midx,
                    row.precursor_mz,
                    mz_row,
                    it_lin,
                    row.adduct,
                    row.ionization_mode,
                    None,
                    row.instrument_type,
                    lib_mpx if is_mpx else lib_np,
                    SRC_GNPS_MPX if is_mpx else SRC_GNPS_NP,
                    px_buf,
                    mx_buf,
                )
                if len(px_buf) >= 16384:
                    np.stack(px_buf).astype("<f4", copy=False).tofile(px_file)
                    np.stack(mx_buf).astype("<f4", copy=False).tofile(mx_file)
                    px_buf, mx_buf = [], []
            if px_buf:
                np.stack(px_buf).astype("<f4", copy=False).tofile(px_file)
                np.stack(mx_buf).astype("<f4", copy=False).tofile(mx_file)
            print(
                f"[prep] GNPS-full accepted: mpx={source_accepted[SRC_GNPS_MPX]:,}, "
                f"np_ref={source_accepted[SRC_GNPS_NP]:,} ({time.time()-t0:.1f}s)",
                flush=True,
            )
    finally:
        px_file.close()
        mx_file.close()

    spec_df = pd.DataFrame(
        spec_rows,
        columns=["mol_idx", "length", "adduct_id", "instrument_id", "v80_adduct_id", "lib_id", "source_id", "ce_bin"],
    )
    spec_df["mol_idx"] = spec_df["mol_idx"].astype(np.int32)
    spec_df["length"] = spec_df["length"].astype(np.int16)
    spec_df["adduct_id"] = spec_df["adduct_id"].astype(np.int16)
    spec_df["instrument_id"] = spec_df["instrument_id"].astype(np.int8)
    spec_df["v80_adduct_id"] = spec_df["v80_adduct_id"].astype(np.int8)
    spec_df["lib_id"] = spec_df["lib_id"].astype(np.int8)
    spec_df["source_id"] = spec_df["source_id"].astype(np.int8)
    spec_df["ce_bin"] = spec_df["ce_bin"].astype(np.int8)
    spec_df.to_parquet(work / "spectra.parquet", index=False)

    has_spec = np.zeros(n_mol, dtype=bool)
    has_spec[spec_df["mol_idx"].values] = True
    has_train_spec = np.zeros(n_mol, dtype=bool)
    has_train_spec[spec_df.loc[spec_df["source_id"] == SRC_TRAIN, "mol_idx"].values] = True
    has_qtof_orbi = np.zeros(n_mol, dtype=bool)
    has_qtof_orbi[spec_df.loc[spec_df["instrument_id"].isin([2, 3]), "mol_idx"].values] = True
    mol_df["has_spec"] = has_spec
    mol_df["has_train_spec"] = has_train_spec
    mol_df["has_qtof_orbi"] = has_qtof_orbi
    mol_df.to_parquet(work / "molecules.parquet", index=False)

    instr_names = {0: "unknown", 1: "timsTOF", 2: "Orbitrap", 3: "QTOF", 4: "FT", 5: "IonTrap", 6: "QQQ", 7: "other"}
    instr_dist = {
        instr_names.get(int(k), str(k)): int(v)
        for k, v in spec_df["instrument_id"].value_counts().sort_index().items()
    }
    src_names = {0: "train_parquet", 1: "massbank_ms2", 2: "gnps_multiplex", 3: "gnps_np_ref"}
    src_dist = {
        src_names.get(int(k), str(k)): int(v)
        for k, v in spec_df["source_id"].value_counts().sort_index().items()
    }

    report = {
        "status": "prepared_v91_zero_leak" if zero_leak_exclude else "prepared_v91_full_3source",
        "zero_leak_exclude": zero_leak_exclude,
        "elapsed_s": round(time.time() - t0, 2),
        "train_parquet_rows": int(train_rows_seen),
        "massbank_filter_stats": mb_stats,
        "gnps_filter_stats": gnps_stats,
        "corpus_canonical_overlap": corpus_overlap,
        "accepted_spectra_total": int(len(spec_df)),
        "accepted_spectra_by_source": src_dist,
        "accepted_spectra_by_instrument": instr_dist,
        "rejected": dict(reject),
        "invalid_unique_smiles": int(invalid_smiles),
        "unique_canonical_identities_raw": int(n_all),
        "excluded_molecules_zero_leak": int(excluded_total),
        "excluded_direct_key_hits": int(direct_key_hits),
        "excluded_direct_core_hits": int(direct_core_hits),
        "excluded_scaffold_components": int(len(denied_comps)),
        "kept_molecules_total": int(n_mol),
        "kept_molecules_with_spectra": int(has_spec.sum()),
        "kept_molecules_with_train_spectra": int(has_train_spec.sum()),
        "kept_molecules_with_qtof_orbi": int(has_qtof_orbi.sum()),
        "train_molecules_with_spectra": int(((mol_df["split"] == "train") & mol_df["has_spec"]).sum()),
        "val_molecules_with_spectra": int(((mol_df["split"] == "validation") & mol_df["has_spec"]).sum()),
        "train_np_molecules": int(((mol_df["split"] == "train") & mol_df["has_spec"] & mol_df["is_np"]).sum()),
        "val_np_molecules": int(((mol_df["split"] == "validation") & mol_df["has_spec"] & mol_df["is_np"]).sum()),
        "scaffold_disjoint_verified": True,
        "exclusions": excl_audit,
        "adduct_known_rate_v91": float((spec_df["adduct_id"] > 0).mean()),
        "adduct_known_rate_v80": float((spec_df["v80_adduct_id"] > 0).mean()),
    }
    (work / "data_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[prep] COMPLETE:", json.dumps(report, indent=2), flush=True)
    return report
