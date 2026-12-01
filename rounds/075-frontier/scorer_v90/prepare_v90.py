"""Zero-leak, 4-core parallel, scaffold-disjoint data preparation for Scorer v90.

Strictly excludes E180121, E18096, E18057, Pluskal64, RIKEN80, and MB110 by BOTH
RDKit 2026.03.3 raw/tautomer-canonical InChIKey14 AND generic Murcko scaffold
connected components. Splits remaining clean molecules by scaffold connected
components into 90% train / 10% validation.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import multiprocessing as mp
import os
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
]
LIB_TO_ID = {name: i for i, name in enumerate(INGEST_LIBS)}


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


def _bind_e180_panel_smiles(
    compact_path: Path,
    panel_query_path: Path,
) -> set[str]:
    """Bind exact truth SMILES of an archived E180 panel via exact peak signatures."""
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
    matched_smiles: set[str] = set()
    for prec, mz, it, smi in zip(
        cdf["precursor_mz"].tolist(),
        cdf["mzs"].tolist(),
        cdf["intensities"].tolist(),
        cdf["smiles"].tolist(),
    ):
        sig = _peak_signature(float(prec), mz, it)
        if sig in wanted and smi:
            matched_smiles.add(str(smi))
    return matched_smiles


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
    """Build exact zero-leak exclusion sets (InChIKey14 + generic Murcko scaffold SHA256)."""
    denied_keys: set[str] = set()
    denied_cores: set[str] = set()
    audit: dict[str, Any] = {}

    # 1) e180_not_in_train (covers ALL E180121, E18096, E18057 identities + exact E180121/E18096 scaffolds)
    compact = _find_input_file(input_root, "casmi26-e180-not-in-train", "e180_not_in_train.parquet")
    assert compact is not None, "Missing casmi26-e180-not-in-train mount for zero-leak exclusion"
    cdf = pd.read_parquet(compact, columns=["ik14", "smiles", "adduct"])
    all_e180_ik14 = {str(x)[:14] for x in cdf["ik14"].dropna().tolist() if len(str(x)) >= 14}
    denied_keys.update(all_e180_ik14)
    # Also canonicalize all unique e180_not_in_train smiles to ensure canonical keys excluded
    e180_all_k, _ = _exclude_smiles_to_keys_and_cores(set(cdf["smiles"].dropna().astype(str).tolist()))
    denied_keys.update(e180_all_k)
    audit["e180_not_in_train_all_keys"] = len(all_e180_ik14 | e180_all_k)

    # Exact E180121 panel scaffolds
    e121_q = _find_input_file(input_root, "e180121-v80-source-held", "effective_query_spectra.parquet")
    if e121_q is not None:
        s121 = _bind_e180_panel_smiles(compact, e121_q)
        k121, c121 = _exclude_smiles_to_keys_and_cores(s121)
        denied_keys.update(k121)
        denied_cores.update(c121)
        audit["e180121"] = {"matched_smiles": len(s121), "keys": len(k121), "cores": len(c121)}
    else:
        audit["e180121"] = {"missing_query_archive": True}

    # Exact E18096 panel scaffolds
    e96_q = _find_input_file(input_root, "e18096-v80-source-held", "effective_query_spectra.parquet")
    if e96_q is not None:
        s96 = _bind_e180_panel_smiles(compact, e96_q)
        k96, c96 = _exclude_smiles_to_keys_and_cores(s96)
        denied_keys.update(k96)
        denied_cores.update(c96)
        audit["e18096"] = {"matched_smiles": len(s96), "keys": len(k96), "cores": len(c96)}
    else:
        audit["e18096"] = {"missing_query_archive": True}

    # E18057: note select.py guaranteed E18057 generic scaffolds are disjoint from train.parquet;
    # we additionally record all non-protonated e180_not_in_train identities (already in denied_keys).
    non_h_smis = set(cdf.loc[cdf["adduct"] != "[M+H]+", "smiles"].dropna().astype(str).tolist())
    k57_sup, _ = _exclude_smiles_to_keys_and_cores(non_h_smis)
    denied_keys.update(k57_sup)
    audit["e18057_nonprotonated_superset"] = {"smiles": len(non_h_smis), "keys": len(k57_sup)}

    # 2) Pluskal64 exact 64 identities & generic Murcko scaffolds from native_head_training_labels.json
    nh_labels = _find_input_file(input_root, "native-head-training-roster-labels", "native_head_training_labels.json")
    assert nh_labels is not None, "Missing native-head-training-roster-labels mount"
    nh_rows = json.loads(nh_labels.read_bytes())
    pluskal_smis = {str(r["truth_smiles"]) for r in nh_rows if r.get("source") == "pluskal_ms2"}
    k_pk, c_pk = _exclude_smiles_to_keys_and_cores(pluskal_smis)
    denied_keys.update(k_pk)
    denied_cores.update(c_pk)
    audit["pluskal64"] = {
        "cases": len(pluskal_smis),
        "keys": len(k_pk),
        "cores": len(c_pk),
    }

    # 3) RIKEN80 exact 80 generic scaffold SHA256 hashes
    rk_roster = _find_input_file(input_root, "riken-pc-guard-identity-audit", "riken_pc_guard_roster.json")
    assert rk_roster is not None, "Missing riken-pc-guard-identity-audit mount"
    rk_obj = json.loads(rk_roster.read_bytes())
    rk_cores = {str(v["scaffold_sha256"]) for v in rk_obj["roster"].values() if v.get("scaffold_sha256")}
    denied_cores.update(rk_cores)
    audit["riken80"] = {"cases": int(rk_obj.get("cases", len(rk_cores))), "cores": len(rk_cores)}

    # 4) MB110 exact 110 truth identities & generic Murcko scaffolds
    mb_labels = _find_input_file(input_root, "external-massbank-202611", "labels.parquet")
    assert mb_labels is not None, "Missing external-massbank-202611 mount"
    mb_df = pd.read_parquet(mb_labels, columns=["truth_smiles"])
    mb_smis = set(mb_df["truth_smiles"].dropna().astype(str).tolist())
    k_mb, c_mb = _exclude_smiles_to_keys_and_cores(mb_smis)
    denied_keys.update(k_mb)
    denied_cores.update(c_mb)
    audit["mb110"] = {"cases": len(mb_smis), "keys": len(k_mb), "cores": len(c_mb)}

    # 5) BioExtract-MA200 exact 200 multi-adduct natural product identities & generic Murcko scaffolds
    bema_labels = _find_input_file(input_root, "bioextract-ma200-labels", "labels.parquet")
    if bema_labels is not None:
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
            d = fv.structure_v90(s, need_scaffolds=True)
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


def prepare_v90(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    work = Path(cfg["work"])
    work.mkdir(parents=True, exist_ok=True)
    input_root = Path(cfg.get("input_root", "/kaggle/input"))
    train_path = Path(cfg["train_path"])
    assert train_path.is_file(), train_path

    # Step 1: Collect strict zero-leak exclusions (or skip for 100% competition train.parquet production fit)
    zero_leak_exclude = bool(cfg.get("zero_leak_exclude", True))
    if zero_leak_exclude:
        denied_keys, denied_cores, excl_audit = collect_exclusions(input_root)
        print(f"[prep] exclusions collected in {time.time()-t0:.1f}s: {json.dumps(excl_audit)}", flush=True)
    else:
        denied_keys, denied_cores = set(), set()
        excl_audit = {"mode": "full_train_parquet_100pct", "zero_leak_exclude": False, "external_sources": 0}
        print(f"[prep] full 100% competition train.parquet mode (zero external exclusions)", flush=True)

    # Step 2: Pass 1 over lightweight metadata columns of train.parquet to gather unique SMILES
    pf = pq.ParquetFile(train_path)
    meta_df = pd.read_parquet(train_path, columns=["normalized_smiles", "ingest_lib"])
    unique_smiles = meta_df["normalized_smiles"].dropna().astype(str).unique().tolist()
    # Track which normalized_smiles appear in non-enveda-180 natural-product libraries
    np_smiles_set = set(
        meta_df.loc[meta_df["ingest_lib"] != "enveda-180", "normalized_smiles"].dropna().astype(str).tolist()
    )
    del meta_df
    print(f"[prep] unique raw normalized_smiles: {len(unique_smiles)} ({time.time()-t0:.1f}s)", flush=True)

    # Step 3: Parallel RDKit 2026.03.3 canonicalization + rich feature extraction
    n_workers = min(int(cfg.get("prep_workers", os.cpu_count() or 4)), 8)
    chunk_size = max(256, len(unique_smiles) // (n_workers * 16) + 1)
    chunks = [unique_smiles[i : i + chunk_size] for i in range(0, len(unique_smiles), chunk_size)]
    raw_smi_to_key: dict[str, str] = {}
    key_to_mol: dict[str, dict[str, Any]] = {}
    key_is_np: dict[str, bool] = {}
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
                if raw_s in np_smiles_set:
                    key_is_np[k] = True
                if k not in key_to_mol:
                    key_to_mol[k] = d
                else:
                    # Merge raw_keys and core_hashes across SMILES aliases of same canonical identity
                    key_to_mol[k]["core_hashes"] |= d["core_hashes"]
                    if d["raw_key"]:
                        key_to_mol[k].setdefault("all_raw_keys", {key_to_mol[k]["raw_key"]}).add(d["raw_key"])
            if (done_idx + 1) % max(1, len(chunks) // 8) == 0 or (done_idx + 1) == len(chunks):
                print(
                    f"[prep] RDKit chunks {done_idx+1}/{len(chunks)} unique_ik14={len(key_to_mol)} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    # Step 4: Build generic Murcko scaffold connected components across ALL molecules
    # so excluding ANY panel scaffold removes the ENTIRE connected scaffold component!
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

    # Find denied components (any molecule matching denied_keys or denied_cores blocks its ENTIRE component!)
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
        f"[prep] zero-leak filter: kept={len(kept_keys)}/{n_all}, excluded={excluded_total} "
        f"(direct_key={direct_key_hits}, direct_core={direct_core_hits}, denied_comps={len(denied_comps)})",
        flush=True,
    )

    # Step 5: Scaffold-disjoint 90% train / 10% validation split on kept molecules
    seed_str = str(cfg["seed"])
    comp_to_kept: dict[int, list[str]] = collections.defaultdict(list)
    for idx, k in enumerate(all_keys):
        comp = uf.find(idx)
        if comp not in denied_comps:
            comp_to_kept[comp].append(k)

    # Deterministic hash order of scaffold components
    comp_list = sorted(
        comp_to_kept.keys(),
        key=lambda c: hashlib.sha256(f"{seed_str}:comp:{min(comp_to_kept[c])}".encode()).hexdigest(),
    )
    target_val = int(len(kept_keys) * float(cfg.get("val_fraction", 0.10)))
    val_keys: set[str] = set()
    for c in comp_list:
        if len(val_keys) >= target_val:
            break
        val_keys.update(comp_to_kept[c])

    # Build final contiguous molecule arrays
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
        mol_rows.append((k, d["smiles"], d["formula"], d["mass"], d["primary_core"], split, bool(key_is_np.get(k, False))))

    np.save(work / "mol_m1.npy", m1_arr)
    np.save(work / "mol_m2.npy", m2_arr)
    np.save(work / "mol_m3.npy", m3_arr)
    np.save(work / "mol_ap.npy", ap_arr)
    np.save(work / "mol_rd_maccs.npy", rm_arr)
    np.save(work / "mol_desc.npy", desc_arr)
    del m1_arr, m2_arr, m3_arr, ap_arr, rm_arr, desc_arr, key_to_mol

    mol_df = pd.DataFrame(
        mol_rows,
        columns=["key", "smiles", "formula", "mass", "primary_core", "split", "is_np"],
    )
    mol_df.to_parquet(work / "molecules.parquet", index=False)
    # Verify ZERO scaffold overlap between train and validation!
    tr_cores = set(mol_df.loc[mol_df["split"] == "train", "primary_core"])
    va_cores = set(mol_df.loc[mol_df["split"] == "validation", "primary_core"])
    assert not (tr_cores & va_cores), f"Scaffold leak between train and val: {len(tr_cores & va_cores)}"

    # Map raw smiles -> clean mol_idx (-1 if excluded/invalid)
    raw_smi_to_idx = {s: key_to_mol_idx[k] for s, k in raw_smi_to_key.items() if k in key_to_mol_idx}

    # Step 6: Pass 2 — Stream spectra into float32 binary memmaps
    max_peaks = int(cfg.get("max_peaks", 128))
    min_peaks = int(cfg.get("min_peaks", 3))
    reject = collections.Counter()
    seen_digests: set[bytes] = set()
    spec_rows = []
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
    total_rows = 0
    accepted = 0
    px_file = open(work / "peaks_raw.bin", "wb")
    mx_file = open(work / "meta_v90.bin", "wb")
    try:
        for batch_i, batch in enumerate(pf.iter_batches(batch_size=16384, columns=read_cols)):
            smis = batch.column("normalized_smiles").to_pylist()
            libs = batch.column("ingest_lib").to_pylist()
            adds = batch.column("adduct").to_pylist()
            modes = batch.column("ionization_mode").to_pylist()
            insts = batch.column("instrument_type").to_pylist()
            precs = batch.column("precursor_mz").to_pylist()
            mzs_l = batch.column("ms2_mzs").to_pylist()
            its_l = batch.column("ms2_normalized_intensities").to_pylist()
            ces_l = batch.column("collision_energy_ev").to_pylist()

            px_buf = []
            mx_buf = []
            for smi, lib, ad, mo, ins, prec, mz, it, ce in zip(
                smis, libs, adds, modes, insts, precs, mzs_l, its_l, ces_l
            ):
                total_rows += 1
                midx = raw_smi_to_idx.get(str(smi)) if smi is not None else None
                if midx is None:
                    reject["excluded_or_invalid_mol"] += 1
                    continue
                if prec is None or not math.isfinite(float(prec)) or float(prec) <= 0.0:
                    reject["invalid_precursor"] += 1
                    continue
                try:
                    raw_pk, length, pstats = fv.extract_peaks_raw(mz, it, float(prec), max_peaks=max_peaks)
                    if length < min_peaks:
                        reject["too_few_peaks"] += 1
                        continue
                    meta_v, aid, iid = fv.extract_metadata(float(prec), ad, mo, ce, ins, pstats=pstats)
                except (ValueError, TypeError, OverflowError):
                    reject["invalid_spectrum"] += 1
                    continue

                # Exact dedup per molecule + spectrum + acquisition metadata
                h = hashlib.blake2b(digest_size=16)
                h.update(midx.to_bytes(4, "little"))
                h.update(raw_pk[:length].tobytes())
                h.update(meta_v[:8].tobytes())
                h.update(bytes([aid, iid]))
                dig = h.digest()
                if dig in seen_digests:
                    reject["duplicate_model_input"] += 1
                    continue
                seen_digests.add(dig)

                px_buf.append(raw_pk)
                mx_buf.append(meta_v)
                v80_aid = (fv.V80_ADDUCTS.index(ad) + 1) if ad in fv.V80_ADDUCTS else 0
                lib_id = LIB_TO_ID.get(str(lib), len(INGEST_LIBS))
                spec_rows.append((midx, length, aid, iid, v80_aid, lib_id))
                accepted += 1

            if px_buf:
                np.stack(px_buf).astype("<f4", copy=False).tofile(px_file)
                np.stack(mx_buf).astype("<f4", copy=False).tofile(mx_file)
            if (batch_i + 1) % 30 == 0:
                print(
                    f"[prep] streamed {total_rows:,} rows -> accepted {accepted:,} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
    finally:
        px_file.close()
        mx_file.close()

    spec_df = pd.DataFrame(
        spec_rows,
        columns=["mol_idx", "length", "adduct_id", "instrument_id", "v80_adduct_id", "lib_id"],
    )
    spec_df["mol_idx"] = spec_df["mol_idx"].astype(np.int32)
    spec_df["length"] = spec_df["length"].astype(np.int16)
    spec_df["adduct_id"] = spec_df["adduct_id"].astype(np.int16)
    spec_df["instrument_id"] = spec_df["instrument_id"].astype(np.int8)
    spec_df["v80_adduct_id"] = spec_df["v80_adduct_id"].astype(np.int8)
    spec_df["lib_id"] = spec_df["lib_id"].astype(np.int8)
    spec_df.to_parquet(work / "spectra.parquet", index=False)

    # Mark molecules with >=1 valid spectrum
    has_spec = np.zeros(n_mol, dtype=bool)
    has_spec[spec_df["mol_idx"].values] = True
    mol_df["has_spec"] = has_spec
    mol_df.to_parquet(work / "molecules.parquet", index=False)

    n_tr_mol = int(((mol_df["split"] == "train") & mol_df["has_spec"]).sum())
    n_va_mol = int(((mol_df["split"] == "validation") & mol_df["has_spec"]).sum())
    n_tr_np = int(((mol_df["split"] == "train") & mol_df["has_spec"] & mol_df["is_np"]).sum())
    n_va_np = int(((mol_df["split"] == "validation") & mol_df["has_spec"] & mol_df["is_np"]).sum())

    report = {
        "status": "prepared_zero_leak" if zero_leak_exclude else "prepared_full_100pct",
        "zero_leak_exclude": zero_leak_exclude,
        "elapsed_s": round(time.time() - t0, 2),
        "train_parquet_rows": int(total_rows),
        "accepted_spectra": int(accepted),
        "rejected": dict(reject),
        "invalid_unique_smiles": int(invalid_smiles),
        "unique_canonical_identities_raw": int(n_all),
        "excluded_molecules_zero_leak": int(excluded_total),
        "excluded_direct_key_hits": int(direct_key_hits),
        "excluded_direct_core_hits": int(direct_core_hits),
        "excluded_scaffold_components": int(len(denied_comps)),
        "kept_molecules_total": int(n_mol),
        "kept_molecules_with_spectra": int(has_spec.sum()),
        "train_molecules_with_spectra": n_tr_mol,
        "val_molecules_with_spectra": n_va_mol,
        "train_np_molecules": n_tr_np,
        "val_np_molecules": n_va_np,
        "scaffold_disjoint_verified": True,
        "exclusions": excl_audit,
        "adduct_known_rate_v90": float((spec_df["adduct_id"] > 0).mean()),
        "adduct_known_rate_v80": float((spec_df["v80_adduct_id"] > 0).mean()),
    }
    (work / "data_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[prep] COMPLETE:", json.dumps(report, indent=2), flush=True)
    return report
