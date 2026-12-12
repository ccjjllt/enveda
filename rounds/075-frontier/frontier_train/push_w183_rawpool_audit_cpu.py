"""Package and run Wave-183 Raw-Pool Recall Audit on Kaggle CPU (zero GPU quota)."""
from __future__ import annotations

import argparse
import base64
import json
import lzma
from hashlib import sha256
from pathlib import Path

SLUG = "enveda-075-w183-rawpool-audit"
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

AUDIT_WORKER = r'''from __future__ import annotations

import json
import os
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
_TAUT = rdMolStandardize.TautomerEnumerator()
_CANON_CACHE: dict[str, tuple[str | None, str, float]] = {}


def canonical_key_formula_mass(smiles: str | None) -> tuple[str | None, str, float]:
    if smiles is None:
        return None, "", float("nan")
    s = str(smiles).strip()
    if not s or s.lower() == "nan":
        return None, "", float("nan")
    hit = _CANON_CACHE.get(s)
    if hit is not None:
        return hit
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        res = (None, "", float("nan"))
        _CANON_CACHE[s] = res
        return res
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    ik14 = Chem.MolToInchiKey(can)[:14] or None
    formula = rdMolDescriptors.CalcMolFormula(can)
    mass = float(Descriptors.ExactMolWt(can))
    res = (ik14, formula, mass)
    _CANON_CACHE[s] = res
    return res


def fast_formula(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return rdMolDescriptors.CalcMolFormula(mol)


def find_file(suffix: str, optional: bool = False) -> Path | None:
    hits = [p for p in INPUT.rglob(Path(suffix).name) if str(p).replace("\\", "/").endswith(suffix)]
    if hits:
        return sorted(hits, key=lambda p: (len(p.parts), str(p)))[0]
    if not optional:
        raise FileNotFoundError(f"Missing {suffix} under {INPUT}")
    return None


def find_first(names: list[str], optional: bool = True) -> Path | None:
    for suf in names:
        p = find_file(suf, optional=True)
        if p is not None:
            return p
    if not optional:
        raise FileNotFoundError(f"Missing all of {names} under {INPUT}")
    return None


def audit_mass_sorted_array(
    name: str,
    masses: np.ndarray,
    keys_or_none: np.ndarray | None,
    smiles_fn,
    queries: list[dict],
    formula_filter_first: bool = True,
    max_decode_per_query: int = 200000,
) -> dict:
    t0 = time.time()
    n_total = int(len(masses))
    per_mol = {}
    for q in queries:
        mid = q["molecule_id"]
        target_m = float(q["exact_mass"])
        target_k = q["canon_key14"]
        target_f = q["molecular_formula"]

        lo10 = int(np.searchsorted(masses, target_m * (1.0 - 10e-6), side="left"))
        hi10 = int(np.searchsorted(masses, target_m * (1.0 + 10e-6), side="right"))
        lo20 = int(np.searchsorted(masses, target_m * (1.0 - 20e-6), side="left"))
        hi20 = int(np.searchsorted(masses, target_m * (1.0 + 20e-6), side="right"))

        c10 = max(0, hi10 - lo10)
        c20 = max(0, hi20 - lo20)

        direct_k10 = False
        direct_k20 = False
        if keys_or_none is not None and c20 > 0:
            raw_keys = keys_or_none[lo20:hi20]
            # Decode bytes/str safely
            if raw_keys.dtype.kind == "S":
                kb = target_k[:14].encode("ascii")
                hits20 = np.flatnonzero(raw_keys == kb)
                if hits20.size > 0:
                    direct_k20 = True
                    direct_k10 = bool(np.any((lo20 + hits20 >= lo10) & (lo20 + hits20 < hi10)))
            else:
                klist = [str(x).strip()[:14] for x in raw_keys]
                for idx_off, kv in enumerate(klist):
                    if kv == target_k:
                        direct_k20 = True
                        if lo20 + idx_off >= lo10 and lo20 + idx_off < hi10:
                            direct_k10 = True
                            break

        canon_hit10 = False
        canon_hit20 = False
        sf_10 = 0
        sf_20 = 0
        truncated = False
        if c20 > max_decode_per_query:
            truncated = True
            decode_lo, decode_hi = lo10, min(hi10, lo10 + max_decode_per_query)
        else:
            decode_lo, decode_hi = lo20, hi20

        if decode_hi > decode_lo:
            smis = smiles_fn(decode_lo, decode_hi)
            for idx_rel, smi in enumerate(smis):
                abs_idx = decode_lo + idx_rel
                if not smi:
                    continue
                if formula_filter_first:
                    f = fast_formula(smi)
                    if f != target_f:
                        continue
                ik, f2, _ = canonical_key_formula_mass(smi)
                in10 = (lo10 <= abs_idx < hi10)
                if f2 == target_f:
                    sf_20 += 1
                    if in10:
                        sf_10 += 1
                if ik == target_k:
                    canon_hit20 = True
                    if in10:
                        canon_hit10 = True

        per_mol[mid] = {
            "count_10ppm": c10,
            "count_20ppm": c20,
            "same_formula_10ppm": sf_10,
            "same_formula_20ppm": sf_20,
            "direct_key_hit_10ppm": direct_k10,
            "direct_key_hit_20ppm": direct_k20,
            "canon_key_hit_10ppm": canon_hit10 or direct_k10,
            "canon_key_hit_20ppm": canon_hit20 or direct_k20,
            "truncated_20ppm": truncated,
        }
    return {
        "name": name,
        "rows_in_store": n_total,
        "elapsed_sec": round(time.time() - t0, 2),
        "per_mol": per_mol,
    }


def main() -> None:
    t_start = time.time()
    bundle_path = find_file("eval_391_bundle.parquet")
    df = pq.read_table(bundle_path).to_pandas()

    mols: dict[str, dict] = {}
    for row in df.itertuples(index=False):
        mid = row.molecule_id
        prev = mols.get(mid)
        if prev is None:
            mols[mid] = {
                "molecule_id": mid,
                "panel": row.panel,
                "truth_smiles": row.truth_smiles,
                "canon_key14": row.canon_key14,
                "molecular_formula": row.molecular_formula,
                "exact_mass": float(row.exact_mass),
                "truth_rank_final": int(row.truth_rank_final),
            }
        else:
            assert prev["canon_key14"] == row.canon_key14
            assert prev["truth_rank_final"] == int(row.truth_rank_final)
            assert prev["panel"] == row.panel

    all_mols = list(mols.values())
    assert len(all_mols) == 391, f"Expected 391 unique molecules, got {len(all_mols)}"

    # Mandatory verification: recomputed canon_key14 == eval_391_bundle['canon_key14'] on 391/391
    mismatch = 0
    for q in all_mols:
        ik, fm, _ = canonical_key_formula_mass(q["truth_smiles"])
        if ik != q["canon_key14"]:
            mismatch += 1
            print(f"[MISMATCH] {q['panel']} {q['molecule_id']}: expected {q['canon_key14']} got {ik}")
    assert mismatch == 0, f"canon_key14 verification failed on {mismatch}/391 molecules!"
    print("[VERIFIED] canonical_key_formula_mass matches eval_391_bundle canon_key14 on 391/391 molecules.", flush=True)

    misses = [q for q in all_mols if q["truth_rank_final"] == 0]
    hits = [q for q in all_mols if q["truth_rank_final"] > 0]
    print(f"Total molecules: {len(all_mols)}, hits: {len(hits)}, misses: {len(misses)}", flush=True)

    # Stratified 20 sanity-check hits (up to 5 per panel)
    sanity_hits = []
    by_p = defaultdict(list)
    for q in sorted(hits, key=lambda x: x["molecule_id"]):
        by_p[q["panel"]].append(q)
    for p in sorted(by_p):
        sanity_hits.extend(by_p[p][:5])
    audit_subset = misses + sanity_hits

    stores_out = {}

    # 1. pool_meta.parquet (711k) - fast enough for all 391!
    pool_meta_path = find_file("casmi26-v2-pool/pool_meta.parquet")
    pmeta = pq.read_table(pool_meta_path).to_pandas()
    print(f"[pool_meta] rows={len(pmeta)} cols={list(pmeta.columns)}", flush=True)
    pmass = pmeta["mass"].to_numpy(dtype=np.float64)
    if not np.all(pmass[1:] >= pmass[:-1]):
        ord_p = np.argsort(pmass)
        pmeta = pmeta.iloc[ord_p].reset_index(drop=True)
        pmass = pmeta["mass"].to_numpy(dtype=np.float64)
    pkeys = pmeta["key"].to_numpy()
    psmis = pmeta["smiles"].to_numpy()
    stores_out["pool_meta"] = audit_mass_sorted_array(
        "pool_meta", pmass, pkeys, lambda a, b: [str(x) for x in psmis[a:b]], all_mols, formula_filter_first=True
    )
    print("[pool_meta] done in", stores_out["pool_meta"]["elapsed_sec"], "s", flush=True)

    # 2a. casmi-chebi-lmsd-structures
    bio_lmsd_mass_p = find_file("casmi-chebi-lmsd-structures/bio_mass.npy")
    bio_lmsd_parq_p = find_file("casmi-chebi-lmsd-structures/bio_structures.parquet", optional=True)
    bio_lmsd_pkl_p = find_file("casmi-chebi-lmsd-structures/bio_meta.pkl", optional=True)
    bm1 = np.load(bio_lmsd_mass_p).astype(np.float64)
    b1_smis = None
    b1_keys = None
    if bio_lmsd_parq_p is not None:
        bdf = pq.read_table(bio_lmsd_parq_p).to_pandas()
        print(f"[bio_lmsd parquet] rows={len(bdf)} cols={list(bdf.columns)}", flush=True)
        for col in ("smiles", "canonical_smiles", "mol_smiles", "normalized_smiles"):
            if col in bdf.columns and len(bdf) == len(bm1):
                b1_smis = bdf[col].to_numpy()
                break
        for col in ("key", "ik14", "canon_key14", "inchikey14"):
            if col in bdf.columns and len(bdf) == len(bm1):
                b1_keys = bdf[col].to_numpy()
                break
    if b1_smis is None and bio_lmsd_pkl_p is not None:
        with open(bio_lmsd_pkl_p, "rb") as f:
            bmeta = pickle.load(f)
        print(f"[bio_lmsd pkl] type={type(bmeta).__name__}", list(bmeta.keys())[:10] if isinstance(bmeta, dict) else len(bmeta), flush=True)
        if isinstance(bmeta, dict):
            for k in ("smiles", "smis", "canonical_smiles"):
                if k in bmeta and len(bmeta[k]) == len(bm1):
                    b1_smis = np.asarray(bmeta[k], dtype=object)
                    break
            for k in ("keys", "key", "ik14"):
                if k in bmeta and len(bmeta[k]) == len(bm1):
                    b1_keys = np.asarray(bmeta[k], dtype=object)
                    break
    if b1_smis is not None:
        if not np.all(bm1[1:] >= bm1[:-1]):
            o = np.argsort(bm1)
            bm1 = bm1[o]
            b1_smis = b1_smis[o]
            if b1_keys is not None:
                b1_keys = b1_keys[o]
        stores_out["bio_chebi_lmsd"] = audit_mass_sorted_array(
            "bio_chebi_lmsd", bm1, b1_keys, lambda a, b: [str(x) for x in b1_smis[a:b]], all_mols, formula_filter_first=True
        )
        print("[bio_chebi_lmsd] done in", stores_out["bio_chebi_lmsd"]["elapsed_sec"], "s", flush=True)

    # 2b. chebi-lipidmaps-casmi26 (secondary bio if present)
    bio2_mass_p = find_file("chebi-lipidmaps-casmi26/bio_mass.npy", optional=True)
    bio2_pkl_p = find_file("chebi-lipidmaps-casmi26/bio_meta.pkl", optional=True)
    if bio2_mass_p is not None and bio2_pkl_p is not None:
        bm2 = np.load(bio2_mass_p).astype(np.float64)
        with open(bio2_pkl_p, "rb") as f:
            bmeta2 = pickle.load(f)
        print(f"[chebi_lipidmaps] len={len(bm2)} type={type(bmeta2).__name__}", list(bmeta2.keys())[:10] if isinstance(bmeta2, dict) else len(bmeta2), flush=True)
        b2_smis, b2_keys = None, None
        if isinstance(bmeta2, dict):
            for k in ("smiles", "smis", "canonical_smiles"):
                if k in bmeta2 and len(bmeta2[k]) == len(bm2):
                    b2_smis = np.asarray(bmeta2[k], dtype=object)
            for k in ("keys", "key", "ik14"):
                if k in bmeta2 and len(bmeta2[k]) == len(bm2):
                    b2_keys = np.asarray(bmeta2[k], dtype=object)
        if b2_smis is not None:
            if not np.all(bm2[1:] >= bm2[:-1]):
                o = np.argsort(bm2)
                bm2 = bm2[o]
                b2_smis = b2_smis[o]
                if b2_keys is not None:
                    b2_keys = b2_keys[o]
            stores_out["chebi_lipidmaps"] = audit_mass_sorted_array(
                "chebi_lipidmaps", bm2, b2_keys, lambda a, b: [str(x) for x in b2_smis[a:b]], all_mols, formula_filter_first=True
            )
            print("[chebi_lipidmaps] done in", stores_out["chebi_lipidmaps"]["elapsed_sec"], "s", flush=True)

    # 3. pubchemlite
    pcl_mass_p = find_file("casmi26-pubchemlite-cc0-candidate-fingerprints/pubchemlite_mass.npy")
    pcl_pkl_p = find_file("casmi26-pubchemlite-cc0-candidate-fingerprints/pubchemlite_meta.pkl")
    pcl_mass = np.load(pcl_mass_p).astype(np.float64)
    with open(pcl_pkl_p, "rb") as f:
        pcl_meta = pickle.load(f)
    print(f"[pubchemlite] len={len(pcl_mass)} type={type(pcl_meta).__name__} keys={list(pcl_meta.keys())[:10] if isinstance(pcl_meta, dict) else (list(pcl_meta.columns)[:10] if isinstance(pcl_meta, pd.DataFrame) else '?')}", flush=True)
    pcl_smis, pcl_keys = None, None
    if isinstance(pcl_meta, dict):
        for k in ("smiles", "smis", "canonical_smiles"):
            if k in pcl_meta and pcl_meta[k] is not None and len(pcl_meta[k]) == len(pcl_mass):
                pcl_smis = np.asarray(pcl_meta[k], dtype=object)
                break
        for k in ("keys", "key", "ik14", "candidate_key"):
            if k in pcl_meta and pcl_meta[k] is not None and len(pcl_meta[k]) == len(pcl_mass):
                pcl_keys = np.asarray(pcl_meta[k], dtype=object)
                break
    elif isinstance(pcl_meta, pd.DataFrame):
        for k in ("smiles", "smis", "canonical_smiles"):
            if k in pcl_meta.columns and len(pcl_meta) == len(pcl_mass):
                pcl_smis = pcl_meta[k].to_numpy()
                break
        for k in ("keys", "key", "ik14", "candidate_key"):
            if k in pcl_meta.columns and len(pcl_meta) == len(pcl_mass):
                pcl_keys = pcl_meta[k].to_numpy()
                break
    assert pcl_smis is not None, "Could not locate SMILES inside pubchemlite_meta.pkl"
    if not np.all(pcl_mass[1:] >= pcl_mass[:-1]):
        o = np.argsort(pcl_mass)
        pcl_mass = pcl_mass[o]
        pcl_smis = pcl_smis[o]
        if pcl_keys is not None:
            pcl_keys = pcl_keys[o]
    stores_out["pubchemlite"] = audit_mass_sorted_array(
        "pubchemlite", pcl_mass, pcl_keys, lambda a, b: [str(x) for x in pcl_smis[a:b]], all_mols, formula_filter_first=True
    )
    print("[pubchemlite] done in", stores_out["pubchemlite"]["elapsed_sec"], "s", flush=True)

    # 4a. casmi26-pubchem-tier (105.87M mmap) - audit misses (86) + sanity hits (20)
    pc_mass_p = find_first(["casmi26-pubchem-tier/pc_mass.npy", "pubchem_tier__pc_mass.npy"], optional=False)
    pc_off_p = find_first(["casmi26-pubchem-tier/pc_off.npy", "pubchem_tier__pc_off.npy"], optional=False)
    pc_smis_p = find_first(["casmi26-pubchem-tier/pc_smiles.npy", "pubchem_tier__pc_smiles.npy"], optional=False)
    pc_ik14_p = find_file("pc_ik14.npy", optional=True)
    pc_mass = np.load(pc_mass_p, mmap_mode="r", allow_pickle=False)
    pc_off = np.load(pc_off_p, mmap_mode="r", allow_pickle=False)
    pc_smis_buf = np.load(pc_smis_p, mmap_mode="r", allow_pickle=False)
    pc_ik14 = np.load(pc_ik14_p, mmap_mode="r", allow_pickle=False) if pc_ik14_p is not None else None
    print(f"[pc_tier] rows={len(pc_mass)} dtype={pc_mass.dtype} off_len={len(pc_off)} off_dtype={pc_off.dtype} buf_dtype={pc_smis_buf.dtype} ik14={None if pc_ik14 is None else (pc_ik14.shape, pc_ik14.dtype)}", flush=True)
    assert len(pc_off) == len(pc_mass) + 1
    if pc_ik14 is not None and len(pc_ik14) != len(pc_mass):
        print(f"[WARN] pc_ik14 length {len(pc_ik14)} != pc_mass {len(pc_mass)}; ignoring direct ik14 for pc_tier")
        pc_ik14 = None

    def pc_smiles_slice(a: int, b: int) -> list[str]:
        offs = pc_off[a : b + 1]
        out = []
        base = int(offs[0])
        chunk = pc_smis_buf[base : int(offs[-1])].tobytes()
        for i in range(b - a):
            s0 = int(offs[i]) - base
            s1 = int(offs[i + 1]) - base
            out.append(chunk[s0:s1].decode("ascii", errors="ignore"))
        return out

    stores_out["pc_tier"] = audit_mass_sorted_array(
        "pc_tier", pc_mass, pc_ik14, pc_smiles_slice, audit_subset, formula_filter_first=True, max_decode_per_query=120000
    )
    print("[pc_tier] done in", stores_out["pc_tier"]["elapsed_sec"], "s", flush=True)

    # 4b & 4c: delta_pc_* and growth_pc_* (fast, audit all 391!)
    for tag, prefix in [("delta_pc", "delta_pc_"), ("growth_pc", "growth_pc_")]:
        mp = find_file(f"{prefix}mass.npy", optional=True)
        op = find_file(f"{prefix}off.npy", optional=True)
        sp = find_file(f"{prefix}smiles.npy", optional=True)
        kp = find_file(f"{prefix}ik14.npy", optional=True)
        if mp is not None and op is not None and sp is not None:
            dm = np.load(mp, mmap_mode="r", allow_pickle=False)
            do = np.load(op, mmap_mode="r", allow_pickle=False)
            ds = np.load(sp, mmap_mode="r", allow_pickle=False)
            dk = np.load(kp, mmap_mode="r", allow_pickle=False) if kp is not None else None
            if dk is not None and len(dk) != len(dm):
                dk = None

            def _slice_fn(a: int, b: int, off_arr=do, buf_arr=ds) -> list[str]:
                offs = off_arr[a : b + 1]
                base = int(offs[0])
                chunk = buf_arr[base : int(offs[-1])].tobytes()
                return [chunk[int(offs[i]) - base : int(offs[i + 1]) - base].decode("ascii", errors="ignore") for i in range(b - a)]

            stores_out[tag] = audit_mass_sorted_array(
                tag, dm, dk, _slice_fn, all_mols, formula_filter_first=True
            )
            print(f"[{tag}] rows={len(dm)} done in {stores_out[tag]['elapsed_sec']}s", flush=True)

    # Aggregate miss & sanity breakdown
    all_store_names = list(stores_out.keys())
    panel_miss_summary = {}
    miss_details = []
    miss_cands_10ppm = []

    for panel_name in sorted({q["panel"] for q in misses} | {"total_misses"}):
        sub = misses if panel_name == "total_misses" else [q for q in misses if q["panel"] == panel_name]
        rec = {
            "n_misses": len(sub),
            "by_store_10ppm": {s: 0 for s in all_store_names},
            "by_store_20ppm": {s: 0 for s in all_store_names},
            "any_store_10ppm": 0,
            "any_store_20ppm": 0,
            "any_non_pc_tier_10ppm": 0,
            "truly_absent_everywhere_20ppm": 0,
        }
        for q in sub:
            mid = q["molecule_id"]
            hit10_stores = []
            hit20_stores = []
            for s in all_store_names:
                st = stores_out[s]["per_mol"].get(mid)
                if st and st["canon_key_hit_10ppm"]:
                    rec["by_store_10ppm"][s] += 1
                    hit10_stores.append(s)
                if st and st["canon_key_hit_20ppm"]:
                    rec["by_store_20ppm"][s] += 1
                    hit20_stores.append(s)
            if hit10_stores:
                rec["any_store_10ppm"] += 1
            if any(s != "pc_tier" for s in hit10_stores):
                rec["any_non_pc_tier_10ppm"] += 1
            if hit20_stores:
                rec["any_store_20ppm"] += 1
            else:
                rec["truly_absent_everywhere_20ppm"] += 1
        panel_miss_summary[panel_name] = rec

    for q in misses:
        mid = q["molecule_id"]
        hit10_stores = [s for s in all_store_names if stores_out[s]["per_mol"][mid]["canon_key_hit_10ppm"]]
        hit20_stores = [s for s in all_store_names if stores_out[s]["per_mol"][mid]["canon_key_hit_20ppm"]]
        total_sf10 = sum(stores_out[s]["per_mol"][mid]["same_formula_10ppm"] for s in all_store_names)
        pc_sf10 = stores_out["pc_tier"]["per_mol"][mid]["same_formula_10ppm"] if "pc_tier" in stores_out else 0
        pc_c10 = stores_out["pc_tier"]["per_mol"][mid]["count_10ppm"] if "pc_tier" in stores_out else 0
        pool_sf10 = stores_out["pool_meta"]["per_mol"][mid]["same_formula_10ppm"] if "pool_meta" in stores_out else 0
        if hit10_stores:
            miss_cands_10ppm.append(pc_sf10 + pool_sf10)
        miss_details.append({
            "panel": q["panel"],
            "molecule_id": mid,
            "canon_key14": q["canon_key14"],
            "molecular_formula": q["molecular_formula"],
            "exact_mass": q["exact_mass"],
            "hit_stores_10ppm": hit10_stores,
            "hit_stores_20ppm": hit20_stores,
            "pool_sf_10ppm": pool_sf10,
            "pc_tier_sf_10ppm": pc_sf10,
            "pc_tier_mass_10ppm": pc_c10,
            "total_sf_10ppm_across_stores": total_sf10,
        })

    # Sanity-check hit summary across 20 known hits
    sanity_summary = {
        "n_hits": len(sanity_hits),
        "by_store_10ppm": {
            s: sum(1 for q in sanity_hits if stores_out[s]["per_mol"][q["molecule_id"]]["canon_key_hit_10ppm"])
            for s in all_store_names
        },
        "any_store_10ppm": sum(
            1 for q in sanity_hits if any(stores_out[s]["per_mol"][q["molecule_id"]]["canon_key_hit_10ppm"] for s in all_store_names)
        ),
    }

    # Recall ceiling jump per panel if all locally present misses (10ppm / 20ppm) are recovered
    panel_ceiling = {}
    for p in sorted({q["panel"] for q in all_mols}):
        pmols = [q for q in all_mols if q["panel"] == p]
        cur_hits = sum(1 for q in pmols if q["truth_rank_final"] > 0)
        add10 = sum(1 for q in pmols if q["truth_rank_final"] == 0 and any(stores_out[s]["per_mol"][q["molecule_id"]]["canon_key_hit_10ppm"] for s in all_store_names))
        add20 = sum(1 for q in pmols if q["truth_rank_final"] == 0 and any(stores_out[s]["per_mol"][q["molecule_id"]]["canon_key_hit_20ppm"] for s in all_store_names))
        n = len(pmols)
        panel_ceiling[p] = {
            "n_mols": n,
            "current_top25_hits": cur_hits,
            "current_recall": round(cur_hits / n, 5),
            "recoverable_10ppm": add10,
            "ceiling_hits_10ppm": cur_hits + add10,
            "ceiling_recall_10ppm": round((cur_hits + add10) / n, 5),
            "recoverable_20ppm": add20,
            "ceiling_hits_20ppm": cur_hits + add20,
            "ceiling_recall_20ppm": round((cur_hits + add20) / n, 5),
        }

    # Pool size distribution on recoverable misses (same-formula isomers in pool_meta + pc_tier)
    sf_dist = {}
    if miss_cands_10ppm:
        arr = np.asarray(miss_cands_10ppm, dtype=np.int64)
        sf_dist = {
            "n_recoverable": int(len(arr)),
            "median": float(np.median(arr)),
            "p75": float(np.percentile(arr, 75)),
            "p90": float(np.percentile(arr, 90)),
            "max": int(np.max(arr)),
            "le_100": int(np.sum(arr <= 100)),
            "le_150": int(np.sum(arr <= 150)),
            "le_300": int(np.sum(arr <= 300)),
        }

    # Small store full-391 recall
    small_391_summary = {}
    for s in all_store_names:
        if len(stores_out[s]["per_mol"]) == 391:
            small_391_summary[s] = {
                "hits_391_10ppm": sum(1 for q in all_mols if stores_out[s]["per_mol"][q["molecule_id"]]["canon_key_hit_10ppm"]),
                "hits_391_20ppm": sum(1 for q in all_mols if stores_out[s]["per_mol"][q["molecule_id"]]["canon_key_hit_20ppm"]),
                "elapsed_sec": stores_out[s]["elapsed_sec"],
            }

    out = {
        "date": "2026-12-12",
        "wave": "075-wave183",
        "elapsed_total_sec": round(time.time() - t_start, 2),
        "verified_canon_key14_matches": "391/391",
        "store_metadata": {
            s: {"rows_in_store": stores_out[s]["rows_in_store"], "elapsed_sec": stores_out[s]["elapsed_sec"]}
            for s in all_store_names
        },
        "sanity_20_hits": sanity_summary,
        "small_stores_all391": small_391_summary,
        "miss_breakdown_by_panel": panel_miss_summary,
        "panel_recall_ceiling": panel_ceiling,
        "recoverable_same_formula_10ppm_dist": sf_dist,
        "miss_details": miss_details,
    }
    (OUT / "w183_rawpool_audit.json").write_text(json.dumps(out, indent=2))
    print("\n=== WAVE-183 RAW POOL AUDIT SUMMARY ===")
    print("Sanity 20 hits:", json.dumps(sanity_summary))
    print("Miss breakdown:", json.dumps(panel_miss_summary, indent=2))
    print("Panel ceiling:", json.dumps(panel_ceiling, indent=2))
    print("Recoverable same-formula 10ppm dist:", json.dumps(sf_dist))
    print("Total elapsed:", out["elapsed_total_sec"], "s", flush=True)


if __name__ == "__main__":
    main()
'''

ENTRY_TEMPLATE = '''import base64, lzma, os, subprocess, sys
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working/w183_code")
WORK.mkdir(parents=True, exist_ok=True)

try:
    from rdkit import rdBase
    rk_ver = rdBase.rdkitVersion
except ImportError:
    rk_ver = None
if rk_ver != "2026.03.3":
    if os.environ.get("W183_RDKIT_RESTARTED"):
        raise RuntimeError(f"Expected RDKit 2026.03.3, got {rk_ver}")
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = next(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(whl)], check=True)
    os.environ["W183_RDKIT_RESTARTED"] = "1"
    os.execv(sys.executable, [sys.executable, __file__])

(WORK / "audit_worker.py").write_bytes(lzma.decompress(base64.b85decode(__PAYLOAD__)))
sys.path.insert(0, str(WORK))
if __name__ == "__main__":
    import audit_worker
    audit_worker.main()
'''


def build(out_dir: Path, owner: str = "zhuating", shard_kernel: str = "zhuating/enveda-075-wave170-leakfree-shards/2") -> None:
    payload = base64.b85encode(lzma.compress(AUDIT_WORKER.encode("utf-8"))).decode()
    code = ENTRY_TEMPLATE.replace("__PAYLOAD__", repr(payload))
    compile(code, SLUG, "exec")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.py").write_text(code)
    meta = {
        "id": f"{owner}/{SLUG}",
        "title": SLUG,
        "language": "python",
        "kernel_type": "script",
        "code_file": "run.py",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "docker_image": CPU_IMAGE,
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel/1",
            "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
            "dmitriigluzdov/casmi26-pubchem-popularity-prior",
        ],
        "kernel_sources": [shard_kernel],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Built:", meta["id"], sha256(code.encode()).hexdigest(), "len=", len(code))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True, dest="out_dir")
    p.add_argument("--owner", default="zhuating")
    p.add_argument("--shard-kernel", default="zhuating/enveda-075-wave170-leakfree-shards/2")
    build(**vars(p.parse_args()))
