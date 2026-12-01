"""Deep-Reservoir Scorer v90 Rescue Experiment on MB110 (Strictly Zero-Leakage Blind GPU + Detached CPU Grade).

Evaluates whether zero-leakage Scorer v90 (qingyu1232/enveda-075-scorer-v90-benchmark/1, with all MB110 & E18057
scaffolds strictly excluded from training) can rescue buried truths from the full normalized C34 deep reservoir
(355,534 candidates across 101 exact-head MB110 queries, plus all 110 stock/native-top5 slates) into Top-1/Top-5/Top-25,
with cyclic +1 wrong-spectrum negative controls and 4000-draw paired generic-Murcko scaffold 95% CIs.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
MODULES = ("features_v90.py", "model_v90.py", "inference_v90.py")

V90_REF_DEFAULT = "qingyu1232/enveda-075-scorer-v90-benchmark/1"
V90_CKPT_DEFAULT = "v90_benchmark/best_validation_model.pt"
RESERVOIR_REF = "qingyu1232/enveda-075-mb110-c34-normalized-reservoir/1"
MEASURED_REF = "qingyu1232/enveda-075-mb110-maxsim-deep-measured/1"
NATIVE_TOP5_REF = "ccjjllt/enveda-075-0511-mb110-native-top5/1"
MB110_LABELS_REF = "jiyujia/enveda-075b-external-massbank-202611/1"


BLIND_RUNNER = r'''"""Blind GPU Stage (ZERO labels mounted): Full MB110 C34 deep-reservoir scoring with zero-leakage Scorer v90."""
import base64
import csv
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
DEPTHS = (250, 500, 1000, "full")
TOP_KEEP = 60


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


# 0. Strict zero-label guard
label_hits = [str(p) for p in INPUT.rglob("*labels*.parquet")]
assert not label_hits, f"SECURITY VIOLATION: blind stage must NEVER mount labels: {label_hits}"

# 1. Install official RDKit 2026.03.3 wheel BEFORE spawning worker pool
try:
    from rdkit import rdBase
    need_install = rdBase.rdkitVersion != "2026.03.3"
except ImportError:
    need_install = True
if need_install:
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl")) or sorted(INPUT.rglob("rdkit-*.whl"))
    assert wheels, "Missing official RDKit 2026.03.3 wheel"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", f"Expected RDKit 2026.03.3, got {rdBase.rdkitVersion}"
log("RDKit verified:", rdBase.rdkitVersion)

# 2. Materialize embedded Scorer v90 modules
SRC_DIR = Path("/tmp/v90_deep_src")
SRC_DIR.mkdir(parents=True, exist_ok=True)
for fname, b64 in EMBEDDED_MODULES.items():
    (SRC_DIR / fname).write_bytes(zlib.decompress(base64.b64decode(b64)))
sys.path.insert(0, str(SRC_DIR))

import features_v90 as fv
from model_v90 import SpectrumCandidateModelV90


def find_file(mount_substr: str, filename: str) -> Path:
    hits = sorted(
        [p for p in INPUT.rglob(filename) if mount_substr.lower() in str(p).lower()],
        key=lambda p: len(p.parts),
    )
    assert hits, f"File {filename} not found under mount containing {mount_substr}"
    return hits[0]


def _worker_init():
    sys.path.insert(0, str(SRC_DIR))
    import features_v90 as _fv
    _fv._init_rdkit()


def _featurize_chunk(smiles_list):
    import features_v90 as _fv
    res = []
    for smi in smiles_list:
        try:
            d = _fv.structure_v90(str(smi), need_scaffolds=False)
            res.append((d["m1"], d["m2"], d["m3"], d["ap"], d["rd_maccs"], d["desc"]))
        except Exception:
            res.append(None)
    return res


def scans_from_measured(scan_list):
    """Convert sim_pair_evaluation_spectra.json scan records into exact Scorer v90 spectrum dicts."""
    out = []
    for s in scan_list:
        instr, adduct, unit, ce_vals = s["signature"]
        ad = str(adduct or "").strip()
        mode = "positive" if ad.endswith("+") else ("negative" if ad.endswith("-") else "")
        ce = list(ce_vals) if (str(unit).strip().lower() == "ev" and ce_vals) else None
        out.append({
            "ms2_mzs": s["peaks"][0],
            "ms2_normalized_intensities": s["peaks"][1],
            "precursor_mz": float(s["mass"]),
            "adduct": ad,
            "ionization_mode": mode,
            "collision_energy_ev": ce,
            "instrument_type": str(instr or ""),
        })
    return out


def encode_query_spectra(model, cfg, spectra, device):
    max_p = int(cfg.get("max_peaks", 128))
    min_p = int(cfg.get("min_peaks", 3))
    recs = []
    for s in spectra:
        try:
            raw_pk, length, pstats = fv.extract_peaks_raw(
                s["ms2_mzs"], s["ms2_normalized_intensities"], float(s["precursor_mz"]), max_peaks=max_p
            )
            if length < min_p:
                continue
            meta_v, aid, iid = fv.extract_metadata(
                float(s["precursor_mz"]), s["adduct"], s["ionization_mode"],
                s["collision_energy_ev"], s["instrument_type"], pstats=pstats,
            )
            recs.append((raw_pk, length, meta_v, aid, iid))
        except Exception:
            continue
    recs = recs[:64]
    if not recs:
        return None
    use_amp = device.type == "cuda"
    raw_pk = torch.from_numpy(np.stack([r[0] for r in recs])).to(device)
    lengths = torch.tensor([r[1] for r in recs], device=device, dtype=torch.long)
    meta_v = torch.from_numpy(np.stack([r[2] for r in recs])).to(device)
    aid = torch.tensor([r[3] for r in recs], device=device, dtype=torch.long)
    iid = torch.tensor([r[4] for r in recs], device=device, dtype=torch.long)
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        h_spec = model.encode_single_spectra(raw_pk, lengths, meta_v, aid, iid, augment=False)
        seg = torch.zeros(len(recs), device=device, dtype=torch.long)
        h_q = model.pool_molecule_spectra(h_spec, seg, 1)
        return model.project_spectrum_heads(h_q)


def concat_spec_out(sp_a, sp_b):
    return {k: torch.cat([sp_a[k], sp_b[k]], dim=0) for k in sp_a}


def score_feats_pair(model, sp_real, sp_wrong, feats_list, device, batch_size=512):
    """Score feats_list against both sp_real and sp_wrong in a single molecule-encoding pass."""
    n = len(feats_list)
    sc_real = np.full(n, np.nan, dtype=np.float64)
    sc_wrong = np.full(n, np.nan, dtype=np.float64)
    valid_idx = [i for i, f in enumerate(feats_list) if f is not None]
    if not valid_idx or sp_real is None:
        return sc_real, sc_wrong

    use_amp = device.type == "cuda"
    sp_both = concat_spec_out(sp_real, sp_wrong) if sp_wrong is not None else sp_real
    has_wrong = sp_wrong is not None

    with torch.inference_mode():
        for st in range(0, len(valid_idx), batch_size):
            sl_idx = valid_idx[st : st + batch_size]
            sl_f = [feats_list[i] for i in sl_idx]
            m1 = torch.from_numpy(np.stack([f[0] for f in sl_f])).to(device)
            m2 = torch.from_numpy(np.stack([f[1] for f in sl_f])).to(device)
            m3 = torch.from_numpy(np.stack([f[2] for f in sl_f])).to(device)
            ap = torch.from_numpy(np.stack([f[3] for f in sl_f])).to(device)
            rm_packed = np.stack([f[4] for f in sl_f])
            rm = torch.from_numpy(np.unpackbits(rm_packed, axis=1)[:, : fv.RD_MACCS_BITS]).to(device)
            desc = torch.from_numpy(np.stack([f[5] for f in sl_f])).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                mol_out = model.encode_molecules(m1, m2, m3, ap, rm, desc)
                sc = model.score_list(sp_both, mol_out, cand_indices=None)["total"]
            arr = sc.float().cpu().numpy().astype(np.float64)
            sc_real[sl_idx] = arr[0]
            if has_wrong:
                sc_wrong[sl_idx] = arr[1]
    return sc_real, sc_wrong


def znorm_arr(x, bad=-8.0):
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    out = np.full(len(x), bad, dtype=np.float64)
    if ok.sum() > 1:
        mu = float(x[ok].mean())
        sd = float(x[ok].std(ddof=0))
        out[ok] = (x[ok] - mu) / (sd if sd > 1e-8 else 1.0)
    elif ok.sum() == 1:
        out[ok] = 0.0
    return out


def stable_ranks_1based(vals):
    vals = np.asarray(vals, dtype=np.float64)
    safe = np.where(np.isfinite(vals), vals, -1e18)
    order = np.argsort(-safe, kind="stable")
    rks = np.empty(len(vals), dtype=np.int32)
    rks[order] = np.arange(1, len(vals) + 1, dtype=np.int32)
    return rks, order


def read_sub_csv(path: Path):
    out = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            out[str(r["molecule_id"])] = [s for s in r["smiles"].split(";") if s]
    return out


def main():
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    # Fork pure-RDKit worker pool BEFORE initializing CUDA context!
    n_workers = min(4, os.cpu_count() or 2)
    ctx = mp.get_context("fork")
    pool = ctx.Pool(processes=n_workers, initializer=_worker_init)
    try:
        _run_blind(pool, n_workers)
    finally:
        pool.close()
        pool.join()


def _run_blind(pool, n_workers):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log("Device:", device, "| CPUs:", os.cpu_count(), "| RDKit workers:", n_workers)

    # 3. Load zero-leakage Scorer v90 checkpoint
    v90_ckpt = find_file(V90_MOUNT_SUBSTR, V90_CKPT_NAME)
    v90_cfg_path = v90_ckpt.parent / "config_used.json"
    if not v90_cfg_path.is_file():
        v90_cfg_path = v90_ckpt.parent / "config.json"
    cfg = json.loads(v90_cfg_path.read_text())
    model = SpectrumCandidateModelV90(cfg).to(device)
    ck = torch.load(v90_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    ckpt_sha = hashlib.sha256(v90_ckpt.read_bytes()).hexdigest()
    log("Loaded zero-leakage Scorer v90:", v90_ckpt, "sha=", ckpt_sha[:16])

    # 4. Load MB110 measured spectra + 0.511 stock / native_top5 / library_max + C34 normalized reservoir
    meas_seal_p = find_file("mb110-maxsim-deep-measured", "sim_pair_evaluation_blind_seal.json")
    meas_seal = json.loads(meas_seal_p.read_text())
    meas_spec_p = meas_seal_p.with_name(meas_seal["output"]["file"])
    meas_data = json.loads(meas_spec_p.read_bytes())["mb110"]
    mids = sorted(meas_data.keys())
    assert len(mids) == 110, f"Expected 110 MB110 queries, got {len(mids)}"

    stock_p = find_file("0511-mb110-native-top5", "koushik_stock.csv")
    native_p = find_file("0511-mb110-native-top5", "submission.csv")
    before_vt_p = find_file("0511-mb110-native-top5", "submission_before_vt.csv")
    prov_p = find_file("0511-mb110-native-top5", "final_top5_c41_provenance.json")

    stock_map = read_sub_csv(stock_p)
    native_map = read_sub_csv(native_p)
    before_vt_map = read_sub_csv(before_vt_p)
    lib_max_map = json.loads(prov_p.read_text())["library"]
    assert set(stock_map) == set(mids) and set(native_map) == set(mids)

    res_seal_p = find_file("mb110-c34-normalized-reservoir", "mb110_c34_normalized_reservoir_seal.json")
    res_seal = json.loads(res_seal_p.read_text())
    res_pq_p = res_seal_p.with_name(res_seal["output"]["file"])
    res_table = pq.ParquetFile(res_pq_p)
    res_by_mid = {}
    for rg in range(res_table.num_row_groups):
        d = res_table.read_row_group(rg, columns=["molecule_id", "rank", "smiles", "c34_score"]).to_pydict()
        for m_i, r_i, s_i, sc_i in zip(d["molecule_id"], d["rank"], d["smiles"], d["c34_score"]):
            bucket = res_by_mid.setdefault(str(m_i), ([], [], []))
            bucket[0].append(int(r_i))
            bucket[1].append(str(s_i))
            bucket[2].append(float(sc_i))
    for mid, (rks, smis, scs) in list(res_by_mid.items()):
        if any(a >= b for a, b in zip(rks, rks[1:])):
            ord_r = sorted(range(len(rks)), key=lambda i: rks[i])
            res_by_mid[mid] = ([rks[i] for i in ord_r], [smis[i] for i in ord_r], [scs[i] for i in ord_r])
    total_res_rows = sum(len(v[1]) for v in res_by_mid.values())
    log(f"Loaded MB110 reservoir: {len(res_by_mid)}/110 queries, {total_res_rows} total candidates")

    # 5. Pre-encode all 110 real query spectra (so cyclic +1 wrong neighbor is identical across shards!)
    spec_encoded = {}
    for mid in mids:
        scans = scans_from_measured(meas_data[mid]["scans"])
        spec_encoded[mid] = encode_query_spectra(model, cfg, scans, device)
    encoded_ok = sum(v is not None for v in spec_encoded.values())
    log(f"Encoded {encoded_ok}/110 MB110 query spectra | shard={SHARD_IDX}/{NUM_SHARDS}")

    # 6. Parallel RDKit featurization + Batched Scorer v90 across FULL reservoir + stock + native_top5
    t_feat_total = 0.0
    t_gpu_total = 0.0
    total_unique_scored = 0
    per_query = {}

    my_indices = [i for i in range(len(mids)) if i % NUM_SHARDS == SHARD_IDX]
    log(f"Shard {SHARD_IDX}/{NUM_SHARDS} assigned {len(my_indices)} queries")
    batch_sz = 512 if device.type == "cuda" else 256
    for pos_i, idx in enumerate(my_indices):
        mid = mids[idx]
        wrong_mid = mids[(idx + 1) % len(mids)]
        sp_r = spec_encoded[mid]
        sp_w = spec_encoded[wrong_mid]

        r_ranks, r_smiles, r_c34 = res_by_mid.get(mid, ([], [], []))
        st_smis = stock_map[mid]
        nt_smis = native_map[mid]
        bv_smis = before_vt_map[mid]

        # Deduplicate SMILES within query before featurization
        uniq_smiles = []
        smi_to_u = {}
        for lst in (r_smiles, st_smis, nt_smis, bv_smis):
            for s in lst:
                if s not in smi_to_u:
                    smi_to_u[s] = len(uniq_smiles)
                    uniq_smiles.append(s)

        t_f0 = time.perf_counter()
        if len(uniq_smiles) >= 64:
            chunk_sz = max(32, (len(uniq_smiles) + n_workers * 4 - 1) // (n_workers * 4))
            chunks = [uniq_smiles[i : i + chunk_sz] for i in range(0, len(uniq_smiles), chunk_sz)]
            feats_list = [item for sub in pool.map(_featurize_chunk, chunks) for item in sub]
        else:
            feats_list = _featurize_chunk(uniq_smiles)
        t_feat_total += time.perf_counter() - t_f0

        t_g0 = time.perf_counter()
        u_real, u_wrong = score_feats_pair(model, sp_r, sp_w, feats_list, device, batch_size=batch_sz)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_gpu_total += time.perf_counter() - t_g0
        total_unique_scored += len(uniq_smiles)

        def lookup_scores(sl, arr):
            return [round(float(arr[smi_to_u[s]]), 5) if math.isfinite(arr[smi_to_u[s]]) else None for s in sl]

        st_real = lookup_scores(st_smis, u_real)
        st_wrong = lookup_scores(st_smis, u_wrong)
        nt_real = lookup_scores(nt_smis, u_real)
        nt_wrong = lookup_scores(nt_smis, u_wrong)

        # Build depth-wise rankings and compact kept candidate bank (NO labels!)
        n_res = len(r_smiles)
        res_real = np.array([u_real[smi_to_u[s]] for s in r_smiles], dtype=np.float64) if n_res else np.zeros(0)
        res_wrong = np.array([u_wrong[smi_to_u[s]] for s in r_smiles], dtype=np.float64) if n_res else np.zeros(0)
        res_c34_arr = np.array(r_c34, dtype=np.float64) if n_res else np.zeros(0)

        depth_orders = {}
        depth_stats = {}
        kept_res_idx = set()

        for d_spec in DEPTHS:
            d_key = str(d_spec)
            if n_res == 0:
                depth_orders[d_key] = {}
                depth_stats[d_key] = {"n": 0}
                continue
            k_lim = n_res if d_spec == "full" else min(int(d_spec), n_res)
            c34_k = res_c34_arr[:k_lim]
            vr_k = res_real[:k_lim]
            vw_k = res_wrong[:k_lim]

            zc = znorm_arr(c34_k)
            zvr = znorm_arr(vr_k)
            zvw = znorm_arr(vw_k)

            rk_c = np.arange(1, k_lim + 1, dtype=np.float64)
            rk_vr, ord_vr = stable_ranks_1based(vr_k)
            rk_vw, ord_vw = stable_ranks_1based(vw_k)

            orders_k = {
                "c34_orig": list(range(min(TOP_KEEP, k_lim))),
                "v90_real": ord_vr[:TOP_KEEP].tolist(),
                "v90_wrong": ord_vw[:TOP_KEEP].tolist(),
                "zfuse_a10_real": np.argsort(-(zc + 1.0 * zvr), kind="stable")[:TOP_KEEP].tolist(),
                "zfuse_a10_wrong": np.argsort(-(zc + 1.0 * zvw), kind="stable")[:TOP_KEEP].tolist(),
                "zfuse_a20_real": np.argsort(-(zc + 2.0 * zvr), kind="stable")[:TOP_KEEP].tolist(),
                "zfuse_a20_wrong": np.argsort(-(zc + 2.0 * zvw), kind="stable")[:TOP_KEEP].tolist(),
                "rrf_c34_v90_real": np.argsort(-(1.0 / (15.0 + rk_c) + 1.5 / (15.0 + rk_vr)), kind="stable")[:TOP_KEEP].tolist(),
                "rrf_c34_v90_wrong": np.argsort(-(1.0 / (15.0 + rk_c) + 1.5 / (15.0 + rk_vw)), kind="stable")[:TOP_KEEP].tolist(),
            }
            for lst in orders_k.values():
                kept_res_idx.update(lst)
            depth_orders[d_key] = orders_k
            ok_vr = np.isfinite(vr_k)
            ok_vw = np.isfinite(vw_k)
            depth_stats[d_key] = {
                "n": int(k_lim),
                "v90_real_mean": round(float(vr_k[ok_vr].mean()), 5) if ok_vr.any() else None,
                "v90_real_std": round(float(vr_k[ok_vr].std(ddof=0)), 5) if ok_vr.sum() > 1 else None,
                "v90_wrong_mean": round(float(vw_k[ok_vw].mean()), 5) if ok_vw.any() else None,
                "v90_wrong_std": round(float(vw_k[ok_vw].std(ddof=0)), 5) if ok_vw.sum() > 1 else None,
            }

        kept_records = {}
        for i_r in sorted(kept_res_idx):
            kept_records[str(i_r)] = [
                r_smiles[i_r],
                int(r_ranks[i_r]),
                round(float(r_c34[i_r]), 5),
                round(float(res_real[i_r]), 5) if math.isfinite(res_real[i_r]) else None,
                round(float(res_wrong[i_r]), 5) if math.isfinite(res_wrong[i_r]) else None,
            ]

        per_query[mid] = {
            "wrong_mid": wrong_mid,
            "pool_size": int(n_res),
            "library_max": float(lib_max_map[mid]) if lib_max_map.get(mid) is not None else None,
            "protected_0825": bool(meas_data[mid]["protected"]),
            "stock": st_smis,
            "stock_v90_real": st_real,
            "stock_v90_wrong": st_wrong,
            "native_top5": nt_smis,
            "native_v90_real": nt_real,
            "native_v90_wrong": nt_wrong,
            "before_vt": bv_smis,
            "depth_stats": depth_stats,
            "depth_orders": depth_orders,
            "kept_candidates": kept_records,
        }

        if (pos_i + 1) % 5 == 0 or (pos_i + 1) == len(my_indices):
            log(
                f"Shard {SHARD_IDX}/{NUM_SHARDS} scored {pos_i+1}/{len(my_indices)} queries "
                f"| uniq_cands={total_unique_scored} | feat={t_feat_total:.1f}s | fwd={t_gpu_total:.1f}s "
                f"| fwd_rate={total_unique_scored/max(t_gpu_total,1e-6):.0f} cands/s"
            )

    out_name = f"mb110_v90_deep_c34_blind_s{SHARD_IDX}of{NUM_SHARDS}.json.gz" if NUM_SHARDS > 1 else "mb110_v90_deep_c34_blind.json.gz"
    payload = {
        "status": "COMPLETE_BLIND",
        "labels_mounted": False,
        "competition_submission": False,
        "shard_idx": SHARD_IDX,
        "num_shards": NUM_SHARDS,
        "rdkit_metric": rdBase.rdkitVersion,
        "v90_ref": V90_REF,
        "v90_ckpt_name": V90_CKPT_NAME,
        "v90_ckpt_sha256": ckpt_sha,
        "reservoir_ref": RESERVOIR_REF,
        "reservoir_seal_sha256": hashlib.sha256(res_seal_p.read_bytes()).hexdigest(),
        "measured_ref": MEASURED_REF,
        "measured_seal_sha256": hashlib.sha256(meas_seal_p.read_bytes()).hexdigest(),
        "native_top5_ref": NATIVE_TOP5_REF,
        "stock_sha256": hashlib.sha256(stock_p.read_bytes()).hexdigest(),
        "native_top5_sha256": hashlib.sha256(native_p.read_bytes()).hexdigest(),
        "timing": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "max_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.type == "cuda" else 0.0,
            "total_unique_scored": int(total_unique_scored),
            "total_reservoir_rows": int(total_res_rows),
            "featurize_seconds": round(t_feat_total, 2),
            "forward_seconds": round(t_gpu_total, 2),
            "forward_cands_per_sec": round(total_unique_scored / max(t_gpu_total, 1e-6), 1),
            "total_elapsed_seconds": round(time.time() - T0, 2),
        },
        "queries": per_query,
    }
    out_gz = OUT / out_name
    with gzip.open(out_gz, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"), allow_nan=False)

    seal = {
        "status": "COMPLETE",
        "labels_mounted": False,
        "competition_submission": False,
        "shard_idx": SHARD_IDX,
        "num_shards": NUM_SHARDS,
        "rdkit_metric": rdBase.rdkitVersion,
        "cases": len(per_query),
        "cases_with_reservoir": sum(1 for v in per_query.values() if v["pool_size"] > 0),
        "timing": payload["timing"],
        "v90_ckpt_sha256": ckpt_sha,
        "output_file": out_name,
        "output_bytes": out_gz.stat().st_size,
        "output_sha256": hashlib.sha256(out_gz.read_bytes()).hexdigest(),
    }
    (OUT / "mb110_v90_deep_c34_seal.json").write_text(json.dumps(seal, indent=2) + "\n")
    log("BLIND SEAL:", json.dumps(seal, indent=2))


if __name__ == "__main__":
    main()
'''


GRADE_RUNNER = r'''"""Detached Independent CPU Grading (RDKit 2026.03.3, 4000-draw generic-Murcko scaffold 95% CI)."""
import gzip
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
MB110_LABELS_SHA = "47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419"


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


# 1. Install official RDKit 2026.03.3
try:
    from rdkit import rdBase
    need_install = rdBase.rdkitVersion != "2026.03.3"
except ImportError:
    need_install = True
if need_install:
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl")) or sorted(INPUT.rglob("rdkit-*.whl"))
    assert wheels, "Missing RDKit 2026.03.3 wheel"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
_ID_CACHE = {}


def official_id(smi: str):
    s = str(smi)
    if s in _ID_CACHE:
        return _ID_CACHE[s]
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        _ID_CACHE[s] = None
        return None
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    ik14 = Chem.MolToInchiKey(can)[:14]
    if len(ik14) != 14:
        _ID_CACHE[s] = None
        return None
    heavy = {}
    for a in can.GetAtoms():
        sym = a.GetSymbol()
        if sym != "H":
            heavy[sym] = heavy.get(sym, 0) + 1
    out = (ik14, tuple(sorted(heavy.items())))
    _ID_CACHE[s] = out
    return out


def generic_scaffold(smi: str) -> str:
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return f"INVALID:{smi}"
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    sc = MurckoScaffold.GetScaffoldForMol(can)
    if not sc.GetNumAtoms():
        return f"ACYCLIC:{Chem.MolToInchiKey(can)[:14]}"
    return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc), isomericSmiles=False)


def rr25(rk: int) -> float:
    return 1.0 / rk if 0 < rk <= 25 else 0.0


def rank_in_smiles(smiles_list, truth_id) -> int:
    seen = set()
    pos = 0
    for s in smiles_list:
        cid = official_id(s)
        if cid is None or cid in seen:
            continue
        seen.add(cid)
        pos += 1
        if cid == truth_id:
            return pos
    return 0


def eval_col(rows, col):
    n = len(rows)
    if not n:
        return {"n": 0}
    rks = [r[col] for r in rows]
    return {
        "n": n,
        "mrr25": round(float(sum(rr25(r) for r in rks) / n), 6),
        "top1": int(sum(r == 1 for r in rks)),
        "top5": int(sum(0 < r <= 5 for r in rks)),
        "top25": int(sum(0 < r <= 25 for r in rks)),
        "top50": int(sum(0 < r <= 50 for r in rks)),
    }


def paired_scaffold_ci(rows, col_a, col_b, seed=20261201, n_boot=4000):
    if not rows:
        return {"n": 0}
    by_scaf = defaultdict(list)
    for r in rows:
        by_scaf[r["scaffold"]].append(rr25(r[col_a]) - rr25(r[col_b]))
    scafs = sorted(by_scaf.keys())
    deltas = [rr25(r[col_a]) - rr25(r[col_b]) for r in rows]
    sums = np.array([sum(by_scaf[s]) for s in scafs], dtype=np.float64)
    cnts = np.array([len(by_scaf[s]) for s in scafs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scafs), size=(n_boot, len(scafs)))
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975]).tolist()
    return {
        "n": len(rows),
        "unique_scaffolds": len(scafs),
        "delta_mrr25": round(float(sum(deltas) / len(rows)), 6),
        "ci95_scaffold": [round(float(lo), 6), round(float(hi), 6)],
        "improved": int(sum(d > 1e-12 for d in deltas)),
        "worsened": int(sum(d < -1e-12 for d in deltas)),
        "top1_delta": int(sum(r[col_a] == 1 for r in rows) - sum(r[col_b] == 1 for r in rows)),
        "top5_delta": int(sum(0 < r[col_a] <= 5 for r in rows) - sum(0 < r[col_b] <= 5 for r in rows)),
        "top25_delta": int(sum(0 < r[col_a] <= 25 for r in rows) - sum(0 < r[col_b] <= 25 for r in rows)),
    }


def dedup_take25(smiles_list):
    out, seen = [], set()
    for s in smiles_list:
        cid = official_id(s)
        if cid is not None and cid not in seen:
            seen.add(cid)
            out.append(s)
            if len(out) >= 25:
                break
    return out


def head_rerank_rrf(base_list, base_scores, weight=0.45, offset=3.0, keep_rank1=False):
    n = len(base_list)
    if n < 2:
        return list(base_list)
    vals = np.array([s if s is not None and math.isfinite(s) else -1e18 for s in base_scores], dtype=np.float64)
    ord_v = np.argsort(-vals, kind="stable")
    rks = np.empty(n, dtype=np.float64)
    rks[ord_v] = np.arange(1, n + 1, dtype=np.float64)
    comb = 1.0 / (offset + np.arange(1, n + 1, dtype=np.float64)) + weight / (offset + rks)
    order = np.argsort(-comb, kind="stable").tolist()
    if keep_rank1:
        order = [0] + [i for i in order if i != 0]
    return [base_list[i] for i in order[:25]]


def build_stock_plus_deep(
    base_list,
    base_v90_scores,
    deep_ranked_pairs,  # list of (smiles, v90_score) in ranked order
    mode: str,
    param: float = 0.0,
):
    """Build Top-25 list combining base_list (stock or native_top5) with deep-reservoir v90 candidates."""
    base_ids = [official_id(s) for s in base_list]
    base_id_set = {cid for cid in base_ids if cid is not None}
    # Deep candidates strictly unseen in base_list
    unseen_deep = []
    seen_d = set()
    for smi, sc in deep_ranked_pairs:
        cid = official_id(smi)
        if cid is None or cid in base_id_set or cid in seen_d:
            continue
        seen_d.add(cid)
        unseen_deep.append((smi, sc))

    if mode == "inject_tail":
        # Keep base[:keep_k], fill remainder from unseen_deep then base[keep_k:]
        keep_k = int(param)
        head = list(base_list[:keep_k])
        ins = [smi for smi, _ in unseen_deep[: max(0, 25 - keep_k)]]
        return dedup_take25(head + ins + list(base_list[keep_k:]))

    if mode == "inject_at_pos":
        # Keep base[:keep_k], insert n_ins unseen deep candidates right after keep_k, push remaining base down
        keep_k, n_ins = int(param // 100), int(param % 100)
        head = list(base_list[:keep_k])
        ins = [smi for smi, _ in unseen_deep[:n_ins]]
        return dedup_take25(head + ins + list(base_list[keep_k:]))

    if mode == "rrf_union":
        # RRF over union of base_list (rank 1..25) and deep_ranked_pairs (rank 1..60)
        w_deep = float(param)
        scores, rep, ord_i = {}, {}, {}
        for r_i, s in enumerate(base_list, 1):
            cid = official_id(s)
            if cid is not None and cid not in scores:
                scores[cid] = 1.0 / (6.0 + r_i)
                rep[cid] = s
                ord_i[cid] = r_i
        for r_i, (s, _) in enumerate(deep_ranked_pairs[:60], 1):
            cid = official_id(s)
            if cid is not None:
                scores[cid] = scores.get(cid, 0.0) + w_deep / (6.0 + r_i)
                if cid not in rep:
                    rep[cid] = s
                    ord_i[cid] = 1000 + r_i
        ranked = sorted(scores.keys(), key=lambda c: (-scores[c], ord_i[c]))
        return [rep[c] for c in ranked[:25]]

    if mode == "rrf_union_keep1":
        merged = build_stock_plus_deep(base_list, base_v90_scores, deep_ranked_pairs, "rrf_union", param)
        return dedup_take25([base_list[0]] + merged)

    if mode == "score_margin_merge":
        # Calibrated neural score comparison: insert unseen deep cand before base[i] if v90(deep) > v90(base[i]) + margin!
        margin = float(param)
        base_sc = [s if (s is not None and math.isfinite(s)) else -1e9 for s in base_v90_scores]
        out = []
        i = 0
        j = 0
        while len(out) < 25 and (i < len(base_list) or j < len(unseen_deep)):
            if j < len(unseen_deep) and unseen_deep[j][1] is not None and math.isfinite(unseen_deep[j][1]):
                if i >= len(base_list) or unseen_deep[j][1] > base_sc[i] + margin:
                    out.append(unseen_deep[j][0])
                    j += 1
                    continue
            if i < len(base_list):
                out.append(base_list[i])
                i += 1
            else:
                break
        return dedup_take25(out + list(base_list))

    if mode == "score_margin_keep_head":
        # Protect base[:keep_k], apply calibrated score-margin merge from slot keep_k+1 onward
        keep_k = int(param // 100)
        margin = float((param % 100) - 50) / 10.0  # encoded e.g. keep2 + margin 0.5 -> 255
        base_sc = [s if (s is not None and math.isfinite(s)) else -1e9 for s in base_v90_scores]
        out = list(base_list[:keep_k])
        i = keep_k
        j = 0
        while len(out) < 25 and (i < len(base_list) or j < len(unseen_deep)):
            if j < len(unseen_deep) and unseen_deep[j][1] is not None and math.isfinite(unseen_deep[j][1]):
                if i >= len(base_list) or unseen_deep[j][1] > base_sc[i] + margin:
                    out.append(unseen_deep[j][0])
                    j += 1
                    continue
            if i < len(base_list):
                out.append(base_list[i])
                i += 1
            else:
                break
        return dedup_take25(out + list(base_list))

    if mode == "pure_v90_union":
        # Rank union(base_list, deep_ranked_pairs[:60]) purely by Scorer v90 score!
        sc_map, rep, tie = {}, {}, {}
        for r_i, (s, sc) in enumerate(zip(base_list, base_v90_scores), 1):
            cid = official_id(s)
            v = float(sc) if (sc is not None and math.isfinite(sc)) else -1e9
            if cid is not None and (cid not in sc_map or v > sc_map[cid]):
                sc_map[cid] = v
                rep[cid] = s
                tie[cid] = r_i
        for r_i, (s, sc) in enumerate(deep_ranked_pairs[:60], 1):
            cid = official_id(s)
            v = float(sc) if (sc is not None and math.isfinite(sc)) else -1e9
            if cid is not None and (cid not in sc_map or v > sc_map[cid]):
                sc_map[cid] = v
                rep[cid] = s
                tie[cid] = 1000 + r_i
        ranked = sorted(sc_map.keys(), key=lambda c: (-sc_map[c], tie[c]))
        return [rep[c] for c in ranked[:25]]

    raise ValueError(f"Unknown mode: {mode}")


def main():
    blind_gzs = sorted(INPUT.rglob("mb110_v90_deep_c34_blind*.json.gz"))
    assert blind_gzs, "No blind output json.gz found!"
    blind_shas = {}
    merged_queries = {}
    blind_timings = []
    blind_meta = None
    for p_gz in blind_gzs:
        sh = hashlib.sha256(p_gz.read_bytes()).hexdigest()
        blind_shas[p_gz.name] = sh
        obj = json.loads(gzip.decompress(p_gz.read_bytes()).decode("utf-8"))
        assert obj["labels_mounted"] is False and obj["status"] == "COMPLETE_BLIND"
        if blind_meta is None:
            blind_meta = obj
        else:
            assert obj["v90_ckpt_sha256"] == blind_meta["v90_ckpt_sha256"], "Shard checkpoint mismatch!"
        for mid, rec in obj["queries"].items():
            assert mid not in merged_queries, f"Duplicate query across shards: {mid}"
            merged_queries[mid] = rec
        blind_timings.append({"file": p_gz.name, "shard": obj.get("shard_idx", 0), "timing": obj["timing"]})
    blind = dict(blind_meta, queries=merged_queries, timing=blind_timings)
    blind_sha = hashlib.sha256(json.dumps(blind_shas, sort_keys=True).encode()).hexdigest()

    lbl_p = next(p for p in INPUT.rglob("labels.parquet") if "external-massbank-202611" in str(p))
    assert hashlib.sha256(lbl_p.read_bytes()).hexdigest() == MB110_LABELS_SHA, "MB110 labels SHA mismatch!"
    lbl_rows = pq.read_table(lbl_p).to_pylist()
    labels = {str(r["molecule_id"]): r for r in lbl_rows}
    assert set(labels.keys()) == set(blind["queries"].keys()) == {f"U{i:03d}" for i in range(1, 111)}

    log(f"Grading 110 MB110 queries against sealed blind predictions sha={blind_sha[:16]}")

    # Precompute truth IDs and generic Murcko scaffolds
    truth_id = {}
    scaf_of = {}
    for mid, r in labels.items():
        tsmi = str(r["truth_smiles"])
        truth_id[mid] = official_id(tsmi)
        scaf_of[mid] = generic_scaffold(tsmi)
    log("Unique generic Murcko scaffolds:", len(set(scaf_of.values())))

    # =========================================================================
    # PART A: Standalone Deep-Reservoir Ranking (K in 250, 500, 1000, full)
    # =========================================================================
    DEPTH_KEYS = ("250", "500", "1000", "full")
    DEEP_ARMS = (
        "c34_orig", "v90_real", "v90_wrong",
        "zfuse_a10_real", "zfuse_a10_wrong",
        "zfuse_a20_real", "zfuse_a20_wrong",
        "rrf_c34_v90_real", "rrf_c34_v90_wrong",
    )

    deep_rows_by_depth = {dk: [] for dk in DEPTH_KEYS}
    buried_audit = {dk: {"c34_26_100": defaultdict(int), "c34_beyond_100": defaultdict(int)} for dk in DEPTH_KEYS}

    # =========================================================================
    # PART B: End-to-End stock (0.511) & native_top5 + v90 Deep-C34 Rescue
    # =========================================================================
    e2e_rows = []
    # Define all fusion configs: (arm_name, base_key, depth_key, order_key, mode, param)
    # Every real arm has an exact matched wrong-spectrum arm!
    FUSION_SPECS = [
        # Tail / slot-restricted injections on full reservoir
        ("last5_v90_full", "stock", "full", "v90", "inject_tail", 20),
        ("slots6_25_v90_full", "stock", "full", "v90", "inject_tail", 5),
        ("ins5_at6_v90_full", "stock", "full", "v90", "inject_at_pos", 505),
        ("ins5_at3_v90_full", "stock", "full", "v90", "inject_at_pos", 205),
        ("ins10_at3_v90_full", "stock", "full", "v90", "inject_at_pos", 210),
        # RRF union of stock + deep v90 (full & top500 & top250)
        ("rrf_w035_v90_full", "stock", "full", "v90", "rrf_union", 0.35),
        ("rrf_w060_v90_full", "stock", "full", "v90", "rrf_union", 0.60),
        ("rrf_w100_v90_full", "stock", "full", "v90", "rrf_union", 1.00),
        ("rrf_w100_keep1_v90_full", "stock", "full", "v90", "rrf_union_keep1", 1.00),
        ("rrf_w100_v90_500", "stock", "500", "v90", "rrf_union", 1.00),
        ("rrf_w100_v90_250", "stock", "250", "v90", "rrf_union", 1.00),
        ("rrf_w100_zfuse20_full", "stock", "full", "zfuse_a20", "rrf_union", 1.00),
        # Calibrated neural score-margin merge (v90(deep) > v90(stock_i) + margin)
        ("margin_00_v90_full", "stock", "full", "v90", "score_margin_merge", 0.0),
        ("margin_05_v90_full", "stock", "full", "v90", "score_margin_merge", 0.5),
        ("margin_10_v90_full", "stock", "full", "v90", "score_margin_merge", 1.0),
        ("margin_15_v90_full", "stock", "full", "v90", "score_margin_merge", 1.5),
        ("margin_00_v90_500", "stock", "500", "v90", "score_margin_merge", 0.0),
        ("margin_05_v90_500", "stock", "500", "v90", "score_margin_merge", 0.5),
        ("margin_05_v90_250", "stock", "250", "v90", "score_margin_merge", 0.5),
        # Head-protected calibrated score-margin merge (keep_k * 100 + int(margin*10 + 50))
        ("keep1_margin_05_v90_full", "stock", "full", "v90", "score_margin_keep_head", 155),
        ("keep2_margin_05_v90_full", "stock", "full", "v90", "score_margin_keep_head", 255),
        ("keep5_margin_00_v90_full", "stock", "full", "v90", "score_margin_keep_head", 550),
        # Pure v90 union (stock U deep top60)
        ("pure_v90_union_full", "stock", "full", "v90", "pure_v90_union", 0.0),
        ("pure_v90_union_500", "stock", "500", "v90", "pure_v90_union", 0.0),
        # Native-top5 (submission.csv) + deep v90 rescue
        ("native_margin_05_v90_full", "native_top5", "full", "v90", "score_margin_merge", 0.5),
        ("native_rrf_w100_v90_full", "native_top5", "full", "v90", "rrf_union", 1.00),
        ("native_keep1_margin_05_v90_full", "native_top5", "full", "v90", "score_margin_keep_head", 155),
    ]

    for mid in sorted(blind["queries"].keys()):
        q = blind["queries"][mid]
        tid = truth_id[mid]
        scaf = scaf_of[mid]
        st_rk = rank_in_smiles(q["stock"], tid)
        nt_rk = rank_in_smiles(q["native_top5"], tid)
        bv_rk = rank_in_smiles(q["before_vt"], tid)
        kept = q["kept_candidates"]  # str(res_idx) -> [smi, c34_rank, c34_sc, v90_r, v90_w]

        # Find truth original C34 rank if present in kept candidates
        truth_c34_rank = 0
        for rec in kept.values():
            if official_id(rec[0]) == tid:
                truth_c34_rank = int(rec[1])
                break

        # Part A rows
        if q["pool_size"] > 0:
            for dk in DEPTH_KEYS:
                d_ord = q["depth_orders"][dk]
                row_d = {
                    "mid": mid, "scaffold": scaf, "pool_size": q["pool_size"],
                    "stock": st_rk, "stock_miss": int(st_rk == 0),
                    "truth_c34_rank": truth_c34_rank,
                }
                for arm in DEEP_ARMS:
                    smis_a = [kept[str(i)][0] for i in d_ord[arm]]
                    row_d[arm] = rank_in_smiles(smis_a, tid)
                deep_rows_by_depth[dk].append(row_d)

                # Buried-truth rescue counters
                if 26 <= truth_c34_rank <= 100:
                    b = buried_audit[dk]["c34_26_100"]
                    b["truth_seen_in_kept"] += 1
                    for arm in ("v90_real", "v90_wrong", "zfuse_a20_real", "zfuse_a20_wrong"):
                        rk_a = row_d[arm]
                        if rk_a == 1: b[f"{arm}_top1"] += 1
                        if 0 < rk_a <= 5: b[f"{arm}_top5"] += 1
                        if 0 < rk_a <= 25: b[f"{arm}_top25"] += 1
                elif truth_c34_rank > 100:
                    b = buried_audit[dk]["c34_beyond_100"]
                    b["truth_seen_in_kept"] += 1
                    for arm in ("v90_real", "v90_wrong", "zfuse_a20_real", "zfuse_a20_wrong"):
                        rk_a = row_d[arm]
                        if rk_a == 1: b[f"{arm}_top1"] += 1
                        if 0 < rk_a <= 5: b[f"{arm}_top5"] += 1
                        if 0 < rk_a <= 25: b[f"{arm}_top25"] += 1

        # Part B rows (all 110 queries)
        row_e = {
            "mid": mid, "scaffold": scaf, "has_pool": int(q["pool_size"] > 0),
            "stock": st_rk, "native_top5": nt_rk, "before_vt": bv_rk,
            "stock_miss": int(st_rk == 0),
            "stock_v90_head_rrf045_real": rank_in_smiles(head_rerank_rrf(q["stock"], q["stock_v90_real"], 0.45), tid),
            "stock_v90_head_rrf045_wrong": rank_in_smiles(head_rerank_rrf(q["stock"], q["stock_v90_wrong"], 0.45), tid),
            "stock_v90_head_pure_real": rank_in_smiles(
                [q["stock"][i] for i in np.argsort([-float(x) if x is not None else 1e9 for x in q["stock_v90_real"]], kind="stable")], tid
            ),
            "stock_v90_head_pure_wrong": rank_in_smiles(
                [q["stock"][i] for i in np.argsort([-float(x) if x is not None else 1e9 for x in q["stock_v90_wrong"]], kind="stable")], tid
            ),
        }

        for arm_name, base_key, dk, ord_prefix, mode, param in FUSION_SPECS:
            base_list = q[base_key]
            sc_key_r = "stock_v90_real" if base_key == "stock" else "native_v90_real"
            sc_key_w = "stock_v90_wrong" if base_key == "stock" else "native_v90_wrong"
            if q["pool_size"] > 0:
                ord_r = q["depth_orders"][dk][f"{ord_prefix}_real"]
                ord_w = q["depth_orders"][dk][f"{ord_prefix}_wrong"]
                pairs_r = [(kept[str(i)][0], kept[str(i)][3]) for i in ord_r]
                pairs_w = [(kept[str(i)][0], kept[str(i)][4]) for i in ord_w]
            else:
                pairs_r, pairs_w = [], []
            pred_r = build_stock_plus_deep(base_list, q[sc_key_r], pairs_r, mode, param)
            pred_w = build_stock_plus_deep(base_list, q[sc_key_w], pairs_w, mode, param)
            row_e[f"{arm_name}__real"] = rank_in_smiles(pred_r, tid)
            row_e[f"{arm_name}__wrong"] = rank_in_smiles(pred_w, tid)

        e2e_rows.append(row_e)

    # Summarize Part A
    part_a = {}
    for dk in DEPTH_KEYS:
        rows_all = deep_rows_by_depth[dk]
        rows_miss = [r for r in rows_all if r["stock_miss"] == 1]
        part_a[f"depth_{dk}"] = {
            "all_101_reservoir": {
                "arms": {a: eval_col(rows_all, a) for a in DEEP_ARMS},
                "contrasts": {
                    "v90_real_vs_c34": paired_scaffold_ci(rows_all, "v90_real", "c34_orig"),
                    "v90_real_vs_wrong": paired_scaffold_ci(rows_all, "v90_real", "v90_wrong"),
                    "zfuse_a10_real_vs_c34": paired_scaffold_ci(rows_all, "zfuse_a10_real", "c34_orig"),
                    "zfuse_a10_real_vs_wrong": paired_scaffold_ci(rows_all, "zfuse_a10_real", "zfuse_a10_wrong"),
                    "zfuse_a20_real_vs_c34": paired_scaffold_ci(rows_all, "zfuse_a20_real", "c34_orig"),
                    "zfuse_a20_real_vs_wrong": paired_scaffold_ci(rows_all, "zfuse_a20_real", "zfuse_a20_wrong"),
                    "rrf_c34_v90_real_vs_c34": paired_scaffold_ci(rows_all, "rrf_c34_v90_real", "c34_orig"),
                    "rrf_c34_v90_real_vs_wrong": paired_scaffold_ci(rows_all, "rrf_c34_v90_real", "rrf_c34_v90_wrong"),
                },
            },
            "stock_misses_52_with_reservoir": {
                "arms": {a: eval_col(rows_miss, a) for a in DEEP_ARMS},
                "contrasts": {
                    "v90_real_vs_c34": paired_scaffold_ci(rows_miss, "v90_real", "c34_orig"),
                    "v90_real_vs_wrong": paired_scaffold_ci(rows_miss, "v90_real", "v90_wrong"),
                    "zfuse_a20_real_vs_c34": paired_scaffold_ci(rows_miss, "zfuse_a20_real", "c34_orig"),
                    "zfuse_a20_real_vs_wrong": paired_scaffold_ci(rows_miss, "zfuse_a20_real", "zfuse_a20_wrong"),
                },
            },
            "buried_truth_rescue_counts": {
                "c34_rank_26_to_100": dict(buried_audit[dk]["c34_26_100"]),
                "c34_rank_beyond_100": dict(buried_audit[dk]["c34_beyond_100"]),
            },
        }

    # Summarize Part B across cohorts: all 110, 101 with reservoir, 52 stock misses with reservoir
    def summarize_e2e(sub):
        arms_out = {
            "stock": eval_col(sub, "stock"),
            "native_top5": eval_col(sub, "native_top5"),
            "before_vt": eval_col(sub, "before_vt"),
            "stock_v90_head_rrf045_real": eval_col(sub, "stock_v90_head_rrf045_real"),
            "stock_v90_head_rrf045_wrong": eval_col(sub, "stock_v90_head_rrf045_wrong"),
            "stock_v90_head_pure_real": eval_col(sub, "stock_v90_head_pure_real"),
            "stock_v90_head_pure_wrong": eval_col(sub, "stock_v90_head_pure_wrong"),
        }
        contrasts_out = {
            "stock_v90_head_rrf045_vs_stock": paired_scaffold_ci(sub, "stock_v90_head_rrf045_real", "stock"),
            "stock_v90_head_rrf045_vs_wrong": paired_scaffold_ci(sub, "stock_v90_head_rrf045_real", "stock_v90_head_rrf045_wrong"),
            "stock_v90_head_pure_vs_stock": paired_scaffold_ci(sub, "stock_v90_head_pure_real", "stock"),
        }
        for arm_name, base_key, *_ in FUSION_SPECS:
            arms_out[f"{arm_name}__real"] = eval_col(sub, f"{arm_name}__real")
            arms_out[f"{arm_name}__wrong"] = eval_col(sub, f"{arm_name}__wrong")
            contrasts_out[f"{arm_name}__vs_{base_key}"] = paired_scaffold_ci(sub, f"{arm_name}__real", base_key)
            contrasts_out[f"{arm_name}__vs_wrong"] = paired_scaffold_ci(sub, f"{arm_name}__real", f"{arm_name}__wrong")
            contrasts_out[f"{arm_name}__vs_head_rrf045"] = paired_scaffold_ci(sub, f"{arm_name}__real", "stock_v90_head_rrf045_real")
        return {"arms": arms_out, "contrasts": contrasts_out}

    report = {
        "status": "COMPLETE",
        "competition_submission": False,
        "rdkit_metric": rdBase.rdkitVersion,
        "individual_labels_exported": False,
        "blind_ref": BLIND_REF,
        "blind_output_sha256": blind_sha,
        "labels_ref": MB110_LABELS_REF,
        "labels_sha256": MB110_LABELS_SHA,
        "v90_ref": blind["v90_ref"],
        "v90_ckpt_name": blind["v90_ckpt_name"],
        "v90_ckpt_sha256": blind["v90_ckpt_sha256"],
        "blind_timing": blind["timing"],
        "unique_scaffolds_mb110": len(set(scaf_of.values())),
        "part_a_standalone_deep_reservoir": part_a,
        "part_b_end_to_end_fusion": {
            "all_110": summarize_e2e(e2e_rows),
            "reservoir_101": summarize_e2e([r for r in e2e_rows if r["has_pool"] == 1]),
            "stock_misses_52_with_reservoir": summarize_e2e([r for r in e2e_rows if r["has_pool"] == 1 and r["stock_miss"] == 1]),
        },
        "elapsed_seconds": round(time.time() - T0, 2),
    }
    (OUT / "mb110_v90_deep_c34_grade.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    log("GRADE COMPLETE! Key highlights:")
    log("Part A depth_full (101):", json.dumps(part_a["depth_full"]["all_101_reservoir"]["arms"], indent=2))
    log("Part B all_110 stock vs best fusion:")
    for k in ("stock", "native_top5", "stock_v90_head_rrf045_real", "last5_v90_full__real",
              "ins5_at3_v90_full__real", "rrf_w100_v90_full__real", "margin_05_v90_full__real",
              "keep1_margin_05_v90_full__real", "pure_v90_union_full__real", "native_margin_05_v90_full__real"):
        log(" ", k, report["part_b_end_to_end_fusion"]["all_110"]["arms"][k])


if __name__ == "__main__":
    main()
'''


def build(role: str, out_dir: Path, owner: str, slug: str, v90_ref: str, v90_ckpt: str, blind_refs: list[str], use_gpu: bool, shard_idx: int = 0, num_shards: int = 1):
    out_dir.mkdir(parents=True, exist_ok=True)
    if role == "blind":
        embedded = {}
        for name in MODULES:
            src = (HERE / name).read_bytes()
            compile(src, name, "exec")
            embedded[name] = base64.b64encode(zlib.compress(src, level=9)).decode("ascii")
        v90_mount = v90_ref.split("/")[1]
        entry = (
            f"EMBEDDED_MODULES = {embedded!r}\n"
            f"V90_REF = {v90_ref!r}\n"
            f"V90_MOUNT_SUBSTR = {v90_mount!r}\n"
            f"V90_CKPT_NAME = {v90_ckpt!r}\n"
            f"RESERVOIR_REF = {RESERVOIR_REF!r}\n"
            f"MEASURED_REF = {MEASURED_REF!r}\n"
            f"NATIVE_TOP5_REF = {NATIVE_TOP5_REF!r}\n"
            f"SHARD_IDX = {int(shard_idx)!r}\n"
            f"NUM_SHARDS = {int(num_shards)!r}\n\n"
            + BLIND_RUNNER
        )
        compile(entry, slug, "exec")
        (out_dir / "run.py").write_text(entry)
        meta = {
            "id": f"{owner}/{slug}",
            "title": slug,
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": bool(use_gpu),
            "enable_internet": False,
            "competition_sources": [],
            "dataset_sources": [
                "metric/rdkit-2026-3-3-wheel/1",
            ],
            "kernel_sources": [
                v90_ref,
                RESERVOIR_REF,
                MEASURED_REF,
                NATIVE_TOP5_REF,
            ],
            "docker_image": DOCKER_IMAGE,
        }
        if use_gpu:
            meta["machine_shape"] = "NvidiaTeslaT4"
    else:
        assert blind_refs, "--blind-ref required for role=grade"
        entry = (
            f"BLIND_REF = {blind_refs!r}\n"
            f"MB110_LABELS_REF = {MB110_LABELS_REF!r}\n\n"
            + GRADE_RUNNER
        )
        compile(entry, slug, "exec")
        (out_dir / "run.py").write_text(entry)
        meta = {
            "id": f"{owner}/{slug}",
            "title": slug,
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_internet": False,
            "competition_sources": [],
            "dataset_sources": [
                "metric/rdkit-2026-3-3-wheel/1",
            ],
            "kernel_sources": [
                *blind_refs,
                MB110_LABELS_REF,
            ],
            "docker_image": DOCKER_IMAGE,
        }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Packaged {role} {owner}/{slug} (gpu={use_gpu}, shard={shard_idx}/{num_shards}, {len(entry)} bytes) into {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=("blind", "grade"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--owner", default="qingyu1232")
    p.add_argument("--slug", required=True)
    p.add_argument("--v90-ref", default=V90_REF_DEFAULT)
    p.add_argument("--v90-ckpt-name", default=V90_CKPT_DEFAULT)
    p.add_argument("--blind-ref", action="append", default=[])
    p.add_argument("--gpu", action="store_true", default=False)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    a = p.parse_args()
    build(a.role, a.out, a.owner, a.slug, a.v90_ref, a.v90_ckpt_name, a.blind_ref, use_gpu=a.gpu, shard_idx=a.shard_idx, num_shards=a.num_shards)
