"""Build and package Wave-189 Phase 3C Stage-B-Only Scoring Kernel on Kaggle T4 GPU:
Reuses the completed Stage-A output (`pc_wide150_raw.json.xz` + `eval_391_test.parquet`) from
`zhuating/enveda-075-w189-stageb-inputs` (zero 63-min CPU recompute!) and scores ALL 391 eval
molecules (74,970 widened candidates / 74,223 unique SMILES) across ALL 3 orthogonal model families:
  1. IsoRankXNet BOTH w184 (`iso_*`) AND w190 Seed2 (`iso_s2_*`): bi all union + c2_set + shortlist union_set
  2. SpecGraphX-AllAdduct (`sgx_total` on ALL union candidates, fp32 chunk-independence verified < 1e-4)
  3. Dual FIORA 70/30 ZS+FT3 (`fiora_zs`, `fiora_ft`, `fiora_7030` on c2 + top-40 widened shortlist)

Outputs under /kaggle/working/:
  - w189_stageb_audit.json
  - w189_eval391_wide_scores.parquet
"""
from __future__ import annotations

import argparse
import base64
import json
import lzma
from hashlib import sha256
from pathlib import Path

SLUG = "enveda-075-w189-stageb-score"
GPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"


STAGEB_WORKER = r'''"""Wave-189 Stage-B-Only Worker: load cached pc_wide150_raw.json.xz and score 3 families + IsoRankX w184/w190."""
from __future__ import annotations

import gc
import importlib.util
import json
import lzma
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

WORK = Path("/kaggle/working")


def find_one(filename: str, must_contain: str | None = None, max_depth: int = 6) -> Path:
    """Bounded directory walk over mounted /kaggle/input (<0.1s)."""
    root = Path("/kaggle/input")
    root_depth = len(root.parts)
    hits: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        depth = len(dp.parts) - root_depth
        if depth >= max_depth:
            dirnames[:] = []
        if filename in filenames:
            cand = dp / filename
            if must_contain is None or must_contain in str(cand):
                hits.append(cand)
    assert hits, f"Missing {filename} (filter={must_contain}) under /kaggle/input"
    hits.sort(key=lambda p: (len(p.parts), str(p)))
    return hits[0]


def load_mod(name: str, path: Path):
    sp = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def _as_list(v):
    return v.tolist() if hasattr(v, "tolist") else list(v)


def _iso_featurize_pool(smi: str):
    return _ISO_MOD.featurize_molecule(smi)


def _init_iso_pool(mod_path: str):
    global _ISO_MOD
    _ISO_MOD = load_mod("w189_iso_pool", Path(mod_path))


def _sgx_featurize_pool(smi: str):
    try:
        return _SGX_MOD.featurize_molecule(smi)
    except Exception:
        return None


def _init_sgx_pool(mod_path: str):
    global _SGX_MOD
    _SGX_MOD = load_mod("w189_sgx_pool", Path(mod_path))


def main() -> None:
    t0 = time.time()
    from rdkit import rdBase, RDLogger
    assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
    RDLogger.DisableLog("rdApp.*")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None
    print(f"[w189-sb] RDKit={rdBase.rdkitVersion} device={device} amp_dtype={amp_dtype}", flush=True)

    # 1. Bounded discovery across the 5 mounted sources
    wide_xz_p = find_one("pc_wide150_raw.json.xz", "enveda-075-w189-stageb-inputs")
    test_pq_p = find_one("eval_391_test.parquet", "enveda-075-w189-stageb-inputs")
    iso_s2_ckpt_p = find_one("best_isorankx_s2.pt", "enveda-075-w189-stageb-inputs")
    iso_mod_p = find_one("isorankx_model.py", "enveda-075-w189-stageb-inputs")
    bundle_p = find_one("eval_391_bundle.parquet")
    iso_w184_ckpt_p = find_one("best_isorankx.pt", "phase3-weights-v2")
    sgx_ckpt_p = find_one("best_sgx_w174.pt", "phase3-weights-v2")
    sgx_mod_p = find_one("specgraphx_model.py", "phase3-weights-v2")
    fiora_zs_state = find_one("fiora_OS_v1.0.0_state.pt", "casmi26-fiora-os-v1")
    fiora_ft_ckpt = find_one("best_fiora_casmi26.pt", "phase3-weights-v2")

    print(
        f"[w189-sb paths] inputs={wide_xz_p.parent} w184={iso_w184_ckpt_p} s2={iso_s2_ckpt_p} "
        f"sgx={sgx_ckpt_p} bundle={bundle_p} ({time.time() - t0:.2f}s)",
        flush=True,
    )

    # 2. Load cached pc_wide150_raw + eval_391_test + eval_391_bundle metadata
    with lzma.open(wide_xz_p, "rt", encoding="utf-8") as fh:
        pc_raw = json.load(fh)
    te_df = pd.read_parquet(test_pq_p)
    bundle = pq.read_table(bundle_p).to_pandas()

    mol_info = {}
    for r in bundle.itertuples(index=False):
        mid = str(r.molecule_id)
        if mid not in mol_info:
            mol_info[mid] = {
                "panel": str(r.panel),
                "canon_key14": str(r.canon_key14),
                "molecular_formula": str(r.molecular_formula),
                "truth_rank_final": int(r.truth_rank_final),
                "c2a_eligible": bool(r.c2a_eligible),
                "c2_smiles": [str(x).strip() for x in _as_list(r.candidate_smiles_final_top25)][:25],
                "c2_keys": [str(x).strip() for x in _as_list(r.candidate_key14s_final_top25)][:25],
            }

    assert len(pc_raw) == 391 and len(mol_info) == 391 and len(te_df) == 838, (len(pc_raw), len(mol_info), len(te_df))
    assert set(pc_raw.keys()) == set(mol_info.keys())
    assert set(te_df["molecule_id"].astype(str)) == set(mol_info.keys())

    # 3. Build unified candidate table: c2_top25 + widened pc candidates (deduped by canon_key14)
    mol_cands = {}
    for m, d in mol_info.items():
        rows_m = []
        seen_k = {}
        pc_by_k = {c["canon_key14"]: c for c in pc_raw[m]["candidates"]}
        for pos, (s, k) in enumerate(zip(d["c2_smiles"], d["c2_keys"])):
            if not s or k in seen_k:
                continue
            seen_k[k] = len(rows_m)
            pc_match = pc_by_k.get(k)
            rows_m.append({
                "molecule_id": m, "panel": d["panel"], "c2a_eligible": d["c2a_eligible"],
                "orig_pos": pos, "in_c2": True,
                "pc_sc_rank": pc_match["pc_sc_rank"] if pc_match else None,
                "pc_nonpool_sc_rank": pc_match["pc_nonpool_sc_rank"] if pc_match else None,
                "pc_rawfz_rank": pc_match["pc_rawfz_rank"] if pc_match else None,
                "pc_nonpool_rawfz_rank": pc_match["pc_nonpool_rawfz_rank"] if pc_match else None,
                "in_pool": pc_match["in_pool"] if pc_match else None,
                "smiles": s, "canon_key14": k, "is_truth": (k == d["canon_key14"]),
                "pc_raw_fz": pc_match["raw_fz"] if pc_match else np.nan,
                "pc_zf": pc_match["zf"] if pc_match else np.nan,
                "pc_pop": pc_match["pop"] if pc_match else np.nan,
                "pc_sc": pc_match["S"] if pc_match else np.nan,
            })
        for c in pc_raw[m]["candidates"]:
            k = c["canon_key14"]
            if k in seen_k or not c["smiles"]:
                continue
            seen_k[k] = len(rows_m)
            rows_m.append({
                "molecule_id": m, "panel": d["panel"], "c2a_eligible": d["c2a_eligible"],
                "orig_pos": -1, "in_c2": False,
                "pc_sc_rank": c["pc_sc_rank"],
                "pc_nonpool_sc_rank": c["pc_nonpool_sc_rank"],
                "pc_rawfz_rank": c["pc_rawfz_rank"],
                "pc_nonpool_rawfz_rank": c["pc_nonpool_rawfz_rank"],
                "in_pool": c["in_pool"],
                "smiles": c["smiles"], "canon_key14": k, "is_truth": (k == d["canon_key14"]),
                "pc_raw_fz": c["raw_fz"],
                "pc_zf": c["zf"],
                "pc_pop": c["pop"],
                "pc_sc": c["S"],
            })
        mol_cands[m] = rows_m

    uniq_smiles = sorted({c["smiles"] for cl in mol_cands.values() for c in cl})
    smi_to_uidx = {s: i for i, s in enumerate(uniq_smiles)}
    n_pairs = sum(len(cl) for cl in mol_cands.values())
    print(f"[w189-sb] Union table: {n_pairs} (mol, cand) pairs, {len(uniq_smiles)} unique SMILES (max/mol={max(len(v) for v in mol_cands.values())})", flush=True)

    iso_mod = load_mod("w189_isorankx_model", iso_mod_p)
    sgx_mod = load_mod("w189_specgraphx_model", sgx_mod_p)

    def _parse_ce_iso(ce_ev) -> float:
        try:
            vals = np.atleast_1d(np.asarray(ce_ev, dtype=float))
            vals = vals[np.isfinite(vals) & (vals > 0.0)]
            return float(vals.mean()) if len(vals) > 0 else float("nan")
        except Exception:
            return float("nan")

    def _clean_spec_iso(mz, it):
        mz = np.asarray(mz, dtype=np.float32).ravel()
        it = np.asarray(it, dtype=np.float32).ravel()
        if len(mz) != len(it) or len(mz) == 0:
            return None
        kp = np.isfinite(mz) & (mz > 0.0) & np.isfinite(it) & (it > 0.0)
        mz, it = mz[kp], it[kp]
        n_orig = int(len(mz))
        if n_orig == 0:
            return None
        o = np.argsort(-it, kind="stable")[:64]
        k = len(o)
        pmz = np.zeros(64, dtype=np.float32)
        pit = np.zeros(64, dtype=np.float32)
        pmk = np.zeros(64, dtype=bool)
        pmz[:k] = mz[o]
        it_k = np.maximum(it[o], 0.0)
        mx = float(it_k.max())
        if mx > 0.0:
            it_k = it_k / mx
        pit[:k] = it_k
        pmk[:k] = pmz[:k] > 0.0
        return pmz, pit, pmk, n_orig

    def _energy_ev_fiora(ce_ev) -> float:
        try:
            vals = np.atleast_1d(np.asarray(ce_ev, dtype=float))
            if len(vals) == 0 or not np.isfinite(vals).all():
                return 40.0
            ev = float(vals.mean())
            return ev if (np.isfinite(ev) and 1.0 < ev <= 100.0) else 40.0
        except Exception:
            return 40.0

    def _clean_spec_fiora(mz, it, prec, floor=0.01, topk=150):
        mz = np.asarray(mz, dtype=np.float64).ravel()
        it = np.asarray(it, dtype=np.float64).ravel()
        if len(mz) != len(it) or not np.isfinite(prec):
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        kp = np.isfinite(mz) & (mz > 0.0) & (mz <= prec + 1.0) & np.isfinite(it) & (it > 0.0)
        mz, it = mz[kp], it[kp]
        if len(it) == 0:
            return mz, it
        kp2 = it >= floor * float(it.max())
        mz, it = mz[kp2], it[kp2]
        if len(it) > topk:
            o = np.argsort(-it)[:topk]
            mz, it = mz[o], it[o]
        o = np.argsort(mz)
        return mz[o], it[o]

    iso_specs, sgx_specs, fiora_specs = {}, {}, {}
    for r in te_df.itertuples(index=False):
        mid = str(r.molecule_id)
        add = str(r.adduct)
        prec = float(r.precursor_mz)
        ipk = _clean_spec_iso(r.ms2_mzs, r.ms2_normalized_intensities)
        if ipk is not None:
            aid = iso_mod.parse_adduct(add)
            ion_m = iso_mod.parse_ion_mode(r.ionization_mode, aid)
            inst_i = iso_mod.parse_instrument(r.instrument_type)
            ce_v = iso_mod.ce_bspline_6(_parse_ce_iso(r.collision_energy_ev))
            iso_specs.setdefault(mid, []).append((*ipk, np.float32(prec), aid, ion_m, inst_i, ce_v))
        pk_s, ln_s, mt_s, aid_s, iid_s, ft_s = sgx_mod.extract_spectrum_features(
            r.ms2_mzs, r.ms2_normalized_intensities, prec, add,
            r.ionization_mode, r.collision_energy_ev, None, r.instrument_type,
        )
        if ln_s > 0:
            sgx_specs.setdefault(mid, []).append((pk_s, ln_s, mt_s, aid_s, iid_s, ft_s))
        if add in ("[M+H]+", "[M-H]-"):
            mzf, itf = _clean_spec_fiora(r.ms2_mzs, r.ms2_normalized_intensities, prec)
            if len(mzf) > 0:
                fiora_specs.setdefault(mid, []).append((add, _energy_ev_fiora(r.collision_energy_ev), mzf, itf))

    # ---------------- Stage B1: IsoRankXNet featurization (once) + BOTH w184 & w190 (bi + c2_set) ----------------
    t_iso0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(4, initializer=_init_iso_pool, initargs=(str(iso_mod_p),)) as pool:
        iso_feats = pool.map(_iso_featurize_pool, uniq_smiles, chunksize=256)
    n_u = len(uniq_smiles)
    iso_valid = np.array([f is not None for f in iso_feats], dtype=bool)
    print(f"[w189-sb IsoRankX] Featurized {int(iso_valid.sum())}/{n_u} unique SMILES in {time.time() - t_iso0:.1f}s", flush=True)

    dtype_enc = amp_dtype if amp_dtype is not None else torch.float32
    spec_list_iso = [(m, sp) for m in mol_cands for sp in iso_specs.get(m, [])]
    max_c2_k = max(sum(1 for c in cl if c["in_c2"]) for cl in mol_cands.values())

    def _run_iso_bi_c2(ckpt_path: Path, tag: str):
        t_m0 = time.time()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = iso_mod.IsoRankXNet(**ck["config"])
        model.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=True)
        model.eval().to(device)

        d_m = ck["config"]["d_model"]
        zm_bi_all = np.zeros((n_u, d_m), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, n_u, 512):
                sub_idx = [i for i in range(start, min(n_u, start + 512)) if iso_feats[i] is not None]
                if not sub_idx:
                    continue
                fp_b = torch.from_numpy(np.stack([iso_feats[i][0] for i in sub_idx])).to(device)
                dc_b = torch.from_numpy(np.stack([iso_feats[i][1] for i in sub_idx])).to(device)
                with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                    fp_bits = iso_mod.unpack_fp_gpu(fp_b, model.bit_masks, dtype_enc)
                    z_mol = model.mol_enc(fp_bits, dc_b.to(dtype_enc))
                    zm = F.normalize(model.mol_bi(z_mol.float()), dim=-1)
                zm_bi_all[sub_idx] = zm.cpu().numpy()
        zm_bi_dev = torch.from_numpy(zm_bi_all).to(device)
        iso_scale = float(model.logit_scale.clamp(max=math.log(50.0)).exp().item())

        bi_acc = {m: np.zeros(len(mol_cands[m]), dtype=np.float64) for m in mol_cands}
        bi_cnt = {m: np.zeros(len(mol_cands[m]), dtype=np.int32) for m in mol_cands}
        c2_acc = {m: np.zeros(len(mol_cands[m]), dtype=np.float64) for m in mol_cands}
        c2_cnt = {m: np.zeros(len(mol_cands[m]), dtype=np.int32) for m in mol_cands}

        with torch.no_grad():
            for start in range(0, len(spec_list_iso), 64):
                chunk = spec_list_iso[start : start + 64]
                bs = len(chunk)
                pmz = np.stack([it[1][0] for it in chunk])
                pit = np.stack([it[1][1] for it in chunk])
                pmk = np.stack([it[1][2] for it in chunk])
                np_o = np.asarray([it[1][3] for it in chunk], dtype=np.int64)
                prec = np.asarray([it[1][4] for it in chunk], dtype=np.float32)
                aid = np.asarray([it[1][5] for it in chunk], dtype=np.int64)
                im = np.asarray([it[1][6] for it in chunk], dtype=np.int64)
                ii = np.asarray([it[1][7] for it in chunk], dtype=np.int64)
                cev = np.stack([it[1][8] for it in chunk]).astype(np.float32)

                t_pmz = torch.from_numpy(pmz).to(device)
                t_pit = torch.from_numpy(pit).to(device)
                t_pmk = torch.from_numpy(pmk).to(device)
                t_prec = torch.from_numpy(prec).to(device)

                with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                    z_spec, H_peaks, _ = model.encode_spectra(
                        t_pmz, t_pit, t_pmk, t_prec,
                        torch.from_numpy(aid).to(device), torch.from_numpy(im).to(device),
                        torch.from_numpy(ii).to(device), torch.from_numpy(cev).to(device),
                        torch.from_numpy(np_o).to(device), torch.zeros(bs, device=device),
                    )
                zs_bi = F.normalize(model.spec_bi(z_spec.float()), dim=-1)

                for j, (m, _) in enumerate(chunk):
                    uidxs = np.array([smi_to_uidx[c["smiles"]] for c in mol_cands[m]], dtype=np.int64)
                    ok_u = iso_valid[uidxs]
                    if ok_u.any():
                        sc_bi = ((zs_bi[j : j + 1] @ zm_bi_dev[torch.from_numpy(uidxs[ok_u]).to(device)].T).squeeze(0) * iso_scale).cpu().numpy()
                        bi_acc[m][ok_u] += sc_bi
                        bi_cnt[m][ok_u] += 1

                c_fp = np.zeros((bs, max_c2_k, 512), dtype=np.uint8)
                c_dc = np.zeros((bs, max_c2_k, 32), dtype=np.float32)
                c_fg = np.zeros((bs, max_c2_k, 48), dtype=np.float32)
                c_ms = np.zeros((bs, max_c2_k), dtype=np.float32)
                c_mk = np.zeros((bs, max_c2_k), dtype=bool)
                batch_vpos = []
                for j, (m, _) in enumerate(chunk):
                    vpos = []
                    for pos, c in enumerate(mol_cands[m]):
                        if not c["in_c2"]:
                            break
                        f = iso_feats[smi_to_uidx[c["smiles"]]]
                        if f is not None:
                            ci = len(vpos)
                            c_fp[j, ci], c_dc[j, ci], c_fg[j, ci], c_ms[j, ci], c_mk[j, ci] = f[0], f[1], f[2], np.float32(f[3]), True
                            vpos.append(pos)
                    batch_vpos.append(vpos)
                with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                    sl_t, bl_t, _, _ = model.score_candidates(
                        z_spec, H_peaks, t_pmz, t_pit, t_pmk, t_prec,
                        torch.from_numpy(c_fp).to(device), torch.from_numpy(c_dc).to(device),
                        torch.from_numpy(c_fg).to(device), torch.from_numpy(c_ms).to(device),
                        torch.from_numpy(c_mk).to(device),
                    )
                sl_np = sl_t.float().cpu().numpy()
                bl_np = bl_t.float().cpu().numpy()
                for j, (m, _) in enumerate(chunk):
                    for ci, pos in enumerate(batch_vpos[j]):
                        c2_acc[m][pos] += float(sl_np[j, ci])
                        c2_cnt[m][pos] += 1
                        if start == 0 and j < 4:
                            expected_b = float((zs_bi[j] @ zm_bi_dev[smi_to_uidx[mol_cands[m][pos]["smiles"]]]).item() * iso_scale)
                            assert abs(expected_b - float(bl_np[j, ci])) < 5e-2, (tag, expected_b, bl_np[j, ci])

        bi_scores, c2_scores = {}, {}
        for m in mol_cands:
            b_arr = np.full(len(mol_cands[m]), np.nan, dtype=np.float64)
            okb = bi_cnt[m] > 0
            b_arr[okb] = bi_acc[m][okb] / bi_cnt[m][okb]
            bi_scores[m] = b_arr

            c_arr = np.full(len(mol_cands[m]), np.nan, dtype=np.float64)
            okc = c2_cnt[m] > 0
            c_arr[okc] = c2_acc[m][okc] / c2_cnt[m][okc]
            c2_scores[m] = c_arr

        del model, ck, zm_bi_dev, zm_bi_all
        torch.cuda.empty_cache()
        print(f"[w189-sb IsoRankX {tag}] Stage B1 (bi all + c2 set, cfg={ck_cfg_str(ckpt_path)}) done in {time.time() - t_m0:.1f}s", flush=True)
        return bi_scores, c2_scores

    def ck_cfg_str(p: Path) -> str:
        c = torch.load(p, map_location="cpu", weights_only=False)["config"]
        return f"set={c.get('n_set_layers')},drop={c.get('dropout')}"

    iso_w184_bi, iso_w184_c2 = _run_iso_bi_c2(iso_w184_ckpt_p, "w184")
    iso_s2_bi, iso_s2_c2 = _run_iso_bi_c2(iso_s2_ckpt_p, "w190_s2")

    # ---------------- Stage B2: SpecGraphX-AllAdduct across ALL union candidates ----------------
    t_sgx0 = time.time()
    with ctx.Pool(4, initializer=_init_sgx_pool, initargs=(str(sgx_mod_p),)) as pool:
        sgx_feats = pool.map(_sgx_featurize_pool, uniq_smiles, chunksize=256)
    sgx_valid = np.array([f is not None for f in sgx_feats], dtype=bool)
    print(f"[w189-sb SpecGraphX] Featurized {int(sgx_valid.sum())}/{len(uniq_smiles)} in {time.time() - t_sgx0:.1f}s", flush=True)

    sgx_ck = torch.load(sgx_ckpt_p, map_location="cpu", weights_only=False)
    sgx_model = sgx_mod.SpecGraphXAllAdduct().to(device)
    sgx_model.load_state_dict(sgx_ck["model_state"], strict=True)
    sgx_model.eval()
    bit_shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    def _collate_sgx(feat_lists):
        bs = len(feat_lists)
        mk = max(len(fl) for fl in feat_lists)
        nc = np.zeros((bs, mk, sgx_mod.MAX_ATOMS, 5), dtype=np.uint8)
        no = np.zeros((bs, mk, sgx_mod.MAX_ATOMS, sgx_mod.NODE_CONT_DIM), dtype=np.float16)
        nm = np.zeros((bs, mk, sgx_mod.MAX_ATOMS), dtype=np.bool_)
        eu = np.zeros((bs, mk, sgx_mod.MAX_EDGES, 2), dtype=np.uint8)
        ef = np.zeros((bs, mk, sgx_mod.MAX_EDGES, sgx_mod.EDGE_FEAT_DIM), dtype=np.uint8)
        em = np.zeros((bs, mk, sgx_mod.MAX_EDGES), dtype=np.bool_)
        cv = np.zeros((bs, mk, sgx_mod.COMP_DIM), dtype=np.float32)
        fp = np.zeros((bs, mk, (sgx_mod.FP_BITS + 7) // 8), dtype=np.uint8)
        cm = np.zeros((bs, mk), dtype=np.bool_)
        for j, fl in enumerate(feat_lists):
            for ci, g in enumerate(fl):
                nc[j, ci], no[j, ci], nm[j, ci] = g["node_cats"], g["node_cont"], g["node_mask"]
                eu[j, ci], ef[j, ci], em[j, ci] = g["edge_uv"], g["edge_feats"], g["edge_mask"]
                cv[j, ci], fp[j, ci], cm[j, ci] = g["comp"], g["fp_packed"], True
        pk = torch.from_numpy(fp).to(device, non_blocking=True)
        fb = ((pk.unsqueeze(-1) >> bit_shifts) & 1).reshape(bs * mk, -1)[:, :sgx_mod.FP_BITS].to(torch.float32).view(bs, mk, sgx_mod.FP_BITS)
        return {
            "node_cats": torch.from_numpy(nc).to(device, non_blocking=True),
            "node_cont": torch.from_numpy(no).to(device, non_blocking=True),
            "node_mask": torch.from_numpy(nm).to(device, non_blocking=True),
            "edge_uv": torch.from_numpy(eu).to(device, non_blocking=True),
            "edge_feats": torch.from_numpy(ef).to(device, non_blocking=True),
            "edge_mask": torch.from_numpy(em).to(device, non_blocking=True),
            "fp_bits": fb,
            "comp_vec": torch.from_numpy(cv).to(device, non_blocking=True),
            "cand_mask": torch.from_numpy(cm).to(device, non_blocking=True),
        }

    # Verify chunk-independence strictly in fp32 (< 1e-4) AND audit fp16 numerical drift (< 3e-2)
    m0 = next(m for m in mol_cands if len(sgx_specs.get(m, [])) > 0)
    sp0 = sgx_specs[m0][0]
    fl0 = [sgx_feats[smi_to_uidx[c["smiles"]]] for c in mol_cands[m0][:20] if sgx_feats[smi_to_uidx[c["smiles"]]] is not None]
    with torch.no_grad():
        mb_full = _collate_sgx([fl0])
        mb_h1 = _collate_sgx([fl0[:10]])
        mb_h2 = _collate_sgx([fl0[10:]])
        p_t = torch.from_numpy(sp0[0][None]).to(device)
        l_t = torch.tensor([sp0[1]], dtype=torch.long, device=device)
        mt_t = torch.from_numpy(sp0[2][None]).to(device)
        a_t = torch.tensor([sp0[3]], dtype=torch.long, device=device)
        i_t = torch.tensor([sp0[4]], dtype=torch.long, device=device)
        f_t = torch.from_numpy(sp0[5][None]).to(device)

        def _sgx_eval_chunk(mb, use_fp16: bool):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_fp16 and device.type == "cuda")):
                return sgx_model(
                    p_t, l_t, mt_t, a_t, i_t,
                    mb["node_cats"], mb["node_cont"], mb["node_mask"],
                    mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
                    mb["fp_bits"], mb["comp_vec"],
                    cand_mask=mb["cand_mask"], fwd_target=f_t, augment=False,
                )["total"].float().cpu().numpy()[0]

        chunk_diff_fp32 = float(np.max(np.abs(_sgx_eval_chunk(mb_full, False) - np.concatenate([_sgx_eval_chunk(mb_h1, False), _sgx_eval_chunk(mb_h2, False)]))))
        chunk_diff_fp16 = float(np.max(np.abs(_sgx_eval_chunk(mb_full, True) - np.concatenate([_sgx_eval_chunk(mb_h1, True), _sgx_eval_chunk(mb_h2, True)]))))
        assert chunk_diff_fp32 < 1e-4, f"SpecGraphX fp32 chunk diff too large: {chunk_diff_fp32}"
        assert chunk_diff_fp16 < 3e-2, f"SpecGraphX fp16 chunk diff too large: {chunk_diff_fp16}"
    print(f"[VERIFIED] SpecGraphX chunk independence fp32={chunk_diff_fp32:.3e} (<1e-4), fp16={chunk_diff_fp16:.3e} (<3e-2)", flush=True)

    sgx_acc = {m: np.zeros(len(mol_cands[m]), dtype=np.float64) for m in mol_cands}
    sgx_cnt = {m: np.zeros(len(mol_cands[m]), dtype=np.int32) for m in mol_cands}
    chunk_tasks = []
    SGX_CHUNK = 45
    for m, cl in mol_cands.items():
        sps = sgx_specs.get(m, [])
        if not sps:
            continue
        vpos = [pos for pos, c in enumerate(cl) if sgx_feats[smi_to_uidx[c["smiles"]]] is not None]
        vfeats = [sgx_feats[smi_to_uidx[cl[pos]["smiles"]]] for pos in vpos]
        for c0 in range(0, len(vpos), SGX_CHUNK):
            sub_pos = vpos[c0 : c0 + SGX_CHUNK]
            sub_fl = vfeats[c0 : c0 + SGX_CHUNK]
            for sp in sps:
                chunk_tasks.append((m, sp, sub_pos, sub_fl))

    t_sgx_sc = time.time()
    n_sgx_batches = (len(chunk_tasks) + 15) // 16
    with torch.no_grad():
        for b_idx, start in enumerate(range(0, len(chunk_tasks), 16), 1):
            ch = chunk_tasks[start : start + 16]
            pks = torch.from_numpy(np.stack([it[1][0] for it in ch])).to(device, non_blocking=True)
            lns = torch.from_numpy(np.asarray([it[1][1] for it in ch], dtype=np.int64)).to(device, non_blocking=True)
            mts = torch.from_numpy(np.stack([it[1][2] for it in ch])).to(device, non_blocking=True)
            aids = torch.from_numpy(np.asarray([it[1][3] for it in ch], dtype=np.int64)).to(device, non_blocking=True)
            iids = torch.from_numpy(np.asarray([it[1][4] for it in ch], dtype=np.int64)).to(device, non_blocking=True)
            fts = torch.from_numpy(np.stack([it[1][5] for it in ch])).to(device, non_blocking=True)
            mb = _collate_sgx([it[3] for it in ch])
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                sc_np = sgx_model(
                    pks, lns, mts, aids, iids,
                    mb["node_cats"], mb["node_cont"], mb["node_mask"],
                    mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
                    mb["fp_bits"], mb["comp_vec"],
                    cand_mask=mb["cand_mask"], fwd_target=fts, augment=False,
                )["total"].float().cpu().numpy()
            for j, (m, _, sub_pos, _) in enumerate(ch):
                for ci, pos in enumerate(sub_pos):
                    sgx_acc[m][pos] += float(sc_np[j, ci])
                    sgx_cnt[m][pos] += 1
            if b_idx % 50 == 0 or b_idx == n_sgx_batches:
                print(f"[w189-sb SpecGraphX] batch {b_idx}/{n_sgx_batches} ({time.time() - t_sgx_sc:.1f}s)", flush=True)

    sgx_scores = {}
    for m in mol_cands:
        arr = np.full(len(mol_cands[m]), np.nan, dtype=np.float64)
        oks = sgx_cnt[m] > 0
        arr[oks] = sgx_acc[m][oks] / sgx_cnt[m][oks]
        sgx_scores[m] = arr

    del sgx_model, sgx_ck, sgx_feats
    torch.cuda.empty_cache()
    gc.collect()
    print(f"[w189-sb SpecGraphX] Done {len(chunk_tasks)} tasks in {time.time() - t_sgx0:.1f}s", flush=True)

    # ---------------- Shortlist Top-40 Widened + IsoRankX union_set (BOTH w184 & w190) ----------------
    def _zscore_arr(arr):
        ok = np.isfinite(arr)
        if int(ok.sum()) < 2 or float(arr[ok].std()) <= 1e-6:
            return np.zeros(len(arr), dtype=np.float64)
        return np.where(ok, (arr - float(arr[ok].mean())) / float(arr[ok].std()), 0.0)

    shortlist_pos = {}
    in_shortlist35 = {}
    for m, cl in mol_cands.items():
        zi1 = _zscore_arr(iso_w184_bi[m])
        zi2 = _zscore_arr(iso_s2_bi[m])
        zs = _zscore_arr(sgx_scores[m])
        scr = 0.25 * zi1 + 0.25 * zi2 + 0.50 * zs
        c2_pos = [pos for pos, c in enumerate(cl) if c["in_c2"]]
        non_c2 = [pos for pos, c in enumerate(cl) if not c["in_c2"]]
        non_c2_top = sorted(non_c2, key=lambda pos: (-float(scr[pos]), pos))[:40]
        shortlist_pos[m] = c2_pos + non_c2_top
        in_shortlist35[m] = set(non_c2_top)

    def _run_iso_union_set(ckpt_path: Path, tag: str):
        t_iset = time.time()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = iso_mod.IsoRankXNet(**ck["config"])
        model.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=True)
        model.eval().to(device)

        max_u_k = max(len(v) for v in shortlist_pos.values())
        u_acc = {m: np.zeros(len(mol_cands[m]), dtype=np.float64) for m in mol_cands}
        u_cnt = {m: np.zeros(len(mol_cands[m]), dtype=np.int32) for m in mol_cands}
        with torch.no_grad():
            for start in range(0, len(spec_list_iso), 32):
                chunk = spec_list_iso[start : start + 32]
                bs = len(chunk)
                pmz = torch.from_numpy(np.stack([it[1][0] for it in chunk])).to(device)
                pit = torch.from_numpy(np.stack([it[1][1] for it in chunk])).to(device)
                pmk = torch.from_numpy(np.stack([it[1][2] for it in chunk])).to(device)
                np_o = torch.from_numpy(np.asarray([it[1][3] for it in chunk], dtype=np.int64)).to(device)
                prec = torch.from_numpy(np.asarray([it[1][4] for it in chunk], dtype=np.float32)).to(device)
                aid = torch.from_numpy(np.asarray([it[1][5] for it in chunk], dtype=np.int64)).to(device)
                im = torch.from_numpy(np.asarray([it[1][6] for it in chunk], dtype=np.int64)).to(device)
                ii = torch.from_numpy(np.asarray([it[1][7] for it in chunk], dtype=np.int64)).to(device)
                cev = torch.from_numpy(np.stack([it[1][8] for it in chunk]).astype(np.float32)).to(device)
                c_fp = np.zeros((bs, max_u_k, 512), dtype=np.uint8)
                c_dc = np.zeros((bs, max_u_k, 32), dtype=np.float32)
                c_fg = np.zeros((bs, max_u_k, 48), dtype=np.float32)
                c_ms = np.zeros((bs, max_u_k), dtype=np.float32)
                c_mk = np.zeros((bs, max_u_k), dtype=bool)
                batch_vpos = []
                for j, (m, _) in enumerate(chunk):
                    vpos = []
                    for pos in shortlist_pos[m]:
                        f = iso_feats[smi_to_uidx[mol_cands[m][pos]["smiles"]]]
                        if f is not None:
                            ci = len(vpos)
                            c_fp[j, ci], c_dc[j, ci], c_fg[j, ci], c_ms[j, ci], c_mk[j, ci] = f[0], f[1], f[2], np.float32(f[3]), True
                            vpos.append(pos)
                    batch_vpos.append(vpos)
                with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                    sl_t = model(
                        pmz, pit, pmk, prec, aid, im, ii, cev, np_o, torch.zeros(bs, device=device),
                        torch.from_numpy(c_fp).to(device), torch.from_numpy(c_dc).to(device),
                        torch.from_numpy(c_fg).to(device), torch.from_numpy(c_ms).to(device),
                        torch.from_numpy(c_mk).to(device),
                    )["set_logits"].float().cpu().numpy()
                for j, (m, _) in enumerate(chunk):
                    for ci, pos in enumerate(batch_vpos[j]):
                        u_acc[m][pos] += float(sl_t[j, ci])
                        u_cnt[m][pos] += 1

        union_scores = {}
        for m in mol_cands:
            arr = np.full(len(mol_cands[m]), np.nan, dtype=np.float64)
            oku = u_cnt[m] > 0
            arr[oku] = u_acc[m][oku] / u_cnt[m][oku]
            union_scores[m] = arr

        del model, ck
        torch.cuda.empty_cache()
        print(f"[w189-sb IsoRankX {tag}] Stage B1b (union65 set_logits) done in {time.time() - t_iset:.1f}s", flush=True)
        return union_scores

    iso_w184_union = _run_iso_union_set(iso_w184_ckpt_p, "w184")
    iso_s2_union = _run_iso_union_set(iso_s2_ckpt_p, "w190_s2")
    del iso_feats
    gc.collect()

    # ---------------- Stage B3: Dual FIORA 70/30 on shortlist (c2 + top40 widened) ----------------
    t_f0 = time.time()
    fiora_root = fiora_zs_state.resolve().parent.parent
    site_dir = Path("/tmp/fiora_site")
    site_dir.mkdir(parents=True, exist_ok=True)
    pure_whls = [str(w) for w in sorted(fiora_root.rglob("*.whl")) if "py3-none-any" in w.name]
    if pure_whls and not (site_dir / ".w189_ok").is_file():
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(site_dir), *pure_whls],
            check=True,
        )
        (site_dir / ".w189_ok").write_text("ok\n")
    if str(site_dir) not in sys.path:
        sys.path.insert(0, str(site_dir))
    fiora_src_dir = str(sorted(fiora_root.rglob("FioraModel.py"), key=lambda p: (len(p.parts), str(p)))[0].resolve().parent.parent.parent)
    if fiora_src_dir not in sys.path:
        sys.path.insert(0, fiora_src_dir)

    from torch_geometric.data import Batch, Data
    from fiora.GNN.FioraModel import FioraModel
    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
    from fiora.MOL.Metabolite import Metabolite
    from fiora.MOL.constants import DEFAULT_MODE_MAP

    def patch_edge_module(m_net):
        ep = m_net.edge_module
        def fixed_concat_node_pairs(self, X, batch):
            src, dst = batch["edge_index"]
            node_pairs = torch.cat([X[src], X[dst]], dim=1)
            if self.subgraph_features:
                num_edges = batch.edge_index.size(1)
                edge_batch_map = batch.batch[src]
                ptr_off = batch.ptr[edge_batch_map].unsqueeze(1)
                raw_l, raw_r = batch.subgraph_idx_left, batch.subgraph_idx_right
                left_flat, right_flat = (raw_l + ptr_off).flatten(), (raw_r + ptr_off).flatten()
                left_mask, right_mask = (raw_l >= 0).flatten(), (raw_r >= 0).flatten()
                left_b = torch.arange(num_edges, device=X.device).repeat_interleave(raw_l.size(1))
                right_b = torch.arange(num_edges, device=X.device).repeat_interleave(raw_r.size(1))
                pooled_left = torch.zeros(num_edges, X.size(1), device=X.device, dtype=X.dtype)
                pooled_right = torch.zeros(num_edges, X.size(1), device=X.device, dtype=X.dtype)
                if left_mask.any():
                    pooled_left = self.pooling_func(X[left_flat[left_mask]], left_b[left_mask], size=num_edges)
                if right_mask.any():
                    pooled_right = self.pooling_func(X[right_flat[right_mask]], right_b[right_mask], size=num_edges)
                node_pairs = torch.cat([node_pairs, torch.cat([pooled_left, pooled_right], dim=1), batch["edge_elem_comp"]], dim=1)
            return node_pairs
        ep.concat_node_pairs = types.MethodType(fixed_concat_node_pairs, ep)

    base_pt = str(fiora_zs_state).replace("_state.pt", ".pt")
    model_zs = FioraModel.load_from_state_dict(base_pt).eval().to(device)
    patch_edge_module(model_zs)
    model_ft = FioraModel.load_from_state_dict(base_pt)
    patch_edge_module(model_ft)
    model_ft.load_state_dict(torch.load(fiora_ft_ckpt, map_location="cpu", weights_only=False)["model_state"], strict=True)
    model_ft.eval().to(device)

    sets = model_zs.model_params["setup_features_categorical_set"]
    node_enc = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond_enc = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
    setup_enc = CovariateFeatureEncoder(
        feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
        sets_overwrite=sets,
    )
    rt_enc = CovariateFeatureEncoder(feature_list=["molecular_weight", "precursor_mode", "instrument"], sets_overwrite=sets)
    setup_enc.normalize_features["collision_energy"]["max"] = 100.0
    setup_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    rt_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    m_stride = len(DEFAULT_MODE_MAP) * 2

    def _weight_entropy(p):
        p = p / p.sum()
        s = float(-np.sum(p * np.log(p)))
        if s < 3.0:
            p = p ** (0.25 + 0.25 * s)
            p = p / p.sum()
        return p

    def entropy_sim(mz1, i1, mz2, i2, tol=0.02):
        if len(mz1) == 0 or len(mz2) == 0:
            return 0.0
        a, b = _weight_entropy(np.asarray(i1, dtype=np.float64)), _weight_entropy(np.asarray(i2, dtype=np.float64))
        used, ua, merged = np.zeros(len(mz2), dtype=bool), np.zeros(len(mz1), dtype=bool), []
        for i in np.argsort(-a):
            j0, j1 = int(np.searchsorted(mz2, mz1[i] - tol)), int(np.searchsorted(mz2, mz1[i] + tol, "right"))
            best, bj = -1.0, -1
            for j in range(j0, j1):
                if not used[j] and b[j] > best:
                    best, bj = float(b[j]), j
            if bj >= 0:
                used[bj], ua[i] = True, True
                merged.append(float(a[i] + b[bj]))
        rest = np.concatenate([a[~ua], b[~used], np.asarray(merged, dtype=np.float64)])
        ab = rest / 2.0
        ab = ab[ab > 0.0]
        sa = float(-np.sum(a[a > 0.0] * np.log(a[a > 0.0])))
        sb = float(-np.sum(b[b > 0.0] * np.log(b[b > 0.0])))
        sab = float(-np.sum(ab * np.log(ab)))
        return float(max(0.0, 1.0 - (2.0 * sab - sa - sb) / math.log(4.0)))

    def _featurize_fiora_smi(smi):
        try:
            m = Metabolite(smi)
            if not m.is_single_connected_structure():
                return None
            m.create_molecular_structure_graph()
            m.compute_graph_attributes(node_enc, bond_enc)
            if len(m.edges_as_tuples) == 0:
                return None
            m.fragment_MOL(depth=1)
            m.add_metadata({"name": "q", "collision_energy": 40.0, "instrument": "HCD", "precursor_mode": "[M+H]+"}, setup_enc, rt_enc)
            emap = m.fragmentation_tree.edge_map
            root = emap[None]
            slots = {}
            for pm in ("[M+H]+", "[M-H]-"):
                items = [(-1, float(root.mz[pm]), f"{root.smiles}//{pm}")]
                for ei, edge in enumerate(m.edges_as_tuples):
                    if edge[0] > edge[1]:
                        continue
                    fr = emap.get(edge)
                    if not fr:
                        continue
                    for side, off in (("left", 0), ("right", len(DEFAULT_MODE_MAP))):
                        f = fr.get(side)
                        if f:
                            for mode, midx in DEFAULT_MODE_MAP.items():
                                mstr = mode if pm == "[M+H]+" else mode.replace("]+", "]-")
                                items.append((ei * m_stride + ((midx + off) % m_stride), float(f.mz[mode]), f"{f.smiles}//{mstr}"))
                slots[pm] = items
            lv = int((m.subgraph_idx_left >= 0).sum(dim=1).max().item())
            rv = int((m.subgraph_idx_right >= 0).sum(dim=1).max().item())
            sw = max(1, lv, rv)
            return {
                "mol": m, "sub_w": sw, "x": m.node_features.to(torch.long),
                "edge_index": m.edges.t().contiguous().to(torch.long),
                "edge_type": m.edge_bond_types.to(torch.long),
                "edge_attr": m.bond_features.to(torch.long),
                "edge_elem_comp": m.subgraph_elem_comp.to(torch.float32),
                "sub_left": m.subgraph_idx_left[:, :sw].to(torch.long),
                "sub_right": m.subgraph_idx_right[:, :sw].to(torch.long),
                "slots": slots,
            }
        except Exception:
            return None

    def _probs_to_spec(probs, slots_add):
        mz_acc = {}
        for fidx, mz_val, annot in slots_add:
            inten = float(probs[-1] if fidx < 0 else probs[fidx])
            if inten > 0.001 or fidx < 0:
                k = (mz_val, annot)
                mz_acc[k] = mz_acc.get(k, 0.0) + inten
        if mz_acc:
            mzs = np.asarray([k[0] for k in mz_acc], dtype=np.float64)
            its = np.asarray(list(mz_acc.values()), dtype=np.float64)
            o = np.argsort(mzs)
            return mzs[o], its[o]
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    fiora_zs_scores = {m: np.full(len(mol_cands[m]), np.nan, dtype=np.float64) for m in mol_cands}
    fiora_ft_scores = {m: np.full(len(mol_cands[m]), np.nan, dtype=np.float64) for m in mol_cands}
    fiora_7030_scores = {m: np.full(len(mol_cands[m]), np.nan, dtype=np.float64) for m in mol_cands}

    f_mols = [m for m in mol_cands if m in fiora_specs]
    for cs in range(0, len(f_mols), 25):
        cmids = f_mols[cs : cs + 25]
        c_smis = sorted({mol_cands[m][pos]["smiles"] for m in cmids for pos in shortlist_pos[m]})
        ccache = {s: _featurize_fiora_smi(s) for s in c_smis}
        ccache = {s: v for s, v in ccache.items() if v is not None}
        queries = sorted({
            (mol_cands[m][pos]["smiles"], add, ce)
            for m in cmids for pos in shortlist_pos[m]
            if mol_cands[m][pos]["smiles"] in ccache
            for add, ce, _, _ in fiora_specs[m]
        })
        sim_zs, sim_ft = {}, {}
        with torch.no_grad():
            for s in range(0, len(queries), 64):
                ch = queries[s : s + 64]
                mw = max(ccache[smi]["sub_w"] for smi, _, _ in ch)
                dlist = []
                for smi, add, ce in ch:
                    c = ccache[smi]
                    m_obj = c["mol"]
                    m_obj.add_metadata({"name": "q", "collision_energy": float(ce), "instrument": "HCD", "precursor_mode": add}, setup_enc, rt_enc)
                    e = c["edge_index"].shape[1]
                    sw = c["sub_w"]
                    sl = torch.full((e, mw), -1, dtype=torch.long)
                    sr = torch.full((e, mw), -1, dtype=torch.long)
                    sl[:, :sw] = c["sub_left"]
                    sr[:, :sw] = c["sub_right"]
                    sg = m_obj.setup_features.to(torch.float32)
                    dlist.append(Data(
                        x=c["x"], edge_index=c["edge_index"], edge_type=c["edge_type"],
                        edge_attr=c["edge_attr"], edge_elem_comp=c["edge_elem_comp"],
                        subgraph_idx_left=sl, subgraph_idx_right=sr,
                        static_graph_features=sg, static_edge_features=sg.expand(e, -1).contiguous(),
                        static_rt_features=m_obj.rt_setup_features.to(torch.float32),
                    ))
                bdev = Batch.from_data_list(dlist).to(device)
                bz, bf = model_zs(bdev), model_ft(bdev)
                fpz, spz = bz["fragment_probs"].detach().cpu().numpy(), bz["segment_ptr"].detach().cpu().numpy()
                fpf, spf = bf["fragment_probs"].detach().cpu().numpy(), bf["segment_ptr"].detach().cpu().numpy()
                for i, (smi, add, ce) in enumerate(ch):
                    sa = ccache[smi]["slots"][add]
                    sim_zs[(smi, add, ce)] = _probs_to_spec(fpz[spz[i] : spz[i + 1]], sa)
                    sim_ft[(smi, add, ce)] = _probs_to_spec(fpf[spf[i] : spf[i + 1]], sa)
        for m in cmids:
            sps = fiora_specs[m]
            for pos in shortlist_pos[m]:
                smi = mol_cands[m][pos]["smiles"]
                if smi not in ccache:
                    continue
                zvals, fvals = [], []
                for add, ce, mz_q, it_q in sps:
                    pm0, pi0 = sim_zs.get((smi, add, ce), (np.zeros(0), np.zeros(0)))
                    pm1, pi1 = sim_ft.get((smi, add, ce), (np.zeros(0), np.zeros(0)))
                    zvals.append(entropy_sim(mz_q, it_q, pm0, pi0, tol=0.02))
                    fvals.append(entropy_sim(mz_q, it_q, pm1, pi1, tol=0.02))
                s0 = float(np.mean(zvals))
                s1 = float(np.mean(fvals))
                fiora_zs_scores[m][pos] = s0
                fiora_ft_scores[m][pos] = s1
                fiora_7030_scores[m][pos] = 0.70 * s0 + 0.30 * s1
        ccache.clear()
        done_m = min(cs + 25, len(f_mols))
        if done_m % 50 == 0 or done_m == len(f_mols):
            print(f"[w189-sb FIORA] {done_m}/{len(f_mols)} mols ({time.time() - t_f0:.1f}s)", flush=True)

    print(f"[w189-sb FIORA] Stage B3 done in {time.time() - t_f0:.1f}s", flush=True)

    # 4. Flatten and save wide scores parquet
    flat_rows = []
    for m, cl in mol_cands.items():
        ibi1, ic21, iun1 = iso_w184_bi[m], iso_w184_c2[m], iso_w184_union[m]
        ibi2, ic22, iun2 = iso_s2_bi[m], iso_s2_c2[m], iso_s2_union[m]
        sgx = sgx_scores[m]
        fzs, fft, f73 = fiora_zs_scores[m], fiora_ft_scores[m], fiora_7030_scores[m]
        sl_set = in_shortlist35[m]
        for pos, row in enumerate(cl):
            out_r = dict(row)
            out_r["in_shortlist35"] = bool(pos in sl_set)
            out_r["iso_bi"] = float(ibi1[pos]) if np.isfinite(ibi1[pos]) else np.nan
            out_r["iso_c2_set"] = float(ic21[pos]) if np.isfinite(ic21[pos]) else np.nan
            out_r["iso_union_set"] = float(iun1[pos]) if np.isfinite(iun1[pos]) else np.nan
            out_r["iso_s2_bi"] = float(ibi2[pos]) if np.isfinite(ibi2[pos]) else np.nan
            out_r["iso_s2_c2_set"] = float(ic22[pos]) if np.isfinite(ic22[pos]) else np.nan
            out_r["iso_s2_union_set"] = float(iun2[pos]) if np.isfinite(iun2[pos]) else np.nan
            out_r["sgx_total"] = float(sgx[pos]) if np.isfinite(sgx[pos]) else np.nan
            out_r["fiora_zs"] = float(fzs[pos]) if np.isfinite(fzs[pos]) else np.nan
            out_r["fiora_ft"] = float(fft[pos]) if np.isfinite(fft[pos]) else np.nan
            out_r["fiora_7030"] = float(f73[pos]) if np.isfinite(f73[pos]) else np.nan
            flat_rows.append(out_r)

    out_pq = WORK / "w189_eval391_wide_scores.parquet"
    pd.DataFrame(flat_rows).to_parquet(out_pq, index=False)
    aud = {
        "n_mols": len(mol_cands),
        "n_pairs": len(flat_rows),
        "n_uniq_smiles": len(uniq_smiles),
        "sgx_chunk_diff_fp32": chunk_diff_fp32,
        "sgx_chunk_diff_fp16": chunk_diff_fp16,
        "sgx_tasks": len(chunk_tasks),
        "fiora_mols": len(f_mols),
        "total_seconds": round(time.time() - t0, 2),
        "parquet_mb": round(out_pq.stat().st_size / 1e6, 3),
    }
    (WORK / "w189_stageb_audit.json").write_text(json.dumps(aud, indent=2) + "\n")
    print(f"[w189-sb DONE] {json.dumps(aud)}", flush=True)


if __name__ == "__main__":
    main()
'''

ENTRY_TEMPLATE = '''import base64, lzma, os, subprocess, sys
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working/w189_stageb_code")
WORK.mkdir(parents=True, exist_ok=True)

try:
    from rdkit import rdBase
    rk_ver = rdBase.rdkitVersion
except ImportError:
    rk_ver = None
if rk_ver != "2026.03.3":
    if os.environ.get("W189_RDKIT_RESTARTED"):
        raise RuntimeError(f"Expected RDKit 2026.03.3, got {rk_ver}")
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = next(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(whl)], check=True)
    os.environ["W189_RDKIT_RESTARTED"] = "1"
    os.execv(sys.executable, [sys.executable, __file__])

(WORK / "stageb_worker.py").write_bytes(lzma.decompress(base64.b85decode(__WORKER_PAYLOAD__)))
sys.path.insert(0, str(WORK))
if __name__ == "__main__":
    import stageb_worker
    stageb_worker.main()
'''


def build(out_dir: Path, owner: str = "zhuating") -> None:
    payload = base64.b85encode(lzma.compress(STAGEB_WORKER.encode("utf-8"))).decode("ascii")
    code = ENTRY_TEMPLATE.replace("__WORKER_PAYLOAD__", repr(payload))
    compile(STAGEB_WORKER, "stageb_worker.py", "exec")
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
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
        "docker_image": GPU_IMAGE,
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel",
            f"{owner}/enveda-075-w189-stageb-inputs",
            f"{owner}/enveda-075-phase3-weights-v2",
            "ahmedberatozer/casmi26-fiora-os-v1",
        ],
        "kernel_sources": [
            "zhuating/enveda-075-wave170-leakfree-shards",
        ],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Built:", meta["id"], sha256(code.encode()).hexdigest(), "bytes=", len(code), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("/private/tmp/work_m2/w189_stageb_zhuating"))
    p.add_argument("--owner", type=str, default="zhuating")
    args = p.parse_args()
    build(args.out, owner=args.owner)


if __name__ == "__main__":
    main()
