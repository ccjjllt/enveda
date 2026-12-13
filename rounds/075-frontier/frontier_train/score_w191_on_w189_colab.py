"""Score Wave-191 IsoRankX-Seed3 on real-CE Wave-189 eval_391_test.parquet using Colab T4.

Exact parity with build_w189_stageb_score.py Stage B1 + Stage B1b:
- Uses real CE & full peaks from eval_391_test.parquet
- Computes iso_s3_bi across all 74,970 candidate pairs, iso_s3_c2_set on in_c2,
  and iso_s3_union_set on (in_c2 | in_shortlist35)
- Verifies fp32 permutation equivariance (< 1e-4) and bi_logits consistency (< 5e-2)
"""
from __future__ import annotations

import importlib.util
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

BASE_DIR = Path("/content/w191_score")

_ISO_MOD = None


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _init_iso_pool(mod_path_str: str) -> None:
    global _ISO_MOD
    _ISO_MOD = load_mod("w191_iso_pool", Path(mod_path_str))


def _iso_featurize_pool(smi: str):
    return _ISO_MOD.featurize_molecule(smi)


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


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else None
    print(f"[w191-score] device={device} amp_dtype={amp_dtype}", flush=True)

    iso_mod_p = BASE_DIR / "isorankx_model.py"
    ckpt_p = BASE_DIR / "best_isorankx_s3.pt"
    te_df = pd.read_parquet(BASE_DIR / "eval_391_test.parquet")
    df_scores = pd.read_parquet(BASE_DIR / "w189_eval391_wide_scores.parquet")
    assert len(te_df) == 838 and len(df_scores) == 74970, (len(te_df), len(df_scores))

    iso_mod = load_mod("w191_isorankx_model", iso_mod_p)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model = iso_mod.IsoRankXNet(**ck["config"])
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=True)
    print(f"[w191-score] Loaded checkpoint config={ck['config']}", flush=True)

    # Group candidate table preserving exact row indices in df_scores
    mol_groups = {}
    for mid, g in df_scores.groupby("molecule_id", sort=False):
        mol_groups[str(mid)] = {
            "row_idx": g.index.to_numpy(dtype=np.int64),
            "smiles": g["smiles"].astype(str).tolist(),
            "in_c2": g["in_c2"].to_numpy(dtype=bool),
            "in_shortlist35": g["in_shortlist35"].to_numpy(dtype=bool),
        }

    uniq_smiles = sorted(df_scores["smiles"].astype(str).unique())
    smi_to_uidx = {s: i for i, s in enumerate(uniq_smiles)}
    n_u = len(uniq_smiles)

    # Run fork Pool BEFORE model.to(device) (CUDA fork safety!)
    t_f = time.time()
    n_workers = min(8, os.cpu_count() or 2)
    ctx = mp.get_context("fork")
    with ctx.Pool(n_workers, initializer=_init_iso_pool, initargs=(str(iso_mod_p),)) as pool:
        iso_feats = pool.map(_iso_featurize_pool, uniq_smiles, chunksize=512)
    iso_valid = np.array([f is not None for f in iso_feats], dtype=bool)
    print(f"[w191-score] Featurized {int(iso_valid.sum())}/{n_u} SMILES (workers={n_workers}) in {time.time() - t_f:.1f}s", flush=True)

    model.eval().to(device)

    iso_specs = {}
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

    spec_list = [(m, sp) for m in mol_groups for sp in iso_specs.get(m, [])]
    dtype_enc = amp_dtype if amp_dtype is not None else torch.float32

    # Encode all unique SMILES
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

    # Equivariance check in fp32
    m0 = next(iter(mol_groups))
    sp0 = iso_specs[m0][0]
    g0 = mol_groups[m0]
    c2_pos0 = np.flatnonzero(g0["in_c2"])[:20]
    v_f0 = [iso_feats[smi_to_uidx[g0["smiles"][p]]] for p in c2_pos0]
    k0 = len(v_f0)
    fp0 = np.stack([f[0] for f in v_f0])[None]
    dc0 = np.stack([f[1] for f in v_f0])[None]
    fg0 = np.stack([f[2] for f in v_f0])[None]
    ms0 = np.asarray([f[3] for f in v_f0], dtype=np.float32)[None]
    mk0 = np.ones((1, k0), dtype=bool)
    perm = np.random.default_rng(123).permutation(k0)
    with torch.no_grad():
        out_a = model(
            torch.from_numpy(sp0[0][None]).to(device), torch.from_numpy(sp0[1][None]).to(device),
            torch.from_numpy(sp0[2][None]).to(device), torch.tensor([sp0[4]], device=device),
            torch.tensor([sp0[5]], device=device), torch.tensor([sp0[6]], device=device),
            torch.tensor([sp0[7]], device=device), torch.from_numpy(sp0[8][None]).float().to(device),
            torch.tensor([sp0[3]], device=device), torch.zeros(1, device=device),
            torch.from_numpy(fp0).to(device), torch.from_numpy(dc0).to(device),
            torch.from_numpy(fg0).to(device), torch.from_numpy(ms0).to(device),
            torch.from_numpy(mk0).to(device),
        )["set_logits"].float().cpu().numpy()[0]
        out_b = model(
            torch.from_numpy(sp0[0][None]).to(device), torch.from_numpy(sp0[1][None]).to(device),
            torch.from_numpy(sp0[2][None]).to(device), torch.tensor([sp0[4]], device=device),
            torch.tensor([sp0[5]], device=device), torch.tensor([sp0[6]], device=device),
            torch.tensor([sp0[7]], device=device), torch.from_numpy(sp0[8][None]).float().to(device),
            torch.tensor([sp0[3]], device=device), torch.zeros(1, device=device),
            torch.from_numpy(fp0[:, perm]).to(device), torch.from_numpy(dc0[:, perm]).to(device),
            torch.from_numpy(fg0[:, perm]).to(device), torch.from_numpy(ms0[:, perm]).to(device),
            torch.from_numpy(mk0[:, perm]).to(device),
        )["set_logits"].float().cpu().numpy()[0]
    equiv_diff = float(np.max(np.abs(out_a[perm] - out_b)))
    assert equiv_diff < 1e-4, f"Equivariance failed: {equiv_diff}"
    print(f"[w191-score] Verified fp32 permutation equivariance max_diff={equiv_diff:.3e}", flush=True)

    # Score bi + c2_set
    n_rows = len(df_scores)
    bi_acc = np.zeros(n_rows, dtype=np.float64)
    bi_cnt = np.zeros(n_rows, dtype=np.int32)
    c2_acc = np.zeros(n_rows, dtype=np.float64)
    c2_cnt = np.zeros(n_rows, dtype=np.int32)
    u_acc = np.zeros(n_rows, dtype=np.float64)
    u_cnt = np.zeros(n_rows, dtype=np.int32)

    max_c2_k = max(int(v["in_c2"].sum()) for v in mol_groups.values())
    max_u_k = max(int((v["in_c2"] | v["in_shortlist35"]).sum()) for v in mol_groups.values())

    with torch.no_grad():
        for start in range(0, len(spec_list), 64):
            chunk = spec_list[start : start + 64]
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

            with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                z_spec, H_peaks, _ = model.encode_spectra(
                    pmz, pit, pmk, prec, aid, im, ii, cev, np_o, torch.zeros(bs, device=device)
                )
            zs_bi = F.normalize(model.spec_bi(z_spec.float()), dim=-1)

            for j, (m, _) in enumerate(chunk):
                gd = mol_groups[m]
                uidxs = np.array([smi_to_uidx[s] for s in gd["smiles"]], dtype=np.int64)
                ok_u = iso_valid[uidxs]
                if ok_u.any():
                    sc_bi = ((zs_bi[j : j + 1] @ zm_bi_dev[torch.from_numpy(uidxs[ok_u]).to(device)].T).squeeze(0) * iso_scale).cpu().numpy()
                    ridx = gd["row_idx"][ok_u]
                    bi_acc[ridx] += sc_bi
                    bi_cnt[ridx] += 1

            # c2_set
            c_fp = np.zeros((bs, max_c2_k, 512), dtype=np.uint8)
            c_dc = np.zeros((bs, max_c2_k, 32), dtype=np.float32)
            c_fg = np.zeros((bs, max_c2_k, 48), dtype=np.float32)
            c_ms = np.zeros((bs, max_c2_k), dtype=np.float32)
            c_mk = np.zeros((bs, max_c2_k), dtype=bool)
            b_rows = []
            for j, (m, _) in enumerate(chunk):
                gd = mol_groups[m]
                vr = []
                for loc_i in np.flatnonzero(gd["in_c2"]):
                    f = iso_feats[smi_to_uidx[gd["smiles"][loc_i]]]
                    if f is not None:
                        ci = len(vr)
                        c_fp[j, ci], c_dc[j, ci], c_fg[j, ci], c_ms[j, ci], c_mk[j, ci] = f[0], f[1], f[2], np.float32(f[3]), True
                        vr.append((gd["row_idx"][loc_i], gd["smiles"][loc_i]))
                b_rows.append(vr)
            with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                sl_t, bl_t, _, _ = model.score_candidates(
                    z_spec, H_peaks, pmz, pit, pmk, prec,
                    torch.from_numpy(c_fp).to(device), torch.from_numpy(c_dc).to(device),
                    torch.from_numpy(c_fg).to(device), torch.from_numpy(c_ms).to(device),
                    torch.from_numpy(c_mk).to(device),
                )
            sl_np, bl_np = sl_t.float().cpu().numpy(), bl_t.float().cpu().numpy()
            for j in range(bs):
                for ci, (r_abs, smi) in enumerate(b_rows[j]):
                    c2_acc[r_abs] += float(sl_np[j, ci])
                    c2_cnt[r_abs] += 1
                    if start == 0 and j < 4:
                        exp_b = float((zs_bi[j] @ zm_bi_dev[smi_to_uidx[smi]]).item() * iso_scale)
                        assert abs(exp_b - float(bl_np[j, ci])) < 5e-2, (exp_b, bl_np[j, ci])

            # union_set (c2 | shortlist35) in same pass
            u_fp = np.zeros((bs, max_u_k, 512), dtype=np.uint8)
            u_dc = np.zeros((bs, max_u_k, 32), dtype=np.float32)
            u_fg = np.zeros((bs, max_u_k, 48), dtype=np.float32)
            u_ms = np.zeros((bs, max_u_k), dtype=np.float32)
            u_mk = np.zeros((bs, max_u_k), dtype=bool)
            u_rows = []
            for j, (m, _) in enumerate(chunk):
                gd = mol_groups[m]
                vr = []
                for loc_i in np.flatnonzero(gd["in_c2"] | gd["in_shortlist35"]):
                    f = iso_feats[smi_to_uidx[gd["smiles"][loc_i]]]
                    if f is not None:
                        ci = len(vr)
                        u_fp[j, ci], u_dc[j, ci], u_fg[j, ci], u_ms[j, ci], u_mk[j, ci] = f[0], f[1], f[2], np.float32(f[3]), True
                        vr.append(gd["row_idx"][loc_i])
                u_rows.append(vr)
            with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                usl_t, _, _, _ = model.score_candidates(
                    z_spec, H_peaks, pmz, pit, pmk, prec,
                    torch.from_numpy(u_fp).to(device), torch.from_numpy(u_dc).to(device),
                    torch.from_numpy(u_fg).to(device), torch.from_numpy(u_ms).to(device),
                    torch.from_numpy(u_mk).to(device),
                )
            usl_np = usl_t.float().cpu().numpy()
            for j in range(bs):
                for ci, r_abs in enumerate(u_rows[j]):
                    u_acc[r_abs] += float(usl_np[j, ci])
                    u_cnt[r_abs] += 1

    out_df = pd.DataFrame({
        "molecule_id": df_scores["molecule_id"].values,
        "smiles": df_scores["smiles"].values,
        "iso_s3_bi": np.where(bi_cnt > 0, bi_acc / np.maximum(bi_cnt, 1), np.nan),
        "iso_s3_c2_set": np.where(c2_cnt > 0, c2_acc / np.maximum(c2_cnt, 1), np.nan),
        "iso_s3_union_set": np.where(u_cnt > 0, u_acc / np.maximum(u_cnt, 1), np.nan),
    })
    out_p = Path("/content/w191_s3_scores.parquet")
    out_df.to_parquet(out_p, index=False)
    print(f"[w191-score DONE] rows={len(out_df)} c2_scored={(c2_cnt>0).sum()} u_scored={(u_cnt>0).sum()} elapsed={time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
