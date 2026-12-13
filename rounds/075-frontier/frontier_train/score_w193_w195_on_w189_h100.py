"""Unified H100 scorer for Wave-193 (SpecGraphX Seed 2) and Wave-195 (GraphSpecFormer) on Wave-189 eval391_test."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _sgx_worker(smi: str):
    import specgraphx_model as m
    try:
        return m.featurize_molecule(smi)
    except Exception:
        return None


def _gsf_worker(smi: str):
    import graphspecformer_model as m
    try:
        mol = m.canonical_parent(smi)
        feat = m.fragment_features(mol)
        counts = feat.pop("counts")
        feat["hco"] = counts[:, [1, 6, 8]]
        return feat
    except Exception:
        return None


def score_sgx(args, df_scores: pd.DataFrame, te_df: pd.DataFrame, device: torch.device) -> np.ndarray:
    import specgraphx_model as sgx_mod

    uniq_smiles = sorted(df_scores["smiles"].astype(str).unique())
    smi_to_uidx = {s: i for i, s in enumerate(uniq_smiles)}
    t_f = time.time()
    n_w = min(args.workers, os.cpu_count() or 2)
    with ProcessPoolExecutor(n_w, mp_context=mp.get_context("fork")) as pool:
        feats = list(pool.map(_sgx_worker, uniq_smiles, chunksize=256))
    valid = np.array([f is not None for f in feats], dtype=bool)
    print(f"[score-sgx] Featurized {int(valid.sum())}/{len(uniq_smiles)} SMILES (w={n_w}) in {time.time() - t_f:.1f}s", flush=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = sgx_mod.SpecGraphXAllAdduct().to(device)
    model.load_state_dict(ck["model_state"], strict=True)
    model.eval()
    bit_shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    sgx_specs = {}
    for r in te_df.itertuples(index=False):
        mid = str(r.molecule_id)
        pk_s, ln_s, mt_s, aid_s, iid_s, ft_s = sgx_mod.extract_spectrum_features(
            r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), str(r.adduct),
            r.ionization_mode, r.collision_energy_ev, None, r.instrument_type,
        )
        if ln_s > 0:
            sgx_specs.setdefault(mid, []).append((pk_s, ln_s, mt_s, aid_s, iid_s, ft_s))

    mol_groups = {}
    for mid, g in df_scores.groupby("molecule_id", sort=False):
        mol_groups[str(mid)] = {
            "row_idx": g.index.to_numpy(dtype=np.int64),
            "smiles": g["smiles"].astype(str).tolist(),
        }

    def _collate(feat_lists):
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
        nb = device.type == "cuda"
        pk = torch.from_numpy(fp).to(device, non_blocking=nb)
        fb = ((pk.unsqueeze(-1) >> bit_shifts) & 1).reshape(bs * mk, -1)[:, : sgx_mod.FP_BITS].to(torch.float32).view(bs, mk, sgx_mod.FP_BITS)
        return {
            "node_cats": torch.from_numpy(nc).to(device, non_blocking=nb),
            "node_cont": torch.from_numpy(no).to(device, non_blocking=nb),
            "node_mask": torch.from_numpy(nm).to(device, non_blocking=nb),
            "edge_uv": torch.from_numpy(eu).to(device, non_blocking=nb),
            "edge_feats": torch.from_numpy(ef).to(device, non_blocking=nb),
            "edge_mask": torch.from_numpy(em).to(device, non_blocking=nb),
            "fp_bits": fb,
            "comp_vec": torch.from_numpy(cv).to(device, non_blocking=nb),
            "cand_mask": torch.from_numpy(cm).to(device, non_blocking=nb),
        }

    m0 = next(m for m in mol_groups if sgx_specs.get(m))
    sp0 = sgx_specs[m0][0]
    fl0 = [feats[smi_to_uidx[s]] for s in mol_groups[m0]["smiles"][:20] if feats[smi_to_uidx[s]] is not None]
    with torch.no_grad():
        mb_f, mb_1, mb_2 = _collate([fl0]), _collate([fl0[:10]]), _collate([fl0[10:]])
        p_t = torch.from_numpy(sp0[0][None]).to(device)
        l_t = torch.tensor([sp0[1]], dtype=torch.long, device=device)
        mt_t = torch.from_numpy(sp0[2][None]).to(device)
        a_t = torch.tensor([sp0[3]], dtype=torch.long, device=device)
        i_t = torch.tensor([sp0[4]], dtype=torch.long, device=device)
        f_t = torch.from_numpy(sp0[5][None]).to(device)

        def _ev(mb, fp16: bool):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(fp16 and device.type == "cuda")):
                return model(
                    p_t, l_t, mt_t, a_t, i_t,
                    mb["node_cats"], mb["node_cont"], mb["node_mask"],
                    mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
                    mb["fp_bits"], mb["comp_vec"],
                    cand_mask=mb["cand_mask"], fwd_target=f_t, augment=False,
                )["total"].float().cpu().numpy()[0]

        dfp32 = float(np.max(np.abs(_ev(mb_f, False) - np.concatenate([_ev(mb_1, False), _ev(mb_2, False)]))))
        dfp16 = float(np.max(np.abs(_ev(mb_f, True) - np.concatenate([_ev(mb_1, True), _ev(mb_2, True)]))))
        assert dfp32 < 1e-4, f"SGX fp32 chunk diff: {dfp32}"
        assert dfp16 < 3e-2, f"SGX fp16 chunk diff: {dfp16}"
    print(f"[score-sgx VERIFIED] chunk_diff_fp32={dfp32:.3e} fp16={dfp16:.3e}", flush=True)

    tasks = []
    for m, gd in mol_groups.items():
        sps = sgx_specs.get(m, [])
        if not sps:
            continue
        v_items = [(gd["row_idx"][k], feats[smi_to_uidx[s]]) for k, s in enumerate(gd["smiles"]) if feats[smi_to_uidx[s]] is not None]
        for c0 in range(0, len(v_items), 45):
            chunk = v_items[c0 : c0 + 45]
            r_sub = [x[0] for x in chunk]
            f_sub = [x[1] for x in chunk]
            for sp in sps:
                tasks.append((sp, r_sub, f_sub))

    acc = np.zeros(len(df_scores), dtype=np.float64)
    cnt = np.zeros(len(df_scores), dtype=np.int32)
    t_sc = time.time()
    with torch.no_grad():
        for start in range(0, len(tasks), 32):
            ch = tasks[start : start + 32]
            pks = torch.from_numpy(np.stack([it[0][0] for it in ch])).to(device, non_blocking=True)
            lns = torch.from_numpy(np.asarray([it[0][1] for it in ch], dtype=np.int64)).to(device, non_blocking=True)
            mts = torch.from_numpy(np.stack([it[0][2] for it in ch])).to(device, non_blocking=True)
            aids = torch.from_numpy(np.asarray([it[0][3] for it in ch], dtype=np.int64)).to(device, non_blocking=True)
            iids = torch.from_numpy(np.asarray([it[0][4] for it in ch], dtype=np.int64)).to(device, non_blocking=True)
            fts = torch.from_numpy(np.stack([it[0][5] for it in ch])).to(device, non_blocking=True)
            mb = _collate([it[2] for it in ch])
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                sc_np = model(
                    pks, lns, mts, aids, iids,
                    mb["node_cats"], mb["node_cont"], mb["node_mask"],
                    mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
                    mb["fp_bits"], mb["comp_vec"],
                    cand_mask=mb["cand_mask"], fwd_target=fts, augment=False,
                )["total"].float().cpu().numpy()
            for j, (_, r_sub, _) in enumerate(ch):
                for ci, r_abs in enumerate(r_sub):
                    acc[r_abs] += float(sc_np[j, ci])
                    cnt[r_abs] += 1
    print(f"[score-sgx] Scored {(cnt>0).sum()}/{len(df_scores)} pairs in {time.time() - t_sc:.1f}s", flush=True)
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)


def score_gsf(args, df_scores: pd.DataFrame, te_df: pd.DataFrame, device: torch.device) -> np.ndarray:
    import graphspecformer_model as gsf_mod

    uniq_smiles = sorted(df_scores["smiles"].astype(str).unique())
    smi_to_uidx = {s: i for i, s in enumerate(uniq_smiles)}
    t_f = time.time()
    n_w = min(args.workers, os.cpu_count() or 2)
    with ProcessPoolExecutor(n_w, mp_context=mp.get_context("fork")) as pool:
        feats = list(pool.map(_gsf_worker, uniq_smiles, chunksize=256))
    valid_u = np.array([f is not None for f in feats], dtype=bool)
    u_to_vidx = np.full(len(uniq_smiles), -1, dtype=np.int64)
    v_feats = [f for f in feats if f is not None]
    v_indices = np.flatnonzero(valid_u)
    for k, ui in enumerate(v_indices):
        u_to_vidx[ui] = k
    print(f"[score-gsf] Featurized {len(v_feats)}/{len(uniq_smiles)} SMILES (w={n_w}) in {time.time() - t_f:.1f}s", flush=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = gsf_mod.GraphSpecFormer().to(device)
    model.load_state_dict(ck["model_state"], strict=True)
    model.eval()

    # Encode all unique valid molecules once
    mo_all = {}
    t_m = time.time()
    amp_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.no_grad():
        for start in range(0, len(v_feats), 512):
            sub = v_feats[start : start + 512]
            mol_b = {}
            for k in sub[0]:
                arr = np.stack([f[k] for f in sub])
                t = torch.from_numpy(arr).to(device)
                if k == "x" and amp_bf16:
                    t = t.to(torch.bfloat16)
                mol_b[k] = t
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
                enc = model.encode_molecules(mol_b)
            for k, val in enc.items():
                mo_all.setdefault(k, []).append(val.cpu())
    mo_cpu = {k: torch.cat(vs, dim=0) for k, vs in mo_all.items()}
    print(f"[score-gsf] Encoded {len(v_feats)} molecules in {time.time() - t_m:.1f}s", flush=True)

    # Prepare spectra per molecule with adduct-first balancing weights
    mol_scans = {}
    for r in te_df.itertuples(index=False):
        pk, mt, aid, iid = gsf_mod.extract_spectrum_features(
            r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), str(r.adduct),
            r.ionization_mode, r.collision_energy_ev, None, r.instrument_type,
        )
        if pk[0, 1] <= 0:
            continue
        mid = str(r.molecule_id)
        group = aid if aid != 0 else ("".join(str(r.adduct).split()), int(mt[2]))
        mol_scans.setdefault(mid, []).append((pk, mt, aid, iid, group))

    # Equivariance / chunk-independence check strictly in fp32 (< 1e-4)
    m0 = next(m for m in mol_scans if len(mol_scans[m]) > 0)
    sp0_raw = mol_scans[m0][0]
    g0 = df_scores[df_scores["molecule_id"].astype(str) == m0]
    v0 = [int(u_to_vidx[smi_to_uidx[s]]) for s in g0["smiles"].astype(str) if u_to_vidx[smi_to_uidx[s]] >= 0][:20]
    with torch.no_grad():
        sc_t = {
            "peaks": torch.from_numpy(sp0_raw[0][None]).to(device),
            "meta": torch.from_numpy(sp0_raw[1][None]).to(device),
            "adduct": torch.tensor([sp0_raw[2]], dtype=torch.long, device=device),
            "instr": torch.tensor([sp0_raw[3]], dtype=torch.long, device=device),
        }
        sp_e = model.encode_spectrum(sc_t, augment=False)
        mo_0 = {k: v[v0].to(device).float() if v.is_floating_point() else v[v0].to(device) for k, v in mo_cpu.items()}
        idx_f = torch.arange(len(v0), device=device).unsqueeze(0)
        s_full = model.score_encoded(sp_e, mo_0, idx_f)["total"].float().cpu().numpy()[0]
        s_h1 = model.score_encoded(sp_e, mo_0, idx_f[:, :10])["total"].float().cpu().numpy()[0]
        s_h2 = model.score_encoded(sp_e, mo_0, idx_f[:, 10:])["total"].float().cpu().numpy()[0]
        dfp32 = float(np.max(np.abs(s_full - np.concatenate([s_h1, s_h2]))))
        assert dfp32 < 1e-4, f"GSF fp32 chunk diff: {dfp32}"
    print(f"[score-gsf VERIFIED] fp32_chunk_diff={dfp32:.3e} (<1e-4)", flush=True)

    out_scores = np.full(len(df_scores), np.nan, dtype=np.float64)
    t_sc = time.time()
    with torch.no_grad():
        for mid, g in df_scores.groupby("molecule_id", sort=False):
            mid = str(mid)
            sps = mol_scans.get(mid, [])
            if not sps:
                continue
            r_idx = g.index.to_numpy(dtype=np.int64)
            v_loc = np.array([u_to_vidx[smi_to_uidx[s]] for s in g["smiles"].astype(str)], dtype=np.int64)
            ok = v_loc >= 0
            if not ok.any():
                continue
            v_ok = v_loc[ok]
            r_ok = r_idx[ok]

            # Adduct-first weighting matching train_graphspecformer_h100.py prepare_scans
            grp_counts = {}
            for s in sps:
                grp_counts[s[4]] = grp_counts.get(s[4], 0) + 1
            n_adducts = len(grp_counts)
            w_s = np.array([1.0 / (n_adducts * grp_counts[s[4]]) for s in sps], dtype=np.float64)

            sc_m = {
                "peaks": torch.from_numpy(np.stack([s[0] for s in sps])).to(device),
                "meta": torch.from_numpy(np.stack([s[1] for s in sps])).to(device),
                "adduct": torch.tensor([s[2] for s in sps], dtype=torch.long, device=device),
                "instr": torch.tensor([s[3] for s in sps], dtype=torch.long, device=device),
            }
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
                sp_e = model.encode_spectrum(sc_m, augment=False)
                mo_m = {k: v[v_ok].to(device) for k, v in mo_cpu.items()}
                n_scans = len(sps)
                n_cands = len(v_ok)
                step_c = max(1, 512 // max(n_scans, 1))
                parts = []
                for c0 in range(0, n_cands, step_c):
                    c_ix = torch.arange(c0, min(c0 + step_c, n_cands), device=device).unsqueeze(0).expand(n_scans, -1)
                    parts.append(model.score_encoded(sp_e, mo_m, c_ix)["total"].float().cpu().numpy())
                mat = np.concatenate(parts, axis=1)  # (n_scans, n_cands)
            out_scores[r_ok] = (w_s[:, None] * mat).sum(axis=0)

    print(f"[score-gsf] Scored {int(np.isfinite(out_scores).sum())}/{len(df_scores)} pairs in {time.time() - t_sc:.1f}s", flush=True)
    return out_scores


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["sgx", "gsf"], required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--eval-test", type=Path, default=Path("/content/w191_score/eval_391_test.parquet"))
    p.add_argument("--wide-scores", type=Path, default=Path("/content/w191_score/w189_eval391_wide_scores.parquet"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--col-name", type=str, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    te_df = pd.read_parquet(args.eval_test)
    df_scores = pd.read_parquet(args.wide_scores)
    assert len(te_df) == 838 and len(df_scores) == 74970, (len(te_df), len(df_scores))

    vals = score_sgx(args, df_scores, te_df, device) if args.model == "sgx" else score_gsf(args, df_scores, te_df, device)
    out_df = pd.DataFrame({
        "molecule_id": df_scores["molecule_id"].values,
        "smiles": df_scores["smiles"].values,
        args.col_name: vals,
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)
    print(f"[DONE] Wrote {len(out_df)} rows ({args.col_name} finite={int(np.isfinite(vals).sum())}) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
