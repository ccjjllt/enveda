"""Strict Wave-151-ONLY (n=217) 5-fold CV analysis of SpecGraphX-boosted fusion & widened rescue.

ZERO leakage / ZERO blind peeking:
- Strictly filters to panel in {"e180121", "e18096"} and asserts 0 mb110/pluskal64 rows.
- Optionally inspects 2-seed IsoRankX (w190 s2 + w191 s3) when iso_s3_* columns are present.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

DEFAULT_PARQUET = Path("/private/tmp/work_m2/w189_stageb_out/w189_eval391_wide_scores.parquet")
DEFAULT_OUT = Path("/private/tmp/work_m2/w194_w151_cv_analysis.json")
ALLOWED_PANELS = {"e180121", "e18096"}


def mrr25_from_truth(is_truth: np.ndarray, order: np.ndarray) -> float:
    for rk, idx in enumerate(order[:25], start=1):
        if is_truth[idx]:
            return 1.0 / rk
    return 0.0


def zscore(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    ok = np.isfinite(arr)
    if int(ok.sum()) < 2:
        return np.zeros(len(arr), dtype=np.float64), False
    vals = arr[ok]
    mu = float(vals.mean())
    sd = float(vals.std())
    if sd <= 1e-6:
        return np.zeros(len(arr), dtype=np.float64), False
    return np.where(ok, (arr - mu) / sd, 0.0), True


def z_against_c2(all_vals: np.ndarray, c2_idx: np.ndarray) -> tuple[np.ndarray, bool]:
    cv = all_vals[c2_idx]
    ok = np.isfinite(cv)
    if int(ok.sum()) < 2:
        return np.zeros(len(all_vals), dtype=np.float64), False
    mu = float(cv[ok].mean())
    sd = float(cv[ok].std())
    if sd <= 1e-6:
        return np.zeros(len(all_vals), dtype=np.float64), False
    return np.where(np.isfinite(all_vals), (all_vals - mu) / sd, -9.0), True


def build_mol_cache(df_w151: pd.DataFrame) -> list[dict]:
    cache = []
    for mid, g in df_w151.groupby("molecule_id", sort=False):
        g = g.reset_index(drop=True)
        in_c2 = g["in_c2"].to_numpy(dtype=bool)
        c2_idx = np.flatnonzero(in_c2)
        wide_idx = np.flatnonzero(~in_c2)
        is_truth = g["is_truth"].to_numpy(dtype=bool)

        has_s3 = "iso_s3_c2_set" in g.columns and "iso_s3_bi" in g.columns
        c2_zs = g["fiora_zs"].to_numpy(dtype=np.float64)[c2_idx]
        c2_ft = g["fiora_ft"].to_numpy(dtype=np.float64)[c2_idx]
        zs_all = g["fiora_zs"].to_numpy(dtype=np.float64)
        ft_all = g["fiora_ft"].to_numpy(dtype=np.float64)

        iso_s2_c2 = g["iso_s2_c2_set"].to_numpy(dtype=np.float64)[c2_idx]
        zi2_c2, ok_i2_c2 = zscore(iso_s2_c2)
        if has_s3:
            iso_s3_c2 = g["iso_s3_c2_set"].to_numpy(dtype=np.float64)[c2_idx]
            zi3_c2, ok_i3_c2 = zscore(iso_s3_c2)
            zi23_c2 = 0.5 * (zi2_c2 + zi3_c2) if (ok_i2_c2 and ok_i3_c2) else (zi2_c2 if ok_i2_c2 else zi3_c2)
            ok_i23_c2 = ok_i2_c2 or ok_i3_c2
        else:
            zi3_c2, ok_i3_c2 = np.zeros_like(zi2_c2), False
            zi23_c2, ok_i23_c2 = zi2_c2, ok_i2_c2

        zs_c2, ok_sgx_c2 = zscore(g["sgx_total"].to_numpy(dtype=np.float64)[c2_idx])
        zf_variants = {}
        for a in (0.7, 0.5, 0.3):
            blend = a * c2_zs + (1.0 - a) * c2_ft
            zf_v, ok_f_v = zscore(blend)
            zf_variants[a] = (zf_v, ok_f_v)

        c2_bm = mrr25_from_truth(is_truth[c2_idx], np.arange(len(c2_idx)))

        # Priors inside c2
        r_arr = np.arange(len(c2_idx), dtype=np.float64) + 1.0
        priors = {
            1.0: 1.0 / r_arr,
            0.7: 1.0 / np.power(r_arr, 0.7),
            0.5: 1.0 / np.power(r_arr, 0.5),
        }

        # Pure leak-free linear ranker feature matrix on c2 (z-scored per mol inside c2)
        lin_cols = [
            zscore(1.0 / r_arr)[0],
            zs_c2,
            zi2_c2,
            zscore(c2_zs)[0],
            zscore(c2_ft)[0],
        ]
        if has_s3:
            lin_cols.append(zi3_c2)
        X_c2 = np.stack(lin_cols, axis=1)

        cache.append({
            "molecule_id": str(mid),
            "panel": str(g["panel"].iloc[0]),
            "c2a_eligible": bool(g["c2a_eligible"].iloc[0]),
            "df": g,
            "c2_idx": c2_idx,
            "wide_idx": wide_idx,
            "is_truth": is_truth,
            "truth_c2": is_truth[c2_idx],
            "c2_bm": c2_bm,
            "zi2_c2": zi2_c2, "ok_i2_c2": ok_i2_c2,
            "zi3_c2": zi3_c2, "ok_i3_c2": ok_i3_c2,
            "zi23_c2": zi23_c2, "ok_i23_c2": ok_i23_c2,
            "zs_c2": zs_c2, "ok_sgx_c2": ok_sgx_c2,
            "zf_variants": zf_variants,
            "priors": priors,
            "X_c2": X_c2,
            "zs_all": zs_all,
            "ft_all": ft_all,
            "has_s3": has_s3,
        })
    return cache


def eval_c2_config(
    cache: list[dict],
    *,
    iso_key: str,
    w_iso: float,
    w_sgx: float,
    w_fio: float,
    tau_r1: float,
    floor_r1: float,
    decay_p: float,
    fio_alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(cache)
    mrrs = np.zeros(n, dtype=np.float64)
    r1_fx = np.zeros(n, dtype=np.int32)
    r1_ls = np.zeros(n, dtype=np.int32)
    ok_key = {"zi2_c2": "ok_i2_c2", "zi3_c2": "ok_i3_c2", "zi23_c2": "ok_i23_c2"}[iso_key]

    for idx, d in enumerate(cache):
        bm = d["c2_bm"]
        nc2 = len(d["c2_idx"])
        if (not d["c2a_eligible"]) or nc2 < 3:
            mrrs[idx] = bm
            continue
        zi, iok = d[iso_key], d[ok_key]
        zs, sok = d["zs_c2"], d["ok_sgx_c2"]
        zf, fok = d["zf_variants"][fio_alpha]
        sc = d["priors"][decay_p] + (w_iso * zi if iok else 0.0) + (w_sgx * zs if sok else 0.0) + (w_fio * zf if fok else 0.0)
        prom = 0
        bk = 1 + int(np.argmax(sc[1:]))
        if sc[bk] > sc[0]:
            diffs = [z[bk] - z[0] for z, ok in ((zi, iok), (zs, sok), (zf, fok)) if ok]
            if len(diffs) >= 2 and sum(dv >= tau_r1 for dv in diffs) >= 2 and min(diffs) >= floor_r1:
                prom = bk
        rem = [i for i in range(nc2) if i != prom]
        rem.sort(key=lambda i: (-float(sc[i]), i))
        ord_arr = np.array([prom] + rem, dtype=np.int64)
        pm = mrr25_from_truth(d["truth_c2"], ord_arr)
        mrrs[idx] = pm
        if bm < 1.0 and pm == 1.0:
            r1_fx[idx] = 1
        elif bm == 1.0 and pm < 1.0:
            r1_ls[idx] = 1
    return mrrs, r1_fx, r1_ls


def get_c2_order_and_sc(
    d: dict,
    *,
    iso_key: str,
    w_iso: float,
    w_sgx: float,
    w_fio: float,
    tau_r1: float,
    floor_r1: float,
    decay_p: float,
    fio_alpha: float,
) -> tuple[list[int], np.ndarray]:
    nc2 = len(d["c2_idx"])
    ok_key = {"zi2_c2": "ok_i2_c2", "zi3_c2": "ok_i3_c2", "zi23_c2": "ok_i23_c2"}[iso_key]
    zi, iok = d[iso_key], d[ok_key]
    zs, sok = d["zs_c2"], d["ok_sgx_c2"]
    zf, fok = d["zf_variants"][fio_alpha]
    sc = d["priors"][decay_p] + (w_iso * zi if iok else 0.0) + (w_sgx * zs if sok else 0.0) + (w_fio * zf if fok else 0.0)
    prom = 0
    bk = 1 + int(np.argmax(sc[1:]))
    if sc[bk] > sc[0]:
        diffs = [z[bk] - z[0] for z, ok in ((zi, iok), (zs, sok), (zf, fok)) if ok]
        if len(diffs) >= 2 and sum(dv >= tau_r1 for dv in diffs) >= 2 and min(diffs) >= floor_r1:
            prom = bk
    rem = [i for i in range(nc2) if i != prom]
    rem.sort(key=lambda i: (-float(sc[i]), i))
    return [prom] + rem, sc


def make_folds(cache: list[dict], n_folds: int = 5) -> np.ndarray:
    # Deterministic panel-stratified round-robin by sorted molecule_id
    folds = np.zeros(len(cache), dtype=np.int64)
    for p_idx, panel in enumerate(("e180121", "e18096")):
        idxs = sorted([i for i, d in enumerate(cache) if d["panel"] == panel], key=lambda i: cache[i]["molecule_id"])
        for k, i in enumerate(idxs):
            folds[i] = (k + p_idx) % n_folds
    return folds


def fit_listwise_l2(train_items: list[dict], C: float, col_indices: list[int] | None = None) -> np.ndarray:
    d_feat = train_items[0]["X_c2"].shape[1] if col_indices is None else len(col_indices)
    eligible = []
    for d in train_items:
        if d["c2a_eligible"] and d["truth_c2"].sum() == 1:
            X = d["X_c2"] if col_indices is None else d["X_c2"][:, col_indices]
            y_idx = int(np.argmax(d["truth_c2"]))
            eligible.append((torch.from_numpy(X), torch.tensor(y_idx, dtype=torch.long)))
    n_el = float(max(len(eligible), 1))
    reg_wt = 1.0 / (2.0 * C * n_el)
    w = torch.zeros(d_feat, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = reg_wt * torch.dot(w, w)
        for X_t, y_t in eligible:
            loss = loss + F.cross_entropy((X_t @ w).unsqueeze(0), y_t.unsqueeze(0)) / n_el
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


def eval_widened_rule(
    cache: list[dict],
    *,
    c2_cfg: dict,
    shortlist_mode: str,
    slot_floor: int,
    thr_sgx_z: float,
    thr_fio_z: float,
    rank1_margin: float,
    iso_tail_mode: str = "c2cal_set_bi",
    use_s3_bi: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Evaluate widened admission using c2-calibrated SpecGraphX + Dual FIORA (scale-consistent)."""
    n = len(cache)
    mrrs = np.zeros(n, dtype=np.float64)
    r1_fx = np.zeros(n, dtype=np.int32)
    r1_ls = np.zeros(n, dtype=np.int32)
    wide_rescued = 0
    wide_admitted_cands = 0

    fio_alpha = c2_cfg["fio_alpha"]
    for idx, d in enumerate(cache):
        bm = d["c2_bm"]
        if (not d["c2a_eligible"]) or len(d["c2_idx"]) < 3:
            mrrs[idx] = bm
            continue

        g = d["df"]
        c2_idx = d["c2_idx"]
        wide_idx = d["wide_idx"]
        c2_ord, _ = get_c2_order_and_sc(d, **c2_cfg)

        sgx_all = g["sgx_total"].to_numpy(dtype=np.float64)
        fio_all = fio_alpha * d["zs_all"] + (1.0 - fio_alpha) * d["ft_all"]
        iso2_bi_all = g["iso_s2_bi"].to_numpy(dtype=np.float64)
        if use_s3_bi and "iso_s3_bi" in g.columns:
            z_ib_c2 = 0.5 * (
                z_against_c2(iso2_bi_all, c2_idx)[0]
                + z_against_c2(g["iso_s3_bi"].to_numpy(dtype=np.float64), c2_idx)[0]
            )
            iok_n = True
        else:
            z_ib_c2, iok_n = z_against_c2(iso2_bi_all, c2_idx)

        z_sg_c2, sok_n = z_against_c2(sgx_all, c2_idx)
        z_fi_c2, fok_n = z_against_c2(fio_all, c2_idx)

        # Pick shortlist indices among wide_idx (~c2 & nonpool)
        nonpool_wide = [int(i) for i in wide_idx if not bool(g.loc[i, "in_pool"])]
        if shortlist_mode == "orig_20":
            scr = (0.5 * z_ib_c2 if iok_n else 0.0) + (0.5 * z_sg_c2 if sok_n else 0.0)
            short = sorted(nonpool_wide, key=lambda i: (-float(scr[i]), i))[:20]
        elif shortlist_mode == "sgx25_rfz10":
            by_sgx = sorted(nonpool_wide, key=lambda i: (-float(sgx_all[i]), i))[:25]
            rfz_c = [
                i for i in nonpool_wide
                if pd.notna(g.loc[i, "pc_nonpool_rawfz_rank"]) and float(g.loc[i, "pc_nonpool_rawfz_rank"]) <= 10
            ]
            short = sorted(set(by_sgx) | set(rfz_c))
        elif shortlist_mode == "sgx30_rfz10":
            by_sgx = sorted(nonpool_wide, key=lambda i: (-float(sgx_all[i]), i))[:30]
            rfz_c = [
                i for i in nonpool_wide
                if pd.notna(g.loc[i, "pc_nonpool_rawfz_rank"]) and float(g.loc[i, "pc_nonpool_rawfz_rank"]) <= 10
            ]
            short = sorted(set(by_sgx) | set(rfz_c))
        else:
            raise ValueError(shortlist_mode)

        # Gate widened candidates on c2-calibrated SpecGraphX + Dual FIORA z-scores
        admitted = []
        for i in short:
            zs_v = float(z_sg_c2[i]) if sok_n else 0.0
            has_fio = bool(fok_n and np.isfinite(fio_all[i]))
            zf_v = float(z_fi_c2[i]) if has_fio else np.nan
            if slot_floor <= 3 and not has_fio:
                continue
            if zs_v >= thr_sgx_z and ((not has_fio) or zf_v >= thr_fio_z):
                admitted.append(i)

        admitted.sort(key=lambda i: (-(0.6 * float(z_sg_c2[i]) + 0.4 * (float(z_fi_c2[i]) if (fok_n and np.isfinite(fio_all[i])) else float(z_sg_c2[i]))), i))
        admitted = admitted[:10]
        wide_admitted_cands += len(admitted)

        pool_idx = np.concatenate([c2_idx, np.array(admitted, dtype=np.int64)])
        nc2 = len(c2_idx)

        # Consistent c2-calibrated z-scores across pool_idx (ZERO set-vs-bi range mismatch!)
        if iso_tail_mode == "c2cal_set_bi":
            zi_c2_part = d[c2_cfg["iso_key"]]
            ok_key = {"zi2_c2": "ok_i2_c2", "zi3_c2": "ok_i3_c2", "zi23_c2": "ok_i23_c2"}[c2_cfg["iso_key"]]
            iok_c2 = d[ok_key]
            zi_wide_part = z_ib_c2[admitted] if iok_n else np.zeros(len(admitted), dtype=np.float64)
            zi_p = np.concatenate([zi_c2_part if iok_c2 else np.zeros(nc2), zi_wide_part])
        elif iso_tail_mode == "uni_bi":
            zi_p = z_ib_c2[pool_idx] if iok_n else np.zeros(len(pool_idx), dtype=np.float64)
        else:
            raise ValueError(iso_tail_mode)

        zs_p = z_sg_c2[pool_idx] if sok_n else np.zeros(len(pool_idx), dtype=np.float64)
        zf_p = np.where(np.isfinite(fio_all[pool_idx]), z_fi_c2[pool_idx], 0.0) if fok_n else np.zeros(len(pool_idx), dtype=np.float64)

        w_iso = c2_cfg["w_iso"]
        w_sgx = c2_cfg["w_sgx"]
        w_fio = c2_cfg["w_fio"]
        r_arr = np.arange(nc2, dtype=np.float64) + 1.0
        base_prior = np.empty(len(pool_idx), dtype=np.float64)
        base_prior[:nc2] = 1.0 / np.power(r_arr, c2_cfg["decay_p"])
        base_prior[nc2:] = 0.02
        sc_p = base_prior + w_iso * zi_p + w_sgx * zs_p + w_fio * zf_p

        if slot_floor >= 2:
            fixed_head = c2_ord[: slot_floor - 1]
            tail_c2 = c2_ord[slot_floor - 1 :]
            tail_wide = list(range(nc2, len(pool_idx)))
            tail_pool = tail_c2 + tail_wide
            tail_pool.sort(key=lambda p: (-float(sc_p[p]), p))
            final_pos = fixed_head + tail_pool
        else:
            # slot_floor == 1: allow wide candidate at Rank 1 ONLY if sgx & fiora BOTH beat c2_ord[0] by rank1_margin
            top_c2_p = c2_ord[0]
            prom = top_c2_p
            if len(admitted) > 0:
                best_w = max(range(nc2, len(pool_idx)), key=lambda p: float(sc_p[p]))
                best_w_orig = pool_idx[best_w]
                if fok_n and np.isfinite(fio_all[best_w_orig]):
                    if (zs_p[best_w] - zs_p[top_c2_p] >= rank1_margin) and (zf_p[best_w] - zf_p[top_c2_p] >= rank1_margin):
                        prom = best_w
            rem = [p for p in range(len(pool_idx)) if p != prom]
            rem.sort(key=lambda p: (-float(sc_p[p]), p))
            final_pos = [prom] + rem

        final_orig = pool_idx[np.array(final_pos, dtype=np.int64)]
        pm = mrr25_from_truth(d["is_truth"], final_orig)
        mrrs[idx] = pm
        if bm == 0.0 and pm > 0.0 and any(d["is_truth"][i] for i in admitted):
            wide_rescued += 1
        if bm < 1.0 and pm == 1.0:
            r1_fx[idx] = 1
        elif bm == 1.0 and pm < 1.0:
            r1_ls[idx] = 1

    return mrrs, r1_fx, r1_ls, wide_rescued, wide_admitted_cands


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    df_all = pd.read_parquet(args.parquet)
    df = df_all[df_all["panel"].isin(ALLOWED_PANELS)].copy()
    assert set(df["panel"].unique()) == ALLOWED_PANELS, df["panel"].unique()
    cache = build_mol_cache(df)
    assert len(cache) == 217, len(cache)
    folds = make_folds(cache, n_folds=5)
    has_s3 = bool(cache[0]["has_s3"])
    print(f"[w194-cv] Wave-151 ONLY verified: n_mols={len(cache)}, rows={len(df)}, has_s3={has_s3}, fold_counts={np.bincount(folds).tolist()}", flush=True)

    # 1. Baseline & single-family c2 stats
    bms = np.array([d["c2_bm"] for d in cache])
    m0, fx0, ls0 = eval_c2_config(cache, iso_key="zi2_c2", w_iso=0.20, w_sgx=0.30, w_fio=0.20, tau_r1=0.35, floor_r1=-0.25, decay_p=1.0, fio_alpha=0.7)
    print(f"[c2 ref] baseline c2={bms.mean():.5f} | w190-c2={m0.mean():.5f} (delta=+{m0.mean()-bms.mean():.5f}, r1_fx/ls={fx0.sum()}/{ls0.sum()})", flush=True)

    # Check single-seed s2 vs s3 vs s2+s3 under EXACT w187 params
    seed_comp = {}
    for ikey in (["zi2_c2", "zi3_c2", "zi23_c2"] if has_s3 else ["zi2_c2"]):
        ms, fxs, lss = eval_c2_config(cache, iso_key=ikey, w_iso=0.20, w_sgx=0.30, w_fio=0.20, tau_r1=0.35, floor_r1=-0.25, decay_p=1.0, fio_alpha=0.7)
        seed_comp[ikey] = {"mrr": round(float(ms.mean()), 5), "delta_c2": round(float(ms.mean() - bms.mean()), 5), "r1_fx": int(fxs.sum()), "r1_ls": int(lss.sum())}
        print(f"  [w187 fixed weights, {ikey}] mrr={ms.mean():.5f} (+{ms.mean()-bms.mean():.5f}), r1_fx/ls={fxs.sum()}/{lss.sum()}", flush=True)

    # 2. Strict 5-fold CV grid search on Wave-151 ONLY
    iso_choices = ["zi2_c2", "zi23_c2"] if has_s3 else ["zi2_c2"]
    cfgs = []
    mats_mrr = []
    mats_r1ls = []
    for ikey in iso_choices:
        for w_sgx in (0.30, 0.45, 0.60, 0.80, 1.00):
            for w_iso in (0.15, 0.25, 0.35):
                for w_fio in (0.15, 0.25, 0.35):
                    for tau_r1 in (0.0, 0.20, 0.35):
                        for floor_r1 in (-0.50, -0.25, 0.0):
                            for decay_p in (1.0, 0.7, 0.5):
                                for fio_alpha in (0.7, 0.5):
                                    cfg = {
                                        "iso_key": ikey, "w_iso": w_iso, "w_sgx": w_sgx, "w_fio": w_fio,
                                        "tau_r1": tau_r1, "floor_r1": floor_r1, "decay_p": decay_p, "fio_alpha": fio_alpha,
                                    }
                                    ms, _, lss = eval_c2_config(cache, **cfg)
                                    cfgs.append(cfg)
                                    mats_mrr.append(ms)
                                    mats_r1ls.append(lss)

    M = np.stack(mats_mrr, axis=0)  # (C, N)
    L = np.stack(mats_r1ls, axis=0)
    print(f"[grid] Evaluated {len(cfgs)} configs across 5 folds on 217 mols", flush=True)

    # Strict 5-fold OOF selection
    oof_mrr = np.zeros(len(cache), dtype=np.float64)
    oof_r1ls = np.zeros(len(cache), dtype=np.int32)
    fold_selected = []
    for f in range(5):
        tr = folds != f
        te = folds == f
        tr_means = M[:, tr].mean(axis=1)
        tr_ls = L[:, tr].sum(axis=1)
        # Maximize train MRR with slight tie-break favoring higher r1 stability & simpler lower decay drift
        best_ci = int(np.argmax(tr_means - 1e-4 * tr_ls))
        oof_mrr[te] = M[best_ci, te]
        oof_r1ls[te] = L[best_ci, te]
        fold_selected.append({"fold": f, "train_mrr": round(float(tr_means[best_ci]), 5), "test_mrr": round(float(M[best_ci, te].mean()), 5), "cfg": cfgs[best_ci]})
        print(f"  [5fold F{f}] train={tr_means[best_ci]:.5f} test={M[best_ci, te].mean():.5f} cfg={cfgs[best_ci]}", flush=True)

    full_means = M.mean(axis=1)
    top_idx = np.argsort(-full_means)[:10]
    top_cfgs = []
    for ci in top_idx:
        ms, fxs, lss = eval_c2_config(cache, **cfgs[int(ci)])
        top_cfgs.append({
            "mrr": round(float(ms.mean()), 5),
            "r1_fx": int(fxs.sum()),
            "r1_ls": int(lss.sum()),
            "cfg": cfgs[int(ci)],
        })
    print(f"[c2 OOF] STRICT 5-fold OOF MRR={oof_mrr.mean():.5f} (vs w190-c2 {m0.mean():.5f}, delta={oof_mrr.mean()-m0.mean():+.5f}), OOF r1_ls={int(oof_r1ls.sum())}", flush=True)
    print("[c2 Top-5 full Wave-151 configs]:", flush=True)
    for row in top_cfgs[:5]:
        print(" ", row, flush=True)

    # 3. Regularized PURE leak-free linear listwise ranker (strict 5-fold OOF)
    best_lin = None
    lin_results = []
    feat_names = ["c2_recip", "sgx", "iso_s2", "fio_zs", "fio_ft"] + (["iso_s3"] if has_s3 else [])
    for C_reg in (0.01, 0.05, 0.1, 0.5, 1.0):
        oof_lin = np.zeros(len(cache), dtype=np.float64)
        ws = []
        r1_fx_l = r1_ls_l = 0
        for f in range(5):
            tr_items = [cache[i] for i in range(len(cache)) if folds[i] != f]
            w = fit_listwise_l2(tr_items, C=C_reg)
            ws.append(w)
            for i in range(len(cache)):
                if folds[i] != f:
                    continue
                d = cache[i]
                if (not d["c2a_eligible"]) or len(d["c2_idx"]) < 3:
                    oof_lin[i] = d["c2_bm"]
                else:
                    sc = d["X_c2"] @ w
                    ord_arr = np.argsort(-sc, kind="stable")
                    pm = mrr25_from_truth(d["truth_c2"], ord_arr)
                    oof_lin[i] = pm
                    r1_fx_l += int(d["c2_bm"] < 1.0 and pm == 1.0)
                    r1_ls_l += int(d["c2_bm"] == 1.0 and pm < 1.0)
        w_mean = np.mean(ws, axis=0)
        entry = {"C": C_reg, "oof_mrr": round(float(oof_lin.mean()), 5), "r1_fx": r1_fx_l, "r1_ls": r1_ls_l, "weights": {k: round(float(v), 4) for k, v in zip(feat_names, w_mean)}}
        lin_results.append(entry)
        print(f"  [PURE Listwise L2 C={C_reg}] OOF MRR={oof_lin.mean():.5f} r1_fx/ls={r1_fx_l}/{r1_ls_l} weights={entry['weights']}", flush=True)
        if best_lin is None or oof_lin.mean() > best_lin["oof_mrr"]:
            best_lin = entry

    # 4. Shortlist Recall on the 11 wide-only Wave-151 truths + FIORA coverage across ALL 217 mols
    shortlist_audit = {"orig_20": {"hits": 0, "fiora_present": 0}, "sgx25_rfz10": {"hits": 0, "fiora_present": 0}, "sgx30_rfz10": {"hits": 0, "fiora_present": 0}, "in_shortlist35": 0}
    cov_counts = {"sgx25_rfz10_total": 0, "sgx25_rfz10_fiora_ok": 0, "sgx30_rfz10_total": 0, "sgx30_rfz10_fiora_ok": 0}
    for d in cache:
        g = d["df"]
        wide_idx = d["wide_idx"]
        c2_idx = d["c2_idx"]
        z_ib, _ = z_against_c2(g["iso_s2_bi"].to_numpy(dtype=np.float64), c2_idx)
        sgx_all = g["sgx_total"].to_numpy(dtype=np.float64)
        z_sg, _ = z_against_c2(sgx_all, c2_idx)
        nonpool_wide = [int(i) for i in wide_idx if not bool(g.loc[i, "in_pool"])]
        s_orig = sorted(nonpool_wide, key=lambda i: (-float(0.5 * z_ib[i] + 0.5 * z_sg[i]), i))[:20]
        rfz_10 = {i for i in nonpool_wide if pd.notna(g.loc[i, "pc_nonpool_rawfz_rank"]) and float(g.loc[i, "pc_nonpool_rawfz_rank"]) <= 10}
        by_sgx = sorted(nonpool_wide, key=lambda i: (-float(sgx_all[i]), i))
        s25 = set(by_sgx[:25]) | rfz_10
        s30 = set(by_sgx[:30]) | rfz_10
        cov_counts["sgx25_rfz10_total"] += len(s25)
        cov_counts["sgx25_rfz10_fiora_ok"] += sum(1 for i in s25 if np.isfinite(d["zs_all"][i]))
        cov_counts["sgx30_rfz10_total"] += len(s30)
        cov_counts["sgx30_rfz10_fiora_ok"] += sum(1 for i in s30 if np.isfinite(d["zs_all"][i]))

        tr_wide = [int(i) for i in wide_idx if d["is_truth"][i]]
        if not tr_wide:
            continue
        ti = tr_wide[0]
        if bool(g.loc[ti, "in_shortlist35"]):
            shortlist_audit["in_shortlist35"] += 1
        has_fio = bool(np.isfinite(d["zs_all"][ti]))
        if ti in s_orig:
            shortlist_audit["orig_20"]["hits"] += 1
            shortlist_audit["orig_20"]["fiora_present"] += int(has_fio)
        if ti in s25:
            shortlist_audit["sgx25_rfz10"]["hits"] += 1
            shortlist_audit["sgx25_rfz10"]["fiora_present"] += int(has_fio)
        if ti in s30:
            shortlist_audit["sgx30_rfz10"]["hits"] += 1
            shortlist_audit["sgx30_rfz10"]["fiora_present"] += int(has_fio)
    cov_counts["sgx25_rfz10_fiora_rate"] = round(cov_counts["sgx25_rfz10_fiora_ok"] / max(cov_counts["sgx25_rfz10_total"], 1), 4)
    cov_counts["sgx30_rfz10_fiora_rate"] = round(cov_counts["sgx30_rfz10_fiora_ok"] / max(cov_counts["sgx30_rfz10_total"], 1), 4)
    print(f"[Shortlist recall on 11 wide truths]: {shortlist_audit}", flush=True)
    print(f"[Shortlist parquet FIORA coverage across 217 mols]: {cov_counts}", flush=True)

    # 5. Widened Admission 5-fold CV (clean low-DOF SpecGraphX-boosted bases AND fixed w190-c2)
    iso_k_base = "zi23_c2" if has_s3 else "zi2_c2"
    base_candidates = [
        ("w190_c2", {"iso_key": "zi2_c2", "w_iso": 0.20, "w_sgx": 0.30, "w_fio": 0.20, "tau_r1": 0.35, "floor_r1": -0.25, "decay_p": 1.0, "fio_alpha": 0.7}),
        ("sgx06_dec10", {"iso_key": iso_k_base, "w_iso": 0.20, "w_sgx": 0.60, "w_fio": 0.30, "tau_r1": 0.20, "floor_r1": -0.25, "decay_p": 1.0, "fio_alpha": 0.7}),
        ("sgx08_dec07", {"iso_key": iso_k_base, "w_iso": 0.20, "w_sgx": 0.80, "w_fio": 0.30, "tau_r1": 0.20, "floor_r1": -0.25, "decay_p": 0.7, "fio_alpha": 0.7}),
    ]
    wide_cfgs = []
    wide_M, wide_L = [], []
    for base_name, bcfg in base_candidates:
        for itmode in ("c2cal_set_bi", "uni_bi"):
            for smode in ("orig_20", "sgx25_rfz10", "sgx30_rfz10"):
                for sfloor in (6, 4, 3, 2, 1):
                    for ts in (0.0, 0.5, 1.0):
                        for tf in (0.0, 0.5):
                            for r1m in ([0.5, 1.0] if sfloor == 1 else [0.0]):
                                wcfg = {
                                    "base": base_name, "iso_tail_mode": itmode, "shortlist_mode": smode,
                                    "slot_floor": sfloor, "thr_sgx_z": ts, "thr_fio_z": tf, "rank1_margin": r1m,
                                }
                                ms, fxs, lss, resc, nadm = eval_widened_rule(
                                    cache, c2_cfg=bcfg, shortlist_mode=smode, slot_floor=sfloor,
                                    thr_sgx_z=ts, thr_fio_z=tf, rank1_margin=r1m,
                                    iso_tail_mode=itmode, use_s3_bi=has_s3,
                                )
                                wide_cfgs.append({**wcfg, "mrr": round(float(ms.mean()), 5), "r1_fx": int(fxs.sum()), "r1_ls": int(lss.sum()), "rescued": int(resc), "admitted": int(nadm)})
                                wide_M.append(ms)
                                wide_L.append(lss)

    WM = np.stack(wide_M, axis=0)
    WL = np.stack(wide_L, axis=0)
    oof_wide_mrr = np.zeros(len(cache), dtype=np.float64)
    oof_wide_ls = np.zeros(len(cache), dtype=np.int32)
    for f in range(5):
        tr, te = folds != f, folds == f
        bci = int(np.argmax(WM[:, tr].mean(axis=1) - 1e-4 * WL[:, tr].sum(axis=1)))
        oof_wide_mrr[te] = WM[bci, te]
        oof_wide_ls[te] = WL[bci, te]
    wide_sorted = sorted(wide_cfgs, key=lambda x: (-x["mrr"], x["r1_ls"]))
    print(f"[Wide 5-fold OOF (c2cal fixed)] MRR={oof_wide_mrr.mean():.5f} (r1_ls={int(oof_wide_ls.sum())})", flush=True)
    print("[Wide Top-10 full Wave-151 configs (c2cal fixed)]:", flush=True)
    for r in wide_sorted[:10]:
        print(" ", r, flush=True)

    out = {
        "n_mols": len(cache),
        "panels": ["e180121", "e18096"],
        "has_s3": has_s3,
        "c2_baseline_mrr": round(float(bms.mean()), 5),
        "w190_c2_mrr": round(float(m0.mean()), 5),
        "seed_comp_fixed_w187": seed_comp,
        "c2_5fold_oof_mrr": round(float(oof_mrr.mean()), 5),
        "c2_5fold_oof_r1_ls": int(oof_r1ls.sum()),
        "c2_fold_selected": fold_selected,
        "c2_top10_configs": top_cfgs,
        "listwise_l2_cv": lin_results,
        "shortlist_recall_on_11_wide_truths": shortlist_audit,
        "wide_5fold_oof_mrr": round(float(oof_wide_mrr.mean()), 5),
        "wide_5fold_oof_r1_ls": int(oof_wide_ls.sum()),
        "wide_top15_configs": wide_sorted[:15],
    }
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
