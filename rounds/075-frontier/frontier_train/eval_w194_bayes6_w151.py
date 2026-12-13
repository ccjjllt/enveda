"""Evaluate 6-parameter Hierarchical Bayes-Optimal Fusion (GPT-6.3-Astra Part A) strictly 5-fold OOF on Wave-151 ONLY.

ZERO leakage / ZERO blind peeking:
- Strictly filters to panel in {"e180121", "e18096"} (asserts n_mols == 217).
- Strictly EXCLUDES pc_sc, pc_raw_fz, pc_pop, pc_nonpool_rawfz_rank, etc.
- Implements and compares:
  - A0: Historical w190_c2 reference
  - A1: 6-param hierarchical posterior with linear evidence E_lin
  - A2: 6-param hierarchical posterior with continuous consensus E_cons (using available FIORA)
  - A2_C2ONLY: A2 restricted to C2 candidates (no W widening)
  - A3: A2 using ONLY online-parity pure SGX top-30 W shortlist for FIORA observation mask O
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DEFAULT_PARQUET = Path("/private/tmp/work_m2/w189_stageb_out/w189_eval391_wide_scores.parquet")
DEFAULT_OUT = Path("/private/tmp/work_m2/w194_bayes6_w151_cv.json")
ALLOWED_PANELS = {"e180121", "e18096"}

# Fixed weakly informative MAP priors from Astra Part A (mean, std)
PRIOR_MU = torch.tensor([1.5, 2.0, 0.4, 0.8, -2.8, 0.0], dtype=torch.float64)
PRIOR_SD = torch.tensor([0.6, 1.0, 0.4, 0.6, 1.5, 2.0], dtype=torch.float64)


def z_c2_norm(arr: np.ndarray, c2_mask: np.ndarray) -> tuple[np.ndarray, bool]:
    cv = arr[c2_mask]
    ok = np.isfinite(cv)
    if int(ok.sum()) < 2:
        return np.full(len(arr), np.nan, dtype=np.float64), False
    vals = cv[ok]
    mu = float(vals.mean())
    sd = float(vals.std())
    if sd <= 1e-6:
        return np.full(len(arr), np.nan, dtype=np.float64), False
    return np.where(np.isfinite(arr), (arr - mu) / sd, np.nan), True


def mrr25_and_rank(is_truth: np.ndarray, order: np.ndarray) -> tuple[float, int | None]:
    for rk, idx in enumerate(order[:25], start=1):
        if is_truth[idx]:
            return 1.0 / rk, rk
    for rk, idx in enumerate(order[25:], start=26):
        if is_truth[idx]:
            return 0.0, rk
    return 0.0, None


def prepare_wave151(df_all: pd.DataFrame) -> tuple[list[dict], dict]:
    df = df_all[df_all["panel"].isin(ALLOWED_PANELS)].copy()
    assert set(df["panel"].unique()) == ALLOWED_PANELS, df["panel"].unique()

    queries = []
    sgx30_hits = 0
    sgx30_fiora_hits = 0
    sgx30_tot = 0
    sgx30_fio_obs = 0
    n_ineligible = 0
    n_c_truth = 0
    n_w_truth = 0
    n_miss_truth = 0

    for mid, g_raw in df.groupby("molecule_id", sort=False):
        g_raw = g_raw.reset_index(drop=True)
        # Strict dedup by canon_key14: C ordered by orig_pos, then non-pool W removing any key already in C or seen
        seen_keys: set[str] = set()
        rows_c = []
        rows_w = []
        c_rows_raw = g_raw[g_raw["in_c2"].astype(bool)].sort_values("orig_pos", kind="stable")
        for r in c_rows_raw.itertuples(index=False):
            k = str(r.canon_key14)
            if k in seen_keys:
                continue
            seen_keys.add(k)
            rows_c.append(r)

        w_rows_raw = g_raw[(~g_raw["in_c2"].astype(bool)) & (~g_raw["in_pool"].astype(bool))]
        for r in w_rows_raw.itertuples(index=False):
            k = str(r.canon_key14)
            if k in seen_keys:
                continue
            seen_keys.add(k)
            rows_w.append(r)

        rows_u = rows_c + rows_w
        n_c = len(rows_c)
        n_u = len(rows_u)
        c2_mask = np.zeros(n_u, dtype=bool)
        c2_mask[:n_c] = True

        is_truth = np.array([bool(r.is_truth) for r in rows_u], dtype=bool)
        truth_idx = int(np.argmax(is_truth)) if is_truth.any() else -1
        if truth_idx >= 0:
            truth_group = "C" if truth_idx < n_c else "W"
        else:
            truth_group = "MISS"
        n_c_truth += int(truth_group == "C")
        n_w_truth += int(truth_group == "W")
        n_miss_truth += int(truth_group == "MISS")

        eligible = bool(rows_u[0].c2a_eligible) and (n_c >= 3)
        if not eligible:
            n_ineligible += 1

        sgx_raw = np.array([float(r.sgx_total) for r in rows_u], dtype=np.float64)
        bi_raw = np.array([float(r.iso_s2_bi) for r in rows_u], dtype=np.float64)
        c2set_raw = np.array([float(r.iso_s2_c2_set) if i < n_c else np.nan for i, r in enumerate(rows_u)], dtype=np.float64)
        fio_zs = np.array([float(r.fiora_zs) for r in rows_u], dtype=np.float64)
        fio_ft = np.array([float(r.fiora_ft) for r in rows_u], dtype=np.float64)
        fio_raw = np.where(np.isfinite(fio_zs) & np.isfinite(fio_ft), 0.7 * fio_zs + 0.3 * fio_ft, np.nan)

        # C2-relative z-scores (strictly zero sentinels, finite only)
        s_z, s_ok = z_c2_norm(sgx_raw, c2_mask)
        b_z, b_ok = z_c2_norm(bi_raw, c2_mask)
        t_z, t_ok = z_c2_norm(c2set_raw, c2_mask)
        f_z, f_ok = z_c2_norm(fio_raw, c2_mask)

        # Pure SGX top-30 W shortlist (100% leak-free online-parity!)
        w_indices = list(range(n_c, n_u))
        w_sgx30 = sorted(
            [i for i in w_indices if np.isfinite(sgx_raw[i])],
            key=lambda i: (-float(sgx_raw[i]), i),
        )[:30]
        sgx30_set = set(w_sgx30)
        sgx30_mask = c2_mask.copy()
        for wi in sgx30_set:
            sgx30_mask[wi] = True

        sgx30_tot += len(w_sgx30)
        sgx30_fio_obs += sum(1 for wi in w_sgx30 if np.isfinite(f_z[wi]))
        if truth_group == "W":
            sgx30_hits += int(truth_idx in sgx30_set)
            sgx30_fiora_hits += int((truth_idx in sgx30_set) and np.isfinite(f_z[truth_idx]))

        r_c = np.arange(1, n_c + 1, dtype=np.float64)
        bm = 1.0 / (truth_idx + 1) if (0 <= truth_idx < min(25, n_c)) else 0.0

        # Canonical truth key for fold overlap audit
        tr_row = g_raw[g_raw["is_truth"].astype(bool)]
        truth_k14 = str(tr_row["canon_key14"].iloc[0]) if len(tr_row) else f"MISSING_{mid}"

        queries.append({
            "molecule_id": str(mid),
            "panel": str(rows_u[0].panel),
            "truth_k14": truth_k14,
            "eligible": eligible,
            "n_c": n_c,
            "n_u": n_u,
            "n_w": n_u - n_c,
            "is_truth": is_truth,
            "truth_idx": truth_idx,
            "truth_group": truth_group,
            "c2_bm": bm,
            "r_c_t": torch.tensor(r_c, dtype=torch.float64),
            "log_r_c_t": torch.tensor(np.log(r_c), dtype=torch.float64),
            "s_t": torch.tensor(np.nan_to_num(s_z, nan=0.0), dtype=torch.float64),
            "s_ok": s_ok & np.isfinite(s_z),
            "b_t": torch.tensor(np.nan_to_num(b_z, nan=0.0), dtype=torch.float64),
            "b_ok": b_ok & np.isfinite(b_z),
            "t_t": torch.tensor(np.nan_to_num(t_z[:n_c], nan=0.0), dtype=torch.float64),
            "t_ok": t_ok & np.isfinite(t_z[:n_c]),
            "f_t": torch.tensor(np.nan_to_num(f_z, nan=0.0), dtype=torch.float64),
            "f_ok_all": f_ok & np.isfinite(f_z),
            "f_ok_sgx30": f_ok & np.isfinite(f_z) & sgx30_mask,
            # Raw numpy arrays for w190_c2 exact ref
            "sgx_raw": sgx_raw,
            "c2set_raw": c2set_raw,
            "fio_raw": fio_raw,
        })

    assert len(queries) == 217, len(queries)
    audit = {
        "n_mols": len(queries),
        "n_ineligible": n_ineligible,
        "truth_counts": {"C": n_c_truth, "W": n_w_truth, "MISS": n_miss_truth},
        "pure_sgx30_recall_on_11_W": sgx30_hits,
        "pure_sgx30_with_fiora_in_parquet": sgx30_fiora_hits,
        "pure_sgx30_fiora_cov_rate": round(sgx30_fio_obs / max(sgx30_tot, 1), 4),
    }
    return queries, audit


def make_folds(queries: list[dict], n_folds: int = 5) -> tuple[np.ndarray, dict]:
    folds = np.zeros(len(queries), dtype=np.int64)
    for p_idx, panel in enumerate(("e180121", "e18096")):
        idxs = sorted([i for i, d in enumerate(queries) if d["panel"] == panel], key=lambda i: queries[i]["molecule_id"])
        for k, i in enumerate(idxs):
            folds[i] = (k + p_idx) % n_folds
    # Check truth canon_key14 overlap across folds
    k_to_folds: dict[str, set[int]] = {}
    for i, d in enumerate(queries):
        k_to_folds.setdefault(d["truth_k14"], set()).add(int(folds[i]))
    overlap_keys = {k: sorted(fs) for k, fs in k_to_folds.items() if len(fs) > 1}
    fold_info = {"fold_counts": np.bincount(folds).tolist(), "truth_key14_cross_fold_count": len(overlap_keys), "overlap_keys": overlap_keys}
    return folds, fold_info


def make_key_grouped_folds(queries: list[dict], n_folds: int = 5) -> np.ndarray:
    by_key: dict[str, list[int]] = {}
    for i, d in enumerate(queries):
        by_key.setdefault(d["truth_k14"], []).append(i)
    groups = sorted(by_key.values(), key=lambda idxs: (len(idxs), queries[idxs[0]]["panel"], queries[idxs[0]]["molecule_id"]), reverse=True)
    fold_sizes = [0] * n_folds
    folds = np.zeros(len(queries), dtype=np.int64)
    for grp in groups:
        f = int(np.argmin(fold_sizes))
        for i in grp:
            folds[i] = f
            fold_sizes[f] += 1
    return folds


def evidence_fn(vals: list[torch.Tensor], betas: list[torch.Tensor], mode: str) -> torch.Tensor:
    """Evaluate linear or continuous harmonic-consensus evidence E_M(x) with zero overflow/underflow."""
    if not vals:
        return torch.tensor(0.0, dtype=torch.float64)
    if mode == "linear":
        out = betas[0] * vals[0]
        for v, b in zip(vals[1:], betas[1:]):
            out = out + b * v
        return out
    elif mode == "consensus":
        # -B_M * log(sum_m omega_m exp(-x_m)) shifted by x_min = min_m x_m for exact numerical safety
        stack_x = torch.stack(vals, dim=0)  # (M, ...)
        stack_b = torch.stack(betas, dim=0)  # (M,)
        B_M = stack_b.sum()
        # Safe division even if B_M -> 0
        omega = stack_b / (B_M + 1e-12)
        while omega.ndim < stack_x.ndim:
            omega = omega.unsqueeze(-1)
        x_min = stack_x.min(dim=0).values
        inner = (omega * torch.exp(-(stack_x - x_min.unsqueeze(0)).clamp(min=0.0, max=60.0))).sum(dim=0)
        return B_M * x_min - B_M * torch.log(inner.clamp(min=1e-30))
    else:
        raise ValueError(mode)


def conditional_update_log(log_p: torch.Tensor, obs_mask: np.ndarray, d_obs: torch.Tensor) -> torch.Tensor:
    """Log-space operator U_O(p, d) preserving total probability mass inside O and keeping ~O intact."""
    if not obs_mask.any():
        return log_p
    idx_o = torch.as_tensor(np.flatnonzero(obs_mask), dtype=torch.long)
    log_p_o = log_p[idx_o]
    log_sum_o = torch.logsumexp(log_p_o, dim=0)
    log_z_o = torch.logsumexp(log_p_o + d_obs, dim=0)
    shift = log_sum_o - log_z_o
    out = log_p.clone()
    out[idx_o] = log_p_o + d_obs + shift
    return out


def forward_query(
    q: dict,
    theta: torch.Tensor,
    *,
    mode: str,
    use_sgx30_mask: bool = False,
    c2_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact hierarchical posterior log-probs (log_p_U, log_PC, log_PW, log_P0, log_qC)."""
    a, b_S, b_I, b_F, d_W, d_0 = theta[0], theta[1], theta[2], theta[3], theta[4], theta[5]
    n_c = q["n_c"]
    n_w = q["n_w"]
    n_u = q["n_u"]

    # Stage 1: common scale across C and W via SGX + IsoRankX bi
    has_S = bool(q["s_ok"][:n_c].all() and q["s_ok"].any())
    has_I_bi = bool(q["b_ok"][:n_c].all() and q["b_ok"].any())

    if has_S and has_I_bi:
        ok_both = q["s_ok"] & q["b_ok"]
        e0 = torch.zeros(n_u, dtype=torch.float64)
        if ok_both.any():
            idx = torch.as_tensor(np.flatnonzero(ok_both), dtype=torch.long)
            e0[idx] = evidence_fn([q["s_t"][idx], q["b_t"][idx]], [b_S, b_I], mode)
        ok_s_only = q["s_ok"] & (~q["b_ok"])
        if ok_s_only.any():
            idx = torch.as_tensor(np.flatnonzero(ok_s_only), dtype=torch.long)
            e0[idx] = evidence_fn([q["s_t"][idx]], [b_S], mode)
    elif has_S:
        e0 = torch.where(torch.as_tensor(q["s_ok"]), evidence_fn([q["s_t"]], [b_S], mode), torch.zeros(n_u, dtype=torch.float64))
    elif has_I_bi:
        e0 = torch.where(torch.as_tensor(q["b_ok"]), evidence_fn([q["b_t"]], [b_I], mode), torch.zeros(n_u, dtype=torch.float64))
    else:
        e0 = torch.zeros(n_u, dtype=torch.float64)

    log_pi_c = -a * q["log_r_c_t"]
    log_pi_c = log_pi_c - torch.logsumexp(log_pi_c, dim=0)

    if n_w > 0 and not c2_only:
        log_pi_w = torch.full((n_w,), -math.log(float(n_w)), dtype=torch.float64)
        log_v_u = torch.cat([log_pi_c + e0[:n_c], d_W + log_pi_w + e0[n_c:]], dim=0)
    else:
        log_v_u = log_pi_c + e0[:n_c]

    log_v_all = torch.cat([log_v_u, d_0.unsqueeze(0)], dim=0)
    log_z0 = torch.logsumexp(log_v_all, dim=0)
    log_p0_u = log_v_u - log_z0
    log_p0_0 = d_0 - log_z0

    # Stage 2: Probability-preserving FIORA conditional update on U_O
    f_mask_full = q["f_ok_sgx30"] if use_sgx30_mask else q["f_ok_all"]
    f_mask = f_mask_full[:n_c] if c2_only else f_mask_full
    # Apply Stage 2 on indices with active FIORA and same active stage-1 channels
    if f_mask.any():
        idx_f = np.flatnonzero(f_mask)
        idx_ft = torch.as_tensor(idx_f, dtype=torch.long)
        vals_f, bets_f, vals_0, bets_0 = [], [], [], []
        if has_S and q["s_ok"][idx_f].all():
            vals_f.append(q["s_t"][idx_ft]); bets_f.append(b_S)
            vals_0.append(q["s_t"][idx_ft]); bets_0.append(b_S)
        if has_I_bi and q["b_ok"][idx_f].all():
            vals_f.append(q["b_t"][idx_ft]); bets_f.append(b_I)
            vals_0.append(q["b_t"][idx_ft]); bets_0.append(b_I)
        vals_f.append(q["f_t"][idx_ft]); bets_f.append(b_F)
        d_f = evidence_fn(vals_f, bets_f, mode) - evidence_fn(vals_0, bets_0, mode)
        log_p_src_u = conditional_update_log(log_p0_u, f_mask, d_f)
    else:
        log_p_src_u = log_p0_u

    log_PC = torch.logsumexp(log_p_src_u[:n_c], dim=0)
    if n_w > 0 and not c2_only:
        log_PW = torch.logsumexp(log_p_src_u[n_c:], dim=0)
        log_qW = log_p_src_u[n_c:] - log_PW
    else:
        log_PW = torch.tensor(-40.0, dtype=torch.float64)
        log_qW = torch.empty(0, dtype=torch.float64)
    log_P0 = log_p0_0

    # Stage 3: Internal C2 conditional refinement using IsoRankX set (t_t)
    has_S_c = bool(q["s_ok"][:n_c].all())
    has_T_c = bool(q["t_ok"].all())
    vals_c0, bets_c0 = [], []
    if has_S_c:
        vals_c0.append(q["s_t"][:n_c] - q["s_t"][0]); bets_c0.append(b_S)
    if has_T_c:
        vals_c0.append(q["t_t"] - q["t_t"][0]); bets_c0.append(b_I)
    ev_c0 = evidence_fn(vals_c0, bets_c0, mode)
    log_qC0 = -a * q["log_r_c_t"] + ev_c0
    log_qC0 = log_qC0 - torch.logsumexp(log_qC0, dim=0)

    f_mask_c = f_mask[:n_c]
    if f_mask_c.any():
        idx_oc = np.flatnonzero(f_mask_c)
        h_f = int(idx_oc[0])  # earliest C2 rank with observed FIORA
        idx_oct = torch.as_tensor(idx_oc, dtype=torch.long)
        vals_cf, bets_cf, vals_c_base, bets_c_base = [], [], [], []
        if has_S_c:
            ds_c = q["s_t"][idx_oct] - q["s_t"][h_f]
            vals_cf.append(ds_c); bets_cf.append(b_S)
            vals_c_base.append(ds_c); bets_c_base.append(b_S)
        if has_T_c:
            dt_c = q["t_t"][idx_oct] - q["t_t"][h_f]
            vals_cf.append(dt_c); bets_cf.append(b_I)
            vals_c_base.append(dt_c); bets_c_base.append(b_I)
        vals_cf.append(q["f_t"][idx_oct] - q["f_t"][h_f]); bets_cf.append(b_F)
        d_cf = evidence_fn(vals_cf, bets_cf, mode) - evidence_fn(vals_c_base, bets_c_base, mode)
        log_qC = conditional_update_log(log_qC0, f_mask_c, d_cf)
    else:
        log_qC = log_qC0

    if n_w > 0 and not c2_only:
        log_p_final = torch.cat([log_PC + log_qC, log_PW + log_qW], dim=0)
    else:
        log_p_final = log_PC + log_qC

    return log_p_final, log_PC, log_PW, log_P0, log_qC


def unpack_theta(u: torch.Tensor) -> torch.Tensor:
    # u[0]: alpha > 0, u[1:4]: betas >= 0, u[4:6]: delta_W, delta_0 unconstrained
    a = torch.nn.functional.softplus(u[0]) + 1e-4
    betas = torch.nn.functional.softplus(u[1:4])
    return torch.cat([a.unsqueeze(0), betas, u[4:6]], dim=0)


def pack_init_u(mu: torch.Tensor) -> torch.Tensor:
    def inv_sp(y: float) -> float:
        return math.log(max(math.exp(y) - 1.0, 1e-6))
    return torch.tensor([inv_sp(float(mu[0]) - 1e-4), inv_sp(float(mu[1])), inv_sp(float(mu[2])), inv_sp(float(mu[3])), float(mu[4]), float(mu[5])], dtype=torch.float64)


def fit_bayes6_map(
    train_queries: list[dict],
    *,
    mode: str,
    use_sgx30_mask: bool = False,
    c2_only: bool = False,
) -> torch.Tensor:
    u = pack_init_u(PRIOR_MU).clone().detach().requires_grad_(True)
    opt = torch.optim.LBFGS([u], lr=0.8, max_iter=60, tolerance_grad=1e-8, tolerance_change=1e-10, line_search_fn="strong_wolfe")
    eligible_q = [q for q in train_queries if q["eligible"]]

    def closure():
        opt.zero_grad()
        th = unpack_theta(u)
        nll = torch.tensor(0.0, dtype=torch.float64)
        for q in eligible_q:
            log_p_final, log_PC, log_PW, log_P0, log_qC = forward_query(q, th, mode=mode, use_sgx30_mask=use_sgx30_mask, c2_only=c2_only)
            tg = q["truth_group"]
            ti = q["truth_idx"]
            if tg == "C":
                nll = nll - log_PC - log_qC[ti]
            elif tg == "W" and not c2_only:
                nll = nll - log_p_final[ti]
            else:
                nll = nll - log_P0
        prior_pen = 0.5 * torch.sum(((th - PRIOR_MU) / PRIOR_SD) ** 2)
        tot = nll + prior_pen
        tot.backward()
        return tot

    for _ in range(3):
        opt.step(closure)
    return unpack_theta(u).detach()


def eval_w190_c2_ref(queries: list[dict]) -> dict:
    mrrs = []
    for q in queries:
        nc = q["n_c"]
        if not q["eligible"]:
            mrrs.append(q["c2_bm"])
            continue
        def _z(arr):
            ok = np.isfinite(arr)
            if ok.sum() < 2 or arr[ok].std() <= 1e-6:
                return np.zeros(len(arr)), False
            v = (arr - arr[ok].mean()) / arr[ok].std()
            return v, v.std() > 1e-8
        zi, iok = _z(q["c2set_raw"][:nc])
        zs, sok = _z(q["sgx_raw"][:nc])
        zf, fok = _z(q["fio_raw"][:nc])
        prior = 1.0 / (np.arange(nc, dtype=np.float64) + 1.0)
        sc = prior + (0.20 * zi if iok else 0.0) + (0.30 * zs if sok else 0.0) + (0.20 * zf if fok else 0.0)
        prom = 0
        bk = 1 + int(np.argmax(sc[1:]))
        if sc[bk] > sc[0]:
            diffs = [z[bk] - z[0] for z, ok in ((zi, iok), (zs, sok), (zf, fok)) if ok]
            if len(diffs) >= 2 and sum(dv >= 0.35 for dv in diffs) >= 2 and min(diffs) >= -0.25:
                prom = bk
        rem = [i for i in range(nc) if i != prom]
        rem.sort(key=lambda i: (-float(sc[i]), i))
        ord_arr = np.array([prom] + rem, dtype=np.int64)
        mrrs.append(mrr25_and_rank(q["is_truth"], ord_arr)[0])
    arr = np.asarray(mrrs, dtype=np.float64)
    return {"mrr25": round(float(arr.mean()), 5), "per_mol": arr}


def evaluate_oof(
    queries: list[dict],
    folds: np.ndarray,
    *,
    mode: str,
    use_sgx30_mask: bool = False,
    c2_only: bool = False,
) -> dict:
    N = len(queries)
    oof_mrr = np.zeros(N, dtype=np.float64)
    oof_c2only_mrr = np.zeros(N, dtype=np.float64)
    thetas = []
    r1_fx = r1_ls = 0
    w_rec = {1: 0, 5: 0, 10: 0, 25: 0}
    rescue_sum = 0.0
    dilution_sum = 0.0
    nll_3cls = []
    brier_3cls = []

    with torch.enable_grad():
        for f in range(5):
            tr_q = [queries[i] for i in range(N) if folds[i] != f]
            th = fit_bayes6_map(tr_q, mode=mode, use_sgx30_mask=use_sgx30_mask, c2_only=c2_only)
            thetas.append([round(float(x), 4) for x in th.tolist()])
            with torch.no_grad():
                for i in range(N):
                    if folds[i] != f:
                        continue
                    q = queries[i]
                    if not q["eligible"]:
                        oof_mrr[i] = q["c2_bm"]
                        oof_c2only_mrr[i] = q["c2_bm"]
                        continue
                    log_p, log_PC, log_PW, log_P0, log_qC = forward_query(q, th, mode=mode, use_sgx30_mask=use_sgx30_mask, c2_only=c2_only)
                    probs_u = torch.exp(log_p).numpy()
                    tot_mass = float(probs_u.sum() + math.exp(float(log_P0)))
                    assert abs(tot_mass - 1.0) < 1e-6, f"Probability mass mismatch: {tot_mass}"

                    ord_full = np.argsort(-probs_u, kind="stable")
                    pm, rk_full = mrr25_and_rank(q["is_truth"], ord_full)
                    oof_mrr[i] = pm

                    ord_c = np.argsort(-torch.exp(log_qC).numpy(), kind="stable")
                    pm_c, _ = mrr25_and_rank(q["is_truth"], ord_c)
                    oof_c2only_mrr[i] = pm_c

                    if q["c2_bm"] < 1.0 and pm == 1.0:
                        r1_fx += 1
                    elif q["c2_bm"] == 1.0 and pm < 1.0:
                        r1_ls += 1

                    if q["truth_group"] == "W":
                        rescue_sum += pm
                        if rk_full is not None:
                            for k in (1, 5, 10, 25):
                                if rk_full <= k:
                                    w_rec[k] += 1
                    elif q["truth_group"] == "C":
                        dilution_sum += (pm_c - pm)

                    p3 = np.array([math.exp(float(log_PC)), math.exp(float(log_PW)), math.exp(float(log_P0))], dtype=np.float64)
                    y3_idx = {"C": 0, "W": 1, "MISS": 2}[q["truth_group"]]
                    y3 = np.zeros(3, dtype=np.float64)
                    y3[y3_idx] = 1.0
                    nll_3cls.append(-math.log(max(float(p3[y3_idx]), 1e-12)))
                    brier_3cls.append(float(np.sum((p3 - y3) ** 2)))

    mrr_mean = float(oof_mrr.mean())
    d_rescue = rescue_sum / N
    d_dilute = dilution_sum / N
    return {
        "oof_mrr25": round(mrr_mean, 5),
        "oof_c2only_mrr25": round(float(oof_c2only_mrr.mean()), 5),
        "r1_fx": int(r1_fx),
        "r1_ls": int(r1_ls),
        "delta_rescue": round(d_rescue, 5),
        "delta_dilution": round(d_dilute, 5),
        "delta_widen": round(d_rescue - d_dilute, 5),
        "w_recall_at": {f"R@{k}": v for k, v in w_rec.items()},
        "3cls_nll": round(float(np.mean(nll_3cls)), 4),
        "3cls_brier": round(float(np.mean(brier_3cls)), 4),
        "fold_thetas": thetas,
        "mean_theta": [round(float(x), 4) for x in np.mean(thetas, axis=0).tolist()],
        "per_mol": oof_mrr,
    }


def paired_bootstrap_ci(cand: np.ndarray, ref: np.ndarray, n_boot: int = 4000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    diff = cand - ref
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 5), round(float(np.quantile(means, 0.975)), 5)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    df_all = pd.read_parquet(args.parquet)
    queries, audit = prepare_wave151(df_all)
    folds_strat, fold_info = make_folds(queries, n_folds=5)
    folds_grouped = make_key_grouped_folds(queries, n_folds=5)
    print(f"[w194-bayes6] Audit: {audit}", flush=True)
    print(f"[w194-bayes6] Folds: {fold_info}", flush=True)

    c2_arr = np.array([q["c2_bm"] for q in queries], dtype=np.float64)
    ref_w190 = eval_w190_c2_ref(queries)
    print(f"[A0 refs] c2={c2_arr.mean():.5f} | w190_c2={ref_w190['mrr25']:.5f}", flush=True)

    results = {}
    for split_name, folds in [("panel_strat5", folds_strat), ("key_grouped5", folds_grouped)]:
        print(f"\n=== SPLIT: {split_name} ===", flush=True)
        res_split = {}
        for exp_name, kw in [
            ("A1_linear", {"mode": "linear", "use_sgx30_mask": False, "c2_only": False}),
            ("A2_consensus", {"mode": "consensus", "use_sgx30_mask": False, "c2_only": False}),
            ("A2_C2ONLY", {"mode": "consensus", "use_sgx30_mask": False, "c2_only": True}),
            ("A3_consensus_sgx30", {"mode": "consensus", "use_sgx30_mask": True, "c2_only": False}),
        ]:
            ev = evaluate_oof(queries, folds, **kw)
            pm = ev.pop("per_mol")
            ev["ci95_vs_c2"] = paired_bootstrap_ci(pm, c2_arr)
            ev["ci95_vs_w190"] = paired_bootstrap_ci(pm, ref_w190["per_mol"])
            res_split[exp_name] = ev
            print(
                f"  [{exp_name:18s}] OOF={ev['oof_mrr25']:.5f} (c2only={ev['oof_c2only_mrr25']:.5f}, "
                f"widen={ev['delta_widen']:+.5f} [+{ev['delta_rescue']:.5f}/-{ev['delta_dilution']:.5f}], "
                f"r1_fx/ls={ev['r1_fx']}/{ev['r1_ls']}, W={ev['w_recall_at']}, "
                f"vs_w190 CI={ev['ci95_vs_w190']}) theta={ev['mean_theta']}",
                flush=True,
            )
        results[split_name] = res_split

    out = {
        "audit": audit,
        "fold_info": fold_info,
        "c2_mrr25": round(float(c2_arr.mean()), 5),
        "w190_c2_mrr25": ref_w190["mrr25"],
        "splits": results,
    }
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
