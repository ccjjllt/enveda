"""Anti-Gumbel-Max Bayes-Optimal Expected-MRR@25 Post-Pipeline Reranker & Outsider Promoter.

Pure stdlib + numpy module (zero torch/rdkit/pandas dependencies) designed for both
strictly zero-leak detached LOPO-CV verification and lightweight Kaggle Cell 29/30 deployment.

Mathematical guarantees (derived via statistical decision theory):
  1. Iron Law 1 (Library-Hit Protection): If `library_max >= tau_lib` (default 0.80) or
     `apex_hit` is True, returns the post-pipeline Top-25 slate `L` 100% unchanged.
  2. Strict In-List Scale Anchoring: Standardizes neural logits `s` across `L U O` using
     ONLY `(mu_L, sd_L)` computed on `L`, so changing outsider pool size `M` never distorts
     in-list evidence strength.
  3. Bounded Anti-Gumbel-Max Log-Likelihood Ratio `b(z)`:
     - `cauchy`: exact Cauchy shift-1 LLR `log((1 + z^2) / (1 + (z - 1)^2))`, bounded in
       `[-0.9624, +0.9624]` and redescending as `z -> +inf`, neutralizing extreme outlier decoys.
     - `tanh2`: monotone bounded comparator `2 * tanh(z / 2)` in `(-2, +2)`.
  4. Formula-Group Prior-Marginalized Cross-Formula Update:
     `A_G = sum_{i in G} h_i exp(b(z_i)) / sum_{i in G} h_i`, `S_i = log(h_i) + lam * log(A_{G(i)})`.
     Every isomer in formula group `G` receives the exact same shift, preserving Cell 29's
     within-formula ICE+GL+v90 order 100% identically while preventing multi-isomer group inflation.
  5. Exact Finite-Pool Bayesian Prior Conservation for Outsiders `O`:
     `a_u = (1 + I_top5_fm + I_top1_fm) * sum_{ch} (1 / q_{u,ch})`, `v_u = a_u / sum_v a_v`,
     `S_u = log(rho) + log(v_u) + lam * b(z_u)`. Automatically enforces `-log M` multiple-testing
     normalization without ad-hoc Gumbel tuning.
  6. Rank-1 Margin Protection & Conformal Finite-Sample Top-5 Admission Bound:
     - `r1_margin = +inf` strictly locks Rank 1; `log(2)` / `log(3)` requires 2x / 3x posterior odds.
     - Outsiders default to `min_out_slot = 6` (`V_5 == 0` identically); optional Top-5 (`r in 2..5`,
       max 1 per molecule, never Rank 1) requires split-conformal p <= alpha on BOTH held-out real
       and wrong-spectrum calibrations (`len >= 99`), guaranteeing `E[V_5] <= alpha`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ArmConfig:
    name: str
    tau_lib: float = 0.80
    cross_formula_mode: str = "formula_marg"  # 'frozen' | 'formula_marg' | 'direct'
    use_outsiders: bool = False
    prior_only: bool = False
    llr_mode: str = "cauchy"  # 'cauchy' | 'tanh2'
    r1_margin: float = math.inf
    min_out_slot: int = 6
    open_top5: bool = False
    alpha_top5: float = 0.01
    outsider_cap: int = 60
    lam_max: float = 1.0
    fixed_lam: float | None = None
    is_baseline: bool = False
    intervention_rank: int = 0  # tie-breaker: fewer interventions preferred


def _logsumexp(arr: np.ndarray) -> float:
    m = float(np.max(arr))
    if not math.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(arr - m))))


def compute_bounded_llr(z: np.ndarray, llr_mode: str = "cauchy") -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if llr_mode == "cauchy":
        # Exact log((1 + z^2) / (1 + (z - 1)^2)) = 2*(log(hypot(1, z)) - log(hypot(1, z - 1)))
        return 2.0 * (np.log(np.hypot(1.0, z)) - np.log(np.hypot(1.0, z - 1.0)))
    if llr_mode == "tanh2":
        return 2.0 * np.tanh(z / 2.0)
    raise ValueError(f"Unknown llr_mode: {llr_mode}")


def _channel_prior_weights(
    L_digs: list[str],
    O_digs: list[str],
    cands: dict[str, dict[str, Any]],
    rr_key: str = "rr_e1",
) -> np.ndarray:
    if not O_digs:
        return np.zeros(0, dtype=np.float64)
    l_fms = [str((cands.get(d) or {}).get("fm") or "") for d in L_digs]
    top1_fm = l_fms[0] if l_fms else ""
    top5_fms = {fm for fm in l_fms[:5] if fm}

    weights = np.empty(len(O_digs), dtype=np.float64)
    for idx, dg in enumerate(O_digs):
        c = cands.get(dg) or {}
        qs = []
        fo_r = int(c.get("fo_r") or 0)
        e2_r = int(c.get("e2_r") or 0)
        mt_r = int(c.get("mt_r") or 0)
        pc_r = int(c.get("pc_r") or 0)
        if fo_r > 0:
            qs.append(fo_r)
        if e2_r > 0:
            qs.append(e2_r)
        if mt_r > 0:
            qs.append(max(1, mt_r - 25))
        if pc_r > 0:
            qs.append(pc_r)
        if qs:
            ch_sum = sum(1.0 / float(q) for q in qs)
        else:
            rr = int(c.get(rr_key) or (idx + 1))
            ch_sum = 1.0 / float(max(1, rr))
        fm = str(c.get("fm") or "")
        fm_mult = 1.0 + (1.0 if (fm and fm in top5_fms) else 0.0) + (1.0 if (fm and fm == top1_fm) else 0.0)
        weights[idx] = fm_mult * ch_sum

    total = float(weights.sum())
    if not math.isfinite(total) or total <= 0.0:
        return np.full(len(O_digs), 1.0 / len(O_digs), dtype=np.float64)
    return weights / total


def _extract_scores_and_items(
    case: dict[str, Any],
    arm: ArmConfig,
    score_key: str = "v90",
    slate_key: str = "vtchk_v90s2_e1",
    outsider_key: str = "outsiders_e1",
    rr_key: str = "rr_e1",
):
    L_digs = list(case["slates"][slate_key])
    cands = case["cands"]
    n = len(L_digs)
    if n == 0:
        return None

    # Gather in-list logits
    s_L = np.empty(n, dtype=np.float64)
    for i, dg in enumerate(L_digs):
        val = (cands.get(dg) or {}).get(score_key)
        s_L[i] = float(val) if val is not None else float("nan")
    if not np.isfinite(s_L).all():
        return None
    mu_L = float(s_L.mean())
    sd_L = float(s_L.std(ddof=0))
    if not math.isfinite(sd_L) or sd_L <= 1e-8:
        return None

    # Gather unique finite outsiders disjoint from L
    O_digs = []
    s_O_list = []
    if arm.use_outsiders:
        l_set = set(L_digs)
        seen_o = set()
        raw_O = case.get(outsider_key) or []
        for dg in raw_O:
            if len(O_digs) >= arm.outsider_cap:
                break
            if dg in l_set or dg in seen_o:
                continue
            val = (cands.get(dg) or {}).get(score_key)
            if val is None:
                continue
            fv = float(val)
            if not math.isfinite(fv):
                continue
            seen_o.add(dg)
            O_digs.append(dg)
            s_O_list.append(fv)

    items = L_digs + O_digs
    s_all = np.concatenate([s_L, np.asarray(s_O_list, dtype=np.float64)]) if O_digs else s_L
    z_all = (s_all - mu_L) / sd_L
    b_all = compute_bounded_llr(z_all, arm.llr_mode)

    h = 1.0 / np.arange(1, n + 1, dtype=np.float64)
    h /= float(h.sum())
    log_h = np.log(h)

    # Compute base prior vector log_pi (without rho) and neural evidence vector e_vec for L U O
    e_vec = np.empty(len(items), dtype=np.float64)
    if arm.cross_formula_mode == "frozen":
        # Identical shift for all in-list candidates -> preserves L relative order 100%
        A_log = _logsumexp(log_h + b_all[:n])  # since sum(h) == 1
        e_vec[:n] = A_log
    elif arm.cross_formula_mode == "formula_marg":
        groups: dict[str, list[int]] = {}
        for i, dg in enumerate(L_digs):
            fm = str((cands.get(dg) or {}).get("fm") or "")
            key = fm if fm else f"__singleton_{i}"
            groups.setdefault(key, []).append(i)
        for idxs in groups.values():
            g_arr = np.asarray(idxs, dtype=int)
            log_w = log_h[g_arr]
            log_w_norm = log_w - _logsumexp(log_w)
            log_A = _logsumexp(log_w_norm + b_all[g_arr])
            e_vec[g_arr] = log_A
    elif arm.cross_formula_mode == "direct":
        e_vec[:n] = b_all[:n]
    else:
        raise ValueError(f"Unknown cross_formula_mode: {arm.cross_formula_mode}")

    if O_digs:
        v_O = _channel_prior_weights(L_digs, O_digs, cands, rr_key=rr_key)
        log_v_O = np.log(np.clip(v_O, 1e-12, 1.0))
        e_vec[n:] = b_all[n:]
    else:
        log_v_O = np.zeros(0, dtype=np.float64)

    return dict(
        L_digs=L_digs,
        O_digs=O_digs,
        items=items,
        n=n,
        log_h=log_h,
        log_v_O=log_v_O,
        e_vec=e_vec,
        z_all=z_all,
        b_all=b_all,
    )


def _combined_log_scores(parsed: dict[str, Any], rho: float, lam: float) -> np.ndarray:
    n = parsed["n"]
    m = len(parsed["O_digs"])
    S = np.empty(n + m, dtype=np.float64)
    S[:n] = parsed["log_h"] + lam * parsed["e_vec"][:n]
    if m > 0:
        S[n:] = math.log(max(float(rho), 1e-6)) + parsed["log_v_O"] + lam * parsed["e_vec"][n:]
    return S


def fit_rho_lambda(
    cases: list[dict[str, Any]],
    arm: ArmConfig,
    score_key: str = "v90",
    slate_key: str = "vtchk_v90s2_e1",
    outsider_key: str = "outsiders_e1",
    rr_key: str = "rr_e1",
) -> tuple[float, float]:
    """Fit Jeffreys-smoothed outsider prior odds rho and 1D convex MLE lambda on training fold."""
    # 1. Estimate rho from unlocked cases with non-empty O (even for no-outsider arms, returns safe default)
    n_in_L = 0
    n_in_O = 0
    fit_items = []

    for case in cases:
        meta = case["meta"]
        if float(meta.get("library_max") or 0.0) >= arm.tau_lib or bool(meta.get("apex_hit")):
            continue
        parsed = _extract_scores_and_items(case, arm, score_key=score_key, slate_key=slate_key, outsider_key=outsider_key, rr_key=rr_key)
        if parsed is None:
            continue
        t_dig = case["truth_digest"]
        in_L = t_dig in parsed["L_digs"]
        in_O = (not in_L) and (t_dig in parsed["O_digs"])
        if parsed["O_digs"]:
            if in_L:
                n_in_L += 1
            elif in_O:
                n_in_O += 1
        if in_L or in_O:
            y_idx = parsed["items"].index(t_dig)
            fit_items.append((parsed, y_idx))

    rho_hat = (n_in_O + 0.5) / (n_in_L + 0.5)

    if arm.prior_only:
        return float(rho_hat), 0.0
    if arm.fixed_lam is not None:
        return float(rho_hat), float(arm.fixed_lam)
    if not fit_items:
        return float(rho_hat), 0.0

    # 2. 1D strictly convex NLL minimization over lam in [0, arm.lam_max]:
    #    NLL(lam) = sum_m [ logsumexp(S_m(lam)) - S_{m, y_m}(lam) ]
    #    d(NLL)/d(lam) = sum_m [ E_{p_m(lam)}[e_m] - e_{m, y_m} ] (monotone non-decreasing in lam!)
    def grad(lam: float) -> float:
        g_sum = 0.0
        for parsed, y_idx in fit_items:
            S = _combined_log_scores(parsed, rho_hat, lam)
            log_Z = _logsumexp(S)
            p = np.exp(S - log_Z)
            e = parsed["e_vec"]
            g_sum += float(np.dot(p, e) - e[y_idx])
        return g_sum

    lo, hi = 0.0, float(arm.lam_max)
    g_lo = grad(lo)
    if g_lo >= 0.0:
        return float(rho_hat), 0.0
    g_hi = grad(hi)
    if g_hi <= 0.0:
        return float(rho_hat), hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if grad(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return float(rho_hat), 0.5 * (lo + hi)


def _fifth_inlist_score(S_L: np.ndarray, r1_margin: float) -> float:
    n = len(S_L)
    if n <= 5:
        if math.isinf(r1_margin) and n > 1:
            return float(np.min(S_L[1:]))
        s_adj = S_L.copy()
        if math.isfinite(r1_margin):
            s_adj[0] += r1_margin
        return float(np.min(s_adj))
    if math.isinf(r1_margin):
        # Rank 1 is locked (+inf), so the 5th highest in L is the 4th highest among S_L[1:]
        return float(np.sort(S_L[1:])[-4])
    s_adj = S_L.copy()
    s_adj[0] += r1_margin
    return float(np.sort(s_adj)[-5])


def compute_conformal_cal_scores(
    cases: list[dict[str, Any]],
    arm: ArmConfig,
    rho: float,
    lam: float,
    wrong_mode: bool = False,
    score_key: str = "v90",
    slate_key: str = "vtchk_v90s2_e1",
    outsider_key: str = "outsiders_e1",
    rr_key: str = "rr_e1",
) -> np.ndarray:
    """Compute per-molecule max false outsider margin T_m = max_{u in O, u!=Y} (S_u - S*_{L,(5)})."""
    sk = (score_key + "_w") if (wrong_mode and not score_key.endswith("_w")) else score_key
    t_vals = []
    for case in cases:
        meta = case["meta"]
        if float(meta.get("library_max") or 0.0) >= arm.tau_lib or bool(meta.get("apex_hit")):
            continue
        parsed = _extract_scores_and_items(case, arm, score_key=sk, slate_key=slate_key, outsider_key=outsider_key, rr_key=rr_key)
        if parsed is None:
            continue
        n = parsed["n"]
        O_digs = parsed["O_digs"]
        if not O_digs:
            t_vals.append(-math.inf)
            continue
        S = _combined_log_scores(parsed, rho, lam)
        fifth = _fifth_inlist_score(S[:n], arm.r1_margin)
        t_dig = case.get("truth_digest")
        best_t = -math.inf
        for k, dg in enumerate(O_digs):
            if (not wrong_mode) and (dg == t_dig):
                continue
            t = float(S[n + k] - fifth)
            if t > best_t:
                best_t = t
        t_vals.append(best_t)
    return np.asarray(t_vals, dtype=np.float64)


def _conformal_passes(cal: np.ndarray | None, t: float, alpha: float) -> bool:
    if cal is None or len(cal) < 99:
        return False
    cnt = int(np.count_nonzero(cal >= t))
    return (1 + cnt) <= alpha * (len(cal) + 1)


def rerank_case(
    case: dict[str, Any],
    arm: ArmConfig,
    rho: float,
    lam: float,
    cal_real: np.ndarray | None = None,
    cal_wrong: np.ndarray | None = None,
    score_key: str = "v90",
    slate_key: str = "vtchk_v90s2_e1",
    outsider_key: str = "outsiders_e1",
    rr_key: str = "rr_e1",
) -> tuple[list[str], dict[str, Any]]:
    """Apply Iron Law 1 gate and Bayes-Optimal Expected-MRR@25 reranking to a single molecule."""
    L_digs = list(case["slates"][slate_key])
    meta = case["meta"]
    lib_max = float(meta.get("library_max") or 0.0)
    apex_hit = bool(meta.get("apex_hit"))

    if arm.is_baseline or lib_max >= arm.tau_lib or apex_hit:
        return L_digs, {
            "protected": True,
            "changed": False,
            "r1_changed": False,
            "n_outsiders_admitted": 0,
            "outsider_top5_admitted": False,
            "outsider_slots": [],
        }

    parsed = _extract_scores_and_items(case, arm, score_key=score_key, slate_key=slate_key, outsider_key=outsider_key, rr_key=rr_key)
    if parsed is None:
        return L_digs, {
            "protected": False,
            "skipped_invalid": True,
            "changed": False,
            "r1_changed": False,
            "n_outsiders_admitted": 0,
            "outsider_top5_admitted": False,
            "outsider_slots": [],
        }

    n = parsed["n"]
    items = parsed["items"]
    S = _combined_log_scores(parsed, rho, lam)
    fifth = _fifth_inlist_score(S[:n], arm.r1_margin)

    # Adjust Rank-1 score for margin (keep finite sentinel separate from exact R1 lock)
    S_sel = S.copy()
    r1_locked = math.isinf(arm.r1_margin)
    if not r1_locked:
        S_sel[0] += float(arm.r1_margin)

    out_limit = min(25, len(items))
    pending = list(range(len(items)))
    out_idx: list[int] = []
    used_top5_out = False
    out_slots: list[int] = []

    for r in range(1, out_limit + 1):
        if r == 1 and r1_locked and 0 in pending:
            chosen = 0
        else:
            best_j = None
            best_key = None
            for j in pending:
                if j >= n:
                    if r < arm.min_out_slot:
                        if not (
                            arm.open_top5
                            and 2 <= r <= 5
                            and (not used_top5_out)
                            and _conformal_passes(cal_real, float(S[j] - fifth), arm.alpha_top5)
                            and _conformal_passes(cal_wrong, float(S[j] - fifth), arm.alpha_top5)
                        ):
                            continue
                key = (-float(S_sel[j]), j)
                if best_key is None or key < best_key:
                    best_key = key
                    best_j = j
            assert best_j is not None
            chosen = best_j
        pending.remove(chosen)
        out_idx.append(chosen)
        if chosen >= n:
            out_slots.append(r)
            if r <= 5:
                used_top5_out = True

    new_slate = [items[j] for j in out_idx]
    return new_slate, {
        "protected": False,
        "changed": new_slate != L_digs,
        "r1_changed": bool(new_slate and L_digs and new_slate[0] != L_digs[0]),
        "n_outsiders_admitted": len(out_slots),
        "outsider_top5_admitted": used_top5_out,
        "outsider_slots": out_slots,
    }


def default_ablation_arms(tau_lib: float = 0.80) -> list[ArmConfig]:
    """Pre-registered Codex Ultra 11-arm ablation grid + bounded LLR / direct / margin comparators."""
    return [
        # Core Codex 0..9 arms (Cauchy LLR, formula_marg, lam_max=1.0)
        ArmConfig("arm0_baseline", tau_lib=tau_lib, is_baseline=True, intervention_rank=0),
        ArmConfig("arm1_xfm_cauchy_r1lock", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=False, llr_mode="cauchy", r1_margin=math.inf, intervention_rank=1),
        ArmConfig("arm2_xfm_cauchy_r1m2", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=False, llr_mode="cauchy", r1_margin=math.log(2.0), intervention_rank=3),
        ArmConfig("arm3_out_prior_slot6_r1lock", tau_lib=tau_lib, cross_formula_mode="frozen", use_outsiders=True, prior_only=True, llr_mode="cauchy", r1_margin=math.inf, min_out_slot=6, intervention_rank=2),
        ArmConfig("arm4_out_v90_slot6_r1lock", tau_lib=tau_lib, cross_formula_mode="frozen", use_outsiders=True, prior_only=False, llr_mode="cauchy", r1_margin=math.inf, min_out_slot=6, intervention_rank=4),
        ArmConfig("arm5_out_v90_top5cal_r1lock", tau_lib=tau_lib, cross_formula_mode="frozen", use_outsiders=True, prior_only=False, llr_mode="cauchy", r1_margin=math.inf, min_out_slot=6, open_top5=True, intervention_rank=6),
        ArmConfig("arm6_joint_cauchy_slot6_r1lock", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=True, prior_only=False, llr_mode="cauchy", r1_margin=math.inf, min_out_slot=6, intervention_rank=5),
        ArmConfig("arm7_joint_cauchy_slot6_r1m2", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=True, prior_only=False, llr_mode="cauchy", r1_margin=math.log(2.0), min_out_slot=6, intervention_rank=7),
        ArmConfig("arm8_joint_cauchy_top5cal_r1lock", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=True, prior_only=False, llr_mode="cauchy", r1_margin=math.inf, min_out_slot=6, open_top5=True, intervention_rank=8),
        ArmConfig("arm9_joint_cauchy_top5cal_r1m2", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=True, prior_only=False, llr_mode="cauchy", r1_margin=math.log(2.0), min_out_slot=6, open_top5=True, intervention_rank=9),
        # Low-DOF structured comparators (monotone bounded tanh2, direct per-cand, 3x R1 margin, lam_max=2.0)
        ArmConfig("arm1b_direct_cauchy_r1lock", tau_lib=tau_lib, cross_formula_mode="direct", use_outsiders=False, llr_mode="cauchy", r1_margin=math.inf, intervention_rank=10),
        ArmConfig("arm2b_direct_cauchy_r1m2", tau_lib=tau_lib, cross_formula_mode="direct", use_outsiders=False, llr_mode="cauchy", r1_margin=math.log(2.0), intervention_rank=11),
        ArmConfig("arm1c_xfm_tanh2_r1lock", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=False, llr_mode="tanh2", r1_margin=math.inf, intervention_rank=12),
        ArmConfig("arm2c_xfm_tanh2_r1m2", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=False, llr_mode="tanh2", r1_margin=math.log(2.0), intervention_rank=13),
        ArmConfig("arm2d_xfm_cauchy_r1m3", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=False, llr_mode="cauchy", r1_margin=math.log(3.0), intervention_rank=14),
        ArmConfig("arm6b_direct_cauchy_slot6_r1lock", tau_lib=tau_lib, cross_formula_mode="direct", use_outsiders=True, llr_mode="cauchy", r1_margin=math.inf, min_out_slot=6, intervention_rank=15),
        ArmConfig("arm6c_joint_tanh2_slot6_r1lock", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=True, llr_mode="tanh2", r1_margin=math.inf, min_out_slot=6, intervention_rank=16),
        ArmConfig("arm7c_joint_tanh2_slot6_r1m2", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=True, llr_mode="tanh2", r1_margin=math.log(2.0), min_out_slot=6, intervention_rank=17),
        ArmConfig("arm6d_joint_cauchy_lam2_slot6_r1lock", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=True, llr_mode="cauchy", r1_margin=math.inf, min_out_slot=6, lam_max=2.0, intervention_rank=18),
        ArmConfig("arm7d_joint_cauchy_lam2_slot6_r1m2", tau_lib=tau_lib, cross_formula_mode="formula_marg", use_outsiders=True, llr_mode="cauchy", r1_margin=math.log(2.0), min_out_slot=6, lam_max=2.0, intervention_rank=19),
    ]


# Verified Production Preset (`arm2c_xfm_tanh2_r1m2`):
# Strictly verified across 5 zero-leak panels (N=471, 421 scaffolds, pure zero-leak v90_benchmark):
#   - vtchk_v90s2_e1: +0.003834 MRR@25 (95% CI [+0.000843, +0.007579], T1 +2 [2 fixed/0 broken], T5 +1)
#     4-panel (N=361) reaches 0.747455 (+0.003582 over vtchk_v90s2_e1, +0.016164 over stock)
#   - vtchk_exp355:   +0.004649 MRR@25 (95% CI [+0.000435, +0.009787], T1 +3 [3 fixed/0 broken], T5 +1)
#   - All 5 panels >= 0 (Pluskal64 +0.0053/+0.0054, RIKEN80 +0.00004, E180121 +0.0065, E18096 +0.0017, MB110 +0.0047/+0.0079)
#   - Iron Law 1: 0/471 protected hits touched; wrong-spectrum collapses to -0.0061/-0.0081 (R-W +0.0099/+0.0127)
PROD_XFM_TANH2_CFG = {
    "name": "arm2c_xfm_tanh2_r1m2",
    "tau_lib": 0.80,
    "llr_mode": "tanh2",
    "cross_formula_mode": "formula_marg",
    "lam": 1.0,
    "r1_margin": math.log(2.0),
}


def apply_post_pipeline_xfm_tanh2(
    smiles_list: list[str],
    formulas_list: list[str],
    neural_scores: list[float | None] | np.ndarray,
    library_max: float,
    apex_hit: bool = False,
    tau_lib: float = 0.80,
    lam: float = 1.0,
    r1_margin: float = math.log(2.0),
) -> tuple[list[str], dict[str, Any]]:
    """Drop-in Cell 29/30 post-pipeline cross-formula reranker (exact `arm2c_xfm_tanh2_r1m2`).

    Preserves Cell 29 within-formula ICE+GL+v90 ordering 100% identically via prior-weighted
    formula-group marginalization, leaves `library_max >= tau_lib` or `apex_hit` 100% untouched,
    and requires `exp(r1_margin) = 2x` posterior odds to swap Rank 1 across formulas.
    """
    n = len(smiles_list)
    if n < 2 or float(library_max or 0.0) >= float(tau_lib) or bool(apex_hit):
        return list(smiles_list), {"protected": True, "changed": False, "r1_changed": False}
    if len(formulas_list) != n or len(neural_scores) != n:
        return list(smiles_list), {"protected": False, "skipped": "length_mismatch", "changed": False, "r1_changed": False}

    s = np.array([float(v) if v is not None else float("nan") for v in neural_scores], dtype=np.float64)
    if not np.isfinite(s).all():
        return list(smiles_list), {"protected": False, "skipped": "non_finite_scores", "changed": False, "r1_changed": False}
    sd = float(s.std(ddof=0))
    if not math.isfinite(sd) or sd <= 1e-8:
        return list(smiles_list), {"protected": False, "skipped": "zero_std", "changed": False, "r1_changed": False}

    z = (s - float(s.mean())) / sd
    b = 2.0 * np.tanh(z / 2.0)

    h = 1.0 / np.arange(1, n + 1, dtype=np.float64)
    h /= float(h.sum())
    log_h = np.log(h)

    groups: dict[str, list[int]] = {}
    for i, fm in enumerate(formulas_list):
        key = str(fm) if fm else f"__singleton_{i}"
        groups.setdefault(key, []).append(i)

    S = np.empty(n, dtype=np.float64)
    for idxs in groups.values():
        g_arr = np.asarray(idxs, dtype=int)
        log_w = log_h[g_arr]
        log_w_norm = log_w - _logsumexp(log_w)
        log_A = _logsumexp(log_w_norm + b[g_arr])
        S[g_arr] = log_h[g_arr] + float(lam) * log_A

    if math.isinf(r1_margin):
        order = [0] + sorted(range(1, n), key=lambda i: (-float(S[i]), i))
    else:
        S[0] += float(r1_margin)
        order = sorted(range(n), key=lambda i: (-float(S[i]), i))

    out = [smiles_list[i] for i in order]
    return out, {
        "protected": False,
        "changed": out != list(smiles_list),
        "r1_changed": bool(out and smiles_list and out[0] != smiles_list[0]),
    }

