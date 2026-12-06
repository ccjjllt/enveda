"""F1 Post-Pipeline Cross-Formula Bayesian Reranker (`arm2c_xfm_tanh2_r1m2`).

Pure post-pipeline cross-formula update strictly preserving:
  1. Iron Law 1: `library_max >= tau_lib` (0.80) or `apex_hit` -> 100% untouched.
  2. Within-formula order: every isomer in formula group `G` receives the exact
     same prior-marginalized shift `log(A_G)`, preserving Cell 29 ICE+GL order
     100% identically!
  3. Bounded `tanh2` LLR `2 * tanh(z / 2)` anchored strictly to in-list `(mu, sd)`.
  4. Rank-1 margin protection (`r1_margin = log(2)` for 2x posterior odds or `+inf`
     for strict rank-1 lock).
  5. Supports EITHER reusing Cell 10 untouched `v1 + v80` scores (with clean GPU
     subprocess backfill for any missing Top-25 candidates) OR scoring ONLY
     unlocked molecules' Top-25 candidates in a clean GPU subprocess with an
     attached Scorer v90/v91 checkpoint (`--xfm-scorer-ref` / `--xfm-scorer-ckpt`).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_PHYS_SD = (0.104762, 0.120456)
DEFAULT_SCORER1_SD = 5.024121
DEFAULT_SCORER2_SD = 6.241438
DEFAULT_FRAG_SDS = {
    "stein": 0.119787,
    "int": 0.116548,
    "1b": 0.122130,
    "mix50": 0.117031,
}


def _logsumexp(arr: np.ndarray) -> float:
    m = float(np.max(arr))
    if not math.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(arr - m))))


def _codex_contrast(x: np.ndarray, sigma: float) -> np.ndarray:
    """Missing-aware pooled-scale within-group tanh contrast (v95-IsoBayes)."""
    if len(x) < 2 or not np.isfinite(x).all() or not (0.0 < float(sigma) < float("inf")):
        return np.zeros(len(x), dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    rng = hi - lo
    if rng <= 0.0:
        return np.zeros(len(x), dtype=np.float64)
    return 4.0 * math.tanh(rng / (4.0 * float(sigma))) * ((x - lo) / rng - 0.5)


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


def _bounded_tanh2_list(vals: list[float | None]) -> list[float] | None:
    if not vals or any(v is None or not math.isfinite(float(v)) for v in vals):
        return None
    arr = np.asarray([float(v) for v in vals], dtype=np.float64)
    sd = float(arr.std(ddof=0))
    if not math.isfinite(sd) or sd <= 1e-8:
        return None
    z = (arr - float(arr.mean())) / sd
    return [float(2.0 * math.tanh(0.5 * zi)) for zi in z]


def _bounded_tanh2_subset(vals: list[float]) -> list[float]:
    if len(vals) < 2:
        return [0.0 for _ in vals]
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(arr.std(ddof=0))
    if not math.isfinite(sd) or sd <= 1e-8:
        return [0.0 for _ in vals]
    z = (arr - float(arr.mean())) / sd
    return [float(2.0 * math.tanh(0.5 * zi)) for zi in z]


def apply_unified_xfm_bayes(
    top25_plus: list[str],
    top25_minus: list[str],
    formulas_list: list[str],
    library_max: float,
    apex_hit: bool = False,
    v1_scores: dict[str, float] | None = None,
    v2_scores: dict[str, float] | None = None,
    ice_m: dict[str, float] | None = None,
    gl_m: dict[str, float] | None = None,
    eta: float = 0.0,
    rho: float = 0.0,
    beta_iso: float = 0.0,
    rho_iso: float = 0.0,
    alpha_glob: float = 1.0,
    w_gl_iso: float = 0.50,
    r1_margin_iso: float | None = None,
    iso_prior: str = "hp",
    phys_sd: tuple[float, float] = DEFAULT_PHYS_SD,
    scorer1_sd: float = DEFAULT_SCORER1_SD,
    scorer2_sd: float = DEFAULT_SCORER2_SD,
    frag_scores: dict[str, float] | None = None,
    rho_frag: float = 0.0,
    gamma_frag: float = 0.0,
    frag_uncov_only: bool = False,
    frag_sd: float = DEFAULT_FRAG_SDS["stein"],
    iso_r1_lock: bool = False,
    r1_margin: float = math.log(2.0),
    tau_lib: float = 0.80,
) -> tuple[list[str], dict[str, Any]]:
    """Codex Formula #1 + v95-IsoBayes + v97-FragPhys Bayesian reranker."""
    n = len(top25_plus)
    if n < 2 or float(library_max or 0.0) >= float(tau_lib) or bool(apex_hit):
        return list(top25_plus), {"protected": True, "changed": False, "r1_changed": False, "phys_covered": False}
    if len(formulas_list) != n:
        return list(top25_plus), {
            "protected": False,
            "skipped": "length_mismatch",
            "changed": False,
            "r1_changed": False,
            "phys_covered": False,
        }

    # h^+ from post-29b list top25_plus
    raw_hp = np.asarray([1.0 / (i + 1.0) for i in range(n)], dtype=np.float64)
    hp = raw_hp / float(raw_hp.sum())
    log_hp = np.log(hp)

    # h^- from pre-29b list top25_minus matched by SMILES identity
    minus_rank = {s: idx + 1 for idx, s in enumerate(top25_minus)}
    raw_hm = np.asarray([1.0 / float(minus_rank.get(s, n + 1)) for s in top25_plus], dtype=np.float64)
    hm = raw_hm / float(raw_hm.sum())

    # Neural discriminative evidence B(v1), B(v2) over full top25_plus
    b1 = _bounded_tanh2_list([v1_scores.get(s) if v1_scores else None for s in top25_plus])
    b2 = _bounded_tanh2_list([v2_scores.get(s) if v2_scores else None for s in top25_plus])
    if b1 is None and b2 is None and float(rho) == 0.0:
        return list(top25_plus), {
            "protected": False,
            "skipped": "non_finite_scores",
            "changed": False,
            "r1_changed": False,
            "phys_covered": False,
        }
    d = np.zeros(n, dtype=np.float64)
    if b1 is not None and b2 is not None:
        d = (1.0 - float(eta)) * np.asarray(b1, dtype=np.float64) + float(eta) * np.asarray(b2, dtype=np.float64)
    elif b1 is not None:
        d = np.asarray(b1, dtype=np.float64)
    elif b2 is not None:
        d = np.asarray(b2, dtype=np.float64)

    # Formula grouping + pre-29b conditional weights w_j, D_G, q_j
    groups: dict[str, list[int]] = {}
    for i, fm in enumerate(formulas_list):
        groups.setdefault(str(fm) if fm else f"__singleton_{i}", []).append(i)

    D_G: dict[str, float] = {}
    q = np.zeros(n, dtype=np.float64)
    for gkey, idxs in groups.items():
        g_arr = np.asarray(idxs, dtype=int)
        w = hm[g_arr]
        w = w / float(w.sum())
        log_w = np.log(np.maximum(w, 1e-300))
        dg = _logsumexp(log_w + d[g_arr])
        D_G[gkey] = dg
        qg = np.exp(log_w + d[g_arr] - dg)
        q[g_arr] = qg / float(qg.sum())

    hard_r1_lock = math.isinf(r1_margin)
    m_val = 0.0 if hard_r1_lock else float(r1_margin)

    t = np.empty(n, dtype=np.float64)
    gkey_of: list[str] = []
    for i, fm in enumerate(formulas_list):
        gk = str(fm) if fm else f"__singleton_{i}"
        gkey_of.append(gk)
        t[i] = float(log_hp[i]) + float(D_G[gk]) + (m_val if i == 0 else 0.0)

    log_PG = {gk: _logsumexp(t[np.asarray(idxs, dtype=int)]) for gk, idxs in groups.items()}
    log_a = np.asarray([log_PG[gkey_of[i]] + math.log(max(float(q[i]), 1e-300)) for i in range(n)], dtype=np.float64)

    # Missing-aware physical likelihood ratio L_j normalized within each coverage pattern C
    patterns: dict[str, list[int]] = {"ICE_ONLY": [], "GL_ONLY": [], "BOTH": [], "NEITHER": []}
    ice_vals, gl_vals = {}, {}
    for i, s in enumerate(top25_plus):
        vi = ice_m.get(s) if ice_m else None
        vg = gl_m.get(s) if gl_m else None
        hi = vi is not None and math.isfinite(float(vi))
        hg = vg is not None and math.isfinite(float(vg))
        if hi:
            ice_vals[i] = float(vi)
        if hg:
            gl_vals[i] = float(vg)
        if hi and hg:
            patterns["BOTH"].append(i)
        elif hi:
            patterns["ICE_ONLY"].append(i)
        elif hg:
            patterns["GL_ONLY"].append(i)
        else:
            patterns["NEITHER"].append(i)
    phys_covered = bool(patterns["ICE_ONLY"] or patterns["GL_ONLY"] or patterns["BOTH"])

    L = np.ones(n, dtype=np.float64)
    if float(rho) != 0.0 and phys_covered:
        for pat_name in ("ICE_ONLY", "GL_ONLY", "BOTH"):
            idxs = patterns[pat_name]
            if len(idxs) < 2:
                continue
            if pat_name == "ICE_ONLY":
                f_vec = np.asarray(_bounded_tanh2_subset([ice_vals[i] for i in idxs]), dtype=np.float64)
            elif pat_name == "GL_ONLY":
                f_vec = np.asarray(_bounded_tanh2_subset([gl_vals[i] for i in idxs]), dtype=np.float64)
            else:
                bi = np.asarray(_bounded_tanh2_subset([ice_vals[i] for i in idxs]), dtype=np.float64)
                bg = np.asarray(_bounded_tanh2_subset([gl_vals[i] for i in idxs]), dtype=np.float64)
                f_vec = 0.5 * (bi + bg)

            la_sub = log_a[np.asarray(idxs, dtype=int)]
            log_norm = _logsumexp(la_sub + float(rho) * f_vec) - _logsumexp(la_sub)
            for pos_k, cand_i in enumerate(idxs):
                L[cand_i] = math.exp(float(rho) * float(f_vec[pos_k]) - log_norm)

    if frag_scores and float(rho_frag) != 0.0:
        b_frag = _bounded_tanh2_list([frag_scores.get(s) for s in top25_plus])
        if b_frag is not None:
            bf_arr = np.asarray(b_frag, dtype=np.float64)
            log_qL = np.asarray([math.log(max(float(q[i]) * float(L[i]), 1e-300)) for i in range(n)], dtype=np.float64)
            log_base_xfm = np.asarray([log_PG[gkey_of[i]] + log_qL[i] for i in range(n)], dtype=np.float64)
            lnorm_f = _logsumexp(log_base_xfm + float(rho_frag) * bf_arr) - _logsumexp(log_base_xfm)
            for i in range(n):
                L[i] *= math.exp(float(rho_frag) * float(bf_arr[i]) - lnorm_f)

    # Group physical factor F_G = sum_{k in G} q_k * L_k + exact mass-conservation assertion
    log_FG: dict[str, float] = {}
    sum_PG = sum(math.exp(v) for v in log_PG.values())
    sum_PG_FG = 0.0
    for gk, idxs in groups.items():
        fg = sum(float(q[k]) * float(L[k]) for k in idxs)
        log_FG[gk] = math.log(max(fg, 1e-300))
        sum_PG_FG += math.exp(log_PG[gk]) * fg
    assert abs(sum_PG_FG - sum_PG) <= 1e-6 * max(1.0, sum_PG), f"Mass conservation failed: {sum_PG_FG} vs {sum_PG}"

    S_codex1 = np.asarray([float(t[i]) + float(log_FG[gkey_of[i]]) for i in range(n)], dtype=np.float64)
    if (
        float(beta_iso) == 0.0
        and float(rho_iso) == 0.0
        and float(gamma_frag) == 0.0
        and r1_margin_iso is None
        and iso_prior == "hp"
    ):
        S = S_codex1
    else:
        log_hm = np.log(np.maximum(hm, 1e-300))
        if iso_prior == "hm":
            base_iso_prior = log_hm
        elif iso_prior == "mid":
            base_iso_prior = 0.5 * log_hp + 0.5 * log_hm
        elif iso_prior == "hp":
            base_iso_prior = log_hp
        else:
            raise ValueError(f"Unsupported iso_prior: {iso_prior!r}")

        m_iso = m_val if r1_margin_iso is None else (0.0 if math.isinf(float(r1_margin_iso)) else float(r1_margin_iso))
        p_iso_full = base_iso_prior.copy()
        p_iso_full[0] += m_iso

        S = np.empty(n, dtype=np.float64)
        for gk, idxs in groups.items():
            g_arr = np.asarray(idxs, dtype=int)
            if len(g_arr) == 1:
                S[g_arr] = S_codex1[g_arr]
                continue

            if float(alpha_glob) >= 1.0:
                neural_g = d[g_arr]
            else:
                v1_raw = [v1_scores.get(top25_plus[i]) if v1_scores else None for i in idxs]
                v2_raw = [v2_scores.get(top25_plus[i]) if v2_scores else None for i in idxs]
                ok1 = bool(v1_raw and all(v is not None and math.isfinite(float(v)) for v in v1_raw))
                ok2 = bool(v2_raw and all(v is not None and math.isfinite(float(v)) for v in v2_raw))
                if ok1 and ok2:
                    c1 = _codex_contrast(np.asarray([float(v) for v in v1_raw], dtype=np.float64), float(scorer1_sd))
                    c2 = _codex_contrast(np.asarray([float(v) for v in v2_raw], dtype=np.float64), float(scorer2_sd))
                    neural_c = (1.0 - float(eta)) * c1 + float(eta) * c2
                elif ok1:
                    neural_c = _codex_contrast(np.asarray([float(v) for v in v1_raw], dtype=np.float64), float(scorer1_sd))
                elif ok2:
                    neural_c = _codex_contrast(np.asarray([float(v) for v in v2_raw], dtype=np.float64), float(scorer2_sd))
                else:
                    neural_c = np.zeros(len(g_arr), dtype=np.float64)
                neural_g = (1.0 - float(alpha_glob)) * neural_c + float(alpha_glob) * d[g_arr]

            pats: dict[tuple[bool, bool], list[int]] = {}
            for row_i, cand_i in enumerate(idxs):
                pats.setdefault((cand_i in ice_vals, cand_i in gl_vals), []).append(row_i)
            has_icegl_pair = any((hi or hg) and len(p_rows) >= 2 for (hi, hg), p_rows in pats.items())

            f_frag = np.zeros(len(g_arr), dtype=np.float64)
            if frag_scores is not None and float(gamma_frag) != 0.0 and ((not frag_uncov_only) or (not has_icegl_pair)):
                frag_raw = [frag_scores.get(top25_plus[i]) for i in idxs]
                if frag_raw and all(v is not None and math.isfinite(float(v)) for v in frag_raw):
                    f_frag = _codex_contrast(np.asarray([float(v) for v in frag_raw], dtype=np.float64), float(frag_sd))

            a_g = p_iso_full[g_arr] + float(beta_iso) * neural_g + float(gamma_frag) * f_frag
            logb = a_g - _logsumexp(a_g)
            u_g = logb.copy()

            if float(rho_iso) != 0.0:
                for (hi, hg), p_rows in pats.items():
                    if not (hi or hg) or len(p_rows) < 2:
                        continue
                    idx_a = np.asarray(p_rows, dtype=int)
                    if hi and hg:
                        ci = _codex_contrast(
                            np.asarray([ice_vals[idxs[r]] for r in p_rows], dtype=np.float64),
                            float(phys_sd[0]),
                        )
                        cg = _codex_contrast(
                            np.asarray([gl_vals[idxs[r]] for r in p_rows], dtype=np.float64),
                            float(phys_sd[1]),
                        )
                        f_phys = (1.0 - float(w_gl_iso)) * ci + float(w_gl_iso) * cg
                    elif hi:
                        f_phys = _codex_contrast(
                            np.asarray([ice_vals[idxs[r]] for r in p_rows], dtype=np.float64),
                            float(phys_sd[0]),
                        )
                    else:
                        f_phys = _codex_contrast(
                            np.asarray([gl_vals[idxs[r]] for r in p_rows], dtype=np.float64),
                            float(phys_sd[1]),
                        )
                    h_blk = logb[idx_a] + float(rho_iso) * f_phys
                    lse_blk_ref = _logsumexp(logb[idx_a])
                    u_g[idx_a] = h_blk - _logsumexp(h_blk) + lse_blk_ref
                    blk_new = float(np.sum(np.exp(u_g[idx_a])))
                    blk_ref = math.exp(lse_blk_ref)
                    assert abs(blk_new - blk_ref) <= 1e-9 * max(1.0, blk_ref), (
                        f"Coverage-block mass conservation failed on {gk}: {blk_new} vs {blk_ref}"
                    )

            lse_g = float(log_PG[gk]) + float(log_FG[gk])
            S[g_arr] = lse_g + u_g
            grp_mass_new = float(np.sum(np.exp(S[g_arr])))
            grp_mass_ref = math.exp(lse_g)
            assert abs(grp_mass_new - grp_mass_ref) <= 1e-9 * max(1.0, grp_mass_ref), (
                f"Within-formula group mass conservation failed on {gk}: {grp_mass_new} vs {grp_mass_ref}"
            )
        assert abs(float(np.sum(np.exp(S))) - sum_PG) <= 1e-6 * max(1.0, sum_PG), (
            f"Total mass conservation failed after IsoBayes: {float(np.sum(np.exp(S)))} vs {sum_PG}"
        )

    if hard_r1_lock:
        order = [0] + sorted(range(1, n), key=lambda i: (-float(S[i]), i))
    elif iso_r1_lock:
        order = sorted(range(n), key=lambda i: (-float(S[i]), i))
        if order[0] != 0 and gkey_of[order[0]] == gkey_of[0]:
            order.remove(0)
            order.insert(0, 0)
    else:
        order = sorted(range(n), key=lambda i: (-float(S[i]), i))
    out = [top25_plus[i] for i in order]
    return out, {
        "protected": False,
        "changed": out != list(top25_plus),
        "r1_changed": bool(out and top25_plus and out[0] != top25_plus[0]),
        "phys_covered": phys_covered,
        "S_ordered": [float(S[i]) for i in order],
    }


def apply_cond_dp_deep_pool(
    top25_cur: list[str],
    S_cur: list[float] | np.ndarray | None,
    deep_smis: list[str],
    formulas_map: dict[str, str],
    v1_scores: dict[str, float] | None = None,
    v2_scores: dict[str, float] | None = None,
    eta: float = 0.0,
    eta_same: float = 1.0,
    tau_new: float = 1.5,
    r1_margin: float = math.log(2.0),
    library_max: float = 0.0,
    apex_hit: bool = False,
    tau_lib: float = 0.80,
) -> tuple[list[str], dict[str, Any]]:
    """v95-CondDP: formula-conditional deep-pool posterior + greedy expected-MRR@25 insertion."""
    cur = list(top25_cur[:25])
    diag: dict[str, Any] = {"ins": 0, "same_ins": 0, "novel_ins": 0, "r1_changed": False}
    if not deep_smis or S_cur is None or float(library_max or 0.0) >= float(tau_lib) or bool(apex_hit):
        return cur, diag
    K = len(cur)
    if K < 2 or len(S_cur) != K:
        return cur, diag

    cur_set = set(cur)
    deep_clean: list[str] = []
    seen_deep: set[str] = set()
    for s in deep_smis:
        if s and s not in cur_set and s not in seen_deep:
            seen_deep.add(s)
            deep_clean.append(s)
    if not deep_clean:
        return cur, diag

    union_smis = cur + deep_clean
    cols: list[np.ndarray] = []
    weights: list[float] = []
    if v1_scores and v2_scores:
        w1 = max(0.0, 1.0 - float(eta))
        w2 = max(0.0, float(eta))
        if w1 > 0.0:
            cols.append(np.asarray([float(v1_scores[s]) if (s in v1_scores and v1_scores[s] is not None and math.isfinite(float(v1_scores[s]))) else float("nan") for s in union_smis], dtype=np.float64))
            weights.append(w1)
        if w2 > 0.0:
            cols.append(np.asarray([float(v2_scores[s]) if (s in v2_scores and v2_scores[s] is not None and math.isfinite(float(v2_scores[s]))) else float("nan") for s in union_smis], dtype=np.float64))
            weights.append(w2)
    elif v1_scores:
        cols.append(np.asarray([float(v1_scores[s]) if (s in v1_scores and v1_scores[s] is not None and math.isfinite(float(v1_scores[s]))) else float("nan") for s in union_smis], dtype=np.float64))
        weights.append(1.0)
    elif v2_scores:
        cols.append(np.asarray([float(v2_scores[s]) if (s in v2_scores and v2_scores[s] is not None and math.isfinite(float(v2_scores[s]))) else float("nan") for s in union_smis], dtype=np.float64))
        weights.append(1.0)
    if not cols:
        return cur, diag

    X = np.column_stack(cols)
    w_act = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(X[:K]).all():
        return cur, diag
    mu = X[:K].mean(axis=0)
    sd = X[:K].std(axis=0)
    use = sd > 1e-8
    valid = np.isfinite(X).all(axis=1)
    if not use.any():
        return cur, diag

    d = np.zeros(len(X), dtype=np.float64)
    w_norm = w_act[use] / float(w_act[use].sum())
    d[valid] = (2.0 * np.tanh((X[valid][:, use] - mu[use]) / (2.0 * sd[use]))) @ w_norm

    S_arr = np.asarray(S_cur, dtype=np.float64)
    if not np.isfinite(S_arr).all():
        return cur, diag
    u = S_arr - _logsumexp(S_arr)
    z = np.full(len(X), -float("inf"), dtype=np.float64)
    z[:K] = u

    bins: dict[Any, list[int]] = {}
    for idx_u, smi_u in enumerate(union_smis):
        fm = str(formulas_map.get(smi_u, "") or "")
        bins.setdefault(fm if fm else (None, idx_u), []).append(idx_u)
    u_mean = float(u.mean())
    d_mean = float(d[:K].mean())
    for g_list in bins.values():
        g_arr = np.asarray(g_list, dtype=int)
        ii = g_arr[g_arr < K]
        yy = g_arr[(g_arr >= K) & valid[g_arr]]
        if not len(yy):
            continue
        if len(ii):
            b = d[yy] - _logsumexp(d[ii]) - float(eta_same)
            h = _logsumexp(np.r_[0.0, b])
            z[ii] = u[ii] - h
            z[yy] = _logsumexp(u[ii]) + b - h
        else:
            z[yy] = u_mean + d[yy] - d_mean - float(tau_new)

    logp = z - _logsumexp(z)
    p = np.exp(logp)
    work = list(range(K))
    v = 1.0 / np.arange(1, K + 1, dtype=np.float64)
    dv = v - np.r_[v[1:], 0.0]
    deep_order = K + np.argsort(-logp[K:], kind="stable")
    cur_fms = {str(formulas_map.get(s, "") or "") for s in cur if formulas_map.get(s)}

    hard_r1_lock = math.isinf(float(r1_margin))
    for y_idx in deep_order:
        y_i = int(y_idx)
        if not math.isfinite(float(logp[y_i])):
            continue
        p_work = p[np.asarray(work, dtype=int)]
        delta = np.cumsum(((float(p[y_i]) - p_work) * dv)[::-1])[::-1]
        if hard_r1_lock or (float(logp[y_i]) - float(logp[work[0]]) <= float(r1_margin)):
            delta[0] = -float("inf")
        k = int(np.argmax(delta))
        if delta[k] > 0.0:
            work.insert(k, y_i)
            work.pop()
            diag["ins"] += 1
            y_fm = str(formulas_map.get(union_smis[y_i], "") or "")
            if y_fm and y_fm in cur_fms:
                diag["same_ins"] += 1
            else:
                diag["novel_ins"] += 1

    out_smis = [union_smis[i] for i in work[:25]]
    diag["r1_changed"] = bool(out_smis and cur and out_smis[0] != cur[0])
    return out_smis, diag


def _find_scorer_bundle(mount_substr: str, ckpt: str) -> str | None:
    hits = sorted(
        [p.parent for p in Path("/kaggle/input").rglob(ckpt) if mount_substr.lower() in str(p).lower()],
        key=lambda x: len(str(x)),
    )
    return str(hits[0]) if hits else None


def _load_v90_scorer_class(bundle: str, runtime_fallback: str = "/kaggle/working/v90_runtime"):
    bdir = Path(bundle)
    fb = Path(runtime_fallback)
    for d in (str(bdir), str(fb)):
        if d not in sys.path and os.path.isdir(d):
            sys.path.insert(0, d)
    # Auto-detect v91 or v90 module names inside bundle first, then fallback to v90_runtime
    if (bdir / "inference_v91.py").is_file():
        for name in ("features_v91", "model_v91", "inference_v91"):
            fp = bdir / f"{name}.py"
            if fp.is_file():
                spec = importlib.util.spec_from_file_location(name, fp)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
        inf_mod = sys.modules["inference_v91"]
        return getattr(inf_mod, "ScorerV91", getattr(inf_mod, "ScorerV90"))
    for name in ("features_v90", "model_v90", "inference_v90"):
        fp = bdir / f"{name}.py"
        if not fp.is_file():
            fp = fb / f"{name}.py"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing {name}.py in {bdir} and {fb}")
        spec = importlib.util.spec_from_file_location(name, fp)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules["inference_v90"].ScorerV90


def _score_v90_json_cli(bundle: str, ckpt: str, req_json: str, q_pq: str, out_json: str, dev: str) -> None:
    import torch

    torch.set_num_threads(4)
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    ScorerCls = _load_v90_scorer_class(bundle)
    scorer = ScorerCls(bundle, checkpoint=ckpt, device=dev)
    reqs = json.loads(Path(req_json).read_bytes())
    q = pd.read_parquet(q_pq)
    q["molecule_id"] = q["molecule_id"].astype(str)
    qmap = {mid: g.to_dict("records") for mid, g in q.groupby("molecule_id", sort=False)}
    out: dict[str, dict[str, float]] = {}
    n_ok = 0
    for mid, smis in reqs.items():
        if not smis:
            continue
        sc = scorer.score_candidates(qmap.get(str(mid), []), list(smis))
        d = {s: float(v) for s, v in zip(smis, sc) if np.isfinite(v)}
        n_ok += len(d)
        out[str(mid)] = d
    Path(out_json).write_text(json.dumps(out))
    print(f"[xfm-scorer] scored {len(out)} mols ({n_ok} ok cands) on {dev} from {bundle}/{ckpt}", flush=True)


def _score_legacy_bundle_json_cli(bundle: str, req_json: str, q_pq: str, out_json: str, dev: str) -> None:
    import types
    import torch
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(4)
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    bdir = Path(bundle)
    pkg_name = "_xfm_casmi_own"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(bdir)]
    sys.modules[pkg_name] = pkg
    for name in ("features", "model"):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{name}", bdir / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    kf = sys.modules[f"{pkg_name}.features"]
    SpectrumCandidateModel = sys.modules[f"{pkg_name}.model"].SpectrumCandidateModel

    cfg = next(
        json.load(open(bdir / c))
        for c in ("config_used.json", "config.json")
        if (bdir / c).is_file()
    )
    net = SpectrumCandidateModel(cfg).to(dev)
    state = torch.load(bdir / "final_model.pt", map_location=dev, weights_only=True)
    net.load_state_dict(state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state)
    net.eval()

    reqs = json.loads(Path(req_json).read_bytes())
    q = pd.read_parquet(q_pq)
    q["molecule_id"] = q["molecule_id"].astype(str)
    qmap = {mid: g for mid, g in q.groupby("molecule_id", sort=False)}
    fp_cache: dict[str, np.ndarray | None] = {}

    out: dict[str, dict[str, float]] = {}
    n_ok = 0
    with torch.inference_mode():
        for mid, smis in reqs.items():
            sub = qmap.get(str(mid))
            if sub is None or not smis:
                continue
            recs = []
            for r in sub.itertuples(index=False):
                try:
                    pk, npk = kf.peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, int(cfg["max_peaks"]))
                    if npk < int(cfg.get("min_peaks", 1)):
                        continue
                    mt, ai = kf.metadata(r.precursor_mz, r.adduct, r.ionization_mode, r.collision_energy_ev)
                    recs.append((pk, npk, mt, ai))
                except Exception:
                    continue
            if not recs:
                continue
            fps = []
            valid_smis = []
            for s in smis:
                if s not in fp_cache:
                    try:
                        fp_cache[s] = kf.structure(s, int(cfg["fp_bits"]))[-1]
                    except Exception:
                        fp_cache[s] = None
                if fp_cache[s] is not None:
                    fps.append(fp_cache[s])
                    valid_smis.append(s)
            if not fps:
                continue
            F = torch.tensor(np.stack(fps), device=dev, dtype=torch.float32)
            M = net.encode_molecules(F)
            cos_all, fp_all = [], []
            for st in range(0, len(recs), 64):
                b = recs[st : st + 64]
                x = torch.tensor(np.stack([v[0] for v in b]), device=dev)
                lengths = torch.tensor([v[1] for v in b], device=dev, dtype=torch.long)
                meta = torch.tensor(np.stack([v[2] for v in b]), device=dev)
                adduct = torch.tensor([v[3] for v in b], device=dev, dtype=torch.long)
                Z, P = net.encode_spectra(x, lengths, meta, adduct)
                cos_all.append((Z @ M.T).cpu().numpy())
                fp_all.append((P @ F.T / float(cfg["fp_bits"])).cpu().numpy())
            cos = np.concatenate(cos_all)
            fpp = np.concatenate(fp_all)
            sc = (cos / float(cfg["temperature"]) + float(cfg["fp_score_weight"]) * fpp).mean(0).astype(np.float64)
            d = {s: float(v) for s, v in zip(valid_smis, sc) if np.isfinite(v)}
            n_ok += len(d)
            out[str(mid)] = d
    Path(out_json).write_text(json.dumps(out))
    print(f"[xfm-legacy] scored {len(out)} mols ({n_ok} ok cands) on {dev} from {bundle}", flush=True)


def _zscore_dict(d: dict[str, float], smis: list[str]) -> dict[str, float]:
    vals = [(s, d[s]) for s in smis if s in d and math.isfinite(d[s])]
    if len(vals) < 2:
        return {}
    arr = np.array([v for _, v in vals], dtype=np.float64)
    sd = float(arr.std(ddof=0))
    if sd <= 1e-8:
        return {}
    mu = float(arr.mean())
    return {s: float((v - mu) / sd) for s, v in vals}


def _collect_e004_deep_candidates(
    root_p: Path,
    unlocked_top25: dict[str, list[str]],
    digest_fn,
    max_deep: int = 25,
) -> dict[str, list[str]]:
    """Collect deduplicated deep candidates (ranks 26+) from e004_candidate_inputs.json for unlocked mols."""
    e004_p = root_p / "e004_candidate_inputs.json"
    if not e004_p.is_file() or not unlocked_top25 or int(max_deep) <= 0:
        return {}
    payload = json.loads(e004_p.read_bytes())
    out: dict[str, list[str]] = {}
    for mid, top25 in unlocked_top25.items():
        seen = set(top25)
        taken = {digest_fn(s) for s in top25}
        taken.discard("")
        picked: list[str] = []

        def _try_add(s_raw: Any) -> bool:
            s = str(s_raw or "").strip()
            if not s or s == "CCO" or s in seen:
                return False
            seen.add(s)
            dg = digest_fn(s)
            if not dg or dg in taken:
                return False
            taken.add(dg)
            picked.append(s)
            return len(picked) >= int(max_deep)

        pref = list(payload.get("prefusion", {}).get(mid) or [])
        for s_raw in pref[25:]:
            if _try_add(s_raw):
                break
        if len(picked) < int(max_deep):
            eng = (payload.get("engine2", {}).get(mid) or {}).get("smiles") or []
            pc = (payload.get("pubchem", {}).get(mid) or {}).get("pc") or []
            ovf = list(payload.get("fusion_overflow", {}).get(mid) or [])
            tail = list(payload.get("base_tail", {}).get(mid) or [])
            srcs = (pref, ovf, eng, tail, pc)
            depth = max((len(v) for v in srcs), default=0)
            for r in range(depth):
                if len(picked) >= int(max_deep):
                    break
                for v in srcs:
                    if r < len(v) and _try_add(v[r]):
                        break
        if picked:
            out[mid] = picked
    return out


def _compute_frag_scores_for_mols(
    reqs_top25: dict[str, list[str]],
    q_pq: str,
    frag_kind: str,
) -> dict[str, dict[str, float]]:
    """Compute exact-mass bond-cleavage FragPhys scores strictly for unlocked molecules."""
    if not reqs_top25:
        return {}
    sib = Path(__file__).resolve().parent / "frag_phys_magma.py"
    spec = importlib.util.spec_from_file_location("_sov_frag_phys", sib)
    fp_mod = importlib.util.module_from_spec(spec)
    sys.modules["_sov_frag_phys"] = fp_mod
    spec.loader.exec_module(fp_mod)

    q_df = pd.read_parquet(q_pq)
    q_df["molecule_id"] = q_df["molecule_id"].astype(str)
    wanted_mids = set(reqs_top25.keys())
    q_sub = q_df[q_df["molecule_id"].isin(wanted_mids)]
    q_scans_map = {
        str(m): fp_mod.prepare_query_scans(g.to_dict("records"))
        for m, g in q_sub.groupby("molecule_id", sort=False)
    }

    tbl_cache: dict[str, Any] = {}
    out: dict[str, dict[str, float]] = {}
    for mid, smis in reqs_top25.items():
        scans = q_scans_map.get(mid, [])
        d: dict[str, float] = {}
        for s in smis:
            if s not in tbl_cache:
                tbl_cache[s] = fp_mod.build_fragment_mass_table(s)
            st, si, s1 = fp_mod.score_query_against_table(tbl_cache[s], scans)
            if frag_kind == "stein":
                d[s] = st
            elif frag_kind == "int":
                d[s] = si
            elif frag_kind == "1b":
                d[s] = s1
            elif frag_kind == "mix50":
                d[s] = 0.5 * st + 0.5 * s1
            else:
                raise ValueError(f"Unsupported frag_kind: {frag_kind!r}")
        out[mid] = d
    return out


def run_xfm_bayes_post(
    root: Path | str,
    comp: Path | str,
    pub_bundle: str | None = None,
    ours_bundle: str | None = None,
    scorer_ref: str | None = None,
    scorer_ckpt: str = "best_validation_model.pt",
    scorer2_ref: str | None = None,
    scorer2_ckpt: str = "best_validation_model.pt",
    tau_lib: float = 0.80,
    lam: float = 1.0,
    eta: float = 0.0,
    rho: float = 0.0,
    beta_iso: float = 0.0,
    rho_iso: float = 0.0,
    alpha_glob: float = 1.0,
    w_gl_iso: float = 0.50,
    r1_margin_iso: float | None = None,
    iso_prior: str = "hp",
    phys_sd: tuple[float, float] = DEFAULT_PHYS_SD,
    scorer1_sd: float | None = None,
    scorer2_sd: float | None = None,
    rho_frag: float = 0.0,
    gamma_frag: float = 0.0,
    frag_kind: str = "stein",
    frag_uncov_only: bool = False,
    enable_cond_dp: bool = False,
    dp_eta_same: float = 1.0,
    dp_tau_new: float = 1.5,
    dp_max_deep: int = 25,
    iso_r1_lock: bool = False,
    r1_margin: float = math.log(2.0),
    is_rerun: bool = False,
) -> dict[str, Any]:
    import torch
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as _rdmd
    from rdkit.Chem.MolStandardize import rdMolStandardize as _rdms

    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    root_p = Path(root)
    sub_p = root_p / "submission.csv"
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub.columns else "predicted_smiles"
    scorer2_ref = None if (not scorer2_ref or str(scorer2_ref).lower() == "none") else str(scorer2_ref)
    if scorer1_sd is None:
        scorer1_sd = DEFAULT_SCORER2_SD if (scorer_ref and "v90" in str(scorer_ref).lower()) else DEFAULT_SCORER1_SD
    if scorer2_sd is None:
        scorer2_sd = DEFAULT_SCORER1_SD if (scorer2_ref and "v91" in str(scorer2_ref).lower()) else DEFAULT_SCORER2_SD
    frag_sd = float(DEFAULT_FRAG_SDS.get(frag_kind, DEFAULT_FRAG_SDS["stein"]))

    _taut = _rdms.TautomerEnumerator()
    fm_cache: dict[str, str] = {}
    dig_cache: dict[str, str] = {}

    def _get_fm(smi: str) -> str:
        if smi not in fm_cache:
            mol = Chem.MolFromSmiles(smi)
            fm_cache[smi] = _rdmd.CalcMolFormula(mol) if mol is not None else ""
        return fm_cache[smi]

    def _get_dig(smi: str) -> str:
        if smi not in dig_cache:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                dig_cache[smi] = ""
            else:
                try:
                    m2 = Chem.Mol(mol)
                    Chem.RemoveStereochemistry(m2)
                    can = _taut.Canonicalize(m2)
                    ik14 = Chem.MolToInchiKey(can)[:14] or ""
                    heavy: dict[str, int] = {}
                    for a in can.GetAtoms():
                        sym = a.GetSymbol()
                        if sym != "H":
                            heavy[sym] = heavy.get(sym, 0) + 1
                    payload = json.dumps([ik14, sorted(heavy.items())], separators=(",", ":")).encode()
                    dig_cache[smi] = hashlib.sha256(payload).hexdigest()
                except Exception:
                    dig_cache[smi] = ""
        return dig_cache[smi]

    # 1. Load Iron Law 1 guards (library_max >= tau_lib or apex_hit)
    lib_max_map: dict[str, float] = {}
    ev_p = root_p / "frozen_candidate_evidence.parquet"
    if ev_p.is_file():
        ev_df = pd.read_parquet(ev_p, columns=["molecule_id", "library_max"])
        lib_max_map = {
            str(k): float(v)
            for k, v in ev_df.groupby("molecule_id")["library_max"].max().to_dict().items()
            if v is not None and math.isfinite(float(v))
        }

    pre_apex_r1: dict[str, str] = {}
    pre_apex_p = root_p / "submission_pre_apex_extlib.csv"
    if pre_apex_p.is_file():
        pa_df = pd.read_csv(pre_apex_p, dtype=str, keep_default_na=False)
        pa_col = "smiles" if "smiles" in pa_df.columns else "predicted_smiles"
        pre_apex_r1 = {str(m): str(s).replace(" ", ";").split(";")[0] for m, s in zip(pa_df.molecule_id, pa_df[pa_col])}

    # Check post-apex checkpoint (before P5/UNIQ/VT) if available to detect apex_hit accurately
    post_apex_r1: dict[str, str] = {}
    for ckpt_name in ("submission_pre_p5tail.csv", "submission_pre_uniq.csv", "submission_pre_npx.csv", "submission_pre_e180x.csv"):
        cp = root_p / ckpt_name
        if cp.is_file():
            cdf = pd.read_csv(cp, dtype=str, keep_default_na=False)
            c_col = "smiles" if "smiles" in cdf.columns else "predicted_smiles"
            post_apex_r1 = {str(m): str(s).replace(" ", ";").split(";")[0] for m, s in zip(cdf.molecule_id, cdf[c_col])}
            break

    # Load pre-Cell-29 slate (for h^- conditional formula priors) and ICE+GL out dicts
    pre_29b_map: dict[str, list[str]] = {}
    pre_29b_p = root_p / "submission_pre_29b.csv"
    if not pre_29b_p.is_file():
        pre_29b_p = root_p / "submission_pre_icegl2.csv"
    if pre_29b_p.is_file():
        p29_df = pd.read_csv(pre_29b_p, dtype=str, keep_default_na=False)
        p29_col = "smiles" if "smiles" in p29_df.columns else "predicted_smiles"
        for m_id, s_raw in zip(p29_df.molecule_id, p29_df[p29_col]):
            sep_p = ";" if ";" in s_raw else " "
            pre_29b_map[str(m_id)] = [x for x in str(s_raw).split(sep_p) if x][:25]

    ice_out_map: dict[str, dict[str, float]] = {}
    gl_out_map: dict[str, dict[str, float]] = {}
    ice_p = root_p / "ice_work" / "ice_out.json"
    if ice_p.is_file():
        raw_ice = json.loads(ice_p.read_bytes())
        if isinstance(raw_ice, dict):
            ice_out_map = raw_ice
    gl_p = root_p / "gl_work" / "gl_out.json"
    if gl_p.is_file():
        raw_gl = json.loads(gl_p.read_bytes())
        if isinstance(raw_gl, dict):
            gl_out_map = raw_gl

    # Identify unlocked molecules needing Top-25 scores (and up to 2 smoke molecules for self-check)
    unlocked_top25: dict[str, list[str]] = {}
    smoke_sample_reqs: dict[str, list[str]] = {}
    apex_hit_map: dict[str, bool] = {}
    for mid_raw, raw in zip(sub.molecule_id, sub[col]):
        mid = str(mid_raw)
        sep = ";" if ";" in raw else " "
        cands = [s for s in raw.split(sep) if s][:25]
        if len(cands) >= 2 and len(smoke_sample_reqs) < 2:
            smoke_sample_reqs[mid] = cands
        cur_post_r1 = post_apex_r1.get(mid, cands[0] if cands else "")
        is_apex = bool(mid in pre_apex_r1 and pre_apex_r1[mid] and pre_apex_r1[mid] != cur_post_r1)
        apex_hit_map[mid] = is_apex
        if len(cands) >= 2 and lib_max_map.get(mid, 0.0) < float(tau_lib) and not is_apex:
            unlocked_top25[mid] = cands

    deep_map = (
        _collect_e004_deep_candidates(root_p, unlocked_top25, _get_dig, max_deep=dp_max_deep)
        if enable_cond_dp and unlocked_top25
        else {}
    )
    unlocked_reqs = {
        mid: list(cands) + list(deep_map.get(mid, []))
        for mid, cands in unlocked_top25.items()
    }

    # 2. Obtain Top-25 neural scores for unlocked molecules (or non-mutating smoke self-check)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q_pq = (
        str(root_p / "effective_query_spectra.parquet")
        if (root_p / "effective_query_spectra.parquet").is_file()
        else str(Path(comp) / "test.parquet")
    )
    score_map: dict[str, dict[str, float]] = {}
    score2_map: dict[str, dict[str, float]] = {}
    scorer_mode = "v1_v80"
    scorer2_mode: str | None = None
    smoke_selfcheck: dict[str, Any] | None = None

    def _fetch_v90_scores(s_ref: str, s_ckpt: str, reqs_dict: dict[str, list[str]], tag: str) -> tuple[dict[str, dict[str, float]], str, str]:
        assert s_ref and s_ref != "v1_v80"
        mount_substr = s_ref.split("/")[1] if "/" in s_ref else s_ref
        bdir = _find_scorer_bundle(mount_substr, s_ckpt)
        if not bdir:
            raise FileNotFoundError(f"xfm scorer bundle not found for {s_ref}/{s_ckpt}")
        req_p = root_p / f"xfm_{tag}_req.json"
        out_p = root_p / f"xfm_{tag}_out.json"
        req_p.write_text(json.dumps(reqs_dict))
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "score_v90", bdir, s_ckpt, str(req_p), q_pq, str(out_p), dev],
            check=True,
        )
        return json.loads(out_p.read_bytes()), f"{mount_substr}/{s_ckpt}", str(bdir)

    def _fetch_v1_v80_scores(reqs_dict: dict[str, list[str]], tag: str) -> dict[str, dict[str, float]]:
        # Reuse untouched Cell 10 neural_public.parquet + neural_ours.parquet (+ clean GPU backfill if needed)
        pub_scores: dict[str, dict[str, float]] = {}
        ours_scores: dict[str, dict[str, float]] = {}
        for pq_name, target in (("neural_public.parquet", pub_scores), ("neural_ours.parquet", ours_scores)):
            pq_p = root_p / pq_name
            if pq_p.is_file():
                df_n = pd.read_parquet(pq_p, columns=["molecule_id", "smiles", "neural_score", "neural_ok"])
                for rr in df_n.itertuples(index=False):
                    if bool(rr.neural_ok) and math.isfinite(float(rr.neural_score)):
                        target.setdefault(str(rr.molecule_id), {})[str(rr.smiles)] = float(rr.neural_score)
        for b_label, b_path, target in (("pub", pub_bundle, pub_scores), ("ours", ours_bundle, ours_scores)):
            if not b_path or not Path(b_path, "final_model.pt").is_file():
                continue
            miss = {
                m: [s for s in cs if s not in target.get(m, {})]
                for m, cs in reqs_dict.items()
            }
            miss = {m: cs for m, cs in miss.items() if cs}
            if miss:
                req_p = root_p / f"xfm_{tag}_{b_label}_req.json"
                out_p = root_p / f"xfm_{tag}_{b_label}_out.json"
                req_p.write_text(json.dumps(miss))
                subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "score_legacy", str(b_path), str(req_p), q_pq, str(out_p), dev],
                    check=True,
                )
                add = json.loads(out_p.read_bytes())
                for m, d in add.items():
                    target.setdefault(m, {}).update(d)
        fused: dict[str, dict[str, float]] = {}
        for m, cs in reqs_dict.items():
            zp = _zscore_dict(pub_scores.get(m, {}), cs)
            zo = _zscore_dict(ours_scores.get(m, {}), cs)
            if zp and zo:
                fused[m] = {s: 0.5 * zp[s] + 0.5 * zo[s] for s in cs if s in zp and s in zo}
            elif zo:
                fused[m] = zo
            elif zp:
                fused[m] = zp
        return fused

    frag_map: dict[str, dict[str, float]] = {}
    if unlocked_top25 and (float(rho_frag) != 0.0 or float(gamma_frag) != 0.0):
        frag_map = _compute_frag_scores_for_mols(unlocked_top25, q_pq, frag_kind)

    if unlocked_reqs:
        if scorer_ref and scorer_ref != "v1_v80":
            try:
                score_map, scorer_mode, _ = _fetch_v90_scores(scorer_ref, scorer_ckpt, unlocked_reqs, "v90")
            except FileNotFoundError as exc:
                if not is_rerun:
                    raise
                print("[xfm-bayes] WARNING:", exc, "-> skipping primary", flush=True)
        else:
            score_map = _fetch_v1_v80_scores(unlocked_reqs, "leg")
        if scorer2_ref:
            if scorer2_ref != "v1_v80":
                try:
                    score2_map, scorer2_mode, _ = _fetch_v90_scores(scorer2_ref, scorer2_ckpt, unlocked_reqs, "s2")
                except FileNotFoundError as exc:
                    if not is_rerun:
                        raise
                    print("[xfm-bayes] WARNING scorer2:", exc, "-> ignoring secondary", flush=True)
            else:
                score2_map = _fetch_v1_v80_scores(unlocked_reqs, "leg2")
                scorer2_mode = "v1_v80"
    elif (not is_rerun) and smoke_sample_reqs:
        # Visible Kaggle test.parquet is a 1:1 copy of train.parquet so library_max == 1.0 on all 12 active smoke
        # molecules. Exercise the configured scorer(s) read-only on 2 active molecules WITHOUT mutating submission.csv.
        if scorer_ref and scorer_ref != "v1_v80":
            sc_check, scorer_mode, bdir_str = _fetch_v90_scores(scorer_ref, scorer_ckpt, smoke_sample_reqs, "smoke_v90")
            ok_counts = {m: len([v for v in sc_check.get(m, {}).values() if math.isfinite(float(v))]) for m in smoke_sample_reqs}
            assert len(sc_check) == len(smoke_sample_reqs) and all(v >= 2 for v in ok_counts.values()), (
                f"xfm smoke_selfcheck failed for {scorer_ref}: {ok_counts}"
            )
            smoke_selfcheck = {
                "status": "ok",
                "mode": "score_v90",
                "bundle": bdir_str,
                "n_mols": len(smoke_sample_reqs),
                "n_cands": int(sum(ok_counts.values())),
            }
        else:
            sc_check = _fetch_v1_v80_scores(smoke_sample_reqs, "smoke_leg")
            ok_counts = {m: len([v for v in sc_check.get(m, {}).values() if math.isfinite(float(v))]) for m in smoke_sample_reqs}
            assert len(sc_check) == len(smoke_sample_reqs) and all(v >= 2 for v in ok_counts.values()), (
                f"xfm v1_v80 smoke_selfcheck failed: {ok_counts}"
            )
            smoke_selfcheck = {
                "status": "ok",
                "mode": "v1_v80",
                "n_mols": len(smoke_sample_reqs),
                "n_cands": int(sum(ok_counts.values())),
            }
        if scorer2_ref:
            if scorer2_ref != "v1_v80":
                sc2_check, scorer2_mode, b2_str = _fetch_v90_scores(scorer2_ref, scorer2_ckpt, smoke_sample_reqs, "smoke_s2")
                ok2_counts = {m: len([v for v in sc2_check.get(m, {}).values() if math.isfinite(float(v))]) for m in smoke_sample_reqs}
                assert len(sc2_check) == len(smoke_sample_reqs) and all(v >= 2 for v in ok2_counts.values()), (
                    f"xfm scorer2 smoke_selfcheck failed for {scorer2_ref}: {ok2_counts}"
                )
                smoke_selfcheck["scorer2"] = {
                    "status": "ok",
                    "mode": scorer2_mode,
                    "bundle": b2_str,
                    "n_mols": len(smoke_sample_reqs),
                    "n_cands": int(sum(ok2_counts.values())),
                }
            else:
                sc2_check = _fetch_v1_v80_scores(smoke_sample_reqs, "smoke_leg2")
                ok2_counts = {m: len([v for v in sc2_check.get(m, {}).values() if math.isfinite(float(v))]) for m in smoke_sample_reqs}
                assert len(sc2_check) == len(smoke_sample_reqs) and all(v >= 2 for v in ok2_counts.values()), (
                    f"xfm scorer2 v1_v80 smoke_selfcheck failed: {ok2_counts}"
                )
                scorer2_mode = "v1_v80"
                smoke_selfcheck["scorer2"] = {
                    "status": "ok",
                    "mode": "v1_v80",
                    "n_mols": len(smoke_sample_reqs),
                    "n_cands": int(sum(ok2_counts.values())),
                }
        if (
            float(eta) != 0.0
            or float(rho) != 0.0
            or float(beta_iso) != 0.0
            or float(rho_iso) != 0.0
            or float(rho_frag) != 0.0
            or float(gamma_frag) != 0.0
            or bool(enable_cond_dp)
            or bool(scorer2_ref)
        ):
            chk_smis = ["A", "B", "C", "D"]
            chk_out, chk_diag = apply_unified_xfm_bayes(
                chk_smis,
                ["B", "A", "C", "D"],
                ["F1", "F1", "F2", "F3"],
                library_max=0.0,
                apex_hit=False,
                v1_scores={"A": 0.1, "B": 0.5, "C": 1.2, "D": -0.3},
                v2_scores={"A": 0.2, "B": 0.4, "C": 1.0, "D": -0.1},
                ice_m={"A": 0.3, "B": 0.7, "C": 0.9},
                gl_m={"A": 0.2, "B": 0.8, "C": 0.8, "D": 0.2},
                eta=eta,
                rho=rho,
                beta_iso=beta_iso,
                rho_iso=rho_iso,
                alpha_glob=alpha_glob,
                w_gl_iso=w_gl_iso,
                r1_margin_iso=r1_margin_iso,
                iso_prior=iso_prior,
                phys_sd=phys_sd,
                scorer1_sd=float(scorer1_sd),
                scorer2_sd=float(scorer2_sd),
                frag_scores={"A": 0.2, "B": 0.5, "C": 0.4, "D": 0.1},
                rho_frag=rho_frag,
                gamma_frag=gamma_frag,
                frag_uncov_only=frag_uncov_only,
                frag_sd=frag_sd,
                iso_r1_lock=iso_r1_lock,
                r1_margin=r1_margin,
                tau_lib=tau_lib,
            )
            assert sorted(chk_out) == sorted(chk_smis), "unified math selfcheck failed"
            if float(rho_frag) != 0.0 or float(gamma_frag) != 0.0:
                sib = Path(__file__).resolve().parent / "frag_phys_magma.py"
                fspec = importlib.util.spec_from_file_location("_sov_frag_smoke", sib)
                fmod = importlib.util.module_from_spec(fspec)
                fspec.loader.exec_module(fmod)
                tbl_chk = fmod.build_fragment_mass_table("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")
                assert tbl_chk is not None and len(tbl_chk[0]) >= 5
                smoke_selfcheck["frag_phys_smoke_frags"] = int(len(tbl_chk[0]))
            if enable_cond_dp:
                dp_out, dp_chk = apply_cond_dp_deep_pool(
                    chk_out,
                    chk_diag.get("S_ordered"),
                    ["E_DEEP"],
                    {"A": "F1", "B": "F1", "C": "F2", "D": "F3", "E_DEEP": "F2"},
                    v1_scores={"A": 0.1, "B": 0.5, "C": 1.2, "D": -0.3, "E_DEEP": 2.5},
                    v2_scores={"A": 0.2, "B": 0.4, "C": 1.0, "D": -0.1, "E_DEEP": 2.3},
                    eta=eta,
                    eta_same=dp_eta_same,
                    tau_new=dp_tau_new,
                    r1_margin=r1_margin,
                )
                assert len(dp_out) == len(chk_out) and len(set(dp_out)) == len(dp_out)
                smoke_selfcheck["cond_dp_math_ok"] = True
            smoke_selfcheck["unified_math_ok"] = True

    # 3. Apply Sovereign cross-formula Bayes update (+ FragPhys + CondDP) across submission
    use_unified = (
        (float(rho) != 0.0)
        or (float(eta) != 0.0)
        or (float(beta_iso) != 0.0)
        or (float(rho_iso) != 0.0)
        or (float(rho_frag) != 0.0)
        or (float(gamma_frag) != 0.0)
        or bool(enable_cond_dp)
        or bool(scorer2_ref)
    )
    new_preds = []
    n_protected = n_unlocked = n_scored = n_phys_covered = n_frag_covered = n_dp_mols = n_dp_ins = n_changed = n_r1 = n_skipped = 0
    for mid_raw, raw in zip(sub.molecule_id, sub[col]):
        mid = str(mid_raw)
        sep = ";" if ";" in raw else " "
        cands = [s for s in raw.split(sep) if s]
        top25 = cands[:25]
        if len(top25) < 2:
            new_preds.append(raw)
            continue
        lmax = lib_max_map.get(mid, 0.0)
        is_apex = apex_hit_map.get(mid, False)
        if lmax >= float(tau_lib) or is_apex:
            n_protected += 1
            new_preds.append(raw)
            continue
        n_unlocked += 1
        md = score_map.get(mid, {})
        ns = [md.get(s) for s in top25]
        if all(v is not None and math.isfinite(float(v)) for v in ns):
            n_scored += 1
        ice_m = ice_out_map.get(mid, {})
        gl_m = gl_out_map.get(mid, {})
        if not isinstance(ice_m, dict):
            ice_m = {}
        if not isinstance(gl_m, dict):
            gl_m = {}
        if any(
            (ice_m.get(s) is not None and math.isfinite(float(ice_m[s])))
            or (gl_m.get(s) is not None and math.isfinite(float(gl_m[s])))
            for s in top25
        ):
            n_phys_covered += 1
        f_m = frag_map.get(mid)
        if f_m:
            n_frag_covered += 1

        fms = [_get_fm(s) for s in top25]
        v2_m = score2_map.get(mid, {}) if scorer2_ref else None
        if use_unified:
            out_top25, diag = apply_unified_xfm_bayes(
                top25,
                pre_29b_map.get(mid) or top25,
                fms,
                library_max=lmax,
                apex_hit=is_apex,
                v1_scores=md,
                v2_scores=v2_m,
                ice_m=ice_m,
                gl_m=gl_m,
                eta=eta,
                rho=rho,
                beta_iso=beta_iso,
                rho_iso=rho_iso,
                alpha_glob=alpha_glob,
                w_gl_iso=w_gl_iso,
                r1_margin_iso=r1_margin_iso,
                iso_prior=iso_prior,
                phys_sd=phys_sd,
                scorer1_sd=float(scorer1_sd),
                scorer2_sd=float(scorer2_sd),
                frag_scores=f_m,
                rho_frag=rho_frag,
                gamma_frag=gamma_frag,
                frag_uncov_only=frag_uncov_only,
                frag_sd=frag_sd,
                iso_r1_lock=iso_r1_lock,
                r1_margin=r1_margin,
                tau_lib=tau_lib,
            )
        else:
            out_top25, diag = apply_post_pipeline_xfm_tanh2(
                top25, fms, ns, library_max=lmax, apex_hit=is_apex, tau_lib=tau_lib, lam=lam, r1_margin=r1_margin
            )
        dp_ins = 0
        if enable_cond_dp and deep_map.get(mid) and diag.get("S_ordered") is not None:
            deep_smis = deep_map[mid]
            fmap_dp = {s: fm for s, fm in zip(top25, fms)}
            for ds in deep_smis:
                fmap_dp[ds] = _get_fm(ds)
            out_top25, dp_diag = apply_cond_dp_deep_pool(
                out_top25,
                diag["S_ordered"],
                deep_smis,
                fmap_dp,
                v1_scores=md,
                v2_scores=v2_m,
                eta=eta,
                eta_same=dp_eta_same,
                tau_new=dp_tau_new,
                r1_margin=r1_margin,
                library_max=lmax,
                apex_hit=is_apex,
                tau_lib=tau_lib,
            )
            dp_ins = int(dp_diag.get("ins", 0))
            if dp_ins > 0:
                n_dp_mols += 1
                n_dp_ins += dp_ins
        if diag.get("skipped"):
            n_skipped += 1
        row_changed = (out_top25 != top25)
        if row_changed:
            n_changed += 1
            n_r1 += int(bool(out_top25 and top25 and out_top25[0] != top25[0]))
            if dp_ins > 0:
                assert len(out_top25) == len(top25) and len(set(out_top25)) == len(out_top25), f"cond_dp invariant failed on {mid}"
                tail_rest = [s for s in cands[25:] if s not in set(out_top25)]
                new_preds.append(sep.join(out_top25 + tail_rest))
            else:
                assert sorted(out_top25) == sorted(top25), f"xfm_bayes permutation violation on {mid}"
                new_preds.append(sep.join(out_top25 + cands[25:]))
        else:
            new_preds.append(raw)

    if n_changed > 0:
        shutil.copy2(sub_p, root_p / "submission_before_xfm_bayes.csv")
        res = sub.copy()
        res[col] = new_preds
        tmp = root_p / "submission.xfm_bayes.tmp.csv"
        res.to_csv(tmp, index=False)
        check = pd.read_csv(tmp, dtype=str, keep_default_na=False)
        assert check.equals(res), "xfm_bayes round-trip failed"
        os.replace(tmp, sub_p)

    audit = {
        "status": "applied",
        "scorer_mode": scorer_mode,
        "scorer2_mode": scorer2_mode,
        "eta": float(eta),
        "rho": float(rho),
        "beta_iso": float(beta_iso),
        "rho_iso": float(rho_iso),
        "alpha_glob": float(alpha_glob),
        "w_gl_iso": float(w_gl_iso),
        "r1_margin_iso": (
            "same"
            if r1_margin_iso is None
            else ("inf" if math.isinf(float(r1_margin_iso)) else round(float(r1_margin_iso), 6))
        ),
        "iso_prior": str(iso_prior),
        "phys_sd": [float(phys_sd[0]), float(phys_sd[1])],
        "scorer1_sd": float(scorer1_sd),
        "scorer2_sd": float(scorer2_sd),
        "rho_frag": float(rho_frag),
        "gamma_frag": float(gamma_frag),
        "frag_kind": str(frag_kind),
        "frag_uncov_only": bool(frag_uncov_only),
        "frag_sd": float(frag_sd),
        "enable_cond_dp": bool(enable_cond_dp),
        "dp_eta_same": float(dp_eta_same),
        "dp_tau_new": float(dp_tau_new),
        "dp_max_deep": int(dp_max_deep),
        "iso_r1_lock": bool(iso_r1_lock),
        "tau_lib": float(tau_lib),
        "lam": float(lam),
        "r1_margin": "inf" if math.isinf(r1_margin) else round(float(r1_margin), 6),
        "protected_mols": int(n_protected),
        "unlocked_mols": int(n_unlocked),
        "scored_unlocked_mols": int(n_scored),
        "phys_covered_mols": int(n_phys_covered),
        "frag_covered_mols": int(n_frag_covered),
        "dp_mols": int(n_dp_mols),
        "dp_insertions": int(n_dp_ins),
        "skipped_unlocked_mols": int(n_skipped),
        "changed_mols": int(n_changed),
        "r1_changes": int(n_r1),
        "smoke_selfcheck": smoke_selfcheck,
        "seconds": round(time.time() - t0, 2),
    }
    (root_p / "xfm_bayes_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("[xfm-bayes]", json.dumps(audit), flush=True)
    return audit


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "score_v90":
        _score_v90_json_cli(*sys.argv[2:8])
    elif mode == "score_legacy":
        _score_legacy_bundle_json_cli(*sys.argv[2:7])
    else:
        raise ValueError(f"Unknown mode: {mode}")
