"""Production Post-VT Physical Gate (Order-Preserving PhysSlot-Bayes + Cross-Instrument Fallback).

Calibrated jointly on:
  - Known-pool 5-panel stress test (471 molecules: E180121 121, E18096 96, RIKEN80 80,
    Pluskal64 64, MB110 110) with 4000-draw scaffold-clustered 95% CI and +/-0.073 Da
    shifted-peak decoy null controls;
  - Real masked-pool 1-step novel natural products with measured spectra
    (BioExtract-MA200 pool_masked 48 [46 ICE+GL], NP250 1-step 99 [83 ICE+GL],
     plus 188 E180121/E18096 masked-pool counterfactuals and 254 cross-instrument
     masked-pool counterfactuals across p25/p50/p75 prior quantiles).

Key design properties:
  1. Zero extra model/GPU overhead in production: the default lean preset (`physslot_lean`)
     uses ONLY the existing single-pass measured-spectrum ICEBERG 2.1 + GLACIER scores over
     the pre-truncation union `pre_vt[:25] U vt_new[:8]` (no RR8/MetFrag or shifted-spectrum
     pass required at inference time; AUROC = 0.935-0.946 separating true-positive VT from
     known-pool false-positive VT against the `max(pre_vt[:2])` physical anchor).
  2. Strict `pre_vt` order preservation: `pre_vt` candidates are anchored monotonically at
     `-log(r)`, while each VT nominee `v` receives a continuous physical slot potential
     `delta_vt - 0.25*log(r_vt) + w_m*clip(s_vt - tz0, -2, 2.5) + beta*(f_phys(v) - max2_fp)`.
     Known-pool false-positive VTs (median diff -3.78) drop cleanly below Rank 15-25 (83.2%
     Front-10 block rate, 0 Top-25 pre_vt evictions, TimsTOF-217 +0.00514 vs Exp355 stock
     CI95 [+0.00137, +0.00974]), while true-positive novel VTs surge into Ranks 1-5 (95.7%
     TP recall vs stock hit, real masked-129 MRR@25 = 0.4389 vs Exp355 stock 0.3526).
  3. High-confidence Rank-1 physical override (`tau_r1 = 1.50`, above known-pool FP p99 = 1.38)
     promotes physically overwhelming novel structures to Rank 1 while protecting known heads.
  4. Calibrated cross-instrument fallback (`vtchk + fill=(3, 4)`): when ICE+GL coverage is
     unavailable (non-timsTOF / negative mode / non-[M+H]+), falls back to `vt_core.merge`
     with `fill=(3, 4)` (254-mol cross-instrument known-pool +0.00337 CI95 [+0.00131, +0.00621],
     92.0% masked TP recall, 97.9% MRR retention).

Receipt: data/references/075-post-vt-phys-gate-tp-calibration-2026-12-01.json
"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import isfinite, log
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Frozen Calibrated Production Presets (2026-12-01, Subagent B3)
# ---------------------------------------------------------------------------

PROD_PRESET_PHYSSLOT_LEAN: Dict[str, Any] = {
    'name': 'ps_icegl_only_d-1.4_b1.1_tr1.5_ms2',
    'kind': 'physslot',
    'phys_mode': 'icegl_only',
    'delta_vt': -1.4,
    'beta': 1.1,
    'tau_r1': 1.5,
    'min_slot': 2,
    'w_m': 0.15,
    'vt_pool_n': 8,
    'k_vt_cap': 8,
    'clash_lim': 0.5,
    'exp355_rerank': True,
    'fallback_fill': (3, 4),
    'fallback_c': 1.0,
    'fallback_c1': 1.5,
    'fallback_kmax': 1,
    'min_icegl_covered': 3,
}

PROD_PRESET_PHYSSLOT_HIGH_RECALL: Dict[str, Any] = {
    **PROD_PRESET_PHYSSLOT_LEAN,
    'name': 'ps_icegl_only_d-1.1_b1.1_tr1.5_ms2',
    'delta_vt': -1.1,
}

PROD_PRESET_PHYSSLOT_FULL_RR8: Dict[str, Any] = {
    **PROD_PRESET_PHYSSLOT_LEAN,
    'name': 'ps_full_d-1.4_b1.1_tr1.5_ms2',
    'phys_mode': 'full',
}

PROD_PRESET_JBL_R1LOCK_LEAN: Dict[str, Any] = {
    'name': 'jbl_icegl_only_d-1.8_b0.6_bp0.45_tr1.5',
    'kind': 'jb_lock_r1',
    'phys_mode': 'icegl_only',
    'delta_vt': -1.8,
    'beta': 0.6,
    'beta_pre': 0.45,
    'tau_r1': 1.5,
    'w_m': 0.15,
    'vt_pool_n': 8,
    'clash_lim': 0.5,
    'exp355_rerank': True,
    'fallback_fill': (3, 4),
    'fallback_c': 1.0,
    'fallback_c1': 1.5,
    'fallback_kmax': 1,
    'min_icegl_covered': 3,
}

# Default production configuration (lean single-pass ICE+GL, zero RR8 dependency, 100% pre_vt order-preserving)
PROD_GATE_CONFIG: Dict[str, Any] = dict(PROD_PRESET_PHYSSLOT_LEAN)


# ---------------------------------------------------------------------------
# Core Scoring & Reranking Primitives
# ---------------------------------------------------------------------------

def _is_finite_num(val: Any) -> bool:
    if val is None:
        return False
    try:
        return isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _robust_z(vals: Sequence[Optional[float]]) -> List[float]:
    ok = [float(v) for v in vals if _is_finite_num(v)]
    if len(ok) < 3:
        return [0.0] * len(vals)
    arr = np.asarray(ok, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad
    if scale < 1e-5:
        sd = float(np.std(arr))
        scale = sd if sd > 1e-5 else 0.0
    if scale <= 0.0:
        return [0.0] * len(vals)
    out = []
    for v in vals:
        if _is_finite_num(v):
            z = (float(v) - med) / scale
            out.append(float(max(-4.0, min(4.0, z))))
        else:
            out.append(0.0)
    return out


def extract_vt_new(
    pre_vt: Sequence[str],
    vt_record: Optional[Mapping[str, Any]],
    vt_pool_n: int = 8,
    key_fn: Optional[Callable[[str], Any]] = None,
) -> List[Tuple[str, float]]:
    """Extract deduplicated new VT candidates (not already in pre_vt) with their VT score `s`."""
    if not vt_record:
        return []
    vt_smis = vt_record.get('smiles') or []
    vt_ss = vt_record.get('s') or []
    vt_keys = vt_record.get('keys') or []
    tower_keys = vt_record.get('tower_keys') or []

    have_smis = set(pre_vt)
    have_keys = {k for k in tower_keys if k}
    if key_fn is not None:
        for s in pre_vt:
            k = key_fn(s)
            if k is not None:
                have_keys.add(k)

    seen_smis = set()
    seen_keys = set()
    out: List[Tuple[str, float]] = []
    for i, smi in enumerate(vt_smis):
        if not smi or smi in have_smis or smi in seen_smis:
            continue
        k = vt_keys[i] if i < len(vt_keys) and vt_keys[i] else (key_fn(smi) if key_fn is not None else None)
        if k is not None and (k in have_keys or k in seen_keys):
            continue
        sc = float(vt_ss[i]) if (i < len(vt_ss) and _is_finite_num(vt_ss[i])) else 0.0
        seen_smis.add(smi)
        if k is not None:
            seen_keys.add(k)
        out.append((smi, sc))
        if len(out) >= vt_pool_n:
            break
    return out


def build_pre_truncation_union(
    pre_vt: Sequence[str],
    vt_record: Optional[Mapping[str, Any]],
    vt_pool_n: int = 8,
    key_fn: Optional[Callable[[str], Any]] = None,
) -> List[str]:
    """Construct the pre-truncation union `pre_vt[:25] U vt_new[:vt_pool_n]` for Terminal ICE+GL scoring."""
    base = list(dict.fromkeys(pre_vt[:25]))
    vt_new = extract_vt_new(base, vt_record, vt_pool_n=vt_pool_n, key_fn=key_fn)
    return list(dict.fromkeys(base + [s for s, _ in vt_new]))


def compute_physical_scores(
    union_cands: Sequence[str],
    feats_by_smi: Mapping[str, Mapping[str, Any]],
    mode: str = 'icegl_only',
) -> Dict[str, float]:
    """Compute cross-formula physical score f_phys(c) across the deduplicated candidate union."""
    feats = [feats_by_smi.get(s) or {} for s in union_cands]
    z_ice = _robust_z([d.get('ice') for d in feats])
    z_gl = _robust_z([d.get('gl') for d in feats])
    if mode == 'icegl_only':
        out = {}
        for i, (smi, d) in enumerate(zip(union_cands, feats)):
            xi = float(d['ice']) if _is_finite_num(d.get('ice')) else 0.0
            xg = float(d['gl']) if _is_finite_num(d.get('gl')) else 0.0
            out[smi] = float(0.65 * z_ice[i] + 0.65 * z_gl[i] + 1.40 * (xi + xg))
        return out

    z_rr8 = _robust_z([d.get('rr8') for d in feats])
    out = {}
    for i, (smi, d) in enumerate(zip(union_cands, feats)):
        xi = float(d['ice']) if _is_finite_num(d.get('ice')) else 0.0
        xg = float(d['gl']) if _is_finite_num(d.get('gl')) else 0.0
        ek2 = float(d['expl_k2']) if _is_finite_num(d.get('expl_k2')) else 0.0
        ag = float(d['loss_agree']) if _is_finite_num(d.get('loss_agree')) else 0.0
        cl = float(d['loss_clash']) if _is_finite_num(d.get('loss_clash')) else 0.0
        out[smi] = float(
            0.55 * z_ice[i] + 0.55 * z_gl[i] + 1.20 * (xi + xg)
            + 0.30 * z_rr8[i] + 0.50 * ek2 + 0.25 * ag - 0.80 * cl
        )
    return out


def has_icegl_coverage(
    cands: Sequence[str],
    feats_by_smi: Mapping[str, Mapping[str, Any]],
    min_covered: int = 3,
) -> bool:
    n_ice = sum(1 for s in cands if _is_finite_num((feats_by_smi.get(s) or {}).get('ice')))
    n_gl = sum(1 for s in cands if _is_finite_num((feats_by_smi.get(s) or {}).get('gl')))
    return n_ice >= min_covered and n_gl >= min_covered


def exp355_same_formula_rerank(
    slate: Sequence[str],
    formulas_by_smi: Mapping[str, str],
    feats_by_smi: Mapping[str, Mapping[str, Any]],
    top_n: int = 25,
    min_covered: int = 2,
) -> List[str]:
    """Exact Exp355 same-formula ICE+GL reranking (within formula groups of size >= 3, fixed slots)."""
    order = list(slate[:25])
    n = min(top_n, len(order))
    if n < 3:
        return order
    base = [1.0 / float(i + 1) for i in range(n)]
    groups: Dict[str, List[int]] = defaultdict(list)
    for pos in range(n):
        f = formulas_by_smi.get(order[pos], '')
        if f:
            groups[f].append(pos)
    for _, positions in groups.items():
        if len(positions) < 3:
            continue
        z_acc = np.zeros(len(positions), dtype=np.float64)
        used = 0
        for key, w in (('ice', 0.5), ('gl', 0.5)):
            vals = [(feats_by_smi.get(order[p]) or {}).get(key) for p in positions]
            ok = [_is_finite_num(v) for v in vals]
            if sum(ok) >= min_covered:
                arr = np.array([float(v) for v, fl in zip(vals, ok) if fl], dtype=np.float64)
                mu = float(arr.mean())
                sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                if sd > 1e-12:
                    for k, (v, fl) in enumerate(zip(vals, ok)):
                        if fl:
                            z_acc[k] += w * (float(v) - mu) / sd
                    used += 1
        if used == 0:
            continue
        b_arr = np.array([base[p] for p in positions], dtype=np.float64)
        b_sd = float(b_arr.std(ddof=1)) if len(b_arr) > 1 else 0.0
        b_z = (b_arr - float(b_arr.mean())) / b_sd if b_sd > 1e-12 else np.zeros(len(positions), dtype=np.float64)
        fused = b_z + z_acc
        ranked = [order[positions[k]] for k in sorted(range(len(positions)), key=lambda k: (-float(fused[k]), positions[k]))]
        for pos, chosen in zip(positions, ranked):
            order[pos] = chosen
    return order[:25]


def fallback_vt_merge(
    pre_vt: Sequence[str],
    vt_record: Optional[Mapping[str, Any]],
    fill: Optional[Tuple[int, int]] = (3, 4),
    c: float = 1.0,
    c1: float = 1.5,
    kmax: int = 1,
    key_fn: Optional[Callable[[str], Any]] = None,
) -> List[str]:
    """Calibrated cross-instrument fallback merge (identical to vt_core.merge with fill=(3, 4))."""
    L = list(dict.fromkeys(pre_vt[:25]))
    if not vt_record:
        return L
    vt_new = extract_vt_new(L, vt_record, vt_pool_n=25, key_fn=key_fn)
    if not vt_new:
        return L
    fz_mean = float(vt_record.get('fz_mean') or 0.0)
    fz_sd = float(vt_record.get('fz_sd') or 1.0)
    if not isfinite(fz_sd) or fz_sd <= 1e-9:
        fz_sd = 1.0
    tower_fz = vt_record.get('tower_fz') or []
    tz = [((float(f) - fz_mean) / fz_sd if _is_finite_num(f) else -50.0) for f in tower_fz]
    if len(tz) < len(L):
        tz.extend([-50.0] * (len(L) - len(tz)))

    out: List[str] = []
    i = j = n_ins = 0
    while (i < len(L) or j < len(vt_new)) and len(out) < 25:
        thresh = c1 if not out else c
        if j < len(vt_new) and n_ins < kmax and (i >= len(L) or vt_new[j][1] > tz[i] + thresh):
            out.append(vt_new[j][0])
            j += 1
            n_ins += 1
        elif i < len(L):
            out.append(L[i])
            i += 1
        else:
            break

    if fill:
        f0, fn = int(fill[0]), int(fill[1])
        cut = f0 - 1
        for x in L[:2]:
            if x in out:
                cut = max(cut, out.index(x) + 1)
        head = out[:cut]
        hs = set(head)
        block = [s for s, _ in vt_new[:fn] if s not in hs]
        bs = set(block)
        merged = head + block + [s for s in out[cut:] + L if s not in bs and s not in hs]
        out = list(dict.fromkeys(merged))[:25]
    return out[:25]


# ---------------------------------------------------------------------------
# Main Production Entry Points
# ---------------------------------------------------------------------------

def apply_post_vt_phys_gate(
    pre_vt: Sequence[str],
    vt_record: Optional[Mapping[str, Any]],
    feats_by_smi: Optional[Mapping[str, Mapping[str, Any]]] = None,
    formulas_by_smi: Optional[Mapping[str, str]] = None,
    routed: bool = True,
    has_icegl: Optional[bool] = None,
    config: Mapping[str, Any] = PROD_GATE_CONFIG,
    key_fn: Optional[Callable[[str], Any]] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Apply calibrated post-VT physical gate to one molecule and return (final_slate_25, diag)."""
    L = list(dict.fromkeys(pre_vt[:25]))
    feats_map = feats_by_smi or {}
    formulas_map = formulas_by_smi or {}
    vt_pool_n = int(config.get('vt_pool_n', 8))
    vt_new = extract_vt_new(L, vt_record, vt_pool_n=vt_pool_n, key_fn=key_fn) if (routed and vt_record) else []
    union = list(dict.fromkeys(L + [s for s, _ in vt_new]))

    ig_ok = (
        bool(has_icegl)
        if has_icegl is not None
        else has_icegl_coverage(union, feats_map, min_covered=int(config.get('min_icegl_covered', 3)))
    )

    def _finish(sl: Sequence[str]) -> List[str]:
        if bool(config.get('exp355_rerank', True)) and ig_ok and formulas_map:
            return exp355_same_formula_rerank(sl, formulas_map, feats_map)
        return list(sl[:25])

    # Case 1: Not routed to VT (e.g. blocked by vtchk / restpos stratum) or no VT nominees
    if not routed or not vt_new:
        out_sl = _finish(L)
        return out_sl, dict(
            path='pre_vt_only',
            routed=bool(routed),
            has_icegl=ig_ok,
            n_vt_nominees=len(vt_new),
            n_vt_admitted=0,
            vt_r1_admitted=False,
            changed_vs_pre_vt=(out_sl != L),
        )

    # Case 2: No ICE+GL coverage (cross-instrument / negative mode / non-[M+H]+) -> calibrated fallback
    if not ig_ok:
        out_sl = fallback_vt_merge(
            L,
            vt_record,
            fill=config.get('fallback_fill', (3, 4)),
            c=float(config.get('fallback_c', 1.0)),
            c1=float(config.get('fallback_c1', 1.5)),
            kmax=int(config.get('fallback_kmax', 1)),
            key_fn=key_fn,
        )
        pre_set = set(L)
        n_adm = sum(1 for s in out_sl if s not in pre_set)
        return out_sl, dict(
            path='cross_fallback_fill',
            routed=True,
            has_icegl=False,
            n_vt_nominees=len(vt_new),
            n_vt_admitted=n_adm,
            vt_r1_admitted=bool(out_sl and out_sl[0] not in pre_set),
            changed_vs_pre_vt=(out_sl != L),
        )

    # Case 3: ICE+GL covered -> Calibrated Post-VT Physical Gate
    phys_mode = str(config.get('phys_mode', 'icegl_only'))
    kind = str(config.get('kind', 'physslot'))
    delta_vt = float(config.get('delta_vt', -1.4))
    beta = float(config.get('beta', 1.1))
    tau_r1 = float(config.get('tau_r1', 1.5))
    w_m = float(config.get('w_m', 0.15))
    clash_lim = float(config.get('clash_lim', 0.5))

    fp = compute_physical_scores(union, feats_map, mode=phys_mode)
    max2_fp = max(fp[s] for s in L[:min(2, len(L))])

    fz_mean = float((vt_record or {}).get('fz_mean') or 0.0)
    fz_sd = float((vt_record or {}).get('fz_sd') or 1.0)
    if not isfinite(fz_sd) or fz_sd <= 1e-9:
        fz_sd = 1.0
    tower_fz = (vt_record or {}).get('tower_fz') or []
    tz0 = ((float(tower_fz[0]) - fz_mean) / fz_sd) if (tower_fz and _is_finite_num(tower_fz[0])) else 0.0

    def _clash_val(smi: str) -> float:
        if phys_mode == 'icegl_only':
            return 0.0
        v = (feats_map.get(smi) or {}).get('loss_clash')
        return float(v) if _is_finite_num(v) else 0.0

    if kind == 'physslot':
        min_slot = int(config.get('min_slot', 2))
        k_vt_cap = int(config.get('k_vt_cap', 8))
        items: List[Tuple[float, int, int, str]] = [
            (-log(float(r)), 0, r, smi) for r, smi in enumerate(L, 1)
        ]
        vt_scored: List[Tuple[float, float, int, str]] = []
        for rv, (smi, s_vt) in enumerate(vt_new, 1):
            if _clash_val(smi) > clash_lim:
                continue
            df = fp[smi] - max2_fp
            margin = max(-2.0, min(2.5, s_vt - tz0))
            sc = delta_vt - 0.25 * log(float(rv)) + w_m * margin + beta * df
            vt_scored.append((sc, df, rv, smi))
        vt_scored.sort(key=lambda t: (-t[0], t[2]))

        r1_vt: Optional[str] = None
        if vt_scored and L and vt_scored[0][1] > tau_r1:
            r1_vt = vt_scored[0][3]

        cap_ceiling = -log(float(min_slot)) + 1e-4
        kept = 0
        for sc, _, rv, smi in vt_scored:
            if smi == r1_vt:
                continue
            if kept >= k_vt_cap:
                break
            items.append((min(sc, cap_ceiling), 1, rv, smi))
            kept += 1
        if r1_vt is not None:
            items.append((10.0, 1, 0, r1_vt))

        items.sort(key=lambda t: (-t[0], t[1], t[2]))
        gated_sl = [t[3] for t in items[:25]]

    elif kind == 'jb_lock_r1':
        beta_pre = float(config.get('beta_pre', 0.45))
        z_vals = _robust_z([fp[s] for s in union])
        z_map = {s: z for s, z in zip(union, z_vals)}
        vt_smis = [s for s, _ in vt_new]
        vt_s_map = {s: sc for s, sc in vt_new}
        best_vt = max(vt_smis, key=lambda s: fp[s])
        if L and _clash_val(best_vt) <= clash_lim and (fp[best_vt] - max2_fp) > tau_r1:
            r1_chosen = best_vt
        else:
            r1_chosen = L[0]
        pre_rank = {s: r for r, s in enumerate(L, 1)}
        vt_rank = {s: r for r, s in enumerate(vt_smis, 1)}
        scored: List[Tuple[float, int, str]] = []
        for s in union:
            if s == r1_chosen:
                continue
            if s in pre_rank:
                sc = -log(float(pre_rank[s])) + beta_pre * z_map[s]
                scored.append((sc, 0, s))
            else:
                margin = max(-2.0, min(2.5, vt_s_map[s] - tz0))
                cl_pen = -1.5 if _clash_val(s) > clash_lim else 0.0
                sc = delta_vt - 0.30 * log(float(vt_rank[s])) + w_m * margin + cl_pen + beta * z_map[s]
                scored.append((sc, 1, s))
        scored.sort(key=lambda t: (-t[0], t[1]))
        gated_sl = [r1_chosen] + [t[2] for t in scored[:24]]
    else:
        raise ValueError(f'Unsupported post-VT gate kind: {kind}')

    out_sl = _finish(gated_sl)
    pre_set = set(L)
    n_adm = sum(1 for s in out_sl if s not in pre_set)
    return out_sl, dict(
        path=f'phys_gate_{kind}_{phys_mode}',
        routed=True,
        has_icegl=True,
        n_vt_nominees=len(vt_new),
        n_vt_admitted=n_adm,
        vt_r1_admitted=bool(out_sl and out_sl[0] not in pre_set),
        changed_vs_pre_vt=(out_sl != L),
    )


def apply_post_vt_phys_gate_batch(
    pre_vt_by_mid: Mapping[str, Sequence[str]],
    vt_records_by_mid: Mapping[str, Optional[Mapping[str, Any]]],
    feats_by_mid: Optional[Mapping[str, Mapping[str, Mapping[str, Any]]]] = None,
    formulas_by_mid: Optional[Mapping[str, Mapping[str, str]]] = None,
    routed_mids: Optional[Iterable[str]] = None,
    icegl_mids: Optional[Iterable[str]] = None,
    config: Mapping[str, Any] = PROD_GATE_CONFIG,
    key_fn: Optional[Callable[[str], Any]] = None,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Batch-apply the calibrated post-VT physical gate across all molecules in a submission."""
    routed_set = set(routed_mids) if routed_mids is not None else None
    icegl_set = set(icegl_mids) if icegl_mids is not None else None
    feats_all = feats_by_mid or {}
    formulas_all = formulas_by_mid or {}

    out_slates: Dict[str, List[str]] = {}
    counts: Counter = Counter()
    path_counts: Counter = Counter()

    for mid, pre_vt in pre_vt_by_mid.items():
        is_routed = True if routed_set is None else (mid in routed_set)
        has_ig = None if icegl_set is None else (mid in icegl_set)
        sl, diag = apply_post_vt_phys_gate(
            pre_vt=pre_vt,
            vt_record=vt_records_by_mid.get(mid),
            feats_by_smi=feats_all.get(mid),
            formulas_by_smi=formulas_all.get(mid),
            routed=is_routed,
            has_icegl=has_ig,
            config=config,
            key_fn=key_fn,
        )
        out_slates[mid] = sl
        path_counts[diag['path']] += 1
        counts['n_total'] += 1
        counts['n_routed'] += int(diag['routed'])
        counts['n_vt_admitted_mols'] += int(diag['n_vt_admitted'] > 0)
        counts['total_vt_slots_admitted'] += int(diag['n_vt_admitted'])
        counts['n_vt_r1_admitted'] += int(diag['vt_r1_admitted'])
        counts['n_changed_vs_pre_vt'] += int(diag['changed_vs_pre_vt'])

    summary = dict(
        preset=config.get('name', 'custom'),
        kind=config.get('kind'),
        phys_mode=config.get('phys_mode'),
        paths=dict(sorted(path_counts.items())),
        **dict(counts),
    )
    return out_slates, summary
