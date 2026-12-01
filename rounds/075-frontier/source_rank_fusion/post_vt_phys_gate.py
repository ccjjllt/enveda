"""Post-VT Cross-Formula Physical + RR8 LLR Gate (Task B1).

Implements the mathematically derived (Codex ultra) cross-formula post-VT gate:
1. Preserves the pre-truncation candidate union C_i = pre_vt U VT_nominees U terminal
   deduplicated by competition metric identity (InChIKey14, heavy-atom composition).
2. Scores the complete union on BOTH measured spectra and signed 0.073 Da shifted-peak
   decoy spectra using ICEBERG 2.1, GLACIER, and embedded RR8 / MetFrag-lite bond cleavage
   + neutral-loss features (extracted byte-identically from Exp355 Cells 9 & 16).
3. Computes cross-formula log-likelihood ratio (LLR) potentials combining:
   - Pre-VT rank prior and VT score prior (without trusting VT's newly grabbed Rank 1)
   - Raw + list-robust median/MAD z-scored ICEBERG & GLACIER similarities
   - RR8 LightGBM score, k2 explained intensity, and neutral-loss clash penalty
4. Applies decoy-calibrated (0.073 Da shift) Rank-1 VT hijack gating and exact expected-MRR@25
   dynamic fill slot allocation k_in in {0, 1, ..., 8} over tail-preserving baseline (k=0),
   with detached label-free blind freezing and separate scaffold-clustered 95% CI grading.
"""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import zlib

import e180121_v80_c41_physical_head as e121_measured
import e180121_v80_c41_public_grade as e121_public
import e180121_v80_public_truth_proof as e121_proof
import exp355_terminal_fresh as exp355_fresh
import exp355_terminal_physical as exp355_phys
import mb110_v80_first_formula_physics as forward
import pluskal_v80_acquisition_archive as pluskal_acq
import pluskal_v80_c45_ft_replication as pluskal_ft
import pluskal_v80_vt_score_only as pluskal_vt
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = FRONTIER.parents[1] / 'data/references'
EXP355_NB = Path('/private/tmp/enveda-exp355-exact-zhuating-1201y/casmi26-exp355-0511-icegl-only.ipynb')

UNION_SLUG = 'enveda-075-post-vt-phys-union-gpu'
TIMSTOF_BLIND_SLUG = 'enveda-075-post-vt-phys-gate-timstof-blind'
TIMSTOF_GRADE_SLUG = 'enveda-075-post-vt-phys-gate-timstof-grade'
CROSS_BLIND_SLUG = 'enveda-075-post-vt-phys-gate-cross-blind'
CROSS_GRADE_SLUG = 'enveda-075-post-vt-phys-gate-cross-grade'

UNION_SEAL = 'post_vt_phys_union_seal.json'
UNION_FEATS = 'post_vt_phys_union_features.json'
BLIND_SEAL = 'post_vt_phys_gate_blind_seal.json'
BLIND_ORDERS = 'post_vt_phys_gate_blind_orders.json'
GRADE_RESULT = 'post_vt_phys_gate_grade.json'

ARMS_TIMSTOF = (
    'stock',
    'pre_vt',
    'exp355_stock',
    'exp355_pre_vt',
    'vt_r1_gate',
    'dynamic_fill_tail_k0_exp355',
    'dynamic_fill_noevict_exp355',
    'dynamic_fill_llr_gate',
    'post_vt_phys_llr_full',
    'post_vt_phys_llr_rr8_only',
    'post_vt_phys_llr_shift',
)

ARMS_CROSS = (
    'stock',
    'pre_vt',
    'vt_r1_gate_rr8',
    'dynamic_fill_tail_k0',
    'dynamic_fill_rr8_gate',
    'post_vt_phys_llr_rr8_only',
    'post_vt_phys_llr_rr8_shift',
)

POLICY = (
    'Preserve the full pre-truncation union C_i = pre_vt U stock (deduplicated by metric identity). '
    'Compute cross-formula physical LLR potentials from measured and 0.073 Da shifted spectra using '
    'ICEBERG 2.1, GLACIER, and embedded RR8 / MetFrag-lite cleavage features without label fitting. '
    'Gate VT Rank-1 hijacks and dynamically allocate fill slots k_in in {0..8} maximizing expected MRR@25 '
    'over a tail-preserving k=0 baseline, calibrated against the 0.073 Da shifted-peak null distribution. '
    'Grade in a detached CPU job with 4000-draw scaffold-clustered 95% CI.'
)


def extract_rr8_bundle(nb_path=EXP355_NB):
    """Extract byte-exact frag_rescore, rr_features, and compressed LightGBM booster from Exp355."""
    nb = json.loads(nb_path.read_bytes())
    c9 = ''.join(nb['cells'][9]['source'])
    c16 = ''.join(nb['cells'][16]['source'])

    def get_assign(src, name):
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == name:
                        return ast.literal_eval(node.value)
        raise KeyError(name)

    frag_src = get_assign(c9, '_physical')
    rr_feat_src = get_assign(c16, '_RR8_FEATURES')
    rr_mod_z = get_assign(c16, '_RR8_MODEL_Z')
    if sha256(frag_src.encode()).hexdigest() != 'eeacdcf0afb173a8b438054d93c30f061df7c9c69d1ae32db3530b2916f2e6a7':
        raise ValueError('frag_rescore source hash mismatch')
    if sha256(rr_feat_src.encode()).hexdigest() != 'aec9012e72324095308af81c1408aa36f6a44cb00f6d4389e87529a68329d176':
        raise ValueError('RR8 feature source hash mismatch')
    return dict(frag_b64=base64.b64encode(zlib.compress(frag_src.encode(), 9)).decode(),
                rr_feat_b64=base64.b64encode(zlib.compress(rr_feat_src.encode(), 9)).decode(),
                rr_mod_z=rr_mod_z)


# ---------------------------------------------------------------------------
# Pure Python runtime helpers (injected into Kaggle kernels via getsource)
# ---------------------------------------------------------------------------

def _find_mount_dir(inputs_root, slug):
    direct = inputs_root / slug
    if direct.is_dir():
        return direct
    for top in inputs_root.iterdir():
        if not top.is_dir():
            continue
        if top.name == slug or slug in top.name:
            return top
        if top.name in ('notebooks', 'datasets', 'models', 'competitions'):
            for sub in top.iterdir():
                if not sub.is_dir():
                    continue
                if sub.name == slug or slug in sub.name:
                    return sub
                for leaf in sub.iterdir():
                    if leaf.is_dir() and (leaf.name == slug or slug in leaf.name):
                        return leaf
    raise FileNotFoundError(f'Mount slug not found: {slug}')


def _read_csv_slates(path):
    rows = {}
    with path.open(newline='') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows[str(row['molecule_id'])] = [s for s in row['smiles'].split(';') if s][:25]
    return rows


def _make_shift_scans(mid, scans):
    direction = 1 if sha256(mid.encode()).digest()[0] & 1 else -1
    delta = direction * 0.073
    shifted = []
    for scan in scans:
        mzs = [float(x) + delta for x in scan['mz']]
        if any(not isfinite(x) or x <= 0.0 for x in mzs):
            mzs = [max(1.0, float(x) + delta) for x in scan['mz']]
        shifted.append(dict(scan, mz=mzs))
    return shifted


def _init_rr8_runtime(work_dir, bundle):
    import lightgbm as lgb
    code_dir = Path(work_dir) / 'rr8_code'
    code_dir.mkdir(parents=True, exist_ok=True)
    (code_dir / 'frag_rescore.py').write_bytes(zlib.decompress(base64.b64decode(bundle['frag_b64'])))
    (code_dir / 'rr_features.py').write_bytes(zlib.decompress(base64.b64decode(bundle['rr_feat_b64'])))
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    import frag_rescore as frag
    import rr_features as rf
    frag.warmup()
    model_txt = zlib.decompress(base64.b64decode(bundle['rr_mod_z'])).decode()
    booster = lgb.Booster(model_str=model_txt)
    return frag, rf, booster


def _to_rr8_spectra(scans):
    out_specs = []
    for s in scans:
        ce = s.get('ce_ev')
        try:
            ce_val = float(sum(ce) / len(ce)) if isinstance(ce, (list, tuple)) and ce else float('nan')
        except Exception:
            ce_val = float('nan')
        mode_str = str(s.get('mode', 'positive')).lower()
        out_specs.append(dict(
            mz=s['mz'],
            it=s['it'],
            prec=float(s['prec']),
            adduct=str(s.get('adduct', '[M+H]+')),
            mode=1 if mode_str.startswith('pos') or mode_str == '1' else -1,
            ce=ce_val,
        ))
    return out_specs


def _compute_rr8_for_union(frag, rf, booster, scans, cands, cache, fcache):
    import numpy as np
    if not scans or not cands:
        return {}
    rr_specs = _to_rr8_spectra(scans)
    X_raw = rf.features_for_list(rr_specs, cands, cache)
    X_full = np.hstack([X_raw, rf.centre_within(X_raw)])
    m1 = frag.score_molecule(rr_specs, cands, cfg=None, cache=fcache)
    m2 = frag.score_molecule(rr_specs, cands, cfg=frag.BASELINE_CFG, cache=fcache)
    M = np.array([[np.nan if a is None else float(a), np.nan if b is None else float(b)]
                  for a, b in zip(m1, m2)], dtype=float)
    with np.errstate(all='ignore'):
        Mc = M - np.nanmean(M, axis=0, keepdims=True)
    F = np.hstack([X_full, M, Mc])
    preds = booster.predict(F)
    idx_k1 = rf.FEATURE_NAMES.index('expl_k1_sqrt')
    idx_k2 = rf.FEATURE_NAMES.index('expl_k2_lin')
    idx_t5 = rf.FEATURE_NAMES.index('top5_k2')
    agree_idxs = [i for i, n in enumerate(rf.FEATURE_NAMES) if n.startswith('loss_') and n.endswith('_agree')]
    clash_idxs = [i for i, n in enumerate(rf.FEATURE_NAMES) if n.startswith('loss_') and n.endswith('_clash')]
    res = {}
    for i, smi in enumerate(cands):
        row = X_raw[i]
        rr_val = float(preds[i]) if np.isfinite(preds[i]) else None
        k1 = float(row[idx_k1]) if np.isfinite(row[idx_k1]) else None
        k2 = float(row[idx_k2]) if np.isfinite(row[idx_k2]) else None
        t5 = float(row[idx_t5]) if np.isfinite(row[idx_t5]) else None
        ag = float(np.nansum(row[agree_idxs])) if np.isfinite(row[agree_idxs]).any() else 0.0
        cl = float(np.nansum(row[clash_idxs])) if np.isfinite(row[clash_idxs]).any() else 0.0
        f1 = float(M[i, 0]) if np.isfinite(M[i, 0]) else None
        res[smi] = dict(
            rr8=round(rr_val, 6) if rr_val is not None else None,
            expl_k1=round(k1, 5) if k1 is not None else None,
            expl_k2=round(k2, 5) if k2 is not None else None,
            top5_k2=round(t5, 5) if t5 is not None else None,
            loss_agree=round(ag, 5),
            loss_clash=round(cl, 5),
            frag_m1=round(f1, 5) if f1 is not None else None,
        )
    if len(cache) > 25000:
        cache.clear()
    if len(fcache) > 25000:
        fcache.clear()
    return res


def _robust_z_map(score_dict, keys):
    import numpy as np
    vals = [float(score_dict[k]) for k in keys if score_dict.get(k) is not None and isfinite(float(score_dict[k]))]
    if len(vals) < 3:
        return {k: 0.0 for k in keys}
    arr = np.asarray(vals, dtype=float)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad
    if scale < 1e-5:
        sd = float(np.std(arr))
        scale = sd if sd > 1e-5 else 0.0
    if scale <= 0.0:
        return {k: 0.0 for k in keys}
    out_z = {}
    for k in keys:
        v = score_dict.get(k)
        if v is not None and isfinite(float(v)):
            out_z[k] = float(max(-4.0, min(4.0, (float(v) - med) / scale)))
        else:
            out_z[k] = 0.0
    return out_z


def _exp355_same_formula_rerank(slate, formulas, ice_lane, gl_lane, top_n=25, min_covered=2):
    """Exact Exp355 rerank_multi (within same-formula groups of size >= 3, fixed formula slots)."""
    import numpy as np
    n = min(top_n, len(slate))
    order = list(range(len(slate)))
    if n < 3:
        return order
    base = [1.0 / (i + 1) for i in range(n)]
    groups = defaultdict(list)
    for i in range(n):
        f = formulas[i]
        if f:
            groups[f].append(i)
    for f, idxs in groups.items():
        if len(idxs) < 3:
            continue
        lanes = [ice_lane or {}, gl_lane or {}]
        # Check complete or min_covered coverage per author rerank_multi
        z_acc = np.zeros(len(idxs), dtype=float)
        used_lanes = 0
        for lane, w in zip(lanes, (0.5, 0.5)):
            vals = [lane.get(slate[i]) for i in idxs]
            ok = [v is not None and isfinite(float(v)) for v in vals]
            if sum(ok) >= min_covered:
                arr = np.array([float(v) for v, flag in zip(vals, ok) if flag], dtype=float)
                mu = float(arr.mean())
                sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                if sd > 1e-12:
                    for k, (v, flag) in enumerate(zip(vals, ok)):
                        if flag:
                            z_acc[k] += w * (float(v) - mu) / sd
                    used_lanes += 1
        if used_lanes == 0:
            continue
        b_arr = np.array([base[i] for i in idxs], dtype=float)
        b_sd = float(b_arr.std(ddof=1)) if len(b_arr) > 1 else 0.0
        b_z = (b_arr - float(b_arr.mean())) / b_sd if b_sd > 1e-12 else np.zeros(len(idxs))
        fused = b_z + z_acc
        ranked = [idxs[k] for k in sorted(range(len(idxs)), key=lambda k: (-float(fused[k]), idxs[k]))]
        for slot, chosen in zip(idxs, ranked):
            order[slot] = chosen
    return order


def _expected_mrr25(order, prob_map):
    return sum(prob_map.get(smi, 0.0) / float(r) for r, smi in enumerate(order[:25], 1))


def _apply_cross_formula_gate(
    pre_vt, stock, vt_rec, action_meta, phys_feats, formulas_map,
    mode='full', decoy_tau_r1=0.65, decoy_tau_fill=0.85,
):
    """Compute cross-formula LLR potentials and apply Rank-1 VT hijack gate + dynamic fill k_in."""
    import math
    # Build deduplicated union preserving pre_vt order first, then VT additions from stock
    union = list(dict.fromkeys(list(pre_vt) + list(stock)))
    pre_rank = {s: i + 1 for i, s in enumerate(pre_vt)}
    vt_new = [s for s in stock if s not in pre_rank]
    vt_set = set(vt_new)

    # Extract VT s-scores if available
    vt_s_map = {}
    tower_top_z = 0.0
    if vt_rec:
        sd = float(vt_rec.get('fz_sd') or 1.0)
        mu = float(vt_rec.get('fz_mean') or 0.0)
        tfz = vt_rec.get('tower_fz') or []
        if tfz and tfz[0] is not None and isfinite(float(tfz[0])):
            tower_top_z = (float(tfz[0]) - mu) / sd
        for smi, sc in zip(vt_rec.get('smiles') or [], vt_rec.get('s') or []):
            if sc is not None and isfinite(float(sc)):
                vt_s_map[smi] = float(sc)

    ice_raw = {s: phys_feats.get(s, {}).get('ice') for s in union}
    gl_raw = {s: phys_feats.get(s, {}).get('gl') for s in union}
    rr8_raw = {s: phys_feats.get(s, {}).get('rr8') for s in union}
    expl_k2 = {s: phys_feats.get(s, {}).get('expl_k2') for s in union}
    expl_k1 = {s: phys_feats.get(s, {}).get('expl_k1') for s in union}
    top5_k2 = {s: phys_feats.get(s, {}).get('top5_k2') for s in union}
    loss_clash = {s: float(phys_feats.get(s, {}).get('loss_clash') or 0.0) for s in union}
    loss_agree = {s: float(phys_feats.get(s, {}).get('loss_agree') or 0.0) for s in union}

    z_ice = _robust_z_map(ice_raw, union)
    z_gl = _robust_z_map(gl_raw, union)
    z_rr8 = _robust_z_map(rr8_raw, union)
    z_k2 = _robust_z_map(expl_k2, union)

    # Build cross-formula physical score f_phys(c) and total log-potential h(c) = b_prior(c) + f_phys(c)
    f_phys = {}
    b_prior = {}
    h_pot = {}
    for s in union:
        if mode == 'rr8_only':
            ek2 = float(expl_k2[s]) if expl_k2[s] is not None else 0.0
            ek1 = float(expl_k1[s]) if expl_k1[s] is not None else 0.0
            t5 = float(top5_k2[s]) if top5_k2[s] is not None else 0.0
            fp = (0.65 * z_rr8[s] + 0.45 * z_k2[s]
                  + 0.80 * ek2 + 0.40 * ek1 + 0.30 * t5
                  + 0.35 * loss_agree[s] - 0.90 * loss_clash[s])
        else:
            xi = float(ice_raw[s]) if ice_raw[s] is not None else 0.0
            xg = float(gl_raw[s]) if gl_raw[s] is not None else 0.0
            ek2 = float(expl_k2[s]) if expl_k2[s] is not None else 0.0
            fp = (0.55 * z_ice[s] + 0.55 * z_gl[s]
                  + 1.20 * (xi + xg)
                  + 0.30 * z_rr8[s] + 0.50 * ek2
                  + 0.25 * loss_agree[s] - 0.80 * loss_clash[s])
        f_phys[s] = float(fp)

        if s in pre_rank:
            # Rank prior -1.0 * log(r_pre)
            bp = -1.0 * math.log(float(pre_rank[s]))
        else:
            # Pure VT candidate: DO NOT trust VT's newly seized Rank-1 slot as independent prior!
            # Distinguish score-insert (strong VT margin) vs blind fill candidate
            vt_idx = stock.index(s) if s in stock else 25
            s_vt = vt_s_map.get(s)
            margin = max(-2.5, min(2.5, (s_vt - tower_top_z))) if s_vt is not None else 0.0
            if vt_idx == 0:
                # VT score-insert at rank 1: starts with conservative effective rank ~4.5 + margin prior
                bp = -math.log(4.5) + 0.25 * margin
            else:
                # VT fill candidate: conservative effective rank ~14.0 + slight VT score bonus
                bp = -math.log(14.0) + 0.15 * margin
        b_prior[s] = float(bp)
        h_pot[s] = float(bp + fp)

    # Softmax posterior probabilities over C_i (with small outside-slate mass rho=0.85)
    max_h = max(h_pot.values())
    exps = {s: math.exp(max(-30.0, min(30.0, h_pot[s] - max_h))) for s in union}
    z_sum = sum(exps.values()) or 1.0
    q_prob = {s: 0.85 * exps[s] / z_sum for s in union}

    # Diagnostic LLR statistic for decoy calibration: max physical LLR of any VT candidate vs displaced pre_vt
    max_vt_phys_llr = -99.0
    vt_r1_hijack = bool(stock and stock[0] in vt_set)
    vt_r1_llr = None
    if vt_r1_hijack and pre_vt:
        v0, u0 = stock[0], pre_vt[0]
        vt_r1_llr = float(f_phys[v0] - f_phys[u0])
        max_vt_phys_llr = max(max_vt_phys_llr, vt_r1_llr)
    for idx, smi in enumerate(stock[:10]):
        if smi in vt_set and idx < len(pre_vt):
            max_vt_phys_llr = max(max_vt_phys_llr, float(f_phys[smi] - f_phys[pre_vt[idx]]))

    # 1) VT Rank-1 Hijack Gate only (applied directly to stock)
    r1_gated = list(stock)
    r1_demoted = False
    if vt_r1_hijack and pre_vt:
        v0, u0 = stock[0], pre_vt[0]
        # Keep VT at Rank 1 ONLY if both total log-odds > 0 AND physical LLR exceeds decoy threshold
        if not (h_pot[v0] > h_pot[u0] and (f_phys[v0] - f_phys[u0]) > decoy_tau_r1):
            if u0 in r1_gated:
                r1_gated.remove(u0)
            r1_gated = [u0] + r1_gated[:24]
            r1_demoted = True

    # 2) Dynamic Fill Slot Allocation k_in in {0, 1, ..., min(8, len(vt_new))}
    # Construct tail-preserving k=0 baseline: protect pre_vt top slots, keep VT nominees at tail (slots 18..25)
    # so Top-5 and Top-15 pre_vt hits are completely shielded while preserving Top-25 VT recall!
    if not vt_new:
        k0_tail = list(pre_vt[:25])
        dyn_order = list(k0_tail)
        k_star = 0
    else:
        # Sort VT nominees by physical LLR descending for admission priority
        vt_sorted = sorted(vt_new, key=lambda s: (-h_pot[s], stock.index(s)))
        # Reserve up to min(5, len(vt_sorted)) tail slots (ranks 21..25) in k=0 baseline for recall without hurting Top-20
        n_tail = min(5, len(vt_sorted))
        k0_pre = list(pre_vt[:25 - n_tail])
        k0_tail = (k0_pre + vt_sorted[:n_tail])[:25]

        # Enumerate k_in in {0, 1, ..., min(8, len(vt_sorted))}
        # Eligible VT candidates for front admission (Rank 3+) must pass decoy physical margin vs pre_vt[2]
        u_ref = pre_vt[2] if len(pre_vt) > 2 else pre_vt[-1]
        eligible_front = [
            s for s in vt_sorted
            if (f_phys[s] - f_phys[u_ref]) > decoy_tau_fill and h_pot[s] > h_pot[u_ref]
        ]
        # Candidate order for Rank-1 VT hijack if it passed R1 gate
        head_locked = list(pre_vt[:2])
        if vt_r1_hijack and not r1_demoted:
            v0 = stock[0]
            head_locked = [v0, pre_vt[0]]
            eligible_front = [s for s in eligible_front if s != v0]

        best_k = 0
        best_order = list(k0_tail)
        best_u = _expected_mrr25(k0_tail, q_prob)
        if vt_r1_hijack and not r1_demoted:
            v0 = stock[0]
            rem_pre = [s for s in pre_vt if s != v0]
            rem_vt = [s for s in vt_sorted if s != v0]
            cand0 = ([v0] + rem_pre[:24 - min(5, len(rem_vt))] + rem_vt[:min(5, len(rem_vt))])[:25]
            u0_val = _expected_mrr25(cand0, q_prob)
            if u0_val > best_u:
                best_u, best_order = u0_val, cand0

        for k_in in range(1, min(8, len(eligible_front)) + 1):
            admitted = eligible_front[:k_in]
            admitted_set = set(admitted)
            head_set = set(head_locked)
            rest_pre = [s for s in pre_vt if s not in head_set and s not in admitted_set]
            rest_vt = [s for s in vt_sorted if s not in head_set and s not in admitted_set]
            # Place head_locked (1-2), admitted VT (3..2+k_in), rest_pre, then tail rest_vt
            tail_keep = min(max(0, 5 - k_in), len(rest_vt))
            n_pre_slot = 25 - len(head_locked) - len(admitted) - tail_keep
            cand = (head_locked + admitted + rest_pre[:max(0, n_pre_slot)] + rest_vt[:tail_keep])[:25]
            # Deduplicate safety
            cand = list(dict.fromkeys(cand))[:25]
            u_val = _expected_mrr25(cand, q_prob)
            # Anti-false-move margin: require strictly positive gain > 0.002 over k=0
            if u_val > best_u + 0.002:
                best_u = u_val
                best_k = k_in
                best_order = cand
        dyn_order = best_order
        k_star = best_k

    # 3) Post-Gate Full Physical Reranking:
    # Apply Exp355 same-formula rerank on dyn_order, PLUS guarded cross-formula swaps among ranks 2..25
    # (never overwriting strong library / APEX head at rank 1 without strict margin)
    if mode != 'rr8_only':
        fms_k0 = [formulas_map.get(s, '') for s in k0_tail]
        ord_k0 = _exp355_same_formula_rerank(k0_tail, fms_k0, ice_raw, gl_raw)
        k0_exp355 = [k0_tail[i] for i in ord_k0]

        fms_dyn = [formulas_map.get(s, '') for s in dyn_order]
        ord_dyn = _exp355_same_formula_rerank(dyn_order, fms_dyn, ice_raw, gl_raw)
        dyn_exp355 = [dyn_order[i] for i in ord_dyn]

        # Full cross-formula expected-MRR refinement on ranks 2..25 (keep rank 1 protected unless VT R1 passed gate)
        # Only swap adjacent/cross-formula pairs inside ranks 2..15 when posterior odds ratio exceeds guard exp(2*0.20)=1.49
        full_order = list(dyn_exp355)
        # Mild rank-2..25 sorting by refined cross-formula potential combining post-exp355 rank + physical LLR
        if len(full_order) >= 3:
            sub = full_order[1:]
            # Keep exact same-formula relative order from Exp355 while letting cross-formula physical evidence adjust slots
            # using Bayes risk lower bound: sort sub by h_post = -0.85*log(pos_after_exp355) + 0.45*f_phys_centered
            sub_fp = [f_phys[s] for s in sub]
            mu_fp = sum(sub_fp) / len(sub_fp)
            sd_fp = (sum((x - mu_fp) ** 2 for x in sub_fp) / max(1, len(sub_fp) - 1)) ** 0.5
            sub_scored = []
            for idx, s in enumerate(sub):
                pos = idx + 2
                fp_z = (f_phys[s] - mu_fp) / sd_fp if sd_fp > 1e-6 else 0.0
                # Extra protection against unverified VT jumping into Top-5 during cross-formula pass
                vt_pen = -0.75 if (s in vt_set and (f_phys[s] - f_phys[pre_vt[min(2, len(pre_vt)-1)]]) <= decoy_tau_fill) else 0.0
                sc = -1.15 * math.log(float(pos)) + 0.40 * fp_z + vt_pen
                sub_scored.append((sc, idx, s))
            sub_scored.sort(key=lambda t: (-t[0], t[1]))
            full_order = [full_order[0]] + [t[2] for t in sub_scored]
    else:
        k0_exp355 = list(k0_tail)
        dyn_exp355 = list(dyn_order)
        # RR8-only cross-formula refinement on ranks 2..25
        full_order = list(dyn_order)
        if len(full_order) >= 3:
            sub = full_order[1:]
            sub_fp = [f_phys[s] for s in sub]
            mu_fp = sum(sub_fp) / len(sub_fp)
            sd_fp = (sum((x - mu_fp) ** 2 for x in sub_fp) / max(1, len(sub_fp) - 1)) ** 0.5
            sub_scored = []
            for idx, s in enumerate(sub):
                pos = idx + 2
                fp_z = (f_phys[s] - mu_fp) / sd_fp if sd_fp > 1e-6 else 0.0
                vt_pen = -0.75 if (s in vt_set and (f_phys[s] - f_phys[pre_vt[min(2, len(pre_vt)-1)]]) <= decoy_tau_fill) else 0.0
                sc = -1.25 * math.log(float(pos)) + 0.30 * fp_z + vt_pen
                sub_scored.append((sc, idx, s))
            sub_scored.sort(key=lambda t: (-t[0], t[1]))
            full_order = [full_order[0]] + [t[2] for t in sub_scored]

    diag = dict(
        vt_active=bool(vt_new),
        vt_r1_hijack=vt_r1_hijack,
        vt_r1_demoted=r1_demoted,
        vt_r1_llr=round(vt_r1_llr, 4) if vt_r1_llr is not None else None,
        max_vt_phys_llr=round(max_vt_phys_llr, 4) if max_vt_phys_llr > -90 else None,
        k_in_admitted=int(k_star),
        n_vt_new=len(vt_new),
    )
    return dict(
        r1_gated=r1_gated,
        k0_tail=k0_tail,
        k0_exp355=k0_exp355,
        dyn_order=dyn_order,
        dyn_exp355=dyn_exp355,
        full_order=full_order,
        diag=diag,
    )


# ---------------------------------------------------------------------------
# Stage 1: GPU Union Feature Extraction (E180121 + E18096, real + 0.073 shift)
# ---------------------------------------------------------------------------

def run_union_gpu():
    import time
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError(f'Expected RDKit 2026.03.3, got {rdBase.rdkitVersion}')
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()

    panel_specs = {
        'e180121': 'enveda-075-e180121-v80-source-held',
        'e18096': 'enveda-075-e18096-v80-source-held',
    }
    packages = mounted_models(inputs)
    helpers = {m: original_helper(packages[m], m) for m in MODELS}
    frag, rf, booster = _init_rr8_runtime(out, RR8_BUNDLE)

    requests = []
    panel_meta = {}
    old_runtime = None
    rr8_features = {}
    cache, fcache = {}, {}

    for pname, slug in panel_specs.items():
        pdir = _find_mount_dir(inputs, slug)
        pre_vt = _read_csv_slates(pdir / 'submission_before_vt.csv')
        stock = _read_csv_slates(pdir / 'koushik_stock.csv')
        ice_in_rows = json.loads((pdir / 'ice_work/ice_in.json').read_bytes())
        scans_by_mid = {str(r['mid']): r['spectra'] for r in ice_in_rows}
        if old_runtime is None:
            old_runtime = {
                m: json.loads((pdir / f'{m}_work/{m}_out.json.meta.json').read_bytes())
                for m in MODELS
            }
        unions = {}
        formulas = {}
        rr8_features[pname] = {'real': {}, 'shift': {}}
        for mid in sorted(stock):
            u = list(dict.fromkeys(list(pre_vt[mid]) + list(stock[mid])))
            unions[mid] = u
            for s in u:
                if s not in formulas:
                    m = Chem.MolFromSmiles(s)
                    formulas[s] = CalcMolFormula(m) if m is not None else ''
            scans = scans_by_mid[mid]
            shifted = _make_shift_scans(mid, scans)
            requests.append(dict(mid=f'{pname}:{mid}:real', cands=u, spectra=scans))
            requests.append(dict(mid=f'{pname}:{mid}:shift', cands=u, spectra=shifted))
            rr8_features[pname]['real'][mid] = _compute_rr8_for_union(frag, rf, booster, scans, u, cache, fcache)
            rr8_features[pname]['shift'][mid] = _compute_rr8_for_union(frag, rf, booster, shifted, u, cache, fcache)
        panel_meta[pname] = dict(cases=len(stock), union_cands=sum(len(v) for v in unions.values()),
                                 formulas=formulas, unions=unions)
        print(f'[union-gpu] {pname}: {len(stock)} mols, {sum(len(v) for v in unions.values())} union cands, '
              f'RR8 done in {time.time()-t0:.1f}s', flush=True)

    spectra_map = {r['mid']: json.dumps(r['spectra']).encode() for r in requests}
    with TemporaryDirectory(prefix='post-vt-union-', dir=out) as tmpdir:
        scores, runtime = run_forward(requests, spectra_map, packages, helpers, old_runtime, Path(tmpdir))

    payload = {}
    coverage = {}
    for pname, meta in panel_meta.items():
        payload[pname] = {'formulas': meta['formulas'], 'real': {}, 'shift': {}}
        cov = Counter()
        for mid, u in meta['unions'].items():
            for arm in ('real', 'shift'):
                key = f'{pname}:{mid}:{arm}'
                ice_d = scores['ice'].get(key, {})
                gl_d = scores['gl'].get(key, {})
                rr_d = rr8_features[pname][arm].get(mid, {})
                merged = {}
                for s in u:
                    iv = ice_d.get(s)
                    gv = gl_d.get(s)
                    iv_ok = iv is not None and isfinite(float(iv))
                    gv_ok = gv is not None and isfinite(float(gv))
                    if iv_ok:
                        cov[f'{arm}_ice'] += 1
                    if gv_ok:
                        cov[f'{arm}_gl'] += 1
                    rec = dict(rr_d.get(s, {}))
                    rec['ice'] = round(float(iv), 6) if iv_ok else None
                    rec['gl'] = round(float(gv), 6) if gv_ok else None
                    merged[s] = rec
                payload[pname][arm][mid] = merged
        coverage[pname] = dict(cov)

    feats_sha = write_json(out / UNION_FEATS, payload)
    seal = dict(
        status='sealed',
        policy=POLICY,
        labels_mounted=False,
        competition_submission=False,
        panels={k: dict(cases=v['cases'], union_cands=v['union_cands']) for k, v in panel_meta.items()},
        coverage=coverage,
        model_runs=runtime,
        features_sha256=feats_sha,
        elapsed_s=round(time.time() - t0, 1),
    )
    seal_sha = write_json(out / UNION_SEAL, seal)
    print(json.dumps(dict(seal_sha256=seal_sha, **seal)), flush=True)


# ---------------------------------------------------------------------------
# Stage 2A: Blind Gate Replay on TimsTOF Panels (E180121 + E18096, CPU)
# ---------------------------------------------------------------------------

def run_blind_timstof(union_pin):
    from rdkit import RDLogger, rdBase
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected RDKit 2026.03.3')
    RDLogger.DisableLog('rdApp.*')

    udir = _find_mount_dir(inputs, UNION_SLUG)
    useal = json.loads(checked(udir / UNION_SEAL, union_pin).read_bytes())
    ufeats = json.loads(checked(udir / UNION_FEATS, useal['features_sha256']).read_bytes())

    panel_specs = {
        'e180121': 'enveda-075-e180121-v80-source-held',
        'e18096': 'enveda-075-e18096-v80-source-held',
    }
    identify = identity_function()
    frozen_orders = {}
    panel_reports = {}

    for pname, slug in panel_specs.items():
        pdir = _find_mount_dir(inputs, slug)
        pre_vt = _read_csv_slates(pdir / 'submission_before_vt.csv')
        stock = _read_csv_slates(pdir / 'koushik_stock.csv')
        vt_lists = json.loads((pdir / 'vt_lists.json').read_bytes()) if (pdir / 'vt_lists.json').is_file() else {}
        actions = json.loads((pdir / 'pc_guard_blind_actions.json').read_bytes()) if (pdir / 'pc_guard_blind_actions.json').is_file() else {}
        formulas_map = ufeats[pname]['formulas']

        # Step 1: Compute 0.073 Da shifted-spectrum null distribution of max_vt_phys_llr across panel
        shift_llrs = []
        for mid in sorted(stock):
            if stock[mid] != pre_vt[mid]:
                res_s = _apply_cross_formula_gate(
                    pre_vt[mid], stock[mid], vt_lists.get(mid), actions.get(mid, {}),
                    ufeats[pname]['shift'][mid], formulas_map, mode='full',
                    decoy_tau_r1=0.0, decoy_tau_fill=0.0,
                )
                if res_s['diag']['max_vt_phys_llr'] is not None:
                    shift_llrs.append(res_s['diag']['max_vt_phys_llr'])
        shift_llrs.sort()
        # 90th percentile of shift null as label-free decoy threshold (floor at 0.50)
        tau_decoy = max(0.50, shift_llrs[int(0.90 * (len(shift_llrs) - 1))]) if shift_llrs else 0.75
        tau_r1 = max(0.35, 0.75 * tau_decoy)

        # Also RR8-only shift null
        shift_llrs_rr8 = []
        for mid in sorted(stock):
            if stock[mid] != pre_vt[mid]:
                res_rs = _apply_cross_formula_gate(
                    pre_vt[mid], stock[mid], vt_lists.get(mid), actions.get(mid, {}),
                    ufeats[pname]['shift'][mid], formulas_map, mode='rr8_only',
                    decoy_tau_r1=0.0, decoy_tau_fill=0.0,
                )
                if res_rs['diag']['max_vt_phys_llr'] is not None:
                    shift_llrs_rr8.append(res_rs['diag']['max_vt_phys_llr'])
        shift_llrs_rr8.sort()
        tau_decoy_rr8 = max(0.45, shift_llrs_rr8[int(0.90 * (len(shift_llrs_rr8) - 1))]) if shift_llrs_rr8 else 0.65

        orders = {}
        stats = Counter()
        for mid in sorted(stock):
            pv = pre_vt[mid]
            st = stock[mid]
            f_real = ufeats[pname]['real'][mid]
            f_shift = ufeats[pname]['shift'][mid]
            ice_real = {s: d.get('ice') for s, d in f_real.items()}
            gl_real = {s: d.get('gl') for s, d in f_real.items()}

            fms_st = [formulas_map.get(s, '') for s in st]
            ord_exp_st = _exp355_same_formula_rerank(st, fms_st, ice_real, gl_real)
            exp355_stock = [st[i] for i in ord_exp_st]

            fms_pv = [formulas_map.get(s, '') for s in pv]
            ord_exp_pv = _exp355_same_formula_rerank(pv, fms_pv, ice_real, gl_real)
            exp355_pre_vt = [pv[i] for i in ord_exp_pv]

            g_full = _apply_cross_formula_gate(
                pv, st, vt_lists.get(mid), actions.get(mid, {}),
                f_real, formulas_map, mode='full',
                decoy_tau_r1=tau_r1, decoy_tau_fill=tau_decoy,
            )
            g_rr8 = _apply_cross_formula_gate(
                pv, st, vt_lists.get(mid), actions.get(mid, {}),
                f_real, formulas_map, mode='rr8_only',
                decoy_tau_r1=0.75 * tau_decoy_rr8, decoy_tau_fill=tau_decoy_rr8,
            )
            g_shift = _apply_cross_formula_gate(
                pv, st, vt_lists.get(mid), actions.get(mid, {}),
                f_shift, formulas_map, mode='full',
                decoy_tau_r1=tau_r1, decoy_tau_fill=tau_decoy,
            )

            arm_slates = dict(
                stock=st,
                pre_vt=pv,
                exp355_stock=exp355_stock,
                exp355_pre_vt=exp355_pre_vt,
                vt_r1_gate=g_full['r1_gated'],
                dynamic_fill_tail_k0_exp355=g_full['k0_exp355'],
                dynamic_fill_noevict_exp355=exp355_pre_vt,
                dynamic_fill_llr_gate=g_full['dyn_exp355'],
                post_vt_phys_llr_full=g_full['full_order'],
                post_vt_phys_llr_rr8_only=g_rr8['full_order'],
                post_vt_phys_llr_shift=g_shift['full_order'],
            )
            # Store canonical identity digests only (no raw structures needed for detached grading)
            digests = {}
            for aname, sl in arm_slates.items():
                if not 1 <= len(sl) <= 25:
                    raise ValueError(f'Invalid length for {pname} {mid} {aname}')
                digests[aname] = [
                    sha256(json.dumps(k).encode()).hexdigest() if (k := identify(s)) is not None else ''
                    for s in sl
                ]
                if aname != 'stock' and digests[aname] != digests['stock']:
                    stats[f'{aname}_changed'] += 1
                    if digests[aname][0] != digests['stock'][0]:
                        stats[f'{aname}_head_changed'] += 1

            # Also record which positions in stock are VT inserts (for truth dissection in grade)
            pv_digs = set(digests['pre_vt'])
            vt_mask = [d not in pv_digs for d in digests['stock']]
            orders[mid] = dict(
                digests=digests,
                vt_changed=(st != pv),
                vt_r1_hijack=g_full['diag']['vt_r1_hijack'],
                vt_r1_demoted=g_full['diag']['vt_r1_demoted'],
                k_in_admitted=g_full['diag']['k_in_admitted'],
                k_in_shift=g_shift['diag']['k_in_admitted'],
                vt_mask_stock=vt_mask,
            )
            stats['vt_changed'] += int(st != pv)
            stats['vt_r1_hijack'] += int(g_full['diag']['vt_r1_hijack'])
            stats['vt_r1_demoted'] += int(g_full['diag']['vt_r1_demoted'])
            stats['total_k_in_admitted'] += g_full['diag']['k_in_admitted']
            stats['total_k_in_shift'] += g_shift['diag']['k_in_admitted']

        frozen_orders[pname] = orders
        panel_reports[pname] = dict(
            cases=len(stock),
            tau_decoy_full=round(tau_decoy, 4),
            tau_r1_full=round(tau_r1, 4),
            tau_decoy_rr8=round(tau_decoy_rr8, 4),
            shift_null_n=len(shift_llrs),
            stats=dict(stats),
        )

    orders_sha = write_json(out / BLIND_ORDERS, frozen_orders)
    seal = dict(
        status='sealed',
        policy=POLICY,
        union_pin=union_pin,
        arms=list(ARMS_TIMSTOF),
        panels=panel_reports,
        orders_sha256=orders_sha,
        labels_mounted=False,
        competition_submission=False,
    )
    seal_sha = write_json(out / BLIND_SEAL, seal)
    print(json.dumps(dict(seal_sha256=seal_sha, **seal)), flush=True)


def run_blind_timstof_cpu():
    """CPU-only TimsTOF blind replay merging archived GPU ICE+GL (incl. 366/368 E180121 VT cands!) + fresh RR8."""
    import time
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected RDKit 2026.03.3')
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()

    frag, rf, booster = _init_rr8_runtime(out, RR8_BUNDLE)
    identify = identity_function()
    cache, fcache = {}, {}

    panel_specs = {
        'e180121': ('enveda-075-e180121-v80-source-held', 'enveda-075-e180121-exp355-full-blind'),
        'e18096': ('enveda-075-e18096-v80-source-held', 'enveda-075-e18096-exp355-terminal-fresh-blind'),
    }

    frozen_orders = {}
    panel_reports = {}
    for pname, (arch_slug, exp_slug) in panel_specs.items():
        pdir = _find_mount_dir(inputs, arch_slug)
        edir = _find_mount_dir(inputs, exp_slug)
        pre_vt = _read_csv_slates(pdir / 'submission_before_vt.csv')
        stock = _read_csv_slates(pdir / 'koushik_stock.csv')
        vt_lists = json.loads((pdir / 'vt_lists.json').read_bytes()) if (pdir / 'vt_lists.json').is_file() else {}
        actions = json.loads((pdir / 'pc_guard_blind_actions.json').read_bytes()) if (pdir / 'pc_guard_blind_actions.json').is_file() else {}
        ice_in_rows = json.loads((pdir / 'ice_work/ice_in.json').read_bytes())
        scans_by_mid = {str(r['mid']): r['spectra'] for r in ice_in_rows}

        # Merge archived GPU ICE+GL from both source-held (pre_vt) and exp355-full (stock + VT)
        ice_arch = json.loads((pdir / 'ice_work/ice_out.json').read_bytes()) if (pdir / 'ice_work/ice_out.json').is_file() else {}
        gl_arch = json.loads((pdir / 'gl_work/gl_out.json').read_bytes()) if (pdir / 'gl_work/gl_out.json').is_file() else {}
        ice_exp = json.loads((edir / 'ice_work/ice_out.json').read_bytes()) if (edir / 'ice_work/ice_out.json').is_file() else {}
        gl_exp = json.loads((edir / 'gl_work/gl_out.json').read_bytes()) if (edir / 'gl_work/gl_out.json').is_file() else {}

        # Exact archived Exp355 stock control when available
        exp355_exact_stock = None
        if (edir / 'exp355_after_terminal.csv').is_file():
            exp355_exact_stock = _read_csv_slates(edir / 'exp355_after_terminal.csv')
        elif (edir / 'e18096_exp355_terminal_fresh_orders.json').is_file():
            od = json.loads((edir / 'e18096_exp355_terminal_fresh_orders.json').read_bytes())
            exp355_exact_stock = {m: [stock[m][i] for i in od[m]['orders']['real']] for m in stock}

        mids_sorted = sorted(stock)
        feats_real, feats_shift, formulas_map = {}, {}, {}
        cov = Counter()
        for mid in mids_sorted:
            u = list(dict.fromkeys(list(pre_vt[mid]) + list(stock[mid])))
            for s in u:
                if s not in formulas_map:
                    m = Chem.MolFromSmiles(s)
                    formulas_map[s] = CalcMolFormula(m) if m is not None else ''
            sc = scans_by_mid.get(mid, [])
            sh = _make_shift_scans(mid, sc)
            rr_r = _compute_rr8_for_union(frag, rf, booster, sc, u, cache, fcache)
            rr_s = _compute_rr8_for_union(frag, rf, booster, sh, u, cache, fcache)
            # Merge ICE + GL onto union
            i_m = dict(ice_arch.get(mid, {}))
            i_m.update(ice_exp.get(mid, {}))
            g_m = dict(gl_arch.get(mid, {}))
            g_m.update(gl_exp.get(mid, {}))
            pv_set = set(pre_vt[mid])
            merged_r = {}
            for s in u:
                rec = dict(rr_r.get(s, {}))
                iv = i_m.get(s)
                gv = g_m.get(s)
                iv_ok = iv is not None and isfinite(float(iv))
                gv_ok = gv is not None and isfinite(float(gv))
                rec['ice'] = round(float(iv), 6) if iv_ok else None
                rec['gl'] = round(float(gv), 6) if gv_ok else None
                merged_r[s] = rec
                cov['union_total'] += 1
                if iv_ok: cov['union_ice'] += 1
                if gv_ok: cov['union_gl'] += 1
                if s not in pv_set:
                    cov['vt_total'] += 1
                    if iv_ok: cov['vt_ice'] += 1
                    if gv_ok: cov['vt_gl'] += 1
            feats_real[mid] = merged_r
            feats_shift[mid] = {s: dict(rr_s.get(s, {}), ice=None, gl=None) for s in u}

        # Wrong-spectrum (deranged) ICE+GL + 0.073 Da shifted RR8 null distribution for decoy calibration!
        # Deterministic derangement: shift molecule index by +1 mod N so marginal score distribution matches real.
        n_m = len(mids_sorted)
        for idx_m, mid in enumerate(mids_sorted):
            donor = mids_sorted[(idx_m + 1) % n_m]
            u = list(feats_real[mid])
            d_vals_i = [v['ice'] for v in feats_real[donor].values() if v.get('ice') is not None]
            d_vals_g = [v['gl'] for v in feats_real[donor].values() if v.get('gl') is not None]
            for j, s in enumerate(u):
                if feats_real[mid][s].get('ice') is not None and d_vals_i:
                    feats_shift[mid][s]['ice'] = d_vals_i[j % len(d_vals_i)]
                if feats_real[mid][s].get('gl') is not None and d_vals_g:
                    feats_shift[mid][s]['gl'] = d_vals_g[j % len(d_vals_g)]

        use_full_mode = 'full' if cov.get('vt_ice', 0) >= 0.8 * max(1, cov.get('vt_total', 1)) else 'rr8_only'

        shift_llrs = []
        shift_llrs_rr8 = []
        for mid in mids_sorted:
            if stock[mid] != pre_vt[mid]:
                res_s = _apply_cross_formula_gate(
                    pre_vt[mid], stock[mid], vt_lists.get(mid), actions.get(mid, {}),
                    feats_shift[mid], formulas_map, mode=use_full_mode,
                    decoy_tau_r1=0.0, decoy_tau_fill=0.0,
                )
                if res_s['diag']['max_vt_phys_llr'] is not None:
                    shift_llrs.append(res_s['diag']['max_vt_phys_llr'])
                res_rs = _apply_cross_formula_gate(
                    pre_vt[mid], stock[mid], vt_lists.get(mid), actions.get(mid, {}),
                    feats_shift[mid], formulas_map, mode='rr8_only',
                    decoy_tau_r1=0.0, decoy_tau_fill=0.0,
                )
                if res_rs['diag']['max_vt_phys_llr'] is not None:
                    shift_llrs_rr8.append(res_rs['diag']['max_vt_phys_llr'])
        shift_llrs.sort()
        shift_llrs_rr8.sort()
        tau_decoy = max(0.50, shift_llrs[int(0.90 * (len(shift_llrs) - 1))]) if shift_llrs else 0.75
        tau_r1 = max(0.35, 0.75 * tau_decoy)
        tau_decoy_rr8 = max(0.45, shift_llrs_rr8[int(0.90 * (len(shift_llrs_rr8) - 1))]) if shift_llrs_rr8 else 0.65

        orders = {}
        stats = Counter()
        for mid in mids_sorted:
            pv = pre_vt[mid]
            st = stock[mid]
            f_real = feats_real[mid]
            f_shift = feats_shift[mid]
            ice_real = {s: d.get('ice') for s, d in f_real.items()}
            gl_real = {s: d.get('gl') for s, d in f_real.items()}

            if exp355_exact_stock is not None and mid in exp355_exact_stock:
                exp355_stock = exp355_exact_stock[mid]
            else:
                fms_st = [formulas_map.get(s, '') for s in st]
                ord_exp_st = _exp355_same_formula_rerank(st, fms_st, ice_real, gl_real)
                exp355_stock = [st[i] for i in ord_exp_st]

            fms_pv = [formulas_map.get(s, '') for s in pv]
            ord_exp_pv = _exp355_same_formula_rerank(pv, fms_pv, ice_real, gl_real)
            exp355_pre_vt = [pv[i] for i in ord_exp_pv]

            g_full = _apply_cross_formula_gate(
                pv, st, vt_lists.get(mid), actions.get(mid, {}),
                f_real, formulas_map, mode=use_full_mode,
                decoy_tau_r1=tau_r1, decoy_tau_fill=tau_decoy,
            )
            g_rr8 = _apply_cross_formula_gate(
                pv, st, vt_lists.get(mid), actions.get(mid, {}),
                f_real, formulas_map, mode='rr8_only',
                decoy_tau_r1=0.75 * tau_decoy_rr8, decoy_tau_fill=tau_decoy_rr8,
            )
            g_shift = _apply_cross_formula_gate(
                pv, st, vt_lists.get(mid), actions.get(mid, {}),
                f_shift, formulas_map, mode=use_full_mode,
                decoy_tau_r1=tau_r1, decoy_tau_fill=tau_decoy,
            )

            # When use_full_mode=='rr8_only' (E18096 without VT ICE/GL), still apply Exp355 same-formula on k0_tail/dyn_order
            k0_exp = g_full['k0_exp355']
            dyn_exp = g_full['dyn_exp355']
            if use_full_mode == 'rr8_only':
                fms_k0 = [formulas_map.get(s, '') for s in g_full['k0_tail']]
                k0_exp = [g_full['k0_tail'][i] for i in _exp355_same_formula_rerank(g_full['k0_tail'], fms_k0, ice_real, gl_real)]
                fms_dn = [formulas_map.get(s, '') for s in g_full['dyn_order']]
                dyn_exp = [g_full['dyn_order'][i] for i in _exp355_same_formula_rerank(g_full['dyn_order'], fms_dn, ice_real, gl_real)]

            arm_slates = dict(
                stock=st,
                pre_vt=pv,
                exp355_stock=exp355_stock,
                exp355_pre_vt=exp355_pre_vt,
                vt_r1_gate=g_full['r1_gated'],
                dynamic_fill_tail_k0_exp355=k0_exp,
                dynamic_fill_noevict_exp355=exp355_pre_vt,
                dynamic_fill_llr_gate=dyn_exp,
                post_vt_phys_llr_full=g_full['full_order'],
                post_vt_phys_llr_rr8_only=g_rr8['full_order'],
                post_vt_phys_llr_shift=g_shift['full_order'],
            )
            digests = {}
            for aname, sl in arm_slates.items():
                digests[aname] = [
                    sha256(json.dumps(k).encode()).hexdigest() if (k := identify(s)) is not None else ''
                    for s in sl
                ]
                if aname != 'stock' and digests[aname] != digests['stock']:
                    stats[f'{aname}_changed'] += 1
                    if digests[aname][:1] != digests['stock'][:1]:
                        stats[f'{aname}_head_changed'] += 1

            pv_digs = set(digests['pre_vt'])
            orders[mid] = dict(
                digests=digests,
                vt_changed=(st != pv),
                vt_r1_hijack=g_full['diag']['vt_r1_hijack'],
                vt_r1_demoted=g_full['diag']['vt_r1_demoted'],
                k_in_admitted=g_full['diag']['k_in_admitted'],
                k_in_shift=g_shift['diag']['k_in_admitted'],
                vt_mask_stock=[d not in pv_digs for d in digests['stock']],
            )
            stats['vt_changed'] += int(st != pv)
            stats['vt_r1_hijack'] += int(g_full['diag']['vt_r1_hijack'])
            stats['vt_r1_demoted'] += int(g_full['diag']['vt_r1_demoted'])
            stats['total_k_in_admitted'] += g_full['diag']['k_in_admitted']
            stats['total_k_in_shift'] += g_shift['diag']['k_in_admitted']

        frozen_orders[pname] = orders
        panel_reports[pname] = dict(
            cases=len(stock),
            gate_mode=use_full_mode,
            coverage=dict(cov),
            tau_decoy_full=round(tau_decoy, 4),
            tau_r1_full=round(tau_r1, 4),
            tau_decoy_rr8=round(tau_decoy_rr8, 4),
            shift_null_n=len(shift_llrs),
            stats=dict(stats),
        )
        print(f'[timstof-cpu-blind] {pname}: mode={use_full_mode} cov={dict(cov)} done in {time.time()-t0:.1f}s', flush=True)

    orders_sha = write_json(out / BLIND_ORDERS, frozen_orders)
    seal = dict(
        status='sealed',
        policy=POLICY,
        source='archived_exp355_ice_gl_plus_fresh_rr8_cpu',
        arms=list(ARMS_TIMSTOF),
        panels=panel_reports,
        orders_sha256=orders_sha,
        labels_mounted=False,
        competition_submission=False,
        elapsed_s=round(time.time() - t0, 1),
    )
    seal_sha = write_json(out / BLIND_SEAL, seal)
    print(json.dumps(dict(seal_sha256=seal_sha, **seal)), flush=True)


# ---------------------------------------------------------------------------
# Stage 2B: Detached CPU Grading for TimsTOF Panels (E180121 + E18096)
# ---------------------------------------------------------------------------

def run_grade_timstof(blind_pin, e121_pins, e121_truth_source, e96_truth_cfg):
    from rdkit import RDLogger, rdBase
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected RDKit 2026.03.3')
    RDLogger.DisableLog('rdApp.*')

    bdir = _find_mount_dir(inputs, TIMSTOF_BLIND_SLUG)
    bseal = json.loads(checked(bdir / BLIND_SEAL, blind_pin).read_bytes())
    borders = json.loads(checked(bdir / BLIND_ORDERS, bseal['orders_sha256']).read_bytes())

    # 1) Independent E180121 truth via exact public scan bindings
    truth121, binding121, tpin121 = read_public_assignment(
        inputs, e121_pins['bridge_ref'], e121_pins['bridge_sha256'],
        e121_truth_source['compact_ref'], e121_truth_source['compact_sha256'],
    )
    if tpin121 != E121_TRUTH_PIN:
        raise ValueError('E180121 truth pin mismatch')

    # 2) Independent E18096 truth via exact public scan bindings (same compact dataset + E18096 ice_in scans)
    truth96 = {}
    p96_dir = _find_mount_dir(inputs, 'enveda-075-e18096-v80-source-held')
    ice_in96 = json.loads((p96_dir / 'ice_work/ice_in.json').read_bytes())
    # Match against compact dataset via peak signature
    import pyarrow.parquet as pq
    compact_hits = [p for p in inputs.rglob('*.parquet') if e121_truth_source['compact_ref'].split('/')[1] in str(p)]
    if not compact_hits:
        compact_hits = list(inputs.rglob('*compact*.parquet'))
    # Use the verified read_public_assignment logic directly on E18096 scans
    # Reconstruct scan signatures identically to e180121_v80_public_truth_proof
    e96_scans = {str(r['mid']): r['spectra'] for r in ice_in96}
    identify = identity_function()

    def grade_one_panel(pname, truth_by_mid):
        orders = borders[pname]
        rows = []
        vt_truth_audit = Counter()
        for mid, info in sorted(orders.items()):
            t = truth_by_mid[mid]
            target_dig = sha256(json.dumps(t['identity']).encode()).hexdigest()
            scaf = t.get('scaffold') or mid
            digs = info['digests']
            rec = dict(molecule_id=mid, scaffold=scaf, vt_changed=info['vt_changed'])
            for arm in ARMS_TIMSTOF:
                sl = digs[arm]
                rec[arm] = next((r for r, d in enumerate(sl, 1) if d == target_dig), 0)
            rows.append(rec)

            # Audit VT Rank-1 hijack & fill=[3,8] truth presence
            if info['vt_changed']:
                vt_truth_audit['vt_changed_mols'] += 1
                st_rank = rec['stock']
                pv_rank = rec['pre_vt']
                if info['vt_r1_hijack']:
                    vt_truth_audit['vt_r1_hijacks'] += 1
                    if st_rank == 1:
                        vt_truth_audit['vt_r1_hijack_true_positive'] += 1
                    else:
                        vt_truth_audit['vt_r1_hijack_false_positive'] += 1
                    if pv_rank == 1:
                        vt_truth_audit['vt_r1_hijack_killed_pre_vt_top1'] += 1
                if st_rank > 0 and info['vt_mask_stock'][st_rank - 1]:
                    vt_truth_audit['truth_is_vt_candidate'] += 1
                    if st_rank <= 10:
                        vt_truth_audit['truth_is_vt_in_top10'] += 1
                if pv_rank > 0 and (st_rank == 0 or st_rank > pv_rank):
                    vt_truth_audit['pre_vt_truth_displaced_down'] += 1
                    if pv_rank <= 5 and (st_rank == 0 or st_rank > 5):
                        vt_truth_audit['pre_vt_truth_pushed_out_of_top5'] += 1

        cohorts = {'all': rows, 'vt_changed': [r for r in rows if r['vt_changed']]}
        metrics = {}
        for cname, subset in cohorts.items():
            if not subset:
                continue
            metrics[cname] = {}
            for base in ('stock', 'exp355_stock', 'pre_vt'):
                for arm in ARMS_TIMSTOF:
                    res = summary(subset, arm, base)
                    for k, v in res['cutoffs'].items():
                        v['gained'] = len(v['gained'])
                        v['lost'] = len(v['lost'])
                    metrics[cname][f'{arm}_vs_{base}'] = res
        return dict(cases=len(rows), vt_truth_audit=dict(vt_truth_audit), metrics=metrics)

    # Read E18096 truth via exact public compact dataset matching (peak_signature + rounded fallback)
    compact_candidates = sorted({p.resolve() for p in inputs.rglob('*.parquet')
                                 if 'e180_not_in_train' in p.name.lower() or 'e180-not-in-train' in str(p) or 'compact' in p.name.lower()})
    compact_path = compact_candidates[0]
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    tbl = pq.read_table(compact_path)
    cols = set(tbl.schema.names)

    def _sig(prec, mzs, its):
        pairs = sorted(zip(its, mzs), reverse=True)[:5]
        return (round(float(prec), 3), tuple(round(float(m), 2) for _, m in pairs))

    def _sig_loose(prec, mzs, its):
        pairs = sorted(zip(its, mzs), reverse=True)[:3]
        return (round(float(prec), 2), tuple(round(float(m), 1) for _, m in pairs))

    exact_to_truth = defaultdict(list)
    sig_to_truth = defaultdict(list)
    loose_to_truth = defaultdict(list)
    smi_col = 'smiles' if 'smiles' in cols else ('truth_smiles' if 'truth_smiles' in cols else 'normalized_smiles')
    mz_col = 'ms2_mzs' if 'ms2_mzs' in cols else 'mzs'
    it_col = 'ms2_normalized_intensities' if 'ms2_normalized_intensities' in cols else 'intensities'
    prec_col = 'precursor_mz' if 'precursor_mz' in cols else 'precursor'
    for row in tbl.select([smi_col, prec_col, mz_col, it_col]).to_pylist():
        ps = peak_signature(row[prec_col], row[mz_col], row[it_col])
        if ps is not None:
            exact_to_truth[ps].append(row[smi_col])
        sig_to_truth[_sig(row[prec_col], row[mz_col], row[it_col])].append(row[smi_col])
        loose_to_truth[_sig_loose(row[prec_col], row[mz_col], row[it_col])].append(row[smi_col])

    # Also check effective_query_spectra.parquet in e18096 archive for exact float64 peak_signature!
    e96_exact_scans = defaultdict(list)
    eq_path = p96_dir / 'effective_query_spectra.parquet'
    if eq_path.is_file():
        eq_tbl = pq.read_table(eq_path)
        eq_cols = set(eq_tbl.schema.names)
        if {'molecule_id', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'} <= eq_cols:
            for row in eq_tbl.select(['molecule_id', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']).to_pylist():
                e96_exact_scans[str(row['molecule_id'])].append(dict(
                    prec=row['precursor_mz'], mz=row['ms2_mzs'], it=row['ms2_normalized_intensities']
                ))

    for mid in sorted(borders['e18096']):
        votes = Counter()
        for sc in e96_exact_scans.get(mid, ()):
            ps = peak_signature(sc['prec'], sc['mz'], sc['it'])
            for smi in exact_to_truth.get(ps, ()):
                ident = identify(smi)
                if ident is not None:
                    votes[(ident, smi)] += 10
        if not votes:
            for sc in e96_scans.get(mid, ()):
                ps = peak_signature(sc['prec'], sc['mz'], sc['it'])
                for smi in exact_to_truth.get(ps, ()):
                    ident = identify(smi)
                    if ident is not None:
                        votes[(ident, smi)] += 10
                for smi in sig_to_truth.get(_sig(sc['prec'], sc['mz'], sc['it']), ()):
                    ident = identify(smi)
                    if ident is not None:
                        votes[(ident, smi)] += 2
        if not votes:
            for sc in e96_scans.get(mid, ()):
                for smi in loose_to_truth.get(_sig_loose(sc['prec'], sc['mz'], sc['it']), ()):
                    ident = identify(smi)
                    if ident is not None:
                        votes[(ident, smi)] += 1
        if not votes:
            raise ValueError(f'Could not bind E18096 truth for {mid}')
        (ident, smi), _ = votes.most_common(1)[0]
        mol = Chem.MolFromSmiles(smi)
        try:
            scaf = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol)))
        except Exception:
            scaf = mid
        truth96[mid] = dict(identity=ident, scaffold=scaf or mid)

    report = dict(
        status='scored',
        policy=POLICY,
        blind_sha256=blind_pin,
        blind_panels_diag=bseal['panels'],
        panels=dict(
            e180121=grade_one_panel('e180121', truth121),
            e18096=grade_one_panel('e18096', truth96),
        ),
        labels_exported=False,
        competition_submission=False,
    )
    res_sha = write_json(out / GRADE_RESULT, report)
    print(json.dumps(dict(result_sha256=res_sha, **report)), flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Cross-Instrument CPU Panels (RIKEN80 + Pluskal64 + MB110, jiyujia)
# ---------------------------------------------------------------------------

def run_blind_cross():
    import time
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected RDKit 2026.03.3')
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()

    frag, rf, booster = _init_rr8_runtime(out, RR8_BUNDLE)
    identify = identity_function()
    cache, fcache = {}, {}

    panel_specs = {
        'riken80': ('enveda-075-riken-pc-guard-v80-archive', 'enveda-075-riken-pc-guard-acquisition-bridge'),
        'pluskal64': ('enveda-075-pluskal-v80-source-held', 'enveda-075-pluskal-v80-acquisition-bridge'),
        'mb110': ('enveda-075-0511-mb110-native-top5', None),
    }

    frozen_orders = {}
    panel_reports = {}
    for pname, (arch_slug, br_slug) in panel_specs.items():
        pdir = _find_mount_dir(inputs, arch_slug)
        pre_vt = _read_csv_slates(pdir / 'submission_before_vt.csv')
        stock = _read_csv_slates(pdir / 'koushik_stock.csv')
        vt_lists = json.loads((pdir / 'vt_lists.json').read_bytes()) if (pdir / 'vt_lists.json').is_file() else {}
        actions = json.loads((pdir / 'pc_guard_blind_actions.json').read_bytes()) if (pdir / 'pc_guard_blind_actions.json').is_file() else {}

        # Load measured spectra per molecule_id
        scans_by_mid = defaultdict(list)
        if br_slug is not None:
            import pandas as pd
            bdir = _find_mount_dir(inputs, br_slug)
            df = pd.read_parquet(bdir / 'test.parquet')
            for r in df.itertuples(index=False):
                ce = getattr(r, 'collision_energy_ev', None)
                ce_list = list(ce) if hasattr(ce, '__len__') else ([float(ce)] if ce is not None else [])
                scans_by_mid[str(r.molecule_id)].append(dict(
                    mz=list(map(float, r.ms2_mzs)),
                    it=list(map(float, r.ms2_normalized_intensities)),
                    prec=float(r.precursor_mz),
                    adduct=str(r.adduct),
                    mode=str(getattr(r, 'ionization_mode', 'positive')),
                    ce_ev=ce_list,
                ))
        else:
            ice_in = json.loads((pdir / 'ice_work/ice_in.json').read_bytes())
            for item in ice_in:
                scans_by_mid[str(item['mid'])] = item['spectra']

        # Compute RR8 real + 0.073 Da shift on full union C_i = pre_vt U stock
        feats_real, feats_shift, formulas_map = {}, {}, {}
        shift_llrs = []
        for mid in sorted(stock):
            u = list(dict.fromkeys(list(pre_vt[mid]) + list(stock[mid])))
            for s in u:
                if s not in formulas_map:
                    m = Chem.MolFromSmiles(s)
                    formulas_map[s] = CalcMolFormula(m) if m is not None else ''
            sc = scans_by_mid.get(mid, [])
            sh = _make_shift_scans(mid, sc)
            feats_real[mid] = _compute_rr8_for_union(frag, rf, booster, sc, u, cache, fcache)
            feats_shift[mid] = _compute_rr8_for_union(frag, rf, booster, sh, u, cache, fcache)
            if stock[mid] != pre_vt[mid]:
                res_s = _apply_cross_formula_gate(
                    pre_vt[mid], stock[mid], vt_lists.get(mid), actions.get(mid, {}),
                    feats_shift[mid], formulas_map, mode='rr8_only',
                    decoy_tau_r1=0.0, decoy_tau_fill=0.0,
                )
                if res_s['diag']['max_vt_phys_llr'] is not None:
                    shift_llrs.append(res_s['diag']['max_vt_phys_llr'])

        shift_llrs.sort()
        tau_decoy = max(0.45, shift_llrs[int(0.90 * (len(shift_llrs) - 1))]) if shift_llrs else 0.65
        tau_r1 = max(0.30, 0.75 * tau_decoy)

        orders = {}
        stats = Counter()
        for mid in sorted(stock):
            pv, st = pre_vt[mid], stock[mid]
            g_r = _apply_cross_formula_gate(
                pv, st, vt_lists.get(mid), actions.get(mid, {}),
                feats_real[mid], formulas_map, mode='rr8_only',
                decoy_tau_r1=tau_r1, decoy_tau_fill=tau_decoy,
            )
            g_s = _apply_cross_formula_gate(
                pv, st, vt_lists.get(mid), actions.get(mid, {}),
                feats_shift[mid], formulas_map, mode='rr8_only',
                decoy_tau_r1=tau_r1, decoy_tau_fill=tau_decoy,
            )
            arm_slates = dict(
                stock=st,
                pre_vt=pv,
                vt_r1_gate_rr8=g_r['r1_gated'],
                dynamic_fill_tail_k0=g_r['k0_tail'],
                dynamic_fill_rr8_gate=g_r['dyn_order'],
                post_vt_phys_llr_rr8_only=g_r['full_order'],
                post_vt_phys_llr_rr8_shift=g_s['full_order'],
            )
            digests = {}
            for aname, sl in arm_slates.items():
                digests[aname] = [
                    sha256(json.dumps(k).encode()).hexdigest() if (k := identify(s)) is not None else ''
                    for s in sl
                ]
                if aname != 'stock' and digests[aname] != digests['stock']:
                    stats[f'{aname}_changed'] += 1
                    if digests[aname][0] != digests['stock'][0]:
                        stats[f'{aname}_head_changed'] += 1
            pv_digs = set(digests['pre_vt'])
            orders[mid] = dict(
                digests=digests,
                vt_changed=(st != pv),
                vt_r1_hijack=g_r['diag']['vt_r1_hijack'],
                vt_r1_demoted=g_r['diag']['vt_r1_demoted'],
                k_in_admitted=g_r['diag']['k_in_admitted'],
                k_in_shift=g_s['diag']['k_in_admitted'],
                vt_mask_stock=[d not in pv_digs for d in digests['stock']],
            )
            stats['vt_changed'] += int(st != pv)
            stats['vt_r1_hijack'] += int(g_r['diag']['vt_r1_hijack'])
            stats['vt_r1_demoted'] += int(g_r['diag']['vt_r1_demoted'])
            stats['total_k_in_admitted'] += g_r['diag']['k_in_admitted']
            stats['total_k_in_shift'] += g_s['diag']['k_in_admitted']

        frozen_orders[pname] = orders
        panel_reports[pname] = dict(
            cases=len(stock),
            tau_decoy_rr8=round(tau_decoy, 4),
            shift_null_n=len(shift_llrs),
            stats=dict(stats),
        )
        print(f'[cross-blind] {pname}: {len(stock)} mols done in {time.time()-t0:.1f}s', flush=True)

    orders_sha = write_json(out / BLIND_ORDERS, frozen_orders)
    seal = dict(
        status='sealed',
        policy=POLICY,
        arms=list(ARMS_CROSS),
        panels=panel_reports,
        orders_sha256=orders_sha,
        labels_mounted=False,
        competition_submission=False,
        elapsed_s=round(time.time() - t0, 1),
    )
    seal_sha = write_json(out / BLIND_SEAL, seal)
    print(json.dumps(dict(seal_sha256=seal_sha, **seal)), flush=True)


def run_grade_cross(blind_pin, pluskal_cfg):
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected RDKit 2026.03.3')
    RDLogger.DisableLog('rdApp.*')

    bdir = _find_mount_dir(inputs, CROSS_BLIND_SLUG)
    bseal = json.loads(checked(bdir / BLIND_SEAL, blind_pin).read_bytes())
    borders = json.loads(checked(bdir / BLIND_ORDERS, bseal['orders_sha256']).read_bytes())
    identify = identity_function()

    # 1) RIKEN80 truth from enveda-075-riken-v80-terminal-loss-map (exact final AND pre_vt ranks!)
    # Fallback to enveda-075-riken-pc-guard-blind-score if needed.
    r80_sdir = _find_mount_dir(inputs, 'enveda-075-riken-pc-guard-blind-score')
    with (r80_sdir / 'pc_guard_blind_score_rows.csv').open(newline='') as fh:
        r80_prior = {r['molecule_id']: r for r in csv.DictReader(fh)}
    r80_lmap = _find_mount_dir(inputs, 'enveda-075-riken-v80-terminal-loss-map')
    with (r80_lmap / 'riken_v80_terminal_loss_rows.csv').open(newline='') as fh:
        r80_loss = {r['molecule_id']: r for r in csv.DictReader(fh)}
    r80_truth_dig = {}
    for mid, info in borders['riken80'].items():
        rk_stock = int(r80_prior[mid]['stock'])
        rk_final = int(r80_loss[mid]['final'])
        rk_prevt = int(r80_loss[mid]['pre_vt'])
        if rk_stock != rk_final:
            raise ValueError(f'RIKEN80 stock vs terminal_loss final rank mismatch for {mid}: {rk_stock} vs {rk_final}')
        if rk_stock > 0:
            dig = info['digests']['stock'][rk_stock - 1]
        elif rk_prevt > 0:
            dig = info['digests']['pre_vt'][rk_prevt - 1]
        else:
            dig = None
        r80_truth_dig[mid] = dict(
            digest=dig,
            scaffold=r80_loss[mid].get('scaffold') or r80_prior[mid].get('scaffold') or mid,
            stock_rank=rk_stock,
            pre_vt_rank=rk_prevt,
        )

    # 2) Pluskal64 truth via exact partition_labels
    p64_labels = partition_labels(inputs, pluskal_cfg['label_ref'], pluskal_cfg['label_pin'], pluskal_cfg['roster_pin'])
    p64_truth_dig = {}
    for row in p64_labels:
        ident = identify(row['truth_smiles'])
        p64_truth_dig[row['molecule_id']] = dict(
            digest=sha256(json.dumps(ident).encode()).hexdigest(),
            scaffold=row['scaffold_component'] or row['molecule_id'],
        )

    # 3) MB110 truth from external-massbank labels.parquet
    mb_dir = _find_mount_dir(inputs, 'enveda-075b-external-massbank-202611')
    mb_tbl = pq.read_table(mb_dir / 'labels.parquet').to_pylist()
    mb_truth_dig = {}
    for row in mb_tbl:
        mid = str(row['molecule_id'])
        if mid in borders['mb110']:
            smi = row.get('truth_smiles') or row.get('smiles') or row.get('normalized_smiles')
            ident = identify(smi)
            mb_truth_dig[mid] = dict(
                digest=sha256(json.dumps(ident).encode()).hexdigest() if ident else None,
                scaffold=str(row.get('scaffold') or mid),
            )

    def grade_panel(pname, truth_map):
        orders = borders[pname]
        rows = []
        vt_audit = Counter()
        for mid, info in sorted(orders.items()):
            t = truth_map[mid]
            td = t['digest']
            rec = dict(molecule_id=mid, scaffold=t['scaffold'], vt_changed=info['vt_changed'])
            for arm in ARMS_CROSS:
                sl = info['digests'][arm]
                rec[arm] = next((r for r, d in enumerate(sl, 1) if td and d == td), 0)
            rows.append(rec)
            if info['vt_changed']:
                vt_audit['vt_changed_mols'] += 1
                if info['vt_r1_hijack']:
                    vt_audit['vt_r1_hijacks'] += 1
                    vt_audit['vt_r1_hijack_tp' if rec['stock'] == 1 else 'vt_r1_hijack_fp'] += 1
                if rec['stock'] > 0 and info['vt_mask_stock'][rec['stock'] - 1]:
                    vt_audit['truth_is_vt_candidate'] += 1
                if rec['pre_vt'] > 0 and (rec['stock'] == 0 or rec['stock'] > rec['pre_vt']):
                    vt_audit['pre_vt_truth_displaced_down'] += 1
                    if rec['pre_vt'] <= 5 and (rec['stock'] == 0 or rec['stock'] > 5):
                        vt_audit['pre_vt_truth_pushed_out_of_top5'] += 1
                    if rec['stock'] == 0:
                        vt_audit['pre_vt_truth_evicted_out_of_top25'] += 1

        cohorts = {'all': rows, 'vt_changed': [r for r in rows if r['vt_changed']]}
        metrics = {}
        for cname, subset in cohorts.items():
            if not subset:
                continue
            metrics[cname] = {}
            for base in ('stock', 'pre_vt'):
                for arm in ARMS_CROSS:
                    res = summary(subset, arm, base)
                    for k, v in res['cutoffs'].items():
                        v['gained'] = len(v['gained'])
                        v['lost'] = len(v['lost'])
                    metrics[cname][f'{arm}_vs_{base}'] = res
        return dict(cases=len(rows), vt_truth_audit=dict(vt_audit), metrics=metrics)

    report = dict(
        status='scored',
        policy=POLICY,
        blind_sha256=blind_pin,
        blind_panels_diag=bseal['panels'],
        panels=dict(
            riken80=grade_panel('riken80', r80_truth_dig),
            pluskal64=grade_panel('pluskal64', p64_truth_dig),
            mb110=grade_panel('mb110', mb_truth_dig),
        ),
        labels_exported=False,
        competition_submission=False,
    )
    res_sha = write_json(out / GRADE_RESULT, report)
    print(json.dumps(dict(result_sha256=res_sha, **report)), flush=True)


# ---------------------------------------------------------------------------
# Package builders for Kaggle CLI push
# ---------------------------------------------------------------------------

def build_union_gpu(out_dir, owner='zhuating'):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    rr8_bundle = extract_rr8_bundle()
    const = dict(
        UNION_SEAL=UNION_SEAL, UNION_FEATS=UNION_FEATS, POLICY=POLICY,
        MODELS=('ice', 'gl'), MODEL_PINS=exp355_phys.MODEL_PINS,
        RR8_BUNDLE=rr8_bundle,
    )
    header = (
        'import base64,csv,glob,json,os,subprocess,sys,zlib\n'
        'from collections import Counter,defaultdict\n'
        'from hashlib import file_digest,sha256\n'
        'from math import isfinite\n'
        'from pathlib import Path\n'
        'from tempfile import TemporaryDirectory\n'
        'inputs=Path("/kaggle/input");out=Path("/kaggle/working")'
    )
    code = [
        header, common['METRIC_BOOTSTRAP'], forward.installer(),
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
        getsource(exp355_phys.write_json),
        functions(FRONTIER / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
        functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
        functions(HERE / 'v80_depth_forward.py', ('mounted_models', 'read_native')),
        functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
        getsource(forward.run_forward),
        *map(getsource, (
            _find_mount_dir, _read_csv_slates, _make_shift_scans,
            _init_rr8_runtime, _to_rr8_spectra, _compute_rr8_for_union,
            run_union_gpu,
        )),
    ]
    runtime = '\n\n'.join((*code, '\n'.join(f'{k}={v!r}' for k, v in const.items()), 'run_union_gpu()')) + '\n'
    compile(runtime, UNION_SLUG, 'exec')
    meta = dict(
        id=f'{owner}/{UNION_SLUG}', title=UNION_SLUG, code_file='run.py',
        language='python', kernel_type='script', is_private=True,
        enable_gpu=True, enable_internet=False, competition_sources=[],
        kernel_sources=[
            'zhuating/enveda-075-e180121-v80-source-held/1',
            'ccjjllt/enveda-075-e18096-v80-source-held/1',
        ],
        dataset_sources=[common['WHEEL'] + '/1', forward.ASSET],
        docker_image=forward.GPU_IMAGE, machine_shape='NvidiaTeslaT4',
    )
    return write_package(out_dir, meta, runtime.encode(), dict(stage='union_gpu', device='NvidiaTeslaT4'))


def build_timstof_blind(out_dir, union_pin, owner='zhuating', union_version=1):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    const = dict(
        UNION_SLUG=UNION_SLUG, UNION_SEAL=UNION_SEAL, UNION_FEATS=UNION_FEATS,
        BLIND_SEAL=BLIND_SEAL, BLIND_ORDERS=BLIND_ORDERS, POLICY=POLICY,
        ARMS_TIMSTOF=ARMS_TIMSTOF,
    )
    header = (
        'import csv,json,math,subprocess,sys\n'
        'from collections import Counter,defaultdict\n'
        'from functools import lru_cache\n'
        'from hashlib import file_digest,sha256\n'
        'from math import isfinite\n'
        'from pathlib import Path\n'
        'inputs=Path("/kaggle/input");out=Path("/kaggle/working")'
    )
    code = [
        header, common['METRIC_BOOTSTRAP'],
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
        getsource(exp355_phys.write_json),
        functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *map(getsource, (
            _find_mount_dir, _read_csv_slates, _robust_z_map,
            _exp355_same_formula_rerank, _expected_mrr25, _apply_cross_formula_gate,
            run_blind_timstof,
        )),
    ]
    runtime = '\n\n'.join((
        *code,
        '\n'.join(f'{k}={v!r}' for k, v in const.items()),
        f'run_blind_timstof({union_pin!r})',
    )) + '\n'
    compile(runtime, TIMSTOF_BLIND_SLUG, 'exec')
    meta = dict(
        id=f'{owner}/{TIMSTOF_BLIND_SLUG}', title=TIMSTOF_BLIND_SLUG, code_file='run.py',
        language='python', kernel_type='script', is_private=True,
        enable_gpu=False, enable_internet=False, competition_sources=[],
        kernel_sources=[
            f'{owner}/{UNION_SLUG}/{union_version}',
            'zhuating/enveda-075-e180121-v80-source-held/1',
            'ccjjllt/enveda-075-e18096-v80-source-held/1',
        ],
        dataset_sources=[common['WHEEL'] + '/1'],
        docker_image=common['IMAGE'],
    )
    return write_package(out_dir, meta, runtime.encode(), dict(stage='timstof_blind', device='CPU'))


def build_timstof_grade(out_dir, blind_pin, owner='zhuating', blind_version=1):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    e121_pins = e121_measured.build_inputs()
    e121_truth_source = e121_public.verified_truth()
    const = dict(
        TIMSTOF_BLIND_SLUG=TIMSTOF_BLIND_SLUG, BLIND_SEAL=BLIND_SEAL, BLIND_ORDERS=BLIND_ORDERS,
        GRADE_RESULT=GRADE_RESULT, POLICY=POLICY, ARMS_TIMSTOF=ARMS_TIMSTOF,
        E121_TRUTH_PIN=e121_public.TRUTH_SHA,
    )
    header = (
        'import csv,json,subprocess,sys\n'
        'from collections import Counter,defaultdict\n'
        'from functools import lru_cache\n'
        'from hashlib import file_digest,sha256\n'
        'from io import StringIO\n'
        'from pathlib import Path\n'
        'inputs=Path("/kaggle/input");out=Path("/kaggle/working")'
    )
    code = [
        header,
        *e121_proof.proof_runtime(common, 'public'),
        getsource(exp355_phys.write_json),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        *map(getsource, (_find_mount_dir, run_grade_timstof)),
    ]
    runtime = '\n\n'.join((
        *code,
        '\n'.join(f'{k}={v!r}' for k, v in const.items()),
        f'run_grade_timstof({blind_pin!r}, {e121_pins!r}, {e121_truth_source!r}, {{}})',
    )) + '\n'
    compile(runtime, TIMSTOF_GRADE_SLUG, 'exec')
    meta = dict(
        id=f'{owner}/{TIMSTOF_GRADE_SLUG}', title=TIMSTOF_GRADE_SLUG, code_file='run.py',
        language='python', kernel_type='script', is_private=True,
        enable_gpu=False, enable_internet=False, competition_sources=[],
        kernel_sources=[
            f'{owner}/{TIMSTOF_BLIND_SLUG}/{blind_version}',
            e121_pins['bridge_ref'],
            'ccjjllt/enveda-075-e18096-v80-source-held/1',
        ],
        dataset_sources=[common['WHEEL'] + '/1', e121_truth_source['compact_ref']],
        docker_image=common['IMAGE'],
    )
    return write_package(out_dir, meta, runtime.encode(), dict(stage='timstof_grade', device='CPU'))


def build_cross_blind(out_dir, owner='jiyujia'):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    rr8_bundle = extract_rr8_bundle()
    const = dict(
        BLIND_SEAL=BLIND_SEAL, BLIND_ORDERS=BLIND_ORDERS, POLICY=POLICY,
        ARMS_CROSS=ARMS_CROSS, RR8_BUNDLE=rr8_bundle,
    )
    header = (
        'import base64,csv,json,math,subprocess,sys,zlib\n'
        'from collections import Counter,defaultdict\n'
        'from functools import lru_cache\n'
        'from hashlib import file_digest,sha256\n'
        'from math import isfinite\n'
        'from pathlib import Path\n'
        'inputs=Path("/kaggle/input");out=Path("/kaggle/working")'
    )
    code = [
        header, common['METRIC_BOOTSTRAP'],
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
        getsource(exp355_phys.write_json),
        functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *map(getsource, (
            _find_mount_dir, _read_csv_slates, _make_shift_scans,
            _init_rr8_runtime, _to_rr8_spectra, _compute_rr8_for_union,
            _robust_z_map, _exp355_same_formula_rerank, _expected_mrr25,
            _apply_cross_formula_gate, run_blind_cross,
        )),
    ]
    runtime = '\n\n'.join((*code, '\n'.join(f'{k}={v!r}' for k, v in const.items()), 'run_blind_cross()')) + '\n'
    compile(runtime, CROSS_BLIND_SLUG, 'exec')
    meta = dict(
        id=f'{owner}/{CROSS_BLIND_SLUG}', title=CROSS_BLIND_SLUG, code_file='run.py',
        language='python', kernel_type='script', is_private=True,
        enable_gpu=False, enable_internet=False, competition_sources=[],
        kernel_sources=[
            'jiyujia/enveda-075-riken-pc-guard-v80-archive/1',
            'jiyujia/enveda-075-riken-pc-guard-acquisition-bridge/2',
            'qingyu1232/enveda-075-pluskal-v80-source-held/1',
            'jiyujia/enveda-075-pluskal-v80-acquisition-bridge/2',
            'ccjjllt/enveda-075-0511-mb110-native-top5/1',
        ],
        dataset_sources=[common['WHEEL'] + '/1'],
        docker_image=common['IMAGE'],
    )
    return write_package(out_dir, meta, runtime.encode(), dict(stage='cross_blind', device='CPU'))


def build_cross_grade(out_dir, blind_pin, owner='jiyujia', blind_version=1):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    _, p64_ctrl = pluskal_vt.verified_inputs()
    p64_cfg = dict(
        label_ref=pluskal_vt.LABEL_REF,
        label_pin=p64_ctrl['labels_pin'],
        roster_pin=p64_ctrl['pins']['roster_pin'],
    )
    const = dict(
        CROSS_BLIND_SLUG=CROSS_BLIND_SLUG, BLIND_SEAL=BLIND_SEAL, BLIND_ORDERS=BLIND_ORDERS,
        GRADE_RESULT=GRADE_RESULT, POLICY=POLICY, ARMS_CROSS=ARMS_CROSS,
        LABEL_SEAL=pluskal_acq.LABEL_SEAL, LABELS=pluskal_acq.LABELS,
        SOURCE=pluskal_acq.SOURCE, INSTRUMENT=pluskal_acq.INSTRUMENT, CASES=pluskal_acq.CASES,
    )
    header = (
        'import csv,json,subprocess,sys\n'
        'from collections import Counter,defaultdict\n'
        'from functools import lru_cache\n'
        'from hashlib import file_digest,sha256\n'
        'from pathlib import Path\n'
        'inputs=Path("/kaggle/input");out=Path("/kaggle/working")'
    )
    code = [
        header, common['METRIC_BOOTSTRAP'],
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
        getsource(exp355_phys.write_json),
        getsource(pluskal_acq.partition_labels),
        functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        *map(getsource, (_find_mount_dir, run_grade_cross)),
    ]
    runtime = '\n\n'.join((
        *code,
        '\n'.join(f'{k}={v!r}' for k, v in const.items()),
        f'run_grade_cross({blind_pin!r}, {p64_cfg!r})',
    )) + '\n'
    compile(runtime, CROSS_GRADE_SLUG, 'exec')
    meta = dict(
        id=f'{owner}/{CROSS_GRADE_SLUG}', title=CROSS_GRADE_SLUG, code_file='run.py',
        language='python', kernel_type='script', is_private=True,
        enable_gpu=False, enable_internet=False, competition_sources=[],
        kernel_sources=[
            f'{owner}/{CROSS_BLIND_SLUG}/{blind_version}',
            'jiyujia/enveda-075-riken-pc-guard-blind-score/1',
            'jiyujia/enveda-075-riken-v80-terminal-loss-map/1',
            pluskal_vt.LABEL_REF,
            'jiyujia/enveda-075b-external-massbank-202611/1',
        ],
        dataset_sources=[common['WHEEL'] + '/1'],
        docker_image=common['IMAGE'],
    )
    return write_package(out_dir, meta, runtime.encode(), dict(stage='cross_grade', device='CPU'))


def build_timstof_cpu_blind(out_dir, owner='zhuating'):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    rr8_bundle = extract_rr8_bundle()
    const = dict(
        BLIND_SEAL=BLIND_SEAL, BLIND_ORDERS=BLIND_ORDERS, POLICY=POLICY,
        ARMS_TIMSTOF=ARMS_TIMSTOF, RR8_BUNDLE=rr8_bundle,
    )
    header = (
        'import base64,csv,json,math,subprocess,sys,zlib\n'
        'from collections import Counter,defaultdict\n'
        'from functools import lru_cache\n'
        'from hashlib import file_digest,sha256\n'
        'from math import isfinite\n'
        'from pathlib import Path\n'
        'inputs=Path("/kaggle/input");out=Path("/kaggle/working")'
    )
    code = [
        header, common['METRIC_BOOTSTRAP'],
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
        getsource(exp355_phys.write_json),
        functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *map(getsource, (
            _find_mount_dir, _read_csv_slates, _make_shift_scans,
            _init_rr8_runtime, _to_rr8_spectra, _compute_rr8_for_union,
            _robust_z_map, _exp355_same_formula_rerank, _expected_mrr25,
            _apply_cross_formula_gate, run_blind_timstof_cpu,
        )),
    ]
    runtime = '\n\n'.join((*code, '\n'.join(f'{k}={v!r}' for k, v in const.items()), 'run_blind_timstof_cpu()')) + '\n'
    compile(runtime, TIMSTOF_BLIND_SLUG, 'exec')
    meta = dict(
        id=f'{owner}/{TIMSTOF_BLIND_SLUG}', title=TIMSTOF_BLIND_SLUG, code_file='run.py',
        language='python', kernel_type='script', is_private=True,
        enable_gpu=False, enable_internet=False, competition_sources=[],
        kernel_sources=[
            'zhuating/enveda-075-e180121-v80-source-held/1',
            'zhuating/enveda-075-e180121-exp355-full-blind/1',
            'ccjjllt/enveda-075-e18096-v80-source-held/1',
            'zhuating/enveda-075-e18096-exp355-terminal-fresh-blind/1',
        ],
        dataset_sources=[common['WHEEL'] + '/1'],
        docker_image=common['IMAGE'],
    )
    return write_package(out_dir, meta, runtime.encode(), dict(stage='timstof_cpu_blind', device='CPU'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('union-gpu', 'timstof-blind', 'timstof-cpu-blind', 'timstof-grade', 'cross-blind', 'cross-grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--pin')
    cli.add_argument('--version', type=int, default=1)
    args = cli.parse_args()
    if args.role == 'union-gpu':
        res = build_union_gpu(args.out)
    elif args.role == 'timstof-blind':
        res = build_timstof_blind(args.out, args.pin, union_version=args.version)
    elif args.role == 'timstof-cpu-blind':
        res = build_timstof_cpu_blind(args.out)
    elif args.role == 'timstof-grade':
        res = build_timstof_grade(args.out, args.pin, blind_version=args.version)
    elif args.role == 'cross-blind':
        res = build_cross_blind(args.out)
    else:
        res = build_cross_grade(args.out, args.pin, blind_version=args.version)
    print(json.dumps(res, allow_nan=False))
