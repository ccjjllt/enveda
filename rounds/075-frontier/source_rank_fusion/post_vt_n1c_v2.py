"""Post-VT N-1c v2: Clean Biosynthetic Molecular Network Propagation (Task B2).

Implements the mathematically derived (Codex ultra) second-stage post-terminal molecular network:
1. Loads the exact 45 one-step natural-product biosynthetic reactions from casmi26 derive.py
   (34 unique used_da mass deltas + exact heavy-atom formula differences Delta_F, including
   carboxyl_CH3 corrected to O:+2, H:-2).
2. Filters synthetic non-NP anchors (excluding enveda-180 non-NP structures via pool_meta/train
   or requiring natural-product pool membership / strong library confirmation) and weights each
   frozen post-terminal anchor b by reliability w_b.
3. Constructs GNPS modified-cosine edges (matched peaks >= 6) weighted by biosynthetic mass
   difference plausibility:
       g_{ib} = 1{s_{ib} >= tau, n_{ib} >= 6} * s_{ib}^4 * exp(-(e*)^2 / (2 * sigma_{ib}^2))
   where e* is the residual to the closest of the 45 one-step biosynthetic mass deltas.
4. Prevents echo-chamber amplification and hub collapse via bidirectional degree normalization
   (Codex Sec 3b):
       B_{ib} = g_{ib} / max(1, sum_{b'} g_{ib'}, sum_{i'} g_{i'b}),
       N_{ij} = sum_b B_{ib} * w_b * T_{ibj},
   propagating one hop from frozen anchors only, with bounded log-odds update (0 <= lam <= ln 2)
   and candidate-level compatibility T_{ibj} combining centered Morgan Tanimoto similarity with
   exact 45-reaction one-step heavy-formula difference Delta_F verification.
5. Benchmarks on natural-product panels with real biosynthetic congeners (RIKEN619, Pluskal64,
   RIKEN80, MB110, NP60) plus synthetic control (E18096), comparing baseline, re-run original N-1c,
   N-1c v2 (Tanimoto, Biosyn-45 Delta_F, Lock-1, soft tau=0.50+45DeltaM), and a shuffled-edge
   negative control, with detached CPU grading and 4000-draw scaffold 95% CI.
"""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import exp355_terminal_physical as exp355_phys
import pluskal_v80_acquisition_archive as pluskal_acq
import pluskal_v80_vt_score_only as pluskal_vt
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = FRONTIER.parents[1] / 'data/references'

BLIND_SLUG = 'enveda-075-post-vt-n1c-v2-blind'
GRADE_SLUG = 'enveda-075-post-vt-n1c-v2-grade'
BLIND_SEAL = 'post_vt_n1c_v2_blind_seal.json'
BLIND_ORDERS = 'post_vt_n1c_v2_blind_orders.json'
GRADE_RESULT = 'post_vt_n1c_v2_grade.json'

ARMS = (
    'baseline',
    'orig_n1c_rerun',
    'n1c_v2_clean_tanimoto',
    'n1c_v2_biosyn45_edit',
    'n1c_v2_biosyn45_lock1',
    'n1c_v2_soft_tau050_biosyn45',
    'n1c_v2_biosyn45_lam125',
    'n1c_v2_shuffled_null',
)

POLICY = (
    'Evaluate Post-VT N-1c v2 clean biosynthetic molecular network propagation across frozen '
    'post-terminal panels (RIKEN619, RIKEN80, Pluskal64, MB110, NP60, and synthetic control E18096). '
    'Exclude non-NP synthetic anchors, weight GNPS modified-cosine edges by the 45 one-step '
    'biosynthetic mass deltas (derive.py) with Gaussian mass-residual decay, apply bidirectional '
    'degree normalization B_{ib} to prevent echo-chamber and hub amplification, and combine '
    'Morgan Tanimoto similarity with one-step heavy-atom formula compatibility Delta_F. Include a '
    'degree-matched shuffled-edge negative control and detached CPU grading with scaffold 95% CI.'
)


# ---------------------------------------------------------------------------
# Pure Python N-1c v2 engine (injected into Kaggle kernels via getsource)
# ---------------------------------------------------------------------------

def _find_mount(inputs_root, slug):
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
    raise FileNotFoundError(f'Mount not found: {slug}')


def _read_csv_lists(path):
    rows = {}
    with path.open(newline='') as fh:
        for r in csv.DictReader(fh):
            rows[str(r['molecule_id'])] = [s for s in r['smiles'].split(';') if s][:25]
    return rows


def _fast_keyer():
    from rdkit import Chem, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected RDKit 2026.03.3')
    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(64)
    taut.SetMaxTransforms(64)
    cache = {}

    def key(smi):
        if smi not in cache:
            try:
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    cache[smi] = None
                else:
                    heavy = tuple(sorted(Counter(a.GetSymbol() for a in m.GetAtoms() if a.GetSymbol() != 'H').items()))
                    Chem.RemoveStereochemistry(m)
                    ik = Chem.MolToInchiKey(taut.Canonicalize(m))[:14]
                    cache[smi] = (ik, heavy) if len(ik) == 14 else None
            except Exception:
                cache[smi] = None
        return cache[smi]
    return key


def _load_biosyn45(inputs_root):
    """Load all 45 one-step natural-product biosynthetic reactions (mass delta + heavy element diff)."""
    asset_dir = _find_mount(inputs_root, 'casmi26-attributed-v4g-reproduction-assets')
    derive_hits = sorted({p.resolve() for p in asset_dir.rglob('derive.py')})
    if not derive_hits:
        raise FileNotFoundError('derive.py not found in reproduction assets')
    derive_path = derive_hits[0]
    if str(derive_path.parents[1]) not in sys.path:
        sys.path.insert(0, str(derive_path.parents[1]))
    from casmi import derive
    corr = {'carboxyl_CH3': {'O': 2, 'H': -2}}
    known = set()
    rules = []
    for name, (smarts, elements) in derive._TRANSFORMS.items():
        sig = (smarts, tuple(sorted(elements.items())))
        if sig in known:
            continue
        known.add(sig)
        els = corr.get(name, elements)
        dm = float(derive._delta_mass(els))
        heavy_diff = tuple(sorted((k, int(v)) for k, v in els.items() if k != 'H' and int(v) != 0))
        rules.append((name, dm, heavy_diff))
    if len(rules) != 45:
        raise ValueError(f'Expected 45 biosynthetic rules, got {len(rules)}')
    # Deduplicate signed/unsigned mass deltas (direction allowed: +delta or -delta)
    # Also map signed heavy_diff -> set of expected signed mass deltas
    signed_deltas = sorted({round(dm, 6) for _, dm, _ in rules} | {round(-dm, 6) for _, dm, _ in rules})
    signed_heavy_diffs = set()
    for _, dm, hd in rules:
        signed_heavy_diffs.add((round(dm, 3), hd))
        neg_hd = tuple(sorted((k, -v) for k, v in hd))
        signed_heavy_diffs.add((round(-dm, 3), neg_hd))
    return rules, signed_deltas, signed_heavy_diffs


def _build_consensus_spectra(scans_by_mid):
    """Build binned sqrt-normalized consensus spectra per (molecule_id, adduct) for GNPS mod-cosine."""
    import numpy as np
    spectra = {}
    for mid, scans in scans_by_mid.items():
        by_ad = defaultdict(list)
        for s in scans:
            ad = str(s.get('adduct', '[M+H]+'))
            if ad not in ('[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+FA-H]-'):
                continue
            prec = float(s['prec'])
            if isfinite(prec) and prec > 10.0:
                by_ad[ad].append((np.asarray(s['mz'], float), np.asarray(s['it'], float), prec))
        for ad, grp in by_ad.items():
            prec = float(np.median([x[2] for x in grp]))
            ms, ws = [], []
            for m, w, _ in grp:
                if len(m) and len(m) == len(w):
                    mx = float(np.max(w)) if len(w) else 1.0
                    ms.append(m)
                    ws.append(w / max(mx, 1e-9))
            if not ms:
                continue
            m = np.concatenate(ms)
            w = np.concatenate(ws)
            keep = np.isfinite(m) & np.isfinite(w) & (w > 0) & (m < prec - 1.5)
            m, w = m[keep], w[keep]
            if len(m) < 4:
                continue
            bins, inv = np.unique(np.round(m, 2), return_inverse=True)
            top_w = np.zeros(len(bins), dtype=float)
            np.maximum.at(top_w, inv, w)
            sel = np.argsort(-top_w)[:120]
            b = bins[sel]
            amp = np.sqrt(top_w[sel])
            amp /= max(float(np.linalg.norm(amp)), 1e-12)
            o = np.argsort(b)
            spectra.setdefault(mid, {})[ad] = (b[o], amp[o], prec)
    return spectra


def _mod_cosine(left, right):
    import numpy as np
    am, aw, ap = left
    bm, bw, bp = right
    opts = []
    shift = ap - bp
    for i, mass in enumerate(am):
        for delta in (0.0, shift):
            lo = int(np.searchsorted(bm, mass - delta - 0.0101))
            hi = int(np.searchsorted(bm, mass - delta + 0.0101, side='right'))
            for j in range(lo, hi):
                opts.append((float(aw[i] * bw[j]), i, j))
    opts.sort(reverse=True)
    ua, ub = set(), set()
    tot, mat = 0.0, 0
    for w, i, j in opts:
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            tot += w
            mat += 1
    return tot, mat


def _build_spectral_edges(spectra, tau_min=0.45, min_matches=6):
    """Compute all same-adduct GNPS modified-cosine edges with cosine >= tau_min.
    Uses a fast lossless sparse upper-bound prefilter on fragment + neutral-loss bins for large panels."""
    import numpy as np
    from scipy import sparse

    all_mids = sorted(spectra)
    adducts = sorted({ad for d in spectra.values() for ad in d})
    best_edges = {}  # (a, b) -> (cos, matches, signed_dm, pmax, adduct)

    for ad in adducts:
        mids = [m for m in all_mids if ad in spectra[m]]
        n = len(mids)
        if n < 2:
            continue
        # Build fragment & neutral-loss sparse matrices for lossless prefiltering when n > 120
        if n > 120:
            rows_f, cols_f, vals_f = [], [], []
            rows_n, cols_n, vals_n = [], [], []
            rows_fb, cols_fb, vals_fb = [], [], []
            rows_nb, cols_nb, vals_nb = [], [], []
            max_bin = 100
            for idx, m in enumerate(mids):
                b, amp, prec = spectra[m][ad]
                fb = np.rint(b * 100).astype(np.int64)
                nb = np.rint(np.maximum(0.0, prec - b) * 100).astype(np.int64)
                max_bin = max(max_bin, int(fb.max(initial=0)), int(nb.max(initial=0)))
                rows_f.append(np.full(len(fb), idx)); cols_f.append(fb); vals_f.append(amp)
                rows_n.append(np.full(len(nb), idx)); cols_n.append(nb); vals_n.append(amp)
                for off in (-1, 0, 1):
                    rows_fb.append(np.full(len(fb), idx)); cols_fb.append(np.maximum(0, fb + off)); vals_fb.append(amp)
                for off in (-2, -1, 0, 1, 2):
                    rows_nb.append(np.full(len(nb), idx)); cols_nb.append(np.maximum(0, nb + off)); vals_nb.append(amp)
            width = max_bin + 5
            F0 = sparse.csr_matrix((np.concatenate(vals_f), (np.concatenate(rows_f), np.clip(np.concatenate(cols_f), 0, width - 1))), shape=(n, width))
            N0 = sparse.csr_matrix((np.concatenate(vals_n), (np.concatenate(rows_n), np.clip(np.concatenate(cols_n), 0, width - 1))), shape=(n, width))
            FB = sparse.csr_matrix((np.concatenate(vals_fb), (np.concatenate(rows_fb), np.clip(np.concatenate(cols_fb), 0, width - 1))), shape=(n, width))
            NB = sparse.csr_matrix((np.concatenate(vals_nb), (np.concatenate(rows_nb), np.clip(np.concatenate(cols_nb), 0, width - 1))), shape=(n, width))
            ub = (F0 @ FB.T + N0 @ NB.T).toarray()
            cand_pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if ub[i, j] >= tau_min - 1e-6]
        else:
            cand_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

        for i, j in cand_pairs:
            a, b = mids[i], mids[j]
            cos, mat = _mod_cosine(spectra[a][ad], spectra[b][ad])
            if mat >= min_matches and cos >= tau_min:
                pa, pb = spectra[a][ad][2], spectra[b][ad][2]
                key = (a, b)
                if key not in best_edges or cos > best_edges[key][0]:
                    # signed_dm = pa - pb (mass of a minus mass of b)
                    best_edges[key] = (cos, mat, pa - pb, max(pa, pb), ad)
    return best_edges


def _heavy_diff(h_cand, h_anchor):
    if not h_cand or not h_anchor:
        return None
    d = defaultdict(int)
    for k, v in h_cand:
        d[k] += v
    for k, v in h_anchor:
        d[k] -= v
    return tuple(sorted((k, v) for k, v in d.items() if v != 0))


def _orig_n1c_rerank(lists, edges, tau=0.60, lam=0.35):
    """Original Cell 17 test-test N-1c baseline (top-5 neighbor evidence, cos^4, z-score rerank)."""
    import numpy as np
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache = {}

    def fp(smi):
        if smi not in fp_cache:
            m = Chem.MolFromSmiles(smi)
            fp_cache[smi] = gen.GetFingerprint(m) if m is not None else None
        return fp_cache[smi]

    adj = defaultdict(list)
    for (a, b), (cos, mat, dm, pmax, _) in edges.items():
        if cos >= tau and mat >= 6:
            adj[a].append((b, cos))
            adj[b].append((a, cos))

    out = {}
    for mid, cands in lists.items():
        if not adj.get(mid) or len(cands) < 2:
            out[mid] = list(cands)
            continue
        scores = np.zeros(len(cands), dtype=float)
        for nb, cos in adj[mid]:
            top = lists.get(nb, [])[:5]
            if not top:
                continue
            rec = 1.0 / np.arange(1, len(top) + 1)
            rec /= rec.sum()
            w = cos ** 4
            nb_fps = [(fp(s), float(rw)) for s, rw in zip(top, rec)]
            for i, smi in enumerate(cands):
                cf = fp(smi)
                if cf is not None:
                    scores[i] += w * sum(rw * DataStructs.TanimotoSimilarity(cf, nf) for nf, rw in nb_fps if nf is not None)
        rk = -np.log(np.arange(1, len(cands) + 1))
        zr = (rk - rk.mean()) / (rk.std() + 1e-9)
        zn = (scores - scores.mean()) / (scores.std() + 1e-9)
        order = np.argsort(-(zr + lam * zn), kind='stable')
        out[mid] = [cands[int(i)] for i in order]
    return out


def _n1c_v2_rerank(
    lists, key_fn, edges, signed_deltas, signed_heavy_diffs,
    nat_keys, lib_max_by_mid, apex_by_mid,
    tau=0.60, lam=0.55, require_biosyn_dm=True, use_formula_edit=True,
    lock1=False, shuffle_seed=None,
):
    """Post-VT N-1c v2: Clean NP anchors + 45-reaction Delta_M + bidirectional B_{ib} + Delta_F."""
    import math
    import numpy as np
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache = {}

    def fp(smi):
        if smi not in fp_cache:
            m = Chem.MolFromSmiles(smi)
            fp_cache[smi] = gen.GetFingerprint(m) if m is not None else None
        return fp_cache[smi]

    # Step 1: Compute clean NP anchor weights w_b on frozen post-terminal Rank-1 predictions
    anchor_weight = {}
    anchor_info = {}
    for mid, sl in lists.items():
        if not sl:
            anchor_weight[mid] = 0.0
            continue
        k0 = key_fn(sl[0])
        if k0 is None:
            anchor_weight[mid] = 0.0
            continue
        ik0, heavy0 = k0
        in_nat = ik0 in nat_keys
        lm = float(lib_max_by_mid.get(mid, 0.0) or 0.0)
        ap = bool(apex_by_mid.get(mid, False))
        # Clean anchor gate: MUST be a natural product (in COCONUT/NP pool) OR strongly library/APEX confirmed
        # Exclude synthetic non-NP anchors (those neither in nat_keys nor strong NP library hits)
        if not in_nat and not (ap or lm >= 0.85):
            anchor_weight[mid] = 0.0
            continue
        # Reliability gamma_b in [0.55, 1.0]: higher for strong library / APEX / NP-pool confirmed anchors
        gamma = 0.65 if in_nat else 0.55
        if ap or lm >= 0.85:
            gamma = 0.98
        elif lm >= 0.70:
            gamma = max(gamma, 0.85)
        anchor_weight[mid] = gamma
        anchor_info[mid] = (sl[0], ik0, heavy0, fp(sl[0]))

    # Optional shuffled-edge null control: randomly permute molecule IDs on graph endpoints
    used_edges = edges
    if shuffle_seed is not None and edges:
        rng = np.random.default_rng(shuffle_seed)
        mids_all = sorted(lists)
        perm = rng.permutation(mids_all)
        mp = dict(zip(mids_all, perm))
        used_edges = {}
        for (a, b), val in edges.items():
            na, nb = mp[a], mp[b]
            if na != nb:
                used_edges[(na, nb)] = val

    # Step 2: Directed edge weights g_{i <- b} (recipient i receiving from clean anchor b)
    # Match |dm| against 45 one-step biosynthetic mass deltas (plus zero-delta isomers excluded from same-identity)
    raw_g = defaultdict(dict)  # recipient i -> {donor b: (g_ib, signed_dm_i_minus_b, matched_dm)}
    stats = Counter()
    for (a, b), (cos, mat, dm_ab, pmax, _) in used_edges.items():
        if cos < tau or mat < 6:
            continue
        sigma = max(0.005, 5e-6 * pmax)
        # Find closest biosynthetic delta to dm_ab = M_a - M_b
        # Also allow near-isomer (dm ~ 0) only when require_biosyn_dm is False or with reduced weight
        best_res = min((abs(dm_ab - d), d) for d in signed_deltas)
        err, d_star = best_res
        is_biosyn = (err <= 3.0 * sigma)
        is_iso = (abs(dm_ab) <= 3.0 * sigma)
        if require_biosyn_dm and not (is_biosyn or is_iso):
            continue
        if is_biosyn:
            dm_factor = math.exp(-0.5 * (err / sigma) ** 2)
            stats['edges_biosyn45'] += 1
        elif is_iso:
            dm_factor = 0.75 * math.exp(-0.5 * (dm_ab / sigma) ** 2)
            stats['edges_isomer'] += 1
        else:
            dm_factor = 0.35
            stats['edges_off_edit'] += 1
        g_val = (cos ** 2) * dm_factor

        # Add directed links i <- b if donor b has positive clean anchor weight
        if anchor_weight.get(b, 0.0) > 0:
            raw_g[a][b] = (g_val, dm_ab, d_star if is_biosyn else (0.0 if is_iso else None))
        if anchor_weight.get(a, 0.0) > 0:
            raw_g[b][a] = (g_val, -dm_ab, -d_star if is_biosyn else (0.0 if is_iso else None))

    # Step 3: Bidirectional degree normalization B_{ib} (Codex Sec 3b)
    # Caps sum_b B_{ib} <= 1 and sum_i B_{ib} <= 1 (strict anti-hub / anti-echo-chamber bound)
    # while letting strong 1-to-1 biosynthetic edges (cos >= 0.60) preserve unit log-odds scale.
    in_sum = {i: sum(v[0] for v in d.values()) for i, d in raw_g.items()}
    out_sum = defaultdict(float)
    for i, d in raw_g.items():
        for b, (g_val, _, _) in d.items():
            out_sum[b] += g_val

    # Step 4: One-hop propagation with bounded log-odds update (Codex Sec 3a-3b)
    out = {}
    for mid, cands in lists.items():
        if mid not in raw_g or len(cands) < 2:
            out[mid] = list(cands)
            continue
        # Protect strong library / APEX confirmed Rank-1 recipients from head disruption
        strong_recipient = bool(apex_by_mid.get(mid, False)) or float(lib_max_by_mid.get(mid, 0.0) or 0.0) >= 0.85
        n_scores = np.zeros(len(cands), dtype=float)
        cand_keys = [key_fn(s) for s in cands]
        cand_fps = [fp(s) for s in cands]

        for b, (g_val, dm_ib, d_star) in raw_g[mid].items():
            denom = max(0.35, in_sum.get(mid, 0.0), out_sum.get(b, 0.0))
            b_ib = min(1.0, g_val / denom)
            w_b = anchor_weight[b]
            _, ik_b, heavy_b, fp_b = anchor_info[b]
            if fp_b is None:
                continue
            raw_t = []
            for idx, (ck, cf) in enumerate(zip(cand_keys, cand_fps)):
                if ck is None or cf is None or ck[0] == ik_b:
                    raw_t.append(0.0)
                    continue
                sim = float(DataStructs.TanimotoSimilarity(cf, fp_b))
                if use_formula_edit and d_star is not None and abs(d_star) > 0.05:
                    hd = _heavy_diff(ck[1], heavy_b)
                    # Exact Codex Sec 3a: formula-compatible 1-step edit gets strong [0.55, 1.0],
                    # formula-incompatible candidates get 0.0!
                    if hd is not None and (round(d_star, 3), hd) in signed_heavy_diffs:
                        sim = 0.55 + 0.45 * sim
                        stats['formula_edit_matches'] += 1
                    else:
                        sim = 0.0
                raw_t.append(sim)
            # Standardize candidate compatibility within row with noise floor 0.15
            mu_t = sum(raw_t) / len(raw_t)
            var_t = sum((v - mu_t) ** 2 for v in raw_t) / len(raw_t)
            sd_t = var_t ** 0.5
            if sd_t > 1e-6:
                scale_t = max(sd_t, 0.15)
                for idx, val in enumerate(raw_t):
                    z_t = max(-1.5, min(1.5, (val - mu_t) / scale_t))
                    n_scores[idx] += b_ib * w_b * z_t

        # Bounded log-odds update: h'_ij = -log(r_ij) + lam * clip(N_ij, -1.5, 1.5)
        h_new = []
        for idx in range(len(cands)):
            r = idx + 1
            n_val = max(-1.5, min(1.5, float(n_scores[idx])))
            h_new.append((-math.log(float(r)) + lam * n_val, -idx))
        order = sorted(range(len(cands)), key=lambda i: (-h_new[i][0], i))
        if lock1 or strong_recipient:
            # Keep original rank 1 locked; reorder ranks 2..25
            order = [0] + [i for i in order if i != 0]
        new_sl = [cands[i] for i in order]
        out[mid] = new_sl
        if new_sl != cands:
            stats['changed_lists'] += 1
            if new_sl[:1] != cands[:1]:
                stats['top1_changed'] += 1
    stats['clean_anchors'] = sum(1 for v in anchor_weight.values() if v > 0)
    stats['excluded_anchors'] = sum(1 for v in anchor_weight.values() if v <= 0)
    stats['recipients_with_edges'] = len(raw_g)
    return out, dict(stats)


def run_blind():
    import time
    import pandas as pd
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()

    key_fn = identity_function()
    rules, signed_deltas, signed_heavy_diffs = _load_biosyn45(inputs)

    # Load COCONUT / NP natural-product pool keys from pool_meta.parquet
    asset_dir = _find_mount(inputs, 'casmi26-attributed-v4g-reproduction-assets')
    pm_path = sorted({p.resolve() for p in asset_dir.rglob('pool_meta.parquet')})[0]
    pm = pd.read_parquet(pm_path, columns=['key', 'src'])
    nat_keys = set(pm.loc[pm['src'] >= 2, 'key'].dropna().astype(str))

    def load_df_scans(parquet_path):
        df = pd.read_parquet(parquet_path)
        out_sc = defaultdict(list)
        for r in df.itertuples(index=False):
            out_sc[str(r.molecule_id)].append(dict(
                mz=list(map(float, r.ms2_mzs)),
                it=list(map(float, r.ms2_normalized_intensities)),
                prec=float(r.precursor_mz),
                adduct=str(r.adduct),
            ))
        return out_sc

    def load_archive_meta(pdir, slates):
        lib_m, apex_m = {}, {}
        if (pdir / 'frozen_candidate_evidence.parquet').is_file():
            ev = pd.read_parquet(pdir / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
            lib_m = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items() if isfinite(float(v))}
        if (pdir / 'pc_guard_blind_actions.json').is_file():
            act = json.loads((pdir / 'pc_guard_blind_actions.json').read_bytes())
            for m, d in act.items():
                if d.get('library_max') is not None and isfinite(float(d['library_max'])):
                    lib_m[str(m)] = max(lib_m.get(str(m), 0.0), float(d['library_max']))
                if d.get('apex_promotion') is True:
                    apex_m[str(m)] = True
        return lib_m, apex_m

    panel_loaders = []
    # 1) RIKEN619 (619 real plant NPs, rich biosynthetic network!)
    r619_rdir = _find_mount(inputs, 'enveda-075-riken-fp-uniq-rank')
    r619_fdir = _find_mount(inputs, 'enveda-075-riken-fp-uniq-freeze')
    r619_lists = {str(m): sl[:25] for m, sl in json.loads((r619_rdir / 'riken_fp_uniq_predictions.json').read_bytes())['stock'].items()}
    r619_scans = load_df_scans(r619_fdir / 'riken_fp_uniq_queries.parquet')
    panel_loaders.append(('riken619', r619_lists, r619_scans, {}, {}))

    # 2) RIKEN80
    r80_dir = _find_mount(inputs, 'enveda-075-riken-pc-guard-v80-archive')
    r80_bdir = _find_mount(inputs, 'enveda-075-riken-pc-guard-acquisition-bridge')
    r80_lists = _read_csv_lists(r80_dir / 'koushik_stock.csv')
    r80_lib, r80_ap = load_archive_meta(r80_dir, r80_lists)
    panel_loaders.append(('riken80', r80_lists, load_df_scans(r80_bdir / 'test.parquet'), r80_lib, r80_ap))

    # 3) Pluskal64
    p64_dir = _find_mount(inputs, 'enveda-075-pluskal-v80-source-held')
    p64_bdir = _find_mount(inputs, 'enveda-075-pluskal-v80-acquisition-bridge')
    p64_lists = _read_csv_lists(p64_dir / 'koushik_stock.csv')
    p64_lib, p64_ap = load_archive_meta(p64_dir, p64_lists)
    panel_loaders.append(('pluskal64', p64_lists, load_df_scans(p64_bdir / 'test.parquet'), p64_lib, p64_ap))

    # 4) MB110
    mb_dir = _find_mount(inputs, 'enveda-075-0511-mb110-native-top5')
    mb_lists = _read_csv_lists(mb_dir / 'koushik_stock.csv')
    mb_lib, mb_ap = load_archive_meta(mb_dir, mb_lists)
    mb_scans = {str(r['mid']): r['spectra'] for r in json.loads((mb_dir / 'ice_work/ice_in.json').read_bytes())}
    panel_loaders.append(('mb110', mb_lists, mb_scans, mb_lib, mb_ap))

    # 5) NP60
    np_dir = _find_mount(inputs, 'enveda-075-0511-np60-native-top5')
    np_lists = _read_csv_lists(np_dir / 'submission.csv')
    np_lib, np_ap = load_archive_meta(np_dir, np_lists)
    np_scans = {str(r['mid']): r['spectra'] for r in json.loads((np_dir / 'ice_work/ice_in.json').read_bytes())}
    panel_loaders.append(('np60', np_lists, np_scans, np_lib, np_ap))

    # 6) E18096 (synthetic control!)
    e96_dir = _find_mount(inputs, 'enveda-075-e18096-v80-source-held')
    e96_bdir = _find_mount(inputs, 'enveda-075-e18096-v80-acquisition-bridge')
    e96_lists = _read_csv_lists(e96_dir / 'koushik_stock.csv')
    e96_lib, e96_ap = load_archive_meta(e96_dir, e96_lists)
    panel_loaders.append(('e18096', e96_lists, load_df_scans(e96_bdir / 'test.parquet'), e96_lib, e96_ap))

    frozen_orders = {}
    panel_diags = {}
    for pname, slates, scans, lib_m, apex_m in panel_loaders:
        specs = _build_consensus_spectra(scans)
        edges = _build_spectral_edges(specs, tau_min=0.45, min_matches=6)
        n_edges_06 = sum(1 for v in edges.values() if v[0] >= 0.60)
        n_edges_05 = sum(1 for v in edges.values() if v[0] >= 0.50)

        orig_out = _orig_n1c_rerank(slates, edges, tau=0.60, lam=0.35)
        v2_tan, st_tan = _n1c_v2_rerank(
            slates, key_fn, edges, signed_deltas, signed_heavy_diffs, nat_keys, lib_m, apex_m,
            tau=0.60, lam=0.693, require_biosyn_dm=False, use_formula_edit=False, lock1=False,
        )
        v2_bio, st_bio = _n1c_v2_rerank(
            slates, key_fn, edges, signed_deltas, signed_heavy_diffs, nat_keys, lib_m, apex_m,
            tau=0.60, lam=0.693, require_biosyn_dm=True, use_formula_edit=True, lock1=False,
        )
        v2_lk1, st_lk1 = _n1c_v2_rerank(
            slates, key_fn, edges, signed_deltas, signed_heavy_diffs, nat_keys, lib_m, apex_m,
            tau=0.60, lam=0.693, require_biosyn_dm=True, use_formula_edit=True, lock1=True,
        )
        v2_s50, st_s50 = _n1c_v2_rerank(
            slates, key_fn, edges, signed_deltas, signed_heavy_diffs, nat_keys, lib_m, apex_m,
            tau=0.50, lam=0.693, require_biosyn_dm=True, use_formula_edit=True, lock1=False,
        )
        v2_l125, st_l125 = _n1c_v2_rerank(
            slates, key_fn, edges, signed_deltas, signed_heavy_diffs, nat_keys, lib_m, apex_m,
            tau=0.50, lam=1.25, require_biosyn_dm=True, use_formula_edit=True, lock1=True,
        )
        v2_shf, st_shf = _n1c_v2_rerank(
            slates, key_fn, edges, signed_deltas, signed_heavy_diffs, nat_keys, lib_m, apex_m,
            tau=0.50, lam=0.693, require_biosyn_dm=True, use_formula_edit=True, lock1=False,
            shuffle_seed=20261201,
        )

        arm_lists = dict(
            baseline=slates,
            orig_n1c_rerun=orig_out,
            n1c_v2_clean_tanimoto=v2_tan,
            n1c_v2_biosyn45_edit=v2_bio,
            n1c_v2_biosyn45_lock1=v2_lk1,
            n1c_v2_soft_tau050_biosyn45=v2_s50,
            n1c_v2_biosyn45_lam125=v2_l125,
            n1c_v2_shuffled_null=v2_shf,
        )
        orders = {}
        for m in sorted(slates):
            orders[m] = {
                arm: [sha256(json.dumps(k).encode()).hexdigest() if (k := key_fn(s)) is not None else ''
                      for s in arm_lists[arm][m]]
                for arm in ARMS
            }
        frozen_orders[pname] = orders
        panel_diags[pname] = dict(
            cases=len(slates),
            molecules_with_spectra=len(specs),
            edges_tau060=n_edges_06,
            edges_tau050=n_edges_05,
            orig_n1c_changed=sum(orig_out[m] != slates[m] for m in slates),
            orig_n1c_top1_changed=sum(orig_out[m][:1] != slates[m][:1] for m in slates),
            arm_stats=dict(
                n1c_v2_clean_tanimoto=st_tan,
                n1c_v2_biosyn45_edit=st_bio,
                n1c_v2_biosyn45_lock1=st_lk1,
                n1c_v2_soft_tau050_biosyn45=st_s50,
                n1c_v2_biosyn45_lam125=st_l125,
                n1c_v2_shuffled_null=st_shf,
            ),
        )
        print(f'[n1c-v2] {pname}: edges06={n_edges_06}, edges05={n_edges_05}, elapsed={time.time()-t0:.1f}s', flush=True)

    orders_sha = write_json(out / BLIND_ORDERS, frozen_orders)
    seal = dict(
        status='sealed',
        policy=POLICY,
        biosyn45_rules=len(rules),
        unique_signed_deltas=len(signed_deltas),
        arms=list(ARMS),
        panels=panel_diags,
        orders_sha256=orders_sha,
        labels_mounted=False,
        competition_submission=False,
        elapsed_s=round(time.time() - t0, 1),
    )
    seal_sha = write_json(out / BLIND_SEAL, seal)
    print(json.dumps(dict(seal_sha256=seal_sha, **seal)), flush=True)


def run_grade(blind_pin, pluskal_cfg):
    import pyarrow.parquet as pq
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    key_fn = identity_function()

    bdir = _find_mount(inputs, BLIND_SLUG)
    bseal = json.loads(checked(bdir / BLIND_SEAL, blind_pin).read_bytes())
    borders = json.loads(checked(bdir / BLIND_ORDERS, bseal['orders_sha256']).read_bytes())

    def truth_from_prior(orders_dict, rows_csv, rank_col):
        tmap = {}
        with rows_csv.open(newline='') as fh:
            for r in csv.DictReader(fh):
                m = str(r['molecule_id'])
                if m not in orders_dict:
                    continue
                rk = int(r[rank_col])
                dig = orders_dict[m]['baseline'][rk - 1] if 0 < rk <= len(orders_dict[m]['baseline']) else None
                tmap[m] = dict(digest=dig, scaffold=r.get('scaffold') or m)
        return tmap

    r619_truth = truth_from_prior(borders['riken619'], _find_mount(inputs, 'enveda-075-riken-fp-uniq-grade') / 'riken_fp_uniq_rows.csv', 'stock')
    r80_truth = truth_from_prior(borders['riken80'], _find_mount(inputs, 'enveda-075-riken-pc-guard-blind-score') / 'pc_guard_blind_score_rows.csv', 'stock')
    np60_truth = truth_from_prior(borders['np60'], _find_mount(inputs, 'enveda-075-np60-uniq-cascade-score') / 'uniq_cascade_rows.csv', 'stock')
    e96_truth = truth_from_prior(borders['e18096'], _find_mount(inputs, 'enveda-075-e18096-v80-native-stage-score') / 'e18096_v80_native_stage_ranks.csv', 'terminal')

    p64_labels = partition_labels(inputs, pluskal_cfg['label_ref'], pluskal_cfg['label_pin'], pluskal_cfg['roster_pin'])
    p64_truth = {
        row['molecule_id']: dict(
            digest=sha256(json.dumps(k).encode()).hexdigest() if (k := key_fn(row['truth_smiles'])) else None,
            scaffold=row['scaffold_component'] or row['molecule_id'],
        )
        for row in p64_labels
    }
    mb_dir = _find_mount(inputs, 'enveda-075b-external-massbank-202611')
    mb_truth = {}
    for row in pq.read_table(mb_dir / 'labels.parquet').to_pylist():
        m = str(row['molecule_id'])
        if m in borders['mb110']:
            smi = row.get('truth_smiles') or row.get('smiles') or row.get('normalized_smiles')
            k = key_fn(smi)
            mb_truth[m] = dict(
                digest=sha256(json.dumps(k).encode()).hexdigest() if k else None,
                scaffold=str(row.get('scaffold') or m),
            )

    def grade_panel(pname, truth_map):
        orders = borders[pname]
        rows = []
        for m, digs in sorted(orders.items()):
            t = truth_map[m]
            td = t['digest']
            rec = dict(molecule_id=m, scaffold=t['scaffold'])
            for arm in ARMS:
                rec[arm] = next((r for r, d in enumerate(digs[arm], 1) if td and d == td), 0)
            rows.append(rec)
        # Subset where any network arm changed order
        changed_rows = [r for r in rows if any(r[a] != r['baseline'] for a in ARMS if a != 'baseline')]
        cohorts = {'all': rows}
        if changed_rows:
            cohorts['network_active_truth_moved'] = changed_rows
        metrics = {}
        for cname, subset in cohorts.items():
            metrics[cname] = {}
            for base in ('baseline', 'orig_n1c_rerun', 'n1c_v2_shuffled_null'):
                for arm in ARMS:
                    res = summary(subset, arm, base)
                    for k, v in res['cutoffs'].items():
                        v['gained'] = len(v['gained'])
                        v['lost'] = len(v['lost'])
                    metrics[cname][f'{arm}_vs_{base}'] = res
        return dict(cases=len(rows), metrics=metrics)

    report = dict(
        status='scored',
        policy=POLICY,
        blind_sha256=blind_pin,
        blind_diags=bseal['panels'],
        panels=dict(
            riken619=grade_panel('riken619', r619_truth),
            riken80=grade_panel('riken80', r80_truth),
            pluskal64=grade_panel('pluskal64', p64_truth),
            mb110=grade_panel('mb110', mb_truth),
            np60=grade_panel('np60', np60_truth),
            e18096=grade_panel('e18096', e96_truth),
        ),
        labels_exported=False,
        competition_submission=False,
    )
    res_sha = write_json(out / GRADE_RESULT, report)
    print(json.dumps(dict(result_sha256=res_sha, **report)), flush=True)


def build_blind(out_dir, owner='jiyujia'):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    const = dict(BLIND_SEAL=BLIND_SEAL, BLIND_ORDERS=BLIND_ORDERS, POLICY=POLICY, ARMS=ARMS)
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
            _find_mount, _read_csv_lists, _load_biosyn45,
            _build_consensus_spectra, _mod_cosine, _build_spectral_edges,
            _heavy_diff, _orig_n1c_rerank, _n1c_v2_rerank, run_blind,
        )),
    ]
    runtime = '\n\n'.join((*code, '\n'.join(f'{k}={v!r}' for k, v in const.items()), 'run_blind()')) + '\n'
    compile(runtime, BLIND_SLUG, 'exec')
    meta = dict(
        id=f'{owner}/{BLIND_SLUG}', title=BLIND_SLUG, code_file='run.py',
        language='python', kernel_type='script', is_private=True,
        enable_gpu=False, enable_internet=False, competition_sources=[],
        kernel_sources=[
            'jiyujia/enveda-075-riken-fp-uniq-rank/1',
            'jiyujia/enveda-075-riken-fp-uniq-freeze/1',
            'jiyujia/enveda-075-riken-pc-guard-v80-archive/1',
            'jiyujia/enveda-075-riken-pc-guard-acquisition-bridge/2',
            'qingyu1232/enveda-075-pluskal-v80-source-held/1',
            'jiyujia/enveda-075-pluskal-v80-acquisition-bridge/2',
            'ccjjllt/enveda-075-0511-mb110-native-top5/1',
            'jiyujia/enveda-075-0511-np60-native-top5/1',
            'ccjjllt/enveda-075-e18096-v80-source-held/1',
            'jiyujia/enveda-075-e18096-v80-acquisition-bridge/1',
        ],
        dataset_sources=[
            common['WHEEL'] + '/1',
            'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9',
        ],
        docker_image=common['IMAGE'],
    )
    return write_package(out_dir, meta, runtime.encode(), dict(stage='blind', device='CPU'))


def build_grade(out_dir, blind_pin, owner='jiyujia', blind_version=1):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    _, p64_ctrl = pluskal_vt.verified_inputs()
    p64_cfg = dict(
        label_ref=pluskal_vt.LABEL_REF,
        label_pin=p64_ctrl['labels_pin'],
        roster_pin=p64_ctrl['pins']['roster_pin'],
    )
    const = dict(
        BLIND_SLUG=BLIND_SLUG, BLIND_SEAL=BLIND_SEAL, BLIND_ORDERS=BLIND_ORDERS,
        GRADE_RESULT=GRADE_RESULT, POLICY=POLICY, ARMS=ARMS,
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
        *map(getsource, (_find_mount, run_grade)),
    ]
    runtime = '\n\n'.join((
        *code,
        '\n'.join(f'{k}={v!r}' for k, v in const.items()),
        f'run_grade({blind_pin!r}, {p64_cfg!r})',
    )) + '\n'
    compile(runtime, GRADE_SLUG, 'exec')
    meta = dict(
        id=f'{owner}/{GRADE_SLUG}', title=GRADE_SLUG, code_file='run.py',
        language='python', kernel_type='script', is_private=True,
        enable_gpu=False, enable_internet=False, competition_sources=[],
        kernel_sources=[
            f'{owner}/{BLIND_SLUG}/{blind_version}',
            'jiyujia/enveda-075-riken-fp-uniq-grade/1',
            'jiyujia/enveda-075-riken-pc-guard-blind-score/1',
            'jiyujia/enveda-075-np60-uniq-cascade-score/1',
            'jiyujia/enveda-075-e18096-v80-native-stage-score/1',
            pluskal_vt.LABEL_REF,
            'jiyujia/enveda-075b-external-massbank-202611/1',
        ],
        dataset_sources=[common['WHEEL'] + '/1'],
        docker_image=common['IMAGE'],
    )
    return write_package(out_dir, meta, runtime.encode(), dict(stage='grade', device='CPU'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('blind', 'grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--pin')
    cli.add_argument('--version', type=int, default=1)
    args = cli.parse_args()
    res = build_blind(args.out) if args.role == 'blind' else build_grade(args.out, args.pin, blind_version=args.version)
    print(json.dumps(res, allow_nan=False))
