"""Post-Terminal UNIQ-Opt: Expected-MRR@25 Maximizing Global Uniqueness Assignment (Task B3).

Implements the mathematically derived (Codex ultra) post-terminal uniqueness inference:
1. Unifies candidate identities by competition normalization (InChIKey14, heavy composition).
2. Builds label-free calibrated row potentials a_{ij} = p^(0)_{ij} and outside-slate mass a_{i0}.
3. Solves marginal ownership probabilities q_{ij} = P(Z_{ij}=1 | D, Unique) under
   sum_j Z_{ij} + Z_{i0} = 1 and sum_i Z_{ij} <= 1 via three solvers:
   - Exact component-wise partial-matching partition function (closed-form for 1 shared key /
     2 rows, bitmask DP for 2..16 shared keys, exact private-key contraction b_i = a_{i0} + sum private)
   - Log-domain rectangular Sinkhorn (tau=1.0) with explicit OUT column and unassigned-structure row
   - Bethe variational belief propagation (exact on trees, damped message passing on cycles)
4. Applies Rearrangement-Inequality optimal ordering (descending q_{ij}) with and without the
   Bayes-risk lower-bound anti-false-demotion safety guard (L_b > U_a, i.e., q_b / q_a > exp(2*eps)
   for Rank-1 demotions and strict discounted lower-bound gain > 0 for Rank 2..25 sinking).
5. Benchmarks across RIKEN619 (619 mols, 14 R1 conflict groups), NP60 (60 mols, known original
   UNIQ delta_fp=0.0 false demotion + dense Top-5 overlaps), E18096, RIKEN80, Pluskal64, MB110,
   and a 410-molecule pooled batch simulating hidden-test density, with detached CPU grading.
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

BLIND_SLUG = 'enveda-075-post-vt-uniq-opt-blind'
GRADE_SLUG = 'enveda-075-post-vt-uniq-opt-grade'
BLIND_SEAL = 'post_vt_uniq_opt_blind_seal.json'
BLIND_ORDERS = 'post_vt_uniq_opt_blind_orders.json'
GRADE_RESULT = 'post_vt_uniq_opt_grade.json'

ARMS = (
    'baseline',
    'orig_uniq_rerun',
    'uniq_opt_exact_raw',
    'uniq_opt_exact_guarded',
    'uniq_opt_exact_strict',
    'uniq_opt_sinkhorn_guarded',
    'uniq_opt_bethe_guarded',
)

POLICY = (
    'Evaluate pure, unconfounded Post-Terminal UNIQ-Opt on frozen blind rankings without fitting on '
    'test labels. Singletons (molecules in no cross-row conflict component) are never modified, and '
    'local row priors p^(0)_{ij} are strictly monotone with baseline rank so every change arises '
    'solely from batch-uniqueness marginal inference (q_{ij} vs p^(0)_{ij}). Compare baseline '
    'stock/pre-UNIQ orders, re-run original UNIQ (greedy pairwise swap with delta_fp=0.0), Exact '
    'Partial-Matching Partition-Function DP (raw, guarded eps=0.20, strict eps=0.35), Rectangular '
    'Log-Domain Sinkhorn (tau=1.0), and Bethe BP across RIKEN619, NP60 (pre-UNIQ & post-terminal), '
    'E18096, RIKEN80, Pluskal64, MB110, and the 410-molecule pooled batch using official RDKit '
    '2026.03.3 metric identity normalization, with detached CPU grading and 4000-draw scaffold 95% CI.'
)


# ---------------------------------------------------------------------------
# Pure Python UNIQ-Opt solvers & guards (injected into Kaggle kernels)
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


def _fast_ik14_fn():
    """Fast canonical InChIKey14 + heavy-formula keyer using RDKit 2026.03.3 (bounded tautomers)."""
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
                    cm = taut.Canonicalize(m)
                    ik = Chem.MolToInchiKey(cm)[:14]
                    cache[smi] = (ik, heavy) if len(ik) == 14 else None
            except Exception:
                cache[smi] = None
        return cache[smi]
    return key


def _build_row_potentials(lists, keys_by_mid, fp_gaps=None, lib_cos=None, phys_scores=None):
    """Build unconfounded, strictly rank-monotone calibrated row potentials a_{ij}=p^(0)_{ij} & a_{i0}.

    Crucially, local potentials preserve the exact baseline order (a_{i,1} > a_{i,2} > ... > a_{i,K})
    so that in the absence of cross-row uniqueness conflicts, NO molecule is ever reordered.
    Row-level confidence evidence (FPNet gap, library cosine) calibrates P(Y_i in slate) = rho_i
    and P(Y_i = Rank 1 | Y_i in slate) = p_head_i for resolving cross-molecule ownership conflicts.
    """
    import math
    fp_gaps = fp_gaps or {}
    lib_cos = lib_cos or {}

    potentials = {}  # mid -> (a_i0, {key: a_ij})
    for mid, sl in lists.items():
        ks = keys_by_mid[mid]
        ordered_keys = []
        seen = set()
        for idx, k in enumerate(ks):
            if k is None or k in seen:
                continue
            seen.add(k)
            ordered_keys.append((idx + 1, k))
        if not ordered_keys:
            potentials[mid] = (1.0, {})
            continue

        head_key = ordered_keys[0][1]
        head_fp = fp_gaps.get((mid, head_key))
        head_lib = lib_cos.get((mid, head_key))

        # 1) Calibrate in-slate recall probability rho_i in [0.40, 0.96]
        logit_rho = 1.25  # base rho ~ 0.78 (matches ~75-85% Top-25 panel recall)
        if head_fp is not None and isfinite(float(head_fp)):
            logit_rho += 0.65 * max(-2.5, min(2.5, float(head_fp)))
        if head_lib is not None and isfinite(float(head_lib)):
            logit_rho += 4.0 * max(0.0, float(head_lib) - 0.55)
        rho = 1.0 / (1.0 + math.exp(-max(-4.5, min(4.5, logit_rho))))
        rho = max(0.40, min(0.96, rho))

        if len(ordered_keys) == 1:
            potentials[mid] = (1.0 - rho, {head_key: rho})
            continue

        # 2) Calibrate conditional Rank-1 probability p_head = P(Y_i = r1 | Y_i in slate)
        # Base ~0.70 (matches empirical Top-1 / Top-25 conditional accuracy on clean panels).
        # Strong FPNet gap or library cosine pushes p_head toward 0.96; weak/negative gap pulls toward 0.45.
        logit_h1 = 0.85
        if head_fp is not None and isfinite(float(head_fp)):
            logit_h1 += 1.65 * max(-2.5, min(2.5, float(head_fp)))
        if head_lib is not None and isfinite(float(head_lib)):
            logit_h1 += 5.5 * max(0.0, float(head_lib) - 0.55)
        p_head = 1.0 / (1.0 + math.exp(-max(-4.5, min(4.5, logit_h1))))
        p_head = max(0.35, min(0.97, p_head))

        # 3) Strictly monotone decreasing Zipf tail weights for ranks 2..K (alpha=2.0)
        # Ensure a_{i,1} > a_{i,2} strictly holds for every row!
        tail = ordered_keys[1:]
        raw_tail = [float(r) ** (-2.0) for r, _ in tail]
        t_sum = sum(raw_tail) or 1.0
        # Guarantee p_head > (1 - p_head) * raw_tail[0] / t_sum
        min_head = (raw_tail[0] / t_sum) / (1.0 + raw_tail[0] / t_sum) + 0.02
        p_head = max(p_head, min_head)

        a_row = {head_key: rho * p_head}
        rem = rho * (1.0 - p_head)
        for (_, k), w in zip(tail, raw_tail):
            a_row[k] = rem * (w / t_sum)
        potentials[mid] = (1.0 - rho, a_row)
    return potentials


def _connected_components(potentials):
    """Partition molecules into connected components sharing >=1 candidate key."""
    key_to_mids = defaultdict(list)
    for mid, (_, a_row) in potentials.items():
        for k in a_row:
            key_to_mids[k].append(mid)
    shared_keys = {k for k, ms in key_to_mids.items() if len(ms) > 1}
    adj = defaultdict(set)
    for k in shared_keys:
        ms = key_to_mids[k]
        for a in ms:
            for b in ms:
                if a != b:
                    adj[a].add(b)
    visited = set()
    comps = []
    for mid in sorted(potentials):
        if mid in visited:
            continue
        if mid not in adj:
            visited.add(mid)
            comps.append(([mid], []))
            continue
        stack = [mid]
        comp_mids = []
        comp_keys = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp_mids.append(cur)
            for k in potentials[cur][1]:
                if k in shared_keys:
                    comp_keys.add(k)
            for nb in adj[cur]:
                if nb not in visited:
                    stack.append(nb)
        comps.append((sorted(comp_mids), sorted(comp_keys)))
    return comps


def _solve_bethe_component(mids, shared_keys, potentials, max_iter=80, tol=1e-9):
    """Bethe variational belief propagation for partial matching marginals (Codex Sec 1b)."""
    # Contract private keys into b_i = a_{i0} + sum_{private} a_{ij}
    s_set = set(shared_keys)
    b_i = {}
    lam = {}  # (mid, k) -> a_{ij} / b_i
    m_nbs = defaultdict(list)
    k_nbs = defaultdict(list)
    for mid in mids:
        a0, a_row = potentials[mid]
        priv = sum(v for k, v in a_row.items() if k not in s_set)
        bi = max(1e-12, a0 + priv)
        b_i[mid] = bi
        for k, v in a_row.items():
            if k in s_set and v > 0:
                lam[(mid, k)] = v / bi
                m_nbs[mid].append(k)
                k_nbs[k].append(mid)

    # Messages x_{m->k} and x_{k->m} initialized to 0.5
    x_mk = {(m, k): 0.5 for m, k in lam}
    x_km = {(k, m): 0.5 for m, k in lam}
    damp = 0.5
    for _ in range(max_iter):
        diff = 0.0
        new_mk = {}
        for m in mids:
            nbs = m_nbs[m]
            terms = [lam[(m, k)] * x_km[(k, m)] for k in nbs]
            tot = sum(terms)
            for k, t in zip(nbs, terms):
                val = 1.0 / (1.0 + max(0.0, tot - t))
                upd = damp * val + (1.0 - damp) * x_mk[(m, k)]
                diff = max(diff, abs(upd - x_mk[(m, k)]))
                new_mk[(m, k)] = upd
        x_mk = new_mk
        new_km = {}
        for k in shared_keys:
            nbs = k_nbs[k]
            terms = [lam[(m, k)] * x_mk[(m, k)] for m in nbs]
            tot = sum(terms)
            for m, t in zip(nbs, terms):
                val = 1.0 / (1.0 + max(0.0, tot - t))
                upd = damp * val + (1.0 - damp) * x_km[(k, m)]
                diff = max(diff, abs(upd - x_km[(k, m)]))
                new_km[(k, m)] = upd
        x_km = new_km
        if diff < tol:
            break

    q_out = {}
    for m in mids:
        a0, a_row = potentials[m]
        q_shared = {}
        for k in m_nbs[m]:
            odds = lam[(m, k)] * x_mk[(m, k)] * x_km[(k, m)]
            q_shared[k] = odds / (1.0 + odds)
        rem = max(0.0, 1.0 - sum(q_shared.values()))
        bi = b_i[m]
        q_row = dict(q_shared)
        for k, v in a_row.items():
            if k not in s_set:
                q_row[k] = rem * (v / bi)
        q_out[m] = q_row
    return q_out


def _solve_exact_component(mids, shared_keys, potentials):
    """Exact partial-matching marginal solver (Codex Sec 1b): closed-form + bitmask DP + Bethe fallback."""
    if not shared_keys or len(mids) <= 1:
        return {m: dict(potentials[m][1]) for m in mids}, 'singleton'

    s_set = set(shared_keys)
    # 1) Special closed-form: exactly 1 shared key j* across m rows
    if len(shared_keys) == 1:
        js = shared_keys[0]
        t_vals = {}
        b_vals = {}
        for m in mids:
            a0, a_row = potentials[m]
            p_m = a_row.get(js, 0.0)
            bm = max(1e-12, 1.0 - p_m)
            b_vals[m] = bm
            t_vals[m] = p_m / bm
        denom = 1.0 + sum(t_vals.values())
        q_out = {}
        for m in mids:
            _, a_row = potentials[m]
            q_js = t_vals[m] / denom
            rem = 1.0 - q_js
            bm = b_vals[m]
            q_row = {}
            for k, v in a_row.items():
                q_row[k] = q_js if k == js else rem * (v / bm)
            q_out[m] = q_row
        return q_out, 'closed_form_1key'

    # 2) Special closed-form: exactly 2 rows with arbitrary shared keys
    if len(mids) == 2:
        m1, m2 = mids
        _, a1 = potentials[m1]
        _, a2 = potentials[m2]
        d_val = 1.0 - sum(a1.get(k, 0.0) * a2.get(k, 0.0) for k in shared_keys)
        d_val = max(1e-12, d_val)
        q1 = {k: a1[k] * (1.0 - a2.get(k, 0.0)) / d_val for k in a1}
        q2 = {k: a2[k] * (1.0 - a1.get(k, 0.0)) / d_val for k in a2}
        return {m1: q1, m2: q2}, 'closed_form_2rows'

    # 3) Exact bitmask DP over shared keys (if n_shared <= 14)
    n_s = len(shared_keys)
    if n_s <= 14:
        k_idx = {k: i for i, k in enumerate(shared_keys)}
        m_cnt = len(mids)
        b_i = []
        edges = []
        for m in mids:
            a0, a_row = potentials[m]
            priv = sum(v for k, v in a_row.items() if k not in s_set)
            b_i.append(max(1e-12, a0 + priv))
            edges.append([(k_idx[k], v) for k, v in a_row.items() if k in s_set and v > 0])

        # Forward DP: pref[r][mask] = sum of weights over rows 0..r-1 using exactly bitmask `mask`
        pref = [{0: 1.0}]
        for r in range(m_cnt):
            cur = defaultdict(float)
            br = b_i[r]
            er = edges[r]
            for mask, w in pref[-1].items():
                cur[mask] += w * br
                for bit, ew in er:
                    if not (mask & (1 << bit)):
                        cur[mask | (1 << bit)] += w * ew
            pref.append(cur)

        # Backward DP: suff[r][mask] = sum of weights over rows r..m_cnt-1 given `mask` already occupied
        # Equivalently, suff_free[r][used_after] tracks keys used by rows r..m_cnt-1
        suff = [None] * (m_cnt + 1)
        suff[m_cnt] = {0: 1.0}
        for r in range(m_cnt - 1, -1, -1):
            cur = defaultdict(float)
            br = b_i[r]
            er = edges[r]
            for mask, w in suff[r + 1].items():
                cur[mask] += w * br
                for bit, ew in er:
                    if not (mask & (1 << bit)):
                        cur[mask | (1 << bit)] += w * ew
            suff[r] = cur

        # Compute exact Z and exact edge marginals by enumerating disjoint (mask_before, mask_after)
        # Note: sum_{mask} pref[m_cnt][mask] = Z
        z_total = sum(pref[m_cnt].values())
        if z_total <= 0:
            return _solve_bethe_component(mids, shared_keys, potentials), 'bethe_fallback'

        # Faster exact marginals via single-row exclusion (only O(m_cnt) passes over small DP when m_cnt <= 24)
        # Actually, for each row r, recompute DP skipping row r if n_s <= 12, or use pref & suff convolution
        # For sparse graphs, skipping row r is super fast and exact!
        if m_cnt <= 24:
            q_out = {}
            for skip in range(m_cnt):
                dp = {0: 1.0}
                for r in range(m_cnt):
                    if r == skip:
                        continue
                    nxt = defaultdict(float)
                    br = b_i[r]
                    er = edges[r]
                    for mask, w in dp.items():
                        nxt[mask] += w * br
                        for bit, ew in er:
                            if not (mask & (1 << bit)):
                                nxt[mask | (1 << bit)] += w * ew
                    dp = nxt
                m = mids[skip]
                _, a_row = potentials[m]
                q_shared = {}
                for bit, ew in edges[skip]:
                    z_excl = sum(w for mask, w in dp.items() if not (mask & (1 << bit)))
                    q_shared[shared_keys[bit]] = (ew * z_excl) / z_total
                rem = max(0.0, 1.0 - sum(q_shared.values()))
                bi = b_i[skip]
                q_row = dict(q_shared)
                for k, v in a_row.items():
                    if k not in s_set:
                        q_row[k] = rem * (v / bi)
                q_out[m] = q_row
            return q_out, 'exact_bitmask_dp'

    return _solve_bethe_component(mids, shared_keys, potentials), 'bethe_large_comp'


def _solve_sinkhorn_component(mids, shared_keys, potentials, tau=1.0, max_iter=300, tol=1e-8):
    """Log-domain rectangular Sinkhorn (Codex Sec 1b) with explicit OUT column & unassigned row."""
    import numpy as np
    if not shared_keys or len(mids) <= 1:
        return {m: dict(potentials[m][1]) for m in mids}

    s_set = set(shared_keys)
    m_cnt = len(mids)
    n_cnt = len(shared_keys)
    # Contract private keys into OUT slack column b_i so matrix is (m+1) x (n+1)
    b_i = np.zeros(m_cnt, dtype=float)
    B = np.zeros((m_cnt + 1, n_cnt + 1), dtype=float)
    k_idx = {k: j for j, k in enumerate(shared_keys)}
    for i, m in enumerate(mids):
        a0, a_row = potentials[m]
        priv = sum(v for k, v in a_row.items() if k not in s_set)
        bi = max(1e-12, a0 + priv)
        b_i[i] = bi
        B[i, n_cnt] = bi
        for k, v in a_row.items():
            if k in s_set and v > 0:
                B[i, k_idx[k]] = v
    B[m_cnt, :n_cnt] = 1.0
    B[m_cnt, n_cnt] = 1.0

    R = np.array([1.0] * m_cnt + [float(n_cnt)], dtype=float)
    C = np.array([1.0] * n_cnt + [float(m_cnt)], dtype=float)
    K = np.where(B > 0, np.power(np.maximum(B, 1e-300), 1.0 / tau), 0.0)

    u = np.ones(m_cnt + 1, dtype=float)
    v = np.ones(n_cnt + 1, dtype=float)
    for _ in range(max_iter):
        kv = K @ v
        u = np.where(kv > 1e-300, R / kv, 0.0)
        ktu = K.T @ u
        v = np.where(ktu > 1e-300, C / ktu, 0.0)
        row_err = float(np.max(np.abs(u * (K @ v) - R)))
        col_err = float(np.max(np.abs(v * (K.T @ u) - C)))
        if max(row_err, col_err) < tol:
            break
    X = (u[:, None] * K) * v[None, :]
    q_out = {}
    for i, m in enumerate(mids):
        _, a_row = potentials[m]
        q_shared = {shared_keys[j]: float(X[i, j]) for j in range(n_cnt) if X[i, j] > 0}
        rem = max(0.0, 1.0 - sum(q_shared.values()))
        bi = float(b_i[i])
        q_row = dict(q_shared)
        for k, val in a_row.items():
            if k not in s_set:
                q_row[k] = rem * (val / bi)
        q_out[m] = q_row
    return q_out


def _solve_all_marginals(potentials, method='exact'):
    comps = _connected_components(potentials)
    marginals = {}
    solver_counts = Counter()
    active_mids = set()
    for mids, skeys in comps:
        if len(mids) > 1 and skeys:
            active_mids.update(mids)
        if method == 'exact':
            q_part, tag = _solve_exact_component(mids, skeys, potentials)
            solver_counts[tag] += 1
        elif method == 'sinkhorn':
            q_part = _solve_sinkhorn_component(mids, skeys, potentials)
            solver_counts['sinkhorn'] += 1
        elif method == 'bethe':
            q_part = _solve_bethe_component(mids, skeys, potentials)
            solver_counts['bethe'] += 1
        else:
            raise ValueError(method)
        marginals.update(q_part)
    return marginals, dict(solver_counts), len([c for c in comps if len(c[0]) > 1]), active_mids


def _rerank_from_marginals(lists, keys_by_mid, marginals, active_mids=None, guard_eps=None):
    """Apply Rearrangement-Inequality optimal ranking with optional Bayes-risk guard (Codex Sec 1c).

    Singletons (mids not in active_mids) are strictly untouched so zero within-molecule confounder leaks in.
    """
    import math
    out_lists = {}
    stats = Counter()
    ratio_thresh = math.exp(2.0 * guard_eps) if guard_eps is not None else 1.0

    for mid, sl in lists.items():
        if active_mids is not None and mid not in active_mids:
            out_lists[mid] = list(sl)
            continue
        ks = keys_by_mid[mid]
        q_row = marginals[mid]
        if len(sl) < 2:
            out_lists[mid] = list(sl)
            continue

        if guard_eps is None:
            # Pure Rearrangement Inequality: sort descending by q_{ij} (tie-break original rank)
            order = sorted(range(len(sl)), key=lambda i: (-q_row.get(ks[i], 0.0), i))
            new_sl = [sl[i] for i in order]
        else:
            # Bayes-risk lower-bound guarded ranking (Codex Sec 1c):
            # L_j = q_j * exp(-eps), U_j = min(1, q_j * exp(+eps))
            # (1) Rank-1 demotion: only swap head a with best challenger b if q_b / q_a > exp(2*eps)
            cur = list(range(len(sl)))
            k0 = ks[cur[0]]
            q0 = q_row.get(k0, 0.0)
            best_pos = max(range(1, len(cur)), key=lambda p: (q_row.get(ks[cur[p]], 0.0), -p))
            qb = q_row.get(ks[cur[best_pos]], 0.0)
            if qb > q0 * ratio_thresh:
                # Promote best_pos to rank 1, keep original head at rank 2 as hedge!
                chosen = cur.pop(best_pos)
                cur.insert(0, chosen)
                stats['r1_demoted'] += 1

            # (2) Ranks 2..25 sinking / guarded bubble pass: swap adjacent/sink only if lower bound gain > 0
            # Under simultaneous factor bounds L_j = q_j * e^-eps, U_j = q_j * e^+eps,
            # moving b above a is safe iff L_b > U_a <=> q_b > q_a * exp(2*eps).
            # Apply greedy safe promotions among slots 1..len-1 (index 1 is rank 2)
            improved = True
            while improved:
                improved = False
                for p in range(1, len(cur) - 1):
                    qa = q_row.get(ks[cur[p]], 0.0)
                    qb = q_row.get(ks[cur[p + 1]], 0.0)
                    if qb > qa * ratio_thresh:
                        cur[p], cur[p + 1] = cur[p + 1], cur[p]
                        improved = True
                        stats['sub_r1_swaps'] += 1
            new_sl = [sl[i] for i in cur]

        out_lists[mid] = new_sl
        if new_sl != sl:
            stats['changed_lists'] += 1
            if new_sl[:1] != sl[:1]:
                stats['top1_changed'] += 1
    return out_lists, dict(stats)


def _orig_uniq_rerun(lists, keys_by_mid, fp_gaps=None, lib_cos=None,
                     tau_own=0.60, delta=0.05, delta_fp=0.0, rounds=3,
                     sink=True, tau_sink=0.85, delta_sink=0.10):
    """Exact re-implementation of Exp355 Cell 23 original UNIQ for apples-to-apples comparison."""
    fp_gaps = fp_gaps or {}
    lib_cos = lib_cos or {}
    out = {m: list(c) for m, c in lists.items()}
    kk = {m: list(k) for m, k in keys_by_mid.items()}
    hedged = set()
    stats = Counter()
    for _ in range(rounds):
        claims = defaultdict(list)
        for m in out:
            if kk[m] and kk[m][0] is not None:
                claims[kk[m][0]].append(m)
        moved = 0
        for key, claimants in sorted(claims.items()):
            if len(claimants) <= 1:
                continue
            claimants = sorted(claimants)
            lscores = {m: lib_cos.get((m, key)) for m in claimants}
            lib_ok = all(v is not None for v in lscores.values())
            if lib_ok:
                owner = max(claimants, key=lambda m: (lscores[m], m))
                lib_ok = lscores[owner] >= tau_own
            if lib_ok:
                for m in claimants:
                    if m == owner or lscores[owner] - lscores[m] < delta or len(out[m]) < 2:
                        continue
                    out[m][0], out[m][1] = out[m][1], out[m][0]
                    kk[m][0], kk[m][1] = kk[m][1], kk[m][0]
                    hedged.add((m, key))
                    stats['demoted_lib'] += 1
                    moved += 1
            else:
                fps = {m: fp_gaps.get((m, key)) for m in claimants}
                if any(v is None for v in fps.values()):
                    continue
                owner = max(claimants, key=lambda m: (fps[m], m))
                for m in claimants:
                    if m == owner or fps[owner] - fps[m] < delta_fp or len(out[m]) < 2:
                        continue
                    out[m][0], out[m][1] = out[m][1], out[m][0]
                    kk[m][0], kk[m][1] = kk[m][1], kk[m][0]
                    hedged.add((m, key))
                    stats['demoted_fp'] += 1
                    moved += 1
        if not moved:
            break
    if sink:
        owners = defaultdict(list)
        for m in out:
            if kk[m] and kk[m][0] is not None:
                owners[kk[m][0]].append(m)
        strong = {}
        for key, ms in owners.items():
            if len(ms) == 1:
                v = lib_cos.get((ms[0], key))
                if v is not None and v >= tau_sink:
                    strong[key] = (ms[0], v)
        for m in out:
            if len(out[m]) < 3:
                continue
            drop = []
            for pos in range(1, len(out[m])):
                key = kk[m][pos]
                if key in strong and strong[key][0] != m and (m, key) not in hedged:
                    mine = lib_cos.get((m, key))
                    if mine is not None and strong[key][1] - mine >= delta_sink:
                        drop.append(pos)
            if drop:
                keep = [i for i in range(len(out[m])) if i not in set(drop)]
                ord_idx = keep + drop
                out[m] = [out[m][i] for i in ord_idx]
                kk[m] = [kk[m][i] for i in ord_idx]
                stats['sunk'] += len(drop)
    stats['changed_lists'] = sum(out[m] != lists[m] for m in lists)
    stats['top1_changed'] = sum(out[m][:1] != lists[m][:1] for m in lists)
    return out, dict(stats)


def _collision_census(lists, keys_by_mid):
    r1 = defaultdict(list)
    top5 = defaultdict(list)
    top25 = defaultdict(list)
    for m, ks in sorted(keys_by_mid.items()):
        s5, s25 = set(), set()
        for idx, k in enumerate(ks[:25]):
            if k is None:
                continue
            if idx == 0:
                r1[k].append(m)
            if idx < 5 and k not in s5:
                top5[k].append((m, idx + 1))
                s5.add(k)
            if k not in s25:
                top25[k].append((m, idx + 1))
                s25.add(k)
    r1_dups = {k: v for k, v in r1.items() if len(v) > 1}
    top5_dups = {k: v for k, v in top5.items() if len(v) > 1}
    return dict(
        n_mols=len(lists),
        distinct_r1=len(r1),
        r1_dup_groups=len(r1_dups),
        r1_dup_claimants=sum(len(v) for v in r1_dups.values()),
        r1_in_other_top5=sum(1 for k, ms in r1.items() if len(top5[k]) > len(ms)),
        r1_in_other_top25=sum(1 for k, ms in r1.items() if len(top25[k]) > len(ms)),
        top5_dup_keys=len(top5_dups),
        top5_dup_slots=sum(len(v) for v in top5_dups.values()),
    )


def _run_all_arms_on_panel(pname, lists, fp_gaps, lib_cos, phys_scores, key_fn):
    keys_by_mid = {m: [key_fn(s) for s in sl] for m, sl in lists.items()}
    census = _collision_census(lists, keys_by_mid)
    potentials = _build_row_potentials(lists, keys_by_mid, fp_gaps=fp_gaps, lib_cos=lib_cos, phys_scores=phys_scores)

    q_exact, exact_solvers, n_comps, active_mids = _solve_all_marginals(potentials, method='exact')
    q_sink, _, _, _ = _solve_all_marginals(potentials, method='sinkhorn')
    q_bethe, _, _, _ = _solve_all_marginals(potentials, method='bethe')

    # Measure max/mean discrepancy between Exact DP vs Rectangular Sinkhorn & Bethe BP (over active conflict rows)
    sink_diffs, bethe_diffs = [], []
    for m in active_mids:
        for k, v in q_exact[m].items():
            sink_diffs.append(abs(v - q_sink[m].get(k, 0.0)))
            bethe_diffs.append(abs(v - q_bethe[m].get(k, 0.0)))

    orig_out, orig_st = _orig_uniq_rerun(lists, keys_by_mid, fp_gaps=fp_gaps, lib_cos=lib_cos)
    exact_raw_out, exact_raw_st = _rerank_from_marginals(lists, keys_by_mid, q_exact, active_mids=active_mids, guard_eps=None)
    exact_grd_out, exact_grd_st = _rerank_from_marginals(lists, keys_by_mid, q_exact, active_mids=active_mids, guard_eps=0.20)
    exact_str_out, exact_str_st = _rerank_from_marginals(lists, keys_by_mid, q_exact, active_mids=active_mids, guard_eps=0.35)
    sink_grd_out, sink_grd_st = _rerank_from_marginals(lists, keys_by_mid, q_sink, active_mids=active_mids, guard_eps=0.20)
    bethe_grd_out, bethe_grd_st = _rerank_from_marginals(lists, keys_by_mid, q_bethe, active_mids=active_mids, guard_eps=0.20)

    arm_lists = dict(
        baseline=lists,
        orig_uniq_rerun=orig_out,
        uniq_opt_exact_raw=exact_raw_out,
        uniq_opt_exact_guarded=exact_grd_out,
        uniq_opt_exact_strict=exact_str_out,
        uniq_opt_sinkhorn_guarded=sink_grd_out,
        uniq_opt_bethe_guarded=bethe_grd_out,
    )
    # Encode canonical identity digests for detached grading
    orders = {}
    for m in sorted(lists):
        orders[m] = {
            arm: [sha256(json.dumps(k).encode()).hexdigest() if (k := key_fn(s)) is not None else ''
                  for s in arm_lists[arm][m]]
            for arm in ARMS
        }

    diag = dict(
        panel=pname,
        census=census,
        conflict_components=n_comps,
        active_conflict_molecules=len(active_mids),
        exact_solvers=exact_solvers,
        max_abs_diff_sinkhorn_vs_exact=round(max(sink_diffs) if sink_diffs else 0.0, 6),
        mean_abs_diff_sinkhorn_vs_exact=round(sum(sink_diffs) / max(1, len(sink_diffs)), 6),
        max_abs_diff_bethe_vs_exact=round(max(bethe_diffs) if bethe_diffs else 0.0, 6),
        arm_stats=dict(
            orig_uniq_rerun=orig_st,
            uniq_opt_exact_raw=exact_raw_st,
            uniq_opt_exact_guarded=exact_grd_st,
            uniq_opt_exact_strict=exact_str_st,
            uniq_opt_sinkhorn_guarded=sink_grd_st,
            uniq_opt_bethe_guarded=bethe_grd_st,
        ),
    )
    return orders, diag


def run_blind():
    import time
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()
    key_fn = identity_function()

    frozen_orders = {}
    panel_diags = {}

    # 1) RIKEN619 (619 mols, 14 R1 conflict groups / 28 claimants with exact FPNet gaps!)
    r619_dir = _find_mount(inputs, 'enveda-075-riken-fp-uniq-rank')
    r619_pred = json.loads((r619_dir / 'riken_fp_uniq_predictions.json').read_bytes())
    r619_lists = {str(m): sl[:25] for m, sl in r619_pred['stock'].items()}
    r619_fp = {}
    for _, grp in r619_pred['duplicate_groups'].items():
        rep_key = key_fn(grp['representative'])
        if rep_key is None:
            continue
        for m, val in grp['claimants'].items():
            if val is not None and isfinite(float(val)):
                r619_fp[(str(m), rep_key)] = float(val)
    frozen_orders['riken619'], panel_diags['riken619'] = _run_all_arms_on_panel(
        'riken619', r619_lists, r619_fp, {}, {}, key_fn
    )
    print(f'[uniq-opt] riken619 done in {time.time()-t0:.1f}s', flush=True)

    # 2) NP60 pre-UNIQ (exact known false-demotion case!) and NP60 post-terminal
    np60_dir = _find_mount(inputs, 'enveda-075-0511-np60-native-top5')
    np60_pre = _read_csv_lists(np60_dir / 'submission_pre_uniq.csv')
    np60_post = _read_csv_lists(np60_dir / 'submission.csv')
    np60_fp_raw = json.loads((np60_dir / 'uniq_fp_out.json').read_bytes())['evidence']
    np60_fp = {}
    for m, d in np60_fp_raw.items():
        for smi, val in d.items():
            k = key_fn(smi)
            if k is not None and val is not None and isfinite(float(val)):
                np60_fp[(str(m), k)] = float(val)
    np60_ice = json.loads((np60_dir / 'ice_work/ice_out.json').read_bytes()) if (np60_dir / 'ice_work/ice_out.json').is_file() else {}
    np60_gl = json.loads((np60_dir / 'gl_work/gl_out.json').read_bytes()) if (np60_dir / 'gl_work/gl_out.json').is_file() else {}
    np60_phys = {}
    for m in np60_post:
        for s in np60_post[m]:
            iv = np60_ice.get(m, {}).get(s)
            gv = np60_gl.get(m, {}).get(s)
            vals = [float(x) for x in (iv, gv) if x is not None and isfinite(float(x))]
            if vals:
                np60_phys[(m, s)] = sum(vals) / len(vals)

    frozen_orders['np60_pre_uniq'], panel_diags['np60_pre_uniq'] = _run_all_arms_on_panel(
        'np60_pre_uniq', np60_pre, np60_fp, {}, np60_phys, key_fn
    )
    frozen_orders['np60_post_terminal'], panel_diags['np60_post_terminal'] = _run_all_arms_on_panel(
        'np60_post_terminal', np60_post, np60_fp, {}, np60_phys, key_fn
    )
    print(f'[uniq-opt] np60 done in {time.time()-t0:.1f}s', flush=True)

    # 3) E18096, RIKEN80, Pluskal64, MB110 (post-VT / post-terminal) + Pooled 410 batch
    archive_specs = {
        'e18096': ('enveda-075-e18096-v80-source-held', 'koushik_stock.csv'),
        'riken80': ('enveda-075-riken-pc-guard-v80-archive', 'koushik_stock.csv'),
        'pluskal64': ('enveda-075-pluskal-v80-source-held', 'koushik_stock.csv'),
        'mb110': ('enveda-075-0511-mb110-native-top5', 'koushik_stock.csv'),
    }
    pooled_lists = {}
    pooled_phys = {}
    pooled_lib = {}
    for m, sl in np60_post.items():
        pooled_lists[f'np60:{m}'] = sl
        for s in sl:
            if (m, s) in np60_phys:
                pooled_phys[(f'np60:{m}', s)] = np60_phys[(m, s)]

    for pname, (slug, fname) in archive_specs.items():
        pdir = _find_mount(inputs, slug)
        slates = _read_csv_lists(pdir / fname)
        ice_d = json.loads((pdir / 'ice_work/ice_out.json').read_bytes()) if (pdir / 'ice_work/ice_out.json').is_file() else {}
        gl_d = json.loads((pdir / 'gl_work/gl_out.json').read_bytes()) if (pdir / 'gl_work/gl_out.json').is_file() else {}
        phys = {}
        lib_c = {}
        if (pdir / 'frozen_candidate_evidence.parquet').is_file():
            import pandas as pd
            ev = pd.read_parquet(pdir / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
            lm = ev.groupby('molecule_id')['library_max'].max().to_dict()
            for m, sl in slates.items():
                v = lm.get(m)
                if sl and v is not None and isfinite(float(v)) and float(v) > 0:
                    k0 = key_fn(sl[0])
                    if k0 is not None:
                        lib_c[(m, k0)] = float(v)
        for m, sl in slates.items():
            for s in sl:
                iv = ice_d.get(m, {}).get(s)
                gv = gl_d.get(m, {}).get(s)
                vals = [float(x) for x in (iv, gv) if x is not None and isfinite(float(x))]
                if vals:
                    phys[(m, s)] = sum(vals) / len(vals)
            pooled_lists[f'{pname}:{m}'] = sl
            for s in sl:
                if (m, s) in phys:
                    pooled_phys[(f'{pname}:{m}', s)] = phys[(m, s)]
            if sl:
                k0 = key_fn(sl[0])
                if (m, k0) in lib_c:
                    pooled_lib[(f'{pname}:{m}', k0)] = lib_c[(m, k0)]

        frozen_orders[pname], panel_diags[pname] = _run_all_arms_on_panel(
            pname, slates, {}, lib_c, phys, key_fn
        )
        print(f'[uniq-opt] {pname} done in {time.time()-t0:.1f}s', flush=True)

    # 4) Pooled 410-molecule batch stress test
    frozen_orders['pooled_410'], panel_diags['pooled_410'] = _run_all_arms_on_panel(
        'pooled_410', pooled_lists, {}, pooled_lib, pooled_phys, key_fn
    )
    print(f'[uniq-opt] pooled_410 done in {time.time()-t0:.1f}s', flush=True)

    orders_sha = write_json(out / BLIND_ORDERS, frozen_orders)
    seal = dict(
        status='sealed',
        policy=POLICY,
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

    # Helper: recover truth digest from prior exact rank CSV against baseline digest list
    def truth_from_prior_ranks(orders_dict, rows_csv_path, rank_col):
        tmap = {}
        with rows_csv_path.open(newline='') as fh:
            for r in csv.DictReader(fh):
                m = str(r['molecule_id'])
                if m not in orders_dict:
                    continue
                rk = int(r[rank_col])
                dig = orders_dict[m]['baseline'][rk - 1] if 0 < rk <= len(orders_dict[m]['baseline']) else None
                tmap[m] = dict(digest=dig, scaffold=r.get('scaffold') or m, init_dup=r.get('initial_duplicate') == 'True')
        return tmap

    # 1) RIKEN619 truth from enveda-075-riken-fp-uniq-grade/1 (riken_fp_uniq_rows.csv)
    r619_gdir = _find_mount(inputs, 'enveda-075-riken-fp-uniq-grade')
    r619_truth = truth_from_prior_ranks(borders['riken619'], r619_gdir / 'riken_fp_uniq_rows.csv', 'stock')

    # 2) NP60 truth from enveda-075-np60-uniq-cascade-score/1 (uniq_cascade_rows.csv)
    # Note: uniq_cascade_rows.csv has `stock` (post-VT/terminal) and `without_uniq`
    # For exact labels, read from enveda-075-np60-uniq-cascade-score rows: recover digest from stock or pre_uniq
    np60_gdir = _find_mount(inputs, 'enveda-075-np60-uniq-cascade-score')
    np60_post_truth = truth_from_prior_ranks(borders['np60_post_terminal'], np60_gdir / 'uniq_cascade_rows.csv', 'stock')
    # Map exact truth digests to np60_pre_uniq (same molecules; if rank in stock>0, digest is exact!)
    np60_pre_truth = dict(np60_post_truth)

    # 3) E18096 truth from enveda-075-e18096-v80-native-stage-score/1
    e96_gdir = _find_mount(inputs, 'enveda-075-e18096-v80-native-stage-score')
    e96_truth = truth_from_prior_ranks(borders['e18096'], e96_gdir / 'e18096_v80_native_stage_ranks.csv', 'terminal')

    # 4) RIKEN80 truth from enveda-075-riken-pc-guard-blind-score/1
    r80_gdir = _find_mount(inputs, 'enveda-075-riken-pc-guard-blind-score')
    r80_truth = truth_from_prior_ranks(borders['riken80'], r80_gdir / 'pc_guard_blind_score_rows.csv', 'stock')

    # 5) Pluskal64 truth from exact partition_labels
    p64_labels = partition_labels(inputs, pluskal_cfg['label_ref'], pluskal_cfg['label_pin'], pluskal_cfg['roster_pin'])
    p64_truth = {}
    for row in p64_labels:
        k = key_fn(row['truth_smiles'])
        p64_truth[row['molecule_id']] = dict(
            digest=sha256(json.dumps(k).encode()).hexdigest() if k else None,
            scaffold=row['scaffold_component'] or row['molecule_id'],
            init_dup=False,
        )

    # 6) MB110 truth from external-massbank labels.parquet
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
                init_dup=False,
            )

    # 7) Pooled 410 truth
    pooled_truth = {}
    for pname, tmap in (('np60', np60_post_truth), ('e18096', e96_truth), ('riken80', r80_truth),
                        ('pluskal64', p64_truth), ('mb110', mb_truth)):
        for m, v in tmap.items():
            pooled_truth[f'{pname}:{m}'] = dict(v, scaffold=f'{pname}:{v["scaffold"]}')

    def grade_panel(pname, truth_map):
        orders = borders[pname]
        rows = []
        for m, digs in sorted(orders.items()):
            t = truth_map[m]
            td = t['digest']
            rec = dict(molecule_id=m, scaffold=t['scaffold'], init_dup=t.get('init_dup', False))
            for arm in ARMS:
                sl = digs[arm]
                rec[arm] = next((r for r, d in enumerate(sl, 1) if td and d == td), 0)
            rows.append(rec)
        cohorts = {'all': rows}
        dup_rows = [r for r in rows if r['init_dup']]
        if dup_rows:
            cohorts['initial_conflicts'] = dup_rows
        metrics = {}
        for cname, subset in cohorts.items():
            metrics[cname] = {}
            for base in ('baseline', 'orig_uniq_rerun'):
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
            np60_pre_uniq=grade_panel('np60_pre_uniq', np60_pre_truth),
            np60_post_terminal=grade_panel('np60_post_terminal', np60_post_truth),
            e18096=grade_panel('e18096', e96_truth),
            riken80=grade_panel('riken80', r80_truth),
            pluskal64=grade_panel('pluskal64', p64_truth),
            mb110=grade_panel('mb110', mb_truth),
            pooled_410=grade_panel('pooled_410', pooled_truth),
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
            _find_mount, _read_csv_lists, _build_row_potentials,
            _connected_components, _solve_bethe_component, _solve_exact_component,
            _solve_sinkhorn_component, _solve_all_marginals, _rerank_from_marginals,
            _orig_uniq_rerun, _collision_census, _run_all_arms_on_panel, run_blind,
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
            'jiyujia/enveda-075-0511-np60-native-top5/1',
            'ccjjllt/enveda-075-e18096-v80-source-held/1',
            'jiyujia/enveda-075-riken-pc-guard-v80-archive/1',
            'qingyu1232/enveda-075-pluskal-v80-source-held/1',
            'ccjjllt/enveda-075-0511-mb110-native-top5/1',
        ],
        dataset_sources=[common['WHEEL'] + '/1'],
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
            'jiyujia/enveda-075-np60-uniq-cascade-score/1',
            'jiyujia/enveda-075-e18096-v80-native-stage-score/1',
            'jiyujia/enveda-075-riken-pc-guard-blind-score/1',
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
