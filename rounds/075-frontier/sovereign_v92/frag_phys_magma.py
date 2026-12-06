"""Deterministic Exact-Mass Bond-Cleavage Fragmentation Physics (`v97-FragPhys` / MAGMa-lite).

Pure RDKit + NumPy graph-topology fragmentation oracle with zero trainable weights:
  - 1-bond acyclic bridge cuts (`w=1.00`) via O(V+E) Tarjan bridges
  - 2-bond acyclic cuts (`w=0.65`) via O(1) Euler-tour ancestor checks
  - 2-bond ring / Retro-Diels-Alder (RDA) cleavages (`w=0.72`)
  - Element-gated neutral-loss daughters (`H2O`, `CO`, `CO2`, `CH2O2`, `NH3`, `H2S`, `HCl`)
  - Polarity-aware exact-mass MS/MS peak matching (`15 ppm` / `10 mDa` floor, H-transfer envelope)
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

M_H = 1.00782503223
M_E = 0.000548579909

NL_H2O = 18.010564684
NL_CO = 27.994914620
NL_CO2 = 43.989829240
NL_CH2O2 = 46.005479304
NL_NH3 = 17.026549101
NL_H2S = 33.987721370
NL_HCL = 35.976677700

POS_H_SHIFTS = ((-2, 0.55), (-1, 0.80), (0, 0.90), (1, 1.00), (2, 0.65))
NEG_H_SHIFTS = ((-3, 0.55), (-2, 0.75), (-1, 1.00), (0, 0.85), (1, 0.60))

_PT = None


def _get_pt():
    global _PT
    if _PT is None:
        from rdkit import Chem
        _PT = Chem.GetPeriodicTable()
    return _PT


def build_fragment_mass_table(smiles: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Return deduplicated sorted `(masses_f64, weights_f64)` for exact-mass MS/MS matching."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n < 2 or n > 96:
        return None

    pt = _get_pt()
    atom_m = [0.0] * n
    n_o = n_n = n_s = n_cl = 0
    for u in range(n):
        at = mol.GetAtomWithIdx(u)
        z = at.GetAtomicNum()
        iso = at.GetIsotope()
        base = float(at.GetMass()) if iso > 0 else float(pt.GetMostCommonIsotopeMass(z))
        atom_m[u] = base + float(at.GetTotalNumHs()) * M_H
        if z == 8:
            n_o += 1
        elif z == 7:
            n_n += 1
        elif z == 16:
            n_s += 1
        elif z == 17:
            n_cl += 1

    m_total = float(sum(atom_m))
    bonds: list[tuple[int, int, bool]] = []
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for b_idx, bond in enumerate(mol.GetBonds()):
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        if u == v:
            continue
        bonds.append((u, v, bool(bond.IsInRing())))
        adj[u].append((v, b_idx))
        adj[v].append((u, b_idx))

    # Connected components + Tarjan bridge DFS + Euler timestamps
    disc = [-1] * n
    low = [0] * n
    tin = [0] * n
    tout = [0] * n
    sub_m = list(atom_m)
    comp_id = [-1] * n
    comp_masses: list[float] = []
    comp_sizes: list[int] = []
    timer = [0]

    frags_m: list[float] = []
    frags_w: list[float] = []
    one_bond_m: list[float] = []

    def _add(m: float, w: float) -> None:
        if 25.0 <= m <= m_total + 1.0:
            frags_m.append(float(m))
            frags_w.append(float(w))

    # Iterative Tarjan avoids recursion limits while keeping clean subtree/Euler bookkeeping
    bridges_by_comp: list[list[int]] = []
    for root in range(n):
        if disc[root] != -1:
            continue
        cid = len(comp_masses)
        # First simple stack to assign comp_id and comp_mass
        c_nodes = [root]
        comp_id[root] = cid
        idx_c = 0
        while idx_c < len(c_nodes):
            u = c_nodes[idx_c]
            idx_c += 1
            for v, _ in adj[u]:
                if comp_id[v] == -1:
                    comp_id[v] = cid
                    c_nodes.append(v)
        c_mass = float(sum(atom_m[u] for u in c_nodes))
        comp_masses.append(c_mass)
        comp_sizes.append(len(c_nodes))
        comp_bridges: list[int] = []

        # Recursive DFS on component (n <= 96 so depth <= 96, ultra-safe and fast)
        def _dfs(u: int, pe: int) -> None:
            t_cur = timer[0]
            timer[0] = t_cur + 1
            disc[u] = low[u] = tin[u] = t_cur
            for v, e_idx in adj[u]:
                if e_idx == pe:
                    continue
                if disc[v] != -1:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
                else:
                    _dfs(v, e_idx)
                    sub_m[u] += sub_m[v]
                    if low[v] < low[u]:
                        low[u] = low[v]
                    if low[v] > disc[u]:
                        comp_bridges.append(v)
            tout[u] = timer[0] - 1

        _dfs(root, -1)
        bridges_by_comp.append(comp_bridges)

        # Whole component (useful if multi-component input)
        if len(c_nodes) < n:
            _add(c_mass, 0.85)

        # 1-bond acyclic bridge cuts (w=1.00)
        for v in comp_bridges:
            sm = sub_m[v]
            rem = c_mass - sm
            _add(sm, 1.00)
            _add(rem, 1.00)
            if sm > 50.0:
                one_bond_m.append(sm)
            if rem > 50.0:
                one_bond_m.append(rem)

        # 2-bond acyclic cuts (w=0.65) in O(1) per bridge pair
        b_use = comp_bridges[:40]
        nb = len(b_use)
        for i in range(nb):
            vi = b_use[i]
            ti_in, ti_out, si = tin[vi], tout[vi], sub_m[vi]
            for j in range(i + 1, nb):
                vj = b_use[j]
                tj_in, sj = tin[vj], sub_m[vj]
                if ti_in <= tj_in <= ti_out:
                    mid_m = si - sj
                elif tj_in <= ti_in <= tout[vj]:
                    mid_m = sj - si
                else:
                    mid_m = c_mass - si - sj
                _add(mid_m, 0.65)

    # 2-bond ring cleavage / Retro-Diels-Alder (w=0.72)
    ring_bfs_calls = 0
    seen_stamp = [0] * n
    cur_stamp = 0
    for ring in mol.GetRingInfo().BondRings():
        rlen = len(ring)
        if rlen < 3 or rlen > 8:
            continue
        r_bonds = list(ring)
        for i in range(rlen):
            b1 = r_bonds[i]
            u0 = bonds[b1][0]
            cid = comp_id[u0]
            c_tot_m = comp_masses[cid]
            c_tot_n = comp_sizes[cid]
            for j in range(i + 1, rlen):
                b2 = r_bonds[j]
                ring_bfs_calls += 1
                if ring_bfs_calls > 260:
                    break
                cur_stamp += 1
                seen_stamp[u0] = cur_stamp
                q = [u0]
                qi = 0
                sm = atom_m[u0]
                while qi < len(q):
                    cu = q[qi]
                    qi += 1
                    for nv, e_idx in adj[cu]:
                        if e_idx == b1 or e_idx == b2 or seen_stamp[nv] == cur_stamp:
                            continue
                        seen_stamp[nv] = cur_stamp
                        q.append(nv)
                        sm += atom_m[nv]
                if len(q) < c_tot_n:
                    _add(sm, 0.72)
                    _add(c_tot_m - sm, 0.72)
            if ring_bfs_calls > 260:
                break
        if ring_bfs_calls > 260:
            break

    # Element-gated neutral-loss daughters
    if n_o >= 1:
        _add(m_total - NL_H2O, 0.55)
        _add(m_total - NL_CO, 0.55)
        for m1b in one_bond_m:
            _add(m1b - NL_H2O, 0.45)
            _add(m1b - NL_CO, 0.45)
    if n_o >= 2:
        _add(m_total - NL_CO2, 0.55)
        _add(m_total - NL_CH2O2, 0.50)
    if n_n >= 1:
        _add(m_total - NL_NH3, 0.55)
    if n_s >= 1:
        _add(m_total - NL_H2S, 0.55)
    if n_cl >= 1:
        _add(m_total - NL_HCL, 0.55)

    if not frags_m:
        return None

    m_arr = np.asarray(frags_m, dtype=np.float64)
    w_arr = np.asarray(frags_w, dtype=np.float64)
    ord_idx = np.argsort(m_arr, kind="mergesort")
    m_sorted = m_arr[ord_idx]
    w_sorted = w_arr[ord_idx]

    # Deduplicate within 0.0005 Da preserving highest weight (and weighted mass of highest-w representative)
    out_m: list[float] = [float(m_sorted[0])]
    out_w: list[float] = [float(w_sorted[0])]
    for mv, wv in zip(m_sorted[1:].tolist(), w_sorted[1:].tolist()):
        if mv - out_m[-1] <= 0.0005:
            if wv > out_w[-1]:
                out_w[-1] = wv
                out_m[-1] = mv
        else:
            out_m.append(mv)
            out_w.append(wv)

    return np.asarray(out_m, dtype=np.float64), np.asarray(out_w, dtype=np.float64)


def prepare_query_scans(records: Iterable) -> list[tuple[np.ndarray, np.ndarray, float, bool]]:
    """Extract clean top-64 non-precursor `(mzs, ints, precursor_mz, is_neg)` per MS/MS scan."""
    scans: list[tuple[np.ndarray, np.ndarray, float, bool]] = []
    for r in records:
        if isinstance(r, dict):
            prec = float(r.get("precursor_mz") or 0.0)
            mzs_raw = r.get("ms2_mzs")
            its_raw = r.get("ms2_normalized_intensities")
            mode_str = str(r.get("ionization_mode") or "").lower()
            add_str = str(r.get("adduct") or "")
        else:
            prec = float(getattr(r, "precursor_mz", 0.0) or 0.0)
            mzs_raw = getattr(r, "ms2_mzs", None)
            its_raw = getattr(r, "ms2_normalized_intensities", None)
            mode_str = str(getattr(r, "ionization_mode", "") or "").lower()
            add_str = str(getattr(r, "adduct", "") or "")
        if not math.isfinite(prec) or prec <= 42.0 or mzs_raw is None or its_raw is None:
            continue
        mzs = np.asarray(mzs_raw, dtype=np.float64)
        its = np.asarray(its_raw, dtype=np.float64)
        if mzs.ndim != 1 or mzs.shape != its.shape or len(mzs) == 0:
            continue
        keep = np.isfinite(mzs) & np.isfinite(its) & (mzs >= 40.0) & (mzs <= prec - 1.5) & (its > 0.005)
        if not keep.any():
            continue
        m_k = mzs[keep]
        i_k = its[keep]
        if len(m_k) > 64:
            top_idx = np.argpartition(i_k, -64)[-64:]
            m_k = m_k[top_idx]
            i_k = i_k[top_idx]
        ord_p = np.argsort(m_k)
        is_neg = ("neg" in mode_str) or (add_str.endswith("-")) or ("[M-H]" in add_str)
        scans.append((m_k[ord_p], i_k[ord_p], prec, is_neg))
    return scans


def score_query_against_table(
    table: tuple[np.ndarray, np.ndarray] | None,
    q_scans: list[tuple[np.ndarray, np.ndarray, float, bool]],
) -> tuple[float, float, float]:
    """Return mean across scans of `(s_stein, s_int, s_1b)` exact-mass match scores."""
    if table is None or not q_scans:
        return 0.0, 0.0, 0.0
    frag_m, frag_w = table
    n_f = len(frag_m)
    if n_f == 0:
        return 0.0, 0.0, 0.0

    mask_1b = frag_w >= 0.70
    frag_1b_m = frag_m[mask_1b]
    frag_1b_w = frag_w[mask_1b]
    n_1b = len(frag_1b_m)

    stein_list: list[float] = []
    int_list: list[float] = []
    s1b_list: list[float] = []

    for mzs, its, _prec, is_neg in q_scans:
        n_p = len(mzs)
        if n_p == 0:
            continue
        tol = np.maximum(0.010, 15e-6 * mzs)
        half_tol = 0.5 * tol
        shifts = NEG_H_SHIFTS if is_neg else POS_H_SHIFTS
        elec_term = M_E if is_neg else -M_E

        best_all = np.zeros(n_p, dtype=np.float64)
        best_1b = np.zeros(n_p, dtype=np.float64)

        for dh, w_dh in shifts:
            tgt = mzs - (float(dh) * M_H + elec_term)

            # All fragments
            idx_r = np.searchsorted(frag_m, tgt, side="left")
            idx_hi = np.minimum(idx_r, n_f - 1)
            idx_lo = np.maximum(idx_r - 1, 0)
            err_hi = np.abs(frag_m[idx_hi] - tgt)
            err_lo = np.abs(frag_m[idx_lo] - tgt)
            choose_lo = err_lo < err_hi
            best_idx = np.where(choose_lo, idx_lo, idx_hi)
            best_err = np.where(choose_lo, err_lo, err_hi)
            hit = best_err <= tol
            if hit.any():
                sc = np.zeros(n_p, dtype=np.float64)
                sc[hit] = frag_w[best_idx[hit]] * float(w_dh) * np.exp(-0.5 * (best_err[hit] / half_tol[hit]) ** 2)
                np.maximum(best_all, sc, out=best_all)

            # Strictly 1-bond / ring-RDA fragments (w >= 0.70)
            if n_1b > 0:
                idx1_r = np.searchsorted(frag_1b_m, tgt, side="left")
                idx1_hi = np.minimum(idx1_r, n_1b - 1)
                idx1_lo = np.maximum(idx1_r - 1, 0)
                e1_hi = np.abs(frag_1b_m[idx1_hi] - tgt)
                e1_lo = np.abs(frag_1b_m[idx1_lo] - tgt)
                c1_lo = e1_lo < e1_hi
                b1_idx = np.where(c1_lo, idx1_lo, idx1_hi)
                b1_err = np.where(c1_lo, e1_lo, e1_hi)
                h1 = b1_err <= tol
                if h1.any():
                    sc1 = np.zeros(n_p, dtype=np.float64)
                    sc1[h1] = frag_1b_w[b1_idx[h1]] * float(w_dh) * np.exp(-0.5 * (b1_err[h1] / half_tol[h1]) ** 2)
                    np.maximum(best_1b, sc1, out=best_1b)

        w_sqrt = np.sqrt(its)
        w_stein = w_sqrt * mzs
        denom_s = float(w_stein.sum())
        denom_i = float(w_sqrt.sum())
        stein_list.append(float((w_stein * best_all).sum() / denom_s) if denom_s > 0.0 else 0.0)
        int_list.append(float((w_sqrt * best_all).sum() / denom_i) if denom_i > 0.0 else 0.0)
        s1b_list.append(float((w_stein * best_1b).sum() / denom_s) if denom_s > 0.0 else 0.0)

    if not stein_list:
        return 0.0, 0.0, 0.0
    return float(np.mean(stein_list)), float(np.mean(int_list)), float(np.mean(s1b_list))
