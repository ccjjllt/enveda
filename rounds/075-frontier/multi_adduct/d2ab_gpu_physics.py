#!/usr/bin/env python3
"""D2a ([M+Na]+ native ICEBERG+GLACIER) & D2b ([M+NH4]+ deammoniated pseudo-[M+H]+ physics) GPU runner."""

import csv
import glob
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
RESULT_FILE = OUTPUT / "d2ab_gpu_physics_result.json"

PROTON = 1.007276466621
NA_ADDUCT = 22.989218
NH4_ADDUCT = 18.033823
NH3_LOSS = NH4_ADDUCT - PROTON  # 17.026546533379 Da
SHIFT_DA = 0.073

ELEMENT_MASS = {
    "H": 1.00782503223, "C": 12.0, "N": 14.00307400443, "O": 15.99491461957,
    "F": 18.99840316273, "P": 30.97376199842, "S": 31.9720711744,
    "Cl": 34.968852682, "Br": 78.9183376, "I": 126.9044719,
}


def bootstrap_metric_rdkit():
    proc = subprocess.run(
        [sys.executable, "-c", "from rdkit import rdBase; print(rdBase.rdkitVersion)"],
        text=True, capture_output=True,
    )
    if proc.returncode == 0 and proc.stdout.strip() == "2026.03.3":
        return
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    pref = {t: i for i, t in enumerate(sys_tags())}
    cands = {}
    for p in INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl"):
        if "rdkit-2026-3-3-wheel" not in p.parts:
            continue
        supported = [pref[x] for x in parse_wheel_filename(p.name)[3] if x in pref]
        if supported:
            cands[p] = min(supported)
    if not cands:
        raise RuntimeError("Missing official RDKit 2026.03.3 wheel")
    wheel = min(cands, key=cands.get)
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", str(wheel)], check=True)


def locate_model_packages():
    ice_matches = [p.parent for p in INPUT.rglob("fuse.py") if "casmi26-iceberg" in p.parts]
    gl_matches = [p.parent for p in INPUT.rglob("gl_fuse.py") if "casmi26-glacier" in p.parts]
    # Prefer standalone ahmedberatozer datasets if present
    ice_pkg = next((p for p in ice_matches if "casmi26-attributed" not in str(p)), ice_matches[0])
    gl_pkg = next((p for p in gl_matches if "casmi26-attributed" not in str(p)), gl_matches[0])
    wheels_dir = None
    for candidate in [ice_pkg / "wheels", *(p.parent for p in INPUT.rglob("*.whl.ice"))]:
        if candidate.is_dir() and (list(candidate.glob("*.whl.ice")) or list(candidate.glob("*.whl"))):
            wheels_dir = candidate
            break
    if wheels_dir is None:
        raise RuntimeError("Could not locate ICEBERG/GLACIER offline wheels directory")
    return ice_pkg, gl_pkg, wheels_dir


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod


def preseed_site(pkg_dir, site_dir):
    import shutil
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    pkg = Path(pkg_dir)
    site = Path(site_dir)
    site.mkdir(parents=True, exist_ok=True)
    mark = site / ".ice_site_ok"
    src = sorted(list((pkg / "wheels").glob("*.whl.ice")) + list((pkg / "wheels").glob("*.whl")))
    want = "\n".join(w.name for w in src)
    if mark.is_file() and mark.read_text() == want:
        return
    compatible = set(sys_tags())
    keep = [w for w in src if not w.name.lower().startswith("rdkit")]
    rdkit_cands = sorted(list((pkg / "wheels").glob("rdkit-2025.3.6-*.whl*")) + list(INPUT.rglob("rdkit-2025.3.6-*.whl*")))
    matched_rdkit = None
    for path in rdkit_cands:
        nm = path.name[:-4] if path.name.endswith(".ice") else path.name
        try:
            _, ver, _, tags = parse_wheel_filename(nm)
        except Exception:
            continue
        if str(ver) == "2025.3.6" and compatible.intersection(tags):
            matched_rdkit = path
            break
    if matched_rdkit is not None:
        keep.append(matched_rdkit)
        print(f"Preseed matched cp-compatible simulator RDKit: {matched_rdkit.name}", flush=True)
    else:
        print("Warning: no cp-compatible rdkit 2025.3.6 wheel found, using --any-rdkit fallback", flush=True)
    wdir = site / ".wheels"
    wdir.mkdir(parents=True, exist_ok=True)
    whls = []
    for w in keep:
        dst = wdir / (w.name[:-4] if w.name.endswith(".ice") else w.name)
        shutil.copyfile(w, dst)
        whls.append(str(dst))
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile",
         "--disable-pip-version-check", "--upgrade", "--target", str(site), *whls],
        check=True,
    )
    shutil.rmtree(wdir, ignore_errors=True)
    mark.write_text(want)


def make_identity_tools():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    id_cache = {}
    scaf_cache = {}

    def identity(smi):
        if smi in id_cache:
            return id_cache[smi]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            id_cache[smi] = None
            return None
        Chem.RemoveStereochemistry(mol)
        can = taut.Canonicalize(mol)
        key = Chem.MolToInchiKey(can)[:14]
        if len(key) != 14:
            id_cache[smi] = None
            return None
        heavy = tuple(sorted(Counter(a.GetSymbol() for a in can.GetAtoms() if a.GetSymbol() != "H").items()))
        val = (key, heavy)
        id_cache[smi] = val
        return val

    def generic_scaffold(smi):
        if smi in scaf_cache:
            return scaf_cache[smi]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            scaf_cache[smi] = ""
            return ""
        Chem.RemoveStereochemistry(mol)
        can = taut.Canonicalize(mol)
        sc = MurckoScaffold.GetScaffoldForMol(can)
        if not sc.GetNumAtoms():
            scaf_cache[smi] = f"ACYCLIC:{CalcMolFormula(can)}"
            return scaf_cache[smi]
        gen = MurckoScaffold.MakeScaffoldGeneric(sc)
        out = Chem.MolToSmiles(gen, isomericSmiles=False)
        scaf_cache[smi] = out
        return out

    def mol_formula_mass(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
            return None, None, 0
        if any(a.GetSymbol() not in ELEMENT_MASS for a in mol.GetAtoms()):
            return None, None, 0
        return CalcMolFormula(mol), float(CalcExactMolWt(mol)), mol.GetNumHeavyAtoms()

    return identity, generic_scaffold, mol_formula_mass


# ---- RR8 Bond-Cleavage Fragmenter (faithful to native_reciprocal_fragment_likelihood.py) ----
def _cut_class(a, b):
    els = frozenset((a, b))
    if els == {"C"}: return "CC"
    if els == {"C", "N"}: return "CN"
    if els == {"C", "O"}: return "CO"
    return "other"


def _disconnect(adj, blocked, origin):
    visited = {origin}
    stack = [origin]
    while stack:
        j = stack.pop()
        for nb, bidx in adj[j]:
            if bidx not in blocked and nb not in visited:
                visited.add(nb)
                stack.append(nb)
    return visited


def _closed_shell(form):
    dbe2 = 2 * form["C"] + 2 + form["N"] + form["P"] - form["H"] - form["F"] - form["Cl"] - form["Br"] - form["I"]
    return dbe2 >= 0 and dbe2 % 2 == 0


def rr8_fragments(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n > 100 or len(Chem.GetMolFrags(mol)) != 1:
        return None
    if any(a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons()
           or a.GetSymbol() not in ELEMENT_MASS or a.GetSymbol() == "H" for a in mol.GetAtoms()):
        return None
    neutral_mass = float(CalcExactMolWt(mol))
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    atoms = [Counter({s: 1, "H": a.GetTotalNumHs()}) for a, s in zip(mol.GetAtoms(), syms)]
    total = sum(atoms, Counter())
    adj = [[] for _ in range(n)]
    endpoints, chem_cls, bridges = [], [], []
    for b in mol.GetBonds():
        i, j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetIdx()
        endpoints.append((i, j))
        chem_cls.append(_cut_class(syms[i], syms[j]))
        adj[i].append((j, k))
        adj[j].append((i, k))
        if not b.IsInRing():
            bridges.append((k,))
    ring_joints = {}
    for ring in mol.GetRingInfo().BondRings():
        for ij in combinations(sorted(ring), 2):
            ring_joints[ij] = min(len(ring), ring_joints.get(ij, len(ring)))
    rings = sorted(ring_joints, key=lambda ij: (ring_joints[ij], ij))[:160]
    universe = set(range(n))
    hyps = {}
    for cut in (*bridges[:64], *rings):
        i, j = endpoints[cut[0]]
        left = _disconnect(adj, cut, i)
        right = universe - left
        if j in left or not right or _disconnect(adj, cut, j) != right:
            continue
        shifts = (-1, 1) if len(cut) == 1 else (-2, 0, 2)
        for side in (left, right):
            frag = sum((atoms[idx] for idx in side), Counter())
            orig_h = frag["H"]
            for sh in shifts:
                frag["H"] = orig_h + sh
                if not (0 <= frag["H"] <= total["H"]) or not frag["C"] or not _closed_shell(frag):
                    continue
                loss = total - frag
                if not _closed_shell(loss):
                    continue
                nm = math.fsum(ELEMENT_MASS[el] * cnt for el, cnt in frag.items())
                if nm + PROTON < 35.0 or neutral_mass - nm < 15.0:
                    continue
                rnm = round(nm, 5)
                prio = (len(cut), abs(sh))
                if rnm not in hyps or prio < hyps[rnm]:
                    hyps[rnm] = prio
    selected = sorted(hyps, key=lambda m: (hyps[m], m))[:192]
    return neutral_mass, sorted(selected)


def rr8_score_candidates(cands, spectra_list, adduct_mass=PROTON):
    """Compute intensity-weighted RR8 coverage + exclusive-peak score averaged over spectra."""
    import numpy as np
    frag_data = [rr8_fragments(s) for s in cands]
    n_c = len(cands)
    cov_sum = np.zeros(n_c, dtype=np.float64)
    excl_sum = np.zeros(n_c, dtype=np.float64)
    frac_sum = np.zeros(n_c, dtype=np.float64)
    valid_scans = 0
    for sp in spectra_list:
        prec = float(sp["prec"])
        pairs = [(float(m), float(it)) for m, it in zip(sp["mz"], sp["it"])
                 if math.isfinite(m) and math.isfinite(it) and 35.0 <= m <= prec - 15.0 and it > 0]
        if len(pairs) < 4:
            continue
        pairs.sort(key=lambda x: (-x[1], x[0]))
        pairs = pairs[:64]
        mz = np.array([p[0] for p in pairs], dtype=np.float64)
        it = np.array([p[1] for p in pairs], dtype=np.float64)
        w = np.sqrt(it)
        w = w / max(w.sum(), 1e-12)
        losses = prec - mz
        hits = np.zeros((n_c, len(mz)), dtype=bool)
        for ci, fd in enumerate(frag_data):
            if fd is None or not fd[1]:
                continue
            neutral, cuts = fd
            arr = np.asarray(cuts, dtype=np.float64)
            direct = arr + adduct_mass
            comp = neutral - arr
            tol_d = np.maximum(0.01, direct * 20e-6)
            tol_l = np.maximum(0.01, comp * 20e-6)
            d_ok = (np.abs(mz[:, None] - direct[None, :]) <= tol_d[None, :]).any(axis=1)
            l_ok = (np.abs(losses[:, None] - comp[None, :]) <= tol_l[None, :]).any(axis=1)
            hits[ci] = d_ok | l_ok
        support = hits.sum(axis=0)
        excl = hits & (support[None, :] <= max(1, n_c // 4))
        cov_sum += hits @ w
        excl_sum += excl @ w
        frac_sum += hits.mean(axis=1)
        valid_scans += 1
    if valid_scans == 0:
        return {s: 0.0 for s in cands}
    cov = cov_sum / valid_scans
    excl = excl_sum / valid_scans
    frac = frac_sum / valid_scans
    def _z(a):
        sd = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
        return (a - float(np.mean(a))) / sd if sd > 1e-12 else np.zeros_like(a)
    comb = 0.5 * _z(cov) + 0.3 * _z(excl) + 0.2 * _z(frac)
    return {s: float(comb[i]) for i, s in enumerate(cands)}


def z_norm(vals):
    ok = [v is not None and isinstance(v, (int, float)) and math.isfinite(v) for v in vals]
    xs = [float(v) for v, o in zip(vals, ok) if o]
    if len(xs) < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
    if sd <= 1e-12:
        return [0.0] * len(vals)
    return [((float(v) - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]


def rr25(rank):
    return 1.0 / rank if 0 < rank <= 25 else 0.0


def eval_arm(rows, rank_col):
    ranks = [r[rank_col] for r in rows]
    n = len(ranks)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "mrr25": float(sum(rr25(r) for r in ranks) / n),
        "top1": int(sum(r == 1 for r in ranks)),
        "top5": int(sum(0 < r <= 5 for r in ranks)),
        "top25": int(sum(0 < r <= 25 for r in ranks)),
    }


def paired_scaffold_ci(rows, col_a, col_b, seed=20261201, n_boot=4000):
    import numpy as np
    if not rows:
        return {"n": 0}
    by_scaf = defaultdict(list)
    for r in rows:
        by_scaf[r["scaffold"]].append(rr25(r[col_a]) - rr25(r[col_b]))
    scafs = sorted(by_scaf.keys())
    deltas_all = [rr25(r[col_a]) - rr25(r[col_b]) for r in rows]
    scaf_sums = np.array([sum(by_scaf[s]) for s in scafs], dtype=np.float64)
    scaf_cnts = np.array([len(by_scaf[s]) for s in scafs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scafs), size=(n_boot, len(scafs)))
    boot = scaf_sums[idx].sum(axis=1) / scaf_cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975]).tolist()
    return {
        "n": len(rows),
        "unique_scaffolds": len(scafs),
        "delta_mrr25": float(sum(deltas_all) / len(rows)),
        "ci95_scaffold": [float(lo), float(hi)],
        "improved": int(sum(d > 1e-12 for d in deltas_all)),
        "worsened": int(sum(d < -1e-12 for d in deltas_all)),
        "top1_delta": int(sum(r[col_a] == 1 for r in rows) - sum(r[col_b] == 1 for r in rows)),
        "top5_delta": int(sum(0 < r[col_a] <= 5 for r in rows) - sum(0 < r[col_b] <= 5 for r in rows)),
    }


def load_pubchem_stores():
    import numpy as np
    pop_root = next(p.parent for p in INPUT.rglob("aligned_public_priors.py") if "casmi26-pubchem-popularity-prior" in str(p))
    tier_dir = next(p.parent for p in pop_root.rglob("pc_mass.npy") if p.parent.name == "casmi26-pubchem-tier")
    # Inspect available popularity arrays in pop_root
    avail = sorted(p.name for p in pop_root.glob("*.npy"))
    print("Popularity root npy files:", avail[:25], flush=True)
    stores = {}
    for name, d, pref in (("tier", tier_dir, "pc"), ("delta", pop_root, "delta_pc"), ("growth", pop_root, "growth_pc")):
        m_p, o_p, s_p = d / f"{pref}_mass.npy", d / f"{pref}_off.npy", d / f"{pref}_smiles.npy"
        if m_p.is_file() and o_p.is_file() and s_p.is_file():
            mass = np.load(m_p, mmap_mode="r", allow_pickle=False)
            off = np.load(o_p, mmap_mode="r", allow_pickle=False)
            buf = np.load(s_p, mmap_mode="r", allow_pickle=False)
            # Load aligned popularity proxy if present
            pop_arr = None
            for cand_name in (f"{pref}_pubchem_refs.npy", f"{pref}_refs.npy", f"{pref}_lotus_refs.npy", f"{pref}_pop.npy", f"{pref}_score.npy"):
                p_cand = pop_root / cand_name
                if p_cand.is_file():
                    arr = np.load(p_cand, mmap_mode="r", allow_pickle=False)
                    if len(arr) == len(mass):
                        pop_arr = arr
                        break
            # Also try combining lotus + pubchem refs if available
            lotus_p = pop_root / f"{pref}_lotus_refs.npy"
            lit_p = pop_root / f"{pref}_lit.npy"
            pat_p = pop_root / f"{pref}_pat.npy"
            pop_extras = {}
            for tag_name in ("lotus_refs", "lit", "pat", "pmids", "cids", "pubchem_refs", "wiki", "mesh"):
                fp = pop_root / f"{pref}_{tag_name}.npy"
                if fp.is_file():
                    arr = np.load(fp, mmap_mode="r", allow_pickle=False)
                    if len(arr) == len(mass):
                        pop_extras[tag_name] = arr
            print(f"Store {name}: rows={len(mass)}, pop_extras={list(pop_extras.keys())}", flush=True)
            stores[name] = (mass, off, buf, pop_arr, pop_extras)
    return stores


def query_same_formula_pool(stores, target_mass, target_formula, truth_smi, identity_fn, mol_fm_fn, pool_size=25):
    import numpy as np
    width = max(0.005, target_mass * 10e-6)
    truth_id = identity_fn(truth_smi)
    if truth_id is None:
        return None
    best_by_id = {}  # id -> (pop_score, smiles)
    for store_name, (mass, off, buf, pop_arr, pop_extras) in stores.items():
        lo = int(np.searchsorted(mass, target_mass - width, "left"))
        hi = int(np.searchsorted(mass, target_mass + width, "right"))
        if lo >= hi:
            continue
        # Cap scan width for extreme mass bins to keep CPU time fast
        if hi - lo > 6000:
            # Prefer highest-popularity indices in window if pop_extras available
            if pop_extras:
                score_w = np.zeros(hi - lo, dtype=np.float64)
                for k, arr in pop_extras.items():
                    v = np.asarray(arr[lo:hi], dtype=np.float64)
                    if k == "cids":
                        score_w += -np.log1p(np.maximum(v, 0.0)) * 0.2
                    else:
                        score_w += np.log1p(np.maximum(v, 0.0))
                top_local = np.argsort(-score_w)[:4000]
                indices = lo + top_local
            else:
                indices = np.arange(lo, lo + 4000)
        else:
            indices = np.arange(lo, hi)

        for idx in indices:
            idx_i = int(idx)
            a, b = int(off[idx_i]), int(off[idx_i + 1])
            smi = bytes(buf[a:b]).decode("ascii", errors="ignore")
            if not smi or "." in smi:
                continue
            f, m, ha = mol_fm_fn(smi)
            if f != target_formula or ha > 60:
                continue
            cid_id = identity_fn(smi)
            if cid_id is None:
                continue
            # Deterministic popularity score from public aligned arrays
            sc = 0.0
            if store_name == "tier":
                sc += 1.0
            for k, arr in pop_extras.items():
                val = float(arr[idx_i])
                if k == "cids":
                    sc += -0.15 * math.log1p(max(val, 0.0))
                elif k == "lotus_refs":
                    sc += 1.5 * math.log1p(max(val, 0.0))
                else:
                    sc += 1.0 * math.log1p(max(val, 0.0))
            if not pop_extras and pop_arr is not None:
                sc += math.log1p(max(float(pop_arr[idx_i]), 0.0))
            # Tie-breaker: deterministic hash so no order bias
            tie = int.from_bytes(hashlib.sha256(smi.encode()).digest()[:4], "big") / 2**32
            tot = sc + 1e-4 * tie
            if cid_id not in best_by_id or tot > best_by_id[cid_id][0]:
                best_by_id[cid_id] = (tot, smi)
            if len(best_by_id) >= 400:
                break

    # Ensure truth is present with its natural popularity score (or median of top 25 if absent from store)
    if truth_id in best_by_id:
        truth_score = best_by_id[truth_id][0]
        best_by_id[truth_id] = (truth_score, truth_smi)
    else:
        others = sorted((v[0] for v in best_by_id.values()), reverse=True)
        if len(others) < 4:
            return None
        med = others[min(len(others) - 1, min(12, len(others) // 2))]
        best_by_id[truth_id] = (med, truth_smi)

    ranked = sorted(best_by_id.items(), key=lambda kv: -kv[1][0])
    if len(ranked) < 5:
        return None
    # Keep top pool_size; if truth fell below pool_size, replace slot pool_size-1 with truth
    top_items = ranked[:pool_size]
    if truth_id not in {k for k, _ in top_items}:
        top_items[-1] = (truth_id, best_by_id[truth_id])
        top_items.sort(key=lambda kv: -kv[1][0])
    smis = [v[1] for _, v in top_items]
    priors = [float(v[0]) for _, v in top_items]
    # Ensure non-degenerate prior scores (use rank-based 1/r + pop z-score, matching Exp355's 1/i base!)
    base_scores = [1.0 / (i + 1) for i in range(len(smis))]
    truth_rank = next(i + 1 for i, (k, _) in enumerate(top_items) if k == truth_id)
    return dict(cands=smis, priors=priors, base_scores=base_scores, truth_id=truth_id, truth_rank=truth_rank)


def shift_spectra(spectra, delta_da=SHIFT_DA):
    out = []
    for sp in spectra:
        prec = float(sp["prec"])
        mzs = [m + delta_da for m in sp["mz"]]
        # Keep peaks within valid window after shift
        kept = [(m, it) for m, it in zip(mzs, sp["it"]) if 0 < m <= prec + 2.0]
        if not kept:
            kept = [(m, it) for m, it in zip(mzs, sp["it"]) if m > 0]
        sp2 = dict(sp)
        sp2["mz"] = [p[0] for p in kept]
        sp2["it"] = [p[1] for p in kept]
        out.append(sp2)
    return out


def deammoniate_spectra(spectra, crop=True, override_ce=None):
    """Transform [M+NH4]+ spectra to pseudo-[M+H]+ with optional m/z <= M_neutral + 1.02 Da crop."""
    out = []
    for sp in spectra:
        prec_nh4 = float(sp["prec"])
        m_neutral = prec_nh4 - NH4_ADDUCT
        prec_h = m_neutral + PROTON
        cutoff = m_neutral + 1.02 if crop else prec_nh4 + 2.0
        kept = [(float(m), float(it)) for m, it in zip(sp["mz"], sp["it"])
                if math.isfinite(m) and math.isfinite(it) and 0 < m <= cutoff and it > 0]
        if not kept:
            # Fallback to lowest peaks if all above cutoff
            raw = [(float(m), float(it)) for m, it in zip(sp["mz"], sp["it"])
                   if math.isfinite(m) and math.isfinite(it) and m > 0 and it > 0]
            kept = raw[:4]
        sp2 = dict(sp)
        sp2["mz"] = [p[0] for p in kept]
        sp2["it"] = [p[1] for p in kept]
        sp2["prec"] = prec_h
        sp2["adduct"] = "[M+H]+"
        sp2["mode"] = "positive"
        if override_ce == "sum":
            sp2["ce_ev"] = None
            sp2["ce_orig"] = None
            sp2["ce_units"] = None
            sp2["ce"] = None
        elif override_ce == "minus10":
            ce_v = sp.get("ce_ev")
            if ce_v:
                shifted = [max(10.0, float(c) - 10.0) for c in ce_v]
                sp2["ce_ev"] = shifted
                sp2["ce_orig"] = str(shifted[0])
                sp2["ce_units"] = "eV"
        elif isinstance(override_ce, (int, float)):
            sp2["ce_ev"] = [float(override_ce)]
            sp2["ce_orig"] = str(float(override_ce))
            sp2["ce_units"] = "eV"
        out.append(sp2)
    return out


def build_riken64_panel(identity_fn, scaf_fn, mol_fm_fn):
    import pandas as pd
    import pyarrow.parquet as pq

    arch_dir = next(p.parent for p in INPUT.rglob("koushik_stock.csv") if "msg-sodium-riken-v80-archive" in str(p))
    bridge_pq = next(p for p in INPUT.rglob("test.parquet") if "msg-sodium-riken-bridge" in str(p))
    prep_dir = next(p.parent for p in INPUT.rglob("*") if "harmonized-msg-sodium-prep" in str(p) and p.is_file())
    train_pq = next(p for p in INPUT.rglob("train.parquet") if "enveda-casmi26" in str(p).lower())

    stock = {}
    with (arch_dir / "koushik_stock.csv").open() as f:
        for row in csv.DictReader(f):
            stock[row["molecule_id"]] = [s for s in row["smiles"].split(";") if s]

    bridge_df = pd.read_parquet(bridge_pq)
    print(f"RIKEN64 bridge rows={len(bridge_df)}, mols={bridge_df.molecule_id.nunique()}", flush=True)
    print("Prep dir files:", sorted(p.name for p in prep_dir.iterdir()), flush=True)

    # Match bridge spectra back to train.parquet to obtain exact labels & scaffolds
    # Check if prep_dir has a json/parquet mapping, otherwise match by spectrum_id or (precursor_mz, top peaks)
    spec_by_mid = defaultdict(list)
    sids = set()
    for r in bridge_df.itertuples(index=False):
        sp = dict(
            spectrum_id=str(r.spectrum_id),
            mz=[float(x) for x in r.ms2_mzs],
            it=[float(x) for x in r.ms2_normalized_intensities],
            prec=float(r.precursor_mz),
            adduct=str(r.adduct),
            mode=str(r.ionization_mode),
            instrument=str(r.instrument_type),
            ce_ev=[float(x) for x in r.collision_energy_ev] if r.collision_energy_ev is not None and len(r.collision_energy_ev) else None,
            ce_orig=str(r.collision_energy_orig) if r.collision_energy_orig is not None else None,
            ce_units=str(r.collision_energy_orig_units) if r.collision_energy_orig_units is not None else None,
        )
        spec_by_mid[str(r.molecule_id)].append(sp)
        sids.add(str(r.spectrum_id))

    # Build peak-signature lookup for bridge scans in case spectrum_id was anonymized
    def sig_of(prec, mzs, its):
        top = sorted(zip(mzs, its), key=lambda x: (-x[1], x[0]))[:6]
        return (round(float(prec), 3), tuple(round(float(m), 2) for m, _ in top))

    sig_to_mid = {}
    for mid, sps in spec_by_mid.items():
        for sp in sps:
            sig_to_mid[sig_of(sp["prec"], sp["mz"], sp["it"])] = mid

    truth_by_mid = {}
    pf = pq.ParquetFile(train_pq)
    t_names = set(pf.schema_arrow.names)
    print("train.parquet arrow columns:", sorted(t_names), flush=True)
    # Also check msg_sodium_projection.json for exact alias -> truth_smiles / row mapping!
    proj_p = prep_dir / "msg_sodium_projection.json"
    if proj_p.is_file():
        proj = json.loads(proj_p.read_bytes())
        sample_k = next(iter(proj.keys())) if isinstance(proj, dict) and proj else None
        if sample_k:
            print("msg_sodium_projection sample entry keys:", list(proj[sample_k].keys()) if isinstance(proj[sample_k], dict) else type(proj[sample_k]), flush=True)
        for mid in stock:
            rec = proj.get(mid) if isinstance(proj, dict) else None
            if isinstance(rec, dict):
                for f_smi in ("truth_smiles", "normalized_smiles", "smiles"):
                    if rec.get(f_smi):
                        truth_by_mid[mid] = str(rec[f_smi])
                        break
    smi_col = next(c for c in ("normalized_smiles", "smiles", "canonical_smiles") if c in t_names)
    mz_col = next(c for c in ("ms2_mzs", "mzs") if c in t_names)
    it_col = next(c for c in ("ms2_normalized_intensities", "intensities", "ms2_intensities") if c in t_names)
    cols = [c for c in ("spectrum_id", smi_col, "adduct", "precursor_mz", mz_col, it_col, "ingest_lib") if c in t_names]
    has_sid = "spectrum_id" in cols
    sid_to_mid = {sp["spectrum_id"]: mid for mid, sps in spec_by_mid.items() for sp in sps}
    if len(truth_by_mid) < len(stock):
        for batch in pf.iter_batches(batch_size=32768, columns=cols):
            df = batch.to_pandas()
            sub = df[df["adduct"] == "[M+Na]+"]
            if sub.empty:
                continue
            for r in sub.itertuples(index=False):
                smi = str(getattr(r, smi_col))
                if has_sid:
                    sid = str(getattr(r, "spectrum_id"))
                    if sid in sid_to_mid:
                        truth_by_mid[sid_to_mid[sid]] = smi
                        continue
                sg = sig_of(r.precursor_mz, getattr(r, mz_col), getattr(r, it_col))
                if sg in sig_to_mid and sig_to_mid[sg] not in truth_by_mid:
                    truth_by_mid[sig_to_mid[sg]] = smi
            if len(truth_by_mid) == len(stock):
                break

    print(f"RIKEN64 matched truths: {len(truth_by_mid)} / {len(stock)}", flush=True)
    # Sanity check stock MRR@25
    cases = {}
    for mid, slate in sorted(stock.items()):
        if mid not in truth_by_mid:
            continue
        tsmi = truth_by_mid[mid]
        tid = identity_fn(tsmi)
        scaf = scaf_fn(tsmi)
        forms = [mol_fm_fn(s)[0] or "" for s in slate]
        cnt = Counter(forms)
        cands = list(dict.fromkeys(s for s, f in zip(slate, forms) if f and cnt[f] >= 2))
        st_rank = next((i + 1 for i, s in enumerate(slate) if identity_fn(s) == tid), 0)
        cases[mid] = dict(
            mid=mid, slate=slate, formulas=forms, cands=cands, spectra=spec_by_mid[mid],
            truth_smi=tsmi, truth_id=tid, scaffold=scaf, stock_rank=st_rank,
            prec=float(spec_by_mid[mid][0]["prec"]),
        )
    stock_mrr = sum(rr25(c["stock_rank"]) for c in cases.values()) / max(1, len(cases))
    print(f"RIKEN64 verified stock MRR@25 = {stock_mrr:.6f} (expected ~0.601679)", flush=True)

    # Assign wrong-spectrum donor (nearest mass within 10 Da, different scaffold)
    for mid, c in cases.items():
        donors = [
            (abs(other["prec"] - c["prec"]), omid, other["spectra"])
            for omid, other in cases.items()
            if omid != mid and other["scaffold"] != c["scaffold"] and abs(other["prec"] - c["prec"]) <= 10.0
        ]
        if donors:
            donors.sort(key=lambda x: (x[0], x[1]))
            # Keep recipient conditioning (prec, adduct, instrument, ce), swap ONLY peaks
            donor_sps = donors[0][2]
            wrong_sps = []
            for idx_s, sp in enumerate(c["spectra"]):
                dsp = donor_sps[idx_s % len(donor_sps)]
                wsp = dict(sp)
                wsp["mz"] = list(dsp["mz"])
                wsp["it"] = list(dsp["it"])
                wrong_sps.append(wsp)
            c["wrong_spectra"] = wrong_sps
            c["wrong_gap_da"] = float(donors[0][0])
        else:
            c["wrong_spectra"] = None
            c["wrong_gap_da"] = None
    return cases


def build_train_panels(stores, identity_fn, scaf_fn, mol_fm_fn):
    """Build strict scaffold-disjoint [M+Na]+ (timsTOF/QTOF/Orbitrap) and [M+NH4]+ (timsTOF/QTOF) panels."""
    import pyarrow.parquet as pq
    train_pq = next(p for p in INPUT.rglob("train.parquet") if "enveda-casmi26" in str(p).lower())
    pf = pq.ParquetFile(train_pq)
    schema_names = pf.schema_arrow.names
    print("train.parquet columns:", schema_names, flush=True)
    wanted = [c for c in (
        "molecule_id", "spectrum_id", "normalized_smiles", "inchikey14", "adduct",
        "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev",
        "collision_energy_orig", "collision_energy_orig_units", "ms2_mzs",
        "ms2_normalized_intensities", "ingest_lib", "data_source", "source"
    ) if c in schema_names]

    def instr_bucket(inst):
        t = (inst or "").lower()
        if "timstof" in t: return "timsTOF"
        if any(k in t for k in ("orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive", "ft-icr", "fticr")):
            return "Orbitrap"
        if "tof" in t: return "QTOF"
        return "other"

    na_by_mol = defaultdict(list)      # (bucket, ik14) -> list of rows
    nh4_by_mol = defaultdict(list)     # (bucket, ik14) -> list of rows
    mh_by_mol = defaultdict(list)      # (bucket, ik14) -> list of [M+H]+ rows (for NH4 oracle check)
    smiles_by_ik = {}

    for batch in pf.iter_batches(batch_size=32768, columns=wanted):
        df = batch.to_pandas()
        # Compliance: strictly drop ANY NIST row
        for col in ("ingest_lib", "data_source", "source"):
            if col in df.columns:
                mask_nist = df[col].astype(str).str.lower().str.contains("nist", na=False)
                df = df[~mask_nist]
        sub = df[df["adduct"].isin(["[M+Na]+", "[M+NH4]+", "[M+H]+"])]
        if sub.empty:
            continue
        for r in sub.itertuples(index=False):
            mode = str(getattr(r, "ionization_mode", "positive") or "").lower()
            if mode not in ("positive", "pos", "1", "+"):
                continue
            mzs = getattr(r, "ms2_mzs", None)
            its = getattr(r, "ms2_normalized_intensities", None)
            if mzs is None or its is None or len(mzs) < 5 or len(mzs) != len(its):
                continue
            prec = float(getattr(r, "precursor_mz", 0.0))
            if not math.isfinite(prec) or prec < 100.0 or prec > 950.0:
                continue
            smi = str(getattr(r, "normalized_smiles", "") or "")
            if not smi or "." in smi:
                continue
            ik = str(getattr(r, "inchikey14", "") or "")
            if len(ik) != 14:
                continue
            inst_raw = str(getattr(r, "instrument_type", "") or "")
            bkt = instr_bucket(inst_raw)
            lib = str(getattr(r, "ingest_lib", "") or "").lower()
            raw_ce = getattr(r, "collision_energy_ev", None)
            ce_ev = [float(x) for x in raw_ce] if (raw_ce is not None and len(raw_ce)) else None
            raw_ce_orig = getattr(r, "collision_energy_orig", None)
            ce_orig = str(raw_ce_orig) if raw_ce_orig is not None else None
            raw_ce_units = getattr(r, "collision_energy_orig_units", None)
            ce_units = str(raw_ce_units) if raw_ce_units is not None else None
            sp = dict(
                mz=[float(x) for x in mzs], it=[float(x) for x in its], prec=prec,
                adduct=str(r.adduct), mode="positive", instrument=inst_raw,
                ce_ev=ce_ev, ce_orig=ce_orig, ce_units=ce_units, lib=lib,
            )
            if r.adduct == "[M+Na]+":
                # Keep timsTOF only from enveda-180, QTOF/Orbitrap from non-enveda/all
                if bkt == "timsTOF" and "enveda" in lib:
                    na_by_mol[("timsTOF_e180", ik)].append(sp)
                    smiles_by_ik[ik] = smi
                elif bkt == "QTOF" and "enveda" not in lib:
                    na_by_mol[("QTOF_ext", ik)].append(sp)
                    smiles_by_ik[ik] = smi
                elif bkt == "Orbitrap":
                    na_by_mol[("Orbitrap_ext", ik)].append(sp)
                    smiles_by_ik[ik] = smi
            elif r.adduct == "[M+NH4]+":
                if bkt == "timsTOF" and "enveda" in lib:
                    nh4_by_mol[("timsTOF_e180", ik)].append(sp)
                    smiles_by_ik[ik] = smi
                elif bkt == "QTOF" and "enveda" not in lib:
                    nh4_by_mol[("QTOF_ext", ik)].append(sp)
                    smiles_by_ik[ik] = smi
            elif r.adduct == "[M+H]+":
                if bkt == "timsTOF" and "enveda" in lib:
                    if len(mh_by_mol[("timsTOF_e180", ik)]) < 3:
                        mh_by_mol[("timsTOF_e180", ik)].append(sp)
                elif bkt == "QTOF" and "enveda" not in lib:
                    if len(mh_by_mol[("QTOF_ext", ik)]) < 3:
                        mh_by_mol[("QTOF_ext", ik)].append(sp)

    print("Raw non-NIST candidate counts:",
          {k: sum(1 for bk, _ in na_by_mol if bk == k) for k in ("timsTOF_e180", "QTOF_ext", "Orbitrap_ext")},
          "NH4:", {k: sum(1 for bk, _ in nh4_by_mol if bk == k) for k in ("timsTOF_e180", "QTOF_ext")},
          flush=True)

    def select_cohort(by_mol, bucket, limit, adduct_shift, extra_mh=None):
        # Deterministic SHA256 ordering over ik14, strict 1 molecule per generic Murcko scaffold
        keys = sorted(
            [ik for bk, ik in by_mol if bk == bucket],
            key=lambda ik: hashlib.sha256(f"CASMI26-SUBD-{bucket}-{ik}".encode()).digest(),
        )
        seen_scafs = set()
        cases = {}
        for ik in keys:
            if len(cases) >= limit:
                break
            smi = smiles_by_ik[ik]
            form, mass, ha = mol_fm_fn(smi)
            if form is None or ha < 10 or ha > 55:
                continue
            scaf = scaf_fn(smi)
            if scaf in seen_scafs:
                continue
            # Pick up to 3 diverse-CE clean scans (prefer singleton 20/40/60 eV)
            sps = by_mol[(bucket, ik)]
            valid_sps = [s for s in sps if abs((s["prec"] - adduct_shift) - mass) <= max(0.01, s["prec"] * 15e-6)]
            if not valid_sps:
                continue
            # Prefer singleton eV 20, 40, 60
            by_ce = {}
            for s in valid_sps:
                ce_key = round(s["ce_ev"][0], 1) if (s["ce_ev"] and len(s["ce_ev"]) == 1) else -1.0
                if ce_key not in by_ce or len(s["mz"]) > len(by_ce[ce_key]["mz"]):
                    by_ce[ce_key] = s
            chosen = []
            for target_ce in (20.0, 40.0, 60.0):
                if target_ce in by_ce:
                    chosen.append(by_ce[target_ce])
            if not chosen:
                chosen = sorted(by_ce.values(), key=lambda s: -len(s["mz"]))[:2]
            # Build 25-candidate same-formula PubChem popularity pool
            pool = query_same_formula_pool(stores, mass, form, smi, identity_fn, mol_fm_fn, pool_size=25)
            if pool is None:
                continue
            seen_scafs.add(scaf)
            mid = f"{bucket}_{ik}"
            mh_scans = None
            if extra_mh is not None and (bucket, ik) in extra_mh:
                mh_scans = extra_mh[(bucket, ik)][:3]
            cases[mid] = dict(
                mid=mid, bucket=bucket, ik14=ik, truth_smi=smi, truth_id=pool["truth_id"],
                scaffold=scaf, formula=form, neutral_mass=mass, prec=float(chosen[0]["prec"]),
                spectra=chosen, mh_spectra=mh_scans,
                cands=pool["cands"], base_scores=pool["base_scores"], priors=pool["priors"],
                prior_rank=pool["truth_rank"],
            )
        # Assign wrong-spectrum donor (same bucket, different scaffold, nearest mass within 15 Da)
        for mid, c in cases.items():
            donors = [
                (abs(o["prec"] - c["prec"]), omid, o["spectra"])
                for omid, o in cases.items()
                if omid != mid and o["scaffold"] != c["scaffold"] and abs(o["prec"] - c["prec"]) <= 15.0
            ]
            if not donors:
                donors = [
                    (abs(o["prec"] - c["prec"]), omid, o["spectra"])
                    for omid, o in cases.items()
                    if omid != mid and o["scaffold"] != c["scaffold"]
                ]
            donors.sort(key=lambda x: (x[0], x[1]))
            d_sps = donors[0][2]
            wrong_sps = []
            for i_s, sp in enumerate(c["spectra"]):
                dsp = d_sps[i_s % len(d_sps)]
                wsp = dict(sp)
                wsp["mz"] = list(dsp["mz"])
                wsp["it"] = list(dsp["it"])
                wrong_sps.append(wsp)
            c["wrong_spectra"] = wrong_sps
            c["wrong_donor_prec"] = float(d_sps[0]["prec"])
            c["wrong_gap_da"] = float(donors[0][0])
        return cases

    na_cases = {}
    for bkt, lim in (("timsTOF_e180", 40), ("QTOF_ext", 35), ("Orbitrap_ext", 35)):
        sub = select_cohort(na_by_mol, bkt, lim, NA_ADDUCT)
        print(f"D2a cohort {bkt}: {len(sub)} unique-scaffold [M+Na]+ cases", flush=True)
        na_cases.update(sub)

    nh4_cases = {}
    for bkt, lim in (("timsTOF_e180", 40), ("QTOF_ext", 30)):
        sub = select_cohort(nh4_by_mol, bkt, lim, NH4_ADDUCT, extra_mh=mh_by_mol)
        n_mh = sum(1 for c in sub.values() if c["mh_spectra"])
        print(f"D2b cohort {bkt}: {len(sub)} unique-scaffold [M+NH4]+ cases (paired real [M+H]+: {n_mh})", flush=True)
        nh4_cases.update(sub)

    return na_cases, nh4_cases


def main():
    t0 = time.time()
    bootstrap_metric_rdkit()
    from rdkit import rdBase
    print("Metric RDKit:", rdBase.rdkitVersion, flush=True)
    identity_fn, scaf_fn, mol_fm_fn = make_identity_tools()

    ice_pkg, gl_pkg, wheels_dir = locate_model_packages()
    print(f"ICE={ice_pkg}\nGL={gl_pkg}\nWHEELS={wheels_dir}", flush=True)
    ice_mod = load_module(ice_pkg / "fuse.py", "ice_fuse")
    gl_mod = load_module(gl_pkg / "gl_fuse.py", "gl_fuse")

    work = Path("/tmp/subd_d2ab_work")
    work.mkdir(parents=True, exist_ok=True)
    site_dir = work / "ice_site"
    preseed_site(ice_pkg, site_dir)
    print(f"Offline site preseeded in {time.time() - t0:.1f}s", flush=True)

    # 1. Build all three panels
    riken_cases = build_riken64_panel(identity_fn, scaf_fn, mol_fm_fn)
    stores = load_pubchem_stores()
    na_cases, nh4_cases = build_train_panels(stores, identity_fn, scaf_fn, mol_fm_fn)

    # 2. Assemble ONE unified request batch so GPU cache reuses every (smiles, adduct, instr, ce)!
    requests = []

    # --- D2a-1: RIKEN64 [M+Na]+ ---
    for mid, c in riken_cases.items():
        if not c["cands"]:
            continue
        requests.append(dict(mid=f"riken:{mid}:real", cands=c["cands"], spectra=c["spectra"]))
        requests.append(dict(mid=f"riken:{mid}:shift", cands=c["cands"], spectra=shift_spectra(c["spectra"])))
        if c["wrong_spectra"]:
            requests.append(dict(mid=f"riken:{mid}:wrong", cands=c["cands"], spectra=c["wrong_spectra"]))

    # --- D2a-2: Multi-instrument [M+Na]+ ---
    for mid, c in na_cases.items():
        requests.append(dict(mid=f"na:{mid}:real", cands=c["cands"], spectra=c["spectra"]))
        requests.append(dict(mid=f"na:{mid}:shift", cands=c["cands"], spectra=shift_spectra(c["spectra"])))
        requests.append(dict(mid=f"na:{mid}:wrong", cands=c["cands"], spectra=c["wrong_spectra"]))

    # --- D2b: [M+NH4]+ Deammoniated Pseudo-[M+H]+ Multi-CE Sweep ---
    for mid, c in nh4_cases.items():
        # Crop m/z <= M_neutral + 1.02 Da & relabel [M+H]+
        for ce in (20.0, 40.0, 60.0):
            tag = f"ce{int(ce)}"
            requests.append(dict(mid=f"nh4:{mid}:real_{tag}", cands=c["cands"], spectra=deammoniate_spectra(c["spectra"], crop=True, override_ce=ce)))
            requests.append(dict(mid=f"nh4:{mid}:shift_{tag}", cands=c["cands"], spectra=deammoniate_spectra(shift_spectra(c["spectra"]), crop=True, override_ce=ce)))
            # Wrong donor spectrum cropped to donor neutral mass + 1.02 Da!
            d_m_neutral = c["wrong_donor_prec"] - NH4_ADDUCT
            w_cropped = []
            for sp in c["wrong_spectra"]:
                kept = [(m, it) for m, it in zip(sp["mz"], sp["it"]) if 0 < m <= d_m_neutral + 1.02 and it > 0]
                if not kept:
                    kept = [(m, it) for m, it in zip(sp["mz"], sp["it"]) if m > 0 and it > 0][:4]
                sp2 = dict(sp)
                sp2["mz"], sp2["it"] = [p[0] for p in kept], [p[1] for p in kept]
                sp2["prec"] = c["neutral_mass"] + PROTON
                sp2["adduct"] = "[M+H]+"
                sp2["mode"] = "positive"
                sp2["ce_ev"] = [ce]
                sp2["ce_orig"] = str(ce)
                sp2["ce_units"] = "eV"
                w_cropped.append(sp2)
            requests.append(dict(mid=f"nh4:{mid}:wrong_{tag}", cands=c["cands"], spectra=w_cropped))
        # Native CE & CE-10 & Sum & Uncropped ablation
        requests.append(dict(mid=f"nh4:{mid}:real_native", cands=c["cands"], spectra=deammoniate_spectra(c["spectra"], crop=True, override_ce=None)))
        requests.append(dict(mid=f"nh4:{mid}:real_minus10", cands=c["cands"], spectra=deammoniate_spectra(c["spectra"], crop=True, override_ce="minus10")))
        requests.append(dict(mid=f"nh4:{mid}:real_sum", cands=c["cands"], spectra=deammoniate_spectra(c["spectra"], crop=True, override_ce="sum")))
        requests.append(dict(mid=f"nh4:{mid}:uncropped_sum", cands=c["cands"], spectra=deammoniate_spectra(c["spectra"], crop=False, override_ce="sum")))
        if c["mh_spectra"]:
            requests.append(dict(mid=f"nh4:{mid}:measured_mh", cands=c["cands"], spectra=c["mh_spectra"]))

    print(f"Total unified forward requests: {len(requests)} (elapsed {time.time() - t0:.1f}s)", flush=True)

    # 3. Run ICEBERG and GLACIER on CUDA!
    t_ice = time.time()
    ice_scores = ice_mod.run_ice(
        str(ice_pkg), requests, workdir=str(work / "ice_work"),
        device="cuda", budget_s=4500.0, site=str(site_dir), extra_args=["--any-rdkit"],
    )
    print(f"ICEBERG finished in {time.time() - t_ice:.1f}s, keys={len(ice_scores)}", flush=True)

    t_gl = time.time()
    gl_scores = gl_mod.run_gl(
        str(gl_pkg), requests, workdir=str(work / "gl_work"),
        device="cuda", budget_s=4500.0, site=str(site_dir), wheels=str(wheels_dir), extra_args=["--any-rdkit"],
    )
    print(f"GLACIER finished in {time.time() - t_gl:.1f}s, keys={len(gl_scores)}", flush=True)

    # 4. Evaluate D2a-1: RIKEN64 Native [M+Na]+
    riken_rows = []
    for mid, c in sorted(riken_cases.items()):
        slate, forms = c["slate"], c["formulas"]
        base_s = [1.0 / (i + 1) for i in range(len(slate))]
        row = dict(mid=mid, scaffold=c["scaffold"], stock=c["stock_rank"], has_wrong=bool(c["wrong_spectra"]))
        for arm in ("real", "shift", "wrong"):
            key = f"riken:{mid}:{arm}"
            ic = ice_scores.get(key, {})
            gl = gl_scores.get(key, {})
            for name, dicts, lams in (
                ("ice_05", [ic], [0.5]),
                ("gl_05", [gl], [0.5]),
                ("dual_05", [ic, gl], [0.5, 0.5]),
                ("dual_025", [ic, gl], [0.25, 0.25]),
                ("dual_10", [ic, gl], [1.0, 1.0]),
            ):
                if arm == "wrong" and not c["wrong_spectra"]:
                    row[f"{arm}_{name}"] = c["stock_rank"]
                    continue
                order = gl_mod.rerank_multi(slate, None, base_s, forms, dicts, lams, top_n=25, min_covered=2)
                reranked = [slate[i] for i in order]
                row[f"{arm}_{name}"] = next((i + 1 for i, s in enumerate(reranked) if identity_fn(s) == c["truth_id"]), 0)
            # Head-protected variant (keep slot 1 fixed, rerank slots 2..25)
            if arm == "wrong" and not c["wrong_spectra"]:
                row[f"{arm}_dual_05_headprot"] = c["stock_rank"]
            else:
                order_tail = gl_mod.rerank_multi(slate[1:], None, base_s[1:], forms[1:], [ic, gl], [0.5, 0.5], top_n=24, min_covered=2)
                reranked_hp = [slate[0]] + [slate[1 + i] for i in order_tail]
                row[f"{arm}_dual_05_headprot"] = next((i + 1 for i, s in enumerate(reranked_hp) if identity_fn(s) == c["truth_id"]), 0)
        riken_rows.append(row)

    riken_wrong_sub = [r for r in riken_rows if r["has_wrong"]]
    d2a_riken = dict(
        n=len(riken_rows),
        n_with_wrong=len(riken_wrong_sub),
        stock=eval_arm(riken_rows, "stock"),
        arms={
            k: eval_arm(riken_rows, f"real_{k}")
            for k in ("ice_05", "gl_05", "dual_05", "dual_025", "dual_10", "dual_05_headprot")
        },
        shift_dual_05=eval_arm(riken_rows, "shift_dual_05"),
        wrong_dual_05=eval_arm(riken_wrong_sub, "wrong_dual_05"),
        contrasts=dict(
            dual05_vs_stock=paired_scaffold_ci(riken_rows, "real_dual_05", "stock"),
            dual05_headprot_vs_stock=paired_scaffold_ci(riken_rows, "real_dual_05_headprot", "stock"),
            ice05_vs_stock=paired_scaffold_ci(riken_rows, "real_ice_05", "stock"),
            gl05_vs_stock=paired_scaffold_ci(riken_rows, "real_gl_05", "stock"),
            dual05_vs_shift=paired_scaffold_ci(riken_rows, "real_dual_05", "shift_dual_05"),
            dual05_vs_wrong=paired_scaffold_ci(riken_wrong_sub, "real_dual_05", "wrong_dual_05"),
        ),
    )
    print("D2a-1 RIKEN64 [M+Na]+ summary:", json.dumps(d2a_riken["contrasts"], indent=2), flush=True)

    # 5. Evaluate D2a-2: Multi-Instrument Scaffold-Disjoint [M+Na]+
    def score_pool_variants(cands, base_scores, truth_id, ic_dict, gl_dict, rr8_dict=None):
        ic_v = [ic_dict.get(s) for s in cands]
        gl_v = [gl_dict.get(s) for s in cands]
        zb = z_norm(base_scores)
        zi = z_norm(ic_v)
        zg = z_norm(gl_v)
        zr = z_norm([rr8_dict.get(s, 0.0) for s in cands]) if rr8_dict else [0.0] * len(cands)
        out = {}
        specs = {
            "pure_ice": zi,
            "pure_gl": zg,
            "pure_dual": [0.5 * a + 0.5 * b for a, b in zip(zi, zg)],
            "exp355_dual05": [b + 0.5 * i + 0.5 * g for b, i, g in zip(zb, zi, zg)],
            "prior_ice05": [b + 0.5 * i for b, i in zip(zb, zi)],
            "prior_gl05": [b + 0.5 * g for b, g in zip(zb, zg)],
            "prior_dual10": [b + 1.0 * i + 1.0 * g for b, i, g in zip(zb, zi, zg)],
        }
        if rr8_dict is not None:
            specs["pure_rr8"] = zr
            specs["pure_dual_rr8"] = [0.45 * i + 0.45 * g + 0.25 * r for i, g, r in zip(zi, zg, zr)]
            specs["prior_dual_rr8"] = [b + 0.5 * i + 0.5 * g + 0.25 * r for b, i, g, r in zip(zb, zi, zg, zr)]
            specs["prior_rr8"] = [b + 0.35 * r for b, r in zip(zb, zr)]
        for name, sc in specs.items():
            order = sorted(range(len(cands)), key=lambda idx: (-sc[idx], idx))
            rk = next((pos + 1 for pos, idx in enumerate(order) if identity_fn(cands[idx]) == truth_id), 0)
            out[name] = rk
        return out

    na_rows = []
    for mid, c in sorted(na_cases.items()):
        row = dict(mid=mid, bucket=c["bucket"], scaffold=c["scaffold"], prior=c["prior_rank"])
        for arm in ("real", "shift", "wrong"):
            key = f"na:{mid}:{arm}"
            res = score_pool_variants(c["cands"], c["base_scores"], c["truth_id"], ice_scores.get(key, {}), gl_scores.get(key, {}))
            for k, v in res.items():
                row[f"{arm}_{k}"] = v
        na_rows.append(row)

    d2a_multi = {}
    for cohort_name, subset in [
        ("all", na_rows),
        ("timsTOF_e180", [r for r in na_rows if r["bucket"] == "timsTOF_e180"]),
        ("QTOF_ext", [r for r in na_rows if r["bucket"] == "QTOF_ext"]),
        ("Orbitrap_ext", [r for r in na_rows if r["bucket"] == "Orbitrap_ext"]),
    ]:
        d2a_multi[cohort_name] = dict(
            n=len(subset),
            prior=eval_arm(subset, "prior"),
            real_pure_ice=eval_arm(subset, "real_pure_ice"),
            real_pure_gl=eval_arm(subset, "real_pure_gl"),
            real_pure_dual=eval_arm(subset, "real_pure_dual"),
            real_exp355_dual05=eval_arm(subset, "real_exp355_dual05"),
            real_prior_dual10=eval_arm(subset, "real_prior_dual10"),
            shift_pure_dual=eval_arm(subset, "shift_pure_dual"),
            shift_exp355_dual05=eval_arm(subset, "shift_exp355_dual05"),
            wrong_pure_dual=eval_arm(subset, "wrong_pure_dual"),
            wrong_exp355_dual05=eval_arm(subset, "wrong_exp355_dual05"),
            contrasts=dict(
                exp355_vs_prior=paired_scaffold_ci(subset, "real_exp355_dual05", "prior"),
                exp355_vs_shift=paired_scaffold_ci(subset, "real_exp355_dual05", "shift_exp355_dual05"),
                exp355_vs_wrong=paired_scaffold_ci(subset, "real_exp355_dual05", "wrong_exp355_dual05"),
                pure_dual_vs_shift=paired_scaffold_ci(subset, "real_pure_dual", "shift_pure_dual"),
                pure_dual_vs_wrong=paired_scaffold_ci(subset, "real_pure_dual", "wrong_pure_dual"),
                pure_ice_vs_wrong=paired_scaffold_ci(subset, "real_pure_ice", "wrong_pure_ice"),
                pure_gl_vs_wrong=paired_scaffold_ci(subset, "real_pure_gl", "wrong_pure_gl"),
            ),
        )
    print("D2a-2 Multi-Instrument [M+Na]+ timsTOF contrast:", json.dumps(d2a_multi["timsTOF_e180"]["contrasts"], indent=2), flush=True)

    # 6. Evaluate D2b: [M+NH4]+ Deammoniated Pseudo-[M+H]+ Multi-CE Sweep + RR8
    def agg_ce(scores_dict, prefix, cands, mode="mean"):
        out = {}
        for s in cands:
            vals = []
            for ce in (20, 40, 60):
                v = scores_dict.get(f"{prefix}_ce{ce}", {}).get(s)
                if v is not None and math.isfinite(v):
                    vals.append(float(v))
            if vals:
                out[s] = (sum(vals) / len(vals)) if mode == "mean" else max(vals)
            else:
                out[s] = None
        return out

    nh4_rows = []
    for mid, c in sorted(nh4_cases.items()):
        cands = c["cands"]
        # Compute RR8 bond cleavage features for real, shift, wrong cropped spectra
        real_crop = deammoniate_spectra(c["spectra"], crop=True)
        shift_crop = deammoniate_spectra(shift_spectra(c["spectra"]), crop=True)
        d_m_neutral = c["wrong_donor_prec"] - NH4_ADDUCT
        wrong_crop = []
        for sp in c["wrong_spectra"]:
            kept = [(m, it) for m, it in zip(sp["mz"], sp["it"]) if 0 < m <= d_m_neutral + 1.02 and it > 0]
            if not kept:
                kept = [(m, it) for m, it in zip(sp["mz"], sp["it"]) if m > 0 and it > 0][:4]
            wsp = dict(sp)
            wsp["mz"], wsp["it"] = [p[0] for p in kept], [p[1] for p in kept]
            wsp["prec"] = c["neutral_mass"] + PROTON
            wrong_crop.append(wsp)

        rr8_real = rr8_score_candidates(cands, real_crop, adduct_mass=PROTON)
        rr8_shift = rr8_score_candidates(cands, shift_crop, adduct_mass=PROTON)
        rr8_wrong = rr8_score_candidates(cands, wrong_crop, adduct_mass=PROTON)

        row = dict(mid=mid, bucket=c["bucket"], scaffold=c["scaffold"], prior=c["prior_rank"], has_mh=bool(c["mh_spectra"]))
        # Multi-CE sweep (mean & max of 20/40/60) for real, shift, wrong
        for arm, rr8_d in (("real", rr8_real), ("shift", rr8_shift), ("wrong", rr8_wrong)):
            for agg_mode in ("mean", "max"):
                ic_agg = agg_ce(ice_scores, f"nh4:{mid}:{arm}", cands, mode=agg_mode)
                gl_agg = agg_ce(gl_scores, f"nh4:{mid}:{arm}", cands, mode=agg_mode)
                res = score_pool_variants(cands, c["base_scores"], c["truth_id"], ic_agg, gl_agg, rr8_d)
                for k, v in res.items():
                    row[f"{arm}_sweep_{agg_mode}_{k}"] = v
        # Individual energies & ablations
        for tag in ("real_ce20", "real_ce40", "real_ce60", "real_native", "real_minus10", "real_sum", "uncropped_sum"):
            key = f"nh4:{mid}:{tag}"
            res = score_pool_variants(cands, c["base_scores"], c["truth_id"], ice_scores.get(key, {}), gl_scores.get(key, {}), rr8_real)
            for k, v in res.items():
                row[f"{tag}_{k}"] = v
        if c["mh_spectra"]:
            key = f"nh4:{mid}:measured_mh"
            rr8_mh = rr8_score_candidates(cands, c["mh_spectra"], adduct_mass=PROTON)
            res = score_pool_variants(cands, c["base_scores"], c["truth_id"], ice_scores.get(key, {}), gl_scores.get(key, {}), rr8_mh)
            for k, v in res.items():
                row[f"measured_mh_{k}"] = v
        nh4_rows.append(row)

    d2b_summary = {}
    for cohort_name, subset in [
        ("all", nh4_rows),
        ("timsTOF_e180", [r for r in nh4_rows if r["bucket"] == "timsTOF_e180"]),
        ("QTOF_ext", [r for r in nh4_rows if r["bucket"] == "QTOF_ext"]),
        ("paired_with_measured_mh", [r for r in nh4_rows if r["has_mh"]]),
    ]:
        blk = dict(
            n=len(subset),
            prior=eval_arm(subset, "prior"),
            arms={
                "sweep_mean_pure_ice": eval_arm(subset, "real_sweep_mean_pure_ice"),
                "sweep_mean_pure_gl": eval_arm(subset, "real_sweep_mean_pure_gl"),
                "sweep_mean_pure_dual": eval_arm(subset, "real_sweep_mean_pure_dual"),
                "sweep_mean_pure_rr8": eval_arm(subset, "real_sweep_mean_pure_rr8"),
                "sweep_mean_pure_dual_rr8": eval_arm(subset, "real_sweep_mean_pure_dual_rr8"),
                "sweep_mean_prior_dual": eval_arm(subset, "real_sweep_mean_exp355_dual05"),
                "sweep_mean_prior_dual_rr8": eval_arm(subset, "real_sweep_mean_prior_dual_rr8"),
                "sweep_max_pure_dual": eval_arm(subset, "real_sweep_max_pure_dual"),
                "sweep_max_prior_dual_rr8": eval_arm(subset, "real_sweep_max_prior_dual_rr8"),
                "ce20_pure_dual": eval_arm(subset, "real_ce20_pure_dual"),
                "ce40_pure_dual": eval_arm(subset, "real_ce40_pure_dual"),
                "ce60_pure_dual": eval_arm(subset, "real_ce60_pure_dual"),
                "native_ce_pure_dual": eval_arm(subset, "real_native_pure_dual"),
                "minus10_ce_pure_dual": eval_arm(subset, "real_minus10_pure_dual"),
                "sum_pure_dual": eval_arm(subset, "real_sum_pure_dual"),
                "uncropped_sum_pure_dual": eval_arm(subset, "uncropped_sum_pure_dual"),
                "shift_sweep_mean_pure_dual": eval_arm(subset, "shift_sweep_mean_pure_dual"),
                "shift_sweep_mean_prior_dual_rr8": eval_arm(subset, "shift_sweep_mean_prior_dual_rr8"),
                "wrong_sweep_mean_pure_dual": eval_arm(subset, "wrong_sweep_mean_pure_dual"),
                "wrong_sweep_mean_prior_dual_rr8": eval_arm(subset, "wrong_sweep_mean_prior_dual_rr8"),
            },
            contrasts=dict(
                sweep_mean_prior_dual_vs_prior=paired_scaffold_ci(subset, "real_sweep_mean_exp355_dual05", "prior"),
                sweep_mean_prior_dual_rr8_vs_prior=paired_scaffold_ci(subset, "real_sweep_mean_prior_dual_rr8", "prior"),
                sweep_mean_prior_dual_rr8_vs_shift=paired_scaffold_ci(subset, "real_sweep_mean_prior_dual_rr8", "shift_sweep_mean_prior_dual_rr8"),
                sweep_mean_prior_dual_rr8_vs_wrong=paired_scaffold_ci(subset, "real_sweep_mean_prior_dual_rr8", "wrong_sweep_mean_prior_dual_rr8"),
                sweep_mean_pure_dual_vs_shift=paired_scaffold_ci(subset, "real_sweep_mean_pure_dual", "shift_sweep_mean_pure_dual"),
                sweep_mean_pure_dual_vs_wrong=paired_scaffold_ci(subset, "real_sweep_mean_pure_dual", "wrong_sweep_mean_pure_dual"),
                sweep_mean_pure_rr8_vs_shift=paired_scaffold_ci(subset, "real_sweep_mean_pure_rr8", "shift_sweep_mean_pure_rr8"),
                cropped_sum_vs_uncropped_sum=paired_scaffold_ci(subset, "real_sum_pure_dual", "uncropped_sum_pure_dual"),
            ),
        )
        if cohort_name == "paired_with_measured_mh" and subset:
            blk["measured_mh_pure_dual"] = eval_arm(subset, "measured_mh_pure_dual")
            blk["measured_mh_prior_dual_rr8"] = eval_arm(subset, "measured_mh_prior_dual_rr8")
            blk["contrasts"]["pseudo_vs_measured_mh_pure"] = paired_scaffold_ci(subset, "real_sweep_mean_pure_dual", "measured_mh_pure_dual")
        d2b_summary[cohort_name] = blk

    print("D2b [M+NH4]+ ALL contrasts:", json.dumps(d2b_summary["all"]["contrasts"], indent=2), flush=True)

    result = dict(
        status="COMPLETE",
        elapsed_seconds=round(time.time() - t0, 1),
        rdkit_metric=rdBase.rdkitVersion,
        d2a_riken64=d2a_riken,
        d2a_multi_instrument=d2a_multi,
        d2b_ammonium_pseudo_h=d2b_summary,
    )
    RESULT_FILE.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved:", RESULT_FILE, flush=True)


if __name__ == "__main__":
    main()
