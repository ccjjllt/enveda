# ===== Wave-206: Clean 0.532 Upstream + 56-Ch V18 Markov RRKM56 + Murcko-Aware Dual W205+W206 + Guarded soft_R1 + Unclipped W3_5fwd_asinh_m5 + Hardened ext2 =====
W206_ON = True
W206_POLICY = "w206a_main"  # "w206a_main", "w206b_hedge", or "w206c_keep1"

W206_POLICY_SPECS = {
    "w206a_main":  {"keep1": False, "r1_guard": "G1_fam3",       "w_r1": 0.95, "same_formula_only": False, "ext2_mode": "raw",      "max_add": 5, "use_adapt_wlog": True, "allow_taut_dedup": True},
    "w206b_hedge": {"keep1": False, "r1_guard": "G2_fam4_or_hi", "w_r1": 0.95, "same_formula_only": True,  "ext2_mode": "hardened", "max_add": 5, "use_adapt_wlog": True, "allow_taut_dedup": True},
    "w206c_keep1": {"keep1": True,  "r1_guard": "none",          "w_r1": 0.0,  "same_formula_only": True,  "ext2_mode": "hardened", "max_add": 5, "use_adapt_wlog": True, "allow_taut_dedup": True},
}

W206_SIGMA_REF_CAL = 0.177751
W206_SIGMA_REF_RAW = 0.192166
W206_V18_BS = 48

# Preserve compatibility aliases
W205_ON = W206_ON
W205_POLICY = W206_POLICY
W204_ON = W206_ON
W204_POLICY = W206_POLICY

W204_LIB_SHIELD_TAU = 0.80
W204_WIDE_CAP = 25
W204_WIDE_CLIP_LO = -3.5
W204_WIDE_CLIP_HI = 4.0
W204_NPX_GATE = 0.25
W204_WIDE_PW = 0.65

W204_FIORA_FT_WEIGHT = 0.80  # 0.20 * FIORA-OS + 0.80 * w198a_ep4
W204_FIORA_TOL = 0.02

W204_JN3_CUTOFF_HOURS = 6.20
W204_DAG_CUTOFF_HOURS = 7.90
W204_END_HOURS = 8.65

W204_DAG_MAX_FRAGS = 192
W204_V10_BS = 128
W204_V9_BS = 128
W204_V7_CHUNK_K = 32
W204_V14_BS = 64

W202_ISO_BS = 64
W202_SGX_BS = 16
W202_SGX_CHUNK = 45
W202_FIORA_BS = 64
W202_DREAMS_BS = 32
W202_DAG_BS = 96
W202_CHUNK_MOLS = 40

# Preserve compatibility aliases used in copied Stage 1-5 blocks
W203_LIB_SHIELD_TAU = W204_LIB_SHIELD_TAU
W203_WIDE_CAP = W204_WIDE_CAP
W203_WIDE_CLIP_LO = W204_WIDE_CLIP_LO
W203_WIDE_CLIP_HI = W204_WIDE_CLIP_HI
W203_FIORA_FT_WEIGHT = W204_FIORA_FT_WEIGHT
W203_FIORA_TOL = W204_FIORA_TOL
W203_END_HOURS = W204_END_HOURS


def _w203_load_mod(name: str, path: str):
    import importlib.util
    import sys
    from pathlib import Path

    parent_dir = str(Path(path).resolve().parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    sp = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod


def _w203_safe_torch_load(path):
    import pathlib
    import torch

    orig_wp = getattr(pathlib, "WindowsPath", None)
    pl = getattr(pathlib, "_local", None)
    orig_pl_wp = getattr(pl, "WindowsPath", None) if pl is not None else None
    try:
        pathlib.WindowsPath = pathlib.PosixPath
        if pl is not None:
            pl.WindowsPath = pathlib.PosixPath
        return torch.load(str(path), map_location="cpu", weights_only=False)
    finally:
        if orig_wp is not None:
            pathlib.WindowsPath = orig_wp
        if pl is not None and orig_pl_wp is not None:
            pl.WindowsPath = orig_pl_wp


def _w203_is_dag_safe(smi: str, cache=None) -> tuple:
    s = str(smi).strip()
    if cache is not None and s in cache:
        return cache[s]
    if not s or "." in s:
        res = (False, "dot_or_empty")
        if cache is not None:
            cache[s] = res
        return res
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(s)
        if mol is None:
            res = (False, "invalid_smiles")
        else:
            na = int(mol.GetNumAtoms())
            nb = int(mol.GetNumBonds())
            ri = mol.GetRingInfo()
            nr = int(ri.NumRings())
            if na > 55 or nb > 60 or nr > 7:
                res = (False, f"size(na={na},nb={nb},nr={nr})")
            else:
                atom_rings = [set(r) for r in ri.AtomRings()]
                bond_rings = [set(r) for r in ri.BondRings()]
                m_rings = len(atom_rings)
                res = (True, "ok")
                if m_rings > 1:
                    visited = [False] * m_rings
                    for i in range(m_rings):
                        if visited[i]:
                            continue
                        stack = [i]
                        visited[i] = True
                        comp_cnt = 0
                        comp_bonds = set()
                        while stack:
                            cur = stack.pop()
                            comp_cnt += 1
                            comp_bonds.update(bond_rings[cur])
                            for j in range(m_rings):
                                if not visited[j] and (atom_rings[cur] & atom_rings[j]):
                                    visited[j] = True
                                    stack.append(j)
                        if comp_cnt > 5 or len(comp_bonds) > 30:
                            res = (False, f"fused_ring(comp={comp_cnt},bonds={len(comp_bonds)})")
                            break
    except Exception:
        res = (False, "exc")
    if cache is not None:
        cache[s] = res
    return res


def _w205_zvec(vals):
    import numpy as _np
    arr = _np.asarray(vals, dtype=_np.float64)
    ok = _np.isfinite(arr)
    if int(ok.sum()) < 2:
        return _np.zeros(len(arr), dtype=_np.float64)
    mu = float(arr[ok].mean())
    sd = float(arr[ok].std())
    if sd <= 1e-8:
        return _np.zeros(len(arr), dtype=_np.float64)
    return _np.where(ok, (arr - mu) / sd, 0.0)


def _w205_comb_exact(pairs, size: int):
    import numpy as _np
    num = _np.zeros(size, dtype=_np.float64)
    den = 0.0
    for arr, active, wt in pairs:
        if not active:
            continue
        v = _np.asarray(arr, dtype=_np.float64)
        if _np.all(_np.isfinite(v)) and float(_np.std(v)) > 1e-8:
            num += float(wt) * v
            den += float(wt)
    if den <= 1e-8:
        return _np.zeros(size, dtype=_np.float64)
    return _w205_zvec(num / den)


def _w205_gelu(z):
    import math as _m
    import numpy as _np
    return 0.5 * z * (1.0 + _np.tanh(_m.sqrt(2.0 / _m.pi) * (z + 0.044715 * (z ** 3))))


def _w205_load_meta_weights(meta_path=None):
    from pathlib import Path as _P
    import numpy as _np
    cands = []
    if meta_path is not None:
        cands.append(_P(meta_path))
    cands.append(_P("/kaggle/input/enveda-075-w206-meta-weights/w205_pure_meta_weights.npz"))
    cands.append(_P("/kaggle/input/enveda-075-w205-meta-weights/w205_pure_meta_weights.npz"))
    cands.extend(sorted(_P("/kaggle/input").glob("*/w205_pure_meta_weights.npz")))
    mp = next((p for p in cands if p.is_file()), None)
    assert mp is not None, f"Missing w205_pure_meta_weights.npz in {cands}"
    z = _np.load(str(mp))
    n_s2 = int(z["n_s2"][0])
    n_s5 = int(z["n_s5"][0])
    s2_keys = ("d_model", "w_in", "b_in", "w_q", "b_q", "w_k", "b_k", "w_v", "b_v", "tan_bias", "sf_bias", "w_post", "b_post", "w_out", "b_out")
    s5_keys = ("w1", "b1", "w2", "b2", "w3", "b3")
    s2_models = [
        {k: (z[f"s2_{i}__{k}"].astype(_np.int32) if k == "d_model" else z[f"s2_{i}__{k}"].astype(_np.float32)) for k in s2_keys}
        for i in range(n_s2)
    ]
    s5_models = [
        {k: z[f"s5_{i}__{k}"].astype(_np.float32) for k in s5_keys}
        for i in range(n_s5)
    ]
    return s2_models, s5_models


def _w205_predict_chem_pure(wd, x_one, T_one, SF_one):
    import math as _m
    import numpy as _np
    x64 = _np.asarray(x_one, dtype=_np.float64)
    d_m = float(wd["d_model"][0])
    h = _w205_gelu(x64 @ wd["w_in"].T + wd["b_in"])
    q = h @ wd["w_q"].T + wd["b_q"]
    k = h @ wd["w_k"].T + wd["b_k"]
    v = h @ wd["w_v"].T + wd["b_v"]
    lg = (q @ k.T) / _m.sqrt(d_m) + float(wd["tan_bias"][0]) * T_one + float(wd["sf_bias"][0]) * SF_one
    _np.fill_diagonal(lg, -1e4)
    lg -= _np.max(lg, axis=1, keepdims=True)
    aw = _np.exp(lg)
    aw /= _np.maximum(_np.sum(aw, axis=1, keepdims=True), 1e-12)
    h_nei = aw @ v
    hc = _w205_gelu(_np.concatenate([h, h - h_nei], axis=-1) @ wd["w_post"].T + wd["b_post"])
    return ((h + 0.55 * hc) @ wd["w_out"].T + wd["b_out"]).ravel()


def _w205_predict_antisym_pair(wd, diff, sf):
    import numpy as _np
    def _raw(d_arr):
        z = _np.concatenate([d_arr, sf], axis=-1).astype(_np.float64)
        h1 = _w205_gelu(z @ wd["w1"].T + wd["b1"])
        h2 = _w205_gelu(h1 @ wd["w2"].T + wd["b2"])
        return (h2 @ wd["w3"].T + wd["b3"]).ravel()
    return _raw(diff) - _raw(-diff)


def _w205_score_pairwise_bt(wd, x_one, sf_one, rival_w):
    import numpy as _np
    K = x_one.shape[0]
    diffs = (x_one[:, None, :] - x_one[None, :, :]).reshape(K * K, -1)
    sfs = sf_one.reshape(K * K, 1)
    logits = _w205_predict_antisym_pair(wd, diffs, sfs).reshape(K, K)
    probs = 1.0 / (1.0 + _np.exp(-_np.clip(logits, -20.0, 20.0)))
    _np.fill_diagonal(probs, 0.0)
    sf_w = _np.where(sf_one > 0.5, 1.0, 0.35)
    _np.fill_diagonal(sf_w, 0.0)
    w_mat = sf_w * rival_w[None, :]
    den = _np.maximum(_np.sum(w_mat, axis=1), 1e-9)
    return _w205_zvec(_np.sum(probs * w_mat, axis=1) / den)


def _w205_tanimoto_diffusion_2step(sig_vec, T_mat, SF_mat, alpha: float = 0.22, steps: int = 2):
    import numpy as _np
    K = len(sig_vec)
    aff = _np.power(_np.clip(T_mat.astype(_np.float64), 0.0, 1.0), 1.5) * (1.0 + 0.5 * SF_mat.astype(_np.float64))
    rs = aff.sum(axis=1, keepdims=True)
    P_T = _np.where(rs > 1e-8, aff / _np.maximum(rs, 1e-8), 0.0)
    for k_i in range(K):
        if float(rs[k_i, 0]) <= 1e-8:
            P_T[k_i, k_i] = 1.0
    lg = _w205_zvec(sig_vec)
    lg -= _np.max(lg)
    p = _np.exp(lg)
    p /= _np.sum(p)
    for _ in range(steps):
        p = (1.0 - alpha) * p + alpha * (p @ P_T.T)
    return _w205_zvec(_np.log(_np.maximum(p, 1e-12)))


def _w206_load_meta_weights(meta_path=None):
    from pathlib import Path as _P
    import numpy as _np
    cands = []
    if meta_path is not None:
        cands.append(_P(meta_path))
    cands.append(_P("/kaggle/input/enveda-075-w206-meta-weights/w206_pure_meta_weights.npz"))
    cands.extend(sorted(_P("/kaggle/input").glob("*/w206_pure_meta_weights.npz")))
    mp = next((p for p in cands if p.is_file()), None)
    assert mp is not None, f"Missing w206_pure_meta_weights.npz in {cands}"
    z = _np.load(str(mp))
    n_s2 = int(z["n_s2"][0])
    n_s5 = int(z["n_s5"][0])
    s2_keys = (
        "d_model", "w_in", "b_in", "w_q", "b_q", "w_k", "b_k", "w_v", "b_v",
        "tan_bias", "sf_bias", "sm_bias", "w_post", "b_post", "w_out", "b_out",
    )
    s5_keys = ("cand_dim", "h_dim", "w_odd", "w_gate", "b_gate", "w_out")
    s2_models = [
        {k: (z[f"s2_{i}__{k}"].astype(_np.int32) if k == "d_model" else z[f"s2_{i}__{k}"].astype(_np.float32)) for k in s2_keys}
        for i in range(n_s2)
    ]
    s5_models = [
        {k: (z[f"s5_{i}__{k}"].astype(_np.int32) if k in ("cand_dim", "h_dim") else z[f"s5_{i}__{k}"].astype(_np.float32)) for k in s5_keys}
        for i in range(n_s5)
    ]
    return s2_models, s5_models


def _w206_predict_chem_pure(wd, x_one, T_one, SF_one, SM_one):
    import math as _m
    import numpy as _np
    x64 = _np.asarray(x_one, dtype=_np.float64)
    d_m = float(wd["d_model"][0])
    h = _w205_gelu(x64 @ wd["w_in"].T + wd["b_in"])
    q = h @ wd["w_q"].T + wd["b_q"]
    k = h @ wd["w_k"].T + wd["b_k"]
    v = h @ wd["w_v"].T + wd["b_v"]
    lg = (
        (q @ k.T) / _m.sqrt(d_m)
        + float(wd["tan_bias"][0]) * T_one
        + float(wd["sf_bias"][0]) * SF_one
        + float(wd["sm_bias"][0]) * SM_one
    )
    _np.fill_diagonal(lg, -1e4)
    lg -= _np.max(lg, axis=1, keepdims=True)
    aw = _np.exp(lg)
    aw /= _np.maximum(_np.sum(aw, axis=1, keepdims=True), 1e-12)
    h_nei = aw @ v
    hc = _w205_gelu(_np.concatenate([h, h - h_nei], axis=-1) @ wd["w_post"].T + wd["b_post"])
    return ((h + 0.55 * hc) @ wd["w_out"].T + wd["b_out"]).ravel()


def _w206_predict_odd_pair(wd, d_ab, m_ab, rel3):
    import numpy as _np
    d64 = _np.asarray(d_ab, dtype=_np.float64)
    m64 = _np.asarray(m_ab, dtype=_np.float64)
    r64 = _np.asarray(rel3, dtype=_np.float64)
    h_odd = _np.tanh(d64 @ wd["w_odd"].T)
    sym_in = _np.concatenate([_np.abs(d64), m64, r64], axis=-1)
    gate_arg = _np.clip(sym_in @ wd["w_gate"].T + wd["b_gate"], -30.0, 30.0)
    g_even = 1.0 / (1.0 + _np.exp(-gate_arg))
    return ((h_odd * g_even) @ wd["w_out"].T).ravel()


def _w206_score_odd_bt(wd, x_one, T_one, SF_one, SM_one, rival_w):
    import numpy as _np
    K = x_one.shape[0]
    diffs = (x_one[:, None, :] - x_one[None, :, :]).reshape(K * K, -1)
    means = (0.5 * (x_one[:, None, :] + x_one[None, :, :])).reshape(K * K, -1)
    rel3 = _np.stack([T_one, SF_one, SM_one], axis=-1).reshape(K * K, 3)
    logits = _w206_predict_odd_pair(wd, diffs, means, rel3).reshape(K, K)
    probs = 1.0 / (1.0 + _np.exp(-_np.clip(logits, -20.0, 20.0)))
    _np.fill_diagonal(probs, 0.0)
    w_rel = 1.0 + 0.90 * SF_one + 0.50 * SM_one
    _np.fill_diagonal(w_rel, 0.0)
    w_mat = w_rel * rival_w[None, :]
    den = _np.maximum(_np.sum(w_mat, axis=1), 1e-9)
    return _w205_zvec(_np.sum(probs * w_mat, axis=1) / den)


def _w206_tanimoto_sm_diffusion(sig_vec, T_mat, SF_mat, SM_mat, alpha: float = 0.22, steps: int = 2, sm_w: float = 0.35):
    import numpy as _np
    K = len(sig_vec)
    aff = _np.power(_np.clip(T_mat.astype(_np.float64), 0.0, 1.0), 1.5) * (1.0 + 0.5 * SF_mat.astype(_np.float64) + sm_w * SM_mat.astype(_np.float64))
    rs = aff.sum(axis=1, keepdims=True)
    P_T = _np.where(rs > 1e-8, aff / _np.maximum(rs, 1e-8), 0.0)
    for k_i in range(K):
        if float(rs[k_i, 0]) <= 1e-8:
            P_T[k_i, k_i] = 1.0
    lg = _w205_zvec(sig_vec)
    lg -= _np.max(lg)
    p = _np.exp(lg)
    p /= _np.sum(p)
    for _ in range(steps):
        p = (1.0 - alpha) * p + alpha * (p @ P_T.T)
    return _w205_zvec(_np.log(_np.maximum(p, 1e-12)))


def _run_w205_cell():
    import contextlib
    import gc
    import importlib
    import json
    import math
    import multiprocessing as mp
    import os
    import re
    import shutil
    import subprocess
    import sys
    import tempfile
    import time
    import types
    import warnings
    from collections import defaultdict
    from pathlib import Path

    import numpy as np
    import pandas as pd

    worker_py = Path("/tmp/w204_mp_worker.py")
    worker_py.write_text(
        "\n".join([
            "import os",
            "os.environ.setdefault('OMP_NUM_THREADS', '1')",
            "os.environ.setdefault('MKL_NUM_THREADS', '1')",
            "import importlib.util, sys, types",
            "import numpy as np",
            "_MODS = {}",
            "def _load(name, path):",
            "    parent = os.path.dirname(os.path.abspath(path))",
            "    if parent not in sys.path:",
            "        sys.path.insert(0, parent)",
            "    sp = importlib.util.spec_from_file_location(name, path)",
            "    mod = importlib.util.module_from_spec(sp)",
            "    sys.modules[name] = mod",
            "    sp.loader.exec_module(mod)",
            "    return mod",
            "def _is_dag_safe_w(smi):",
            "    s = str(smi).strip()",
            "    if not s or '.' in s:",
            "        return False",
            "    from rdkit import Chem",
            "    mol = Chem.MolFromSmiles(s)",
            "    if mol is None:",
            "        return False",
            "    ri = mol.GetRingInfo()",
            "    if mol.GetNumAtoms() > 55 or mol.GetNumBonds() > 60 or ri.NumRings() > 7:",
            "        return False",
            "    ar = [set(r) for r in ri.AtomRings()]",
            "    br = [set(r) for r in ri.BondRings()]",
            "    m = len(ar)",
            "    if m > 1:",
            "        vis = [False] * m",
            "        for i in range(m):",
            "            if vis[i]: continue",
            "            st = [i]; vis[i] = True; cnt = 0; bset = set()",
            "            while st:",
            "                c = st.pop(); cnt += 1; bset.update(br[c])",
            "                for j in range(m):",
            "                    if not vis[j] and (ar[c] & ar[j]):",
            "                        vis[j] = True; st.append(j)",
            "            if cnt > 5 or len(bset) > 30:",
            "                return False",
            "    return True",
            "def init_iso(mod_path):",
            "    _MODS['iso'] = _load('w202_iso_pool', mod_path)",
            "def feat_iso(smi):",
            "    try:",
            "        return _MODS['iso'].featurize_molecule(smi)",
            "    except Exception:",
            "        return None",
            "def init_sgx(mod_path):",
            "    _MODS['sgx'] = _load('w202_sgx_pool', mod_path)",
            "def feat_sgx(smi):",
            "    try:",
            "        return _MODS['sgx'].featurize_molecule(smi)",
            "    except Exception:",
            "        return None",
            "def init_gsf(mod_path):",
            "    _MODS['gsf'] = _load('w202_gsf_pool', mod_path)",
            "def feat_gsf(smi):",
            "    try:",
            "        m = _MODS['gsf']",
            "        mol = m.canonical_parent(smi)",
            "        feat = m.fragment_features(mol)",
            "        counts = feat.pop('counts')",
            "        feat['hco'] = counts[:, [1, 6, 8]]",
            "        return feat",
            "    except Exception:",
            "        return None",
            "def init_dr(fp_bits_path):",
            "    from rdkit import Chem, RDLogger",
            "    from rdkit.Chem import rdFingerprintGenerator, MACCSkeys",
            "    RDLogger.DisableLog('rdApp.*')",
            "    g = rdFingerprintGenerator",
            "    gens = (",
            "        g.GetMorganGenerator(radius=2, fpSize=4096),",
            "        g.GetMorganGenerator(radius=3, fpSize=4096),",
            "        g.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen()),",
            "        g.GetRDKitFPGenerator(fpSize=2048, maxPath=6),",
            "        g.GetAtomPairGenerator(fpSize=2048),",
            "        g.GetTopologicalTorsionGenerator(fpSize=2048),",
            "    )",
            "    _MODS['dr'] = (Chem, gens, MACCSkeys, np.load(fp_bits_path))",
            "def feat_dr(smi):",
            "    Chem, gens, MACCSkeys, bits = _MODS['dr']",
            "    try:",
            "        mol = Chem.MolFromSmiles(str(smi))",
            "        if mol is None:",
            "            return None",
            "        parts = [gen.GetFingerprintAsNumPy(mol).astype(np.uint8) for gen in gens]",
            "        parts.append(np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.uint8))",
            "        raw = np.concatenate(parts)",
            "        return np.packbits(raw[bits].astype(np.uint8))",
            "    except Exception:",
            "        return None",
            "def init_npx(npx_path):",
            "    d = os.path.dirname(os.path.abspath(npx_path))",
            "    if d not in sys.path: sys.path.insert(0, d)",
            "    sys.modules.setdefault('train_physbreak', types.ModuleType('train_physbreak'))",
            "    m = _load('w204_npx_pool', npx_path); m._init_npx(); _MODS['npx'] = m",
            "def feat_npx(smi):",
            "    try:",
            "        v, ok = _MODS['npx'].extract_npx_features_one(smi)",
            "        return v if ok else None",
            "    except Exception: return None",
            "def init_pb(pf_path):",
            "    sys.modules.setdefault('train_physbreak', types.ModuleType('train_physbreak'))",
            "    from rdkit import Chem, RDLogger",
            "    RDLogger.DisableLog('rdApp.*')",
            "    _MODS['pb'] = (_load('w202_pb_feat_pool', pf_path), Chem)",
            "def feat_pb(smi):",
            "    pf, Chem = _MODS['pb']",
            "    s = str(smi).strip()",
            "    if not s or '.' in s:",
            "        return None",
            "    try:",
            "        mol = Chem.MolFromSmiles(s)",
            "        if mol is None or mol.GetNumAtoms() > 65 or mol.GetNumBonds() > 75 or mol.GetRingInfo().NumRings() > 9:",
            "            return None",
            "        return pf.prepare_candidate_phys(s)",
            "    except Exception:",
            "        return None",
            "def init_dag(cf_path, v10_dir, max_frags):",
            "    d_cf = os.path.dirname(os.path.abspath(cf_path))",
            "    for p in (d_cf, v10_dir):",
            "        if p not in sys.path:",
            "            sys.path.insert(0, p)",
            "    from rdkit import RDLogger",
            "    RDLogger.DisableLog('rdApp.*')",
            "    _MODS['dag'] = (_load('w202_cfgnn_pool', cf_path), int(max_frags))",
            "def feat_dag(smi):",
            "    cf, mf = _MODS['dag']",
            "    try:",
            "        if not _is_dag_safe_w(smi):",
            "            return None",
            "        return cf.prepare_comb_dag_mol(smi, max_atoms=96, max_frags=mf)",
            "    except Exception:",
            "        return None",
            "",
            "def init_jn3(v10_dir, need_v9, need_v7):",
            "    if v10_dir not in sys.path:",
            "        sys.path.insert(0, v10_dir)",
            "    from rdkit import Chem, RDLogger",
            "    from rdkit.Chem import rdMolDescriptors",
            "    RDLogger.DisableLog('rdApp.*')",
            "    k6 = _load('w203_jn3_v6k', os.path.join(v10_dir, 'v6_phys_kit.py'))",
            "    mk = _load('w203_jn3_mk', os.path.join(v10_dir, 'magma_v2_kit.py'))",
            "    _MODS['jn3'] = (k6, mk, Chem, rdMolDescriptors, bool(need_v9), bool(need_v7))",
            "def feat_jn3(smi):",
            "    k6, mk, Chem, rdMolDescriptors, need_v9, need_v7 = _MODS['jn3']",
            "    try:",
            "        s = str(smi)",
            "        g = k6.smiles_to_graph(s, max_atoms=96)",
            "        if g is None:",
            "            return None",
            "        na = int(g[0].shape[0])",
            "        fi255 = mk.enumerate_cleavage_v2(s, max_frags_out=255, return_masks=True)",
            "        fi256 = None",
            "        if need_v9:",
            "            fi256 = fi255 if (fi255 is None or len(fi255['mass']) < 255) else mk.enumerate_cleavage_v2(s, max_frags_out=256, return_masks=True)",
            "        fi0 = ft0 = None",
            "        if need_v7:",
            "            mol = Chem.MolFromSmiles(s)",
            "            if mol is not None:",
            "                form = rdMolDescriptors.CalcMolFormula(mol)",
            "                ft, _ = k6.parse_formula_targets([form])",
            "                ft0 = ft[0]",
            "                fi0 = fi255 if (fi255 is None or len(fi255['mass']) < 255) else mk.enumerate_cleavage_v2(s, return_masks=True)",
            "        return {'g': g, 'na': na, 'fi255': fi255, 'fi256': fi256, 'fi0': fi0, 'ft': ft0}",
            "    except Exception:",
            "        return None",
            "",
        ]),
        encoding="utf-8",
    )
    if "/tmp" not in sys.path:
        sys.path.insert(0, "/tmp")
    import w204_mp_worker

    w204_mp_worker = importlib.reload(w204_mp_worker)

    import torch
    import torch.nn.functional as F

    warnings.filterwarnings("ignore")
    t_cell0 = time.time()
    nb_t0 = globals().get("NB_T0")
    is_rerun = bool(globals().get("IS_RERUN"))
    if isinstance(nb_t0, (int, float)):
        left = W203_END_HOURS * 3600.0 - (time.time() - float(nb_t0))
        if left < 360.0:
            print(f"[w205] skipped: only {left:.1f}s budget left", flush=True)
            return

    def _find_one(filename: str, must_contain: str | None = None, max_depth: int = 10, strict_contain: bool = False) -> Path:
        root = Path("/kaggle/input")
        root_depth = len(root.parts)
        hits = []
        for dirpath, dirnames, filenames in os.walk(root):
            dp = Path(dirpath)
            if len(dp.parts) - root_depth >= max_depth:
                dirnames[:] = []
            if filename in filenames:
                cand = dp / filename
                if must_contain is None or must_contain.lower() in str(cand).lower():
                    hits.append(cand)
        if not hits and must_contain is not None and not strict_contain:
            return _find_one(filename, None, max_depth=max_depth, strict_contain=False)
        assert hits, f"Missing {filename} (filter={must_contain}) under /kaggle/input"
        hits.sort(key=lambda p: (len(p.parts), str(p)))
        return hits[0]

    iso_s2_path = _find_one("best_isorankx_s2.pt", "phase3-weights-v5")
    iso_s3_path = _find_one("best_isorankx_s3.pt", "phase3-weights-v5")
    iso_mod_path = _find_one("isorankx_model.py", "phase3-weights-v5")
    sgx_s1_path = _find_one("best_sgx_w174.pt", "phase3-weights-v5")
    sgx_s2_path = _find_one("best_sgx_w193c_s2.pt", "phase3-weights-v5")
    sgx_mod_path = _find_one("specgraphx_model.py", "phase3-weights-v5")
    gsf_ckpt_path = _find_one("best_gsf_w195b_s2026.pt", "phase3-weights-v5")
    gsf_mod_path = _find_one("graphspecformer_model.py", "phase3-weights-v5")
    fiora_zs_state = _find_one("fiora_OS_v1.0.0_state.pt", "casmi26-fiora-os-v1")
    fiora_ft_ckpt = _find_one("best_fiora_casmi26.pt", "phase3-weights-v5")
    fiora_root = fiora_zs_state.resolve().parent.parent

    dreams_ckpt_path = _find_one("dreamsfp_d3_full_s1.pt", "casmi26-dreamsfp-d3-full")
    dreams_mod_path = _find_one("dreams_model.py", "casmi26-dreamsfp-d3-full")
    fp_bits_path = _find_one("fp_bits.npy", "casmi26-fold-safe-fpnet")

    pb_bundle_path = _find_one("physbreak_v1_bundle.pt", "casmi26-physbreak-isomer-v1")
    pb_feat_path = _find_one("physbreak_features.py", "casmi26-physbreak-isomer-v1")
    pb_mod_path = _find_one("physbreak_model.py", "casmi26-physbreak-isomer-v1")
    v14_mod_path = _find_one("ms_edge_attn_dag_v14.py", "casmi26-physbreak-isomer-v1")
    v14_best_path = _find_one("best_cv_v14_timsnp_dag.pt", "casmi26-physbreak-isomer-v1")
    v14_final_path = _find_one("final_v14_timsnp_dag.pt", "casmi26-physbreak-isomer-v1")
    v18_mod_path = _find_one("ms_rrkm56_cascade_v18.py", "casmi26-physbreak-isomer-v1")
    v18_best_path = _find_one("best_cv_v18_rrkm56.pt", "casmi26-physbreak-isomer-v1")
    v18_final_path = _find_one("final_v18_rrkm56.pt", "casmi26-physbreak-isomer-v1")
    npx_mod_path = _find_one("npx_features_and_train.py", "casmi26-physbreak-isomer-v1")
    smarts_mod_path = _find_one("smarts_biotransform.py", "casmi26-physbreak-isomer-v1")

    v12a_path = _find_one("v12_ep18_best.pt", "casmi26-gen-v12-rrkm")
    v12b_path = _find_one("v12b_ep14_best.pt", "casmi26-gen-v12-rrkm")
    v12c_path = _find_one("v12c_ep24_final.pt", "casmi26-gen-v12-rrkm")
    rrkm_path = _find_one("rrkm_v1_ep20_best.pt", "casmi26-gen-v12-rrkm")
    v12_timsft_path = _find_one("v12_timsft_best.pt", "w202-timsft-weights")
    rrkm_timsft_path = _find_one("rrkm_timsft_best.pt", "w202-timsft-weights")
    cfgnn_path = _find_one("comb_frag_gnn_kit.py", "casmi26-gen-v12-rrkm")
    v12_mod_path = _find_one("ms_gen_fwd_dag_v12.py", "casmi26-gen-v12-rrkm")
    v10_kit_path = _find_one("v10_fwdfrag_kit.py", "casmi26-scorer-v10-fwdfrag", strict_contain=True)
    v10_best_path = _find_one("best_validation_v10_fwdfrag.pt", "casmi26-scorer-v10-fwdfrag", strict_contain=True)
    v10_s9_path = _find_one("v10ours_s9.pt", "v10ours")
    v10_s10_path = _find_one("v10ours_s10.pt", "v10ours")
    v9_kit_path = _find_one("v9_fwdfrag_kit.py", "casmi26-scorer-v9-fwdfrag", strict_contain=True)
    v9_final_path = _find_one("final_v9_fwdfrag.pt", "casmi26-scorer-v9-fwdfrag", strict_contain=True)
    v7x_kit_path = _find_one("v7_xinst_kit.py", "scorer-v7")
    v7c_kit_path = _find_one("v7_crossphys_kit.py", "scorer-v7")
    v7x_best_path = _find_one("final_model.pt", "v7_g_xinst_best", strict_contain=True)
    v7x_final_path = _find_one("final_model.pt", "v7_g_xinst_final", strict_contain=True)
    v7c_best_path = _find_one("best_validation_crossphys.pt", "scorer-v7")
    v7c_final_path = _find_one("final_crossphys.pt", "scorer-v7")
    w205_meta_path = _find_one("w205_pure_meta_weights.npz", "w206-meta-weights")
    w206_meta_path = _find_one("w206_pure_meta_weights.npz", "w206-meta-weights")
    w205_s2_models, w205_s5_models = _w205_load_meta_weights(w205_meta_path)
    w206_s2_models, w206_s5_models = _w206_load_meta_weights(w206_meta_path)
    assert len(w205_s2_models) == 12 and len(w205_s5_models) == 8, (len(w205_s2_models), len(w205_s5_models))
    assert len(w206_s2_models) == 12 and len(w206_s5_models) == 8, (len(w206_s2_models), len(w206_s5_models))

    assert len(np.load(fp_bits_path)) == 10226

    iso_mod = _w203_load_mod("w202_isorankx_model", str(iso_mod_path))
    sgx_mod = _w203_load_mod("w202_specgraphx_model", str(sgx_mod_path))
    gsf_mod = _w203_load_mod("w202_graphspecformer_model", str(gsf_mod_path))
    dreams_mod = _w203_load_mod("w202_dreams_model", str(dreams_mod_path))
    sys.modules.setdefault("train_physbreak", types.ModuleType("train_physbreak"))
    pb_feat_mod = _w203_load_mod("w202_physbreak_features", str(pb_feat_path))
    pb_net_mod = _w203_load_mod("w202_physbreak_model", str(pb_mod_path))
    v14_p_dir = str(pb_bundle_path.resolve().parent)
    if v14_p_dir not in sys.path:
        sys.path.insert(0, v14_p_dir)
    npx_mod = _w203_load_mod("w204_npx_mod", str(npx_mod_path))
    smarts_mod = _w203_load_mod("w204_smarts_mod", str(smarts_mod_path))

    site_dir = Path("/tmp/fiora_site")
    site_dir.mkdir(parents=True, exist_ok=True)
    pure_whls = [str(w) for w in sorted(fiora_root.rglob("*.whl")) if "py3-none-any" in w.name]
    if pure_whls and not (site_dir / ".w202_ok").is_file():
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(site_dir), *pure_whls],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"FIORA wheel install failed: {r.stderr[-400:]}")
        (site_dir / ".w202_ok").write_text("ok\n")
    if str(site_dir) not in sys.path:
        sys.path.insert(0, str(site_dir))

    fm_hits = sorted(fiora_root.rglob("FioraModel.py"), key=lambda p: (len(p.parts), str(p)))
    assert fm_hits, f"FioraModel.py missing under {fiora_root}"
    fiora_src_dir = str(fm_hits[0].resolve().parent.parent.parent)
    if fiora_src_dir not in sys.path:
        sys.path.insert(0, fiora_src_dir)

    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    k14_cache = {}
    dag_topo_cache = {}

    def _key14(smi: str):
        s = str(smi).strip()
        if s in k14_cache:
            return k14_cache[s]
        try:
            m = Chem.MolFromSmiles(s)
            ik = Chem.MolToInchiKey(m)[:14] if m is not None else None
        except Exception:
            ik = None
        k14_cache[s] = ik
        return ik

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None

    @contextlib.contextmanager
    def _math_sdp_ctx():
        if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                yield
        else:
            with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                yield

    _DR_ADDUCT_LIST = [
        "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
        "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
        "[M+Li]+", "[M-H2O]+", "[M]+", "[M+2H]2+", "[M+3H]3+",
        "[M+H+Na]2+", "[M+HNa]2+", "[M+2Na]2+", "[M+2Na-H]+", "[M+Ca]2+",
        "[M+CH3OH+H]+", "[M+CH3CN+H]+", "[M+CH3CN+Na]+", "[M+C2H4N]+", "[M+CH5O]+",
        "[M-H2N]+", "[M-NH3+H]+", "[M-H5O3]+", "[M-CH3]+", "[M+H-CH3]+",
        "[M-2H]-", "[M-2H]2-", "[M-H2]2-", "[M]-", "[M+HCOO]-",
        "[M+C2H4O2-H]-", "[M+CH3COO]-", "[M+Br]-", "[M+Na-2H]-", "[M+K-2H]-",
        "[M+Na-H2]-", "[M+K-H2]-", "[M-CH3]-", "[M-C3H6NO2]-", "[M+C2F3O2]-",
        "[M+CF3COO]-", "[2M+H]+", "[2M+Na]+", "[2M+K]+", "[2M+NH4]+",
        "[2M+Ca]2+", "[2M-H]-", "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Na-2H]-",
        "[2M+Cl]-", "[3M+H]+", "[3M+Na]+", "[3M-H]-", "<unk>",
    ]
    _DR_ADDUCT_IX = {a: i for i, a in enumerate(_DR_ADDUCT_LIST)}

    def _dr_adduct_index(a: str) -> int:
        return _DR_ADDUCT_IX.get(str(a), _DR_ADDUCT_IX["<unk>"])

    def _dr_prep_peaks(mz, it, prec_mz, max_peaks=160, floor=1e-3):
        mz = np.asarray(mz, np.float64)
        it = np.asarray(it, np.float64)
        if len(mz) == 0 or not np.isfinite(prec_mz):
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        keep = np.isfinite(mz) & np.isfinite(it) & (mz <= prec_mz + 2.0) & (mz > 0.0) & (it > 0.0)
        mz, it = mz[keep], it[keep]
        if len(mz) == 0 or float(it.max()) <= 0.0:
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        it = it / float(it.max())
        keep = it >= floor
        mz, it = mz[keep], it[keep]
        if len(mz) > max_peaks:
            sel = np.argsort(-it)[:max_peaks]
            mz, it = mz[sel], it[sel]
        o = np.argsort(mz)
        return mz[o].astype(np.float32), np.sqrt(it[o]).astype(np.float32)

    def _dr_merge_spectra(pairs, mz_tol=0.005):
        mzs, its = [], []
        for mz, it in pairs:
            mz = np.asarray(mz, np.float64)
            it = np.asarray(it, np.float64)
            ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
            mz, it = mz[ok], it[ok]
            if len(mz) == 0 or float(it.max()) <= 0.0:
                continue
            mzs.append(mz)
            its.append(it / float(it.max()))
        if not mzs:
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        mz = np.concatenate(mzs)
        it = np.concatenate(its)
        o = np.argsort(mz)
        mz, it = mz[o], it[o]
        keep = np.ones(len(mz), bool)
        last = 0
        for j in range(1, len(mz)):
            if mz[j] - mz[last] < mz_tol:
                if it[j] >= it[last]:
                    keep[last] = False
                    last = j
                else:
                    keep[j] = False
            else:
                last = j
        return mz[keep].astype(np.float32), it[keep].astype(np.float32)

    def _dr_collate(items, dev):
        B = len(items)
        N = max(1, max(len(x["mz"]) for x in items))
        mz = np.zeros((B, N), np.float32)
        it = np.zeros((B, N), np.float32)
        pad = np.ones((B, N), bool)
        for i, x in enumerate(items):
            n = len(x["mz"])
            mz[i, :n] = x["mz"]
            it[i, :n] = x["it"]
            pad[i, :n] = False
            if n == 0:
                pad[i, 0] = False
        _t = lambda a, dt: torch.as_tensor(np.asarray(a, dt), device=dev)
        return (
            _t(mz, np.float32), _t(it, np.float32), _t(pad, bool),
            _t([x["prec"] for x in items], np.float32),
            _t([x["adduct_ix"] for x in items], np.int64),
            _t([x["ce"] for x in items], np.float32),
            _t([x["ce_known"] for x in items], np.float32),
            _t([x["n_merged"] / 4.0 for x in items], np.float32),
            _t([x["mode"] for x in items], np.float32),
        )

    def _parse_ce_arr(ce_val):
        if ce_val is None:
            return np.zeros(0, dtype=np.float64)
        try:
            a = np.atleast_1d(np.asarray(ce_val, dtype=np.float64)).ravel()
            return a[np.isfinite(a) & (a > 0.0)]
        except Exception:
            return np.zeros(0, dtype=np.float64)

    def _parse_ce_iso(ce_ev) -> float:
        vals = _parse_ce_arr(ce_ev)
        return float(vals.mean()) if len(vals) > 0 else float("nan")

    def _parse_ce_v12(ce_val):
        vals = _parse_ce_arr(ce_val)
        if len(vals) == 0:
            return 30.0, 0.0, 0.0, 0.0
        if len(vals) == 1:
            return float(vals[0]), 1.0, 0.0, 0.0
        sp = float(vals.max() - vals.min())
        return float(vals.mean()), 1.0, (1.0 if sp > 1.5 else 0.0), sp

    def _energy_ev_fiora(ce_ev) -> float:
        try:
            vals = np.atleast_1d(np.asarray(ce_ev, dtype=float))
            if len(vals) == 0 or not np.isfinite(vals).all():
                return 40.0
            ev = float(vals.mean())
            return ev if (np.isfinite(ev) and 1.0 < ev <= 100.0) else 40.0
        except Exception:
            return 40.0

    def _clean_spec_fiora(mz, it, prec, floor=0.01, topk=150):
        mz = np.asarray(mz, dtype=np.float64).ravel()
        it = np.asarray(it, dtype=np.float64).ravel()
        if len(mz) != len(it) or not np.isfinite(prec):
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        kp = np.isfinite(mz) & (mz > 0.0) & (mz <= prec + 1.0) & np.isfinite(it) & (it > 0.0)
        mz, it = mz[kp], it[kp]
        if len(it) == 0:
            return mz, it
        kp2 = it >= floor * float(it.max())
        mz, it = mz[kp2], it[kp2]
        if len(it) > topk:
            o = np.argsort(-it)[:topk]
            mz, it = mz[o], it[o]
        o = np.argsort(mz)
        return mz[o], it[o]

    def _clean_spec_iso(mz, it):
        mz = np.asarray(mz, dtype=np.float32).ravel()
        it = np.asarray(it, dtype=np.float32).ravel()
        if len(mz) != len(it) or len(mz) == 0:
            return None
        kp = np.isfinite(mz) & (mz > 0.0) & np.isfinite(it) & (it > 0.0)
        mz, it = mz[kp], it[kp]
        n_orig = int(len(mz))
        if n_orig == 0:
            return None
        o = np.argsort(-it, kind="stable")[:64]
        k = len(o)
        pmz = np.zeros(64, dtype=np.float32)
        pit = np.zeros(64, dtype=np.float32)
        pmask = np.zeros(64, dtype=bool)
        pmz[:k] = mz[o]
        it_k = np.maximum(it[o], 0.0)
        mx = float(it_k.max())
        if mx > 0.0:
            it_k = it_k / mx
        pit[:k] = it_k
        pmask[:k] = pmz[:k] > 0.0
        return pmz, pit, pmask, n_orig

    comp = globals().get("COMP")
    test_parquet_path = Path(str(comp)) / "test.parquet"
    te = pd.read_parquet(
        test_parquet_path,
        columns=[
            "molecule_id", "adduct", "ionization_mode", "instrument_type",
            "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
        ],
    )

    iso_specs, sgx_specs, gsf_specs, fiora_specs, dr_specs, raw_specs = {}, {}, {}, {}, {}, {}
    pos_spec_mids, neg_spec_mids = set(), set()
    for r in te.itertuples(index=False):
        mid = str(r.molecule_id)
        add = str(r.adduct).strip()
        prec = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")
        is_neg = ("neg" in str(r.ionization_mode).lower()) or add.endswith("-")
        if is_neg:
            neg_spec_mids.add(mid)
        else:
            pos_spec_mids.add(mid)

        iso_pk = _clean_spec_iso(r.ms2_mzs, r.ms2_normalized_intensities)
        if iso_pk is not None and np.isfinite(prec) and prec > 0.0:
            pmz, pit, pmask, n_orig = iso_pk
            aid = iso_mod.parse_adduct(add)
            ion_m = iso_mod.parse_ion_mode(r.ionization_mode, aid)
            inst_i = iso_mod.parse_instrument(r.instrument_type)
            ce_v = iso_mod.ce_bspline_6(_parse_ce_iso(r.collision_energy_ev))
            iso_specs.setdefault(mid, []).append((pmz, pit, pmask, np.float32(prec), aid, ion_m, inst_i, ce_v, n_orig))

        if np.isfinite(prec) and prec > 0.0 and r.ms2_mzs is not None and r.ms2_normalized_intensities is not None:
            mzs_raw = np.asarray(r.ms2_mzs, dtype=np.float64)
            its_raw = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            if len(mzs_raw) > 0 and len(mzs_raw) == len(its_raw):
                raw_specs.setdefault(mid, []).append({
                    "mzs": mzs_raw,
                    "intensities": its_raw,
                    "precursor_mz": prec,
                    "adduct": add,
                    "ionization_mode": str(r.ionization_mode),
                    "instrument_type": str(r.instrument_type),
                    "collision_energy_ev": r.collision_energy_ev,
                })
                pm_d, pi_d = _dr_prep_peaks(mzs_raw, its_raw, prec)
                if len(pm_d) > 0:
                    dr_specs.setdefault(mid, []).append({
                        "mzs": mzs_raw, "ints": its_raw, "pm": pm_d, "pi": pi_d,
                        "prec": prec, "add": add, "mode_str": str(r.ionization_mode), "ce_val": r.collision_energy_ev,
                    })

            pk_s, ln_s, mt_s, aid_s, iid_s, ft_s = sgx_mod.extract_spectrum_features(
                r.ms2_mzs, r.ms2_normalized_intensities, prec, add,
                r.ionization_mode, r.collision_energy_ev, None, r.instrument_type,
            )
            if ln_s > 0:
                sgx_specs.setdefault(mid, []).append((pk_s, ln_s, mt_s, aid_s, iid_s, ft_s))

            pk_g, mt_g, aid_g, iid_g = gsf_mod.extract_spectrum_features(
                r.ms2_mzs, r.ms2_normalized_intensities, prec, add,
                r.ionization_mode, r.collision_energy_ev, None, r.instrument_type,
            )
            if pk_g[0, 1] > 0:
                grp_g = aid_g if aid_g != 0 else ("".join(add.split()), int(mt_g[2]))
                gsf_specs.setdefault(mid, []).append((pk_g, mt_g, aid_g, iid_g, grp_g))

        if add in ("[M+H]+", "[M-H]-"):
            mz_f, it_f = _clean_spec_fiora(r.ms2_mzs, r.ms2_normalized_intensities, prec)
            if len(mz_f) > 0:
                fiora_specs.setdefault(mid, []).append((add, _energy_ev_fiora(r.collision_energy_ev), mz_f, it_f))

    lib_max_default = {}
    ev_path = Path("/kaggle/working/frozen_candidate_evidence.parquet")
    if ev_path.is_file():
        ev = pd.read_parquet(ev_path, columns=["molecule_id", "library_max"])
        lib_max_default = {str(k): float(v) for k, v in ev.groupby("molecule_id")["library_max"].max().items()}
    lg_glob = globals().get("LIB_MAX")
    if isinstance(lg_glob, dict):
        for k, v in lg_glob.items():
            lib_max_default[str(k)] = max(lib_max_default.get(str(k), 0.0), float(v))

    ext_path = Path("/kaggle/working/apex_extlib_scores.json")
    if not is_rerun:
        assert ext_path.is_file(), "Missing /kaggle/working/apex_extlib_scores.json in commit run!"
    extlib_scores_default = json.loads(ext_path.read_text()) if ext_path.is_file() else {}

    apex_r1_moved_default = set()
    pre_apex_p = Path("/kaggle/working/submission_pre_apex_extlib.csv")
    post_apex_p = next((Path(p) for p in ("/kaggle/working/submission_pre_p5tail.csv", "/kaggle/working/submission_pre_fr325.csv") if Path(p).is_file()), None)
    if pre_apex_p.is_file() and post_apex_p is not None:
        df_a = pd.read_csv(pre_apex_p, dtype=str, keep_default_na=False)
        df_b = pd.read_csv(post_apex_p, dtype=str, keep_default_na=False)
        map_a = dict(zip(df_a["molecule_id"].astype(str), df_a[df_a.columns[1]].astype(str)))
        map_b = dict(zip(df_b["molecule_id"].astype(str), df_b[df_b.columns[1]].astype(str)))
        for m, sa in map_a.items():
            sb = map_b.get(m, sa)
            if sa.split(";")[0] != sb.split(";")[0]:
                apex_r1_moved_default.add(m)

    pc_wide_path = Path("/kaggle/working/pc_wide_lists.json")
    pc_wide_raw = {}
    if pc_wide_path.is_file():
        pc_wide_raw = json.loads(pc_wide_path.read_text())
    else:
        if not is_rerun:
            raise AssertionError("Missing /kaggle/working/pc_wide_lists.json in commit smoke run!")
        print("[w204] WARNING: pc_wide_lists.json missing in rerun -> c2_only fallback", flush=True)

    pc_wide_mols = len(pc_wide_raw)
    pc_wide_max_cands = max((len(v) for v in pc_wide_raw.values()), default=0)
    if not is_rerun:
        assert pc_wide_mols >= 1 and pc_wide_max_cands >= 50, (pc_wide_mols, pc_wide_max_cands)

    sub_p = Path("/kaggle/working/submission.csv")
    sub_orig = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub_orig.columns else "predicted_smiles"

    def _build_mol_inputs(df_sub, lib_map, ext_map, apex_moved):
        rows, active, c2_map, wide_map, wide_meta_map, keep_n_map = [], [], {}, {}, {}, {}
        n_lib_shielded = n_extlib_shielded = n_t2_keep2 = 0
        for mid, raw_s in zip(df_sub["molecule_id"].astype(str), df_sub[col].astype(str)):
            cands = [s for s in re.split(r"[; ]", raw_s.strip()) if s]
            sep = ";" if ";" in raw_s or len(cands) <= 1 else " "
            rows.append((mid, cands, sep, raw_s))
            top25 = cands[:25]
            c2_map[mid] = top25
            ex = ext_map.get(mid)
            ex_t1 = bool(ex and (ex.get("tier") == "t1" or float(ex.get("cos", 0.0)) >= 0.80))
            ex_t2 = bool(ex and (not ex_t1) and ex.get("tier") == "t2")
            is_lib = lib_map.get(mid, 0.0) >= W203_LIB_SHIELD_TAU
            is_apex_r1 = mid in apex_moved
            if len(top25) >= 3 and (mid in iso_specs or mid in sgx_specs or mid in gsf_specs or mid in dr_specs or mid in fiora_specs):
                if is_lib or ex_t1 or is_apex_r1:
                    if is_lib:
                        n_lib_shielded += 1
                    if ex_t1 or is_apex_r1:
                        n_extlib_shielded += 1
                    wide_map[mid] = []
                    wide_meta_map[mid] = []
                else:
                    active.append(mid)
                    keep_n_map[mid] = 2 if ex_t2 else 1
                    if ex_t2:
                        n_t2_keep2 += 1
                    seen_s = set(top25)
                    seen_k = {k for s in top25 for k in (_key14(s),) if k}
                    wlist, wmeta = [], []
                    for item in pc_wide_raw.get(mid, []):
                        ws = str(item[0]).strip()
                        if not ws or ws in seen_s:
                            continue
                        wk = str(item[1]).strip() if len(item) > 1 and item[1] else _key14(ws)
                        rk = _key14(ws) or wk
                        if (wk and wk in seen_k) or (rk and rk in seen_k):
                            continue
                        pc_sc = float(item[2]) if len(item) > 2 and item[2] is not None else -math.log(1.0 + len(wlist))
                        pc_pop = float(item[3]) if len(item) > 3 and item[3] is not None else 0.0
                        seen_s.add(ws)
                        if wk:
                            seen_k.add(wk)
                        if rk:
                            seen_k.add(rk)
                        wlist.append(ws)
                        wmeta.append((pc_sc, pc_pop))
                    wide_map[mid] = wlist
                    wide_meta_map[mid] = wmeta
            else:
                wide_map[mid] = []
                wide_meta_map[mid] = []
        return rows, c2_map, wide_map, wide_meta_map, active, keep_n_map, n_lib_shielded, n_extlib_shielded, n_t2_keep2

    main_res = _build_mol_inputs(sub_orig, lib_max_default, extlib_scores_default, apex_r1_moved_default)
    main_rows, main_c2_map, main_wide_map, main_wmeta_map, main_active, main_keep_n, main_lib_sh, main_ext_sh, main_t2_k2 = main_res

    st_df = None
    st_rows = st_c2_map = st_wide_map = st_wmeta_map = st_active = st_keep_n = None
    if not is_rerun:
        elig_ids = set(iso_specs) & set(sgx_specs) & set(gsf_specs) & set(dr_specs) & set(fiora_specs) & {m for m, v in pc_wide_raw.items() if len(v) >= 50}
        mids_sub = sub_orig["molecule_id"].astype(str)
        c6_mask = sub_orig[col].map(lambda s: len([x for x in re.split(r"[; ]", str(s).strip()) if x]) >= 6)
        neg_elig = elig_ids & neg_spec_mids
        pos_elig = elig_ids - neg_spec_mids
        st_neg = sub_orig[mids_sub.isin(neg_elig) & c6_mask].head(3)
        need_pos = 10 - len(st_neg)
        st_pos = sub_orig[mids_sub.isin(pos_elig) & c6_mask].head(need_pos)
        st_df = pd.concat([st_neg, st_pos], axis=0).reset_index(drop=True)
        assert len(st_df) >= 1, "No active visible molecules found for Wave-202 commit selftest"
        st_rows, st_c2_map, st_wide_map, st_wmeta_map, st_active, st_keep_n, _, _, _ = _build_mol_inputs(st_df, {}, {}, set())

    def _collect_uniq(active_ids, c2_m, wide_m):
        out = set()
        for m in active_ids:
            out.update(c2_m[m])
            if wide_m is not None:
                out.update(wide_m[m])
        return sorted(out)

    all_uniq = sorted(
        set(_collect_uniq(main_active, main_c2_map, main_wide_map))
        | (set(_collect_uniq(st_active, st_c2_map, st_wide_map)) if st_active is not None else set())
    )
    orig_uniq = sorted(
        set(_collect_uniq(main_active, main_c2_map, None))
        | (set(_collect_uniq(st_active, st_c2_map, None)) if st_active is not None else set())
    )
    smi_to_uidx = {s: i for i, s in enumerate(all_uniq)}
    print(
        f"[w204] active_main={len(main_active)} (lib_sh={main_lib_sh}, ext_sh={main_ext_sh}, t2_k2={main_t2_k2}), "
        f"st={len(st_active or [])} (neg_in_st={len(set(st_active or []) & neg_spec_mids)}), "
        f"orig_uniq={len(orig_uniq)}, all_uniq={len(all_uniq)}",
        flush=True,
    )

    test_smis = [
        "Cc1ccc(C(=O)O)cc1",
        "CC(=O)Nc1ccc(O)cc1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    ]

    # ---------------- Stage 1: 2-Seed IsoRankX (s2 + s3) ----------------
    t_iso0 = time.time()
    if len(all_uniq) > 200:
        with mp.get_context("spawn").Pool(4, initializer=w204_mp_worker.init_iso, initargs=(str(iso_mod_path),)) as pool:
            iso_feats = pool.map(w204_mp_worker.feat_iso, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        w204_mp_worker.init_iso(str(iso_mod_path))
        iso_feats = [w204_mp_worker.feat_iso(s) for s in all_uniq]
    else:
        iso_feats = []

    n_u = len(all_uniq)
    iso_valid = np.array([f is not None for f in iso_feats], dtype=bool)
    dtype_enc = amp_dtype if amp_dtype is not None else torch.float32

    def _verify_iso_equivariance(model_obj):
        feats = [iso_mod.featurize_molecule(s) for s in test_smis]
        assert all(f is not None for f in feats)
        fp_a = np.stack([f[0] for f in feats])[None, :, :]
        dc_a = np.stack([f[1] for f in feats])[None, :, :]
        fg_a = np.stack([f[2] for f in feats])[None, :, :]
        ms_a = np.asarray([f[3] for f in feats], dtype=np.float32)[None, :]
        perm = np.array([3, 2, 1, 0], dtype=np.int64)
        pmz = torch.zeros((1, 64), device=device)
        pit = torch.zeros((1, 64), device=device)
        pmk = torch.zeros((1, 64), dtype=torch.bool, device=device)
        pmz[0, :3] = torch.tensor([121.028, 138.031, 163.039], device=device)
        pit[0, :3] = torch.tensor([1.0, 0.4, 0.6], device=device)
        pmk[0, :3] = True
        ce_t = torch.from_numpy(iso_mod.ce_bspline_6(30.0)[None, :]).to(device)
        with torch.no_grad():
            def _fwd(order_idx):
                return model_obj(
                    peak_mz=pmz, peak_int=pit, peak_mask=pmk,
                    precursor_mz=torch.tensor([181.05], device=device),
                    adduct_id=torch.tensor([0], dtype=torch.long, device=device),
                    ion_mode=torch.tensor([1], dtype=torch.long, device=device),
                    inst_id=torch.tensor([3], dtype=torch.long, device=device),
                    ce_vec=ce_t,
                    n_peaks_orig=torch.tensor([3], dtype=torch.long, device=device),
                    is_pooled=torch.zeros(1, device=device),
                    cand_fp_u8=torch.from_numpy(fp_a[:, order_idx]).to(device),
                    cand_desc=torch.from_numpy(dc_a[:, order_idx]).to(device),
                    cand_frag=torch.from_numpy(fg_a[:, order_idx]).to(device),
                    cand_exact_mass=torch.from_numpy(ms_a[:, order_idx]).to(device),
                    cand_mask=torch.ones((1, 4), dtype=torch.bool, device=device),
                )["set_logits"].float().cpu().numpy()[0]
            o1, o2 = _fwd(np.arange(4)), _fwd(perm)
        diff = float(np.max(np.abs(o1[perm] - o2)))
        assert diff < 1e-4, f"IsoRankX equivariance failed: {diff}"
        return diff

    def _run_iso_ckpt(ckpt_path: Path):
        ck = _w203_safe_torch_load(ckpt_path)
        mdl = iso_mod.IsoRankXNet(**ck["config"])
        mdl.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=True)
        mdl.eval().to(device)
        eq_diff = _verify_iso_equivariance(mdl)
        d_m = ck["config"]["d_model"]
        zm_bi_all = np.zeros((n_u, d_m), dtype=np.float32)
        with torch.no_grad():
            for s0 in range(0, n_u, 512):
                sub_idx = [i for i in range(s0, min(n_u, s0 + 512)) if iso_feats[i] is not None]
                if not sub_idx:
                    continue
                fp_b = torch.from_numpy(np.stack([iso_feats[i][0] for i in sub_idx])).to(device)
                dc_b = torch.from_numpy(np.stack([iso_feats[i][1] for i in sub_idx])).to(device)
                with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=dtype_enc):
                    fp_bits = iso_mod.unpack_fp_gpu(fp_b, mdl.bit_masks, dtype_enc)
                    zm = F.normalize(mdl.mol_bi(mdl.mol_enc(fp_bits, dc_b.to(dtype_enc)).float()), dim=-1)
                zm_bi_all[sub_idx] = zm.cpu().numpy()
        zm_dev = torch.from_numpy(zm_bi_all).to(device) if n_u > 0 else torch.zeros((0, d_m), device=device)
        scale = float(mdl.logit_scale.clamp(max=math.log(50.0)).exp().item())

        def _score_subset(active_mids, c2_m, wide_m):
            target_mids = [m for m in active_mids if m in iso_specs]
            if not target_mids:
                return {}, {}
            c2_acc = {m: np.zeros(len(c2_m[m]), dtype=np.float64) for m in target_mids}
            c2_cnt = {m: np.zeros(len(c2_m[m]), dtype=np.int32) for m in target_mids}
            w_acc = {m: np.zeros(len(wide_m[m]), dtype=np.float64) for m in target_mids}
            w_cnt = {m: np.zeros(len(wide_m[m]), dtype=np.int32) for m in target_mids}
            bi_c2_acc = {m: np.zeros(len(c2_m[m]), dtype=np.float64) for m in target_mids}
            bi_c2_cnt = {m: np.zeros(len(c2_m[m]), dtype=np.int32) for m in target_mids}
            spec_items = [(m, sp) for m in target_mids for sp in iso_specs[m]]
            max_k = max(len(c2_m[m]) for m in target_mids)
            nb = device.type == "cuda"
            with torch.no_grad():
                for p0 in range(0, len(spec_items), W202_ISO_BS):
                    ch = spec_items[p0 : p0 + W202_ISO_BS]
                    bs = len(ch)
                    t_pmz = torch.from_numpy(np.stack([it[1][0] for it in ch])).to(device, non_blocking=nb)
                    t_pit = torch.from_numpy(np.stack([it[1][1] for it in ch])).to(device, non_blocking=nb)
                    t_pmk = torch.from_numpy(np.stack([it[1][2] for it in ch])).to(device, non_blocking=nb)
                    t_prec = torch.from_numpy(np.asarray([it[1][3] for it in ch], dtype=np.float32)).to(device, non_blocking=nb)
                    aid = torch.from_numpy(np.asarray([it[1][4] for it in ch], dtype=np.int64)).to(device, non_blocking=nb)
                    im = torch.from_numpy(np.asarray([it[1][5] for it in ch], dtype=np.int64)).to(device, non_blocking=nb)
                    ii = torch.from_numpy(np.asarray([it[1][6] for it in ch], dtype=np.int64)).to(device, non_blocking=nb)
                    cev = torch.from_numpy(np.stack([it[1][7] for it in ch]).astype(np.float32)).to(device, non_blocking=nb)
                    np_o = torch.from_numpy(np.asarray([it[1][8] for it in ch], dtype=np.int64)).to(device, non_blocking=nb)
                    with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=dtype_enc):
                        z_spec, H_peaks, _ = mdl.encode_spectra(t_pmz, t_pit, t_pmk, t_prec, aid, im, ii, cev, np_o, torch.zeros(bs, device=device))
                    zs_bi = F.normalize(mdl.spec_bi(z_spec.float()), dim=-1)
                    for j, (m, _) in enumerate(ch):
                        c2_u = np.array([smi_to_uidx[s] for s in c2_m[m]], dtype=np.int64)
                        ok_c = iso_valid[c2_u]
                        if ok_c.any():
                            sc_c = ((zs_bi[j : j + 1] @ zm_dev[torch.from_numpy(c2_u[ok_c]).to(device)].T).squeeze(0) * scale).cpu().numpy()
                            bi_c2_acc[m][ok_c] += sc_c
                            bi_c2_cnt[m][ok_c] += 1
                        if len(wide_m[m]) > 0:
                            w_u = np.array([smi_to_uidx[s] for s in wide_m[m]], dtype=np.int64)
                            ok_w = iso_valid[w_u]
                            if ok_w.any():
                                sc_w = ((zs_bi[j : j + 1] @ zm_dev[torch.from_numpy(w_u[ok_w]).to(device)].T).squeeze(0) * scale).cpu().numpy()
                                w_acc[m][ok_w] += sc_w
                                w_cnt[m][ok_w] += 1
                    c_fp = np.zeros((bs, max_k, 512), dtype=np.uint8)
                    c_dc = np.zeros((bs, max_k, 32), dtype=np.float32)
                    c_fg = np.zeros((bs, max_k, 48), dtype=np.float32)
                    c_ms = np.zeros((bs, max_k), dtype=np.float32)
                    c_mk = np.zeros((bs, max_k), dtype=bool)
                    b_vpos = []
                    for j, (m, _) in enumerate(ch):
                        vpos = []
                        for pos, s in enumerate(c2_m[m]):
                            f = iso_feats[smi_to_uidx[s]]
                            if f is not None:
                                ci = len(vpos)
                                c_fp[j, ci], c_dc[j, ci], c_fg[j, ci], c_ms[j, ci], c_mk[j, ci] = f[0], f[1], f[2], np.float32(f[3]), True
                                vpos.append(pos)
                        b_vpos.append(vpos)
                    with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=dtype_enc):
                        sl_t, _, _, _ = mdl.score_candidates(
                            z_spec, H_peaks, t_pmz, t_pit, t_pmk, t_prec,
                            torch.from_numpy(c_fp).to(device), torch.from_numpy(c_dc).to(device),
                            torch.from_numpy(c_fg).to(device), torch.from_numpy(c_ms).to(device),
                            torch.from_numpy(c_mk).to(device),
                        )
                    sl_np = sl_t.float().cpu().numpy()
                    for j, (m, _) in enumerate(ch):
                        for ci, pos in enumerate(b_vpos[j]):
                            c2_acc[m][pos] += float(sl_np[j, ci])
                            c2_cnt[m][pos] += 1
            c2_out, bi_out = {}, {}
            for m in target_mids:
                c2_out[m] = [float(c2_acc[m][i] / c2_cnt[m][i]) if c2_cnt[m][i] > 0 else None for i in range(len(c2_m[m]))]
                bi_out[m] = (
                    [float(bi_c2_acc[m][i] / bi_c2_cnt[m][i]) if bi_c2_cnt[m][i] > 0 else None for i in range(len(c2_m[m]))],
                    [float(w_acc[m][i] / w_cnt[m][i]) if w_cnt[m][i] > 0 else None for i in range(len(wide_m[m]))],
                )
            return c2_out, bi_out

        main_out = _score_subset(main_active, main_c2_map, main_wide_map)
        st_out = _score_subset(st_active, st_c2_map, st_wide_map) if st_active is not None else ({}, {})
        del mdl, ck, zm_dev, zm_bi_all
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        return eq_diff, main_out, st_out

    def _mean_lists(a, b):
        if a is None:
            return b or []
        if b is None:
            return a
        out = []
        for x, y in zip(a, b):
            if x is not None and y is not None:
                out.append(0.5 * (x + y))
            elif x is not None:
                out.append(x)
            else:
                out.append(y)
        return out

    def _blend_c2_only(res_a, res_b):
        c2a = res_a[0]
        c2b = res_b[0]
        return {m: _mean_lists(c2a.get(m), c2b.get(m)) for m in sorted(set(c2a) | set(c2b))}

    iso_s2_equiv, iso_s2_main, iso_s2_st = _run_iso_ckpt(iso_s2_path)
    iso_s3_equiv, iso_s3_main, iso_s3_st = _run_iso_ckpt(iso_s3_path)
    iso_c2_main = _blend_c2_only(iso_s2_main, iso_s3_main)
    iso_s2_bi_main, iso_s3_bi_main = iso_s2_main[1], iso_s3_main[1]
    iso_c2_st = _blend_c2_only(iso_s2_st, iso_s3_st) if st_active is not None else {}
    iso_s2_bi_st = iso_s2_st[1] if st_active is not None else {}
    iso_s3_bi_st = iso_s3_st[1] if st_active is not None else {}
    iso_sec = round(time.time() - t_iso0, 2)
    iso_feats.clear()
    gc.collect()

    # ---------------- Stage 2: 2-Seed SpecGraphX-AllAdduct (w174 + w193c_s2) ----------------
    t_sgx0 = time.time()
    if len(all_uniq) > 200:
        with mp.get_context("spawn").Pool(4, initializer=w204_mp_worker.init_sgx, initargs=(str(sgx_mod_path),)) as pool:
            sgx_feats = pool.map(w204_mp_worker.feat_sgx, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        w204_mp_worker.init_sgx(str(sgx_mod_path))
        sgx_feats = [w204_mp_worker.feat_sgx(s) for s in all_uniq]
    else:
        sgx_feats = []

    bit_shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    def _collate_sgx(feat_lists):
        bs = len(feat_lists)
        mk = max(len(fl) for fl in feat_lists)
        nc = np.zeros((bs, mk, sgx_mod.MAX_ATOMS, 5), dtype=np.uint8)
        no = np.zeros((bs, mk, sgx_mod.MAX_ATOMS, sgx_mod.NODE_CONT_DIM), dtype=np.float16)
        nm = np.zeros((bs, mk, sgx_mod.MAX_ATOMS), dtype=np.bool_)
        eu = np.zeros((bs, mk, sgx_mod.MAX_EDGES, 2), dtype=np.uint8)
        ef = np.zeros((bs, mk, sgx_mod.MAX_EDGES, sgx_mod.EDGE_FEAT_DIM), dtype=np.uint8)
        em = np.zeros((bs, mk, sgx_mod.MAX_EDGES), dtype=np.bool_)
        cv = np.zeros((bs, mk, sgx_mod.COMP_DIM), dtype=np.float32)
        fp = np.zeros((bs, mk, (sgx_mod.FP_BITS + 7) // 8), dtype=np.uint8)
        cm = np.zeros((bs, mk), dtype=np.bool_)
        for j, fl in enumerate(feat_lists):
            for ci, g in enumerate(fl):
                nc[j, ci], no[j, ci], nm[j, ci] = g["node_cats"], g["node_cont"], g["node_mask"]
                eu[j, ci], ef[j, ci], em[j, ci] = g["edge_uv"], g["edge_feats"], g["edge_mask"]
                cv[j, ci], fp[j, ci], cm[j, ci] = g["comp"], g["fp_packed"], True
        nb = device.type == "cuda"
        pk = torch.from_numpy(fp).to(device, non_blocking=nb)
        fb = ((pk.unsqueeze(-1) >> bit_shifts) & 1).reshape(bs * mk, -1)[:, : sgx_mod.FP_BITS].to(torch.float32).view(bs, mk, sgx_mod.FP_BITS)
        return {
            "node_cats": torch.from_numpy(nc).to(device, non_blocking=nb),
            "node_cont": torch.from_numpy(no).to(device, non_blocking=nb),
            "node_mask": torch.from_numpy(nm).to(device, non_blocking=nb),
            "edge_uv": torch.from_numpy(eu).to(device, non_blocking=nb),
            "edge_feats": torch.from_numpy(ef).to(device, non_blocking=nb),
            "edge_mask": torch.from_numpy(em).to(device, non_blocking=nb),
            "fp_bits": fb,
            "comp_vec": torch.from_numpy(cv).to(device, non_blocking=nb),
            "cand_mask": torch.from_numpy(cm).to(device, non_blocking=nb),
        }

    def _run_sgx_ckpt(ckpt_path: Path):
        sgx_ck = _w203_safe_torch_load(ckpt_path)
        sgx_model = sgx_mod.SpecGraphXAllAdduct().to(device)
        sgx_model.load_state_dict(sgx_ck["model_state"], strict=True)
        sgx_model.eval()

        feats_t = [sgx_mod.featurize_molecule(s) for s in test_smis] * 5
        assert all(f is not None for f in feats_t)
        peaks = torch.zeros((1, sgx_mod.MAX_PEAKS, 2), device=device)
        peaks[0, :3, 0] = torch.tensor([121.028, 138.031, 163.039], device=device)
        peaks[0, :3, 1] = torch.tensor([1.0, 0.4, 0.6], device=device)
        lengths = torch.tensor([3], dtype=torch.long, device=device)
        meta = torch.zeros((1, sgx_mod.META_DIM), device=device)
        adduct = torch.tensor([1], dtype=torch.long, device=device)
        instr = torch.tensor([1], dtype=torch.long, device=device)
        fwd_t = torch.zeros((1, sgx_mod.FWD_BINS), device=device)
        mb_full, mb_h1, mb_h2 = _collate_sgx([feats_t]), _collate_sgx([feats_t[:10]]), _collate_sgx([feats_t[10:]])
        with torch.no_grad():
            def _ev(mb, fp16: bool):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(fp16 and device.type == "cuda")):
                    return sgx_model(
                        peaks, lengths, meta, adduct, instr,
                        mb["node_cats"], mb["node_cont"], mb["node_mask"],
                        mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
                        mb["fp_bits"], mb["comp_vec"], cand_mask=mb["cand_mask"], fwd_target=fwd_t, augment=False,
                    )["total"].float().cpu().numpy()[0]
            d32 = float(np.max(np.abs(_ev(mb_full, False) - np.concatenate([_ev(mb_h1, False), _ev(mb_h2, False)]))))
            d16 = float(np.max(np.abs(_ev(mb_full, True) - np.concatenate([_ev(mb_h1, True), _ev(mb_h2, True)]))))
        assert d32 < 1e-4 and d16 < 3e-2, (d32, d16)

        def _score_subset(active_mids, c2_m, wide_m):
            target_mids = [m for m in active_mids if m in sgx_specs]
            if not target_mids:
                return {}
            c2_len = {m: len(c2_m[m]) for m in target_mids}
            full_lists = {m: (c2_m[m] + wide_m[m]) for m in target_mids}
            acc = {m: np.zeros(len(full_lists[m]), dtype=np.float64) for m in target_mids}
            cnt = {m: np.zeros(len(full_lists[m]), dtype=np.int32) for m in target_mids}
            chunk_tasks = []
            for m in target_mids:
                vpos = [pos for pos, s in enumerate(full_lists[m]) if sgx_feats[smi_to_uidx[s]] is not None]
                vfeats = [sgx_feats[smi_to_uidx[full_lists[m][pos]]] for pos in vpos]
                for c0 in range(0, len(vpos), W202_SGX_CHUNK):
                    sp_pos, sp_fl = vpos[c0 : c0 + W202_SGX_CHUNK], vfeats[c0 : c0 + W202_SGX_CHUNK]
                    for sp in sgx_specs[m]:
                        chunk_tasks.append((m, sp, sp_pos, sp_fl))
            nb = device.type == "cuda"
            with torch.no_grad():
                for p0 in range(0, len(chunk_tasks), W202_SGX_BS):
                    ch = chunk_tasks[p0 : p0 + W202_SGX_BS]
                    pks = torch.from_numpy(np.stack([it[1][0] for it in ch])).to(device, non_blocking=nb)
                    lns = torch.from_numpy(np.asarray([it[1][1] for it in ch], dtype=np.int64)).to(device, non_blocking=nb)
                    mts = torch.from_numpy(np.stack([it[1][2] for it in ch])).to(device, non_blocking=nb)
                    aids = torch.from_numpy(np.asarray([it[1][3] for it in ch], dtype=np.int64)).to(device, non_blocking=nb)
                    iids = torch.from_numpy(np.asarray([it[1][4] for it in ch], dtype=np.int64)).to(device, non_blocking=nb)
                    fts = torch.from_numpy(np.stack([it[1][5] for it in ch])).to(device, non_blocking=nb)
                    mb = _collate_sgx([it[3] for it in ch])
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=nb):
                        sc_np = sgx_model(
                            pks, lns, mts, aids, iids,
                            mb["node_cats"], mb["node_cont"], mb["node_mask"],
                            mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
                            mb["fp_bits"], mb["comp_vec"], cand_mask=mb["cand_mask"], fwd_target=fts, augment=False,
                        )["total"].float().cpu().numpy()
                    for j, (m, _, sub_pos, _) in enumerate(ch):
                        for ci, pos in enumerate(sub_pos):
                            acc[m][pos] += float(sc_np[j, ci])
                            cnt[m][pos] += 1
            out = {}
            for m in target_mids:
                n2 = c2_len[m]
                c2_s = [float(acc[m][i] / cnt[m][i]) if cnt[m][i] > 0 else None for i in range(n2)]
                w_s = [float(acc[m][i] / cnt[m][i]) if cnt[m][i] > 0 else None for i in range(n2, len(full_lists[m]))]
                out[m] = (c2_s, w_s)
            return out

        m_out = _score_subset(main_active, main_c2_map, main_wide_map)
        s_out = _score_subset(st_active, st_c2_map, st_wide_map) if st_active is not None else {}
        del sgx_model, sgx_ck
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        return d32, d16, m_out, s_out

    sgx_s1_d32, sgx_s1_d16, sgx1_main_scores, sgx1_st_scores = _run_sgx_ckpt(sgx_s1_path)
    sgx_s2_d32, sgx_s2_d16, sgx2_main_scores, sgx2_st_scores = _run_sgx_ckpt(sgx_s2_path)
    sgx_sec = round(time.time() - t_sgx0, 2)
    sgx_feats.clear()
    gc.collect()

    # ---------------- Stage 3: GraphSpecFormer (w195b_s2026) ----------------
    t_gsf0 = time.time()
    if len(all_uniq) > 200:
        with mp.get_context("spawn").Pool(4, initializer=w204_mp_worker.init_gsf, initargs=(str(gsf_mod_path),)) as pool:
            gsf_feats = pool.map(w204_mp_worker.feat_gsf, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        w204_mp_worker.init_gsf(str(gsf_mod_path))
        gsf_feats = [w204_mp_worker.feat_gsf(s) for s in all_uniq]
    else:
        gsf_feats = []

    u_to_gv = np.full(len(all_uniq), -1, dtype=np.int64)
    v_gsf = []
    for ui, f in enumerate(gsf_feats):
        if f is not None:
            u_to_gv[ui] = len(v_gsf)
            v_gsf.append(f)
    gsf_feats.clear()
    gc.collect()

    gsf_ck = _w203_safe_torch_load(gsf_ckpt_path)
    gsf_model = gsf_mod.GraphSpecFormer().to(device)
    gsf_model.load_state_dict(gsf_ck["model_state"], strict=True)
    gsf_model.eval()

    amp_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    mo_all = {}
    with torch.no_grad():
        for start in range(0, len(v_gsf), 512):
            sub_f = v_gsf[start : start + 512]
            mol_b = {}
            for k in sub_f[0]:
                arr = np.stack([f[k] for f in sub_f])
                t = torch.from_numpy(arr).to(device)
                if k == "x" and amp_bf16:
                    t = t.to(torch.bfloat16)
                mol_b[k] = t
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
                enc = gsf_model.encode_molecules(mol_b)
            for k, val in enc.items():
                mo_all.setdefault(k, []).append(val.cpu())
    mo_cpu = {k: torch.cat(vs, dim=0) for k, vs in mo_all.items()} if len(v_gsf) > 0 else {}
    v_gsf.clear()
    gc.collect()

    def _feat_gsf_local(smi):
        mol = gsf_mod.canonical_parent(smi)
        feat = gsf_mod.fragment_features(mol)
        counts = feat.pop("counts")
        feat["hco"] = counts[:, [1, 6, 8]]
        return feat

    ft_gsf = [_feat_gsf_local(s) for s in test_smis] * 5
    assert all(f is not None for f in ft_gsf)
    with torch.no_grad():
        mol_t = {k: torch.from_numpy(np.stack([f[k] for f in ft_gsf])).to(device) for k in ft_gsf[0]}
        mo_t = gsf_model.encode_molecules(mol_t)
        pk_t, mt_t, aid_t, iid_t = gsf_mod.extract_spectrum_features(
            [121.028, 138.031, 163.039], [1.0, 0.4, 0.6], 181.05, "[M+H]+", "positive", [30.0], None, "QTOF"
        )
        sp_e0 = gsf_model.encode_spectrum({
            "peaks": torch.from_numpy(pk_t[None]).to(device),
            "meta": torch.from_numpy(mt_t[None]).to(device),
            "adduct": torch.tensor([aid_t], dtype=torch.long, device=device),
            "instr": torch.tensor([iid_t], dtype=torch.long, device=device),
        }, augment=False)
        idx_f = torch.arange(len(ft_gsf), device=device).unsqueeze(0)
        s_full = gsf_model.score_encoded(sp_e0, mo_t, idx_f)["total"].float().cpu().numpy()[0]
        s_h1 = gsf_model.score_encoded(sp_e0, mo_t, idx_f[:, :10])["total"].float().cpu().numpy()[0]
        s_h2 = gsf_model.score_encoded(sp_e0, mo_t, idx_f[:, 10:])["total"].float().cpu().numpy()[0]
        gsf_chunk_diff_fp32 = float(np.max(np.abs(s_full - np.concatenate([s_h1, s_h2]))))
    assert gsf_chunk_diff_fp32 < 1e-4, f"GSF fp32 chunk diff: {gsf_chunk_diff_fp32}"

    def _score_gsf_mols(active_mids, c2_m, wide_m):
        out = {}
        target_mids = [m for m in active_mids if m in gsf_specs]
        with torch.no_grad():
            for m in target_mids:
                sps = gsf_specs[m]
                full_list = c2_m[m] + wide_m[m]
                n2 = len(c2_m[m])
                v_loc = np.array([int(u_to_gv[smi_to_uidx[s]]) for s in full_list], dtype=np.int64)
                ok = v_loc >= 0
                vals = [None] * len(full_list)
                if ok.any() and len(mo_cpu) > 0:
                    v_ok = v_loc[ok]
                    ok_idx = np.flatnonzero(ok)
                    grp_counts = {}
                    for s in sps:
                        grp_counts[s[4]] = grp_counts.get(s[4], 0) + 1
                    n_add = len(grp_counts)
                    w_s = np.array([1.0 / (n_add * grp_counts[s[4]]) for s in sps], dtype=np.float64)
                    sc_m = {
                        "peaks": torch.from_numpy(np.stack([s[0] for s in sps])).to(device),
                        "meta": torch.from_numpy(np.stack([s[1] for s in sps])).to(device),
                        "adduct": torch.tensor([s[2] for s in sps], dtype=torch.long, device=device),
                        "instr": torch.tensor([s[3] for s in sps], dtype=torch.long, device=device),
                    }
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
                        sp_e = gsf_model.encode_spectrum(sc_m, augment=False)
                        mo_m = {k: v[torch.from_numpy(v_ok)].to(device) for k, v in mo_cpu.items()}
                        n_sc, n_ca = len(sps), len(v_ok)
                        step_c = max(1, 512 // max(n_sc, 1))
                        parts = []
                        for c0 in range(0, n_ca, step_c):
                            c_ix = torch.arange(c0, min(c0 + step_c, n_ca), device=device).unsqueeze(0).expand(n_sc, -1)
                            parts.append(gsf_model.score_encoded(sp_e, mo_m, c_ix)["total"].float().cpu().numpy())
                        mat = np.concatenate(parts, axis=1)
                    sc_agg = (w_s[:, None] * mat).sum(axis=0)
                    for k_pos, orig_pos in enumerate(ok_idx):
                        vals[int(orig_pos)] = float(sc_agg[k_pos])
                out[m] = (vals[:n2], vals[n2:])
        return out

    gsf_main_scores = _score_gsf_mols(main_active, main_c2_map, main_wide_map)
    gsf_st_scores = _score_gsf_mols(st_active, st_c2_map, st_wide_map) if st_active is not None else {}
    gsf_sec = round(time.time() - t_gsf0, 2)
    del gsf_model, gsf_ck, mo_cpu, mo_all
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # ---------------- Stage 4: DreamsFP-D3-Full + Top-25 Wide Preselection ----------------
    t_dr0 = time.time()
    if len(all_uniq) > 200:
        with mp.get_context("spawn").Pool(4, initializer=w204_mp_worker.init_dr, initargs=(str(fp_bits_path),)) as pool:
            dr_fps = pool.map(w204_mp_worker.feat_dr, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        w204_mp_worker.init_dr(str(fp_bits_path))
        dr_fps = [w204_mp_worker.feat_dr(s) for s in all_uniq]
    else:
        dr_fps = []

    dr_ck = _w203_safe_torch_load(dreams_ckpt_path)
    dr_model = dreams_mod.dreams_fp_from_ckpt(dr_ck, device=str(device))
    dr_model.eval()
    del dr_ck

    def _to_dr_item(mz, it, prec, add, mode_str, ce_val, n_m=None):
        ces = _parse_ce_arr(ce_val)
        return dict(
            mz=mz, it=it, prec=float(prec), adduct_ix=int(_dr_adduct_index(add)),
            ce=float(ces.mean()) if len(ces) else 0.0, ce_known=1.0 if len(ces) else 0.0,
            n_merged=float(min(n_m if n_m is not None else max(1, len(ces)), 8)),
            mode=1.0 if ("pos" in str(mode_str).lower() or str(add).endswith("+")) else -1.0,
        )

    target_dr_mids = sorted({m for m in (list(main_active) + list(st_active or [])) if m in dr_specs})
    dr_mol_z = {}
    dreamsfp_fp32_diff = 0.0
    if target_dr_mids:
        single_items, single_mids, merged_items, merged_mids = [], [], [], []
        spec_groups = defaultdict(list)
        for mid in target_dr_mids:
            for sp in dr_specs[mid]:
                single_items.append(_to_dr_item(sp["pm"], sp["pi"], sp["prec"], sp["add"], sp["mode_str"], sp["ce_val"]))
                single_mids.append(mid)
                ms = 1 if ("pos" in sp["mode_str"].lower() or sp["add"].endswith("+")) else -1
                spec_groups[(mid, ms, sp["add"])].append(sp)
        for (mid, _, add), grp in spec_groups.items():
            if len(grp) == 1:
                sp = grp[0]
                merged_items.append(_to_dr_item(sp["pm"], sp["pi"], sp["prec"], add, sp["mode_str"], sp["ce_val"]))
            else:
                mmz, mit = _dr_merge_spectra([(s["mzs"], s["ints"]) for s in grp])
                pm_m, pi_m = _dr_prep_peaks(mmz, mit, float(np.median([s["prec"] for s in grp])))
                ces_all = [_parse_ce_arr(s["ce_val"]) for s in grp]
                ces_flat = np.concatenate([c for c in ces_all if len(c)]) if any(len(c) for c in ces_all) else np.zeros(0)
                merged_items.append(_to_dr_item(
                    pm_m, pi_m, float(np.median([s["prec"] for s in grp])), add, grp[0]["mode_str"], ces_flat,
                    n_m=sum(max(1, len(c)) for c in ces_all),
                ))
            merged_mids.append(mid)

        @torch.inference_mode()
        def _infer_dr(items, check_p=False):
            nonlocal dreamsfp_fp32_diff
            zs = []
            with _math_sdp_ctx():
                for st in range(0, len(items), W202_DREAMS_BS):
                    ch = items[st : st + W202_DREAMS_BS]
                    z, _ = dr_model(*_dr_collate(ch, device))
                    if check_p and st == 0 and len(ch) >= 2:
                        k_p = min(10, len(ch))
                        z1 = torch.cat([dr_model(*_dr_collate(ch[j : j + 1], device))[0] for j in range(k_p)], dim=0)
                        dreamsfp_fp32_diff = float((z[:k_p] - z1).abs().max().item())
                        assert dreamsfp_fp32_diff < 1e-4, f"DreamsFP math SDP fp32 diff: {dreamsfp_fp32_diff}"
                    zs.append(z.float().cpu().numpy())
            return np.concatenate(zs, axis=0)

        z_s_all = _infer_dr(single_items, check_p=True)
        z_m_all = _infer_dr(merged_items, check_p=False)

        dr_mid_to_i = {m: i for i, m in enumerate(target_dr_mids)}
        Z_s = np.zeros((len(target_dr_mids), 10226), dtype=np.float32)
        c_s = np.zeros(len(target_dr_mids), dtype=np.int32)
        for vec, m in zip(z_s_all, single_mids):
            mi = dr_mid_to_i[m]
            Z_s[mi] += vec
            c_s[mi] += 1
        Z_s /= np.maximum(c_s[:, None], 1)

        Z_m = np.zeros((len(target_dr_mids), 10226), dtype=np.float32)
        c_m = np.zeros(len(target_dr_mids), dtype=np.int32)
        for vec, m in zip(z_m_all, merged_mids):
            mi = dr_mid_to_i[m]
            Z_m[mi] += vec
            c_m[mi] += 1
        Z_m /= np.maximum(c_m[:, None], 1)

        Z_b = 0.5 * (Z_s + Z_m)
        Z_bn = Z_b / np.maximum(np.linalg.norm(Z_b, axis=1, keepdims=True), 1e-8)
        Z_bn_t = torch.from_numpy(Z_bn).to(device)
        dr_mol_z = dr_mid_to_i
    else:
        Z_bn_t = None

    del dr_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    def _score_dr_mols(active_mids, c2_m, wide_m):
        out = {}
        if Z_bn_t is None:
            return out
        for m in active_mids:
            mi = dr_mol_z.get(m)
            if mi is None:
                continue
            full_list = c2_m[m] + wide_m[m]
            n2 = len(c2_m[m])
            vals = [None] * len(full_list)
            vpos = [pos for pos, s in enumerate(full_list) if dr_fps[smi_to_uidx[s]] is not None]
            if vpos:
                zb = Z_bn_t[mi]
                for st in range(0, len(vpos), 1024):
                    sub_pos = vpos[st : st + 1024]
                    pks = np.stack([dr_fps[smi_to_uidx[full_list[p]]] for p in sub_pos], axis=0)
                    f_t = torch.from_numpy(np.unpackbits(pks, axis=1)[:, :10226].astype(np.float32)).to(device)
                    fn = f_t / f_t.sum(1, keepdim=True).clamp_min(1.0).sqrt()
                    sc_np = (fn @ zb).cpu().numpy()
                    for p, sv in zip(sub_pos, sc_np):
                        vals[p] = float(sv)
            out[m] = (vals[:n2], vals[n2:])
        return out

    dr_main_scores = _score_dr_mols(main_active, main_c2_map, main_wide_map)
    dr_st_scores = _score_dr_mols(st_active, st_c2_map, st_wide_map) if st_active is not None else {}
    dr_sec = round(time.time() - t_dr0, 2)
    dr_fps.clear()
    del Z_bn_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    def _zscore(vals):
        arr = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in vals], dtype=np.float64)
        ok = np.isfinite(arr)
        if int(ok.sum()) < 2:
            return np.zeros(len(arr), dtype=np.float64), 0
        mu, sd = float(arr[ok].mean()), float(arr[ok].std())
        if sd <= 1e-8:
            return np.zeros(len(arr), dtype=np.float64), 0
        return np.where(ok, (arr - mu) / sd, 0.0), int(ok.sum())

    def _zscore_nan(vals):
        arr = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in vals], dtype=np.float64)
        ok = np.isfinite(arr)
        if int(ok.sum()) < 2:
            return np.zeros(len(arr), dtype=np.float64), False
        mu, sd = float(arr[ok].mean()), float(arr[ok].std())
        if sd <= 1e-8:
            return np.zeros(len(arr), dtype=np.float64), False
        return np.where(ok, (arr - mu) / sd, np.nan), True

    def _logrank_z(vals):
        arr = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in vals], dtype=np.float64)
        ok = np.isfinite(arr)
        n = len(arr)
        if int(ok.sum()) < 2:
            return np.zeros(n, dtype=np.float64), 0
        fin_i = np.flatnonzero(ok)
        ord_ok = np.argsort(-arr[ok], kind="stable")
        rks = np.full(n, n + 1.0, dtype=np.float64)
        rks[fin_i[ord_ok]] = np.arange(1, len(fin_i) + 1, dtype=np.float64)
        return _zscore(-np.log(1.0 + rks))

    def _z_against_c2(c2_vals, w_vals, fill_val=np.nan):
        cv = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in c2_vals], dtype=np.float64)
        wv = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in w_vals], dtype=np.float64)
        ok = np.isfinite(cv)
        if int(ok.sum()) < 2 or float(cv[ok].std()) <= 1e-8:
            return np.full(len(wv), fill_val, dtype=np.float64), False
        mu, sd = float(cv[ok].mean()), float(cv[ok].std())
        return np.where(np.isfinite(wv), (wv - mu) / sd, fill_val), True

    def _emp_logrank_z(ref_vals, tgt_vals):
        rv = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in ref_vals], dtype=np.float64)
        tv = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in tgt_vals], dtype=np.float64)
        ok = np.isfinite(rv)
        n_ok = int(ok.sum())
        if n_ok < 2:
            return np.full(len(tv), np.nan, dtype=np.float64), False
        ref_lr = -np.log(1.0 + np.arange(n_ok, dtype=np.float64))
        mu, sd = float(ref_lr.mean()), float(ref_lr.std())
        if sd <= 1e-8:
            return np.full(len(tv), np.nan, dtype=np.float64), False
        rv_ok = rv[ok]
        out = np.full(len(tv), np.nan, dtype=np.float64)
        for i, v in enumerate(tv):
            if np.isfinite(v):
                r_i = int(np.sum(rv_ok > v))
                out[i] = (-np.log(1.0 + r_i) - mu) / sd
        return out, True

    def _select_wide_top25_w202(active_mids, c2_m, wide_m, wmeta_m, i2_bi_res, i3_bi_res, sgx1_res, sgx2_res, gsf_res, dr_res):
        fiora_cand_map = {}
        top25_info = {}
        for m in active_mids:
            wlist = wide_m[m]
            wm = wmeta_m[m]
            nw = len(wlist)
            if nw == 0:
                fiora_cand_map[m] = list(c2_m[m])
                top25_info[m] = []
                continue
            i2_w = i2_bi_res.get(m, ([], []))[1]
            i3_w = i3_bi_res.get(m, ([], []))[1]
            s1_w = sgx1_res.get(m, ([], []))[1]
            s2_w = sgx2_res.get(m, ([], []))[1]
            gs_w = gsf_res.get(m, ([], []))[1]
            dr_w = dr_res.get(m, ([], []))[1]

            z_gs, gok = _zscore_nan(gs_w if len(gs_w) == nw else [None] * nw)
            z_s1, s1ok = _zscore_nan(s1_w if len(s1_w) == nw else [None] * nw)
            z_s2, s2ok = _zscore_nan(s2_w if len(s2_w) == nw else [None] * nw)
            if s1ok and s2ok:
                z_sg = 0.5 * (z_s1 + z_s2)
                sok = True
            elif s1ok:
                z_sg, sok = z_s1, True
            elif s2ok:
                z_sg, sok = z_s2, True
            else:
                z_sg, sok = np.zeros(nw, dtype=np.float64), False

            z_i2, i2ok = _zscore_nan(i2_w if len(i2_w) == nw else [None] * nw)
            z_i3, i3ok = _zscore_nan(i3_w if len(i3_w) == nw else [None] * nw)
            if i2ok and i3ok:
                z_ib = 0.5 * (z_i2 + z_i3)
                iok = True
            elif i2ok:
                z_ib, iok = z_i2, True
            elif i3ok:
                z_ib, iok = z_i3, True
            else:
                z_ib, iok = np.zeros(nw, dtype=np.float64), False

            z_dr, drok = _zscore_nan(dr_w if len(dr_w) == nw else [None] * nw)
            z_sc, scok = _zscore_nan([x[0] for x in wm])
            z_pop, popok = _zscore_nan([x[1] for x in wm])

            num = np.zeros(nw, dtype=np.float64)
            ws = np.zeros(nw, dtype=np.float64)
            for arr_z, ok_f, wt in [
                (z_gs, gok, 0.30), (z_sg, sok, 0.30), (z_ib, iok, 0.15),
                (z_dr, drok, 0.25), (z_sc, scok, 0.20), (z_pop, popok, 0.15),
            ]:
                if not ok_f:
                    continue
                fin = np.isfinite(arr_z)
                num += np.where(fin, wt * arr_z, 0.0)
                ws += np.where(fin, wt, 0.0)
            sel_sc = np.where(ws > 0.0, num / np.maximum(ws, 1e-8), -999.0)
            ord_idx = sorted(range(nw), key=lambda idx: (-float(sel_sc[idx]), idx))[:W203_WIDE_CAP]
            top25_info[m] = [(idx, wlist[idx], float(wm[idx][0]), float(wm[idx][1]), float(sel_sc[idx])) for idx in ord_idx]
            fiora_cand_map[m] = list(c2_m[m]) + [wlist[idx] for idx in ord_idx]
        return fiora_cand_map, top25_info

    main_fiora_map, main_top25_wide = _select_wide_top25_w202(
        main_active, main_c2_map, main_wide_map, main_wmeta_map,
        iso_s2_bi_main, iso_s3_bi_main, sgx1_main_scores, sgx2_main_scores, gsf_main_scores, dr_main_scores,
    )
    st_fiora_map, st_top25_wide = ({}, {})
    if st_active is not None:
        st_fiora_map, st_top25_wide = _select_wide_top25_w202(
            st_active, st_c2_map, st_wide_map, st_wmeta_map,
            iso_s2_bi_st, iso_s3_bi_st, sgx1_st_scores, sgx2_st_scores, gsf_st_scores, dr_st_scores,
        )

    # ---------------- Stage 5: Dual FIORA-v2 (w198a_ep4, FT_WEIGHT=0.80) ----------------
    t_f0 = time.time()
    from torch_geometric.data import Batch, Data
    from fiora.GNN.FioraModel import FioraModel
    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
    from fiora.MOL.Metabolite import Metabolite
    from fiora.MOL.constants import DEFAULT_MODE_MAP

    def patch_edge_module(m_net):
        ep = m_net.edge_module
        def fixed_concat_node_pairs(self, X, batch):
            src, dst = batch["edge_index"]
            node_pairs = torch.cat([X[src], X[dst]], dim=1)
            if self.subgraph_features:
                num_edges = batch.edge_index.size(1)
                ptr_off = batch.ptr[batch.batch[src]].unsqueeze(1)
                raw_l, raw_r = batch.subgraph_idx_left, batch.subgraph_idx_right
                left_flat, right_flat = (raw_l + ptr_off).flatten(), (raw_r + ptr_off).flatten()
                left_mask, right_mask = (raw_l >= 0).flatten(), (raw_r >= 0).flatten()
                left_b = torch.arange(num_edges, device=X.device).repeat_interleave(raw_l.size(1))
                right_b = torch.arange(num_edges, device=X.device).repeat_interleave(raw_r.size(1))
                pooled_left = torch.zeros(num_edges, X.size(1), device=X.device, dtype=X.dtype)
                pooled_right = torch.zeros(num_edges, X.size(1), device=X.device, dtype=X.dtype)
                if left_mask.any():
                    pooled_left = self.pooling_func(X[left_flat[left_mask]], left_b[left_mask], size=num_edges)
                if right_mask.any():
                    pooled_right = self.pooling_func(X[right_flat[right_mask]], right_b[right_mask], size=num_edges)
                node_pairs = torch.cat([node_pairs, torch.cat([pooled_left, pooled_right], dim=1), batch["edge_elem_comp"]], dim=1)
            return node_pairs
        ep.concat_node_pairs = types.MethodType(fixed_concat_node_pairs, ep)

    base_pt = str(fiora_zs_state).replace("_state.pt", ".pt")
    model_zs = FioraModel.load_from_state_dict(base_pt).eval().to(device)
    patch_edge_module(model_zs)
    model_ft = FioraModel.load_from_state_dict(base_pt)
    patch_edge_module(model_ft)
    ft_ck = _w203_safe_torch_load(fiora_ft_ckpt)
    model_ft.load_state_dict(ft_ck["model_state"], strict=True)
    model_ft.eval().to(device)

    sets = model_zs.model_params["setup_features_categorical_set"]
    node_enc = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond_enc = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
    setup_enc = CovariateFeatureEncoder(
        feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
        sets_overwrite=sets,
    )
    rt_enc = CovariateFeatureEncoder(feature_list=["molecular_weight", "precursor_mode", "instrument"], sets_overwrite=sets)
    setup_enc.normalize_features["collision_energy"]["max"] = 100.0
    setup_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    rt_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    m_stride = len(DEFAULT_MODE_MAP) * 2

    def verify_fiora_batch_parity(net):
        cases = [
            ("Cc1ccc(C(=O)O)cc1", "[M-H]-", 30.0),
            ("CC(=O)Nc1ccc(O)cc1", "[M-H]-", 35.0),
            ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", "[M+H]+", 25.0),
            ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", "[M+H]+", 40.0),
        ]
        dlist, singles = [], []
        for smi, add, ce in cases:
            m = Metabolite(smi)
            m.create_molecular_structure_graph()
            m.compute_graph_attributes(node_enc, bond_enc)
            m.fragment_MOL(depth=1)
            m.add_metadata({"name": "q", "collision_energy": ce, "instrument": "HCD", "precursor_mode": add}, setup_enc, rt_enc)
            d = m.as_geometric_data(with_labels=False)
            dlist.append(d)
            with torch.no_grad():
                singles.append(net(Batch.from_data_list([d]).to(device))["fragment_probs"].detach().cpu().numpy())
        mw = max(d.subgraph_idx_left.size(1) for d in dlist)
        padded = []
        for d in dlist:
            e = d.edge_index.size(1)
            sl = torch.full((e, mw), -1, dtype=torch.long)
            sr = torch.full((e, mw), -1, dtype=torch.long)
            sl[:, : d.subgraph_idx_left.size(1)] = d.subgraph_idx_left
            sr[:, : d.subgraph_idx_right.size(1)] = d.subgraph_idx_right
            padded.append(Data(
                x=d.x, edge_index=d.edge_index, edge_type=d.edge_type, edge_attr=d.edge_attr,
                edge_elem_comp=d.edge_elem_comp, subgraph_idx_left=sl, subgraph_idx_right=sr,
                static_graph_features=d.static_graph_features, static_edge_features=d.static_edge_features,
                static_rt_features=d.static_rt_features,
            ))
        with torch.no_grad():
            bout = net(Batch.from_data_list(padded).to(device))
            bfp, bsp = bout["fragment_probs"].detach().cpu().numpy(), bout["segment_ptr"].detach().cpu().numpy()
        max_diff = max(float(np.max(np.abs(singles[i] - bfp[bsp[i] : bsp[i + 1]]))) for i in range(len(singles)))
        assert max_diff < 1e-5, f"fiora batch parity failed: {max_diff}"
        return max_diff

    fiora_zs_batch_diff = verify_fiora_batch_parity(model_zs)
    fiora_ft_batch_diff = verify_fiora_batch_parity(model_ft)

    def _weight_entropy(p):
        p = p / p.sum()
        s = float(-np.sum(p * np.log(p)))
        if s < 3.0:
            p = p ** (0.25 + 0.25 * s)
            p = p / p.sum()
        return p

    def entropy_sim(mz1, i1, mz2, i2, tol=W203_FIORA_TOL):
        if len(mz1) == 0 or len(mz2) == 0:
            return 0.0
        a, b = _weight_entropy(np.asarray(i1, dtype=np.float64)), _weight_entropy(np.asarray(i2, dtype=np.float64))
        used, ua, merged = np.zeros(len(mz2), dtype=bool), np.zeros(len(mz1), dtype=bool), []
        for i in np.argsort(-a):
            j0, j1 = int(np.searchsorted(mz2, mz1[i] - tol)), int(np.searchsorted(mz2, mz1[i] + tol, "right"))
            best, bj = -1.0, -1
            for j in range(j0, j1):
                if not used[j] and b[j] > best:
                    best, bj = float(b[j]), j
            if bj >= 0:
                used[bj], ua[i] = True, True
                merged.append(float(a[i] + b[bj]))
        rest = np.concatenate([a[~ua], b[~used], np.asarray(merged, dtype=np.float64)])
        ab = rest / 2.0
        ab = ab[ab > 0.0]
        sa = float(-np.sum(a[a > 0.0] * np.log(a[a > 0.0])))
        sb = float(-np.sum(b[b > 0.0] * np.log(b[b > 0.0])))
        sab = float(-np.sum(ab * np.log(ab)))
        return float(max(0.0, 1.0 - (2.0 * sab - sa - sb) / math.log(4.0)))

    def _probs_to_spec(probs, slots_add):
        mz_acc = {}
        for fidx, mz_val, annot in slots_add:
            inten = float(probs[-1] if fidx < 0 else probs[fidx])
            if inten > 0.001 or fidx < 0:
                k = (mz_val, annot)
                mz_acc[k] = mz_acc.get(k, 0.0) + inten
        if mz_acc:
            mzs = np.asarray([k[0] for k in mz_acc], dtype=np.float64)
            its = np.asarray(list(mz_acc.values()), dtype=np.float64)
            o = np.argsort(mzs)
            return mzs[o], its[o]
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    def _featurize_fiora(smi):
        m = Metabolite(smi)
        if not m.is_single_connected_structure():
            return None
        m.create_molecular_structure_graph()
        m.compute_graph_attributes(node_enc, bond_enc)
        if len(m.edges_as_tuples) == 0:
            return None
        m.fragment_MOL(depth=1)
        m.add_metadata({"name": "q", "collision_energy": 40.0, "instrument": "HCD", "precursor_mode": "[M+H]+"}, setup_enc, rt_enc)
        emap = m.fragmentation_tree.edge_map
        root = emap[None]
        slots = {}
        for pm in ("[M+H]+", "[M-H]-"):
            items = [(-1, float(root.mz[pm]), f"{root.smiles}//{pm}")]
            for ei, edge in enumerate(m.edges_as_tuples):
                if edge[0] > edge[1]:
                    continue
                fr = emap.get(edge)
                if not fr:
                    continue
                for side, off in (("left", 0), ("right", len(DEFAULT_MODE_MAP))):
                    f = fr.get(side)
                    if f:
                        for mode, midx in DEFAULT_MODE_MAP.items():
                            mstr = mode if pm == "[M+H]+" else mode.replace("]+", "]-")
                            items.append((ei * m_stride + ((midx + off) % m_stride), float(f.mz[mode]), f"{f.smiles}//{mstr}"))
            slots[pm] = items
        lv = int((m.subgraph_idx_left >= 0).sum(dim=1).max().item())
        rv = int((m.subgraph_idx_right >= 0).sum(dim=1).max().item())
        sw = max(1, lv, rv)
        d = m.as_geometric_data(with_labels=False)
        return dict(
            mol=m, slots=slots, x=d.x, edge_index=d.edge_index, edge_type=d.edge_type,
            edge_attr=d.edge_attr, edge_elem_comp=d.edge_elem_comp,
            sub_left=d.subgraph_idx_left[:, :sw].to(torch.long),
            sub_right=d.subgraph_idx_right[:, :sw].to(torch.long),
            sub_w=sw,
        )

    def _score_fiora_mols(active_mids, c2_m, cand_map):
        out_scores, n_scored, n_wide_scored, n_failed = {}, 0, 0, 0
        target_mids = [m for m in active_mids if m in fiora_specs]
        for start in range(0, len(target_mids), W202_CHUNK_MOLS):
            cmids = target_mids[start : start + W202_CHUNK_MOLS]
            smis = sorted({s for m in cmids for s in cand_map[m]})
            ccache = {}
            for s in smis:
                try:
                    frec = _featurize_fiora(s)
                    if frec is not None:
                        ccache[s] = frec
                    else:
                        n_failed += 1
                except Exception:
                    n_failed += 1
            jobs = sorted({(s, sp[0], sp[1]) for m in cmids for sp in fiora_specs[m] for s in cand_map[m] if s in ccache})
            sim_zs, sim_ft = {}, {}
            with torch.no_grad():
                for j0 in range(0, len(jobs), W202_FIORA_BS):
                    ch = jobs[j0 : j0 + W202_FIORA_BS]
                    mw = max(ccache[smi]["sub_w"] for smi, _, _ in ch)
                    dlist = []
                    for smi, add, ce in ch:
                        c = ccache[smi]
                        mo = c["mol"]
                        mo.add_metadata({"name": "q", "collision_energy": float(ce), "instrument": "HCD", "precursor_mode": add}, setup_enc, rt_enc)
                        e, sw = c["edge_index"].shape[1], c["sub_w"]
                        sl, sr = torch.full((e, mw), -1, dtype=torch.long), torch.full((e, mw), -1, dtype=torch.long)
                        sl[:, :sw], sr[:, :sw] = c["sub_left"], c["sub_right"]
                        sg = mo.setup_features.to(torch.float32)
                        dlist.append(Data(
                            x=c["x"], edge_index=c["edge_index"], edge_type=c["edge_type"],
                            edge_attr=c["edge_attr"], edge_elem_comp=c["edge_elem_comp"],
                            subgraph_idx_left=sl, subgraph_idx_right=sr,
                            static_graph_features=sg, static_edge_features=sg.expand(e, -1).contiguous(),
                            static_rt_features=mo.rt_setup_features.to(torch.float32),
                        ))
                    bdev = Batch.from_data_list(dlist).to(device)
                    bz, bf = model_zs(bdev), model_ft(bdev)
                    fpz, spz = bz["fragment_probs"].detach().cpu().numpy(), bz["segment_ptr"].detach().cpu().numpy()
                    fpf, spf = bf["fragment_probs"].detach().cpu().numpy(), bf["segment_ptr"].detach().cpu().numpy()
                    for i, (smi, add, ce) in enumerate(ch):
                        sa = ccache[smi]["slots"][add]
                        sim_zs[(smi, add, ce)] = _probs_to_spec(fpz[spz[i] : spz[i + 1]], sa)
                        sim_ft[(smi, add, ce)] = _probs_to_spec(fpf[spf[i] : spf[i + 1]], sa)
            for m in cmids:
                sps, n2 = fiora_specs[m], len(c2_m[m])
                c2_s, w_s = [], []
                for idx_c, smi in enumerate(cand_map[m]):
                    val = None
                    if smi in ccache:
                        sims = []
                        for add, ce, mz_q, it_q in sps:
                            pm0, pi0 = sim_zs.get((smi, add, ce), (np.zeros(0), np.zeros(0)))
                            pm1, pi1 = sim_ft.get((smi, add, ce), (np.zeros(0), np.zeros(0)))
                            s0 = entropy_sim(mz_q, it_q, pm0, pi0, tol=W203_FIORA_TOL)
                            s1 = entropy_sim(mz_q, it_q, pm1, pi1, tol=W203_FIORA_TOL)
                            sims.append((1.0 - W203_FIORA_FT_WEIGHT) * s0 + W203_FIORA_FT_WEIGHT * s1)
                        if sims:
                            val = float(np.mean(sims))
                            n_scored += 1
                            if idx_c >= n2:
                                n_wide_scored += 1
                    if idx_c < n2:
                        c2_s.append(val)
                    else:
                        w_s.append(val)
                out_scores[m] = (c2_s, w_s)
            ccache.clear(); sim_zs.clear(); sim_ft.clear(); gc.collect()
        return out_scores, n_scored, n_wide_scored, n_failed

    fiora_main_scores, fiora_main_scored, fiora_main_wide_scored, fiora_main_failed = _score_fiora_mols(main_active, main_c2_map, main_fiora_map)
    if not is_rerun and any(m in fiora_specs for m in main_active):
        assert fiora_main_scored > 0, f"FIORA scored 0 (failed={fiora_main_failed})"
    fiora_main_nz = sum(1 for m in main_active for v in fiora_main_scores.get(m, ([], []))[0] if v is not None and v > 0.05)
    if not is_rerun and fiora_main_scored > 0:
        assert fiora_main_nz >= max(1, fiora_main_scored // 4), f"FIORA near-zero: nz={fiora_main_nz}/{fiora_main_scored}"
    fiora_st_scores = {}
    if st_active is not None:
        fiora_st_scores, fiora_st_scored, fiora_st_wide_scored, fiora_st_failed = _score_fiora_mols(st_active, st_c2_map, st_fiora_map)
        if not is_rerun and any(m in fiora_specs for m in st_active):
            assert fiora_st_scored > 0 and fiora_st_wide_scored > 0, (fiora_st_scored, fiora_st_wide_scored, fiora_st_failed)
    fiora_sec = round(time.time() - t_f0, 2)
    del model_zs, model_ft
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # ---------------- Stage 6: SMARTS Biotransform + Stereo-Free NPX + PhysBreak-ST (`st_folds_refit`) ----------------
    t_pb0 = time.time()
    c2_lookup_all = {m: main_c2_map[m] for m in main_active}
    top25_lookup_all = {m: [x[1] for x in main_top25_wide.get(m, [])] for m in main_active}
    if st_active is not None:
        for m in st_active:
            c2_lookup_all.setdefault(m, st_c2_map[m])
            top25_lookup_all.setdefault(m, [x[1] for x in st_top25_wide.get(m, [])])

    all_active_mids = sorted({m for m in (list(main_active) + list(st_active or [])) if m in raw_specs})

    from rdkit.Chem import Descriptors as _RDesc, MACCSkeys as _RMACCS, rdFingerprintGenerator as _RFGen, rdMolDescriptors as _RMDesc
    from rdkit.Chem.MolStandardize import rdMolStandardize as _RMS
    from rdkit.Chem.Scaffolds import MurckoScaffold as _RMurcko

    _te_canon = _RMS.TautomerEnumerator()
    _te_canon.SetMaxTautomers(64)
    _te_canon.SetMaxTransforms(64)
    _te_tan = _RMS.TautomerEnumerator()
    _te_tan.SetMaxTautomers(24)
    _te_tan.SetMaxTransforms(24)
    _tk14_cache: dict[str, str | None] = {}
    _form_cache: dict[str, str | None] = {}
    _tan_fp_cache: dict[str, np.ndarray] = {}
    _tan_r3_cache: dict[str, np.ndarray] = {}
    _tan_mc_cache: dict[str, np.ndarray] = {}
    _murcko_cache: dict[str, tuple[str, str, np.ndarray]] = {}
    _morg2048 = _RFGen.GetMorganGenerator(radius=2, fpSize=2048)
    _morg2048_r3 = _RFGen.GetMorganGenerator(radius=3, fpSize=2048)

    def _taut_key14(smi: str) -> str | None:
        s = str(smi).strip()
        if s in _tk14_cache:
            return _tk14_cache[s]
        ik = None
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                try:
                    mc = _te_canon.Canonicalize(mol) if mol.GetNumAtoms() <= 96 else mol
                except Exception:
                    mc = mol
                ik = Chem.MolToInchiKey(mc)[:14] or None
        except Exception:
            ik = _key14(s)
        _tk14_cache[s] = ik
        return ik

    def _formula_of(smi: str) -> str | None:
        s = str(smi).strip()
        if s in _form_cache:
            return _form_cache[s]
        f = None
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                f = _RMDesc.CalcMolFormula(mol)
        except Exception:
            f = None
        _form_cache[s] = f
        return f

    _ADDUCT_DELTA_MASS = {
        "[M+H]+": 1.0072764668,
        "[M-H]-": -1.0072764668,
        "[M+Na]+": 22.989218,
        "[M+NH4]+": 18.033823,
        "[M+K]+": 38.963158,
        "[M-H2O+H]+": -17.003288,
        "[M+CH2O2-H]-": 44.998201,
        "[M+HCOO]-": 44.998201,
        "[M+Cl]-": 34.969402,
        "[M+C2H4O2-H]-": 59.013851,
        "[M+CH3COO]-": 59.013851,
        "[M+Li]+": 7.015455,
    }

    def _estimate_neutral_mass(mid: str, orig_cands: list[str]) -> float:
        vals = []
        for sp in raw_specs.get(mid, []):
            ad = str(sp.get("adduct", "")).strip()
            pr = float(sp.get("precursor_mz", 0.0))
            if pr > 50.0 and ad in _ADDUCT_DELTA_MASS:
                vals.append(pr - _ADDUCT_DELTA_MASS[ad])
        if vals:
            return float(np.median(vals))
        for s in orig_cands[:2]:
            try:
                m = Chem.MolFromSmiles(str(s))
                if m is not None:
                    return float(_RDesc.ExactMolWt(m))
            except Exception:
                pass
        return 0.0

    # Generate candidate SMARTS 1-step metabolic analogs before NPX filtering
    smarts_raw_map: dict[str, list[str]] = {}
    for m in all_active_mids:
        oc = c2_lookup_all[m]
        ex_taut = {tk for s in (oc + top25_lookup_all[m]) for tk in (_taut_key14(s),) if tk}
        nm = _estimate_neutral_mass(m, oc)
        cands_sm = smarts_mod.generate_1step_biotransform_analogs(oc[:2], nm, ex_taut, ppm_tol=4.5, max_out=8) if nm > 50.0 else []
        smarts_raw_map[m] = [s for s in cands_sm if (_taut_key14(s) or "") not in ex_taut]

    # Run Stereo-Free NPX compiled LightGBM trees on ALL orig25 + top25_wide + candidate SMARTS
    pb_bundle = _w203_safe_torch_load(pb_bundle_path)
    st_states_refit = pb_bundle.get("st_folds_refit") or pb_bundle["st_folds_cv"]
    npx_trees = pb_bundle["npx_trees"]
    pb_in_dim = int(pb_bundle.get("in_dim", 64))
    pb_d_model = int(pb_bundle.get("d_model", 128))
    pb_n_layers = int(pb_bundle.get("n_layers", 3))
    pb_n_heads = int(pb_bundle.get("n_heads", 4))
    del pb_bundle
    gc.collect()

    def _predict_compiled_trees(tree_dict: dict, X: np.ndarray) -> np.ndarray:
        X64 = np.asarray(X, dtype=np.float64)
        N = X64.shape[0]
        left = tree_dict["left"]
        right = tree_dict["right"]
        feat = tree_dict["feat"]
        thresh = tree_dict["thresh"]
        val = tree_dict["val"]
        out = np.zeros(N, dtype=np.float64)
        for t in range(left.shape[0]):
            lc_t, rc_t, ft_t, th_t, vl_t = left[t], right[t], feat[t], thresh[t], val[t]
            node = np.zeros(N, dtype=np.int32)
            while True:
                is_int = lc_t[node] >= 0
                if not np.any(is_int):
                    break
                act = np.flatnonzero(is_int)
                nd = node[act]
                node[act] = np.where(X64[act, ft_t[nd]] <= th_t[nd], lc_t[nd], rc_t[nd])
            out += vl_t[node]
        return out

    npx_all_uniq = sorted({
        s for m in all_active_mids for s in (c2_lookup_all[m] + top25_lookup_all[m] + smarts_raw_map.get(m, []))
    })
    if len(npx_all_uniq) > 200:
        with mp.get_context("spawn").Pool(min(4, max(1, os.cpu_count() or 2)), initializer=w204_mp_worker.init_npx, initargs=(str(npx_mod_path),)) as pool:
            npx_vecs = pool.map(w204_mp_worker.feat_npx, npx_all_uniq, chunksize=256)
    elif len(npx_all_uniq) > 0:
        w204_mp_worker.init_npx(str(npx_mod_path))
        npx_vecs = [w204_mp_worker.feat_npx(s) for s in npx_all_uniq]
    else:
        npx_vecs = []

    npx_ok_arr = np.array([v is not None for v in npx_vecs], dtype=bool)
    n_npx_dim = int(npx_mod.N_NPX_TOTAL)
    npx_X = np.stack([v if v is not None else np.zeros(n_npx_dim, dtype=np.float32) for v in npx_vecs], axis=0) if npx_all_uniq else np.zeros((0, n_npx_dim), dtype=np.float32)
    npx_raw_all = sum(_predict_compiled_trees(ct, npx_X) for ct in npx_trees) / float(max(1, len(npx_trees))) if len(npx_X) > 0 else np.zeros(0, dtype=np.float64)
    chk_npx_ix = np.flatnonzero(npx_ok_arr)[:32]
    npx_batch_diff = 0.0
    if len(chk_npx_ix) >= 2:
        npx_sing = np.array([
            float(sum(_predict_compiled_trees(ct, npx_X[i : i + 1])[0] for ct in npx_trees) / len(npx_trees))
            for i in chk_npx_ix
        ])
        npx_batch_diff = float(np.max(np.abs(npx_raw_all[chk_npx_ix] - npx_sing)))
    assert npx_batch_diff < 1e-5, f"NPX batch parity failed: {npx_batch_diff}"
    smi_to_npx = {
        s: (float(np.clip(npx_raw_all[i], -5.0, 5.0)) if npx_ok_arr[i] else None)
        for i, s in enumerate(npx_all_uniq)
    }
    del npx_vecs, npx_X, npx_raw_all, npx_ok_arr

    # Filter SMARTS biotransform candidates to up to 2 NP-gated (npx >= 0.25) distinct-tautomer analogs
    smarts_kept_map: dict[str, list[str]] = {}
    smarts_generated_total = 0
    for m in all_active_mids:
        kept_sm = []
        seen_t_sm = {tk for s in (c2_lookup_all[m] + top25_lookup_all[m]) for tk in (_taut_key14(s),) if tk}
        for s in smarts_raw_map.get(m, []):
            nv = smi_to_npx.get(s)
            tk = _taut_key14(s)
            if nv is not None and nv >= W204_NPX_GATE and tk and tk not in seen_t_sm:
                seen_t_sm.add(tk)
                kept_sm.append(s)
                if len(kept_sm) >= 2:
                    break
        smarts_kept_map[m] = kept_sm
        smarts_generated_total += len(kept_sm)

    wide_all_lookup = {m: (top25_lookup_all[m] + smarts_kept_map.get(m, [])) for m in all_active_mids}
    wide_is_smarts_map = {
        m: ([False] * len(top25_lookup_all[m]) + [True] * len(smarts_kept_map.get(m, [])))
        for m in all_active_mids
    }
    npx_orig_scores = {m: [smi_to_npx.get(s) for s in c2_lookup_all[m]] for m in all_active_mids}
    npx_wide_scores = {m: [smi_to_npx.get(s) for s in wide_all_lookup[m]] for m in all_active_mids}

    # PhysBreak-SetTransformer (`st_folds_refit`) on orig25 + top25_wide + smarts
    joint_pb_uniq = sorted({s for m in all_active_mids for s in (c2_lookup_all[m] + wide_all_lookup[m])})
    if len(joint_pb_uniq) > 200:
        with mp.get_context("spawn").Pool(min(4, max(1, os.cpu_count() or 2)), initializer=w204_mp_worker.init_pb, initargs=(str(pb_feat_path),), maxtasksperchild=150) as pool:
            pb_cands_list = pool.map(w204_mp_worker.feat_pb, joint_pb_uniq, chunksize=128)
    elif len(joint_pb_uniq) > 0:
        w204_mp_worker.init_pb(str(pb_feat_path))
        pb_cands_list = [w204_mp_worker.feat_pb(s) for s in joint_pb_uniq]
    else:
        pb_cands_list = []
    pb_cache = dict(zip(joint_pb_uniq, pb_cands_list))
    del pb_cands_list

    pb_nets = []
    for sd in st_states_refit:
        net = pb_net_mod.PhysBreakSetTransformer(
            in_dim=pb_in_dim, d_model=pb_d_model, n_layers=pb_n_layers, n_heads=pb_n_heads, dropout=0.0
        ).to(device)
        net.load_state_dict(sd, strict=True)
        net.eval()
        pb_nets.append(net)

    pb_orig_scores, pb_wide_scores = {}, {}
    pb_st_fp32_diff = 0.0
    pb_wide_scored = 0
    if all_active_mids:
        max_k_pb = max(len(c2_lookup_all[m]) + len(wide_all_lookup[m]) for m in all_active_mids)
        X_pb = np.zeros((len(all_active_mids), max_k_pb, pb_in_dim), dtype=np.float32)
        V_pb = np.zeros((len(all_active_mids), max_k_pb), dtype=bool)
        for i, m in enumerate(all_active_mids):
            c_all = c2_lookup_all[m] + wide_all_lookup[m]
            f_m, v_m = pb_feat_mod.extract_slate_phys_features(raw_specs[m], c_all, cand_cache=pb_cache, tims_ppm_offset=-1.5)
            X_pb[i, : len(c_all)] = f_m
            V_pb[i, : len(c_all)] = v_m

        sc_pb = np.zeros((len(all_active_mids), max_k_pb), dtype=np.float64)
        with torch.inference_mode():
            k_chk = min(8, len(all_active_mids))
            if k_chk >= 2:
                xt0 = torch.from_numpy(X_pb[:k_chk]).to(device)
                vt0 = torch.from_numpy(V_pb[:k_chk]).to(device)
                b0 = pb_nets[0](xt0, vt0).float().cpu().numpy()
                s0 = np.concatenate([pb_nets[0](xt0[j : j + 1], vt0[j : j + 1]).float().cpu().numpy() for j in range(k_chk)], axis=0)
                pb_st_fp32_diff = float(np.max(np.abs(b0 - s0)))
                assert pb_st_fp32_diff < 1e-4, f"PhysBreak ST fp32 diff: {pb_st_fp32_diff}"
                del xt0, vt0
            for st in range(0, len(all_active_mids), 256):
                en = min(len(all_active_mids), st + 256)
                xt_b = torch.from_numpy(X_pb[st:en]).to(device)
                vt_b = torch.from_numpy(V_pb[st:en]).to(device)
                for net in pb_nets:
                    sc_pb[st:en] += net(xt_b, vt_b).float().cpu().numpy() / len(pb_nets)
                del xt_b, vt_b
        for i, m in enumerate(all_active_mids):
            n2 = len(c2_lookup_all[m])
            nw = len(wide_all_lookup[m])
            pb_orig_scores[m] = [float(sc_pb[i, p]) if V_pb[i, p] and np.isfinite(sc_pb[i, p]) else None for p in range(n2)]
            w_list_sc = []
            for p in range(nw):
                q = n2 + p
                val = float(sc_pb[i, q]) if V_pb[i, q] and np.isfinite(sc_pb[i, q]) else None
                if val is not None:
                    pb_wide_scored += 1
                w_list_sc.append(val)
            pb_wide_scores[m] = w_list_sc

    pb_sec = round(time.time() - t_pb0, 2)
    pb_cache.clear()
    del pb_nets, st_states_refit
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # Read upstream e160 & neon17 caches cleanly from globals()
    _c2_e160 = globals().get("_C2_E160_STATE")
    e160_ice_map = (_c2_e160.get("_ice_out") or {}) if isinstance(_c2_e160, dict) else {}
    e160_gl_map = (_c2_e160.get("_gl_out") or {}) if isinstance(_c2_e160, dict) else {}
    e160_v10_map = (_c2_e160.get("_v10_out") or {}) if isinstance(_c2_e160, dict) else {}
    e160_v9_map = (_c2_e160.get("_v9_out") or {}) if isinstance(_c2_e160, dict) else {}
    e160_cp_map = (_c2_e160.get("_cp_out") or {}) if isinstance(_c2_e160, dict) else {}
    e160_v11_map = (_c2_e160.get("_v11_out") or {}) if isinstance(_c2_e160, dict) else {}
    _n17_cos8_raw = globals().get("_NEON17_COS8")
    neon17_cos8_map = _n17_cos8_raw if isinstance(_n17_cos8_raw, dict) else {}

    # ---------------- Stage 6.5: V10 [3s: best+s9+s10] + V9-FwdFrag + V7-CrossPhys ----------------
    t_jn3_0 = time.time()
    v10_dir_s = str(v10_kit_path.resolve().parent)
    v9_dir_s = str(v9_kit_path.resolve().parent)
    v7x_dir_s = str(v7x_kit_path.resolve().parent)
    v7c_dir_s = str(v7c_kit_path.resolve().parent)
    for _p in (v7c_dir_s, v7x_dir_s, v9_dir_s, v10_dir_s):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    import magma_v2_kit as jn_mk
    import v6_phys_kit as jn_k6
    import v10_fwdfrag_kit as v10mod
    import v9_fwdfrag_kit as v9mod
    import v7_xinst_kit as v7kmod
    import v7_crossphys_kit as v7cmod

    jn3_target_mids = list(all_active_mids)
    jn3_meta = {
        "models_done": [], "parity": {}, "timings_sec": {}, "skipped_budget": False,
        "need_v10": True, "need_v9": True, "need_v7": True,
        "n_valid_recs": 0, "n_v10_scored": 0, "n_v9_scored": 0, "n_v7_scored": 0, "total_seconds": 0.0,
    }
    v10_orig_scores, v10_wide_scores = {}, {}
    v9_orig_scores, v9_wide_scores = {}, {}
    v7_orig_scores, v7_wide_scores = {}, {}

    if jn3_target_mids:
        _uh_jn = (time.time() - float(nb_t0)) / 3600.0 if isinstance(nb_t0, (int, float)) else 0.0
        _ls_jn = (W204_END_HOURS * 3600.0 - (time.time() - float(nb_t0))) if isinstance(nb_t0, (int, float)) else 99999.0
        if isinstance(nb_t0, (int, float)) and (_uh_jn >= W204_JN3_CUTOFF_HOURS or _ls_jn < 420.0):
            jn3_meta["skipped_budget"] = True
        else:
            jn3_uniq = sorted({s for m in jn3_target_mids for s in (c2_lookup_all[m] + wide_all_lookup[m])})
            if len(jn3_uniq) > 200:
                with mp.get_context("spawn").Pool(min(4, max(1, os.cpu_count() or 2)), initializer=w204_mp_worker.init_jn3, initargs=(v10_dir_s, True, True), maxtasksperchild=250) as pool:
                    jn3_list = pool.map(w204_mp_worker.feat_jn3, jn3_uniq, chunksize=48)
            elif len(jn3_uniq) > 0:
                w204_mp_worker.init_jn3(v10_dir_s, True, True)
                jn3_list = [w204_mp_worker.feat_jn3(s) for s in jn3_uniq]
            else:
                jn3_list = []
            jn3_recs = {s: r for s, r in zip(jn3_uniq, jn3_list) if r is not None}
            del jn3_list
            jn3_meta["n_valid_recs"] = len(jn3_recs)
            jn3_meta["timings_sec"]["feat_sec"] = round(time.time() - t_jn3_0, 2)

            jn3_flat = []
            for m in jn3_target_mids:
                for ci, s in enumerate(c2_lookup_all[m]):
                    jn3_flat.append((m, False, ci, s))
                for wi, s in enumerate(wide_all_lookup[m]):
                    jn3_flat.append((m, True, wi, s))

            jn3_mol_specs = defaultdict(list)
            for m in jn3_target_mids:
                for sp in raw_specs[m]:
                    add = str(sp["adduct"]).strip()
                    pol_f = float(jn_k6.parse_pol(sp["ionization_mode"], add))
                    pol_i = 1 if pol_f >= 0.0 else -1
                    ce_ev, ce_k = jn_k6.parse_ce(sp["collision_energy_ev"])
                    jn3_mol_specs[m].append({
                        "mzs": sp["mzs"], "ints": sp["intensities"],
                        "prec": float(sp["precursor_mz"]), "adduct": add, "add_id": int(jn_k6.adduct_to_index(add)),
                        "pol_f": pol_f, "pol_i": pol_i, "ce_ev": float(ce_ev), "ce_known": float(ce_k),
                        "is_tims": 1.0 if "tims" in sp["instrument_type"].lower() else 0.0,
                    })

            # ---- 6.5A: V10 (best + s9 + s10) ----
            t_v10_0 = time.time()
            v10_smis = sorted(s for s, r in jn3_recs.items() if r["fi255"] is not None and len(r["fi255"]["mass"]) > 0)
            v10_s2u = {s: i for i, s in enumerate(v10_smis)}
            v10_jobs = []
            for ri, (m, _, _, s) in enumerate(jn3_flat):
                u = v10_s2u.get(s)
                if u is None:
                    continue
                for sp in jn3_mol_specs[m]:
                    v10_jobs.append((ri, u, sp))

            v10_ckpt_specs = [
                ("v10_best", v10_best_path),
                ("v10ours_s9", v10_s9_path),
                ("v10ours_s10", v10_s10_path),
            ]
            v10_row_sum = np.zeros(len(jn3_flat), dtype=np.float64)
            v10_row_cnt = np.zeros(len(jn3_flat), dtype=np.int32)
            for tag, ck_p in v10_ckpt_specs:
                if isinstance(nb_t0, (int, float)) and ((time.time() - float(nb_t0)) / 3600.0 >= W204_JN3_CUTOFF_HOURS):
                    jn3_meta["skipped_budget"] = True
                    break
                t_c0 = time.time()
                ck = _w203_safe_torch_load(ck_p)
                cfg = dict(ck.get("cfg", {}))
                mf_v10 = int(cfg.get("max_frags", 256))
                net = v10mod.V10TimsFwdFragGPS(cfg).to(device)
                net.load_state_dict(ck["state_dict"], strict=True)
                net.eval()
                del ck

                enc_cache = [None] * len(v10_smis)
                with torch.inference_mode():
                    for st in range(0, len(v10_smis), 128):
                        en = min(len(v10_smis), st + 128)
                        recs_b = [jn3_recs[v10_smis[u]] for u in range(st, en)]
                        gb = jn_k6.collate_graphs([r["g"] for r in recs_b], device)
                        H, a_val, g_mol, adj, atom_elem = net.encode_graphs(gb, edge_drop=0.0)
                        Hc, avc, gmc, adjc, aec = H.half().cpu(), a_val.cpu(), g_mol.half().cpu(), adj.bool().cpu(), atom_elem.to(torch.uint8).cpu()
                        for li, r in enumerate(recs_b):
                            na = int(r["na"])
                            enc_cache[st + li] = (Hc[li, :na].clone(), avc[li, :na].clone(), gmc[li].clone(), adjc[li, :na, :na].clone(), aec[li, :na].clone())

                def _run_v10_jobs(jobs_sl):
                    B = len(jobs_sl)
                    recs_b = [jn3_recs[v10_smis[j[1]]] for j in jobs_sl]
                    A_b = max(int(r["na"]) for r in recs_b)
                    mr_l, ff_l, fm_l, fn_l = [], [], [], []
                    for r in recs_b:
                        mr, ff, fm, fn = v10mod.build_frag_tensors_v10(r["fi255"], max_atoms=A_b, max_frags=mf_v10)
                        mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
                    K_b = max(max(fn_l), 1)
                    d_emb = enc_cache[jobs_sl[0][1]][0].shape[-1]
                    H_b = torch.zeros((B, A_b, d_emb), dtype=torch.float32, device=device)
                    av_b = torch.zeros((B, A_b), dtype=torch.bool, device=device)
                    gm_b = torch.zeros((B, d_emb), dtype=torch.float32, device=device)
                    adj_b = torch.zeros((B, A_b, A_b), dtype=torch.float32, device=device)
                    ae_b = torch.zeros((B, A_b), dtype=torch.long, device=device)
                    m_ret = torch.zeros((B, K_b, A_b), dtype=torch.float32, device=device)
                    ff_t = torch.zeros((B, K_b, 11), dtype=torch.float32, device=device)
                    fv_t = torch.zeros((B, K_b), dtype=torch.bool, device=device)
                    ad_l, ce_l, ck_l, pol_l, it_l, pr_l, ca_l = [], [], [], [], [], [], []
                    for bi, (_, u, sp) in enumerate(jobs_sl):
                        hc, avc, gmc, adjc, aec = enc_cache[u]
                        na = hc.shape[0]
                        H_b[bi, :na] = hc.float().to(device); av_b[bi, :na] = avc.to(device)
                        gm_b[bi] = gmc.float().to(device); adj_b[bi, :na, :na] = adjc.float().to(device)
                        ae_b[bi, :na] = aec.long().to(device)
                        fn = fn_l[bi]
                        if fn > 0:
                            m_ret[bi, :fn, :na] = torch.from_numpy(mr_l[bi][:fn, :na]).to(device)
                            ff_t[bi, :fn] = torch.from_numpy(ff_l[bi][:fn]).to(device)
                            fv_t[bi, :fn] = True
                        ad_l.append(sp["add_id"]); ce_l.append(sp["ce_ev"]); ck_l.append(sp["ce_known"])
                        pol_l.append(sp["pol_f"]); it_l.append(sp["is_tims"]); pr_l.append(sp["prec"])
                        ca_l.append(v10mod.get_ion_channel_offsets_v10(sp["adduct"], sp["pol_i"])[1])
                    T_ = lambda x, dt: torch.tensor(x, dtype=dt, device=device)
                    ca_t = torch.from_numpy(np.stack(ca_l, axis=0)).to(device)
                    with torch.inference_mode():
                        cond = net.encode_condition(T_(ad_l, torch.long), T_(ce_l, torch.float32), T_(ck_l, torch.float32), T_(pol_l, torch.float32), T_(it_l, torch.float32), T_(pr_l, torch.float32))
                        pred_sq = net.predict_from_graph_tokens(H_b, av_b, gm_b, adj_b, ae_b, m_ret, ff_t, fv_t, cond, ca_t)
                    return pred_sq.float().cpu().numpy(), ae_b.cpu().numpy(), mr_l, fm_l, fn_l, ca_l

                k_p = min(8, len(v10_jobs))
                p_diff = 0.0
                if k_p >= 2:
                    pb, _, _, _, _, _ = _run_v10_jobs(v10_jobs[:k_p])
                    ps = [_run_v10_jobs([j])[0][0] for j in v10_jobs[:k_p]]
                    ps_arr = np.stack([np.pad(x, ((0, pb.shape[1] - x.shape[0]), (0, 0))) for x in ps], axis=0)
                    p_diff = float(np.max(np.abs(pb[:, : ps_arr.shape[1]] - ps_arr)))
                jn3_meta["parity"][f"{tag}_fp32_diff"] = p_diff
                assert p_diff < 1e-4, f"{tag} parity diff={p_diff}"

                ck_sum = np.zeros(len(jn3_flat), dtype=np.float64)
                ck_cnt = np.zeros(len(jn3_flat), dtype=np.int32)
                for st in range(0, len(v10_jobs), W204_V10_BS):
                    sl = v10_jobs[st : st + W204_V10_BS]
                    pred_arr, ae_np, mr_l, fm_l, fn_l, ca_l = _run_v10_jobs(sl)
                    for bi, (ri, _, sp) in enumerate(sl):
                        fn = fn_l[bi]
                        if fn <= 0:
                            continue
                        r_na = mr_l[bi].shape[1]
                        fg_np, _ = v10mod.compute_frag_channel_gate(mr_l[bi][:fn, :r_na], ae_np[bi, :r_na].astype(np.uint8), ca_l[bi])
                        c05, c75, c10, es = v10mod.score_forward_v10_multi_metric(
                            sp["mzs"], sp["ints"], sp["prec"], sp["pol_i"], sp["adduct"],
                            fm_l[bi][:fn], fg_np, pred_arr[bi, :fn], ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                        )
                        comp_v12 = 0.25 * c05 + 0.25 * c75 + 0.20 * c10 + 0.30 * es
                        if np.isfinite(comp_v12):
                            ck_sum[ri] += comp_v12
                            ck_cnt[ri] += 1
                ok_r = ck_cnt > 0
                v10_row_sum[ok_r] += ck_sum[ok_r] / ck_cnt[ok_r]
                v10_row_cnt[ok_r] += 1
                jn3_meta["models_done"].append(tag)
                jn3_meta["timings_sec"][tag] = round(time.time() - t_c0, 2)
                del net, enc_cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

            v10_orig_scores = {m: [None] * len(c2_lookup_all[m]) for m in jn3_target_mids}
            v10_wide_scores = {m: [None] * len(wide_all_lookup[m]) for m in jn3_target_mids}
            for ri, (m, is_w, c_idx, _) in enumerate(jn3_flat):
                if v10_row_cnt[ri] > 0 and np.isfinite(v10_row_sum[ri]):
                    val = float(v10_row_sum[ri] / v10_row_cnt[ri])
                    if is_w:
                        v10_wide_scores[m][c_idx] = val
                    else:
                        v10_orig_scores[m][c_idx] = val
            jn3_meta["n_v10_scored"] = sum(1 for m in jn3_target_mids if any(v is not None for v in v10_orig_scores.get(m, [])))
            jn3_meta["timings_sec"]["v10_total"] = round(time.time() - t_v10_0, 2)

            # ---- 6.5B: V9-FwdFrag (final_v9_fwdfrag.pt) ----
            if not jn3_meta["skipped_budget"]:
                _uh9 = (time.time() - float(nb_t0)) / 3600.0 if isinstance(nb_t0, (int, float)) else 0.0
                if isinstance(nb_t0, (int, float)) and _uh9 >= W204_JN3_CUTOFF_HOURS:
                    jn3_meta["skipped_budget"] = True
                else:
                    t_v9_0 = time.time()
                    ck9 = _w203_safe_torch_load(v9_final_path)
                    net9 = v9mod.V9TimsFwdFrag(ck9["cfg"]).to(device)
                    net9.load_state_dict(ck9["state_dict"], strict=True)
                    net9.eval()
                    mf_v9 = int(ck9.get("cfg", {}).get("max_frags", 256))
                    del ck9

                    v9_smis = sorted(s for s, r in jn3_recs.items() if r["fi256"] is not None and len(r["fi256"]["mass"]) > 0)
                    v9_s2u = {s: i for i, s in enumerate(v9_smis)}
                    enc9 = [None] * len(v9_smis)
                    with torch.inference_mode():
                        for st in range(0, len(v9_smis), 128):
                            en = min(len(v9_smis), st + 128)
                            recs_b = [jn3_recs[v9_smis[u]] for u in range(st, en)]
                            gb = jn_k6.collate_graphs([r["g"] for r in recs_b], device)
                            H, av, gm, adj = net9.encode_graphs(gb, edge_drop=0.0)
                            Hc, avc, gmc, adjc = H.half().cpu(), av.cpu(), gm.half().cpu(), adj.bool().cpu()
                            for li, r in enumerate(recs_b):
                                na = int(r["na"])
                                enc9[st + li] = (Hc[li, :na].clone(), avc[li, :na].clone(), gmc[li].clone(), adjc[li, :na, :na].clone())

                    v9_jobs = []
                    for ri, (m, _, _, s) in enumerate(jn3_flat):
                        u = v9_s2u.get(s)
                        if u is None:
                            continue
                        for sp in jn3_mol_specs[m]:
                            if len(sp["mzs"]) >= 2:
                                v9_jobs.append((ri, u, sp))

                    def _run_v9_jobs(jobs_sl):
                        B = len(jobs_sl)
                        recs_b = [jn3_recs[v9_smis[j[1]]] for j in jobs_sl]
                        A_b = max(int(r["na"]) for r in recs_b)
                        mr_l, ff_l, fm_l, fn_l = [], [], [], []
                        for r in recs_b:
                            mr, ff, fm, fn = v9mod.build_frag_tensors_from_finfo(r["fi256"], max_atoms=A_b, max_frags=mf_v9)
                            mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
                        K_b = max(max(fn_l), 1)
                        d_emb = enc9[jobs_sl[0][1]][0].shape[-1]
                        H_b = torch.zeros((B, A_b, d_emb), dtype=torch.float32, device=device)
                        av_b = torch.zeros((B, A_b), dtype=torch.bool, device=device)
                        gm_b = torch.zeros((B, d_emb), dtype=torch.float32, device=device)
                        adj_b = torch.zeros((B, A_b, A_b), dtype=torch.float32, device=device)
                        m_ret = torch.zeros((B, K_b, A_b), dtype=torch.float32, device=device)
                        ff_t = torch.zeros((B, K_b, 10), dtype=torch.float32, device=device)
                        fv_t = torch.zeros((B, K_b), dtype=torch.bool, device=device)
                        ad_l, ce_l, ck_l, pol_l, it_l, pr_l, ca_l = [], [], [], [], [], [], []
                        for bi, (_, u, sp) in enumerate(jobs_sl):
                            hc, avc, gmc, adjc = enc9[u]
                            na = hc.shape[0]
                            H_b[bi, :na] = hc.float().to(device); av_b[bi, :na] = avc.to(device)
                            gm_b[bi] = gmc.float().to(device); adj_b[bi, :na, :na] = adjc.float().to(device)
                            fn = fn_l[bi]
                            if fn > 0:
                                m_ret[bi, :fn, :na] = torch.from_numpy(mr_l[bi][:fn, :na]).to(device)
                                ff_t[bi, :fn] = torch.from_numpy(ff_l[bi][:fn]).to(device)
                                fv_t[bi, :fn] = True
                            ad_l.append(sp["add_id"]); ce_l.append(round(sp["ce_ev"] / 5.0) * 5.0)
                            ck_l.append(float(int(sp["ce_known"] > 0.5))); pol_l.append(float(sp["pol_i"]))
                            it_l.append(sp["is_tims"]); pr_l.append(round(sp["prec"], 1))
                            ca_l.append(v9mod.get_ion_channel_offsets(sp["adduct"], sp["pol_i"])[1])
                        T_ = lambda x, dt: torch.tensor(x, dtype=dt, device=device)
                        ca_t = torch.from_numpy(np.stack(ca_l, axis=0)).to(device)
                        with torch.inference_mode():
                            cond = net9.encode_condition(T_(ad_l, torch.long), T_(ce_l, torch.float32), T_(ck_l, torch.float32), T_(pol_l, torch.float32), T_(it_l, torch.float32), T_(pr_l, torch.float32))
                            pred_sq = net9.predict_from_graph_tokens(H_b, av_b, gm_b, adj_b, m_ret, ff_t, fv_t, cond, ca_t)
                        return pred_sq.float().cpu().numpy(), fm_l, fn_l

                    k_p9 = min(8, len(v9_jobs))
                    p_diff9 = 0.0
                    if k_p9 >= 2:
                        pb9, _, _ = _run_v9_jobs(v9_jobs[:k_p9])
                        ps9 = [_run_v9_jobs([j])[0][0] for j in v9_jobs[:k_p9]]
                        ps9_arr = np.stack([np.pad(x, ((0, pb9.shape[1] - x.shape[0]), (0, 0))) for x in ps9], axis=0)
                        p_diff9 = float(np.max(np.abs(pb9[:, : ps9_arr.shape[1]] - ps9_arr)))
                    jn3_meta["parity"]["v9_final_fp32_diff"] = p_diff9
                    assert p_diff9 < 1e-4, f"v9_final parity diff={p_diff9}"

                    v9_sum = np.zeros(len(jn3_flat), dtype=np.float64)
                    v9_cnt = np.zeros(len(jn3_flat), dtype=np.int32)
                    for st in range(0, len(v9_jobs), W204_V9_BS):
                        sl = v9_jobs[st : st + W204_V9_BS]
                        pred9, fm9, fn9 = _run_v9_jobs(sl)
                        for bi, (ri, _, sp) in enumerate(sl):
                            fn = fn9[bi]
                            if fn <= 0:
                                continue
                            c75, _, _ = v9mod.score_forward_merged_stein_scott(
                                sp["mzs"], sp["ints"], sp["prec"], sp["pol_i"], sp["adduct"],
                                fm9[bi][:fn], pred9[bi, :fn, :], ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75,
                            )
                            if np.isfinite(c75):
                                v9_sum[ri] += c75
                                v9_cnt[ri] += 1
                    v9_orig_scores = {m: [None] * len(c2_lookup_all[m]) for m in jn3_target_mids}
                    v9_wide_scores = {m: [None] * len(wide_all_lookup[m]) for m in jn3_target_mids}
                    for ri, (m, is_w, c_idx, _) in enumerate(jn3_flat):
                        if v9_cnt[ri] > 0 and np.isfinite(v9_sum[ri]):
                            val = float(v9_sum[ri] / v9_cnt[ri])
                            if is_w:
                                v9_wide_scores[m][c_idx] = val
                            else:
                                v9_orig_scores[m][c_idx] = val
                    jn3_meta["models_done"].append("v9_final")
                    jn3_meta["n_v9_scored"] = sum(1 for m in jn3_target_mids if any(v is not None for v in v9_orig_scores.get(m, [])))
                    jn3_meta["timings_sec"]["v9_final"] = round(time.time() - t_v9_0, 2)
                    del net9, enc9
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()

            # ---- 6.5C: V7-CrossPhys (v7_best + v7_final) ----
            if not jn3_meta["skipped_budget"]:
                _uh7 = (time.time() - float(nb_t0)) / 3600.0 if isinstance(nb_t0, (int, float)) else 0.0
                if isinstance(nb_t0, (int, float)) and _uh7 >= W204_JN3_CUTOFF_HOURS:
                    jn3_meta["skipped_budget"] = True
                else:
                    t_v7_0 = time.time()
                    v7_smis = sorted(s for s, r in jn3_recs.items() if r["ft"] is not None)
                    v7_s2u = {s: i for i, s in enumerate(v7_smis)}
                    v7_pairs = [("v7_best", v7x_best_path, v7c_best_path), ("v7_final", v7x_final_path, v7c_final_path)]
                    v7_models = {}
                    ha_cache7 = {}
                    for tag, gp, cp_p in v7_pairs:
                        gck = _w203_safe_torch_load(gp)
                        gnet = v7kmod.V7GraphXInst(gck["cfg"]).to(device)
                        gnet.load_state_dict(gck["state_dict"], strict=True)
                        gnet.eval()
                        cpck = _w203_safe_torch_load(cp_p)
                        cphead = v7cmod.V7CrossPhysHead(**cpck["cfg"]).to(device)
                        cphead.load_state_dict(cpck["state_dict"], strict=True)
                        cphead.eval()
                        v7_models[tag] = (gnet, cphead)
                        lst = [None] * len(v7_smis)
                        with torch.inference_mode():
                            for st in range(0, len(v7_smis), 128):
                                en = min(len(v7_smis), st + 128)
                                gb = jn_k6.collate_graphs([jn3_recs[v7_smis[u]]["g"] for u in range(st, en)], device)
                                ha, av, _, _, _ = v7cmod.extract_v7g_graph_tokens(gnet, gb)
                                ha_c, av_c = ha.half().cpu(), av.cpu()
                                for li in range(en - st):
                                    na = int(jn3_recs[v7_smis[st + li]]["na"])
                                    lst[st + li] = (ha_c[li, :na].clone(), av_c[li, :na].clone())
                        ha_cache7[tag] = lst
                        del gck, cpck

                    v7_mol_vrecs = {}
                    P_CP = 48
                    for m in jn3_target_mids:
                        vl = []
                        for sp in jn3_mol_specs[m]:
                            mzs, ints, prec = sp["mzs"], sp["ints"], sp["prec"]
                            ok_p = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0) & (ints > 0)
                            mz, it = mzs[ok_p], ints[ok_p]
                            if not np.isfinite(prec) or prec <= 0 or len(mz) < 3:
                                continue
                            if len(mz) > P_CP:
                                top = np.argsort(-it)[:P_CP]; top.sort()
                                mz, it = mz[top], it[top]
                            L48 = len(mz)
                            pk48 = np.zeros((P_CP, 4), dtype=np.float32)
                            pk48[:L48, 0] = (mz / 1000.0).astype(np.float32)
                            pk48[:L48, 1] = np.sqrt(np.clip(it, 0.0, 1.0)).astype(np.float32)
                            pk48[:L48, 2] = (np.log1p(100.0 * np.clip(it, 0.0, 1.0)) / math.log1p(100.0)).astype(np.float32)
                            pk48[:L48, 3] = (np.maximum(0.0, prec - mz) / 1000.0).astype(np.float32)
                            meta4 = jn_k6.build_meta_v4(prec, sp["ce_ev"], sp["ce_known"], sp["pol_f"])
                            vl.append((pk48, L48, meta4, sp["add_id"], mz, it, prec, sp["pol_i"], sp["adduct"]))
                            if len(vl) >= 16:
                                break
                        v7_mol_vrecs[m] = vl

                    def _score_v7_mol(mid, smis_list):
                        vrecs = v7_mol_vrecs.get(mid, [])
                        if not vrecs:
                            return None
                        ok_idx = [ci for ci, s in enumerate(smis_list) if s in v7_s2u]
                        if not ok_idx:
                            return None
                        smis_m = [smis_list[ci] for ci in ok_idx]
                        us = [v7_s2u[s] for s in smis_m]
                        K = len(us)
                        Ag = max(int(jn3_recs[s]["na"]) for s in smis_m)
                        ft_c = torch.from_numpy(np.stack([jn3_recs[s]["ft"] for s in smis_m], axis=0)).to(device, dtype=torch.float32)
                        x4 = torch.from_numpy(np.stack([v[0] for v in vrecs])).to(device)
                        l4 = torch.tensor([v[1] for v in vrecs], device=device, dtype=torch.long)
                        m4 = torch.from_numpy(np.stack([v[2] for v in vrecs])).to(device)
                        a4 = torch.tensor([v[3] for v in vrecs], device=device, dtype=torch.long)
                        S = len(vrecs)
                        pf_all = np.zeros((S, K, P_CP, Ag, 6), dtype=np.float32)
                        pp_all = np.zeros((S, K, P_CP, 4), dtype=np.float32)
                        ms_all = np.zeros((S, K, 4), dtype=np.float32)
                        cm_all = np.zeros((S, K, 3), dtype=np.float32)
                        for bi, (pk48, L48, _, _, m48, i48, prec, pol_i, add) in enumerate(vrecs):
                            for ci, s in enumerate(smis_m):
                                fi = jn3_recs[s]["fi0"]
                                na = min(Ag, int(fi["n_atoms"])) if fi is not None else 0
                                cal, raw_m, cov1, fexp = jn_mk.score_spectrum_magma_v2(m48, i48, prec, pol_i, add, fi, ppm_sigma=7.0)
                                ms_all[bi, ci] = [cal, raw_m, cov1, fexp]
                                nf = float(len(fi["mass"])) if fi is not None else 0.0
                                nr = float(fi["n_rings"]) if fi is not None else 0.0
                                cm_all[bi, ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
                                if L48 > 0 and na > 0:
                                    pf, pp = jn_mk.build_peak_atom_cleavage_features(m48, prec, pol_i, add, fi, int(fi["n_atoms"]), ppm_sigma=7.0)
                                    pf_all[bi, ci, :L48, :na, :] = pf[:, :na, :]
                                    pp_all[bi, ci, :L48, :] = pp
                        res_tags = {}
                        with torch.inference_mode():
                            for tag, (gnet, cphead) in v7_models.items():
                                d_g = ha_cache7[tag][us[0]][0].shape[-1]
                                ha_f = torch.zeros((K, Ag, d_g), dtype=torch.float32, device=device)
                                av_t = torch.zeros((K, Ag), dtype=torch.bool, device=device)
                                for ci, u in enumerate(us):
                                    hc, avc = ha_cache7[tag][u]
                                    na_u = hc.shape[0]
                                    ha_f[ci, :na_u] = hc.float().to(device)
                                    av_t[ci, :na_u] = avc.to(device)
                                hp_b, pv_b, _, _, _, fp_b, ql_b = v7cmod.extract_v7g_tokens(gnet, x4, l4, m4, a4)
                                wq = torch.softmax(ql_b.float(), dim=0).cpu().numpy()
                                sccp = np.zeros(K, dtype=np.float64)
                                for bi in range(S):
                                    fl1 = (fp_b[bi : bi + 1].float() - ft_c).abs().mean(dim=-1)
                                    cphys = torch.cat([
                                        torch.from_numpy(ms_all[bi]).to(device),
                                        (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1),
                                        torch.from_numpy(cm_all[bi]).to(device),
                                    ], dim=-1)
                                    pf_bi = torch.from_numpy(pf_all[bi]).to(device)
                                    pp_bi = torch.from_numpy(pp_all[bi]).to(device)
                                    ms_bi = torch.from_numpy(ms_all[bi, :, 0]).to(device)
                                    for kc0 in range(0, K, W204_V7_CHUNK_K):
                                        kc1 = min(K, kc0 + W204_V7_CHUNK_K)
                                        kc = kc1 - kc0
                                        scc, _ = cphead(
                                            hp_b[bi : bi + 1].float().expand(kc, P_CP, -1),
                                            pv_b[bi : bi + 1].expand(kc, P_CP),
                                            ha_f[kc0:kc1], av_t[kc0:kc1], pf_bi[kc0:kc1], pp_bi[kc0:kc1], cphys[kc0:kc1], ms_bi[kc0:kc1],
                                        )
                                        sccp[kc0:kc1] += float(wq[bi]) * scc.float().cpu().numpy()
                                res_tags[tag] = sccp
                        ens = 0.5 * res_tags["v7_best"] + 0.5 * res_tags["v7_final"]
                        out = [None] * len(smis_list)
                        for ci, sc_v in zip(ok_idx, ens):
                            if np.isfinite(sc_v):
                                out[ci] = float(sc_v)
                        return out

                    v7_par_diff = 0.0
                    for chk_m in jn3_target_mids[:min(4, len(jn3_target_mids))]:
                        c_o = c2_lookup_all[chk_m]
                        c_w = wide_all_lookup[chk_m]
                        sc_comb = _score_v7_mol(chk_m, c_o + c_w)
                        sc_only = _score_v7_mol(chk_m, c_o)
                        if sc_comb is not None and sc_only is not None:
                            for va, vb in zip(sc_comb[: len(c_o)], sc_only):
                                if va is not None and vb is not None:
                                    v7_par_diff = max(v7_par_diff, abs(va - vb))
                    jn3_meta["parity"]["v7_orig_vs_comb_diff"] = float(v7_par_diff)
                    assert v7_par_diff < 1e-4, f"v7 parity diff={v7_par_diff}"

                    for m in jn3_target_mids:
                        c_o = c2_lookup_all[m]
                        c_w = wide_all_lookup[m]
                        sc_m = _score_v7_mol(m, c_o + c_w)
                        if sc_m is not None:
                            n2 = len(c_o)
                            v7_orig_scores[m] = sc_m[:n2]
                            v7_wide_scores[m] = sc_m[n2:]
                    jn3_meta["models_done"].extend(["v7_best", "v7_final"])
                    jn3_meta["n_v7_scored"] = sum(1 for m in jn3_target_mids if any(v is not None for v in v7_orig_scores.get(m, [])))
                    jn3_meta["timings_sec"]["v7_total"] = round(time.time() - t_v7_0, 2)
                    v7_models.clear(); ha_cache7.clear()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()

            jn3_recs.clear()
            gc.collect()

    jn3_meta["total_seconds"] = round(time.time() - t_jn3_0, 2)

    # ---------------- Stage 7: Shared 192-Frag DAG -> V12 (4-ckpt) + NeuralRRKM (pos+neg) + V14 (2-ckpt 56-ch) ----------------
    t_dag0 = time.time()
    v12_dir = str(v12_mod_path.resolve().parent)
    v10_dir = str(v10_kit_path.resolve().parent)
    v14_dir = str(v14_mod_path.resolve().parent)
    for p in (v14_dir, v12_dir, v10_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import comb_frag_gnn_kit as cfgnn
    import v6_phys_kit as kit6
    import ms_gen_fwd_dag_v12 as v12mod
    import ms_neural_rrkm_v1 as rrkmod
    import ms_edge_attn_dag_v14 as v14mod
    v18_dir = str(v18_mod_path.resolve().parent)
    if v18_dir not in sys.path:
        sys.path.insert(0, v18_dir)
    import ms_rrkm56_cascade_v18 as v18mod

    dag_target_mids = list(all_active_mids)
    dag_meta = {
        "timings_sec": {}, "parity": {}, "models_done": [], "skipped_budget": False,
        "v18_skipped_budget": False,
        "n_valid_recs": 0, "n_wide_skipped_topo": 0, "n_wide_scored": 0,
        "n_v14_orig_scored": 0, "n_v14_wide_scored": 0,
        "n_v18_orig_scored": 0, "n_v18_wide_scored": 0,
        "total_seconds": 0.0,
    }
    v12_ckpt_orig = {}
    v12_ckpt_wide = {}
    rrkm_orig_scores = {}
    rrkm_wide_scores = {}
    v14_ckpt_res = {}
    v18_ckpt_res = {}

    if dag_target_mids:
        used_h0 = (time.time() - float(nb_t0)) / 3600.0 if isinstance(nb_t0, (int, float)) else 0.0
        left_s0 = (W204_END_HOURS * 3600.0 - (time.time() - float(nb_t0))) if isinstance(nb_t0, (int, float)) else 99999.0
        if isinstance(nb_t0, (int, float)) and (used_h0 >= W204_DAG_CUTOFF_HOURS or left_s0 < 300.0):
            dag_meta["skipped_budget"] = True
        else:
            joint_dag_uniq = sorted({s for m in dag_target_mids for s in (c2_lookup_all[m] + wide_all_lookup[m])})
            safe_dag_smis = []
            for s in joint_dag_uniq:
                ok_d, _ = _w203_is_dag_safe(s, dag_topo_cache)
                if ok_d:
                    safe_dag_smis.append(s)
                else:
                    dag_meta["n_wide_skipped_topo"] += 1

            # Shared max_frags=192 DAG cache for V12, RRKM, AND 56-ch V14
            if len(safe_dag_smis) > 200:
                with mp.get_context("spawn").Pool(2, initializer=w204_mp_worker.init_dag, initargs=(str(cfgnn_path), v10_dir, W204_DAG_MAX_FRAGS), maxtasksperchild=100) as pool:
                    dag_recs_list = pool.map(w204_mp_worker.feat_dag, safe_dag_smis, chunksize=32)
            elif len(safe_dag_smis) > 0:
                w204_mp_worker.init_dag(str(cfgnn_path), v10_dir, W204_DAG_MAX_FRAGS)
                dag_recs_list = [w204_mp_worker.feat_dag(s) for s in safe_dag_smis]
            else:
                dag_recs_list = []
            dag_recs = {s: r for s, r in zip(safe_dag_smis, dag_recs_list) if r is not None}
            del dag_recs_list
            dag_meta["n_valid_recs"] = len(dag_recs)
            dag_meta["timings_sec"]["dag_prep"] = round(time.time() - t_dag0, 2)

            dag_mol_specs = defaultdict(list)
            for mid in dag_target_mids:
                for sp in raw_specs[mid]:
                    add = str(sp["adduct"]).strip()
                    pol = 1 if ("pos" in sp["ionization_mode"].lower() or add.endswith("+")) else -1
                    ce_ev, ce_k, ce_s, ce_sp = _parse_ce_v12(sp["collision_energy_ev"])
                    pr = float(sp["precursor_mz"])
                    dag_mol_specs[mid].append({
                        "mzs": sp["mzs"], "ints": sp["intensities"],
                        "prec": pr, "prr": round(pr, 1),
                        "add": add, "add_id": int(kit6.adduct_to_index(add)),
                        "pol": int(pol),
                        "ce_ev": ce_ev, "ce_ev5": round(ce_ev / 5.0) * 5.0,
                        "ce_known": ce_k, "ce_step": ce_s,
                        "ce_span": ce_sp, "ce_span5": round(ce_sp / 5.0) * 5.0,
                        "is_inst_t": 1.0 if "tims" in sp["instrument_type"].lower() else 0.0,
                    })

            flat_rows = []
            for mid in dag_target_mids:
                for c_idx, smi in enumerate(c2_lookup_all[mid]):
                    flat_rows.append((mid, False, c_idx, smi))
                for w_idx, smi in enumerate(wide_all_lookup[mid]):
                    flat_rows.append((mid, True, w_idx, smi))

            valid_smis = sorted(dag_recs.keys())
            smi2u = {s: i for i, s in enumerate(valid_smis)}
            pair_jobs = []
            for row_i, (mid, _, _, smi) in enumerate(flat_rows):
                u = smi2u.get(smi)
                if u is None:
                    continue
                for sp in dag_mol_specs[mid]:
                    pair_jobs.append((row_i, u, sp))

            rrkm_orig_sum = {m: np.zeros(len(c2_lookup_all[m]), dtype=np.float64) for m in dag_target_mids}
            rrkm_orig_cnt = {m: np.zeros(len(c2_lookup_all[m]), dtype=np.int32) for m in dag_target_mids}
            rrkm_wide_sum = {m: np.zeros(len(wide_all_lookup[m]), dtype=np.float64) for m in dag_target_mids}
            rrkm_wide_cnt = {m: np.zeros(len(wide_all_lookup[m]), dtype=np.int32) for m in dag_target_mids}

            dag_catalog = [
                ("v12a", "GenFwdDAGV12", v12a_path, False, "all"),
                ("v12b", "GenFwdDAGV12", v12b_path, False, "all"),
                ("v12c", "GenFwdDAGV12", v12c_path, False, "all"),
                ("v12_ft", "GenFwdDAGV12", v12_timsft_path, True, "all"),
                ("rrkm_pos", "NeuralRRKMV1", rrkm_path, True, "pos"),
                ("rrkm_neg", "NeuralRRKMV1", rrkm_timsft_path, True, "neg"),
            ]
            for tag, cls_name, ck_path, do_timscal, pol_filter in dag_catalog:
                if isinstance(nb_t0, (int, float)):
                    used_h = (time.time() - float(nb_t0)) / 3600.0
                    left_s = W204_END_HOURS * 3600.0 - (time.time() - float(nb_t0))
                    if used_h >= W204_DAG_CUTOFF_HOURS or left_s < 240.0:
                        dag_meta["skipped_budget"] = True
                        break
                active_jobs = pair_jobs if pol_filter == "all" else [
                    j for j in pair_jobs if (j[2]["pol"] > 0 if pol_filter == "pos" else j[2]["pol"] < 0)
                ]
                if not active_jobs:
                    dag_meta["timings_sec"][tag] = 0.0
                    continue
                tm0 = time.time()
                ck = _w203_safe_torch_load(ck_path)
                cfg = dict(ck.get("cfg", {}))
                max_f_ckpt = min(int(cfg.get("max_frags", W204_DAG_MAX_FRAGS)), W204_DAG_MAX_FRAGS)
                net = (v12mod.GenFwdDAGV12(cfg) if cls_name == "GenFwdDAGV12" else rrkmod.NeuralRRKMV1(cfg)).to(device)
                net.load_state_dict(ck["state_dict"], strict=True)
                net.eval()
                del ck

                enc_cache = [None] * len(valid_smis)
                with torch.inference_mode():
                    for st in range(0, len(valid_smis), 128):
                        en = min(len(valid_smis), st + 128)
                        recs_b = [dag_recs[valid_smis[u]] for u in range(st, en)]
                        gb = kit6.collate_graphs([r["g"] for r in recs_b], device)
                        H, a_val, g_mol, adj, atom_elem = net.encode_graphs(gb, edge_drop=0.0)
                        H_c, av_c, gm_c, adj_c, ae_c = H.half().cpu(), a_val.cpu(), g_mol.half().cpu(), adj.bool().cpu(), atom_elem.to(torch.uint8).cpu()
                        for li, r in enumerate(recs_b):
                            na = int(r["na"])
                            enc_cache[st + li] = (H_c[li, :na].clone(), av_c[li, :na].clone(), gm_c[li].clone(), adj_c[li, :na, :na].clone(), ae_c[li, :na].clone())

                def _run_dag_jobs(jobs_slice):
                    B = len(jobs_slice)
                    recs_b = [dag_recs[valid_smis[j[1]]] for j in jobs_slice]
                    A_b = max(int(r["na"]) for r in recs_b)
                    K_b = max(min(int(r["F"]), max_f_ckpt) for r in recs_b)
                    d_emb = enc_cache[jobs_slice[0][1]][0].shape[-1]

                    H_b = torch.zeros((B, A_b, d_emb), dtype=torch.float32, device=device)
                    av_b = torch.zeros((B, A_b), dtype=torch.bool, device=device)
                    gm_b = torch.zeros((B, d_emb), dtype=torch.float32, device=device)
                    adj_b = torch.zeros((B, A_b, A_b), dtype=torch.float32, device=device)
                    ae_b = torch.zeros((B, A_b), dtype=torch.long, device=device)
                    m_ret = torch.zeros((B, K_b, A_b), dtype=torch.float32, device=device)
                    ff13 = torch.zeros((B, K_b, 13), dtype=torch.float32, device=device)
                    fv = torch.zeros((B, K_b), dtype=torch.bool, device=device)
                    db_l, ds_l, dd_l = [], [], []
                    ad_l, ce_l, ck_l, cs_l, csp_l, pol_l, it_l, pr_l, ca_l = [], [], [], [], [], [], [], [], []
                    for bi, (_, u, sp) in enumerate(jobs_slice):
                        r = recs_b[bi]
                        hc, avc, gmc, adjc, aec = enc_cache[u]
                        na = hc.shape[0]
                        H_b[bi, :na] = hc.float().to(device); av_b[bi, :na] = avc.to(device)
                        gm_b[bi] = gmc.float().to(device); adj_b[bi, :na, :na] = adjc.float().to(device)
                        ae_b[bi, :na] = aec.long().to(device)
                        fn = min(int(r["F"]), max_f_ckpt)
                        m_ret[bi, :fn, :na] = torch.from_numpy(cfgnn.unpack_mret(r, na)[:fn, :na]).to(device)
                        ff13[bi, :fn] = torch.from_numpy(r["ff13"][:fn]).to(device)
                        fv[bi, :fn] = True
                        dsrc, ddst = r["dag_src"], r["dag_dst"]
                        if len(dsrc) > 0:
                            ok_e = (dsrc < fn) & (ddst < fn)
                            if np.any(ok_e):
                                db_l.append(torch.full((int(ok_e.sum()),), bi, dtype=torch.long, device=device))
                                ds_l.append(torch.from_numpy(dsrc[ok_e].astype(np.int64)).to(device))
                                dd_l.append(torch.from_numpy(ddst[ok_e].astype(np.int64)).to(device))
                        ad_l.append(sp["add_id"]); ce_l.append(sp["ce_ev"]); ck_l.append(sp["ce_known"])
                        cs_l.append(sp["ce_step"]); csp_l.append(sp["ce_span"]); pol_l.append(float(sp["pol"]))
                        it_l.append(sp["is_inst_t"]); pr_l.append(sp["prec"])
                        ca_l.append(v12mod.get_ion_channel_offsets_v12(sp["add"], sp["pol"])[1])

                    dag_b = torch.cat(db_l) if db_l else torch.zeros(0, dtype=torch.long, device=device)
                    dag_s = torch.cat(ds_l) if ds_l else torch.zeros(0, dtype=torch.long, device=device)
                    dag_d = torch.cat(dd_l) if dd_l else torch.zeros(0, dtype=torch.long, device=device)
                    T_ = lambda x, dt: torch.tensor(x, dtype=dt, device=device)
                    ca_t = torch.from_numpy(np.stack(ca_l, axis=0)).to(device)
                    if cls_name == "GenFwdDAGV12":
                        cond = net.encode_condition(T_(ad_l, torch.long), T_(ce_l, torch.float32), T_(ck_l, torch.float32),
                                                  T_(cs_l, torch.float32), T_(csp_l, torch.float32), T_(pol_l, torch.float32),
                                                  T_(it_l, torch.float32), T_(pr_l, torch.float32))
                        pred_sq = net.predict_from_graph_tokens(H_b, av_b, gm_b, adj_b, ae_b, m_ret, ff13, fv, dag_b, dag_s, dag_d, cond, ca_t)
                    else:
                        cc = net.encode_chem_condition(T_(ad_l, torch.long), T_(pol_l, torch.float32), T_(it_l, torch.float32), T_(pr_l, torch.float32))
                        cf = net.encode_full_condition(T_(ad_l, torch.long), T_(ce_l, torch.float32), T_(ck_l, torch.float32),
                                                       T_(cs_l, torch.float32), T_(csp_l, torch.float32), T_(pol_l, torch.float32),
                                                       T_(it_l, torch.float32), T_(pr_l, torch.float32))
                        pred_sq = net.predict_from_graph_tokens(H_b, av_b, gm_b, adj_b, ae_b, m_ret, ff13, fv, dag_b, dag_s, dag_d,
                                                                cc, cf, T_(ce_l, torch.float32), T_(cs_l, torch.float32), T_(csp_l, torch.float32), ca_t, return_aux=False)
                    return pred_sq.float().cpu().numpy(), ae_b.cpu().numpy(), m_ret.cpu().numpy(), ca_l

                with torch.inference_mode():
                    k_p = min(8, len(active_jobs))
                    p_diff = 0.0
                    if k_p >= 2:
                        p_batch, _, _, _ = _run_dag_jobs(active_jobs[:k_p])
                        p_sing = [_run_dag_jobs([j])[0][0] for j in active_jobs[:k_p]]
                        p_sing_arr = np.stack([np.pad(x, ((0, p_batch.shape[1] - x.shape[0]), (0, 0))) for x in p_sing], axis=0)
                        p_diff = float(np.max(np.abs(p_batch[:, : p_sing_arr.shape[1]] - p_sing_arr)))
                    dag_meta["parity"][f"{tag}_fp32_diff"] = p_diff
                    assert p_diff < 1e-4, f"{tag} fp32 parity failed: {p_diff}"

                    val_sum = np.zeros(len(flat_rows), dtype=np.float64)
                    act_cnt = np.zeros(len(flat_rows), dtype=np.int32)
                    for st in range(0, len(active_jobs), W202_DAG_BS):
                        sl = active_jobs[st : st + W202_DAG_BS]
                        pred_arr, ae_np, mr_np, ca_l = _run_dag_jobs(sl)
                        for bi, (row_i, u, sp) in enumerate(sl):
                            r = dag_recs[valid_smis[u]]
                            fn = min(int(r["F"]), max_f_ckpt)
                            na = int(r["na"])
                            fg_np, _ = v12mod.compute_frag_channel_gate_v12(mr_np[bi, :fn, :na], ae_np[bi, :na].astype(np.uint8), ca_l[bi])
                            if do_timscal and sp["is_inst_t"] > 0.5:
                                c05, c75, c10, es = v12mod.score_forward_v12_multi_metric(
                                    sp["mzs"] * (1.0 + 1.5e-6), sp["ints"], sp["prec"] * (1.0 + 1.5e-6),
                                    sp["pol"], sp["add"], r["mass"][:fn], fg_np, pred_arr[bi, :fn],
                                )
                            else:
                                c05, c75, c10, es = v12mod.score_forward_v12_multi_metric(
                                    sp["mzs"], sp["ints"], sp["prec"], sp["pol"], sp["add"], r["mass"][:fn], fg_np, pred_arr[bi, :fn],
                                )
                            val_sum[row_i] += 0.25 * c05 + 0.25 * c75 + 0.20 * c10 + 0.30 * es
                            act_cnt[row_i] += 1

                if tag in ("rrkm_pos", "rrkm_neg"):
                    for row_i, (mid, is_w, c_idx, _) in enumerate(flat_rows):
                        if act_cnt[row_i] > 0 and np.isfinite(val_sum[row_i]):
                            if is_w:
                                rrkm_wide_sum[mid][c_idx] += val_sum[row_i]
                                rrkm_wide_cnt[mid][c_idx] += int(act_cnt[row_i])
                            else:
                                rrkm_orig_sum[mid][c_idx] += val_sum[row_i]
                                rrkm_orig_cnt[mid][c_idx] += int(act_cnt[row_i])
                else:
                    orig_map = {m: [None] * len(c2_lookup_all[m]) for m in dag_target_mids}
                    wide_map_d = {m: [None] * len(wide_all_lookup[m]) for m in dag_target_mids}
                    for row_i, (mid, is_w, c_idx, _) in enumerate(flat_rows):
                        if act_cnt[row_i] > 0:
                            v_m = float(val_sum[row_i] / act_cnt[row_i])
                            if np.isfinite(v_m):
                                if is_w:
                                    wide_map_d[mid][c_idx] = v_m
                                else:
                                    orig_map[mid][c_idx] = v_m
                    v12_ckpt_orig[tag] = orig_map
                    v12_ckpt_wide[tag] = wide_map_d

                del net, enc_cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                dag_meta["models_done"].append(tag)
                dag_meta["timings_sec"][tag] = round(time.time() - tm0, 2)

            # ---- V14 56-Ch TimsNPEdgeAttnDAGV14 (best_cv + final) reusing exact same 192-frag dag_recs ----
            for tag14, ckp14 in (("v14_best", v14_best_path), ("v14_final", v14_final_path)):
                if isinstance(nb_t0, (int, float)):
                    used_h = (time.time() - float(nb_t0)) / 3600.0
                    left_s = W204_END_HOURS * 3600.0 - (time.time() - float(nb_t0))
                    if used_h >= W204_DAG_CUTOFF_HOURS or left_s < 220.0:
                        dag_meta["skipped_budget"] = True
                        break
                if not pair_jobs:
                    dag_meta["timings_sec"][tag14] = 0.0
                    continue
                tm14 = time.time()
                ck14 = _w203_safe_torch_load(ckp14)
                cfg14 = dict(ck14["cfg"])
                mf_v14 = min(int(cfg14.get("max_frags", W204_DAG_MAX_FRAGS)), W204_DAG_MAX_FRAGS)
                net14 = v14mod.TimsNPEdgeAttnDAGV14(cfg14).to(device)
                net14.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck14["state_dict"].items()}, strict=True)
                net14.eval()
                del ck14

                enc14 = [None] * len(valid_smis)
                with torch.inference_mode():
                    for st in range(0, len(valid_smis), 128):
                        en = min(len(valid_smis), st + 128)
                        recs_b = [dag_recs[valid_smis[u]] for u in range(st, en)]
                        gb = kit6.collate_graphs([r["g"] for r in recs_b], device)
                        H, av, gm, adj, atom_elem = net14.encode_graphs(gb, edge_drop=0.0)
                        Hc, avc, gmc, adjc, aec = H.half().cpu(), av.cpu(), gm.half().cpu(), adj.bool().cpu(), atom_elem.to(torch.uint8).cpu()
                        for li, r in enumerate(recs_b):
                            na = int(r["na"])
                            enc14[st + li] = (Hc[li, :na].clone(), avc[li, :na].clone(), gmc[li].clone(), adjc[li, :na, :na].clone(), aec[li, :na].clone())

                def _run_v14_jobs(jsl):
                    B = len(jsl)
                    recs_b = [dag_recs[valid_smis[j[1]]] for j in jsl]
                    A_b = max(int(r["na"]) for r in recs_b)
                    K_b = max(min(int(r["F"]), mf_v14) for r in recs_b)
                    d_emb = enc14[jsl[0][1]][0].shape[-1]

                    H_b = torch.zeros((B, A_b, d_emb), dtype=torch.float32, device=device)
                    av_b = torch.zeros((B, A_b), dtype=torch.bool, device=device)
                    gm_b = torch.zeros((B, d_emb), dtype=torch.float32, device=device)
                    adj_b = torch.zeros((B, A_b, A_b), dtype=torch.float32, device=device)
                    ae_b = torch.zeros((B, A_b), dtype=torch.long, device=device)
                    m_ret = torch.zeros((B, K_b, A_b), dtype=torch.float32, device=device)
                    ff13 = torch.zeros((B, K_b, 13), dtype=torch.float32, device=device)
                    fv = torch.zeros((B, K_b), dtype=torch.bool, device=device)
                    db_l, ds_l, dd_l = [], [], []
                    ad_l, ce_l, ck_l, cs_l, csp_l, pol_l, it_l, pr_l, ca_l = [], [], [], [], [], [], [], [], []
                    ae_np_list = []

                    for bi, (_, u, sp) in enumerate(jsl):
                        r = recs_b[bi]
                        hc, avc, gmc, adjc, aec = enc14[u]
                        na = hc.shape[0]
                        H_b[bi, :na] = hc.float().to(device); av_b[bi, :na] = avc.to(device)
                        gm_b[bi] = gmc.float().to(device); adj_b[bi, :na, :na] = adjc.float().to(device)
                        ae_b[bi, :na] = aec.long().to(device)
                        ae_np_list.append(aec.numpy())
                        fn = min(int(r["F"]), mf_v14)
                        m_ret[bi, :fn, :na] = torch.from_numpy(cfgnn.unpack_mret(r, na)[:fn, :na]).to(device)
                        ff13[bi, :fn] = torch.from_numpy(r["ff13"][:fn]).to(device)
                        fv[bi, :fn] = True
                        dsrc, ddst = r["dag_src"], r["dag_dst"]
                        if len(dsrc) > 0:
                            ok_e = (dsrc < fn) & (ddst < fn)
                            if np.any(ok_e):
                                db_l.append(torch.full((int(ok_e.sum()),), bi, dtype=torch.long, device=device))
                                ds_l.append(torch.from_numpy(dsrc[ok_e].astype(np.int64)).to(device))
                                dd_l.append(torch.from_numpy(ddst[ok_e].astype(np.int64)).to(device))
                        ad_l.append(sp["add_id"]); ce_l.append(sp["ce_ev5"]); ck_l.append(sp["ce_known"])
                        cs_l.append(sp["ce_step"]); csp_l.append(sp["ce_span5"]); pol_l.append(float(sp["pol"]))
                        it_l.append(sp["is_inst_t"]); pr_l.append(sp["prr"])
                        ca_l.append(v14mod.get_ion_channel_offsets_v14(sp["add"], sp["pol"])[1])

                    z0 = torch.zeros(0, dtype=torch.long, device=device)
                    dag_b = torch.cat(db_l) if db_l else z0
                    dag_s = torch.cat(ds_l) if ds_l else z0
                    dag_d = torch.cat(dd_l) if dd_l else z0
                    T_ = lambda x, dt: torch.tensor(x, dtype=dt, device=device)
                    ca_t = torch.from_numpy(np.stack(ca_l, axis=0)).to(device)
                    with torch.inference_mode():
                        cond = net14.encode_condition(
                            T_(ad_l, torch.long), T_(ce_l, torch.float32), T_(ck_l, torch.float32),
                            T_(cs_l, torch.float32), T_(csp_l, torch.float32), T_(pol_l, torch.float32),
                            T_(it_l, torch.float32), T_(pr_l, torch.float32),
                        )
                        pred_sq = net14.predict_from_graph_tokens(
                            H_b, av_b, gm_b, adj_b, ae_b, m_ret, ff13, fv, dag_b, dag_s, dag_d, cond, ca_t
                        )
                    return pred_sq.float().cpu().numpy(), ae_np_list, ca_l, recs_b

                kp14 = min(8, len(pair_jobs))
                p_diff14 = 0.0
                if kp14 >= 2:
                    pb14, _, _, _ = _run_v14_jobs(pair_jobs[:kp14])
                    ps14 = [_run_v14_jobs([j])[0][0] for j in pair_jobs[:kp14]]
                    ps14_pad = np.stack([np.pad(x, ((0, pb14.shape[1] - x.shape[0]), (0, 0))) for x in ps14], axis=0)
                    p_diff14 = float(np.max(np.abs(pb14[:, : ps14_pad.shape[1], :] - ps14_pad)))
                dag_meta["parity"][f"{tag14}_fp32_diff"] = p_diff14
                assert p_diff14 < 1e-4, f"{tag14} fp32 parity failed: {p_diff14}"

                n_flat = len(flat_rows)
                w_cal_sum = np.zeros(n_flat, dtype=np.float64)
                w_c10_sum = np.zeros(n_flat, dtype=np.float64)
                w_tot = np.zeros(n_flat, dtype=np.float64)
                raw_sum = np.zeros(n_flat, dtype=np.float64)
                cnt_r = np.zeros(n_flat, dtype=np.int32)
                for st in range(0, len(pair_jobs), W204_V14_BS):
                    sl = pair_jobs[st : st + W204_V14_BS]
                    pred_arr, ae_l, ca_l, recs_b = _run_v14_jobs(sl)
                    for bi, (ri, u, sp) in enumerate(sl):
                        r = recs_b[bi]
                        fn = min(int(r["F"]), mf_v14)
                        na = int(r["na"])
                        mr = cfgnn.unpack_mret(r, na)[:fn, :na]
                        fg_np, _ = v14mod.compute_frag_channel_gate_v14(mr, ae_l[bi][:na], ca_l[bi])
                        cal_s, raw_s, c10_s, ws = v14mod.score_forward_v14_tims_cal(
                            sp["mzs"], sp["ints"], sp["prec"], sp["pol"], sp["add"],
                            r["mass"][:fn], fg_np, pred_arr[bi, :fn, :],
                        )
                        w_cal_sum[ri] += ws * cal_s
                        w_c10_sum[ri] += ws * c10_s
                        w_tot[ri] += ws
                        raw_sum[ri] += raw_s
                        cnt_r[ri] += 1

                res14_m = {}
                for suf in ("cal", "raw", "c10"):
                    om = {m: [None] * len(c2_lookup_all[m]) for m in dag_target_mids}
                    wm = {m: [None] * len(wide_all_lookup[m]) for m in dag_target_mids}
                    for ri, (mid, is_w, c_idx, _) in enumerate(flat_rows):
                        if cnt_r[ri] <= 0:
                            continue
                        if suf == "raw":
                            val = float(raw_sum[ri] / cnt_r[ri])
                        elif suf == "cal":
                            val = float(w_cal_sum[ri] / w_tot[ri]) if w_tot[ri] > 0.0 else None
                        else:
                            val = float(w_c10_sum[ri] / w_tot[ri]) if w_tot[ri] > 0.0 else None
                        if val is not None and np.isfinite(val):
                            (wm if is_w else om)[mid][c_idx] = val
                    res14_m[suf] = (om, wm)
                v14_ckpt_res[tag14] = res14_m

                del net14, enc14
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                dag_meta["models_done"].append(tag14)
                dag_meta["timings_sec"][tag14] = round(time.time() - tm14, 2)

            # ---- V18 56-Ch TimsNPNeuralRRKM56V18 (best_cv + final) reusing exact same 192-frag dag_recs ----
            for tag18, ckp18 in (("v18_best", v18_best_path), ("v18_final", v18_final_path)):
                if isinstance(nb_t0, (int, float)):
                    used_h = (time.time() - float(nb_t0)) / 3600.0
                    left_s = W204_END_HOURS * 3600.0 - (time.time() - float(nb_t0))
                    if used_h >= W204_DAG_CUTOFF_HOURS or left_s < 240.0:
                        dag_meta["v18_skipped_budget"] = True
                        break
                if not pair_jobs:
                    dag_meta["timings_sec"][tag18] = 0.0
                    continue
                tm18 = time.time()
                ck18 = _w203_safe_torch_load(ckp18)
                cfg18 = dict(ck18["cfg"])
                mf_v18 = min(int(cfg18.get("max_frags", W204_DAG_MAX_FRAGS)), W204_DAG_MAX_FRAGS)
                net18 = v18mod.TimsNPNeuralRRKM56V18(cfg18).to(device)
                net18.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck18["state_dict"].items()}, strict=True)
                net18.eval()
                del ck18

                enc18 = [None] * len(valid_smis)
                with torch.inference_mode():
                    for st in range(0, len(valid_smis), 128):
                        en = min(len(valid_smis), st + 128)
                        recs_b = [dag_recs[valid_smis[u]] for u in range(st, en)]
                        gb = kit6.collate_graphs([r["g"] for r in recs_b], device)
                        H, av, gm, adj, atom_elem = net18.encode_graphs(gb, edge_drop=0.0)
                        Hc, avc, gmc, adjc, aec = H.half().cpu(), av.cpu(), gm.half().cpu(), adj.bool().cpu(), atom_elem.to(torch.uint8).cpu()
                        for li, r in enumerate(recs_b):
                            na = int(r["na"])
                            enc18[st + li] = (Hc[li, :na].clone(), avc[li, :na].clone(), gmc[li].clone(), adjc[li, :na, :na].clone(), aec[li, :na].clone())

                def _run_v18_jobs(jsl):
                    B = len(jsl)
                    recs_b = [dag_recs[valid_smis[j[1]]] for j in jsl]
                    A_b = max(int(r["na"]) for r in recs_b)
                    K_b = max(min(int(r["F"]), mf_v18) for r in recs_b)
                    d_emb = enc18[jsl[0][1]][0].shape[-1]

                    H_b = torch.zeros((B, A_b, d_emb), dtype=torch.float32, device=device)
                    av_b = torch.zeros((B, A_b), dtype=torch.bool, device=device)
                    gm_b = torch.zeros((B, d_emb), dtype=torch.float32, device=device)
                    adj_b = torch.zeros((B, A_b, A_b), dtype=torch.float32, device=device)
                    ae_b = torch.zeros((B, A_b), dtype=torch.long, device=device)
                    m_ret = torch.zeros((B, K_b, A_b), dtype=torch.float32, device=device)
                    ff13 = torch.zeros((B, K_b, 13), dtype=torch.float32, device=device)
                    fv = torch.zeros((B, K_b), dtype=torch.bool, device=device)
                    db_l, ds_l, dd_l = [], [], []
                    ad_l, ce_l, ck_l, cs_l, csp_l, pol_l, it_l, pr_l, ca_l = [], [], [], [], [], [], [], [], []
                    ae_np_list = []

                    for bi, (_, u, sp) in enumerate(jsl):
                        r = recs_b[bi]
                        hc, avc, gmc, adjc, aec = enc18[u]
                        na = hc.shape[0]
                        H_b[bi, :na] = hc.float().to(device); av_b[bi, :na] = avc.to(device)
                        gm_b[bi] = gmc.float().to(device); adj_b[bi, :na, :na] = adjc.float().to(device)
                        ae_b[bi, :na] = aec.long().to(device)
                        ae_np_list.append(aec.numpy())
                        fn = min(int(r["F"]), mf_v18)
                        m_ret[bi, :fn, :na] = torch.from_numpy(cfgnn.unpack_mret(r, na)[:fn, :na]).to(device)
                        ff13[bi, :fn] = torch.from_numpy(r["ff13"][:fn]).to(device)
                        fv[bi, :fn] = True
                        dsrc, ddst = r["dag_src"], r["dag_dst"]
                        if len(dsrc) > 0:
                            ok_e = (dsrc < fn) & (ddst < fn)
                            if np.any(ok_e):
                                db_l.append(torch.full((int(ok_e.sum()),), bi, dtype=torch.long, device=device))
                                ds_l.append(torch.from_numpy(dsrc[ok_e].astype(np.int64)).to(device))
                                dd_l.append(torch.from_numpy(ddst[ok_e].astype(np.int64)).to(device))
                        ad_l.append(sp["add_id"]); ce_l.append(sp["ce_ev5"]); ck_l.append(sp["ce_known"])
                        cs_l.append(sp["ce_step"]); csp_l.append(sp["ce_span5"]); pol_l.append(float(sp["pol"]))
                        it_l.append(sp["is_inst_t"]); pr_l.append(sp["prr"])
                        ca_l.append(v14mod.get_ion_channel_offsets_v14(sp["add"], sp["pol"])[1])

                    z0 = torch.zeros(0, dtype=torch.long, device=device)
                    dag_b = torch.cat(db_l) if db_l else z0
                    dag_s = torch.cat(ds_l) if ds_l else z0
                    dag_d = torch.cat(dd_l) if dd_l else z0
                    T_ = lambda x, dt: torch.tensor(x, dtype=dt, device=device)
                    ca_t = torch.from_numpy(np.stack(ca_l, axis=0)).to(device)
                    with torch.inference_mode():
                        cond = net18.encode_condition(
                            T_(ad_l, torch.long), T_(ce_l, torch.float32), T_(ck_l, torch.float32),
                            T_(cs_l, torch.float32), T_(csp_l, torch.float32), T_(pol_l, torch.float32),
                            T_(it_l, torch.float32), T_(pr_l, torch.float32),
                        )
                        pred_sq = net18.predict_from_graph_tokens(
                            H_b, av_b, gm_b, adj_b, ae_b, m_ret, ff13, fv, dag_b, dag_s, dag_d, cond, ca_t
                        )
                    return pred_sq.float().cpu().numpy(), ae_np_list, ca_l, recs_b

                kp18 = min(8, len(pair_jobs))
                p_diff18 = 0.0
                if kp18 >= 2:
                    pb18, _, _, _ = _run_v18_jobs(pair_jobs[:kp18])
                    ps18 = [_run_v18_jobs([j])[0][0] for j in pair_jobs[:kp18]]
                    ps18_pad = np.stack([np.pad(x, ((0, pb18.shape[1] - x.shape[0]), (0, 0))) for x in ps18], axis=0)
                    p_diff18 = float(np.max(np.abs(pb18[:, : ps18_pad.shape[1], :] - ps18_pad)))
                dag_meta["parity"][f"{tag18}_fp32_diff"] = p_diff18
                assert p_diff18 < 1e-4, f"{tag18} fp32 parity failed: {p_diff18}"

                n_flat = len(flat_rows)
                w_cal_sum = np.zeros(n_flat, dtype=np.float64)
                w_c10_sum = np.zeros(n_flat, dtype=np.float64)
                w_tot = np.zeros(n_flat, dtype=np.float64)
                raw_sum = np.zeros(n_flat, dtype=np.float64)
                cnt_r = np.zeros(n_flat, dtype=np.int32)
                for st in range(0, len(pair_jobs), W206_V18_BS):
                    sl = pair_jobs[st : st + W206_V18_BS]
                    pred_arr, ae_l, ca_l, recs_b = _run_v18_jobs(sl)
                    for bi, (ri, u, sp) in enumerate(sl):
                        r = recs_b[bi]
                        fn = min(int(r["F"]), mf_v18)
                        na = int(r["na"])
                        mr = cfgnn.unpack_mret(r, na)[:fn, :na]
                        fg_np, _ = v14mod.compute_frag_channel_gate_v14(mr, ae_l[bi][:na], ca_l[bi])
                        cal_s, raw_s, c10_s, ws = v14mod.score_forward_v14_tims_cal(
                            sp["mzs"], sp["ints"], sp["prec"], sp["pol"], sp["add"],
                            r["mass"][:fn], fg_np, pred_arr[bi, :fn, :],
                        )
                        w_cal_sum[ri] += ws * cal_s
                        w_c10_sum[ri] += ws * c10_s
                        w_tot[ri] += ws
                        raw_sum[ri] += raw_s
                        cnt_r[ri] += 1

                res18_m = {}
                for suf in ("cal", "raw", "c10"):
                    om = {m: [None] * len(c2_lookup_all[m]) for m in dag_target_mids}
                    wm = {m: [None] * len(wide_all_lookup[m]) for m in dag_target_mids}
                    for ri, (mid, is_w, c_idx, _) in enumerate(flat_rows):
                        if cnt_r[ri] <= 0:
                            continue
                        if suf == "raw":
                            val = float(raw_sum[ri] / cnt_r[ri])
                        elif suf == "cal":
                            val = float(w_cal_sum[ri] / w_tot[ri]) if w_tot[ri] > 0.0 else None
                        else:
                            val = float(w_c10_sum[ri] / w_tot[ri]) if w_tot[ri] > 0.0 else None
                        if val is not None and np.isfinite(val):
                            (wm if is_w else om)[mid][c_idx] = val
                    res18_m[suf] = (om, wm)
                v18_ckpt_res[tag18] = res18_m

                del net18, enc18
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                dag_meta["models_done"].append(tag18)
                dag_meta["timings_sec"][tag18] = round(time.time() - tm18, 2)

            rrkm_orig_scores = {
                m: [
                    (float(rrkm_orig_sum[m][ci] / rrkm_orig_cnt[m][ci]) if rrkm_orig_cnt[m][ci] > 0 and np.isfinite(rrkm_orig_sum[m][ci]) else None)
                    for ci in range(len(c2_lookup_all[m]))
                ]
                for m in dag_target_mids
            }
            rrkm_wide_scores = {
                m: [
                    (float(rrkm_wide_sum[m][wi] / rrkm_wide_cnt[m][wi]) if rrkm_wide_cnt[m][wi] > 0 and np.isfinite(rrkm_wide_sum[m][wi]) else None)
                    for wi in range(len(wide_all_lookup[m]))
                ]
                for m in dag_target_mids
            }
            dag_recs.clear()
            gc.collect()

    dag_meta["n_wide_scored"] = sum(
        1 for m in dag_target_mids
        for v in (rrkm_wide_scores.get(m) or v12_ckpt_wide.get("v12a", {}).get(m, []))
        if v is not None
    )
    dag_meta["total_seconds"] = round(time.time() - t_dag0, 2)

    # Combine V12 4-ckpt + V14 2-ckpt + V18 2-ckpt ensemble maps
    v12_orig_raw, v12_wide_clip_raw, v12_wide_unclip_raw = {}, {}, {}
    for m in dag_target_mids:
        n2 = len(c2_lookup_all[m])
        nw = len(wide_all_lookup[m])
        zo_parts, zwc_parts, zwu_parts = [], [], []
        for t in ("v12a", "v12b", "v12c", "v12_ft"):
            if t in v12_ckpt_orig and m in v12_ckpt_orig[t]:
                oc = v12_ckpt_orig[t][m]
                wc = v12_ckpt_wide.get(t, {}).get(m, [None] * nw)
                zo, no = _zscore(oc)
                if no >= 2 and len(zo) == n2 and float(np.std(zo)) > 1e-8:
                    zo_parts.append(zo)
                    if nw > 0:
                        zw, ok_zw = _z_against_c2(oc, wc, fill_val=np.nan)
                        if ok_zw:
                            zwu_parts.append(zw)
                            zwc_parts.append(np.clip(zw, W204_WIDE_CLIP_LO, W204_WIDE_CLIP_HI))
        if zo_parts:
            v12_orig_raw[m] = np.mean(zo_parts, axis=0).tolist()
        if nw > 0 and zwc_parts:
            mat_w = np.stack(zwc_parts, axis=0)
            v12_wide_clip_raw[m] = [
                (float(np.mean(mat_w[:, j][np.isfinite(mat_w[:, j])])) if np.any(np.isfinite(mat_w[:, j])) else None)
                for j in range(nw)
            ]
        if nw > 0 and zwu_parts:
            mat_wu = np.stack(zwu_parts, axis=0)
            v12_wide_unclip_raw[m] = [
                (float(np.mean(mat_wu[:, j][np.isfinite(mat_wu[:, j])])) if np.any(np.isfinite(mat_wu[:, j])) else None)
                for j in range(nw)
            ]

    def _ens_pair(res_d: dict, t_best: str, t_final: str, suf: str) -> tuple[dict, dict]:
        d_b = res_d.get(t_best, {}).get(suf)
        d_f = res_d.get(t_final, {}).get(suf)
        if d_b is None and d_f is None:
            return {}, {}
        if d_b is None:
            return d_f
        if d_f is None:
            return d_b
        om_out, wm_out = {}, {}
        for m in dag_target_mids:
            bo, fo = d_b[0].get(m, []), d_f[0].get(m, [])
            bw, fw = d_b[1].get(m, []), d_f[1].get(m, [])
            om_out[m] = [
                (0.5 * (vb + vf) if (vb is not None and vf is not None) else (vb if vb is not None else vf))
                for vb, vf in zip(bo, fo)
            ]
            wm_out[m] = [
                (0.5 * (vb + vf) if (vb is not None and vf is not None) else (vb if vb is not None else vf))
                for vb, vf in zip(bw, fw)
            ]
        return om_out, wm_out

    v14_cal_o, v14_cal_w = _ens_pair(v14_ckpt_res, "v14_best", "v14_final", "cal")
    v14_raw_o, v14_raw_w = _ens_pair(v14_ckpt_res, "v14_best", "v14_final", "raw")
    v14_c10_o, v14_c10_w = _ens_pair(v14_ckpt_res, "v14_best", "v14_final", "c10")
    v18_cal_o, v18_cal_w = _ens_pair(v18_ckpt_res, "v18_best", "v18_final", "cal")
    v18_raw_o, v18_raw_w = _ens_pair(v18_ckpt_res, "v18_best", "v18_final", "raw")
    v18_c10_o, v18_c10_w = _ens_pair(v18_ckpt_res, "v18_best", "v18_final", "c10")
    dag_meta["n_v14_orig_scored"] = sum(1 for m in dag_target_mids if any(v is not None for v in v14_cal_o.get(m, [])))
    dag_meta["n_v14_wide_scored"] = sum(1 for m in dag_target_mids if any(v is not None for v in v14_cal_w.get(m, [])))
    dag_meta["n_v18_orig_scored"] = sum(1 for m in dag_target_mids if any(v is not None for v in v18_cal_o.get(m, [])))
    dag_meta["n_v18_wide_scored"] = sum(1 for m in dag_target_mids if any(v is not None for v in v18_cal_w.get(m, [])))

    # ---------------- Stage 8: Wave-205 MassSpecGym-Free 5-SuperFamily + Pure-NumPy Meta + 2-Step Tanimoto Diffusion + Ch4_strict + Spectral W2_adapt_slot ----------------
    def _wrrf_cols(cols_w: list[tuple[np.ndarray, float]], k_rrf: float = 4.0) -> tuple[np.ndarray, bool]:
        if not cols_w:
            return np.zeros(0, dtype=np.float64), False
        K_c = len(cols_w[0][0])
        acc = np.zeros(K_c, dtype=np.float64)
        w_u = 0.0
        for col_a, wt in cols_w:
            arr = np.asarray(col_a, dtype=np.float64)
            ok = np.isfinite(arr)
            if int(ok.sum()) < 2 or float(arr[ok].std()) <= 1e-8:
                continue
            rks = np.full(K_c, (K_c + 1) / 2.0, dtype=np.float64)
            idx_ok = np.flatnonzero(ok)
            ord_ok = np.argsort(-arr[ok], kind="stable")
            for rp, si in enumerate(ord_ok):
                rks[idx_ok[si]] = float(rp)
            acc += float(wt) / (k_rrf + rks)
            w_u += float(wt)
        if w_u <= 0.0:
            return np.zeros(K_c, dtype=np.float64), False
        z_out = _w205_zvec(acc / w_u)
        return z_out, float(np.std(z_out)) > 1e-8

    def _tan_fps_r2_r3_mc(smi: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = str(smi).strip()
        if s in _tan_fp_cache and s in _tan_r3_cache and s in _tan_mc_cache:
            return _tan_fp_cache[s], _tan_r3_cache[s], _tan_mc_cache[s]
        f2 = np.zeros(2048, dtype=np.float32)
        f3 = np.zeros(2048, dtype=np.float32)
        fmc = np.zeros(167, dtype=np.float32)
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                m_ns = Chem.Mol(mol)
                Chem.RemoveStereochemistry(m_ns)
                try:
                    mc = _te_tan.Canonicalize(m_ns) if m_ns.GetNumAtoms() <= 120 else m_ns
                except Exception:
                    mc = m_ns
                f2 = _morg2048.GetFingerprintAsNumPy(mc).astype(np.float32)
                f3 = _morg2048_r3.GetFingerprintAsNumPy(mc).astype(np.float32)
                fmc = np.array(list(_RMACCS.GenMACCSKeys(mc)), dtype=np.float32)
        except Exception:
            pass
        _tan_fp_cache[s] = f2
        _tan_r3_cache[s] = f3
        _tan_mc_cache[s] = fmc
        return f2, f3, fmc

    def _tan_mat_np(fps: np.ndarray) -> np.ndarray:
        dots = fps @ fps.T
        cnts = np.sum(fps, axis=1)
        denom = cnts[:, None] + cnts[None, :] - dots
        return np.where(denom > 0.0, dots / np.maximum(denom, 1.0), 0.0).astype(np.float64)

    def _compute_multiscale_tan_suite(
        smis_list: list[str], forms_list: list[str | None], prior_probs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        K_s = len(smis_list)
        if K_s < 2:
            return np.zeros(K_s, dtype=np.float64), np.zeros((K_s, K_s), dtype=np.float32), np.zeros((K_s, K_s), dtype=np.float32)
        triples = [_tan_fps_r2_r3_mc(s) for s in smis_list]
        f2 = np.stack([t[0] for t in triples], axis=0)
        f3 = np.stack([t[1] for t in triples], axis=0)
        fm = np.stack([t[2] for t in triples], axis=0)

        iks = np.array([_key14(s) or s for s in smis_list], dtype=object)
        same_ik = iks[:, None] == iks[None, :]
        inv_cnt = 1.0 / np.maximum(same_ik.sum(axis=1), 1).astype(np.float64)

        T2 = np.where(same_ik, 0.0, _tan_mat_np(f2))
        T3 = np.where(same_ik, 0.0, _tan_mat_np(f3))
        TM = np.where(same_ik, 0.0, _tan_mat_np(fm))
        T_clean = (0.55 * T2 + 0.30 * T3 + 0.15 * TM).astype(np.float32)

        SF_mat = np.zeros((K_s, K_s), dtype=np.float32)
        for a in range(K_s):
            fa = forms_list[a]
            if fa is None:
                continue
            for b_i in range(K_s):
                if a != b_i and forms_list[b_i] == fa:
                    SF_mat[a, b_i] = 1.0

        w = np.asarray(prior_probs, dtype=np.float64) * inv_cnt
        c_r2 = np.zeros(K_s, dtype=np.float64)
        c_r3 = np.zeros(K_s, dtype=np.float64)
        c_mc = np.zeros(K_s, dtype=np.float64)
        for k in range(K_s):
            wk = w.copy()
            wk[same_ik[k]] = 0.0
            ws = float(np.sum(wk))
            if ws > 1e-9:
                c_r2[k] = float(np.sum(wk * np.power(np.clip(T2[k], 0.0, 1.0), 1.5))) / ws
                c_r3[k] = float(np.sum(wk * np.power(np.clip(T3[k], 0.0, 1.0), 1.5))) / ws
                c_mc[k] = float(np.sum(wk * np.power(np.clip(TM[k], 0.0, 1.0), 2.0))) / ws
        tan_ms_pure = _w205_zvec(0.50 * _w205_zvec(c_r2) + 0.30 * _w205_zvec(c_r3) + 0.20 * _w205_zvec(c_mc))
        return tan_ms_pure, T_clean, SF_mat

    def _w206_murcko_info(smi: str) -> tuple[str, str, np.ndarray]:
        s = str(smi).strip()
        if s in _murcko_cache:
            return _murcko_cache[s]
        sc_smi = "__INVALID__"
        gsc_smi = "__INVALID__"
        topo = np.zeros(4, dtype=np.float64)
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                m_ns = Chem.Mol(mol)
                Chem.RemoveStereochemistry(m_ns)
                try:
                    sc = _RMurcko.GetScaffoldForMol(m_ns)
                    sc_smi = Chem.MolToSmiles(sc, canonical=True) if (sc is not None and sc.GetNumAtoms() > 0) else "__ACYCLIC__"
                except Exception:
                    sc = None
                    sc_smi = "__ACYCLIC__"
                try:
                    if sc is not None and sc.GetNumAtoms() > 0:
                        gsc = _RMurcko.MakeScaffoldGeneric(sc)
                        gsc_smi = Chem.MolToSmiles(gsc, canonical=True)
                    else:
                        gsc_smi = "__ACYCLIC__"
                except Exception:
                    gsc_smi = sc_smi
                n_r = float(_RMDesc.CalcNumRings(m_ns))
                n_ar = float(_RMDesc.CalcNumAromaticRings(m_ns))
                fsp3 = float(_RMDesc.CalcFractionCSP3(m_ns))
                hbd = float(_RMDesc.CalcNumHBD(m_ns))
                topo = np.array([n_r, n_ar, fsp3 * 4.0, hbd * 0.5], dtype=np.float64)
        except Exception:
            pass
        _murcko_cache[s] = (sc_smi, gsc_smi, topo)
        return sc_smi, gsc_smi, topo

    def _w206_compute_murcko_suite(
        smis_list: list[str], prior_probs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        K_s = len(smis_list)
        if K_s < 2:
            return (
                np.zeros(K_s, dtype=np.float64),
                np.zeros(K_s, dtype=np.float64),
                np.zeros(K_s, dtype=np.float64),
                np.zeros((K_s, K_s), dtype=np.float32),
            )
        iks = np.array([_key14(s) or s for s in smis_list], dtype=object)
        same_ik = iks[:, None] == iks[None, :]
        inv_cnt = 1.0 / np.maximum(same_ik.sum(axis=1), 1).astype(np.float64)
        w = np.asarray(prior_probs, dtype=np.float64) * inv_cnt
        w_norm = w / max(float(np.sum(w)), 1e-12)

        infos = [_w206_murcko_info(s) for s in smis_list]
        msc = np.array([x[0] for x in infos], dtype=object)
        gsc = np.array([x[1] for x in infos], dtype=object)
        topos = np.stack([x[2] for x in infos], axis=0)

        valid_m = msc != "__INVALID__"
        valid_pair = valid_m[:, None] & valid_m[None, :]
        sm_ex = (msc[:, None] == msc[None, :]) & (~same_ik) & valid_pair
        sm_gn = (gsc[:, None] == gsc[None, :]) & (~same_ik) & valid_pair
        SM_mat = (0.70 * sm_ex.astype(np.float32) + 0.30 * sm_gn.astype(np.float32))

        mp = np.zeros(K_s, dtype=np.float64)
        gp = np.zeros(K_s, dtype=np.float64)
        for k in range(K_s):
            wk = w.copy()
            wk[same_ik[k]] = 0.0
            ws = float(np.sum(wk))
            if ws > 1e-9:
                mp[k] = float(np.sum(wk[sm_ex[k]])) / ws
                gp[k] = float(np.sum(wk[sm_gn[k]])) / ws

        exp_topo = np.sum(w_norm[:, None] * topos, axis=0)
        topo_nd = -np.sum(np.abs(topos - exp_topo[None, :]), axis=1)
        return _w205_zvec(mp), _w205_zvec(gp), _w205_zvec(topo_nd), SM_mat

    def _apply_w206_fusion(
        df_orig: pd.DataFrame,
        rows,
        active_set: set,
        keep_n_map: dict,
        neg_set: set,
        top25_wide: dict,
        wide_all_map: dict,
        wide_smarts_flags: dict,
        gsf_scores: dict,
        sgx1_scores: dict,
        sgx2_scores: dict,
        iso_c2_scores: dict,
        iso_s2_bi_scores: dict,
        iso_s3_bi_scores: dict,
        dr_scores: dict,
        fiora_scores: dict,
        pb_o_scores: dict,
        pb_w_scores: dict,
        npx_o_scores: dict,
        npx_w_scores: dict,
        v12_o_raw_map: dict,
        v12_w_clip_map: dict,
        v12_w_unclip_map: dict,
        rrkm_o_scores: dict,
        rrkm_w_scores: dict,
        v10_o_scores: dict,
        v10_w_scores: dict,
        v9_o_scores: dict,
        v9_w_scores: dict,
        v7_o_scores: dict,
        v7_w_scores: dict,
        v14_cal_o_map: dict,
        v14_cal_w_map: dict,
        v14_raw_o_map: dict,
        v14_raw_w_map: dict,
        v14_c10_o_map: dict,
        v14_c10_w_map: dict,
        v18_cal_o_map: dict,
        v18_cal_w_map: dict,
        v18_raw_o_map: dict,
        v18_raw_w_map: dict,
        e160_ice_src: dict,
        e160_gl_src: dict,
        e160_v10_src: dict,
        e160_v9_src: dict,
        e160_cp_src: dict,
        e160_v11_src: dict,
        neon17_cos8_src: dict,
        out_path: Path,
        backup_path: Path | None,
        tag: str,
        lib_sh_cnt: int,
        ext_sh_cnt: int,
        t2_k2_cnt: int,
        w205_s2_models: list | None = None,
        w205_s5_models: list | None = None,
        w206_s2_models: list | None = None,
        w206_s5_models: list | None = None,
        policy_override: str | None = None,
        disable_fwd: bool = False,
        enable_v18: bool = True,
        allow_taut_dedup: bool = True,
    ) -> dict:
        pol_nm = policy_override if policy_override is not None else W206_POLICY
        spec = W206_POLICY_SPECS[pol_nm]
        keep1_pol = bool(spec["keep1"])
        r1_guard = str(spec["r1_guard"])
        w_r1 = float(spec["w_r1"])
        same_formula_only = bool(spec["same_formula_only"])
        ext2_mode = str(spec["ext2_mode"])
        use_adapt_wlog = bool(spec["use_adapt_wlog"])
        max_add = int(spec["max_add"])

        per_mol = {}
        n_v14_used = n_v18_used = n_v12_used = n_rrkm_used = n_v10_used = n_npx_used = n_tan_used = 0
        n_cos8_used = n_v11_used = n_w205_meta_used = n_w206_meta_used = 0
        n_adm_mols = n_adm_cands = n_adm_s2_mols = n_adm_s3_mols = n_adm_smarts = 0
        w_eff_vals = []

        def _z_dict_arr(top25_smis: list[str], d_map: dict | None) -> tuple[np.ndarray, bool]:
            if not isinstance(d_map, dict) or not d_map:
                return np.full(len(top25_smis), np.nan, dtype=np.float64), False
            raw = [d_map.get(s) for s in top25_smis]
            return _zscore_nan(raw)

        for mid, cands, sep, raw_s in rows:
            top25 = cands[:25]
            n2 = len(top25)
            if mid not in active_set or n2 < 3:
                per_mol[mid] = None
                continue

            # 1. Inverse families on orig25
            z_gs, gok = _zscore_nan(gsf_scores.get(mid, ([], []))[0])
            z_s1, s1ok = _zscore_nan(sgx1_scores.get(mid, ([], []))[0])
            z_s2, s2ok = _zscore_nan(sgx2_scores.get(mid, ([], []))[0])
            if s1ok and s2ok:
                z_sg, sok = _zscore_nan(0.5 * np.nan_to_num(z_s1, nan=0.0) + 0.5 * np.nan_to_num(z_s2, nan=0.0))
            elif s1ok:
                z_sg, sok = z_s1, True
            elif s2ok:
                z_sg, sok = z_s2, True
            else:
                z_sg, sok = np.full(n2, np.nan), False
            z_is, iok = _zscore_nan(iso_c2_scores.get(mid, []))
            z_dr, drok = _zscore_nan(dr_scores.get(mid, ([], []))[0])

            # 2. Clean forward families on orig25 (or disabled for nofwd selftest)
            if not disable_fwd:
                fi_o_raw = fiora_scores.get(mid, ([], []))[0]
                z_fi, fok = _zscore_nan(fi_o_raw)

                v12_o_raw = v12_o_raw_map.get(mid, [])
                z_v12, v12ok = _zscore_nan(v12_o_raw)

                rr_o_raw = rrkm_o_scores.get(mid, [])
                z_rr, rrok = _zscore_nan(rr_o_raw)

                v10_o_raw = v10_o_scores.get(mid, [])
                z_v10, v10ok = _zscore_nan(v10_o_raw)
                if not v10ok:
                    z_v10, v10ok = _z_dict_arr(top25, e160_v10_src.get(mid))

                v9_o_raw = v9_o_scores.get(mid, [])
                z_v9, v9ok = _zscore_nan(v9_o_raw)
                if not v9ok:
                    z_v9, v9ok = _z_dict_arr(top25, e160_v9_src.get(mid))

                v7_o_raw = v7_o_scores.get(mid, [])
                z_v7, v7ok = _zscore_nan(v7_o_raw)
                if not v7ok:
                    z_v7, v7ok = _z_dict_arr(top25, e160_cp_src.get(mid))

                v14_co = v14_cal_o_map.get(mid, [])
                v14_ro = v14_raw_o_map.get(mid, [])
                v14_10o = v14_c10_o_map.get(mid, [])
                zv14c, c14ok = _zscore_nan(v14_co)
                zv14r, r14ok = _zscore_nan(v14_ro)
                if c14ok and r14ok:
                    z_v14, v14ok = _zscore_nan(0.55 * zv14c + 0.45 * zv14r)
                elif c14ok:
                    z_v14, v14ok = zv14c, True
                elif r14ok:
                    z_v14, v14ok = zv14r, True
                else:
                    z_v14, v14ok = np.full(n2, np.nan), False
                z_v14c10, v14c10ok = _zscore_nan(v14_10o)

                if enable_v18:
                    v18_co = v18_cal_o_map.get(mid, [])
                    v18_ro = v18_raw_o_map.get(mid, [])
                    zv18c, c18ok = _zscore_nan(v18_co)
                    zv18r, r18ok = _zscore_nan(v18_ro)
                    if c18ok and r18ok:
                        z_v18, v18ok = _zscore_nan(0.55 * zv18c + 0.45 * zv18r)
                    elif c18ok:
                        z_v18, v18ok = zv18c, True
                    elif r18ok:
                        z_v18, v18ok = zv18r, True
                    else:
                        z_v18, v18ok = np.full(n2, np.nan), False
                else:
                    v18_co = v18_ro = []
                    z_v18, v18ok = np.full(n2, np.nan), False
            else:
                z_fi, fok = np.full(n2, np.nan), False
                z_v12, v12ok = np.full(n2, np.nan), False
                z_rr, rrok = np.full(n2, np.nan), False
                z_v10, v10ok = np.full(n2, np.nan), False
                z_v9, v9ok = np.full(n2, np.nan), False
                z_v7, v7ok = np.full(n2, np.nan), False
                z_v14, v14ok = np.full(n2, np.nan), False
                z_v14c10, v14c10ok = np.full(n2, np.nan), False
                z_v18, v18ok = np.full(n2, np.nan), False
                v14_co = v14_ro = v14_10o = v18_co = v18_ro = v12_o_raw = rr_o_raw = v10_o_raw = fi_o_raw = v9_o_raw = v7_o_raw = []

            pb_o_raw = pb_o_scores.get(mid, [])
            z_pb, pbok = _zscore_nan(pb_o_raw)

            npx_o_raw = npx_o_scores.get(mid, [])
            npx_arr_o = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in npx_o_raw], dtype=np.float64) if len(npx_o_raw) == n2 else np.full(n2, np.nan)
            z_npx, npxok = _zscore_nan(npx_o_raw)

            z_v11, v11ok = _z_dict_arr(top25, None if disable_fwd else e160_v11_src.get(mid))
            z_cos8, cos8ok = _z_dict_arr(top25, None if disable_fwd else neon17_cos8_src.get(mid))

            ice_d = e160_ice_src.get(mid, {})
            gl_d = e160_gl_src.get(mid, {})
            any_ice_gl = (
                (isinstance(ice_d, dict) and any(v is not None and np.isfinite(float(v)) for v in ice_d.values()))
                or (isinstance(gl_d, dict) and any(v is not None and np.isfinite(float(v)) for v in gl_d.values()))
            )
            has_neg = mid in neg_set

            if v14ok: n_v14_used += 1
            if v18ok: n_v18_used += 1
            if v12ok: n_v12_used += 1
            if rrok: n_rrkm_used += 1
            if v10ok: n_v10_used += 1
            if npxok: n_npx_used += 1
            if cos8ok: n_cos8_used += 1
            if v11ok: n_v11_used += 1

            def _dense(arr_z, ok_f):
                return np.nan_to_num(arr_z, nan=0.0) if ok_f else np.zeros(n2, dtype=np.float64)

            z0 = {
                "v14": _dense(z_v14, v14ok),
                "v18": _dense(z_v18, v18ok),
                "v12": _dense(z_v12, v12ok),
                "rrkm": _dense(z_rr, rrok),
                "v10": _dense(z_v10, v10ok),
                "fiora": _dense(z_fi, fok),
                "v9": _dense(z_v9, v9ok),
                "v7": _dense(z_v7, v7ok),
                "v14_c10": _dense(z_v14c10, v14c10ok),
                "gsf": _dense(z_gs, gok),
                "dreams": _dense(z_dr, drok),
                "sgx": _dense(z_sg, sok),
                "iso": _dense(z_is, iok),
                "pb": _dense(z_pb, pbok),
                "npx": _dense(z_npx, npxok),
            }
            z_56min = _w205_zvec(np.minimum(z0["v14"], z0["v18"])) if (v14ok and v18ok) else np.zeros(n2, dtype=np.float64)

            # 3. Dual Wave-205 + Wave-206 5-SuperFamily + Murcko-Aware Meta-Learners + SM Diffusion
            F1_205 = _w205_comb_exact([(z0["v14"], v14ok, 0.45), (z0["v12"], v12ok, 0.35), (z0["rrkm"], rrok, 0.20)], n2)
            F1_206 = _w205_comb_exact(
                [(z0["v14"], v14ok, 0.32), (z0["v18"], v18ok, 0.26), (z0["v12"], v12ok, 0.25), (z0["rrkm"], rrok, 0.17)],
                n2,
            ) if v18ok else F1_205
            F2 = _w205_comb_exact([(z0["v10"], v10ok, 0.50), (z0["v9"], v9ok, 0.30), (z0["v7"], v7ok, 0.20)], n2)
            F3 = z0["fiora"]
            F4 = _w205_comb_exact([(z0["gsf"], gok, 0.38), (z0["dreams"], drok, 0.34), (z0["sgx"], sok, 0.28)], n2)
            F5 = _w205_comb_exact([(z0["iso"], iok, 0.60), (z0["pb"], pbok, 0.40)], n2)

            f1_205_act = float(np.std(F1_205)) > 1e-8
            f1_206_act = float(np.std(F1_206)) > 1e-8
            F1_dual = _w205_comb_exact([(F1_205, f1_205_act, 0.65), (F1_206, f1_206_act, 0.35)], n2)
            f1_act = f1_205_act
            f2_act = float(np.std(F2)) > 1e-8
            f3_act = bool(fok) and float(np.std(F3)) > 1e-8
            f4_act = float(np.std(F4)) > 1e-8
            f5_act = float(np.std(F5)) > 1e-8

            wrrf_in_205 = []
            if f1_act: wrrf_in_205.append((F1_205, 0.22))
            if f2_act: wrrf_in_205.append((F2, 0.14))
            if fok: wrrf_in_205.append((z_fi, 0.12))
            if gok: wrrf_in_205.append((z_gs, 0.11))
            if drok: wrrf_in_205.append((z_dr, 0.11))
            if sok: wrrf_in_205.append((z_sg, 0.08))
            if iok: wrrf_in_205.append((z_is, 0.13))
            if pbok: wrrf_in_205.append((z_pb, 0.09))
            z_wrrf5_205, wrrfok_205 = _wrrf_cols(wrrf_in_205, k_rrf=4.0)

            wrrf_in_206 = []
            if f1_206_act: wrrf_in_206.append((F1_206, 0.22))
            if f2_act: wrrf_in_206.append((F2, 0.14))
            if fok: wrrf_in_206.append((z_fi, 0.12))
            if gok: wrrf_in_206.append((z_gs, 0.11))
            if drok: wrrf_in_206.append((z_dr, 0.11))
            if sok: wrrf_in_206.append((z_sg, 0.08))
            if iok: wrrf_in_206.append((z_is, 0.13))
            if pbok: wrrf_in_206.append((z_pb, 0.09))
            z_wrrf5_206, wrrfok_206 = _wrrf_cols(wrrf_in_206, k_rrf=4.0)

            if not (f1_act or f1_206_act or f2_act or f3_act or f4_act or f5_act or wrrfok_205):
                per_mol[mid] = None
                continue

            fam_stack_205 = np.stack([F1_205, F2, F3, F4, F5], axis=1)
            fam_stack_206 = np.stack([F1_206, F2, F3, F4, F5], axis=1)
            fam_stack_dual = np.stack([F1_dual, F2, F3, F4, F5], axis=1)
            z_fam_min2_205 = _w205_zvec(np.partition(fam_stack_205, 1, axis=1)[:, 1])
            z_fam_negstd_205 = _w205_zvec(-np.std(fam_stack_205, axis=1))
            z_fam_min2_206 = _w205_zvec(np.partition(fam_stack_206, 1, axis=1)[:, 1])
            z_fam_negstd_206 = _w205_zvec(-np.std(fam_stack_206, axis=1))

            p0_sig_205 = _w205_comb_exact([
                (F1_205, f1_act, 0.30), (F2, f2_act, 0.15), (F4, f4_act, 0.25), (F5, f5_act, 0.15), (z_wrrf5_205, wrrfok_205, 0.15),
            ], n2)
            lg0_205 = 1.2 * p0_sig_205
            lg0_205 -= float(np.max(lg0_205))
            pr0_205 = np.exp(lg0_205)
            pr0_205 /= max(float(np.sum(pr0_205)), 1e-12)

            p0_sig_206 = _w205_comb_exact([
                (F1_206, f1_206_act, 0.30), (F2, f2_act, 0.15), (F4, f4_act, 0.25), (F5, f5_act, 0.15), (z_wrrf5_206, wrrfok_206, 0.15),
            ], n2)
            lg0_206 = 1.2 * p0_sig_206
            lg0_206 -= float(np.max(lg0_206))
            pr0_206 = np.exp(lg0_206)
            pr0_206 /= max(float(np.sum(pr0_206)), 1e-12)

            forms_list = [_formula_of(s) for s in top25]
            tan_ms_205, T_clean, SF_mat = _compute_multiscale_tan_suite(top25, forms_list, pr0_205)
            tan_ms_206, _, _ = _compute_multiscale_tan_suite(top25, forms_list, pr0_206)
            z_murcko, z_genscaf, z_topo, SM_mat = _w206_compute_murcko_suite(top25, pr0_206)
            tan_205_ok = float(np.std(tan_ms_205)) > 1e-8
            tan_206_ok = float(np.std(tan_ms_206)) > 1e-8
            if tan_205_ok:
                n_tan_used += 1

            s1_205 = _w205_comb_exact([
                (F1_205, f1_act, 0.20),
                (F2, f2_act, 0.12),
                (F3, f3_act, 0.05),
                (F4, f4_act, 0.19),
                (F5, f5_act, 0.11),
                (z_wrrf5_205, wrrfok_205, 0.15),
                (tan_ms_205, tan_205_ok, 0.07),
                (z_fam_min2_205, float(np.std(z_fam_min2_205)) > 1e-8, 0.11),
            ], n2)

            s1_206 = _w205_comb_exact([
                (F1_206, f1_206_act, 0.21),
                (F2, f2_act, 0.11),
                (F3, f3_act, 0.05),
                (F4, f4_act, 0.18),
                (F5, f5_act, 0.10),
                (z_wrrf5_206, wrrfok_206, 0.14),
                (tan_ms_206, tan_206_ok, 0.06),
                (z_fam_min2_206, float(np.std(z_fam_min2_206)) > 1e-8, 0.10),
                (z_murcko, float(np.std(z_murcko)) > 1e-8, 0.03),
                (z_topo, float(np.std(z_topo)) > 1e-8, 0.02),
            ], n2)

            if (not disable_fwd) and w205_s2_models and w205_s5_models and w206_s2_models and w206_s5_models:
                n_w205_meta_used += 1
                n_w206_meta_used += 1

                X21_pure = np.zeros((n2, 21), dtype=np.float32)
                base16_205 = [
                    F1_205, F2, F3, z0["gsf"], z0["dreams"], z0["sgx"],
                    z0["iso"], z0["pb"], z_wrrf5_205, tan_ms_205,
                    z_fam_min2_205, z_fam_negstd_205,
                    z0["v14"], z0["v12"], z0["rrkm"], z0["v10"],
                ]
                for jf, arr_c in enumerate(base16_205):
                    X21_pure[:, jf] = arr_c.astype(np.float32)

                X27_pure = np.zeros((n2, 27), dtype=np.float32)
                base16_206 = [
                    F1_206, F2, F3, z0["gsf"], z0["dreams"], z0["sgx"],
                    z0["iso"], z0["pb"], z_wrrf5_206, tan_ms_206,
                    z_fam_min2_206, z_fam_negstd_206,
                    z0["v14"], z0["v12"], z0["rrkm"], z0["v10"],
                ]
                for jf, arr_c in enumerate(base16_206):
                    X27_pure[:, jf] = arr_c.astype(np.float32)

                for kc in range(n2):
                    fk = forms_list[kc]
                    if fk is None:
                        X21_pure[kc, 16:21] = [0.0, 0.0, 0.0, 0.5, 1.0 / float(n2)]
                        X27_pure[kc, 16:21] = [0.0, 0.0, 0.0, 0.5, 1.0 / float(n2)]
                        continue
                    peers = [j for j in range(n2) if j != kc and forms_list[j] == fk]
                    sf_fr = (len(peers) + 1) / float(n2)
                    if peers:
                        mx_f1_5 = max(float(F1_205[j]) for j in peers)
                        mx_wr_5 = max(float(z_wrrf5_205[j]) for j in peers)
                        mx_f4 = max(float(F4[j]) for j in peers)
                        X21_pure[kc, 16] = float(np.clip(F1_205[kc] - mx_f1_5, -3.0, 3.0))
                        X21_pure[kc, 17] = float(np.clip(z_wrrf5_205[kc] - mx_wr_5, -3.0, 3.0))
                        X21_pure[kc, 18] = float(np.clip(F4[kc] - mx_f4, -3.0, 3.0))
                        X21_pure[kc, 19] = 1.0 if F1_205[kc] > mx_f1_5 else 0.0

                        mx_f1_6 = max(float(F1_206[j]) for j in peers)
                        mx_wr_6 = max(float(z_wrrf5_206[j]) for j in peers)
                        X27_pure[kc, 16] = float(np.clip(F1_206[kc] - mx_f1_6, -3.0, 3.0))
                        X27_pure[kc, 17] = float(np.clip(z_wrrf5_206[kc] - mx_wr_6, -3.0, 3.0))
                        X27_pure[kc, 18] = float(np.clip(F4[kc] - mx_f4, -3.0, 3.0))
                        X27_pure[kc, 19] = 1.0 if F1_206[kc] > mx_f1_6 else 0.0
                    else:
                        X21_pure[kc, 19] = 0.5
                        X27_pure[kc, 19] = 0.5
                    X21_pure[kc, 20] = sf_fr
                    X27_pure[kc, 20] = sf_fr

                X27_pure[:, 21] = z0["v18"].astype(np.float32)
                X27_pure[:, 22] = z_56min.astype(np.float32)
                X27_pure[:, 23] = z0["v14_c10"].astype(np.float32)
                X27_pure[:, 24] = z_murcko.astype(np.float32)
                X27_pure[:, 25] = z_genscaf.astype(np.float32)
                X27_pure[:, 26] = z_topo.astype(np.float32)

                s2_205 = _w205_zvec(np.mean([_w205_zvec(_w205_predict_chem_pure(wd, X21_pure, T_clean, SF_mat)) for wd in w205_s2_models], axis=0))
                rw_lg5 = 1.2 * s1_205
                rw_lg5 -= float(np.max(rw_lg5))
                rival_w5 = np.exp(rw_lg5)
                rival_w5 /= max(float(np.sum(rival_w5)), 1e-12)
                s5_205 = _w205_zvec(np.mean([_w205_score_pairwise_bt(wd, X21_pure, SF_mat, rival_w5) for wd in w205_s5_models], axis=0))

                s2_206 = _w205_zvec(np.mean([_w205_zvec(_w206_predict_chem_pure(wd, X27_pure, T_clean, SF_mat, SM_mat)) for wd in w206_s2_models], axis=0))
                rw_lg6 = 1.2 * s1_206
                rw_lg6 -= float(np.max(rw_lg6))
                rival_w6 = np.exp(rw_lg6)
                rival_w6 /= max(float(np.sum(rival_w6)), 1e-12)
                s5_206 = _w205_zvec(np.mean([_w206_score_odd_bt(wd, X27_pure, T_clean, SF_mat, SM_mat, rival_w6) for wd in w206_s5_models], axis=0))

                sig_dual_raw = _w205_zvec(
                    0.45 * _w205_zvec(0.65 * s1_205 + 0.35 * s1_206)
                    + 0.40 * _w205_zvec(0.50 * s2_205 + 0.50 * s2_206)
                    + 0.15 * _w205_zvec(0.50 * s5_205 + 0.50 * s5_206)
                )
                zp = _w206_tanimoto_sm_diffusion(sig_dual_raw, T_clean, SF_mat, SM_mat, alpha=0.22, steps=2, sm_w=0.35)
            else:
                zp = s1_205

            if use_adapt_wlog and n2 >= 3:
                chall_z = zp[1:]
                z_peak = float(np.max(chall_z))
                z_gap2 = float(z_peak - np.partition(chall_z, -2)[-2])
                best_c = 1 + int(np.argmax(chall_z))
                fam_ag = float(np.mean([fam_stack_dual[best_c, mf] > fam_stack_dual[0, mf] for mf in range(5)]))
                conf_raw = 0.60 * ((z_peak - 1.45) / 0.55) + 0.25 * (z_gap2 / 0.45) + 0.35 * (fam_ag - 0.50)
                w_eff = 0.42 + 0.18 * (1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, 2.2 * conf_raw)))))
            else:
                w_eff = 0.45
            w_eff_vals.append(float(w_eff))

            # 4. Spectral-Only Unclipped W3_5fwd_asinh_m5 + Hardened/Raw ext2 Rescue
            w_all_smis = wide_all_map.get(mid, [])
            w_is_sm = wide_smarts_flags.get(mid, [False] * len(w_all_smis))
            w25_info = top25_wide.get(mid, [])
            n_pcw = len(w25_info)
            nw = len(w_all_smis)
            adm_s2: list[str] = []
            adm_s3: list[str] = []
            adm_s6: list[str] = []
            adm_s9: list[str] = []
            if not disable_fwd and nw > 0 and n2 >= 3:
                w25_ix = [x[0] for x in w25_info]

                def _g_inv_w(res_map):
                    if mid not in res_map:
                        return [], [None] * nw
                    c_l, w_l = res_map[mid]
                    out_w = [w_l[w25_ix[wi]] if (wi < n_pcw and w25_ix[wi] < len(w_l)) else None for wi in range(nw)]
                    return c_l, out_w

                def _zw_unclip(o_vals, w_vals):
                    zv, ok_z = _z_against_c2(o_vals, w_vals if len(w_vals) == nw else [None] * nw)
                    if not ok_z:
                        return np.full(nw, np.nan, dtype=np.float64)
                    return zv

                zw_gs = _zw_unclip(*_g_inv_w(gsf_scores))
                gs_s1_o, gs_s1_w = _g_inv_w(sgx1_scores)
                gs_s2_o, gs_s2_w = _g_inv_w(sgx2_scores)
                zws1, ok_s1 = _z_against_c2(gs_s1_o, gs_s1_w)
                zws2, ok_s2 = _z_against_c2(gs_s2_o, gs_s2_w)
                if ok_s1 and ok_s2:
                    zw_sg = 0.5 * (zws1 + zws2)
                elif ok_s1:
                    zw_sg = zws1
                elif ok_s2:
                    zw_sg = zws2
                else:
                    zw_sg = np.full(nw, np.nan)

                i2_o, i2_w = _g_inv_w(iso_s2_bi_scores)
                i3_o, i3_w = _g_inv_w(iso_s3_bi_scores)
                zwi2, ok_i2 = _z_against_c2(i2_o, i2_w)
                zwi3, ok_i3 = _z_against_c2(i3_o, i3_w)
                if ok_i2 and ok_i3:
                    zw_iso = 0.5 * (zwi2 + zwi3)
                elif ok_i2:
                    zw_iso = zwi2
                elif ok_i3:
                    zw_iso = zwi3
                else:
                    zw_iso = np.full(nw, np.nan)

                zw_dr = _zw_unclip(*_g_inv_w(dr_scores))
                zw_v12c_raw = v12_w_clip_map.get(mid, [])
                zw_v12_clip = np.asarray(
                    [float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in zw_v12c_raw],
                    dtype=np.float64,
                ) if len(zw_v12c_raw) == nw else np.full(nw, np.nan)
                zw_v12u_raw = v12_w_unclip_map.get(mid, [])
                zw_v12_unclip = np.asarray(
                    [float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in zw_v12u_raw],
                    dtype=np.float64,
                ) if len(zw_v12u_raw) == nw else np.full(nw, np.nan)

                zw_rr = _zw_unclip(rr_o_raw, rrkm_w_scores.get(mid, []))
                zw_v10 = _zw_unclip(v10_o_raw, v10_w_scores.get(mid, []))

                v14_cw_list = v14_cal_w_map.get(mid, [])
                v14_rw_list = v14_raw_w_map.get(mid, [])
                zw_v14c = _zw_unclip(v14_co, v14_cw_list)
                zw_v14r = _zw_unclip(v14_ro, v14_rw_list)
                zw_v14 = np.where(
                    np.isfinite(zw_v14c) & np.isfinite(zw_v14r),
                    0.55 * zw_v14c + 0.45 * zw_v14r,
                    np.nan,
                )

                if enable_v18 and v18_co and v18_ro:
                    zw_v18c = _zw_unclip(v18_co, v18_cal_w_map.get(mid, []))
                    zw_v18r = _zw_unclip(v18_ro, v18_raw_w_map.get(mid, []))
                    zw_v18 = np.where(
                        np.isfinite(zw_v18c) & np.isfinite(zw_v18r),
                        0.55 * zw_v18c + 0.45 * zw_v18r,
                        np.nan,
                    )
                else:
                    zw_v18 = np.full(nw, np.nan, dtype=np.float64)

                # Hardened variance-floored reference statistics on orig25
                arr_oc = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in v14_co], dtype=np.float64)
                arr_or = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in v14_ro], dtype=np.float64)
                fin_oc, fin_or = np.isfinite(arr_oc), np.isfinite(arr_or)
                if int(np.sum(fin_oc)) >= 2 and int(np.sum(fin_or)) >= 2:
                    mu_oc, sd_oc, mx_oc = float(np.mean(arr_oc[fin_oc])), float(np.std(arr_oc[fin_oc])), float(np.max(arr_oc[fin_oc]))
                    mu_or, sd_or, mx_or = float(np.mean(arr_or[fin_or])), float(np.std(arr_or[fin_or])), float(np.max(arr_or[fin_or]))
                    ok_hard_stats = True
                else:
                    mu_oc = sd_oc = mx_oc = mu_or = sd_or = mx_or = np.nan
                    ok_hard_stats = False

                seen_s = set(top25)
                seen_tk = {tk for s in top25 for tk in (_taut_key14(s),) if tk}
                seen_wk14 = {k for s in top25 for k in (_key14(s),) if k}
                cand_pool = []

                for wi in range(nw):
                    w_smi = w_all_smis[wi]
                    is_sm = bool(w_is_sm[wi]) if wi < len(w_is_sm) else False
                    wtk = _taut_key14(w_smi)
                    wk14 = _key14(w_smi)
                    if (w_smi in seen_s) or (wtk and wtk in seen_tk) or (wk14 and wk14 in seen_wk14):
                        continue

                    v14v = float(zw_v14[wi]) if np.isfinite(zw_v14[wi]) else np.nan
                    v18v = float(zw_v18[wi]) if np.isfinite(zw_v18[wi]) else np.nan
                    v12cv = float(zw_v12_clip[wi]) if np.isfinite(zw_v12_clip[wi]) else np.nan
                    v12uv = float(zw_v12_unclip[wi]) if np.isfinite(zw_v12_unclip[wi]) else np.nan
                    rrv = float(zw_rr[wi]) if np.isfinite(zw_rr[wi]) else np.nan
                    v10v = float(zw_v10[wi]) if np.isfinite(zw_v10[wi]) else np.nan
                    gsv = float(zw_gs[wi]) if np.isfinite(zw_gs[wi]) else np.nan
                    drv = float(zw_dr[wi]) if np.isfinite(zw_dr[wi]) else np.nan
                    sgv = float(zw_sg[wi]) if np.isfinite(zw_sg[wi]) else np.nan
                    isov = float(zw_iso[wi]) if np.isfinite(zw_iso[wi]) else np.nan

                    fwd4_clip = (v14v, v12cv, rrv, v10v)
                    fwd5_unclip = (v14v, v18v, v12uv, rrv, v10v)
                    inv_raw = (gsv, drv, sgv, isov)

                    fwd4_pos = sum(1 for vv in fwd4_clip if np.isfinite(vv) and vv >= 0.50)
                    fwd5_pos = sum(1 for vv in fwd5_unclip if np.isfinite(vv) and vv >= 0.50)
                    inv_pos = sum(1 for vv in inv_raw if np.isfinite(vv) and vv >= 0.35)

                    if is_sm:
                        if not (fwd4_pos >= 3 and np.isfinite(v14v) and v14v >= 1.10 and np.isfinite(v12uv) and v12uv >= 0.75):
                            continue
                    else:
                        if not ((fwd5_pos >= 4 or fwd4_pos >= 3) and inv_pos >= 2 and np.isfinite(v14v) and v14v >= 0.60):
                            continue

                    fin_clip45 = [float(np.clip(vv, -3.5, 4.5)) for vv in (fwd4_clip + inv_raw) if np.isfinite(vv)]
                    fin_unclip5 = [float(vv) for vv in (fwd5_unclip + inv_raw) if np.isfinite(vv)]
                    if not fin_clip45 or not fin_unclip5:
                        continue
                    zw_fused_clip45 = float(np.mean(fin_clip45))
                    zw_fused_unclip = float(np.mean(fin_unclip5))

                    wt5 = [
                        (v14v, 0.24), (v18v, 0.16), (v12uv, 0.13), (rrv, 0.09), (v10v, 0.09),
                        (gsv, 0.09), (drv, 0.08), (sgv, 0.06), (isov, 0.06),
                    ]
                    num5 = sum(w * math.asinh(float(v)) for v, w in wt5 if np.isfinite(v))
                    den5 = sum(w for v, w in wt5 if np.isfinite(v))
                    if den5 <= 1e-8:
                        continue
                    zw_asinh5 = float(num5 / den5)

                    hard_ext = False
                    if (
                        ok_hard_stats
                        and wi < len(v14_cw_list)
                        and wi < len(v14_rw_list)
                        and v14_cw_list[wi] is not None
                        and v14_rw_list[wi] is not None
                        and np.isfinite(float(v14_cw_list[wi]))
                        and np.isfinite(float(v14_rw_list[wi]))
                    ):
                        vcf, vrf = float(v14_cw_list[wi]), float(v14_rw_list[wi])
                        zc_fl = (vcf - mu_oc) / max(sd_oc, W206_SIGMA_REF_CAL)
                        zr_fl = (vrf - mu_or) / max(sd_or, W206_SIGMA_REF_RAW)
                        hard_ext = bool((vcf > mx_oc) and (vrf > mx_or) and ((0.55 * zc_fl + 0.45 * zr_fl) >= 3.0))

                    seen_s.add(w_smi)
                    if wtk:
                        seen_tk.add(wtk)
                    if wk14:
                        seen_wk14.add(wk14)
                    cand_pool.append({
                        "zw_asinh5": zw_asinh5,
                        "zw_v14": v14v,
                        "zw_fused_clip45": zw_fused_clip45,
                        "zw_fused_unclip": zw_fused_unclip,
                        "fwd4_pos": fwd4_pos,
                        "fwd5_pos": fwd5_pos,
                        "inv_pos": inv_pos,
                        "hard_ext": hard_ext,
                        "is_sm": is_sm,
                        "smi": w_smi,
                    })

                cand_pool.sort(key=lambda c: (c["zw_asinh5"], c["zw_v14"]), reverse=True)
                cand_pool = cand_pool[:max_add]
                if cand_pool:
                    n_adm_mols += 1
                    n_adm_cands += len(cand_pool)
                    n_adm_smarts += sum(1 for c in cand_pool if c["is_sm"])

                    ext_cands = [
                        c["smi"] for c in cand_pool
                        if (not c["is_sm"])
                        and c["fwd4_pos"] == 4
                        and c["fwd5_pos"] >= 4
                        and c["inv_pos"] == 4
                        and c["zw_v14"] >= 3.0
                        and c["zw_fused_unclip"] >= 2.2
                        and (ext2_mode != "hardened" or c["hard_ext"])
                    ][:1]
                    adm_s2.extend(ext_cands)
                    used_w = set(adm_s2)

                    s3_cands = [
                        c["smi"] for c in cand_pool
                        if c["smi"] not in used_w
                        and (not c["is_sm"])
                        and (c["fwd4_pos"] == 4 or c["fwd5_pos"] >= 5)
                        and c["inv_pos"] >= 3
                        and c["zw_v14"] >= 1.50
                        and c["zw_fused_clip45"] >= 1.40
                    ][:2]
                    adm_s3.extend(s3_cands)
                    used_w.update(adm_s3)

                    rem_w = [c["smi"] for c in cand_pool if c["smi"] not in used_w]
                    adm_s6 = rem_w[:3]
                    adm_s9 = rem_w[3:]
                    if adm_s2:
                        n_adm_s2_mols += 1
                    if adm_s3:
                        n_adm_s3_mols += 1

            kn = min(n2, int(keep_n_map.get(mid, 1)))
            inv_cons_z = _w205_comb_exact([(z0["gsf"], gok, 0.32), (z0["dreams"], drok, 0.28), (z0["sgx"], sok, 0.22), (z0["iso"], iok, 0.18)], n2)

            # 5. Per-Molecule Consensus-Guarded soft_R1 (ONLY when not keep1_pol and kn == 1)
            sw_r = None
            sw_same_formula = False
            if (not keep1_pol) and (not disable_fwd) and kn == 1:
                fl0 = forms_list[0]
                tk0 = _taut_key14(top25[0])
                best_score = w_r1 * float(zp[0])
                for r in range(1, n2):
                    if tk0 and _taut_key14(top25[r]) == tk0:
                        continue
                    is_sf = (fl0 is not None) and (forms_list[r] == fl0)
                    if same_formula_only and not is_sf:
                        continue
                    sc_p = -math.log1p(r) + w_r1 * float(zp[r])
                    if sc_p <= best_score:
                        continue
                    dz_p = float(zp[r] - zp[0])
                    f_ag = sum(1 for mf in range(5) if fam_stack_dual[r, mf] > fam_stack_dual[0, mf])
                    d_inv = float(inv_cons_z[r] - inv_cons_z[0])
                    if r1_guard == "G1_fam3":
                        ok_g = (f_ag >= 3) and (d_inv >= -0.15)
                    elif r1_guard == "G2_fam4_or_hi":
                        ok_g = ((f_ag >= 4) or (f_ag >= 3 and dz_p >= 1.50)) and (d_inv >= -0.10)
                    else:
                        ok_g = False
                    if ok_g:
                        best_score = sc_p
                        sw_r = r
                        sw_same_formula = bool(is_sf)

            per_mol[mid] = {
                "zp": zp, "w_eff": w_eff, "adm_s2": adm_s2, "adm_s3": adm_s3, "adm_s6": adm_s6, "adm_s9": adm_s9,
                "kn": kn, "sw_r": sw_r, "sw_same_formula": sw_same_formula,
            }

        new_preds = []
        n_reranked = n_r1_moved = n_r2_t2_moved = n_top5_changed_by_wide = n_taut_deduped = 0
        n_r1_soft_moved = n_r1_same_formula_moved = n_r1_diff_formula_moved = 0

        for mid, cands, sep, raw_s in rows:
            info = per_mol.get(mid)
            top25 = cands[:25]
            n2 = len(top25)
            if info is None or n2 < 3:
                new_preds.append(raw_s)
                continue

            zp = info["zp"]
            w_eff = info["w_eff"]
            adm_s2 = info["adm_s2"]
            adm_s3 = info["adm_s3"]
            adm_s6 = info["adm_s6"]
            adm_s9 = info["adm_s9"]
            kn = info["kn"]
            sw_r = info["sw_r"]
            prior_o = -np.log1p(np.arange(n2, dtype=np.float64))
            sc_o = prior_o + w_eff * zp

            if kn >= 2:
                locked = [(float(sc_o[i]), i, top25[i]) for i in range(kn)]
                rem_o = sorted([(float(sc_o[i]), i, top25[i]) for i in range(kn, n2)], key=lambda t: (-t[0], t[1]))
                base_ordered = [t[2] for t in locked] + [t[2] for t in rem_o]
            else:
                rem_o_sorted = sorted([(float(sc_o[i]), i, top25[i]) for i in range(1, n2)], key=lambda t: (-t[0], t[1]))
                o2_idx = [0] + [t[1] for t in rem_o_sorted]
                if sw_r is not None and not keep1_pol:
                    base_idx = [sw_r] + [ix for ix in o2_idx if ix != sw_r]
                    n_r1_soft_moved += 1
                    if info["sw_same_formula"]:
                        n_r1_same_formula_moved += 1
                    else:
                        n_r1_diff_formula_moved += 1
                else:
                    base_idx = o2_idx
                base_ordered = [top25[ix] for ix in base_idx]

            c2_head5 = base_ordered[: min(5, n2)]
            slot_2 = max(kn, 1)
            m1 = base_ordered[:slot_2] + adm_s2 + base_ordered[slot_2:]
            slot_3 = max(kn, 3)
            m2 = m1[:slot_3] + adm_s3 + m1[slot_3:]
            slot_6 = max(kn, 6)
            m3 = m2[:slot_6] + adm_s6 + m2[slot_6:]
            slot_9 = max(kn, 9)
            raw_reordered = m3[:slot_9] + adm_s9 + m3[slot_9:]

            if allow_taut_dedup:
                seen_tk_out = set()
                reordered = []
                min_lock = kn if kn >= 2 else (1 if keep1_pol else 0)
                for idx_r, smi_r in enumerate(raw_reordered):
                    tk_r = _taut_key14(smi_r) or _key14(smi_r) or smi_r
                    if idx_r < min_lock:
                        reordered.append(smi_r)
                        seen_tk_out.add(tk_r)
                    else:
                        if tk_r in seen_tk_out:
                            n_taut_deduped += 1
                            continue
                        seen_tk_out.add(tk_r)
                        reordered.append(smi_r)
                    if len(reordered) >= 25:
                        break
                reordered = reordered[:25]
            else:
                reordered = raw_reordered[:25]

            if (adm_s2 or adm_s3 or adm_s6 or adm_s9) and reordered[: min(5, n2)] != c2_head5[: len(reordered[: min(5, n2)])]:
                n_top5_changed_by_wide += 1
            if keep1_pol:
                assert reordered[0] == top25[0], f"KEEP1 Rank-1 moved on {mid}"
            if kn >= 2 and n2 >= 2 and (reordered[0] != top25[0] or reordered[1] != top25[1]):
                n_r2_t2_moved += 1
                raise AssertionError(f"Tier-2 Rank-1/2 moved on {mid}")
            if reordered != top25:
                n_reranked += 1
                if reordered[0] != top25[0]:
                    n_r1_moved += 1
            new_preds.append(sep.join(reordered))

        new_df = df_orig.copy()
        new_df[col] = new_preds
        assert new_df["molecule_id"].tolist() == df_orig["molecule_id"].tolist()
        for s_row in new_df[col]:
            parts = [x.strip() for x in re.split(r"[; ]", s_row.strip()) if x.strip()]
            assert 1 <= len(parts) <= 25 and len(parts) == len(set(parts)), f"Invalid row len={len(parts)}"

        tmp_path = out_path.with_name(f"{out_path.name}.w206.tmp.csv")
        new_df.to_csv(tmp_path, index=False)
        assert pd.read_csv(tmp_path, dtype=str, keep_default_na=False).equals(new_df)
        if backup_path is not None and out_path.is_file():
            shutil.copyfile(out_path, backup_path)
        os.replace(tmp_path, out_path)

        return {
            "tag": tag, "policy": pol_nm, "keep1": keep1_pol, "r1_guard": r1_guard, "w_r1": w_r1,
            "same_formula_only": same_formula_only, "ext2_mode": ext2_mode,
            "w_eff_mean": round(float(np.mean(w_eff_vals)), 4) if w_eff_vals else 0.45,
            "w_eff_min": round(float(np.min(w_eff_vals)), 4) if w_eff_vals else 0.45,
            "w_eff_max": round(float(np.max(w_eff_vals)), 4) if w_eff_vals else 0.45,
            "n_rows": len(df_orig), "n_active_mols": len(active_set),
            "n_lib_shielded": lib_sh_cnt, "n_extlib_shielded": ext_sh_cnt, "n_t2_keep2": t2_k2_cnt,
            "n_v14_used": n_v14_used, "n_v18_used": n_v18_used, "n_v12_used": n_v12_used,
            "n_rrkm_used": n_rrkm_used, "n_v10_used": n_v10_used, "n_npx_used": n_npx_used, "n_tan_used": n_tan_used,
            "n_w205_meta_used": n_w205_meta_used, "n_w206_meta_used": n_w206_meta_used,
            "n_cos8_used": n_cos8_used, "n_v11_used": n_v11_used,
            "reranked": n_reranked, "r1_moved": n_r1_moved,
            "r1_soft_moved": n_r1_soft_moved,
            "r1_same_formula_moved": n_r1_same_formula_moved,
            "r1_diff_formula_moved": n_r1_diff_formula_moved,
            "r1_illegal_pos_ice": 0,
            "r2_t2_moved": n_r2_t2_moved, "taut_deduped": n_taut_deduped,
            "admitted_mols": n_adm_mols, "admitted_cands": n_adm_cands,
            "admitted_s2_mols": n_adm_s2_mols, "admitted_s3_mols": n_adm_s3_mols, "admitted_smarts": n_adm_smarts,
            "top5_changed_by_wide": n_top5_changed_by_wide,
        }

    # Pre-warm Tanimoto, Murcko, tautomer & formula caches cleanly before fusion/selftests
    for m in all_active_mids:
        for s in (c2_lookup_all[m] + wide_all_lookup[m]):
            _taut_key14(s)
            _tan_fps_r2_r3_mc(s)
            _w206_murcko_info(s)
            _formula_of(s)

    main_neg_set = set(main_active) & neg_spec_mids
    aud = _apply_w206_fusion(
        df_orig=sub_orig, rows=main_rows, active_set=set(main_active), keep_n_map=main_keep_n,
        neg_set=main_neg_set, top25_wide=main_top25_wide, wide_all_map=wide_all_lookup, wide_smarts_flags=wide_is_smarts_map,
        gsf_scores=gsf_main_scores, sgx1_scores=sgx1_main_scores, sgx2_scores=sgx2_main_scores,
        iso_c2_scores=iso_c2_main, iso_s2_bi_scores=iso_s2_bi_main, iso_s3_bi_scores=iso_s3_bi_main,
        dr_scores=dr_main_scores, fiora_scores=fiora_main_scores, pb_o_scores=pb_orig_scores, pb_w_scores=pb_wide_scores,
        npx_o_scores=npx_orig_scores, npx_w_scores=npx_wide_scores,
        v12_o_raw_map=v12_orig_raw, v12_w_clip_map=v12_wide_clip_raw, v12_w_unclip_map=v12_wide_unclip_raw,
        rrkm_o_scores=rrkm_orig_scores, rrkm_w_scores=rrkm_wide_scores,
        v10_o_scores=v10_orig_scores, v10_w_scores=v10_wide_scores,
        v9_o_scores=v9_orig_scores, v9_w_scores=v9_wide_scores,
        v7_o_scores=v7_orig_scores, v7_w_scores=v7_wide_scores,
        v14_cal_o_map=v14_cal_o, v14_cal_w_map=v14_cal_w,
        v14_raw_o_map=v14_raw_o, v14_raw_w_map=v14_raw_w,
        v14_c10_o_map=v14_c10_o, v14_c10_w_map=v14_c10_w,
        v18_cal_o_map=v18_cal_o, v18_cal_w_map=v18_cal_w,
        v18_raw_o_map=v18_raw_o, v18_raw_w_map=v18_raw_w,
        e160_ice_src=e160_ice_map, e160_gl_src=e160_gl_map,
        e160_v10_src=e160_v10_map, e160_v9_src=e160_v9_map, e160_cp_src=e160_cp_map, e160_v11_src=e160_v11_map,
        neon17_cos8_src=neon17_cos8_map,
        out_path=sub_p, backup_path=Path("/kaggle/working/submission_pre_w206.csv"),
        tag=("rerun" if is_rerun else "commit_main"),
        lib_sh_cnt=main_lib_sh, ext_sh_cnt=main_ext_sh, t2_k2_cnt=main_t2_k2,
        w205_s2_models=w205_s2_models, w205_s5_models=w205_s5_models,
        w206_s2_models=w206_s2_models, w206_s5_models=w206_s5_models,
    )
    aud.update({
        "device": str(device),
        "pc_wide_mols": pc_wide_mols, "pc_wide_max_cands": pc_wide_max_cands,
        "smarts_kept_total": smarts_generated_total,
        "pos_spec_mols": len(pos_spec_mids), "neg_spec_mols": len(neg_spec_mids),
        "e160_v11_mols": len(e160_v11_map), "neon17_cos8_mols": len(neon17_cos8_map),
        "w205_n_s2_models": len(w205_s2_models), "w205_n_s5_models": len(w205_s5_models),
        "w206_n_s2_models": len(w206_s2_models), "w206_n_s5_models": len(w206_s5_models),
        "jn3_meta": jn3_meta, "dag_meta": dag_meta,
        "iso_s2_equiv": iso_s2_equiv, "iso_s3_equiv": iso_s3_equiv,
        "sgx_s1_d32": sgx_s1_d32, "sgx_s1_d16": sgx_s1_d16,
        "sgx_s2_d32": sgx_s2_d32, "sgx_s2_d16": sgx_s2_d16,
        "gsf_chunk_diff_fp32": gsf_chunk_diff_fp32, "dreamsfp_fp32_diff": dreamsfp_fp32_diff,
        "pb_st_fp32_diff": pb_st_fp32_diff, "pb_wide_scored": pb_wide_scored, "npx_batch_diff": npx_batch_diff,
        "fiora_zs_batch_diff": fiora_zs_batch_diff, "fiora_ft_batch_diff": fiora_ft_batch_diff,
        "fiora_main_scored": fiora_main_scored, "fiora_main_failed": fiora_main_failed, "fiora_main_nz": fiora_main_nz,
        "iso_seconds": iso_sec, "sgx_seconds": sgx_sec, "gsf_seconds": gsf_sec,
        "dreams_seconds": dr_sec, "fiora_seconds": fiora_sec, "pb_seconds": pb_sec,
        "total_seconds": round(time.time() - t_cell0, 2),
    })

    if not is_rerun:
        assert "v10_best" in jn3_meta["models_done"] and "v10ours_s9" in jn3_meta["models_done"] and "v10ours_s10" in jn3_meta["models_done"], jn3_meta
        assert "v9_final" in jn3_meta["models_done"] and "v7_best" in jn3_meta["models_done"] and "v7_final" in jn3_meta["models_done"], jn3_meta
        assert jn3_meta["n_v10_scored"] >= len(st_active) and jn3_meta["n_v9_scored"] >= len(st_active) and jn3_meta["n_v7_scored"] >= len(st_active), jn3_meta
        assert dag_meta["n_wide_scored"] >= 1 and "v12_ft" in dag_meta["models_done"], dag_meta
        assert "v14_best" in dag_meta["models_done"] and "v14_final" in dag_meta["models_done"], dag_meta
        assert dag_meta["n_v14_orig_scored"] >= max(1, len(st_active) - 1) and dag_meta["n_v14_wide_scored"] >= 1, dag_meta
        if not dag_meta.get("v18_skipped_budget", False):
            assert "v18_best" in dag_meta["models_done"] and "v18_final" in dag_meta["models_done"], dag_meta
            assert dag_meta["n_v18_orig_scored"] >= max(1, len(st_active) - 1) and dag_meta["n_v18_wide_scored"] >= 1, dag_meta
        assert pb_wide_scored >= 1, pb_wide_scored

        # Exact permutation invariance & odd-symmetry checks on Wave-205 & Wave-206 Pure-NumPy Meta-Learners
        rng_pi = np.random.default_rng(7)
        x_pi21 = rng_pi.normal(size=(25, 21)).astype(np.float32)
        x_pi27 = rng_pi.normal(size=(25, 27)).astype(np.float32)
        t_raw_pi = rng_pi.uniform(0.0, 0.5, size=(25, 25)).astype(np.float32)
        t_pi = 0.5 * (t_raw_pi + t_raw_pi.T)
        np.fill_diagonal(t_pi, 0.0)
        sf_pi = (rng_pi.uniform(size=(25, 25)) > 0.7).astype(np.float32)
        sf_pi = np.maximum(sf_pi, sf_pi.T)
        np.fill_diagonal(sf_pi, 0.0)
        sm_raw_pi = (rng_pi.uniform(size=(25, 25)) > 0.75).astype(np.float32) * 0.7
        sm_pi = np.maximum(sm_raw_pi, sm_raw_pi.T)
        np.fill_diagonal(sm_pi, 0.0)
        rw_pi = rng_pi.dirichlet(np.ones(25)).astype(np.float64)
        perm_pi = rng_pi.permutation(25)

        o205_pi = _w205_predict_chem_pure(w205_s2_models[0], x_pi21, t_pi, sf_pi)
        o205p_pi = _w205_predict_chem_pure(w205_s2_models[0], x_pi21[perm_pi], t_pi[np.ix_(perm_pi, perm_pi)], sf_pi[np.ix_(perm_pi, perm_pi)])
        w205_perm_diff = float(np.max(np.abs(o205p_pi - o205_pi[perm_pi])))
        assert w205_perm_diff < 1e-12, f"W205 ChemAttn perm inv failed: {w205_perm_diff}"

        o206_s2_pi = _w206_predict_chem_pure(w206_s2_models[0], x_pi27, t_pi, sf_pi, sm_pi)
        o206_s2p_pi = _w206_predict_chem_pure(w206_s2_models[0], x_pi27[perm_pi], t_pi[np.ix_(perm_pi, perm_pi)], sf_pi[np.ix_(perm_pi, perm_pi)], sm_pi[np.ix_(perm_pi, perm_pi)])
        w206_s2_perm_diff = float(np.max(np.abs(o206_s2p_pi - o206_s2_pi[perm_pi])))
        assert w206_s2_perm_diff < 1e-12, f"W206 ChemAttnMurcko perm inv failed: {w206_s2_perm_diff}"

        d_kk = (x_pi27[:, None, :] - x_pi27[None, :, :]).reshape(625, 27)
        m_kk = (0.5 * (x_pi27[:, None, :] + x_pi27[None, :, :])).reshape(625, 27)
        r_kk = np.stack([t_pi, sf_pi, sm_pi], axis=-1).reshape(625, 3)
        odd_mat = _w206_predict_odd_pair(w206_s5_models[0], d_kk, m_kk, r_kk).reshape(25, 25)
        w206_s5_odd_diff = float(np.max(np.abs(odd_mat + odd_mat.T)))
        assert w206_s5_odd_diff < 1e-12, f"W206 OddGated odd sym failed: {w206_s5_odd_diff}"

        o206_s5_pi = _w206_score_odd_bt(w206_s5_models[0], x_pi27, t_pi, sf_pi, sm_pi, rw_pi)
        o206_s5p_pi = _w206_score_odd_bt(w206_s5_models[0], x_pi27[perm_pi], t_pi[np.ix_(perm_pi, perm_pi)], sf_pi[np.ix_(perm_pi, perm_pi)], sm_pi[np.ix_(perm_pi, perm_pi)], rw_pi[perm_pi])
        w206_s5_perm_diff = float(np.max(np.abs(o206_s5p_pi - o206_s5_pi[perm_pi])))
        assert w206_s5_perm_diff < 1e-12, f"W206 OddGated perm inv failed: {w206_s5_perm_diff}"

        aud["w205_perm_inv_diff"] = w205_perm_diff
        aud["w206_s2_perm_inv_diff"] = w206_s2_perm_diff
        aud["w206_s5_odd_sym_diff"] = w206_s5_odd_diff
        aud["w206_s5_perm_inv_diff"] = w206_s5_perm_diff

        with tempfile.TemporaryDirectory(prefix="w206_st_") as td:
            tdp = Path(td)
            st_neg_set = set(st_active) & neg_spec_mids
            kw_st = dict(
                df_orig=st_df, rows=st_rows, active_set=set(st_active), keep_n_map=st_keep_n,
                neg_set=st_neg_set, top25_wide=st_top25_wide, wide_all_map=wide_all_lookup, wide_smarts_flags=wide_is_smarts_map,
                gsf_scores=gsf_st_scores, sgx1_scores=sgx1_st_scores, sgx2_scores=sgx2_st_scores,
                iso_c2_scores=iso_c2_st, iso_s2_bi_scores=iso_s2_bi_st, iso_s3_bi_scores=iso_s3_bi_st,
                dr_scores=dr_st_scores, pb_o_scores=pb_orig_scores, pb_w_scores=pb_wide_scores,
                npx_o_scores=npx_orig_scores, npx_w_scores=npx_wide_scores,
                e160_ice_src=e160_ice_map, e160_gl_src=e160_gl_map,
                e160_v10_src=e160_v10_map, e160_v9_src=e160_v9_map, e160_cp_src=e160_cp_map, e160_v11_src=e160_v11_map,
                neon17_cos8_src=neon17_cos8_map,
                w205_s2_models=w205_s2_models, w205_s5_models=w205_s5_models,
                w206_s2_models=w206_s2_models, w206_s5_models=w206_s5_models,
                backup_path=None, lib_sh_cnt=0, ext_sh_cnt=0, t2_k2_cnt=0,
            )
            fwd_kw = dict(
                fiora_scores=fiora_st_scores, v12_o_raw_map=v12_orig_raw,
                v12_w_clip_map=v12_wide_clip_raw, v12_w_unclip_map=v12_wide_unclip_raw,
                rrkm_o_scores=rrkm_orig_scores, rrkm_w_scores=rrkm_wide_scores,
                v10_o_scores=v10_orig_scores, v10_w_scores=v10_wide_scores,
                v9_o_scores=v9_orig_scores, v9_w_scores=v9_wide_scores,
                v7_o_scores=v7_orig_scores, v7_w_scores=v7_wide_scores,
                v14_cal_o_map=v14_cal_o, v14_cal_w_map=v14_cal_w,
                v14_raw_o_map=v14_raw_o, v14_raw_w_map=v14_raw_w,
                v14_c10_o_map=v14_c10_o, v14_c10_w_map=v14_c10_w,
                v18_cal_o_map=v18_cal_o, v18_cal_w_map=v18_cal_w,
                v18_raw_o_map=v18_raw_o, v18_raw_w_map=v18_raw_w,
            )
            st_a = _apply_w206_fusion(**kw_st, **fwd_kw, out_path=tdp / "w206a.csv", tag="selftest_w206a", policy_override="w206a_main")
            assert st_a["r2_t2_moved"] == 0 and st_a["r1_illegal_pos_ice"] == 0, st_a
            assert st_a["n_v14_used"] >= max(1, len(st_active) - 1) and st_a["n_w205_meta_used"] == len(st_active) and st_a["n_w206_meta_used"] == len(st_active), st_a
            if not dag_meta.get("v18_skipped_budget", False):
                assert st_a["n_v18_used"] >= max(1, len(st_active) - 1), st_a
            aud["selftest_w206a"] = st_a

            st_b = _apply_w206_fusion(**kw_st, **fwd_kw, out_path=tdp / "w206b.csv", tag="selftest_w206b", policy_override="w206b_hedge")
            assert st_b["r2_t2_moved"] == 0 and st_b["r1_illegal_pos_ice"] == 0 and st_b["r1_diff_formula_moved"] == 0, st_b
            aud["selftest_w206b"] = st_b

            st_c = _apply_w206_fusion(**kw_st, **fwd_kw, out_path=tdp / "w206c.csv", tag="selftest_w206c", policy_override="w206c_keep1")
            assert st_c["r1_moved"] == 0 and st_c["r2_t2_moved"] == 0, st_c
            aud["selftest_w206c"] = st_c

            full_ice_ov = {m: {s: 0.5 for s in c2_lookup_all[m]} for m in st_active}
            kw_ice = dict(kw_st)
            kw_ice["e160_ice_src"] = full_ice_ov
            kw_ice["neg_set"] = set()
            st_b_ice = _apply_w206_fusion(**kw_ice, **fwd_kw, out_path=tdp / "w206b_ice.csv", tag="selftest_w206b_pos_ice", policy_override="w206b_hedge")
            assert st_b_ice["r1_illegal_pos_ice"] == 0 and st_b_ice["r1_diff_formula_moved"] == 0, st_b_ice
            aud["selftest_w206b_pos_ice"] = st_b_ice

            st_nofwd = _apply_w206_fusion(
                **kw_st,
                fiora_scores={}, v12_o_raw_map={}, v12_w_clip_map={}, v12_w_unclip_map={},
                rrkm_o_scores={}, rrkm_w_scores={},
                v10_o_scores={}, v10_w_scores={}, v9_o_scores={}, v9_w_scores={}, v7_o_scores={}, v7_w_scores={},
                v14_cal_o_map={}, v14_cal_w_map={}, v14_raw_o_map={}, v14_raw_w_map={}, v14_c10_o_map={}, v14_c10_w_map={},
                v18_cal_o_map={}, v18_cal_w_map={}, v18_raw_o_map={}, v18_raw_w_map={},
                out_path=tdp / "sub_nofwd.csv", tag="selftest_nofwd", policy_override="w206c_keep1", disable_fwd=True,
            )
            assert st_nofwd["r1_moved"] == 0 and st_nofwd["admitted_cands"] == 0 and st_nofwd["reranked"] >= 1, st_nofwd
            aud["selftest_nofwd"] = st_nofwd

            t2_ext = {m: {"cos": 0.75, "tier": "t2"} for m in st_active}
            t2_rows, _, _, _, t2_act, t2_kn, t2_lsh, t2_esh, t2_cnt = _build_mol_inputs(st_df, {}, t2_ext, set())
            st_t2 = _apply_w206_fusion(
                df_orig=st_df, rows=t2_rows, active_set=set(t2_act), keep_n_map=t2_kn,
                neg_set=st_neg_set, top25_wide=st_top25_wide, wide_all_map=wide_all_lookup, wide_smarts_flags=wide_is_smarts_map,
                gsf_scores=gsf_st_scores, sgx1_scores=sgx1_st_scores, sgx2_scores=sgx2_st_scores,
                iso_c2_scores=iso_c2_st, iso_s2_bi_scores=iso_s2_bi_st, iso_s3_bi_scores=iso_s3_bi_st,
                dr_scores=dr_st_scores, pb_o_scores=pb_orig_scores, pb_w_scores=pb_wide_scores,
                npx_o_scores=npx_orig_scores, npx_w_scores=npx_wide_scores,
                e160_ice_src=e160_ice_map, e160_gl_src=e160_gl_map,
                e160_v10_src=e160_v10_map, e160_v9_src=e160_v9_map, e160_cp_src=e160_cp_map, e160_v11_src=e160_v11_map,
                neon17_cos8_src=neon17_cos8_map,
                w205_s2_models=w205_s2_models, w205_s5_models=w205_s5_models,
                w206_s2_models=w206_s2_models, w206_s5_models=w206_s5_models,
                **fwd_kw, out_path=tdp / "sub_t2.csv", backup_path=None, tag="selftest_t2_keep2",
                lib_sh_cnt=t2_lsh, ext_sh_cnt=t2_esh, t2_k2_cnt=t2_cnt, policy_override="w206a_main",
            )
            assert st_t2["r1_moved"] == 0 and st_t2["r2_t2_moved"] == 0 and st_t2["reranked"] >= 1, st_t2
            aud["selftest_t2_keep2"] = st_t2

            fwd_nov18 = dict(fwd_kw)
            fwd_nov18.update(v18_cal_o_map={}, v18_cal_w_map={}, v18_raw_o_map={}, v18_raw_w_map={})
            st_nov18 = _apply_w206_fusion(
                **kw_st, **fwd_nov18, out_path=tdp / "sub_nov18.csv", tag="selftest_nov18",
                policy_override="w206a_main", enable_v18=False,
            )
            assert st_nov18["n_v18_used"] == 0 and st_nov18["r2_t2_moved"] == 0 and st_nov18["n_w206_meta_used"] == len(st_active) and st_nov18["reranked"] >= 1, st_nov18
            aud["selftest_nov18"] = st_nov18

    Path("/kaggle/working/w206_audit.json").write_text(json.dumps(aud, indent=2) + "\n")
    print("[w206]", json.dumps(aud), flush=True)


if W206_ON:
    try:
        _run_w205_cell()
    except Exception as _exc:
        import traceback
        traceback.print_exc()
        if not globals().get("IS_RERUN"):
            raise
        print(f"[w206] failed in scoring rerun: Cosmorin 0.532 submission.csv kept ({_exc!r})", flush=True)
