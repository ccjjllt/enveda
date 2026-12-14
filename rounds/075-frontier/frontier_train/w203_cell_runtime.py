# ===== Wave-203: Clean ExtLib + 10/11-Fam (w202 8-Fam + 3-Ckpt V10 + V9-FwdFrag + 2-Ckpt V7-CrossPhys) =====
W203_ON = True
W203_POLICY = "w203b_10fam_rec_n2"  # "w203b_10fam_rec_n2", "w203a_11fam_log_n2", "w203c_11fam_log_strict", "w203e_10fam_v9_log_strict", or "w203d_10fam_rec_keep1"

# (extras_tuple, w_mode, tf, lam, r1_mode, slot_floor, wide_pw, wide_bpc)
W203_POLICY_SPECS = {
    "w203b_10fam_rec_n2": (("v10", "v7"), "prop", "rec", 2.00, "n_minus_2", 1, 0.55, 0.10),
    "w203a_11fam_log_n2": (("v10", "v9", "v7"), "add", "log201", 1.50, "n_minus_2", 1, 0.55, 0.10),
    "w203c_11fam_log_strict": (("v10", "v9", "v7"), "add", "log201", 1.50, "strict_b", 1, 0.55, 0.10),
    "w203e_10fam_v9_log_strict": (("v10", "v9"), "add", "log201", 1.50, "strict_b", 1, 0.55, 0.10),
    "w203d_10fam_rec_keep1": (("v10", "v7"), "prop", "rec", 2.00, "keep1", 2, 0.55, 0.10),
}

W203_R1_TAU = 0.15
W203_R1_MARGIN = 0.15
W203_LIB_SHIELD_TAU = 0.80

# Unnormalized Base Family Proportions (subset-normalized in add or 1/3:2/3 prop mode)
W203_BASE_WEIGHTS = {
    "gsf": 13.0,
    "sgx": 12.0,
    "iso": 12.0,
    "dreams": 13.0,
    "fiora": 16.0,
    "tims": 28.0,
    "v12": 28.0,
    "rrkm": 28.0,
    "v10": 28.0,
    "v9": 22.0,
    "v7": 16.0,
}

W203_W_PB = 0.06  # Additive PhysBreak-V1 SetTransformer prior (not counted in consensus voters)
W203_WIDE_CAP = 25
W203_WIDE_ICE_CAP = 12
W203_MAX_ADD = 8
W203_WIDE_CLIP_LO = -3.5
W203_WIDE_CLIP_HI = 4.0

W203_FIORA_FT_WEIGHT = 0.80  # 0.20 * FIORA-OS + 0.80 * w198a_ep4
W203_FIORA_TOL = 0.02

W203_JN3_CUTOFF_HOURS = 5.80
W203_DAG_CUTOFF_HOURS = 7.30
W203_TIMS_CUTOFF_HOURS = 8.20
W203_END_HOURS = 8.65
W203_V10_BS = 128
W203_V9_BS = 128
W203_V7_CHUNK_K = 32

W202_ISO_BS = 64
W202_SGX_BS = 16
W202_SGX_CHUNK = 45
W202_FIORA_BS = 64
W202_DREAMS_BS = 32
W202_DAG_BS = 96
W202_TIMS_CHUNK_MOLS = 120
W202_CHUNK_MOLS = 40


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


def _run_w203_cell():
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

    worker_py = Path("/tmp/w203_mp_worker.py")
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
    import w203_mp_worker

    w203_mp_worker = importlib.reload(w203_mp_worker)

    import torch
    import torch.nn.functional as F

    warnings.filterwarnings("ignore")
    t_cell0 = time.time()
    nb_t0 = globals().get("NB_T0")
    is_rerun = bool(globals().get("IS_RERUN"))
    if isinstance(nb_t0, (int, float)):
        left = W203_END_HOURS * 3600.0 - (time.time() - float(nb_t0))
        if left < 360.0:
            print(f"[w203] skipped: only {left:.1f}s budget left", flush=True)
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
    ice_ft_path = _find_one("ice_ft.py", "casmi26-timstof-iceberg")
    ft0_inten_path = _find_one("timsice_ft0twin_inten.pt", "casmi26-c-timsice-ft0twin-v1")
    ice_off_gen_path = _find_one("gen.pt", "casmi26-iceberg")
    fiora_root = fiora_zs_state.resolve().parent.parent

    dreams_ckpt_path = _find_one("dreamsfp_d3_full_s1.pt", "casmi26-dreamsfp-d3-full")
    dreams_mod_path = _find_one("dreams_model.py", "casmi26-dreamsfp-d3-full")
    fp_bits_path = _find_one("fp_bits.npy", "casmi26-fold-safe-fpnet")

    pb_bundle_path = _find_one("physbreak_v1_bundle.pt", "casmi26-physbreak-isomer-v1")
    pb_feat_path = _find_one("physbreak_features.py", "casmi26-physbreak-isomer-v1")
    pb_mod_path = _find_one("physbreak_model.py", "casmi26-physbreak-isomer-v1")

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

    assert len(np.load(fp_bits_path)) == 10226

    iso_mod = _w203_load_mod("w202_isorankx_model", str(iso_mod_path))
    sgx_mod = _w203_load_mod("w202_specgraphx_model", str(sgx_mod_path))
    gsf_mod = _w203_load_mod("w202_graphspecformer_model", str(gsf_mod_path))
    dreams_mod = _w203_load_mod("w202_dreams_model", str(dreams_mod_path))
    sys.modules.setdefault("train_physbreak", types.ModuleType("train_physbreak"))
    pb_feat_mod = _w203_load_mod("w202_physbreak_features", str(pb_feat_path))
    pb_net_mod = _w203_load_mod("w202_physbreak_model", str(pb_mod_path))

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
        print("[w203] WARNING: pc_wide_lists.json missing in rerun -> c2_only fallback", flush=True)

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
        f"[w203] active_main={len(main_active)} (lib_sh={main_lib_sh}, ext_sh={main_ext_sh}, t2_k2={main_t2_k2}), "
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
        with mp.get_context("spawn").Pool(4, initializer=w203_mp_worker.init_iso, initargs=(str(iso_mod_path),)) as pool:
            iso_feats = pool.map(w203_mp_worker.feat_iso, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        w203_mp_worker.init_iso(str(iso_mod_path))
        iso_feats = [w203_mp_worker.feat_iso(s) for s in all_uniq]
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
        with mp.get_context("spawn").Pool(4, initializer=w203_mp_worker.init_sgx, initargs=(str(sgx_mod_path),)) as pool:
            sgx_feats = pool.map(w203_mp_worker.feat_sgx, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        w203_mp_worker.init_sgx(str(sgx_mod_path))
        sgx_feats = [w203_mp_worker.feat_sgx(s) for s in all_uniq]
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
        with mp.get_context("spawn").Pool(4, initializer=w203_mp_worker.init_gsf, initargs=(str(gsf_mod_path),)) as pool:
            gsf_feats = pool.map(w203_mp_worker.feat_gsf, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        w203_mp_worker.init_gsf(str(gsf_mod_path))
        gsf_feats = [w203_mp_worker.feat_gsf(s) for s in all_uniq]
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
        with mp.get_context("spawn").Pool(4, initializer=w203_mp_worker.init_dr, initargs=(str(fp_bits_path),)) as pool:
            dr_fps = pool.map(w203_mp_worker.feat_dr, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        w203_mp_worker.init_dr(str(fp_bits_path))
        dr_fps = [w203_mp_worker.feat_dr(s) for s in all_uniq]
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

    # ---------------- Stage 6: Joint PhysBreak-V1 (`st_folds_cv` on orig25 + Top-25 wide) ----------------
    t_pb0 = time.time()
    c2_lookup_all = {m: main_c2_map[m] for m in main_active}
    top25_lookup_all = {m: [x[1] for x in main_top25_wide.get(m, [])] for m in main_active}
    if st_active is not None:
        for m in st_active:
            c2_lookup_all.setdefault(m, st_c2_map[m])
            top25_lookup_all.setdefault(m, [x[1] for x in st_top25_wide.get(m, [])])

    pb_target_mids = sorted({m for m in (list(main_active) + list(st_active or [])) if m in raw_specs})
    joint_pb_uniq = sorted({s for m in pb_target_mids for s in (c2_lookup_all[m] + top25_lookup_all[m])})
    if len(joint_pb_uniq) > 200:
        with mp.get_context("spawn").Pool(min(4, max(1, os.cpu_count() or 2)), initializer=w203_mp_worker.init_pb, initargs=(str(pb_feat_path),), maxtasksperchild=150) as pool:
            pb_cands_list = pool.map(w203_mp_worker.feat_pb, joint_pb_uniq, chunksize=128)
    elif len(joint_pb_uniq) > 0:
        w203_mp_worker.init_pb(str(pb_feat_path))
        pb_cands_list = [w203_mp_worker.feat_pb(s) for s in joint_pb_uniq]
    else:
        pb_cands_list = []
    pb_cache = dict(zip(joint_pb_uniq, pb_cands_list))
    del pb_cands_list

    pb_bundle = _w203_safe_torch_load(pb_bundle_path)
    st_states_cv = pb_bundle["st_folds_cv"]
    pb_in_dim = int(pb_bundle.get("in_dim", 64))
    pb_d_model = int(pb_bundle.get("d_model", 128))
    pb_n_layers = int(pb_bundle.get("n_layers", 3))
    pb_n_heads = int(pb_bundle.get("n_heads", 4))
    del pb_bundle
    gc.collect()

    pb_nets = []
    for sd in st_states_cv:
        net = pb_net_mod.PhysBreakSetTransformer(
            in_dim=pb_in_dim, d_model=pb_d_model, n_layers=pb_n_layers, n_heads=pb_n_heads, dropout=0.0
        ).to(device)
        net.load_state_dict(sd, strict=True)
        net.eval()
        pb_nets.append(net)

    pb_orig_scores, pb_wide_scores = {}, {}
    pb_st_fp32_diff = 0.0
    pb_wide_scored = 0
    if pb_target_mids:
        max_k_pb = max(len(c2_lookup_all[m]) + len(top25_lookup_all[m]) for m in pb_target_mids)
        X_pb = np.zeros((len(pb_target_mids), max_k_pb, pb_in_dim), dtype=np.float32)
        V_pb = np.zeros((len(pb_target_mids), max_k_pb), dtype=bool)
        for i, m in enumerate(pb_target_mids):
            c_all = c2_lookup_all[m] + top25_lookup_all[m]
            f_m, v_m = pb_feat_mod.extract_slate_phys_features(raw_specs[m], c_all, cand_cache=pb_cache, tims_ppm_offset=-1.5)
            X_pb[i, : len(c_all)] = f_m
            V_pb[i, : len(c_all)] = v_m

        sc_pb = np.zeros((len(pb_target_mids), max_k_pb), dtype=np.float64)
        with torch.inference_mode():
            k_chk = min(8, len(pb_target_mids))
            if k_chk >= 2:
                xt0 = torch.from_numpy(X_pb[:k_chk]).to(device)
                vt0 = torch.from_numpy(V_pb[:k_chk]).to(device)
                b0 = pb_nets[0](xt0, vt0).float().cpu().numpy()
                s0 = np.concatenate([pb_nets[0](xt0[j : j + 1], vt0[j : j + 1]).float().cpu().numpy() for j in range(k_chk)], axis=0)
                pb_st_fp32_diff = float(np.max(np.abs(b0 - s0)))
                assert pb_st_fp32_diff < 1e-4, f"PhysBreak ST fp32 diff: {pb_st_fp32_diff}"
                del xt0, vt0
            for st in range(0, len(pb_target_mids), 256):
                en = min(len(pb_target_mids), st + 256)
                xt_b = torch.from_numpy(X_pb[st:en]).to(device)
                vt_b = torch.from_numpy(V_pb[st:en]).to(device)
                for net in pb_nets:
                    sc_pb[st:en] += net(xt_b, vt_b).float().cpu().numpy() / len(pb_nets)
                del xt_b, vt_b
        for i, m in enumerate(pb_target_mids):
            n2 = len(c2_lookup_all[m])
            nw = len(top25_lookup_all[m])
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
    del pb_nets, st_states_cv
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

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

    _active_extras = set(W203_POLICY_SPECS[W203_POLICY][0])
    need_v10 = ("v10" in _active_extras) or (not is_rerun)
    need_v9 = ("v9" in _active_extras) or (not is_rerun)
    need_v7 = ("v7" in _active_extras) or (not is_rerun)

    jn3_target_mids = sorted({m for m in (list(main_active) + list(st_active or [])) if m in raw_specs})
    jn3_meta = {
        "models_done": [], "parity": {}, "timings_sec": {}, "skipped_budget": False,
        "need_v10": need_v10, "need_v9": need_v9, "need_v7": need_v7,
        "n_valid_recs": 0, "n_v10_scored": 0, "n_v9_scored": 0, "n_v7_scored": 0, "total_seconds": 0.0,
    }
    v10_orig_scores, v10_wide_scores = {}, {}
    v9_orig_scores, v9_wide_scores = {}, {}
    v7_orig_scores, v7_wide_scores = {}, {}

    if jn3_target_mids and (need_v10 or need_v9 or need_v7):
        _uh_jn = (time.time() - float(nb_t0)) / 3600.0 if isinstance(nb_t0, (int, float)) else 0.0
        _ls_jn = (W203_END_HOURS * 3600.0 - (time.time() - float(nb_t0))) if isinstance(nb_t0, (int, float)) else 99999.0
        if isinstance(nb_t0, (int, float)) and (_uh_jn >= W203_JN3_CUTOFF_HOURS or _ls_jn < 420.0):
            jn3_meta["skipped_budget"] = True
        else:
            jn3_uniq = sorted({s for m in jn3_target_mids for s in (c2_lookup_all[m] + top25_lookup_all[m])})
            if len(jn3_uniq) > 200:
                with mp.get_context("spawn").Pool(min(4, max(1, os.cpu_count() or 2)), initializer=w203_mp_worker.init_jn3, initargs=(v10_dir_s, need_v9, need_v7), maxtasksperchild=250) as pool:
                    jn3_list = pool.map(w203_mp_worker.feat_jn3, jn3_uniq, chunksize=48)
            elif len(jn3_uniq) > 0:
                w203_mp_worker.init_jn3(v10_dir_s, need_v9, need_v7)
                jn3_list = [w203_mp_worker.feat_jn3(s) for s in jn3_uniq]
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
                for wi, s in enumerate(top25_lookup_all[m]):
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
            if need_v10:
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
                    if isinstance(nb_t0, (int, float)) and ((time.time() - float(nb_t0)) / 3600.0 >= W203_JN3_CUTOFF_HOURS):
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
                    for st in range(0, len(v10_jobs), W203_V10_BS):
                        sl = v10_jobs[st : st + W203_V10_BS]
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
                v10_wide_scores = {m: [None] * len(top25_lookup_all[m]) for m in jn3_target_mids}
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
            if need_v9 and not jn3_meta["skipped_budget"]:
                _uh9 = (time.time() - float(nb_t0)) / 3600.0 if isinstance(nb_t0, (int, float)) else 0.0
                if isinstance(nb_t0, (int, float)) and _uh9 >= W203_JN3_CUTOFF_HOURS:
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
                    for st in range(0, len(v9_jobs), W203_V9_BS):
                        sl = v9_jobs[st : st + W203_V9_BS]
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
                    v9_wide_scores = {m: [None] * len(top25_lookup_all[m]) for m in jn3_target_mids}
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
            if need_v7 and not jn3_meta["skipped_budget"]:
                _uh7 = (time.time() - float(nb_t0)) / 3600.0 if isinstance(nb_t0, (int, float)) else 0.0
                if isinstance(nb_t0, (int, float)) and _uh7 >= W203_JN3_CUTOFF_HOURS:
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
                                    for kc0 in range(0, K, W203_V7_CHUNK_K):
                                        kc1 = min(K, kc0 + W203_V7_CHUNK_K)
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
                        c_w = top25_lookup_all[chk_m]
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
                        c_w = top25_lookup_all[m]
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

    # ---------------- Stage 7: Wide-Enabled GenFwdDAG-V12 (v12a/b/c) + NeuralRRKM-V1 (timscal) ----------------
    t_dag0 = time.time()
    v12_dir = str(v12_mod_path.resolve().parent)
    v10_dir = str(v10_kit_path.resolve().parent)
    for p in (v12_dir, v10_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import comb_frag_gnn_kit as cfgnn
    import v6_phys_kit as kit6
    import ms_gen_fwd_dag_v12 as v12mod
    import ms_neural_rrkm_v1 as rrkmod

    ck_max_f = 256
    for ck_p in (v12a_path, rrkm_path, v12_timsft_path, rrkm_timsft_path):
        ck_tmp = _w203_safe_torch_load(ck_p)
        ck_max_f = max(ck_max_f, int(ck_tmp.get("cfg", {}).get("max_frags") or 256))
        del ck_tmp

    dag_target_mids = sorted({m for m in (list(main_active) + list(st_active or [])) if m in raw_specs})
    dag_meta = {
        "timings_sec": {}, "parity": {}, "models_done": [], "skipped_budget": False,
        "n_valid_recs": 0, "n_wide_skipped_topo": 0, "n_wide_scored": 0, "total_seconds": 0.0,
    }
    v12_ckpt_orig = {}
    v12_ckpt_wide = {}
    rrkm_orig_scores = {}
    rrkm_wide_scores = {}

    if dag_target_mids:
        used_h0 = (time.time() - float(nb_t0)) / 3600.0 if isinstance(nb_t0, (int, float)) else 0.0
        left_s0 = (W203_END_HOURS * 3600.0 - (time.time() - float(nb_t0))) if isinstance(nb_t0, (int, float)) else 99999.0
        if isinstance(nb_t0, (int, float)) and (used_h0 >= W203_DAG_CUTOFF_HOURS or left_s0 < 300.0):
            dag_meta["skipped_budget"] = True
        else:
            joint_dag_uniq = sorted({s for m in dag_target_mids for s in (c2_lookup_all[m] + top25_lookup_all[m])})
            safe_dag_smis = []
            for s in joint_dag_uniq:
                ok_d, _ = _w203_is_dag_safe(s, dag_topo_cache)
                if ok_d:
                    safe_dag_smis.append(s)
                else:
                    dag_meta["n_wide_skipped_topo"] += 1

            if len(safe_dag_smis) > 200:
                with mp.get_context("spawn").Pool(2, initializer=w203_mp_worker.init_dag, initargs=(str(cfgnn_path), v10_dir, ck_max_f), maxtasksperchild=100) as pool:
                    dag_recs_list = pool.map(w203_mp_worker.feat_dag, safe_dag_smis, chunksize=32)
            elif len(safe_dag_smis) > 0:
                w203_mp_worker.init_dag(str(cfgnn_path), v10_dir, ck_max_f)
                dag_recs_list = [w203_mp_worker.feat_dag(s) for s in safe_dag_smis]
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
                    dag_mol_specs[mid].append({
                        "mzs": sp["mzs"], "ints": sp["intensities"],
                        "prec": float(sp["precursor_mz"]), "add": add, "add_id": int(kit6.adduct_to_index(add)),
                        "pol": int(pol), "ce_ev": ce_ev, "ce_known": ce_k, "ce_step": ce_s, "ce_span": ce_sp,
                        "is_inst_t": 1.0 if "tims" in sp["instrument_type"].lower() else 0.0,
                    })

            flat_rows = []
            for mid in dag_target_mids:
                for c_idx, smi in enumerate(c2_lookup_all[mid]):
                    flat_rows.append((mid, False, c_idx, smi))
                for w_idx, smi in enumerate(top25_lookup_all[mid]):
                    flat_rows.append((mid, True, w_idx, smi))

            valid_smis = sorted(dag_recs.keys())
            smi2u = {s: i for i, s in enumerate(valid_smis)}
            pair_jobs = []
            row_spec_cnt = np.zeros(len(flat_rows), dtype=np.int32)
            for row_i, (mid, _, _, smi) in enumerate(flat_rows):
                u = smi2u.get(smi)
                if u is None:
                    continue
                sps = dag_mol_specs[mid]
                row_spec_cnt[row_i] = len(sps)
                for sp in sps:
                    pair_jobs.append((row_i, u, sp))

            rrkm_orig_sum = {m: np.zeros(len(c2_lookup_all[m]), dtype=np.float64) for m in dag_target_mids}
            rrkm_orig_cnt = {m: np.zeros(len(c2_lookup_all[m]), dtype=np.int32) for m in dag_target_mids}
            rrkm_wide_sum = {m: np.zeros(len(top25_lookup_all[m]), dtype=np.float64) for m in dag_target_mids}
            rrkm_wide_cnt = {m: np.zeros(len(top25_lookup_all[m]), dtype=np.int32) for m in dag_target_mids}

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
                    left_s = W203_END_HOURS * 3600.0 - (time.time() - float(nb_t0))
                    if used_h >= W203_DAG_CUTOFF_HOURS or left_s < 240.0:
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
                max_f_ckpt = int(cfg.get("max_frags", 256))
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
                        H_b[bi, :na] = hc.float().to(device)
                        av_b[bi, :na] = avc.to(device)
                        gm_b[bi] = gmc.float().to(device)
                        adj_b[bi, :na, :na] = adjc.float().to(device)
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
                    if k_p >= 2:
                        p_batch, _, _, _ = _run_dag_jobs(active_jobs[:k_p])
                        p_sing = [_run_dag_jobs([j])[0][0] for j in active_jobs[:k_p]]
                        p_sing_arr = np.stack([np.pad(x, ((0, p_batch.shape[1] - x.shape[0]), (0, 0))) for x in p_sing], axis=0)
                        p_diff = float(np.max(np.abs(p_batch[:, : p_sing_arr.shape[1]] - p_sing_arr)))
                    else:
                        p_diff = 0.0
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
                    wide_map_d = {m: [None] * len(top25_lookup_all[m]) for m in dag_target_mids}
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
                    for wi in range(len(top25_lookup_all[m]))
                ]
                for m in dag_target_mids
            }
            dag_recs.clear()
            gc.collect()

    dag_meta["n_wide_scored"] = sum(
        1 for m in dag_target_mids
        for v in (rrkm_wide_scores.get(m) or (v12_ckpt_wide.get("v12a", {}).get(m, [])))
        if v is not None
    )
    dag_meta["total_seconds"] = round(time.time() - t_dag0, 2)

    # Precompute V12 raw combined z-scores on orig25 and z-against-orig25 on wide25 (exact log201 vs rec clipped paths)
    v12_orig_raw = {}
    v12_wide_raw = {}
    v12_wide_clip_raw = {}
    for m in dag_target_mids:
        n2 = len(c2_lookup_all[m])
        nw = len(top25_lookup_all[m])
        zo_parts, zw_parts, zwc_parts = [], [], []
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
                            zw_parts.append(zw)
                            zwc_parts.append(np.clip(zw, W203_WIDE_CLIP_LO, W203_WIDE_CLIP_HI))
        if zo_parts:
            v12_orig_raw[m] = np.mean(zo_parts, axis=0).tolist()
        if nw > 0 and zw_parts:
            for src_parts, dst_map in ((zw_parts, v12_wide_raw), (zwc_parts, v12_wide_clip_raw)):
                mat_w = np.stack(src_parts, axis=0)
                w_out = []
                for j in range(nw):
                    col_vals = mat_w[:, j]
                    fin = col_vals[np.isfinite(col_vals)]
                    w_out.append(float(np.mean(fin)) if len(fin) > 0 else None)
                dst_map[m] = w_out

    # ---------------- Stage 8: Dual-Polarity Chunked timsTOF-ICEBERG (tims_ft3 POS + ft0twin NEG) ----------------
    def _rank_top12_wide_ice(mid: str, w25_list: list[str], gsf_m, sgx1_m, sgx2_m, i2_m, i3_m, dr_m, fiora_m, pb_o_m, pb_w_m, rr_o_m, rr_w_m):
        safe_pos = [wi for wi, s in enumerate(w25_list) if _w203_is_dag_safe(s, dag_topo_cache)[0]]
        if len(safe_pos) <= W203_WIDE_ICE_CAP:
            return [(wi, w25_list[wi]) for wi in safe_pos]

        # Pre-ICEBERG multi-family ranking over Top-25 wide using z_against orig25
        c2_smis = c2_lookup_all[mid]
        n2 = len(c2_smis)
        nw = len(w25_list)
        w25_orig_ix = [x[0] for x in (main_top25_wide.get(mid) or st_top25_wide.get(mid) or [])]

        def _gather_w(res_map):
            if mid not in res_map or len(w25_orig_ix) != nw:
                return [], [None] * nw
            c_l, w_all = res_map[mid]
            return c_l, [w_all[ix] if ix < len(w_all) else None for ix in w25_orig_ix]

        zw_gs, gs_ok = _z_against_c2(*_gather_w(gsf_m))
        zw_s1, s1_ok = _z_against_c2(*_gather_w(sgx1_m))
        zw_s2, s2_ok = _z_against_c2(*_gather_w(sgx2_m))
        zw_sg = 0.5 * (zw_s1 + zw_s2) if (s1_ok and s2_ok) else (zw_s1 if s1_ok else zw_s2)
        sg_ok = s1_ok or s2_ok
        zw_i2, i2_ok = _z_against_c2(*_gather_w(i2_m))
        zw_i3, i3_ok = _z_against_c2(*_gather_w(i3_m))
        zw_ib = 0.5 * (zw_i2 + zw_i3) if (i2_ok and i3_ok) else (zw_i2 if i2_ok else zw_i3)
        ib_ok = i2_ok or i3_ok
        zw_dr, dr_ok = _z_against_c2(*_gather_w(dr_m))
        zw_pb, pb_ok = _z_against_c2(pb_o_m.get(mid, []), pb_w_m.get(mid, [None] * nw))

        fi_c2, fi_w = fiora_m.get(mid, ([], [None] * nw))
        ew_fi, fi_ok = _emp_logrank_z(fi_c2, fi_w if len(fi_w) == nw else [None] * nw)
        ew_v12, v12_ok = _emp_logrank_z(v12_orig_raw.get(mid, []), v12_wide_raw.get(mid, [None] * nw))
        ew_rr, rr_ok = _emp_logrank_z(rr_o_m.get(mid, []), rr_w_m.get(mid, [None] * nw))
        ew_v10, v10_ok = _emp_logrank_z(v10_orig_scores.get(mid, []), v10_wide_scores.get(mid, [None] * nw))

        scores_wi = {}
        for wi in safe_pos:
            parts = []
            for arr_v, ok_f, wt in [
                (zw_gs, gs_ok, 0.14), (zw_sg, sg_ok, 0.14), (zw_ib, ib_ok, 0.12), (zw_dr, dr_ok, 0.14),
                (ew_fi, fi_ok, 0.10), (ew_v12, v12_ok, 0.15), (ew_rr, rr_ok, 0.15), (ew_v10, v10_ok, 0.18), (zw_pb, pb_ok, 0.06),
            ]:
                if ok_f and wi < len(arr_v) and np.isfinite(arr_v[wi]):
                    parts.append((wt, float(np.clip(arr_v[wi], -3.5, 4.0))))
            scores_wi[wi] = (sum(wt * v for wt, v in parts) / sum(wt for wt, _ in parts)) if parts else -float(wi)
        safe_pos.sort(key=lambda wi: (-scores_wi[wi], wi))
        return [(wi, w25_list[wi]) for wi in safe_pos[:W203_WIDE_ICE_CAP]]

    # Build top12 wide ICEBERG candidates per active molecule (combining main + selftest)
    combined_gsf = {**gsf_st_scores, **gsf_main_scores}
    combined_sgx1 = {**sgx1_st_scores, **sgx1_main_scores}
    combined_sgx2 = {**sgx2_st_scores, **sgx2_main_scores}
    combined_i2_bi = {**iso_s2_bi_st, **iso_s2_bi_main}
    combined_i3_bi = {**iso_s3_bi_st, **iso_s3_bi_main}
    combined_dr = {**dr_st_scores, **dr_main_scores}
    combined_fiora = {**fiora_st_scores, **fiora_main_scores}

    all_active_mids = sorted(set(main_active) | set(st_active or []))
    top12_ice_map = {}
    for m in all_active_mids:
        w25 = top25_lookup_all.get(m, [])
        if w25:
            pairs = _rank_top12_wide_ice(
                m, w25, combined_gsf, combined_sgx1, combined_sgx2, combined_i2_bi, combined_i3_bi,
                combined_dr, combined_fiora, pb_orig_scores, pb_wide_scores, rrkm_orig_scores, rrkm_wide_scores,
            )
            if pairs:
                top12_ice_map[m] = pairs

    # Prepare isolated wheels ONCE for all ICEBERG chunk subprocesses
    tims_root = ice_ft_path.resolve().parent.parent.parent
    ice_main_dir = tims_root / "ice_tree/main"
    ice_kag_dir = tims_root / "ice_tree/kag"
    ice_sota_dir = tims_root / "ice_tree/sota"
    our_dir = Path("/tmp/w202_ice_our")
    fb_dir = Path("/tmp/w202_ice_fb")
    our_dir.mkdir(parents=True, exist_ok=True)
    fb_dir.mkdir(parents=True, exist_ok=True)
    if not (our_dir / ".ok").is_file():
        all_whls = sorted(tims_root.glob("*.whl"))
        main_prefixes = ("einops", "lightning_utilities", "pytorch_lightning", "torchmetrics", "torch_geometric")
        our_whls = [str(w) for w in all_whls if w.name.startswith(main_prefixes)]
        fb_whls = [str(w) for w in all_whls if (not w.name.startswith(main_prefixes)) and (not w.name.startswith("rdkit"))]
        if our_whls:
            r_o = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(our_dir), *our_whls], capture_output=True, text=True)
            assert r_o.returncode == 0, f"tims OUR wheel install failed: {r_o.stderr[-400:]}"
        if fb_whls:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(fb_dir), *fb_whls], capture_output=True, text=True)
        (our_dir / ".ok").write_text("ok\n")

    def _run_tims_chunked(mode_tag: str, polarity: str, target_cands_by_mid: dict[str, list[tuple[int, str]]], gen_ckpt: Path, inten_ckpt: Path):
        t_tm0 = time.time()
        meta = {"ok": False, "polarity": polarity, "chunks_done": 0, "chunks_total": 0, "skipped_budget": False, "n_cands": 0, "n_pred": 0, "seconds": 0.0, "error": None}
        if not target_cands_by_mid:
            meta["ok"] = True
            return {}, meta
        mids_list = sorted(target_cands_by_mid.keys())
        chunks = [mids_list[i : i + W202_TIMS_CHUNK_MOLS] for i in range(0, len(mids_list), W202_TIMS_CHUNK_MOLS)]
        meta["chunks_total"] = len(chunks)
        scores_out = {}

        for ci, m_chunk in enumerate(chunks):
            if isinstance(nb_t0, (int, float)):
                used_h = (time.time() - float(nb_t0)) / 3600.0
                left_s = W203_END_HOURS * 3600.0 - (time.time() - float(nb_t0))
                if used_h >= W203_TIMS_CUTOFF_HOURS or left_s < 300.0:
                    meta["skipped_budget"] = True
                    meta["error"] = f"budget_guard(used_h={used_h:.2f}, left_s={left_s:.0f}, chunk={ci}/{len(chunks)})"
                    break
                sub_timeout = int(max(300.0, min(1800.0, left_s - 180.0)))
            else:
                sub_timeout = 1800

            wd = Path(f"/tmp/w202_wd_{mode_tag}_c{ci}")
            shutil.rmtree(wd, ignore_errors=True)
            wd.mkdir(parents=True, exist_ok=True)
            in_p = wd / "tims_in.parquet"
            out_p = wd / "tims_out.parquet"
            sub_py = wd / "run_sub.py"

            rows_in = [(m, int(pos), smi) for m in m_chunk for pos, smi in target_cands_by_mid[m]]
            meta["n_cands"] += len(rows_in)
            pd.DataFrame(rows_in, columns=["molecule_id", "cand_pos", "smiles"]).to_parquet(in_p, index=False)

            sub_py.write_text(
                "\n".join([
                    "import os, sys, pathlib",
                    f"if {str(fb_dir)!r} not in sys.path: sys.path.append({str(fb_dir)!r})",
                    f"if {str(our_dir)!r} not in sys.path: sys.path.insert(0, {str(our_dir)!r})",
                    "import numpy as np, polars as pl, pyarrow as pa, pyarrow.parquet as pq, torch",
                    f"TEST = {str(test_parquet_path)!r}",
                    f"POL = {polarity!r}",
                    f"MSET = set({m_chunk!r})",
                    f"IN_P = {str(in_p)!r}",
                    f"OUT_P = {str(out_p)!r}",
                    f"MAIN = {str(ice_main_dir)!r}",
                    f"K_ = {str(ice_kag_dir)!r}",
                    f"SOTA = {str(ice_sota_dir)!r}",
                    f"GEN_CK = {str(gen_ckpt)!r}",
                    f"INT_CK = {str(inten_ckpt)!r}",
                    f"WD = {str(wd)!r}",
                    "os.makedirs(WD + '/spec', exist_ok=True)",
                    "t_all = pq.read_table(TEST)",
                    "mids_c = [str(x) for x in t_all.column('molecule_id').to_pylist()]",
                    "adds_c = [str(x).strip() for x in t_all.column('adduct').to_pylist()]",
                    "mask = [m in MSET and (a.endswith('+') if POL == 'pos' else a.endswith('-')) for m, a in zip(mids_c, adds_c)]",
                    "t = t_all.filter(pa.array(mask))",
                    "del t_all",
                    "if t.num_rows == 0:",
                    "    pl.DataFrame({'molecule_id': [], 'cand_pos': [], 'smiles': [], 'tims_ice': [], 'tims_ice_e': []}, schema={'molecule_id': pl.Utf8, 'cand_pos': pl.Int64, 'smiles': pl.Utf8, 'tims_ice': pl.Float64, 'tims_ice_e': pl.Float64}).write_parquet(OUT_P)",
                    "    sys.exit(0)",
                    "src = open(os.path.join(MAIN, 'prep_spectra.py')).read()",
                    "ns = {'np': np, 'K': 64}",
                    "exec(src[src.index('def topk'):src.index('metas, Ms, Is')], ns)",
                    "topk = ns['topk']",
                    "prec = t.column('precursor_mz').combine_chunks().to_numpy().astype(np.float32)",
                    "Mt, It = topk(t.column('ms2_mzs').combine_chunks(), t.column('ms2_normalized_intensities').combine_chunks(), prec)",
                    "np.save(WD + '/spec/mz.npy', Mt); np.save(WD + '/spec/it.npy', It)",
                    "df_te = pl.from_arrow(t.select([c for c in t.schema.names if not c.startswith('ms2')]))",
                    "if 'collision_energy_orig' not in df_te.columns:",
                    "    if 'collision_energy_ev' in df_te.columns:",
                    "        ce_strs = [((','.join(f'{float(v):g}' for v in xs if v is not None) if isinstance(xs, (list, tuple)) else (f'{float(xs):g}' if xs is not None and xs == xs else '40')) or '40') for xs in df_te['collision_energy_ev'].to_list()]",
                    "    else:",
                    "        ce_strs = ['40'] * df_te.height",
                    "    df_te = df_te.with_columns(pl.Series('collision_energy_orig', ce_strs, dtype=pl.Utf8))",
                    "mt = df_te.with_row_index('sid').with_columns(pl.Series('npk', (Mt > 0).sum(1)))",
                    "mt.select('sid', 'instrument_type').write_parquet(WD + '/spec/meta.parquet')",
                    "SH = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M-H2O-H]-': -19.017841, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+C2H4O2-H]-': 59.013851, '[M+CH3COO]-': 59.013851, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M+Cl]-': 34.969402, '[M]+': -0.000549, '[M-H2O+H]+': -17.003289}",
                    "q = mt.filter((pl.col('npk') > 0) & pl.col('adduct').is_in(list(SH))).with_columns((pl.col('molecule_id').cast(pl.Utf8) + '@' + pl.col('adduct')).alias('qmol'), (pl.col('precursor_mz') - pl.col('adduct').replace_strict(SH)).alias('_m'))",
                    "q.select('sid', 'qmol', 'adduct', 'collision_energy_orig').write_parquet(WD + '/work_queries.parquet')",
                    "mm = q.group_by('molecule_id').agg(pl.col('_m').median().alias('m')).rename({'molecule_id': 'mol'}).sort('mol')",
                    "cand_df = pl.read_parquet(IN_P).with_columns(pl.col('molecule_id').cast(pl.Utf8))",
                    "has = cand_df.join(mm.select('mol').with_row_index('mi').with_columns(pl.col('mi').cast(pl.Int64)), left_on='molecule_id', right_on='mol', how='inner')",
                    "if has.height == 0:",
                    "    pl.DataFrame({'molecule_id': [], 'cand_pos': [], 'smiles': [], 'tims_ice': [], 'tims_ice_e': []}, schema={'molecule_id': pl.Utf8, 'cand_pos': pl.Int64, 'smiles': pl.Utf8, 'tims_ice': pl.Float64, 'tims_ice_e': pl.Float64}).write_parquet(OUT_P)",
                    "    sys.exit(0)",
                    "sys.path.insert(0, K_); import ice_shim",
                    "sys.path.insert(0, SOTA + '/vendor_dgl2'); sys.path.insert(0, SOTA + '/ms-pred/src')",
                    "torch.serialization.add_safe_globals([pathlib.PosixPath, (pathlib.PosixPath, 'pathlib.PosixPath')])",
                    "from rdkit import Chem as _Chem, RDLogger as _RDL; _RDL.DisableLog('rdApp.*')",
                    "from ms_pred.iceberg.joint_model import JointModel",
                    "from ms_pred.iceberg import gen_model as _gm, inten_model as _im",
                    "from ms_pred.magma import fragmentation",
                    "import ms_pred.common as mcommon, ice_ft",
                    "EL = set(mcommon.VALID_ELEMENTS)",
                    "def _canon(smi):",
                    "    try:",
                    "        mo = _Chem.MolFromSmiles(smi)",
                    "        if mo is None or not {a.GetSymbol() for a in mo.GetAtoms()} <= EL: return None",
                    "        x = mcommon.smiles_from_inchi(mcommon.inchi_from_smiles(mcommon.rm_stereo(smi)))",
                    "        fragmentation.FragmentEngine(x, mol_str_canonicalized=True); return x",
                    "    except Exception: return None",
                    "cache = {s: _canon(s) for s in has['smiles'].unique().to_list()}",
                    "os.chdir(WD)",
                    "dev = 'cuda' if torch.cuda.is_available() else 'cpu'",
                    "def _load_jm(gp, ip):",
                    "    try:",
                    "        return JointModel.from_checkpoints(gp, ip)",
                    "    except Exception:",
                    "        gc_ = torch.load(gp, map_location='cpu', weights_only=False)",
                    "        ic_ = torch.load(ip, map_location='cpu', weights_only=False)",
                    "        gm = _gm.FragGNN(**gc_['hyper_parameters']); gm.load_state_dict(gc_['state_dict'], strict=True)",
                    "        im = _im.IntenGNN(**ic_['hyper_parameters']); im.load_state_dict(ic_['state_dict'], strict=True)",
                    "        return JointModel(gm, im)",
                    "IM = _load_jm(GEN_CK, INT_CK).to(dev)",
                    "IM.eval()",
                    "ice, npred, ext = ice_ft.score(has.select(['mi', 'smiles']), mm, IM, lambda s: cache.get(s), lambda a: a in mcommon.ion2onehot_pos, dev=dev)",
                    "ext_d = ext if isinstance(ext, dict) else {}",
                    "ice_e = ext_d.get('ice_e', np.full(len(ice), np.nan, dtype=np.float64))",
                    "out = has.select(['molecule_id', 'cand_pos', 'smiles']).with_columns([pl.Series('tims_ice', np.asarray(ice, dtype=np.float64)), pl.Series('tims_ice_e', np.asarray(ice_e, dtype=np.float64))])",
                    "out.write_parquet(OUT_P)",
                    "print(f'w202_ice[{os.path.basename(WD)}]: rows={out.height} npred={npred}', flush=True)",
                ]),
                encoding="utf-8",
            )
            try:
                proc = subprocess.run([sys.executable, str(sub_py)], capture_output=True, text=True, timeout=sub_timeout)
                if proc.returncode != 0 or not out_p.is_file():
                    meta["error"] = f"chunk={ci} rc={proc.returncode} tail={(proc.stdout + proc.stderr)[-400:]}"
                    print(f"[w202_ice] {mode_tag} error: {meta['error']}", flush=True)
                    break
                tdf = pd.read_parquet(out_p)
                for m in m_chunk:
                    scores_out.setdefault(m, {})
                for r in tdf.itertuples(index=False):
                    vc = float(r.tims_ice) if r.tims_ice is not None and np.isfinite(float(r.tims_ice)) else np.nan
                    ve = float(r.tims_ice_e) if r.tims_ice_e is not None and np.isfinite(float(r.tims_ice_e)) else np.nan
                    if np.isfinite(vc) and np.isfinite(ve):
                        v = 0.5 * (vc + ve)
                    elif np.isfinite(vc):
                        v = vc
                    elif np.isfinite(ve):
                        v = ve
                    else:
                        v = None
                    scores_out.setdefault(str(r.molecule_id), {})[int(r.cand_pos)] = v
                    if v is not None:
                        meta["n_pred"] += 1
                meta["chunks_done"] += 1
            except Exception as exc:
                meta["error"] = f"chunk={ci} exc={exc!r}"
                print(f"[w202_ice] {mode_tag} exc: {meta['error']}", flush=True)
                break
            finally:
                shutil.rmtree(wd, ignore_errors=True)
                gc.collect()

        if meta["chunks_done"] == meta["chunks_total"]:
            meta["ok"] = True
        meta["seconds"] = round(time.time() - t_tm0, 2)
        return scores_out, meta

    pos_orig_map = {m: list(enumerate(c2_lookup_all[m])) for m in all_active_mids if m in pos_spec_mids and len(c2_lookup_all[m]) >= 3}
    neg_orig_map = {m: list(enumerate(c2_lookup_all[m])) for m in all_active_mids if m in neg_spec_mids and len(c2_lookup_all[m]) >= 3}
    pos_wide_map = {m: top12_ice_map[m] for m in sorted(top12_ice_map) if m in pos_spec_mids}
    neg_wide_map = {m: top12_ice_map[m] for m in sorted(top12_ice_map) if m in neg_spec_mids}

    ft3_gen_ck = ice_sota_dir / "ice_ckpt/msg_all/gen/best.ckpt"
    ft3_int_ck = ice_sota_dir / "ice_ckpt/tims_ft3/best.ckpt"

    tims_pos_orig_scores, tims_pos_orig_meta = _run_tims_chunked("pos_orig", "pos", pos_orig_map, ft3_gen_ck, ft3_int_ck)
    tims_neg_ft3_orig_scores, tims_neg_ft3_orig_meta = _run_tims_chunked("neg_ft3_orig", "neg", neg_orig_map, ft3_gen_ck, ft3_int_ck)
    tims_neg_ft0_orig_scores, tims_neg_ft0_orig_meta = _run_tims_chunked("neg_ft0_orig", "neg", neg_orig_map, ice_off_gen_path, ft0_inten_path)
    tims_pos_wide_scores, tims_pos_wide_meta = _run_tims_chunked("pos_wide", "pos", pos_wide_map, ft3_gen_ck, ft3_int_ck)
    tims_neg_ft3_wide_scores, tims_neg_ft3_wide_meta = _run_tims_chunked("neg_ft3_wide", "neg", neg_wide_map, ft3_gen_ck, ft3_int_ck)
    tims_neg_ft0_wide_scores, tims_neg_ft0_wide_meta = _run_tims_chunked("neg_ft0_wide", "neg", neg_wide_map, ice_off_gen_path, ft0_inten_path)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # ---------------- Stage 9: Wave-203 10/11-Fam Recrank/Log201 Fusion & Full Self-Tests ----------------
    def _shape_rank_z_pair(orig_raw, wide_raw, tf: str):
        if tf == "log201":
            zo, no = _logrank_z(orig_raw)
            ook = (no >= 2) and (float(np.std(zo)) > 1e-8)
            if wide_raw is None:
                return zo, ook, np.zeros(0, dtype=np.float64), False
            ew, eok = _emp_logrank_z(orig_raw, wide_raw)
            return zo, ook, ew, eok

        rv = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in orig_raw], dtype=np.float64)
        ok_o = np.isfinite(rv)
        n_ok = int(ok_o.sum())
        if n_ok < 2:
            nw = 0 if wide_raw is None else len(wide_raw)
            return np.zeros(len(rv), dtype=np.float64), False, np.full(nw, np.nan, dtype=np.float64), False
        rv_ok = rv[ok_o]
        gt_o = (rv_ok[None, :] > rv_ok[:, None]).sum(axis=1)
        eq_o = (rv_ok[None, :] == rv_ok[:, None]).sum(axis=1)
        k_o = np.clip(0.5 + gt_o + 0.5 * eq_o, 1.0, float(n_ok))
        t_o = 1.0 / k_o
        mu = float(np.mean(t_o))
        sd = float(np.std(t_o))
        if sd <= 1e-8:
            nw = 0 if wide_raw is None else len(wide_raw)
            return np.zeros(len(rv), dtype=np.float64), False, np.full(nw, np.nan, dtype=np.float64), False
        zo = np.zeros(len(rv), dtype=np.float64)
        zo[ok_o] = (t_o - mu) / sd
        if wide_raw is None or len(wide_raw) == 0:
            return zo, True, np.zeros(0, dtype=np.float64), False
        wv = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in wide_raw], dtype=np.float64)
        zw = np.full(len(wv), np.nan, dtype=np.float64)
        ok_w = np.isfinite(wv)
        if np.any(ok_w):
            wvf = wv[ok_w]
            gt_w = (rv_ok[None, :] > wvf[:, None]).sum(axis=1)
            eq_w = (rv_ok[None, :] == wvf[:, None]).sum(axis=1)
            k_w = np.clip(0.5 + gt_w + 0.5 * eq_w, 1.0, float(n_ok))
            zw[ok_w] = np.clip(((1.0 / k_w) - mu) / sd, W203_WIDE_CLIP_LO, W203_WIDE_CLIP_HI)
        return zo, True, zw, True

    def _resolve_weights(extras: tuple[str, ...], w_mode: str) -> dict[str, float]:
        inv_keys = ("gsf", "sgx", "iso", "dreams")
        fwd_keys = ("fiora", "tims", "v12", "rrkm") + tuple(extras)
        if w_mode == "add":
            tot = sum(W203_BASE_WEIGHTS[k] for k in inv_keys + fwd_keys)
            return {k: W203_BASE_WEIGHTS[k] / tot for k in inv_keys + fwd_keys}
        if w_mode == "prop":
            inv_s = sum(W203_BASE_WEIGHTS[k] for k in inv_keys)
            fwd_s = sum(W203_BASE_WEIGHTS[k] for k in fwd_keys)
            out = {k: (1.0 / 3.0) * (W203_BASE_WEIGHTS[k] / inv_s) for k in inv_keys}
            for k in fwd_keys:
                out[k] = (2.0 / 3.0) * (W203_BASE_WEIGHTS[k] / fwd_s)
            return out
        raise ValueError(w_mode)

    INV_FAMS = {"gsf", "sgx", "iso", "dreams"}
    ALL_FWD_FAMS = {"fiora", "tims", "v12", "rrkm", "v10", "v9", "v7"}

    def _apply_w203_fusion(
        df_orig: pd.DataFrame,
        rows,
        active_set: set,
        keep_n_map: dict,
        top25_wide: dict,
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
        tims_p_orig: dict,
        tims_n3_orig: dict,
        tims_n0_orig: dict,
        tims_p_wide: dict,
        tims_n3_wide: dict,
        tims_n0_wide: dict,
        v12_o_raw_map: dict,
        v12_w_raw_map: dict,
        v12_w_clip_map: dict,
        rrkm_o_scores: dict,
        rrkm_w_scores: dict,
        v10_o_scores: dict,
        v10_w_scores: dict,
        v9_o_scores: dict,
        v9_w_scores: dict,
        v7_o_scores: dict,
        v7_w_scores: dict,
        out_path: Path,
        backup_path: Path | None,
        tag: str,
        lib_sh_cnt: int,
        ext_sh_cnt: int,
        t2_k2_cnt: int,
        policy_override: str | None = None,
    ) -> dict:
        pol_name = policy_override if policy_override is not None else W203_POLICY
        extras, w_mode, tf, lam, r1_mode, slot_floor, wide_pw, wide_bpc = W203_POLICY_SPECS[pol_name]
        w_map = _resolve_weights(extras, w_mode)
        active_fwd = {"fiora", "tims", "v12", "rrkm"} | set(extras)

        new_preds = []
        n_reranked = n_r1_moved = n_wide_r1_moved = n_r2_t2_moved = n_top5_changed_by_wide = n_adm_mols = n_adm_cands = 0
        n_tims_used = n_tims_neg_used = n_v12_used = n_rrkm_used = n_pb_used = n_wide_ice_used = 0
        n_v10_used = n_v9_used = n_v7_used = 0

        for mid, cands, sep, raw_s in rows:
            top25 = cands[:25]
            n2 = len(top25)
            if mid not in active_set or n2 < 3:
                new_preds.append(raw_s)
                continue

            # 4 Inverse families on orig25
            z_gs, n_gs = _zscore(gsf_scores.get(mid, ([], []))[0])
            z_s1, n_s1 = _zscore(sgx1_scores.get(mid, ([], []))[0])
            z_s2, n_s2 = _zscore(sgx2_scores.get(mid, ([], []))[0])
            z_is, n_is = _zscore(iso_c2_scores.get(mid, []))
            z_dr, n_dr = _zscore(dr_scores.get(mid, ([], []))[0])

            gok = (n_gs >= 2) and (len(z_gs) == n2) and (float(np.std(z_gs)) > 1e-8)
            s1ok = (n_s1 >= 2) and (len(z_s1) == n2) and (float(np.std(z_s1)) > 1e-8)
            s2ok = (n_s2 >= 2) and (len(z_s2) == n2) and (float(np.std(z_s2)) > 1e-8)
            if s1ok and s2ok:
                z_sg, n_sg = _zscore(0.5 * z_s1 + 0.5 * z_s2)
                sok = (n_sg >= 2) and (float(np.std(z_sg)) > 1e-8)
            elif s1ok:
                z_sg, sok = z_s1, True
            elif s2ok:
                z_sg, sok = z_s2, True
            else:
                z_sg, sok = np.zeros(n2, dtype=np.float64), False
            iok = (n_is >= 2) and (len(z_is) == n2) and (float(np.std(z_is)) > 1e-8)
            drok = (n_dr >= 2) and (len(z_dr) == n2) and (float(np.std(z_dr)) > 1e-8)

            # Prepare wide aligned vectors once per molecule
            w25_info = top25_wide.get(mid, [])
            nw = len(w25_info)

            # Forward families (transform matched by tf = "log201" | "rec")
            fi_o_raw, fi_w_all = fiora_scores.get(mid, ([], []))
            fi_w_raw = fi_w_all if len(fi_w_all) == nw else [None] * nw
            z_fi, fok, ew_fi, ew_fi_ok = _shape_rank_z_pair(fi_o_raw, fi_w_raw, tf)

            v12_o_vals = v12_o_raw_map.get(mid, [])
            v12_w_src = (v12_w_raw_map if tf == "log201" else v12_w_clip_map).get(mid, [])
            v12_w_vals = v12_w_src if len(v12_w_src) == nw else [None] * nw
            z_v12, v12ok, ew_v12, ew_v12_ok = _shape_rank_z_pair(v12_o_vals, v12_w_vals, tf)

            rr_o_raw = rrkm_o_scores.get(mid, [])
            rr_w_all = rrkm_w_scores.get(mid, [])
            rr_w_raw = rr_w_all if len(rr_w_all) == nw else [None] * nw
            z_rr, rrok, ew_rr, ew_rr_ok = _shape_rank_z_pair(rr_o_raw, rr_w_raw, tf)

            if "v10" in active_fwd:
                v10_o_raw = v10_o_scores.get(mid, [])
                v10_w_all = v10_w_scores.get(mid, [])
                v10_w_raw = v10_w_all if len(v10_w_all) == nw else [None] * nw
                z_v10, v10ok, ew_v10, ew_v10_ok = _shape_rank_z_pair(v10_o_raw, v10_w_raw, tf)
            else:
                z_v10, v10ok, ew_v10, ew_v10_ok = np.zeros(n2), False, np.full(nw, np.nan), False

            if "v9" in active_fwd:
                v9_o_raw = v9_o_scores.get(mid, [])
                v9_w_all = v9_w_scores.get(mid, [])
                v9_w_raw = v9_w_all if len(v9_w_all) == nw else [None] * nw
                z_v9, v9ok, ew_v9, ew_v9_ok = _shape_rank_z_pair(v9_o_raw, v9_w_raw, tf)
            else:
                z_v9, v9ok, ew_v9, ew_v9_ok = np.zeros(n2), False, np.full(nw, np.nan), False

            if "v7" in active_fwd:
                v7_o_raw = v7_o_scores.get(mid, [])
                v7_w_all = v7_w_scores.get(mid, [])
                v7_w_raw = v7_w_all if len(v7_w_all) == nw else [None] * nw
                z_v7, v7ok, ew_v7, ew_v7_ok = _shape_rank_z_pair(v7_o_raw, v7_w_raw, tf)
            else:
                z_v7, v7ok, ew_v7, ew_v7_ok = np.zeros(n2), False, np.full(nw, np.nan), False

            pos_o_dict = tims_p_orig.get(mid, {})
            n3_o_dict = tims_n3_orig.get(mid, {})
            n0_o_dict = tims_n0_orig.get(mid, {})
            pw_dict = tims_p_wide.get(mid, {})
            n3w_dict = tims_n3_wide.get(mid, {})
            n0w_dict = tims_n0_wide.get(mid, {})
            pos_o_raw = [pos_o_dict.get(i) for i in range(n2)]
            n3_o_raw = [n3_o_dict.get(i) for i in range(n2)]
            n0_o_raw = [n0_o_dict.get(i) for i in range(n2)]
            pos_w_raw = [pw_dict.get(wi) for wi in range(nw)]
            n3_w_raw = [n3w_dict.get(wi) for wi in range(nw)]
            n0_w_raw = [n0w_dict.get(wi) for wi in range(nw)]

            z_tp, tpok, ew_tp, ew_tp_ok = _shape_rank_z_pair(pos_o_raw, pos_w_raw, tf)
            z_tn3, tn3ok, ew_tn3, ew_tn3_ok = _shape_rank_z_pair(n3_o_raw, n3_w_raw, tf)
            z_tn0, tn0ok, ew_tn0, ew_tn0_ok = _shape_rank_z_pair(n0_o_raw, n0_w_raw, tf)

            if tn3ok and tn0ok:
                z_tn, n_tn_comb = _zscore(0.5 * z_tn3 + 0.5 * z_tn0)
                tnok = (n_tn_comb >= 2) and (float(np.std(z_tn)) > 1e-8)
            elif tn3ok:
                z_tn, tnok = z_tn3, True
            elif tn0ok:
                z_tn, tnok = z_tn0, True
            else:
                z_tn, tnok = np.zeros(n2, dtype=np.float64), False
            if tnok:
                n_tims_neg_used += 1
            if tpok and tnok:
                z_tm, n_tm = _zscore(0.5 * z_tp + 0.5 * z_tn)
                tok = (n_tm >= 2) and (float(np.std(z_tm)) > 1e-8)
            elif tpok:
                z_tm, tok = z_tp, True
            elif tnok:
                z_tm, tok = z_tn, True
            else:
                z_tm, tok = np.zeros(n2, dtype=np.float64), False

            if v12ok: n_v12_used += 1
            if rrok: n_rrkm_used += 1
            if tok: n_tims_used += 1
            if v10ok: n_v10_used += 1
            if v9ok: n_v9_used += 1
            if v7ok: n_v7_used += 1

            # Note: under "rec", missing entries inside active forward channels contribute 0 for sum/h mask -> match w203_fusion_math per-candidate missingness
            f_orig_defs = [
                ("gsf", gok, z_gs, None),
                ("sgx", sok, z_sg, None),
                ("iso", iok, z_is, None),
                ("dreams", drok, z_dr, None),
                ("fiora", fok, z_fi, fi_o_raw),
                ("tims", tok, z_tm, None),
                ("v12", v12ok, z_v12, v12_o_vals),
                ("rrkm", rrok, z_rr, rr_o_raw),
            ]
            if "v10" in active_fwd:
                f_orig_defs.append(("v10", v10ok, z_v10, v10_o_scores.get(mid, [])))
            if "v9" in active_fwd:
                f_orig_defs.append(("v9", v9ok, z_v9, v9_o_scores.get(mid, [])))
            if "v7" in active_fwd:
                f_orig_defs.append(("v7", v7ok, z_v7, v7_o_scores.get(mid, [])))

            # Build per-candidate original feature vectors & missingness mask (None -> NaN under rec; in log201 filled rank 26)
            fam_o = {}
            num_o = np.zeros(n2, dtype=np.float64)
            ws_o = np.zeros(n2, dtype=np.float64)
            for fnm, is_ok, z_arr, raw_chk in f_orig_defs:
                if not is_ok or len(z_arr) != n2:
                    continue
                vals_f = np.asarray(z_arr, dtype=np.float64).copy()
                if tf != "log201":
                    if fnm == "tims":
                        if tpok and not tnok:
                            vals_f = np.where([x is not None and np.isfinite(float(x)) for x in pos_o_raw], vals_f, np.nan)
                        elif tnok and not tpok:
                            n_any = [
                                (a is not None and np.isfinite(float(a))) or (b is not None and np.isfinite(float(b)))
                                for a, b in zip(n3_o_raw, n0_o_raw)
                            ]
                            vals_f = np.where(n_any, vals_f, np.nan)
                    elif raw_chk is not None and len(raw_chk) == n2:
                        fin_m = np.array([x is not None and np.isfinite(float(x)) for x in raw_chk], dtype=bool)
                        vals_f = np.where(fin_m, vals_f, np.nan)
                fam_o[fnm] = vals_f
                fin_f = np.isfinite(vals_f)
                w_fn = w_map[fnm]
                num_o += np.where(fin_f, w_fn * vals_f, 0.0)
                ws_o += np.where(fin_f, w_fn, 0.0)

            if not np.any(ws_o > 0.0):
                new_preds.append(raw_s)
                continue
            sig_o = num_o / np.maximum(ws_o, 1e-8)

            pb_o_vals = pb_o_scores.get(mid, [])
            z_pb, n_pb = _zscore(pb_o_vals)
            pbok = (W203_W_PB > 0.0) and (n_pb >= 2) and (len(z_pb) == n2) and (float(np.std(z_pb)) > 1e-8)
            if pbok:
                sig_o = sig_o + W203_W_PB * z_pb
                n_pb_used += 1
            prior_o = -np.log(1.0 + np.arange(n2, dtype=np.float64))
            sc_o = prior_o + lam * sig_o

            wide_entries = []
            if nw > 0 and n2 > slot_floor - 1:
                w25_ix = [x[0] for x in w25_info]

                def _gather_inv(res_map):
                    if mid not in res_map:
                        return [], [None] * nw
                    c_l, w_all = res_map[mid]
                    return c_l, [w_all[ix] if ix < len(w_all) else None for ix in w25_ix]

                zw_gs, zw_gs_ok = _z_against_c2(*_gather_inv(gsf_scores))
                zw_s1, zw_s1_ok = _z_against_c2(*_gather_inv(sgx1_scores))
                zw_s2, zw_s2_ok = _z_against_c2(*_gather_inv(sgx2_scores))
                if zw_s1_ok and zw_s2_ok:
                    zw_sg, zw_sg_ok = 0.5 * (zw_s1 + zw_s2), True
                elif zw_s1_ok:
                    zw_sg, zw_sg_ok = zw_s1, True
                elif zw_s2_ok:
                    zw_sg, zw_sg_ok = zw_s2, True
                else:
                    zw_sg, zw_sg_ok = np.full(nw, np.nan), False

                zw_i2, zw_i2_ok = _z_against_c2(*_gather_inv(iso_s2_bi_scores))
                zw_i3, zw_i3_ok = _z_against_c2(*_gather_inv(iso_s3_bi_scores))
                if zw_i2_ok and zw_i3_ok:
                    zw_ib, zw_ib_ok = 0.5 * (zw_i2 + zw_i3), True
                elif zw_i2_ok:
                    zw_ib, zw_ib_ok = zw_i2, True
                elif zw_i3_ok:
                    zw_ib, zw_ib_ok = zw_i3, True
                else:
                    zw_ib, zw_ib_ok = np.full(nw, np.nan), False

                zw_dr, zw_dr_ok = _z_against_c2(*_gather_inv(dr_scores))
                pb_w_vals = pb_w_scores.get(mid, [])
                zw_pb, zw_pb_ok = _z_against_c2(pb_o_vals, pb_w_vals if len(pb_w_vals) == nw else [None] * nw)

                zw_gs_c = np.clip(zw_gs, W203_WIDE_CLIP_LO, W203_WIDE_CLIP_HI) if zw_gs_ok else np.full(nw, np.nan)
                zw_sg_c = np.clip(zw_sg, W203_WIDE_CLIP_LO, W203_WIDE_CLIP_HI) if zw_sg_ok else np.full(nw, np.nan)
                zw_ib_c = np.clip(zw_ib, W203_WIDE_CLIP_LO, W203_WIDE_CLIP_HI) if zw_ib_ok else np.full(nw, np.nan)
                zw_dr_c = np.clip(zw_dr, W203_WIDE_CLIP_LO, W203_WIDE_CLIP_HI) if zw_dr_ok else np.full(nw, np.nan)
                zw_pb_c = np.clip(zw_pb, W203_WIDE_CLIP_LO, W203_WIDE_CLIP_HI) if zw_pb_ok else np.full(nw, np.nan)

                ew_tm = np.full(nw, np.nan, dtype=np.float64)
                has_wide_ice = False
                for wi in range(nw):
                    vp = ew_tp_ok and np.isfinite(ew_tp[wi])
                    v3 = ew_tn3_ok and np.isfinite(ew_tn3[wi])
                    v0 = ew_tn0_ok and np.isfinite(ew_tn0[wi])
                    if v3 and v0:
                        val_n, vn = 0.5 * (float(ew_tn3[wi]) + float(ew_tn0[wi])), True
                    elif v3:
                        val_n, vn = float(ew_tn3[wi]), True
                    elif v0:
                        val_n, vn = float(ew_tn0[wi]), True
                    else:
                        val_n, vn = np.nan, False
                    if vp and vn:
                        ew_tm[wi] = 0.5 * (float(ew_tp[wi]) + val_n)
                        has_wide_ice = True
                    elif vp:
                        ew_tm[wi] = float(ew_tp[wi])
                        has_wide_ice = True
                    elif vn:
                        ew_tm[wi] = val_n
                        has_wide_ice = True
                if has_wide_ice:
                    n_wide_ice_used += 1

                zw_pc, pcok = _zscore_nan([x[2] for x in w25_info])
                zw_pop, popok = _zscore_nan([x[3] for x in w25_info])

                seen_s = set(top25)
                seen_k = {k for s in top25 for k in (_key14(s),) if k}
                w_items = sorted(w_map.items())
                for wi in range(nw):
                    w_smi = w25_info[wi][1]
                    wk = _key14(w_smi)
                    if (w_smi in seen_s) or (wk and wk in seen_k):
                        continue
                    f_vals = {
                        "gsf": float(zw_gs_c[wi]) if np.isfinite(zw_gs_c[wi]) else np.nan,
                        "sgx": float(zw_sg_c[wi]) if np.isfinite(zw_sg_c[wi]) else np.nan,
                        "iso": float(zw_ib_c[wi]) if np.isfinite(zw_ib_c[wi]) else np.nan,
                        "dreams": float(zw_dr_c[wi]) if np.isfinite(zw_dr_c[wi]) else np.nan,
                        "fiora": float(ew_fi[wi]) if (ew_fi_ok and np.isfinite(ew_fi[wi])) else np.nan,
                        "tims": float(ew_tm[wi]) if np.isfinite(ew_tm[wi]) else np.nan,
                        "v12": float(ew_v12[wi]) if (ew_v12_ok and np.isfinite(ew_v12[wi])) else np.nan,
                        "rrkm": float(ew_rr[wi]) if (ew_rr_ok and np.isfinite(ew_rr[wi])) else np.nan,
                    }
                    if "v10" in active_fwd:
                        f_vals["v10"] = float(ew_v10[wi]) if (ew_v10_ok and np.isfinite(ew_v10[wi])) else np.nan
                    if "v9" in active_fwd:
                        f_vals["v9"] = float(ew_v9[wi]) if (ew_v9_ok and np.isfinite(ew_v9[wi])) else np.nan
                    if "v7" in active_fwd:
                        f_vals["v7"] = float(ew_v7[wi]) if (ew_v7_ok and np.isfinite(ew_v7[wi])) else np.nan

                    num_w, ws_w = 0.0, 0.0
                    for fnm, wv in w_items:
                        val = f_vals[fnm]
                        if np.isfinite(val):
                            num_w += wv * val
                            ws_w += wv
                    if ws_w < 0.50:
                        continue
                    inv_pos = sum(1 for k in INV_FAMS if k in f_vals and np.isfinite(f_vals[k]) and f_vals[k] >= 0.25)
                    fwd_pos = sum(1 for k in active_fwd if k in f_vals and np.isfinite(f_vals[k]) and f_vals[k] >= 0.25)
                    if inv_pos < 2 or fwd_pos < 2:
                        continue
                    sig_w = num_w / ws_w
                    if pbok and np.isfinite(zw_pb_c[wi]):
                        sig_w += W203_W_PB * float(zw_pb_c[wi])
                    if wide_bpc > 0.0 and pcok and popok and np.isfinite(zw_pc[wi]) and np.isfinite(zw_pop[wi]):
                        sig_w += wide_bpc * (0.6 * float(zw_pc[wi]) + 0.4 * float(zw_pop[wi]))
                    sc_w = -wide_pw * math.log(26.0) + lam * sig_w
                    seen_s.add(w_smi)
                    if wk:
                        seen_k.add(wk)
                    wide_entries.append((float(sc_w), w_smi, wk, f_vals))
                wide_entries.sort(key=lambda t: (-t[0], t[1]))
                wide_entries = wide_entries[:W203_MAX_ADD]
                if wide_entries:
                    n_adm_mols += 1
                    n_adm_cands += len(wide_entries)

            kn = min(n2, int(keep_n_map.get(mid, 1)))
            cand_r1_type = None
            cand_r1_idx = 0
            cand_r1_item = None
            cand_r1_sc = float(sc_o[0])

            def _consensus_ok(cand_vals_by_fam: dict) -> bool:
                diffs = []
                inv_ag = 0
                fwd_ag = 0
                n_fwd_av = 0
                for fnm, o_arr in fam_o.items():
                    v0 = float(o_arr[0])
                    v1 = cand_vals_by_fam.get(fnm, np.nan)
                    if not (np.isfinite(v0) and np.isfinite(v1)):
                        continue
                    d_v = float(v1 - v0)
                    diffs.append((fnm, d_v))
                    if fnm in INV_FAMS and d_v >= W203_R1_TAU:
                        inv_ag += 1
                    if fnm in active_fwd:
                        n_fwd_av += 1
                        if d_v >= W203_R1_TAU:
                            fwd_ag += 1
                n_av = len(diffs)
                if r1_mode == "strict_b":
                    if n_av < 6:
                        return False
                    req = max(6, n_av - 1)
                    fwd_need = 3
                    w_floor = -0.35
                elif r1_mode == "n_minus_2":
                    if n_av < 5:
                        return False
                    req = max(5, n_av - 2)
                    fwd_need = 2
                    w_floor = -0.50
                else:
                    return False
                agree = sum(1 for _, dv in diffs if dv >= W203_R1_TAU)
                return (
                    agree >= req
                    and inv_ag >= 2
                    and fwd_ag >= min(fwd_need, n_fwd_av)
                    and min(dv for _, dv in diffs) >= w_floor
                )

            if r1_mode in ("n_minus_2", "strict_b") and kn == 1 and n2 >= 3:
                bk = 1 + int(np.argmax(sc_o[1:]))
                if sc_o[bk] > sc_o[0] + W203_R1_MARGIN:
                    o_bk_map = {fnm: float(arr[bk]) for fnm, arr in fam_o.items()}
                    if _consensus_ok(o_bk_map):
                        cand_r1_type = "orig"
                        cand_r1_idx = bk
                        cand_r1_sc = float(sc_o[bk])

                if slot_floor == 1 and wide_entries:
                    bw = wide_entries[0]
                    if bw[0] > cand_r1_sc + W203_R1_MARGIN and _consensus_ok(bw[3]):
                        cand_r1_type = "wide"
                        cand_r1_item = bw
                        cand_r1_sc = float(bw[0])

            # Build final ordered <=25 list
            if kn >= 2:
                locked = [(float(sc_o[i]), i, top25[i]) for i in range(kn)]
                rem_o = [(float(sc_o[i]), i, top25[i]) for i in range(kn, n2)]
                rem_w = [(w_sc, 1000 + wi, w_smi) for wi, (w_sc, w_smi, _, _) in enumerate(wide_entries)]
                if slot_floor >= 6:
                    rem_o.sort(key=lambda t: (-t[0], t[1]))
                    head = locked + rem_o[: max(0, 5 - kn)]
                    tail = sorted(rem_o[max(0, 5 - kn) :] + rem_w, key=lambda t: (-t[0], t[1]))
                    reordered = [t[2] for t in (head + tail)][:25]
                else:
                    tail = sorted(rem_o + rem_w, key=lambda t: (-t[0], t[1]))
                    reordered = [t[2] for t in (locked + tail)][:25]
                c2_head5 = [t[2] for t in (locked + sorted(rem_o, key=lambda t: (-t[0], t[1])))][: min(5, n2)]
            else:
                if cand_r1_type == "wide" and cand_r1_item is not None:
                    r1_smi = cand_r1_item[1]
                    rem_o = [(float(sc_o[i]), i, top25[i]) for i in range(n2)]
                    rem_w = [(w_sc, 1000 + wi, w_smi) for wi, (w_sc, w_smi, _, _) in enumerate(wide_entries) if w_smi != r1_smi]
                    r1_block = [r1_smi]
                elif cand_r1_type == "orig":
                    r1_smi = top25[cand_r1_idx]
                    rem_o = [(float(sc_o[i]), i, top25[i]) for i in range(n2) if i != cand_r1_idx]
                    rem_w = [(w_sc, 1000 + wi, w_smi) for wi, (w_sc, w_smi, _, _) in enumerate(wide_entries)]
                    r1_block = [r1_smi]
                else:
                    r1_block = [top25[0]]
                    rem_o = [(float(sc_o[i]), i, top25[i]) for i in range(1, n2)]
                    rem_w = [(w_sc, 1000 + wi, w_smi) for wi, (w_sc, w_smi, _, _) in enumerate(wide_entries)]

                rem_o_sorted = sorted(rem_o, key=lambda t: (-t[0], t[1]))
                c2_head5 = (r1_block + [t[2] for t in rem_o_sorted])[: min(5, n2)]
                if slot_floor >= 6:
                    head_c2 = r1_block + [t[2] for t in rem_o_sorted[:4]]
                    tail = sorted(rem_o_sorted[4:] + rem_w, key=lambda t: (-t[0], t[1]))
                    reordered = (head_c2 + [t[2] for t in tail])[:25]
                else:
                    tail = sorted(rem_o + rem_w, key=lambda t: (-t[0], t[1]))
                    reordered = (r1_block + [t[2] for t in tail])[:25]

            if wide_entries and reordered[: min(5, n2)] != c2_head5:
                n_top5_changed_by_wide += 1

            if r1_mode == "keep1":
                assert reordered[0] == top25[0], f"KEEP1 Rank-1 moved on {mid}"
            if kn >= 2 and n2 >= 2 and (reordered[0] != top25[0] or reordered[1] != top25[1]):
                n_r2_t2_moved += 1
                raise AssertionError(f"Tier-2 Rank-1/2 moved on {mid}")
            if reordered != top25:
                n_reranked += 1
                if reordered[0] != top25[0]:
                    n_r1_moved += 1
                    if reordered[0] not in top25:
                        n_wide_r1_moved += 1
            new_preds.append(sep.join(reordered))

        new_df = df_orig.copy()
        new_df[col] = new_preds
        assert new_df["molecule_id"].tolist() == df_orig["molecule_id"].tolist()
        for s_row in new_df[col]:
            parts = [x.strip() for x in re.split(r"[; ]", s_row.strip()) if x.strip()]
            assert 1 <= len(parts) <= 25 and len(parts) == len(set(parts)), f"Invalid row len={len(parts)}"

        tmp_path = out_path.with_name(f"{out_path.name}.w203.tmp.csv")
        new_df.to_csv(tmp_path, index=False)
        assert pd.read_csv(tmp_path, dtype=str, keep_default_na=False).equals(new_df)
        if backup_path is not None and out_path.is_file():
            shutil.copyfile(out_path, backup_path)
        os.replace(tmp_path, out_path)

        return {
            "tag": tag, "policy": pol_name, "extras": list(extras), "w_mode": w_mode, "tf": tf, "lam": lam,
            "r1_mode": r1_mode, "slot_floor": slot_floor,
            "n_rows": len(df_orig), "n_active_mols": len(active_set),
            "n_lib_shielded": lib_sh_cnt, "n_extlib_shielded": ext_sh_cnt, "n_t2_keep2": t2_k2_cnt,
            "n_tims_used": n_tims_used, "n_tims_neg_used": n_tims_neg_used, "n_wide_ice_used": n_wide_ice_used,
            "n_v12_used": n_v12_used, "n_rrkm_used": n_rrkm_used, "n_pb_used": n_pb_used,
            "n_v10_used": n_v10_used, "n_v9_used": n_v9_used, "n_v7_used": n_v7_used,
            "reranked": n_reranked, "r1_moved": n_r1_moved, "wide_r1_moved": n_wide_r1_moved, "r2_t2_moved": n_r2_t2_moved,
            "admitted_mols": n_adm_mols, "admitted_cands": n_adm_cands, "top5_changed_by_wide": n_top5_changed_by_wide,
        }

    aud = _apply_w203_fusion(
        df_orig=sub_orig, rows=main_rows, active_set=set(main_active), keep_n_map=main_keep_n,
        top25_wide=main_top25_wide, gsf_scores=gsf_main_scores,
        sgx1_scores=sgx1_main_scores, sgx2_scores=sgx2_main_scores,
        iso_c2_scores=iso_c2_main, iso_s2_bi_scores=iso_s2_bi_main, iso_s3_bi_scores=iso_s3_bi_main,
        dr_scores=dr_main_scores, fiora_scores=fiora_main_scores,
        pb_o_scores=pb_orig_scores, pb_w_scores=pb_wide_scores,
        tims_p_orig=tims_pos_orig_scores, tims_n3_orig=tims_neg_ft3_orig_scores, tims_n0_orig=tims_neg_ft0_orig_scores,
        tims_p_wide=tims_pos_wide_scores, tims_n3_wide=tims_neg_ft3_wide_scores, tims_n0_wide=tims_neg_ft0_wide_scores,
        v12_o_raw_map=v12_orig_raw, v12_w_raw_map=v12_wide_raw, v12_w_clip_map=v12_wide_clip_raw,
        rrkm_o_scores=rrkm_orig_scores, rrkm_w_scores=rrkm_wide_scores,
        v10_o_scores=v10_orig_scores, v10_w_scores=v10_wide_scores,
        v9_o_scores=v9_orig_scores, v9_w_scores=v9_wide_scores,
        v7_o_scores=v7_orig_scores, v7_w_scores=v7_wide_scores,
        out_path=sub_p, backup_path=Path("/kaggle/working/submission_pre_w203.csv"),
        tag=("rerun" if is_rerun else "commit_main"),
        lib_sh_cnt=main_lib_sh, ext_sh_cnt=main_ext_sh, t2_k2_cnt=main_t2_k2,
    )
    _ex0, _wm0, _tf0, _lam0, _, _, _, _ = W203_POLICY_SPECS[W203_POLICY]
    aud.update({
        "device": str(device),
        "pc_wide_mols": pc_wide_mols, "pc_wide_max_cands": pc_wide_max_cands,
        "pos_spec_mols": len(pos_spec_mids), "neg_spec_mols": len(neg_spec_mids),
        "fiora_ft_weight": W203_FIORA_FT_WEIGHT,
        "weights": _resolve_weights(_ex0, _wm0),
        "w_pb": W203_W_PB, "w_log": _lam0,
        "jn3_meta": jn3_meta,
        "tims_pos_orig_meta": tims_pos_orig_meta,
        "tims_neg_ft3_orig_meta": tims_neg_ft3_orig_meta, "tims_neg_ft0_orig_meta": tims_neg_ft0_orig_meta,
        "tims_pos_wide_meta": tims_pos_wide_meta,
        "tims_neg_ft3_wide_meta": tims_neg_ft3_wide_meta, "tims_neg_ft0_wide_meta": tims_neg_ft0_wide_meta,
        "dag_meta": dag_meta,
        "iso_s2_equiv": iso_s2_equiv, "iso_s3_equiv": iso_s3_equiv,
        "sgx_s1_d32": sgx_s1_d32, "sgx_s1_d16": sgx_s1_d16,
        "sgx_s2_d32": sgx_s2_d32, "sgx_s2_d16": sgx_s2_d16,
        "gsf_chunk_diff_fp32": gsf_chunk_diff_fp32, "dreamsfp_fp32_diff": dreamsfp_fp32_diff, "pb_st_fp32_diff": pb_st_fp32_diff,
        "pb_wide_scored": pb_wide_scored,
        "fiora_zs_batch_diff": fiora_zs_batch_diff, "fiora_ft_batch_diff": fiora_ft_batch_diff,
        "fiora_main_scored": fiora_main_scored, "fiora_main_wide_scored": fiora_main_wide_scored,
        "fiora_main_failed": fiora_main_failed, "fiora_main_nz": fiora_main_nz,
        "iso_seconds": iso_sec, "sgx_seconds": sgx_sec, "gsf_seconds": gsf_sec,
        "dreams_seconds": dr_sec, "fiora_seconds": fiora_sec, "pb_seconds": pb_sec,
        "total_seconds": round(time.time() - t_cell0, 2),
    })

    if not is_rerun:
        assert "v10_best" in jn3_meta["models_done"] and "v10ours_s9" in jn3_meta["models_done"] and "v10ours_s10" in jn3_meta["models_done"], jn3_meta
        assert "v9_final" in jn3_meta["models_done"] and "v7_best" in jn3_meta["models_done"] and "v7_final" in jn3_meta["models_done"], jn3_meta
        assert jn3_meta["n_v10_scored"] == len(st_active) and jn3_meta["n_v9_scored"] == len(st_active) and jn3_meta["n_v7_scored"] == len(st_active), jn3_meta
        assert dag_meta["n_wide_scored"] >= 1 and "v12_ft" in dag_meta["models_done"], dag_meta
        assert pb_wide_scored >= 1, pb_wide_scored
        assert tims_pos_orig_meta["ok"] and tims_pos_orig_meta["n_pred"] >= 1, tims_pos_orig_meta
        assert tims_pos_wide_meta["ok"] and tims_pos_wide_meta["n_pred"] >= 1, tims_pos_wide_meta
        if neg_orig_map:
            assert (tims_neg_ft3_orig_meta["ok"] and tims_neg_ft3_orig_meta["n_pred"] >= 1) or (tims_neg_ft0_orig_meta["ok"] and tims_neg_ft0_orig_meta["n_pred"] >= 1)
        with tempfile.TemporaryDirectory(prefix="w203_st_") as td:
            tdp = Path(td)
            kw_st = dict(
                df_orig=st_df, rows=st_rows, active_set=set(st_active), keep_n_map=st_keep_n,
                top25_wide=st_top25_wide, gsf_scores=gsf_st_scores,
                sgx1_scores=sgx1_st_scores, sgx2_scores=sgx2_st_scores,
                iso_c2_scores=iso_c2_st, iso_s2_bi_scores=iso_s2_bi_st, iso_s3_bi_scores=iso_s3_bi_st,
                dr_scores=dr_st_scores, pb_o_scores=pb_orig_scores, pb_w_scores=pb_wide_scores,
                backup_path=None, lib_sh_cnt=0, ext_sh_cnt=0, t2_k2_cnt=0,
            )
            fwd_kw = dict(
                fiora_scores=fiora_st_scores,
                tims_p_orig=tims_pos_orig_scores, tims_n3_orig=tims_neg_ft3_orig_scores, tims_n0_orig=tims_neg_ft0_orig_scores,
                tims_p_wide=tims_pos_wide_scores, tims_n3_wide=tims_neg_ft3_wide_scores, tims_n0_wide=tims_neg_ft0_wide_scores,
                v12_o_raw_map=v12_orig_raw, v12_w_raw_map=v12_wide_raw, v12_w_clip_map=v12_wide_clip_raw,
                rrkm_o_scores=rrkm_orig_scores, rrkm_w_scores=rrkm_wide_scores,
                v10_o_scores=v10_orig_scores, v10_w_scores=v10_wide_scores,
                v9_o_scores=v9_orig_scores, v9_w_scores=v9_wide_scores,
                v7_o_scores=v7_orig_scores, v7_w_scores=v7_wide_scores,
            )
            for pol_nm in ("w203b_10fam_rec_n2", "w203a_11fam_log_n2", "w203c_11fam_log_strict", "w203e_10fam_v9_log_strict", "w203d_10fam_rec_keep1"):
                st_res = _apply_w203_fusion(**kw_st, **fwd_kw, out_path=tdp / f"{pol_nm}.csv", tag=f"selftest_{pol_nm}", policy_override=pol_nm)
                assert st_res["r2_t2_moved"] == 0 and st_res["admitted_cands"] >= 1, st_res
                assert st_res["n_v10_used"] == len(st_active), st_res
                if pol_nm == "w203d_10fam_rec_keep1":
                    assert st_res["r1_moved"] == 0, st_res
                if "v7" in W203_POLICY_SPECS[pol_nm][0]:
                    assert st_res["n_v7_used"] == len(st_active), st_res
                if "v9" in W203_POLICY_SPECS[pol_nm][0]:
                    assert st_res["n_v9_used"] == len(st_active), st_res
                aud[f"selftest_{pol_nm}"] = st_res

            st_nofwd = _apply_w203_fusion(
                **kw_st, fiora_scores={}, tims_p_orig={}, tims_n3_orig={}, tims_n0_orig={}, tims_p_wide={}, tims_n3_wide={}, tims_n0_wide={},
                v12_o_raw_map={}, v12_w_raw_map={}, v12_w_clip_map={}, rrkm_o_scores={}, rrkm_w_scores={},
                v10_o_scores={}, v10_w_scores={}, v9_o_scores={}, v9_w_scores={}, v7_o_scores={}, v7_w_scores={},
                out_path=tdp / "sub_nofwd.csv", tag="selftest_nofwd", policy_override="w203d_10fam_rec_keep1",
            )
            assert st_nofwd["r1_moved"] == 0 and st_nofwd["admitted_cands"] == 0 and st_nofwd["reranked"] >= 1, st_nofwd
            aud["selftest_nofwd"] = st_nofwd

            t2_ext = {m: {"cos": 0.75, "tier": "t2"} for m in st_active}
            t2_rows, _, _, _, t2_act, t2_kn, t2_lsh, t2_esh, t2_cnt = _build_mol_inputs(st_df, {}, t2_ext, set())
            st_t2 = _apply_w203_fusion(
                df_orig=st_df, rows=t2_rows, active_set=set(t2_act), keep_n_map=t2_kn, top25_wide=st_top25_wide,
                gsf_scores=gsf_st_scores, sgx1_scores=sgx1_st_scores, sgx2_scores=sgx2_st_scores,
                iso_c2_scores=iso_c2_st, iso_s2_bi_scores=iso_s2_bi_st, iso_s3_bi_scores=iso_s3_bi_st,
                dr_scores=dr_st_scores, pb_o_scores=pb_orig_scores, pb_w_scores=pb_wide_scores,
                **fwd_kw, out_path=tdp / "sub_t2.csv", backup_path=None, tag="selftest_t2_keep2",
                lib_sh_cnt=t2_lsh, ext_sh_cnt=t2_esh, t2_k2_cnt=t2_cnt, policy_override="w203b_10fam_rec_n2",
            )
            assert st_t2["r1_moved"] == 0 and st_t2["r2_t2_moved"] == 0 and st_t2["reranked"] >= 1, st_t2
            aud["selftest_t2_keep2"] = st_t2

    Path("/kaggle/working/w203_audit.json").write_text(json.dumps(aud, indent=2) + "\n")
    print("[w203]", json.dumps(aud), flush=True)


if W203_ON:
    try:
        _run_w203_cell()
    except Exception as _exc:
        import traceback
        traceback.print_exc()
        if not globals().get("IS_RERUN"):
            raise
        print(f"[w203] failed in scoring rerun: Cosmorin 0.532 submission.csv kept ({_exc!r})", flush=True)
