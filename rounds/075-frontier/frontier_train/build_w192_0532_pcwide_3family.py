"""Build Kaggle submission notebook Wave-192:
Pure Cosmorin 0.532 (c2a + neon17_12arch_fdb, NO e160-tail)
+ Single-Pass pc_wide_lists.json patch inside FROZEN_B64 fcell[34]
+ Phase 3C Widened Recall Rescue (tail_slot6_agree2_m10_uni) across 3 Orthogonal Families:
  - Family 1: Dual FIORA 70/30 (ZS OS v1.0.0 + Domain-Adapted FT Ep3) on c2 + top-20 agree2_pos widened
  - Family 2: SpecGraphX-AllAdduct (2D GINEConv + Cross-Attn + Sparse Forward) on c2 union wide
  - Family 3: IsoRankXNet Wave-190 Seed2 (set_logits on c2_top25, bi_logits on c2 union wide)

Offline verified on real-CE Wave-189 Stage B (selected ONLY on Wave-151, tested ONCE on blind Wave-157):
- Wave-151 (217 mols): 0.62882 (c2) -> 0.69083 (w190-c2) -> 0.69540 (+0.06658 vs c2, r1_ls=0)
- Blind Wave-157 (174 mols): 0.48493 (c2) -> 0.56899 (w190-c2) -> 0.57195 (+0.08703 vs c2;
  mb110: 0.32381 -> 0.37547 -> 0.38114 [+0.00567, r1_ls=0]; pluskal64: 0.76184 -> 0.89991)
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import lzma
import re
from pathlib import Path

DEFAULT_COSMORIN_DUMP = Path(
    "/Users/zhaohuaxiang/.gemini/antigravity-cli/brain/"
    "75a2669e-708b-4cb9-a7c8-728071ca63af/.system_generated/steps/431/output.txt"
)
DEFAULT_OUT = Path("/private/tmp/work_m2/w192_phase3c_zhuating")
DEFAULT_OWNER = "zhuating"


def patch_frozen_pc_wide_cell(cell5_obj: dict) -> dict:
    """Patch Cosmorin outer code_cell[5] FROZEN_B64 fcell[34] for single-pass pc_wide_lists.json."""
    outer_src = "".join(cell5_obj["source"])
    m_b85 = re.search(r"b85decode\('([^']+)'\)", outer_src)
    assert m_b85 is not None, "Could not locate b85 payload in outer cell[5]"
    old_b85 = m_b85.group(1)
    m_outer_sha = re.search(r"sha256\(_v66ag_body\)\.hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", outer_src)
    assert m_outer_sha is not None, "Could not locate outer sha256 assert in cell[5]"
    old_outer_sha = m_outer_sha.group(1)

    dec5_bytes = lzma.decompress(base64.b85decode(old_b85))
    assert hashlib.sha256(dec5_bytes).hexdigest() == old_outer_sha, "Outer cell[5] hash mismatch"
    dec5 = dec5_bytes.decode("utf-8")

    m_fsha = re.search(r"FROZEN_SHA256\s*=\s*'([0-9a-f]{64})'", dec5)
    m_fb64 = re.search(r"FROZEN_B64\s*=\s*'([0-9A-Za-z+/=]+)'", dec5)
    assert m_fsha is not None and m_fb64 is not None, "Missing FROZEN_SHA256 or FROZEN_B64 in dec5"
    old_fsha = m_fsha.group(1)
    old_fb64 = m_fb64.group(1)

    fbytes = base64.b64decode(old_fb64)
    assert hashlib.sha256(fbytes).hexdigest() == old_fsha, "Inner FROZEN_SHA256 mismatch"
    fnb = json.loads(fbytes.decode("utf-8"))

    f34_src = "".join(fnb["cells"][34]["source"])
    f34_lines = f34_src.splitlines()
    assert f34_lines[0].startswith("V17_PATCH = ") and f34_lines[3].startswith("RUNNER = "), "Unexpected fcell[34] layout"
    v17_str = ast.literal_eval(f34_lines[0].split(" = ", 1)[1])
    runner_str = ast.literal_eval(f34_lines[3].split(" = ", 1)[1])

    anchor_v17 = "    diag['top_pop'] = float(out_p[0]) if out_p else 0.0\n    diag['secs'] = time.time() - t0"
    patch_v17 = (
        "    diag['top_pop'] = float(out_p[0]) if out_p else 0.0\n"
        "    def _key_w(j):\n"
        "        return keyc[j] if j in keyc else chem.score_key(smis[idx[j]])\n"
        "    _w_items, _w_seen, _w_all, _w_np = [], set(), 0, 0\n"
        "    for j in order:\n"
        "        k = _key_w(int(j))\n"
        "        if k is None or k in _w_seen:\n"
        "            continue\n"
        "        _w_all += 1\n"
        "        _w_seen.add(k)\n"
        "        if k not in _W['pool_keys']:\n"
        "            _w_np += 1\n"
        "            _w_items.append([smis[idx[int(j)]], k])\n"
        "        if (_w_np >= 150 and _w_all >= 175) or _w_all >= 260:\n"
        "            break\n"
        "    _wf_seen, _wf_all, _wf_np = set(), 0, 0\n"
        "    for j in np.argsort(-fz, kind='stable'):\n"
        "        k = _key_w(int(j))\n"
        "        if k is None or k in _wf_seen:\n"
        "            continue\n"
        "        _wf_all += 1\n"
        "        _wf_seen.add(k)\n"
        "        if k not in _W['pool_keys']:\n"
        "            _wf_np += 1\n"
        "            if k not in _w_seen:\n"
        "                _w_seen.add(k)\n"
        "                _w_items.append([smis[idx[int(j)]], k])\n"
        "        if (_wf_np >= 75 and _wf_all >= 100) or _wf_all >= 160:\n"
        "            break\n"
        "    diag['pc_wide'] = _w_items\n"
        "    diag['secs'] = time.time() - t0"
    )
    assert v17_str.count(anchor_v17) == 1, f"anchor_v17 count={v17_str.count(anchor_v17)}"
    v17_patched = v17_str.replace(anchor_v17, patch_v17, 1)

    anchor_r1 = "    res = {}\n    import multiprocessing as mp"
    patch_r1 = "    res = {}\n    wide_res = {}\n    import multiprocessing as mp"
    assert runner_str.count(anchor_r1) == 1, f"anchor_r1 count={runner_str.count(anchor_r1)}"
    runner_patched = runner_str.replace(anchor_r1, patch_r1, 1)

    anchor_r2 = "        for k, (mid, smis, fzs, keys, d) in enumerate(P.imap_unordered(pc.probe_one, tasks, chunksize=1)):\n            res[mid] = dict(pc=smis,"
    patch_r2 = "        for k, (mid, smis, fzs, keys, d) in enumerate(P.imap_unordered(pc.probe_one, tasks, chunksize=1)):\n            wide_res[mid] = d.pop('pc_wide', [])\n            res[mid] = dict(pc=smis,"
    assert runner_patched.count(anchor_r2) == 1, f"anchor_r2 count={runner_patched.count(anchor_r2)}"
    runner_patched = runner_patched.replace(anchor_r2, patch_r2, 1)

    anchor_r3 = "    json.dump(res, open(OUT, 'w'))\n    print('pc_runner done',"
    patch_r3 = (
        "    json.dump(res, open(OUT, 'w'))\n"
        "    wide_out = os.path.join(os.path.dirname(os.path.abspath(OUT)), 'pc_wide_lists.json')\n"
        "    json.dump(wide_res, open(wide_out, 'w'))\n"
        "    print('[pc_runner] pc_wide_lists:', len(wide_res), flush=True)\n"
        "    print('pc_runner done',"
    )
    assert runner_patched.count(anchor_r3) == 1, f"anchor_r3 count={runner_patched.count(anchor_r3)}"
    runner_patched = runner_patched.replace(anchor_r3, patch_r3, 1)

    f34_lines[0] = f"V17_PATCH = {v17_patched!r}"
    f34_lines[3] = f"RUNNER = {runner_patched!r}"
    f34_patched = "\n".join(f34_lines) + "\n"

    # Validate syntax of patched fcell[34] and extracted strings before encoding
    compile(f34_patched, "fcell34_patched.py", "exec")
    tree = ast.parse(f34_patched)
    checked_vars = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in ("V17_PATCH", "RUNNER"):
                    val = ast.literal_eval(node.value)
                    compile(val, f"fcell34_{tgt.id}.py", "exec")
                    checked_vars[tgt.id] = val
    assert "V17_PATCH" in checked_vars and "RUNNER" in checked_vars
    assert "pc_wide_lists.json" in checked_vars["RUNNER"] and "diag['pc_wide']" in checked_vars["V17_PATCH"]

    fnb["cells"][34]["source"] = [line + "\n" for line in f34_patched.splitlines()]
    new_fbytes = json.dumps(fnb, separators=(",", ":")).encode("utf-8")
    new_fsha = hashlib.sha256(new_fbytes).hexdigest()
    new_fb64 = base64.b64encode(new_fbytes).decode("ascii")

    assert dec5.count(old_fsha) == 1, "Expected exactly 1 occurrence of old_fsha in dec5"
    assert dec5.count(old_fb64) == 1, "Expected exactly 1 occurrence of old_fb64 in dec5"
    new_dec5 = dec5.replace(old_fsha, new_fsha, 1).replace(old_fb64, new_fb64, 1)
    new_dec5_bytes = new_dec5.encode("utf-8")
    new_outer_sha = hashlib.sha256(new_dec5_bytes).hexdigest()
    new_b85 = base64.b85encode(lzma.compress(new_dec5_bytes)).decode("ascii")

    assert outer_src.count(old_b85) == 1 and outer_src.count(old_outer_sha) == 1
    new_outer_src = outer_src.replace(old_b85, new_b85, 1).replace(old_outer_sha, new_outer_sha, 1)

    # Roundtrip self-verification
    rt_dec5_bytes = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", new_outer_src).group(1)))
    assert hashlib.sha256(rt_dec5_bytes).hexdigest() == new_outer_sha
    rt_dec5 = rt_dec5_bytes.decode("utf-8")
    rt_fsha = re.search(r"FROZEN_SHA256\s*=\s*'([0-9a-f]{64})'", rt_dec5).group(1)
    rt_fb64 = re.search(r"FROZEN_B64\s*=\s*'([0-9A-Za-z+/=]+)'", rt_dec5).group(1)
    rt_fbytes = base64.b64decode(rt_fb64)
    assert hashlib.sha256(rt_fbytes).hexdigest() == rt_fsha
    rt_fnb = json.loads(rt_fbytes.decode("utf-8"))
    rt_f34 = "".join(rt_fnb["cells"][34]["source"])
    assert "pc_wide_lists.json" in rt_f34

    new_cell = dict(cell5_obj)
    new_cell["source"] = [line + "\n" for line in new_outer_src.splitlines()]
    return new_cell


W192_3FAM_PCWIDE_CELL = r'''# ===== Wave-192: Phase 3C Widened Recall Rescue + 3-Family Consensus (IsoRankX w190 + SpecGraphX + FIORA 70/30) =====
W192_ON = True
W192_LIB_SHIELD_TAU = 0.825
W192_W_ISO = 0.20
W192_W_SGX = 0.30
W192_W_FIORA = 0.20
W192_CONSENSUS_TAU = 0.35
W192_SOFT_FLOOR = -0.25
W192_SLOT_FLOOR = 6          # tail_slot6_agree2_m10_uni: lock top-5 c2 positions strictly!
W192_MAX_ADD = 10            # admit at most 10 agree2_pos widened candidates
W192_PRIOR_NEW = 0.02
W192_FIORA_WIDE_CAP = 20     # run FIORA on c2 + top-20 agree2_pos (iso_bi + sgx) widened
W192_FIORA_FT_WEIGHT = 0.30  # 0.70 * FIORA_ZS + 0.30 * FIORA_FT3
W192_FIORA_TOL = 0.02
W192_END_HOURS = 8.65
W192_FIORA_BS = 64
W192_ISO_BS = 64
W192_SGX_BS = 16
W192_SGX_CHUNK = 45
W192_CHUNK_MOLS = 40

def _w192_load_mod(name: str, path: str):
    import importlib.util
    sp = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def _run_w192_3fam_pcwide_cell():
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
    from pathlib import Path

    import numpy as np
    import pandas as pd

    _worker_py = Path("/tmp/w192_mp_worker.py")
    _worker_py.write_text(
        "\n".join([
            "import importlib.util",
            "_MODS = {}",
            "def _load(name, path):",
            "    sp = importlib.util.spec_from_file_location(name, path)",
            "    mod = importlib.util.module_from_spec(sp)",
            "    sp.loader.exec_module(mod)",
            "    return mod",
            "def init_iso(mod_path):",
            "    _MODS['iso'] = _load('w192_iso_pool', mod_path)",
            "def feat_iso(smi):",
            "    try:",
            "        return _MODS['iso'].featurize_molecule(smi)",
            "    except Exception:",
            "        return None",
            "def init_sgx(mod_path):",
            "    _MODS['sgx'] = _load('w192_sgx_pool', mod_path)",
            "def feat_sgx(smi):",
            "    try:",
            "        return _MODS['sgx'].featurize_molecule(smi)",
            "    except Exception:",
            "        return None",
            "",
        ]),
        encoding="utf-8",
    )
    if "/tmp" not in sys.path:
        sys.path.insert(0, "/tmp")
    import w192_mp_worker
    w192_mp_worker = importlib.reload(w192_mp_worker)
    import torch
    import torch.nn.functional as F

    warnings.filterwarnings("ignore")
    t_cell0 = time.time()
    nb_t0 = globals().get("NB_T0")
    is_rerun = bool(globals().get("IS_RERUN"))
    if isinstance(nb_t0, (int, float)):
        left = W192_END_HOURS * 3600.0 - (time.time() - float(nb_t0))
        if left < 360.0:
            print(f"[w192] skipped: only {left:.1f}s budget left", flush=True)
            return

    def _find_one(filename: str, must_contain: str | None = None, max_depth: int = 6) -> Path:
        root = Path("/kaggle/input")
        root_depth = len(root.parts)
        hits = []
        for dirpath, dirnames, filenames in os.walk(root):
            dp = Path(dirpath)
            if len(dp.parts) - root_depth >= max_depth:
                dirnames[:] = []
            if filename in filenames:
                cand = dp / filename
                if must_contain is None or must_contain in str(cand):
                    hits.append(cand)
        if not hits and must_contain is not None:
            return _find_one(filename, None, max_depth=max_depth)
        assert hits, f"Missing {filename} (filter={must_contain}) under /kaggle/input"
        hits.sort(key=lambda p: (len(p.parts), str(p)))
        return hits[0]

    iso_ckpt_path = _find_one("best_isorankx_s2.pt", "phase3-weights-v3")
    iso_mod_path = _find_one("isorankx_model.py", "phase3-weights-v3")
    sgx_ckpt_path = _find_one("best_sgx_w174.pt", "phase3-weights-v3")
    sgx_mod_path = _find_one("specgraphx_model.py", "phase3-weights-v3")
    fiora_zs_state = _find_one("fiora_OS_v1.0.0_state.pt", "casmi26-fiora-os-v1")
    fiora_ft_ckpt = _find_one("best_fiora_casmi26.pt", "phase3-weights-v3")
    fiora_root = fiora_zs_state.resolve().parent.parent

    iso_mod = _w192_load_mod("w192_isorankx_model", str(iso_mod_path))
    sgx_mod = _w192_load_mod("w192_specgraphx_model", str(sgx_mod_path))

    # Install FIORA pure-Python py3-none-any wheels into /tmp/fiora_site
    site_dir = Path("/tmp/fiora_site")
    site_dir.mkdir(parents=True, exist_ok=True)
    pure_whls = [str(w) for w in sorted(fiora_root.rglob("*.whl")) if "py3-none-any" in w.name]
    if pure_whls and not (site_dir / ".w192_ok").is_file():
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(site_dir), *pure_whls],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"FIORA wheel install failed: {r.stderr[-400:]}")
        (site_dir / ".w192_ok").write_text("ok\n")
    if str(site_dir) not in sys.path:
        sys.path.insert(0, str(site_dir))

    fm_hits = sorted(fiora_root.rglob("FioraModel.py"), key=lambda p: (len(p.parts), str(p)))
    assert fm_hits, f"FioraModel.py missing under {fiora_root}"
    fiora_src_dir = str(fm_hits[0].resolve().parent.parent.parent)
    if fiora_src_dir not in sys.path:
        sys.path.insert(0, fiora_src_dir)

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    def _key14(smi: str) -> str | None:
        try:
            m = Chem.MolFromSmiles(str(smi).strip())
            if m is None:
                return None
            ik = Chem.MolToInchiKey(m)
            return ik[:14] if ik else None
        except Exception:
            return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None

    def _parse_ce_iso(ce_ev) -> float:
        try:
            vals = np.atleast_1d(np.asarray(ce_ev, dtype=float))
            vals = vals[np.isfinite(vals) & (vals > 0.0)]
            return float(vals.mean()) if len(vals) > 0 else float("nan")
        except Exception:
            return float("nan")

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
    test_parquet = Path(str(comp)) / "test.parquet"
    te = pd.read_parquet(
        test_parquet,
        columns=[
            "molecule_id", "adduct", "ionization_mode", "instrument_type",
            "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
        ],
    )

    iso_specs, sgx_specs, fiora_specs = {}, {}, {}
    for r in te.itertuples(index=False):
        mid = str(r.molecule_id)
        add = str(r.adduct)
        prec = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")

        iso_pk = _clean_spec_iso(r.ms2_mzs, r.ms2_normalized_intensities)
        if iso_pk is not None and np.isfinite(prec) and prec > 0.0:
            pmz, pit, pmask, n_orig = iso_pk
            aid = iso_mod.parse_adduct(add)
            ion_m = iso_mod.parse_ion_mode(r.ionization_mode, aid)
            inst_i = iso_mod.parse_instrument(r.instrument_type)
            ce_v = iso_mod.ce_bspline_6(_parse_ce_iso(r.collision_energy_ev))
            iso_specs.setdefault(mid, []).append((pmz, pit, pmask, np.float32(prec), aid, ion_m, inst_i, ce_v, n_orig))

        if np.isfinite(prec) and prec > 0.0 and r.ms2_mzs is not None and r.ms2_normalized_intensities is not None:
            pk_s, ln_s, mt_s, aid_s, iid_s, ft_s = sgx_mod.extract_spectrum_features(
                r.ms2_mzs, r.ms2_normalized_intensities, prec, add,
                r.ionization_mode, r.collision_energy_ev, None, r.instrument_type,
            )
            if ln_s > 0:
                sgx_specs.setdefault(mid, []).append((pk_s, ln_s, mt_s, aid_s, iid_s, ft_s))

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

    pc_wide_path = Path("/kaggle/working/pc_wide_lists.json")
    pc_wide_raw = {}
    if pc_wide_path.is_file():
        pc_wide_raw = json.loads(pc_wide_path.read_text())
    else:
        if not is_rerun:
            raise AssertionError("Missing /kaggle/working/pc_wide_lists.json in commit smoke run!")
        print("[w192] WARNING: pc_wide_lists.json missing in rerun -> c2_only 3-family fallback", flush=True)

    pc_wide_mols = len(pc_wide_raw)
    pc_wide_max_cands = max((len(v) for v in pc_wide_raw.values()), default=0)
    if not is_rerun:
        assert pc_wide_mols >= 1 and pc_wide_max_cands >= 50, (pc_wide_mols, pc_wide_max_cands)

    sub_p = Path("/kaggle/working/submission.csv")
    sub_orig = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub_orig.columns else "predicted_smiles"

    def _build_mol_inputs(df_sub, lib_map):
        rows = []
        active = []
        shielded = 0
        c2_map = {}
        wide_map = {}
        for mid, raw_s in zip(df_sub["molecule_id"].astype(str), df_sub[col].astype(str)):
            cands = [s for s in re.split(r"[; ]", raw_s.strip()) if s]
            sep = ";" if ";" in raw_s or len(cands) <= 1 else " "
            rows.append((mid, cands, sep, raw_s))
            top25 = cands[:25]
            c2_map[mid] = top25
            if len(top25) >= 3 and (mid in iso_specs or mid in sgx_specs or mid in fiora_specs):
                if lib_map.get(mid, 0.0) >= W192_LIB_SHIELD_TAU:
                    shielded += 1
                    wide_map[mid] = []
                else:
                    active.append(mid)
                    seen_s = set(top25)
                    seen_k = {k for s in top25 for k in (_key14(s),) if k}
                    wlist = []
                    for item in pc_wide_raw.get(mid, []):
                        ws = str(item[0]).strip()
                        if not ws or ws in seen_s:
                            continue
                        wk = str(item[1]).strip() if len(item) > 1 and item[1] else _key14(ws)
                        rk = _key14(ws) or wk
                        if (wk and wk in seen_k) or (rk and rk in seen_k):
                            continue
                        seen_s.add(ws)
                        if wk:
                            seen_k.add(wk)
                        if rk:
                            seen_k.add(rk)
                        wlist.append(ws)
                    wide_map[mid] = wlist
            else:
                wide_map[mid] = []
        return rows, c2_map, wide_map, active, shielded

    main_rows, main_c2_map, main_wide_map, main_active, main_shielded = _build_mol_inputs(sub_orig, lib_max_default)

    st_df = None
    st_rows = st_c2_map = st_wide_map = st_active = None
    if not is_rerun:
        elig_ids = set(iso_specs) & set(sgx_specs) & set(fiora_specs) & {m for m, v in pc_wide_raw.items() if len(v) >= 50}
        st_df = sub_orig[
            sub_orig["molecule_id"].astype(str).isin(elig_ids)
            & sub_orig[col].map(lambda s: len([x for x in re.split(r"[; ]", str(s).strip()) if x]) >= 6)
        ].head(8).copy()
        assert len(st_df) >= 1, "No active visible molecules found for Wave-192 commit selftest"
        st_rows, st_c2_map, st_wide_map, st_active, _ = _build_mol_inputs(st_df, {})

    def _collect_uniq(active_ids, c2_m, wide_m):
        out = set()
        for m in active_ids:
            out.update(c2_m[m])
            out.update(wide_m[m])
        return sorted(out)

    all_uniq = sorted(
        set(_collect_uniq(main_active, main_c2_map, main_wide_map))
        | (set(_collect_uniq(st_active, st_c2_map, st_wide_map)) if st_active is not None else set())
    )
    smi_to_uidx = {s: i for i, s in enumerate(all_uniq)}
    print(f"[w192] active_main={len(main_active)} (shielded={main_shielded}), st={len(st_active or [])}, uniq_smis={len(all_uniq)}", flush=True)

    # ---------------- Stage 1: IsoRankX-w190 (set_logits on c2_top25 + bi_logits on c2 union wide) ----------------
    t_iso0 = time.time()
    iso_ck = torch.load(iso_ckpt_path, map_location="cpu", weights_only=False)
    iso_model = iso_mod.IsoRankXNet(**iso_ck["config"])
    iso_model.load_state_dict({k: v.float() for k, v in iso_ck["model"].items()}, strict=True)
    iso_model.eval().to(device)

    test_smis = [
        "O=C(O)c1ccccc1OC(=O)C",
        "CC(=O)Nc1ccc(O)cc1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    ]

    def _verify_iso_equivariance():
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
                return iso_model(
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
            o1 = _fwd(np.arange(4))
            o2 = _fwd(perm)
        diff = float(np.max(np.abs(o1[perm] - o2)))
        assert diff < 1e-4, f"IsoRankX equivariance failed: {diff}"
        return diff

    iso_equiv_max_diff = _verify_iso_equivariance()

    if len(all_uniq) > 200:
        ctx_s = mp.get_context("spawn")
        with ctx_s.Pool(4, initializer=w192_mp_worker.init_iso, initargs=(str(iso_mod_path),)) as pool:
            iso_feats = pool.map(w192_mp_worker.feat_iso, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        iso_feats = []
        for s in all_uniq:
            try:
                iso_feats.append(iso_mod.featurize_molecule(s))
            except Exception:
                iso_feats.append(None)
    else:
        iso_feats = []

    n_u = len(all_uniq)
    d_m = iso_ck["config"]["d_model"]
    iso_valid = np.array([f is not None for f in iso_feats], dtype=bool)
    zm_bi_all = np.zeros((n_u, d_m), dtype=np.float32)
    dtype_enc = amp_dtype if amp_dtype is not None else torch.float32
    with torch.no_grad():
        for s0 in range(0, n_u, 512):
            sub_idx = [i for i in range(s0, min(n_u, s0 + 512)) if iso_feats[i] is not None]
            if not sub_idx:
                continue
            fp_b = torch.from_numpy(np.stack([iso_feats[i][0] for i in sub_idx])).to(device)
            dc_b = torch.from_numpy(np.stack([iso_feats[i][1] for i in sub_idx])).to(device)
            with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=dtype_enc):
                fp_bits = iso_mod.unpack_fp_gpu(fp_b, iso_model.bit_masks, dtype_enc)
                z_mol = iso_model.mol_enc(fp_bits, dc_b.to(dtype_enc))
                zm = F.normalize(iso_model.mol_bi(z_mol.float()), dim=-1)
            zm_bi_all[sub_idx] = zm.cpu().numpy()
    zm_bi_dev = torch.from_numpy(zm_bi_all).to(device) if n_u > 0 else torch.zeros((0, d_m), device=device)
    iso_scale = float(iso_model.logit_scale.clamp(max=math.log(50.0)).exp().item())

    def _score_iso_mols(active_mids, c2_m, wide_m):
        target_mids = [m for m in active_mids if m in iso_specs]
        if not target_mids:
            return {}, {}, 0, 0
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
            for p0 in range(0, len(spec_items), W192_ISO_BS):
                ch = spec_items[p0 : p0 + W192_ISO_BS]
                bs = len(ch)
                pmz = np.stack([it[1][0] for it in ch])
                pit = np.stack([it[1][1] for it in ch])
                pmk = np.stack([it[1][2] for it in ch])
                prec = np.asarray([it[1][3] for it in ch], dtype=np.float32)
                aid = np.asarray([it[1][4] for it in ch], dtype=np.int64)
                im = np.asarray([it[1][5] for it in ch], dtype=np.int64)
                ii = np.asarray([it[1][6] for it in ch], dtype=np.int64)
                cev = np.stack([it[1][7] for it in ch]).astype(np.float32)
                np_o = np.asarray([it[1][8] for it in ch], dtype=np.int64)

                t_pmz = torch.from_numpy(pmz).to(device, non_blocking=nb)
                t_pit = torch.from_numpy(pit).to(device, non_blocking=nb)
                t_pmk = torch.from_numpy(pmk).to(device, non_blocking=nb)
                t_prec = torch.from_numpy(prec).to(device, non_blocking=nb)
                with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=dtype_enc):
                    z_spec, H_peaks, _ = iso_model.encode_spectra(
                        t_pmz, t_pit, t_pmk, t_prec,
                        torch.from_numpy(aid).to(device, non_blocking=nb),
                        torch.from_numpy(im).to(device, non_blocking=nb),
                        torch.from_numpy(ii).to(device, non_blocking=nb),
                        torch.from_numpy(cev).to(device, non_blocking=nb),
                        torch.from_numpy(np_o).to(device, non_blocking=nb),
                        torch.zeros(bs, device=device),
                    )
                zs_bi = F.normalize(iso_model.spec_bi(z_spec.float()), dim=-1)

                # Fast bi_logits over ALL c2 and widened candidates
                for j, (m, _) in enumerate(ch):
                    c2_u = np.array([smi_to_uidx[s] for s in c2_m[m]], dtype=np.int64)
                    ok_c = iso_valid[c2_u]
                    if ok_c.any():
                        sc_c = ((zs_bi[j : j + 1] @ zm_bi_dev[torch.from_numpy(c2_u[ok_c]).to(device)].T).squeeze(0) * iso_scale).cpu().numpy()
                        bi_c2_acc[m][ok_c] += sc_c
                        bi_c2_cnt[m][ok_c] += 1
                    if len(wide_m[m]) > 0:
                        w_u = np.array([smi_to_uidx[s] for s in wide_m[m]], dtype=np.int64)
                        ok_w = iso_valid[w_u]
                        if ok_w.any():
                            sc_w = ((zs_bi[j : j + 1] @ zm_bi_dev[torch.from_numpy(w_u[ok_w]).to(device)].T).squeeze(0) * iso_scale).cpu().numpy()
                            w_acc[m][ok_w] += sc_w
                            w_cnt[m][ok_w] += 1

                # Exact set_logits on c2_top25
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
                    sl_t, _, _, _ = iso_model.score_candidates(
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

        c2_set_out, bi_out, n_c2_sc, n_w_sc = {}, {}, 0, 0
        for m in target_mids:
            c2_set_out[m] = [float(c2_acc[m][i] / c2_cnt[m][i]) if c2_cnt[m][i] > 0 else None for i in range(len(c2_m[m]))]
            bi_c2 = [float(bi_c2_acc[m][i] / bi_c2_cnt[m][i]) if bi_c2_cnt[m][i] > 0 else None for i in range(len(c2_m[m]))]
            bi_w = [float(w_acc[m][i] / w_cnt[m][i]) if w_cnt[m][i] > 0 else None for i in range(len(wide_m[m]))]
            n_c2_sc += sum(v is not None for v in c2_set_out[m])
            n_w_sc += sum(v is not None for v in bi_w)
            bi_out[m] = (bi_c2, bi_w)
        return c2_set_out, bi_out, n_c2_sc, n_w_sc

    iso_c2_main, iso_bi_main, iso_main_cands, iso_main_wcands = _score_iso_mols(main_active, main_c2_map, main_wide_map)
    iso_c2_st = iso_bi_st = iso_st_cands = iso_st_wcands = None
    if st_active is not None:
        iso_c2_st, iso_bi_st, iso_st_cands, iso_st_wcands = _score_iso_mols(st_active, st_c2_map, st_wide_map)

    iso_sec = round(time.time() - t_iso0, 2)
    iso_feats.clear()
    del iso_model, iso_ck, zm_bi_dev, zm_bi_all
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # ---------------- Stage 2: SpecGraphX-AllAdduct across ALL c2 union wide ----------------
    t_sgx0 = time.time()
    def _safe_sgx_feat(s):
        try:
            return sgx_mod.featurize_molecule(s)
        except Exception:
            return None

    if len(all_uniq) > 200:
        ctx_s = mp.get_context("spawn")
        with ctx_s.Pool(4, initializer=w192_mp_worker.init_sgx, initargs=(str(sgx_mod_path),)) as pool:
            sgx_feats = pool.map(w192_mp_worker.feat_sgx, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        sgx_feats = [_safe_sgx_feat(s) for s in all_uniq]
    else:
        sgx_feats = []

    sgx_ck = torch.load(sgx_ckpt_path, map_location="cpu", weights_only=False)
    sgx_model = sgx_mod.SpecGraphXAllAdduct().to(device)
    sgx_model.load_state_dict(sgx_ck["model_state"], strict=True)
    sgx_model.eval()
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

    def _verify_sgx_chunk_equiv():
        feats = [sgx_mod.featurize_molecule(s) for s in test_smis]
        feats = feats * 5  # 20 candidates vs 10+10
        assert all(f is not None for f in feats)
        peaks = torch.zeros((1, sgx_mod.MAX_PEAKS, 2), device=device)
        peaks[0, :3, 0] = torch.tensor([121.028, 138.031, 163.039], device=device)
        peaks[0, :3, 1] = torch.tensor([1.0, 0.4, 0.6], device=device)
        lengths = torch.tensor([3], dtype=torch.long, device=device)
        meta = torch.zeros((1, sgx_mod.META_DIM), device=device)
        adduct = torch.tensor([1], dtype=torch.long, device=device)
        instr = torch.tensor([1], dtype=torch.long, device=device)
        fwd_t = torch.zeros((1, sgx_mod.FWD_BINS), device=device)
        mb_full = _collate_sgx([feats])
        mb_h1 = _collate_sgx([feats[:10]])
        mb_h2 = _collate_sgx([feats[10:]])
        with torch.no_grad():
            def _eval(mb, use_fp16: bool):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_fp16 and device.type == "cuda")):
                    return sgx_model(
                        peaks, lengths, meta, adduct, instr,
                        mb["node_cats"], mb["node_cont"], mb["node_mask"],
                        mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
                        mb["fp_bits"], mb["comp_vec"],
                        cand_mask=mb["cand_mask"], fwd_target=fwd_t, augment=False,
                    )["total"].float().cpu().numpy()[0]
            d32 = float(np.max(np.abs(_eval(mb_full, False) - np.concatenate([_eval(mb_h1, False), _eval(mb_h2, False)]))))
            d16 = float(np.max(np.abs(_eval(mb_full, True) - np.concatenate([_eval(mb_h1, True), _eval(mb_h2, True)]))))
        assert d32 < 1e-4, f"SpecGraphX fp32 chunk diff failed: {d32}"
        assert d16 < 3e-2, f"SpecGraphX fp16 chunk diff failed: {d16}"
        return d32, d16

    sgx_chunk_diff_fp32, sgx_chunk_diff_fp16 = _verify_sgx_chunk_equiv()

    def _score_sgx_mols(active_mids, c2_m, wide_m):
        target_mids = [m for m in active_mids if m in sgx_specs]
        if not target_mids:
            return {}, 0, 0
        c2_len = {m: len(c2_m[m]) for m in target_mids}
        full_lists = {m: (c2_m[m] + wide_m[m]) for m in target_mids}
        acc = {m: np.zeros(len(full_lists[m]), dtype=np.float64) for m in target_mids}
        cnt = {m: np.zeros(len(full_lists[m]), dtype=np.int32) for m in target_mids}

        chunk_tasks = []
        for m in target_mids:
            sps = sgx_specs[m]
            vpos = [pos for pos, s in enumerate(full_lists[m]) if sgx_feats[smi_to_uidx[s]] is not None]
            vfeats = [sgx_feats[smi_to_uidx[full_lists[m][pos]]] for pos in vpos]
            for c0 in range(0, len(vpos), W192_SGX_CHUNK):
                sp_pos = vpos[c0 : c0 + W192_SGX_CHUNK]
                sp_fl = vfeats[c0 : c0 + W192_SGX_CHUNK]
                for sp in sps:
                    chunk_tasks.append((m, sp, sp_pos, sp_fl))

        nb = device.type == "cuda"
        with torch.no_grad():
            for p0 in range(0, len(chunk_tasks), W192_SGX_BS):
                ch = chunk_tasks[p0 : p0 + W192_SGX_BS]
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
                        mb["fp_bits"], mb["comp_vec"],
                        cand_mask=mb["cand_mask"], fwd_target=fts, augment=False,
                    )["total"].float().cpu().numpy()
                for j, (m, _, sub_pos, _) in enumerate(ch):
                    for ci, pos in enumerate(sub_pos):
                        acc[m][pos] += float(sc_np[j, ci])
                        cnt[m][pos] += 1

        out_scores, n_c2_sc, n_w_sc = {}, 0, 0
        for m in target_mids:
            n2 = c2_len[m]
            c2_s = [float(acc[m][i] / cnt[m][i]) if cnt[m][i] > 0 else None for i in range(n2)]
            w_s = [float(acc[m][i] / cnt[m][i]) if cnt[m][i] > 0 else None for i in range(n2, len(full_lists[m]))]
            n_c2_sc += sum(v is not None for v in c2_s)
            n_w_sc += sum(v is not None for v in w_s)
            out_scores[m] = (c2_s, w_s)
        return out_scores, n_c2_sc, n_w_sc

    sgx_main_scores, sgx_main_cands, sgx_main_wcands = _score_sgx_mols(main_active, main_c2_map, main_wide_map)
    sgx_st_scores = sgx_st_cands = sgx_st_wcands = None
    if st_active is not None:
        sgx_st_scores, sgx_st_cands, sgx_st_wcands = _score_sgx_mols(st_active, st_c2_map, st_wide_map)

    sgx_sec = round(time.time() - t_sgx0, 2)
    sgx_feats.clear()
    del sgx_model, sgx_ck
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # ---------------- Pre-filter Widened Candidates for FIORA & Admission ----------------
    def _z_against_c2(c2_vals, w_vals):
        cv = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in c2_vals], dtype=np.float64)
        wv = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in w_vals], dtype=np.float64)
        ok = np.isfinite(cv)
        if int(ok.sum()) < 2 or float(cv[ok].std()) <= 1e-6:
            return np.zeros(len(wv), dtype=np.float64), False
        mu, sd = float(cv[ok].mean()), float(cv[ok].std())
        return np.where(np.isfinite(wv), (wv - mu) / sd, -9.0), True

    def _prefilter_agree2(active_mids, c2_m, wide_m, iso_bi_res, sgx_res):
        cand_map = {}
        passed_wide = {}
        for m in active_mids:
            wlist = wide_m[m]
            if not wlist:
                cand_map[m] = list(c2_m[m])
                passed_wide[m] = []
                continue
            ib_c2, ib_w = iso_bi_res.get(m, ([], []))
            sg_c2, sg_w = sgx_res.get(m, ([], []))
            z_ib, iok = _z_against_c2(ib_c2, ib_w if len(ib_w) == len(wlist) else [None] * len(wlist))
            z_sg, sok = _z_against_c2(sg_c2, sg_w if len(sg_w) == len(wlist) else [None] * len(wlist))
            scr = (0.5 * z_ib if iok else 0.0) + (0.5 * z_sg if sok else 0.0)
            kept = [
                idx for idx in range(len(wlist))
                if (not iok or z_ib[idx] > 0.0) and (not sok or z_sg[idx] > 0.0)
            ]
            kept.sort(key=lambda idx: (-float(scr[idx]), idx))
            kept = kept[:W192_FIORA_WIDE_CAP]
            passed_wide[m] = [(idx, wlist[idx], float(scr[idx])) for idx in kept]
            cand_map[m] = list(c2_m[m]) + [wlist[idx] for idx in kept]
        return cand_map, passed_wide

    main_fiora_map, main_passed_wide = _prefilter_agree2(main_active, main_c2_map, main_wide_map, iso_bi_main, sgx_main_scores)
    st_fiora_map = st_passed_wide = None
    if st_active is not None:
        st_fiora_map, st_passed_wide = _prefilter_agree2(st_active, st_c2_map, st_wide_map, iso_bi_st, sgx_st_scores)

    # ---------------- Stage 3: Dual FIORA 70/30 on c2 + agree2_pos widened ----------------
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
                edge_batch_map = batch.batch[src]
                ptr_off = batch.ptr[edge_batch_map].unsqueeze(1)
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
    ft_ck = torch.load(fiora_ft_ckpt, map_location="cpu", weights_only=False)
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
            ("O=C(O)c1ccccc1OC(=O)C", "[M-H]-", 30.0),
            ("CC(=O)Nc1ccc(O)cc1", "[M-H]-", 35.0),
            ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", "[M+H]+", 25.0),
            ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "[M+H]+", 40.0),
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
            bfp = bout["fragment_probs"].detach().cpu().numpy()
            bsp = bout["segment_ptr"].detach().cpu().numpy()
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

    def entropy_sim(mz1, i1, mz2, i2, tol=W192_FIORA_TOL):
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

    def _featurize_fiora_smi(smi):
        try:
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
            return {
                "mol": m, "sub_w": sw, "x": m.node_features.to(torch.long),
                "edge_index": m.edges.t().contiguous().to(torch.long),
                "edge_type": m.edge_bond_types.to(torch.long),
                "edge_attr": m.bond_features.to(torch.long),
                "edge_elem_comp": m.subgraph_elem_comp.to(torch.float32),
                "sub_left": m.subgraph_idx_left[:, :sw].to(torch.long),
                "sub_right": m.subgraph_idx_right[:, :sw].to(torch.long),
                "slots": slots,
            }
        except Exception:
            return None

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

    def _score_fiora_mols(active_mids, c2_m, cand_map):
        target_mids = [m for m in active_mids if m in fiora_specs]
        if not target_mids:
            return {}, 0, 0
        out_scores = {}
        n_scored = n_failed = 0
        for cs in range(0, len(target_mids), W192_CHUNK_MOLS):
            cmids = target_mids[cs : cs + W192_CHUNK_MOLS]
            csmis = sorted({s for m in cmids for s in cand_map[m]})
            ccache = {}
            for smi in csmis:
                ft = _featurize_fiora_smi(smi)
                if ft is not None:
                    ccache[smi] = ft
                else:
                    n_failed += 1
            queries = sorted({
                (smi, add, ce)
                for m in cmids for smi in cand_map[m] if smi in ccache
                for add, ce, _, _ in fiora_specs[m]
            })
            sim_zs, sim_ft = {}, {}
            with torch.no_grad():
                for s0 in range(0, len(queries), W192_FIORA_BS):
                    ch = queries[s0 : s0 + W192_FIORA_BS]
                    mw = max(ccache[smi]["sub_w"] for smi, _, _ in ch)
                    dlist = []
                    for smi, add, ce in ch:
                        c = ccache[smi]
                        mo = c["mol"]
                        mo.add_metadata({"name": "q", "collision_energy": float(ce), "instrument": "HCD", "precursor_mode": add}, setup_enc, rt_enc)
                        e = c["edge_index"].shape[1]
                        sw = c["sub_w"]
                        sl = torch.full((e, mw), -1, dtype=torch.long)
                        sr = torch.full((e, mw), -1, dtype=torch.long)
                        sl[:, :sw] = c["sub_left"]
                        sr[:, :sw] = c["sub_right"]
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
                sps = fiora_specs[m]
                n2 = len(c2_m[m])
                c2_s, w_s = [], []
                for idx_c, smi in enumerate(cand_map[m]):
                    val = None
                    if smi in ccache:
                        sims = []
                        for add, ce, mz_q, it_q in sps:
                            pm0, pi0 = sim_zs.get((smi, add, ce), (np.zeros(0), np.zeros(0)))
                            pm1, pi1 = sim_ft.get((smi, add, ce), (np.zeros(0), np.zeros(0)))
                            s0 = entropy_sim(mz_q, it_q, pm0, pi0, tol=W192_FIORA_TOL)
                            s1 = entropy_sim(mz_q, it_q, pm1, pi1, tol=W192_FIORA_TOL)
                            sims.append((1.0 - W192_FIORA_FT_WEIGHT) * s0 + W192_FIORA_FT_WEIGHT * s1)
                        if sims:
                            val = float(np.mean(sims))
                            n_scored += 1
                    if idx_c < n2:
                        c2_s.append(val)
                    else:
                        w_s.append(val)
                out_scores[m] = (c2_s, w_s)
            ccache.clear(); sim_zs.clear(); sim_ft.clear(); gc.collect()
        return out_scores, n_scored, n_failed

    fiora_main_scores, fiora_main_cands, fiora_main_fail = _score_fiora_mols(main_active, main_c2_map, main_fiora_map)
    fiora_st_scores = fiora_st_cands = None
    if st_active is not None:
        fiora_st_scores, fiora_st_cands, _ = _score_fiora_mols(st_active, st_c2_map, st_fiora_map)

    fiora_sec = round(time.time() - t_f0, 2)
    del model_zs, model_ft
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # ---------------- Stage 4: Exact Wave-189 tail_slot6_agree2_m10_uni Consensus Fusion ----------------
    def _zscore(vals):
        arr = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in vals], dtype=np.float64)
        ok = np.isfinite(arr)
        if int(ok.sum()) < 2:
            return np.zeros(len(arr), dtype=np.float64), 0
        mu, sd = float(arr[ok].mean()), float(arr[ok].std())
        if sd <= 1e-6:
            return np.zeros(len(arr), dtype=np.float64), int(ok.sum())
        return np.where(ok, (arr - mu) / sd, 0.0), int(ok.sum())

    def _apply_w192_fusion(
        df_orig: pd.DataFrame,
        rows,
        active_set: set,
        wide_m: dict,
        passed_wide: dict,
        iso_c2_scores: dict,
        iso_bi_scores: dict,
        sgx_scores: dict,
        fiora_scores: dict,
        out_path: Path,
        backup_path: Path | None,
        tag: str,
        shielded_cnt: int,
    ) -> dict:
        new_preds = []
        n_reranked = n_r1_moved = n_top5_changed_by_wide = n_adm_mols = n_adm_cands = 0
        n_3fam = n_2fam = n_1fam = 0

        for mid, cands, sep, raw_s in rows:
            top25 = cands[:25]
            n2 = len(top25)
            if mid not in active_set or n2 < 3:
                new_preds.append(raw_s)
                continue

            # Step 4A: Exact Wave-187 consensus inside c2_top25 -> ord_r
            zi_c2, ni_c2 = _zscore(iso_c2_scores.get(mid, []))
            sg_c2, sg_w_full = sgx_scores.get(mid, ([], []))
            zs_c2, ns_c2 = _zscore(sg_c2)
            f_c2, f_w_kept = fiora_scores.get(mid, ([], []))
            zf_c2, nf_c2 = _zscore(f_c2)

            iok_r = (ni_c2 >= 2) and (len(zi_c2) == n2) and (float(np.std(zi_c2)) > 1e-8)
            sok_r = (ns_c2 >= 2) and (len(zs_c2) == n2) and (float(np.std(zs_c2)) > 1e-8)
            fok_r = (nf_c2 >= 2) and (len(zf_c2) == n2) and (float(np.std(zf_c2)) > 1e-8)
            n_fams = int(iok_r) + int(sok_r) + int(fok_r)
            if n_fams == 0:
                new_preds.append(raw_s)
                continue
            if n_fams == 3:
                n_3fam += 1
            elif n_fams == 2:
                n_2fam += 1
            else:
                n_1fam += 1

            prior_c2 = np.array([1.0 / (r + 1.0) for r in range(n2)], dtype=np.float64)
            sc_r = prior_c2 + (W192_W_ISO * zi_c2 if iok_r else 0.0) + (W192_W_SGX * zs_c2 if sok_r else 0.0) + (W192_W_FIORA * zf_c2 if fok_r else 0.0)
            prom = 0
            bk = 1 + int(np.argmax(sc_r[1:]))
            if sc_r[bk] > sc_r[0]:
                diffs = [z[bk] - z[0] for z, ok in ((zi_c2, iok_r), (zs_c2, sok_r), (zf_c2, fok_r)) if ok]
                if len(diffs) >= 2 and sum(1 for dv in diffs if dv >= W192_CONSENSUS_TAU) >= 2 and min(diffs) >= W192_SOFT_FLOOR:
                    prom = bk
            rem_r = [i for i in range(n2) if i != prom]
            ord_r = [prom] + [rem_r[j] for j in sorted(range(len(rem_r)), key=lambda j: (-float(sc_r[rem_r[j]]), j))]
            if n_fams < 2:
                assert ord_r[0] == 0, "Single-family row moved Rank 1!"

            # Step 4B: Admit up to W192_MAX_ADD agree2_pos widened candidates into slots 6..25
            pw_items = passed_wide.get(mid, [])
            ib_c2, ib_w_full = iso_bi_scores.get(mid, ([], []))
            adm_smis, adm_ib, adm_sg, adm_fi = [], [], [], []
            if pw_items and wide_m.get(mid):
                zf_w_arr, fok_n = _z_against_c2(f_c2, f_w_kept if len(f_w_kept) == len(pw_items) else [None] * len(pw_items))
                for k_pos, (orig_w_idx, w_smi, _scr) in enumerate(pw_items):
                    has_fi = (len(f_w_kept) == len(pw_items)) and (f_w_kept[k_pos] is not None) and np.isfinite(float(f_w_kept[k_pos]))
                    if fok_n and has_fi and zf_w_arr[k_pos] <= -0.25:
                        continue
                    adm_smis.append(w_smi)
                    adm_ib.append(ib_w_full[orig_w_idx] if orig_w_idx < len(ib_w_full) else None)
                    adm_sg.append(sg_w_full[orig_w_idx] if orig_w_idx < len(sg_w_full) else None)
                    adm_fi.append(f_w_kept[k_pos] if k_pos < len(f_w_kept) else None)
                    if len(adm_smis) >= W192_MAX_ADD:
                        break

            if adm_smis:
                n_adm_mols += 1
                n_adm_cands += len(adm_smis)
                pool_smis = list(top25) + adm_smis
                ib_vec = (list(ib_c2) if len(ib_c2) == n2 else [None] * n2) + adm_ib
                sg_vec = (list(sg_c2) if len(sg_c2) == n2 else [None] * n2) + adm_sg
                fi_vec = (list(f_c2) if len(f_c2) == n2 else [None] * n2) + adm_fi
                zi, ni = _zscore(ib_vec)
                zs, ns = _zscore(sg_vec)
                zf, nf = _zscore(fi_vec)
                iok = (ni >= 2) and (float(np.std(zi)) > 1e-8)
                sok = (ns >= 2) and (float(np.std(zs)) > 1e-8)
                fok = (nf >= 2) and (float(np.std(zf)) > 1e-8)
                prior = np.empty(len(pool_smis), dtype=np.float64)
                prior[:n2] = [1.0 / (r + 1.0) for r in range(n2)]
                prior[n2:] = W192_PRIOR_NEW
                sc = prior + (W192_W_ISO * zi if iok else 0.0) + (W192_W_SGX * zs if sok else 0.0) + (W192_W_FIORA * zf if fok else 0.0)

                top_c2_ord = ord_r[: W192_SLOT_FLOOR - 1]
                tail_pool = [p for p in ord_r[W192_SLOT_FLOOR - 1 :]] + list(range(n2, len(pool_smis)))
                tail_ord = sorted(tail_pool, key=lambda p: (-float(sc[p]), p))
                final_pos = top_c2_ord + tail_ord
                reordered = [pool_smis[p] for p in final_pos][:25]
                if reordered[: min(5, n2)] != [top25[p] for p in ord_r[: min(5, n2)]]:
                    n_top5_changed_by_wide += 1
            else:
                reordered = [top25[i] for i in ord_r]

            if reordered != top25:
                n_reranked += 1
                if reordered[0] != top25[0]:
                    n_r1_moved += 1
            new_preds.append(sep.join(reordered))

        new_df = df_orig.copy()
        new_df[col] = new_preds
        assert new_df["molecule_id"].tolist() == df_orig["molecule_id"].tolist(), "molecule_id order changed"
        for s_row in new_df[col]:
            parts = [x.strip() for x in re.split(r"[; ]", s_row.strip()) if x.strip()]
            assert 1 <= len(parts) <= 25 and len(parts) == len(set(parts)), f"Invalid row: len={len(parts)}"

        tmp_path = out_path.with_name(f"{out_path.name}.w192.tmp.csv")
        new_df.to_csv(tmp_path, index=False)
        assert pd.read_csv(tmp_path, dtype=str, keep_default_na=False).equals(new_df), "CSV roundtrip mismatch"
        if backup_path is not None and out_path.is_file():
            shutil.copyfile(out_path, backup_path)
        os.replace(tmp_path, out_path)

        return {
            "tag": tag,
            "status": "written",
            "n_rows": len(df_orig),
            "n_active_mols": len(active_set),
            "n_shielded": shielded_cnt,
            "n_3fam": n_3fam,
            "n_2fam": n_2fam,
            "n_1fam": n_1fam,
            "reranked": n_reranked,
            "r1_moved": n_r1_moved,
            "admitted_mols": n_adm_mols,
            "admitted_cands": n_adm_cands,
            "top5_changed_by_wide": n_top5_changed_by_wide,
        }

    aud = _apply_w192_fusion(
        df_orig=sub_orig, rows=main_rows, active_set=set(main_active),
        wide_m=main_wide_map, passed_wide=main_passed_wide,
        iso_c2_scores=iso_c2_main, iso_bi_scores=iso_bi_main,
        sgx_scores=sgx_main_scores, fiora_scores=fiora_main_scores,
        out_path=sub_p, backup_path=Path("/kaggle/working/submission_pre_w192.csv"),
        tag=("rerun" if is_rerun else "commit_main"), shielded_cnt=main_shielded,
    )
    aud.update({
        "device": str(device),
        "pc_wide_mols": pc_wide_mols,
        "pc_wide_max_cands": pc_wide_max_cands,
        "lib_shield_tau": W192_LIB_SHIELD_TAU,
        "slot_floor": W192_SLOT_FLOOR,
        "max_add": W192_MAX_ADD,
        "prior_new": W192_PRIOR_NEW,
        "fiora_wide_cap": W192_FIORA_WIDE_CAP,
        "iso_equiv_max_diff": iso_equiv_max_diff,
        "sgx_chunk_diff_fp32": sgx_chunk_diff_fp32,
        "sgx_chunk_diff_fp16": sgx_chunk_diff_fp16,
        "fiora_zs_batch_diff": fiora_zs_batch_diff,
        "fiora_ft_batch_diff": fiora_ft_batch_diff,
        "iso_seconds": iso_sec,
        "sgx_seconds": sgx_sec,
        "fiora_seconds": fiora_sec,
        "total_seconds": round(time.time() - t_cell0, 2),
    })

    # ---------------- Stage 5: Commit-Time Self-Test (IS_RERUN == False) ----------------
    if not is_rerun:
        with tempfile.TemporaryDirectory(prefix="w192_st_") as td:
            tdp = Path(td)
            st_aud = _apply_w192_fusion(
                df_orig=st_df, rows=st_rows, active_set=set(st_active),
                wide_m=st_wide_map, passed_wide=st_passed_wide,
                iso_c2_scores=iso_c2_st, iso_bi_scores=iso_bi_st,
                sgx_scores=sgx_st_scores, fiora_scores=fiora_st_scores,
                out_path=tdp / "submission.csv", backup_path=None,
                tag="commit_selftest_3fam_pcwide", shielded_cnt=0,
            )
            assert st_aud["status"] == "written" and st_aud["reranked"] >= 1, st_aud
            assert st_aud["admitted_mols"] >= 1 and st_aud["admitted_cands"] >= 1, st_aud
            assert st_aud["top5_changed_by_wide"] == 0, st_aud

            fb2_aud = _apply_w192_fusion(
                df_orig=st_df, rows=st_rows, active_set=set(st_active),
                wide_m=st_wide_map, passed_wide=st_passed_wide,
                iso_c2_scores=iso_c2_st, iso_bi_scores=iso_bi_st,
                sgx_scores=sgx_st_scores, fiora_scores={},
                out_path=tdp / "submission_fb2.csv", backup_path=None,
                tag="commit_selftest_nonfiora_2of2", shielded_cnt=0,
            )
            assert fb2_aud["status"] == "written" and fb2_aud["reranked"] >= 1 and fb2_aud["admitted_mols"] >= 1, fb2_aud

            fb1_aud = _apply_w192_fusion(
                df_orig=st_df, rows=st_rows, active_set=set(st_active),
                wide_m={}, passed_wide={},
                iso_c2_scores=iso_c2_st, iso_bi_scores={},
                sgx_scores={}, fiora_scores={},
                out_path=tdp / "submission_fb1.csv", backup_path=None,
                tag="commit_selftest_1fam_keep1", shielded_cnt=0,
            )
            assert fb1_aud["status"] == "written" and fb1_aud["r1_moved"] == 0 and fb1_aud["reranked"] >= 1, fb1_aud

            aud["commit_selftest_3fam_pcwide"] = st_aud
            aud["commit_selftest_nonfiora_2of2"] = fb2_aud
            aud["commit_selftest_1fam_keep1"] = fb1_aud

    Path("/kaggle/working/w192_audit.json").write_text(json.dumps(aud, indent=2) + "\n")
    print("[w192]", json.dumps(aud), flush=True)


if W192_ON:
    try:
        _run_w192_3fam_pcwide_cell()
    except Exception as _exc:
        import traceback
        traceback.print_exc()
        if not globals().get("IS_RERUN"):
            raise
        print(f"[w192] failed in scoring rerun: Cosmorin 0.532 submission.csv kept ({_exc!r})", flush=True)
'''


def _compress_cell(src: str, tag: str) -> dict:
    compile(src, f"{tag}.py", "exec")
    b85 = base64.b85encode(lzma.compress(src.encode("utf-8"))).decode("ascii")
    packed = (
        f"# ===== {tag} (lzma+b85 packed cleanly under 1MB Kaggle limit) =====\n"
        f"import base64 as _w192_b64, lzma as _w192_lz\n"
        f"exec(_w192_lz.decompress(_w192_b64.b85decode({b85!r})).decode('utf-8'))\n"
    )
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in packed.splitlines()],
    }


def build(
    cosmorin_dump: Path,
    out_dir: Path,
    owner: str = DEFAULT_OWNER,
    weights_dataset: str | None = None,
) -> None:
    if weights_dataset is None:
        weights_dataset = f"{owner}/enveda-075-phase3-weights-v3"
    compile(W192_3FAM_PCWIDE_CELL, "w192_3fam_pcwide.py", "exec")

    raw_obj = json.loads(cosmorin_dump.read_text())
    meta_src = raw_obj["metadata"]
    nb = json.loads(raw_obj["blob"]["source"])

    code_indices = [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
    assert len(code_indices) == 41, f"Expected 41 code cells in Cosmorin base, got {len(code_indices)}"
    idx_cell5 = code_indices[5]
    idx_neon17 = code_indices[39]
    idx_proof = code_indices[40]
    assert idx_proof > idx_neon17

    nb["cells"][idx_cell5] = patch_frozen_pc_wide_cell(nb["cells"][idx_cell5])
    c_neon_src = "".join(nb["cells"][idx_neon17]["source"])
    assert "run_neon17_e160_12arch_fdb_fusion" in c_neon_src
    c_proof_src = "".join(nb["cells"][idx_proof]["source"])
    assert "000-v66ag-proof.json" in c_proof_src

    new_cells = (
        nb["cells"][:idx_neon17]
        + [_compress_cell(c_neon_src, "cosmorin_cell39_neon17_12arch_fdb")]
        + [_compress_cell(W192_3FAM_PCWIDE_CELL, "w192_phase3c_pcwide_3family")]
        + nb["cells"][idx_neon17 + 1 :]
    )
    nb["cells"] = new_cells

    datasets = list(meta_src["dataset_data_sources"])
    for extra in ("ahmedberatozer/casmi26-fiora-os-v1", weights_dataset):
        if extra not in datasets:
            datasets.append(extra)
    assert len(datasets) == 26, len(datasets)

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_txt = json.dumps(nb, separators=(",", ":"))
    assert len(nb_txt.encode("utf-8")) < 1_000_000, f"Notebook too large: {len(nb_txt.encode('utf-8'))} bytes"
    (out_dir / "run.ipynb").write_text(nb_txt)
    kmeta = {
        "id": f"{owner}/enveda-075-w192-phase3c-pcwide",
        "title": "enveda-075-w192-phase3c-pcwide",
        "code_file": "run.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": datasets,
        "kernel_sources": list(meta_src.get("kernel_data_sources") or []),
        "competition_sources": list(meta_src.get("competition_data_sources") or []),
        "model_sources": [],
        "docker_image": meta_src["docker_image"],
        "machine_shape": meta_src.get("machine_shape", "NvidiaTeslaT4"),
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(kmeta, indent=2) + "\n")
    print(
        f"Built {out_dir / 'run.ipynb'} (owner={owner}, weights={weights_dataset}, cells={len(new_cells)}, "
        f"bytes={len(nb_txt.encode('utf-8'))}, datasets={len(datasets)})",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cosmorin-dump", type=Path, default=DEFAULT_COSMORIN_DUMP)
    p.add_argument("--owner", type=str, default=DEFAULT_OWNER)
    p.add_argument("--weights-dataset", type=str, default=None)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    build(args.cosmorin_dump, args.out_dir, owner=args.owner, weights_dataset=args.weights_dataset)


if __name__ == "__main__":
    main()
