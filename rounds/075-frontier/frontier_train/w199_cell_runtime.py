# ===== Wave-199: 5-Family (2-Seed IsoRankX + 2-Seed SpecGraphX + GraphSpecFormer + Dual FIORA + timsTOF-ICEBERG) + 1.12M ExtLib Shield + w199_4fam pc_wide =====
W199_ON = True
W199_R1_POLICY = "keep1"  # "keep1" or "uni5_shield"
W199_R1_TAU = 0.15
W199_R1_MARGIN = 0.15
W199_LIB_SHIELD_TAU = 0.80

W199_W_GSF = 0.30
W199_W_SGX = 0.25
W199_W_ISO = 0.25
W199_W_FIORA = 0.20
W199_W_LOG = 1.00

W199_TIMS_WEIGHT = 0.25
W199_TIMS_TOPN = 25
W199_TIMS_ORDER = "4fam"
W199_TIMS_MODE = "logrank"

W199_SLOT_FLOOR = 6
W199_WIDE_THR = 0.25
W199_MAX_ADD = 8
W199_FIORA_WIDE_CAP = 20
W199_FIORA_FT_WEIGHT = 0.30
W199_FIORA_TOL = 0.02

W199_TIMS_CUTOFF_HOURS = 8.00
W199_END_HOURS = 8.65
W199_ISO_BS = 64
W199_SGX_BS = 16
W199_SGX_CHUNK = 45
W199_FIORA_BS = 64
W199_CHUNK_MOLS = 40


def _w199_load_mod(name: str, path: str):
    import importlib.util
    import sys
    from pathlib import Path

    parent_dir = str(Path(path).resolve().parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    sp = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def _run_w199_cell():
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

    worker_py = Path("/tmp/w199_mp_worker.py")
    worker_py.write_text(
        "\n".join([
            "import importlib.util, os, sys",
            "_MODS = {}",
            "def _load(name, path):",
            "    parent = os.path.dirname(os.path.abspath(path))",
            "    if parent not in sys.path:",
            "        sys.path.insert(0, parent)",
            "    sp = importlib.util.spec_from_file_location(name, path)",
            "    mod = importlib.util.module_from_spec(sp)",
            "    sp.loader.exec_module(mod)",
            "    return mod",
            "def init_iso(mod_path):",
            "    _MODS['iso'] = _load('w199_iso_pool', mod_path)",
            "def feat_iso(smi):",
            "    try:",
            "        return _MODS['iso'].featurize_molecule(smi)",
            "    except Exception:",
            "        return None",
            "def init_sgx(mod_path):",
            "    _MODS['sgx'] = _load('w199_sgx_pool', mod_path)",
            "def feat_sgx(smi):",
            "    try:",
            "        return _MODS['sgx'].featurize_molecule(smi)",
            "    except Exception:",
            "        return None",
            "def init_gsf(mod_path):",
            "    _MODS['gsf'] = _load('w199_gsf_pool', mod_path)",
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
            "",
        ]),
        encoding="utf-8",
    )
    if "/tmp" not in sys.path:
        sys.path.insert(0, "/tmp")
    import w199_mp_worker

    w199_mp_worker = importlib.reload(w199_mp_worker)

    import torch
    import torch.nn.functional as F

    warnings.filterwarnings("ignore")
    t_cell0 = time.time()
    nb_t0 = globals().get("NB_T0")
    is_rerun = bool(globals().get("IS_RERUN"))
    if isinstance(nb_t0, (int, float)):
        left = W199_END_HOURS * 3600.0 - (time.time() - float(nb_t0))
        if left < 360.0:
            print(f"[w199] skipped: only {left:.1f}s budget left", flush=True)
            return

    def _find_one(filename: str, must_contain: str | None = None, max_depth: int = 7) -> Path:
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

    iso_s2_path = _find_one("best_isorankx_s2.pt", "phase3-weights-v4")
    iso_s3_path = _find_one("best_isorankx_s3.pt", "phase3-weights-v4")
    iso_mod_path = _find_one("isorankx_model.py", "phase3-weights-v4")
    sgx_s1_path = _find_one("best_sgx_w174.pt", "phase3-weights-v4")
    sgx_s2_path = _find_one("best_sgx_w193c_s2.pt", "phase3-weights-v4")
    sgx_mod_path = _find_one("specgraphx_model.py", "phase3-weights-v4")
    gsf_ckpt_path = _find_one("best_gsf_w195b_s2026.pt", "phase3-weights-v4")
    gsf_mod_path = _find_one("graphspecformer_model.py", "phase3-weights-v4")
    fiora_zs_state = _find_one("fiora_OS_v1.0.0_state.pt", "casmi26-fiora-os-v1")
    fiora_ft_ckpt = _find_one("best_fiora_casmi26.pt", "phase3-weights-v4")
    ice_ft_path = _find_one("ice_ft.py", "casmi26-timstof-iceberg")
    fiora_root = fiora_zs_state.resolve().parent.parent

    iso_mod = _w199_load_mod("w199_isorankx_model", str(iso_mod_path))
    sgx_mod = _w199_load_mod("w199_specgraphx_model", str(sgx_mod_path))
    gsf_mod = _w199_load_mod("w199_graphspecformer_model", str(gsf_mod_path))

    site_dir = Path("/tmp/fiora_site")
    site_dir.mkdir(parents=True, exist_ok=True)
    pure_whls = [str(w) for w in sorted(fiora_root.rglob("*.whl")) if "py3-none-any" in w.name]
    if pure_whls and not (site_dir / ".w199_ok").is_file():
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(site_dir), *pure_whls],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"FIORA wheel install failed: {r.stderr[-400:]}")
        (site_dir / ".w199_ok").write_text("ok\n")
    if str(site_dir) not in sys.path:
        sys.path.insert(0, str(site_dir))

    fm_hits = sorted(fiora_root.rglob("FioraModel.py"), key=lambda p: (len(p.parts), str(p)))
    assert fm_hits, f"FioraModel.py missing under {fiora_root}"
    fiora_src_dir = str(fm_hits[0].resolve().parent.parent.parent)
    if fiora_src_dir not in sys.path:
        sys.path.insert(0, fiora_src_dir)

    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    def _key14(smi: str):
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
    test_parquet_path = Path(str(comp)) / "test.parquet"
    te = pd.read_parquet(
        test_parquet_path,
        columns=[
            "molecule_id", "adduct", "ionization_mode", "instrument_type",
            "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
        ],
    )

    iso_specs, sgx_specs, gsf_specs, fiora_specs = {}, {}, {}, {}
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
        print("[w199] WARNING: pc_wide_lists.json missing in rerun -> c2_only KEEP1 fallback", flush=True)

    pc_wide_mols = len(pc_wide_raw)
    pc_wide_max_cands = max((len(v) for v in pc_wide_raw.values()), default=0)
    if not is_rerun:
        assert pc_wide_mols >= 1 and pc_wide_max_cands >= 50, (pc_wide_mols, pc_wide_max_cands)

    sub_p = Path("/kaggle/working/submission.csv")
    sub_orig = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub_orig.columns else "predicted_smiles"

    def _build_mol_inputs(df_sub, lib_map, ext_map, apex_moved):
        rows, active, c2_map, wide_map, keep_n_map = [], [], {}, {}, {}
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
            is_lib = lib_map.get(mid, 0.0) >= W199_LIB_SHIELD_TAU
            is_apex_r1 = mid in apex_moved
            if len(top25) >= 3 and (mid in iso_specs or mid in sgx_specs or mid in gsf_specs or mid in fiora_specs):
                if is_lib or ex_t1 or is_apex_r1:
                    if is_lib:
                        n_lib_shielded += 1
                    if ex_t1 or is_apex_r1:
                        n_extlib_shielded += 1
                    wide_map[mid] = []
                else:
                    active.append(mid)
                    keep_n_map[mid] = 2 if ex_t2 else 1
                    if ex_t2:
                        n_t2_keep2 += 1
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
        return rows, c2_map, wide_map, active, keep_n_map, n_lib_shielded, n_extlib_shielded, n_t2_keep2

    main_res = _build_mol_inputs(sub_orig, lib_max_default, extlib_scores_default, apex_r1_moved_default)
    main_rows, main_c2_map, main_wide_map, main_active, main_keep_n, main_lib_sh, main_ext_sh, main_t2_k2 = main_res

    st_df = None
    st_rows = st_c2_map = st_wide_map = st_active = st_keep_n = None
    if not is_rerun:
        elig_ids = set(iso_specs) & set(sgx_specs) & set(gsf_specs) & set(fiora_specs) & {m for m, v in pc_wide_raw.items() if len(v) >= 50}
        st_df = sub_orig[
            sub_orig["molecule_id"].astype(str).isin(elig_ids)
            & sub_orig[col].map(lambda s: len([x for x in re.split(r"[; ]", str(s).strip()) if x]) >= 6)
        ].head(8).copy()
        assert len(st_df) >= 1, "No active visible molecules found for Wave-199 commit selftest"
        st_rows, st_c2_map, st_wide_map, st_active, st_keep_n, _, _, _ = _build_mol_inputs(st_df, {}, {}, set())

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
    print(f"[w199] active_main={len(main_active)} (lib_sh={main_lib_sh}, ext_sh={main_ext_sh}, t2_k2={main_t2_k2}), st={len(st_active or [])}, uniq_smis={len(all_uniq)}", flush=True)

    test_smis = [
        "Cc1ccc(C(=O)O)cc1",
        "CC(=O)Nc1ccc(O)cc1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    ]

    # ---------------- Stage 1: 2-Seed IsoRankX (s2 + s3) ----------------
    t_iso0 = time.time()
    if len(all_uniq) > 200:
        with mp.get_context("spawn").Pool(4, initializer=w199_mp_worker.init_iso, initargs=(str(iso_mod_path),)) as pool:
            iso_feats = pool.map(w199_mp_worker.feat_iso, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        w199_mp_worker.init_iso(str(iso_mod_path))
        iso_feats = [w199_mp_worker.feat_iso(s) for s in all_uniq]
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
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
                for p0 in range(0, len(spec_items), W199_ISO_BS):
                    ch = spec_items[p0 : p0 + W199_ISO_BS]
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

    def _blend_iso(res_a, res_b):
        c2a, bia = res_a
        c2b, bib = res_b
        mids = sorted(set(c2a) | set(c2b))
        c2_res, bi_res = {}, {}
        for m in mids:
            c2_res[m] = _mean_lists(c2a.get(m), c2b.get(m))
            ac, aw = bia.get(m, (None, None))
            bc, bw = bib.get(m, (None, None))
            bi_res[m] = (_mean_lists(ac, bc), _mean_lists(aw, bw))
        return c2_res, bi_res

    iso_s2_equiv, iso_s2_main, iso_s2_st = _run_iso_ckpt(iso_s2_path)
    iso_s3_equiv, iso_s3_main, iso_s3_st = _run_iso_ckpt(iso_s3_path)
    iso_c2_main, iso_bi_main = _blend_iso(iso_s2_main, iso_s3_main)
    iso_c2_st, iso_bi_st = _blend_iso(iso_s2_st, iso_s3_st) if st_active is not None else (None, None)
    iso_sec = round(time.time() - t_iso0, 2)
    iso_feats.clear()
    gc.collect()

    # ---------------- Stage 2: 2-Seed SpecGraphX-AllAdduct (w174 + w193c_s2) ----------------
    t_sgx0 = time.time()
    if len(all_uniq) > 200:
        with mp.get_context("spawn").Pool(4, initializer=w199_mp_worker.init_sgx, initargs=(str(sgx_mod_path),)) as pool:
            sgx_feats = pool.map(w199_mp_worker.feat_sgx, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        w199_mp_worker.init_sgx(str(sgx_mod_path))
        sgx_feats = [w199_mp_worker.feat_sgx(s) for s in all_uniq]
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
        sgx_ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
                for c0 in range(0, len(vpos), W199_SGX_CHUNK):
                    sp_pos, sp_fl = vpos[c0 : c0 + W199_SGX_CHUNK], vfeats[c0 : c0 + W199_SGX_CHUNK]
                    for sp in sgx_specs[m]:
                        chunk_tasks.append((m, sp, sp_pos, sp_fl))
            nb = device.type == "cuda"
            with torch.no_grad():
                for p0 in range(0, len(chunk_tasks), W199_SGX_BS):
                    ch = chunk_tasks[p0 : p0 + W199_SGX_BS]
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
        with mp.get_context("spawn").Pool(4, initializer=w199_mp_worker.init_gsf, initargs=(str(gsf_mod_path),)) as pool:
            gsf_feats = pool.map(w199_mp_worker.feat_gsf, all_uniq, chunksize=256)
    elif len(all_uniq) > 0:
        w199_mp_worker.init_gsf(str(gsf_mod_path))
        gsf_feats = [w199_mp_worker.feat_gsf(s) for s in all_uniq]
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

    gsf_ck = torch.load(gsf_ckpt_path, map_location="cpu", weights_only=False)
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

    # Chunk-independence parity strictly in FP32 (< 1e-4)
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

    # ---------------- Helper Normalization & w199_4fam pc_wide Screening ----------------
    def _zscore(vals):
        arr = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in vals], dtype=np.float64)
        ok = np.isfinite(arr)
        if int(ok.sum()) < 2:
            return np.zeros(len(arr), dtype=np.float64), 0
        mu, sd = float(arr[ok].mean()), float(arr[ok].std())
        if sd <= 1e-6:
            return np.zeros(len(arr), dtype=np.float64), 0
        return np.where(ok, (arr - mu) / sd, 0.0), int(ok.sum())

    def _z_against_c2(c2_vals, w_vals):
        cv = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in c2_vals], dtype=np.float64)
        wv = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in w_vals], dtype=np.float64)
        ok = np.isfinite(cv)
        if int(ok.sum()) < 2 or float(cv[ok].std()) <= 1e-6:
            return np.full(len(wv), -9.0, dtype=np.float64), False
        mu, sd = float(cv[ok].mean()), float(cv[ok].std())
        return np.where(np.isfinite(wv), (wv - mu) / sd, -9.0), True

    def _prefilter_wide_4fam(active_mids, c2_m, wide_m, iso_bi_res, sgx1_res, sgx2_res, gsf_res):
        cand_map, passed_wide = {}, {}
        for m in active_mids:
            wlist = wide_m[m]
            if not wlist:
                cand_map[m], passed_wide[m] = list(c2_m[m]), []
                continue
            ib_c2, ib_w = iso_bi_res.get(m, ([], []))
            s1_c2, s1_w = sgx1_res.get(m, ([], []))
            s2_c2, s2_w = sgx2_res.get(m, ([], []))
            gs_c2, gs_w = gsf_res.get(m, ([], []))

            z_ib, iok = _z_against_c2(ib_c2, ib_w if len(ib_w) == len(wlist) else [None] * len(wlist))
            z_s1, s1ok = _z_against_c2(s1_c2, s1_w if len(s1_w) == len(wlist) else [None] * len(wlist))
            z_s2, s2ok = _z_against_c2(s2_c2, s2_w if len(s2_w) == len(wlist) else [None] * len(wlist))
            z_gs, gok = _z_against_c2(gs_c2, gs_w if len(gs_w) == len(wlist) else [None] * len(wlist))

            sok = s1ok or s2ok
            if not (iok and sok and gok):
                cand_map[m], passed_wide[m] = list(c2_m[m]), []
                continue
            if s1ok and s2ok:
                z_sg = 0.5 * (z_s1 + z_s2)
            elif s1ok:
                z_sg = z_s1
            else:
                z_sg = z_s2

            kept = [idx for idx in range(len(wlist)) if (z_sg[idx] >= W199_WIDE_THR) and (z_ib[idx] >= W199_WIDE_THR) and (z_gs[idx] >= W199_WIDE_THR)]
            scr = 0.35 * z_gs + 0.35 * z_sg + 0.20 * z_ib
            kept.sort(key=lambda idx: (-float(scr[idx]), idx))
            kept = kept[:W199_FIORA_WIDE_CAP]
            passed_wide[m] = [(idx, wlist[idx], float(scr[idx])) for idx in kept]
            cand_map[m] = list(c2_m[m]) + [wlist[idx] for idx in kept]
        return cand_map, passed_wide

    main_fiora_map, main_passed_wide = _prefilter_wide_4fam(main_active, main_c2_map, main_wide_map, iso_bi_main, sgx1_main_scores, sgx2_main_scores, gsf_main_scores)
    st_fiora_map = st_passed_wide = None
    if st_active is not None:
        st_fiora_map, st_passed_wide = _prefilter_wide_4fam(st_active, st_c2_map, st_wide_map, iso_bi_st, sgx1_st_scores, sgx2_st_scores, gsf_st_scores)

    # ---------------- Stage 4: Dual FIORA 70/30 ----------------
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

    def entropy_sim(mz1, i1, mz2, i2, tol=W199_FIORA_TOL):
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
        if not merged:
            return 0.0
        ma, mb, mm_v = a[~ua], b[~used], np.asarray(merged, dtype=np.float64)
        s = 0.0
        if len(ma): s -= float(np.sum(ma * np.log2(ma)))
        if len(mb): s -= float(np.sum(mb * np.log2(mb)))
        return max(0.0, float(1.0 - (s - float(np.sum(mm_v * np.log2(mm_v)))) * 0.5))

    def _probs_to_spec(probs, slots):
        nz = np.flatnonzero(probs > 1e-4)
        if not len(nz):
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        mzs, its = np.asarray([slots[i // m_stride][i % m_stride] for i in nz], dtype=np.float64), probs[nz].astype(np.float64)
        kp = np.isfinite(mzs) & (mzs > 0.0) & np.isfinite(its) & (its > 0.0)
        mzs, its = mzs[kp], its[kp]
        if not len(mzs):
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        o = np.argsort(mzs)
        mzs, its = mzs[o], its[o]
        umz, inv = np.unique(np.round(mzs, 5), return_inverse=True)
        uit = np.zeros(len(umz), dtype=np.float64)
        np.add.at(uit, inv, its)
        tot = float(uit.sum())
        return (umz, uit / tot) if tot > 0.0 else (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64))

    def _featurize_fiora(smi):
        m = Metabolite(smi)
        m.create_molecular_structure_graph()
        m.compute_graph_attributes(node_enc, bond_enc)
        m.fragment_MOL(depth=1)
        slots = [
            [(abs(m.match_fragment_to_ion(ion, d["fragments"][fn]["apex"]) or 0.0)) for d in m.fragment_breaks for fn in ("left", "right")]
            for ion in DEFAULT_MODE_MAP
        ]
        m.add_metadata({"name": "q", "collision_energy": 40.0, "instrument": "HCD", "precursor_mode": "[M+H]+"}, setup_enc, rt_enc)
        d = m.as_geometric_data(with_labels=False)
        return dict(
            mol=m, slots=dict(zip(DEFAULT_MODE_MAP, slots)), x=d.x, edge_index=d.edge_index, edge_type=d.edge_type,
            edge_attr=d.edge_attr, edge_elem_comp=d.edge_elem_comp, sub_left=d.subgraph_idx_left, sub_right=d.subgraph_idx_right,
            sub_w=int(d.subgraph_idx_left.shape[1]),
        )

    def _score_fiora_mols(active_mids, c2_m, cand_map):
        out_scores, n_scored, n_failed = {}, 0, 0
        target_mids = [m for m in active_mids if m in fiora_specs]
        for start in range(0, len(target_mids), W199_CHUNK_MOLS):
            cmids = target_mids[start : start + W199_CHUNK_MOLS]
            smis = sorted({s for m in cmids for s in cand_map[m]})
            ccache = {}
            for s in smis:
                try:
                    ccache[s] = _featurize_fiora(s)
                except Exception:
                    n_failed += 1
            jobs = sorted({(s, sp[0], sp[1]) for m in cmids for sp in fiora_specs[m] for s in cand_map[m] if s in ccache})
            sim_zs, sim_ft = {}, {}
            with torch.no_grad():
                for j0 in range(0, len(jobs), W199_FIORA_BS):
                    ch = jobs[j0 : j0 + W199_FIORA_BS]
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
                            s0 = entropy_sim(mz_q, it_q, pm0, pi0, tol=W199_FIORA_TOL)
                            s1 = entropy_sim(mz_q, it_q, pm1, pi1, tol=W199_FIORA_TOL)
                            sims.append((1.0 - W199_FIORA_FT_WEIGHT) * s0 + W199_FIORA_FT_WEIGHT * s1)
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
    fiora_st_scores = None
    if st_active is not None:
        fiora_st_scores, _, _ = _score_fiora_mols(st_active, st_c2_map, st_fiora_map)

    fiora_sec = round(time.time() - t_f0, 2)
    del model_zs, model_ft
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # ---------------- Stage 5: Pre-tims 4-Family Order + Isolated timsTOF-ICEBERG Subprocess ----------------
    def _compute_4fam_sig(mid: str, n2: int, gsf_m, sgx1_m, sgx2_m, iso_m, fiora_m):
        z_gs, n_gs = _zscore(gsf_m.get(mid, ([], []))[0])
        z_s1, n_s1 = _zscore(sgx1_m.get(mid, ([], []))[0])
        z_s2, n_s2 = _zscore(sgx2_m.get(mid, ([], []))[0])
        z_is, n_is = _zscore(iso_m.get(mid, []))
        z_fi, n_fi = _zscore(fiora_m.get(mid, ([], []))[0])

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
        fok = (n_fi >= 2) and (len(z_fi) == n2) and (float(np.std(z_fi)) > 1e-8)

        ws = (W199_W_GSF if gok else 0.0) + (W199_W_SGX if sok else 0.0) + (W199_W_ISO if iok else 0.0) + (W199_W_FIORA if fok else 0.0)
        if ws <= 0.0:
            return None, [], None
        sig4 = (
            (W199_W_GSF * z_gs if gok else 0.0)
            + (W199_W_SGX * z_sg if sok else 0.0)
            + (W199_W_ISO * z_is if iok else 0.0)
            + (W199_W_FIORA * z_fi if fok else 0.0)
        ) / ws
        fam_vecs = []
        if gok: fam_vecs.append(z_gs)
        if sok: fam_vecs.append(z_sg)
        if iok: fam_vecs.append(z_is)
        if fok: fam_vecs.append(z_fi)
        prior = -np.log(1.0 + np.arange(n2, dtype=np.float64))
        return sig4, fam_vecs, prior + W199_W_LOG * sig4

    def _run_tims_subprocess(target_cands_by_mid: dict[str, list[tuple[int, str]]]):
        t_tm0 = time.time()
        tims_meta = {"ok": False, "skipped": False, "n_cands": 0, "n_pred": 0, "seconds": 0.0, "error": None}
        if not target_cands_by_mid:
            tims_meta["skipped"] = True
            return {}, tims_meta
        if isinstance(nb_t0, (int, float)):
            used_h = (time.time() - float(nb_t0)) / 3600.0
            left_s = W199_END_HOURS * 3600.0 - (time.time() - float(nb_t0))
            if used_h >= W199_TIMS_CUTOFF_HOURS or left_s < 420.0:
                tims_meta["skipped"] = True
                tims_meta["error"] = f"budget_guard(used_h={used_h:.2f}, left_s={left_s:.0f})"
                return {}, tims_meta
            sub_timeout = int(max(600.0, min(2400.0, left_s - 240.0)))
        else:
            sub_timeout = 1800

        rows_in = [(m, int(pos), smi) for m, lst in target_cands_by_mid.items() for pos, smi in lst]
        tims_meta["n_cands"] = len(rows_in)
        in_p = Path("/tmp/w199_tims_in.parquet")
        out_p = Path("/tmp/w199_tims_out.parquet")
        if out_p.is_file():
            out_p.unlink()
        pd.DataFrame(rows_in, columns=["molecule_id", "cand_pos", "smiles"]).to_parquet(in_p, index=False)

        tims_root = ice_ft_path.resolve().parent.parent.parent
        our_dir = Path("/tmp/w199_ice_our")
        fb_dir = Path("/tmp/w199_ice_fb")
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

        sub_py = Path("/tmp/w199_tims_sub.py")
        sub_py.write_text(
            "\n".join([
                "import os, sys, pathlib, time",
                f"if {str(fb_dir)!r} not in sys.path: sys.path.append({str(fb_dir)!r})",
                f"if {str(our_dir)!r} not in sys.path: sys.path.insert(0, {str(our_dir)!r})",
                "import numpy as np, polars as pl, pyarrow.parquet as pq, torch",
                f"TEST = {str(test_parquet_path)!r}",
                f"IN_P = {str(in_p)!r}",
                f"OUT_P = {str(out_p)!r}",
                f"TIMS_ROOT = {str(tims_root)!r}",
                "WD = '/tmp/w199_tims_wd'",
                "os.makedirs(WD + '/spec', exist_ok=True)",
                "MAIN = TIMS_ROOT + '/ice_tree/main'",
                "K_ = TIMS_ROOT + '/ice_tree/kag'",
                "SOTA = TIMS_ROOT + '/ice_tree/sota'",
                "src = open(os.path.join(MAIN, 'prep_spectra.py')).read()",
                "ns = {'np': np, 'K': 64}",
                "exec(src[src.index('def topk'):src.index('metas, Ms, Is')], ns)",
                "topk = ns['topk']",
                "t = pq.read_table(TEST)",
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
                "SH = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+CH2O2-H]-': 44.998201, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M+Cl]-': 34.969402, '[M]+': -0.000549, '[M-H2O+H]+': -17.003289}",
                "q = mt.filter((pl.col('npk') > 0) & pl.col('adduct').is_in(list(SH))).with_columns((pl.col('molecule_id').cast(pl.Utf8) + '@' + pl.col('adduct')).alias('qmol'), (pl.col('precursor_mz') - pl.col('adduct').replace_strict(SH)).alias('_m'))",
                "q.select('sid', 'qmol', 'adduct', 'collision_energy_orig').write_parquet(WD + '/work_queries.parquet')",
                "mm = q.group_by('molecule_id').agg(pl.col('_m').median().alias('m')).rename({'molecule_id': 'mol'}).sort('mol')",
                "cand_df = pl.read_parquet(IN_P).with_columns(pl.col('molecule_id').cast(pl.Utf8))",
                "has = cand_df.join(mm.select('mol').with_row_index('mi').with_columns(pl.col('mi').cast(pl.Int64)), left_on='molecule_id', right_on='mol', how='inner')",
                "sys.path.insert(0, K_); import ice_shim",
                "sys.path.insert(0, SOTA + '/vendor_dgl2'); sys.path.insert(0, SOTA + '/ms-pred/src')",
                "torch.serialization.add_safe_globals([pathlib.PosixPath, (pathlib.PosixPath, 'pathlib.PosixPath')])",
                "from rdkit import Chem as _Chem, RDLogger as _RDL; _RDL.DisableLog('rdApp.*')",
                "from ms_pred.iceberg.joint_model import JointModel",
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
                "IM = JointModel.from_checkpoints(SOTA + '/ice_ckpt/msg_all/gen/best.ckpt', SOTA + '/ice_ckpt/tims_ft3/best.ckpt').to(dev)",
                "IM.eval()",
                "ice, npred, ext = ice_ft.score(has.select(['mi', 'smiles']), mm, IM, lambda s: cache.get(s), lambda a: a in mcommon.ion2onehot_pos, dev=dev)",
                "out = has.select(['molecule_id', 'cand_pos', 'smiles']).with_columns([pl.Series('tims_ft3_ice', ice.astype(np.float64)), pl.Series('tims_ft3_ice_e', ext['ice_e'].astype(np.float64))])",
                "out.write_parquet(OUT_P)",
                "print(f'w199_tims_sub:ok rows={out.height} npred={npred}', flush=True)",
                "",
            ]),
            encoding="utf-8",
        )

        try:
            proc = subprocess.run([sys.executable, str(sub_py)], capture_output=True, text=True, timeout=sub_timeout)
            if proc.returncode != 0 or not out_p.is_file():
                tims_meta["error"] = f"rc={proc.returncode} tail={(proc.stdout + proc.stderr)[-400:]}"
                tims_meta["seconds"] = round(time.time() - t_tm0, 2)
                return {}, tims_meta
            tdf = pd.read_parquet(out_p)
            scores_out = {}
            for m, lst in target_cands_by_mid.items():
                scores_out[m] = {}
            for r in tdf.itertuples(index=False):
                v = float(r.tims_ft3_ice) if r.tims_ft3_ice is not None and np.isfinite(float(r.tims_ft3_ice)) else None
                scores_out.setdefault(str(r.molecule_id), {})[int(r.cand_pos)] = v
                if v is not None:
                    tims_meta["n_pred"] += 1
            tims_meta["ok"] = True
            tims_meta["seconds"] = round(time.time() - t_tm0, 2)
            return scores_out, tims_meta
        except Exception as exc:
            tims_meta["error"] = repr(exc)
            tims_meta["seconds"] = round(time.time() - t_tm0, 2)
            return {}, tims_meta

    tims_target_map = {}
    for m in main_active:
        n2 = len(main_c2_map[m])
        _, _, sc_pre = _compute_4fam_sig(m, n2, gsf_main_scores, sgx1_main_scores, sgx2_main_scores, iso_c2_main, fiora_main_scores)
        if sc_pre is not None and n2 >= 3:
            sel = [0] + sorted(range(1, n2), key=lambda i: (-float(sc_pre[i]), i))[: max(0, W199_TIMS_TOPN - 1)]
            tims_target_map[m] = [(int(i), main_c2_map[m][i]) for i in sel]
    if st_active is not None:
        for m in st_active:
            if m in tims_target_map:
                continue
            n2 = len(st_c2_map[m])
            _, _, sc_pre = _compute_4fam_sig(m, n2, gsf_st_scores, sgx1_st_scores, sgx2_st_scores, iso_c2_st, fiora_st_scores)
            if sc_pre is not None and n2 >= 3:
                sel = [0] + sorted(range(1, n2), key=lambda i: (-float(sc_pre[i]), i))[: max(0, W199_TIMS_TOPN - 1)]
                tims_target_map[m] = [(int(i), st_c2_map[m][i]) for i in sel]

    tims_scores_all, tims_meta = _run_tims_subprocess(tims_target_map)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # ---------------- Stage 6: 5-Family -log(1+r) + w199_4fam pc_wide + Policy + Audit ----------------
    def _apply_w199_fusion(
        df_orig: pd.DataFrame,
        rows,
        active_set: set,
        keep_n_map: dict,
        passed_wide: dict,
        gsf_scores: dict,
        sgx1_scores: dict,
        sgx2_scores: dict,
        iso_c2_scores: dict,
        fiora_scores: dict,
        tims_scores: dict,
        out_path: Path,
        backup_path: Path | None,
        tag: str,
        lib_sh_cnt: int,
        ext_sh_cnt: int,
        t2_k2_cnt: int,
        r1_policy_override: str | None = None,
    ) -> dict:
        pol = r1_policy_override if r1_policy_override is not None else W199_R1_POLICY
        new_preds = []
        n_reranked = n_r1_moved = n_r2_t2_moved = n_top5_changed_by_wide = n_adm_mols = n_adm_cands = n_tims_used = 0

        for mid, cands, sep, raw_s in rows:
            top25 = cands[:25]
            n2 = len(top25)
            if mid not in active_set or n2 < 3:
                new_preds.append(raw_s)
                continue

            sig4, fam_vecs, _ = _compute_4fam_sig(mid, n2, gsf_scores, sgx1_scores, sgx2_scores, iso_c2_scores, fiora_scores)
            if sig4 is None:
                new_preds.append(raw_s)
                continue

            sig = sig4
            t_dict = tims_scores.get(mid, {})
            if t_dict and W199_TIMS_WEIGHT > 0.0:
                sel_pos = sorted(t_dict.keys())
                sel_vals = np.asarray([t_dict[p] if (t_dict[p] is not None and np.isfinite(float(t_dict[p]))) else np.nan for p in sel_pos], dtype=np.float64)
                ok_m = np.isfinite(sel_vals)
                if int(ok_m.sum()) >= 2:
                    fin_i = np.flatnonzero(ok_m)
                    ord_ok = np.argsort(-sel_vals[ok_m], kind="stable")
                    rks = np.full(len(sel_pos), len(sel_pos) + 1.0)
                    rks[fin_i[ord_ok]] = np.arange(1, len(fin_i) + 1, dtype=np.float64)
                    zt_sub, nt_sub = _zscore(-np.log(1.0 + rks))
                    if nt_sub >= 2 and float(np.std(zt_sub)) > 1e-8:
                        zt_full = np.zeros(n2, dtype=np.float64)
                        for kp, cp in enumerate(sel_pos):
                            if 0 <= cp < n2:
                                zt_full[cp] = float(zt_sub[kp])
                        sig = (1.0 - W199_TIMS_WEIGHT) * sig4 + W199_TIMS_WEIGHT * zt_full
                        fam_vecs.append(zt_full)
                        n_tims_used += 1

            prior = -np.log(1.0 + np.arange(n2, dtype=np.float64))
            sc_c2 = prior + W199_W_LOG * sig

            kn = min(n2, int(keep_n_map.get(mid, 1)))
            prom = 0
            if pol == "uni5_shield" and kn == 1 and len(fam_vecs) >= 4:
                bk = 1 + int(np.argmax(sc_c2[1:]))
                if sc_c2[bk] > sc_c2[0] + W199_R1_MARGIN:
                    diffs = [float(fv[bk] - fv[0]) for fv in fam_vecs]
                    if all(d >= W199_R1_TAU for d in diffs):
                        prom = bk

            if prom > 0:
                rem = [i for i in range(n2) if i != prom]
                rem.sort(key=lambda i: (-float(sc_c2[i]), i))
                c2_ord = [prom] + rem
            else:
                locked = list(range(kn))
                rem = list(range(kn, n2))
                rem.sort(key=lambda i: (-float(sc_c2[i]), i))
                c2_ord = locked + rem
            c2_reordered = [top25[i] for i in c2_ord]

            reordered = list(c2_reordered)
            pw_items = passed_wide.get(mid, [])
            if pw_items and n2 > W199_SLOT_FLOOR - 1:
                f_c2, f_w_kept = fiora_scores.get(mid, ([], []))
                zf_w_arr, fok_w = _z_against_c2(f_c2, f_w_kept if len(f_w_kept) == len(pw_items) else [None] * len(pw_items))
                seen_k14 = {k for s in top25 for k in (_key14(s),) if k}
                adm = []
                for k_pos, (_orig_idx, w_smi, base_scr) in enumerate(pw_items):
                    wk = _key14(w_smi)
                    if w_smi in top25 or (wk and wk in seen_k14):
                        continue
                    has_fi = (len(f_w_kept) == len(pw_items)) and (f_w_kept[k_pos] is not None) and np.isfinite(float(f_w_kept[k_pos]))
                    if fok_w and has_fi and zf_w_arr[k_pos] < 0.0:
                        continue
                    w_sc = base_scr + (0.15 * float(zf_w_arr[k_pos]) if (fok_w and has_fi) else 0.0)
                    adm.append((w_sc, w_smi, wk))
                adm.sort(key=lambda t: -t[0])
                adm_kept = adm[:W199_MAX_ADD]
                if adm_kept:
                    n_adm_mols += 1
                    n_adm_cands += len(adm_kept)
                    head_keep = max(kn, W199_SLOT_FLOOR - 1)
                    tail_c2 = [(float(sc_c2[i]), top25[i]) for i in c2_ord[head_keep:]]
                    w_base = -math.log(1.0 + W199_SLOT_FLOOR)
                    tail_w = [(w_base + W199_W_LOG * ws_v, w_s) for ws_v, w_s, _wk in adm_kept]
                    merged_tail = sorted(tail_c2 + tail_w, key=lambda t: -t[0])
                    reordered = (c2_reordered[:head_keep] + [t[1] for t in merged_tail])[:25]
                    if reordered[: min(5, n2)] != c2_reordered[: min(5, n2)]:
                        n_top5_changed_by_wide += 1

            if pol == "keep1":
                assert reordered[0] == top25[0], f"KEEP1 Rank-1 moved on {mid}"
            if kn >= 2 and n2 >= 2 and reordered[1] != top25[1]:
                n_r2_t2_moved += 1
                raise AssertionError(f"Tier-2 Rank-2 moved on {mid}")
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

        tmp_path = out_path.with_name(f"{out_path.name}.w199.tmp.csv")
        new_df.to_csv(tmp_path, index=False)
        assert pd.read_csv(tmp_path, dtype=str, keep_default_na=False).equals(new_df)
        if backup_path is not None and out_path.is_file():
            shutil.copyfile(out_path, backup_path)
        os.replace(tmp_path, out_path)

        return {
            "tag": tag, "status": "written", "r1_policy": pol,
            "n_rows": len(df_orig), "n_active_mols": len(active_set),
            "n_lib_shielded": lib_sh_cnt, "n_extlib_shielded": ext_sh_cnt, "n_t2_keep2": t2_k2_cnt,
            "n_tims_used": n_tims_used,
            "reranked": n_reranked, "r1_moved": n_r1_moved, "r2_t2_moved": n_r2_t2_moved,
            "admitted_mols": n_adm_mols, "admitted_cands": n_adm_cands,
            "top5_changed_by_wide": n_top5_changed_by_wide,
        }

    aud = _apply_w199_fusion(
        df_orig=sub_orig, rows=main_rows, active_set=set(main_active), keep_n_map=main_keep_n,
        passed_wide=main_passed_wide, gsf_scores=gsf_main_scores,
        sgx1_scores=sgx1_main_scores, sgx2_scores=sgx2_main_scores,
        iso_c2_scores=iso_c2_main, fiora_scores=fiora_main_scores, tims_scores=tims_scores_all,
        out_path=sub_p, backup_path=Path("/kaggle/working/submission_pre_w199.csv"),
        tag=("rerun" if is_rerun else "commit_main"),
        lib_sh_cnt=main_lib_sh, ext_sh_cnt=main_ext_sh, t2_k2_cnt=main_t2_k2,
    )
    aud.update({
        "device": str(device),
        "pc_wide_mols": pc_wide_mols, "pc_wide_max_cands": pc_wide_max_cands,
        "weights4": dict(gsf=W199_W_GSF, sgx2=W199_W_SGX, iso=W199_W_ISO, fiora=W199_W_FIORA),
        "w_log": W199_W_LOG, "tims_weight": W199_TIMS_WEIGHT, "tims_topn": W199_TIMS_TOPN,
        "tims_meta": tims_meta,
        "iso_s2_equiv": iso_s2_equiv, "iso_s3_equiv": iso_s3_equiv,
        "sgx_s1_d32": sgx_s1_d32, "sgx_s1_d16": sgx_s1_d16,
        "sgx_s2_d32": sgx_s2_d32, "sgx_s2_d16": sgx_s2_d16,
        "gsf_chunk_diff_fp32": gsf_chunk_diff_fp32,
        "fiora_zs_batch_diff": fiora_zs_batch_diff, "fiora_ft_batch_diff": fiora_ft_batch_diff,
        "iso_seconds": iso_sec, "sgx_seconds": sgx_sec, "gsf_seconds": gsf_sec, "fiora_seconds": fiora_sec,
        "total_seconds": round(time.time() - t_cell0, 2),
    })

    if not is_rerun:
        with tempfile.TemporaryDirectory(prefix="w199_st_") as td:
            tdp = Path(td)
            st_aud = _apply_w199_fusion(
                df_orig=st_df, rows=st_rows, active_set=set(st_active), keep_n_map=st_keep_n,
                passed_wide=st_passed_wide, gsf_scores=gsf_st_scores,
                sgx1_scores=sgx1_st_scores, sgx2_scores=sgx2_st_scores,
                iso_c2_scores=iso_c2_st, fiora_scores=fiora_st_scores, tims_scores=tims_scores_all,
                out_path=tdp / "sub_st5.csv", backup_path=None,
                tag="commit_selftest_5fam_pcwide", lib_sh_cnt=0, ext_sh_cnt=0, t2_k2_cnt=0, r1_policy_override="keep1",
            )
            assert st_aud["r1_moved"] == 0 and st_aud["reranked"] >= 1 and st_aud["top5_changed_by_wide"] == 0, st_aud
            assert st_aud["admitted_cands"] >= 1, st_aud
            assert tims_meta["ok"] is True and st_aud["n_tims_used"] >= 1, (tims_meta, st_aud)

            uni5_aud = _apply_w199_fusion(
                df_orig=st_df, rows=st_rows, active_set=set(st_active), keep_n_map=st_keep_n,
                passed_wide=st_passed_wide, gsf_scores=gsf_st_scores,
                sgx1_scores=sgx1_st_scores, sgx2_scores=sgx2_st_scores,
                iso_c2_scores=iso_c2_st, fiora_scores=fiora_st_scores, tims_scores=tims_scores_all,
                out_path=tdp / "sub_uni5.csv", backup_path=None,
                tag="commit_selftest_uni5_shield", lib_sh_cnt=0, ext_sh_cnt=0, t2_k2_cnt=0, r1_policy_override="uni5_shield",
            )
            assert uni5_aud["r2_t2_moved"] == 0 and uni5_aud["n_tims_used"] >= 1, uni5_aud

            fb4_aud = _apply_w199_fusion(
                df_orig=st_df, rows=st_rows, active_set=set(st_active), keep_n_map=st_keep_n,
                passed_wide=st_passed_wide, gsf_scores=gsf_st_scores,
                sgx1_scores=sgx1_st_scores, sgx2_scores=sgx2_st_scores,
                iso_c2_scores=iso_c2_st, fiora_scores=fiora_st_scores, tims_scores={},
                out_path=tdp / "sub_fb4.csv", backup_path=None,
                tag="commit_selftest_4fam_fallback", lib_sh_cnt=0, ext_sh_cnt=0, t2_k2_cnt=0, r1_policy_override="keep1",
            )
            assert fb4_aud["r1_moved"] == 0 and fb4_aud["reranked"] >= 1 and fb4_aud["n_tims_used"] == 0, fb4_aud

            fb_nf_aud = _apply_w199_fusion(
                df_orig=st_df, rows=st_rows, active_set=set(st_active), keep_n_map=st_keep_n,
                passed_wide=st_passed_wide, gsf_scores=gsf_st_scores,
                sgx1_scores=sgx1_st_scores, sgx2_scores=sgx2_st_scores,
                iso_c2_scores=iso_c2_st, fiora_scores={}, tims_scores={},
                out_path=tdp / "sub_fbnf.csv", backup_path=None,
                tag="commit_selftest_nonfiora_fallback", lib_sh_cnt=0, ext_sh_cnt=0, t2_k2_cnt=0, r1_policy_override="keep1",
            )
            assert fb_nf_aud["r1_moved"] == 0 and fb_nf_aud["reranked"] >= 1 and fb_nf_aud["top5_changed_by_wide"] == 0, fb_nf_aud

            t2_ext = {m: {"cos": 0.75, "tier": "t2"} for m in st_active}
            t2_rows, _, _, t2_act, t2_kn, t2_lsh, t2_esh, t2_cnt = _build_mol_inputs(st_df, {}, t2_ext, set())
            t2_aud = _apply_w199_fusion(
                df_orig=st_df, rows=t2_rows, active_set=set(t2_act), keep_n_map=t2_kn,
                passed_wide=st_passed_wide, gsf_scores=gsf_st_scores,
                sgx1_scores=sgx1_st_scores, sgx2_scores=sgx2_st_scores,
                iso_c2_scores=iso_c2_st, fiora_scores=fiora_st_scores, tims_scores=tims_scores_all,
                out_path=tdp / "sub_t2.csv", backup_path=None,
                tag="commit_selftest_tier2_keep2", lib_sh_cnt=t2_lsh, ext_sh_cnt=t2_esh, t2_k2_cnt=t2_cnt, r1_policy_override="keep1",
            )
            assert t2_aud["r1_moved"] == 0 and t2_aud["r2_t2_moved"] == 0 and t2_aud["reranked"] >= 1, t2_aud

            t1_ext = {m: {"cos": 0.85, "tier": "t1"} for m in st_active}
            t1_rows, _, _, t1_act, t1_kn, t1_lsh, t1_esh, t1_cnt = _build_mol_inputs(st_df, {}, t1_ext, set())
            t1_aud = _apply_w199_fusion(
                df_orig=st_df, rows=t1_rows, active_set=set(t1_act), keep_n_map=t1_kn,
                passed_wide={}, gsf_scores=gsf_st_scores,
                sgx1_scores=sgx1_st_scores, sgx2_scores=sgx2_st_scores,
                iso_c2_scores=iso_c2_st, fiora_scores=fiora_st_scores, tims_scores={},
                out_path=tdp / "sub_t1.csv", backup_path=None,
                tag="commit_selftest_tier1_shield", lib_sh_cnt=t1_lsh, ext_sh_cnt=t1_esh, t2_k2_cnt=t1_cnt, r1_policy_override="keep1",
            )
            assert t1_aud["n_extlib_shielded"] == len(st_active) and t1_aud["reranked"] == 0, t1_aud

            aud["commit_selftest_5fam_pcwide"] = st_aud
            aud["commit_selftest_4fam_fallback"] = fb4_aud
            aud["commit_selftest_nonfiora_fallback"] = fb_nf_aud
            aud["commit_selftest_tier2_keep2"] = t2_aud
            aud["commit_selftest_tier1_shield"] = t1_aud
            aud["commit_selftest_uni5_shield"] = uni5_aud

    Path("/kaggle/working/w199_audit.json").write_text(json.dumps(aud, indent=2) + "\n")
    print("[w199]", json.dumps(aud), flush=True)


if W199_ON:
    try:
        _run_w199_cell()
    except Exception as _exc:
        import traceback
        traceback.print_exc()
        if not globals().get("IS_RERUN"):
            raise
        print(f"[w199] failed in scoring rerun: Cosmorin 0.532 submission.csv kept ({_exc!r})", flush=True)
