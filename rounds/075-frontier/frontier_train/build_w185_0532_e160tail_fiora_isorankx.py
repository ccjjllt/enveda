"""Build Kaggle submission notebook Wave-185:
Cosmorin 0.532 (c2a + neon17_12arch_fdb) + Wave-172 e160-tail (pre-neon17, KEEP1)
+ Orthogonal Consensus-Guarded IsoRankX + FIORA 70/30 (Zero-Shot v1.0.0 + Domain-Adapted FT Ep3).

Offline verified (exact eval_391 match):
- Wave-151 (217 mols): 0.62882 -> 0.67896 (+0.05014, 14 R1 fixed / 2 lost)
- Blind Wave-157 (174 mols): 0.48493 -> 0.53800 (+0.05308, 17 R1 fixed / 6 lost)
"""
from __future__ import annotations

import argparse
import base64
import json
import lzma
import re
from pathlib import Path

DEFAULT_COSMORIN_DUMP = Path(
    "/Users/zhaohuaxiang/.gemini/antigravity-cli/brain/"
    "75a2669e-708b-4cb9-a7c8-728071ca63af/.system_generated/steps/431/output.txt"
)
DEFAULT_W172_NB = Path("/private/tmp/work_m2/w172_tail/run.ipynb")
DEFAULT_OUT = Path("/private/tmp/work_m2/w185_phase3_zhuating")
DEFAULT_OWNER = "zhuating"
DEFAULT_WEIGHTS_DATASET = "zhuating/enveda-075-phase3-weights-v1"


def extract_e160_tail_cell_code(w172_nb_path: Path) -> str:
    nb = json.loads(w172_nb_path.read_text())
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    tail_src = "".join(code_cells[-2]["source"])
    m = re.search(r"b85decode\('([^']+)'\)", tail_src)
    assert m is not None, "Could not locate b85 payload in w172_tail notebook"
    raw = lzma.decompress(base64.b85decode(m.group(1))).decode()
    wrapper = f"""# ===== Wave-185 Cell A: e160-tail R2-25 restoration (pre-neon17, strict KEEP1) =====
def _w185_run_e160_tail():
    import json, math, hashlib
    from pathlib import Path
    import numpy as np
    ROOT = globals()['ROOT']
    COMP = globals()['COMP']
    IS_RERUN = globals().get('IS_RERUN', False)
    SAMPLE_IDS = globals()['SAMPLE_IDS']
    _C2_E160_STATE = globals().get('_C2_E160_STATE')
    _weak_group = globals()['_weak_group']
{chr(10).join('    ' + line for line in raw.splitlines())}

try:
    _w185_run_e160_tail()
    from pathlib import Path as _e160P
    import shutil as _e160sh
    if (_e160P('/kaggle/working/e160_guarded_submission_audit.json')).is_file():
        _e160sh.copyfile('/kaggle/working/e160_guarded_submission_audit.json', '/kaggle/working/e160_tail_audit.json')
except Exception:
    import traceback
    traceback.print_exc()
    if not globals().get('IS_RERUN'):
        raise
    print('[w185 e160-tail] failed in scoring rerun: c2a submission.csv kept', flush=True)
"""
    compile(wrapper, "w185_cell_a_e160_tail.py", "exec")
    return wrapper


W185_JOINT_CELL = r'''# ===== Wave-185 Cell B: Consensus-Guarded IsoRankX + FIORA 70/30 (ZS + FT3) =====
W185_ON = True
W185_LIB_SHIELD_TAU = 0.825
W185_W_ISO = 0.25
W185_W_FIORA = 0.25
W185_CONSENSUS_TAU = 0.25
W185_FIORA_FT_WEIGHT = 0.30   # 0.70 * FIORA_ZS + 0.30 * FIORA_FT3
W185_FIORA_TOL = 0.02         # Exact match to Wave-175/Wave-179 calibration
W185_END_HOURS = 8.65
W185_CHUNK_MOLS = 40
W185_FIORA_BS = 64
W185_ISO_BS = 64


def _run_w185_joint_cell():
    import gc
    import importlib.util
    import json
    import math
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
    import torch

    warnings.filterwarnings("ignore")
    t_cell0 = time.time()
    nb_t0 = globals().get("NB_T0")
    is_rerun = bool(globals().get("IS_RERUN"))
    if isinstance(nb_t0, (int, float)):
        left = W185_END_HOURS * 3600.0 - (time.time() - float(nb_t0))
        if left < 300.0:
            print(f"[w185] skipped: only {left:.1f}s budget left", flush=True)
            return

    def _find_input(pattern: str) -> Path:
        hits = sorted(Path("/kaggle/input").rglob(pattern), key=lambda p: (len(p.parts), str(p)))
        assert hits, f"Missing {pattern} under /kaggle/input"
        return hits[0]

    iso_ckpt_path = _find_input("best_isorankx.pt")
    iso_mod_path = _find_input("isorankx_model.py")
    fiora_zs_state = _find_input("fiora_OS_v1.0.0_state.pt")
    fiora_ft_ckpt = _find_input("best_fiora_casmi26.pt")
    fiora_root = fiora_zs_state.resolve().parent.parent

    spec_iso = importlib.util.spec_from_file_location("w185_isorankx_model", str(iso_mod_path))
    iso_mod = importlib.util.module_from_spec(spec_iso)
    spec_iso.loader.exec_module(iso_mod)

    # Install ONLY pure-Python py3-none-any wheels from FIORA bundle (Python 3.13 safe)
    site_dir = Path("/kaggle/working/fiora_site")
    site_dir.mkdir(parents=True, exist_ok=True)
    pure_whls = [str(w) for w in sorted(fiora_root.rglob("*.whl")) if "py3-none-any" in w.name]
    if pure_whls and not (site_dir / ".w185_ok").is_file():
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(site_dir), *pure_whls],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"FIORA pure wheel install failed: {r.stderr[-400:]}")
        (site_dir / ".w185_ok").write_text("ok\n")
    if str(site_dir) not in sys.path:
        sys.path.insert(0, str(site_dir))

    fm_hits = sorted(fiora_root.rglob("FioraModel.py"), key=lambda p: (len(p.parts), str(p)))
    assert fm_hits, f"FioraModel.py missing under {fiora_root}"
    fiora_src_dir = str(fm_hits[0].resolve().parent.parent.parent)
    if fiora_src_dir not in sys.path:
        sys.path.insert(0, fiora_src_dir)

    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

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
        # CRITICAL: top-64 sorted DESCENDING by intensity (matches Wave-170 rel_rank)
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

    iso_specs = {}    # ALL adducts
    fiora_specs = {}  # [M+H]+ and [M-H]- only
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

        if add in ("[M+H]+", "[M-H]-"):
            mz_f, it_f = _clean_spec_fiora(r.ms2_mzs, r.ms2_normalized_intensities, prec)
            if len(mz_f) > 0:
                fiora_specs.setdefault(mid, []).append((add, _energy_ev_fiora(r.collision_energy_ev), mz_f, it_f))

    # Build library shield map matching Cosmorin _c2_libmax (parquet + globals()['LIB_MAX'])
    lib_max_default = {}
    ev_path = Path("/kaggle/working/frozen_candidate_evidence.parquet")
    if ev_path.is_file():
        ev = pd.read_parquet(ev_path, columns=["molecule_id", "library_max"])
        lib_max_default = {str(k): float(v) for k, v in ev.groupby("molecule_id")["library_max"].max().items()}
    lg_glob = globals().get("LIB_MAX")
    if isinstance(lg_glob, dict):
        for k, v in lg_glob.items():
            lib_max_default[str(k)] = max(lib_max_default.get(str(k), 0.0), float(v))

    sub_p = Path("/kaggle/working/submission.csv")
    sub_orig = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub_orig.columns else "predicted_smiles"

    def _parse_rows(df_sub, lib_map):
        rows = []
        active = []
        shielded = 0
        for mid, raw_s in zip(df_sub["molecule_id"].astype(str), df_sub[col].astype(str)):
            cands = [s for s in re.split(r"[; ]", raw_s.strip()) if s]
            sep = ";" if ";" in raw_s or len(cands) <= 1 else " "
            rows.append((mid, cands, sep, raw_s))
            if len(cands) >= 3 and (mid in iso_specs or mid in fiora_specs):
                if lib_map.get(mid, 0.0) >= W185_LIB_SHIELD_TAU:
                    shielded += 1
                else:
                    active.append(mid)
        row_map = {mid: cands[:25] for mid, cands, _, _ in rows}
        return rows, row_map, active, shielded

    main_rows, main_row_map, main_active, main_shielded = _parse_rows(sub_orig, lib_max_default)

    st_df = None
    st_rows = st_row_map = st_active = None
    if not is_rerun:
        st_df = sub_orig[
            sub_orig["molecule_id"].astype(str).isin(set(iso_specs) & set(fiora_specs))
            & sub_orig[col].map(lambda s: len([x for x in re.split(r"[; ]", str(s).strip()) if x]) >= 3)
        ].head(8).copy()
        assert len(st_df) >= 1, "No active molecules found for Wave-185 commit selftest"
        st_rows, st_row_map, st_active, _ = _parse_rows(st_df, {})

    # ---------------- Stage 1: IsoRankX Scoring (ALL adducts) ----------------
    t_iso0 = time.time()
    iso_ck = torch.load(iso_ckpt_path, map_location="cpu", weights_only=False)
    iso_model = iso_mod.IsoRankXNet(**iso_ck["config"])
    iso_model.load_state_dict({k: v.float() for k, v in iso_ck["model"].items()}, strict=True)
    iso_model.eval().to(device)

    def _verify_iso_equivariance():
        test_smis = [
            "O=C(O)c1ccccc1OC(=O)C",
            "CC(=O)Nc1ccc(O)cc1",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        ]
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
        with torch.no_grad():
            def _fwd(order_idx):
                return iso_model(
                    peak_mz=pmz, peak_int=pit, peak_mask=pmk,
                    precursor_mz=torch.tensor([181.05], device=device),
                    adduct_id=torch.tensor([0], dtype=torch.long, device=device),
                    ion_mode=torch.tensor([1], dtype=torch.long, device=device),
                    inst_id=torch.tensor([3], dtype=torch.long, device=device),
                    ce_vec=torch.from_numpy(iso_mod.ce_bspline_6(30.0)[None, :]).to(device),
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
    iso_feat_cache = {}

    def _score_iso_mols(active_mids, row_map):
        target_mids = [m for m in active_mids if m in iso_specs]
        all_smis = sorted({s for m in target_mids for s in row_map[m] if s not in iso_feat_cache})
        n_fail = 0
        for s in all_smis:
            feat = iso_mod.featurize_molecule(s)
            iso_feat_cache[s] = feat
        # Build flat list of (mid, spec_tuple, valid_cand_positions, valid_feats)
        spec_items = []
        max_k = 1
        for m in target_mids:
            top25 = row_map[m]
            valid_pos = []
            valid_feats = []
            for idx, s in enumerate(top25):
                f = iso_feat_cache.get(s)
                if f is not None:
                    valid_pos.append(idx)
                    valid_feats.append(f)
                else:
                    n_fail += 1
            if len(valid_pos) < 2:
                continue
            max_k = max(max_k, len(valid_pos))
            for sp in iso_specs[m]:
                spec_items.append((m, len(top25), sp, valid_pos, valid_feats))

        acc = {m: np.zeros(len(row_map[m]), dtype=np.float64) for m in target_mids}
        cnt = {m: np.zeros(len(row_map[m]), dtype=np.int32) for m in target_mids}

        with torch.no_grad():
            for p0 in range(0, len(spec_items), W185_ISO_BS):
                chunk = spec_items[p0 : p0 + W185_ISO_BS]
                bs = len(chunk)
                pmz = np.stack([it[2][0] for it in chunk])
                pit = np.stack([it[2][1] for it in chunk])
                pmk = np.stack([it[2][2] for it in chunk])
                prec = np.asarray([it[2][3] for it in chunk], dtype=np.float32)
                aid = np.asarray([it[2][4] for it in chunk], dtype=np.int64)
                ion_m = np.asarray([it[2][5] for it in chunk], dtype=np.int64)
                inst_i = np.asarray([it[2][6] for it in chunk], dtype=np.int64)
                ce_v = np.stack([it[2][7] for it in chunk]).astype(np.float32)
                np_orig = np.asarray([it[2][8] for it in chunk], dtype=np.int64)

                c_fp = np.zeros((bs, max_k, 512), dtype=np.uint8)
                c_dc = np.zeros((bs, max_k, 32), dtype=np.float32)
                c_fg = np.zeros((bs, max_k, 48), dtype=np.float32)
                c_ms = np.zeros((bs, max_k), dtype=np.float32)
                c_mk = np.zeros((bs, max_k), dtype=bool)
                for j, (_, _, _, _vpos, vfeats) in enumerate(chunk):
                    for c_i, f in enumerate(vfeats):
                        c_fp[j, c_i] = f[0]
                        c_dc[j, c_i] = f[1]
                        c_fg[j, c_i] = f[2]
                        c_ms[j, c_i] = np.float32(f[3])
                        c_mk[j, c_i] = True

                with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                    out = iso_model(
                        peak_mz=torch.from_numpy(pmz).to(device),
                        peak_int=torch.from_numpy(pit).to(device),
                        peak_mask=torch.from_numpy(pmk).to(device),
                        precursor_mz=torch.from_numpy(prec).to(device),
                        adduct_id=torch.from_numpy(aid).to(device),
                        ion_mode=torch.from_numpy(ion_m).to(device),
                        inst_id=torch.from_numpy(inst_i).to(device),
                        ce_vec=torch.from_numpy(ce_v).to(device),
                        n_peaks_orig=torch.from_numpy(np_orig).to(device),
                        is_pooled=torch.zeros(bs, device=device),
                        cand_fp_u8=torch.from_numpy(c_fp).to(device),
                        cand_desc=torch.from_numpy(c_dc).to(device),
                        cand_frag=torch.from_numpy(c_fg).to(device),
                        cand_exact_mass=torch.from_numpy(c_ms).to(device),
                        cand_mask=torch.from_numpy(c_mk).to(device),
                    )
                sl_np = out["set_logits"].float().cpu().numpy()
                for j, (m, _, _, vpos, _) in enumerate(chunk):
                    for c_i, orig_pos in enumerate(vpos):
                        acc[m][orig_pos] += float(sl_np[j, c_i])
                        cnt[m][orig_pos] += 1

        out_scores = {}
        n_scored = 0
        for m in target_mids:
            scs = []
            for pos in range(len(row_map[m])):
                if cnt[m][pos] > 0:
                    scs.append(float(acc[m][pos] / cnt[m][pos]))
                    n_scored += 1
                else:
                    scs.append(None)
            out_scores[m] = scs
        return out_scores, n_scored, len(spec_items), n_fail

    iso_main_scores, iso_main_cands, iso_main_specs, iso_main_fail = _score_iso_mols(main_active, main_row_map)
    iso_st_scores = iso_st_cands = None
    if st_active is not None:
        iso_st_scores, iso_st_cands, _, _ = _score_iso_mols(st_active, st_row_map)

    iso_sec = round(time.time() - t_iso0, 2)
    iso_feat_cache.clear()
    del iso_model, iso_ck
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # ---------------- Stage 2: Dual FIORA 70/30 (ZS + FT3) ----------------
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
                raw_l = batch.subgraph_idx_left
                raw_r = batch.subgraph_idx_right
                left_flat = (raw_l + ptr_off).flatten()
                right_flat = (raw_r + ptr_off).flatten()
                left_mask = (raw_l >= 0).flatten()
                right_mask = (raw_r >= 0).flatten()
                left_b = torch.arange(num_edges, device=X.device).repeat_interleave(raw_l.size(1))
                right_b = torch.arange(num_edges, device=X.device).repeat_interleave(raw_r.size(1))
                pooled_left = torch.zeros(num_edges, X.size(1), device=X.device, dtype=X.dtype)
                pooled_right = torch.zeros(num_edges, X.size(1), device=X.device, dtype=X.dtype)
                if left_mask.any():
                    pooled_left = self.pooling_func(X[left_flat[left_mask]], left_b[left_mask], size=num_edges)
                if right_mask.any():
                    pooled_right = self.pooling_func(X[right_flat[right_mask]], right_b[right_mask], size=num_edges)
                node_pairs = torch.cat(
                    [node_pairs, torch.cat([pooled_left, pooled_right], dim=1), batch["edge_elem_comp"]],
                    dim=1,
                )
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
    del ft_ck

    sets = model_zs.model_params["setup_features_categorical_set"]
    node_enc = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond_enc = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
    setup_enc = CovariateFeatureEncoder(
        feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
        sets_overwrite=sets,
    )
    rt_enc = CovariateFeatureEncoder(
        feature_list=["molecular_weight", "precursor_mode", "instrument"],
        sets_overwrite=sets,
    )
    setup_enc.normalize_features["collision_energy"]["max"] = 100.0
    setup_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    rt_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    m_stride = len(DEFAULT_MODE_MAP) * 2

    def verify_patch_batch_parity(net):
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
        assert max_diff < 1e-5, f"patch_edge_module parity failed: {max_diff}"
        return max_diff

    fiora_zs_batch_diff = verify_patch_batch_parity(model_zs)
    fiora_ft_batch_diff = verify_patch_batch_parity(model_ft)

    def _weight_entropy(p):
        p = p / p.sum()
        s = float(-np.sum(p * np.log(p)))
        if s < 3.0:
            p = p ** (0.25 + 0.25 * s)
            p = p / p.sum()
        return p

    def entropy_sim(mz1, i1, mz2, i2, tol=W185_FIORA_TOL):
        if len(mz1) == 0 or len(mz2) == 0:
            return 0.0
        a = _weight_entropy(np.asarray(i1, dtype=np.float64))
        b = _weight_entropy(np.asarray(i2, dtype=np.float64))
        used = np.zeros(len(mz2), dtype=bool)
        ua = np.zeros(len(mz1), dtype=bool)
        merged = []
        for i in np.argsort(-a):
            j0 = int(np.searchsorted(mz2, mz1[i] - tol))
            j1 = int(np.searchsorted(mz2, mz1[i] + tol, "right"))
            best, bj = -1.0, -1
            for j in range(j0, j1):
                if not used[j] and b[j] > best:
                    best, bj = float(b[j]), j
            if bj >= 0:
                used[bj] = True
                ua[i] = True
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
                "mol": m,
                "sub_w": sw,
                "x": m.node_features.to(torch.long),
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

    def _score_fiora_mols(active_mids, row_map):
        target_mids = [m for m in active_mids if m in fiora_specs]
        mol_cand_scores = {}
        n_scored = 0
        n_failed = 0
        n_pos = sum(1 for m in target_mids for a, _, _, _ in fiora_specs[m] if a == "[M+H]+")
        n_neg = sum(1 for m in target_mids for a, _, _, _ in fiora_specs[m] if a == "[M-H]-")

        for cs in range(0, len(target_mids), W185_CHUNK_MOLS):
            chunk_mids = target_mids[cs : cs + W185_CHUNK_MOLS]
            chunk_smis = sorted({s for m in chunk_mids for s in row_map[m]})
            chunk_cache = {}
            for smi in chunk_smis:
                feat = _featurize_fiora_smi(smi)
                if feat is not None:
                    chunk_cache[smi] = feat
                else:
                    n_failed += 1

            queries = sorted({
                (smi, add, ce)
                for m in chunk_mids
                for smi in row_map[m]
                if smi in chunk_cache
                for add, ce, _, _ in fiora_specs[m]
            })
            sim_zs = {}
            sim_ft = {}
            with torch.no_grad():
                for s in range(0, len(queries), W185_FIORA_BS):
                    ch = queries[s : s + W185_FIORA_BS]
                    mw = max(chunk_cache[smi]["sub_w"] for smi, _, _ in ch)
                    dlist = []
                    for smi, add, ce in ch:
                        c = chunk_cache[smi]
                        m = c["mol"]
                        m.add_metadata({"name": "q", "collision_energy": float(ce), "instrument": "HCD", "precursor_mode": add}, setup_enc, rt_enc)
                        e = c["edge_index"].shape[1]
                        sw = c["sub_w"]
                        sl = torch.full((e, mw), -1, dtype=torch.long)
                        sr = torch.full((e, mw), -1, dtype=torch.long)
                        sl[:, :sw] = c["sub_left"]
                        sr[:, :sw] = c["sub_right"]
                        sg = m.setup_features.to(torch.float32)
                        dlist.append(Data(
                            x=c["x"], edge_index=c["edge_index"], edge_type=c["edge_type"],
                            edge_attr=c["edge_attr"], edge_elem_comp=c["edge_elem_comp"],
                            subgraph_idx_left=sl, subgraph_idx_right=sr,
                            static_graph_features=sg, static_edge_features=sg.expand(e, -1).contiguous(),
                            static_rt_features=m.rt_setup_features.to(torch.float32),
                        ))
                    batch_dev = Batch.from_data_list(dlist).to(device)
                    bout_zs = model_zs(batch_dev)
                    bout_ft = model_ft(batch_dev)
                    fp_zs = bout_zs["fragment_probs"].detach().cpu().numpy()
                    sp_zs = bout_zs["segment_ptr"].detach().cpu().numpy()
                    fp_ft = bout_ft["fragment_probs"].detach().cpu().numpy()
                    sp_ft = bout_ft["segment_ptr"].detach().cpu().numpy()
                    for i, (smi, add, ce) in enumerate(ch):
                        slots_add = chunk_cache[smi]["slots"][add]
                        sim_zs[(smi, add, ce)] = _probs_to_spec(fp_zs[sp_zs[i] : sp_zs[i + 1]], slots_add)
                        sim_ft[(smi, add, ce)] = _probs_to_spec(fp_ft[sp_ft[i] : sp_ft[i + 1]], slots_add)

            for m in chunk_mids:
                specs = fiora_specs[m]
                scs = []
                for smi in row_map[m]:
                    if smi not in chunk_cache:
                        scs.append(None)
                        continue
                    sims = []
                    for add, ce, mz_q, it_q in specs:
                        pm0, pi0 = sim_zs.get((smi, add, ce), (np.zeros(0), np.zeros(0)))
                        pm1, pi1 = sim_ft.get((smi, add, ce), (np.zeros(0), np.zeros(0)))
                        s0 = entropy_sim(mz_q, it_q, pm0, pi0, tol=W185_FIORA_TOL)
                        s1 = entropy_sim(mz_q, it_q, pm1, pi1, tol=W185_FIORA_TOL)
                        sims.append((1.0 - W185_FIORA_FT_WEIGHT) * s0 + W185_FIORA_FT_WEIGHT * s1)
                    if sims:
                        scs.append(float(np.mean(sims)))
                        n_scored += 1
                    else:
                        scs.append(None)
                mol_cand_scores[m] = scs

            chunk_cache.clear()
            sim_zs.clear()
            sim_ft.clear()
            gc.collect()

        return mol_cand_scores, n_scored, n_failed, n_pos, n_neg

    fiora_main_scores, fiora_main_cands, fiora_main_fail, fiora_main_pos, fiora_main_neg = _score_fiora_mols(main_active, main_row_map)
    fiora_st_scores = fiora_st_cands = None
    if st_active is not None:
        fiora_st_scores, fiora_st_cands, _, _, _ = _score_fiora_mols(st_active, st_row_map)

    fiora_sec = round(time.time() - t_f0, 2)
    del model_zs, model_ft
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # ---------------- Stage 3: Consensus-Guarded Fusion & Atomic Write ----------------
    def _zscore(vals):
        arr = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in vals], dtype=np.float64)
        ok = np.isfinite(arr)
        if int(ok.sum()) < 2:
            return np.zeros(len(arr), dtype=np.float64), 0
        mu = float(arr[ok].mean())
        sd = float(arr[ok].std())
        if sd <= 1e-6:
            return np.zeros(len(arr), dtype=np.float64), int(ok.sum())
        return np.where(ok, (arr - mu) / sd, 0.0), int(ok.sum())

    def _apply_w185_fusion(
        df_orig: pd.DataFrame,
        rows,
        active_set: set,
        iso_scores: dict,
        fiora_scores: dict,
        out_path: Path,
        backup_path: Path | None,
        tag: str,
        shielded_cnt: int,
    ) -> dict:
        new_preds = []
        n_reranked = 0
        n_top5_changed = 0
        n_r1_moved = 0
        n_consensus_avail = 0
        n_iso_only_rows = 0
        n_fiora_only_rows = 0

        for mid, cands, sep, raw_s in rows:
            top25 = cands[:25]
            if mid not in active_set or len(top25) < 3:
                new_preds.append(raw_s)
                continue

            z_iso, iso_ok_n = _zscore(iso_scores.get(mid, []))
            z_f, f_ok_n = _zscore(fiora_scores.get(mid, []))
            iso_ok = (iso_ok_n >= 2) and (len(z_iso) == len(top25)) and (float(np.std(z_iso)) > 1e-8)
            f_ok = (f_ok_n >= 2) and (len(z_f) == len(top25)) and (float(np.std(z_f)) > 1e-8)
            if not (iso_ok or f_ok):
                new_preds.append(raw_s)
                continue

            if iso_ok and f_ok:
                n_consensus_avail += 1
            elif iso_ok:
                n_iso_only_rows += 1
            else:
                n_fiora_only_rows += 1

            prior = np.array([1.0 / (r + 1.0) for r in range(len(top25))], dtype=np.float64)
            sc_all = prior + (W185_W_ISO * z_iso if iso_ok else 0.0) + (W185_W_FIORA * z_f if f_ok else 0.0)
            promote = 0
            if iso_ok and f_ok:
                best_k = 1 + int(np.argmax(sc_all[1:]))
                if (
                    sc_all[best_k] > sc_all[0]
                    and (z_iso[best_k] - z_iso[0] >= W185_CONSENSUS_TAU)
                    and (z_f[best_k] - z_f[0] >= W185_CONSENSUS_TAU)
                ):
                    promote = best_k

            rem = [i for i in range(len(top25)) if i != promote]
            rem_ord = [rem[j] for j in sorted(range(len(rem)), key=lambda j: (-float(sc_all[rem[j]]), j))]
            order = [promote] + rem_ord
            if not (iso_ok and f_ok):
                assert order[0] == 0, "Non-consensus row moved Rank 1!"

            reordered = [top25[i] for i in order]
            if reordered != top25:
                n_reranked += 1
                if reordered[0] != top25[0]:
                    n_r1_moved += 1
                if reordered[:5] != top25[:5]:
                    n_top5_changed += 1
            new_preds.append(sep.join(reordered + cands[25:]))

        new_df = df_orig.copy()
        new_df[col] = new_preds
        assert new_df["molecule_id"].tolist() == df_orig["molecule_id"].tolist(), "molecule_id order changed"
        for a, b in zip(df_orig[col], new_df[col]):
            assert sorted(s for s in re.split(r"[; ]", a) if s) == sorted(s for s in re.split(r"[; ]", b) if s), "candidate set changed"

        tmp_path = out_path.with_name(f"{out_path.name}.w185.tmp.csv")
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
            "n_consensus_avail": n_consensus_avail,
            "n_iso_only_rows": n_iso_only_rows,
            "n_fiora_only_rows": n_fiora_only_rows,
            "reranked": n_reranked,
            "top5_changed": n_top5_changed,
            "r1_moved": n_r1_moved,
        }

    aud = _apply_w185_fusion(
        df_orig=sub_orig,
        rows=main_rows,
        active_set=set(main_active),
        iso_scores=iso_main_scores,
        fiora_scores=fiora_main_scores,
        out_path=sub_p,
        backup_path=Path("/kaggle/working/submission_pre_w185.csv"),
        tag=("rerun" if is_rerun else "commit_main"),
        shielded_cnt=main_shielded,
    )
    aud.update({
        "device": str(device),
        "lib_shield_tau": W185_LIB_SHIELD_TAU,
        "w_iso": W185_W_ISO,
        "w_fiora": W185_W_FIORA,
        "consensus_tau": W185_CONSENSUS_TAU,
        "fiora_ft_weight": W185_FIORA_FT_WEIGHT,
        "fiora_tol": W185_FIORA_TOL,
        "iso_equiv_max_diff": iso_equiv_max_diff,
        "fiora_zs_batch_max_diff": fiora_zs_batch_diff,
        "fiora_ft_batch_max_diff": fiora_ft_batch_diff,
        "iso_scored_cands": iso_main_cands,
        "iso_scored_specs": iso_main_specs,
        "iso_failed_cands": iso_main_fail,
        "fiora_scored_cands": fiora_main_cands,
        "fiora_failed_cands": fiora_main_fail,
        "fiora_pos_specs": fiora_main_pos,
        "fiora_neg_specs": fiora_main_neg,
        "iso_seconds": iso_sec,
        "fiora_seconds": fiora_sec,
        "total_seconds": round(time.time() - t_cell0, 2),
    })

    # ---------------- Stage 4: Commit-Time Self-Test (IS_RERUN == False) ----------------
    if not is_rerun:
        assert iso_equiv_max_diff < 1e-4, f"iso_equiv_max_diff={iso_equiv_max_diff}"
        assert fiora_zs_batch_diff < 1e-5, f"fiora_zs_batch_diff={fiora_zs_batch_diff}"
        assert fiora_ft_batch_diff < 1e-5, f"fiora_ft_batch_diff={fiora_ft_batch_diff}"

        with tempfile.TemporaryDirectory(prefix="w185_st_") as td:
            tdp = Path(td)
            st_aud = _apply_w185_fusion(
                df_orig=st_df,
                rows=st_rows,
                active_set=set(st_active),
                iso_scores=iso_st_scores,
                fiora_scores=fiora_st_scores,
                out_path=tdp / "submission.csv",
                backup_path=None,
                tag="commit_selftest",
                shielded_cnt=0,
            )
            st_aud["iso_equiv_max_diff"] = iso_equiv_max_diff
            st_aud["fiora_zs_batch_max_diff"] = fiora_zs_batch_diff
            st_aud["fiora_ft_batch_max_diff"] = fiora_ft_batch_diff
            st_aud["iso_scored_cands"] = iso_st_cands
            st_aud["fiora_scored_cands"] = fiora_st_cands
            assert st_aud["status"] == "written", st_aud
            assert st_aud["iso_scored_cands"] > 0, st_aud
            assert st_aud["fiora_scored_cands"] > 0, st_aud
            assert st_aud["reranked"] >= 1, st_aud

            # Non-FIORA adduct fallback test: Rank 1 MUST stay untouched while IsoRankX reranks R2-25
            fb_aud = _apply_w185_fusion(
                df_orig=st_df,
                rows=st_rows,
                active_set=set(st_active),
                iso_scores=iso_st_scores,
                fiora_scores={},
                out_path=tdp / "submission_fallback.csv",
                backup_path=None,
                tag="commit_selftest_nonfiora_fallback",
                shielded_cnt=0,
            )
            assert fb_aud["r1_moved"] == 0, fb_aud
            assert fb_aud["reranked"] >= 1, fb_aud
            aud["commit_selftest"] = st_aud
            aud["commit_selftest_nonfiora_fallback"] = fb_aud

    Path("/kaggle/working/w185_audit.json").write_text(json.dumps(aud, indent=2) + "\n")
    print("[w185]", json.dumps(aud), flush=True)


if W185_ON:
    try:
        _run_w185_joint_cell()
    except Exception as _exc:
        import traceback
        traceback.print_exc()
        if not globals().get("IS_RERUN"):
            raise
        print(f"[w185] failed in scoring rerun: submission.csv kept ({_exc!r})", flush=True)
'''


def _compress_cell(src: str, tag: str) -> dict:
    compile(src, f"{tag}.py", "exec")
    b85 = base64.b85encode(lzma.compress(src.encode("utf-8"))).decode("ascii")
    packed = (
        f"# ===== {tag} (lzma+b85 packed cleanly under 1MB Kaggle limit) =====\n"
        f"import base64 as _w185_b64, lzma as _w185_lz\n"
        f"exec(_w185_lz.decompress(_w185_b64.b85decode({b85!r})).decode('utf-8'))\n"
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
    w172_nb: Path,
    out_dir: Path,
    owner: str = DEFAULT_OWNER,
    weights_dataset: str | None = None,
) -> None:
    if weights_dataset is None:
        weights_dataset = f"{owner}/enveda-075-phase3-weights-v1"
    compile(W185_JOINT_CELL, "w185_cell_b_fiora_isorankx.py", "exec")
    tail_code = extract_e160_tail_cell_code(w172_nb)

    raw_obj = json.loads(cosmorin_dump.read_text())
    meta_src = raw_obj["metadata"]
    nb = json.loads(raw_obj["blob"]["source"])

    code_indices = [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
    assert len(code_indices) == 41, f"Expected 41 code cells in Cosmorin base, got {len(code_indices)}"
    idx_c2a = code_indices[38]
    idx_neon17 = code_indices[39]
    idx_proof = code_indices[40]
    assert idx_neon17 > idx_c2a and idx_proof > idx_neon17

    c_neon_src = "".join(nb["cells"][idx_neon17]["source"])
    assert "run_neon17_e160_12arch_fdb_fusion" in c_neon_src
    c_proof_src = "".join(nb["cells"][idx_proof]["source"])
    assert "000-v66ag-proof.json" in c_proof_src

    new_cells = (
        nb["cells"][:idx_neon17]
        + [_compress_cell(tail_code, "w185_cell_a_e160_tail")]
        + [_compress_cell(c_neon_src, "cosmorin_cell39_neon17_12arch_fdb")]
        + [_compress_cell(W185_JOINT_CELL, "w185_cell_b_fiora_isorankx")]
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
        "id": f"{owner}/enveda-075-w185-phase3-fiora-isorankx",
        "title": "enveda-075-w185-phase3-fiora-isorankx",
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
        f"Built {out_dir / 'run.ipynb'} (owner={owner}, weights={weights_dataset}, cells={len(new_cells)}, bytes={len(nb_txt.encode('utf-8'))}, datasets={len(datasets)})",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cosmorin-dump", type=Path, default=DEFAULT_COSMORIN_DUMP)
    p.add_argument("--w172-nb", type=Path, default=DEFAULT_W172_NB)
    p.add_argument("--owner", type=str, default=DEFAULT_OWNER)
    p.add_argument("--weights-dataset", type=str, default=None)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    build(args.cosmorin_dump, args.w172_nb, args.out_dir, owner=args.owner, weights_dataset=args.weights_dataset)


if __name__ == "__main__":
    main()
