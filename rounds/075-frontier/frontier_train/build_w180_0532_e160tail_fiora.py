"""Build Kaggle submission notebook Wave-180:
Cosmorin 0.532 (c2a + neon17_12arch_fdb) + Wave-172 e160-tail (pre-neon17)
+ chunked batched FIORA-OS v1.0.0 KEEP1 (alpha=0.6, guarded lib_max<0.825).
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
DEFAULT_OUT = Path("/private/tmp/work_m2/w180_0532_fiora")


def extract_e160_tail_cell_code(w172_nb_path: Path) -> str:
    nb = json.loads(w172_nb_path.read_text())
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    tail_src = "".join(code_cells[-2]["source"])
    m = re.search(r"b85decode\('([^']+)'\)", tail_src)
    assert m is not None, "Could not locate b85 payload in w172_tail notebook"
    raw = lzma.decompress(base64.b85decode(m.group(1))).decode()
    # Keep namespace clean by running inside a function while reading existing globals
    wrapper = f"""# ===== Wave-180 Cell A: e160-tail R2-25 restoration (pre-neon17, strict KEEP1) =====
def _w180_run_e160_tail():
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
    _w180_run_e160_tail()
    from pathlib import Path as _e160P
    import shutil as _e160sh
    if (_e160P('/kaggle/working/e160_guarded_submission_audit.json')).is_file():
        _e160sh.copyfile('/kaggle/working/e160_guarded_submission_audit.json', '/kaggle/working/e160_tail_audit.json')
except Exception:
    import traceback
    traceback.print_exc()
    if not globals().get('IS_RERUN'):
        raise
    print('[w180 e160-tail] failed in scoring rerun: c2a submission.csv kept', flush=True)
"""
    compile(wrapper, "w180_cell_a_e160_tail.py", "exec")
    return wrapper


W180_FIORA_CELL = r'''# ===== Wave-180 Cell B: Memory-Safe Batched FIORA-OS v1.0.0 KEEP1 (alpha=0.6, guarded lib_max<0.825) =====
W180_FIORA_ON = True
W180_FIORA_ALPHA = 0.60
W180_LIB_SHIELD_TAU = 0.825
W180_END_HOURS = 8.70
W180_CHUNK_MOLS = 40
W180_BATCH_SIZE = 64


def _run_w180_fiora_cell():
    import gc
    import glob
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
    nb_t0 = globals().get("NB_T0")
    if isinstance(nb_t0, (int, float)):
        left = W180_END_HOURS * 3600.0 - (time.time() - float(nb_t0))
        if left < 300.0:
            print(f"[w180_fiora] skipped: only {left:.1f}s budget left", flush=True)
            return

    state_hits = sorted(Path("/kaggle/input").rglob("fiora_OS_v1.0.0_state.pt"), key=lambda p: (len(p.parts), str(p)))
    assert state_hits, "casmi26-fiora-os-v1 not attached under /kaggle/input"
    state_path = state_hits[0]
    fiora_root = state_path.resolve().parent.parent

    # Install ONLY pure-Python py3-none-any wheels (skip cp312 C-ext wheels on Python 3.13)
    site_dir = Path("/kaggle/working/fiora_site")
    site_dir.mkdir(parents=True, exist_ok=True)
    pure_whls = [str(w) for w in sorted(fiora_root.rglob("*.whl")) if "py3-none-any" in w.name]
    if pure_whls and not (site_dir / ".w180_ok").is_file():
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(site_dir), *pure_whls],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"FIORA pure wheel install failed: {r.stderr[-400:]}")
        (site_dir / ".w180_ok").write_text("ok\n")
    if str(site_dir) not in sys.path:
        sys.path.insert(0, str(site_dir))

    fm_hits = sorted(fiora_root.rglob("FioraModel.py"), key=lambda p: (len(p.parts), str(p)))
    assert fm_hits, f"FioraModel.py missing under {fiora_root}"
    src_dir = str(fm_hits[0].resolve().parent.parent.parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FioraModel.load_from_state_dict(str(state_path).replace("_state.pt", ".pt")).eval().to(device)
    patch_edge_module(model)
    sets = model.model_params["setup_features_categorical_set"]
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

    def verify_patch_batch_parity():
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
                singles.append(model(Batch.from_data_list([d]).to(device))["fragment_probs"].detach().cpu().numpy())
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
            bout = model(Batch.from_data_list(padded).to(device))
            bfp = bout["fragment_probs"].detach().cpu().numpy()
            bsp = bout["segment_ptr"].detach().cpu().numpy()
        max_diff = max(float(np.max(np.abs(singles[i] - bfp[bsp[i] : bsp[i + 1]]))) for i in range(len(singles)))
        assert max_diff < 1e-5, f"patch_edge_module parity failed: {max_diff}"
        return max_diff

    batch_max_diff = verify_patch_batch_parity()

    def energy_ev(ce_ev):
        try:
            vals = np.atleast_1d(np.asarray(ce_ev, dtype=float))
            if not np.isfinite(vals).all() or len(vals) == 0:
                return 40.0
            ev = float(vals.mean())
            return ev if (np.isfinite(ev) and 1.0 < ev <= 100.0) else 40.0
        except Exception:
            return 40.0

    def clean_spec(mz, it, prec, floor=0.01, topk=150):
        mz = np.asarray(mz, dtype=np.float64)
        it = np.asarray(it, dtype=np.float64)
        if mz.ndim != 1 or it.ndim != 1 or len(mz) != len(it) or not np.isfinite(prec):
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

    def _weight_entropy(p):
        p = p / p.sum()
        s = float(-np.sum(p * np.log(p)))
        if s < 3.0:
            p = p ** (0.25 + 0.25 * s)
            p = p / p.sum()
        return p

    def entropy_sim(mz1, i1, mz2, i2, tol=0.01):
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

    def zscore(vals):
        arr = np.asarray([float(v) if (v is not None and np.isfinite(float(v))) else np.nan for v in vals], dtype=np.float64)
        ok = np.isfinite(arr)
        if int(ok.sum()) < 2:
            return np.zeros(len(arr), dtype=np.float64), 0
        mu = float(arr[ok].mean())
        sd = float(arr[ok].std())
        if sd <= 1e-6:
            return np.zeros(len(arr), dtype=np.float64), int(ok.sum())
        return np.where(ok, (arr - mu) / sd, 0.0), int(ok.sum())

    def featurize_smi(smi):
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

    comp = globals().get("COMP")
    test_parquet = Path(str(comp)) / "test.parquet"
    te = pd.read_parquet(test_parquet, columns=["molecule_id", "adduct", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"])
    mol_specs = {}
    for r in te.itertuples(index=False):
        mid = str(r.molecule_id)
        add = str(r.adduct)
        if add not in ("[M+H]+", "[M-H]-"):
            continue
        mz, it = clean_spec(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
        if len(mz) == 0:
            continue
        mol_specs.setdefault(mid, []).append((add, energy_ev(r.collision_energy_ev), mz, it))

    ev_path = Path("/kaggle/working/frozen_candidate_evidence.parquet")
    lib_max_default = {}
    if ev_path.is_file():
        ev = pd.read_parquet(ev_path, columns=["molecule_id", "library_max"])
        lib_max_default = {str(k): float(v) for k, v in ev.groupby("molecule_id")["library_max"].max().items()}

    def run_w180_fiora_fusion(work_dir: Path, sub_path: Path, lib_shield_override=None, tag="live"):
        t0 = time.time()
        sub_orig = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        col = "smiles" if "smiles" in sub_orig.columns else "predicted_smiles"
        lib_map = lib_max_default if lib_shield_override is None else dict(lib_shield_override)

        rows = []
        active_mids = []
        n_shielded = 0
        for mid, raw_s in zip(sub_orig["molecule_id"].astype(str), sub_orig[col].astype(str)):
            cands = [s for s in re.split(r"[; ]", raw_s.strip()) if s]
            sep = ";" if ";" in raw_s or len(cands) <= 1 else " "
            rows.append((mid, cands, sep, raw_s))
            if len(cands) >= 3 and mid in mol_specs:
                if lib_map.get(mid, 0.0) >= W180_LIB_SHIELD_TAU:
                    n_shielded += 1
                else:
                    active_mids.append(mid)

        mol_cand_scores = {}
        n_scored_cands = 0
        n_failed_cands = 0
        n_pos_specs = sum(1 for m in active_mids for a, _, _, _ in mol_specs[m] if a == "[M+H]+")
        n_neg_specs = sum(1 for m in active_mids for a, _, _, _ in mol_specs[m] if a == "[M-H]-")

        row_map = {mid: cands[:25] for mid, cands, _, _ in rows}
        for cs in range(0, len(active_mids), W180_CHUNK_MOLS):
            chunk_mids = active_mids[cs : cs + W180_CHUNK_MOLS]
            chunk_smis = sorted({s for m in chunk_mids for s in row_map[m]})
            chunk_cache = {}
            for smi in chunk_smis:
                feat = featurize_smi(smi)
                if feat is not None:
                    chunk_cache[smi] = feat
                else:
                    n_failed_cands += 1

            queries = sorted({(smi, add, ce) for m in chunk_mids for smi in row_map[m] if smi in chunk_cache for add, ce, _, _ in mol_specs[m]})
            sim_cache = {}
            with torch.no_grad():
                for s in range(0, len(queries), W180_BATCH_SIZE):
                    ch = queries[s : s + W180_BATCH_SIZE]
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
                    bout = model(Batch.from_data_list(dlist).to(device))
                    fp = bout["fragment_probs"].detach().cpu().numpy()
                    sp = bout["segment_ptr"].detach().cpu().numpy()
                    for i, (smi, add, ce) in enumerate(ch):
                        probs = fp[sp[i] : sp[i + 1]]
                        mz_acc = {}
                        for fidx, mz_val, annot in chunk_cache[smi]["slots"][add]:
                            inten = float(probs[-1] if fidx < 0 else probs[fidx])
                            if inten > 0.001 or fidx < 0:
                                k = (mz_val, annot)
                                mz_acc[k] = mz_acc.get(k, 0.0) + inten
                        if mz_acc:
                            mzs = np.asarray([k[0] for k in mz_acc], dtype=np.float64)
                            its = np.asarray(list(mz_acc.values()), dtype=np.float64)
                            o = np.argsort(mzs)
                            sim_cache[(smi, add, ce)] = (mzs[o], its[o])
                        else:
                            sim_cache[(smi, add, ce)] = (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64))

            for m in chunk_mids:
                specs = mol_specs[m]
                scs = []
                for smi in row_map[m]:
                    if smi not in chunk_cache:
                        scs.append(None)
                        continue
                    sims = []
                    for add, ce, mz_q, it_q in specs:
                        pm, pi = sim_cache.get((smi, add, ce), (np.zeros(0), np.zeros(0)))
                        sims.append(entropy_sim(mz_q, it_q, pm, pi))
                    if sims:
                        scs.append(float(np.mean(sims)))
                        n_scored_cands += 1
                    else:
                        scs.append(None)
                mol_cand_scores[m] = scs

            chunk_cache.clear()
            sim_cache.clear()
            gc.collect()

        new_preds = []
        n_reranked = 0
        n_top5_changed = 0
        n_r1_moved = 0
        for mid, cands, sep, raw_s in rows:
            top25 = cands[:25]
            scs = mol_cand_scores.get(mid)
            if scs is None or len(top25) < 3:
                new_preds.append(raw_s)
                continue
            zf, n_ok = zscore(scs)
            if n_ok < 2 or float(np.std(zf)) <= 1e-8:
                new_preds.append(raw_s)
                continue
            bs = np.array([1.0 / (i + 1) for i in range(len(top25))], dtype=np.float64)
            zb = (bs - float(bs.mean())) / max(float(bs.std()), 1e-6)
            comb = zb + W180_FIORA_ALPHA * zf
            order = [0] + sorted(range(1, len(top25)), key=lambda i: (-float(comb[i]), i))
            assert order[0] == 0, "KEEP1 index violation"
            reordered = [top25[i] for i in order]
            assert reordered[0] == top25[0], "KEEP1 SMILES violation"
            if reordered != top25:
                n_reranked += 1
                if reordered[0] != top25[0]:
                    n_r1_moved += 1
                if reordered[:5] != top25[:5]:
                    n_top5_changed += 1
            new_preds.append(sep.join(reordered + cands[25:]))

        new_df = sub_orig.copy()
        new_df[col] = new_preds
        assert new_df["molecule_id"].tolist() == sub_orig["molecule_id"].tolist(), "molecule order changed"
        for a, b in zip(sub_orig[col], new_df[col]):
            assert sorted(s for s in re.split(r"[; ]", a) if s) == sorted(s for s in re.split(r"[; ]", b) if s), "cand set changed"
            assert a.split(";")[0] == b.split(";")[0], "Rank-1 changed under KEEP1"

        tmp_path = sub_path.with_name("submission.w180_fiora.tmp.csv")
        new_df.to_csv(tmp_path, index=False)
        assert pd.read_csv(tmp_path, dtype=str, keep_default_na=False).equals(new_df), "CSV roundtrip mismatch"
        shutil.copyfile(sub_path, work_dir / "submission_pre_w180_fiora.csv")
        os.replace(tmp_path, sub_path)

        return {
            "tag": tag,
            "status": "written",
            "device": str(device),
            "batch_max_diff": batch_max_diff,
            "alpha": W180_FIORA_ALPHA,
            "lib_shield_tau": W180_LIB_SHIELD_TAU,
            "n_rows": len(sub_orig),
            "n_active_mols": len(active_mids),
            "n_shielded": n_shielded,
            "n_pos_specs": n_pos_specs,
            "n_neg_specs": n_neg_specs,
            "fiora_scored_cands": n_scored_cands,
            "fiora_failed_cands": n_failed_cands,
            "reranked": n_reranked,
            "top5_changed": n_top5_changed,
            "r1_moved": n_r1_moved,
            "seconds": round(time.time() - t0, 2),
        }

    is_rerun = bool(globals().get("IS_RERUN"))
    sub_p = Path("/kaggle/working/submission.csv")
    aud = run_w180_fiora_fusion(Path("/kaggle/working"), sub_p, lib_shield_override=None, tag=("rerun" if is_rerun else "commit_main"))

    if not is_rerun:
        sub_df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        col = "smiles" if "smiles" in sub_df.columns else "predicted_smiles"
        valid_active = sub_df[
            sub_df["molecule_id"].astype(str).isin(set(mol_specs))
            & sub_df[col].map(lambda s: len([x for x in str(s).split(";") if x]) >= 3)
        ].head(4).copy()
        assert len(valid_active) >= 1, "No active molecules in visible smoke test for FIORA selftest"
        with tempfile.TemporaryDirectory(prefix="w180_fiora_st_") as td:
            tdp = Path(td)
            st_sub = tdp / "submission.csv"
            valid_active.to_csv(st_sub, index=False)
            st_aud = run_w180_fiora_fusion(tdp, st_sub, lib_shield_override={}, tag="commit_selftest")
            assert st_aud["status"] == "written", st_aud
            assert st_aud["batch_max_diff"] < 1e-5, st_aud
            assert st_aud["fiora_scored_cands"] > 0, st_aud
            assert st_aud["r1_moved"] == 0, st_aud
            assert st_aud["reranked"] >= 1, st_aud
            aud["commit_selftest"] = st_aud

    Path("/kaggle/working/w180_fiora_audit.json").write_text(json.dumps(aud, indent=2) + "\n")
    print("[w180_fiora]", json.dumps(aud), flush=True)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


if W180_FIORA_ON:
    try:
        _run_w180_fiora_cell()
    except Exception as _exc:
        import traceback
        traceback.print_exc()
        if not globals().get("IS_RERUN"):
            raise
        print(f"[w180_fiora] failed in scoring rerun: submission.csv kept ({_exc!r})", flush=True)
'''


def _compress_cell(src: str, tag: str) -> dict:
    compile(src, f"{tag}.py", "exec")
    b85 = base64.b85encode(lzma.compress(src.encode("utf-8"))).decode("ascii")
    packed = (
        f"# ===== {tag} (lzma+b85 packed cleanly under 1MB Kaggle limit) =====\n"
        f"import base64 as _w180_b64, lzma as _w180_lz\n"
        f"exec(_w180_lz.decompress(_w180_b64.b85decode({b85!r})).decode('utf-8'))\n"
    )
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in packed.splitlines()],
    }


def build(cosmorin_dump: Path, w172_nb: Path, out_dir: Path) -> None:
    compile(W180_FIORA_CELL, "w180_fiora_cell.py", "exec")
    tail_code = extract_e160_tail_cell_code(w172_nb)

    raw_obj = json.loads(cosmorin_dump.read_text())
    meta_src = raw_obj["metadata"]
    nb = json.loads(raw_obj["blob"]["source"])

    # Locate raw indices of code[38] (c2a), code[39] (neon17), code[40] (proof)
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
        + [_compress_cell(tail_code, "w180_cell_a_e160_tail")]
        + [_compress_cell(c_neon_src, "cosmorin_cell39_neon17_12arch_fdb")]
        + [_compress_cell(W180_FIORA_CELL, "w180_cell_b_fiora_os")]
        + nb["cells"][idx_neon17 + 1 :]
    )
    nb["cells"] = new_cells

    datasets = list(meta_src["dataset_data_sources"])
    if "ahmedberatozer/casmi26-fiora-os-v1" not in datasets:
        datasets.append("ahmedberatozer/casmi26-fiora-os-v1")
    assert len(datasets) == 25, len(datasets)

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_txt = json.dumps(nb, separators=(",", ":"))
    assert len(nb_txt.encode("utf-8")) < 1_000_000, f"Notebook too large: {len(nb_txt.encode('utf-8'))} bytes"
    (out_dir / "run.ipynb").write_text(nb_txt)
    kmeta = {
        "id": "qingyu1232/enveda-075-w180-0532-e160tail-fiora",
        "title": "enveda-075-w180-0532-e160tail-fiora",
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
    print(f"Built {out_dir / 'run.ipynb'} (cells={len(new_cells)}, bytes={len(nb_txt.encode('utf-8'))}, datasets={len(datasets)})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cosmorin-dump", type=Path, default=DEFAULT_COSMORIN_DUMP)
    p.add_argument("--w172-nb", type=Path, default=DEFAULT_W172_NB)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    build(args.cosmorin_dump, args.w172_nb, args.out_dir)


if __name__ == "__main__":
    main()
