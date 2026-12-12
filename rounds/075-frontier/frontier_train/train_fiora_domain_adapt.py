"""Batched domain-adaptation trainer for FIORA-OS v1.0.0 on Wave170 leak-free shards.

Fixes upstream PyG batch subgraph index masking bug (-1 + ptr[g] != -1) via monkey-patch
and freezes RT/CCS heads while fine-tuning GNN + edge/precursor predictors on
[M+H]+ and [M-H]- MS/MS spectra (weighted toward timsTOF and negative mode).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import subprocess
import sys
import time
import types
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def _as_list(v: Any) -> list[Any]:
    return [] if v is None else list(v)


def locate_shard(data_dir: Path, name: str) -> Path:
    hits = sorted(data_dir.rglob(name), key=lambda p: (len(p.parts), str(p)))
    if not hits:
        raise FileNotFoundError(f"Missing {name} under {data_dir}")
    return hits[0]


def resolve_fiora_root(data_dir: Path, fiora_root: Path | None) -> Path:
    if fiora_root is not None and fiora_root.is_dir():
        return fiora_root
    state_hits = sorted(data_dir.rglob("fiora_OS_v1.0.0_state.pt"), key=lambda p: (len(p.parts), str(p)))
    if state_hits:
        return state_hits[0].resolve().parent.parent
    local_default = Path("/content/fiora_work/fiora_os")
    if local_default.is_dir():
        return local_default
    raise FileNotFoundError("Could not locate fiora_OS_v1.0.0_state.pt or --fiora-root")


def ensure_fiora_env(fiora_root: Path, site_dir: Path = Path("/kaggle/working/fiora_site")) -> None:
    """Install offline FIORA wheels if missing and expose fiora source on sys.path."""
    need_install = False
    for mod in ("torch_geometric", "treelib", "pyteomics", "spectrum_utils", "fastobo", "lark", "appdirs"):
        try:
            __import__(mod)
        except ImportError:
            need_install = True
            break

    wheels_dir = fiora_root / "wheels"
    if need_install and wheels_dir.is_dir():
        site_dir.mkdir(parents=True, exist_ok=True)
        whls = sorted(wheels_dir.glob("*.whl"))
        pure_or_dep = [str(w) for w in whls if "torch_scatter" not in w.name]
        scatter_whls = [str(w) for w in whls if "torch_scatter" in w.name]
        if pure_or_dep:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(site_dir), *pure_or_dep],
                check=False,
            )
        if scatter_whls:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(site_dir), *scatter_whls],
                check=False,
            )
        if str(site_dir) not in sys.path:
            sys.path.insert(0, str(site_dir))

    fm_hits = sorted(fiora_root.rglob("FioraModel.py"), key=lambda p: len(p.parts))
    if not fm_hits:
        raise FileNotFoundError(f"FioraModel.py not found under {fiora_root}")
    src_dir = fm_hits[0].resolve().parent.parent.parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def patch_edge_module(model: nn.Module) -> None:
    """Fix upstream EdgePropertyPredictor bug where (-1 + ptr[g] != -1) leaks prior-graph atoms."""
    ep = model.edge_module

    def fixed_concat_node_pairs(self: Any, X: torch.Tensor, batch: Any) -> torch.Tensor:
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


# ---------------------------------------------------------------------------
# Process-local FIORA featurizers & fragment-tree matchers
# ---------------------------------------------------------------------------
_WCTX: dict[str, Any] = {}


def _init_worker(src_dir: str, site_dir: str, sets_json: str) -> None:
    warnings.filterwarnings("ignore")
    if site_dir and Path(site_dir).is_dir() and site_dir not in sys.path:
        sys.path.insert(0, site_dir)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
    from fiora.MOL.Metabolite import Metabolite
    from fiora.MOL.constants import DEFAULT_MODE_MAP, DEFAULT_MODES

    sets = json.loads(sets_json) if sets_json else {}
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
    neg_modes = [m.replace("]+", "]-") for m in DEFAULT_MODES]
    neg_mode_map = {m: i for i, m in enumerate(neg_modes)}
    _WCTX.update(
        Metabolite=Metabolite,
        node_enc=node_enc,
        bond_enc=bond_enc,
        setup_enc=setup_enc,
        rt_enc=rt_enc,
        pos_modes=list(DEFAULT_MODES),
        pos_map=dict(DEFAULT_MODE_MAP),
        neg_modes=neg_modes,
        neg_map=neg_mode_map,
    )


def _clean_ce(ce_val: Any) -> float:
    try:
        v = float(ce_val)
        if not math.isfinite(v):
            return 40.0
        return float(np.clip(v, 5.0, 100.0))
    except (TypeError, ValueError):
        return 40.0


def _process_mol_group(task: tuple[str, str, list[tuple[str, float, bool, list[float], list[float]]]]) -> dict[str, Any] | None:
    """Featurize one molecule once and match all of its [M+H]+/[M-H]- spectra."""
    key14, smiles, spec_rows = task
    Metabolite = _WCTX["Metabolite"]
    try:
        m = Metabolite(smiles)
        if not m.is_single_connected_structure():
            return None
        m.create_molecular_structure_graph()
        m.compute_graph_attributes(_WCTX["node_enc"], _WCTX["bond_enc"])
        if len(m.edges_as_tuples) == 0:
            return None
        m.fragment_MOL(depth=1)
    except Exception:
        return None

    l_valid = (m.subgraph_idx_left >= 0).sum(dim=1)
    r_valid = (m.subgraph_idx_right >= 0).sum(dim=1)
    sub_w = int(max(1, int(l_valid.max().item()), int(r_valid.max().item())))
    # Safety check: verify left-packed invariant holds for trimming
    if sub_w < m.subgraph_idx_left.size(1):
        if bool((m.subgraph_idx_left[:, sub_w:] >= 0).any()) or bool((m.subgraph_idx_right[:, sub_w:] >= 0).any()):
            sub_w = int(m.subgraph_idx_left.size(1))

    mol_payload = {
        "key14": key14,
        "x": m.node_features.to(torch.int16).cpu().numpy(),
        "edge_index": m.edges.t().contiguous().to(torch.int16).cpu().numpy(),
        "edge_type": m.edge_bond_types.to(torch.uint8).cpu().numpy(),
        "edge_attr": m.bond_features.to(torch.int16).cpu().numpy(),
        "edge_elem_comp": m.subgraph_elem_comp.to(torch.float16).cpu().numpy(),
        "sub_left": m.subgraph_idx_left[:, :sub_w].to(torch.int16).cpu().numpy(),
        "sub_right": m.subgraph_idx_right[:, :sub_w].to(torch.int16).cpu().numpy(),
        "sub_w": sub_w,
    }

    by_add: dict[str, list[tuple[float, bool, list[float], list[float]]]] = defaultdict(list)
    for add, ce, is_tims, mzs, ints in spec_rows:
        if add in ("[M+H]+", "[M-H]-"):
            by_add[add].append((ce, is_tims, mzs, ints))

    matched_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, str]] = []
    for add, rows in by_add.items():
        if add == "[M-H]-":
            m.fragmentation_tree.set_fragment_modes(_WCTX["neg_modes"])
            mmap = _WCTX["neg_map"]
        else:
            m.fragmentation_tree.set_fragment_modes(_WCTX["pos_modes"])
            mmap = _WCTX["pos_map"]
        for ce, is_tims, mzs, ints in rows:
            mz_a = np.asarray(mzs, dtype=np.float64)
            it_a = np.asarray(ints, dtype=np.float64)
            mask = np.isfinite(mz_a) & (mz_a > 0.0) & np.isfinite(it_a) & (it_a > 0.0)
            if not mask.any():
                continue
            mz_l = mz_a[mask].tolist()
            it_l = it_a[mask].tolist()
            try:
                m.add_metadata(
                    {"name": "q", "collision_energy": _clean_ce(ce), "instrument": "HCD", "precursor_mode": add},
                    _WCTX["setup_enc"],
                    _WCTX["rt_enc"],
                )
                m.match_fragments_to_peaks(mz_l, it_l, mode_map_override=mmap, tolerance=50e-6)
                cnt = float(m.compiled_countsALL.sum().item())
                cov = float(m.match_stats.get("coverage", 0.0))
                probs = m.compiled_probsALL
                if cnt <= 0.0 or cov < 0.05 or not bool(torch.isfinite(probs).all()):
                    continue
                if is_tims and add == "[M-H]-":
                    w = 2.5
                elif is_tims:
                    w = 2.0
                elif add == "[M-H]-":
                    w = 1.5
                else:
                    w = 1.0
                matched_specs.append((
                    m.setup_features.to(torch.float16).cpu().numpy(),
                    m.rt_setup_features.to(torch.float16).cpu().numpy(),
                    probs.to(torch.float16).cpu().numpy(),
                    w,
                    is_tims,
                    add,
                ))
            except Exception:
                continue

    if not matched_specs:
        return None
    return {"mol": mol_payload, "specs": matched_specs}


def build_matched_dataset(
    df: pd.DataFrame, max_rows: int, src_dir: str, site_dir: str, sets_json: str, desc: str,
) -> tuple[list[dict[str, Any]], list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float, bool, str]]]:
    """Group spectra by molecule and run parallel FIORA graph/peak matching."""
    t0 = time.monotonic()
    # Prioritize timsTOF + [M-H]- when capping rows
    work_df = df[df["adduct"].isin(["[M+H]+", "[M-H]-"])].copy()
    is_tims = work_df["instrument_type"].astype(str).str.lower().str.contains("timstof", regex=False)
    is_neg = work_df["adduct"].astype(str).eq("[M-H]-")
    tier = np.where(is_tims & is_neg, 0, np.where(is_tims, 1, np.where(is_neg, 2, 3)))
    work_df["_tier"] = tier
    work_df = work_df.sort_values("_tier", kind="stable")
    if max_rows and len(work_df) > max_rows:
        work_df = work_df.iloc[:max_rows]

    grouped: dict[str, tuple[str, list[tuple[str, float, bool, list[float], list[float]]]]] = {}
    for r in work_df.itertuples(index=False):
        k = str(r.canon_key14)
        smi = str(r.normalized_smiles)
        ce = _clean_ce(getattr(r, "collision_energy_ev_f64", float("nan")))
        tims = "timstof" in str(getattr(r, "instrument_type", "")).lower()
        row_t = (str(r.adduct), ce, tims, list(r.ms2_mzs_top64), list(r.ms2_ints_top64))
        if k not in grouped:
            grouped[k] = (smi, [row_t])
        else:
            grouped[k][1].append(row_t)

    tasks = [(k, v[0], v[1]) for k, v in grouped.items()]
    mol_bank: list[dict[str, Any]] = []
    specs: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float, bool, str]] = []
    workers = min(4, os.cpu_count() or 1)
    if len(tasks) >= 200 and workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(src_dir, site_dir, sets_json),
        ) as ex:
            for done_i, res in enumerate(ex.map(_process_mol_group, tasks, chunksize=32), 1):
                if res is not None:
                    mi = len(mol_bank)
                    mol_bank.append(res["mol"])
                    for sp in res["specs"]:
                        specs.append((mi, *sp))
                if done_i % 10000 == 0:
                    print(f"[{desc}] {done_i}/{len(tasks)} mols -> {len(specs)} matched spectra ({time.monotonic() - t0:.1f}s)", flush=True)
    else:
        _init_worker(src_dir, site_dir, sets_json)
        for task in tasks:
            res = _process_mol_group(task)
            if res is not None:
                mi = len(mol_bank)
                mol_bank.append(res["mol"])
                for sp in res["specs"]:
                    specs.append((mi, *sp))

    print(
        f"[{desc}] Ready: {len(mol_bank)}/{len(tasks)} mols, {len(specs)} matched spectra in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return mol_bank, specs


class FioraMatchedDataset(Dataset):
    def __init__(self, specs: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float, bool, str]]):
        self.specs = specs

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, idx: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, float]:
        mi, sg, rt, tgt, w, _, _ = self.specs[idx]
        return mi, sg, rt, tgt, w


def make_collate_fn(mol_bank: list[dict[str, Any]]):
    from torch_geometric.data import Batch, Data

    def _collate(items: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]]) -> tuple[Any, torch.Tensor, torch.Tensor]:
        max_w = max(mol_bank[mi]["sub_w"] for mi, *_ in items)
        data_list = []
        targets = []
        weights = []
        for mi, sg, rt, tgt, w in items:
            m = mol_bank[mi]
            e = m["edge_index"].shape[1]
            sub_w = m["sub_w"]
            sub_l = torch.full((e, max_w), -1, dtype=torch.long)
            sub_r = torch.full((e, max_w), -1, dtype=torch.long)
            sub_l[:, :sub_w] = torch.from_numpy(m["sub_left"]).to(torch.long)
            sub_r[:, :sub_w] = torch.from_numpy(m["sub_right"]).to(torch.long)
            sg_t = torch.from_numpy(sg).to(torch.float32)
            data_list.append(
                Data(
                    x=torch.from_numpy(m["x"]).to(torch.long),
                    edge_index=torch.from_numpy(m["edge_index"]).to(torch.long),
                    edge_type=torch.from_numpy(m["edge_type"]).to(torch.long),
                    edge_attr=torch.from_numpy(m["edge_attr"]).to(torch.long),
                    edge_elem_comp=torch.from_numpy(m["edge_elem_comp"]).to(torch.float32),
                    subgraph_idx_left=sub_l,
                    subgraph_idx_right=sub_r,
                    static_graph_features=sg_t,
                    static_edge_features=sg_t.expand(e, -1).contiguous(),
                    static_rt_features=torch.from_numpy(rt).to(torch.float32),
                )
            )
            targets.append(torch.from_numpy(tgt).to(torch.float32))
            weights.append(float(w))
        batch = Batch.from_data_list(data_list)
        return batch, torch.cat(targets, dim=0), torch.tensor(weights, dtype=torch.float32)

    return _collate


def graphwise_kl_vectorized(
    y_pred: torch.Tensor, y_true: torch.Tensor, segment_ptr: torch.Tensor, weights: torch.Tensor, eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-graph normalized KL without CPU-GPU sync loops."""
    num_graphs = segment_ptr.numel() - 1
    lengths = segment_ptr[1:] - segment_ptr[:-1]
    seg_ids = torch.repeat_interleave(torch.arange(num_graphs, device=y_pred.device), lengths)

    q = y_pred.float().clamp_min(eps)
    q_sum = torch.zeros(num_graphs, device=q.device, dtype=torch.float32).index_add_(0, seg_ids, q).clamp_min(eps)
    q = q / q_sum[seg_ids]

    p = y_true.float().clamp_min(0.0)
    p_sum = torch.zeros(num_graphs, device=p.device, dtype=torch.float32).index_add_(0, seg_ids, p).clamp_min(eps)
    p = p / p_sum[seg_ids]

    kl_elem = p * (p.clamp_min(eps).log() - q.log())
    kl_per_graph = torch.zeros(num_graphs, device=q.device, dtype=torch.float32).index_add_(0, seg_ids, kl_elem)
    unweighted = kl_per_graph.mean()
    weighted = (kl_per_graph * weights).sum() / weights.sum().clamp_min(eps)
    return weighted, unweighted


# ---------------------------------------------------------------------------
# Fast cached Wave-151 simulator / evaluator (exact SimulationFramework parity)
# ---------------------------------------------------------------------------
def _entropy_weight(p: np.ndarray) -> np.ndarray:
    p = p / max(float(p.sum()), 1e-12)
    nz = p > 0
    s = -float(np.sum(p[nz] * np.log(p[nz])))
    if s < 3.0:
        p = p ** (0.25 + 0.25 * s)
        p = p / max(float(p.sum()), 1e-12)
    return p


def _entropy_sim(mz1: np.ndarray, i1: np.ndarray, mz2: np.ndarray, i2: np.ndarray, tol: float = 0.02) -> float:
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    a = _entropy_weight(i1)
    b = _entropy_weight(i2)
    used = np.zeros(len(mz2), dtype=bool)
    merged: list[float] = []
    ua = np.zeros(len(mz1), dtype=bool)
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
    ab = rest * 0.5
    ab = ab[ab > 0]
    ha = float(-np.sum(a[a > 0] * np.log(a[a > 0])))
    hb = float(-np.sum(b[b > 0] * np.log(b[b > 0])))
    hab = float(-np.sum(ab * np.log(ab)))
    return float(max(0.0, 1.0 - (2.0 * hab - ha - hb) / math.log(4.0)))


def _explained_tic(mz_obs: np.ndarray, it_obs: np.ndarray, mz_pred: np.ndarray, tol: float = 0.02) -> float:
    tot = float(np.sum(it_obs))
    if tot <= 0.0 or len(mz_pred) == 0:
        return 0.0
    hit = sum(float(it) for m, it in zip(mz_obs, it_obs) if bool(np.any(np.abs(mz_pred - m) <= tol)))
    return hit / tot


class Wave151FastEval:
    """Pre-compiles all Wave-151 (candidate SMILES, condition) queries for ~45s batched GPU eval."""

    def __init__(self, eval_df: pd.DataFrame, sets: dict[str, Any]):
        from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
        from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
        from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
        from fiora.MOL.Metabolite import Metabolite
        from fiora.MOL.constants import DEFAULT_MODE_MAP

        self.node_enc = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
        self.bond_enc = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
        self.setup_enc = CovariateFeatureEncoder(
            feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
            sets_overwrite=sets,
        )
        self.rt_enc = CovariateFeatureEncoder(feature_list=["molecular_weight", "precursor_mode", "instrument"], sets_overwrite=sets)
        self.setup_enc.normalize_features["collision_energy"]["max"] = 100.0
        self.setup_enc.normalize_features["molecular_weight"]["max"] = 1000.0
        self.rt_enc.normalize_features["molecular_weight"]["max"] = 1000.0

        e180 = eval_df[eval_df["panel"].isin(["e180121", "e18096"])].reset_index(drop=True)
        self.enabled = len(e180) > 0
        if not self.enabled:
            return

        t0 = time.monotonic()
        self.mol_cands: dict[str, list[str]] = {}
        self.mol_ckeys: dict[str, list[str]] = {}
        self.mol_truth: dict[str, str] = {}
        self.mol_specs: dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]] = defaultdict(list)

        for r in e180.itertuples(index=False):
            mid = str(r.molecule_id)
            self.mol_truth[mid] = str(r.canon_key14)
            if mid not in self.mol_cands:
                self.mol_cands[mid] = _as_list(r.candidate_smiles_top25)
                self.mol_ckeys[mid] = _as_list(r.candidate_key14s_top25)
            add = str(r.adduct)
            if add not in ("[M+H]+", "[M-H]-"):
                continue
            ce = _clean_ce(getattr(r, "collision_energy_ev_f64", float("nan")))
            mz = np.asarray(r.ms2_mzs_top64, dtype=np.float64)
            it = np.asarray(r.ms2_ints_top64, dtype=np.float64)
            keep = np.isfinite(mz) & (mz > 0.0) & np.isfinite(it) & (it > 0.0)
            if keep.any():
                self.mol_specs[mid].append((add, ce, mz[keep], it[keep]))

        # Cache unique candidate molecule graphs & exact sparse spectrum projection maps
        self.cand_cache: dict[str, dict[str, Any] | None] = {}
        uniq_smis = sorted({s for cs in self.mol_cands.values() for s in cs})
        m_stride = len(DEFAULT_MODE_MAP) * 2
        for smi in uniq_smis:
            try:
                m = Metabolite(smi)
                if not m.is_single_connected_structure():
                    self.cand_cache[smi] = None
                    continue
                m.create_molecular_structure_graph()
                m.compute_graph_attributes(self.node_enc, self.bond_enc)
                if len(m.edges_as_tuples) == 0:
                    self.cand_cache[smi] = None
                    continue
                m.fragment_MOL(depth=1)
                m.add_metadata({"name": "q", "collision_energy": 40.0, "instrument": "HCD", "precursor_mode": "[M+H]+"}, self.setup_enc, self.rt_enc)

                edge_map = m.fragmentation_tree.edge_map
                root = edge_map[None]
                slots: dict[str, list[tuple[int, float, str]]] = {}
                for pm in ("[M+H]+", "[M-H]-"):
                    items: list[tuple[int, float, str]] = [(-1, float(root.mz[pm]), f"{root.smiles}//{pm}")]
                    for ei, edge in enumerate(m.edges_as_tuples):
                        if edge[0] > edge[1]:
                            continue
                        fr = edge_map.get(edge)
                        if not fr:
                            continue
                        lf = fr.get("left")
                        if lf:
                            for mode, midx in DEFAULT_MODE_MAP.items():
                                mstr = mode if pm == "[M+H]+" else mode.replace("]+", "]-")
                                items.append((ei * m_stride + midx, float(lf.mz[mode]), f"{lf.smiles}//{mstr}"))
                        rf = fr.get("right")
                        if rf:
                            for mode, midx in DEFAULT_MODE_MAP.items():
                                cidx = (midx + len(DEFAULT_MODE_MAP)) % m_stride
                                mstr = mode if pm == "[M+H]+" else mode.replace("]+", "]-")
                                items.append((ei * m_stride + cidx, float(rf.mz[mode]), f"{rf.smiles}//{mstr}"))
                    slots[pm] = items

                l_v = int((m.subgraph_idx_left >= 0).sum(dim=1).max().item())
                r_v = int((m.subgraph_idx_right >= 0).sum(dim=1).max().item())
                sw = max(1, l_v, r_v)
                self.cand_cache[smi] = {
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
                self.cand_cache[smi] = None

        # Enumerate all unique (smi, add, ce) queries
        self.queries: list[tuple[str, str, float]] = []
        seen_q: set[tuple[str, str, float]] = set()
        for mid, cs in self.mol_cands.items():
            conds = sorted({(a, ce) for a, ce, _, _ in self.mol_specs[mid]})
            for smi in cs:
                if self.cand_cache.get(smi) is None:
                    continue
                for a, ce in conds:
                    qt = (smi, a, ce)
                    if qt not in seen_q:
                        seen_q.add(qt)
                        self.queries.append(qt)
        self.q_idx_map = {q: i for i, q in enumerate(self.queries)}
        print(f"[W151FastEval] Cached {len(self.cand_cache)} mols, {len(self.queries)} (mol,cond) queries in {time.monotonic() - t0:.1f}s", flush=True)

    @torch.no_grad()
    def evaluate(self, model: nn.Module, device: torch.device, batch_size: int = 96) -> dict[str, Any]:
        if not self.enabled:
            return {}
        from torch_geometric.data import Batch, Data

        model.eval()
        t0 = time.monotonic()
        pred_vecs: list[np.ndarray] = []
        for s in range(0, len(self.queries), batch_size):
            chunk = self.queries[s : s + batch_size]
            max_w = max(self.cand_cache[smi]["sub_w"] for smi, _, _ in chunk)
            dlist = []
            for smi, add, ce in chunk:
                c = self.cand_cache[smi]
                m = c["mol"]
                m.add_metadata({"name": "q", "collision_energy": ce, "instrument": "HCD", "precursor_mode": add}, self.setup_enc, self.rt_enc)
                e = c["edge_index"].shape[1]
                sw = c["sub_w"]
                sl = torch.full((e, max_w), -1, dtype=torch.long)
                sr = torch.full((e, max_w), -1, dtype=torch.long)
                sl[:, :sw] = c["sub_left"]
                sr[:, :sw] = c["sub_right"]
                sg = m.setup_features.to(torch.float32)
                dlist.append(
                    Data(
                        x=c["x"], edge_index=c["edge_index"], edge_type=c["edge_type"],
                        edge_attr=c["edge_attr"], edge_elem_comp=c["edge_elem_comp"],
                        subgraph_idx_left=sl, subgraph_idx_right=sr,
                        static_graph_features=sg, static_edge_features=sg.expand(e, -1).contiguous(),
                        static_rt_features=m.rt_setup_features.to(torch.float32),
                    )
                )
            batch = Batch.from_data_list(dlist).to(device)
            out = model(batch)
            fp = out["fragment_probs"].detach().cpu().numpy()
            sp = out["segment_ptr"].detach().cpu().numpy()
            for i in range(len(chunk)):
                pred_vecs.append(fp[sp[i] : sp[i + 1]])

        # Project sparse probabilities -> exact sim spectra matching SimulationFramework.simulate_spectrum
        sim_cache: dict[tuple[str, str, float], tuple[np.ndarray, np.ndarray]] = {}
        for qi, (smi, add, ce) in enumerate(self.queries):
            probs = pred_vecs[qi]
            slots = self.cand_cache[smi]["slots"][add]
            mz_acc: dict[tuple[float, str], float] = {}
            for fidx, mz_val, annot in slots:
                inten = float(probs[-1] if fidx < 0 else probs[fidx])
                if inten > 0.001 or fidx < 0:
                    key = (mz_val, annot)
                    mz_acc[key] = mz_acc.get(key, 0.0) + inten
            if mz_acc:
                mzs = np.asarray([k[0] for k in mz_acc], dtype=np.float64)
                its = np.asarray(list(mz_acc.values()), dtype=np.float64)
                o = np.argsort(mzs)
                sim_cache[(smi, add, ce)] = (mzs[o], its[o])
            else:
                sim_cache[(smi, add, ce)] = (np.zeros(0), np.zeros(0))

        # Score candidates and measure explained TIC
        cand_scores: dict[str, list[float | None]] = {}
        tics: list[float] = []
        for mid, cs in self.mol_cands.items():
            tk = self.mol_truth[mid]
            ckeys = self.mol_ckeys[mid]
            specs = self.mol_specs[mid]
            sc_list: list[float | None] = []
            for smi, ckey in zip(cs, ckeys):
                if self.cand_cache.get(smi) is None:
                    sc_list.append(None)
                    continue
                sims = []
                for add, ce, mz_q, it_q in specs:
                    pm, pi = sim_cache.get((smi, add, ce), (np.zeros(0), np.zeros(0)))
                    sims.append(_entropy_sim(mz_q, it_q, pm, pi))
                    if ckey == tk:
                        tics.append(_explained_tic(mz_q, it_q, pm))
                sc_list.append(float(np.mean(sims)) if sims else None)
            cand_scores[mid] = sc_list

        def _mrr(ord_dict: dict[str, list[str]]) -> float:
            vals = []
            for mid, tk in self.mol_truth.items():
                ks = ord_dict[mid]
                vals.append(1.0 / (ks.index(tk) + 1) if tk in ks else 0.0)
            return float(np.mean(vals))

        base_mrr = _mrr(self.mol_ckeys)
        standalone = {}
        for mid, ckeys in self.mol_ckeys.items():
            scs = cand_scores[mid]
            order = sorted(range(len(ckeys)), key=lambda i: (-(scs[i] if scs[i] is not None else -1e9), i))
            standalone[mid] = [ckeys[i] for i in order]

        best_k1, best_all = (0.0, 0.0), (0.0, 0.0)
        for alpha in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
            ok1, oall = {}, {}
            for mid, ckeys in self.mol_ckeys.items():
                scs = cand_scores[mid]
                valid = [v for v in scs if v is not None]
                if len(valid) >= 2 and float(np.std(valid)) > 1e-6:
                    mu, sd = float(np.mean(valid)), float(np.std(valid))
                    zf = [((v - mu) / sd if v is not None else 0.0) for v in scs]
                else:
                    zf = [0.0] * len(ckeys)
                bs = np.array([1.0 / (i + 1) for i in range(len(ckeys))], dtype=np.float64)
                zb = (bs - bs.mean()) / max(float(bs.std()), 1e-6)
                comb = zb + alpha * np.asarray(zf, dtype=np.float64)
                oall[mid] = [ckeys[i] for i in np.argsort(-comb, kind="stable")]
                ok1[mid] = [ckeys[0]] + [ckeys[i] for i in sorted(range(1, len(ckeys)), key=lambda i: -comb[i])]
            mk1, mall = _mrr(ok1), _mrr(oall)
            if mk1 > best_k1[0]:
                best_k1 = (mk1, alpha)
            if mall > best_all[0]:
                best_all = (mall, alpha)

        return {
            "n_mols": len(self.mol_truth),
            "mean_explained_tic": round(float(np.mean(tics)) if tics else 0.0, 4),
            "base_pre_strat_mrr25": round(base_mrr, 5),
            "fiora_standalone_mrr25": round(_mrr(standalone), 5),
            "fiora_keep1_blend_mrr25": round(best_k1[0], 5),
            "fiora_keep1_alpha": best_k1[1],
            "fiora_keep1_delta": round(best_k1[0] - base_mrr, 5),
            "fiora_allrank_blend_mrr25": round(best_all[0], 5),
            "fiora_allrank_alpha": best_all[1],
            "fiora_allrank_delta": round(best_all[0] - base_mrr, 5),
            "eval_sec": round(time.monotonic() - t0, 1),
        }


@torch.no_grad()
def evaluate_dev_kl(
    model: nn.Module, dev_specs: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float, bool, str]],
    dev_mols: list[dict[str, Any]], device: torch.device, batch_size: int = 128,
) -> dict[str, Any]:
    if not dev_specs:
        return {}
    model.eval()
    loader = DataLoader(FioraMatchedDataset(dev_specs), batch_size=batch_size, shuffle=False, collate_fn=make_collate_fn(dev_mols))
    all_kl, pos_kl, neg_kl = [], [], []
    spec_idx = 0
    for batch, y_true, w in loader:
        bs = len(w)
        adds = [dev_specs[spec_idx + i][6] for i in range(bs)]
        spec_idx += bs
        batch = batch.to(device)
        y_true = y_true.to(device)
        out = model(batch)
        y_pred = out["fragment_probs"]
        sp = out["segment_ptr"]
        lengths = sp[1:] - sp[:-1]
        seg_ids = torch.repeat_interleave(torch.arange(bs, device=device), lengths)
        q = y_pred.float().clamp_min(1e-8)
        q = q / torch.zeros(bs, device=device).index_add_(0, seg_ids, q).clamp_min(1e-8)[seg_ids]
        p = y_true.float().clamp_min(0.0)
        p = p / torch.zeros(bs, device=device).index_add_(0, seg_ids, p).clamp_min(1e-8)[seg_ids]
        kl_g = torch.zeros(bs, device=device).index_add_(0, seg_ids, p * (p.clamp_min(1e-8).log() - q.log())).cpu().numpy()
        for kval, add in zip(kl_g, adds):
            all_kl.append(float(kval))
            if add == "[M+H]+":
                pos_kl.append(float(kval))
            elif add == "[M-H]-":
                neg_kl.append(float(kval))
    return {
        "n_specs": len(all_kl),
        "mean_kl": round(float(np.mean(all_kl)), 5),
        "pos_MH_kl": round(float(np.mean(pos_kl)) if pos_kl else 0.0, 5),
        "neg_MH_kl": round(float(np.mean(neg_kl)) if neg_kl else 0.0, 5),
    }


def build_synthetic_smoke_df() -> pd.DataFrame:
    """Create valid positive [M+H]+ and negative [M-H]- synthetic spectra covering known fragment m/zs."""
    rows = [
        # Aspirin [M+H]+ and [M-H]-
        ("KEY_ASP", "O=C(O)c1ccccc1OC(=O)C", "[M+H]+", "positive", "timsTOF", 30.0, [121.0284, 138.0311, 163.0390, 181.0495], [0.9, 0.3, 0.5, 0.4]),
        ("KEY_ASP", "O=C(O)c1ccccc1OC(=O)C", "[M-H]-", "negative", "timsTOF", 30.0, [137.0244, 179.0350], [0.85, 0.35]),
        # Acetaminophen [M+H]+ and [M-H]-
        ("KEY_APAP", "CC(=O)Nc1ccc(O)cc1", "[M+H]+", "positive", "timsTOF", 35.0, [110.0600, 134.0600, 152.0706], [0.9, 0.25, 0.5]),
        ("KEY_APAP", "CC(=O)Nc1ccc(O)cc1", "[M-H]-", "negative", "QTOF", 35.0, [108.0455, 150.0561], [0.8, 0.4]),
        # Ibuprofen [M+H]+ and [M-H]-
        ("KEY_IBU", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "[M+H]+", "positive", "timsTOF", 25.0, [161.1325, 207.1380], [0.9, 0.3]),
        ("KEY_IBU", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "[M-H]-", "negative", "timsTOF", 25.0, [161.1325, 205.1234], [0.9, 0.3]),
        # Caffeine [M+H]+
        ("KEY_CAF", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "[M+H]+", "positive", "Orbitrap", 40.0, [138.0662, 195.0877], [0.9, 0.6]),
    ] * 12
    return pd.DataFrame(
        rows,
        columns=["canon_key14", "normalized_smiles", "adduct", "ionization_mode", "instrument_type", "collision_energy_ev_f64", "ms2_mzs_top64", "ms2_ints_top64"],
    )


def save_fiora_ckpt(model: Any, save_path: Path, dev: torch.device) -> None:
    raw = model.to("cpu")
    torch.save({"model_state": raw.state_dict(), "model_params": raw.model_params}, save_path)
    raw.to(dev)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--fiora-root", type=Path, default=None)
    p.add_argument("--save-dir", type=Path, default=Path("/kaggle/working/fiora_out"))
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--anchor-lambda", type=float, default=1e-4)
    p.add_argument("--max-train-rows", type=int, default=250000)
    p.add_argument("--smoke-synthetic", action="store_true")
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    fiora_root = resolve_fiora_root(args.data_dir, args.fiora_root)
    site_dir = Path("/kaggle/working/fiora_site")
    ensure_fiora_env(fiora_root, site_dir=site_dir)

    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    from fiora.GNN.FioraModel import FioraModel

    state_hits = sorted(fiora_root.rglob("fiora_OS_v1.0.0_state.pt"), key=lambda x: len(x.parts))
    state_path = state_hits[0]
    params_path = state_path.with_name(state_path.name.replace("_state.pt", "_params.json"))
    params = json.loads(params_path.read_text())
    sets_json = json.dumps(params.get("setup_features_categorical_set", {}))
    src_dir = str(Path(FioraModel.__module__.replace(".", "/") + ".py"))  # resolved below cleanly
    fm_hits = sorted(fiora_root.rglob("FioraModel.py"), key=lambda x: len(x.parts))
    src_dir = str(fm_hits[0].resolve().parent.parent.parent)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.save_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Init] device={device} fiora_root={fiora_root}", flush=True)

    # Run ProcessPool preprocessing BEFORE touching CUDA runtime
    if args.smoke_synthetic:
        tr_df = build_synthetic_smoke_df()
        dev_df = tr_df.iloc[:14].copy()
        eval_391_df = pd.DataFrame(columns=["panel"])
        epochs = 3
        batch_size = 16
        n_workers = 0
    else:
        tr_df = pd.read_parquet(locate_shard(args.data_dir, "fiora_train_400k.parquet"))
        dev_df = pd.read_parquet(locate_shard(args.data_dir, "dev_2k.parquet"))
        eval_391_df = pd.read_parquet(locate_shard(args.data_dir, "eval_391_bundle.parquet"))
        epochs = args.epochs
        batch_size = args.batch_size
        n_workers = 2 if (os.cpu_count() or 1) >= 2 else 0

    tr_mols, tr_specs = build_matched_dataset(tr_df, args.max_train_rows, src_dir, str(site_dir), sets_json, desc="FioraTrain")
    dev_mols, dev_specs = build_matched_dataset(dev_df, 0, src_dir, str(site_dir), sets_json, desc="FioraDev")
    assert len(tr_specs) >= 4, f"Too few matched training spectra: {len(tr_specs)}"

    model = FioraModel.load_from_state_dict(str(state_path).replace("_state.pt", ".pt")).to(device)
    patch_edge_module(model)
    for mod_name in ("RT_module", "CCS_module"):
        mod = getattr(model, mod_name, None)
        if mod is not None:
            for param in mod.parameters():
                param.requires_grad = False

    anchor_params = [(param, param.detach().clone()) for param in model.parameters() if param.requires_grad]
    trainable = [param for param, _ in anchor_params]

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    steps_per_ep = max(1, (len(tr_specs) + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return (1e-5 / args.lr) + 0.5 * (1.0 - (1e-5 / args.lr)) * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    loader = DataLoader(
        FioraMatchedDataset(tr_specs),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tr_mols),
        num_workers=n_workers,
        pin_memory=(device.type == "cuda"),
    )

    w151_eval = Wave151FastEval(eval_391_df, params.get("setup_features_categorical_set", {}))
    base_dev = evaluate_dev_kl(model, dev_specs, dev_mols, device)
    base_w151 = w151_eval.evaluate(model, device)
    print(f"[Baseline Zero-Shot] dev={json.dumps(base_dev)} w151={json.dumps(base_w151)}", flush=True)

    best_score = -1e9
    history = []
    t_start = time.monotonic()

    for ep in range(1, epochs + 1):
        model.train()
        ep_kl = 0.0
        ep_anc = 0.0
        n_steps = 0
        done_specs = 0
        t_ep = time.monotonic()
        for batch, y_true, w in loader:
            batch = batch.to(device, non_blocking=(device.type == "cuda"))
            y_true = y_true.to(device, non_blocking=(device.type == "cuda"))
            w = w.to(device, non_blocking=(device.type == "cuda"))

            opt.zero_grad(set_to_none=True)
            out = model(batch)
            w_kl, _ = graphwise_kl_vectorized(out["fragment_probs"], y_true, out["segment_ptr"], w)
            anc = sum((p.float() - p0.float()).square().sum() for p, p0 in anchor_params) * args.anchor_lambda
            loss = w_kl + anc
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
            sched.step()

            ep_kl += float(w_kl.detach())
            ep_anc += float(anc.detach())
            n_steps += 1
            done_specs += len(w)
            if n_steps % 200 == 0:
                rate = done_specs / max(time.monotonic() - t_ep, 1e-3)
                print(
                    f"[Ep {ep}] step {n_steps}/{len(loader)} kl={ep_kl/n_steps:.4f} anc={ep_anc/n_steps:.5f} ({rate:.0f} spec/s)",
                    flush=True,
                )

        dev_m = evaluate_dev_kl(model, dev_specs, dev_mols, device)
        w151_m = w151_eval.evaluate(model, device)
        rec = {
            "epoch": ep,
            "train_kl": round(ep_kl / max(n_steps, 1), 5),
            "train_anc": round(ep_anc / max(n_steps, 1), 6),
            "epoch_sec": round(time.monotonic() - t_ep, 1),
            "dev_kl": dev_m,
            "wave151": w151_m,
        }
        history.append(rec)
        print(f"[Epoch {ep} DONE] {json.dumps(rec)}", flush=True)

        # Selection criterion: negative dev KL (or Wave-151 keep1 blend)
        sel = w151_m.get("fiora_keep1_blend_mrr25", -dev_m.get("mean_kl", 0.0))
        save_fiora_ckpt(model, args.save_dir / "last_fiora_casmi26.pt", device)
        if sel > best_score:
            best_score = sel
            save_fiora_ckpt(model, args.save_dir / "best_fiora_casmi26.pt", device)
        (args.save_dir / "train_metrics.json").write_text(
            json.dumps(
                {
                    "baseline_zero_shot": {"dev_kl": base_dev, "wave151": base_w151},
                    "best_score": best_score,
                    "history": history,
                    "elapsed_s": round(time.monotonic() - t_start, 1),
                },
                indent=2,
            )
        )
        if time.monotonic() - t_start > 7.8 * 3600:
            print("[TimeGuard] Stopping cleanly before 9h Kaggle limit", flush=True)
            break

    if args.smoke_synthetic:
        assert history[-1]["train_kl"] <= history[0]["train_kl"] + 1e-3
        assert math.isfinite(history[-1]["train_anc"]) and (args.save_dir / "best_fiora_casmi26.pt").is_file()
        print(f"[FioraSmoke PASS] ep1_kl={history[0]['train_kl']} ep_last_kl={history[-1]['train_kl']}", flush=True)


if __name__ == "__main__":
    main()
