"""Scorer v92-GraphSpec training: 50% hard near-isobaric/isomeric + 50% in-batch random negatives,
weighted symmetric InfoNCE + margin ranking loss, auxiliary formula/motif/atom-cleavage losses,
cosine LR + EMA, --resume safety, and multi-panel zero-leak evaluation.
"""
from __future__ import annotations

import collections
import json
import math
import os
import queue
import random
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import features_v90 as fv
from model_v90 import ScorerV92GraphSpec
from prepare_v92 import SRC_GNPS_MPX, SRC_GNPS_NP, SRC_MASSBANK, SRC_TRAIN


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj: Any, path: Path):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def get_amp_config(device: torch.device) -> tuple[bool, torch.dtype, bool]:
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.996):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.shadow.items():
            src = msd[k].detach()
            if src.is_floating_point():
                v.mul_(d).add_(src.float(), alpha=1.0 - d)
            else:
                v.copy_(src)

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}

    def load_state_dict_cpu(self, sd: dict[str, torch.Tensor], updates: int = 0):
        self.updates = int(updates)
        for k, v in sd.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.float())

    def copy_to(self, model: torch.nn.Module):
        msd = model.state_dict()
        load_sd = {k: v.to(device=msd[k].device, dtype=msd[k].dtype) for k, v in self.shadow.items()}
        model.load_state_dict(load_sd, strict=True)


class PreparedDatasetV92:
    """Memory-efficient CSR 2D-graph & spectrum dataset container."""

    def __init__(self, work_dir: Path, max_peaks: int = 128):
        self.work = Path(work_dir)
        self.max_peaks = int(max_peaks)
        self.mol = pd.read_parquet(self.work / "molecules.parquet")
        self.spec = pd.read_parquet(self.work / "spectra.parquet")
        n_spec = len(self.spec)

        peaks_path = self.work / "peaks_raw.bin"
        if peaks_path.stat().st_size <= 4_500_000_000:
            self.peaks_raw = np.fromfile(peaks_path, dtype="<f4").reshape(n_spec, max_peaks, 2)
        else:
            self.peaks_raw = np.memmap(peaks_path, mode="r", dtype="<f4", shape=(n_spec, max_peaks, 2))
        self.meta_v90 = np.asarray(
            np.memmap(self.work / "meta_v90.bin", mode="r", dtype="<f4", shape=(n_spec, fv.META_DIM)),
            dtype=np.float32,
        )

        self.node_ptr = np.load(self.work / "node_ptr.npy")
        self.edge_ptr = np.load(self.work / "edge_ptr.npy")
        self.node_cats = np.load(self.work / "mol_node_cats.npy")
        self.node_cont = np.load(self.work / "mol_node_cont.npy")
        self.edge_uv = np.load(self.work / "mol_edge_uv.npy")
        self.edge_feats = np.load(self.work / "mol_edge_feats.npy")
        self.fp_packed = np.load(self.work / "mol_fp_packed.npy")
        self.comp = np.load(self.work / "mol_comp.npy")
        self.motif = np.load(self.work / "mol_motif.npy")
        self._bit_shifts_cache: dict[str, torch.Tensor] = {}

        self.lengths = self.spec["length"].values.astype(np.int64)
        self.adduct = self.spec["adduct_id"].values.astype(np.int64)
        self.instr = self.spec["instrument_id"].values.astype(np.int64)
        self.lib_id = self.spec["lib_id"].values.astype(np.int64)
        self.source_id = self.spec["source_id"].values.astype(np.int64)

        mol_idx_col = self.spec["mol_idx"].values
        order = np.argsort(mol_idx_col, kind="stable")
        sorted_mols = mol_idx_col[order]
        uniq_mols, starts, counts = np.unique(sorted_mols, return_index=True, return_counts=True)
        self.by_mol: dict[int, np.ndarray] = {}
        self.by_mol_train_src: dict[int, np.ndarray] = {}
        self.by_mol_balanced: dict[int, np.ndarray] = {}
        for m, st, ct in zip(uniq_mols.tolist(), starts.tolist(), counts.tolist()):
            arr = order[st : st + ct]
            self.by_mol[m] = arr
            tr_sub = arr[self.source_id[arr] == SRC_TRAIN]
            if len(tr_sub) > 0:
                self.by_mol_train_src[m] = tr_sub
            if len(arr) >= 4:
                is_cross_ins = (self.instr[arr] == 2) | (self.instr[arr] == 3) | (self.instr[arr] == 4)
                is_non_mh = self.adduct[arr] != 1
                extra = arr[is_cross_ins | is_non_mh]
                self.by_mol_balanced[m] = np.concatenate([arr, extra]) if 0 < len(extra) < len(arr) else arr
            else:
                self.by_mol_balanced[m] = arr

        has_spec = self.mol["has_spec"].values.astype(bool)
        has_tr = self.mol["has_train_spec"].values.astype(bool)
        self.train_ids = np.where((self.mol["split"].values == "train") & has_spec)[0]
        self.val_ids = np.where((self.mol["split"].values == "validation") & has_spec)[0]
        self.all_ids = np.where(has_spec)[0]
        self.train_only_train_ids = np.where((self.mol["split"].values == "train") & has_tr)[0]

        self.is_np = self.mol["is_np"].values.astype(bool)
        self.in_train = self.mol["in_train"].values.astype(bool)
        self.is_train_np = self.mol["is_train_np"].values.astype(bool)
        self.in_massbank = self.mol["in_massbank"].values.astype(bool)
        self.in_gnps_mpx = self.mol["in_gnps_mpx"].values.astype(bool)
        self.in_gnps_np = self.mol["in_gnps_np"].values.astype(bool)
        self.has_qtof_orbi = self.mol["has_qtof_orbi"].values.astype(bool)
        assert not (set(self.train_ids.tolist()) & set(self.val_ids.tolist()))

    def unpack_fp_on_device(self, fp_u8: torch.Tensor) -> torch.Tensor:
        key = str(fp_u8.device)
        shifts = self._bit_shifts_cache.get(key)
        if shifts is None:
            shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], device=fp_u8.device, dtype=torch.uint8)
            self._bit_shifts_cache[key] = shifts
        return ((fp_u8.unsqueeze(-1) >> shifts) & 1).flatten(1)[:, : fv.FP_BITS]

    def gather_mol_graphs_np(self, mol_ids: np.ndarray) -> tuple[np.ndarray, ...]:
        """Slice CSR 2D molecular graphs for a unique batch of molecule indices."""
        n_m = len(mol_ids)
        ns_arr = self.node_ptr[mol_ids]
        ne_arr = self.node_ptr[mol_ids + 1]
        n_counts = ne_arr - ns_arr
        es_arr = self.edge_ptr[mol_ids]
        ee_arr = self.edge_ptr[mol_ids + 1]
        e_counts = ee_arr - es_arr

        tot_n = int(n_counts.sum())
        tot_e = int(e_counts.sum())
        ncats = np.empty((tot_n, fv.NODE_CAT_DIM), dtype=np.uint8)
        ncont = np.empty((tot_n, fv.NODE_CONT_DIM), dtype=np.float16)
        nmol_idx = np.empty(tot_n, dtype=np.int64)
        nloc_idx = np.empty(tot_n, dtype=np.int64)
        euv = np.empty((tot_e, 2), dtype=np.int64)
        ef = np.empty((tot_e, fv.EDGE_FEAT_DIM), dtype=np.uint8)

        n_pos = 0
        e_pos = 0
        for i in range(n_m):
            nc = int(n_counts[i])
            ns, ne = int(ns_arr[i]), int(ne_arr[i])
            ncats[n_pos : n_pos + nc] = self.node_cats[ns:ne]
            ncont[n_pos : n_pos + nc] = self.node_cont[ns:ne]
            nmol_idx[n_pos : n_pos + nc] = i
            nloc_idx[n_pos : n_pos + nc] = np.arange(nc, dtype=np.int64)

            ec = int(e_counts[i])
            if ec > 0:
                es, ee = int(es_arr[i]), int(ee_arr[i])
                euv[e_pos : e_pos + ec] = self.edge_uv[es:ee].astype(np.int64) + n_pos
                ef[e_pos : e_pos + ec] = self.edge_feats[es:ee]
                e_pos += ec
            n_pos += nc

        return (
            ncats,
            ncont,
            euv,
            ef,
            nmol_idx,
            nloc_idx,
            n_counts.astype(np.int64),
            self.fp_packed[mol_ids],
            self.comp[mol_ids],
        )

    def mol_tensors(self, ids: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        ncats, ncont, euv, ef, nmol_idx, nloc_idx, n_counts, fp_u8, comp = self.gather_mol_graphs_np(ids)
        fp_bits = self.unpack_fp_on_device(torch.from_numpy(fp_u8).to(device, non_blocking=True))
        return (
            torch.from_numpy(ncats).to(device, non_blocking=True),
            torch.from_numpy(ncont).to(device, non_blocking=True),
            torch.from_numpy(euv).to(device, non_blocking=True),
            torch.from_numpy(ef).to(device, non_blocking=True),
            torch.from_numpy(nmol_idx).to(device, non_blocking=True),
            torch.from_numpy(nloc_idx).to(device, non_blocking=True),
            torch.from_numpy(n_counts).to(device, non_blocking=True),
            fp_bits,
            torch.from_numpy(comp).to(device, non_blocking=True),
        )

    def spec_tensors_v90(self, rows: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        pk = np.asarray(self.peaks_raw[rows], dtype=np.float32)
        return (
            torch.from_numpy(pk).to(device, non_blocking=True),
            torch.from_numpy(self.lengths[rows]).to(device, non_blocking=True),
            torch.from_numpy(self.meta_v90[rows]).to(device, non_blocking=True),
            torch.from_numpy(self.adduct[rows]).to(device, non_blocking=True),
            torch.from_numpy(self.instr[rows]).to(device, non_blocking=True),
        )


def build_hard_pools(
    mol_df: pd.DataFrame,
    allowed: np.ndarray,
    max_same_formula: int = 128,
    max_mass_neighbors: int = 128,
    mass_window_da: float = 0.05,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Pre-bucket molecules by formula & neutral mass (|delta_mass| <= 0.05 Da window) for hard isomer mining."""
    allowed = np.asarray(allowed, dtype=np.int64)
    formulas = mol_df["formula"].values
    masses = mol_df["mass"].values.astype(np.float64)

    by_formula: dict[str, list[int]] = collections.defaultdict(list)
    for i in allowed.tolist():
        by_formula[formulas[i]].append(i)
    by_formula_arr = {f: np.asarray(v, dtype=np.int64) for f, v in by_formula.items()}

    order = allowed[np.argsort(masses[allowed], kind="stable")]
    sorted_m = masses[order]
    n_ord = len(order)

    same_pool: dict[int, np.ndarray] = {}
    mass_pool: dict[int, np.ndarray] = {}
    rng = np.random.default_rng(20261203)

    for i in allowed.tolist():
        f_arr = by_formula_arr[formulas[i]]
        if len(f_arr) > 1:
            sf = f_arr[f_arr != i]
            if len(sf) > max_same_formula:
                sf = rng.choice(sf, size=max_same_formula, replace=False)
        else:
            sf = np.empty(0, dtype=np.int64)
        same_pool[i] = sf

        mi = masses[i]
        lo = int(np.searchsorted(sorted_m, mi - mass_window_da, "left"))
        hi = int(np.searchsorted(sorted_m, mi + mass_window_da, "right"))
        if (hi - lo) < 32:
            pos = int(np.searchsorted(sorted_m, mi))
            lo = max(0, pos - 32)
            hi = min(n_ord, pos + 32)
        nb = order[lo:hi]
        nb = nb[nb != i]
        if len(nb) > max_mass_neighbors:
            d = np.abs(masses[nb] - mi)
            take = np.argpartition(d, max_mass_neighbors)[:max_mass_neighbors]
            nb = nb[take]
        mass_pool[i] = nb
    return same_pool, mass_pool


def _make_decoy_list(
    mol_id: int,
    by_formula: dict[str, list[int]],
    order: np.ndarray,
    sorted_m: np.ndarray,
    formulas: np.ndarray,
    masses: np.ndarray,
    n_cand: int,
) -> tuple[np.ndarray, int]:
    same = [j for j in by_formula[formulas[mol_id]] if j != mol_id]
    mi = masses[mol_id]
    pos = int(np.searchsorted(sorted_m, mi))
    nearby = order[max(0, pos - n_cand) : min(len(order), pos + n_cand + 1)].tolist()
    nearby.sort(key=lambda j: (abs(masses[j] - mi), j))
    seen = {mol_id}
    out = [mol_id]
    for j in same + nearby:
        if j not in seen:
            seen.add(j)
            out.append(j)
        if len(out) >= n_cand:
            break
    cand_arr = np.asarray(out, dtype=np.int64)
    n_sf = int(np.sum(formulas[cand_arr[1:]] == formulas[mol_id]))
    return cand_arr, n_sf


def build_val_panels_v92(
    data: PreparedDatasetV92, cfg: dict[str, Any]
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    rng = np.random.default_rng(int(cfg["seed"]) + 777)
    n_cand = int(cfg.get("val_candidates", 256))
    formulas = data.mol["formula"].values
    masses = data.mol["mass"].values.astype(np.float64)

    tr_pool_ids = np.where(data.mol["has_train_spec"].values.astype(bool))[0]
    by_f_tr: dict[str, list[int]] = collections.defaultdict(list)
    for i in tr_pool_ids.tolist():
        by_f_tr[formulas[i]].append(i)
    ord_tr = tr_pool_ids[np.argsort(masses[tr_pool_ids], kind="stable")]
    sm_tr = masses[ord_tr]

    val_tr = data.val_ids[data.mol["has_train_spec"].values[data.val_ids]]
    val_tr_np = val_tr[data.is_train_np[val_tr]]
    val_tr_e180 = val_tr[~data.is_train_np[val_tr]]
    n_total = int(cfg.get("max_validation_molecules", 1500))
    n_np = min(len(val_tr_np), max(n_total // 2, n_total - len(val_tr_e180)))
    n_e180 = min(len(val_tr_e180), n_total - n_np)
    chosen_np = rng.choice(val_tr_np, size=n_np, replace=False) if n_np > 0 else np.empty(0, dtype=np.int64)
    chosen_e180 = rng.choice(val_tr_e180, size=n_e180, replace=False) if n_e180 > 0 else np.empty(0, dtype=np.int64)

    train_panel: dict[int, dict[str, Any]] = {}
    for i in np.concatenate([chosen_np, chosen_e180]).tolist():
        sr = data.by_mol_train_src[i]
        cand_arr, n_sf = _make_decoy_list(i, by_f_tr, ord_tr, sm_tr, formulas, masses, n_cand)
        train_panel[i] = {
            "ids": cand_arr,
            "spec_rows": sr[:16],
            "is_np": bool(data.is_train_np[i]),
            "same_formula_decoys": n_sf,
            "has_non_mh": bool(np.any(data.adduct[sr] != 1)),
            "has_qtof": bool(np.any(data.instr[sr] == 3)),
            "has_orbitrap": bool(np.any(data.instr[sr] == 2)),
            "is_massbank": False,
            "is_gnps_np": False,
            "is_gnps_mpx": False,
        }

    all_ids = np.arange(len(data.mol), dtype=np.int64)
    by_f_all: dict[str, list[int]] = collections.defaultdict(list)
    for i in all_ids.tolist():
        by_f_all[formulas[i]].append(i)
    ord_all = np.argsort(masses, kind="stable")
    sm_all = masses[ord_all]

    val_mb, val_qo, val_mpx = [], [], []
    for i in data.val_ids.tolist():
        sr = data.by_mol[i]
        mb_r = sr[data.source_id[sr] == SRC_MASSBANK]
        if len(mb_r) > 0:
            val_mb.append((i, mb_r[:16]))
            continue
        qo_r = sr[(data.source_id[sr] == SRC_GNPS_NP) | (data.instr[sr] == 3) | ((data.instr[sr] == 2) & (data.source_id[sr] == SRC_TRAIN))]
        if len(qo_r) > 0:
            val_qo.append((i, qo_r[:16]))
            continue
        mpx_r = sr[data.source_id[sr] == SRC_GNPS_MPX]
        if len(mpx_r) > 0:
            val_mpx.append((i, mpx_r[:16]))

    def _sub(lst, cap):
        if len(lst) <= cap:
            return lst
        ix = rng.choice(len(lst), size=cap, replace=False)
        return [lst[int(k)] for k in ix]

    picked_cross = _sub(val_mb, 500) + _sub(val_qo, 450) + _sub(val_mpx, 350)
    cross_panel: dict[int, dict[str, Any]] = {}
    for i, sr in picked_cross:
        cand_arr, n_sf = _make_decoy_list(i, by_f_all, ord_all, sm_all, formulas, masses, n_cand)
        cross_panel[i] = {
            "ids": cand_arr,
            "spec_rows": sr,
            "is_np": bool(data.is_np[i]),
            "same_formula_decoys": n_sf,
            "has_non_mh": bool(np.any(data.adduct[sr] != 1)),
            "has_qtof": bool(np.any(data.instr[sr] == 3)),
            "has_orbitrap": bool(np.any(data.instr[sr] == 2)),
            "is_massbank": bool(np.any(data.source_id[sr] == SRC_MASSBANK)),
            "is_gnps_np": bool(np.any(data.source_id[sr] == SRC_GNPS_NP)),
            "is_gnps_mpx": bool(np.any(data.source_id[sr] == SRC_GNPS_MPX)),
        }
    return train_panel, cross_panel


def summarize_panel_scores(
    panel: dict[int, dict[str, Any]],
    score_map: dict[int, np.ndarray],
    cross_mode: bool = False,
) -> dict[str, Any]:
    rows = []
    for i, info in panel.items():
        sc = score_map[i]
        rank = 1 + int(np.sum(sc[1:] >= sc[0]))
        rows.append(
            {
                "mol_idx": i,
                "rank": rank,
                "mrr25": (1.0 / rank) if rank <= 25 else 0.0,
                "top1": int(rank == 1),
                "top5": int(rank <= 5),
                "recall25": int(rank <= 25),
                "is_np": info["is_np"],
                "same_formula_decoys": info["same_formula_decoys"],
                "has_non_mh": info["has_non_mh"],
                "has_qtof": info["has_qtof"],
                "has_orbitrap": info["has_orbitrap"],
                "is_massbank": info["is_massbank"],
                "is_gnps_np": info["is_gnps_np"],
                "is_gnps_mpx": info["is_gnps_mpx"],
            }
        )
    df = pd.DataFrame(rows)

    def _agg(sub: pd.DataFrame) -> dict[str, Any]:
        if len(sub) == 0:
            return {"n": 0, "mrr25": None, "top1": None, "top5": None, "recall25": None}
        return {
            "n": int(len(sub)),
            "mrr25": float(sub["mrr25"].mean()),
            "top1": float(sub["top1"].mean()),
            "top5": float(sub["top5"].mean()),
            "recall25": float(sub["recall25"].mean()),
        }

    if not cross_mode:
        return {
            "overall": _agg(df),
            "natural_product": _agg(df[df["is_np"]]),
            "isomer_heavy_ge5": _agg(df[df["same_formula_decoys"] >= 5]),
            "non_mh_adducts": _agg(df[df["has_non_mh"]]),
            "qtof_or_orbitrap": _agg(df[df["has_qtof"] | df["has_orbitrap"]]),
        }
    return {
        "overall": _agg(df),
        "massbank_ms2": _agg(df[df["is_massbank"]]),
        "qtof": _agg(df[df["has_qtof"]]),
        "orbitrap": _agg(df[df["has_orbitrap"]]),
        "gnps_np_ref": _agg(df[df["is_gnps_np"]]),
        "gnps_mpx": _agg(df[df["is_gnps_mpx"]]),
        "natural_product": _agg(df[df["is_np"]]),
        "non_mh_adducts": _agg(df[df["has_non_mh"]]),
        "isomer_heavy_ge5": _agg(df[df["same_formula_decoys"] >= 5]),
    }


@torch.inference_mode()
def evaluate_panel(
    model: torch.nn.Module,
    data: PreparedDatasetV92,
    panel: dict[int, dict[str, Any]],
    device: torch.device,
    cross_mode: bool = False,
) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    model.eval()
    score_map: dict[int, np.ndarray] = {}
    use_amp, amp_dtype, _ = get_amp_config(device)
    for i, info in panel.items():
        ids = info["ids"]
        sr = info["spec_rows"]
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            seg = torch.zeros(len(sr), device=device, dtype=torch.long)
            spec_out = model.encode_spectra_grouped(
                *data.spec_tensors_v90(sr, device), mol_seg_ids=seg, num_mols=1, augment=False
            )
            mol_out = model.encode_molecules(*data.mol_tensors(ids, device))
            sc = model.score_list(spec_out, mol_out, cand_indices=None)["total"][0]
        score_map[i] = sc.float().cpu().numpy()
    return summarize_panel_scores(panel, score_map, cross_mode=cross_mode), score_map


def compute_comp_priors(data: PreparedDatasetV92, train_ids: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    c_vals = data.comp[train_ids].astype(np.float64)
    c_mean = c_vals.mean(axis=0).astype(np.float32)
    c_std = np.sqrt(np.maximum(c_vals.var(axis=0), 1e-4)).astype(np.float32)
    return torch.from_numpy(c_mean), torch.from_numpy(c_std)


def train_stage(
    data: PreparedDatasetV92,
    cfg: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    *,
    val_train_panel: dict[int, dict[str, Any]] | None = None,
    val_cross_panel: dict[int, dict[str, Any]] | None = None,
    epochs: int | None = None,
    deadline: float | None = None,
    resume: bool = False,
    init_checkpoint: Path | None = None,
) -> tuple[dict[str, Any], dict[int, np.ndarray] | None, dict[int, np.ndarray] | None]:
    seed = int(cfg["seed"]) + int(init_checkpoint is not None)
    seed_all(seed)
    rng = np.random.default_rng(seed)

    ids = data.train_ids
    scan_lookup = data.by_mol_balanced
    same_pool, mass_pool = build_hard_pools(data.mol, ids, max_same_formula=128, max_mass_neighbors=128, mass_window_da=0.05)
    comp_mean, comp_std = compute_comp_priors(data, ids)

    np_boost = float(cfg.get("np_sample_weight", 2.0))
    mpx_weight = float(cfg.get("gnps_mpx_weight", 0.65))
    qo_np_boost = float(cfg.get("qtof_orbi_np_boost", 1.35))
    is_np_sub = data.is_np[ids]
    in_tr_sub = data.in_train[ids]
    is_mpx_only = data.in_gnps_mpx[ids] & (~in_tr_sub) & (~is_np_sub)
    has_qo = data.has_qtof_orbi[ids]
    mol_w = np.ones(len(ids), dtype=np.float64)
    mol_w = np.where(is_mpx_only, mpx_weight, mol_w)
    mol_w = np.where(is_np_sub, np_boost, mol_w)
    mol_w = np.where(is_np_sub & has_qo, np_boost * qo_np_boost, mol_w)
    mol_p = mol_w / mol_w.sum()
    mol_cdf = np.cumsum(mol_p)
    mol_cdf[-1] = 1.0

    for dpool in (same_pool, mass_pool):
        for k_i, arr in dpool.items():
            if len(arr) > 1:
                dpool[k_i] = rng.permutation(arr)

    model = ScorerV92GraphSpec(cfg).to(device)
    model.set_priors(comp_mean, comp_std)
    if init_checkpoint is not None:
        initial = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(initial["state_dict"], strict=True)
        print(f"[train] Initializing from GraphSpec EMA checkpoint at parent epoch {initial['epoch']}", flush=True)
    ema = ModelEMA(model, decay=float(cfg.get("ema_decay", 0.996)))

    max_epochs = int(epochs or cfg["epochs"])
    steps_per_epoch = int(cfg["steps_per_epoch"])
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = int(cfg.get("warmup_epochs", 2) * steps_per_epoch)
    base_lr = float(cfg.get("lr", 5e-4))
    min_lr = float(cfg.get("min_lr", 1e-5))

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(cfg.get("weight_decay", 0.02)),
        betas=(0.9, 0.98),
    )
    use_amp, amp_dtype, use_scaler = get_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    gstep = 0
    best_score_key = -1.0
    best_epoch = 0
    best_train_metrics = None
    best_cross_metrics = None
    best_train_scores = None
    best_cross_scores = None
    history: list[dict[str, Any]] = []

    resume_path = out_dir / "resume_state.pt"
    if resume and resume_path.is_file():
        st_ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(st_ck["model_state"])
        opt.load_state_dict(st_ck["opt_state"])
        if "scaler_state" in st_ck and use_scaler:
            scaler.load_state_dict(st_ck["scaler_state"])
        ema.load_state_dict_cpu(st_ck["ema_state"], updates=st_ck.get("ema_updates", 0))
        start_epoch = int(st_ck["epoch"]) + 1
        gstep = int(st_ck["gstep"])
        best_score_key = float(st_ck.get("best_score_key", -1.0))
        best_epoch = int(st_ck.get("best_epoch", 0))
        best_train_metrics = st_ck.get("best_train_metrics")
        best_cross_metrics = st_ck.get("best_cross_metrics")
        history = list(st_ck.get("history", []))
        print(f"[train] Resumed from epoch {start_epoch-1} (gstep={gstep}, best={best_score_key:.5f})", flush=True)

    def _lr_at(step: int) -> float:
        if step < warmup_steps:
            return base_lr * (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    bs = int(cfg.get("batch_size", 64))
    k_hard = int(cfg.get("hard_negatives", 20))
    k_rand = int(cfg.get("inbatch_random_negatives", 20))
    kneg = k_hard + k_rand
    sf_cap = int(cfg.get("same_formula_neg_cap", 12))
    val_every = int(cfg.get("val_every", 2))
    k_spec_cdf = np.array([0.40, 0.72, 0.90, 1.0], dtype=np.float64)

    def _sample_one_batch():
        chosen = []
        seen_b: set[int] = set()
        while len(chosen) < bs:
            u = rng.random(bs * 2)
            cand_i = ids[np.searchsorted(mol_cdf, u)]
            for x in cand_i.tolist():
                if x not in seen_b:
                    seen_b.add(x)
                    chosen.append(x)
                    if len(chosen) == bs:
                        break
        b_ids = np.asarray(chosen, dtype=np.int64)

        ks = np.searchsorted(k_spec_cdf, rng.random(bs)) + 1
        spec_rows_list = []
        seg_ids_list = []
        for bi, (mid, k_want) in enumerate(zip(b_ids.tolist(), ks.tolist())):
            avail = scan_lookup[mid]
            n_av = len(avail)
            k_use = n_av if n_av < k_want else k_want
            if k_use == 1:
                sr_i = np.array([avail[int(rng.integers(0, n_av))]], dtype=np.int64)
            elif k_use == n_av:
                sr_i = avail
            else:
                st = int(rng.integers(0, n_av))
                sr_i = avail[st : st + k_use] if st + k_use <= n_av else np.concatenate([avail[st:], avail[: (st + k_use) - n_av]])
            spec_rows_list.append(sr_i)
            seg_ids_list.append(np.full(k_use, bi, dtype=np.int64))
        spec_rows = np.concatenate(spec_rows_list)
        seg_ids_np = np.concatenate(seg_ids_list)

        neg = np.empty((bs, kneg), dtype=np.int64)
        dup = np.zeros((bs, kneg), dtype=bool)
        is_hard = np.zeros((bs, kneg), dtype=bool)
        is_hard[:, :k_hard] = True

        for bi, mid in enumerate(b_ids.tolist()):
            sf = same_pool[mid]
            mp = mass_pool[mid]
            n_sf = len(sf) if len(sf) < min(sf_cap, k_hard) else min(sf_cap, k_hard)
            pos = 0
            if n_sf > 0:
                if len(sf) <= n_sf:
                    neg[bi, :n_sf] = sf
                else:
                    st = int(rng.integers(0, len(sf)))
                    if st + n_sf <= len(sf):
                        neg[bi, :n_sf] = sf[st : st + n_sf]
                    else:
                        part = len(sf) - st
                        neg[bi, :part] = sf[st:]
                        neg[bi, part:n_sf] = sf[: n_sf - part]
                pos = n_sf
            rem = k_hard - pos
            if rem > 0:
                if len(mp) >= rem:
                    st = int(rng.integers(0, len(mp)))
                    if st + rem <= len(mp):
                        neg[bi, pos:k_hard] = mp[st : st + rem]
                    else:
                        part = len(mp) - st
                        neg[bi, pos : pos + part] = mp[st:]
                        neg[bi, pos + part : k_hard] = mp[: rem - part]
                elif len(mp) > 0:
                    neg[bi, pos:k_hard] = mp[rng.integers(0, len(mp), size=rem)]
                else:
                    neg[bi, pos:k_hard] = ids[rng.integers(0, len(ids), size=rem)]

            # 50% in-batch random negatives (from b_ids excluding bi)
            pool_idx = np.delete(np.arange(bs), bi)
            pick_ib = rng.choice(pool_idx, size=min(k_rand, len(pool_idx)), replace=len(pool_idx) < k_rand)
            neg[bi, k_hard : k_hard + len(pick_ib)] = b_ids[pick_ib]

            seen = {mid}
            for j, nid in enumerate(neg[bi].tolist()):
                if nid in seen:
                    dup[bi, j] = True
                seen.add(nid)

        cand_raw = np.concatenate([b_ids[:, None], neg], axis=1)
        uniq_mols, inv_idx = np.unique(cand_raw, return_inverse=True)
        neg_in_b = np.isin(neg, b_ids)
        graph_tuple = data.gather_mol_graphs_np(uniq_mols)
        return (
            np.asarray(data.peaks_raw[spec_rows], dtype=np.float32),
            data.lengths[spec_rows],
            data.meta_v90[spec_rows],
            data.adduct[spec_rows],
            data.instr[spec_rows],
            seg_ids_np,
            *graph_tuple,
            data.motif[b_ids],
            inv_idx.reshape(bs, 1 + kneg),
            dup,
            is_hard,
            neg_in_b,
        )

    stopped = False
    for ep in range(start_epoch, max_epochs + 1):
        model.train()
        t_ep = time.monotonic()
        loss_sums = collections.defaultdict(float)
        grad_norms = []
        n_steps = 0

        bq: queue.Queue = queue.Queue(maxsize=4)
        stop_ev = threading.Event()

        def _producer():
            try:
                for _ in range(steps_per_epoch):
                    if stop_ev.is_set():
                        break
                    bq.put(_sample_one_batch())
            except Exception as exc:
                bq.put(exc)
            finally:
                bq.put(None)

        prod_t = threading.Thread(target=_producer, daemon=True)
        prod_t.start()

        try:
            for _ in range(steps_per_epoch):
                if deadline is not None and time.monotonic() > deadline:
                    stopped = True
                    stop_ev.set()
                    break
                item = bq.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                (
                    pk_np, len_np, meta_np, add_np, ins_np, seg_np,
                    ncats_np, ncont_np, euv_np, ef_np, nmol_np, nloc_np, ncnt_np, fp_u8_np, comp_np,
                    motif_np, cand_local_np, dup_np, is_hard_np, neg_in_b_np,
                ) = item

                lr_now = _lr_at(gstep)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                pk_t = torch.from_numpy(pk_np).to(device, non_blocking=True)
                len_t = torch.from_numpy(len_np).to(device, non_blocking=True)
                meta_t = torch.from_numpy(meta_np).to(device, non_blocking=True)
                add_t = torch.from_numpy(add_np).to(device, non_blocking=True)
                ins_t = torch.from_numpy(ins_np).to(device, non_blocking=True)
                mol_seg_ids = torch.from_numpy(seg_np).to(device, non_blocking=True)

                ncats_t = torch.from_numpy(ncats_np).to(device, non_blocking=True)
                ncont_t = torch.from_numpy(ncont_np).to(device, non_blocking=True)
                euv_t = torch.from_numpy(euv_np).to(device, non_blocking=True)
                ef_t = torch.from_numpy(ef_np).to(device, non_blocking=True)
                nmol_t = torch.from_numpy(nmol_np).to(device, non_blocking=True)
                nloc_t = torch.from_numpy(nloc_np).to(device, non_blocking=True)
                ncnt_t = torch.from_numpy(ncnt_np).to(device, non_blocking=True)
                fp_bits_t = data.unpack_fp_on_device(torch.from_numpy(fp_u8_np).to(device, non_blocking=True))
                comp_t = torch.from_numpy(comp_np).to(device, non_blocking=True)
                motif_t = torch.from_numpy(motif_np).to(device, non_blocking=True)

                cand_local = torch.from_numpy(cand_local_np).to(device, non_blocking=True)
                pos_local = cand_local[:, 0]
                neg_dup_t = torch.from_numpy(dup_np).to(device, non_blocking=True)
                is_hard_t = torch.from_numpy(is_hard_np).to(device, non_blocking=True)
                neg_in_b = torch.from_numpy(neg_in_b_np).to(device, non_blocking=True)
                full_dup_t = torch.cat([torch.zeros((bs, 1), device=device, dtype=torch.bool), neg_dup_t], dim=1)

                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    spec_out = model.encode_spectra_grouped(
                        pk_t, len_t, meta_t, add_t, ins_t,
                        mol_seg_ids=mol_seg_ids, num_mols=bs, augment=True,
                    )
                    mol_out = model.encode_molecules(
                        ncats_t, ncont_t, euv_t, ef_t, nmol_t, nloc_t, ncnt_t, fp_bits_t, comp_t
                    )
                    sc = model.score_list(spec_out, mol_out, cand_indices=cand_local, return_pos_atom_align=True)

                    s_total = sc["total"].float().masked_fill(full_dup_t, -1e4)
                    s_cross = sc["cross"].float().masked_fill(full_dup_t, -1e4)
                    zeros = torch.zeros(bs, device=device, dtype=torch.long)

                    # 1) Candidate list cross-entropy (50% hard + 50% in-batch random)
                    l_list = F.cross_entropy(s_total, zeros)

                    # 2) Hard-weighted MRR margin ranking loss
                    with torch.no_grad():
                        order = torch.argsort(-s_total, dim=1)
                        ranks = torch.empty(order.shape, device=device, dtype=torch.long)
                        ranks.scatter_(1, order, torch.arange(1, 2 + kneg, device=device)[None, :].expand(bs, 1 + kneg))
                        r0, rk = ranks[:, 0:1].float(), ranks[:, 1:].float()
                        rr0 = torch.where(r0 <= 25.0, 1.0 / r0, torch.zeros_like(r0))
                        rrk = torch.where(rk <= 25.0, 1.0 / rk, torch.zeros_like(rk))
                        hard_mult = torch.where(is_hard_t, 1.5, 0.7)
                        w_mrr = (((rr0 - rrk).abs() + 0.02) * hard_mult).masked_fill(neg_dup_t, 0.0)
                    diff = s_total[:, 0:1] - s_total[:, 1:]
                    l_margin = ((F.softplus(0.5 - diff) * w_mrr).sum(dim=1) / w_mrr.sum(dim=1).clamp_min(1e-6)).mean()

                    # 3) Weighted symmetric InfoNCE over in-batch + hard negatives
                    z_q = spec_out["z_q"].float()
                    z_pos = mol_out["z_m"][pos_local].float()
                    inv_temp = torch.exp(model.logit_scale.clamp(math.log(5.0), math.log(30.0)))
                    bi_inbatch = inv_temp * (z_q @ z_pos.T)
                    bi_hard = sc["bi"][:, 1 : 1 + k_hard].masked_fill(
                        neg_dup_t[:, :k_hard] | neg_in_b[:, :k_hard], -1e4
                    )
                    ar_bs = torch.arange(bs, device=device)
                    l_s2m = F.cross_entropy(torch.cat([bi_inbatch, bi_hard], dim=1), ar_bs)
                    l_m2s = F.cross_entropy(bi_inbatch.T, ar_bs)
                    l_sym = 0.5 * (l_s2m + l_m2s)

                    # 4) Direct Peak-to-Atom Cross-Attention supervision
                    l_cross = F.cross_entropy(s_cross, zeros)

                    # 5) Auxiliary physical/topological losses (composition, motif, atom cleavage mask)
                    pos_comp_std = mol_out["comp_std"][pos_local].float()
                    l_comp = F.smooth_l1_loss(spec_out["pred_comp"].float(), pos_comp_std)
                    l_motif = F.binary_cross_entropy_with_logits(spec_out["pred_motif"].float(), motif_t.float())

                    pos_amask = mol_out["atom_mask"][pos_local]
                    pos_cleave_tgt = mol_out["atom_cleave"][pos_local].float()
                    pos_cleave_log = sc["pos_atom_cleave_logits"]
                    bce_atom = F.binary_cross_entropy_with_logits(pos_cleave_log, pos_cleave_tgt, reduction="none")
                    l_cleave = (bce_atom * pos_amask.float()).sum() / pos_amask.float().sum().clamp_min(1.0)

                    loss = (
                        0.65 * l_list
                        + 0.35 * l_margin
                        + 0.45 * l_sym
                        + 0.25 * l_cross
                        + 0.30 * l_comp
                        + 0.30 * l_motif
                        + 0.25 * l_cleave
                    )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Nonfinite loss at ep={ep} step={gstep}: list={float(l_list)} sym={float(l_sym)} cross={float(l_cross)}"
                    )
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                    opt.step()
                ema.update(model)

                grad_norms.append(gn)
                loss_sums["total"] += float(loss.detach())
                loss_sums["list"] += float(l_list.detach())
                loss_sums["margin"] += float(l_margin.detach())
                loss_sums["sym"] += float(l_sym.detach())
                loss_sums["cross"] += float(l_cross.detach())
                loss_sums["aux"] += float((l_comp + l_motif + l_cleave).detach())
                n_steps += 1
                gstep += 1
        finally:
            stop_ev.set()
            while prod_t.is_alive():
                try:
                    bq.get_nowait()
                except queue.Empty:
                    prod_t.join(timeout=0.05)

        if n_steps == 0:
            break
        sec = time.monotonic() - t_ep
        vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
        rec: dict[str, Any] = {
            "epoch": ep,
            "steps": n_steps,
            "seconds": round(sec, 2),
            "lr": round(lr_now, 6),
            "loss": round(loss_sums["total"] / n_steps, 4),
            "l_list": round(loss_sums["list"] / n_steps, 4),
            "l_margin": round(loss_sums["margin"] / n_steps, 4),
            "l_sym": round(loss_sums["sym"] / n_steps, 4),
            "l_cross": round(loss_sums["cross"] / n_steps, 4),
            "l_aux": round(loss_sums["aux"] / n_steps, 4),
            "grad_norm_mean": round(float(np.mean(grad_norms)), 3),
            "vram_peak_gb": round(vram_gb, 2),
            "inv_temp": round(float(torch.exp(model.logit_scale.clamp(math.log(5.0), math.log(30.0))).item()), 2),
            "fp_w": round(float(0.30 * F.softplus(model.fp_scale_raw).clamp_max(6.0).item()), 3),
            "partial_epoch": stopped,
        }

        do_val = (val_train_panel is not None) and (ep == 1 or ep == max_epochs or ep % val_every == 0 or stopped)
        if do_val:
            eval_model = ScorerV92GraphSpec(cfg).to(device)
            ema.copy_to(eval_model)
            met_tr, sc_tr = evaluate_panel(eval_model, data, val_train_panel, device, cross_mode=False)
            met_cr, sc_cr = (
                evaluate_panel(eval_model, data, val_cross_panel, device, cross_mode=True)
                if val_cross_panel
                else (None, None)
            )
            del eval_model
            mrr_tr = met_tr["overall"]["mrr25"]
            rec["val_train_mrr25"] = round(mrr_tr, 5)
            rec["val_np_mrr25"] = round(met_tr["natural_product"]["mrr25"], 5)
            rec["val_isomer_mrr25"] = round(met_tr["isomer_heavy_ge5"]["mrr25"], 5)
            if met_cr is not None:
                rec["val_cross_mrr25"] = round(met_cr["overall"]["mrr25"], 5)
                if met_cr["massbank_ms2"]["mrr25"] is not None:
                    rec["val_mb_mrr25"] = round(met_cr["massbank_ms2"]["mrr25"], 5)

            sel_w_cross = float(cfg.get("val_cross_select_weight", 0.40))
            sel_score = mrr_tr if met_cr is None else ((1.0 - sel_w_cross) * mrr_tr + sel_w_cross * met_cr["overall"]["mrr25"])
            rec["sel_score"] = round(sel_score, 5)
            if sel_score > best_score_key:
                best_score_key = sel_score
                best_epoch = ep
                best_train_metrics = met_tr
                best_cross_metrics = met_cr
                best_train_scores = sc_tr
                best_cross_scores = sc_cr
                ckpt = {
                    "state_dict": ema.state_dict_cpu(),
                    "epoch": ep,
                    "stage": "holdout_ema_v92_graphspec",
                    "model_version": "v90",
                    "arch_version": "v92_graphspec",
                    "cfg": cfg,
                    "val_train_metrics": met_tr,
                    "val_cross_metrics": met_cr,
                }
                atomic_save(ckpt, out_dir / "best_validation_model.pt")
                atomic_save(ckpt, out_dir / "final_model.pt")

        history.append(rec)
        (out_dir / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
        # Save resume checkpoint every epoch cleanly
        resume_obj = {
            "epoch": ep,
            "gstep": gstep,
            "model_state": model.state_dict(),
            "opt_state": opt.state_dict(),
            "ema_state": ema.state_dict_cpu(),
            "ema_updates": ema.updates,
            "best_score_key": best_score_key,
            "best_epoch": best_epoch,
            "best_train_metrics": best_train_metrics,
            "best_cross_metrics": best_cross_metrics,
            "history": history,
        }
        if use_scaler:
            resume_obj["scaler_state"] = scaler.state_dict()
        atomic_save(resume_obj, resume_path)
        print("V92_GRAPHSPEC_EP", rec, flush=True)
        if stopped:
            break

    del model, opt, scaler, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        {
            "best_epoch": best_epoch,
            "best_val_train_mrr25": best_train_metrics["overall"]["mrr25"] if best_train_metrics else None,
            "best_val_cross_mrr25": best_cross_metrics["overall"]["mrr25"] if best_cross_metrics else None,
            "best_train_metrics": best_train_metrics,
            "best_cross_metrics": best_cross_metrics,
            "completed_epochs": len(history),
            "time_budget_exhausted": stopped,
        },
        best_train_scores,
        best_cross_scores,
    )


@torch.inference_mode()
def benchmark_inference_latency(cfg: dict[str, Any], ckpt_path: Path, data: PreparedDatasetV92) -> dict[str, Any]:
    out = {}
    sample_mols = data.val_ids[:100]
    for dev_name in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        dev = torch.device(dev_name)
        model = ScorerV92GraphSpec(cfg).to(dev)
        ck = torch.load(ckpt_path, map_location=dev, weights_only=True)
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        cand_ids = data.all_ids[:25]
        t0 = time.perf_counter()
        use_amp = dev.type == "cuda"
        for mid in sample_mols:
            sr = data.by_mol[int(mid)][:8]
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                seg = torch.zeros(len(sr), device=dev, dtype=torch.long)
                so = model.encode_spectra_grouped(
                    *data.spec_tensors_v90(sr, dev), mol_seg_ids=seg, num_mols=1, augment=False
                )
                mo = model.encode_molecules(*data.mol_tensors(cand_ids, dev))
                _ = model.score_list(so, mo)["total"]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt_100 = time.perf_counter() - t0
        out[dev_name] = {
            "seconds_per_100_mols_x25_cands": round(dt_100, 3),
            "projected_400_mols_x25_seconds": round(dt_100 * 4.0, 2),
        }
        del model
    return out
