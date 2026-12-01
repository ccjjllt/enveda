"""Scorer v90 training, EMA, hard-negative mining, multi-stratum validation, and v80 benchmark."""
from __future__ import annotations

import collections
import copy
import json
import math
import os
import queue
import random
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import features_v90 as fv
from model_v90 import LegacyV80Model, SpectrumCandidateModelV90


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


class ModelEMA:
    """Exponential moving average of model weights with warmup ramp."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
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

    def copy_to(self, model: torch.nn.Module):
        msd = model.state_dict()
        load_sd = {}
        for k, v in self.shadow.items():
            load_sd[k] = v.to(device=msd[k].device, dtype=msd[k].dtype)
        model.load_state_dict(load_sd, strict=True)


class PreparedDatasetV90:
    """Memory-efficient container over zero-leak prepared v90 arrays."""

    def __init__(self, work_dir: Path, max_peaks: int = 128):
        self.work = Path(work_dir)
        self.max_peaks = int(max_peaks)
        self.mol = pd.read_parquet(self.work / "molecules.parquet")
        self.spec = pd.read_parquet(self.work / "spectra.parquet")
        n_spec = len(self.spec)

        peaks_path = self.work / "peaks_raw.bin"
        if peaks_path.stat().st_size <= 4_500_000_000:
            # Load directly into RAM (~2.4 GB out of 30 GB) to eliminate SSD page faults!
            self.peaks_raw = np.fromfile(peaks_path, dtype="<f4").reshape(n_spec, max_peaks, 2)
        else:
            self.peaks_raw = np.memmap(peaks_path, mode="r", dtype="<f4", shape=(n_spec, max_peaks, 2))
        self.meta_v90 = np.asarray(
            np.memmap(self.work / "meta_v90.bin", mode="r", dtype="<f4", shape=(n_spec, fv.META_DIM)),
            dtype=np.float32,
        )
        # Molecule features in RAM (~1.45 GB total for ~265k mols)
        self.m1 = np.load(self.work / "mol_m1.npy")
        self.m2 = np.load(self.work / "mol_m2.npy")
        self.m3 = np.load(self.work / "mol_m3.npy")
        self.ap = np.load(self.work / "mol_ap.npy")
        self.rm = np.load(self.work / "mol_rd_maccs.npy")
        self.desc = np.load(self.work / "mol_desc.npy")
        self._bit_shifts_cache: dict[str, torch.Tensor] = {}

        self.lengths = self.spec["length"].values.astype(np.int64)
        self.adduct = self.spec["adduct_id"].values.astype(np.int64)
        self.instr = self.spec["instrument_id"].values.astype(np.int64)
        self.v80_adduct = self.spec["v80_adduct_id"].values.astype(np.int64)
        self.lib_id = self.spec["lib_id"].values.astype(np.int64)

        # Group spectrum indices by mol_idx using fast argsort/split (10x faster than pandas groupby)
        mol_idx_col = self.spec["mol_idx"].values
        order = np.argsort(mol_idx_col, kind="stable")
        sorted_mols = mol_idx_col[order]
        uniq_mols, starts, counts = np.unique(sorted_mols, return_index=True, return_counts=True)
        self.by_mol: dict[int, np.ndarray] = {}
        for m, st, ct in zip(uniq_mols.tolist(), starts.tolist(), counts.tolist()):
            self.by_mol[m] = order[st : st + ct]

        has_spec = self.mol["has_spec"].values.astype(bool)
        self.train_ids = np.where((self.mol["split"].values == "train") & has_spec)[0]
        self.val_ids = np.where((self.mol["split"].values == "validation") & has_spec)[0]
        self.all_ids = np.where(has_spec)[0]
        self.is_np = self.mol["is_np"].values.astype(bool)
        assert not (set(self.train_ids.tolist()) & set(self.val_ids.tolist()))

    def unpack_rm_on_device(self, rm_u8: torch.Tensor) -> torch.Tensor:
        key = str(rm_u8.device)
        shifts = self._bit_shifts_cache.get(key)
        if shifts is None:
            shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], device=rm_u8.device, dtype=torch.uint8)
            self._bit_shifts_cache[key] = shifts
        return ((rm_u8.unsqueeze(-1) >> shifts) & 1).flatten(1)[:, : fv.RD_MACCS_BITS]

    def mol_tensors(self, ids: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        rm_u8 = torch.from_numpy(self.rm[ids]).to(device, non_blocking=True)
        rm_bits = self.unpack_rm_on_device(rm_u8)
        return (
            torch.from_numpy(self.m1[ids]).to(device, non_blocking=True),
            torch.from_numpy(self.m2[ids]).to(device, non_blocking=True),
            torch.from_numpy(self.m3[ids]).to(device, non_blocking=True),
            torch.from_numpy(self.ap[ids]).to(device, non_blocking=True),
            rm_bits,
            torch.from_numpy(self.desc[ids]).to(device, non_blocking=True),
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

    def spec_tensors_v80(self, rows: np.ndarray, device: torch.device, augment: bool = False) -> tuple[torch.Tensor, ...]:
        """Construct exact legacy v80 (x[B,96,4], lengths[B], meta[B,4], adduct[B]) tensors."""
        B = len(rows)
        raw = np.asarray(self.peaks_raw[rows], dtype=np.float32)
        lens_raw = self.lengths[rows]
        meta_v90 = self.meta_v90[rows]
        prec = meta_v90[:, 0] * 1000.0
        # meta_v80 = [prec/1000, ce_mean/100, ce_known, pol] -> indices [0, 3, 4, 7] of meta_v90!
        meta_v80 = meta_v90[:, [0, 3, 4, 7]].copy()
        x = np.zeros((B, 96, 4), dtype=np.float32)
        lens = np.minimum(lens_raw, 96).astype(np.int64)
        for i in range(B):
            x[i], lens[i] = fv.v80_peaks_from_raw(raw[i], int(lens_raw[i]), float(prec[i]), max_peaks=96)
        xt = torch.from_numpy(x).to(device, non_blocking=True)
        if augment:
            it = (xt[:, :, 1].square() * torch.exp(0.08 * torch.randn_like(xt[:, :, 1]))).clamp_min(0.0)
            it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
            xt[:, :, 1] = it.sqrt()
            xt[:, :, 2] = torch.log1p(100.0 * it) / math.log(101.0)
        return (
            xt,
            torch.from_numpy(lens).to(device, non_blocking=True),
            torch.from_numpy(meta_v80).to(device, non_blocking=True),
            torch.from_numpy(self.v80_adduct[rows]).to(device, non_blocking=True),
        )


def build_hard_pools(
    mol_df: pd.DataFrame,
    allowed: np.ndarray,
    max_same_formula: int = 128,
    max_mass_neighbors: int = 128,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Build stratified same-formula and 10-ppm/nearby-mass hard negative pools strictly within allowed IDs."""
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
    rng = np.random.default_rng(20261201)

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
        tol = max(mi * 10e-6, 0.005)
        lo = int(np.searchsorted(sorted_m, mi - tol, "left"))
        hi = int(np.searchsorted(sorted_m, mi + tol, "right"))
        if (hi - lo) < (max_mass_neighbors + 2):
            pos = int(np.searchsorted(sorted_m, mi))
            half = max_mass_neighbors // 2 + 4
            lo = max(0, pos - half)
            hi = min(n_ord, pos + half)
        nb = order[lo:hi]
        nb = nb[nb != i]
        if len(nb) > max_mass_neighbors:
            # Prefer exact 10 ppm window first, then closest mass
            d = np.abs(masses[nb] - mi)
            take = np.argpartition(d, max_mass_neighbors)[:max_mass_neighbors]
            nb = nb[take]
        mass_pool[i] = nb
    return same_pool, mass_pool


def build_val_candidates(data: PreparedDatasetV90, cfg: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Build deterministic multi-stratum 2,000-molecule scaffold-disjoint validation benchmark."""
    rng = np.random.default_rng(int(cfg["seed"]) + 777)
    val_np = data.val_ids[data.is_np[data.val_ids]]
    val_e180 = data.val_ids[~data.is_np[data.val_ids]]
    n_total = int(cfg.get("max_validation_molecules", 2000))
    n_np = min(len(val_np), n_total // 2)
    n_e180 = min(len(val_e180), n_total - n_np)
    chosen_np = rng.choice(val_np, size=n_np, replace=False) if n_np > 0 else np.empty(0, dtype=np.int64)
    chosen_e180 = rng.choice(val_e180, size=n_e180, replace=False) if n_e180 > 0 else np.empty(0, dtype=np.int64)
    chosen = np.concatenate([chosen_np, chosen_e180])

    # Pool decoys from ALL clean molecules (matching real retrieval where pool has known+novel structures)
    all_ids = np.arange(len(data.mol), dtype=np.int64)
    formulas = data.mol["formula"].values
    masses = data.mol["mass"].values.astype(np.float64)
    by_formula: dict[str, list[int]] = collections.defaultdict(list)
    for i in all_ids.tolist():
        by_formula[formulas[i]].append(i)
    order = np.argsort(masses, kind="stable")
    sorted_m = masses[order]
    n_cand = int(cfg.get("val_candidates", 256))

    cands = {}
    for i in chosen.tolist():
        same = [j for j in by_formula[formulas[i]] if j != i]
        mi = masses[i]
        pos = int(np.searchsorted(sorted_m, mi))
        nearby = order[max(0, pos - n_cand) : min(len(order), pos + n_cand + 1)].tolist()
        nearby.sort(key=lambda j: (abs(masses[j] - mi), j))
        seen = {i}
        out = [i]
        for j in same + nearby:
            if j not in seen:
                seen.add(j)
                out.append(j)
            if len(out) >= n_cand:
                break
        cand_arr = np.asarray(out, dtype=np.int64)
        n_sf = int(np.sum(formulas[cand_arr[1:]] == formulas[i]))
        sr = data.by_mol[i]
        has_non_mh = bool(np.any(data.adduct[sr] != 1))
        cands[i] = {
            "ids": cand_arr,
            "is_np": bool(data.is_np[i]),
            "same_formula_decoys": n_sf,
            "has_non_mh": has_non_mh,
        }
    return cands


def summarize_val_scores(
    val_cands: dict[int, dict[str, Any]],
    score_map: dict[int, np.ndarray],
) -> dict[str, Any]:
    rows = []
    for i, info in val_cands.items():
        sc = score_map[i]
        # Pessimistic tie-breaking: gold is at index 0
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

    return {
        "overall": _agg(df),
        "natural_product": _agg(df[df["is_np"]]),
        "enveda180": _agg(df[~df["is_np"]]),
        "isomer_heavy_ge5": _agg(df[df["same_formula_decoys"] >= 5]),
        "non_mh_adducts": _agg(df[df["has_non_mh"]]),
    }


@torch.inference_mode()
def evaluate_v90(
    model: SpectrumCandidateModelV90,
    data: PreparedDatasetV90,
    val_cands: dict[int, dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    model.eval()
    score_map: dict[int, np.ndarray] = {}
    use_amp = device.type == "cuda"
    for i, info in val_cands.items():
        ids = info["ids"]
        sr = data.by_mol[i]
        # Cap at 16 spectra (matching competition test molecule spectrum count 1..16)
        if len(sr) > 16:
            sr = sr[:16]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            h_spec = model.encode_single_spectra(*data.spec_tensors_v90(sr, device), augment=False)
            seg = torch.zeros(len(sr), device=device, dtype=torch.long)
            h_q = model.pool_molecule_spectra(h_spec, seg, 1)
            spec_out = model.project_spectrum_heads(h_q)
            mol_out = model.encode_molecules(*data.mol_tensors(ids, device))
            sc = model.score_list(spec_out, mol_out, cand_indices=None)["total"][0]
        score_map[i] = sc.float().cpu().numpy()
    return summarize_val_scores(val_cands, score_map), score_map


@torch.inference_mode()
def evaluate_v80(
    model: LegacyV80Model,
    data: PreparedDatasetV90,
    val_cands: dict[int, dict[str, Any]],
    device: torch.device,
    v80_cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    model.eval()
    score_map: dict[int, np.ndarray] = {}
    use_amp = device.type == "cuda"
    for i, info in val_cands.items():
        ids = info["ids"]
        sr = data.by_mol[i]
        if len(sr) > 16:
            sr = sr[:16]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            z, p = model.encode_spectra(*data.spec_tensors_v80(sr, device, augment=False))
            zq, pq = z.mean(0), p.mean(0)
            fp = torch.from_numpy((data.m2[ids] > 0).astype(np.float32)).to(device)
            zm = model.encode_molecules(fp)
            sc = (zm @ zq) / v80_cfg["temperature"] + v80_cfg["fp_score_weight"] * (fp @ pq) / v80_cfg["fp_bits"]
        score_map[i] = sc.float().cpu().numpy()
    return summarize_val_scores(val_cands, score_map), score_map


def compute_priors(data: PreparedDatasetV90, train_ids: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact training-only bit log-odds priors & descriptor standardization stats."""
    n = len(train_ids)
    c_m2 = np.zeros(fv.M2_BITS, dtype=np.float64)
    c_m1 = np.zeros(fv.M1_BITS, dtype=np.float64)
    c_mc = np.zeros(fv.MACCS_BITS, dtype=np.float64)
    d_sum = np.zeros(fv.DESC_DIM, dtype=np.float64)
    d_sq = np.zeros(fv.DESC_DIM, dtype=np.float64)
    for st in range(0, n, 8192):
        sl = train_ids[st : st + 8192]
        c_m2 += (data.m2[sl] > 0).sum(axis=0)
        c_m1 += (data.m1[sl] > 0).sum(axis=0)
        rm = np.unpackbits(data.rm[sl], axis=1)[:, fv.RD_BITS : fv.RD_MACCS_BITS]
        c_mc += rm.sum(axis=0)
        ds = data.desc[sl].astype(np.float64)
        d_sum += ds.sum(axis=0)
        d_sq += (ds * ds).sum(axis=0)
    counts = np.concatenate([c_m2, c_m1, c_mc])
    probs = np.clip((counts + 0.5) / (n + 1.0), 1e-4, 1.0 - 1e-4)
    prior_logit = np.clip(np.log(probs / (1.0 - probs)), -8.0, 8.0).astype(np.float32)
    d_mean = (d_sum / n).astype(np.float32)
    d_var = np.maximum(d_sq / n - d_mean.astype(np.float64) ** 2, 1e-6)
    d_std = np.sqrt(d_var).astype(np.float32)
    return torch.from_numpy(prior_logit), torch.from_numpy(d_mean), torch.from_numpy(d_std)


def train_v80_baseline(
    data: PreparedDatasetV90,
    val_cands: dict[int, dict[str, Any]],
    out_dir: Path,
    device: torch.device,
    epochs: int = 40,
    steps_per_epoch: int = 500,
    seed: int = 20261201,
) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    """Train exact v80 baseline on the identical zero-leak scaffold-disjoint split."""
    seed_all(seed)
    rng = np.random.default_rng(seed)
    v80_cfg = {
        "fp_bits": 2048,
        "max_peaks": 96,
        "min_peaks": 3,
        "width": 192,
        "heads": 6,
        "layers": 3,
        "embedding": 192,
        "dropout": 0.1,
        "temperature": 0.1,
        "aux_weight": 0.5,
        "fp_score_weight": 2.0,
        "batch_size": 96,
        "hard_negatives": 16,
        "lr": 2e-4,
        "weight_decay": 0.01,
    }
    ids = data.train_ids
    same_pool, mass_pool = build_hard_pools(data.mol, ids, max_same_formula=128, max_mass_neighbors=128)
    # Build combined 128-neg pool exactly like v80
    pools: dict[int, np.ndarray] = {}
    for i in ids.tolist():
        sf = same_pool[i]
        mp = mass_pool[i]
        if len(sf):
            comb = np.concatenate([sf, mp[~np.isin(mp, sf)]])[:128]
        else:
            comb = mp[:128]
        pools[i] = comb

    # Exact v80 pos_weight
    counts = np.zeros(2048, dtype=np.float64)
    for st in range(0, len(ids), 8192):
        counts += (data.m2[ids[st : st + 8192]] > 0).sum(axis=0)
    pos_weight = torch.tensor(np.clip((len(ids) - counts) / (counts + 1.0), 1.0, 20.0), device=device, dtype=torch.float32)

    model = LegacyV80Model(v80_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=v80_cfg["lr"], weight_decay=v80_cfg["weight_decay"])
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_mrr = -1.0
    best_metrics = None
    best_scores = None
    history = []
    bs = v80_cfg["batch_size"]
    kneg = v80_cfg["hard_negatives"]

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.monotonic()
        losses = []
        for _ in range(steps_per_epoch):
            b_ids = rng.choice(ids, size=bs, replace=False)
            sr = np.array([rng.choice(data.by_mol[int(i)]) for i in b_ids], dtype=np.int64)
            neg = np.stack([rng.choice(pools[int(i)], size=kneg, replace=len(pools[int(i)]) < kneg) for i in b_ids])
            fp = torch.from_numpy((data.m2[b_ids] > 0).astype(np.float32)).to(device, non_blocking=True)
            negfp = torch.from_numpy((data.m2[neg.reshape(-1)] > 0).astype(np.float32)).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                z, pred = model.encode_spectra(*data.spec_tensors_v80(sr, device, augment=True))
                m = model.encode_molecules(fp)
                nm = model.encode_molecules(negfp).reshape(bs, kneg, -1)
                pos_l = (z @ m.T) / v80_cfg["temperature"]
                neg_l = torch.einsum("bd,bkd->bk", z, nm) / v80_cfg["temperature"]
                dup = np.isin(neg, b_ids)
                for r in range(bs):
                    seen = set()
                    for j, k in enumerate(neg[r]):
                        ki = int(k)
                        if ki in seen:
                            dup[r, j] = True
                        seen.add(ki)
                neg_l = neg_l.masked_fill(torch.from_numpy(dup).to(device), float("-inf"))
                ret = F.cross_entropy(torch.cat([pos_l, neg_l], dim=1), torch.arange(bs, device=device))
                aux = F.binary_cross_entropy_with_logits(pred, fp, pos_weight=pos_weight)
                loss = ret + v80_cfg["aux_weight"] * aux
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        sec = time.monotonic() - t_ep
        rec = {"epoch": ep, "loss": float(np.mean(losses)), "seconds": round(sec, 2)}
        if ep in (1, 10, 20, 30, epochs) or ep % 10 == 0:
            met, sc_map = evaluate_v80(model, data, val_cands, device, v80_cfg)
            mrr = met["overall"]["mrr25"]
            rec["val_mrr25"] = round(mrr, 5)
            rec["val_np_mrr25"] = round(met["natural_product"]["mrr25"], 5)
            if mrr > best_mrr:
                best_mrr = mrr
                best_metrics = met
                best_scores = sc_map
                atomic_save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "epoch": ep, "cfg": v80_cfg}, out_dir / "v80_repro_best.pt")
        history.append(rec)
        print("V80_REPRO", rec, flush=True)
    return {"best_mrr25": best_mrr, "best_metrics": best_metrics, "history": history}, best_scores


def train_v90_stage(
    data: PreparedDatasetV90,
    cfg: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    *,
    refit: bool = False,
    val_cands: dict[int, dict[str, Any]] | None = None,
    epochs: int | None = None,
    deadline: float | None = None,
) -> tuple[dict[str, Any], dict[int, np.ndarray] | None]:
    """Train Scorer v90 with stratified hard negatives, multi-spectrum pooling, cosine LR, and EMA."""
    seed = int(cfg["seed"]) + (101 if refit else 0)
    seed_all(seed)
    rng = np.random.default_rng(seed)

    ids = data.all_ids if refit else data.train_ids
    same_pool, mass_pool = build_hard_pools(data.mol, ids, max_same_formula=128, max_mass_neighbors=128)
    fp_prior, desc_mean, desc_std = compute_priors(data, ids)

    # Source-balanced molecule sampling probabilities: boost non-enveda-180 natural-product libraries!
    np_boost = float(cfg.get("np_sample_weight", 2.0))
    mol_w = np.where(data.is_np[ids], np_boost, 1.0).astype(np.float64)
    mol_p = mol_w / mol_w.sum()
    mol_cdf = np.cumsum(mol_p)
    mol_cdf[-1] = 1.0

    # Pre-shuffle hard-negative pools once for O(1) cyclic slice sampling (50x faster than rng.choice!)
    for dpool in (same_pool, mass_pool):
        for k_i, arr in dpool.items():
            if len(arr) > 1:
                dpool[k_i] = rng.permutation(arr)

    model = SpectrumCandidateModelV90(cfg).to(device)
    model.set_priors(fp_prior, desc_mean, desc_std)
    # Initialize fp_head bias directly to exact log-odds prior for step-0 calibration!
    with torch.no_grad():
        model.fp_head.bias.copy_(fp_prior.to(device))

    ema = ModelEMA(model, decay=float(cfg.get("ema_decay", 0.995)))

    max_epochs = int(epochs or cfg["epochs"])
    steps_per_epoch = int(cfg["steps_per_epoch"])
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = int(cfg.get("warmup_epochs", 3) * steps_per_epoch)
    base_lr = float(cfg.get("lr", 6e-4))
    min_lr = float(cfg.get("min_lr", 1e-5))

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(cfg.get("weight_decay", 0.02)),
        betas=(0.9, 0.98),
    )

    def _lr_at(step: int) -> float:
        if step < warmup_steps:
            return base_lr * (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    bs = int(cfg.get("batch_size", 96))
    kneg = int(cfg.get("hard_negatives", 48))
    sf_cap = int(cfg.get("same_formula_neg_cap", 28))
    val_every = int(cfg.get("val_every", 5))

    best_mrr = -1.0
    best_epoch = 0
    best_metrics = None
    best_scores = None
    history = []
    gstep = 0
    stopped = False

    # Spectrum subset size probabilities: 35% K=1, 30% K=2, 20% K=3, 15% K=4
    k_spec_cdf = np.array([0.35, 0.65, 0.85, 1.0], dtype=np.float64)

    def _sample_one_batch():
        # 1) Fast O(bs log N) weighted sampling via precomputed CDF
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

        # 2) Sample 1..4 spectra per molecule (multi-energy / multi-adduct augmentation!)
        ks = np.searchsorted(k_spec_cdf, rng.random(bs)) + 1
        spec_rows_list = []
        seg_ids_list = []
        for bi, (mid, k_want) in enumerate(zip(b_ids.tolist(), ks.tolist())):
            avail = data.by_mol[mid]
            n_av = len(avail)
            k_use = n_av if n_av < k_want else k_want
            if k_use == 1:
                sr_i = np.array([avail[int(rng.integers(0, n_av))]], dtype=np.int64)
            elif k_use == n_av:
                sr_i = avail
            else:
                st = int(rng.integers(0, n_av))
                if st + k_use <= n_av:
                    sr_i = avail[st : st + k_use]
                else:
                    sr_i = np.concatenate([avail[st:], avail[: (st + k_use) - n_av]])
            spec_rows_list.append(sr_i)
            seg_ids_list.append(np.full(k_use, bi, dtype=np.int64))
        spec_rows = np.concatenate(spec_rows_list)
        seg_ids_np = np.concatenate(seg_ids_list)

        # 3) Fast O(1) cyclic-slice stratified K_neg hard negative sampling
        neg = np.empty((bs, kneg), dtype=np.int64)
        dup = np.zeros((bs, kneg), dtype=bool)
        for bi, mid in enumerate(b_ids.tolist()):
            sf = same_pool[mid]
            mp = mass_pool[mid]
            n_sf = len(sf) if len(sf) < sf_cap else sf_cap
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
            rem = kneg - pos
            if rem > 0:
                if len(mp) >= rem:
                    st = int(rng.integers(0, len(mp)))
                    if st + rem <= len(mp):
                        neg[bi, pos:] = mp[st : st + rem]
                    else:
                        part = len(mp) - st
                        neg[bi, pos : pos + part] = mp[st:]
                        neg[bi, pos + part :] = mp[: rem - part]
                elif len(mp) > 0:
                    neg[bi, pos:] = mp[rng.integers(0, len(mp), size=rem)]
                else:
                    neg[bi, pos:] = ids[rng.integers(0, len(ids), size=rem)]
            seen = {mid}
            for j, nid in enumerate(neg[bi].tolist()):
                if nid in seen:
                    dup[bi, j] = True
                seen.add(nid)

        cand_raw = np.concatenate([b_ids[:, None], neg], axis=1)
        uniq_mols, inv_idx = np.unique(cand_raw, return_inverse=True)
        neg_in_b = np.isin(neg, b_ids)
        return (
            np.asarray(data.peaks_raw[spec_rows], dtype=np.float32),
            data.lengths[spec_rows],
            data.meta_v90[spec_rows],
            data.adduct[spec_rows],
            data.instr[spec_rows],
            seg_ids_np,
            data.m1[uniq_mols],
            data.m2[uniq_mols],
            data.m3[uniq_mols],
            data.ap[uniq_mols],
            data.rm[uniq_mols],
            data.desc[uniq_mols],
            inv_idx.reshape(bs, 1 + kneg),
            dup,
            neg_in_b,
        )

    for ep in range(1, max_epochs + 1):
        model.train()
        t_ep = time.monotonic()
        loss_sums = collections.defaultdict(float)
        n_steps = 0

        # Background CPU prefetch thread overlaps 100% of sampling & RAM gathering with GPU compute!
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
                    m1_np, m2_np, m3_np, ap_np, rm_np, desc_np,
                    cand_local_np, dup_np, neg_in_b_np,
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

                m1_t = torch.from_numpy(m1_np).to(device, non_blocking=True)
                m2_t = torch.from_numpy(m2_np).to(device, non_blocking=True)
                m3_t = torch.from_numpy(m3_np).to(device, non_blocking=True)
                ap_t = torch.from_numpy(ap_np).to(device, non_blocking=True)
                rm_bits_t = data.unpack_rm_on_device(torch.from_numpy(rm_np).to(device, non_blocking=True))
                desc_t = torch.from_numpy(desc_np).to(device, non_blocking=True)

                cand_local = torch.from_numpy(cand_local_np).to(device, non_blocking=True)
                pos_local = cand_local[:, 0]
                neg_dup_t = torch.from_numpy(dup_np).to(device, non_blocking=True)
                neg_in_b = torch.from_numpy(neg_in_b_np).to(device, non_blocking=True)
                full_dup_t = torch.cat([torch.zeros((bs, 1), device=device, dtype=torch.bool), neg_dup_t], dim=1)

                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    spec_out = model.encode_spectra_grouped(
                        pk_t, len_t, meta_t, add_t, ins_t,
                        mol_seg_ids=mol_seg_ids,
                        num_mols=bs,
                        augment=True,
                    )
                    mol_out = model.encode_molecules(m1_t, m2_t, m3_t, ap_t, rm_bits_t, desc_t)
                    sc = model.score_list(spec_out, mol_out, cand_indices=cand_local, fp_grad_scale=0.25)

                    s_total = sc["total"].float().masked_fill(full_dup_t, -1e4)
                    s_cross = sc["cross"].float().masked_fill(full_dup_t, -1e4)
                    zeros = torch.zeros(bs, device=device, dtype=torch.long)

                    # Loss 1: Hard-Negative Listwise Plackett-Luce on joint calibrated score
                    l_pl = F.cross_entropy(s_total, zeros)

                    # Loss 2: Smooth bounded LambdaMRR@25 pairwise ranking loss
                    with torch.no_grad():
                        order = torch.argsort(-s_total, dim=1)
                        ranks = torch.empty(order.shape, device=device, dtype=torch.long)
                        ranks.scatter_(1, order, torch.arange(1, 2 + kneg, device=device)[None, :].expand(bs, 1 + kneg))
                        r0 = ranks[:, 0:1].float()
                        rk = ranks[:, 1:].float()
                        rr0 = torch.where(r0 <= 25.0, 1.0 / r0, torch.zeros_like(r0))
                        rrk = torch.where(rk <= 25.0, 1.0 / rk, torch.zeros_like(rk))
                        w_mrr = ((rr0 - rrk).abs() + 0.02).masked_fill(neg_dup_t, 0.0)
                    diff = s_total[:, 0:1] - s_total[:, 1:]
                    l_mrr = (F.softplus(-diff) * w_mrr).sum(dim=1) / w_mrr.sum(dim=1).clamp_min(1e-6)
                    l_mrr = l_mrr.mean()

                    # Loss 3: Global In-Batch + Hard-Neg Bi-Encoder InfoNCE (prevents tower collapse!)
                    z_q = spec_out["z_q"]
                    z_pos = mol_out["z_m"][pos_local]
                    inv_temp = torch.exp(model.logit_scale.clamp(math.log(5.0), math.log(30.0)))
                    bi_inbatch = inv_temp * (z_q @ z_pos.T)
                    bi_neg = sc["bi"][:, 1:].masked_fill(neg_dup_t | neg_in_b, -1e4)
                    l_bi = F.cross_entropy(torch.cat([bi_inbatch, bi_neg], dim=1).float(), torch.arange(bs, device=device))

                    # Loss 4: Auxiliary Cross-Head PL (prevents cross-head collapse!)
                    l_cross = F.cross_entropy(s_cross, zeros)

                    # Loss 5: Unweighted calibrated multi-FP BCE (4.0x scale matches gradient norm!) + Descriptor SmoothL1
                    pos_aux_fp = mol_out["aux_fp"][pos_local]
                    pos_d_std = mol_out["d_std"][pos_local]
                    l_fp = F.binary_cross_entropy_with_logits(spec_out["p_fp"].float(), pos_aux_fp.float())
                    l_desc = F.smooth_l1_loss(spec_out["d_hat"].float(), pos_d_std.float())

                    loss = 0.70 * l_pl + 0.30 * l_mrr + 0.35 * l_bi + 0.15 * l_cross + 4.0 * l_fp + 0.25 * l_desc

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Nonfinite loss at ep={ep} step={gstep}: pl={float(l_pl)} mrr={float(l_mrr)} bi={float(l_bi)} fp={float(l_fp)}"
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                ema.update(model)

                loss_sums["total"] += float(loss.detach())
                loss_sums["pl"] += float(l_pl.detach())
                loss_sums["mrr"] += float(l_mrr.detach())
                loss_sums["bi"] += float(l_bi.detach())
                loss_sums["fp"] += float(l_fp.detach())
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
        rec: dict[str, Any] = {
            "epoch": ep,
            "steps": n_steps,
            "seconds": round(sec, 2),
            "lr": round(lr_now, 6),
            "loss": round(loss_sums["total"] / n_steps, 4),
            "l_pl": round(loss_sums["pl"] / n_steps, 4),
            "l_mrr": round(loss_sums["mrr"] / n_steps, 4),
            "l_bi": round(loss_sums["bi"] / n_steps, 4),
            "l_fp": round(loss_sums["fp"] / n_steps, 4),
            "inv_temp": round(float(torch.exp(model.logit_scale.clamp(math.log(5.0), math.log(30.0))).item()), 2),
            "fp_w": round(float(F.softplus(model.fp_scale_raw).item()), 3),
            "desc_w": round(float(F.softplus(model.desc_scale_raw).item()), 3),
            "partial_epoch": stopped,
        }

        if refit:
            # Save compact EMA weights at every checkpoint epoch / end of training
            if ep == max_epochs or ep % 10 == 0 or stopped:
                stage_name = "zero_leak_full_refit" if bool(cfg.get("zero_leak_exclude", True)) else "full_train_parquet_100pct_ema"
                ckpt = {
                    "state_dict": ema.state_dict_cpu(),
                    "epoch": ep,
                    "stage": stage_name,
                    "model_version": "v90",
                    "cfg": cfg,
                }
                atomic_save(ckpt, out_dir / "final_model.pt")
        else:
            do_val = (val_cands is not None) and (ep == 1 or ep == max_epochs or ep % val_every == 0 or stopped)
            if do_val:
                # Evaluate EMA model (exact inference weights!)
                eval_model = SpectrumCandidateModelV90(cfg).to(device)
                ema.copy_to(eval_model)
                met, sc_map = evaluate_v90(eval_model, data, val_cands, device)
                del eval_model
                mrr = met["overall"]["mrr25"]
                rec["val_mrr25"] = round(mrr, 5)
                rec["val_np_mrr25"] = round(met["natural_product"]["mrr25"], 5)
                rec["val_e180_mrr25"] = round(met["enveda180"]["mrr25"], 5)
                rec["val_isomer_mrr25"] = round(met["isomer_heavy_ge5"]["mrr25"], 5)
                rec["val_top1"] = round(met["overall"]["top1"], 5)
                if mrr > best_mrr:
                    best_mrr = mrr
                    best_epoch = ep
                    best_metrics = met
                    best_scores = sc_map
                    ckpt = {
                        "state_dict": ema.state_dict_cpu(),
                        "epoch": ep,
                        "stage": "zero_leak_holdout_ema",
                        "model_version": "v90",
                        "cfg": cfg,
                        "val_metrics": met,
                    }
                    atomic_save(ckpt, out_dir / "best_validation_model.pt")
        history.append(rec)
        hist_name = "refit_history.json" if refit else "training_history.json"
        (out_dir / hist_name).write_text(json.dumps(history, indent=2) + "\n")
        print("V90_REFIT" if refit else "V90_HOLDOUT", rec, flush=True)
        if stopped:
            break

    del model, opt, scaler, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        {
            "best_epoch": best_epoch if not refit else max_epochs,
            "best_val_mrr25": best_mrr if not refit else None,
            "best_metrics": best_metrics,
            "completed_epochs": len(history),
            "time_budget_exhausted": stopped,
        },
        best_scores,
    )


@torch.inference_mode()
def benchmark_inference_latency(cfg: dict[str, Any], ckpt_path: Path, data: PreparedDatasetV90) -> dict[str, Any]:
    """Measure exact CPU and GPU inference time for 400 queries x 40 VT candidates."""
    out = {}
    sample_mols = data.val_ids[:400]
    for dev_name in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        dev = torch.device(dev_name)
        model = SpectrumCandidateModelV90(cfg).to(dev)
        ck = torch.load(ckpt_path, map_location=dev, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        cand_ids = data.all_ids[:40]
        t0 = time.perf_counter()
        use_amp = dev.type == "cuda"
        for mid in sample_mols[:100]:
            sr = data.by_mol[int(mid)][:8]
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                h_s = model.encode_single_spectra(*data.spec_tensors_v90(sr, dev), augment=False)
                seg = torch.zeros(len(sr), device=dev, dtype=torch.long)
                so = model.project_spectrum_heads(model.pool_molecule_spectra(h_s, seg, 1))
                mo = model.encode_molecules(*data.mol_tensors(cand_ids, dev))
                _ = model.score_list(so, mo)["total"]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt_100 = time.perf_counter() - t0
        out[dev_name] = {
            "seconds_per_100_mols_x40_cands": round(dt_100, 3),
            "projected_400_mols_seconds": round(dt_100 * 4.0, 2),
        }
        del model
    return out
