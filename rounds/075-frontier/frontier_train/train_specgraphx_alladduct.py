"""Train SpecGraphX-AllAdduct on Wave170 leak-free shards (or smoke test on Colab T4 / Kaggle T4x2).

Usage:
  Smoke test (2-min GPU check):
    python3 train_specgraphx_alladduct.py --smoke-synthetic --save-dir /tmp/sgx_smoke
  Full training on Kaggle T4x2 (or Colab T4):
    python3 train_specgraphx_alladduct.py --data-dir /kaggle/input/enveda-075-wave170-leakfree-shards \
      --save-dir /kaggle/working/sgx_out --epochs 6 --batch-size 64 --amp
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from specgraphx_model import (
    COMP_DIM, EDGE_FEAT_DIM, FP_BITS, FRAG_BINS, FWD_BINS, MAX_ATOMS, MAX_EDGES,
    MAX_PEAKS, META_DIM, NL_BINS, NODE_CONT_DIM, SpecGraphXAllAdduct,
    extract_spectrum_features, featurize_molecule,
)


def _rdkit_key14(smiles: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return ""
    Chem.RemoveStereochemistry(m)
    m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
    return Chem.MolToInchiKey(m)[:14]


def _featurize_worker(item: tuple[str, str]) -> tuple[str, str, dict[str, np.ndarray] | None]:
    k, smi = item
    try:
        return k, smi, featurize_molecule(smi)
    except Exception:
        return k, smi, None


class MolGraphBank:
    """Compact CPU bank of unique molecule 2D graph tensors + packed FPs (~1.5 GB for 275k mols)."""

    def __init__(self, keys: list[str], smiles_list: list[str], log_every: int = 25000):
        unique_items: list[tuple[str, str]] = []
        seen_keys: set[str] = set()
        for k, smi in zip(keys, smiles_list):
            if k not in seen_keys:
                seen_keys.add(k)
                unique_items.append((k, smi))

        n = len(unique_items)
        self.key_to_idx: dict[str, int] = {}
        self.keys: list[str] = []
        self.smiles: list[str] = []
        self.node_cats = np.zeros((n, MAX_ATOMS, 5), dtype=np.uint8)
        self.node_cont = np.zeros((n, MAX_ATOMS, NODE_CONT_DIM), dtype=np.float16)
        self.node_mask = np.zeros((n, MAX_ATOMS), dtype=np.bool_)
        self.edge_uv = np.zeros((n, MAX_EDGES, 2), dtype=np.uint8)
        self.edge_feats = np.zeros((n, MAX_EDGES, EDGE_FEAT_DIM), dtype=np.uint8)
        self.edge_mask = np.zeros((n, MAX_EDGES), dtype=np.bool_)
        self.comp = np.zeros((n, COMP_DIM), dtype=np.float32)
        self.fp_packed = np.zeros((n, (FP_BITS + 7) // 8), dtype=np.uint8)

        t0 = time.monotonic()
        kept = 0

        def _store(k: str, smi: str, g: dict[str, np.ndarray] | None) -> None:
            nonlocal kept
            if g is None:
                return
            self.key_to_idx[k] = kept
            self.keys.append(k)
            self.smiles.append(smi)
            self.node_cats[kept] = g["node_cats"]
            self.node_cont[kept] = g["node_cont"]
            self.node_mask[kept] = g["node_mask"]
            self.edge_uv[kept] = g["edge_uv"]
            self.edge_feats[kept] = g["edge_feats"]
            self.edge_mask[kept] = g["edge_mask"]
            self.comp[kept] = g["comp"]
            self.fp_packed[kept] = g["fp_packed"]
            kept += 1
            if log_every and kept % log_every == 0:
                print(f"[MolBank] {kept}/{n} featurized in {time.monotonic() - t0:.1f}s", flush=True)

        workers = min(4, os.cpu_count() or 1)
        if n >= 5000 and workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for k, smi, g in ex.map(_featurize_worker, unique_items, chunksize=256):
                    _store(k, smi, g)
        else:
            for k, smi in unique_items:
                try:
                    g = featurize_molecule(smi)
                except Exception:
                    g = None
                _store(k, smi, g)

        if kept < n:
            self.node_cats = self.node_cats[:kept]
            self.node_cont = self.node_cont[:kept]
            self.node_mask = self.node_mask[:kept]
            self.edge_uv = self.edge_uv[:kept]
            self.edge_feats = self.edge_feats[:kept]
            self.edge_mask = self.edge_mask[:kept]
            self.comp = self.comp[:kept]
            self.fp_packed = self.fp_packed[:kept]
        print(f"[MolBank] Ready: {kept} unique molecules in {time.monotonic() - t0:.1f}s", flush=True)

    def fetch_batch(self, mol_indices: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
        # Transfer packed uint8 fingerprints to device and unpack bits directly on GPU
        flat = mol_indices.reshape(-1)
        shape = mol_indices.shape
        nb = device.type == "cuda"
        packed_t = torch.from_numpy(self.fp_packed[flat]).to(device, non_blocking=nb)
        shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
        fp_bits = ((packed_t.unsqueeze(-1) >> shifts) & 1).reshape(len(flat), -1)[:, :FP_BITS].to(torch.float32).view(*shape, FP_BITS)
        return {
            "node_cats": torch.from_numpy(self.node_cats[flat]).to(device, non_blocking=nb).view(*shape, MAX_ATOMS, 5),
            "node_cont": torch.from_numpy(self.node_cont[flat]).to(device, non_blocking=nb).view(*shape, MAX_ATOMS, NODE_CONT_DIM),
            "node_mask": torch.from_numpy(self.node_mask[flat]).to(device, non_blocking=nb).view(*shape, MAX_ATOMS),
            "edge_uv": torch.from_numpy(self.edge_uv[flat]).to(device, non_blocking=nb).view(*shape, MAX_EDGES, 2),
            "edge_feats": torch.from_numpy(self.edge_feats[flat]).to(device, non_blocking=nb).view(*shape, MAX_EDGES, EDGE_FEAT_DIM),
            "edge_mask": torch.from_numpy(self.edge_mask[flat]).to(device, non_blocking=nb).view(*shape, MAX_EDGES),
            "fp_bits": fp_bits,
            "comp_vec": torch.from_numpy(self.comp[flat]).to(device, non_blocking=nb).view(*shape, COMP_DIM),
        }


def prepare_spectra_arrays(df: pd.DataFrame, mol_bank: MolGraphBank, max_rows: int = 0) -> dict[str, Any]:
    if max_rows and len(df) > max_rows:
        df = df.iloc[:max_rows].reset_index(drop=True)
    n = len(df)
    peaks = np.zeros((n, MAX_PEAKS, 2), dtype=np.float32)
    lengths = np.zeros(n, dtype=np.int64)
    meta = np.zeros((n, META_DIM), dtype=np.float32)
    adducts = np.zeros(n, dtype=np.int64)
    instrs = np.zeros(n, dtype=np.int64)
    fwd_tgts = np.zeros((n, FWD_BINS), dtype=np.float16)
    mol_idx = np.full(n, -1, dtype=np.int64)
    adduct_strs: list[str] = []

    t0 = time.monotonic()
    kept = 0
    for r in df.itertuples(index=False):
        k = getattr(r, "canon_key14", None)
        mi = mol_bank.key_to_idx.get(str(k), -1)
        if mi < 0:
            continue
        mzs = getattr(r, "ms2_mzs_top64", getattr(r, "ms2_mzs", []))
        ints = getattr(r, "ms2_ints_top64", getattr(r, "ms2_normalized_intensities", []))
        ce_raw = getattr(r, "collision_energy_raw", getattr(r, "collision_energy_ev", None))
        ce_f64 = getattr(r, "collision_energy_ev_f64", None)
        add = getattr(r, "adduct", "")
        pk, ln, mt, aid, iid, ft = extract_spectrum_features(
            mzs, ints, getattr(r, "precursor_mz", 250.0), add,
            getattr(r, "ionization_mode", ""), ce_raw, ce_f64,
            getattr(r, "instrument_type", ""),
        )
        if ln == 0:
            continue
        peaks[kept] = pk
        lengths[kept] = ln
        meta[kept] = mt
        adducts[kept] = aid
        instrs[kept] = iid
        fwd_tgts[kept] = ft
        mol_idx[kept] = mi
        adduct_strs.append(str(add))
        kept += 1
    print(f"[SpecData] Prepared {kept}/{n} spectra in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "peaks": peaks[:kept], "lengths": lengths[:kept], "meta": meta[:kept],
        "adduct": adducts[:kept], "instr": instrs[:kept], "fwd_tgt": fwd_tgts[:kept],
        "mol_idx": mol_idx[:kept], "adduct_strs": adduct_strs,
    }


def _as_list(v: Any) -> list[Any]:
    return [] if v is None else list(v)


def build_hardneg_lookup(hn_df: pd.DataFrame, mol_bank: MolGraphBank) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for r in hn_df.itertuples(index=False):
        mi = mol_bank.key_to_idx.get(str(r.canon_key14), -1)
        if mi < 0:
            continue
        negs = []
        for k in _as_list(r.same_formula_keys) + _as_list(r.tight_mass_keys):
            ni = mol_bank.key_to_idx.get(str(k), -1)
            if ni >= 0 and ni != mi:
                negs.append(ni)
        if negs:
            out[mi] = np.asarray(negs, dtype=np.int64)
    return out


def sample_candidate_matrix(
    pos_idx: np.ndarray, hardneg_map: dict[int, np.ndarray], train_pool: np.ndarray,
    k_total: int, rng: np.random.Generator,
) -> np.ndarray:
    """Build [B, K] candidate molecule indices: column 0 is true structure, 1..K-1 are hard/in-batch negatives."""
    B = len(pos_idx)
    mat = np.zeros((B, k_total), dtype=np.int64)
    mat[:, 0] = pos_idx
    n_pool = len(train_pool)
    for i in range(B):
        p = int(pos_idx[i])
        hn = hardneg_map.get(p)
        chosen: list[int] = []
        if hn is not None and len(hn) > 0:
            if len(hn) <= k_total - 5:
                chosen.extend(hn.tolist())
            else:
                sel = rng.choice(hn, size=k_total - 5, replace=False)
                chosen.extend(sel.tolist())
        # Fill remaining slots from in-batch molecules (other positives) + global train pool
        used = {p, *chosen}
        in_batch = [int(x) for x in pos_idx if int(x) not in used]
        rng.shuffle(in_batch)
        for x in in_batch:
            if len(chosen) >= k_total - 1:
                break
            if x not in used:
                chosen.append(x)
                used.add(x)
        while len(chosen) < k_total - 1:
            x = int(train_pool[rng.integers(0, n_pool)])
            if x not in used:
                chosen.append(x)
                used.add(x)
        mat[i, 1:] = chosen[: k_total - 1]
    return mat


def compute_loss(out: dict[str, torch.Tensor], comp_tgt: torch.Tensor, fwd_tgt: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    logits = out["total"]
    targets = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
    loss_nce = F.cross_entropy(logits, targets)
    loss_aux_bi = F.cross_entropy(out["s_bi"], targets)
    loss_aux_fwd = F.cross_entropy(out["s_fwd"] * 4.0, targets)

    # Positive spectral reconstruction loss: cosine(frag) + cosine(nl) + JS(frag)
    tf = fwd_tgt[:, :FRAG_BINS].float()
    tn = fwd_tgt[:, FRAG_BINS:].float()
    cos_f = 1.0 - (out["pos_frag_norm"] * tf).sum(dim=-1).mean()
    cos_n = 1.0 - (out["pos_nl_norm"] * tn).sum(dim=-1).mean()
    pa = out["pos_frag_prob"]
    tb = tf / tf.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    m_ab = 0.5 * (pa + tb)
    js_f = (0.5 * ((pa * torch.log((pa + 1e-7) / (m_ab + 1e-7))).sum(dim=-1) + (tb * torch.log((tb + 1e-7) / (m_ab + 1e-7))).sum(dim=-1)) / math.log(2.0)).mean()
    loss_recon = 0.5 * cos_f + 0.25 * cos_n + 0.5 * js_f
    loss_comp = F.mse_loss(out["pred_comp"], comp_tgt.float())
    total = loss_nce + 0.20 * loss_aux_bi + 0.15 * loss_aux_fwd + 0.50 * loss_recon + 0.10 * loss_comp
    return total, {
        "nce": float(loss_nce.detach()),
        "aux_bi": float(loss_aux_bi.detach()),
        "aux_fwd": float(loss_aux_fwd.detach()),
        "recon": float(loss_recon.detach()),
        "comp": float(loss_comp.detach()),
    }


@torch.no_grad()
def evaluate_dev_mrr(
    model: nn.Module, dev_data: dict[str, Any], dev_eval_df: pd.DataFrame,
    mol_bank: MolGraphBank, device: torch.device, batch_size: int = 32,
) -> dict[str, Any]:
    model.eval()
    eval_cands = {
        str(r.canon_key14): [str(k) for k in _as_list(r.candidate_key14s)]
        for r in dev_eval_df.itertuples(index=False)
    }
    # Score per-spectrum and pool scores by molecule canon_key14
    mol_scores: dict[int, list[np.ndarray]] = {}
    mol_cands_map: dict[int, list[int]] = {}
    mol_adducts: dict[int, set[str]] = {}
    n = len(dev_data["mol_idx"])
    # Group spectra by true mol_idx
    spec_indices = np.arange(n)
    for start in range(0, n, batch_size):
        sl = spec_indices[start : start + batch_size]
        B = len(sl)
        cand_mat = np.zeros((B, 25), dtype=np.int64)
        cand_mask = np.zeros((B, 25), dtype=bool)
        for j, idx in enumerate(sl):
            pos_mi = int(dev_data["mol_idx"][idx])
            tkey = mol_bank.keys[pos_mi]
            c_indices = [pos_mi]
            for ck in eval_cands.get(tkey, []):
                ci = mol_bank.key_to_idx.get(ck, -1)
                if ci >= 0 and ci != pos_mi and ci not in c_indices:
                    c_indices.append(ci)
                    if len(c_indices) >= 25:
                        break
            cand_mat[j, : len(c_indices)] = c_indices
            cand_mask[j, : len(c_indices)] = True
            mol_cands_map[pos_mi] = c_indices
            mol_adducts.setdefault(pos_mi, set()).add(dev_data["adduct_strs"][idx])

        mb = mol_bank.fetch_batch(cand_mat, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(
                torch.from_numpy(dev_data["peaks"][sl]).to(device, non_blocking=device.type == "cuda"),
                torch.from_numpy(dev_data["lengths"][sl]).to(device, non_blocking=device.type == "cuda"),
                torch.from_numpy(dev_data["meta"][sl]).to(device, non_blocking=device.type == "cuda"),
                torch.from_numpy(dev_data["adduct"][sl]).to(device, non_blocking=device.type == "cuda"),
                torch.from_numpy(dev_data["instr"][sl]).to(device, non_blocking=device.type == "cuda"),
                mb["node_cats"], mb["node_cont"], mb["node_mask"],
                mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
                mb["fp_bits"], mb["comp_vec"],
                cand_mask=torch.from_numpy(cand_mask).to(device, non_blocking=device.type == "cuda"),
                fwd_target=torch.from_numpy(dev_data["fwd_tgt"][sl]).to(device, non_blocking=device.type == "cuda"),
                augment=False,
            )
        sc = out["total"].cpu().numpy()
        for j, idx in enumerate(sl):
            pos_mi = int(dev_data["mol_idx"][idx])
            k_len = len(mol_cands_map[pos_mi])
            mol_scores.setdefault(pos_mi, []).append(sc[j, :k_len])

    rr_all, rr_mh, rr_neg, rr_nonmh = [], [], [], []
    top1 = 0
    for pos_mi, sc_list in mol_scores.items():
        # Mean logit across scans for this molecule
        mean_sc = np.mean(np.stack(sc_list, axis=0), axis=0)
        # Position 0 is always true structure; count ties conservatively
        rank = int(1 + np.sum(mean_sc[1:] >= mean_sc[0]))
        rr = 1.0 / rank if rank <= 25 else 0.0
        rr_all.append(rr)
        if rank == 1:
            top1 += 1
        adds = mol_adducts[pos_mi]
        if "[M+H]+" in adds:
            rr_mh.append(rr)
        if "[M-H]-" in adds:
            rr_neg.append(rr)
        if any(a not in ("[M+H]+", "[M-H]-") for a in adds):
            rr_nonmh.append(rr)

    return {
        "n_mols": len(rr_all),
        "mrr25": float(np.mean(rr_all)) if rr_all else 0.0,
        "top1": float(top1 / max(len(rr_all), 1)),
        "mrr25_pos_MH": float(np.mean(rr_mh)) if rr_mh else 0.0,
        "mrr25_neg_MH": float(np.mean(rr_neg)) if rr_neg else 0.0,
        "mrr25_non_MH": float(np.mean(rr_nonmh)) if rr_nonmh else 0.0,
    }


@torch.no_grad()
def evaluate_wave151_e180(
    model: nn.Module, eval_df: pd.DataFrame, device: torch.device, batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate standalone and KEEP1 blend on Wave-151 (e180121 + e18096, 217 mols). Never tunes on Wave-157."""
    e180 = eval_df[eval_df["panel"].isin(["e180121", "e18096"])].reset_index(drop=True)
    if len(e180) == 0:
        return {}
    # Collect unique candidate SMILES across e180
    cand_smiles_all: list[str] = []
    seen = set()
    mol_cands: dict[str, list[str]] = {}
    mol_truth: dict[str, str] = {}
    mol_keys_map: dict[str, list[str]] = {}
    for r in e180.itertuples(index=False):
        mid = str(r.molecule_id)
        mol_truth[mid] = str(r.canon_key14)
        if mid not in mol_cands:
            cands = [str(x) for x in _as_list(r.candidate_smiles_top25)]
            ckeys = [str(x) for x in _as_list(r.candidate_key14s_top25)]
            mol_cands[mid] = cands
            mol_keys_map[mid] = ckeys
            for s in cands:
                if s not in seen:
                    seen.add(s)
                    cand_smiles_all.append(s)

    bank = MolGraphBank(cand_smiles_all, cand_smiles_all, log_every=0)
    # Build per-scan feature rows
    model.eval()
    mol_scan_scores: dict[str, list[np.ndarray]] = {}
    rows = list(e180.itertuples(index=False))
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        B = len(chunk)
        peaks = np.zeros((B, MAX_PEAKS, 2), dtype=np.float32)
        lengths = np.zeros(B, dtype=np.int64)
        meta = np.zeros((B, META_DIM), dtype=np.float32)
        adducts = np.zeros(B, dtype=np.int64)
        instrs = np.zeros(B, dtype=np.int64)
        fwd_tgts = np.zeros((B, FWD_BINS), dtype=np.float32)
        cand_mat = np.zeros((B, 25), dtype=np.int64)
        cand_mask = np.zeros((B, 25), dtype=bool)
        for j, r in enumerate(chunk):
            pk, ln, mt, aid, iid, ft = extract_spectrum_features(
                r.ms2_mzs_top64, r.ms2_ints_top64, r.precursor_mz, r.adduct,
                r.ionization_mode,
                getattr(r, "collision_energy_raw", None),
                getattr(r, "collision_energy_ev_f64", None),
                r.instrument_type,
            )
            peaks[j], lengths[j], meta[j], adducts[j], instrs[j], fwd_tgts[j] = pk, max(ln, 1), mt, aid, iid, ft
            for ci_pos, smi in enumerate(mol_cands[str(r.molecule_id)][:25]):
                bi = bank.key_to_idx.get(smi, -1)
                if bi >= 0:
                    cand_mat[j, ci_pos] = bi
                    cand_mask[j, ci_pos] = True
        mb = bank.fetch_batch(cand_mat, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(
                torch.from_numpy(peaks).to(device, non_blocking=device.type == "cuda"),
                torch.from_numpy(lengths).to(device, non_blocking=device.type == "cuda"),
                torch.from_numpy(meta).to(device, non_blocking=device.type == "cuda"),
                torch.from_numpy(adducts).to(device, non_blocking=device.type == "cuda"),
                torch.from_numpy(instrs).to(device, non_blocking=device.type == "cuda"),
                mb["node_cats"], mb["node_cont"], mb["node_mask"],
                mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
                mb["fp_bits"], mb["comp_vec"],
                cand_mask=torch.from_numpy(cand_mask).to(device, non_blocking=device.type == "cuda"),
                fwd_target=torch.from_numpy(fwd_tgts).to(device, non_blocking=device.type == "cuda"), augment=False,
            )
        sc = out["total"].cpu().numpy()
        for j, r in enumerate(chunk):
            mid = str(r.molecule_id)
            k_len = len(mol_cands[mid])
            mol_scan_scores.setdefault(mid, []).append(sc[j, :k_len])

    def _mrr(order_dict: dict[str, list[str]]) -> float:
        vals = []
        for mid, tk in mol_truth.items():
            ks = order_dict[mid]
            vals.append(1.0 / (ks.index(tk) + 1) if tk in ks else 0.0)
        return float(np.mean(vals))

    base_mrr = _mrr(mol_keys_map)
    sgx_only, k1_best = {}, (0.0, 0.0)
    mean_scores = {mid: np.mean(np.stack(v, axis=0), axis=0) for mid, v in mol_scan_scores.items()}
    for mid, ks in mol_keys_map.items():
        ms = mean_scores[mid]
        sgx_only[mid] = [ks[i] for i in np.argsort(-ms, kind="stable")]
    for alpha in [0.1, 0.2, 0.35, 0.5, 0.8]:
        k1_ord = {}
        for mid, ks in mol_keys_map.items():
            ms = mean_scores[mid]
            sd = float(np.std(ms))
            zm = (ms - float(np.mean(ms))) / max(sd, 1e-6) if len(ms) > 1 else np.zeros_like(ms)
            base_r = np.array([1.0 / (i + 1) for i in range(len(ks))])
            zb = (base_r - base_r.mean()) / max(float(base_r.std()), 1e-6)
            comb = zb + alpha * zm
            rest = sorted(range(1, len(ks)), key=lambda i: -comb[i])
            k1_ord[mid] = [ks[0]] + [ks[i] for i in rest]
        m = _mrr(k1_ord)
        if m > k1_best[0]:
            k1_best = (m, alpha)
    return {
        "n_mols": len(mol_truth), "base_pre_strat_mrr25": base_mrr,
        "sgx_standalone_mrr25": _mrr(sgx_only),
        "sgx_keep1_blend_mrr25": k1_best[0], "sgx_keep1_alpha": k1_best[1],
        "sgx_keep1_delta": k1_best[0] - base_mrr,
    }


@torch.no_grad()
def score_candidates(ckpt_path: str | Path, queries_df: pd.DataFrame, cands: dict[str, list[str]], device: str = "cuda", batch_size: int = 32) -> dict[str, dict[str, float]]:
    """Standalone offline inference API returning {molecule_id: {smiles: score}}."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model = SpecGraphXAllAdduct().to(dev)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    uniq_smiles = sorted({s for cs in cands.values() for s in cs[:25]})
    bank = MolGraphBank(uniq_smiles, uniq_smiles, log_every=0)
    groups = {str(m): g for m, g in queries_df.groupby("molecule_id")}
    scores: dict[str, dict[str, float]] = {}
    items = [(str(m), cs[:25]) for m, cs in cands.items()]
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        # Flatten scans across chunk molecules
        scan_rows, cand_mats, cand_masks, scan_mids = [], [], [], []
        for mid, cs in chunk:
            g = groups.get(mid)
            if g is None or len(g) == 0:
                scores[mid] = {}
                continue
            cm = np.zeros(25, dtype=np.int64)
            cmask = np.zeros(25, dtype=bool)
            for j, s in enumerate(cs):
                idx = bank.key_to_idx.get(s, -1)
                if idx >= 0:
                    cm[j] = idx
                    cmask[j] = True
            for r in g.itertuples(index=False):
                scan_rows.append(r)
                cand_mats.append(cm)
                cand_masks.append(cmask)
                scan_mids.append((mid, cs))
        if not scan_rows:
            continue
        B = len(scan_rows)
        peaks = np.zeros((B, MAX_PEAKS, 2), dtype=np.float32)
        lengths = np.zeros(B, dtype=np.int64)
        meta = np.zeros((B, META_DIM), dtype=np.float32)
        adducts = np.zeros(B, dtype=np.int64)
        instrs = np.zeros(B, dtype=np.int64)
        fwd_tgts = np.zeros((B, FWD_BINS), dtype=np.float32)
        for j, r in enumerate(scan_rows):
            ce = getattr(r, "collision_energy_ev", None)
            pk, ln, mt, aid, iid, ft = extract_spectrum_features(
                getattr(r, "ms2_mzs", []), getattr(r, "ms2_normalized_intensities", []),
                getattr(r, "precursor_mz", 250.0), getattr(r, "adduct", ""),
                getattr(r, "ionization_mode", ""), ce, None, getattr(r, "instrument_type", ""),
            )
            peaks[j], lengths[j], meta[j], adducts[j], instrs[j], fwd_tgts[j] = pk, max(ln, 1), mt, aid, iid, ft
        mb = bank.fetch_batch(np.stack(cand_mats, axis=0), dev)
        out = model(
            torch.from_numpy(peaks).to(dev), torch.from_numpy(lengths).to(dev),
            torch.from_numpy(meta).to(dev), torch.from_numpy(adducts).to(dev),
            torch.from_numpy(instrs).to(dev),
            mb["node_cats"], mb["node_cont"], mb["node_mask"],
            mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
            mb["fp_bits"], mb["comp_vec"],
            cand_mask=torch.from_numpy(np.stack(cand_masks, axis=0)).to(dev),
            fwd_target=torch.from_numpy(fwd_tgts).to(dev), augment=False,
        )
        sc = out["total"].cpu().numpy()
        accum: dict[str, list[np.ndarray]] = {}
        cs_map: dict[str, list[str]] = {}
        for j, (mid, cs) in enumerate(scan_mids):
            accum.setdefault(mid, []).append(sc[j, : len(cs)])
            cs_map[mid] = cs
        for mid, arrs in accum.items():
            mean_s = np.mean(np.stack(arrs, axis=0), axis=0)
            scores[mid] = {s: float(mean_s[k]) for k, s in enumerate(cs_map[mid])}
    return scores


def run_synthetic_smoke(save_dir: Path, device: torch.device, amp: bool) -> None:
    """Quick 1-minute end-to-end GPU check (DataParallel + AMP + backward + checkpoint)."""
    save_dir.mkdir(parents=True, exist_ok=True)
    smiles = [
        "CCO", "CC(=O)O", "c1ccccc1O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(=O)Nc1ccc(O)cc1",
        "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "c1ccc2c(c1)ccc1ccccc12",
    ]
    keys = [f"KEY_{i:02d}" for i in range(len(smiles))]
    bank = MolGraphBank(keys, smiles, log_every=0)
    model = SpecGraphXAllAdduct().to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    rng = np.random.default_rng(42)
    t0 = time.monotonic()
    for step in range(5):
        B, K = 8, 6
        cand_mat = rng.integers(0, len(smiles), size=(B, K))
        mb = bank.fetch_batch(cand_mat, device)
        peaks = torch.rand(B, MAX_PEAKS, 2, device=device)
        peaks[:, :, 0] = peaks[:, :, 0] * 300.0 + 50.0
        lengths = torch.full((B,), 32, dtype=torch.long, device=device)
        meta = torch.randn(B, META_DIM, device=device)
        adduct = torch.randint(0, 12, (B,), device=device)
        instr = torch.randint(0, 4, (B,), device=device)
        fwd_t = torch.rand(B, FWD_BINS, device=device)
        fwd_t[:, :FRAG_BINS] = F.normalize(fwd_t[:, :FRAG_BINS], dim=-1)
        fwd_t[:, FRAG_BINS:] = F.normalize(fwd_t[:, FRAG_BINS:], dim=-1)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out = model(
                peaks, lengths, meta, adduct, instr,
                mb["node_cats"], mb["node_cont"], mb["node_mask"],
                mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
                mb["fp_bits"], mb["comp_vec"], fwd_target=fwd_t, augment=True,
            )
            loss, parts = compute_loss(out, mb["comp_vec"][:, 0], fwd_t)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        print(f"[Smoke step {step}] loss={float(loss.detach()):.4f} parts={parts}", flush=True)
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    torch.save({"model_state": raw_model.state_dict()}, save_dir / "smoke_model.pt")
    print(f"[Smoke PASS] elapsed={time.monotonic() - t0:.2f}s gpus={torch.cuda.device_count()}", flush=True)


def locate_shard(data_dir: Path, name: str) -> Path:
    hits = sorted(data_dir.rglob(name), key=lambda p: (len(p.parts), str(p)))
    if not hits:
        raise FileNotFoundError(f"Missing {name} under {data_dir}")
    return hits[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--save-dir", type=Path, default=Path("/kaggle/working/sgx_out"))
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--k-cands", type=int, default=17)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--weight-decay", type=float, default=2e-4)
    p.add_argument("--max-train-rows", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--smoke-synthetic", action="store_true")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Init] device={device} gpus={torch.cuda.device_count()} amp={args.amp} seed={args.seed} dropout={args.dropout} wd={args.weight_decay}", flush=True)
    if args.smoke_synthetic:
        run_synthetic_smoke(args.save_dir, device, args.amp)
        return

    args.save_dir.mkdir(parents=True, exist_ok=True)
    cat_df = pd.read_parquet(locate_shard(args.data_dir, "safe_mol_catalog.parquet"), columns=["canon_key14", "normalized_smiles", "is_dev2k"])
    mol_bank = MolGraphBank(cat_df["canon_key14"].astype(str).tolist(), cat_df["normalized_smiles"].astype(str).tolist())
    train_pool = np.asarray([mol_bank.key_to_idx[k] for k, d in zip(cat_df["canon_key14"], cat_df["is_dev2k"]) if not d and k in mol_bank.key_to_idx], dtype=np.int64)

    hn_df = pd.read_parquet(locate_shard(args.data_dir, "hard_neg_index.parquet"))
    hardneg_map = build_hardneg_lookup(hn_df, mol_bank)

    tr_df = pd.read_parquet(locate_shard(args.data_dir, "alladduct_train_600k.parquet"))
    tr_data = prepare_spectra_arrays(tr_df, mol_bank, max_rows=args.max_train_rows)
    dev_df = pd.read_parquet(locate_shard(args.data_dir, "dev_2k.parquet"))
    dev_data = prepare_spectra_arrays(dev_df, mol_bank)
    dev_eval_df = pd.read_parquet(locate_shard(args.data_dir, "dev_2k_eval.parquet"))
    eval_391_df = pd.read_parquet(locate_shard(args.data_dir, "eval_391_bundle.parquet"))

    base_model = SpecGraphXAllAdduct(dropout=args.dropout).to(device)
    if args.resume and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        base_model.load_state_dict(ckpt["model_state"])
        print(f"[Resume] Loaded {args.resume}", flush=True)

    model: nn.Module = nn.DataParallel(base_model) if torch.cuda.device_count() > 1 else base_model
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_train = len(tr_data["mol_idx"])
    steps_per_epoch = max(1, (n_train + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    rng = np.random.default_rng(args.seed)
    best_mrr = -1.0
    history = []
    t_start = time.monotonic()

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(n_train)
        batches = [perm[s : s + args.batch_size] for s in range(0, n_train, args.batch_size) if len(perm[s : s + args.batch_size]) >= 2]
        ep_loss = 0.0
        n_steps = 0
        done_specs = 0
        nb = device.type == "cuda"
        t_ep = time.monotonic()

        def _prep_step(ix_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return ix_arr, sample_candidate_matrix(tr_data["mol_idx"][ix_arr], hardneg_map, train_pool, args.k_cands, rng)

        with ThreadPoolExecutor(max_workers=1) as pf_ex:
            fut = pf_ex.submit(_prep_step, batches[0]) if batches else None
            for b_idx in range(len(batches)):
                assert fut is not None
                ix, cand_mat = fut.result()
                fut = pf_ex.submit(_prep_step, batches[b_idx + 1]) if b_idx + 1 < len(batches) else None
                mb = mol_bank.fetch_batch(cand_mat, device)
                fwd_t = torch.from_numpy(tr_data["fwd_tgt"][ix]).to(device, non_blocking=nb)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=args.amp and nb):
                    out = model(
                        torch.from_numpy(tr_data["peaks"][ix]).to(device, non_blocking=nb),
                        torch.from_numpy(tr_data["lengths"][ix]).to(device, non_blocking=nb),
                        torch.from_numpy(tr_data["meta"][ix]).to(device, non_blocking=nb),
                        torch.from_numpy(tr_data["adduct"][ix]).to(device, non_blocking=nb),
                        torch.from_numpy(tr_data["instr"][ix]).to(device, non_blocking=nb),
                        mb["node_cats"], mb["node_cont"], mb["node_mask"],
                        mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
                        mb["fp_bits"], mb["comp_vec"], fwd_target=fwd_t, augment=True,
                    )
                    loss, parts = compute_loss(out, mb["comp_vec"][:, 0], fwd_t)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                ep_loss += float(loss.detach())
                n_steps += 1
                done_specs += len(ix)
                if n_steps % 400 == 0:
                    rate = done_specs / max(time.monotonic() - t_ep, 1e-3)
                    print(f"[Ep {ep}] step {n_steps}/{len(batches)} loss={ep_loss/n_steps:.4f} ({rate:.0f} spec/s)", flush=True)

        dev_metrics = evaluate_dev_mrr(model, dev_data, dev_eval_df, mol_bank, device)
        e180_metrics = evaluate_wave151_e180(model, eval_391_df, device)
        rec = {
            "epoch": ep, "train_loss": ep_loss / max(n_steps, 1),
            "epoch_sec": round(time.monotonic() - t_ep, 1),
            "dev_2k": dev_metrics, "wave151_e180": e180_metrics,
        }
        history.append(rec)
        print(f"[Epoch {ep} DONE] {json.dumps(rec)}", flush=True)

        raw = model.module if isinstance(model, nn.DataParallel) else model
        ckpt_obj = {
            "epoch": ep,
            "config": {"dropout": args.dropout, "seed": args.seed, "weight_decay": args.weight_decay},
            "model_state": raw.state_dict(),
            "dev_2k": dev_metrics,
            "wave151_e180": e180_metrics,
        }
        torch.save(ckpt_obj, args.save_dir / "last_ckpt.pt")
        if dev_metrics["mrr25"] > best_mrr:
            best_mrr = dev_metrics["mrr25"]
            torch.save(ckpt_obj, args.save_dir / "best_model.pt")
        (args.save_dir / "train_metrics.json").write_text(json.dumps({"best_dev_mrr25": best_mrr, "history": history, "elapsed_s": round(time.monotonic() - t_start, 1)}, indent=2))
        if time.monotonic() - t_start > 7.8 * 3600:
            print("[TimeGuard] Stopping cleanly before 9h Kaggle limit", flush=True)
            break


if __name__ == "__main__":
    main()
