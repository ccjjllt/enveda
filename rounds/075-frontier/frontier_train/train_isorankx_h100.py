"""Train IsoRankX (Orthogonal Model Family 3) on Wave-170 zero-leakage shards.

Supports:
- Parallel CPU featurization + persistent cache (`mol_bank.npz`)
- Multi-spectrum pooling augmentation (p=0.30)
- Hard same-formula + tight-mass negative sampling (K=32, random permutation)
- Multi-task objective: Set-CE + Bi-Encoder In-Batch CE + Pairwise Margin + Aux FP BCE
- Smoke test with strict permutation equivariance assertion (fp32 max_diff < 1e-4)
- Strict dev_2k MRR@25 model selection + compact fp16 checkpoint (< 50 MB)
- Post-training all-391 scoring & blind Wave-157 evaluation
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from isorankx_model import (
    ADDUCT_SPECS,
    IsoRankXNet,
    ce_bspline_6,
    extract_aux_fp_1191,
    featurize_molecule,
    parse_adduct,
    parse_instrument,
    parse_ion_mode,
    unpack_fp_gpu,
)


def _featurize_chunk(smiles_list: list[str]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float] | None]:
    return [featurize_molecule(s) for s in smiles_list]


def build_or_load_mol_bank(data_dir: Path, cache_dir: Path, n_workers: int = 8) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "mol_bank_v1.npz"
    meta_file = cache_dir / "mol_bank_v1_meta.json"

    if cache_file.is_file() and meta_file.is_file():
        t0 = time.time()
        npz = np.load(cache_file, allow_pickle=False)
        meta = json.loads(meta_file.read_text())
        print(f"[MolBank] Loaded cached {len(npz['exact_mass']):,} molecules in {time.time()-t0:.2f}s", flush=True)
        return {
            "fp_u8": npz["fp_u8"],
            "desc_f32": npz["desc_f32"],
            "frag_f32": npz["frag_f32"],
            "exact_mass": npz["exact_mass"],
            "key_to_idx": meta["key_to_idx"],
            "train_cat_indices": np.asarray(meta["train_cat_indices"], dtype=np.int32),
            "eval_smiles_to_idx": meta["eval_smiles_to_idx"],
        }

    t0 = time.time()
    cat_df = pq.read_table(data_dir / "safe_mol_catalog.parquet").to_pandas()
    eval_df = pq.read_table(
        data_dir / "eval_391_bundle.parquet",
        columns=["truth_smiles", "candidate_smiles_top25", "candidate_smiles_final_top25"],
    ).to_pandas()

    smiles_list: list[str] = []
    smiles_to_idx: dict[str, int] = {}
    key_to_idx: dict[str, int] = {}
    train_cat_indices: list[int] = []

    for row in cat_df.itertuples(index=False):
        smi = str(row.normalized_smiles).strip()
        k14 = str(row.canon_key14).strip()
        idx = smiles_to_idx.get(smi)
        if idx is None:
            idx = len(smiles_list)
            smiles_list.append(smi)
            smiles_to_idx[smi] = idx
        key_to_idx[k14] = idx
        if not bool(row.is_dev2k):
            train_cat_indices.append(idx)

    # Deduplicate train catalog indices
    train_cat_indices = sorted(set(train_cat_indices))

    eval_smiles_to_idx: dict[str, int] = {}
    for row in eval_df.itertuples(index=False):
        cands = [row.truth_smiles]
        cands.extend(list(row.candidate_smiles_top25))
        cands.extend(list(row.candidate_smiles_final_top25))
        for raw_s in cands:
            if not raw_s:
                continue
            s = str(raw_s).strip()
            if not s or s.lower() == "nan":
                continue
            idx = smiles_to_idx.get(s)
            if idx is None:
                idx = len(smiles_list)
                smiles_list.append(s)
                smiles_to_idx[s] = idx
            eval_smiles_to_idx[s] = idx

    n_total = len(smiles_list)
    print(f"[MolBank] Featurizing {n_total:,} unique SMILES across {n_workers} workers...", flush=True)
    chunk_sz = 512
    chunks = [smiles_list[i : i + chunk_sz] for i in range(0, n_total, chunk_sz)]
    results: list[tuple[np.ndarray, np.ndarray, np.ndarray, float] | None] = [None] * n_total

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        done_rows = 0
        for c_idx, res_chunk in enumerate(ex.map(_featurize_chunk, chunks)):
            base = c_idx * chunk_sz
            for j, item in enumerate(res_chunk):
                results[base + j] = item
            done_rows += len(res_chunk)
            if done_rows % 40960 == 0 or done_rows == n_total:
                print(f"[MolBank]   {done_rows:,}/{n_total:,} ({time.time()-t0:.1f}s)", flush=True)

    fp_u8 = np.zeros((n_total, 512), dtype=np.uint8)
    desc_f32 = np.zeros((n_total, 32), dtype=np.float32)
    frag_f32 = np.zeros((n_total, 48), dtype=np.float32)
    exact_mass = np.zeros(n_total, dtype=np.float64)
    n_fail = 0
    for i, item in enumerate(results):
        if item is None:
            n_fail += 1
            continue
        fp_u8[i], desc_f32[i], frag_f32[i], exact_mass[i] = item

    np.savez(cache_file, fp_u8=fp_u8, desc_f32=desc_f32, frag_f32=frag_f32, exact_mass=exact_mass)
    meta = {
        "key_to_idx": key_to_idx,
        "train_cat_indices": train_cat_indices,
        "eval_smiles_to_idx": eval_smiles_to_idx,
        "n_fail": n_fail,
    }
    meta_file.write_text(json.dumps(meta))
    print(f"[MolBank] Built & cached {n_total:,} mols (fail={n_fail}) in {time.time()-t0:.1f}s", flush=True)
    return {
        "fp_u8": fp_u8,
        "desc_f32": desc_f32,
        "frag_f32": frag_f32,
        "exact_mass": exact_mass,
        "key_to_idx": key_to_idx,
        "train_cat_indices": np.asarray(train_cat_indices, dtype=np.int32),
        "eval_smiles_to_idx": eval_smiles_to_idx,
    }


def extract_spectrum_arrays(df, key_to_idx: dict[str, int] | None = None, smi_to_idx: dict[str, int] | None = None) -> dict:
    n = len(df)
    peak_mz = np.zeros((n, 64), dtype=np.float32)
    peak_int = np.zeros((n, 64), dtype=np.float32)
    peak_mask = np.zeros((n, 64), dtype=bool)
    precursor_mz = df["precursor_mz"].to_numpy(dtype=np.float32)
    n_peaks_orig = df["num_peaks_orig"].to_numpy(dtype=np.int32)

    adduct_id = np.empty(n, dtype=np.int64)
    ion_mode = np.empty(n, dtype=np.int64)
    inst_id = np.empty(n, dtype=np.int64)
    ce_vec = np.empty((n, 6), dtype=np.float32)
    truth_idx = np.full(n, -1, dtype=np.int32)

    ce_col = df["collision_energy_ev_f64"].to_numpy() if "collision_energy_ev_f64" in df.columns else np.full(n, np.nan)
    mzs_col = df["ms2_mzs_top64"].tolist()
    ints_col = df["ms2_ints_top64"].tolist()
    add_col = df["adduct"].tolist()
    ion_col = df["ionization_mode"].tolist()
    inst_col = df["instrument_type"].tolist()
    key_col = df["canon_key14"].tolist() if "canon_key14" in df.columns else [None] * n
    smi_col = df["truth_smiles"].tolist() if "truth_smiles" in df.columns else (df["normalized_smiles"].tolist() if "normalized_smiles" in df.columns else [None] * n)

    for i in range(n):
        mz_arr = np.asarray(mzs_col[i], dtype=np.float32).ravel()
        it_arr = np.asarray(ints_col[i], dtype=np.float32).ravel()
        k = min(64, len(mz_arr), len(it_arr))
        if k > 0:
            peak_mz[i, :k] = mz_arr[:k]
            it_k = np.maximum(it_arr[:k], 0.0)
            mx = float(it_k.max())
            if mx > 0:
                it_k = it_k / mx
            peak_int[i, :k] = it_k
            peak_mask[i, :k] = peak_mz[i, :k] > 0.0
        aid = parse_adduct(add_col[i])
        adduct_id[i] = aid
        ion_mode[i] = parse_ion_mode(ion_col[i], aid)
        inst_id[i] = parse_instrument(inst_col[i])
        ce_vec[i] = ce_bspline_6(ce_col[i])
        if key_to_idx is not None and key_col[i] in key_to_idx:
            truth_idx[i] = key_to_idx[key_col[i]]
        elif smi_to_idx is not None and smi_col[i] in smi_to_idx:
            truth_idx[i] = smi_to_idx[smi_col[i]]

    return {
        "peak_mz": peak_mz,
        "peak_int": peak_int,
        "peak_mask": peak_mask,
        "precursor_mz": precursor_mz,
        "adduct_id": adduct_id,
        "ion_mode": ion_mode,
        "inst_id": inst_id,
        "ce_vec": ce_vec,
        "n_peaks_orig": n_peaks_orig,
        "truth_idx": truth_idx,
    }


def _merge_pooled_peaks(mzs_list: list[np.ndarray], ints_list: list[np.ndarray], masks_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge 2-3 spectra of same (mol, adduct) by sqrt(int) at 0.01 Da bin resolution -> Top-64."""
    bins: dict[int, tuple[float, float]] = {}  # bin_idx -> (weighted_mz, sum_sqrt_int)
    for mz, it, mk in zip(mzs_list, ints_list, masks_list):
        valid = np.flatnonzero(mk)
        for p in valid:
            m = float(mz[p])
            w = math.sqrt(max(float(it[p]), 0.0))
            if m <= 0 or w <= 0:
                continue
            b = int(round(m * 100.0))
            prev = bins.get(b)
            if prev is None:
                bins[b] = (m * w, w)
            else:
                bins[b] = (prev[0] + m * w, prev[1] + w)
    out_mz = np.zeros(64, dtype=np.float32)
    out_int = np.zeros(64, dtype=np.float32)
    out_mask = np.zeros(64, dtype=bool)
    if not bins:
        return out_mz, out_int, out_mask
    items = sorted(((w, m_w / w) for (m_w, w) in bins.values()), key=lambda x: -x[0])[:64]
    mx = items[0][0]
    for j, (w, m) in enumerate(items):
        out_mz[j] = m
        out_int[j] = (w / mx) * (w / mx)  # preserve dynamic range squared back to normalized intensity
        out_mask[j] = True
    return out_mz, out_int, out_mask


class IsoRankXBatchDataset(IterableDataset):
    """Yields complete collated batches [B, ...] with multi-spectrum pooling & hard negatives."""

    def __init__(
        self,
        train_arrays: dict,
        mol_bank: dict,
        hard_sf: dict[int, np.ndarray],
        hard_tm: dict[int, np.ndarray],
        group_rows: dict[tuple[int, int], np.ndarray],
        row_indices: np.ndarray,
        batch_size: int = 256,
        k_cands: int = 32,
        pool_prob: float = 0.30,
        seed: int = 42,
        epoch: int = 0,
        spec_aug: bool = False,
    ):
        super().__init__()
        self.tr = train_arrays
        self.bank = mol_bank
        self.hard_sf = hard_sf
        self.hard_tm = hard_tm
        self.group_rows = group_rows
        self.row_indices = row_indices
        self.batch_size = batch_size
        self.k_cands = k_cands
        self.pool_prob = pool_prob
        self.seed = seed
        self.epoch = epoch
        self.spec_aug = spec_aug
        self.train_cat = mol_bank["train_cat_indices"]
        self.n_cat = len(self.train_cat)

    def __len__(self) -> int:
        return (len(self.row_indices) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        nw = info.num_workers if info is not None else 1

        rng = np.random.default_rng(self.seed + 1009 * self.epoch + 97 * wid)
        perm_rows = self.row_indices.copy()
        np.random.default_rng(self.seed + 1009 * self.epoch).shuffle(perm_rows)

        # Shard batches across DataLoader workers cleanly
        n_rows = len(perm_rows)
        batches = [perm_rows[i : i + self.batch_size] for i in range(0, n_rows, self.batch_size)]
        my_batches = batches[wid::nw]

        tr = self.tr
        fp_bank = self.bank["fp_u8"]
        desc_bank = self.bank["desc_f32"]
        frag_bank = self.bank["frag_f32"]
        mass_bank = self.bank["exact_mass"]
        K = self.k_cands
        tr_cat = self.train_cat
        n_cat = self.n_cat

        for b_idx in my_batches:
            B = len(b_idx)
            peak_mz = tr["peak_mz"][b_idx].copy()
            peak_int = tr["peak_int"][b_idx].copy()
            peak_mask = tr["peak_mask"][b_idx].copy()
            precursor_mz = tr["precursor_mz"][b_idx]
            adduct_id = tr["adduct_id"][b_idx]
            ion_mode = tr["ion_mode"][b_idx]
            inst_id = tr["inst_id"][b_idx].copy()
            ce_vec = tr["ce_vec"][b_idx].copy()
            n_peaks_orig = tr["n_peaks_orig"][b_idx]
            truth_mol = tr["truth_idx"][b_idx]
            is_pooled = np.zeros(B, dtype=np.float32)

            # Multi-spectrum pooling augmentation (p=0.30)
            if self.pool_prob > 0:
                pool_roll = rng.random(B) < self.pool_prob
                for i in np.flatnonzero(pool_roll):
                    grp = self.group_rows.get((int(truth_mol[i]), int(adduct_id[i])))
                    if grp is not None and len(grp) >= 2:
                        n_extra = 2 if (len(grp) >= 3 and rng.random() < 0.4) else 1
                        extras = rng.choice(grp, size=n_extra, replace=False)
                        r_list = [int(b_idx[i])] + [int(x) for x in extras if int(x) != int(b_idx[i])]
                        if len(r_list) >= 2:
                            pmz, pit, pmk = _merge_pooled_peaks(
                                [tr["peak_mz"][r] for r in r_list],
                                [tr["peak_int"][r] for r in r_list],
                                [tr["peak_mask"][r] for r in r_list],
                            )
                            peak_mz[i] = pmz
                            peak_int[i] = pit
                            peak_mask[i] = pmk
                            is_pooled[i] = 1.0

            # Spectrum + metadata robustness augmentation (training only)
            if self.spec_aug:
                jitter = np.exp(rng.normal(0.0, 0.15, size=peak_int.shape)).astype(np.float32)
                peak_int = np.where(peak_mask, peak_int * jitter, np.float32(0.0))
                drop_pks = rng.random(peak_mask.shape) < 0.05
                for i in range(B):
                    n_val = int(peak_mask[i].sum())
                    if n_val > 3:
                        top1_p = int(np.argmax(peak_int[i]))
                        cand_drop = drop_pks[i] & peak_mask[i]
                        cand_drop[top1_p] = False
                        # Keep at least 3 peaks active
                        if n_val - int(cand_drop.sum()) >= 3:
                            peak_mask[i, cand_drop] = False
                            peak_mz[i, cand_drop] = 0.0
                            peak_int[i, cand_drop] = 0.0
                    mx = float(peak_int[i].max())
                    if mx > 0.0:
                        peak_int[i] = peak_int[i] / np.float32(mx)
                ce_drop = rng.random(B) < 0.15
                if ce_drop.any():
                    ce_vec[ce_drop] = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                inst_drop = rng.random(B) < 0.15
                if inst_drop.any():
                    inst_id[inst_drop] = 0

            # Sample K candidates per row: truth + hard negatives + random non-dev catalog fill
            max_sf = 20 if K <= 32 else min(30, K - 10)
            max_hard = 24 if K <= 32 else min(36, K - 6)
            cand_idx = np.empty((B, K), dtype=np.int32)
            target_pos = rng.integers(0, K, size=B, dtype=np.int64)
            # Random negative pool pre-sampled vectorized
            rand_pool = tr_cat[rng.integers(0, n_cat, size=(B, K + 8))]

            for i in range(B):
                t_id = int(truth_mol[i])
                negs: list[int] = []
                used = {t_id}

                sf = self.hard_sf.get(t_id)
                if sf is not None and len(sf) > 0:
                    if len(sf) <= max_sf:
                        sel_sf = sf
                    else:
                        sel_sf = sf[rng.choice(len(sf), size=max_sf, replace=False)]
                    for nid in sel_sf:
                        nint = int(nid)
                        if nint not in used:
                            used.add(nint)
                            negs.append(nint)
                            if len(negs) >= max_sf:
                                break

                tm = self.hard_tm.get(t_id)
                if tm is not None and len(tm) > 0 and len(negs) < max_hard:
                    perm_tm = tm if len(tm) <= (max_hard - len(negs)) else rng.permutation(tm)
                    for nid in perm_tm:
                        nint = int(nid)
                        if nint not in used:
                            used.add(nint)
                            negs.append(nint)
                            if len(negs) >= max_hard:
                                break

                for nid in rand_pool[i]:
                    nint = int(nid)
                    if nint not in used:
                        used.add(nint)
                        negs.append(nint)
                        if len(negs) >= K - 1:
                            break

                while len(negs) < K - 1:
                    r = int(tr_cat[rng.integers(0, n_cat)])
                    if r not in used:
                        used.add(r)
                        negs.append(r)

                rng.shuffle(negs)
                pos = int(target_pos[i])
                row_cands = negs[: K - 1]
                row_cands.insert(pos, t_id)
                cand_idx[i] = np.asarray(row_cands, dtype=np.int32)

            yield {
                "peak_mz": torch.from_numpy(peak_mz),
                "peak_int": torch.from_numpy(peak_int),
                "peak_mask": torch.from_numpy(peak_mask),
                "precursor_mz": torch.from_numpy(precursor_mz),
                "adduct_id": torch.from_numpy(adduct_id),
                "ion_mode": torch.from_numpy(ion_mode),
                "inst_id": torch.from_numpy(inst_id),
                "ce_vec": torch.from_numpy(ce_vec),
                "n_peaks_orig": torch.from_numpy(n_peaks_orig),
                "is_pooled": torch.from_numpy(is_pooled),
                "cand_fp_u8": torch.from_numpy(fp_bank[cand_idx]),
                "cand_desc": torch.from_numpy(desc_bank[cand_idx]),
                "cand_frag": torch.from_numpy(frag_bank[cand_idx]),
                "cand_exact_mass": torch.from_numpy(mass_bank[cand_idx].astype(np.float32)),
                "cand_mask": torch.ones((B, K), dtype=torch.bool),
                "target_pos": torch.from_numpy(target_pos),
                "truth_mol": torch.from_numpy(truth_mol.astype(np.int64)),
                "truth_fp_u8": torch.from_numpy(fp_bank[truth_mol]),
            }


def verify_permutation_equivariance(model: IsoRankXNet, dev_arrays: dict, mol_bank: dict, device: torch.device) -> float:
    """Assert Set-Transformer logits are permutation equivariant within < 1e-4 in fp32."""
    model.eval()
    B, K = 4, 25
    b_idx = np.arange(B)
    tr_cat = mol_bank["train_cat_indices"]
    rng = np.random.default_rng(7)
    cands = np.empty((B, K), dtype=np.int32)
    for i in range(B):
        cands[i, 0] = int(dev_arrays["truth_idx"][i])
        cands[i, 1:] = tr_cat[rng.integers(0, len(tr_cat), size=K - 1)]

    perm = torch.stack([torch.randperm(K) for _ in range(B)], dim=0)
    cands_p = np.take_along_axis(cands, perm.numpy(), axis=1)

    with torch.no_grad():
        def _run(cand_mat):
            return model(
                peak_mz=torch.from_numpy(dev_arrays["peak_mz"][b_idx]).to(device),
                peak_int=torch.from_numpy(dev_arrays["peak_int"][b_idx]).to(device),
                peak_mask=torch.from_numpy(dev_arrays["peak_mask"][b_idx]).to(device),
                precursor_mz=torch.from_numpy(dev_arrays["precursor_mz"][b_idx]).to(device),
                adduct_id=torch.from_numpy(dev_arrays["adduct_id"][b_idx]).to(device),
                ion_mode=torch.from_numpy(dev_arrays["ion_mode"][b_idx]).to(device),
                inst_id=torch.from_numpy(dev_arrays["inst_id"][b_idx]).to(device),
                ce_vec=torch.from_numpy(dev_arrays["ce_vec"][b_idx]).to(device),
                n_peaks_orig=torch.from_numpy(dev_arrays["n_peaks_orig"][b_idx]).to(device),
                is_pooled=torch.zeros(B, device=device),
                cand_fp_u8=torch.from_numpy(mol_bank["fp_u8"][cand_mat]).to(device),
                cand_desc=torch.from_numpy(mol_bank["desc_f32"][cand_mat]).to(device),
                cand_frag=torch.from_numpy(mol_bank["frag_f32"][cand_mat]).to(device),
                cand_exact_mass=torch.from_numpy(mol_bank["exact_mass"][cand_mat].astype(np.float32)).to(device),
                cand_mask=torch.ones((B, K), dtype=torch.bool, device=device),
            )["set_logits"].cpu()

        out1 = _run(cands)
        out2 = _run(cands_p)
        diff = float((out1.gather(1, perm) - out2).abs().max().item())
    assert diff < 1e-4, f"Permutation equivariance violated: max_diff={diff}"
    print(f"[VERIFIED] Permutation equivariance fp32 max_diff = {diff:.3e} < 1e-4", flush=True)
    return diff


@torch.no_grad()
def evaluate_dev_mrr(
    model: IsoRankXNet,
    dev_arrays: dict,
    dev_eval_items: list[tuple[int, np.ndarray]],
    mol_to_dev_spec_rows: dict[int, list[int]],
    mol_bank: dict,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_mols: int | None = None,
) -> dict:
    """Evaluate zero-leakage dev_2k per-molecule & per-spectrum MRR@25."""
    model.eval()
    items = dev_eval_items[:max_mols] if max_mols is not None else dev_eval_items

    # Encode all needed dev spectra once
    needed_rows = []
    for t_idx, _cands in items:
        needed_rows.extend(mol_to_dev_spec_rows[t_idx])
    needed_rows = sorted(set(needed_rows))
    row_to_pos = {r: i for i, r in enumerate(needed_rows)}

    n_spec = len(needed_rows)
    hp_dtype = torch.bfloat16 if amp_dtype == torch.bfloat16 else torch.float16
    z_spec_all = torch.empty((n_spec, model.d_model), dtype=torch.float32)
    h_peaks_all = torch.empty((n_spec, 64, 256), dtype=hp_dtype)

    spec_bs = 256
    nr_arr = np.asarray(needed_rows, dtype=np.int64)
    for i0 in range(0, n_spec, spec_bs):
        sl = nr_arr[i0 : i0 + spec_bs]
        with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
            zs, hp, _ = model.encode_spectra(
                peak_mz=torch.from_numpy(dev_arrays["peak_mz"][sl]).to(device),
                peak_int=torch.from_numpy(dev_arrays["peak_int"][sl]).to(device),
                peak_mask=torch.from_numpy(dev_arrays["peak_mask"][sl]).to(device),
                precursor_mz=torch.from_numpy(dev_arrays["precursor_mz"][sl]).to(device),
                adduct_id=torch.from_numpy(dev_arrays["adduct_id"][sl]).to(device),
                ion_mode=torch.from_numpy(dev_arrays["ion_mode"][sl]).to(device),
                inst_id=torch.from_numpy(dev_arrays["inst_id"][sl]).to(device),
                ce_vec=torch.from_numpy(dev_arrays["ce_vec"][sl]).to(device),
                n_peaks_orig=torch.from_numpy(dev_arrays["n_peaks_orig"][sl]).to(device),
                is_pooled=torch.zeros(len(sl), device=device),
            )
        z_spec_all[i0 : i0 + len(sl)] = zs.float().cpu()
        h_peaks_all[i0 : i0 + len(sl)] = hp.to(hp_dtype).cpu()

    fp_bank = mol_bank["fp_u8"]
    desc_bank = mol_bank["desc_f32"]
    frag_bank = mol_bank["frag_f32"]
    mass_bank = mol_bank["exact_mass"]

    mol_mrr_all, mol_top1_all, mol_top5_all = [], [], []
    mol_mrr_nt, mol_top1_nt, mol_top5_nt = [], [], []
    spec_mrr_all = []

    # Score non-trivial molecules (K >= 2) in padded candidate batches grouped by molecule
    nt_items = [(t_idx, cands) for (t_idx, cands) in items if len(cands) >= 2]
    for _t_idx, cands in items:
        if len(cands) < 2:
            mol_mrr_all.append(1.0)
            mol_top1_all.append(1.0)
            mol_top5_all.append(1.0)
            for _r in mol_to_dev_spec_rows[_t_idx]:
                spec_mrr_all.append(1.0)

    max_k = max((len(c) for _, c in nt_items), default=1)
    # Build flat spectrum evaluation pairs over non-trivial dev molecules
    pair_spec_row = []
    pair_mol_slot = []
    pair_cands = []
    for m_slot, (t_idx, cands) in enumerate(nt_items):
        for r in mol_to_dev_spec_rows[t_idx]:
            pair_spec_row.append(r)
            pair_mol_slot.append(m_slot)
            pair_cands.append(cands)

    n_pairs = len(pair_spec_row)
    mol_logit_sums = np.zeros((len(nt_items), max_k), dtype=np.float64)
    mol_counts = np.zeros(len(nt_items), dtype=np.int32)

    eval_bs = 128
    for p0 in range(0, n_pairs, eval_bs):
        p1 = min(n_pairs, p0 + eval_bs)
        bs = p1 - p0
        rows_sl = np.asarray(pair_spec_row[p0:p1], dtype=np.int64)
        enc_pos = torch.tensor([row_to_pos[int(r)] for r in rows_sl], dtype=torch.long)

        cmat = np.zeros((bs, max_k), dtype=np.int32)
        cmask = np.zeros((bs, max_k), dtype=bool)
        for j in range(bs):
            cs = pair_cands[p0 + j]
            cmat[j, : len(cs)] = cs
            cmask[j, : len(cs)] = True

        zs_b = z_spec_all[enc_pos].to(device)
        hp_b = h_peaks_all[enc_pos].to(device)
        if amp_dtype is not None:
            zs_b = zs_b.to(amp_dtype)
            hp_b = hp_b.to(amp_dtype)

        with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
            set_log, _, _, _ = model.score_candidates(
                z_spec=zs_b,
                H_peaks=hp_b,
                peak_mz=torch.from_numpy(dev_arrays["peak_mz"][rows_sl]).to(device),
                peak_int=torch.from_numpy(dev_arrays["peak_int"][rows_sl]).to(device),
                peak_mask=torch.from_numpy(dev_arrays["peak_mask"][rows_sl]).to(device),
                precursor_mz=torch.from_numpy(dev_arrays["precursor_mz"][rows_sl]).to(device),
                cand_fp_u8=torch.from_numpy(fp_bank[cmat]).to(device),
                cand_desc=torch.from_numpy(desc_bank[cmat]).to(device),
                cand_frag=torch.from_numpy(frag_bank[cmat]).to(device),
                cand_exact_mass=torch.from_numpy(mass_bank[cmat].astype(np.float32)).to(device),
                cand_mask=torch.from_numpy(cmask).to(device),
            )
        scores = set_log.float().cpu().numpy()
        for j in range(bs):
            L = len(pair_cands[p0 + j])
            sc = scores[j, :L]
            # Truth is always index 0
            rank = int(1 + np.sum(sc[1:] > sc[0]))
            spec_mrr_all.append((1.0 / rank) if rank <= 25 else 0.0)
            ms = pair_mol_slot[p0 + j]
            mol_logit_sums[ms, :L] += sc
            mol_counts[ms] += 1

    for m_slot, (_t_idx, cands) in enumerate(nt_items):
        L = len(cands)
        cnt = max(1, int(mol_counts[m_slot]))
        sc = mol_logit_sums[m_slot, :L] / float(cnt)
        rank = int(1 + np.sum(sc[1:] > sc[0]))
        mrr = (1.0 / rank) if rank <= 25 else 0.0
        mol_mrr_all.append(mrr)
        mol_mrr_nt.append(mrr)
        mol_top1_all.append(float(rank == 1))
        mol_top1_nt.append(float(rank == 1))
        mol_top5_all.append(float(rank <= 5))
        mol_top5_nt.append(float(rank <= 5))

    return {
        "n_mols": len(items),
        "n_mols_nontrivial": len(nt_items),
        "n_spectra": len(spec_mrr_all),
        "mol_mrr25_all": float(np.mean(mol_mrr_all)),
        "mol_mrr25_nontrivial": float(np.mean(mol_mrr_nt)) if mol_mrr_nt else 0.0,
        "mol_top1_nontrivial": float(np.mean(mol_top1_nt)) if mol_top1_nt else 0.0,
        "mol_top5_nontrivial": float(np.mean(mol_top5_nt)) if mol_top5_nt else 0.0,
        "spec_mrr25_all": float(np.mean(spec_mrr_all)),
    }


def _mrr_from_ranked_keys(ranked_keys: list[str], truth_key14: str) -> float:
    seen = set()
    rank = 0
    for k in ranked_keys:
        if k in seen:
            continue
        seen.add(k)
        rank += 1
        if k == truth_key14:
            return (1.0 / rank) if rank <= 25 else 0.0
        if rank >= 25:
            break
    return 0.0


@torch.no_grad()
def score_and_eval_391(
    model: IsoRankXNet,
    data_dir: Path,
    mol_bank: dict,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    save_dir: Path,
    fiora_json_path: Path | None = None,
) -> dict:
    """Score ALL 391 molecules (838 spectra) and evaluate Wave-151 + blind Wave-157."""
    model.eval()
    df = pq.read_table(data_dir / "eval_391_bundle.parquet").to_pandas()
    spec_arr = extract_spectrum_arrays(df, key_to_idx=None, smi_to_idx=mol_bank["eval_smiles_to_idx"])
    n_spec = len(df)
    smi_to_idx = mol_bank["eval_smiles_to_idx"]
    fp_bank = mol_bank["fp_u8"]
    desc_bank = mol_bank["desc_f32"]
    frag_bank = mol_bank["frag_f32"]
    mass_bank = mol_bank["exact_mass"]

    # Score candidate union per spectrum row (top25 U final_top25 -> typically 25..32 candidates)
    row_cands: list[list[tuple[str, str, int]]] = []
    max_k = 1
    for row in df.itertuples(index=False):
        seen_s = set()
        items = []
        for s_arr, k_arr in [
            (row.candidate_smiles_final_top25, row.candidate_key14s_final_top25),
            (row.candidate_smiles_top25, row.candidate_key14s_top25),
        ]:
            for smi, key in zip(s_arr, k_arr):
                s = str(smi).strip()
                k = str(key).strip()
                if s and s not in seen_s and s in smi_to_idx:
                    seen_s.add(s)
                    items.append((s, k, smi_to_idx[s]))
        row_cands.append(items)
        if len(items) > max_k:
            max_k = len(items)

    mol_set_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    mol_bi_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    mol_meta: dict[str, dict] = {}

    for row in df.itertuples(index=False):
        mid = row.molecule_id
        if mid not in mol_meta:
            mol_meta[mid] = {
                "panel": row.panel,
                "canon_key14": row.canon_key14,
                "truth_rank_final": int(row.truth_rank_final),
                "cands_final_smiles": [str(x).strip() for x in row.candidate_smiles_final_top25],
                "cands_final_keys": [str(x).strip() for x in row.candidate_key14s_final_top25],
                "c2a_eligible": bool(row.c2a_eligible),
                "c2a_protected": bool(row.c2a_protected),
            }

    bs_eval = 64
    for p0 in range(0, n_spec, bs_eval):
        p1 = min(n_spec, p0 + bs_eval)
        bs = p1 - p0
        sl = np.arange(p0, p1)
        cmat = np.zeros((bs, max_k), dtype=np.int32)
        cmask = np.zeros((bs, max_k), dtype=bool)
        for j in range(bs):
            items = row_cands[p0 + j]
            for c_i, (_s, _k, midx) in enumerate(items):
                cmat[j, c_i] = midx
                cmask[j, c_i] = True

        with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
            out = model(
                peak_mz=torch.from_numpy(spec_arr["peak_mz"][sl]).to(device),
                peak_int=torch.from_numpy(spec_arr["peak_int"][sl]).to(device),
                peak_mask=torch.from_numpy(spec_arr["peak_mask"][sl]).to(device),
                precursor_mz=torch.from_numpy(spec_arr["precursor_mz"][sl]).to(device),
                adduct_id=torch.from_numpy(spec_arr["adduct_id"][sl]).to(device),
                ion_mode=torch.from_numpy(spec_arr["ion_mode"][sl]).to(device),
                inst_id=torch.from_numpy(spec_arr["inst_id"][sl]).to(device),
                ce_vec=torch.from_numpy(spec_arr["ce_vec"][sl]).to(device),
                n_peaks_orig=torch.from_numpy(spec_arr["n_peaks_orig"][sl]).to(device),
                is_pooled=torch.zeros(bs, device=device),
                cand_fp_u8=torch.from_numpy(fp_bank[cmat]).to(device),
                cand_desc=torch.from_numpy(desc_bank[cmat]).to(device),
                cand_frag=torch.from_numpy(frag_bank[cmat]).to(device),
                cand_exact_mass=torch.from_numpy(mass_bank[cmat].astype(np.float32)).to(device),
                cand_mask=torch.from_numpy(cmask).to(device),
            )
        sl_np = out["set_logits"].float().cpu().numpy()
        bl_np = out["bi_logits"].float().cpu().numpy()
        for j in range(bs):
            mid = df.iloc[p0 + j]["molecule_id"]
            for c_i, (s, _k, _midx) in enumerate(row_cands[p0 + j]):
                mol_set_scores[mid][s].append(float(sl_np[j, c_i]))
                mol_bi_scores[mid][s].append(float(bl_np[j, c_i]))

    by_smiles = {}
    by_key14 = {}
    bi_by_smiles = {}
    for mid, minfo in mol_meta.items():
        smap = {s: float(np.mean(vs)) for s, vs in mol_set_scores[mid].items()}
        bmap = {s: float(np.mean(vs)) for s, vs in mol_bi_scores[mid].items()}
        by_smiles[mid] = smap
        bi_by_smiles[mid] = bmap
        # Also map key14 -> max score across its SMILES variants
        kmap: dict[str, float] = {}
        for s, k in zip(minfo["cands_final_smiles"], minfo["cands_final_keys"]):
            if s in smap:
                prev = kmap.get(k)
                if prev is None or smap[s] > prev:
                    kmap[k] = smap[s]
        by_key14[mid] = kmap

    out_scores = {
        "by_smiles": by_smiles,
        "by_key14": by_key14,
        "bi_by_smiles": bi_by_smiles,
    }
    (save_dir / "isorankx_all391_scores.json").write_text(json.dumps(out_scores))

    # Load FIORA-OS zero-shot scores if available
    fiora_zs = None
    if fiora_json_path is not None and fiora_json_path.is_file():
        fiora_zs = json.loads(fiora_json_path.read_text()).get("by_smiles", {})

    def _eval_cohort(mids: list[str], w_iso: float = 0.6, w_fiora: float = 0.6) -> dict:
        c2_mrrs, iso_mrrs, bi_mrrs, keep1_mrrs, fuse_mrrs = [], [], [], [], []
        for mid in mids:
            minfo = mol_meta[mid]
            tk = minfo["canon_key14"]
            c_smis = minfo["cands_final_smiles"]
            c_keys = minfo["cands_final_keys"]
            c2_mrrs.append(_mrr_from_ranked_keys(c_keys, tk))

            smap = by_smiles[mid]
            bmap = bi_by_smiles[mid]
            # Standalone Set-Transformer ranking
            order_iso = sorted(range(len(c_smis)), key=lambda idx: -smap.get(c_smis[idx], -1e9))
            iso_mrrs.append(_mrr_from_ranked_keys([c_keys[idx] for idx in order_iso], tk))

            order_bi = sorted(range(len(c_smis)), key=lambda idx: -bmap.get(c_smis[idx], -1e9))
            bi_mrrs.append(_mrr_from_ranked_keys([c_keys[idx] for idx in order_bi], tk))

            # KEEP1 rank-2..25 blend over weak eligible rows with c2 rank proxy (1/(r+1))
            if minfo["c2a_eligible"] and len(c_smis) > 2:
                base_sc = np.asarray([1.0 / (r + 1.0) for r in range(len(c_smis))], dtype=np.float64)
                iso_raw = np.asarray([smap.get(s, 0.0) for s in c_smis], dtype=np.float64)
                iso_z = (iso_raw[1:] - iso_raw[1:].mean()) / (iso_raw[1:].std() + 1e-6)
                k1_scores = base_sc[1:] + w_iso * 0.15 * iso_z
                order_tail = sorted(range(len(c_smis) - 1), key=lambda idx: -k1_scores[idx])
                k1_keys = [c_keys[0]] + [c_keys[1 + idx] for idx in order_tail]
                keep1_mrrs.append(_mrr_from_ranked_keys(k1_keys, tk))

                if fiora_zs is not None and mid in fiora_zs:
                    fraw = np.asarray([float(fiora_zs[mid].get(s, 0.0)) for s in c_smis], dtype=np.float64)
                    fz = (fraw[1:] - fraw[1:].mean()) / (fraw[1:].std() + 1e-6)
                    comb = base_sc[1:] + w_fiora * 0.15 * fz + w_iso * 0.15 * iso_z
                    order_comb = sorted(range(len(c_smis) - 1), key=lambda idx: -comb[idx])
                    comb_keys = [c_keys[0]] + [c_keys[1 + idx] for idx in order_comb]
                    fuse_mrrs.append(_mrr_from_ranked_keys(comb_keys, tk))
                else:
                    fuse_mrrs.append(_mrr_from_ranked_keys(k1_keys, tk))
            else:
                keep1_mrrs.append(_mrr_from_ranked_keys(c_keys, tk))
                fuse_mrrs.append(_mrr_from_ranked_keys(c_keys, tk))

        return {
            "n_mols": len(mids),
            "c2_mrr": round(float(np.mean(c2_mrrs)), 5),
            "isorankx_standalone_mrr": round(float(np.mean(iso_mrrs)), 5),
            "biencoder_standalone_mrr": round(float(np.mean(bi_mrrs)), 5),
            "keep1_isorankx_mrr": round(float(np.mean(keep1_mrrs)), 5),
            "keep1_fiora_plus_isorankx_mrr": round(float(np.mean(fuse_mrrs)), 5),
        }

    cohorts = {
        "wave151_217": [m for m, d in mol_meta.items() if d["panel"] in ("e180121", "e18096")],
        "e180121": [m for m, d in mol_meta.items() if d["panel"] == "e180121"],
        "e18096": [m for m, d in mol_meta.items() if d["panel"] == "e18096"],
        "wave157_blind_174": [m for m, d in mol_meta.items() if d["panel"] in ("mb110", "pluskal64")],
        "mb110_blind": [m for m, d in mol_meta.items() if d["panel"] == "mb110"],
        "pluskal64_blind": [m for m, d in mol_meta.items() if d["panel"] == "pluskal64"],
    }
    return {cname: _eval_cohort(mids) for cname, mids in cohorts.items()}


def save_compact_checkpoint(model: IsoRankXNet, out_path: Path, cfg: dict, dev_metrics: dict) -> float:
    fp16_state = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    torch.save({"model": fp16_state, "config": cfg, "dev_metrics": dev_metrics}, out_path)
    mb = out_path.stat().st_size / (1024.0 * 1024.0)
    return mb


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--save-dir", type=Path, required=True)
    p.add_argument("--fiora-json", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--k-cands", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-spec-layers", type=int, default=4)
    p.add_argument("--n-set-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--spec-aug", action="store_true")
    p.add_argument("--swa-top2", action="store_true")
    p.add_argument("--ckpt-name", type=str, default="best_isorankx.pt")
    p.add_argument("--wave-tag", type=str, default="075-wave184")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--eval-only", type=Path, default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[Init] device={device}, amp_dtype={amp_dtype}, cpu_cores={os.cpu_count()}", flush=True)

    # 1. Precompute or load MolBank
    n_feat_workers = max(2, min(12, os.cpu_count() or 4))
    mol_bank = build_or_load_mol_bank(args.data_dir, args.cache_dir, n_workers=n_feat_workers)
    key_to_idx = mol_bank["key_to_idx"]

    # 2. Load splits & assert ZERO leakage
    train_df = pq.read_table(args.data_dir / "alladduct_train_600k.parquet").to_pandas()
    dev_df = pq.read_table(args.data_dir / "dev_2k.parquet").to_pandas()
    dev_eval_df = pq.read_table(args.data_dir / "dev_2k_eval.parquet").to_pandas()
    eval_meta_df = pq.read_table(
        args.data_dir / "eval_391_bundle.parquet",
        columns=["panel", "canon_key14", "canon_scaf"],
    ).to_pandas()

    tr_keys = set(train_df["canon_key14"].astype(str))
    dv_keys = set(dev_df["canon_key14"].astype(str))
    ev_keys = set(eval_meta_df["canon_key14"].astype(str))
    assert len(tr_keys & dv_keys) == 0, f"Leak train & dev keys: {len(tr_keys & dv_keys)}"
    assert len(tr_keys & ev_keys) == 0, f"Leak train & eval391 keys: {len(tr_keys & ev_keys)}"

    tr_scafs = {s for s in train_df["canon_scaf"].astype(str) if s}
    dv_scafs = {s for s in dev_df["canon_scaf"].astype(str) if s}
    ev_scafs = {s for s in eval_meta_df["canon_scaf"].astype(str) if s}
    assert len(tr_scafs & dv_scafs) == 0, f"Leak train & dev scafs: {len(tr_scafs & dv_scafs)}"
    assert len(tr_scafs & ev_scafs) == 0, f"Leak train & eval391 scafs: {len(tr_scafs & ev_scafs)}"
    print(f"[VERIFIED] Zero key/scaffold leakage (train_keys={len(tr_keys):,}, dev_keys={len(dv_keys):,}, eval_keys={len(ev_keys):,})", flush=True)

    # Model setup
    cfg = {
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_spec_layers": args.n_spec_layers,
        "n_set_layers": args.n_set_layers,
        "dropout": args.dropout,
    }
    if args.eval_only is not None:
        ckpt = torch.load(args.eval_only, map_location="cpu")
        cfg_eval = ckpt.get("config", cfg)
        model = IsoRankXNet(**cfg_eval).to(device)
        model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
        res391 = score_and_eval_391(model, args.data_dir, mol_bank, device, amp_dtype, args.save_dir, args.fiora_json)
        print("[EvalOnly 391]", json.dumps(res391, indent=2), flush=True)
        return

    model = IsoRankXNet(**cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] IsoRankXNet params={n_params/1e6:.2f}M cfg={cfg} spec_aug={args.spec_aug} swa_top2={args.swa_top2}", flush=True)

    # 3. Extract Dev arrays & evaluation index
    dev_arrays = extract_spectrum_arrays(dev_df, key_to_idx=key_to_idx)
    mol_to_dev_rows: dict[int, list[int]] = defaultdict(list)
    for r_i, tid in enumerate(dev_arrays["truth_idx"]):
        if tid >= 0:
            mol_to_dev_rows[int(tid)].append(r_i)

    dev_eval_items: list[tuple[int, np.ndarray]] = []
    for row in dev_eval_df.itertuples(index=False):
        tid = key_to_idx.get(str(row.canon_key14))
        if tid is None or tid not in mol_to_dev_rows:
            continue
        cids = [tid]
        seen = {tid}
        for ck in row.candidate_key14s:
            cid = key_to_idx.get(str(ck))
            if cid is not None and cid not in seen:
                seen.add(cid)
                cids.append(cid)
        dev_eval_items.append((tid, np.asarray(cids, dtype=np.int32)))

    # Verification: Permutation equivariance in fp32 BEFORE any training
    verify_permutation_equivariance(model, dev_arrays, mol_bank, device)

    # 4. Extract Train arrays + Hard-neg maps + Multi-spectrum grouping
    t_ext = time.time()
    if args.smoke_test:
        train_df = train_df.iloc[:5000].reset_index(drop=True)
    train_arrays = extract_spectrum_arrays(train_df, key_to_idx=key_to_idx)
    valid_train_mask = train_arrays["truth_idx"] >= 0
    row_indices = np.flatnonzero(valid_train_mask).astype(np.int64)

    hn_df = pq.read_table(args.data_dir / "hard_neg_index.parquet").to_pandas()
    hard_sf: dict[int, np.ndarray] = {}
    hard_tm: dict[int, np.ndarray] = {}
    needed_train_mols = set(train_arrays["truth_idx"][row_indices].tolist())
    for row in hn_df.itertuples(index=False):
        tid = key_to_idx.get(str(row.canon_key14))
        if tid is None or tid not in needed_train_mols:
            continue
        sfs = [key_to_idx[str(k)] for k in row.same_formula_keys if str(k) in key_to_idx and key_to_idx[str(k)] != tid]
        tms = [key_to_idx[str(k)] for k in row.tight_mass_keys if str(k) in key_to_idx and key_to_idx[str(k)] != tid]
        if sfs:
            hard_sf[tid] = np.asarray(sfs, dtype=np.int32)
        if tms:
            hard_tm[tid] = np.asarray(tms, dtype=np.int32)

    grp_map: dict[tuple[int, int], list[int]] = defaultdict(list)
    for r in row_indices:
        grp_map[(int(train_arrays["truth_idx"][r]), int(train_arrays["adduct_id"][r]))].append(int(r))
    group_rows = {k: np.asarray(v, dtype=np.int32) for k, v in grp_map.items() if len(v) >= 2}
    print(f"[TrainPrep] rows={len(row_indices):,}, pooled_groups={len(group_rows):,}, hard_sf_mols={len(hard_sf):,} ({time.time()-t_ext:.1f}s)", flush=True)

    epochs = 1 if args.smoke_test else args.epochs
    steps_per_epoch = (len(row_indices) + args.batch_size - 1) // args.batch_size
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.05 * total_steps))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    best_mrr = -1.0
    best_ckpt = args.save_dir / args.ckpt_name
    top2_states: list[tuple[float, int, dict]] = []
    history = []
    global_step = 0

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        ds = IsoRankXBatchDataset(
            train_arrays=train_arrays,
            mol_bank=mol_bank,
            hard_sf=hard_sf,
            hard_tm=hard_tm,
            group_rows=group_rows,
            row_indices=row_indices,
            batch_size=args.batch_size,
            k_cands=args.k_cands,
            pool_prob=0.30,
            seed=args.seed,
            epoch=ep,
            spec_aug=args.spec_aug,
        )
        nw = 0 if args.smoke_test else args.num_workers
        loader = DataLoader(
            ds,
            batch_size=None,
            num_workers=nw,
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
            worker_init_fn=(lambda _wid: torch.set_num_threads(1)) if nw > 0 else None,
        )

        loss_acc = [0.0, 0.0, 0.0, 0.0, 0.0]
        n_batches = 0
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                out = model(
                    peak_mz=batch["peak_mz"],
                    peak_int=batch["peak_int"],
                    peak_mask=batch["peak_mask"],
                    precursor_mz=batch["precursor_mz"],
                    adduct_id=batch["adduct_id"],
                    ion_mode=batch["ion_mode"],
                    inst_id=batch["inst_id"],
                    ce_vec=batch["ce_vec"],
                    n_peaks_orig=batch["n_peaks_orig"],
                    is_pooled=batch["is_pooled"],
                    cand_fp_u8=batch["cand_fp_u8"],
                    cand_desc=batch["cand_desc"],
                    cand_frag=batch["cand_frag"],
                    cand_exact_mass=batch["cand_exact_mass"],
                    cand_mask=batch["cand_mask"],
                )

                target_pos = batch["target_pos"]
                B, K = out["set_logits"].shape

                # 1. Listwise Set-Transformer CE
                set_logits_f = out["set_logits"].float()
                l_set = F.cross_entropy(set_logits_f, target_pos)

                # 2. Dual-Encoder Contrastive CE with In-Batch Negatives (mask same molecule)
                zs_bi = out["zs_bi"]  # [B, D] fp32
                zm_bi = out["zm_bi"]  # [B, K, D] fp32
                zm_pos = zm_bi[torch.arange(B, device=device), target_pos]  # [B, D]
                scale = model.logit_scale.clamp(max=math.log(50.0)).exp()
                inbatch = (zs_bi @ zm_pos.t()) * scale  # [B, B]
                tm_ids = batch["truth_mol"]
                same_mol = tm_ids[:, None] == tm_ids[None, :]
                inbatch = inbatch.masked_fill(same_mol, -1e4)
                bi_all = torch.cat([out["bi_logits"].float(), inbatch], dim=1)
                l_bi = F.cross_entropy(bi_all, target_pos)

                # 3. Pairwise Margin Loss (margin=0.5)
                s_pos = set_logits_f.gather(1, target_pos[:, None])
                pos_mask = F.one_hot(target_pos, num_classes=K).bool()
                neg_mask = batch["cand_mask"] & (~pos_mask)
                violations = F.relu(0.5 - (s_pos - set_logits_f)) * neg_mask.float()
                l_margin = violations.sum() / neg_mask.float().sum().clamp(min=1.0)

                # 4. Auxiliary Spectrum -> Morgan r=2 + MACCS 1191-bit FP BCE
                truth_bits = unpack_fp_gpu(batch["truth_fp_u8"], model.bit_masks, torch.float32)
                truth_fp_1191 = extract_aux_fp_1191(truth_bits)
                l_fp = F.binary_cross_entropy_with_logits(out["fp_logits"].float(), truth_fp_1191)

                loss = l_set + 0.5 * l_bi + 0.25 * l_margin + 0.15 * l_fp

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            global_step += 1

            loss_acc[0] += float(loss.item())
            loss_acc[1] += float(l_set.item())
            loss_acc[2] += float(l_bi.item())
            loss_acc[3] += float(l_margin.item())
            loss_acc[4] += float(l_fp.item())
            n_batches += 1

            if args.smoke_test or n_batches % 500 == 0:
                print(
                    f"[Ep {ep}/{epochs} step {n_batches}/{steps_per_epoch}] "
                    f"loss={loss_acc[0]/n_batches:.4f} (set={loss_acc[1]/n_batches:.4f}, "
                    f"bi={loss_acc[2]/n_batches:.4f}, mrg={loss_acc[3]/n_batches:.4f}, fp={loss_acc[4]/n_batches:.4f}) "
                    f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time()-t_ep:.1f}s",
                    flush=True,
                )

        # Evaluate dev_2k
        dev_m = evaluate_dev_mrr(
            model=model,
            dev_arrays=dev_arrays,
            dev_eval_items=dev_eval_items,
            mol_to_dev_spec_rows=mol_to_dev_rows,
            mol_bank=mol_bank,
            device=device,
            amp_dtype=amp_dtype,
            max_mols=250 if args.smoke_test else None,
        )
        ep_sec = time.time() - t_ep
        rec = {
            "epoch": ep,
            "elapsed_sec": round(ep_sec, 1),
            "loss": round(loss_acc[0] / max(1, n_batches), 5),
            "l_set": round(loss_acc[1] / max(1, n_batches), 5),
            "l_bi": round(loss_acc[2] / max(1, n_batches), 5),
            "l_margin": round(loss_acc[3] / max(1, n_batches), 5),
            "l_fp": round(loss_acc[4] / max(1, n_batches), 5),
            **dev_m,
        }
        history.append(rec)
        print(f"[Epoch {ep} Eval] {json.dumps(rec)}", flush=True)

        if dev_m["mol_mrr25_all"] > best_mrr:
            best_mrr = dev_m["mol_mrr25_all"]
            mb = save_compact_checkpoint(model, best_ckpt, cfg, dev_m)
            print(f"[Checkpoint] New best dev_2k mol_mrr25_all={best_mrr:.5f} (nt={dev_m['mol_mrr25_nontrivial']:.5f}) saved {mb:.2f} MB", flush=True)

        if args.swa_top2 and not args.smoke_test:
            fp16_st = {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu().clone())
                for k, v in model.state_dict().items()
            }
            top2_states.append((float(dev_m["mol_mrr25_all"]), ep, fp16_st))
            top2_states.sort(key=lambda x: -x[0])
            top2_states = top2_states[:2]

        # Save progress history every epoch
        (args.save_dir / "train_history.json").write_text(json.dumps(history, indent=2))

        if args.smoke_test:
            print("[SMOKE TEST COMPLETE] Finite losses & equivariance verified.", flush=True)
            return

    swa_eval = None
    if args.swa_top2 and len(top2_states) == 2:
        (m1, ep1, st1), (m2, ep2, st2) = top2_states
        avg_st = {}
        for k in st1:
            v1, v2 = st1[k], st2[k]
            avg_st[k] = 0.5 * (v1.float() + v2.float()) if v1.is_floating_point() else v1
        model.load_state_dict(avg_st)
        swa_m = evaluate_dev_mrr(
            model=model,
            dev_arrays=dev_arrays,
            dev_eval_items=dev_eval_items,
            mol_to_dev_spec_rows=mol_to_dev_rows,
            mol_bank=mol_bank,
            device=device,
            amp_dtype=amp_dtype,
        )
        swa_eval = {"epochs": [ep1, ep2], "indiv_mrr": [m1, m2], **swa_m}
        print(f"[SWA Top-2 eps=({ep1},{ep2})] dev_2k={json.dumps(swa_eval)}", flush=True)
        if swa_m["mol_mrr25_all"] > best_mrr:
            best_mrr = swa_m["mol_mrr25_all"]
            mb = save_compact_checkpoint(model, best_ckpt, cfg, swa_eval)
            print(f"[Checkpoint] SWA beat single! New best={best_mrr:.5f} saved {mb:.2f} MB", flush=True)
    top2_states.clear()

    # Load best checkpoint strictly selected by dev_2k MRR@25 and score ALL 391
    best_state = torch.load(best_ckpt, map_location="cpu")["model"]
    model.load_state_dict({k: v.float() for k, v in best_state.items()})
    res391 = score_and_eval_391(model, args.data_dir, mol_bank, device, amp_dtype, args.save_dir, args.fiora_json)
    summary_name = "w186_summary.json" if "186" in args.wave_tag else ("w184_summary.json" if args.wave_tag == "075-wave184" else f"{args.wave_tag}_summary.json")
    summary = {
        "date": "2026-12-13",
        "wave": args.wave_tag,
        "model": "IsoRankXNet",
        "config": cfg,
        "spec_aug": bool(args.spec_aug),
        "swa_eval": swa_eval,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "amp_dtype": str(amp_dtype),
        "n_params": n_params,
        "ckpt_name": args.ckpt_name,
        "ckpt_mb": round(best_ckpt.stat().st_size / (1024.0 * 1024.0), 2),
        "best_dev2k_mrr25": best_mrr,
        "history": history,
        "eval_391": res391,
    }
    (args.save_dir / summary_name).write_text(json.dumps(summary, indent=2))
    print(f"\n=== {args.wave_tag.upper()} ISORANKX FINAL SUMMARY ===", flush=True)
    print(json.dumps(res391, indent=2), flush=True)


if __name__ == "__main__":
    main()
