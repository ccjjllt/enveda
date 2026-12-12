"""Score Wave-174 (SpecGraphX-AllAdduct) across ALL 391 eval molecules (838 spectra) on Colab GPU.

Produces:
- /content/w174_out/sgx_all391_scores.json (exact parity with evaluate_wave151_e180)
- /content/w174_out/sgx_all391_scores_realce.json (with real raw peaks + stepped collision_energy_ev)
- /content/w174_out/w174_eval391_summary.json
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

SGX_CODE = Path("/content/w174_out/sgx_code")
if str(SGX_CODE) not in sys.path:
    sys.path.insert(0, str(SGX_CODE))

from specgraphx_model import (  # noqa: E402
    FWD_BINS,
    MAX_PEAKS,
    META_DIM,
    SpecGraphXAllAdduct,
    extract_spectrum_features,
)
from train_specgraphx_alladduct import MolGraphBank, _as_list  # noqa: E402


def _mrr_from_keys(ranked_keys: list[str], truth_key14: str) -> float:
    seen = set()
    rk = 0
    for k in ranked_keys:
        if k in seen:
            continue
        seen.add(k)
        rk += 1
        if k == truth_key14:
            return (1.0 / rk) if rk <= 25 else 0.0
        if rk >= 25:
            break
    return 0.0


@torch.no_grad()
def verify_sgx_equivariance(model: SpecGraphXAllAdduct, bank: MolGraphBank, device: torch.device) -> float:
    model.eval()
    c_idx = np.array([[0, 1, 2, 3]], dtype=np.int64)
    perm = np.array([3, 1, 0, 2], dtype=np.int64)
    peaks = torch.zeros((1, MAX_PEAKS, 2), device=device)
    peaks[0, :3, 0] = torch.tensor([121.028, 138.031, 163.039], device=device)
    peaks[0, :3, 1] = torch.tensor([1.0, 0.4, 0.6], device=device)
    lengths = torch.tensor([3], dtype=torch.long, device=device)
    meta = torch.zeros((1, META_DIM), device=device)
    adduct = torch.tensor([1], dtype=torch.long, device=device)
    instr = torch.tensor([1], dtype=torch.long, device=device)
    fwd_t = torch.zeros((1, FWD_BINS), device=device)
    cmask = torch.ones((1, 4), dtype=torch.bool, device=device)

    def _run(cm):
        mb = bank.fetch_batch(cm, device)
        return model(
            peaks, lengths, meta, adduct, instr,
            mb["node_cats"], mb["node_cont"], mb["node_mask"],
            mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
            mb["fp_bits"], mb["comp_vec"],
            cand_mask=cmask, fwd_target=fwd_t, augment=False,
        )["total"].float().cpu().numpy()[0]

    o1 = _run(c_idx)
    o2 = _run(c_idx[:, perm])
    diff = float(np.max(np.abs(o1[perm] - o2)))
    assert diff < 1e-4, f"SpecGraphX equivariance failed: {diff}"
    print(f"[VERIFIED] SpecGraphX permutation invariance fp32 max_diff={diff:.3e}", flush=True)
    return diff


@torch.no_grad()
def run_scoring_pass(
    model: SpecGraphXAllAdduct,
    df: pd.DataFrame,
    bank: MolGraphBank,
    row_cands: list[list[tuple[str, str, int]]],
    max_k: int,
    mol_meta: dict[str, dict],
    device: torch.device,
    eff_map: dict[tuple[str, str], tuple] | None = None,
    batch_size: int = 32,
) -> tuple[dict, dict, int]:
    model.eval()
    rows = list(df.itertuples(index=False))
    mol_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    matched_ce = 0

    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        B = len(chunk)
        peaks = np.zeros((B, MAX_PEAKS, 2), dtype=np.float32)
        lengths = np.zeros(B, dtype=np.int64)
        meta = np.zeros((B, META_DIM), dtype=np.float32)
        adducts = np.zeros(B, dtype=np.int64)
        instrs = np.zeros(B, dtype=np.int64)
        fwd_tgts = np.zeros((B, FWD_BINS), dtype=np.float32)
        cand_mat = np.zeros((B, max_k), dtype=np.int64)
        cand_mask = np.zeros((B, max_k), dtype=bool)

        for j, r in enumerate(chunk):
            mzs = r.ms2_mzs_top64
            ints = r.ms2_ints_top64
            ce_raw = None
            if eff_map is not None:
                hit = eff_map.get((str(r.molecule_id_raw), str(r.spectrum_id_raw))) or eff_map.get((str(r.molecule_id), str(r.spectrum_id)))
                if hit is not None:
                    matched_ce += 1
                    mzs, ints, ce_raw = hit

            pk, ln, mt, aid, iid, ft = extract_spectrum_features(
                mzs, ints, r.precursor_mz, r.adduct, r.ionization_mode,
                ce_raw, None, r.instrument_type,
            )
            peaks[j], lengths[j], meta[j], adducts[j], instrs[j], fwd_tgts[j] = pk, max(ln, 1), mt, aid, iid, ft
            for ci, (_s, _k, bi) in enumerate(row_cands[start + j]):
                cand_mat[j, ci] = bi
                cand_mask[j, ci] = True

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
                fwd_target=torch.from_numpy(fwd_tgts).to(device, non_blocking=device.type == "cuda"),
                augment=False,
            )
        sc = out["total"].float().cpu().numpy()
        for j, r in enumerate(chunk):
            mid = str(r.molecule_id)
            for ci, (s, _k, _bi) in enumerate(row_cands[start + j]):
                mol_scores[mid][s].append(float(sc[j, ci]))

    by_smiles = {}
    by_key14 = {}
    for mid, minfo in mol_meta.items():
        smap = {s: float(np.mean(vs)) for s, vs in mol_scores[mid].items()}
        by_smiles[mid] = smap
        kmap = {}
        for s, k in zip(minfo["cands_final_smiles"], minfo["cands_final_keys"]):
            if s in smap:
                prev = kmap.get(k)
                if prev is None or smap[s] > prev:
                    kmap[k] = smap[s]
        by_key14[mid] = kmap

    return by_smiles, by_key14, matched_ce


def eval_cohorts(by_smiles: dict, mol_meta: dict[str, dict]) -> dict:
    def _eval(mids: list[str]) -> dict:
        c2_mrrs, sgx_std, sgx_pre_std, base_pre = [], [], [], []
        keep1_by_a = {a: [] for a in (0.25, 0.35, 0.50, 0.80)}
        for mid in mids:
            d = mol_meta[mid]
            tk = d["canon_key14"]
            smap = by_smiles[mid]

            cf_s, cf_k = d["cands_final_smiles"][:25], d["cands_final_keys"][:25]
            c2_mrrs.append(_mrr_from_keys(cf_k, tk))
            ord_f = sorted(range(len(cf_s)), key=lambda i: (-smap.get(cf_s[i], -1e9), i))
            sgx_std.append(_mrr_from_keys([cf_k[i] for i in ord_f], tk))

            cp_s, cp_k = d["cands_pre_smiles"][:25], d["cands_pre_keys"][:25]
            base_pre.append(_mrr_from_keys(cp_k, tk))
            ord_p = sorted(range(len(cp_s)), key=lambda i: (-smap.get(cp_s[i], -1e9), i))
            sgx_pre_std.append(_mrr_from_keys([cp_k[i] for i in ord_p], tk))

            if d["c2a_eligible"] and len(cf_s) >= 3:
                arr = np.asarray([smap.get(s, np.nan) for s in cf_s], dtype=np.float64)
                ok = np.isfinite(arr)
                if ok[1:].sum() >= 2 and float(arr[ok].std()) > 1e-6:
                    mu, sd = float(arr[ok].mean()), float(arr[ok].std())
                    z_all = np.where(ok, (arr - mu) / sd, 0.0)
                    prior = np.asarray([1.0 / (r + 1.0) for r in range(len(cf_s))], dtype=np.float64)
                    for a in keep1_by_a:
                        sc = prior + a * z_all
                        ord_t = [0] + sorted(range(1, len(cf_s)), key=lambda i: (-float(sc[i]), i))
                        keep1_by_a[a].append(_mrr_from_keys([cf_k[i] for i in ord_t], tk))
                else:
                    for a in keep1_by_a:
                        keep1_by_a[a].append(_mrr_from_keys(cf_k, tk))
            else:
                for a in keep1_by_a:
                    keep1_by_a[a].append(_mrr_from_keys(cf_k, tk))

        return {
            "n_mols": len(mids),
            "c2_mrr": round(float(np.mean(c2_mrrs)), 5),
            "base_pre_strat_mrr": round(float(np.mean(base_pre)), 5),
            "sgx_pre_standalone_mrr": round(float(np.mean(sgx_pre_std)), 5),
            "sgx_final_standalone_mrr": round(float(np.mean(sgx_std)), 5),
            "sgx_keep1_alpha_mrr": {str(a): round(float(np.mean(v)), 5) for a, v in keep1_by_a.items()},
        }

    cohorts = {
        "wave151_217": [m for m, d in mol_meta.items() if d["panel"] in ("e180121", "e18096")],
        "e180121": [m for m, d in mol_meta.items() if d["panel"] == "e180121"],
        "e18096": [m for m, d in mol_meta.items() if d["panel"] == "e18096"],
        "wave157_blind_174": [m for m, d in mol_meta.items() if d["panel"] in ("mb110", "pluskal64")],
        "mb110_blind": [m for m, d in mol_meta.items() if d["panel"] == "mb110"],
        "pluskal64_blind": [m for m, d in mol_meta.items() if d["panel"] == "pluskal64"],
    }
    return {k: _eval(v) for k, v in cohorts.items()}


def main() -> None:
    t0 = time.time()
    out_dir = Path("/content/w174_out")
    df = pq.read_table("/content/w170_shards/eval_391_bundle.parquet").to_pandas()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(out_dir / "sgx_out" / "best_model.pt", map_location="cpu", weights_only=False)
    model = SpecGraphXAllAdduct().to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    print(f"[Init] Loaded w174 Ep {ckpt.get('epoch')} dev_mrr={ckpt.get('dev_2k', {}).get('mrr25'):.5f} on {device}", flush=True)

    uniq_smiles = []
    seen = set()
    mol_meta = {}
    for r in df.itertuples(index=False):
        mid = str(r.molecule_id)
        if mid not in mol_meta:
            cf_s = [str(x).strip() for x in _as_list(r.candidate_smiles_final_top25)]
            cf_k = [str(x).strip() for x in _as_list(r.candidate_key14s_final_top25)]
            cp_s = [str(x).strip() for x in _as_list(r.candidate_smiles_top25)]
            cp_k = [str(x).strip() for x in _as_list(r.candidate_key14s_top25)]
            mol_meta[mid] = {
                "panel": str(r.panel),
                "canon_key14": str(r.canon_key14),
                "c2a_eligible": bool(r.c2a_eligible),
                "cands_final_smiles": cf_s,
                "cands_final_keys": cf_k,
                "cands_pre_smiles": cp_s,
                "cands_pre_keys": cp_k,
            }
            for s in cf_s + cp_s + [str(r.truth_smiles).strip()]:
                if s and s not in seen:
                    seen.add(s)
                    uniq_smiles.append(s)

    bank = MolGraphBank(uniq_smiles, uniq_smiles, log_every=0)
    equiv_diff = verify_sgx_equivariance(model, bank, device)

    row_cands = []
    max_k = 1
    for r in df.itertuples(index=False):
        seen_s = set()
        items = []
        for s_arr, k_arr in [
            (_as_list(r.candidate_smiles_final_top25), _as_list(r.candidate_key14s_final_top25)),
            (_as_list(r.candidate_smiles_top25), _as_list(r.candidate_key14s_top25)),
        ]:
            for smi, key in zip(s_arr, k_arr):
                s = str(smi).strip()
                k = str(key).strip()
                bi = bank.key_to_idx.get(s, -1)
                if s and s not in seen_s and bi >= 0:
                    seen_s.add(s)
                    items.append((s, k, bi))
        row_cands.append(items)
        max_k = max(max_k, len(items))

    # Pass 1: exact parity with train_specgraphx_alladduct evaluate_wave151_e180
    by_smi_par, by_k14_par, _ = run_scoring_pass(model, df, bank, row_cands, max_k, mol_meta, device, eff_map=None)
    eval_par = eval_cohorts(by_smi_par, mol_meta)
    w151_pre_mrr = eval_par["wave151_217"]["sgx_pre_standalone_mrr"]
    par_diff = abs(w151_pre_mrr - 0.62698)
    print(f"[Parity Check] w151_pre_standalone={w151_pre_mrr:.5f} vs expected 0.62698 (diff={par_diff:.5f})", flush=True)
    assert par_diff < 0.002, f"Wave-174 parity mismatch: {w151_pre_mrr:.5f} vs 0.62698"

    # Load effective query spectra for Pass 2 (real raw peaks + collision_energy_ev)
    eff_map = {}
    for p in [
        Path("/content/e180121_held/effective_query_spectra.parquet"),
        Path("/content/e18096_held/effective_query_spectra.parquet"),
        Path("/content/w157_effective_query_spectra.parquet"),
    ]:
        edf = pq.read_table(p).to_pandas()
        for r in edf.itertuples(index=False):
            eff_map[(str(r.molecule_id), str(r.spectrum_id))] = (r.ms2_mzs, r.ms2_normalized_intensities, r.collision_energy_ev)

    by_smi_ce, by_k14_ce, matched_ce = run_scoring_pass(model, df, bank, row_cands, max_k, mol_meta, device, eff_map=eff_map)
    print(f"[RealCE Pass] matched {matched_ce}/{len(df)} effective query spectra", flush=True)
    eval_ce = eval_cohorts(by_smi_ce, mol_meta)

    (out_dir / "sgx_all391_scores.json").write_text(json.dumps({"by_smiles": by_smi_par, "by_key14": by_k14_par}))
    (out_dir / "sgx_all391_scores_realce.json").write_text(json.dumps({"by_smiles": by_smi_ce, "by_key14": by_k14_ce}))

    summary = {
        "date": "2026-12-12",
        "wave": "075-wave174",
        "model": "SpecGraphXAllAdduct",
        "ckpt_epoch": ckpt.get("epoch"),
        "ckpt_dev_2k": ckpt.get("dev_2k"),
        "equiv_max_diff": equiv_diff,
        "w151_pre_parity_diff": round(par_diff, 5),
        "matched_realce_specs": f"{matched_ce}/{len(df)}",
        "elapsed_sec": round(time.time() - t0, 2),
        "parity_pass": eval_par,
        "realce_pass": eval_ce,
    }
    (out_dir / "w174_eval391_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== W174 PARITY PASS ===", json.dumps(eval_par, indent=2), flush=True)
    print("=== W174 REALCE PASS ===", json.dumps(eval_ce, indent=2), flush=True)


if __name__ == "__main__":
    main()
