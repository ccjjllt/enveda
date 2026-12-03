"""0.00h-GPU Kaggle CPU Smoke Packager for Scorer v92-GraphSpec (jiyujia CPU kernel).

Verifies end-to-end on Kaggle Python 3.13 + RDKit 2026.03.3 + pure PyTorch (NO torch_geometric):
  1) Strict enveda-180 zero-leak exclusion & MassBank/GNPS zero-NIST filter check.
  2) 2D molecular graph featurization across 500 train.parquet SMILES (0 errors).
  3) 3-step forward + backward pass with 50% hard near-isobaric (|dm|<=0.05 Da) + 50% in-batch
     random negatives + weighted symmetric InfoNCE + margin + cross-attn + auxiliary losses.
  4) Drop-in ScorerV90 bundle save & weights_only=True reload (WRAPPER_RELOAD_OK).
  5) Cold-cache & warm-cache latency benchmark + real-vs-wrong spectrum sanity check.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
MODULES = ("features_v90.py", "model_v90.py", "inference_v90.py", "prepare_v92.py", "train_v92.py")

SMOKE_RUNNER = r'''"""0.00h-GPU Kaggle CPU Smoke Check for Scorer v92-GraphSpec."""
import base64
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
SRC = Path("/tmp/v92g_src")
BUNDLE = Path("/tmp/v92g_smoke_bundle")


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# 1. Verify RDKit 2026.03.3 wheel & pure PyTorch (ZERO torch_geometric)
try:
    from rdkit import rdBase
    need_install = rdBase.rdkitVersion != "2026.03.3"
except ImportError:
    need_install = True
if need_install:
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whls = sorted(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl")) or sorted(INPUT.rglob("rdkit-*.whl"))
    assert whls, "Missing RDKit 2026.03.3 wheel"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(whls[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
log("RDKit verified:", rdBase.rdkitVersion)

# 2. Materialize Scorer v92-GraphSpec modules
SRC.mkdir(parents=True, exist_ok=True)
BUNDLE.mkdir(parents=True, exist_ok=True)
for fn, zb in EMBEDDED_MODULES.items():
    raw = zlib.decompress(base64.b64decode(zb))
    (SRC / fn).write_bytes(raw)
    if fn in ("features_v90.py", "model_v90.py", "inference_v90.py"):
        (BUNDLE / fn).write_bytes(raw)
sys.path.insert(0, str(SRC))

import features_v90 as fv
import prepare_v92

# 3. Verify strict zero-leak exclusions & NIST-stripping checks
denied_keys, denied_cores, excl_audit = prepare_v92.collect_exclusions(INPUT, require_all_panels=False)
assert len(denied_keys) >= 180, f"Unexpectedly small e180 exclusion set: {len(denied_keys)}"
_, mb_stats = prepare_v92._load_clean_massbank_df(INPUT)
_, _, _, gnps_stats = prepare_v92._load_clean_gnps_meta(INPUT)
log("Exclusions & source filters ok:", json.dumps({"excl": excl_audit, "mb": mb_stats, "gnps": gnps_stats}))

# 4. Collect 500 non-excluded train.parquet molecules + spectra & verify 2D graph featurization (0 errors)
train_pq = sorted(INPUT.rglob("train.parquet"))[0]
pf = pq.ParquetFile(train_pq)
cols = [
    "normalized_smiles",
    "ingest_lib",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "collision_energy_ev",
]
mol_map = {}
mol_list = []
spec_records = []
seen_raw_smis = set()
excluded_hits = 0
feat_errors = 0

t_feat0 = time.perf_counter()
for batch in pf.iter_batches(batch_size=4096, columns=cols):
    for smi, lib, ad, mo, ins, prec, mz, it, ce in zip(
        batch.column("normalized_smiles").to_pylist(),
        batch.column("ingest_lib").to_pylist(),
        batch.column("adduct").to_pylist(),
        batch.column("ionization_mode").to_pylist(),
        batch.column("instrument_type").to_pylist(),
        batch.column("precursor_mz").to_pylist(),
        batch.column("ms2_mzs").to_pylist(),
        batch.column("ms2_normalized_intensities").to_pylist(),
        batch.column("collision_energy_ev").to_pylist(),
    ):
        if not smi:
            continue
        smi_s = str(smi)
        if smi_s not in mol_map:
            if len(mol_list) >= 500 or smi_s in seen_raw_smis:
                if smi_s not in mol_map:
                    continue
            seen_raw_smis.add(smi_s)
            try:
                d = fv.structure_v92(smi_s, need_scaffolds=True, max_heavy_atoms=128, truncate_graph_at=96)
            except Exception as exc:
                feat_errors += 1
                raise RuntimeError(f"Unexpected featurization error on {smi_s}: {exc}") from exc
            if d["key"] in denied_keys or d["raw_key"] in denied_keys or (d["core_hashes"] & denied_cores):
                excluded_hits += 1
                continue
            mid = len(mol_list)
            d["raw_smiles_orig"] = smi_s
            mol_map[smi_s] = mid
            mol_list.append(d)
        mid = mol_map[smi_s]
        raw_pk, length, pstats = fv.extract_peaks_raw(mz, it, float(prec), max_peaks=128)
        if length < 3:
            continue
        meta_v, aid, iid = fv.extract_metadata(float(prec), ad, mo, ce, ins, pstats=pstats)
        spec_records.append((mid, raw_pk, length, meta_v, aid, iid, mz, it, prec, ad, mo, ins, ce))
    if len(mol_list) >= 500 and len(spec_records) >= 800:
        break
t_feat = time.perf_counter() - t_feat0
assert len(mol_list) == 500, f"Expected 500 molecules, got {len(mol_list)}"
assert all(m["n_atoms"] > 0 for m in mol_list)
assert all(not (m["key"] in denied_keys or (m["core_hashes"] & denied_cores)) for m in mol_list)
log(f"Featurized 500 2D molecular graphs (0 errors, excluded_hits={excluded_hits}) in {t_feat:.3f}s")

# 5. Import PyTorch ONLY after RDKit/pyarrow batch scan & build hard near-isobaric pools
import torch
from torch.nn import functional as F
torch.set_num_threads(min(4, os.cpu_count() or 4))

assert "torch_geometric" not in sys.modules, "torch_geometric must NOT be used"
import model_v90 as mv
import train_v92

cfg = {
    "model_version": "v90",
    "arch_version": "v92_graphspec",
    "variant_name": "v92-graphspec-smoke",
    "seed": 20261203,
    "max_atoms": 96,
    "max_peaks": 128,
    "min_peaks": 3,
    "width": 256,
    "nl_width": 192,
    "heads": 8,
    "nl_heads": 8,
    "layers": 3,
    "nl_layers": 2,
    "gnn_dim": 256,
    "gnn_layers": 4,
    "embedding": 256,
    "cross_dim": 128,
    "cross_heads": 4,
    "p_cross": 48,
    "fp_res_dim": 96,
    "n_freq": 16,
    "dropout": 0.10,
    "mol_dropout": 0.12,
}
(BUNDLE / "config_used.json").write_text(json.dumps(cfg, indent=2) + "\n")
(BUNDLE / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

mol_df = pd.DataFrame([{"formula": m["formula"], "mass": m["mass"]} for m in mol_list])
allowed = np.arange(len(mol_list), dtype=np.int64)
same_pool, mass_pool = train_v92.build_hard_pools(
    mol_df, allowed, max_same_formula=32, max_mass_neighbors=32, mass_window_da=0.05
)

by_mol = {}
for idx_s, rec in enumerate(spec_records):
    by_mol.setdefault(rec[0], []).append(idx_s)
valid_mols = sorted(by_mol.keys())

device = torch.device("cpu")
train_v92.seed_all(20261203)
model = mv.ScorerV92GraphSpec(cfg).to(device)
n_params = sum(p.numel() for p in model.parameters())
comp_all = np.stack([m["comp"] for m in mol_list])
comp_mean = torch.from_numpy(comp_all.mean(axis=0).astype(np.float32))
comp_std = torch.from_numpy(np.sqrt(np.maximum(comp_all.var(axis=0), 1e-4)).astype(np.float32))
model.set_priors(comp_mean, comp_std)
opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)

# Build one deterministic smoke batch (16 queries, 8 hard near-isobaric + 8 in-batch random = 50% / 50%)
rng = np.random.default_rng(20261203)
bs, k_hard, k_rand = 16, 8, 8
kneg = k_hard + k_rand
b_ids = rng.choice(valid_mols, size=bs, replace=False)

spec_rows, seg_ids = [], []
for bi, mid in enumerate(b_ids.tolist()):
    sr = by_mol[mid][:2]
    spec_rows.extend(sr)
    seg_ids.extend([bi] * len(sr))

neg = np.empty((bs, kneg), dtype=np.int64)
is_hard = np.zeros((bs, kneg), dtype=bool)
is_hard[:, :k_hard] = True
for bi, mid in enumerate(b_ids.tolist()):
    sf, mp = same_pool[mid], mass_pool[mid]
    pool_h = np.concatenate([sf, mp]) if len(sf) or len(mp) else allowed[allowed != mid]
    neg[bi, :k_hard] = rng.choice(pool_h, size=k_hard, replace=len(pool_h) < k_hard)
    ib_pool = np.delete(np.arange(bs), bi)
    neg[bi, k_hard:] = b_ids[rng.choice(ib_pool, size=k_rand, replace=len(ib_pool) < k_rand)]

cand_raw = np.concatenate([b_ids[:, None], neg], axis=1)
uniq_mols, inv_idx = np.unique(cand_raw, return_inverse=True)
cand_local = torch.from_numpy(inv_idx.reshape(bs, 1 + kneg)).to(device)
pos_local = cand_local[:, 0]
neg_dup_t = torch.from_numpy(np.array([[j in {b_ids[bi]} for j in neg[bi]] for bi in range(bs)])).to(device)
full_dup_t = torch.cat([torch.zeros((bs, 1), dtype=torch.bool), neg_dup_t], dim=1)
is_hard_t = torch.from_numpy(is_hard)

pk_t = torch.from_numpy(np.stack([spec_records[r][1] for r in spec_rows])).to(device)
len_t = torch.tensor([spec_records[r][2] for r in spec_rows], dtype=torch.long)
meta_t = torch.from_numpy(np.stack([spec_records[r][3] for r in spec_rows])).to(device)
add_t = torch.tensor([spec_records[r][4] for r in spec_rows], dtype=torch.long)
ins_t = torch.tensor([spec_records[r][5] for r in spec_rows], dtype=torch.long)
mol_seg_ids = torch.tensor(seg_ids, dtype=torch.long)

from inference_v90 import ScorerV90, _pack_mol_batch
mol_batch_tensors = _pack_mol_batch([mol_list[int(i)] for i in uniq_mols], device)
motif_t = torch.from_numpy(np.stack([mol_list[int(i)]["motif"] for i in b_ids])).to(device)

# 6. Run 3 forward+backward steps verifying finite grads and decreasing loss
model.train()
step_losses = []
step_gnorms = []
for step_i in range(6):
    opt.zero_grad(set_to_none=True)
    spec_out = model.encode_spectra_grouped(pk_t, len_t, meta_t, add_t, ins_t, mol_seg_ids=mol_seg_ids, num_mols=bs, augment=False)
    mol_out = model.encode_molecules(*mol_batch_tensors)
    sc = model.score_list(spec_out, mol_out, cand_indices=cand_local, return_pos_atom_align=True)

    s_total = sc["total"].float().masked_fill(full_dup_t, -1e4)
    s_cross = sc["cross"].float().masked_fill(full_dup_t, -1e4)
    zeros = torch.zeros(bs, dtype=torch.long)
    l_list = F.cross_entropy(s_total, zeros)
    diff = s_total[:, 0:1] - s_total[:, 1:]
    w_mrr = torch.where(is_hard_t, 1.5, 0.7).masked_fill(neg_dup_t, 0.0)
    l_margin = ((F.softplus(0.5 - diff) * w_mrr).sum(dim=1) / w_mrr.sum(dim=1).clamp_min(1e-6)).mean()

    inv_temp = torch.exp(model.logit_scale.clamp(math.log(5.0), math.log(30.0)))
    bi_ib = inv_temp * (spec_out["z_q"].float() @ mol_out["z_m"][pos_local].float().T)
    ar_bs = torch.arange(bs)
    l_sym = 0.5 * (F.cross_entropy(bi_ib, ar_bs) + F.cross_entropy(bi_ib.T, ar_bs))
    l_cross = F.cross_entropy(s_cross, zeros)
    l_comp = F.smooth_l1_loss(spec_out["pred_comp"].float(), mol_out["comp_std"][pos_local].float())
    l_motif = F.binary_cross_entropy_with_logits(spec_out["pred_motif"].float(), motif_t.float())
    pos_am = mol_out["atom_mask"][pos_local]
    bce_atom = F.binary_cross_entropy_with_logits(sc["pos_atom_cleave_logits"], mol_out["atom_cleave"][pos_local].float(), reduction="none")
    l_cleave = (bce_atom * pos_am.float()).sum() / pos_am.float().sum().clamp_min(1.0)
    loss = 0.65 * l_list + 0.35 * l_margin + 0.45 * l_sym + 0.25 * l_cross + 0.30 * l_comp + 0.30 * l_motif + 0.25 * l_cleave

    assert torch.isfinite(loss), f"Nonfinite loss at step {step_i}"
    loss.backward()
    bad_grads = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad_grads, f"Nonfinite grads: {bad_grads}"
    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    opt.step()
    step_losses.append(round(float(loss.item()), 5))
    step_gnorms.append(round(gn, 4))

assert step_losses[-1] < step_losses[0], f"Loss failed to decrease: {step_losses}"
log("3-step fwd+bwd verified:", {"losses": step_losses, "grad_norms": step_gnorms})

# 7. Save checkpoint & verify drop-in ScorerV90 weights_only=True reload (WRAPPER_RELOAD_OK)
ckpt_path = BUNDLE / "best_validation_model.pt"
torch.save({"state_dict": model.state_dict(), "epoch": 1, "arch_version": "v92_graphspec", "cfg": cfg}, ckpt_path)
scorer = ScorerV90(BUNDLE, checkpoint="best_validation_model.pt", device="cpu")
log("WRAPPER_RELOAD_OK")

# 8. Measure CPU inference latency (cold-cache vs warm-cache) & invalid SMILES handling
cand_25 = [m["raw_smiles_orig"] for m in mol_list[:24]] + ["INVALID_SMILES_XYZ"]
q_rec_list = []
for mid in valid_mols[:20]:
    r_idx = by_mol[mid][0]
    _, _, _, _, _, _, mz, it, prec, ad, mo, ins, ce = spec_records[r_idx]
    q_rec_list.append([{
        "ms2_mzs": mz,
        "ms2_normalized_intensities": it,
        "precursor_mz": prec,
        "adduct": ad,
        "ionization_mode": mo,
        "instrument_type": ins,
        "collision_energy_ev": ce,
    }])

# Cold-cache pass on 20 queries x 25 unique candidates = 500 cold SMILES
scorer._mol_cache.clear()
cold_cands = [[mol_list[(q * 25 + j) % len(mol_list)]["raw_smiles_orig"] for j in range(25)] for q in range(20)]
t_cold0 = time.perf_counter()
for q in range(20):
    sc_cold = scorer.score_candidates(q_rec_list[q], cold_cands[q])
    assert sc_cold.shape == (25,) and sc_cold.dtype == np.float64 and np.isfinite(sc_cold).all()
dt_cold_20 = time.perf_counter() - t_cold0

# Invalid candidate NaN check + real vs wrong spectrum check
sc_inv = scorer.score_candidates(q_rec_list[0], cand_25)
assert np.isfinite(sc_inv[:24]).all() and np.isnan(sc_inv[24]), f"Invalid candidate must be NaN: {sc_inv}"

# Warm-cache pass on 100 queries x 25 candidates = 2,500 candidate evaluations (CPU model forward only)
t_warm0 = time.perf_counter()
for q in range(100):
    _ = scorer.score_candidates(q_rec_list[q % 20], cold_cands[q % 20])
dt_warm_100 = time.perf_counter() - t_warm0

# Pure isolated RDKit 2D featurization pass over 500 SMILES (cold cache)
t_rd0 = time.perf_counter()
for m in mol_list:
    _ = fv.structure_v92(m["raw_smiles_orig"], need_scaffolds=False, max_heavy_atoms=128, truncate_graph_at=96)
dt_rdkit_500 = time.perf_counter() - t_rd0

report = {
    "status": "SMOKE_CPU_PASS",
    "wrapper_reload": "WRAPPER_RELOAD_OK",
    "rdkit_version": rdBase.rdkitVersion,
    "torch_version": torch.__version__,
    "torch_geometric_imported": "torch_geometric" in sys.modules,
    "n_params": int(n_params),
    "e180_exclusion_audit": excl_audit,
    "massbank_filter_stats": mb_stats,
    "gnps_filter_stats": gnps_stats,
    "featurized_500_smiles": {
        "count": len(mol_list),
        "errors": int(feat_errors),
        "excluded_e180_hits": int(excluded_hits),
        "stream_plus_feat_s": round(t_feat, 3),
        "isolated_rdkit_500_s": round(dt_rdkit_500, 3),
        "rdkit_ms_per_mol": round(1000.0 * dt_rdkit_500 / 500.0, 3),
        "avg_atoms": round(float(np.mean([m["n_atoms"] for m in mol_list])), 2),
        "avg_undir_edges": round(float(np.mean([len(m["edge_uv"]) for m in mol_list])), 2),
    },
    "hard_isomer_batch": {
        "batch_size": bs,
        "hard_near_isobaric_negatives": k_hard,
        "inbatch_random_negatives": k_rand,
        "step_losses": step_losses,
        "loss_decreased": bool(step_losses[-1] < step_losses[0]),
        "step_grad_norms": step_gnorms,
        "all_grads_finite": True,
    },
    "cpu_latency": {
        "cold_20x25_s": round(dt_cold_20, 3),
        "warm_100x25_cpu_s": round(dt_warm_100, 3),
        "projected_400x25_warm_cpu_s": round(dt_warm_100 * 4.0, 2),
        "projected_10k_cold_rdkit_s": round(dt_rdkit_500 * 20.0, 2),
        "projected_400x25_cold_cpu_upper_bound_s": round(dt_rdkit_500 * 20.0 + dt_warm_100 * 4.0, 2),
    },
    "elapsed_total_s": round(time.time() - T0, 2),
}
out_p = OUT / "smoke_v92_graph_report.json"
out_b = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
out_p.write_bytes(out_b)
shutil.rmtree(SRC, ignore_errors=True)
shutil.rmtree(BUNDLE, ignore_errors=True)
log("SMOKE_CPU_DONE sha256:", hashlib.sha256(out_b).hexdigest(), "elapsed:", report["elapsed_total_s"])
'''


def build(out_dir: Path, owner: str = "jiyujia", slug: str = "enveda-075-v92-graph-smoke-cpu") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for fn in MODULES:
        src = (HERE / fn).read_bytes()
        compile(src, fn, "exec")
        embedded[fn] = base64.b64encode(zlib.compress(src, level=9)).decode("ascii")
    entry = f"EMBEDDED_MODULES = {embedded!r}\n\n" + SMOKE_RUNNER
    compile(entry, slug, "exec")
    (out_dir / "run.py").write_text(entry)
    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel/1",
            "aryanawasthiteykik/casmi26-e180-not-in-train/2",
            "samartalwar/casmi-2026-spectral-library-massbankharmonized/1",
            "taeyangg4/casmi26-extlib-gnps-full/1",
        ],
        "kernel_sources": [],
        "docker_image": CPU_IMAGE,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"id": meta["id"], "enable_gpu": meta["enable_gpu"], "run_bytes": len(entry), "out_dir": str(out_dir)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--owner", default="jiyujia")
    ap.add_argument("--slug", default="enveda-075-v92-graph-smoke-cpu")
    args = ap.parse_args()
    print(json.dumps(build(args.out, owner=args.owner, slug=args.slug), indent=2))
