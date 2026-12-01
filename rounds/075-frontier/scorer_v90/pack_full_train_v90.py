"""Package Task C2 Step 2B: Full Reproducible Training of Scorer v90 (and v90-B) on Kaggle T4 GPU.

Supports both:
- Full 100% competition train.parquet mode (default, zero external datasets, zero NIST,
  fully attributable and reproducible — identical data scope to popwenman/casmi26-scorer-train-v80)
- Optional --zero-leak mode excluding all 6 holdout evaluation panels and their Murcko scaffolds.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
MODULES = ("features_v90.py", "model_v90.py", "prepare_v90.py", "train_v90.py", "inference_v90.py")

RUNNER = r'''"""Task C2 Formal Reproducible Training: Scorer v90 on Kaggle T4 GPU (100% train.parquet, zero NIST)."""
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np

T0 = time.time()
T0_MONO = time.monotonic()

def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def heartbeat():
    while True:
        time.sleep(180)
        log("HEARTBEAT")
threading.Thread(target=heartbeat, daemon=True).start()

# 1. Verify GPU (before fork) & install RDKit 2026.03.3
gpu_info = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
log("ENV python", sys.version.split()[0], "| gpu:", gpu_info or "NONE")
assert "GPU" in gpu_info, f"Tesla T4 GPU required, got: {gpu_info}"

try:
    from rdkit import rdBase
    need_install = rdBase.rdkitVersion != "2026.03.3"
except ImportError:
    need_install = True

if need_install:
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(Path("/kaggle/input").rglob(f"rdkit-2026.3.3-{tag}-*.whl"))
    if not wheels:
        wheels = sorted(Path("/kaggle/input").rglob("rdkit-*.whl"))
    assert wheels, "RDKit 2026.03.3 wheel missing"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
log("RDKit verified:", rdBase.rdkitVersion)

# 2. Materialize embedded modules
SRC_DIR = Path("/kaggle/working/v90_src")
SRC_DIR.mkdir(parents=True, exist_ok=True)
for fname, b64 in EMBEDDED_MODULES.items():
    (SRC_DIR / fname).write_bytes(zlib.decompress(base64.b64decode(b64)))
sys.path.insert(0, str(SRC_DIR))

import prepare_v90

train_hits = sorted(Path("/kaggle/input").rglob("train.parquet"))
assert len(train_hits) == 1, train_hits

WORK_DIR = Path("/tmp/v90_cache")
OUT_DIR = Path("/kaggle/working/casmi_spectrum_model_v90")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CFG = dict(TRAIN_CFG)
CFG.update(
    train_path=str(train_hits[0]),
    input_root="/kaggle/input",
    work=str(WORK_DIR),
    output=str(OUT_DIR),
    prep_workers=min(4, os.cpu_count() or 4),
)

# Copy drop-in bundle scripts
shutil.copy2(SRC_DIR / "features_v90.py", OUT_DIR / "features_v90.py")
shutil.copy2(SRC_DIR / "features_v90.py", OUT_DIR / "features.py")
shutil.copy2(SRC_DIR / "model_v90.py", OUT_DIR / "model_v90.py")
shutil.copy2(SRC_DIR / "model_v90.py", OUT_DIR / "model.py")
shutil.copy2(SRC_DIR / "inference_v90.py", OUT_DIR / "inference_v90.py")
shutil.copy2(SRC_DIR / "inference_v90.py", OUT_DIR / "inference.py")
(OUT_DIR / "config_used.json").write_text(json.dumps(CFG, indent=2) + "\n")
(OUT_DIR / "config.json").write_text(json.dumps(CFG, indent=2) + "\n")

# 3. Data prep (fork-safe BEFORE torch CUDA init!)
audit = prepare_v90.prepare_v90(CFG)
shutil.copy2(WORK_DIR / "data_audit.json", OUT_DIR / "data_audit.json")
log("DATA_PREP_DONE")

import torch
import train_v90
from inference_v90 import ScorerV90

log("torch", torch.__version__, "| cuda", torch.cuda.get_device_name(0))
assert torch.cuda.is_available()

device = torch.device("cuda")
torch.set_num_threads(min(4, os.cpu_count() or 4))
data = train_v90.PreparedDatasetV90(WORK_DIR, max_peaks=CFG["max_peaks"])
val_cands = train_v90.build_val_candidates(data, CFG)

# Log model parameter count
_tmp_m = train_v90.SpectrumCandidateModelV90(CFG)
n_params = sum(p.numel() for p in _tmp_m.parameters())
del _tmp_m
log(f"Model variant={CFG.get('variant_name', 'v90')} params={n_params:,} | max_hours={CFG['max_hours']}")

# 4. Stage 1: Scaffold-disjoint 90/10 holdout validation training -> best_validation_model.pt
global_deadline = T0_MONO + float(CFG["max_hours"]) * 3600.0
holdout_deadline = min(
    T0_MONO + float(CFG["holdout_max_total_hours"]) * 3600.0,
    time.monotonic() + float(CFG["holdout_hours"]) * 3600.0,
)
log(f"=== STAGE 1: Scaffold-disjoint holdout training ({CFG['epochs']} ep x {CFG['steps_per_epoch']} steps) ===")
holdout_res, _ = train_v90.train_v90_stage(
    data, CFG, OUT_DIR, device, refit=False, val_cands=val_cands,
    epochs=int(CFG["epochs"]), deadline=holdout_deadline
)
assert (OUT_DIR / "best_validation_model.pt").is_file(), "No validation checkpoint saved"
log("STAGE 1 DONE:", json.dumps({k: v for k, v in holdout_res.items() if k != "best_metrics"}))
if holdout_res.get("best_metrics"):
    log("STAGE 1 BEST_METRICS:", json.dumps(holdout_res["best_metrics"]))

# 5. Stage 2: Full-data EMA refit -> final_model.pt (hard capped at global_deadline = T0 + max_hours)
refit_epochs = int(CFG.get("refit_epochs") or holdout_res["best_epoch"])
rem_s = global_deadline - time.monotonic()
log(f"=== STAGE 2: Full-data refit ({refit_epochs} ep x {CFG['steps_per_epoch']} steps, budget={rem_s/3600.0:.2f}h) ===")
if rem_s > 180.0:
    refit_res, _ = train_v90.train_v90_stage(
        data, CFG, OUT_DIR, device, refit=True, val_cands=None,
        epochs=refit_epochs, deadline=global_deadline
    )
else:
    refit_res = {"skipped": True, "reason": "global_deadline_reached"}

is_zl = bool(CFG.get("zero_leak_exclude", False))
if not (OUT_DIR / "final_model.pt").is_file():
    shutil.copy2(OUT_DIR / "best_validation_model.pt", OUT_DIR / "final_model.pt")
    final_scope = "zero_leak_holdout_only" if is_zl else "full_train_holdout_90pct_only"
else:
    final_scope = (
        "zero_leak_100pct_clean_train (all 6 eval panels strictly excluded)"
        if is_zl
        else "full_train_parquet_100pct (100% competition train.parquet only, zero NIST, zero external sources)"
    )

# 6. Verify clean weights_only=True reload via ScorerV90 + latency benchmark
latency = train_v90.benchmark_inference_latency(CFG, OUT_DIR / "final_model.pt", data)
log("LATENCY:", json.dumps(latency))

# Smoke verify ScorerV90 wrapper reload on both checkpoints
_s_final = ScorerV90(OUT_DIR, checkpoint="final_model.pt", device="cuda")
_s_val = ScorerV90(OUT_DIR, checkpoint="best_validation_model.pt", device="cpu")
del _s_final, _s_val
log("WRAPPER_RELOAD_OK: final_model.pt (cuda) + best_validation_model.pt (cpu)")

result = {
    "status": "COMPLETE",
    "model_version": "v90",
    "variant_name": CFG.get("variant_name", "v90-full"),
    "n_params": int(n_params),
    "zero_leak_exclude": is_zl,
    "elapsed_total_s": round(time.time() - T0, 2),
    "final_model_scope": final_scope,
    "data_audit_summary": {
        "train_parquet_rows": audit["train_parquet_rows"],
        "accepted_spectra": audit["accepted_spectra"],
        "kept_molecules_with_spectra": audit["kept_molecules_with_spectra"],
        "train_molecules_with_spectra": audit["train_molecules_with_spectra"],
        "val_molecules_with_spectra": audit["val_molecules_with_spectra"],
        "adduct_known_rate_v80": audit["adduct_known_rate_v80"],
        "adduct_known_rate_v90": audit["adduct_known_rate_v90"],
    },
    "holdout": holdout_res,
    "refit": refit_res,
    "inference_latency": latency,
}
(OUT_DIR / "training_result.json").write_text(json.dumps(result, indent=2) + "\n")

# Record artifact SHA256 manifest
sha_manifest = {}
for p in sorted(OUT_DIR.iterdir()):
    if p.is_file():
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        sha_manifest[p.name] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}
(OUT_DIR / "sha256.json").write_text(json.dumps(sha_manifest, indent=2) + "\n")
log("ARTIFACTS:", json.dumps(sha_manifest, indent=2))

shutil.rmtree(WORK_DIR, ignore_errors=True)
shutil.rmtree(SRC_DIR, ignore_errors=True)
log("SCORER_V90_TRAIN_DONE")
'''


def build(
    out_dir: Path,
    owner: str = "zhuating",
    slug: str = "enveda-075-scorer-v90-full-train",
    variant_name: str = "v90-full",
    zero_leak_exclude: bool = False,
    seed: int = 20261201,
    max_peaks: int = 128,
    width: int = 384,
    heads: int = 8,
    layers: int = 5,
    embedding: int = 384,
    mol_width: int = 512,
    cross_dim: int = 256,
    dropout: float = 0.10,
    mol_dropout: float = 0.15,
    batch_size: int = 96,
    hard_negatives: int = 48,
    same_formula_neg_cap: int = 28,
    np_weight: float = 2.0,
    epochs: int = 55,
    refit_epochs: int = 80,
    steps_per_epoch: int = 600,
    lr: float = 6e-4,
    weight_decay: float = 0.02,
    ema_decay: float = 0.996,
    val_every: int = 5,
    holdout_hours: float = 2.2,
    holdout_max_total_hours: float = 3.5,
    max_hours: float = 7.0,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for name in MODULES:
        src = (HERE / name).read_bytes()
        compile(src, name, "exec")
        embedded[name] = base64.b64encode(zlib.compress(src, level=9)).decode("ascii")

    train_cfg = {
        "model_version": "v90",
        "variant_name": variant_name,
        "zero_leak_exclude": bool(zero_leak_exclude),
        "seed": int(seed),
        "max_peaks": int(max_peaks),
        "min_peaks": 3,
        "width": int(width),
        "heads": int(heads),
        "layers": int(layers),
        "embedding": int(embedding),
        "mol_width": int(mol_width),
        "cross_dim": int(cross_dim),
        "n_freq": 16,
        "dropout": float(dropout),
        "mol_dropout": float(mol_dropout),
        "batch_size": int(batch_size),
        "hard_negatives": int(hard_negatives),
        "same_formula_neg_cap": int(same_formula_neg_cap),
        "np_sample_weight": float(np_weight),
        "epochs": int(epochs),
        "refit_epochs": int(refit_epochs),
        "steps_per_epoch": int(steps_per_epoch),
        "warmup_epochs": 4,
        "lr": float(lr),
        "min_lr": 1e-5,
        "weight_decay": float(weight_decay),
        "ema_decay": float(ema_decay),
        "val_fraction": 0.10,
        "val_candidates": 256,
        "max_validation_molecules": 2000,
        "val_every": int(val_every),
        "holdout_hours": float(holdout_hours),
        "holdout_max_total_hours": float(holdout_max_total_hours),
        "max_hours": float(max_hours),
    }
    entry = f"EMBEDDED_MODULES = {embedded!r}\nTRAIN_CFG = {train_cfg!r}\n\n" + RUNNER
    compile(entry, slug, "exec")
    (out_dir / "run.py").write_text(entry)

    dataset_sources = ["metric/rdkit-2026-3-3-wheel/1"]
    kernel_sources: list[str] = []
    if zero_leak_exclude:
        dataset_sources.append("aryanawasthiteykik/casmi26-e180-not-in-train/2")
        kernel_sources = [
            "zhuating/enveda-075-e180121-v80-source-held/1",
            "ccjjllt/enveda-075-e18096-v80-source-held/1",
            "jiyujia/enveda-075-native-head-training-roster-labels/1",
            "jiyujia/enveda-075-riken-pc-guard-identity-audit/2",
            "jiyujia/enveda-075b-external-massbank-202611/1",
            "ccjjllt/enveda-075-bioextract-ma200-labels/2",
        ]

    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "dataset_sources": dataset_sources,
        "kernel_sources": kernel_sources,
        "docker_image": DOCKER_IMAGE,
        "machine_shape": "NvidiaTeslaT4",
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Packaged {owner}/{slug} ({variant_name}, zero_leak={zero_leak_exclude}, {len(entry)} bytes) into {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("/tmp/subC2_full_pkg"))
    p.add_argument("--owner", default="zhuating")
    p.add_argument("--slug", default="enveda-075-scorer-v90-full-train")
    p.add_argument("--variant-name", default="v90-full")
    p.add_argument("--zero-leak", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--max-peaks", type=int, default=128)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--layers", type=int, default=5)
    p.add_argument("--embedding", type=int, default=384)
    p.add_argument("--mol-width", type=int, default=512)
    p.add_argument("--cross-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--mol-dropout", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--hard-negatives", type=int, default=48)
    p.add_argument("--same-formula-neg-cap", type=int, default=28)
    p.add_argument("--np-weight", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--refit-epochs", type=int, default=80)
    p.add_argument("--steps-per-epoch", type=int, default=600)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--val-every", type=int, default=5)
    p.add_argument("--holdout-hours", type=float, default=2.2)
    p.add_argument("--holdout-max-total-hours", type=float, default=3.5)
    p.add_argument("--max-hours", type=float, default=7.0)
    args = p.parse_args()
    build(
        out_dir=args.out,
        owner=args.owner,
        slug=args.slug,
        variant_name=args.variant_name,
        zero_leak_exclude=args.zero_leak,
        seed=args.seed,
        max_peaks=args.max_peaks,
        width=args.width,
        heads=args.heads,
        layers=args.layers,
        embedding=args.embedding,
        mol_width=args.mol_width,
        cross_dim=args.cross_dim,
        dropout=args.dropout,
        mol_dropout=args.mol_dropout,
        batch_size=args.batch_size,
        hard_negatives=args.hard_negatives,
        same_formula_neg_cap=args.same_formula_neg_cap,
        np_weight=args.np_weight,
        epochs=args.epochs,
        refit_epochs=args.refit_epochs,
        steps_per_epoch=args.steps_per_epoch,
        lr=args.lr,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        val_every=args.val_every,
        holdout_hours=args.holdout_hours,
        holdout_max_total_hours=args.holdout_max_total_hours,
        max_hours=args.max_hours,
    )
