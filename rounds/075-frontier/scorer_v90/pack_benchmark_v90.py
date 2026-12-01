"""Package Task C2 Step 2A: Zero-Leak Head-to-Head Benchmark (v80 vs Scorer v90) on Kaggle T4."""
from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
OWNER = "qingyu1232"
SLUG = "enveda-075-scorer-v90-benchmark"
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"

MODULES = ("features_v90.py", "model_v90.py", "prepare_v90.py", "train_v90.py")

RUNNER = r'''"""Task C2 Step 2A: Zero-leak scaffold-disjoint head-to-head benchmark (v80 vs Scorer v90)."""
import base64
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
def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def heartbeat():
    while True:
        time.sleep(120)
        log("HEARTBEAT")
threading.Thread(target=heartbeat, daemon=True).start()

# 1. Verify GPU (via nvidia-smi before fork) and install official RDKit 2026.03.3 wheel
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
    assert wheels, "RDKit 2026.03.3 wheel not found under /kaggle/input"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", f"Expected RDKit 2026.03.3, got {rdBase.rdkitVersion}"
log("RDKit verified:", rdBase.rdkitVersion)

# 2. Materialize embedded modules
SRC_DIR = Path("/kaggle/working/v90_src")
SRC_DIR.mkdir(parents=True, exist_ok=True)
for fname, b64 in EMBEDDED_MODULES.items():
    (SRC_DIR / fname).write_bytes(zlib.decompress(base64.b64decode(b64)))
sys.path.insert(0, str(SRC_DIR))

import prepare_v90

train_hits = sorted(Path("/kaggle/input").rglob("train.parquet"))
assert len(train_hits) == 1, f"Expected 1 train.parquet, found {train_hits}"

WORK_DIR = Path("/tmp/v90_cache")
OUT_DIR = Path("/kaggle/working/v90_benchmark")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CFG = {
    "model_version": "v90",
    "seed": 20261201,
    "train_path": str(train_hits[0]),
    "input_root": "/kaggle/input",
    "work": str(WORK_DIR),
    "output": str(OUT_DIR),
    "prep_workers": min(4, os.cpu_count() or 4),
    "max_peaks": 128,
    "min_peaks": 3,
    "width": 384,
    "heads": 8,
    "layers": 5,
    "embedding": 384,
    "mol_width": 512,
    "cross_dim": 256,
    "n_freq": 16,
    "dropout": 0.10,
    "mol_dropout": 0.15,
    "batch_size": 96,
    "hard_negatives": 48,
    "same_formula_neg_cap": 28,
    "np_sample_weight": 2.0,
    "epochs": 40,
    "steps_per_epoch": 500,
    "warmup_epochs": 3,
    "lr": 6e-4,
    "min_lr": 1e-5,
    "weight_decay": 0.02,
    "ema_decay": 0.995,
    "val_fraction": 0.10,
    "val_candidates": 256,
    "max_validation_molecules": 2000,
    "val_every": 5,
}
(OUT_DIR / "config_used.json").write_text(json.dumps(CFG, indent=2) + "\n")
for fname in ("features_v90.py", "model_v90.py"):
    shutil.copy2(SRC_DIR / fname, OUT_DIR / fname)

# 3. Zero-leak data prep (fork-safe BEFORE torch CUDA init!)
audit = prepare_v90.prepare_v90(CFG)
shutil.copy2(WORK_DIR / "data_audit.json", OUT_DIR / "data_audit.json")
log("DATA_PREP_DONE")

import torch
import train_v90
log("torch", torch.__version__, "| cuda", torch.cuda.get_device_name(0))
assert torch.cuda.is_available(), "CUDA required"

device = torch.device("cuda")
torch.set_num_threads(min(4, os.cpu_count() or 4))
data = train_v90.PreparedDatasetV90(WORK_DIR, max_peaks=CFG["max_peaks"])
val_cands = train_v90.build_val_candidates(data, CFG)
log("VAL_CANDS built:", len(val_cands),
    "NP:", sum(v["is_np"] for v in val_cands.values()),
    "E180:", sum(not v["is_np"] for v in val_cands.values()),
    "Isomer>=5:", sum(v["same_formula_decoys"] >= 5 for v in val_cands.values()))

# 4. Arm A: Exact legacy v80 baseline (40 epochs x 500 steps)
log("=== START ARM A: Legacy v80 baseline (40 ep x 500 steps) ===")
t_a = time.time()
v80_res, v80_scores = train_v90.train_v80_baseline(
    data, val_cands, OUT_DIR, device, epochs=40, steps_per_epoch=500, seed=CFG["seed"]
)
v80_elapsed = round(time.time() - t_a, 2)
log("ARM A DONE in", v80_elapsed, "s | v80 best overall MRR@25:", v80_res["best_mrr25"])

# 5. Arm B: Scorer v90 pilot (40 epochs x 500 steps)
log("=== START ARM B: Scorer v90 pilot (40 ep x 500 steps) ===")
t_b = time.time()
v90_res, v90_scores = train_v90.train_v90_stage(
    data, CFG, OUT_DIR, device, refit=False, val_cands=val_cands, epochs=40
)
v90_elapsed = round(time.time() - t_b, 2)
log("ARM B DONE in", v90_elapsed, "s | v90 best overall MRR@25:", v90_res["best_val_mrr25"])

# 6. Ensemble evaluation: per-query z-normalized blend of v80 + v90
def _z(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() or 1.0)

ens_results = {}
for w90 in (0.5, 0.7, 0.85):
    ens_map = {i: (1.0 - w90) * _z(v80_scores[i]) + w90 * _z(v90_scores[i]) for i in val_cands}
    ens_results[f"w90_{w90:.2f}"] = train_v90.summarize_val_scores(val_cands, ens_map)

# 7. Inference latency benchmark (CPU & GPU)
latency = train_v90.benchmark_inference_latency(CFG, OUT_DIR / "best_validation_model.pt", data)
log("LATENCY:", json.dumps(latency))

summary = {
    "status": "BENCHMARK_COMPLETE",
    "elapsed_total_s": round(time.time() - T0, 2),
    "data_audit_summary": {
        "kept_molecules": audit["kept_molecules_with_spectra"],
        "excluded_molecules_zero_leak": audit["excluded_molecules_zero_leak"],
        "train_molecules": audit["train_molecules_with_spectra"],
        "val_molecules": audit["val_molecules_with_spectra"],
        "adduct_known_rate_v80": audit["adduct_known_rate_v80"],
        "adduct_known_rate_v90": audit["adduct_known_rate_v90"],
    },
    "v80_baseline": {
        "elapsed_s": v80_elapsed,
        "best_metrics": v80_res["best_metrics"],
    },
    "v90_pilot": {
        "elapsed_s": v90_elapsed,
        "best_epoch": v90_res["best_epoch"],
        "best_metrics": v90_res["best_metrics"],
    },
    "delta_v90_minus_v80": {
        k: round(v90_res["best_metrics"][k]["mrr25"] - v80_res["best_metrics"][k]["mrr25"], 6)
        for k in v80_res["best_metrics"]
        if v80_res["best_metrics"][k]["mrr25"] is not None
    },
    "ensemble_v80_v90": ens_results,
    "inference_latency": latency,
}
(OUT_DIR / "benchmark_result.json").write_text(json.dumps(summary, indent=2) + "\n")
log("BENCHMARK_SUMMARY:", json.dumps(summary, indent=2))

# Clean temp cache so working directory stays compact
shutil.rmtree(WORK_DIR, ignore_errors=True)
shutil.rmtree(SRC_DIR, ignore_errors=True)
log("ALL_DONE")
'''


def build(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for name in MODULES:
        src = (HERE / name).read_bytes()
        compile(src, name, "exec")
        embedded[name] = base64.b64encode(zlib.compress(src, level=9)).decode("ascii")
    entry = f"EMBEDDED_MODULES = {embedded!r}\n\n" + RUNNER
    compile(entry, SLUG, "exec")
    (out_dir / "run.py").write_text(entry)
    meta = {
        "id": f"{OWNER}/{SLUG}",
        "title": SLUG,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel/1",
            "aryanawasthiteykik/casmi26-e180-not-in-train/2",
        ],
        "kernel_sources": [
            "zhuating/enveda-075-e180121-v80-source-held/1",
            "ccjjllt/enveda-075-e18096-v80-source-held/1",
            "jiyujia/enveda-075-native-head-training-roster-labels/1",
            "jiyujia/enveda-075-riken-pc-guard-identity-audit/2",
            "jiyujia/enveda-075b-external-massbank-202611/1",
        ],
        "docker_image": DOCKER_IMAGE,
        "machine_shape": "NvidiaTeslaT4",
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Packaged {SLUG} ({len(entry)} bytes) into {out_dir}")


if __name__ == "__main__":
    build(Path("/tmp/subC_bench_pkg"))
