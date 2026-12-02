"""Reproducible Kaggle Offline GPU Kernel Packager for Scorer v91.

Packages features_v90.py, model_v90.py, inference_v90.py, prepare_v91.py, train_v91.py, run_colab_v91.py
mounting ONLY the 3 permitted open data sources (train.parquet, MassBank-harmonized, GNPS-full)
and metric/rdkit-2026-3-3-wheel so Scorer v91 weights are 100% reproducible on Kaggle offline T4.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
MODULES = ("features_v90.py", "model_v90.py", "inference_v90.py", "prepare_v91.py", "train_v91.py", "run_colab_v91.py")

RUNNER = r'''"""Reproducible Kaggle Offline GPU Training Entry for Scorer v91 (3 permitted sources, zero NIST)."""
import base64, os, shutil, subprocess, sys, threading, time, zlib
from pathlib import Path

T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def heartbeat():
    while True:
        time.sleep(180)
        log("HEARTBEAT")
threading.Thread(target=heartbeat, daemon=True).start()

gpu_info = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
log("ENV python", sys.version.split()[0], "| cpus:", os.cpu_count(), "| gpu:", gpu_info or "NONE")
assert "GPU" in gpu_info, f"GPU required, got {gpu_info}"

try:
    from rdkit import rdBase
    need_install = rdBase.rdkitVersion != "2026.03.3"
except ImportError:
    need_install = True
if need_install:
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whls = sorted(Path("/kaggle/input").rglob(f"rdkit-2026.3.3-{tag}-*.whl")) or sorted(Path("/kaggle/input").rglob("rdkit-*.whl"))
    assert whls, "RDKit 2026.03.3 wheel missing"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(whls[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
log("RDKit verified:", rdBase.rdkitVersion)

SRC = Path("/kaggle/working/v91_src")
SRC.mkdir(parents=True, exist_ok=True)
for fname, b64 in EMBEDDED_MODULES.items():
    (SRC / fname).write_bytes(zlib.decompress(base64.b64decode(b64)))

out_dir = "/kaggle/working/casmi_spectrum_model_v90" if RUN_CFG["mode"] == "full" else "/kaggle/working/v91_benchmark"
cmd = [
    sys.executable, "-u", str(SRC / "run_colab_v91.py"),
    "--mode", RUN_CFG["mode"],
    "--data-root", "/kaggle/input",
    "--no-mol-cache",
    "--work-dir", "/tmp/v91_work",
    "--out-dir", out_dir,
    "--variant-name", RUN_CFG["variant_name"],
    "--seed", str(RUN_CFG["seed"]),
    "--batch-size", str(RUN_CFG["batch_size"]),
    "--hard-negatives", str(RUN_CFG["hard_negatives"]),
    "--same-formula-neg-cap", str(RUN_CFG["same_formula_neg_cap"]),
    "--epochs", str(RUN_CFG["epochs"]),
    "--refit-epochs", str(RUN_CFG["refit_epochs"]),
    "--steps-per-epoch", str(RUN_CFG["steps_per_epoch"]),
    "--val-every", str(RUN_CFG["val_every"]),
    "--max-hours", str(RUN_CFG["max_hours"]),
    "--holdout-frac", str(RUN_CFG["holdout_frac"]),
]
log("Launching:", " ".join(cmd))
subprocess.run(cmd, check=True)
shutil.rmtree("/tmp/v91_work", ignore_errors=True)
shutil.rmtree(SRC, ignore_errors=True)
log("KAGGLE_V91_RUNNER_DONE")
'''


def build(
    out_dir: Path,
    owner: str,
    slug: str,
    mode: str = "full",
    batch_size: int = 96,
    hard_negatives: int = 32,
    same_formula_neg_cap: int = 20,
    epochs: int = 40,
    refit_epochs: int = 75,
    steps_per_epoch: int = 450,
    val_every: int = 5,
    max_hours: float = 5.5,
    holdout_frac: float = 0.46,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for name in MODULES:
        src = (HERE / name).read_bytes()
        compile(src, name, "exec")
        embedded[name] = base64.b64encode(zlib.compress(src, level=9)).decode("ascii")
    run_cfg = {
        "mode": mode,
        "variant_name": "v91-nl-open-full" if mode == "full" else "v91-nl-open-bench",
        "seed": 20261202,
        "batch_size": int(batch_size),
        "hard_negatives": int(hard_negatives),
        "same_formula_neg_cap": int(same_formula_neg_cap),
        "epochs": int(epochs),
        "refit_epochs": int(refit_epochs),
        "steps_per_epoch": int(steps_per_epoch),
        "val_every": int(val_every),
        "max_hours": float(max_hours),
        "holdout_frac": float(holdout_frac),
    }
    entry = f"EMBEDDED_MODULES = {embedded!r}\nRUN_CFG = {run_cfg!r}\n\n" + RUNNER
    compile(entry, slug, "exec")
    (out_dir / "run.py").write_text(entry)
    dataset_sources = [
        "metric/rdkit-2026-3-3-wheel/1",
        "samartalwar/casmi-2026-spectral-library-massbankharmonized/1",
        "taeyangg4/casmi26-extlib-gnps-full/1",
    ]
    kernel_sources: list[str] = []
    if mode == "benchmark":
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
    print(f"Packaged {owner}/{slug} ({mode}, {len(entry)} bytes) into {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--owner", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--mode", choices=("benchmark", "full"), default="full")
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--hard-negatives", type=int, default=32)
    ap.add_argument("--same-formula-neg-cap", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--refit-epochs", type=int, default=75)
    ap.add_argument("--steps-per-epoch", type=int, default=450)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--max-hours", type=float, default=5.5)
    ap.add_argument("--holdout-frac", type=float, default=0.46)
    a = ap.parse_args()
    build(
        a.out, a.owner, a.slug, a.mode,
        a.batch_size, a.hard_negatives, a.same_formula_neg_cap,
        a.epochs, a.refit_epochs, a.steps_per_epoch, a.val_every,
        a.max_hours, a.holdout_frac,
    )
