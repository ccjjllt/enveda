"""Package offline Kaggle training for Scorer v92-GraphSpec.

The job uses the pre-built identity- and scaffold-held three-source corpus
(`jiyujia/enveda-075-v92-prepared-corpus`, 190,547 molecules / 1,061,602 spectra) and
producing a drop-in `ScorerV90` checkpoint directory at `/kaggle/working/`:
  - `features_v90.py`, `model_v90.py`, `inference_v90.py`
  - `best_validation_model.pt`, `final_model.pt`
  - `config.json`, `config_used.json`, `training_result.json`, `sha256.json`

Directly mountable in Sovereign v94/v95 via:
  --xfm-scorer-ref jiyujia/enveda-075-v92-graph-train-t4 --xfm-scorer-source-type kernel
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS_TAR_SHA256 = "6cdf52e974ec5f40a3e9bc16f648d89e49a2258a3e8bc104e177466ee4b70edb"
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
MODULES = (
    "features_v90.py",
    "model_v90.py",
    "inference_v90.py",
    "prepare_v92.py",
    "train_v92.py",
    "run_colab_v92.py",
)
BANNED_TOKENS = ("bgunshui", "scorer-v2-model", "vtpid", "nakhun", "prvsiyan")

TRAIN_RUNNER = r'''"""Offline Kaggle trainer for Scorer v92-GraphSpec."""
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zlib
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/tmp/work_v92g")
SRC = Path("/tmp/v92g_src")
OUT = Path("/kaggle/working")


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# 1. Install RDKit 2026.03.3 wheel if missing/mismatched
try:
    from rdkit import rdBase
    need_rdkit = rdBase.rdkitVersion != "2026.03.3"
except ImportError:
    need_rdkit = True
if need_rdkit:
    if os.environ.get("ENVEDA_GRAPH_RDKIT_READY"):
        raise RuntimeError("RDKit 2026.03.3 did not load after installing the matching wheel")
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whls = sorted(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl"))
    assert whls, f"Missing RDKit 2026.03.3 wheel under {INPUT}"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(whls[0])], check=True)
    os.environ["ENVEDA_GRAPH_RDKIT_READY"] = "1"
    os.execv(sys.executable, [sys.executable, __file__])
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
log("RDKit verified:", rdBase.rdkitVersion)

# 2. Verify SHA256 & extract pre-built zero-leak work_v92g.tar.gz
tar_hits = sorted(INPUT.rglob("work_v92g.tar.gz"), key=lambda p: len(p.parts))
assert tar_hits, f"Missing work_v92g.tar.gz under {INPUT}"
tar_path = tar_hits[0]
h = hashlib.sha256()
with tar_path.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
actual_sha = h.hexdigest()
assert actual_sha == EXPECTED_CORPUS_SHA256, f"Corpus SHA256 mismatch: {actual_sha} vs {EXPECTED_CORPUS_SHA256}"
log(f"Verified {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB, sha={actual_sha[:12]})")

shutil.rmtree(WORK, ignore_errors=True)
WORK.mkdir(parents=True, exist_ok=True)
with tarfile.open(tar_path, "r:gz") as tf:
    try:
        tf.extractall(WORK, filter="data")
    except TypeError:
        tf.extractall(WORK)
assert (WORK / "data_audit.json").is_file() and (WORK / "peaks_raw.bin").is_file()
log("Extracted corpus cleanly to", WORK)

# 3. Materialize Scorer v92-GraphSpec source modules
SRC.mkdir(parents=True, exist_ok=True)
for fn, zb in EMBEDDED_MODULES.items():
    (SRC / fn).write_bytes(zlib.decompress(base64.b64decode(zb)))

# 4. Launch training via the shared runtime entry point.
cmd = [
    sys.executable,
    str(SRC / "run_colab_v92.py"),
    "--mode", "train",
    "--skip-prep-if-exists",
    "--work-dir", str(WORK),
    "--out-dir", str(OUT),
    "--data-root", str(INPUT),
    "--no-mol-cache",
    "--device", str(TRAIN_CFG["device"]),
    "--variant-name", str(TRAIN_CFG["variant_name"]),
    "--seed", str(TRAIN_CFG["seed"]),
    "--epochs", str(TRAIN_CFG["epochs"]),
    "--batch-size", str(TRAIN_CFG["batch_size"]),
    "--steps-per-epoch", str(TRAIN_CFG["steps_per_epoch"]),
    "--warmup-epochs", str(TRAIN_CFG["warmup_epochs"]),
    "--hard-negatives", str(TRAIN_CFG["hard_negatives"]),
    "--same-formula-neg-cap", str(TRAIN_CFG["same_formula_neg_cap"]),
    "--lr", str(TRAIN_CFG["lr"]),
    "--val-every", str(TRAIN_CFG["val_every"]),
    "--max-validation-molecules", str(TRAIN_CFG["max_validation_molecules"]),
    "--max-hours", str(TRAIN_CFG["max_hours"]),
]
if INIT_CHECKPOINT is not None:
    parent_ref, expected_digest = INIT_CHECKPOINT
    slug = parent_ref.split("/")[1]
    paths = [path for path in INPUT.rglob("best_validation_model.pt") if slug in path.parts]
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one parent checkpoint from {parent_ref}: {paths}")
    checkpoint, = paths
    with checkpoint.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected_digest:
            raise ValueError(f"Checkpoint {parent_ref} differs from its recorded digest")
    cmd.extend(["--init-checkpoint", str(checkpoint)])
log("Launching:", " ".join(cmd))
subprocess.run(cmd, check=True)

# 5. Retain the CPU checkpoint for continuation and publish the inference alias.
resume_pt = OUT / "resume_state.pt"
if TRAIN_CFG["device"] == "cuda" and resume_pt.is_file():
    resume_pt.unlink()
best_pt = OUT / "best_validation_model.pt"
final_pt = OUT / "final_model.pt"
assert best_pt.is_file(), "Missing best_validation_model.pt after training"
if not final_pt.is_file():
    shutil.copy2(best_pt, final_pt)
log("KAGGLE_V92_TRAIN_DONE", {k: v["bytes"] for k, v in json.loads((OUT / "sha256.json").read_text()).items()})
'''


def build(
    out_dir: Path,
    owner: str = "jiyujia",
    slug: str = "enveda-075-v92-graph-train-t4",
    machine_shape: str = "NvidiaTeslaT4",
    variant_name: str = "v92-graphspec",
    seed: int = 20261203,
    epochs: int = 16,
    batch_size: int = 64,
    steps_per_epoch: int = 400,
    hard_negatives: int = 20,
    same_formula_neg_cap: int = 12,
    lr: float = 5e-4,
    val_every: int = 2,
    max_hours: float = 8.2,
    device: str = "cuda",
    warmup_epochs: int = 2,
    max_validation_molecules: int = 1500,
    init_ref: str | None = None,
    init_sha256: str | None = None,
) -> dict:
    if (init_ref is None) != (init_sha256 is None):
        raise ValueError("Pass both the parent checkpoint reference and its SHA-256")
    initial = None
    if init_ref is not None:
        if len(init_sha256) != 64 or any(c not in "0123456789abcdef" for c in init_sha256):
            raise ValueError("Invalid parent checkpoint SHA-256")
        initial = (init_ref, init_sha256)
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for fn in MODULES:
        raw = (HERE / fn).read_bytes()
        compile(raw, fn, "exec")
        low = raw.decode("utf-8", errors="ignore").lower()
        for tok in BANNED_TOKENS:
            if tok in low:
                raise ValueError(f"FORBIDDEN token {tok!r} in {fn}")
        embedded[fn] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")

    train_cfg = {
        "variant_name": str(variant_name),
        "device": device,
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "steps_per_epoch": int(steps_per_epoch),
        "warmup_epochs": int(warmup_epochs),
        "hard_negatives": int(hard_negatives),
        "same_formula_neg_cap": int(same_formula_neg_cap),
        "lr": float(lr),
        "val_every": int(val_every),
        "max_validation_molecules": int(max_validation_molecules),
        "max_hours": float(max_hours),
    }
    entry = (
        f"EXPECTED_CORPUS_SHA256 = {CORPUS_TAR_SHA256!r}\n"
        f"TRAIN_CFG = {train_cfg!r}\n"
        f"INIT_CHECKPOINT = {initial!r}\n"
        f"EMBEDDED_MODULES = {embedded!r}\n\n"
        + TRAIN_RUNNER
    )
    compile(entry, slug, "exec")
    (out_dir / "run.py").write_text(entry)

    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": device == "cuda",
        "enable_tpu": False,
        "enable_internet": False,
        "competition_sources": [],
        "dataset_sources": ["metric/rdkit-2026-3-3-wheel/1"],
        "kernel_sources": ["jiyujia/enveda-075-v92-prepared-corpus"],
    }
    if device == "cuda":
        meta["machine_shape"] = machine_shape
    else:
        meta["docker_image"] = CPU_IMAGE
    if initial is not None:
        meta["kernel_sources"].append(init_ref)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {
        "id": meta["id"],
        "enable_gpu": meta["enable_gpu"],
        "machine_shape": meta.get("machine_shape"),
        "run_bytes": len(entry),
        "banned_tokens_found": 0,
        "train_cfg": train_cfg,
        "out_dir": str(out_dir),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--owner", default="jiyujia")
    ap.add_argument("--slug", default="enveda-075-v92-graph-train-t4")
    ap.add_argument("--machine-shape", default="NvidiaTeslaT4")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--variant-name", default="v92-graphspec")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--hard-negatives", type=int, default=20)
    ap.add_argument("--same-formula-neg-cap", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--val-every", type=int, default=2)
    ap.add_argument("--max-validation-molecules", type=int, default=1500)
    ap.add_argument("--max-hours", type=float, default=8.2)
    ap.add_argument("--init-ref")
    ap.add_argument("--init-sha256")
    args = ap.parse_args()
    print(
        json.dumps(
            build(
                args.out,
                owner=args.owner,
                slug=args.slug,
                machine_shape=args.machine_shape,
                device=args.device,
                variant_name=args.variant_name,
                seed=args.seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                steps_per_epoch=args.steps_per_epoch,
                warmup_epochs=args.warmup_epochs,
                hard_negatives=args.hard_negatives,
                same_formula_neg_cap=args.same_formula_neg_cap,
                lr=args.lr,
                val_every=args.val_every,
                max_validation_molecules=args.max_validation_molecules,
                init_ref=args.init_ref,
                init_sha256=args.init_sha256,
                max_hours=args.max_hours,
            ),
            indent=2,
        )
    )
