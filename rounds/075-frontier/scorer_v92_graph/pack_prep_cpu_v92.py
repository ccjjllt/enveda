"""0.00h-GPU Kaggle 4-Core CPU Dataset Prep Packager for Scorer v92-GraphSpec.

Runs prepare_v92.prepare_v92() on 4-core CPU (0.00h GPU, 30 GB RAM, local mounts)
with strict zero-leak exclusions across enveda-180 + ALL 5 panels + BioExtract-MA200,
exporting /kaggle/working/data_audit.json and /kaggle/working/work_v92g.tar.gz so Colab T4
training can start at ~100% GPU utilization within 90s of VM boot.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
MODULES = ("features_v90.py", "prepare_v92.py")

PREP_RUNNER = r'''"""0.00h-GPU Kaggle 4-Core CPU Data Preparation for Scorer v92-GraphSpec."""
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
OUT = Path("/kaggle/working")
SRC = Path("/tmp/v92_src")
WORK = Path("/tmp/work_v92g")


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# 1. Verify RDKit 2026.03.3 wheel before any RDKit import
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

# 2. Materialize features_v90.py & prepare_v92.py
SRC.mkdir(parents=True, exist_ok=True)
for fn, zb in EMBEDDED_MODULES.items():
    (SRC / fn).write_bytes(zlib.decompress(base64.b64decode(zb)))
sys.path.insert(0, str(SRC))

import prepare_v92  # noqa: E402

train_hits = sorted(INPUT.rglob("train.parquet"))
assert train_hits, f"train.parquet not found under {INPUT}"
shutil.rmtree(WORK, ignore_errors=True)
WORK.mkdir(parents=True, exist_ok=True)

cfg = {
    "model_version": "v90",
    "arch_version": "v92_graphspec",
    "variant_name": "v92-graphspec",
    "zero_leak_exclude": True,
    "require_all_panel_exclusions": True,
    "include_massbank": True,
    "include_gnps": True,
    "seed": 20261203,
    "train_path": str(train_hits[0]),
    "input_root": str(INPUT),
    "work": str(WORK),
    "mol_cache_dir": None,
    "prep_workers": min(4, os.cpu_count() or 4),
    "max_atoms": 96,
    "max_peaks": 128,
    "min_peaks": 3,
    "val_fraction": 0.08,
}

log("Starting prepare_v92 on CPU...")
audit = prepare_v92.prepare_v92(cfg)
assert audit.get("scaffold_disjoint_verified") is True, "Scaffold disjoint check failed"
excl = audit.get("exclusions") or {}
for req_k in (
    "e180_not_in_train_all_keys",
    "e180121",
    "e18096",
    "pluskal64",
    "riken80",
    "mb110",
    "bioextract_ma200",
):
    assert req_k in excl, f"Missing required zero-leak exclusion key: {req_k}"

shutil.copy2(WORK / "data_audit.json", OUT / "data_audit.json")
tar_path = OUT / "work_v92g.tar.gz"
t_tar0 = time.time()
with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
    for p in sorted(WORK.iterdir()):
        if p.is_file():
            tf.add(p, arcname=p.name)

h = hashlib.sha256()
with tar_path.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
archive_sha = h.hexdigest()
archive_bytes = tar_path.stat().st_size

# Update data_audit.json copy with archive metadata for clean verification
audit["archive"] = {
    "filename": tar_path.name,
    "bytes": int(archive_bytes),
    "sha256": archive_sha,
    "tar_seconds": round(time.time() - t_tar0, 2),
}
(OUT / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n")

shutil.rmtree(WORK, ignore_errors=True)
shutil.rmtree(SRC, ignore_errors=True)
log(
    "PREP_V92_DONE",
    json.dumps(
        {
            "bytes": archive_bytes,
            "mb": round(archive_bytes / (1024 * 1024), 2),
            "sha256": archive_sha,
            "elapsed_total_s": round(time.time() - T0, 2),
        }
    ),
)
'''


def build(out_dir: Path, owner: str = "jiyujia", slug: str = "enveda-075-v92-prepared-corpus") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for fn in MODULES:
        raw = (HERE / fn).read_bytes()
        compile(raw, fn, "exec")
        embedded[fn] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    entry = f"EMBEDDED_MODULES = {embedded!r}\n\n" + PREP_RUNNER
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
        "kernel_sources": [
            "zhuating/enveda-075-e180121-v80-source-held/1",
            "ccjjllt/enveda-075-e18096-v80-source-held/1",
            "jiyujia/enveda-075-native-head-training-roster-labels/1",
            "jiyujia/enveda-075-riken-pc-guard-identity-audit/2",
            "jiyujia/enveda-075b-external-massbank-202611/1",
            "ccjjllt/enveda-075-bioextract-ma200-labels/2",
        ],
        "docker_image": CPU_IMAGE,
    }
    assert meta["enable_gpu"] is False and meta["enable_tpu"] is False and meta["enable_internet"] is False
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"id": meta["id"], "enable_gpu": meta["enable_gpu"], "run_bytes": len(entry), "out_dir": str(out_dir)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--owner", default="jiyujia")
    ap.add_argument("--slug", default="enveda-075-v92-prepared-corpus")
    args = ap.parse_args()
    print(json.dumps(build(args.out, owner=args.owner, slug=args.slug), indent=2))
