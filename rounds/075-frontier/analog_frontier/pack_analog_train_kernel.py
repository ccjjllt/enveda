"""Packager for the reproducible Kaggle 4-Core CPU Analog Ranker Training Kernel.

Packages `analog_core.py`, `analog_gen.py`, `analog_fpnet.py`, `frag_rescore.py`, and
`train_analog_ranker.py` into a self-contained offline CPU script kernel (`enable_gpu: false`,
`enable_internet: false`) mounting ONLY permitted open datasets & competition data.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
MODULES = (
    "analog_core.py",
    "analog_gen.py",
    "analog_fpnet.py",
    "frag_rescore.py",
    "train_analog_ranker.py",
)

RUNNER = r'''"""Offline Kaggle CPU entry for reproducible Class-3 Analog Ranker training."""
import base64, os, shutil, subprocess, sys, threading, time, zlib
from pathlib import Path

T0 = time.time()
def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)

def _heartbeat():
    while True:
        time.sleep(180)
        log("HEARTBEAT")
threading.Thread(target=_heartbeat, daemon=True).start()

log("ENV python", sys.version.split()[0], "| cpus:", os.cpu_count())

# 1. Install official RDKit 2026.03.3 wheel BEFORE importing RDKit or launching trainer
try:
    from rdkit import rdBase
    need_install = rdBase.rdkitVersion != "2026.03.3"
except ImportError:
    need_install = True
if need_install:
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(Path("/kaggle/input").rglob(f"rdkit-2026.3.3-{tag}-*.whl")) or sorted(
        Path("/kaggle/input").rglob("rdkit-*.whl")
    )
    assert wheels, "RDKit 2026.03.3 wheel missing under /kaggle/input"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
log("RDKit verified:", rdBase.rdkitVersion)

# 2. Materialize embedded pure-Python modules into a writable temp directory
SRC = Path("/tmp/analog_src")
if SRC.exists():
    shutil.rmtree(SRC)
SRC.mkdir(parents=True, exist_ok=True)
for fname, b64 in EMBEDDED_MODULES.items():
    (SRC / fname).write_bytes(zlib.decompress(base64.b64decode(b64)))

# 3. Execute train_analog_ranker.py
cmd = [sys.executable, "-u", str(SRC / "train_analog_ranker.py")]
log("Launching:", " ".join(cmd))
subprocess.run(cmd, check=True)
log("KAGGLE_ANALOG_TRAIN_DONE")
'''


def build(out_dir: Path, owner: str = "ccjjllt", slug: str = "enveda-075-analog-ranker-train") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded: dict[str, str] = {}
    for name in MODULES:
        raw = (HERE / name).read_bytes()
        compile(raw, name, "exec")
        embedded[name] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")

    entry = f"EMBEDDED_MODULES = {embedded!r}\n\n" + RUNNER
    compile(entry, slug, "exec")
    (out_dir / "run.py").write_text(entry, encoding="utf-8")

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
            "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
            "dmitriigluzdov/casmi26-fold-safe-fpnet",
            "metric/rdkit-2026-3-3-wheel",
        ],
        "kernel_sources": [],
        "docker_image": CPU_IMAGE,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"id": meta["id"], "run_bytes": len(entry), "out_dir": str(out_dir)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("/tmp/g1_analog_train_pkg"))
    ap.add_argument("--owner", default="ccjjllt")
    ap.add_argument("--slug", default="enveda-075-analog-ranker-train")
    args = ap.parse_args()
    print(json.dumps(build(args.out, owner=args.owner, slug=args.slug), indent=2))
