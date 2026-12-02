"""Packager for the Part-2 5-Panel Zero-Leak Analog v1 vs v2 Multi-Library CPU Evaluation Kernel on jiyujia."""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
MODULES = (
    "analog_core_v2.py",
    "analog_gen.py",
    "analog_fpnet.py",
    "frag_rescore.py",
    "eval_analog_multilib_5panel.py",
)

RUNNER = r'''"""Offline Kaggle CPU entry for 5-Panel Zero-Leak Analog v1 vs v2 Multi-Library Evaluation."""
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
    assert wheels, "RDKit 2026.03.3 wheel missing"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
log("RDKit verified:", rdBase.rdkitVersion)

SRC = Path("/tmp/analog_v2_eval_src")
if SRC.exists():
    shutil.rmtree(SRC)
SRC.mkdir(parents=True, exist_ok=True)
for fname, b64 in EMBEDDED_MODULES.items():
    (SRC / fname).write_bytes(zlib.decompress(base64.b64decode(b64)))

cmd = [sys.executable, "-u", str(SRC / "eval_analog_multilib_5panel.py")]
log("Launching:", " ".join(cmd))
subprocess.run(cmd, check=True)
log("KAGGLE_ANALOG_V2_EVAL_DONE")
'''


def build(
    out_dir: Path,
    owner: str = "jiyujia",
    slug: str = "enveda-075-analog-v2-multilib-eval",
    ranker_source_type: str = "dataset",
    ranker_source_ref: str = "zhuating/enveda-075-analog-bundle-v1",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded: dict[str, str] = {}
    for name in MODULES:
        raw = (HERE / name).read_bytes()
        compile(raw, name, "exec")
        embedded[name] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")

    entry = f"EMBEDDED_MODULES = {embedded!r}\n\n" + RUNNER
    compile(entry, slug, "exec")
    (out_dir / "run.py").write_text(entry, encoding="utf-8")

    dataset_sources = [
        "metric/rdkit-2026-3-3-wheel/1",
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
        "dmitriigluzdov/casmi26-fold-safe-fpnet",
        "samartalwar/casmi-2026-spectral-library-massbankharmonized/1",
        "taeyangg4/casmi26-extlib-gnps-full/1",
        "aryanawasthiteykik/casmi26-e180-not-in-train/2",
    ]
    kernel_sources = [
        "zhuating/enveda-075-e180121-v80-source-held/1",
        "ccjjllt/enveda-075-e18096-v80-source-held/1",
        "qingyu1232/enveda-075-pluskal-v80-source-held/1",
        "jiyujia/enveda-075-riken-pc-guard-v80-archive/1",
        "jiyujia/enveda-075-riken-pc-guard-blind-score/1",
        "ccjjllt/enveda-075-0511-mb110-native-top5/1",
        "jiyujia/enveda-075-native-head-training-roster-labels/1",
        "jiyujia/enveda-075b-external-massbank-202611/1",
    ]
    if ranker_source_type == "dataset":
        dataset_sources.append(ranker_source_ref)
    else:
        kernel_sources.append(ranker_source_ref)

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
        "dataset_sources": dataset_sources,
        "kernel_sources": kernel_sources,
        "docker_image": CPU_IMAGE,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"id": meta["id"], "run_bytes": len(entry), "out_dir": str(out_dir)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("/tmp/g1_analog_v2_eval_pkg"))
    ap.add_argument("--owner", default="jiyujia")
    ap.add_argument("--slug", default="enveda-075-analog-v2-multilib-eval")
    ap.add_argument("--ranker-source-type", default="dataset", choices=("dataset", "kernel"))
    ap.add_argument("--ranker-source-ref", default="zhuating/enveda-075-analog-bundle-v1")
    args = ap.parse_args()
    print(
        json.dumps(
            build(
                args.out,
                owner=args.owner,
                slug=args.slug,
                ranker_source_type=args.ranker_source_type,
                ranker_source_ref=args.ranker_source_ref,
            ),
            indent=2,
        )
    )
