"""Package FIORA-OS CASMI26 domain adaptation into a self-contained Kaggle GPU training script."""
from __future__ import annotations

import argparse
import base64
import json
import lzma
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-w175-fiora-casmi26-ft"
GPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

ENTRY_TEMPLATE = '''import base64, lzma, os, subprocess, sys
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working/fiora_code")
WORK.mkdir(parents=True, exist_ok=True)
OUT = Path("/kaggle/working/fiora_out")
OUT.mkdir(parents=True, exist_ok=True)

try:
    from rdkit import rdBase
    rk_ver = rdBase.rdkitVersion
except ImportError:
    rk_ver = None
if rk_ver != "2026.03.3":
    if os.environ.get("FIORA_RDKIT_RESTARTED"):
        raise RuntimeError(f"Expected RDKit 2026.03.3, got {rk_ver}")
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = next(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(whl)], check=True)
    os.environ["FIORA_RDKIT_RESTARTED"] = "1"
    os.execv(sys.executable, [sys.executable, __file__])

PAYLOADS = __PAYLOADS__
for name, b85 in PAYLOADS.items():
    (WORK / name).write_bytes(lzma.decompress(base64.b85decode(b85)))

sys.path.insert(0, str(WORK))

if __name__ == "__main__":
    import train_fiora_domain_adapt as tr

    sys.argv = [
        "train_fiora_domain_adapt.py",
        "--data-dir", str(INPUT),
        "--save-dir", str(OUT),
        "--epochs", str(__EPOCHS__),
        "--batch-size", str(__BATCH_SIZE__),
        "--lr", str(__LR__),
        "--anchor-lambda", str(__ANCHOR_LAMBDA__),
        "--max-train-rows", str(__MAX_TRAIN_ROWS__),
    ]
    tr.main()
'''


def build(
    out_dir: Path,
    owner: str = "zhuating",
    shard_kernel: str = "zhuating/enveda-075-wave170-leakfree-shards/2",
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1.5e-4,
    anchor_lambda: float = 1e-4,
    max_train_rows: int = 250000,
) -> None:
    raw = (HERE / "train_fiora_domain_adapt.py").read_bytes()
    payloads = {"train_fiora_domain_adapt.py": base64.b85encode(lzma.compress(raw)).decode()}

    code = (
        ENTRY_TEMPLATE
        .replace("__PAYLOADS__", repr(payloads))
        .replace("__EPOCHS__", str(epochs))
        .replace("__BATCH_SIZE__", str(batch_size))
        .replace("__LR__", repr(lr))
        .replace("__ANCHOR_LAMBDA__", repr(anchor_lambda))
        .replace("__MAX_TRAIN_ROWS__", str(max_train_rows))
    )
    compile(code, SLUG, "exec")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.py").write_text(code)
    meta = {
        "id": f"{owner}/{SLUG}",
        "title": SLUG,
        "language": "python",
        "kernel_type": "script",
        "code_file": "run.py",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "docker_image": GPU_IMAGE,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel/1",
            "ahmedberatozer/casmi26-fiora-os-v1",
        ],
        "kernel_sources": [shard_kernel],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Built:", meta["id"], sha256(code.encode()).hexdigest(), "len=", len(code))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True, dest="out_dir")
    p.add_argument("--owner", default="zhuating")
    p.add_argument("--shard-kernel", default="zhuating/enveda-075-wave170-leakfree-shards/2")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--anchor-lambda", type=float, default=1e-4)
    p.add_argument("--max-train-rows", type=int, default=250000)
    build(**vars(p.parse_args()))
