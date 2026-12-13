"""Package GraphSpecFormer into a self-contained Kaggle GPU training script."""
from __future__ import annotations

import argparse
import base64
import json
import lzma
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SLUG = "enveda-075-w195c-gsf-seed1337"
GPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

ENTRY_TEMPLATE = '''import base64, lzma, os, subprocess, sys
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working/gsf_code")
WORK.mkdir(parents=True, exist_ok=True)
OUT = Path("/kaggle/working/gsf_out")
OUT.mkdir(parents=True, exist_ok=True)

try:
    from rdkit import rdBase
    rk_ver = rdBase.rdkitVersion
except ImportError:
    rk_ver = None
if rk_ver != "2026.03.3":
    if os.environ.get("GSF_RDKIT_RESTARTED"):
        raise RuntimeError(f"Expected RDKit 2026.03.3, got {rk_ver}")
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = next(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(whl)], check=True)
    os.environ["GSF_RDKIT_RESTARTED"] = "1"
    os.execv(sys.executable, [sys.executable, __file__])

PAYLOADS = __PAYLOADS__
for name, b85 in PAYLOADS.items():
    (WORK / name).write_bytes(lzma.decompress(base64.b85decode(b85)))

data_file = next(INPUT.rglob("alladduct_train_600k.parquet"))
data_dir = data_file.parent

sys.path.insert(0, str(WORK))
if __name__ == "__main__":
    import train_graphspecformer_h100 as tr

    sys.argv = [
        "train_graphspecformer_h100.py",
        "--data-dir", str(data_dir),
        "--save-dir", str(OUT),
        "--epochs", str(__EPOCHS__),
        "--batch-size", str(__BATCH_SIZE__),
        "--lr", str(__LR__),
        "--min-lr", str(__MIN_LR__),
        "--weight-decay", str(__WEIGHT_DECAY__),
        "--seed", str(__SEED__),
        "--max-hours", str(__MAX_HOURS__),
    ]
    tr.main()
'''


def build(
    out_dir: Path,
    owner: str = "qingyu1232",
    slug: str = DEFAULT_SLUG,
    shard_kernel: str = "zhuating/enveda-075-wave170-leakfree-shards/2",
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 0.00035,
    min_lr: float = 0.000015,
    weight_decay: float = 0.02,
    seed: int = 1337,
    max_hours: float = 8.2,
    machine_shape: str = "NvidiaTeslaT4",
) -> None:
    """Build self-contained Kaggle GraphSpecFormer training package (does not push)."""
    payloads = {}
    for fname in ("specgraphx_model.py", "graphspecformer_model.py", "train_graphspecformer_h100.py"):
        raw = (HERE / fname).read_bytes()
        payloads[fname] = base64.b85encode(lzma.compress(raw)).decode()

    code = (
        ENTRY_TEMPLATE
        .replace("__PAYLOADS__", repr(payloads))
        .replace("__EPOCHS__", str(epochs))
        .replace("__BATCH_SIZE__", str(batch_size))
        .replace("__LR__", repr(lr))
        .replace("__MIN_LR__", repr(min_lr))
        .replace("__WEIGHT_DECAY__", repr(weight_decay))
        .replace("__SEED__", str(seed))
        .replace("__MAX_HOURS__", repr(max_hours))
    )
    compile(code, slug, "exec")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.py").write_text(code)
    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "language": "python",
        "kernel_type": "script",
        "code_file": "run.py",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "docker_image": GPU_IMAGE,
        "machine_shape": machine_shape,
        "dataset_sources": ["metric/rdkit-2026-3-3-wheel/1"],
        "kernel_sources": [shard_kernel],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Built:", meta["id"], sha256(code.encode()).hexdigest(), "len=", len(code))


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True, dest="out_dir")
    p.add_argument("--owner", default="qingyu1232")
    p.add_argument("--slug", default=DEFAULT_SLUG)
    p.add_argument("--shard-kernel", default="zhuating/enveda-075-wave170-leakfree-shards/2")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.00035)
    p.add_argument("--min-lr", type=float, default=0.000015)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--max-hours", type=float, default=8.2)
    p.add_argument("--machine-shape", default="NvidiaTeslaT4")
    build(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
