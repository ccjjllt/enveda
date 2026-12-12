"""Package SpecGraphX-AllAdduct into a self-contained Kaggle T4x2 GPU training script."""
from __future__ import annotations

import argparse
import base64
import json
import lzma
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-w174-specgraphx-alladduct"
GPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

ENTRY_TEMPLATE = '''import base64, lzma, os, subprocess, sys
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working/sgx_code")
WORK.mkdir(parents=True, exist_ok=True)
OUT = Path("/kaggle/working/sgx_out")
OUT.mkdir(parents=True, exist_ok=True)

try:
    from rdkit import rdBase
    rk_ver = rdBase.rdkitVersion
except ImportError:
    rk_ver = None
if rk_ver != "2026.03.3":
    if os.environ.get("SGX_RDKIT_RESTARTED"):
        raise RuntimeError(f"Expected RDKit 2026.03.3, got {rk_ver}")
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = next(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(whl)], check=True)
    os.environ["SGX_RDKIT_RESTARTED"] = "1"
    os.execv(sys.executable, [sys.executable, __file__])

PAYLOADS = __PAYLOADS__
for name, b85 in PAYLOADS.items():
    (WORK / name).write_bytes(lzma.decompress(base64.b85decode(b85)))

sys.path.insert(0, str(WORK))
if __name__ == "__main__":
    import train_specgraphx_alladduct as tr

    sys.argv = [
        "train_specgraphx_alladduct.py",
        "--data-dir", str(INPUT),
        "--save-dir", str(OUT),
        "--epochs", str(__EPOCHS__),
        "--batch-size", str(__BATCH_SIZE__),
        "--k-cands", str(__K_CANDS__),
        "--lr", str(__LR__),
        "--amp",
    ]
    tr.main()
'''


def build(out_dir: Path, owner: str = "zhuating", shard_kernel: str = "zhuating/enveda-075-wave170-leakfree-shards/2",
          epochs: int = 6, batch_size: int = 64, k_cands: int = 17, lr: float = 3e-4, machine_shape: str = "NvidiaTeslaT4") -> None:
    payloads = {}
    for fname in ("specgraphx_model.py", "train_specgraphx_alladduct.py"):
        raw = (HERE / fname).read_bytes()
        payloads[fname] = base64.b85encode(lzma.compress(raw)).decode()

    code = (ENTRY_TEMPLATE
            .replace("__PAYLOADS__", repr(payloads))
            .replace("__EPOCHS__", str(epochs))
            .replace("__BATCH_SIZE__", str(batch_size))
            .replace("__K_CANDS__", str(k_cands))
            .replace("__LR__", repr(lr)))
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
        "machine_shape": machine_shape,
        "dataset_sources": ["metric/rdkit-2026-3-3-wheel/1"],
        "kernel_sources": [shard_kernel],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Built:", meta["id"], sha256(code.encode()).hexdigest(), "len=", len(code))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True, dest="out_dir")
    p.add_argument("--owner", default="zhuating")
    p.add_argument("--shard-kernel", default="zhuating/enveda-075-wave170-leakfree-shards/2")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--k-cands", type=int, default=17)
    p.add_argument("--lr", type=float, default=3e-4)
    build(**vars(p.parse_args()))
