"""Build Kaggle submission notebook Wave-199:
Pure Cosmorin 0.532 + Full Rule-750330-clean ~1.12M External Spectral Library
+ Cell 16 apex_extlib_scores.json Tier-1/Tier-2 shield + Single-Pass pc_wide_lists.json
+ 5-Family Ensemble (2-Seed IsoRankX + 2-Seed SpecGraphX + GraphSpecFormer + Dual FIORA 70/30 + timsTOF-ICEBERG subprocess)
+ w199_4fam pc_wide Rescue at Slots 6..25.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_w192_0532_pcwide_3family import _compress_cell, patch_frozen_pc_wide_cell
from build_w196_keep1_3fam_pcwide import DEFAULT_COSMORIN_DUMP
from build_w197_extlib_keep1_3fam import patch_cell0_enable_extlib2, patch_cell16_extlib_full

DEFAULT_OWNER = "qingyu1232"
DEFAULT_SLUG = "enveda-075-w199-5fam-tims-extlib"
DEFAULT_OUT = Path("/private/tmp/work_m2/w199_qingyu")
RUNTIME_SRC = Path(__file__).resolve().parent / "w199_cell_runtime.py"


def load_w199_cell_source(r1_policy: str = "keep1") -> str:
    """Load and configure the Wave-199 runtime cell source."""
    assert r1_policy in ("keep1", "uni5_shield"), r1_policy
    src = RUNTIME_SRC.read_text(encoding="utf-8")
    target = 'W199_R1_POLICY = "keep1"  # "keep1" or "uni5_shield"'
    assert src.count(target) == 1, "Missing W199_R1_POLICY toggle in w199_cell_runtime.py"
    if r1_policy != "keep1":
        src = src.replace(target, f'W199_R1_POLICY = "{r1_policy}"', 1)
    ast.parse(src)
    compile(src, "w199_5fam_tims_extlib.py", "exec")
    return src


def build(
    cosmorin_dump: Path,
    out_dir: Path,
    owner: str = DEFAULT_OWNER,
    slug: str = DEFAULT_SLUG,
    weights_dataset: str | None = None,
    r1_policy: str = "keep1",
) -> None:
    """Assemble and validate the Wave-199 Kaggle submission notebook."""
    if weights_dataset is None:
        weights_dataset = f"{owner}/enveda-075-phase3-weights-v4"
    cell_src = load_w199_cell_source(r1_policy=r1_policy)

    raw_obj = json.loads(cosmorin_dump.read_text())
    meta_src = raw_obj["metadata"]
    nb = json.loads(raw_obj["blob"]["source"])

    code_indices = [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
    assert len(code_indices) == 41, f"Expected 41 code cells in Cosmorin base, got {len(code_indices)}"
    idx_cell0 = code_indices[0]
    idx_cell5 = code_indices[5]
    idx_cell16 = code_indices[16]
    idx_neon17 = code_indices[39]
    idx_proof = code_indices[40]
    assert idx_proof > idx_neon17

    nb["cells"][idx_cell0] = patch_cell0_enable_extlib2(nb["cells"][idx_cell0])
    nb["cells"][idx_cell5] = patch_frozen_pc_wide_cell(nb["cells"][idx_cell5])
    nb["cells"][idx_cell16] = patch_cell16_extlib_full(nb["cells"][idx_cell16])

    c_neon_src = "".join(nb["cells"][idx_neon17]["source"])
    assert "run_neon17_e160_12arch_fdb_fusion" in c_neon_src
    c_proof_src = "".join(nb["cells"][idx_proof]["source"])
    assert "000-v66ag-proof.json" in c_proof_src

    new_cells = (
        nb["cells"][:idx_neon17]
        + [_compress_cell(c_neon_src, "cosmorin_cell39_neon17_12arch_fdb")]
        + [_compress_cell(cell_src, "w199_5fam_tims_extlib")]
        + nb["cells"][idx_neon17 + 1 :]
    )
    nb["cells"] = new_cells

    for idx_c, cell_obj in enumerate(nb["cells"]):
        if cell_obj.get("cell_type") == "code":
            c_txt = "".join(cell_obj.get("source", []))
            ast.parse(c_txt)

    datasets = list(meta_src["dataset_data_sources"])
    for extra in (
        "ahmedberatozer/casmi26-fiora-os-v1",
        weights_dataset,
        "nakhun/casmi26-extlib2",
        "kyuoma45/casmi26-t-extlib",
        "hjyact/casmi26-timstof-iceberg",
    ):
        if extra not in datasets:
            datasets.append(extra)
    assert len(datasets) == 29, f"Expected 29 datasets, got {len(datasets)}: {datasets}"

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_txt = json.dumps(nb, separators=(",", ":"))
    nb_bytes = len(nb_txt.encode("utf-8"))
    assert nb_bytes < 1_000_000, f"Notebook too large: {nb_bytes} bytes"
    (out_dir / "run.ipynb").write_text(nb_txt)

    kmeta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "run.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": datasets,
        "kernel_sources": list(meta_src.get("kernel_data_sources") or []),
        "competition_sources": list(meta_src.get("competition_data_sources") or []),
        "model_sources": [],
        "docker_image": meta_src["docker_image"],
        "machine_shape": meta_src.get("machine_shape", "NvidiaTeslaT4"),
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(kmeta, indent=2) + "\n")
    print(
        f"Built {out_dir / 'run.ipynb'} (id={owner}/{slug}, weights={weights_dataset}, r1_policy={r1_policy}, "
        f"cells={len(new_cells)}, bytes={nb_bytes}, datasets={len(datasets)})",
        flush=True,
    )


def main() -> None:
    """CLI entry point for building Wave-199."""
    p = argparse.ArgumentParser()
    p.add_argument("--cosmorin-dump", type=Path, default=DEFAULT_COSMORIN_DUMP)
    p.add_argument("--owner", type=str, default=DEFAULT_OWNER)
    p.add_argument("--slug", type=str, default=DEFAULT_SLUG)
    p.add_argument("--weights-dataset", type=str, default=None)
    p.add_argument("--r1-policy", choices=["keep1", "uni5_shield"], default="keep1")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    build(
        args.cosmorin_dump,
        args.out_dir,
        owner=args.owner,
        slug=args.slug,
        weights_dataset=args.weights_dataset,
        r1_policy=args.r1_policy,
    )


if __name__ == "__main__":
    main()
