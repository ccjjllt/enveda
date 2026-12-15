"""Build clean Wave-206 submission notebooks (`w206a_main`, `w206b_hedge`, and `w206c_keep1`):
- Pure Cosmorin 0.532 upstream (NO e160-tail, NO Cell 16 extlib2/t-extlib/p2_speclib -> untouched AB ExtLib + apex_extlib_scores.json)
- Cell 39 (`neon17_12arch_fdb`) patched cleanly to export `_NEON17_COS8` before overwriting submission
- Single-pass `pc_wide_lists.json` patch inside Cell 5 `FROZEN_B64 fcell[34]`
- ZERO MassSpecGym ICEBERG/timsTOF-ICEBERG/FT0-Twin/extlib2/t-extlib/p2-speclib
- Wave-206 clean runtime:
  * 56-Ch V18 Markov RRKM56 (`best_cv_v18_rrkm56.pt` + `final_v18_rrkm56.pt`, fp16->fp32, reused 192-frag DAG)
  * `W206_S2_ChemAttnMurcko` (X27 + T_clean + SF_mat + SM_mat) & `W206_S5_OddGated` (`qingyu1232/enveda-075-w206-meta-weights`)
  * Dual W205+W206 blend (`0.65/0.35` S1 & F1, `0.50/0.50` S2 & S5) + SM-aware 2-step Tanimoto diffusion (`alpha=0.22, sm_w=0.35`)
  * `adapt_042` + Guarded `soft_R1` (`G1_fam3`, `G2_fam4_or_hi`, or `KEEP1`)
  * Unclipped `W3_5fwd_asinh_m5` + `ext2` (`raw` or variance-floored `hardened`) + Tier-2 `slot_2=max(kn,1)` lock safety.
"""
from __future__ import annotations

import argparse
import base64
import json
import lzma
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_w192_0532_pcwide_3family import _compress_cell
from build_w196_keep1_3fam_pcwide import patch_cell16_extlib_scores
from build_w201_super_ensemble import patch_frozen_pc_wide_cell_w201
from build_w204_clean_super import (
    CANONICAL_DOCKER_IMAGE,
    DEFAULT_COSMORIN_SRC,
    DEFAULT_OWNER,
    EXCLUDED_DATASETS,
    load_cosmorin_source,
    patch_cell39_neon17_export,
)

RUNTIME_SRC = Path(__file__).resolve().parent / "w206_cell_runtime.py"

POLICY_DEFAULTS = {
    "w206a_main": (
        "enveda-075-w206a-dual-softr1-clean",
        Path("/private/tmp/work_m2/w206a_main_qingyu"),
    ),
    "w206b_hedge": (
        "enveda-075-w206b-minimax-hedge-clean",
        Path("/private/tmp/work_m2/w206b_hedge_qingyu"),
    ),
    "w206c_keep1": (
        "enveda-075-w206c-pure-keep1-clean",
        Path("/private/tmp/work_m2/w206c_keep1_qingyu"),
    ),
}


def load_w206_cell_source(policy: str) -> str:
    """Load w206_cell_runtime.py and pin W206_POLICY cleanly."""
    assert policy in POLICY_DEFAULTS, f"Unknown policy: {policy}"
    src = RUNTIME_SRC.read_text(encoding="utf-8")
    target = 'W206_POLICY = "w206a_main"'
    assert src.count(target) == 1, f"Expected unique W206_POLICY anchor in {RUNTIME_SRC}"
    patched = src.replace(target, f'W206_POLICY = "{policy}"', 1)
    assert f'W206_POLICY = "{policy}"' in patched
    compile(patched, f"w206_{policy}.py", "exec")
    return patched


def build(
    cosmorin_dump: Path,
    out_dir: Path | None = None,
    owner: str = DEFAULT_OWNER,
    slug: str | None = None,
    weights_dataset: str | None = None,
    timsft_dataset: str | None = None,
    meta_dataset: str | None = None,
    policy: str = "w206a_main",
) -> None:
    """Assemble and validate clean Wave-206 Kaggle submission package."""
    def_slug, def_out = POLICY_DEFAULTS[policy]
    slug = slug or def_slug
    out_dir = out_dir or def_out
    weights_dataset = weights_dataset or f"{owner}/enveda-075-phase3-weights-v5"
    timsft_dataset = timsft_dataset or f"{owner}/enveda-075-w202-timsft-weights"
    meta_dataset = meta_dataset or f"{owner}/enveda-075-w206-meta-weights"

    cell_src = load_w206_cell_source(policy=policy)
    nb, meta_src = load_cosmorin_source(cosmorin_dump)

    code_indices = [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
    assert len(code_indices) == 41, f"Expected 41 code cells, got {len(code_indices)}"
    idx_cell0, idx_cell5, idx_cell16 = code_indices[0], code_indices[5], code_indices[16]
    idx_c35, idx_c38 = code_indices[35], code_indices[38]
    idx_neon17, idx_proof = code_indices[39], code_indices[40]
    assert idx_proof > idx_neon17

    c0_src = "".join(nb["cells"][idx_cell0]["source"])
    assert "ENABLE_EXTLIB2 = False" in c0_src and "EXTLIB_NIST_CLEAN = True" in c0_src, (
        "Cell 0 compliance gates changed"
    )

    nb["cells"][idx_cell5] = patch_frozen_pc_wide_cell_w201(nb["cells"][idx_cell5])
    nb["cells"][idx_cell16] = patch_cell16_extlib_scores(nb["cells"][idx_cell16])

    for cidx, ctag in ((idx_c35, "cosmorin_cell35_e160_strat"), (idx_c38, "cosmorin_cell38_neural_r1")):
        nb["cells"][cidx] = _compress_cell("".join(nb["cells"][cidx]["source"]), ctag)

    nb["cells"][idx_neon17] = patch_cell39_neon17_export(nb["cells"][idx_neon17])

    c16_chk = "".join(nb["cells"][idx_cell16]["source"])
    b85_c16 = re.search(r"b85decode\('([^']+)'\)", c16_chk)
    if b85_c16 is not None:
        c16_dec = lzma.decompress(base64.b85decode(b85_c16.group(1))).decode("utf-8")
    else:
        c16_dec = c16_chk
    assert "apex_extlib_scores.json" in c16_dec
    for banned_c16 in ("Source D_B", "Source G", "casmi26-t-extlib", "casmi26-p2-clean-speclib", "t1_from_extra", "EXTRA_TAU"):
        assert banned_c16 not in c16_dec, f"Banned Cell 16 string {banned_c16!r} found"

    w206_cell = _compress_cell(cell_src, "w206_clean_super")
    nb["cells"].insert(idx_proof, w206_cell)

    new_code_indices = [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
    assert len(new_code_indices) == 42, f"Expected 42 code cells, got {len(new_code_indices)}"

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / "run.ipynb"
    nb_txt = json.dumps(nb, separators=(",", ":"), ensure_ascii=False)
    nb_bytes = len(nb_txt.encode("utf-8"))
    assert nb_bytes < 1_000_000, f"Notebook {nb_bytes} exceeds 1MB Kaggle limit"
    nb_path.write_text(nb_txt, encoding="utf-8")

    base_datasets = list(meta_src["dataset_sources"])
    assert len(base_datasets) == 24, f"Expected 24 base Cosmorin datasets, got {len(base_datasets)}"
    added_datasets = (
        "ahmedberatozer/casmi26-fiora-os-v1",
        weights_dataset,
        timsft_dataset,
        "raykkretzschmar/casmi26-gen-v12-rrkm",
        "saiprakashnayak/casmi26-dreamsfp-d3-full",
        "zjzdgrzh/casmi26-physbreak-isomer-v1",
        "harrystalin/casmi26-v10ours",
        meta_dataset,
    )
    datasets = list(base_datasets)
    for ds in added_datasets:
        if ds not in datasets:
            datasets.append(ds)

    assert len(datasets) == 32 and len(datasets) <= 33, f"Dataset count mismatch: {len(datasets)}"
    for b_ds in EXCLUDED_DATASETS:
        assert b_ds not in datasets, f"Excluded dataset {b_ds!r} leaked into metadata"
    for r_ds in ("zjzdgrzh/casmi26-physbreak-isomer-v1", "harrystalin/casmi26-v10ours", weights_dataset, timsft_dataset, meta_dataset):
        assert r_ds in datasets, f"Required dataset {r_ds!r} missing from metadata"

    meta = {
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
        "kernel_sources": list(meta_src.get("kernel_sources") or []),
        "competition_sources": list(meta_src.get("competition_sources") or []),
        "model_sources": list(meta_src.get("model_sources") or []),
        "docker_image": meta_src.get("docker_image") or CANONICAL_DOCKER_IMAGE,
        "machine_shape": meta_src.get("machine_shape") or "NvidiaTeslaT4",
    }
    assert meta["enable_internet"] is False and meta["enable_gpu"] is True and meta["is_private"] is True
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"Built {meta['id']} ({policy}) -> {out_dir} "
        f"[notebook={nb_bytes} bytes, datasets={len(datasets)}, code_cells={len(new_code_indices)}]"
    )


def main() -> None:
    """CLI entry point for building clean Wave-206 submission packages."""
    p = argparse.ArgumentParser()
    p.add_argument("--cosmorin-dump", type=Path, default=DEFAULT_COSMORIN_SRC)
    p.add_argument("--owner", type=str, default=DEFAULT_OWNER)
    p.add_argument("--slug", type=str, default=None)
    p.add_argument("--weights-dataset", type=str, default=None)
    p.add_argument("--timsft-dataset", type=str, default=None)
    p.add_argument("--meta-dataset", type=str, default=None)
    p.add_argument("--policy", choices=list(POLICY_DEFAULTS), default="w206a_main")
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    build(
        args.cosmorin_dump,
        out_dir=args.out_dir,
        owner=args.owner,
        slug=args.slug,
        weights_dataset=args.weights_dataset,
        timsft_dataset=args.timsft_dataset,
        meta_dataset=args.meta_dataset,
        policy=args.policy,
    )


if __name__ == "__main__":
    main()
