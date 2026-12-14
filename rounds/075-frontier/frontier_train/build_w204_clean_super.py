"""Build clean Wave-204 submission notebooks (`w204a_keep1_pure` and `w204b_strat_r1`):
- Pure Cosmorin 0.532 upstream (NO e160-tail, NO Cell 16 extlib2/t-extlib/p2_speclib -> untouched AB ExtLib + apex_extlib_scores.json)
- Cell 39 (`neon17_12arch_fdb`) patched cleanly to export `_NEON17_COS8` before overwriting submission
- Single-pass `pc_wide_lists.json` patch inside Cell 5 `FROZEN_B64 fcell[34]`
- ZERO MassSpecGym ICEBERG/timsTOF-ICEBERG/FT0-Twin in Wave-204 fusion
- Wave-204 clean runtime: V14 56-ch DAG (`best_cv + final`), Stereo-Free NPX, SMARTS 1-step metabolic analogs,
  PhysBreak-ST (`st_folds_refit`), V12 4-ckpt + NeuralRRKM (pos+neg) + V10 3s + V9 + V7-CrossPhys +
  4 Inverse (GSF + 2xSGX + 2xIso + DreaMS-D3) + Dual FIORA + Tanimoto Consensus + Tautomer-InChIKey14 Dedup.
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

DEFAULT_OWNER = "qingyu1232"
DEFAULT_COSMORIN_SRC = Path("/private/tmp/work_m2/cosmorin_0532_src")
RUNTIME_SRC = Path(__file__).resolve().parent / "w204_cell_runtime.py"
CANONICAL_DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@"
    "sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
)

POLICY_DEFAULTS = {
    "w204a_keep1_pure": (
        "enveda-075-w204a-v14-keep1-clean",
        Path("/private/tmp/work_m2/w204a_v14_keep1_qingyu"),
    ),
    "w204b_strat_r1": (
        "enveda-075-w204b-v14-stratr1-clean",
        Path("/private/tmp/work_m2/w204b_v14_stratr1_qingyu"),
    ),
}

EXCLUDED_DATASETS = (
    "nakhun/casmi26-extlib2",
    "yehudaitkin/casmi-zenodo-top128-novel-spectra",
    "kyuoma45/casmi26-t-extlib",
    "oxfffs/casmi26-p2-clean-speclib",
    "ahmedberatozer/casmi26-iceberg-tims-sota",
    "hjyact/casmi26-timstof-iceberg",
    "odyssey189/casmi26-c-timsice-ft0twin-v1",
)


def load_cosmorin_source(src_path: Path) -> tuple[dict, dict]:
    """Load notebook dict and metadata dict from a pulled directory or legacy JSON dump."""
    if src_path.is_dir():
        meta_path = src_path / "kernel-metadata.json"
        assert meta_path.is_file(), f"Missing {meta_path}"
        meta_src = json.loads(meta_path.read_text(encoding="utf-8"))
        nb_candidates = sorted(src_path.glob("*.ipynb"))
        assert len(nb_candidates) == 1, f"Expected 1 ipynb in {src_path}, found {nb_candidates}"
        nb = json.loads(nb_candidates[0].read_text(encoding="utf-8"))
        return nb, meta_src

    raw_obj = json.loads(src_path.read_text(encoding="utf-8"))
    meta_src = raw_obj["metadata"]
    nb = json.loads(raw_obj["blob"]["source"])
    return nb, meta_src


def load_w204_cell_source(policy: str) -> str:
    """Load w204_cell_runtime.py and pin W204_POLICY cleanly."""
    assert policy in POLICY_DEFAULTS, f"Unknown policy: {policy}"
    src = RUNTIME_SRC.read_text(encoding="utf-8")
    target = 'W204_POLICY = "w204a_keep1_pure"'
    assert src.count(target) == 1, f"Expected unique W204_POLICY anchor in {RUNTIME_SRC}"
    patched = src.replace(target, f'W204_POLICY = "{policy}"', 1)
    assert f'W204_POLICY = "{policy}"' in patched
    compile(patched, f"w204_{policy}.py", "exec")
    return patched


def patch_cell39_neon17_export(cell39_obj: dict) -> dict:
    """Patch neon17_12arch_fdb cell to export `_NEON17_COS8` before writing submission.csv."""
    raw_src = "".join(cell39_obj.get("source", []))
    m_b85 = re.search(r"b85decode\((?P<q>['\"])(.*?)(?P=q)\)", raw_src, re.S)
    if m_b85 is not None:
        src = lzma.decompress(base64.b85decode(m_b85.group(2).encode("ascii"))).decode("utf-8")
    else:
        src = raw_src

    if "_NEON17_COS8" in src:
        return _compress_cell(src, "cosmorin_cell39_neon17_12arch_fdb")

    anchor_loop = (
        "    n_jn4_used = 0\n"
        "    n_jn4_full4 = 0\n\n"
        "    for row in sub_df.itertuples(index=False):"
    )
    anchor_sig = "        sig_self = n5._zscore(comb_self, valid)\n"
    anchor_ret = (
        '    (work_dir / "neon17_e160_12arch_fdb_audit.json").write_text(json.dumps(audit, indent=2, default=str))\n'
        '    print(f"[neon17_12arch_fdb] COMPLETE: {json.dumps(audit, default=str)}", flush=True)\n'
        "    return audit"
    )
    assert src.count(anchor_loop) == 1, f"anchor_loop count={src.count(anchor_loop)}"
    assert src.count(anchor_sig) == 1, f"anchor_sig count={src.count(anchor_sig)}"
    assert src.count(anchor_ret) == 1, f"anchor_ret count={src.count(anchor_ret)}"

    src = src.replace(
        anchor_loop,
        "    n_jn4_used = 0\n"
        "    n_jn4_full4 = 0\n"
        "    _cos8_export: Dict[str, Dict[str, float]] = {}\n\n"
        "    for row in sub_df.itertuples(index=False):",
        1,
    )
    src = src.replace(
        anchor_sig,
        anchor_sig
        + "        _cos8_export[mid] = {top25[_ci]: float(sig_self[_ci]) for _ci in range(K) if bool(valid[_ci]) and math.isfinite(float(sig_self[_ci]))}\n",
        1,
    )
    src = src.replace(
        anchor_ret,
        '    (work_dir / "neon17_e160_12arch_fdb_audit.json").write_text(json.dumps(audit, indent=2, default=str))\n'
        '    print(f"[neon17_12arch_fdb] COMPLETE: {json.dumps(audit, default=str)}", flush=True)\n'
        '    globals().setdefault("_NEON17_COS8", {}).update(_cos8_export)\n'
        "    return audit",
        1,
    )
    compile(src, "cosmorin_cell39_neon17_12arch_fdb_patched.py", "exec")
    return _compress_cell(src, "cosmorin_cell39_neon17_12arch_fdb")


def build(
    cosmorin_dump: Path,
    out_dir: Path | None = None,
    owner: str = DEFAULT_OWNER,
    slug: str | None = None,
    weights_dataset: str | None = None,
    timsft_dataset: str | None = None,
    policy: str = "w204a_keep1_pure",
) -> None:
    """Assemble and validate clean Wave-204 Kaggle submission package."""
    def_slug, def_out = POLICY_DEFAULTS[policy]
    slug = slug or def_slug
    out_dir = out_dir or def_out
    weights_dataset = weights_dataset or f"{owner}/enveda-075-phase3-weights-v5"
    timsft_dataset = timsft_dataset or f"{owner}/enveda-075-w202-timsft-weights"

    cell_src = load_w204_cell_source(policy=policy)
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

    w204_cell = _compress_cell(cell_src, "w204_clean_super")
    nb["cells"].insert(idx_proof, w204_cell)

    new_code_indices = [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
    assert len(new_code_indices) == 42, f"Expected 42 code cells, got {len(new_code_indices)}"

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / "run.ipynb"
    nb_txt = json.dumps(nb, indent=2, ensure_ascii=False)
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
    )
    datasets = list(base_datasets)
    for ds in added_datasets:
        if ds not in datasets:
            datasets.append(ds)

    assert len(datasets) == 31 and len(datasets) <= 33, f"Dataset count mismatch: {len(datasets)}"
    for b_ds in EXCLUDED_DATASETS:
        assert b_ds not in datasets, f"Excluded dataset {b_ds!r} leaked into metadata"
    for r_ds in ("zjzdgrzh/casmi26-physbreak-isomer-v1", "harrystalin/casmi26-v10ours", weights_dataset, timsft_dataset):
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
    """CLI entry point for building clean Wave-204 submission packages."""
    p = argparse.ArgumentParser()
    p.add_argument("--cosmorin-dump", type=Path, default=DEFAULT_COSMORIN_SRC)
    p.add_argument("--owner", type=str, default=DEFAULT_OWNER)
    p.add_argument("--slug", type=str, default=None)
    p.add_argument("--weights-dataset", type=str, default=None)
    p.add_argument("--timsft-dataset", type=str, default=None)
    p.add_argument("--policy", choices=list(POLICY_DEFAULTS), default="w204a_keep1_pure")
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    build(
        args.cosmorin_dump,
        out_dir=args.out_dir,
        owner=args.owner,
        slug=args.slug,
        weights_dataset=args.weights_dataset,
        timsft_dataset=args.timsft_dataset,
        policy=args.policy,
    )


if __name__ == "__main__":
    main()
