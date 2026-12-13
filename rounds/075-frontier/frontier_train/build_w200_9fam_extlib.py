"""Build Kaggle submission notebook Wave-200:
Pure Cosmorin 0.532 + Full Rule-750330-clean ~1.098M External Spectral Library (A+B+C+D+F)
+ Cell 16 apex_extlib_scores.json Tier-1/Tier-2 shield + Single-Pass pc_wide_lists.json
+ 9-Family Super-Ensemble (2-Seed IsoRankX + 2-Seed SpecGraphX + GraphSpecFormer
  + DreamsFP-D3-Full + Dual FIORA 70/30 + timsTOF-ICEBERG + 3-Ckpt GenFwdDAG-V12
  + NeuralRRKM-V1 timscal + PhysBreak-V1 SetTransformer additive prior)
+ W200_5FAM_WIDE Rescue at Slots 6..25.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_w192_0532_pcwide_3family import _compress_cell, patch_frozen_pc_wide_cell
from build_w196_keep1_3fam_pcwide import DEFAULT_COSMORIN_DUMP
from build_w197_extlib_keep1_3fam import patch_cell0_enable_extlib2, patch_cell16_extlib_full

DEFAULT_OWNER = "zhuating"
DEFAULT_SLUG = "enveda-075-w200b-9fam-c6of8-extlib"
DEFAULT_OUT = Path("/private/tmp/work_m2/w200b_c6of8_zhuating")
RUNTIME_SRC = Path(__file__).resolve().parent / "w200_cell_runtime.py"


def load_w200_cell_source(r1_policy: str = "keep1") -> str:
    """Load, toggle, and compile-verify the Wave-200 runtime cell source."""
    assert r1_policy in ("keep1", "consensus_6of8", "consensus_7of8"), r1_policy
    src = RUNTIME_SRC.read_text(encoding="utf-8")
    target = 'W200_R1_POLICY = "keep1"  # "keep1", "consensus_6of8", or "consensus_7of8"'
    assert src.count(target) == 1, "Missing W200_R1_POLICY toggle in w200_cell_runtime.py"
    if r1_policy != "keep1":
        src = src.replace(target, f'W200_R1_POLICY = "{r1_policy}"', 1)
    ast.parse(src)
    compile(src, "w200_9fam_extlib.py", "exec")
    return src


def patch_cell16_add_source_f(cell16_obj: dict) -> dict:
    """Extend patched Cell 16 (Sources A+B+C+D) with Source F Zenodo novel spectra."""
    c16 = patch_cell16_extlib_full(cell16_obj)
    outer_src = "".join(c16.get("source", []))

    m_b85 = re.search(r"b85decode\('([^']+)'\)", outer_src)
    m_sha = re.search(r"sha256\(_v66ag_body\)\.hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", outer_src)
    assert m_b85 is not None and m_sha is not None, "Missing b85/sha256 in patched cell 16"
    old_b85, old_sha = m_b85.group(1), m_sha.group(1)

    body_bytes = lzma.decompress(base64.b85decode(old_b85))
    assert hashlib.sha256(body_bytes).hexdigest() == old_sha, "Patched cell 16 sha256 mismatch"
    body = body_bytes.decode("utf-8")

    anchor = (
        "      print(f'[apex-extlib] Total references after Source D: {len(refs)} spectra.')\n"
        "    except Exception as e:\n"
        "      print(f'[apex-extlib] Source D loading error: {e}')\n"
        "\n"
        "  if not refs:\n"
    )
    assert body.count(anchor) == 1, f"Expected 1 Source D anchor in cell16, got {body.count(anchor)}"

    source_f_block = (
        "      print(f'[apex-extlib] Total references after Source D: {len(refs)} spectra.')\n"
        "    except Exception as e:\n"
        "      print(f'[apex-extlib] Source D loading error: {e}')\n"
        "\n"
        "  # Source F: yehudaitkin casmi-zenodo-top128-novel-spectra (GNPS + MassSpecGym, clean non-NIST)\n"
        "  f_hits = sorted([p for p in glob.glob(inp + '/**/novel.parquet', recursive=True) if _valid_inp(p) and 'casmi-zenodo-top128-novel-spectra' in p.lower()], key=len)\n"
        "  if f_hits:\n"
        "    try:\n"
        "      print(f'[apex-extlib] Loading Source F (Zenodo novel spectra) from {f_hits[0]}...')\n"
        "      df_f = pd.read_parquet(f_hits[0])\n"
        "      f_skip = np.zeros(len(df_f), dtype=bool)\n"
        "      if globals().get('EXTLIB_NIST_CLEAN', True):\n"
        "        for _c in ('source', 'source_record_id', 'source_library', 'name'):\n"
        "          if _c in df_f.columns:\n"
        "            f_skip |= df_f[_c].astype(str).str.contains(r'\\bnist', case=False, na=False, regex=True).values\n"
        "      print(f'[apex-extlib] Source F compliance (rule 750330): excluded_rows={int(f_skip.sum())} matched_rows_from_excluded=0')\n"
        "      f_smiles_arr = df_f['smiles'].astype(str).values\n"
        "      f_prec_arr = df_f['precursor_mz'].astype(float).values\n"
        "      f_add_arr = df_f['adduct'].astype(str).values if 'adduct' in df_f.columns else np.full(len(df_f), '[M+H]+')\n"
        "      f_k14_arr = df_f['inchikey14'].astype(str).values if 'inchikey14' in df_f.columns else np.full(len(df_f), '')\n"
        "      f_mzs_arr = df_f['mzs'].values\n"
        "      f_its_arr = df_f['intensities'].values\n"
        "      for idx in range(len(df_f)):\n"
        "        try:\n"
        "          if f_skip[idx]:\n"
        "            continue\n"
        "          smi = str(f_smiles_arr[idx]).strip()\n"
        "          if not smi or smi.lower() == 'nan':\n"
        "            continue\n"
        "          prec = float(f_prec_arr[idx])\n"
        "          if not np.isfinite(prec) or prec <= 0:\n"
        "            continue\n"
        "          adduct = str(f_add_arr[idx]).strip()\n"
        "          mode = -1 if adduct.endswith('-') else 1\n"
        "          delta = ADDUCT_DELTA.get(adduct, 1.007276 * mode)\n"
        "          nm = prec - delta\n"
        "          if not np.isfinite(nm) or nm <= 0:\n"
        "            continue\n"
        "          key = str(f_k14_arr[idx]).strip()\n"
        "          mz_p = np.asarray(f_mzs_arr[idx], dtype=np.float32)\n"
        "          it_p = np.asarray(f_its_arr[idx], dtype=np.float32)\n"
        "          mask = np.isfinite(mz_p) & np.isfinite(it_p) & (mz_p > 0) & (it_p > 0)\n"
        "          mz_p, it_p = mz_p[mask], it_p[mask]\n"
        "          if len(mz_p) < 3:\n"
        "            continue\n"
        "          mx = float(it_p.max())\n"
        "          if mx <= 0:\n"
        "            continue\n"
        "          it_p = it_p / mx\n"
        "          o = np.argsort(mz_p)\n"
        "          refs.append((mode, prec, nm, adduct, mz_p[o], it_p[o], key, smi))\n"
        "        except Exception:\n"
        "          continue\n"
        "      print(f'[apex-extlib] Total references after Source F: {len(refs)} spectra.')\n"
        "    except Exception as e:\n"
        "      print(f'[apex-extlib] Source F loading error: {e}')\n"
        "\n"
        "  if not refs:\n"
    )

    patched = body.replace(anchor, source_f_block, 1)
    compile(patched, "cell16_extlib_w200.py", "exec")
    new_bytes = patched.encode("utf-8")
    new_sha = hashlib.sha256(new_bytes).hexdigest()
    new_b85 = base64.b85encode(lzma.compress(new_bytes)).decode("ascii")

    assert outer_src.count(old_b85) == 1 and outer_src.count(old_sha) == 1
    new_outer = outer_src.replace(old_b85, new_b85, 1).replace(old_sha, new_sha, 1)

    rt_txt = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", new_outer).group(1))).decode("utf-8")
    assert hashlib.sha256(rt_txt.encode("utf-8")).hexdigest() == new_sha
    for needle in (
        "apex_extlib_scores.json",
        "Source C compliance (rule 750330)",
        "Source D compliance (rule 750330)",
        "Source F compliance (rule 750330)",
    ):
        assert needle in rt_txt, f"Missing {needle!r} in roundtrip cell16"

    out_cell = dict(c16)
    out_cell["source"] = [line + "\n" for line in new_outer.splitlines()]
    return out_cell


def build(
    cosmorin_dump: Path,
    out_dir: Path,
    owner: str = DEFAULT_OWNER,
    slug: str = DEFAULT_SLUG,
    weights_dataset: str | None = None,
    r1_policy: str = "consensus_6of8",
) -> None:
    """Assemble and validate the Wave-200 Kaggle submission notebook."""
    if weights_dataset is None:
        weights_dataset = f"{owner}/enveda-075-phase3-weights-v4"
    cell_src = load_w200_cell_source(r1_policy=r1_policy)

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
    nb["cells"][idx_cell16] = patch_cell16_add_source_f(nb["cells"][idx_cell16])

    c_neon_src = "".join(nb["cells"][idx_neon17]["source"])
    assert "run_neon17_e160_12arch_fdb_fusion" in c_neon_src
    c_proof_src = "".join(nb["cells"][idx_proof]["source"])
    assert "000-v66ag-proof.json" in c_proof_src

    new_cells = (
        nb["cells"][:idx_neon17]
        + [_compress_cell(c_neon_src, "cosmorin_cell39_neon17_12arch_fdb")]
        + [_compress_cell(cell_src, "w200_9fam_extlib")]
        + nb["cells"][idx_neon17 + 1 :]
    )
    nb["cells"] = new_cells

    for cell_obj in nb["cells"]:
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
        "yehudaitkin/casmi-zenodo-top128-novel-spectra",
        "raykkretzschmar/casmi26-gen-v12-rrkm",
        "saiprakashnayak/casmi26-dreamsfp-d3-full",
        "zjzdgrzh/casmi26-physbreak-isomer-v1",
    ):
        if extra not in datasets:
            datasets.append(extra)
    assert len(datasets) == 33, f"Expected 33 datasets, got {len(datasets)}: {datasets}"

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
    """CLI entry point for building Wave-200."""
    p = argparse.ArgumentParser()
    p.add_argument("--cosmorin-dump", type=Path, default=DEFAULT_COSMORIN_DUMP)
    p.add_argument("--owner", type=str, default=DEFAULT_OWNER)
    p.add_argument("--slug", type=str, default=DEFAULT_SLUG)
    p.add_argument("--weights-dataset", type=str, default=None)
    p.add_argument("--r1-policy", choices=["keep1", "consensus_6of8", "consensus_7of8"], default="consensus_6of8")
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
