"""Build Kaggle submission notebook Wave-197:
Pure Cosmorin 0.532 (NO e160-tail)
+ Full Rule-750330-clean ~1.08M External Spectral Library (Source A + B + NIST-clean Source C extlib2 + Source D t-extlib)
+ Cell 16 apex_extlib_scores.json Tier-1/Tier-2 shield
+ Single-Pass pc_wide_lists.json patch inside FROZEN_B64 fcell[34]
+ Strict KEEP1=True, -log(1+r)-anchored 3-Family (2-Seed IsoRankX s2+s3 + SpecGraphX w174 + Dual FIORA 70/30)
+ Phase 3C pc_wide Rescue at Slots 6..25.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_w192_0532_pcwide_3family import _compress_cell, patch_frozen_pc_wide_cell
from build_w196_keep1_3fam_pcwide import DEFAULT_COSMORIN_DUMP, W196_KEEP1_3FAM_PCWIDE_CELL

DEFAULT_OWNER = "qingyu1232"
DEFAULT_OUT = Path("/private/tmp/work_m2/w197_qingyu")


def patch_cell0_enable_extlib2(cell0_obj: dict) -> dict:
    """Flip ENABLE_EXTLIB2 to True in Cosmorin code cell 0 while preserving compliance gates."""
    src = "".join(cell0_obj["source"])
    target = "ENABLE_EXTLIB2 = False        # Ablation gate: isolate N-1c on v14 ExtLib (Source A+B) before enabling Source C"
    repl = "ENABLE_EXTLIB2 = True         # Wave-197: NIST-clean Source C (extlib2) + Source D (t-extlib)"
    cnt = src.count(target)
    assert cnt == 1, f"Expected 1 occurrence of ENABLE_EXTLIB2 anchor in cell 0, got {cnt}"
    patched = src.replace(target, repl, 1)
    assert "EXTLIB_NIST_CLEAN = True" in patched
    out_cell = dict(cell0_obj)
    out_cell["source"] = [line + "\n" for line in patched.splitlines()]
    return out_cell


def patch_cell16_extlib_full(cell16_obj: dict) -> dict:
    """Patch Cosmorin code cell 16 for Sources A+B+C(NIST-clean)+D(trackT), float32 RAM savings, and score export."""
    outer_src = "".join(cell16_obj["source"])
    m_b85 = re.search(r"b85decode\('([^']+)'\)", outer_src)
    m_sha = re.search(r"sha256\(_v66ag_body\)\.hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", outer_src)
    assert m_b85 is not None and m_sha is not None, "Missing b85/sha256 in outer cell 16"
    old_b85, old_sha = m_b85.group(1), m_sha.group(1)

    body_bytes = lzma.decompress(base64.b85decode(old_b85))
    assert hashlib.sha256(body_bytes).hexdigest() == old_sha, "Outer cell 16 sha256 mismatch"
    body = body_bytes.decode("utf-8")

    source_d_block = (
        "    except Exception as e:\n"
        "      print(f'[apex-extlib] Source C loading error: {e}')\n"
        "\n"
        "  # Source D: kyuoma45 casmi26-t-extlib (Multiplex 2026-11-21 + MassBank 2026.11 + Part G)\n"
        "  t_meta_hits = sorted([p for p in glob.glob(inp + '/**/ext_meta.parquet', recursive=True) if _valid_inp(p) and 'casmi26-t-extlib' in p.lower()], key=len)\n"
        "  t_mz_hits = sorted([p for p in glob.glob(inp + '/**/ext_mz.npy', recursive=True) if _valid_inp(p) and 'casmi26-t-extlib' in p.lower()], key=len)\n"
        "  t_in_hits = sorted([p for p in glob.glob(inp + '/**/ext_in.npy', recursive=True) if _valid_inp(p) and 'casmi26-t-extlib' in p.lower()], key=len)\n"
        "  if t_meta_hits and t_mz_hits and t_in_hits:\n"
        "    try:\n"
        "      print(f'[apex-extlib] Loading Source D (trackT extlib) from {t_meta_hits[0]}...')\n"
        "      meta_t_df = pd.read_parquet(t_meta_hits[0])\n"
        "      mz_t = np.load(t_mz_hits[0], mmap_mode='r')\n"
        "      in_t = np.load(t_in_hits[0], mmap_mode='r')\n"
        "      t_skip = np.zeros(len(meta_t_df), dtype=bool)\n"
        "      if globals().get('EXTLIB_NIST_CLEAN', True):\n"
        "        for _c in ('source_library', 'source', 'name'):\n"
        "          if _c in meta_t_df.columns:\n"
        "            t_skip |= meta_t_df[_c].astype(str).str.contains(r'\\bnist', case=False, na=False, regex=True).values\n"
        "      print(f'[apex-extlib] Source D compliance (rule 750330): excluded_rows={int(t_skip.sum())} matched_rows_from_excluded=0')\n"
        "      t_smiles_col = 'normalized_smiles' if 'normalized_smiles' in meta_t_df.columns else 'smiles'\n"
        "      t_smiles_arr = meta_t_df[t_smiles_col].astype(str).values\n"
        "      t_mode_arr = meta_t_df['ionization_mode'].astype(str).values\n"
        "      t_adduct_arr = meta_t_df['adduct'].astype(str).values if 'adduct' in meta_t_df.columns else np.full(len(meta_t_df), '')\n"
        "      t_prec_arr = meta_t_df['precursor_mz'].astype(float).values\n"
        "      t_nm_arr = meta_t_df['exact_mass'].astype(float).values if 'exact_mass' in meta_t_df.columns else None\n"
        "      t_k14_arr = meta_t_df['inchikey14'].astype(str).values if 'inchikey14' in meta_t_df.columns else None\n"
        "      t_conv_arr = meta_t_df['ref_convention'].astype(str).values if 'ref_convention' in meta_t_df.columns else None\n"
        "      t_npk_arr = meta_t_df['n_peaks'].astype(int).values if 'n_peaks' in meta_t_df.columns else None\n"
        "      t_max_cols = int(mz_t.shape[1])\n"
        "      for idx in range(len(meta_t_df)):\n"
        "        try:\n"
        "          if t_skip[idx]:\n"
        "            continue\n"
        "          smi = str(t_smiles_arr[idx])\n"
        "          if not smi or smi == 'nan':\n"
        "            continue\n"
        "          prec = float(t_prec_arr[idx])\n"
        "          if not np.isfinite(prec) or prec <= 0:\n"
        "            continue\n"
        "          mode = 1 if 'pos' in t_mode_arr[idx].lower() else -1\n"
        "          adduct = str(t_adduct_arr[idx])\n"
        "          delta = ADDUCT_DELTA.get(adduct, 1.007276 * mode)\n"
        "          nm = float(t_nm_arr[idx]) if (t_nm_arr is not None and np.isfinite(t_nm_arr[idx]) and t_nm_arr[idx] > 0) else (prec - delta)\n"
        "          key = str(t_k14_arr[idx]) if t_k14_arr is not None else ''\n"
        "          npk = min(int(t_npk_arr[idx]), t_max_cols) if t_npk_arr is not None else t_max_cols\n"
        "          mz_p = np.asarray(mz_t[idx, :npk], dtype=np.float32)\n"
        "          it_p = np.asarray(in_t[idx, :npk], dtype=np.float32)\n"
        "          mask = (mz_p > 0) & (it_p > 0)\n"
        "          mz_p, it_p = mz_p[mask], it_p[mask]\n"
        "          if len(mz_p) < 3:\n"
        "            continue\n"
        "          if t_conv_arr is not None and str(t_conv_arr[idx]).lower() == 'plain':\n"
        "            it_p = it_p * it_p\n"
        "          o = np.argsort(mz_p)\n"
        "          refs.append((mode, prec, nm, adduct, mz_p[o], it_p[o], key, smi))\n"
        "        except Exception:\n"
        "          continue\n"
        "      print(f'[apex-extlib] Total references after Source D: {len(refs)} spectra.')\n"
        "    except Exception as e:\n"
        "      print(f'[apex-extlib] Source D loading error: {e}')\n"
        "\n"
        "  if not refs:\n"
    )

    replacements = [
        (
            "import os\nimport shutil\n",
            "import gc\nimport os\nimport re\nimport shutil\n",
        ),
        (
            "  meta_hits = sorted([p for p in glob.glob(inp + '/**/ext_meta.parquet', recursive=True) if _valid_inp(p)], key=len)\n"
            "  mz_hits = sorted([p for p in glob.glob(inp + '/**/ext_mz.npy', recursive=True) if _valid_inp(p)], key=len)\n"
            "  in_hits = sorted([p for p in glob.glob(inp + '/**/ext_in.npy', recursive=True) if _valid_inp(p)], key=len)\n",
            "  meta_hits = sorted([p for p in glob.glob(inp + '/**/ext_meta.parquet', recursive=True) if _valid_inp(p) and 'casmi26-t-extlib' not in p.lower()], key=lambda p: ('casmi26-extlib-gnps-full' not in p.lower(), len(p)))\n"
            "  mz_hits = sorted([p for p in glob.glob(inp + '/**/ext_mz.npy', recursive=True) if _valid_inp(p) and 'casmi26-t-extlib' not in p.lower()], key=lambda p: ('casmi26-extlib-gnps-full' not in p.lower(), len(p)))\n"
            "  in_hits = sorted([p for p in glob.glob(inp + '/**/ext_in.npy', recursive=True) if _valid_inp(p) and 'casmi26-t-extlib' not in p.lower()], key=lambda p: ('casmi26-extlib-gnps-full' not in p.lower(), len(p)))\n",
        ),
        (
            "          mz_p = np.asarray(mz_all[idx], dtype=np.float64)\n"
            "          it_p = np.asarray(in_all[idx], dtype=np.float64)\n",
            "          mz_p = np.asarray(mz_all[idx], dtype=np.float32)\n"
            "          it_p = np.asarray(in_all[idx], dtype=np.float32)\n",
        ),
        (
            "          mz_p = np.asarray(row.mzs, dtype=np.float64)\n"
            "          it_p = np.asarray(row.intensities, dtype=np.float64)\n",
            "          mz_p = np.asarray(row.mzs, dtype=np.float32)\n"
            "          it_p = np.asarray(row.intensities, dtype=np.float32)\n",
        ),
        (
            "          mz_p = np.asarray(mz2_flat[st:en], dtype=np.float64)\n"
            "          it_p = np.asarray(in2_flat[st:en], dtype=np.float64)\n",
            "          mz_p = np.asarray(mz2_flat[st:en], dtype=np.float32)\n"
            "          it_p = np.asarray(in2_flat[st:en], dtype=np.float32)\n",
        ),
        (
            "      n2 = len(meta2_df)\n"
            "      for idx in range(n2):\n"
            "        try:\n",
            "      ext2_skip = np.zeros(len(meta2_df), dtype=bool)\n"
            "      if globals().get('EXTLIB_NIST_CLEAN', True):\n"
            "        for _c in ('source', 'source_library', 'name'):\n"
            "          if _c in meta2_df.columns:\n"
            "            ext2_skip |= meta2_df[_c].astype(str).str.contains(r'\\bnist', case=False, na=False, regex=True).values\n"
            "      if 'source' in meta2_df.columns:\n"
            "        ext2_skip |= (meta2_df['source'].astype(str).str.upper() == 'GNPS2:CASMI').values\n"
            "      print(f'[apex-extlib] Source C compliance (rule 750330): excluded_rows={int(ext2_skip.sum())} matched_rows_from_excluded=0')\n"
            "      n2 = len(meta2_df)\n"
            "      for idx in range(n2):\n"
            "        try:\n"
            "          if ext2_skip[idx]:\n"
            "            continue\n",
        ),
        (
            "    except Exception as e:\n"
            "      print(f'[apex-extlib] Source C loading error: {e}')\n"
            "\n"
            "  if not refs:\n",
            source_d_block,
        ),
        (
            "  index_array = np.array([r[sort_idx] for r in sorted_refs], dtype=np.float64)\n",
            "  index_array = np.array([r[sort_idx] for r in sorted_refs], dtype=np.float64)\n"
            "  del refs\n"
            "  gc.collect()\n",
        ),
        (
            "    qa, ra = np.sqrt(qi), np.sqrt(ri)\n",
            "    rm = np.asarray(rm, dtype=np.float64)\n"
            "    qa, ra = np.sqrt(np.asarray(qi, dtype=np.float64)), np.sqrt(np.asarray(ri, dtype=np.float64))\n",
        ),
        (
            "  new_smiles_list = []\n",
            "  new_smiles_list = []\n  extlib_scores = {}\n",
        ),
        (
            "          if best_cos >= TAU:\n            hits_count += 1\n",
            "          if best_cos >= TAU:\n            hits_count += 1\n"
            "            extlib_scores[mid] = dict(cos=float(best_cos), k=int(best_k), tier='t1', k14=match_k14)\n",
        ),
        (
            "          elif TIER2_TAU is not None and match_k14:\n            tier2_hits += 1\n",
            "          elif TIER2_TAU is not None and match_k14:\n            tier2_hits += 1\n"
            "            extlib_scores[mid] = dict(cos=float(best_cos), k=int(best_k), tier='t2', k14=match_k14)\n",
        ),
        (
            "  res_df = sub.copy()\n",
            "  del sorted_refs\n"
            "  gc.collect()\n"
            "  res_df = sub.copy()\n",
        ),
        (
            "  with open(os.path.join(work, 'apex_extlib_audit.json'), 'w') as f:\n    json.dump(audit, f, indent=2)\n",
            "  with open(os.path.join(work, 'apex_extlib_audit.json'), 'w') as f:\n    json.dump(audit, f, indent=2)\n"
            "  with open(os.path.join(work, 'apex_extlib_scores.json'), 'w') as f:\n    json.dump(extlib_scores, f)\n",
        ),
    ]

    patched = body
    for target, repl in replacements:
        cnt = patched.count(target)
        assert cnt == 1, f"Expected 1 occurrence for cell16 anchor {target!r}, got {cnt}"
        patched = patched.replace(target, repl, 1)

    compile(patched, "cell16_extlib_w197.py", "exec")
    new_bytes = patched.encode("utf-8")
    new_sha = hashlib.sha256(new_bytes).hexdigest()
    new_b85 = base64.b85encode(lzma.compress(new_bytes)).decode("ascii")

    assert outer_src.count(old_b85) == 1 and outer_src.count(old_sha) == 1
    new_outer = outer_src.replace(old_b85, new_b85, 1).replace(old_sha, new_sha, 1)

    rt_txt = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", new_outer).group(1))).decode("utf-8")
    assert hashlib.sha256(rt_txt.encode("utf-8")).hexdigest() == new_sha
    for needle in ("apex_extlib_scores.json", "Source C compliance (rule 750330)", "Source D compliance (rule 750330)"):
        assert needle in rt_txt, f"Missing {needle!r} in roundtrip cell16"

    out_cell = dict(cell16_obj)
    out_cell["source"] = [line + "\n" for line in new_outer.splitlines()]
    return out_cell


def build(
    cosmorin_dump: Path,
    out_dir: Path,
    owner: str = DEFAULT_OWNER,
    weights_dataset: str | None = None,
) -> None:
    """Assemble and validate the Wave-197 Kaggle submission notebook."""
    if weights_dataset is None:
        weights_dataset = f"{owner}/enveda-075-phase3-weights-v3"
    compile(W196_KEEP1_3FAM_PCWIDE_CELL, "w196_keep1_3fam_pcwide.py", "exec")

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
        + [_compress_cell(W196_KEEP1_3FAM_PCWIDE_CELL, "w196_keep1_3fam_pcwide")]
        + nb["cells"][idx_neon17 + 1 :]
    )
    nb["cells"] = new_cells

    datasets = list(meta_src["dataset_data_sources"])
    for extra in (
        "ahmedberatozer/casmi26-fiora-os-v1",
        weights_dataset,
        "nakhun/casmi26-extlib2",
        "kyuoma45/casmi26-t-extlib",
    ):
        if extra not in datasets:
            datasets.append(extra)
    assert len(datasets) == 28, f"Expected 28 datasets, got {len(datasets)}: {datasets}"

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_txt = json.dumps(nb, separators=(",", ":"))
    nb_bytes = len(nb_txt.encode("utf-8"))
    assert nb_bytes < 1_000_000, f"Notebook too large: {nb_bytes} bytes"
    (out_dir / "run.ipynb").write_text(nb_txt)

    kmeta = {
        "id": f"{owner}/enveda-075-w197-extlib-full-keep1-3fam",
        "title": "enveda-075-w197-extlib-full-keep1-3fam",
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
        f"Built {out_dir / 'run.ipynb'} (owner={owner}, weights={weights_dataset}, cells={len(new_cells)}, "
        f"bytes={nb_bytes}, datasets={len(datasets)})",
        flush=True,
    )


def main() -> None:
    """CLI entry point for building Wave-197."""
    p = argparse.ArgumentParser()
    p.add_argument("--cosmorin-dump", type=Path, default=DEFAULT_COSMORIN_DUMP)
    p.add_argument("--owner", type=str, default=DEFAULT_OWNER)
    p.add_argument("--weights-dataset", type=str, default=None)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    build(args.cosmorin_dump, args.out_dir, owner=args.owner, weights_dataset=args.weights_dataset)


if __name__ == "__main__":
    main()
