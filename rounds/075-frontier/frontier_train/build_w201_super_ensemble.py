"""Build Wave-201 Kaggle submission notebook."""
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
from build_w197_extlib_keep1_3fam import patch_cell0_enable_extlib2
from build_w200_9fam_extlib import DEFAULT_COSMORIN_DUMP, patch_cell16_add_source_f

DEFAULT_OWNER = "zhuating"
RUNTIME_SRC = Path(__file__).resolve().parent / "w201_cell_runtime.py"

POLICY_DEFAULTS = {
    "w201a_keep1_slot2": ("enveda-075-w201a-keep1-s2-extlib", Path("/private/tmp/work_m2/w201a_keep1_s2_zhuating")),
    "w201b_c6of8_slot2": ("enveda-075-w201b-c6of8-s2-extlib", Path("/private/tmp/work_m2/w201b_c6of8_s2_zhuating")),
    "w201c_c6of8_slot1": ("enveda-075-w201c-c6of8-s1-extlib", Path("/private/tmp/work_m2/w201c_c6of8_s1_zhuating")),
}


def load_w201_cell_source(policy: str = "w201b_c6of8_slot2") -> str:
    """Load, toggle W201_POLICY, and compile-verify the Wave-201 runtime cell."""
    assert policy in POLICY_DEFAULTS, policy
    src = RUNTIME_SRC.read_text(encoding="utf-8")
    target = 'W201_POLICY = "w201b_c6of8_slot2"  # "w201a_keep1_slot2", "w201b_c6of8_slot2", or "w201c_c6of8_slot1"'
    assert src.count(target) == 1, "Missing W201_POLICY anchor in w201_cell_runtime.py"
    src = src.replace(target, f'W201_POLICY = "{policy}"', 1)
    ast.parse(src)
    compile(src, "w201_super_ensemble.py", "exec")
    return src


def patch_frozen_pc_wide_cell_w201(cell5_obj: dict) -> dict:
    """Upgrade fcell[34] pc_wide_lists.json items to 4-tuples [smi, k14, sc, pop]."""
    c5 = patch_frozen_pc_wide_cell(cell5_obj)
    outer_src = "".join(c5["source"])
    m_b85 = re.search(r"b85decode\('([^']+)'\)", outer_src)
    m_sha = re.search(r"sha256\(_v66ag_body\)\.hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", outer_src)
    assert m_b85 is not None and m_sha is not None
    old_b85, old_outer_sha = m_b85.group(1), m_sha.group(1)

    dec5_bytes = lzma.decompress(base64.b85decode(old_b85))
    assert hashlib.sha256(dec5_bytes).hexdigest() == old_outer_sha
    dec5 = dec5_bytes.decode("utf-8")

    m_fsha = re.search(r"FROZEN_SHA256\s*=\s*'([0-9a-f]{64})'", dec5)
    m_fb64 = re.search(r"FROZEN_B64\s*=\s*'([0-9A-Za-z+/=]+)'", dec5)
    assert m_fsha is not None and m_fb64 is not None
    old_fsha, old_fb64 = m_fsha.group(1), m_fb64.group(1)

    fbytes = base64.b64decode(old_fb64)
    assert hashlib.sha256(fbytes).hexdigest() == old_fsha
    fnb = json.loads(fbytes.decode("utf-8"))

    f34_src = "".join(fnb["cells"][34]["source"])
    f34_lines = f34_src.splitlines()
    v17_str = ast.literal_eval(f34_lines[0].split(" = ", 1)[1])

    old_item = "_w_items.append([smis[idx[int(j)]], k])"
    new_item = "_w_items.append([smis[idx[int(j)]], k, round(float(sc[int(j)]), 5), round(float(pop[idx[int(j)]]), 5)])"
    assert v17_str.count(old_item) == 2, f"Expected 2 occurrences of old_item, got {v17_str.count(old_item)}"
    v17_patched = v17_str.replace(old_item, new_item)
    compile(v17_patched, "fcell34_v17_w201.py", "exec")

    f34_lines[0] = f"V17_PATCH = {v17_patched!r}"
    f34_patched = "\n".join(f34_lines) + "\n"
    compile(f34_patched, "fcell34_w201.py", "exec")

    fnb["cells"][34]["source"] = [line + "\n" for line in f34_patched.splitlines()]
    new_fbytes = json.dumps(fnb, separators=(",", ":")).encode("utf-8")
    new_fsha = hashlib.sha256(new_fbytes).hexdigest()
    new_fb64 = base64.b64encode(new_fbytes).decode("ascii")

    new_dec5 = dec5.replace(old_fsha, new_fsha, 1).replace(old_fb64, new_fb64, 1)
    new_dec5_bytes = new_dec5.encode("utf-8")
    new_outer_sha = hashlib.sha256(new_dec5_bytes).hexdigest()
    new_b85 = base64.b85encode(lzma.compress(new_dec5_bytes)).decode("ascii")
    new_outer = outer_src.replace(old_b85, new_b85, 1).replace(old_outer_sha, new_outer_sha, 1)

    rt_dec5 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", new_outer).group(1)))
    assert hashlib.sha256(rt_dec5).hexdigest() == new_outer_sha
    rt_fb64 = re.search(r"FROZEN_B64\s*=\s*'([0-9A-Za-z+/=]+)'", rt_dec5.decode("utf-8")).group(1)
    rt_f34 = "".join(json.loads(base64.b64decode(rt_fb64).decode("utf-8"))["cells"][34]["source"])
    assert "round(float(pop[idx[int(j)]]), 5)" in rt_f34

    out_cell = dict(c5)
    out_cell["source"] = [line + "\n" for line in new_outer.splitlines()]
    return out_cell


def patch_cell16_add_sources_f_g(cell16_obj: dict) -> dict:
    """Extend Cell 16 (A+B+C+D+F) with Source G p2-clean-speclib numpy CSR sidecar."""
    c16 = patch_cell16_add_source_f(cell16_obj)
    outer_src = "".join(c16["source"])
    m_b85 = re.search(r"b85decode\('([^']+)'\)", outer_src)
    m_sha = re.search(r"sha256\(_v66ag_body\)\.hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", outer_src)
    assert m_b85 is not None and m_sha is not None
    old_b85, old_sha = m_b85.group(1), m_sha.group(1)

    body_bytes = lzma.decompress(base64.b85decode(old_b85))
    assert hashlib.sha256(body_bytes).hexdigest() == old_sha
    body = body_bytes.decode("utf-8")

    load_anchor = "  index_array = np.array([r[sort_idx] for r in sorted_refs], dtype=np.float64)\n  del refs\n  gc.collect()\n"
    load_repl = (
        "  index_array = np.array([r[sort_idx] for r in sorted_refs], dtype=np.float64)\n"
        "  del refs\n"
        "  gc.collect()\n"
        "\n"
        "  # Source G: oxfffs/casmi26-p2-clean-speclib (CSR numpy sidecar, rule 750330 checked)\n"
        "  p2_loaded = False\n"
        "  p2_skip = p2_offs = p2_mz = p2_w = p2_pol = p2_add = p2_smi = p2_order = p2_idx_arr = None\n"
        "  p2_count = 0\n"
        "  p2_meta_hits = sorted([p for p in glob.glob(inp + '/**/p2_speclib_meta.parquet', recursive=True) if _valid_inp(p)], key=len)\n"
        "  p2_peaks_hits = sorted([p for p in glob.glob(inp + '/**/p2_speclib_peaks.npz', recursive=True) if _valid_inp(p)], key=len)\n"
        "  if p2_meta_hits and p2_peaks_hits:\n"
        "    try:\n"
        "      print(f'[apex-extlib] Loading Source G (p2_speclib) from {p2_meta_hits[0]}...')\n"
        "      p2_meta = pd.read_parquet(p2_meta_hits[0])\n"
        "      p2_skip = np.zeros(len(p2_meta), dtype=bool)\n"
        "      if globals().get('EXTLIB_NIST_CLEAN', True):\n"
        "        for _c in p2_meta.columns:\n"
        "          if p2_meta[_c].dtype == object:\n"
        "            p2_skip |= p2_meta[_c].astype(str).str.contains(r'\\bnist', case=False, na=False, regex=True).values\n"
        "      print(f'[apex-extlib] Source G compliance (rule 750330): excluded_rows={int(p2_skip.sum())} matched_rows_from_excluded=0')\n"
        "      p2_pk = np.load(p2_peaks_hits[0])\n"
        "      p2_offs = p2_pk['offs']\n"
        "      p2_mz = p2_pk['mz']\n"
        "      p2_w = p2_pk['w']\n"
        "      p2_pol = p2_meta['pol'].to_numpy(dtype=np.int8)\n"
        "      p2_add = p2_meta['adduct'].astype(str).tolist()\n"
        "      p2_smi = p2_meta['smiles'].astype(str).tolist()\n"
        "      p2_sv = (p2_meta['exact_mass'] if use_cross_adduct else p2_meta['precursor_mz']).to_numpy(dtype=np.float64)\n"
        "      p2_order = np.argsort(p2_sv, kind='stable')\n"
        "      p2_idx_arr = p2_sv[p2_order]\n"
        "      p2_count = int((~p2_skip).sum())\n"
        "      del p2_meta, p2_pk, p2_sv\n"
        "      gc.collect()\n"
        "      p2_loaded = True\n"
        "      print(f'[apex-extlib] Source G active spectra: {p2_count} (total_clean~={len(index_array) + p2_count})')\n"
        "    except Exception as e:\n"
        "      print(f'[apex-extlib] Source G loading error: {e}')\n"
        "\n"
        "  def calc_cosine_p2(qm, qi, rm, rw, tol=0.015):\n"
        "    if len(qm) == 0 or len(rm) == 0:\n"
        "      return 0.0, 0\n"
        "    qa = np.sqrt(np.asarray(qi, dtype=np.float64))\n"
        "    qa = qa / (np.linalg.norm(qa) + 1e-12)\n"
        "    rm = np.asarray(rm, dtype=np.float64)\n"
        "    ra = np.asarray(rw, dtype=np.float64)\n"
        "    rn = float(np.linalg.norm(ra))\n"
        "    if rn <= 0.0:\n"
        "      return 0.0, 0\n"
        "    ra = ra / (rn + 1e-12)\n"
        "    j0 = np.searchsorted(rm, qm - tol, 'left')\n"
        "    j1 = np.searchsorted(rm, qm + tol, 'right')\n"
        "    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]\n"
        "    if not pairs:\n"
        "      return 0.0, 0\n"
        "    pairs.sort(reverse=True)\n"
        "    ui, uj, s, n = set(), set(), 0.0, 0\n"
        "    for p, i, j in pairs:\n"
        "      if i in ui or j in uj:\n"
        "        continue\n"
        "      ui.add(i); uj.add(j); s += p; n += 1\n"
        "    return float(s), n\n"
    )

    loop_anchor = "          if n_matched >= K_PEAKS and cos > best_match[0]:\n            best_match = (cos, n_matched, ref[7], q_nm)\n"
    loop_repl = (
        "          if n_matched >= K_PEAKS and cos > best_match[0]:\n"
        "            best_match = (cos, n_matched, ref[7], q_nm)\n"
        "        if p2_loaded:\n"
        "          q_key = q_nm if use_cross_adduct else q_prec\n"
        "          p2_lo = np.searchsorted(p2_idx_arr, q_key - tol, 'left')\n"
        "          p2_hi = np.searchsorted(p2_idx_arr, q_key + tol, 'right')\n"
        "          for p2_pos in range(p2_lo, p2_hi):\n"
        "            ri = int(p2_order[p2_pos])\n"
        "            if p2_skip[ri] or int(p2_pol[ri]) != q_mode:\n"
        "              continue\n"
        "            if use_cross_adduct and not _is_adduct_compatible(q_adduct, p2_add[ri]):\n"
        "              continue\n"
        "            st_p, en_p = int(p2_offs[ri]), int(p2_offs[ri + 1])\n"
        "            if en_p - st_p < K_PEAKS:\n"
        "              continue\n"
        "            c_p2, nm_p2 = calc_cosine_p2(q_mz, q_it, p2_mz[st_p:en_p], p2_w[st_p:en_p])\n"
        "            if nm_p2 >= K_PEAKS and c_p2 > best_match[0]:\n"
        "              best_match = (c_p2, nm_p2, p2_smi[ri], q_nm)\n"
    )

    free_anchor = "  del sorted_refs\n  gc.collect()\n  res_df = sub.copy()\n"
    free_repl = (
        "  del sorted_refs, p2_offs, p2_mz, p2_w, p2_pol, p2_add, p2_smi, p2_order, p2_idx_arr, p2_skip\n"
        "  gc.collect()\n"
        "  res_df = sub.copy()\n"
    )

    aud_anchor = "      mass_rejected=mass_rejected,\n      elapsed_s=elapsed,\n  )\n"
    aud_repl = "      mass_rejected=mass_rejected,\n      p2_spectra=p2_count,\n      elapsed_s=elapsed,\n  )\n"

    patched = body
    for target, repl in [(load_anchor, load_repl), (loop_anchor, loop_repl), (free_anchor, free_repl), (aud_anchor, aud_repl)]:
        cnt = patched.count(target)
        assert cnt == 1, f"Expected 1 occurrence of {target!r}, got {cnt}"
        patched = patched.replace(target, repl, 1)

    compile(patched, "cell16_extlib_w201.py", "exec")
    new_bytes = patched.encode("utf-8")
    new_sha = hashlib.sha256(new_bytes).hexdigest()
    new_b85 = base64.b85encode(lzma.compress(new_bytes)).decode("ascii")
    new_outer = outer_src.replace(old_b85, new_b85, 1).replace(old_sha, new_sha, 1)

    rt_txt = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", new_outer).group(1))).decode("utf-8")
    assert hashlib.sha256(rt_txt.encode("utf-8")).hexdigest() == new_sha
    for needle in ("Source G compliance (rule 750330)", "calc_cosine_p2", "p2_spectra=p2_count"):
        assert needle in rt_txt, f"Missing {needle!r} in cell16 roundtrip"

    out_cell = dict(c16)
    out_cell["source"] = [line + "\n" for line in new_outer.splitlines()]
    return out_cell


def build(
    cosmorin_dump: Path,
    out_dir: Path | None = None,
    owner: str = DEFAULT_OWNER,
    slug: str | None = None,
    weights_dataset: str | None = None,
    policy: str = "w201b_c6of8_slot2",
) -> None:
    """Assemble and validate Wave-201 submission package."""
    def_slug, def_out = POLICY_DEFAULTS[policy]
    slug = slug or def_slug
    out_dir = out_dir or def_out
    weights_dataset = weights_dataset or f"{owner}/enveda-075-phase3-weights-v5"

    cell_src = load_w201_cell_source(policy=policy)
    raw_obj = json.loads(cosmorin_dump.read_text())
    meta_src = raw_obj["metadata"]
    nb = json.loads(raw_obj["blob"]["source"])

    code_indices = [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
    assert len(code_indices) == 41, f"Expected 41 code cells, got {len(code_indices)}"
    idx_cell0, idx_cell5, idx_cell16 = code_indices[0], code_indices[5], code_indices[16]
    idx_neon17, idx_proof = code_indices[39], code_indices[40]
    assert idx_proof > idx_neon17

    nb["cells"][idx_cell0] = patch_cell0_enable_extlib2(nb["cells"][idx_cell0])
    nb["cells"][idx_cell5] = patch_frozen_pc_wide_cell_w201(nb["cells"][idx_cell5])
    nb["cells"][idx_cell16] = patch_cell16_add_sources_f_g(nb["cells"][idx_cell16])

    c_neon_src = "".join(nb["cells"][idx_neon17]["source"])
    assert "run_neon17_e160_12arch_fdb_fusion" in c_neon_src
    assert "000-v66ag-proof.json" in "".join(nb["cells"][idx_proof]["source"])

    new_cells = (
        nb["cells"][:idx_neon17]
        + [_compress_cell(c_neon_src, "cosmorin_cell39_neon17_12arch_fdb")]
        + [_compress_cell(cell_src, "w201_super_ensemble")]
        + nb["cells"][idx_neon17 + 1 :]
    )
    nb["cells"] = new_cells

    for c_obj in nb["cells"]:
        if c_obj.get("cell_type") == "code":
            ast.parse("".join(c_obj.get("source", [])))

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
        "odyssey189/casmi26-c-timsice-ft0twin-v1",
        "oxfffs/casmi26-p2-clean-speclib",
    ):
        if extra not in datasets:
            datasets.append(extra)
    assert len(datasets) == 35, f"Expected 35 datasets, got {len(datasets)}: {datasets}"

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
        f"Built {out_dir / 'run.ipynb'} (id={owner}/{slug}, weights={weights_dataset}, policy={policy}, "
        f"cells={len(new_cells)}, bytes={nb_bytes}, datasets={len(datasets)})",
        flush=True,
    )


def main() -> None:
    """CLI entry point for building Wave-201 variants."""
    p = argparse.ArgumentParser()
    p.add_argument("--cosmorin-dump", type=Path, default=DEFAULT_COSMORIN_DUMP)
    p.add_argument("--owner", type=str, default=DEFAULT_OWNER)
    p.add_argument("--slug", type=str, default=None)
    p.add_argument("--weights-dataset", type=str, default=None)
    p.add_argument("--policy", choices=list(POLICY_DEFAULTS), default="w201b_c6of8_slot2")
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    build(
        args.cosmorin_dump,
        out_dir=args.out_dir,
        owner=args.owner,
        slug=args.slug,
        weights_dataset=args.weights_dataset,
        policy=args.policy,
    )


if __name__ == "__main__":
    main()
