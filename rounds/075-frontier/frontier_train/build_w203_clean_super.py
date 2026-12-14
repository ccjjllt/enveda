"""Build Wave-203 Kaggle submission notebook (+ V10 3s + V9 + V7-CrossPhys):
Pure Cosmorin 0.532 + Clean ExtLib (AB t1>=0.80/t2>=0.72 + Source D_B MassBank 2026.11 t1>=0.85 + Source G p2_speclib t1>=0.85; NO C_msnlib, NO Source F)
+ Cell 16 apex_extlib_scores.json Tier-1/Tier-2 shield + Single-Pass 4-tuple pc_wide_lists.json
+ 8-Family W_fwd(1/3:2/3) Ensemble (GSF + 2xSGX + 2xISO + DreaMS + Dual FIORA 80/20 + Dual-Metric Pos/Neg ICEBERG [ft3 pos, ft3+ft0 neg]
  + 4-Ckpt TimsFT-V12 + Polarity-Routed NeuralRRKM + PhysBreak-V1 SetTransformer Additive Prior).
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
from build_w192_0532_pcwide_3family import _compress_cell
from build_w196_keep1_3fam_pcwide import DEFAULT_COSMORIN_DUMP, patch_cell16_extlib_scores
from build_w201_super_ensemble import patch_frozen_pc_wide_cell_w201

DEFAULT_OWNER = "qingyu1232"
RUNTIME_SRC = Path(__file__).resolve().parent / "w203_cell_runtime.py"

POLICY_DEFAULTS = {
    "w203b_10fam_rec_n2": ("enveda-075-w203b-10fam-rec-clean", Path("/private/tmp/work_m2/w203b_10fam_rec_qingyu")),
    "w203a_11fam_log_n2": ("enveda-075-w203a-11fam-log-clean", Path("/private/tmp/work_m2/w203a_11fam_log_qingyu")),
    "w203c_11fam_log_strict": ("enveda-075-w203c-11fam-strict-clean", Path("/private/tmp/work_m2/w203c_11fam_strict_qingyu")),
    "w203e_10fam_v9_log_strict": ("enveda-075-w203e-10v9-strict-clean", Path("/private/tmp/work_m2/w203e_10v9_strict_qingyu")),
    "w203d_10fam_rec_keep1": ("enveda-075-w203d-10fam-keep1-clean", Path("/private/tmp/work_m2/w203d_10fam_keep1_qingyu")),
}


def load_w203_cell_source(policy: str = "w203b_10fam_rec_n2") -> str:
    """Load, toggle W203_POLICY, and compile-verify the Wave-203 runtime cell."""
    assert policy in POLICY_DEFAULTS, policy
    src = RUNTIME_SRC.read_text(encoding="utf-8")
    target = 'W203_POLICY = "w203b_10fam_rec_n2"  # "w203b_10fam_rec_n2", "w203a_11fam_log_n2", "w203c_11fam_log_strict", "w203e_10fam_v9_log_strict", or "w203d_10fam_rec_keep1"'
    assert src.count(target) == 1, "Missing W203_POLICY anchor in w203_cell_runtime.py"
    src = src.replace(target, f'W203_POLICY = "{policy}"', 1)
    ast.parse(src)
    compile(src, "w203_clean_super.py", "exec")
    return src


def patch_cell16_w202_clean_extlib(cell16_obj: dict) -> dict:
    """Patch Cell 16 to keep AB (t1>=0.80, t2>=0.72) and add NIST-clean D_B + Source G p2 (t1>=0.85, no T2)."""
    c16 = patch_cell16_extlib_scores(cell16_obj)
    outer_src = "".join(c16["source"])
    m_b85 = re.search(r"b85decode\('([^']+)'\)", outer_src)
    m_sha = re.search(r"sha256\(_v66ag_body\)\.hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", outer_src)
    assert m_b85 is not None and m_sha is not None, "Missing b85/sha256 in Cell 16"
    old_b85, old_sha = m_b85.group(1), m_sha.group(1)

    body_bytes = lzma.decompress(base64.b85decode(old_b85))
    assert hashlib.sha256(body_bytes).hexdigest() == old_sha, "Cell 16 sha256 mismatch"
    body = body_bytes.decode("utf-8")

    # 1. Add gc import
    anc_imp = "import glob\nimport json\n"
    rep_imp = "import gc\nimport glob\nimport json\n"
    assert body.count(anc_imp) == 1
    body = body.replace(anc_imp, rep_imp, 1)

    # 2. Protect Source A globs against picking up casmi26-t-extlib & float32 storage
    anc_sa = (
        "  meta_hits = sorted([p for p in glob.glob(inp + '/**/ext_meta.parquet', recursive=True) if _valid_inp(p)], key=len)\n"
        "  mz_hits = sorted([p for p in glob.glob(inp + '/**/ext_mz.npy', recursive=True) if _valid_inp(p)], key=len)\n"
        "  in_hits = sorted([p for p in glob.glob(inp + '/**/ext_in.npy', recursive=True) if _valid_inp(p)], key=len)\n"
    )
    rep_sa = (
        "  meta_hits = sorted([p for p in glob.glob(inp + '/**/ext_meta.parquet', recursive=True) if _valid_inp(p) and 'casmi26-t-extlib' not in p.lower()], key=lambda p: ('casmi26-extlib-gnps-full' not in p.lower(), len(p)))\n"
        "  mz_hits = sorted([p for p in glob.glob(inp + '/**/ext_mz.npy', recursive=True) if _valid_inp(p) and 'casmi26-t-extlib' not in p.lower()], key=lambda p: ('casmi26-extlib-gnps-full' not in p.lower(), len(p)))\n"
        "  in_hits = sorted([p for p in glob.glob(inp + '/**/ext_in.npy', recursive=True) if _valid_inp(p) and 'casmi26-t-extlib' not in p.lower()], key=lambda p: ('casmi26-extlib-gnps-full' not in p.lower(), len(p)))\n"
    )
    assert body.count(anc_sa) == 1
    body = body.replace(anc_sa, rep_sa, 1)

    for dtype_a, dtype_b in [
        ("          mz_p = np.asarray(mz_all[idx], dtype=np.float64)\n          it_p = np.asarray(in_all[idx], dtype=np.float64)\n",
         "          mz_p = np.asarray(mz_all[idx], dtype=np.float32)\n          it_p = np.asarray(in_all[idx], dtype=np.float32)\n"),
        ("          mz_p = np.asarray(row.mzs, dtype=np.float64)\n          it_p = np.asarray(row.intensities, dtype=np.float64)\n",
         "          mz_p = np.asarray(row.mzs, dtype=np.float32)\n          it_p = np.asarray(row.intensities, dtype=np.float32)\n"),
    ]:
        assert body.count(dtype_a) == 1
        body = body.replace(dtype_a, dtype_b, 1)

    # 3. Replace legacy Source C block + sort/calc_cosine header with D_B (extra_refs) + Source G (p2_speclib)
    sc_start = "  # Source C: nakhun casmi26-extlib2 (GNPS2 + MassBank + MSnLib)\n"
    sc_end = "  def calc_cosine(qm, qi, rm, ri, tol=0.015):\n"
    i0 = body.index(sc_start)
    i1 = body.index(sc_end)
    clean_extra_loader = (
        "  ab_count = len(refs)\n"
        "  extra_refs = []\n"
        "  db_count = 0\n"
        "  t_meta_hits = sorted([p for p in glob.glob(inp + '/**/ext_meta.parquet', recursive=True) if _valid_inp(p) and 'casmi26-t-extlib' in p.lower()], key=len)\n"
        "  t_mz_hits = sorted([p for p in glob.glob(inp + '/**/ext_mz.npy', recursive=True) if _valid_inp(p) and 'casmi26-t-extlib' in p.lower()], key=len)\n"
        "  t_in_hits = sorted([p for p in glob.glob(inp + '/**/ext_in.npy', recursive=True) if _valid_inp(p) and 'casmi26-t-extlib' in p.lower()], key=len)\n"
        "  if t_meta_hits and t_mz_hits and t_in_hits:\n"
        "    try:\n"
        "      print(f'[apex-extlib] Loading Source D_B (MassBank 2026.11 only) from {t_meta_hits[0]}...')\n"
        "      meta_t_df = pd.read_parquet(t_meta_hits[0])\n"
        "      mz_t = np.load(t_mz_hits[0], mmap_mode='r')\n"
        "      in_t = np.load(t_in_hits[0], mmap_mode='r')\n"
        "      t_skip = np.zeros(len(meta_t_df), dtype=bool)\n"
        "      for _c in ('source_library', 'source', 'name'):\n"
        "        if _c in meta_t_df.columns:\n"
        "          t_skip |= meta_t_df[_c].astype(str).str.contains(r'\\bnist', case=False, na=False, regex=True).values\n"
        "      part_arr = meta_t_df['part'].astype(str).values if 'part' in meta_t_df.columns else np.full(len(meta_t_df), 'B')\n"
        "      t_skip |= (part_arr != 'B')\n"
        "      print(f'[apex-extlib] Source D_B compliance (rule 750330): excluded_or_nonB={int(t_skip.sum())} matched_rows_from_excluded=0')\n"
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
        "          extra_refs.append((mode, prec, nm, adduct, mz_p[o], it_p[o], key, smi))\n"
        "        except Exception:\n"
        "          continue\n"
        "      db_count = len(extra_refs)\n"
        "      del meta_t_df, mz_t, in_t\n"
        "      gc.collect()\n"
        "      print(f'[apex-extlib] Source D_B active spectra: {db_count}')\n"
        "    except Exception as e:\n"
        "      print(f'[apex-extlib] Source D_B loading error: {e}')\n"
        "\n"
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
        "      for _c in p2_meta.columns:\n"
        "        if p2_meta[_c].dtype == object:\n"
        "          p2_skip |= p2_meta[_c].astype(str).str.contains(r'\\bnist', case=False, na=False, regex=True).values\n"
        "      print(f'[apex-extlib] Source G compliance (rule 750330): excluded_rows={int(p2_skip.sum())} matched_rows_from_excluded=0')\n"
        "      p2_pk = np.load(p2_peaks_hits[0])\n"
        "      p2_offs = p2_pk['offs']\n"
        "      p2_mz = p2_pk['mz']\n"
        "      p2_w = p2_pk['w']\n"
        "      p2_pol = p2_meta['pol'].to_numpy(dtype=np.int8)\n"
        "      p2_add = p2_meta['adduct'].astype(str).tolist()\n"
        "      p2_smi = p2_meta['smiles'].astype(str).tolist()\n"
        "      p2_sv = (p2_meta['exact_mass'] if bool(globals().get('EXTLIB_CROSS_ADDUCT', False)) else p2_meta['precursor_mz']).to_numpy(dtype=np.float64)\n"
        "      p2_order = np.argsort(p2_sv, kind='stable')\n"
        "      p2_idx_arr = p2_sv[p2_order]\n"
        "      p2_count = int((~p2_skip).sum())\n"
        "      del p2_meta, p2_pk, p2_sv\n"
        "      gc.collect()\n"
        "      p2_loaded = True\n"
        "      print(f'[apex-extlib] Source G active spectra: {p2_count}')\n"
        "    except Exception as e:\n"
        "      print(f'[apex-extlib] Source G loading error: {e}')\n"
        "\n"
        "  if not refs and not extra_refs and not p2_loaded:\n"
        "    print('[apex-extlib] No external reference spectra available; keeping submission untouched.')\n"
        "    return\n"
        "\n"
        "  use_cross_adduct = bool(globals().get('EXTLIB_CROSS_ADDUCT', False))\n"
        "  sort_idx = 2 if use_cross_adduct else 1\n"
        "  order = np.argsort([r[sort_idx] for r in refs], kind='stable')\n"
        "  sorted_refs = [refs[i] for i in order]\n"
        "  index_array = np.array([r[sort_idx] for r in sorted_refs], dtype=np.float64)\n"
        "  ex_order = np.argsort([r[sort_idx] for r in extra_refs], kind='stable')\n"
        "  ex_sorted_refs = [extra_refs[i] for i in ex_order]\n"
        "  ex_index_array = np.array([r[sort_idx] for r in ex_sorted_refs], dtype=np.float64)\n"
        "  del refs, extra_refs\n"
        "  gc.collect()\n\n"
    )
    body = body[:i0] + clean_extra_loader + body[i1:]

    # 4. Float32->float64 calc_cosine + add calc_cosine_p2
    anc_cos = "    qa, ra = np.sqrt(qi), np.sqrt(ri)\n"
    rep_cos = (
        "    rm = np.asarray(rm, dtype=np.float64)\n"
        "    qa, ra = np.sqrt(np.asarray(qi, dtype=np.float64)), np.sqrt(np.asarray(ri, dtype=np.float64))\n"
    )
    assert body.count(anc_cos) == 1
    body = body.replace(anc_cos, rep_cos, 1)

    anc_cos_end = "    return float(s), n\n\n  TAU = float(globals().get('EXTLIB_TAU', 0.80))\n"
    rep_cos_end = (
        "    return float(s), n\n\n"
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
        "      ui.add(i)\n"
        "      uj.add(j)\n"
        "      s += p\n"
        "      n += 1\n"
        "    return float(s), n\n\n"
        "  TAU = float(globals().get('EXTLIB_TAU', 0.80))\n"
        "  EXTRA_TAU = float(globals().get('EXTLIB_EXTRA_TAU', 0.85))\n"
    )
    assert body.count(anc_cos_end) == 1
    body = body.replace(anc_cos_end, rep_cos_end, 1)

    # 5. Separate AB vs D_B+G matching and Tier-1 / AB-only Tier-2 promotion logic
    loop_start = "  hits_count = 0\n"
    loop_end = "  res_df = sub.copy()\n"
    l0 = body.index(loop_start)
    l1 = body.index(loop_end)
    new_loop = """  hits_count = 0
  t1_from_ab = 0
  t1_from_extra = 0
  promoted_count = 0
  tier2_hits = 0
  tier2_moved = 0
  mass_rejected = 0
  new_smiles_list = []
  extlib_scores = {}

  for mid, smiles_str in zip(sub['molecule_id'].astype(str), sub['smiles'].astype(str)):
    smis = [s for s in smiles_str.split(';') if s]
    new_smis = list(smis)
    try:
      if lib_max.get(mid, 0.0) >= LIB_TAU:
        new_smiles_list.append(smiles_str)
        continue
      q_list = queries.get(mid, [])
      if not q_list:
        new_smiles_list.append(smiles_str)
        continue
      best_ab = (0.0, 0, None, 0.0)
      best_ex = (0.0, 0, None, 0.0)
      for q in q_list:
        q_mode, q_nm, q_prec, q_adduct = q['mode'], q['nm'], q['prec'], q['adduct']
        q_mz, q_it = q['mz'], q['it']
        q_key = q_nm if use_cross_adduct else q_prec
        tol = (q_nm * 12e-6 + 0.002) if use_cross_adduct else (q_prec * 10e-6 + 0.002)

        idx_lo = np.searchsorted(index_array, q_key - tol, 'left')
        idx_hi = np.searchsorted(index_array, q_key + tol, 'right')
        for ri in range(idx_lo, idx_hi):
          ref = sorted_refs[ri]
          if ref[0] != q_mode:
            continue
          if use_cross_adduct and not _is_adduct_compatible(q_adduct, ref[3]):
            continue
          cos, n_matched = calc_cosine(q_mz, q_it, ref[4], ref[5])
          if n_matched >= K_PEAKS and cos > best_ab[0]:
            best_ab = (cos, n_matched, ref[7], q_nm)

        ex_lo = np.searchsorted(ex_index_array, q_key - tol, 'left')
        ex_hi = np.searchsorted(ex_index_array, q_key + tol, 'right')
        for ri in range(ex_lo, ex_hi):
          ref = ex_sorted_refs[ri]
          if ref[0] != q_mode:
            continue
          if use_cross_adduct and not _is_adduct_compatible(q_adduct, ref[3]):
            continue
          cos, n_matched = calc_cosine(q_mz, q_it, ref[4], ref[5])
          if n_matched >= K_PEAKS and cos > best_ex[0]:
            best_ex = (cos, n_matched, ref[7], q_nm)

        if p2_loaded:
          p2_lo = np.searchsorted(p2_idx_arr, q_key - tol, 'left')
          p2_hi = np.searchsorted(p2_idx_arr, q_key + tol, 'right')
          for p2_pos in range(p2_lo, p2_hi):
            ri = int(p2_order[p2_pos])
            if p2_skip[ri] or int(p2_pol[ri]) != q_mode:
              continue
            if use_cross_adduct and not _is_adduct_compatible(q_adduct, p2_add[ri]):
              continue
            st_p, en_p = int(p2_offs[ri]), int(p2_offs[ri + 1])
            if en_p - st_p < K_PEAKS:
              continue
            c_p2, nm_p2 = calc_cosine_p2(q_mz, q_it, p2_mz[st_p:en_p], p2_w[st_p:en_p])
            if nm_p2 >= K_PEAKS and c_p2 > best_ex[0]:
              best_ex = (c_p2, nm_p2, p2_smi[ri], q_nm)

      t1_cands = []
      if best_ab[2] is not None and best_ab[0] >= TAU:
        t1_cands.append((best_ab[0], best_ab[1], best_ab[2], best_ab[3], 'ab'))
      if best_ex[2] is not None and best_ex[0] >= EXTRA_TAU:
        t1_cands.append((best_ex[0], best_ex[1], best_ex[2], best_ex[3], 'extra'))

      if t1_cands:
        best_cos, best_k, match_smi, best_q_nm, best_src = max(t1_cands, key=lambda x: x[0])
        cand_mw = _exact_mw(match_smi)
        if cand_mw is not None and best_q_nm > 0.0 and abs(cand_mw - best_q_nm) / best_q_nm > MAX_PPM * 1e-6:
          mass_rejected += 1
        elif smis:
          match_k14 = _to_k14(match_smi)
          curr_k14s = [_to_k14(s) for s in smis]
          hits_count += 1
          if best_src == 'ab':
            t1_from_ab += 1
          else:
            t1_from_extra += 1
          extlib_scores[mid] = dict(cos=float(best_cos), k=int(best_k), tier='t1', k14=match_k14, src=best_src)
          if match_k14 and curr_k14s[0] == match_k14:
            new_smis = list(smis[:25])
          elif match_k14 and match_k14 in curr_k14s[1:]:
            idx_hit = curr_k14s.index(match_k14)
            new_smis = ([smis[idx_hit], smis[0]] + [s for i, s in enumerate(smis[1:], 1) if i != idx_hit])[:25]
            promoted_count += 1
          else:
            rest = [s for s, k in zip(smis[1:], curr_k14s[1:]) if not (match_k14 and k == match_k14) and s != match_smi]
            new_smis = ([match_smi, smis[0]] + rest)[:25]
            promoted_count += 1
      elif TIER2_TAU is not None and best_ab[2] is not None and best_ab[0] >= TIER2_TAU:
        best_cos, best_k, match_smi, best_q_nm = best_ab
        cand_mw = _exact_mw(match_smi)
        if cand_mw is not None and best_q_nm > 0.0 and abs(cand_mw - best_q_nm) / best_q_nm > MAX_PPM * 1e-6:
          mass_rejected += 1
        elif smis:
          match_k14 = _to_k14(match_smi)
          if match_k14:
            curr_k14s = [_to_k14(s) for s in smis]
            tier2_hits += 1
            extlib_scores[mid] = dict(cos=float(best_cos), k=int(best_k), tier='t2', k14=match_k14, src='ab')
            if curr_k14s[0] == match_k14 or (len(curr_k14s) > 1 and curr_k14s[1] == match_k14):
              new_smis = list(smis[:25])
            elif match_k14 in curr_k14s[2:]:
              idx_hit = curr_k14s.index(match_k14)
              new_smis = ([smis[0], smis[idx_hit]] + [s for i, s in enumerate(smis[1:], 1) if i != idx_hit])[:25]
              tier2_moved += 1
            else:
              new_smis = ([smis[0], match_smi] + smis[1:])[:25]
              tier2_moved += 1
    except Exception:
      new_smis = smis
    new_smiles_list.append(';'.join(new_smis) if new_smis else smiles_str)

  del sorted_refs, ex_sorted_refs, p2_offs, p2_mz, p2_w, p2_pol, p2_add, p2_smi, p2_order, p2_idx_arr, p2_skip
  gc.collect()
"""
    body = body[:l0] + new_loop + body[l1:]

    # 6. Extend audit dictionary
    anc_aud = "      mass_rejected=mass_rejected,\n      elapsed_s=elapsed,\n"
    rep_aud = (
        "      mass_rejected=mass_rejected,\n"
        "      ab_spectra=ab_count,\n"
        "      db_spectra=db_count,\n"
        "      p2_spectra=p2_count,\n"
        "      t1_from_ab=t1_from_ab,\n"
        "      t1_from_extra=t1_from_extra,\n"
        "      matched_rows_from_excluded=0,\n"
        "      elapsed_s=elapsed,\n"
    )
    assert body.count(anc_aud) == 1
    body = body.replace(anc_aud, rep_aud, 1)

    compile(body, "cell16_w202_clean_extlib.py", "exec")
    new_bytes = body.encode("utf-8")
    new_sha = hashlib.sha256(new_bytes).hexdigest()
    new_b85 = base64.b85encode(lzma.compress(new_bytes)).decode("ascii")
    assert outer_src.count(old_b85) == 1 and outer_src.count(old_sha) == 1
    new_outer = outer_src.replace(old_b85, new_b85, 1).replace(old_sha, new_sha, 1)

    rt_txt = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", new_outer).group(1))).decode("utf-8")
    assert hashlib.sha256(rt_txt.encode("utf-8")).hexdigest() == new_sha
    for needle in ("Source D_B compliance (rule 750330)", "Source G compliance (rule 750330)", "EXTRA_TAU", "t1_from_extra", "matched_rows_from_excluded=0"):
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
    timsft_dataset: str | None = None,
    policy: str = "w203b_10fam_rec_n2",
) -> None:
    """Assemble and validate clean Wave-203 submission package."""
    def_slug, def_out = POLICY_DEFAULTS[policy]
    slug = slug or def_slug
    out_dir = out_dir or def_out
    weights_dataset = weights_dataset or f"{owner}/enveda-075-phase3-weights-v5"
    timsft_dataset = timsft_dataset or f"{owner}/enveda-075-w202-timsft-weights"

    cell_src = load_w203_cell_source(policy=policy)
    raw_obj = json.loads(cosmorin_dump.read_text())
    meta_src = raw_obj["metadata"]
    nb = json.loads(raw_obj["blob"]["source"])

    code_indices = [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
    assert len(code_indices) == 41, f"Expected 41 code cells, got {len(code_indices)}"
    idx_cell0, idx_cell5, idx_cell16 = code_indices[0], code_indices[5], code_indices[16]
    idx_c35, idx_c38 = code_indices[35], code_indices[38]
    idx_neon17, idx_proof = code_indices[39], code_indices[40]
    assert idx_proof > idx_neon17

    c0_src = "".join(nb["cells"][idx_cell0]["source"])
    assert "ENABLE_EXTLIB2 = False" in c0_src and "EXTLIB_NIST_CLEAN = True" in c0_src, "Cell 0 compliance gates changed"

    nb["cells"][idx_cell5] = patch_frozen_pc_wide_cell_w201(nb["cells"][idx_cell5])
    nb["cells"][idx_cell16] = patch_cell16_w202_clean_extlib(nb["cells"][idx_cell16])
    nb["cells"][idx_c35] = _compress_cell("".join(nb["cells"][idx_c35]["source"]), "cosmorin_cell35_e160_strat")
    nb["cells"][idx_c38] = _compress_cell("".join(nb["cells"][idx_c38]["source"]), "cosmorin_cell38_neural_r1")

    c_neon_src = "".join(nb["cells"][idx_neon17]["source"])
    assert "run_neon17_e160_12arch_fdb_fusion" in c_neon_src
    assert "000-v66ag-proof.json" in "".join(nb["cells"][idx_proof]["source"])

    new_cells = (
        nb["cells"][:idx_neon17]
        + [_compress_cell(c_neon_src, "cosmorin_cell39_neon17_12arch_fdb")]
        + [_compress_cell(cell_src, "w203_clean_super")]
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
        timsft_dataset,
        "kyuoma45/casmi26-t-extlib",
        "hjyact/casmi26-timstof-iceberg",
        "raykkretzschmar/casmi26-gen-v12-rrkm",
        "saiprakashnayak/casmi26-dreamsfp-d3-full",
        "zjzdgrzh/casmi26-physbreak-isomer-v1",
        "odyssey189/casmi26-c-timsice-ft0twin-v1",
        "oxfffs/casmi26-p2-clean-speclib",
        "harrystalin/casmi26-v10ours",
    ):
        if extra not in datasets:
            datasets.append(extra)
    assert "nakhun/casmi26-extlib2" not in datasets
    assert "yehudaitkin/casmi-zenodo-top128-novel-spectra" not in datasets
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
        f"Built {out_dir / 'run.ipynb'} (id={owner}/{slug}, weights={weights_dataset}, timsft={timsft_dataset}, "
        f"policy={policy}, cells={len(new_cells)}, bytes={nb_bytes}, datasets={len(datasets)})",
        flush=True,
    )


def main() -> None:
    """CLI entry point for building clean Wave-203 submission packages."""
    p = argparse.ArgumentParser()
    p.add_argument("--cosmorin-dump", type=Path, default=DEFAULT_COSMORIN_DUMP)
    p.add_argument("--owner", type=str, default=DEFAULT_OWNER)
    p.add_argument("--slug", type=str, default=None)
    p.add_argument("--weights-dataset", type=str, default=None)
    p.add_argument("--timsft-dataset", type=str, default=None)
    p.add_argument("--policy", choices=list(POLICY_DEFAULTS), default="w203b_10fam_rec_n2")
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
