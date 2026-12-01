"""Plug-and-play dual-site integration of Scorer v90 (and optional v90-B) into the unified
Exp355 + 0.512 Parent-Spectrum + VT Checkpoint Fallback production notebook.

Integrates cleanly into BOTH neural scoring sites while keeping total notebook size < 1 MB
and hidden 400-molecule runtime < 6.5 hours:
  - Site 1 (Cell 10, main candidate list + 26-45 outsiders + Library-Hit Gated leader_safe):
      * Scores `frozen_candidate_evidence.parquet` AND `outsider_evidence.parquet` via each
        mounted v90 bundle's self-contained `inference_v90.ScorerV90` in a clean subprocess
        (guaranteed GPU VRAM release), blending per-molecule z-scores with `v1` + `v80`.
      * Applies Library-Hit Gated `leader_safe` to `variants/submission_CUSTOM.csv`:
        when `library_max >= 0.85` (high-confidence library match), keeps conservative
        `(w_top=0.25, w_mid=0.50)` for zero Rank-1 damage; when `library_max < 0.85`
        (out-of-library / novel natural products), unlocks bold `(w_top=0.45, w_mid=0.70)`.
  - Site 2 (Cell 27, `VT_CFG['NEURAL']` & embedded `vt_runner.py`):
      * Upgrades `vt_runner.py` to auto-detect v90 bundles (`model_version == "v90"`).
      * Sets `v90` as dominant neural scorer in `VT_CFG['NEURAL']` (default: `v90=0.45,
        v80=0.10, x1full=0.10`, total 0.65, calibrated from C3 4-panel blind evaluation).
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import zlib
from hashlib import sha256
from pathlib import Path

SITE1_V90_GLUE_CODE = r'''"""Self-contained Site 1 v90 subprocess scorer, z-score blender, and library-hit gated leader_safe."""
import importlib.util, json, sys, types
from pathlib import Path
import numpy as np
import pandas as pd


def score_parquet_cli(bundle: str, ckpt: str, ev_pq: str, q_pq: str, out_pq: str, dev: str):
    import torch
    torch.set_num_threads(4)
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    pkg = "_casmi_v90_s1"
    p = types.ModuleType(pkg)
    p.__path__ = [bundle]
    sys.modules[pkg] = p
    if bundle not in sys.path:
        sys.path.insert(0, bundle)
    for name in ("features_v90", "model_v90", "inference_v90"):
        spec = importlib.util.spec_from_file_location(name, Path(bundle) / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    scorer = sys.modules["inference_v90"].ScorerV90(bundle, checkpoint=ckpt, device=dev)
    ev = pd.read_parquet(ev_pq)
    q = pd.read_parquet(q_pq)
    q["molecule_id"] = q["molecule_id"].astype(str)
    qmap = {mid: g.to_dict("records") for mid, g in q.groupby("molecule_id", sort=False)}
    parts = []
    for mid, g in ev.groupby("molecule_id", sort=False):
        g = g.sort_values("baseline_rank", kind="stable").copy() if "baseline_rank" in g.columns else g.copy()
        g["v90_ok"] = False
        g["v90_score"] = np.nan
        if "processed" in g.columns and not bool(g["processed"].iloc[0]):
            parts.append(g[["molecule_id", "smiles", "v90_score", "v90_ok"]])
            continue
        recs = qmap.get(str(mid), [])
        sc = scorer.score_candidates(recs, g["smiles"].astype(str).tolist())
        g["v90_score"] = sc
        g["v90_ok"] = np.isfinite(sc)
        parts.append(g[["molecule_id", "smiles", "v90_score", "v90_ok"]])
    res = pd.concat(parts, ignore_index=True)
    res.to_parquet(out_pq, index=False)
    print(f"[v90-s1] scored {len(res)} rows ({int(res['v90_ok'].sum())} ok) from {bundle}", flush=True)


def _find_v90_bundle(mount_substr: str, ckpt: str) -> str | None:
    hits = sorted(
        [p.parent for p in Path("/kaggle/input").rglob(ckpt) if mount_substr.lower() in str(p).lower()],
        key=lambda x: len(str(x)),
    )
    return str(hits[0]) if hits else None


def _zscore_by_mol(s: pd.Series) -> pd.Series:
    g = s.groupby(level=0)
    return (s - g.transform("mean")) / g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)


def blend_site1(root: Path, run_stage, is_rerun: bool, cfg: dict, ev_pq: Path, base_pq: Path, tag: str) -> list:
    df = pd.read_parquet(base_pq).set_index(["molecule_id", "smiles"])
    w_v1 = float(cfg["w_v1"])
    w_v80 = float(cfg["w_v80"])
    terms = []
    if tag == "main" and (root / "neural_public.parquet").is_file() and (root / "neural_ours.parquet").is_file():
        p1 = pd.read_parquet(root / "neural_public.parquet").set_index(["molecule_id", "smiles"]).reindex(df.index)
        p8 = pd.read_parquet(root / "neural_ours.parquet").set_index(["molecule_id", "smiles"]).reindex(df.index)
        if w_v1 > 0:
            terms.append((w_v1, _zscore_by_mol(p1["neural_score"].fillna(0.0)), p1["neural_ok"].fillna(False).astype(bool)))
        if w_v80 > 0:
            terms.append((w_v80, _zscore_by_mol(p8["neural_score"].fillna(0.0)), p8["neural_ok"].fillna(False).astype(bool)))
    else:
        if (w_v1 + w_v80) > 0:
            terms.append((w_v1 + w_v80, _zscore_by_mol(df["neural_score"].fillna(0.0)), df["neural_ok"].fillna(False).astype(bool)))

    used = []
    helper = Path(__file__).resolve()
    for ix, sp in enumerate(cfg["specs"]):
        bd = _find_v90_bundle(sp["mount_substr"], sp["ckpt"])
        if not bd:
            continue
        op = root / f"neural_v90_{tag}_{ix}.parquet"
        try:
            run_stage(
                [sys.executable, str(helper), bd, sp["ckpt"], str(ev_pq), str(root / "effective_query_spectra.parquet"), str(op), "cuda"],
                root / f"v90_{tag}_{ix}.log",
                f"Scorer v90 ({tag} #{ix})",
            )
            pv = pd.read_parquet(op).set_index(["molecule_id", "smiles"]).reindex(df.index)
            okv = pv["v90_ok"].fillna(False).astype(bool)
            terms.append((float(sp["weight"]), _zscore_by_mol(pv["v90_score"].fillna(0.0)), okv))
            used.append((sp["mount_substr"], float(sp["weight"]), int(okv.sum())))
        except Exception as exc:
            if not is_rerun:
                raise
            print(f"[v90-s1] fallback skip {sp}: {exc}", flush=True)

    if used:
        num = sum(w * sc.where(ok, 0.0) for w, sc, ok in terms)
        den = sum(w * ok.astype(float) for w, sc, ok in terms)
        has = den > 0
        df["neural_score"] = np.where(has, num / den.clip(lower=1e-6), df["neural_score"])
        df["neural_ok"] = has
        df.reset_index().to_parquet(base_pq, index=False)
        print(f"[v90-s1] blended {tag}: {used}", flush=True)
    return used


def _stable_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values), dtype=int)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def _rrf_order(scores: np.ndarray, weight: float, offset: float = 3.0) -> np.ndarray:
    n = len(scores)
    if weight == 0.0 or n <= 1:
        return np.arange(n, dtype=int)
    base = np.arange(1, n + 1, dtype=float)
    nr = _stable_rank(scores).astype(float)
    return np.argsort(-(1.0 / (offset + base) + float(weight) / (offset + nr)), kind="stable")


def _leader_safe_order(scores: np.ndarray, w_top: float, w_mid: float, offset: float = 3.0) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    if len(s) == 0:
        return np.zeros(0, dtype=int)
    first = _rrf_order(s, w_top, offset)
    if w_mid == w_top:
        return first
    lead = int(first[0])
    rest = [int(i) for i in _rrf_order(s, w_mid, offset) if int(i) != lead]
    return np.asarray([lead] + rest, dtype=int)


def apply_lib_gated_custom(root: Path, cfg: dict, offset: float = 3.0) -> dict:
    """Apply Library-Hit Gated leader_safe to variants/submission_CUSTOM.csv.

    - library_max >= gate_thresh (default 0.85): conservative (w_top=0.25, w_mid=0.50)
      for zero Rank-1 damage on high-confidence spectral library hits.
    - library_max < gate_thresh: bold (w_top=0.45, w_mid=0.70) to unlock out-of-library gains.
    """
    if not cfg.get("lib_gate_enabled", True):
        return {"enabled": False}
    base_path = root / "submission_baseline0465.csv"
    ev_path = root / "neural_candidate_features.parquet"
    custom_path = root / "variants" / "submission_CUSTOM.csv"
    if not (base_path.is_file() and ev_path.is_file() and custom_path.is_file()):
        return {"enabled": True, "skipped": "missing_files"}

    thresh = float(cfg.get("lib_gate_thresh", 0.85))
    hi_top, hi_mid = float(cfg.get("hi_w_top", 0.25)), float(cfg.get("hi_w_mid", 0.50))
    lo_top, lo_mid = float(cfg.get("lo_w_top", 0.45)), float(cfg.get("lo_w_mid", 0.70))

    base = pd.read_csv(base_path, dtype=str, keep_default_na=False)
    ev = pd.read_parquet(ev_path)
    groups = {str(m): g.sort_values("baseline_rank", kind="stable") for m, g in ev.groupby("molecule_id", sort=False)}
    rows = []
    n_hi = n_lo = n_skip = n_r1_moved = 0
    for mid, text in zip(base["molecule_id"].astype(str), base["smiles"]):
        cands = text.split(";")
        g = groups.get(mid)
        if g is None or len(g) != len(cands) or not bool(g["processed"].iloc[0]) or not bool(g["neural_ok"].all()):
            rows.append((mid, text))
            n_skip += 1
            continue
        sc = pd.to_numeric(g["neural_score"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(sc).all():
            rows.append((mid, text))
            n_skip += 1
            continue
        lib_max = float(pd.to_numeric(g["library_max"], errors="coerce").fillna(0.0).max()) if "library_max" in g.columns else 0.0
        if lib_max >= thresh:
            ord_idx = _leader_safe_order(sc, hi_top, hi_mid, offset)
            n_hi += 1
        else:
            ord_idx = _leader_safe_order(sc, lo_top, lo_mid, offset)
            n_lo += 1
        reordered = [cands[int(i)] for i in ord_idx]
        if reordered[0] != cands[0]:
            n_r1_moved += 1
        rows.append((mid, ";".join(reordered)))
    out_df = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    out_df.to_csv(custom_path, index=False)
    stats = {
        "enabled": True,
        "lib_gate_thresh": thresh,
        "hi_weights": [hi_top, hi_mid],
        "lo_weights": [lo_top, lo_mid],
        "n_conservative_lib_hits": n_hi,
        "n_bold_out_of_library": n_lo,
        "n_skipped_unprocessed": n_skip,
        "rank1_moved_vs_baseline": n_r1_moved,
    }
    print("[v90-s1] lib-gated CUSTOM:", json.dumps(stats), flush=True)
    return stats


if __name__ == "__main__":
    score_parquet_cli(*sys.argv[1:7])
'''


def _replace_once(text: str, old: str, new: str, label: str = "") -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise ValueError(f"Expected 1 occurrence for {label or old[:60]!r}, found {cnt}")
    return text.replace(old, new, 1)


def _patch_cell3(src: str, w_top: float | None, w_mid: float | None, commit_mode: str | None) -> str:
    out = src
    if w_top is not None or w_mid is not None:
        wt = 0.25 if w_top is None else float(w_top)
        wm = 0.75 if w_mid is None else float(w_mid)
        old = "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)"
        new = f"CUSTOM = dict(w_top={wt!r}, w_mid={wm!r}, rescue=0)"
        out = _replace_once(out, old, new, "Cell 3 CUSTOM weights")
    if commit_mode is not None:
        if "COMMIT_MODE = 'fast'" in out:
            out = out.replace("COMMIT_MODE = 'fast'", f"COMMIT_MODE = {commit_mode!r}", 1)
        elif "COMMIT_MODE = 'smoke'" in out:
            out = out.replace("COMMIT_MODE = 'smoke'", f"COMMIT_MODE = {commit_mode!r}", 1)
    compile(out, "patched_cell3", "exec")
    return out


def _patch_cell10(src: str, site1_cfg: dict) -> str:
    # 1) Belt-and-suspenders guard in _swap_to_ours so OURS_BUNDLE stays pinned to v80
    old_guard = "        if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p):"
    new_guard = "        if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p) or 'scorer-v90' in str(_p):"
    out = _replace_once(src, old_guard, new_guard, "Cell 10 _swap_to_ours v90 guard")

    # 2) Materialize compact zlib+b64 v90_s1_glue.py and wire main + outsiders + lib-gated CUSTOM
    glue_b64 = base64.b64encode(zlib.compress(SITE1_V90_GLUE_CODE.encode("utf-8"), 9)).decode("ascii")
    anchor = "        print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)\n"
    v90_init = (
        f"        print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)\n"
        f"    import base64 as _b64, zlib as _zl, importlib.util as _iu\n"
        f"    _V90_CFG = {site1_cfg!r}\n"
        f"    _V90_GP = ROOT / 'v90_s1_glue.py'\n"
        f"    _V90_GP.write_bytes(_zl.decompress(_b64.b64decode({glue_b64!r})))\n"
        f"    _v90_sp = _iu.spec_from_file_location('_v90_s1_glue', _V90_GP)\n"
        f"    _v90_g = _iu.module_from_spec(_v90_sp); _v90_sp.loader.exec_module(_v90_g)\n"
        f"    globals().setdefault('_UNIFIED_META', {{}})['site1_v90_main'] = _v90_g.blend_site1(ROOT, run_stage, IS_RERUN, _V90_CFG, ROOT / 'frozen_candidate_evidence.parquet', ROOT / 'neural_candidate_features.parquet', 'main')\n"
    )
    out = _replace_once(out, anchor, v90_init, "Cell 10 Site 1 v90 main blend")

    old_out = "    OUTSIDERS_OK = score_outside_candidates(needed=True)\n"
    new_out = (
        "    OUTSIDERS_OK = score_outside_candidates(needed=True)\n"
        "    if OUTSIDERS_OK and (ROOT / 'outsider_neural_features.parquet').is_file():\n"
        "        globals().setdefault('_UNIFIED_META', {})['site1_v90_outsiders'] = _v90_g.blend_site1(ROOT, run_stage, IS_RERUN, _V90_CFG, ROOT / 'outsider_evidence.parquet', ROOT / 'outsider_neural_features.parquet', 'outsiders')\n"
    )
    out = _replace_once(out, old_out, new_out, "Cell 10 Site 1 v90 outsiders blend")

    old_sub = "    SUBMITTED = choose_and_submit()\n"
    new_sub = (
        "    globals().setdefault('_UNIFIED_META', {})['site1_lib_gated'] = _v90_g.apply_lib_gated_custom(ROOT, _V90_CFG, RRF_OFFSET)\n"
        "    SUBMITTED = choose_and_submit()\n"
    )
    out = _replace_once(out, old_sub, new_sub, "Cell 10 Site 1 lib-gated CUSTOM")
    compile(out, "patched_cell10", "exec")
    return out


def _patch_vt_runner_source(vr: str) -> str:
    """Patch vt_runner.py so VT_CFG['NEURAL'] transparently supports Scorer v90 + legacy v80/x1full."""
    out = _replace_once(
        vr,
        "    tasks, extra, KREC = [], {}, {}",
        "    tasks, extra, KREC, V90REC = [], {}, {}, {}",
        "vt_runner V90REC init",
    )
    old_krec = (
        "        if NEURAL:\n"
        "            recs = []\n"
        "            for r in sub.itertuples():\n"
        "                try:\n"
        "                    pk, npk = kf.peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, 96)\n"
        "                    mt, ai = kf.metadata(r.precursor_mz, r.adduct, r.ionization_mode, r.collision_energy_ev)\n"
        "                except Exception:\n"
        "                    continue\n"
        "                recs.append((pk, npk, mt, ai))\n"
        "            KREC[str(mid)] = recs[:64]\n"
    )
    new_krec = (
        "        if NEURAL:\n"
        "            recs, v90s = [], []\n"
        "            for r in sub.itertuples():\n"
        "                v90s.append(dict(ms2_mzs=r.ms2_mzs, ms2_normalized_intensities=r.ms2_normalized_intensities,\n"
        "                                 precursor_mz=float(r.precursor_mz), adduct=getattr(r, 'adduct', ''),\n"
        "                                 ionization_mode=getattr(r, 'ionization_mode', ''), collision_energy_ev=getattr(r, 'collision_energy_ev', None),\n"
        "                                 instrument_type=getattr(r, 'instrument_type', '')))\n"
        "                try:\n"
        "                    pk, npk = kf.peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, 96)\n"
        "                    mt, ai = kf.metadata(r.precursor_mz, r.adduct, r.ionization_mode, r.collision_energy_ev)\n"
        "                except Exception:\n"
        "                    continue\n"
        "                recs.append((pk, npk, mt, ai))\n"
        "            KREC[str(mid)] = recs[:64]; V90REC[str(mid)] = v90s[:64]\n"
    )
    out = _replace_once(out, old_krec, new_krec, "vt_runner V90REC capture")

    old_neural_loop = (
        "            from vt_kit_model import SpectrumCandidateModel\n"
        "            tn = time.time(); nets = []\n"
        "            for path, w in NEURAL:\n"
        "                cdir = os.path.dirname(path)\n"
        "                kc = next(json.load(open(os.path.join(cdir, c))) for c in ('config_used.json', 'config.json') if os.path.isfile(os.path.join(cdir, c)))\n"
        "                net = SpectrumCandidateModel(kc).to(dev)\n"
        "                net.load_state_dict(torch.load(path, map_location=dev, weights_only=True)['state_dict']); net.eval()\n"
        "                nets.append((net, kc, float(w)))\n"
        "            nre = top_moved = 0\n"
        "            with torch.inference_mode():\n"
        "                for m, d in res.items():\n"
        "                    fpk, okf = NF[m]; recs = KREC.get(m) or []\n"
        "                    if fpk is None or not recs or sum(okf) < 2:\n"
        "                        continue\n"
        "                    F = torch.as_tensor(np.unpackbits(fpk, axis=1)[:, :2048].astype(np.float32), device=dev)\n"
        "                    T = [torch.as_tensor(np.array([r[j] for r in recs]), device=dev) for j in range(4)]\n"
        "                    okm = np.asarray(okf, bool); scores = []\n"
        "                    for net, kc, w in nets:\n"
        "                        zq, pq = net.encode_spectra(T[0].float(), T[1].long(), T[2].float(), T[3].long())\n"
        "                        zq, pq = zq.mean(0), pq.mean(0)\n"
        "                        sc = ((net.encode_molecules(F) @ zq) / kc['temperature'] + kc['fp_score_weight'] * (F @ pq) / kc['fp_bits']).cpu().numpy().astype(np.float64)\n"
        "                        sc[~okm] = np.nan; scores.append(sc)\n"
        "                    first = d['smiles'][0]; wts = [w for _, _, w in nets]\n"
    )
    new_neural_loop = (
        "            import importlib.util\n"
        "            from vt_kit_model import SpectrumCandidateModel\n"
        "            tn = time.time(); nets = []\n"
        "            for _ni, (path, w) in enumerate(NEURAL):\n"
        "                cdir = os.path.dirname(path)\n"
        "                kc = next(json.load(open(os.path.join(cdir, c))) for c in ('config_used.json', 'config.json') if os.path.isfile(os.path.join(cdir, c)))\n"
        "                if kc.get('model_version') == 'v90':\n"
        "                    if cdir not in sys.path: sys.path.insert(0, cdir)\n"
        "                    for _mn in ('features_v90', 'model_v90', 'inference_v90'):\n"
        "                        if _mn not in sys.modules:\n"
        "                            _sp = importlib.util.spec_from_file_location(_mn, os.path.join(cdir, _mn + '.py'))\n"
        "                            _md = importlib.util.module_from_spec(_sp); sys.modules[_mn] = _md; _sp.loader.exec_module(_md)\n"
        "                    _s90 = sys.modules['inference_v90'].ScorerV90(cdir, checkpoint=os.path.basename(path), device=dev)\n"
        "                    nets.append(('v90', _s90, kc, float(w)))\n"
        "                else:\n"
        "                    net = SpectrumCandidateModel(kc).to(dev)\n"
        "                    net.load_state_dict(torch.load(path, map_location=dev, weights_only=True)['state_dict']); net.eval()\n"
        "                    nets.append(('legacy', net, kc, float(w)))\n"
        "            nre = top_moved = 0\n"
        "            with torch.inference_mode():\n"
        "                for m, d in res.items():\n"
        "                    fpk, okf = NF[m]; recs = KREC.get(m) or []; v90s = V90REC.get(m) or []\n"
        "                    cands_k = (d.get('smiles') or [])[:NEURAL_K]\n"
        "                    if len(cands_k) < 2 or (not recs and not v90s):\n"
        "                        continue\n"
        "                    F = torch.as_tensor(np.unpackbits(fpk, axis=1)[:, :2048].astype(np.float32), device=dev) if (fpk is not None and recs and sum(okf or ()) >= 2) else None\n"
        "                    T = [torch.as_tensor(np.array([r[j] for r in recs]), device=dev) for j in range(4)] if F is not None else None\n"
        "                    okm = np.asarray(okf, bool) if F is not None else None\n"
        "                    scores, wts = [], []\n"
        "                    for kind, net, kc, w in nets:\n"
        "                        if kind == 'v90':\n"
        "                            if not v90s: continue\n"
        "                            sc = net.score_candidates(v90s, cands_k)\n"
        "                            if np.isfinite(sc).sum() >= 2:\n"
        "                                scores.append(sc); wts.append(w)\n"
        "                        elif F is not None:\n"
        "                            zq, pq = net.encode_spectra(T[0].float(), T[1].long(), T[2].float(), T[3].long())\n"
        "                            zq, pq = zq.mean(0), pq.mean(0)\n"
        "                            sc = ((net.encode_molecules(F) @ zq) / kc['temperature'] + kc['fp_score_weight'] * (F @ pq) / kc['fp_bits']).cpu().numpy().astype(np.float64)\n"
        "                            sc[~okm] = np.nan; scores.append(sc); wts.append(w)\n"
        "                    if not scores: continue\n"
        "                    first = d['smiles'][0]\n"
    )
    out = _replace_once(out, old_neural_loop, new_neural_loop, "vt_runner NEURAL dispatch")
    compile(out, "patched_vt_runner.py", "exec")
    return out


def _patch_cell27(src: str, site2_vt_neural: list[list]) -> str:
    tree = ast.parse(src)
    zf_node = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(getattr(t, "id", "") == "_VT_FILES_ZLIB" for t in stmt.targets):
            zf_node = stmt
            break
    if zf_node is None:
        raise ValueError("Cell 27 missing _VT_FILES_ZLIB assignment (unified notebook required)")
    zf_dict = ast.literal_eval(zf_node.value)
    orig_vr = zlib.decompress(base64.b64decode(zf_dict["vt_runner.py"])).decode("utf-8")
    patched_vr = _patch_vt_runner_source(orig_vr)
    zf_dict["vt_runner.py"] = base64.b64encode(zlib.compress(patched_vr.encode("utf-8"), 9)).decode("ascii")

    old_zf_line = ast.get_source_segment(src, zf_node)
    assert old_zf_line is not None
    new_zf_line = f"_VT_FILES_ZLIB = {zf_dict!r}"
    out = _replace_once(src, old_zf_line, new_zf_line, "Cell 27 _VT_FILES_ZLIB")

    old_neural_cfg = (
        "    'NEURAL': [\n"
        "        [str(_vt_producer_copy), 0.125],\n"
        "        ['casmi-scorer-x1full/**/final_model.pt', 0.375],\n"
        "        [os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), 0.15],\n"
        "    ],"
    )
    items = []
    for pat, w in site2_vt_neural:
        if pat == "__PRODUCER_V80__":
            items.append(f"        [str(_vt_producer_copy), {float(w)!r}],")
        elif pat == "__OURS_V80__":
            items.append(f"        [os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), {float(w)!r}],")
        else:
            items.append(f"        [{pat!r}, {float(w)!r}],")
    new_neural_cfg = "    'NEURAL': [\n" + "\n".join(items) + "\n    ],"
    out = _replace_once(out, old_neural_cfg, new_neural_cfg, "Cell 27 VT_CFG['NEURAL']")
    compile(out, "patched_cell27", "exec")
    return out


def integrate(
    in_nb: Path,
    in_meta: Path,
    out_dir: Path,
    owner: str = "zhuating",
    slug: str = "enveda-075-unified-v90-ps-vtchk-exp355",
    v90a_ref: str = "zhuating/enveda-075-scorer-v90-full-train/1",
    v90b_ref: str | None = None,
    v90a_ckpt: str = "final_model.pt",
    v90b_ckpt: str = "final_model.pt",
    site1_w_v1: float = 0.05,
    site1_w_v80: float = 0.15,
    site1_w_v90a: float = 0.80,
    site1_w_v90b: float = 0.0,
    site1_lib_gate_enabled: bool = True,
    site1_lib_gate_thresh: float = 0.85,
    site1_hi_w_top: float = 0.25,
    site1_hi_w_mid: float = 0.50,
    site1_lo_w_top: float = 0.45,
    site1_lo_w_mid: float = 0.70,
    site1_w_top: float | None = None,
    site1_w_mid: float | None = None,
    site2_w_v80: float = 0.10,
    site2_w_x1: float = 0.10,
    site2_w_v90a: float = 0.45,
    site2_w_v90b: float = 0.0,
    commit_mode: str | None = None,
) -> dict:
    book = json.loads(in_nb.read_bytes())
    meta = json.loads(in_meta.read_bytes())
    cells = book["cells"]

    v90a_slug = v90a_ref.split("/")[1]
    site1_specs = [{"mount_substr": v90a_slug, "ckpt": v90a_ckpt, "weight": float(site1_w_v90a)}]
    site2_neural = []
    if site2_w_v80 > 0:
        site2_neural.append(["__PRODUCER_V80__", float(site2_w_v80)])
    if site2_w_x1 > 0:
        site2_neural.append(["casmi-scorer-x1full/**/final_model.pt", float(site2_w_x1)])
    site2_neural.append([f"*{v90a_slug}*/**/{v90a_ckpt}", float(site2_w_v90a)])

    kernel_sources = list(meta.get("kernel_sources") or [])
    if v90a_ref not in kernel_sources:
        kernel_sources.append(v90a_ref)

    if v90b_ref:
        v90b_slug = v90b_ref.split("/")[1]
        if site1_w_v90b <= 0:
            half1 = round(site1_w_v90a * 0.55, 4)
            half2 = round(site1_w_v90a - half1, 4)
            site1_specs[0]["weight"] = half1
            site1_specs.append({"mount_substr": v90b_slug, "ckpt": v90b_ckpt, "weight": half2})
        else:
            site1_specs.append({"mount_substr": v90b_slug, "ckpt": v90b_ckpt, "weight": float(site1_w_v90b)})
        if site2_w_v90b <= 0:
            s2_a = round(site2_w_v90a * 0.55, 4)
            s2_b = round(site2_w_v90a - s2_a, 4)
            site2_neural[-1][1] = s2_a
            site2_neural.append([f"*{v90b_slug}*/**/{v90b_ckpt}", s2_b])
        else:
            site2_neural.append([f"*{v90b_slug}*/**/{v90b_ckpt}", float(site2_w_v90b)])
        if v90b_ref not in kernel_sources:
            kernel_sources.append(v90b_ref)

    site1_cfg = {
        "w_v1": float(site1_w_v1),
        "w_v80": float(site1_w_v80),
        "specs": site1_specs,
        "lib_gate_enabled": bool(site1_lib_gate_enabled),
        "lib_gate_thresh": float(site1_lib_gate_thresh),
        "hi_w_top": float(site1_hi_w_top),
        "hi_w_mid": float(site1_hi_w_mid),
        "lo_w_top": float(site1_lo_w_top),
        "lo_w_mid": float(site1_lo_w_mid),
    }

    cells[3]["source"] = _patch_cell3("".join(cells[3]["source"]), site1_w_top, site1_w_mid, commit_mode).splitlines(keepends=True)
    cells[10]["source"] = _patch_cell10("".join(cells[10]["source"]), site1_cfg).splitlines(keepends=True)
    cells[27]["source"] = _patch_cell27("".join(cells[27]["source"]), site2_neural).splitlines(keepends=True)

    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{slug}:cell_{idx}", "exec")
            cell.update(execution_count=None, outputs=[])

    payload = (json.dumps(book, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    if len(payload) >= 1_000_000:
        raise ValueError(f"Notebook exceeds Kaggle 1 MB limit: {len(payload)} bytes")
    c27_text = "".join(cells[27]["source"])
    if "bgunshui" in c27_text or "scorer-v2-model" in c27_text:
        raise ValueError("Unattributable scorer reference found in Cell 27")
    if any("bgunshui" in s or "scorer-v2-model" in s for s in (meta.get("dataset_sources") or []) + kernel_sources):
        raise ValueError("Unattributable scorer source found in kernel-metadata.json")

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / "experiment.ipynb"
    nb_path.write_bytes(payload)

    new_meta = dict(meta)
    new_meta.update(
        id=f"{owner}/{slug}",
        title=slug,
        code_file="experiment.ipynb",
        is_private=True,
        enable_gpu=True,
        enable_internet=False,
        kernel_sources=kernel_sources,
    )
    (out_dir / "kernel-metadata.json").write_text(json.dumps(new_meta, indent=2) + "\n")

    cross_owner_refs = [
        ref for ref in (v90a_ref, v90b_ref)
        if ref and "/" in ref and ref.split("/", 1)[0] != owner
    ]

    manifest = {
        "status": "packaged_unified_with_v90",
        "id": new_meta["id"],
        "owner": owner,
        "same_owner_v90_verified": len(cross_owner_refs) == 0,
        "cross_owner_v90_refs": cross_owner_refs,
        "notebook_bytes": len(payload),
        "notebook_sha256": sha256(payload).hexdigest(),
        "under_1mb_limit": len(payload) < 1_000_000,
        "headroom_bytes": 1_000_000 - len(payload),
        "kernel_sources": kernel_sources,
        "site1_cfg": site1_cfg,
        "site1_outsiders_v90_enabled": True,
        "site2_vt_neural": site2_neural,
        "commit_mode": commit_mode,
    }
    (out_dir / "v90_integration_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-nb", type=Path, required=True)
    p.add_argument("--in-meta", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--owner", default="zhuating")
    p.add_argument("--slug", default="enveda-075-unified-v90-ps-vtchk-exp355")
    p.add_argument("--v90a-ref", default="zhuating/enveda-075-scorer-v90-full-train/1")
    p.add_argument("--v90b-ref", default=None)
    p.add_argument("--v90a-ckpt", default="final_model.pt")
    p.add_argument("--v90b-ckpt", default="final_model.pt")
    p.add_argument("--site1-w-v1", type=float, default=0.05)
    p.add_argument("--site1-w-v80", type=float, default=0.15)
    p.add_argument("--site1-w-v90a", type=float, default=0.80)
    p.add_argument("--site1-w-v90b", type=float, default=0.0)
    p.add_argument("--no-lib-gate", action="store_true", default=False)
    p.add_argument("--lib-gate-thresh", type=float, default=0.85)
    p.add_argument("--hi-w-top", type=float, default=0.25)
    p.add_argument("--hi-w-mid", type=float, default=0.50)
    p.add_argument("--lo-w-top", type=float, default=0.45)
    p.add_argument("--lo-w-mid", type=float, default=0.70)
    p.add_argument("--site1-w-top", type=float, default=None)
    p.add_argument("--site1-w-mid", type=float, default=None)
    p.add_argument("--site2-w-v80", type=float, default=0.10)
    p.add_argument("--site2-w-x1", type=float, default=0.10)
    p.add_argument("--site2-w-v90a", type=float, default=0.45)
    p.add_argument("--site2-w-v90b", type=float, default=0.0)
    p.add_argument("--commit-mode", default=None, choices=("fast", "smoke"))
    args = p.parse_args()
    m = integrate(
        in_nb=args.in_nb,
        in_meta=args.in_meta,
        out_dir=args.out,
        owner=args.owner,
        slug=args.slug,
        v90a_ref=args.v90a_ref,
        v90b_ref=args.v90b_ref,
        v90a_ckpt=args.v90a_ckpt,
        v90b_ckpt=args.v90b_ckpt,
        site1_w_v1=args.site1_w_v1,
        site1_w_v80=args.site1_w_v80,
        site1_w_v90a=args.site1_w_v90a,
        site1_w_v90b=args.site1_w_v90b,
        site1_lib_gate_enabled=not args.no_lib_gate,
        site1_lib_gate_thresh=args.lib_gate_thresh,
        site1_hi_w_top=args.hi_w_top,
        site1_hi_w_mid=args.hi_w_mid,
        site1_lo_w_top=args.lo_w_top,
        site1_lo_w_mid=args.lo_w_mid,
        site1_w_top=args.site1_w_top,
        site1_w_mid=args.site1_w_mid,
        site2_w_v80=args.site2_w_v80,
        site2_w_x1=args.site2_w_x1,
        site2_w_v90a=args.site2_w_v90a,
        site2_w_v90b=args.site2_w_v90b,
        commit_mode=args.commit_mode,
    )
    print(json.dumps(m, indent=2))
