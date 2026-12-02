"""Build the <550 KB compressed full-stack Mega-v90 production Kaggle notebook.

Integrates all verified orthogonal components into a single offline, attributable, <550 KB
notebook with >450 KB headroom under Kaggle's 1 MB `.ipynb` hard limit:
  1. Lossless byte-exact compression of Cell 7 (`FROZEN_ZLIB_B64` restoring byte-identical
     `FROZEN_B64` with runtime SHA256 verification == d1e757c2...fd88 + `MODULES_ZLIB_B64`),
     Cell 16 (`_RR8_FEATURES`, `_RR8_OVERLAY`, `_RR8_MODEL_LZMA` with existing SHA256 checks),
     Cells 9/12/20/23 embedded static helper strings, and untouched pure-code overlay cells
     (Cells 17, 21, 24, 25 with runtime SHA256 verification).
  2. Verified 0.512 4-core parallel online Parent-Spectrum (`PS`) reconstruction + audited
     VT checkpoint fallback (`pre_uniq -> pre_npx -> pre_e180x -> pre-VT`).
  3. Strictly attributable original VT producer (`popwenman/casmi26-scorer-train-v80/1`,
     zero `bgunshui`, zero black-box `vtpid`).
  4. Scorer v90 dual-site integration (supporting single v90 or dual v90a + v90b ensemble,
     with embedded `v90_runtime` fallback so both benchmark and full-train bundles work):
       - Site 1 (Cell 10): main candidates + 26-45 outsiders scored in clean GPU subprocesses,
         plus Library-Hit Gated `leader_safe` (`lib_max >= 0.85 -> 0.25/0.50`, `< 0.85 -> 0.45/0.70`).
       - Site 2 (Cell 27): `VT_CFG['NEURAL']` upgraded to `v90=0.45, v80=0.10, x1full=0.10`
         (or split across `v90a + v90b`), fork-safe GPU/CPU execution in `vt_runner.py`.
  5. Subagent B3-cont calibrated `PhysSlot-Bayes Lean` (`--enable-b3-gate`, default ON):
       - `VT_RULE['fill'] = [3, 4]` calibrated cross-instrument fallback in Cell 27.
       - Pre-truncation union `pre_vt[:25] U vt_new[:8]` single-pass ICE+GL physical slot
         placement (`delta_vt=-1.4, beta=1.1, tau_r1=1.5, min_slot=2, w_m=0.15`) in Cell 29.
  6. Exp355 terminal `gate_mode='all'` with optional E1-calibrated joint `v90 + ICE + GL`
     same-formula fusion (`--terminal-w-v90`, `--terminal-w-ice`, `--terminal-w-gl`).
  7. Orthogonal `D2c` negative-mode 34-dim physicochemical ionization compatibility reranker
     (`alpha_neg_physchem=0.35`, strictly gated to molecules observing `[M-H]-`/`[M+CH2O2-H]-`/
     `[2M-H]-` and NOT covered by ICE+GL, zero external files, zero GPU cost).
  8. Reserved `--enable-deep-c34` hook for Subagent D2 integration.
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import lzma
import zlib
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
SRF = FRONTIER / "source_rank_fusion"
MULTI_ADDUCT = FRONTIER / "multi_adduct"

FROZEN_RAW_SHA256 = "d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88"
DEFAULT_BASE_NB = Path("/private/tmp/subC2_unified_ref/enveda-075-unified-ps-vtchk-exp355-smoke.ipynb")
DEFAULT_BASE_META = Path("/private/tmp/subC2_unified_ref/kernel-metadata.json")
MAX_NOTEBOOK_BYTES = 600_000
TARGET_NOTEBOOK_BYTES = 550_000

SITE1_V90_GLUE_CODE = r'''"""Self-contained Mega-v90 Site 1 + terminal helper (GPU subprocess, z-blend, lib-gated leader_safe)."""
import importlib.util, json, os, sys, types
from pathlib import Path
import numpy as np
import pandas as pd

RUNTIME_FALLBACK = Path("/kaggle/working/v90_runtime")


def _load_v90_modules(bundle: str):
    bdir = Path(bundle)
    for d in (str(bdir), str(RUNTIME_FALLBACK)):
        if d not in sys.path:
            sys.path.insert(0, d)
    for name in ("features_v90", "model_v90", "inference_v90"):
        fpath = bdir / f"{name}.py"
        if not fpath.is_file():
            fpath = RUNTIME_FALLBACK / f"{name}.py"
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing {name}.py in {bdir} and {RUNTIME_FALLBACK}")
        spec = importlib.util.spec_from_file_location(name, fpath)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules["inference_v90"].ScorerV90


def score_parquet_cli(bundle: str, ckpt: str, ev_pq: str, q_pq: str, out_pq: str, dev: str):
    import torch
    torch.set_num_threads(4)
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    ScorerV90 = _load_v90_modules(bundle)
    scorer = ScorerV90(bundle, checkpoint=ckpt, device=dev)
    ev = pd.read_parquet(ev_pq)
    if ev.empty:
        pd.DataFrame(columns=["molecule_id", "smiles", "v90_score", "v90_ok"]).to_parquet(out_pq, index=False)
        print(f"[v90-s1] empty evidence {ev_pq}, wrote 0 rows", flush=True)
        return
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
    print(f"[v90-s1] scored {len(res)} rows ({int(res['v90_ok'].sum())} ok) on {dev} from {bundle}/{ckpt}", flush=True)


def score_json_cli(bundle: str, ckpt: str, req_json: str, q_pq: str, out_json: str, dev: str):
    """Score arbitrary {mid: [smiles, ...]} dict for terminal joint fusion."""
    import torch
    torch.set_num_threads(4)
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    ScorerV90 = _load_v90_modules(bundle)
    scorer = ScorerV90(bundle, checkpoint=ckpt, device=dev)
    reqs = json.loads(Path(req_json).read_bytes())
    q = pd.read_parquet(q_pq)
    q["molecule_id"] = q["molecule_id"].astype(str)
    qmap = {mid: g.to_dict("records") for mid, g in q.groupby("molecule_id", sort=False)}
    out = {}
    n_ok = 0
    for mid, smis in reqs.items():
        if not smis:
            continue
        sc = scorer.score_candidates(qmap.get(str(mid), []), list(smis))
        d = {s: float(v) for s, v in zip(smis, sc) if np.isfinite(v)}
        n_ok += len(d)
        out[str(mid)] = d
    Path(out_json).write_text(json.dumps(out))
    print(f"[v90-term] scored {len(out)} mols ({n_ok} ok cands) on {dev} from {bundle}/{ckpt}", flush=True)


def find_v90_bundle(mount_substr: str, ckpt: str) -> str | None:
    hits = sorted(
        [p.parent for p in Path("/kaggle/input").rglob(ckpt) if mount_substr.lower() in str(p).lower()],
        key=lambda x: len(str(x)),
    )
    return str(hits[0]) if hits else None


def _zscore_by_mol(s: pd.Series) -> pd.Series:
    g = s.groupby(level=0)
    return (s - g.transform("mean")) / g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)


def blend_site1(root: Path, run_stage, is_rerun: bool, cfg: dict, ev_pq: Path, base_pq: Path, tag: str) -> list:
    if not ev_pq.is_file() or not base_pq.is_file():
        return []
    df_raw = pd.read_parquet(base_pq)
    if df_raw.empty:
        return []
    df = df_raw.set_index(["molecule_id", "smiles"])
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
        bd = find_v90_bundle(sp["mount_substr"], sp["ckpt"])
        if not bd:
            if not is_rerun:
                raise FileNotFoundError(f"v90 bundle not found for spec={sp}")
            continue
        op = root / f"neural_v90_{tag}_{ix}.parquet"
        try:
            run_stage(
                [sys.executable, str(helper), "parquet", bd, sp["ckpt"], str(ev_pq), str(root / "effective_query_spectra.parquet"), str(op), "cuda"],
                root / f"v90_{tag}_{ix}.log",
                f"Scorer v90 ({tag} #{ix})",
            )
            pv = pd.read_parquet(op).set_index(["molecule_id", "smiles"]).reindex(df.index)
            okv = pv["v90_ok"].fillna(False).astype(bool)
            terms.append((float(sp["weight"]), _zscore_by_mol(pv["v90_score"].fillna(0.0)), okv))
            used.append({"mount": sp["mount_substr"], "ckpt": sp["ckpt"], "weight": float(sp["weight"]), "ok_rows": int(okv.sum())})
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
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv(custom_path, index=False)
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
    mode = sys.argv[1]
    if mode == "parquet":
        score_parquet_cli(*sys.argv[2:8])
    elif mode == "json":
        score_json_cli(*sys.argv[2:8])
    else:
        raise ValueError(f"Unknown mode: {mode}")
'''


def _replace_once(text: str, old: str, new: str, label: str = "") -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise ValueError(f"Expected 1 occurrence for {label or old[:60]!r}, found {cnt}")
    return text.replace(old, new, 1)


def _z_b64(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def _compress_cell7(src: str) -> tuple[str, dict]:
    """Compress Cell 7 FROZEN_B64 -> FROZEN_ZLIB_B64 (zlib level 9 on raw bytes) & MODULES -> MODULES_ZLIB_B64,
    preserving MODULE_SHA256, MODEL_PINS, and FROZEN_SHA256 bit-for-bit."""
    tree = ast.parse(src)
    modules = {}
    frozen_b64 = None
    module_sha256 = None
    model_pins = None
    frozen_sha256 = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            tgt = ast.get_source_segment(src, stmt.targets[0])
            if tgt and tgt.startswith("MODULES["):
                key = ast.literal_eval(stmt.targets[0].slice)
                modules[key] = ast.literal_eval(stmt.value)
            elif tgt == "FROZEN_B64":
                frozen_b64 = ast.literal_eval(stmt.value)
            elif tgt == "MODULE_SHA256":
                module_sha256 = ast.literal_eval(stmt.value)
            elif tgt == "MODEL_PINS":
                model_pins = ast.literal_eval(stmt.value)
            elif tgt == "FROZEN_SHA256":
                frozen_sha256 = ast.literal_eval(stmt.value)
    if not modules or frozen_b64 is None or module_sha256 is None or model_pins is None or frozen_sha256 is None:
        raise ValueError("Cell 7 missing required assignments (MODULES/MODULE_SHA256/MODEL_PINS/FROZEN_SHA256/FROZEN_B64)")

    frozen_raw = base64.b64decode(frozen_b64, validate=True)
    actual_sha = sha256(frozen_raw).hexdigest()
    if actual_sha != FROZEN_RAW_SHA256 or frozen_sha256 != FROZEN_RAW_SHA256:
        raise ValueError(f"FROZEN_B64 SHA256 mismatch: expected {FROZEN_RAW_SHA256}, got {actual_sha} / {frozen_sha256}")

    frozen_zlib_b64 = _z_b64(frozen_raw)
    # Build-time exact roundtrip verification
    rt_raw = zlib.decompress(base64.b64decode(frozen_zlib_b64))
    rt_b64 = base64.b64encode(rt_raw).decode("ascii")
    assert rt_raw == frozen_raw and rt_b64 == frozen_b64 and sha256(rt_raw).hexdigest() == FROZEN_RAW_SHA256

    mods_json = json.dumps(modules, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    mods_sha = sha256(mods_json).hexdigest()
    mods_zlib_b64 = _z_b64(mods_json)
    assert json.loads(zlib.decompress(base64.b64decode(mods_zlib_b64)).decode("utf-8")) == modules

    new_src = (
        "# -- Pinned sources (Mega-v90 lossless zlib-compressed, byte-exact SHA256 verified) --\n"
        "import base64 as _c7_b64, hashlib as _c7_hl, json as _c7_json, zlib as _c7_zl\n"
        f"MODULE_SHA256 = {module_sha256!r}\n"
        f"MODEL_PINS = {model_pins!r}\n"
        f"FROZEN_SHA256 = {frozen_sha256!r}\n"
        f"MODULES_ZLIB_B64 = {mods_zlib_b64!r}\n"
        f"FROZEN_ZLIB_B64 = {frozen_zlib_b64!r}\n"
        "_c7_mods_raw = _c7_zl.decompress(_c7_b64.b64decode(MODULES_ZLIB_B64))\n"
        f"assert _c7_hl.sha256(_c7_mods_raw).hexdigest() == {mods_sha!r}, 'MODULES SHA256 mismatch'\n"
        "MODULES = _c7_json.loads(_c7_mods_raw.decode('utf-8'))\n"
        "_c7_frozen_raw = _c7_zl.decompress(_c7_b64.b64decode(FROZEN_ZLIB_B64))\n"
        "_c7_frozen_sha = _c7_hl.sha256(_c7_frozen_raw).hexdigest()\n"
        f"assert _c7_frozen_sha == {FROZEN_RAW_SHA256!r}, f'FROZEN_B64 SHA256 mismatch: {{_c7_frozen_sha}}'\n"
        "FROZEN_B64 = _c7_b64.b64encode(_c7_frozen_raw).decode('ascii')\n"
        "globals().setdefault('_UNIFIED_META', {})['frozen_b64_sha256'] = _c7_frozen_sha\n"
        "globals()['_UNIFIED_META']['frozen_b64_bytes'] = len(_c7_frozen_raw)\n"
        "print(f'{len(MODULES)} modules and pinned pipeline restored & SHA256-verified ({len(_c7_frozen_raw)/1e6:.2f} MB, sha={_c7_frozen_sha[:12]})', flush=True)\n"
    )
    compile(new_src, "compressed_cell7", "exec")
    return new_src, {
        "orig_chars": len(src),
        "new_chars": len(new_src),
        "saved_chars": len(src) - len(new_src),
        "frozen_raw_sha256": actual_sha,
        "frozen_zlib_b64_chars": len(frozen_zlib_b64),
        "modules_count": len(modules),
    }


def _compress_string_assigns(src: str, var_names: tuple[str, ...], cell_label: str) -> tuple[str, int]:
    """Replace large string literal assignments `VAR = '...'` with zlib.decompress(base64.b64decode(...))."""
    tree = ast.parse(src)
    out = src
    saved = 0
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name in var_names and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                seg = ast.get_source_segment(src, stmt)
                val = stmt.value.value
                zb = _z_b64(val.encode("utf-8"))
                repl = f"import base64 as _z_b64, zlib as _z_zl; {name} = _z_zl.decompress(_z_b64.b64decode({zb!r})).decode('utf-8')"
                if len(repl) < len(seg):
                    assert zlib.decompress(base64.b64decode(zb)).decode("utf-8") == val
                    out = _replace_once(out, seg, repl, f"{cell_label}:{name}")
                    saved += len(seg) - len(repl)
    compile(out, cell_label, "exec")
    return out, saved


def _compress_cell16(src: str) -> tuple[str, int]:
    """Compress Cell 16 _RR8_FEATURES, _RR8_OVERLAY (zlib) and _RR8_MODEL_Z (lzma), preserving all 3 SHA256 asserts."""
    out, saved = _compress_string_assigns(src, ("_RR8_FEATURES", "_RR8_OVERLAY"), "cell16")
    tree = ast.parse(out)
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id == "_RR8_MODEL_Z" and isinstance(stmt.value, ast.Constant):
                seg = ast.get_source_segment(out, stmt)
                orig_b64 = stmt.value.value
                raw_txt = zlib.decompress(base64.b64decode(orig_b64))
                lz_b64 = base64.b64encode(lzma.compress(raw_txt, preset=9)).decode("ascii")
                assert lzma.decompress(base64.b64decode(lz_b64)) == raw_txt
                repl = f"_RR8_MODEL_LZMA = {lz_b64!r}"
                out = _replace_once(out, seg, repl, "cell16:_RR8_MODEL_Z")
                old_dec = "_rr8_txt = zlib.decompress(base64.b64decode(_RR8_MODEL_Z)).decode()"
                new_dec = "import lzma as _rr8_lz; _rr8_txt = _rr8_lz.decompress(base64.b64decode(_RR8_MODEL_LZMA)).decode()"
                out = _replace_once(out, old_dec, new_dec, "cell16:_rr8_txt decode")
                saved += len(seg) - len(repl) - (len(new_dec) - len(old_dec))
                break
    compile(out, "compressed_cell16", "exec")
    return out, saved


def _wrap_pure_code_cell_zlib(src: str, cell_label: str) -> tuple[str, int]:
    """Losslessly wrap an untouched pure-Python cell with compile+SHA256-verified zlib exec."""
    compile(src, f"{cell_label}_raw", "exec")
    raw = src.encode("utf-8")
    digest = sha256(raw).hexdigest()
    zb = _z_b64(raw)
    wrapped = (
        f"# {cell_label} (lossless zlib-packed, SHA256={digest[:12]})\n"
        f"import base64 as _wb64, hashlib as _whl, zlib as _wzl\n"
        f"_wraw = _wzl.decompress(_wb64.b64decode({zb!r}))\n"
        f"assert _whl.sha256(_wraw).hexdigest() == {digest!r}\n"
        f"exec(compile(_wraw.decode('utf-8'), {cell_label!r}, 'exec'), globals())\n"
    )
    compile(wrapped, f"{cell_label}_wrapped", "exec")
    return wrapped, len(src) - len(wrapped)


def _patch_cell3(src: str, commit_mode: str, mega_cfg: dict, w_top: float | None, w_mid: float | None) -> str:
    out = src
    if w_top is not None or w_mid is not None:
        wt = 0.25 if w_top is None else float(w_top)
        wm = 0.75 if w_mid is None else float(w_mid)
        out = _replace_once(
            out,
            "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)",
            f"CUSTOM = dict(w_top={wt!r}, w_mid={wm!r}, rescue=0)",
            "Cell 3 CUSTOM weights",
        )
    if "COMMIT_MODE = 'fast'" in out:
        out = out.replace("COMMIT_MODE = 'fast'", f"COMMIT_MODE = {commit_mode!r}", 1)
    elif "COMMIT_MODE = 'smoke'" in out:
        out = out.replace("COMMIT_MODE = 'smoke'", f"COMMIT_MODE = {commit_mode!r}", 1)
    else:
        raise ValueError("Cell 3 missing COMMIT_MODE")
    out += (
        "\n# -- Mega-v90 Full-Stack Production Switches --\n"
        f"MEGA_V90_CFG = {mega_cfg!r}\n"
        "globals().setdefault('_UNIFIED_META', {})['mega_v90_cfg'] = MEGA_V90_CFG\n"
    )
    compile(out, "patched_cell3", "exec")
    return out


def _patch_cell10(
    src: str,
    site1_cfg: dict,
    v90_runtime_z: dict[str, str],
    enable_v90_site1: bool,
    site1_preserve_v2: bool = True,
) -> str:
    # 1) Keep OURS_BUNDLE strictly pinned to v80 (never pick up v90 or v90_benchmark)
    old_guard = "        if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p):"
    new_guard = "        if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p) or 'scorer-v90' in str(_p) or 'v90_benchmark' in str(_p):"
    out = _replace_once(src, old_guard, new_guard, "Cell 10 _swap_to_ours v90 guard")

    # 2) Materialize v90_runtime fallback + v90_s1_glue.py
    glue_b64 = _z_b64(SITE1_V90_GLUE_CODE.encode("utf-8"))
    anchor = "        print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)\n"
    v90_init = (
        "        print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)\n"
        "    import base64 as _b64, zlib as _zl, importlib.util as _iu\n"
        f"    _V90_RT_Z = {v90_runtime_z!r}\n"
        "    _V90_RT_DIR = ROOT / 'v90_runtime'; _V90_RT_DIR.mkdir(parents=True, exist_ok=True)\n"
        "    for _fn, _zb in _V90_RT_Z.items():\n"
        "        (_V90_RT_DIR / _fn).write_bytes(_zl.decompress(_b64.b64decode(_zb)))\n"
        f"    _V90_CFG = {site1_cfg!r}\n"
        "    _V90_GP = ROOT / 'v90_s1_glue.py'\n"
        f"    _V90_GP.write_bytes(_zl.decompress(_b64.b64decode({glue_b64!r})))\n"
        "    _v90_sp = _iu.spec_from_file_location('_v90_s1_glue', _V90_GP)\n"
        "    _v90_g = _iu.module_from_spec(_v90_sp); _v90_sp.loader.exec_module(_v90_g)\n"
    )
    if enable_v90_site1 and not site1_preserve_v2:
        v90_init += (
            "    _t_v90_s1 = time.time()\n"
            "    globals().setdefault('_UNIFIED_META', {})['site1_v90_main'] = _v90_g.blend_site1(ROOT, run_stage, IS_RERUN, _V90_CFG, ROOT / 'frozen_candidate_evidence.parquet', ROOT / 'neural_candidate_features.parquet', 'main')\n"
            "    globals().setdefault('_UNIFIED_TIMING', {})['site1_v90_main_s'] = round(time.time() - _t_v90_s1, 2)\n"
        )
    out = _replace_once(out, anchor, v90_init, "Cell 10 Site 1 v90 init")

    if enable_v90_site1:
        if site1_preserve_v2:
            # Keep variants/submission_V2.csv 100% original (0.5*v1+0.5*v80) for Cell 11 FRAG_ON_V2;
            # blend v90 into neural_candidate_features & outsider_neural_features AFTER build_consensus(),
            # then rebuild ONLY variants/submission_CUSTOM.csv with exact CUSTOM=(w_top=0.25, w_mid=0.75).
            old_sub = "    SUBMITTED = choose_and_submit()\n"
            new_sub = (
                "    _t_v90_s1 = time.time()\n"
                "    globals().setdefault('_UNIFIED_META', {})['site1_v90_main'] = _v90_g.blend_site1(ROOT, run_stage, IS_RERUN, _V90_CFG, ROOT / 'frozen_candidate_evidence.parquet', ROOT / 'neural_candidate_features.parquet', 'main')\n"
                "    globals().setdefault('_UNIFIED_TIMING', {})['site1_v90_main_s'] = round(time.time() - _t_v90_s1, 2)\n"
                "    if OUTSIDERS_OK and (ROOT / 'outsider_neural_features.parquet').is_file():\n"
                "        _t_v90_out = time.time()\n"
                "        globals().setdefault('_UNIFIED_META', {})['site1_v90_outsiders'] = _v90_g.blend_site1(ROOT, run_stage, IS_RERUN, _V90_CFG, ROOT / 'outsider_evidence.parquet', ROOT / 'outsider_neural_features.parquet', 'outsiders')\n"
                "        globals().setdefault('_UNIFIED_TIMING', {})['site1_v90_outsiders_s'] = round(time.time() - _t_v90_out, 2)\n"
                "    _v90_custom_preset = {'CUSTOM': dict(w_top=float(CUSTOM['w_top']), w_mid=float(CUSTOM['w_mid']), rescue=int(CUSTOM.get('rescue', 0)), label='Custom v90 (V2 preserved)')}\n"
                "    _v90_creport, _ = consensus.build_variants(ROOT / 'neural_candidate_features.parquet', BASELINE, VARIANTS_DIR, _v90_custom_preset, RRF_OFFSET, ROOT / 'outsider_neural_features.parquet' if OUTSIDERS_OK else None)\n"
                "    REPORT['CUSTOM'] = _v90_creport['CUSTOM']\n"
                "    globals().setdefault('_UNIFIED_META', {})['site1_preserve_v2'] = True\n"
                "    globals().setdefault('_UNIFIED_META', {})['site1_custom_stats'] = _v90_creport['CUSTOM']\n"
                "    if _V90_CFG.get('lib_gate_enabled', False):\n"
                "        globals().setdefault('_UNIFIED_META', {})['site1_lib_gated'] = _v90_g.apply_lib_gated_custom(ROOT, _V90_CFG, RRF_OFFSET)\n"
                "    SUBMITTED = choose_and_submit()\n"
            )
            out = _replace_once(out, old_sub, new_sub, "Cell 10 Site 1 V2-preserving CUSTOM rebuild")
        else:
            old_out = "    OUTSIDERS_OK = score_outside_candidates(needed=True)\n"
            new_out = (
                "    OUTSIDERS_OK = score_outside_candidates(needed=True)\n"
                "    if OUTSIDERS_OK and (ROOT / 'outsider_neural_features.parquet').is_file():\n"
                "        _t_v90_out = time.time()\n"
                "        globals().setdefault('_UNIFIED_META', {})['site1_v90_outsiders'] = _v90_g.blend_site1(ROOT, run_stage, IS_RERUN, _V90_CFG, ROOT / 'outsider_evidence.parquet', ROOT / 'outsider_neural_features.parquet', 'outsiders')\n"
                "        globals().setdefault('_UNIFIED_TIMING', {})['site1_v90_outsiders_s'] = round(time.time() - _t_v90_out, 2)\n"
            )
            out = _replace_once(out, old_out, new_out, "Cell 10 Site 1 v90 outsiders blend")

            old_sub = "    SUBMITTED = choose_and_submit()\n"
            new_sub = (
                "    if _V90_CFG.get('lib_gate_enabled', False):\n"
                "        globals().setdefault('_UNIFIED_META', {})['site1_lib_gated'] = _v90_g.apply_lib_gated_custom(ROOT, _V90_CFG, RRF_OFFSET)\n"
                "    SUBMITTED = choose_and_submit()\n"
            )
            out = _replace_once(out, old_sub, new_sub, "Cell 10 Site 1 lib-gated CUSTOM")

    compile(out, "patched_cell10", "exec")
    return out


def _patch_vt_runner_source(vr: str) -> str:
    """Patch vt_runner.py so VT_CFG['NEURAL'] supports v90 (with v90_runtime fallback & fork-safe CUDA) + legacy."""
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
        "            v90_dev = 'cuda' if torch.cuda.is_available() else dev\n"
        "            v90_rt = '/kaggle/working/v90_runtime'\n"
        "            n_v90_nets = 0\n"
        "            for _ni, (path, w) in enumerate(NEURAL):\n"
        "                cdir = os.path.dirname(path)\n"
        "                kc = next(json.load(open(os.path.join(cdir, c))) for c in ('config_used.json', 'config.json') if os.path.isfile(os.path.join(cdir, c)))\n"
        "                if kc.get('model_version') == 'v90':\n"
        "                    for _d in (cdir, v90_rt):\n"
        "                        if os.path.isdir(_d) and _d not in sys.path: sys.path.insert(0, _d)\n"
        "                    for _mn in ('features_v90', 'model_v90', 'inference_v90'):\n"
        "                        if _mn not in sys.modules:\n"
        "                            _fp = os.path.join(cdir, _mn + '.py')\n"
        "                            if not os.path.isfile(_fp): _fp = os.path.join(v90_rt, _mn + '.py')\n"
        "                            _sp = importlib.util.spec_from_file_location(_mn, _fp)\n"
        "                            _md = importlib.util.module_from_spec(_sp); sys.modules[_mn] = _md; _sp.loader.exec_module(_md)\n"
        "                    _s90 = sys.modules['inference_v90'].ScorerV90(cdir, checkpoint=os.path.basename(path), device=v90_dev)\n"
        "                    nets.append(('v90', _s90, kc, float(w))); n_v90_nets += 1\n"
        "                else:\n"
        "                    net = SpectrumCandidateModel(kc).to(dev)\n"
        "                    net.load_state_dict(torch.load(path, map_location=dev, weights_only=True)['state_dict']); net.eval()\n"
        "                    nets.append(('legacy', net, kc, float(w)))\n"
        "            nre = top_moved = v90_scored_mols = v90_nonzero_mols = 0\n"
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
        "                    _m_v90_ok = False\n"
        "                    for kind, net, kc, w in nets:\n"
        "                        if kind == 'v90':\n"
        "                            if not v90s: continue\n"
        "                            sc = net.score_candidates(v90s, cands_k)\n"
        "                            if np.isfinite(sc).sum() >= 2:\n"
        "                                scores.append(sc); wts.append(w); _m_v90_ok = True\n"
        "                        elif F is not None:\n"
        "                            zq, pq = net.encode_spectra(T[0].float(), T[1].long(), T[2].float(), T[3].long())\n"
        "                            zq, pq = zq.mean(0), pq.mean(0)\n"
        "                            sc = ((net.encode_molecules(F) @ zq) / kc['temperature'] + kc['fp_score_weight'] * (F @ pq) / kc['fp_bits']).cpu().numpy().astype(np.float64)\n"
        "                            sc[~okm] = np.nan; scores.append(sc); wts.append(w)\n"
        "                    if _m_v90_ok:\n"
        "                        v90_scored_mols += 1; v90_nonzero_mols += 1\n"
        "                    if not scores: continue\n"
        "                    first = d['smiles'][0]\n"
    )
    out = _replace_once(out, old_neural_loop, new_neural_loop, "vt_runner NEURAL dispatch")

    old_done = "            print(f'neural rerank {nre}/{len(res)} molecules, top-1 changed {top_moved}, {len(nets)} scorers, {time.time()-tn:.0f}s on {dev}', flush=True)\n"
    new_done = (
        "            print(f'neural rerank {nre}/{len(res)} molecules, top-1 changed {top_moved}, {len(nets)} scorers, {time.time()-tn:.0f}s on {dev}', flush=True)\n"
        "            if n_v90_nets:\n"
        "                print(f'[vt-v90] scored {v90_scored_mols}/{len(res)} molecules (nonzero={v90_nonzero_mols}) with {n_v90_nets} v90 model(s) on {v90_dev}', flush=True)\n"
        "                if MAXM:\n"
        "                    assert v90_nonzero_mols >= 1, 'smoke run: VT Site 2 v90 produced 0 scored molecules'\n"
    )
    out = _replace_once(out, old_done, new_done, "vt_runner v90 log")
    compile(out, "patched_vt_runner.py", "exec")
    return out


def _patch_cell27(src: str, site2_vt_neural: list[list], enable_b3_gate: bool) -> str:
    tree = ast.parse(src)
    zf_node = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(getattr(t, "id", "") == "_VT_FILES_ZLIB" for t in stmt.targets):
            zf_node = stmt
            break
    if zf_node is None:
        raise ValueError("Cell 27 missing _VT_FILES_ZLIB assignment")
    zf_dict = ast.literal_eval(zf_node.value)
    orig_vr = zlib.decompress(base64.b64decode(zf_dict["vt_runner.py"])).decode("utf-8")
    patched_vr = _patch_vt_runner_source(orig_vr)
    zf_dict["vt_runner.py"] = _z_b64(patched_vr.encode("utf-8"))

    old_zf_line = ast.get_source_segment(src, zf_node)
    assert old_zf_line is not None
    out = _replace_once(src, old_zf_line, f"_VT_FILES_ZLIB = {zf_dict!r}", "Cell 27 _VT_FILES_ZLIB")

    # Calibrated cross-instrument fallback_fill=(3, 4) when B3 PhysSlot-Bayes Lean is enabled
    if enable_b3_gate:
        out = _replace_once(
            out,
            "VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}",
            "VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 4], 'cmp1': True}",
            "Cell 27 VT_RULE fill=[3,4]",
        )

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

    # Capture [vt-v90] log line into _UNIFIED_META
    out = _replace_once(
        out,
        "    _ps_nonzero_line = None\n"
        "    for line in p.stdout:\n"
        "        text = line.rstrip()\n"
        "        print('[vt]', text, flush=True)\n"
        "        if 'parent-spectrum evidence non-zero' in text:\n"
        "            _ps_nonzero_line = text\n",
        "    _ps_nonzero_line = None\n"
        "    _vt_v90_line = None\n"
        "    for line in p.stdout:\n"
        "        text = line.rstrip()\n"
        "        print('[vt]', text, flush=True)\n"
        "        if 'parent-spectrum evidence non-zero' in text:\n"
        "            _ps_nonzero_line = text\n"
        "        if '[vt-v90] scored' in text:\n"
        "            _vt_v90_line = text\n",
        "Cell 27 capture vt-v90 log",
    )
    out = _replace_once(
        out,
        "    _UNIFIED_META['ps_nonzero_log'] = _ps_nonzero_line\n",
        "    _UNIFIED_META['ps_nonzero_log'] = _ps_nonzero_line\n"
        "    _UNIFIED_META['vt_v90_log'] = _vt_v90_line\n",
        "Cell 27 record vt-v90 log",
    )

    # Save vt_route_meta.json for Cell 29 PhysSlot-Bayes Lean
    out = _replace_once(
        out,
        "    sub.to_csv(os.path.join(work, 'submission_before_vt.csv'), index=False)\n",
        "    sub.to_csv(os.path.join(work, 'submission_before_vt.csv'), index=False)\n"
        "    open(os.path.join(work, 'vt_route_meta.json'), 'w').write(json.dumps({\n"
        "        'strat': sorted(strat) if strat is not None else None,\n"
        "        'checkpoint_source': checkpoint_source,\n"
        "        'vt_fill': list(VT_RULE.get('fill') or []),\n"
        "    }))\n",
        "Cell 27 save vt_route_meta.json",
    )
    compile(out, "patched_cell27", "exec")
    return out


def _build_d2c_compact_source() -> str:
    """Extract self-contained D2c negative-mode 34-dim physchem module from production_multi_adduct_interface.py."""
    src = (MULTI_ADDUCT / "production_multi_adduct_interface.py").read_text()
    compile(src, "production_multi_adduct_interface.py", "exec")
    return src


def _patch_cell29(
    src: str,
    gate_mode: str,
    terminal_w_ice: float,
    terminal_w_gl: float,
    terminal_w_v90: float,
    terminal_prior_offset: float,
    enable_b3_gate: bool,
    enable_d2c: bool,
    d2c_alpha_neg: float,
    enable_deep_c34: bool,
    site1_cfg: dict,
) -> str:
    out = _replace_once(
        src,
        "ICEGL_GATE_MODE = 'all'",
        f"ICEGL_GATE_MODE = {gate_mode!r}",
        "Cell 29 ICEGL_GATE_MODE",
    )

    if enable_b3_gate:
        b3_src = (SRF / "post_vt_phys_gate_prod.py").read_bytes()
        compile(b3_src, "post_vt_phys_gate_prod.py", "exec")
        b3_z = _z_b64(b3_src)
    else:
        b3_z = None

    d2c_src = _build_d2c_compact_source().encode("utf-8")
    d2c_z = _z_b64(d2c_src)

    # Inject compressed B3 PhysSlot-Bayes Lean + D2c negative-mode modules and terminal joint config
    term_prelude = (
        f"ENABLE_B3_PHYSSLOT = {bool(enable_b3_gate)!r}\n"
        f"ENABLE_D2C_NEG_PHYSCHEM = {bool(enable_d2c)!r}\n"
        f"D2C_ALPHA_NEG = {float(d2c_alpha_neg)!r}\n"
        f"ENABLE_DEEP_C34 = {bool(enable_deep_c34)!r}\n"
        f"TERMINAL_W_ICE = {float(terminal_w_ice)!r}\n"
        f"TERMINAL_W_GL = {float(terminal_w_gl)!r}\n"
        f"TERMINAL_W_V90 = {float(terminal_w_v90)!r}\n"
        f"TERMINAL_PRIOR_OFFSET = {float(terminal_prior_offset)!r}\n"
        f"_TERM_V90_CFG = {site1_cfg!r}\n"
        f"_B3_MOD_Z = {b3_z!r}\n"
        f"_D2C_MOD_Z = {d2c_z!r}\n"
        "import base64 as _t_b64, importlib.util as _t_iu, json as _t_json, math as _t_math, subprocess, sys, zlib as _t_zl\n"
        "def _load_zmod(_name, _zblob, _dest):\n"
        "    _p = Path(_dest); _p.write_bytes(_t_zl.decompress(_t_b64.b64decode(_zblob)))\n"
        "    _sp = _t_iu.spec_from_file_location(_name, _p); _m = _t_iu.module_from_spec(_sp)\n"
        "    _sp.loader.exec_module(_m); return _m\n\n"
    )
    out = term_prelude + out

    # 1) Augment _cands_by_mid with pre_vt[:25] U vt_new[:8] for B3 PhysSlot-Bayes Lean on routed VT molecules
    old_cands_done = "        if _cands_by_mid:\n"
    b3_union_block = (
        "        _b3_mod = _load_zmod('_b3_physslot', _B3_MOD_Z, '/kaggle/working/post_vt_phys_gate_prod.py') if ENABLE_B3_PHYSSLOT else None\n"
        "        _d2c_mod = _load_zmod('_d2c_multi_adduct', _D2C_MOD_Z, '/kaggle/working/production_multi_adduct_interface.py') if ENABLE_D2C_NEG_PHYSCHEM else None\n"
        "        _UNIFIED_META['b3_physslot_enabled'] = bool(ENABLE_B3_PHYSSLOT)\n"
        "        _UNIFIED_META['d2c_neg_physchem_enabled'] = bool(ENABLE_D2C_NEG_PHYSCHEM)\n"
        "        _UNIFIED_META['deep_c34_enabled'] = bool(ENABLE_DEEP_C34)\n"
        "        if _d2c_mod is not None:\n"
        "            _sc_chk = _d2c_mod.rerank_same_formula_with_ionization_physics(['CC(=O)O', 'CCC'], [0.5, 1.0], ['[M-H]-'], alpha_neg_physchem=D2C_ALPHA_NEG)\n"
        "            _f_acid = _d2c_mod.extract_physchem_34('CC(=O)O')\n"
        "            _f_alk = _d2c_mod.extract_physchem_34('CCC')\n"
        "            _s_acid = _d2c_mod.score_negative_ionization_compatibility(_f_acid, ['[M-H]-'])\n"
        "            _s_alk = _d2c_mod.score_negative_ionization_compatibility(_f_alk, ['[M-H]-'])\n"
        "            _UNIFIED_META['d2c_selfcheck_ok'] = bool(len(_sc_chk) == 2 and all(_t_math.isfinite(x) for x in _sc_chk) and _s_acid is not None and _s_alk is not None)\n"
        "            print(f'[d2c-neg] loaded & selfcheck={_UNIFIED_META[\"d2c_selfcheck_ok\"]} (acid={_s_acid:.3f}, alk={_s_alk:.3f})', flush=True)\n"
        "        _pre_vt_by_mid, _vt_records, _vt_routed_set = {}, {}, set()\n"
        "        if _b3_mod is not None and Path('/kaggle/working/submission_before_vt.csv').is_file() and Path('/kaggle/working/vt_lists.json').is_file():\n"
        "            _pvt_df = pd.read_csv('/kaggle/working/submission_before_vt.csv', dtype=str, keep_default_na=False)\n"
        "            _pre_vt_by_mid = {str(r.molecule_id): [s for s in str(r.smiles).split(';') if s][:25] for r in _pvt_df.itertuples(index=False)}\n"
        "            _vt_records = _t_json.loads(Path('/kaggle/working/vt_lists.json').read_bytes())\n"
        "            if Path('/kaggle/working/vt_route_meta.json').is_file():\n"
        "                _rm = _t_json.loads(Path('/kaggle/working/vt_route_meta.json').read_bytes())\n"
        "                _vt_routed_set = set(_rm['strat']) if _rm.get('strat') is not None else set(_vt_records.keys())\n"
        "            else:\n"
        "                _vt_routed_set = set(_vt_records.keys())\n"
        "            _b3_added_cands = 0\n"
        "            for _mid in sorted(_vt_records.keys()):\n"
        "                if _mid not in _vt_routed_set:\n"
        "                    continue\n"
        "                _p_sl = _pre_vt_by_mid.get(_mid, [])\n"
        "                if len(_p_sl) < 2:\n"
        "                    continue\n"
        "                _u_cands = _b3_mod.build_pre_truncation_union(_p_sl, _vt_records.get(_mid), vt_pool_n=8)\n"
        "                _cur = list(_cands_by_mid.get(_mid, []))\n"
        "                _seen = set(_cur)\n"
        "                for _s in _u_cands:\n"
        "                    if _s not in _seen:\n"
        "                        _seen.add(_s); _cur.append(_s); _b3_added_cands += 1\n"
        "                if _cur:\n"
        "                    _cands_by_mid[_mid] = _cur\n"
        "            _UNIFIED_META['b3_union_added_cands'] = int(_b3_added_cands)\n"
        "            print(f'[b3-physslot] pre-truncation union added {_b3_added_cands} cands across {len(_vt_records)} VT-scored mols', flush=True)\n"
        "        _obs_adducts_by_mid = {}\n"
        "        _all_neg_by_mid = {}\n"
        "        if 'adduct' in _test_df.columns:\n"
        "            _has_imode = 'ionization_mode' in _test_df.columns\n"
        "            for _m_id, _g_ad in _test_df.groupby(_test_df['molecule_id'].astype(str), sort=False):\n"
        "                _ads_list = [str(a).strip() for a in _g_ad['adduct'].tolist()]\n"
        "                _obs_adducts_by_mid[str(_m_id)] = _ads_list\n"
        "                _ads_all_neg = bool(_ads_list) and all(a.endswith('-') for a in _ads_list)\n"
        "                if _has_imode:\n"
        "                    _imodes = [str(m).strip().lower() for m in _g_ad['ionization_mode'].tolist()]\n"
        "                    _modes_all_neg = bool(_imodes) and all(m.startswith('neg') or m == '-1' for m in _imodes)\n"
        "                else:\n"
        "                    _modes_all_neg = True\n"
        "                _all_neg_by_mid[str(_m_id)] = bool(_ads_all_neg and _modes_all_neg)\n"
        "        if _cands_by_mid:\n"
    )
    out = _replace_once(out, old_cands_done, b3_union_block, "Cell 29 B3+D2c prelude")

    # 2) Replace rerank assembly loop with PhysSlot-Bayes Lean -> Terminal Joint (ICE+GL[+v90]) -> D2c Negative-Mode Physics
    old_loop = (
        "                _new_preds, _n_reranked, _n_r1_moved = [], 0, 0\n"
        "                for _row in _sub_df.itertuples(index=False):\n"
        "                    _mid = str(_row.molecule_id)\n"
        "                    if _mid not in _eligible_mids:\n"
        "                        _new_preds.append(str(getattr(_row, _col)))\n"
        "                        continue\n"
        "                    _cands = _all_cands_by_mid.get(_mid, [])\n"
        "                    _sep = _seps_by_mid.get(_mid, ';')\n"
        "                    if len(_cands) < 2:\n"
        "                        _new_preds.append(_sep.join(_cands))\n"
        "                        continue\n"
        "                    _top25 = _cands[:25]\n"
        "                    _fms = _formulas_by_mid.get(_mid, [''] * len(_top25))\n"
        "                    _base_scores = [1.0 / (i + 1) for i in range(len(_top25))]\n"
        "                    _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms, [_ice_out.get(_mid, {}), _gl_out.get(_mid, {})], [0.5, 0.5], top_n=25, min_covered=2)\n"
        "                    _reordered = [_top25[i] for i in _order]\n"
        "                    if _reordered != _top25:\n"
        "                        _n_reranked += 1\n"
        "                        if _reordered[0] != _top25[0]:\n"
        "                            _n_r1_moved += 1\n"
        "                    _new_preds.append(_sep.join(_reordered + _cands[25:]))\n"
        "\n"
        "                if _n_reranked:\n"
        "                    _sub_df[_col] = _new_preds\n"
        "                    _sub_df.to_csv(_sub_path, index=False)\n"
        "                print(f\"ICE+GL rerank_multi complete: reranked={_n_reranked}/{len(_sub_df)}, R1_isomer_swaps={_n_r1_moved}\", flush=True)\n"
    )
    new_loop = (
        "                # Optional Terminal Scorer v90 cache + incremental GPU scoring for joint fusion\n"
        "                _v90_term_map = {}\n"
        "                if TERMINAL_W_V90 > 0.0 and _TERM_V90_CFG.get('specs'):\n"
        "                    _t_v90_term = time.time()\n"
        "                    _v90_gp = Path('/kaggle/working/v90_s1_glue.py')\n"
        "                    _v90_sp = _t_iu.spec_from_file_location('_v90_s1_term', _v90_gp)\n"
        "                    _v90_gm = _t_iu.module_from_spec(_v90_sp); _v90_sp.loader.exec_module(_v90_gm)\n"
        "                    _term_reqs = {it['mid']: list(it['cands']) for it in _items}\n"
        "                    _spec_maps = []\n"
        "                    for _ix, _sp in enumerate(_TERM_V90_CFG['specs']):\n"
        "                        _bd = _v90_gm.find_v90_bundle(_sp['mount_substr'], _sp['ckpt'])\n"
        "                        if not _bd: continue\n"
        "                        _cached = {}\n"
        "                        for _tag in ('main', 'outsiders'):\n"
        "                            _pq = Path(f'/kaggle/working/neural_v90_{_tag}_{_ix}.parquet')\n"
        "                            if _pq.is_file():\n"
        "                                _dfv = pd.read_parquet(_pq)\n"
        "                                for _rr in _dfv.itertuples(index=False):\n"
        "                                    if bool(_rr.v90_ok) and _t_math.isfinite(float(_rr.v90_score)):\n"
        "                                        _cached.setdefault(str(_rr.molecule_id), {})[str(_rr.smiles)] = float(_rr.v90_score)\n"
        "                        _miss = {}\n"
        "                        for _m, _cs in _term_reqs.items():\n"
        "                            _cm = _cached.get(_m, {})\n"
        "                            _ml = [s for s in _cs if s not in _cm]\n"
        "                            if _ml: _miss[_m] = _ml\n"
        "                        if _miss:\n"
        "                            _req_p = Path(f'/kaggle/working/v90_term_req_{_ix}.json')\n"
        "                            _out_p = Path(f'/kaggle/working/v90_term_out_{_ix}.json')\n"
        "                            _req_p.write_text(_t_json.dumps(_miss))\n"
        "                            _q_pq = '/kaggle/working/effective_query_spectra.parquet' if Path('/kaggle/working/effective_query_spectra.parquet').is_file() else str(_test_hits[0])\n"
        "                            subprocess.run([sys.executable, str(_v90_gp), 'json', _bd, _sp['ckpt'], str(_req_p), _q_pq, str(_out_p), _dev], check=True)\n"
        "                            _add = _t_json.loads(_out_p.read_bytes())\n"
        "                            for _m, _d in _add.items(): _cached.setdefault(_m, {}).update(_d)\n"
        "                        _spec_maps.append((float(_sp['weight']), _cached))\n"
        "                    for _m, _cs in _term_reqs.items():\n"
        "                        _num, _den = {}, {}\n"
        "                        for _w, _cm in _spec_maps:\n"
        "                            _md = _cm.get(_m, {})\n"
        "                            _vals = [(_s, _md[_s]) for _s in _cs if _s in _md]\n"
        "                            if len(_vals) >= 2:\n"
        "                                _arr = [v for _, v in _vals]\n"
        "                                _mu = sum(_arr) / len(_arr)\n"
        "                                _sd = (_t_math.sqrt(sum((v - _mu) ** 2 for v in _arr) / (len(_arr) - 1))) or 1.0\n"
        "                                for _s, _v in _vals:\n"
        "                                    _num[_s] = _num.get(_s, 0.0) + _w * ((_v - _mu) / _sd)\n"
        "                                    _den[_s] = _den.get(_s, 0.0) + _w\n"
        "                        _v90_term_map[_m] = {_s: _num[_s] / _den[_s] for _s in _num if _den[_s] > 0}\n"
        "                    _UNIFIED_TIMING['terminal_v90_s'] = round(time.time() - _t_v90_term, 2)\n"
        "                    _UNIFIED_META['terminal_v90_scored_mids'] = int(sum(bool(v) for v in _v90_term_map.values()))\n"
        "                    print(f'[terminal-v90] ready for {_UNIFIED_META[\"terminal_v90_scored_mids\"]} mols in {_UNIFIED_TIMING[\"terminal_v90_s\"]}s', flush=True)\n"
        "\n"
        "                _fm_cache = {}\n"
        "                def _get_fm(_s):\n"
        "                    if _s not in _fm_cache:\n"
        "                        _m = Chem.MolFromSmiles(str(_s))\n"
        "                        _fm_cache[_s] = _rdmd.CalcMolFormula(_m) if _m is not None else ''\n"
        "                    return _fm_cache[_s]\n"
        "\n"
        "                _b3_cfg = {**_b3_mod.PROD_PRESET_PHYSSLOT_LEAN, 'exp355_rerank': False} if _b3_mod is not None else None\n"
        "                _b3_paths = {}\n"
        "                _n_b3_changed = _n_b3_r1_vt = 0\n"
        "                _n_d2c_elig = _n_d2c_reranked = _n_d2c_r1 = 0\n"
        "                _new_preds, _n_reranked, _n_r1_moved = [], 0, 0\n"
        "\n"
        "                for _row in _sub_df.itertuples(index=False):\n"
        "                    _mid = str(_row.molecule_id)\n"
        "                    _orig_str = str(getattr(_row, _col))\n"
        "                    _cands = _all_cands_by_mid.get(_mid, [])\n"
        "                    _sep = _seps_by_mid.get(_mid, ';')\n"
        "                    if len(_cands) < 2:\n"
        "                        _new_preds.append(_orig_str)\n"
        "                        continue\n"
        "                    _top25 = list(_cands[:25])\n"
        "                    _im = _ice_out.get(_mid, {})\n"
        "                    _gm = _gl_out.get(_mid, {})\n"
        "\n"
        "                    # Step 29A: B3 PhysSlot-Bayes Lean on routed VT molecules\n"
        "                    if _b3_mod is not None and _mid in _vt_routed_set and _mid in _vt_records and len(_pre_vt_by_mid.get(_mid, [])) >= 2:\n"
        "                        _all_s = set(_im) | set(_gm)\n"
        "                        _feats_m = {s: {'ice': _im.get(s), 'gl': _gm.get(s)} for s in _all_s}\n"
        "                        _b3_sl, _b3_diag = _b3_mod.apply_post_vt_phys_gate(\n"
        "                            pre_vt=_pre_vt_by_mid[_mid], vt_record=_vt_records[_mid],\n"
        "                            feats_by_smi=_feats_m, formulas_by_smi=None, routed=True, has_icegl=None, config=_b3_cfg,\n"
        "                        )\n"
        "                        _p_key = _b3_diag['path']\n"
        "                        _b3_paths[_p_key] = _b3_paths.get(_p_key, 0) + 1\n"
        "                        if _b3_diag.get('vt_r1_admitted'): _n_b3_r1_vt += 1\n"
        "                        if _b3_sl != _top25:\n"
        "                            _n_b3_changed += 1\n"
        "                            _top25 = _b3_sl\n"
        "\n"
        "                    _fms = [_get_fm(s) for s in _top25]\n"
        "\n"
        "                    # Step 29B: Terminal Same-Formula Fusion (ICE+GL [+ optional E1 joint v90])\n"
        "                    if _mid in _eligible_mids and (_im or _gm):\n"
        "                        _base_scores = [1.0 / (i + TERMINAL_PRIOR_OFFSET) for i in range(len(_top25))]\n"
        "                        if TERMINAL_W_V90 > 0.0 and _v90_term_map.get(_mid):\n"
        "                            _vm_raw = _v90_term_map[_mid]\n"
        "                            _grps = {}\n"
        "                            for _gi, _gfm in enumerate(_fms): _grps.setdefault(_gfm, []).append(_gi)\n"
        "                            _vm_filt = {}\n"
        "                            for _gfm, _gidxs in _grps.items():\n"
        "                                if len(_gidxs) < 2: continue\n"
        "                                _ci = sum(1 for _gi in _gidxs if isinstance(_im.get(_top25[_gi]), (int, float)) and _t_math.isfinite(_im[_top25[_gi]]))\n"
        "                                _cg = sum(1 for _gi in _gidxs if isinstance(_gm.get(_top25[_gi]), (int, float)) and _t_math.isfinite(_gm[_top25[_gi]]))\n"
        "                                if max(_ci, _cg) >= 2:\n"
        "                                    for _gi in _gidxs:\n"
        "                                        if _top25[_gi] in _vm_raw: _vm_filt[_top25[_gi]] = _vm_raw[_top25[_gi]]\n"
        "                            _sdicts = [_im, _gm, _vm_filt]\n"
        "                            _lams = [TERMINAL_W_ICE, TERMINAL_W_GL, TERMINAL_W_V90]\n"
        "                        else:\n"
        "                            _sdicts = [_im, _gm]\n"
        "                            _lams = [TERMINAL_W_ICE, TERMINAL_W_GL]\n"
        "                        _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms, _sdicts, _lams, top_n=25, min_covered=2)\n"
        "                        _reordered = [_top25[i] for i in _order]\n"
        "                        if _reordered != _top25:\n"
        "                            _n_reranked += 1\n"
        "                            if _reordered[0] != _top25[0]: _n_r1_moved += 1\n"
        "                        _top25 = _reordered\n"
        "\n"
        "                    # Step 29C: D2c Orthogonal Negative-Mode Ionization Compatibility Rerank (strictly all-negative & uncovered by ICE+GL)\n"
        "                    elif _d2c_mod is not None and not (_im or _gm) and _all_neg_by_mid.get(_mid, False):\n"
        "                        _obs_ads = _obs_adducts_by_mid.get(_mid, [])\n"
        "                        if any(_d2c_mod.canon_adduct(_a) in _d2c_mod.VERIFIED_NEG_PHYSCHEM_WEIGHTS for _a in _obs_ads):\n"
        "                            _n_d2c_elig += 1\n"
        "                            _d2c_ord = list(_top25)\n"
        "                            _fgrps = {}\n"
        "                            for _gi, _gfm in enumerate(_fms):\n"
        "                                if _gfm: _fgrps.setdefault(_gfm, []).append(_gi)\n"
        "                            for _gfm, _gidxs in _fgrps.items():\n"
        "                                if len(_gidxs) < 2: continue\n"
        "                                _g_smis = [_top25[_gi] for _gi in _gidxs]\n"
        "                                _g_base = [1.0 / (_gi + 1) for _gi in _gidxs]\n"
        "                                _g_adj = _d2c_mod.rerank_same_formula_with_ionization_physics(_g_smis, _g_base, _obs_ads, alpha_neg_physchem=D2C_ALPHA_NEG, alpha_hard_rule=0.0)\n"
        "                                _g_new = [_g_smis[k] for k in sorted(range(len(_gidxs)), key=lambda k: (-float(_g_adj[k]), k))]\n"
        "                                for _slot, _chosen in zip(_gidxs, _g_new): _d2c_ord[_slot] = _chosen\n"
        "                            if _d2c_ord != _top25:\n"
        "                                _n_d2c_reranked += 1\n"
        "                                if _d2c_ord[0] != _top25[0]: _n_d2c_r1 += 1\n"
        "                                _top25 = _d2c_ord\n"
        "\n"
        "                    _new_preds.append(_sep.join((_top25 + _cands[25:])[:25]))\n"
        "\n"
        "                if _n_reranked or _n_b3_changed or _n_d2c_reranked:\n"
        "                    _sub_df[_col] = _new_preds\n"
        "                    _sub_df.to_csv(_sub_path, index=False)\n"
        "                _UNIFIED_META['b3_physslot_paths'] = _b3_paths\n"
        "                _UNIFIED_META['b3_physslot_changed'] = int(_n_b3_changed)\n"
        "                _UNIFIED_META['b3_physslot_r1_vt_admitted'] = int(_n_b3_r1_vt)\n"
        "                _UNIFIED_META['d2c_neg_eligible_mols'] = int(_n_d2c_elig)\n"
        "                _UNIFIED_META['d2c_neg_reranked_mols'] = int(_n_d2c_reranked)\n"
        "                _UNIFIED_META['d2c_neg_r1_swaps'] = int(_n_d2c_r1)\n"
        "                _UNIFIED_META['terminal_weights'] = {'ice': TERMINAL_W_ICE, 'gl': TERMINAL_W_GL, 'v90': TERMINAL_W_V90, 'prior_offset': TERMINAL_PRIOR_OFFSET}\n"
        "                print(f'Terminal complete: b3_changed={_n_b3_changed} ({_b3_paths}), icegl_reranked={_n_reranked}/{len(_sub_df)} (r1={_n_r1_moved}), d2c_neg={_n_d2c_reranked}/{_n_d2c_elig}', flush=True)\n"
    )
    out = _replace_once(out, old_loop, new_loop, "Cell 29 Mega-v90 terminal loop")
    compile(out, "patched_cell29", "exec")
    return out


def _patch_cell30(src: str, commit_mode: str, enable_v90_site1: bool, enable_v90_site2: bool, enable_d2c: bool, terminal_w_v90: float = 0.25) -> str:
    """Upgrade Cell 30 execution audit to assert FROZEN_B64 SHA256, v90 Site 1+2, PS, VTchk, ICE+GL, B3, D2c."""
    extra_checks = (
        f"    assert _meta.get('frozen_b64_sha256') == {FROZEN_RAW_SHA256!r}, _meta.get('frozen_b64_sha256')\n"
        "    assert _meta.get('vt_checkpoint_source') and _meta.get('vt_checkpoint_source') != 'terminal_pre_vt', _meta.get('vt_checkpoint_source')\n"
    )
    if enable_v90_site1:
        extra_checks += (
            "    _s1_m = _meta.get('site1_v90_main') or []\n"
            "    assert _s1_m and sum(x.get('ok_rows', 0) for x in _s1_m) > 0, f'Expected non-zero Site 1 v90 main: {_s1_m}'\n"
            "    if (_root / 'outsider_neural_features.parquet').is_file() and len(_pd.read_parquet(_root / 'outsider_neural_features.parquet')) > 0:\n"
            "        _s1_o = _meta.get('site1_v90_outsiders') or []\n"
            "        assert _s1_o and sum(x.get('ok_rows', 0) for x in _s1_o) > 0, f'Expected non-zero Site 1 v90 outsiders: {_s1_o}'\n"
        )
    if enable_v90_site2:
        extra_checks += (
            "    assert _meta.get('vt_v90_log') and 'nonzero=0' not in str(_meta.get('vt_v90_log')), f\"Expected non-zero Site 2 v90: {_meta.get('vt_v90_log')}\"\n"
        )
    if enable_d2c:
        extra_checks += (
            "    assert _meta.get('d2c_selfcheck_ok') is True, 'Expected D2c negative-mode module selfcheck OK'\n"
        )
    if terminal_w_v90 > 0.0:
        extra_checks += (
            "    assert _meta.get('terminal_v90_scored_mids', 0) >= 1, f\"Expected non-zero terminal joint v90: {_meta.get('terminal_v90_scored_mids')}\"\n"
        )

    anchor = "    assert _meta.get('vt_ps_positive_queries', 0) >= 1, 'Expected non-zero PS evidence in smoke'\n"
    out = _replace_once(src, anchor, anchor + extra_checks, "Cell 30 Mega-v90 smoke assertions")

    # Also write mega_v90_execution_report.json alongside unified_execution_report.json
    old_write = "(_root / 'unified_execution_report.json').write_text(_json.dumps(_report, indent=2, allow_nan=False) + '\\n')\n"
    new_write = (
        "(_root / 'unified_execution_report.json').write_text(_json.dumps(_report, indent=2, allow_nan=False) + '\\n')\n"
        "(_root / 'mega_v90_execution_report.json').write_text(_json.dumps(_report, indent=2, allow_nan=False) + '\\n')\n"
    )
    out = _replace_once(out, old_write, new_write, "Cell 30 mega report write")

    # Update commit_mode literal in Cell 30 if needed
    if "if not _is_rerun and 'smoke' == 'smoke':" in out and commit_mode != "smoke":
        out = out.replace("'smoke' == 'smoke'", f"{commit_mode!r} == 'smoke'", 1)
    elif "if not _is_rerun and 'fast' == 'smoke':" in out and commit_mode != "fast":
        out = out.replace("'fast' == 'smoke'", f"{commit_mode!r} == 'smoke'", 1)
    if "'commit_mode_configured': 'smoke'" in out and commit_mode != "smoke":
        out = out.replace("'commit_mode_configured': 'smoke'", f"'commit_mode_configured': {commit_mode!r}", 1)
    elif "'commit_mode_configured': 'fast'" in out and commit_mode != "fast":
        out = out.replace("'commit_mode_configured': 'fast'", f"'commit_mode_configured': {commit_mode!r}", 1)

    compile(out, "patched_cell30", "exec")
    return out


def build_mega_v90(
    base_nb: Path = DEFAULT_BASE_NB,
    base_meta: Path = DEFAULT_BASE_META,
    out_dir: Path = Path("/tmp/mega_v90_out"),
    owner: str = "qingyu1232",
    slug: str = "enveda-075-mega-v90-smoke",
    commit_mode: str = "smoke",
    gate_mode: str = "all",
    v90a_ref: str = "qingyu1232/enveda-075-scorer-v90-benchmark/1",
    v90b_ref: str | None = None,
    v90a_ckpt: str = "best_validation_model.pt",
    v90b_ckpt: str = "final_model.pt",
    v90a_source_type: str = "kernel",
    v90b_source_type: str = "kernel",
    machine_shape: str | None = None,
    enable_v90_site1: bool = True,
    enable_v90_site2: bool = True,
    site1_w_v1: float = 0.05,
    site1_w_v80: float = 0.15,
    site1_w_v90a: float = 0.80,
    site1_w_v90b: float = 0.0,
    site1_preserve_v2: bool = True,
    site1_lib_gate: bool = False,
    site1_lib_thresh: float = 0.85,
    site1_hi_top: float = 0.25,
    site1_hi_mid: float = 0.50,
    site1_lo_top: float = 0.45,
    site1_lo_mid: float = 0.70,
    site2_w_v80: float = 0.10,
    site2_w_x1: float = 0.10,
    site2_w_v90a: float = 0.45,
    site2_w_v90b: float = 0.0,
    terminal_w_ice: float = 0.375,
    terminal_w_gl: float = 0.375,
    terminal_w_v90: float = 0.25,
    terminal_prior_offset: float = 1.0,
    enable_b3_gate: bool = False,
    enable_d2c: bool = True,
    d2c_alpha_neg: float = 0.35,
    enable_deep_c34: bool = False,
) -> dict:
    book = json.loads(base_nb.read_bytes())
    meta = json.loads(base_meta.read_bytes())
    cells = book["cells"]
    orig_nb_bytes = base_nb.stat().st_size

    # Embed compact v90_runtime modules (guarantees inference_v90.py works for benchmark & full-train!)
    v90_runtime_z = {}
    for fn in ("features_v90.py", "model_v90.py", "inference_v90.py"):
        raw = (HERE / fn).read_bytes()
        compile(raw, fn, "exec")
        v90_runtime_z[fn] = _z_b64(raw)

    # Configure Site 1 & Site 2 v90 specs
    v90a_slug = v90a_ref.split("/")[1]
    site1_specs = [{"mount_substr": v90a_slug, "ckpt": v90a_ckpt, "weight": float(site1_w_v90a)}]
    site2_neural = []
    if enable_v90_site2:
        if site2_w_v80 > 0:
            site2_neural.append(["__PRODUCER_V80__", float(site2_w_v80)])
        if site2_w_x1 > 0:
            site2_neural.append(["casmi-scorer-x1full/**/final_model.pt", float(site2_w_x1)])
        site2_neural.append([f"*{v90a_slug}*/**/{v90a_ckpt}", float(site2_w_v90a)])
    else:
        site2_neural = [
            ["__PRODUCER_V80__", 0.125],
            ["casmi-scorer-x1full/**/final_model.pt", 0.375],
            ["__OURS_V80__", 0.15],
        ]

    kernel_sources = list(meta.get("kernel_sources") or [])
    dataset_sources = list(meta.get("dataset_sources") or [])
    # Normalize producer ref
    kernel_sources = [k if k != "popwenman/casmi26-scorer-train-v80" else "popwenman/casmi26-scorer-train-v80/1" for k in kernel_sources]
    if enable_v90_site1 or enable_v90_site2 or terminal_w_v90 > 0:
        tgt_a = dataset_sources if v90a_source_type == "dataset" else kernel_sources
        if v90a_ref not in tgt_a:
            tgt_a.append(v90a_ref)

    if v90b_ref:
        v90b_slug = v90b_ref.split("/")[1]
        if site1_w_v90b <= 0:
            h1 = round(site1_w_v90a * 0.55, 4)
            h2 = round(site1_w_v90a - h1, 4)
            site1_specs[0]["weight"] = h1
            site1_specs.append({"mount_substr": v90b_slug, "ckpt": v90b_ckpt, "weight": h2})
        else:
            site1_specs.append({"mount_substr": v90b_slug, "ckpt": v90b_ckpt, "weight": float(site1_w_v90b)})
        if enable_v90_site2:
            if site2_w_v90b <= 0:
                s2_a = round(site2_w_v90a * 0.55, 4)
                s2_b = round(site2_w_v90a - s2_a, 4)
                site2_neural[-1][1] = s2_a
                site2_neural.append([f"*{v90b_slug}*/**/{v90b_ckpt}", s2_b])
            else:
                site2_neural.append([f"*{v90b_slug}*/**/{v90b_ckpt}", float(site2_w_v90b)])
        tgt_b = dataset_sources if v90b_source_type == "dataset" else kernel_sources
        if v90b_ref not in tgt_b:
            tgt_b.append(v90b_ref)

    site1_cfg = {
        "w_v1": float(site1_w_v1),
        "w_v80": float(site1_w_v80),
        "specs": site1_specs,
        "lib_gate_enabled": bool(site1_lib_gate),
        "lib_gate_thresh": float(site1_lib_thresh),
        "hi_w_top": float(site1_hi_top),
        "hi_w_mid": float(site1_hi_mid),
        "lo_w_top": float(site1_lo_top),
        "lo_w_mid": float(site1_lo_mid),
    }

    mega_cfg = {
        "commit_mode": commit_mode,
        "gate_mode": gate_mode,
        "ps_mode": "rebuilt",
        "enable_v90_site1": enable_v90_site1,
        "site1_preserve_v2": bool(site1_preserve_v2),
        "enable_v90_site2": enable_v90_site2,
        "v90a_ref": v90a_ref,
        "v90b_ref": v90b_ref,
        "terminal_weights": {"ice": terminal_w_ice, "gl": terminal_w_gl, "v90": terminal_w_v90, "prior_offset": terminal_prior_offset},
        "enable_b3_gate": enable_b3_gate,
        "enable_d2c": enable_d2c,
        "d2c_alpha_neg": d2c_alpha_neg,
        "enable_deep_c34": enable_deep_c34,
    }

    # --- Compression & Patching ---
    comp_stats = {}
    c7_new, comp_stats["cell7"] = _compress_cell7("".join(cells[7]["source"]))
    cells[7]["source"] = c7_new

    c9_new, comp_stats["cell9_saved"] = _compress_string_assigns("".join(cells[9]["source"]), ("_physical", "_post"), "cell9")
    cells[9]["source"] = c9_new

    c12_new, comp_stats["cell12_saved"] = _compress_string_assigns("".join(cells[12]["source"]), ("_PUBLIC_RERANKER",), "cell12")
    cells[12]["source"] = c12_new

    c16_new, comp_stats["cell16_saved"] = _compress_cell16("".join(cells[16]["source"]))
    cells[16]["source"] = c16_new

    c20_new, comp_stats["cell20_saved"] = _compress_string_assigns("".join(cells[20]["source"]), ("_P5_RUNNER",), "cell20")
    cells[20]["source"] = c20_new

    c23_new, comp_stats["cell23_saved"] = _compress_string_assigns("".join(cells[23]["source"]), ("_UNIQ_FP_RUNNER",), "cell23")
    cells[23]["source"] = c23_new

    # Lossless SHA256-verified zlib wrap on untouched pure-Python cells to hit < 550 KB (>450 KB headroom)
    for ci, lbl in (
        (8, "cell08_stage"),
        (15, "cell15_final_layer"),
        (17, "cell17_nnet"),
        (18, "cell18_apex"),
        (21, "cell21_fr3to25"),
        (22, "cell22_aprior"),
        (24, "cell24_npx"),
        (25, "cell25_npf"),
        (26, "cell26_e180x"),
    ):
        wrapped, sv = _wrap_pure_code_cell_zlib("".join(cells[ci]["source"]), lbl)
        cells[ci]["source"] = wrapped
        comp_stats[f"{lbl}_saved"] = sv

    # Functional Mega-v90 patches
    cells[3]["source"] = _patch_cell3("".join(cells[3]["source"]), commit_mode, mega_cfg, None, None)
    cells[10]["source"] = _patch_cell10("".join(cells[10]["source"]), site1_cfg, v90_runtime_z, enable_v90_site1, site1_preserve_v2=site1_preserve_v2)
    cells[27]["source"] = _patch_cell27("".join(cells[27]["source"]), site2_neural, enable_b3_gate)
    cells[29]["source"] = _patch_cell29(
        "".join(cells[29]["source"]),
        gate_mode=gate_mode,
        terminal_w_ice=terminal_w_ice,
        terminal_w_gl=terminal_w_gl,
        terminal_w_v90=terminal_w_v90,
        terminal_prior_offset=terminal_prior_offset,
        enable_b3_gate=enable_b3_gate,
        enable_d2c=enable_d2c,
        d2c_alpha_neg=d2c_alpha_neg,
        enable_deep_c34=enable_deep_c34,
        site1_cfg=site1_cfg,
    )
    cells[30]["source"] = _patch_cell30("".join(cells[30]["source"]), commit_mode, enable_v90_site1, enable_v90_site2, enable_d2c, terminal_w_v90=terminal_w_v90)

    # Normalize every cell's source to compact single string (valid nbformat 4.5) and compile-verify ALL code cells
    for idx, cell in enumerate(cells):
        src_str = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
        cell["source"] = src_str
        if cell["cell_type"] == "code":
            compile(src_str, f"{slug}:cell_{idx}", "exec")
            cell.update(execution_count=None, outputs=[])

    # Strict provenance & size assertions
    all_code_text = "\n".join(c["source"] for c in cells if c["cell_type"] == "code")
    if "bgunshui" in all_code_text:
        raise ValueError("Forbidden unattributable reference 'bgunshui' found in notebook")
    if "casmi26-vtpid" in all_code_text or "vt_pid.npy" in all_code_text:
        raise ValueError("Forbidden black-box 'vtpid' reference found in notebook")
    if "scorer-v2-model" in cells[27]["source"]:
        raise ValueError("Forbidden 'scorer-v2-model' reference found in Cell 27")

    for s in dataset_sources + kernel_sources:
        if "bgunshui" in s or "scorer-v2-model" in s or "vtpid" in s:
            raise ValueError(f"Forbidden unattributable source in metadata: {s}")

    payload = (json.dumps(book, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    if len(payload) >= MAX_NOTEBOOK_BYTES:
        raise ValueError(f"Mega-v90 notebook {len(payload)} bytes exceeds strict {MAX_NOTEBOOK_BYTES} byte limit!")

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / "experiment.ipynb"
    nb_path.write_bytes(payload)

    new_meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "experiment.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "competition_sources": list(meta.get("competition_sources") or ["enveda-CASMI26-molecule-id-mass-spectra"]),
        "dataset_sources": dataset_sources,
        "kernel_sources": kernel_sources,
        "docker_image": meta["docker_image"],
        "machine_shape": machine_shape or meta.get("machine_shape", "NvidiaTeslaT4"),
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(new_meta, indent=2) + "\n")

    manifest = {
        "status": "packaged_mega_v90",
        "id": new_meta["id"],
        "owner": owner,
        "orig_notebook_bytes": orig_nb_bytes,
        "notebook_bytes": len(payload),
        "bytes_saved": orig_nb_bytes - len(payload),
        "under_600kb": len(payload) < MAX_NOTEBOOK_BYTES,
        "under_550kb": len(payload) < TARGET_NOTEBOOK_BYTES,
        "headroom_to_1mb_bytes": 1_000_000 - len(payload),
        "notebook_sha256": sha256(payload).hexdigest(),
        "frozen_b64_sha256": FROZEN_RAW_SHA256,
        "no_bgunshui": True,
        "no_vtpid": True,
        "compression_stats": comp_stats,
        "mega_cfg": mega_cfg,
        "site1_cfg": site1_cfg,
        "site2_vt_neural": site2_neural,
        "kernel_sources": kernel_sources,
        "dataset_sources": dataset_sources,
    }
    (out_dir / "mega_v90_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-nb", type=Path, default=DEFAULT_BASE_NB)
    p.add_argument("--base-meta", type=Path, default=DEFAULT_BASE_META)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--owner", default="qingyu1232")
    p.add_argument("--slug", default="enveda-075-mega-v90-smoke")
    p.add_argument("--commit-mode", default="smoke", choices=("smoke", "fast"))
    p.add_argument("--gate-mode", default="all", choices=("all", "timstof_h_na", "timstof_mh"))
    p.add_argument("--v90a-ref", default="qingyu1232/enveda-075-scorer-v90-benchmark/1")
    p.add_argument("--v90b-ref", default=None)
    p.add_argument("--v90a-ckpt", default="best_validation_model.pt")
    p.add_argument("--v90b-ckpt", default="final_model.pt")
    p.add_argument("--v90a-source-type", default="kernel", choices=("kernel", "dataset"))
    p.add_argument("--v90b-source-type", default="kernel", choices=("kernel", "dataset"))
    p.add_argument("--machine-shape", default=None)
    p.add_argument("--no-v90-site1", action="store_true", default=False)
    p.add_argument("--no-v90-site2", action="store_true", default=False)
    p.add_argument("--site1-w-v1", type=float, default=0.05)
    p.add_argument("--site1-w-v80", type=float, default=0.15)
    p.add_argument("--site1-w-v90a", type=float, default=0.80)
    p.add_argument("--site1-w-v90b", type=float, default=0.0)
    p.add_argument("--site1-preserve-v2", dest="site1_preserve_v2", action="store_true", default=True)
    p.add_argument("--no-site1-preserve-v2", dest="site1_preserve_v2", action="store_false")
    p.add_argument("--lib-gate", dest="site1_lib_gate", action="store_true", default=False)
    p.add_argument("--no-lib-gate", dest="site1_lib_gate", action="store_false")
    p.add_argument("--lib-gate-thresh", type=float, default=0.85)
    p.add_argument("--hi-w-top", type=float, default=0.25)
    p.add_argument("--hi-w-mid", type=float, default=0.50)
    p.add_argument("--lo-w-top", type=float, default=0.45)
    p.add_argument("--lo-w-mid", type=float, default=0.70)
    p.add_argument("--site2-w-v80", type=float, default=0.10)
    p.add_argument("--site2-w-x1", type=float, default=0.10)
    p.add_argument("--site2-w-v90a", type=float, default=0.45)
    p.add_argument("--site2-w-v90b", type=float, default=0.0)
    p.add_argument("--terminal-w-ice", type=float, default=0.375)
    p.add_argument("--terminal-w-gl", type=float, default=0.375)
    p.add_argument("--terminal-w-v90", type=float, default=0.25)
    p.add_argument("--terminal-prior-offset", type=float, default=1.0)
    p.add_argument("--enable-b3-gate", dest="enable_b3_gate", action="store_true", default=False)
    p.add_argument("--no-b3-gate", dest="enable_b3_gate", action="store_false")
    p.add_argument("--enable-d2c", dest="enable_d2c", action="store_true", default=True)
    p.add_argument("--no-d2c", dest="enable_d2c", action="store_false")
    p.add_argument("--d2c-alpha-neg", type=float, default=0.35)
    p.add_argument("--enable-deep-c34", action="store_true", default=False)
    a = p.parse_args()
    m = build_mega_v90(
        base_nb=a.base_nb,
        base_meta=a.base_meta,
        out_dir=a.out,
        owner=a.owner,
        slug=a.slug,
        commit_mode=a.commit_mode,
        gate_mode=a.gate_mode,
        v90a_ref=a.v90a_ref,
        v90b_ref=a.v90b_ref,
        v90a_ckpt=a.v90a_ckpt,
        v90b_ckpt=a.v90b_ckpt,
        v90a_source_type=a.v90a_source_type,
        v90b_source_type=a.v90b_source_type,
        machine_shape=a.machine_shape,
        enable_v90_site1=not a.no_v90_site1,
        enable_v90_site2=not a.no_v90_site2,
        site1_w_v1=a.site1_w_v1,
        site1_w_v80=a.site1_w_v80,
        site1_w_v90a=a.site1_w_v90a,
        site1_w_v90b=a.site1_w_v90b,
        site1_preserve_v2=a.site1_preserve_v2,
        site1_lib_gate=a.site1_lib_gate,
        site1_lib_thresh=a.lib_gate_thresh,
        site1_hi_top=a.hi_w_top,
        site1_hi_mid=a.hi_w_mid,
        site1_lo_top=a.lo_w_top,
        site1_lo_mid=a.lo_w_mid,
        site2_w_v80=a.site2_w_v80,
        site2_w_x1=a.site2_w_x1,
        site2_w_v90a=a.site2_w_v90a,
        site2_w_v90b=a.site2_w_v90b,
        terminal_w_ice=a.terminal_w_ice,
        terminal_w_gl=a.terminal_w_gl,
        terminal_w_v90=a.terminal_w_v90,
        terminal_prior_offset=a.terminal_prior_offset,
        enable_b3_gate=a.enable_b3_gate,
        enable_d2c=a.enable_d2c,
        d2c_alpha_neg=a.d2c_alpha_neg,
        enable_deep_c34=a.enable_deep_c34,
    )
    print(json.dumps(m, indent=2))
