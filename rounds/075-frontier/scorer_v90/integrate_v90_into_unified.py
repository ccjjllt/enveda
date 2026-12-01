"""Plug-and-play dual-site integration of Scorer v90 (and optional v90-B) into the unified
Exp355 + 0.512 Parent-Spectrum + VT Checkpoint Fallback production notebook.

Integrates cleanly into BOTH neural scoring sites while keeping total notebook size < 1 MB
and hidden 400-molecule runtime < 6.5 hours:
  - Site 1 (Cell 10, main candidate list & outsider list): scores candidates via each mounted
    v90 bundle's self-contained `inference_v90.ScorerV90` in a clean subprocess (guaranteed
    GPU VRAM release), blending per-molecule z-scores with `v1` + `v80` into
    `neural_candidate_features.parquet` (and `outsider_neural_features.parquet`), with
    optional `CUSTOM` (`w_top`, `w_mid`) RRF tuning.
  - Site 2 (Cell 27, `VT_CFG['NEURAL']` & embedded `vt_runner.py`): adds automatic v90
    bundle detection (`config_used.json["model_version"] == "v90"`) inside `vt_runner.py`
    so `VT_CFG['NEURAL']` seamlessly mixes legacy `v80`/`x1full` with `v90-Full` (+ `v90-B`)
    at zero extra code duplication (~400 bytes compressed).
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import zlib
from hashlib import sha256
from pathlib import Path

SITE1_V90_SUBPROC_CODE = r'''import importlib.util, json, sys, types
from pathlib import Path
import numpy as np, pandas as pd, torch

bundle, ckpt, ev_pq, q_pq, out_pq, dev = sys.argv[1:7]
torch.set_num_threads(4)
if dev == "cuda" and not torch.cuda.is_available():
    dev = "cpu"
pkg = "_casmi_v90_s1"
p = types.ModuleType(pkg); p.__path__ = [bundle]; sys.modules[pkg] = p
sys.path.insert(0, bundle)
for name in ("features_v90", "model_v90", "inference_v90"):
    spec = importlib.util.spec_from_file_location(name, Path(bundle) / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
from inference_v90 import ScorerV90
scorer = ScorerV90(bundle, checkpoint=ckpt, device=dev)
ev = pd.read_parquet(ev_pq)
q = pd.read_parquet(q_pq); q["molecule_id"] = q["molecule_id"].astype(str)
qmap = {mid: g.to_dict("records") for mid, g in q.groupby("molecule_id", sort=False)}
parts = []
for mid, g in ev.groupby("molecule_id", sort=False):
    g = g.sort_values("baseline_rank", kind="stable").copy() if "baseline_rank" in g.columns else g.copy()
    g["v90_ok"] = False; g["v90_score"] = np.nan
    if "processed" in g.columns and not bool(g["processed"].iloc[0]):
        parts.append(g[["molecule_id", "smiles", "v90_score", "v90_ok"]]); continue
    recs = qmap.get(str(mid), [])
    sc = scorer.score_candidates(recs, g["smiles"].astype(str).tolist())
    g["v90_score"] = sc
    g["v90_ok"] = np.isfinite(sc)
    parts.append(g[["molecule_id", "smiles", "v90_score", "v90_ok"]])
res = pd.concat(parts, ignore_index=True)
res.to_parquet(out_pq, index=False)
print(f"[v90-s1] scored {len(res)} rows ({int(res['v90_ok'].sum())} ok) from {bundle}", flush=True)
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


def _patch_cell10(
    src: str,
    site1_v90_specs: list[dict],
    site1_w_v1: float,
    site1_w_v80: float,
) -> str:
    # 1) Belt-and-suspenders guard in _swap_to_ours so OURS_BUNDLE stays pinned to v80
    old_guard = "        if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p):"
    new_guard = "        if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p) or 'scorer-v90' in str(_p):"
    out = _replace_once(src, old_guard, new_guard, "Cell 10 _swap_to_ours v90 guard")

    # 2) Patch Site 1 blending right after v1 + v80 ensemble block, plus outsider scoring
    anchor = "        print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)\n"
    subproc_b64 = base64.b64encode(zlib.compress(SITE1_V90_SUBPROC_CODE.encode(), 9)).decode("ascii")
    v90_block = (
        f"        print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)\n"
        f"    _V90_S1_SPECS = {site1_v90_specs!r}\n"
        f"    _V90_W_V1, _V90_W_V80 = {float(site1_w_v1)!r}, {float(site1_w_v80)!r}\n"
        f"    _V90_HELPER = ROOT / 'score_v90_s1.py'\n"
        f"    _V90_HELPER.write_bytes(zlib.decompress(base64.b64decode({subproc_b64!r})))\n"
        f"    def _find_v90_bundle(_sub, _ck):\n"
        f"        _h = sorted([p.parent for p in Path('/kaggle/input').rglob(_ck) if _sub.lower() in str(p).lower()], key=lambda x: len(str(x)))\n"
        f"        return str(_h[0]) if _h else None\n"
        f"    def _blend_v90_site1(_ev_pq, _base_pq, _tag):\n"
        f"        import pandas as _pd, numpy as _np\n"
        f"        _df = _pd.read_parquet(_base_pq).set_index(['molecule_id', 'smiles'])\n"
        f"        def _zs(_s):\n"
        f"            _g = _s.groupby(level=0)\n"
        f"            return (_s - _g.transform('mean')) / _g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)\n"
        f"        _terms = []\n"
        f"        if _tag == 'main' and (ROOT / 'neural_public.parquet').is_file() and (ROOT / 'neural_ours.parquet').is_file():\n"
        f"            _p1 = _pd.read_parquet(ROOT / 'neural_public.parquet').set_index(['molecule_id', 'smiles']).reindex(_df.index)\n"
        f"            _p8 = _pd.read_parquet(ROOT / 'neural_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_df.index)\n"
        f"            if _V90_W_V1 > 0: _terms.append((_V90_W_V1, _zs(_p1['neural_score'].fillna(0.0)), _p1['neural_ok'].fillna(False).astype(bool)))\n"
        f"            if _V90_W_V80 > 0: _terms.append((_V90_W_V80, _zs(_p8['neural_score'].fillna(0.0)), _p8['neural_ok'].fillna(False).astype(bool)))\n"
        f"        else:\n"
        f"            _terms.append((_V90_W_V1 + _V90_W_V80, _zs(_df['neural_score'].fillna(0.0)), _df['neural_ok'].fillna(False).astype(bool)))\n"
        f"        _used = []\n"
        f"        for _ix, _sp in enumerate(_V90_S1_SPECS):\n"
        f"            _bd = _find_v90_bundle(_sp['mount_substr'], _sp['ckpt'])\n"
        f"            if not _bd: continue\n"
        f"            _op = ROOT / f'neural_v90_{{_tag}}_{{_ix}}.parquet'\n"
        f"            try:\n"
        f"                run_stage([sys.executable, _V90_HELPER, _bd, _sp['ckpt'], _ev_pq, ROOT / 'effective_query_spectra.parquet', _op, 'cuda'], ROOT / f'v90_{{_tag}}_{{_ix}}.log', f'Scorer v90 ({{_tag}} #{{_ix}})')\n"
        f"                _pv = _pd.read_parquet(_op).set_index(['molecule_id', 'smiles']).reindex(_df.index)\n"
        f"                _okv = _pv['v90_ok'].fillna(False).astype(bool)\n"
        f"                _terms.append((float(_sp['weight']), _zs(_pv['v90_score'].fillna(0.0)), _okv))\n"
        f"                _used.append((_sp['mount_substr'], float(_sp['weight']), int(_okv.sum())))\n"
        f"            except Exception as _exc:\n"
        f"                if not IS_RERUN: raise\n"
        f"                print(f'[v90-s1] fallback skip {{_sp}}: {{_exc}}', flush=True)\n"
        f"        if _used:\n"
        f"            _num = sum(_w * _sc.where(_ok, 0.0) for _w, _sc, _ok in _terms)\n"
        f"            _den = sum(_w * _ok.astype(float) for _w, _sc, _ok in _terms)\n"
        f"            _has = _den > 0\n"
        f"            _df['neural_score'] = _np.where(_has, _num / _den.clip(lower=1e-6), _df['neural_score'])\n"
        f"            _df['neural_ok'] = _has\n"
        f"            _df.reset_index().to_parquet(_base_pq, index=False)\n"
        f"            globals().setdefault('_UNIFIED_META', {{}})[f'site1_v90_{{_tag}}'] = _used\n"
        f"            print(f'[v90-s1] blended {{_tag}}:', _used, flush=True)\n"
        f"    _blend_v90_site1(ROOT / 'frozen_candidate_evidence.parquet', ROOT / 'neural_candidate_features.parquet', 'main')\n"
    )
    out = _replace_once(out, anchor, v90_block, "Cell 10 Site 1 v90 blend anchor")

    old_out = "    OUTSIDERS_OK = score_outside_candidates(needed=True)\n"
    new_out = (
        "    OUTSIDERS_OK = score_outside_candidates(needed=True)\n"
        "    if OUTSIDERS_OK and (ROOT / 'outsider_neural_features.parquet').is_file():\n"
        "        _blend_v90_site1(ROOT / 'outsider_evidence.parquet', ROOT / 'outsider_neural_features.parquet', 'outsiders')\n"
    )
    out = _replace_once(out, old_out, new_out, "Cell 10 outsiders v90 blend")
    # Ensure base64/zlib are imported inside Cell 10
    if "import zlib" not in out:
        out = "import base64, zlib\n" + out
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
    # 1) Replace _VT_FILES_ZLIB['vt_runner.py'] with v90-aware vt_runner.py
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

    # 2) Replace VT_CFG['NEURAL'] list with dual-site v90 + v80 + x1full blend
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
    owner: str,
    slug: str,
    v90a_ref: str = "zhuating/enveda-075-scorer-v90-full-train/1",
    v90b_ref: str | None = None,
    v90a_ckpt: str = "final_model.pt",
    v90b_ckpt: str = "final_model.pt",
    site1_w_v1: float = 0.05,
    site1_w_v80: float = 0.15,
    site1_w_v90a: float = 0.80,
    site1_w_v90b: float = 0.0,
    site1_w_top: float | None = None,
    site1_w_mid: float | None = None,
    site2_w_v80: float = 0.15,
    site2_w_x1: float = 0.25,
    site2_w_v90a: float = 0.60,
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
            # Split v90 weight evenly between v90-A and v90-B unless explicitly provided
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

    cells[3]["source"] = _patch_cell3("".join(cells[3]["source"]), site1_w_top, site1_w_mid, commit_mode).splitlines(keepends=True)
    cells[10]["source"] = _patch_cell10("".join(cells[10]["source"]), site1_specs, site1_w_v1, site1_w_v80).splitlines(keepends=True)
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

    # Warn if mounting a private kernel output owned by a different account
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
        "site1_weights": {"v1": site1_w_v1, "v80": site1_w_v80, "v90": site1_specs},
        "site1_rrf_custom": {"w_top": site1_w_top, "w_mid": site1_w_mid},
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
    p.add_argument("--site1-w-top", type=float, default=None)
    p.add_argument("--site1-w-mid", type=float, default=None)
    p.add_argument("--site2-w-v80", type=float, default=0.15)
    p.add_argument("--site2-w-x1", type=float, default=0.25)
    p.add_argument("--site2-w-v90a", type=float, default=0.60)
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
        site1_w_top=args.site1_w_top,
        site1_w_mid=args.site1_w_mid,
        site2_w_v80=args.site2_w_v80,
        site2_w_x1=args.site2_w_x1,
        site2_w_v90a=args.site2_w_v90a,
        site2_w_v90b=args.site2_w_v90b,
        commit_mode=args.commit_mode,
    )
    print(json.dumps(m, indent=2))
