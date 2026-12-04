"""Phase-13 Sovereign v95 Hierarchical IsoBayes & Formula-Conditional Deep-Pool Ablation (0.00h GPU, 4-core CPU).

Runs on zhuating 4-core CPU (`enable_gpu: false`) across all 5 blind panels (N=471, plus strictly
zero-leak E217) reusing pre-computed archive ICE+GL, zero-leak v90_benchmark, v91 (E217 zero-leak),
v1/v80, H1N1 catalogue counts, and b2_deep_v90_raw_scores.json (e004 deep ranks 26..50):
  1. Mandatory parity gate matching `075-v94-joint-stack-cpu-2026-12-03.json` to <2e-6 on
     00_bedrock_exp355, A1b_drop_nlc_v91, M_D4b_v90_rho100, M_D3c_v91_eta025_rho100,
     B_D4b_rho150_b080, B_D3c_rho150_b100, and DP_D3c_r150_b100_t15.
  2. Family 1: 4-scorer ensemble (`v1`, `v80`, `v90`, `v91`) in upstream cross-formula Bayes.
  3. Family 2: `v95-IsoBayes` (Codex Phase-13 Problem A) -- pooled within-formula contrast
     (LOPO train-fold only!), 4-scorer weights, continuous PubMed/LOTUS/PubChem empirical-Bayes
     prior `kappa`, and missing-aware coverage-block within-formula physics `rho_iso` + WRONG controls.
  4. Family 3: `v95-CondDP` (Codex Phase-13 Problem B) -- scoring `e004` ranks 26..50 with
     v1/v80/v90/v91, comparing Flat vs Formula-Conditional deep-pool posterior + WRONG controls.
  5. Family 4: Joint `IsoBayes + CondDP` + Strict 5-Panel LOPO + Paired Scaffold Bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
SOV_MODULES = (
    "nlc_consistency.py",
    "h1n1_shortlist.py",
    "sdr_disagreement.py",
    "vt_analog_agree.py",
    "xfm_bayes_post.py",
)

V95_RUNNER = r'''"""Phase-13 Sovereign v95 Hierarchical IsoBayes & Formula-Conditional Deep-Pool Ablation."""
import base64
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import types
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
TMP = Path("/tmp/v95_hier_ablation")
TMP.mkdir(parents=True, exist_ok=True)

PANEL_ORDER = ("e180121", "e18096", "pluskal64", "riken80", "mb110")
PANEL_SPECS = {
    "e180121": {"mount_substr": "e180121-v80-source-held", "cases": 121},
    "e18096": {"mount_substr": "e18096-v80-source-held", "cases": 96},
    "pluskal64": {"mount_substr": "pluskal-v80-source-held", "cases": 64},
    "riken80": {"mount_substr": "riken-pc-guard-v80-archive", "cases": 80},
    "mb110": {"mount_substr": "0511-mb110-native-top5", "cases": 110},
}
VT_RULE = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1, "strat": "notrestpos", "fill": [3, 8], "cmp1": True}


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# 1. Install RDKit 2026.03.3 wheel before any RDKit/worker import
try:
    from rdkit import rdBase
    need_install = rdBase.rdkitVersion != "2026.03.3"
except ImportError:
    need_install = True
if need_install:
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl")) or sorted(INPUT.rglob("rdkit-*.whl"))
    assert wheels, "Missing RDKit 2026.03.3 wheel"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
log("RDKit verified:", rdBase.rdkitVersion)

# 2. Materialize production Sovereign modules
MOD_DIR = TMP / "sov_mods"
MOD_DIR.mkdir(parents=True, exist_ok=True)
for fname, zb in EMBEDDED_SOV_MODULES.items():
    (MOD_DIR / fname).write_bytes(zlib.decompress(base64.b64decode(zb)))
sys.path.insert(0, str(MOD_DIR))

import h1n1_shortlist
import sdr_disagreement
import vt_analog_agree
import xfm_bayes_post


def find_dir(substr: str) -> Path:
    hits = []
    for root, dirs, _ in os.walk(INPUT):
        depth = len(Path(root).relative_to(INPUT).parts)
        for d in dirs:
            if substr.lower() in d.lower():
                hits.append(Path(root) / d)
        if depth >= 2:
            dirs[:] = []
    hits = sorted(set(hits), key=lambda p: len(p.parts))
    assert hits, f"Mount dir not found: {substr}"
    return hits[0]


def find_file(mount_substr: str, filename: str) -> Path:
    mdir = find_dir(mount_substr)
    hits = sorted(mdir.rglob(filename), key=lambda p: len(p.parts))
    assert hits, f"File {filename} not found in {mdir} ({mount_substr})"
    return hits[0]


def read_csv_rankings(path: Path) -> dict[str, list[str]]:
    out = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r)
        assert hdr[:2] == ["molecule_id", "smiles"], hdr
        for row in r:
            if len(row) >= 2:
                out[str(row[0])] = [x for x in str(row[1]).split(";") if x][:25]
    return out


def vt_merge_aligned(tower: list[str], orig_before: list[str], rec: dict | None, rule: dict) -> list[str]:
    if rec is None:
        return list(tower)[:25]
    orig_tk = rec.get("tower_keys") or []
    orig_tfz = rec.get("tower_fz") or []
    L = list(tower)[:25]
    if len(orig_tk) != len(orig_before) or len(orig_tfz) != len(orig_before):
        return L
    if L == orig_before:
        tk, tfz = orig_tk, orig_tfz
    else:
        smi_map = {}
        for s, k, f in zip(orig_before, orig_tk, orig_tfz):
            smi_map.setdefault(s, (k, f))
        tk, tfz = [], []
        for s in L:
            pair = smi_map.get(s)
            if pair is None:
                tk.append(""); tfz.append(None)
            else:
                tk.append(pair[0]); tfz.append(pair[1])

    have = {k for k in tk if k}
    new = [(s, sc) for s, k, sc in zip(rec["smiles"], rec["keys"], rec["s"]) if k not in have]
    if not new:
        return L
    sd = rec["fz_sd"] or 1.0
    tz = [((f - rec["fz_mean"]) / sd if f is not None else -50.0) for f in tfz]
    out = []
    i = j = n = 0
    while (i < len(L) or j < len(new)) and len(out) < 25:
        c = rule.get("c1", rule["c"]) if not out else rule["c"]
        if j < len(new) and n < rule["kmax"] and len(out) + 1 >= rule["pmin"] and (i >= len(L) or new[j][1] > tz[i] + c):
            out.append(new[j][0]); j += 1; n += 1
        elif i < len(L):
            out.append(L[i]); i += 1
        else:
            break
    if rule.get("fill"):
        f0, fn = rule["fill"]
        cut = f0 - 1
        for x in L[:2]:
            if x in out:
                cut = max(cut, out.index(x) + 1)
        head = out[:cut]
        hs = set(head)
        block = [x for x, _ in new[:fn] if x not in hs]
        bs = set(block)
        out = head + block + [x for x in out[cut:] + L if x not in bs and x not in hs]
        seen = set()
        out = [x for x in out if not (x in seen or seen.add(x))][:25]
    return out


# 3. Load sealed blind bridge features + b2_deep_v90_raw_scores.json
seal_path = find_file("5panel-postpipe-blind", "five_panel_blind_seal.json")
seal = json.loads(seal_path.read_bytes())
feat_gz = seal_path.with_name(seal["features_file"])
if feat_gz.is_file():
    with gzip.open(feat_gz, "rb") as f:
        blind_doc = json.loads(f.read().decode("utf-8"))
else:
    blind_doc = json.loads(seal_path.with_name(seal["features_file"].removesuffix(".gz")).read_bytes().decode("utf-8"))
panels_blind = blind_doc["panels"]
log(f"Loaded blind bridge (cases={seal['total_cases']}, v90_ckpt={seal['v90_ckpt_name']})")

deep_path = find_file("phase6-b2-deep-v90", "b2_deep_v90_raw_scores.json")
deep_doc = json.loads(deep_path.read_bytes())
deep_r1 = deep_doc["regime1"]
log("Loaded b2_deep_v90_raw_scores.json:", {p: len(deep_r1[p]) for p in PANEL_ORDER})

# 4. Load CSV/JSON slates & collect ALL SMILES (including e004 deep 26..50!)
panel_data = {}
all_smis = set()
for pname in PANEL_ORDER:
    spec = PANEL_SPECS[pname]
    pdir = find_dir(spec["mount_substr"])
    before = read_csv_rankings(pdir / "submission_before_vt.csv")
    stock = read_csv_rankings(pdir / "koushik_stock.csv")
    assert len(stock) == spec["cases"], f"{pname}: {len(stock)} != {spec['cases']}"
    vt_records = json.loads((pdir / "vt_lists.json").read_bytes()) if (pdir / "vt_lists.json").is_file() else {}
    ice_out = json.loads((pdir / "ice_work/ice_out.json").read_bytes()) if (pdir / "ice_work/ice_out.json").is_file() else {}
    gl_out = json.loads((pdir / "gl_work/gl_out.json").read_bytes()) if (pdir / "gl_work/gl_out.json").is_file() else {}
    vtchk_routed = {mid for mid, rec in panels_blind[pname].items() if rec["meta"].get("vtchk_routed")}

    for mid in stock:
        all_smis.update(before[mid])
        all_smis.update(stock[mid])
        rec = vt_records.get(mid)
        if rec is not None:
            all_smis.update((rec.get("smiles") or [])[:25])
        d_ent = deep_r1.get(pname, {}).get(mid)
        if d_ent:
            for c in d_ent["cands"]:
                if c[1] is None and c[2] is not None and 26 <= int(c[2]) <= 50:
                    all_smis.add(str(c[0]))

    panel_data[pname] = dict(
        pdir=pdir, before=before, stock=stock, vt_records=vt_records,
        ice_out=ice_out, gl_out=gl_out, vtchk_routed=vtchk_routed,
    )
    log(f"Loaded {pname}: cases={len(stock)}, ice={len(ice_out)}, gl={len(gl_out)}")


# 5. Locate v1/v80 & v91 bundles
def find_v1_bundle() -> Path:
    v1_dir = find_dir("casmi-spectrum-model-v1")
    for p in sorted(v1_dir.rglob("final_model.pt"), key=lambda x: len(str(x))):
        if (p.parent / "config.json").is_file():
            return p.parent
    zips = sorted(v1_dir.rglob("casmi_spectrum_model_v1.zip"), key=lambda x: len(str(x)))
    assert zips
    dest = TMP / "v1_bundle"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(dest)
    return sorted(dest.rglob("final_model.pt"), key=lambda x: len(str(x)))[0].parent


V1_BUNDLE = find_v1_bundle()
V80_CKPT = find_file("casmi26-scorer-train-v80", "final_model.pt")
V91_CKPT = find_file("scorer-v91-open-weights", "best_validation_model.pt")
V91_BUNDLE = V91_CKPT.parent
V1_FP_BITS = int(json.loads((V1_BUNDLE / "config.json").read_text())["fp_bits"])

# 6. 4-Core Parallel RDKit Featurization (BEFORE importing pyarrow/torch!)
smi_list = sorted(s for s in all_smis if isinstance(s, str) and s.strip())
t_feat = time.time()


def _worker_feat(chunk: list[str]):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    m2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=V1_FP_BITS)
    out = []
    for s in chunk:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            dig = "INVALID:" + hashlib.sha256(s.encode()).hexdigest()[:16]
            out.append((s, dig, "", "", "", None))
            continue
        try:
            raw_ik14 = Chem.MolToInchiKey(mol)[:14] or ""
            fm = CalcMolFormula(mol)
            m_can = Chem.Mol(mol)
            Chem.RemoveStereochemistry(m_can)
            can = taut.Canonicalize(m_can)
            taut_ik14 = Chem.MolToInchiKey(can)[:14] or ""
            heavy = {}
            for a in can.GetAtoms():
                sym = a.GetSymbol()
                if sym != "H":
                    heavy[sym] = heavy.get(sym, 0) + 1
            payload = json.dumps([taut_ik14, sorted(heavy.items())], separators=(",", ":")).encode()
            dig = hashlib.sha256(payload).hexdigest()
            fp_arr = m2_gen.GetFingerprintAsNumPy(can).astype(np.uint8)
            out.append((s, dig, raw_ik14, taut_ik14, fm, np.packbits(fp_arr)))
        except Exception:
            dig = "INVALID:" + hashlib.sha256(s.encode()).hexdigest()[:16]
            out.append((s, dig, "", "", "", None))
    return out


n_workers = min(4, os.cpu_count() or 4)
chunk_sz = max(128, len(smi_list) // (n_workers * 8) + 1)
chunks = [smi_list[i : i + chunk_sz] for i in range(0, len(smi_list), chunk_sz)]
smi_digest, smi_raw_ik14, smi_taut_ik14, smi_formula, smi_fp_packed = {}, {}, {}, {}, {}
with ProcessPoolExecutor(max_workers=n_workers) as pool:
    for res_chunk in pool.map(_worker_feat, chunks):
        for s, dig, raw_ik, taut_ik, fm, fp_p in res_chunk:
            smi_digest[s] = dig
            smi_raw_ik14[s] = raw_ik
            smi_taut_ik14[s] = taut_ik
            smi_formula[s] = fm
            smi_fp_packed[s] = fp_p
log(f"RDKit 4-core featurization done in {time.time() - t_feat:.1f}s ({len(smi_digest)} SMILES)")

# 7. Import pyarrow, torch & gl_fuse after ProcessPoolExecutor
import pyarrow.compute as _pc
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(n_workers)


def query_parquet_from_ice_in(ice_in_path: Path) -> pd.DataFrame:
    items = json.loads(ice_in_path.read_bytes())
    rows = []
    for item in items:
        mid = str(item["mid"])
        for idx, scan in enumerate(item["spectra"], 1):
            rows.append(
                dict(
                    molecule_id=mid, spectrum_id=f"{mid}_{idx:02d}",
                    ms2_mzs=list(scan["mz"]), ms2_normalized_intensities=list(scan["it"]),
                    base_peak_intensity=1.0, adduct=str(scan.get("adduct") or ""),
                    ionization_mode=str(scan.get("mode") or ""),
                    instrument_type=str(scan.get("instrument") or ""),
                    precursor_mz=float(scan["prec"]),
                    collision_energy_orig=str(scan.get("ce_orig") or ""),
                    collision_energy_ev=list(scan.get("ce_ev") or []),
                    collision_energy_orig_units=str(scan.get("ce_units") or ""),
                )
            )
    return pd.DataFrame(rows)


ev_smiles_by_panel = {}
for pname in PANEL_ORDER:
    pd_p = panel_data[pname]
    pdir = pd_p["pdir"]
    ev_df = pd.read_parquet(pdir / "frozen_candidate_evidence.parquet", columns=["molecule_id", "smiles"])
    ev_df["molecule_id"] = ev_df["molecule_id"].astype(str)
    ev_smiles_by_panel[pname] = {str(m): set(g["smiles"].astype(str).tolist()) for m, g in ev_df.groupby("molecule_id", sort=False)}
    qdf = pd.read_parquet(pdir / "effective_query_spectra.parquet") if (pdir / "effective_query_spectra.parquet").is_file() else query_parquet_from_ice_in(pdir / "ice_work/ice_in.json")
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    q_groups = {str(m): g for m, g in qdf.groupby("molecule_id", sort=False)}
    pd_p["qdf"] = qdf
    pd_p["q_groups"] = q_groups
    pd_p["q_records"] = {mid: g.to_dict("records") for mid, g in q_groups.items()}

gl_pkg = str(find_file("casmi26-glacier", "gl_fuse.py").parent)
sys.path.insert(0, gl_pkg)
import gl_fuse


def load_kit_scorer(bundle_dir: Path, ckpt_path: Path):
    pkg_name = f"_kit_{hashlib.md5(str(ckpt_path).encode()).hexdigest()[:8]}"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(bundle_dir)]
    sys.modules[pkg_name] = pkg
    for name in ("features", "model"):
        sp = importlib.util.spec_from_file_location(f"{pkg_name}.{name}", bundle_dir / f"{name}.py")
        md = importlib.util.module_from_spec(sp)
        sys.modules[sp.name] = md
        sp.loader.exec_module(md)
    feat = sys.modules[f"{pkg_name}.features"]
    cls = sys.modules[f"{pkg_name}.model"].SpectrumCandidateModel
    cfg_p = ckpt_path.parent / "config_used.json"
    if not cfg_p.is_file():
        cfg_p = bundle_dir / "config.json"
    cfg = json.loads(cfg_p.read_text())
    net = cls(cfg).to("cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net.load_state_dict(ck["state_dict"], strict=True)
    net.eval()
    return net, feat, cfg


@torch.inference_mode()
def score_kit_model(net, feat, cfg, q_sub: pd.DataFrame, smis: list[str]) -> dict[str, float]:
    recs = []
    max_p, min_p, fp_bits = int(cfg.get("max_peaks", 96)), int(cfg.get("min_peaks", 1)), int(cfg["fp_bits"])
    for row in q_sub.itertuples(index=False):
        try:
            pk, n = feat.peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz, max_p)
            if n < min_p:
                continue
            ce_val = row.collision_energy_ev
            if isinstance(ce_val, (list, tuple, np.ndarray)) and len(ce_val) == 0:
                ce_val = None
            m, a = feat.metadata(row.precursor_mz, row.adduct, row.ionization_mode, ce_val)
            recs.append((pk, n, m, a))
        except Exception:
            continue
    if not recs or not smis:
        return {}
    valid_s, fps = [], []
    for s in smis:
        p = smi_fp_packed.get(s)
        if p is not None:
            valid_s.append(s); fps.append(p)
    if not valid_s:
        return {}
    F = torch.from_numpy(np.unpackbits(np.stack(fps), axis=1)[:, :fp_bits].astype(np.float32))
    M = net.encode_molecules(F)
    cos_all, fp_all = [], []
    for st in range(0, len(recs), 64):
        b = recs[st : st + 64]
        x = torch.tensor(np.stack([v[0] for v in b]), dtype=torch.float32)
        lengths = torch.tensor([v[1] for v in b], dtype=torch.long)
        meta = torch.tensor(np.stack([v[2] for v in b]), dtype=torch.float32)
        adduct = torch.tensor([v[3] for v in b], dtype=torch.long)
        Z, P = net.encode_spectra(x, lengths, meta, adduct)
        cos_all.append((Z @ M.T).numpy())
        fp_all.append((P @ F.T / float(fp_bits)).numpy())
    sc = (np.concatenate(cos_all) / float(cfg["temperature"]) + float(cfg["fp_score_weight"]) * np.concatenate(fp_all)).mean(0).astype(np.float64)
    return {s: float(v) for s, v in zip(valid_s, sc) if math.isfinite(float(v))}


v1_net, v1_feat, v1_cfg = load_kit_scorer(V1_BUNDLE, V1_BUNDLE / "final_model.pt")
v80_net, v80_feat, v80_cfg = load_kit_scorer(V1_BUNDLE, V80_CKPT)
ScorerV91Cls = xfm_bayes_post._load_v90_scorer_class(str(V91_BUNDLE))
v91_scorer = ScorerV91Cls(str(V91_BUNDLE), checkpoint=V91_CKPT.name, device="cpu")
log("Loaded v1, v80, and Scorer v91 on 4-core CPU")

# Build candidate unions INCLUDING filtered e004 D=50 deep candidates (stock_rank is None & 26<=deep_rank<=50)
t_sc = time.time()
v1_scores_real, v1_scores_wrong = {p: {} for p in PANEL_ORDER}, {p: {} for p in PANEL_ORDER}
v80_scores_real, v80_scores_wrong = {p: {} for p in PANEL_ORDER}, {p: {} for p in PANEL_ORDER}
v91_scores_real, v91_scores_wrong = {p: {} for p in PANEL_ORDER}, {p: {} for p in PANEL_ORDER}
cand_unions_by_panel = {p: {} for p in PANEL_ORDER}

for pname in PANEL_ORDER:
    pd_p = panel_data[pname]
    for mid in sorted(pd_p["stock"].keys()):
        d_ent = deep_r1.get(pname, {}).get(mid)
        deep_smis = []
        if d_ent:
            for c in d_ent["cands"]:
                if c[1] is None and c[2] is not None and 26 <= int(c[2]) <= 50:
                    deep_smis.append(str(c[0]))
        cu = list(dict.fromkeys(
            list(pd_p["before"][mid]) + list(pd_p["stock"][mid])
            + list((pd_p["vt_records"].get(mid) or {}).get("smiles", [])[:25])
            + list(ev_smiles_by_panel[pname].get(mid, set()))
            + deep_smis
        ))
        cand_unions_by_panel[pname][mid] = cu

for pname in PANEL_ORDER:
    pd_p = panel_data[pname]
    mids = sorted(pd_p["stock"].keys())
    for idx_m, mid in enumerate(mids):
        w_mid = mids[(idx_m + 1) % len(mids)]
        q_r, q_w = pd_p["q_groups"][mid], pd_p["q_groups"][w_mid]
        qr_rec, qw_rec = pd_p["q_records"][mid], pd_p["q_records"][w_mid]
        cu = cand_unions_by_panel[pname][mid]
        v1_scores_real[pname][mid] = score_kit_model(v1_net, v1_feat, v1_cfg, q_r, cu)
        v1_scores_wrong[pname][mid] = score_kit_model(v1_net, v1_feat, v1_cfg, q_w, cu)
        v80_scores_real[pname][mid] = score_kit_model(v80_net, v80_feat, v80_cfg, q_r, cu)
        v80_scores_wrong[pname][mid] = score_kit_model(v80_net, v80_feat, v80_cfg, q_w, cu)
        sc91_r = v91_scorer.score_candidates(qr_rec, cu)
        sc91_w = v91_scorer.score_candidates(qw_rec, cu)
        v91_scores_real[pname][mid] = {s: float(v) for s, v in zip(cu, sc91_r) if np.isfinite(v)}
        v91_scores_wrong[pname][mid] = {s: float(v) for s, v in zip(cu, sc91_w) if np.isfinite(v)}
log(f"Finished scoring 471 cases (+e004 D=50 deep pool) in {time.time() - t_sc:.1f}s")

# Precompute canonical v90 maps strictly from panels_blind (deep 26..50 uses b2_deep_v90 directly!)
v90_scores_real, v90_scores_wrong = {p: {} for p in PANEL_ORDER}, {p: {} for p in PANEL_ORDER}
for pname in PANEL_ORDER:
    for mid in sorted(panel_data[pname]["stock"].keys()):
        raw_c = panels_blind[pname][mid]["cands"]
        mr = {}
        mw = {}
        for s in cand_unions_by_panel[pname][mid]:
            rec_d = raw_c.get(smi_digest.get(s, "")) or {}
            if rec_d.get("v90") is not None:
                mr[s] = float(rec_d["v90"])
            if rec_d.get("v90_w") is not None:
                mw[s] = float(rec_d["v90_w"])
        v90_scores_real[pname][mid] = mr
        v90_scores_wrong[pname][mid] = mw

# 8. H1N1 priors & Ground-Truth Binding
v4g_dir = find_dir("attributed-v4g-reproduction-assets")
pop_dir = find_dir("pubchem-popularity-prior")
pool_file = sorted(v4g_dir.rglob("pool_meta.parquet"), key=lambda p: len(str(p)))[0]
ann_file = sorted([p for p in pop_dir.rglob("pubchemlite_annotations.parquet") if (p.parent / "pool_lsid.npy").is_file()], key=lambda p: len(str(p)))[0]
mass_mod = h1n1_shortlist._load_mass_module(v4g_dir)
assert mass_mod is not None


def h1n1_key(smi: str) -> str:
    return smi_taut_ik14.get(smi) or smi_raw_ik14.get(smi) or ""


wanted_h1n1_keys = {h1n1_key(s) for s in smi_list if h1n1_key(s)}
h1n1_priors = h1n1_shortlist.catalogue(pool_file, ann_file, wanted_h1n1_keys)
h1n1_neutral_mass = {}
for pname in PANEL_ORDER:
    qdf = panel_data[pname]["qdf"]
    nm = mass_mod.neutral_mass(qdf["precursor_mz"], qdf["adduct"])
    h1n1_neutral_mass[pname] = pd.DataFrame({"molecule_id": qdf["molecule_id"].astype(str), "neutral": nm}).groupby("molecule_id").neutral.median().dropna().to_dict()


def h1n1_logcounts(smi: str) -> tuple[float, float, float]:
    """Return (lpmid [log1p], log1p(lotus), lsid [log1p]) with NaN when absent from catalog."""
    k = h1n1_key(smi)
    if not k or k not in h1n1_priors:
        return float("nan"), float("nan"), float("nan")
    lsid, lpmid, lotus, _, _ = h1n1_priors[k]
    return (
        float(lpmid) if math.isfinite(float(lpmid)) else float("nan"),
        math.log1p(max(0.0, float(lotus))) if math.isfinite(float(lotus)) else float("nan"),
        float(lsid) if math.isfinite(float(lsid)) else float("nan"),
    )


_TAUT = rdMolStandardize.TautomerEnumerator()
train_pq = find_dir("enveda-CASMI26-molecule-id-mass-spectra") / "train.parquet"


def official_digest_and_scaf(smiles: str):
    mol = Chem.MolFromSmiles(str(smiles))
    assert mol is not None, smiles
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    ik14 = Chem.MolToInchiKey(can)[:14]
    heavy = {}
    for a in can.GetAtoms():
        sym = a.GetSymbol()
        if sym != "H":
            heavy[sym] = heavy.get(sym, 0) + 1
    dig = hashlib.sha256(json.dumps([ik14, sorted(heavy.items())], separators=(",", ":")).encode()).hexdigest()
    core = MurckoScaffold.GetScaffoldForMol(can)
    if core.GetNumAtoms():
        gen = MurckoScaffold.MakeScaffoldGeneric(core)
        scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(gen), isomericSmiles=False) or ik14
    else:
        scaf = f"ACYCLIC:{ik14}"
    return dig, scaf


def peak_signature(precursor, mzs, intensities):
    m, it = np.asarray(mzs, dtype="<f8"), np.asarray(intensities, dtype="<f8")
    if not math.isfinite(float(precursor)) or float(precursor) <= 0 or m.ndim != 1 or m.shape != it.shape or len(m) < 3:
        return None
    h = hashlib.sha256(np.asarray(float(precursor), dtype="<f8").tobytes())
    h.update(m.tobytes()); h.update(it.tobytes())
    return h.hexdigest()


def bind_e180_truth(panel_mount: str, compact_path: Path):
    qdf = pd.read_parquet(find_file(panel_mount, "effective_query_spectra.parquet"), columns=["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    obs, wanted = {}, set()
    for mid, g in qdf.groupby("molecule_id", sort=False):
        pins = [peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
        obs[mid] = pins; wanted.update(pins)
    cdf = pd.read_parquet(compact_path, columns=["adduct", "mode", "precursor_mz", "mzs", "intensities", "smiles"])
    matches = {}
    for r in cdf.itertuples():
        if r.adduct != "[M+H]+" or r.mode != "positive":
            continue
        p = peak_signature(r.precursor_mz, r.mzs, r.intensities)
        if p in wanted:
            dig, scaf = official_digest_and_scaf(r.smiles)
            matches.setdefault(p, {})[dig] = scaf
    truth = {}
    for mid, pins in obs.items():
        dig = next(iter(set.intersection(*(set(matches.get(p, {}).keys()) for p in pins))))
        truth[mid] = (dig, matches[pins[0]][dig])
    return truth


def bind_pluskal_truth():
    rows = json.loads(find_file("native-head-training-roster-labels", "native_head_training_labels.json").read_bytes())
    return {str(r["molecule_id"]): official_digest_and_scaf(r["truth_smiles"]) for r in rows if r.get("source") == "pluskal_ms2"}


def bind_riken_truth(blind_riken: dict):
    qdf = pd.read_parquet(find_file("riken-pc-guard-v80-archive", "effective_query_spectra.parquet"), columns=["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    obs, wanted = {}, set()
    for mid, g in qdf.groupby("molecule_id", sort=False):
        pins = [peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
        obs[mid] = pins; wanted.update(pins)
    score_csv = pd.read_csv(find_file("riken-pc-guard-blind-score", "pc_guard_blind_score_rows.csv"))
    stock_rank_map = {str(r.molecule_id): (int(r.stock), str(r.scaffold)) for r in score_csv.itertuples()}
    matches = {}
    pf = pq.ParquetFile(train_pq)
    for b in pf.iter_batches(batch_size=65536, columns=["ingest_lib", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "normalized_smiles"]):
        mask = _pc.equal(b.column("ingest_lib"), "riken")
        if not _pc.any(mask).as_py():
            continue
        bf = b.filter(mask)
        for prec, mz, it, smi in zip(bf.column("precursor_mz").to_pylist(), bf.column("ms2_mzs").to_pylist(), bf.column("ms2_normalized_intensities").to_pylist(), bf.column("normalized_smiles").to_pylist()):
            p = peak_signature(prec, mz, it)
            if p in wanted:
                dig, scaf = official_digest_and_scaf(smi)
                matches.setdefault(p, {})[dig] = scaf
    truth = {}
    for mid, pins in obs.items():
        st_rank, st_scaf = stock_rank_map[mid]
        sets = [set(matches.get(p, {}).keys()) for p in pins if p in matches]
        dig = next(iter(set.intersection(*sets))) if sets and len(set.intersection(*sets)) == 1 else None
        if dig is None and st_rank > 0:
            dig = blind_riken[mid]["slates"]["stock"][st_rank - 1]
        truth[mid] = (dig if dig is not None else f"UNMATCHED_MISS:{mid}", st_scaf)
    return truth


def bind_mb110_truth():
    df = pd.read_parquet(find_file("external-massbank-202611", "labels.parquet"), columns=["molecule_id", "truth_smiles"])
    return {str(r.molecule_id): official_digest_and_scaf(r.truth_smiles) for r in df.itertuples(index=False)}


compact = find_file("casmi26-e180-not-in-train", "e180_not_in_train.parquet")
truths = {
    "e180121": bind_e180_truth("e180121-v80-source-held", compact),
    "e18096": bind_e180_truth("e18096-v80-source-held", compact),
    "pluskal64": bind_pluskal_truth(),
    "riken80": bind_riken_truth(panels_blind["riken80"]),
    "mb110": bind_mb110_truth(),
}
log("Bound all 5 panel ground truths cleanly")


# 9. Math & Helpers
def smis_to_digs(smis: list[str]) -> list[str]:
    seen, out = set(), []
    for s in smis:
        dg = smi_digest.get(s)
        if dg and dg not in seen:
            seen.add(dg); out.append(dg)
    return out[:25]


def _safe_float(m: dict | None, s: str) -> float:
    if not m:
        return float("nan")
    v = m.get(s)
    if v is None:
        return float("nan")
    fv = float(v)
    return fv if math.isfinite(fv) else float("nan")


def _logsumexp_arr(arr: np.ndarray) -> float:
    m = float(np.max(arr))
    return m if not math.isfinite(m) else (m + float(np.log(np.sum(np.exp(arr - m)))))


def _bounded_tanh2_list(vals: list[float | None]) -> list[float] | None:
    if not vals or any(v is None or not math.isfinite(float(v)) for v in vals):
        return None
    arr = np.asarray([float(v) for v in vals], dtype=np.float64)
    sd = float(arr.std(ddof=0))
    if not math.isfinite(sd) or sd <= 1e-8:
        return None
    z = (arr - float(arr.mean())) / sd
    return [float(2.0 * math.tanh(0.5 * zi)) for zi in z]


def _bounded_tanh2_subset(vals: list[float]) -> list[float]:
    if len(vals) < 2:
        return [0.0 for _ in vals]
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(arr.std(ddof=0))
    if not math.isfinite(sd) or sd <= 1e-8:
        return [0.0 for _ in vals]
    z = (arr - float(arr.mean())) / sd
    return [float(2.0 * math.tanh(0.5 * zi)) for zi in z]


def apply_h1n1_one(smis, neutral, scale=1.0, guarded=True, lib_max=0.0, apex_hit=False):
    top25 = list(smis[:25])
    if len(top25) < 2 or (guarded and (lib_max >= 0.80 or apex_hit)):
        return top25
    rows = [(smi_formula.get(s, ""), *h1n1_priors.get(h1n1_key(s), (0, 0, 0, 0, 0))) for s in top25]
    order = h1n1_shortlist.evidence_order(rows, neutral, "formula_consensus", scale=scale)
    return [top25[i] for i in order]


def apply_sdr_one(smis, pub_map, ours_map, restrict_set, blend=0.15):
    top25 = list(smis[:25])
    common = list(dict.fromkeys(s for s in (restrict_set if restrict_set is not None else top25) if s in pub_map and s in ours_map))
    if len(common) < sdr_disagreement.SDR_MIN_COVERED:
        return top25
    zp = sdr_disagreement.sdr_zscore([pub_map[s] for s in common])
    zo = sdr_disagreement.sdr_zscore([ours_map[s] for s in common])
    smap = {s: float(0.5 * (p + o) - 0.10 * abs(p - o)) for s, p, o in zip(common, zp, zo)}
    return sdr_disagreement.sdr_rerank_candidates(top25, smap, blend=blend, max_shift=3)


def compute_s0_median_sigma_v91(base_slates: dict[str, dict[str, list[str]]], exclude_panel: str | None = None) -> float:
    sigmas = []
    for pname in PANEL_ORDER:
        if pname == exclude_panel:
            continue
        for mid, sl in base_slates[pname].items():
            rmap = v91_scores_real[pname][mid]
            vals = [rmap.get(s) for s in sl[:25]]
            if len(vals) >= 2 and all(v is not None and math.isfinite(float(v)) for v in vals):
                sd = float(np.std(np.asarray(vals, dtype=np.float64), ddof=0))
                if math.isfinite(sd) and sd > 1e-8:
                    sigmas.append(sd)
    return float(np.median(sigmas)) if sigmas else 1.0


def apply_icegl_with_v91_fallback(
    smis: list[str], ice_m: dict, gl_m: dict, v91_map: dict[str, float] | None = None,
    alpha_fb: float = 0.0, s0: float = 1.0, min_covered: int = 2,
) -> list[str]:
    top25 = list(smis[:25])
    if len(top25) < 2:
        return top25
    fms = [smi_formula.get(s, "") for s in top25]
    if ice_m or gl_m:
        order = gl_fuse.rerank_multi(top25, None, [1.0 / (i + 1.0) for i in range(len(top25))], fms, [ice_m or {}, gl_m or {}], [0.5, 0.5], top_n=25, min_covered=int(min_covered))
        cur = [top25[i] for i in order]
    else:
        cur = list(top25)

    if alpha_fb <= 0.0 or not v91_map:
        return cur
    raw_all = [v91_map.get(s) for s in cur]
    if not all(v is not None and math.isfinite(float(v)) for v in raw_all):
        return cur
    arr_all = np.asarray([float(v) for v in raw_all], dtype=np.float64)
    mu, sigma = float(arr_all.mean()), float(arr_all.std(ddof=0))
    scale = max(sigma, float(s0)) if s0 > 0 else sigma
    if not math.isfinite(scale) or scale <= 1e-8:
        return cur
    cur_fms = [smi_formula.get(s, "") for s in cur]
    grps = {}
    for gi, fm in enumerate(cur_fms):
        if fm:
            grps.setdefault(fm, []).append(gi)
    out = list(cur)
    for gidxs in grps.values():
        if len(gidxs) < 2:
            continue
        if any(((ice_m.get(cur[gi]) if ice_m else None) is not None and math.isfinite(float(ice_m[cur[gi]]))) or ((gl_m.get(cur[gi]) if gl_m else None) is not None and math.isfinite(float(gl_m[cur[gi]]))) for gi in gidxs):
            continue
        u_vals = {gi: 0.5 * (1.0 + math.tanh((float(arr_all[gi]) - mu) / (2.0 * scale))) for gi in gidxs}
        u_bar = float(np.mean([u_vals[gi] for gi in gidxs]))
        T_vals = {gi: (1.0 / (gi + 1.0)) + float(alpha_fb) * (u_vals[gi] - u_bar) for gi in gidxs}
        has_r1 = 0 in gidxs
        free_sorted = sorted([gi for gi in gidxs if gi != 0], key=lambda gi: (-T_vals[gi], gi))
        new_order = ([0] + free_sorted) if has_r1 else free_sorted
        for slot, src_idx in zip(gidxs, new_order):
            out[slot] = cur[src_idx]
    return out


# Build pre-xfm base slates for ALL 471 (both D4b & D3c) so we can compute LOPO pooled within-formula SD & kappa cleanly!
base_vtchk_exp355 = {p: {} for p in PANEL_ORDER}
pre_xfm_slates_d4b = {p: {} for p in PANEL_ORDER}
pre_xfm_minus_d4b = {p: {} for p in PANEL_ORDER}
for pname in PANEL_ORDER:
    pd_p = panel_data[pname]
    m_ok = 0
    for mid in sorted(pd_p["stock"].keys()):
        bef = pd_p["before"][mid]
        rec = pd_p["vt_records"].get(mid)
        vt_sl = (vt_merge_aligned(bef, bef, rec, VT_RULE) if (mid in pd_p["vtchk_routed"] and rec is not None) else list(bef)) if pname != "mb110" else list(pd_p["stock"][mid])
        v355 = apply_icegl_with_v91_fallback(vt_sl, pd_p["ice_out"].get(mid, {}), pd_p["gl_out"].get(mid, {}))
        base_vtchk_exp355[pname][mid] = v355
        if smis_to_digs(v355) == panels_blind[pname][mid]["slates"]["vtchk_exp355"]:
            m_ok += 1

        b_rec = panels_blind[pname][mid]
        lib_max = float(b_rec["meta"].get("library_max") or 0.0)
        apex_hit = bool(b_rec["meta"].get("apex_hit"))
        sl = vt_analog_agree.vt_tail_restore_list(vt_sl, bef, cutoff=4, key_fn=lambda s: smi_taut_ik14.get(s) or None)
        pre_xfm_minus_d4b[pname][mid] = list(sl)
        sl = apply_h1n1_one(sl, h1n1_neutral_mass[pname].get(mid), scale=1.0, guarded=True, lib_max=lib_max, apex_hit=apex_hit)
        sl = apply_icegl_with_v91_fallback(sl, pd_p["ice_out"].get(mid, {}), pd_p["gl_out"].get(mid, {}))
        sl = apply_sdr_one(sl, v1_scores_real[pname][mid], v80_scores_real[pname][mid], restrict_set=ev_smiles_by_panel[pname].get(mid, set()), blend=0.15)
        pre_xfm_slates_d4b[pname][mid] = sl[:25]
    log(f"Parity {pname}: vtchk_exp355={m_ok}/{len(pd_p['stock'])}")

s0_by_excl = {p: compute_s0_median_sigma_v91(base_vtchk_exp355, exclude_panel=p) for p in PANEL_ORDER}


def compute_lopo_pooled_sds(exclude_panel: str | None = None) -> tuple[tuple[float, float, float, float], tuple[float, float]]:
    """Compute pooled within-formula SD on LOPO training folds ONLY (`pname != exclude_panel`)."""
    ss = [0.0, 0.0, 0.0, 0.0]
    df = [0, 0, 0, 0]
    phys_ss = [0.0, 0.0]
    phys_df = [0, 0]

    for pname in PANEL_ORDER:
        if pname == exclude_panel:
            continue
        pd_p = panel_data[pname]
        for mid, sl in pre_xfm_slates_d4b[pname].items():
            b_rec = panels_blind[pname][mid]
            if float(b_rec["meta"].get("library_max") or 0.0) >= 0.80 or bool(b_rec["meta"].get("apex_hit")):
                continue
            fms = [smi_formula.get(s, "") for s in sl]
            grps: dict[str, list[int]] = {}
            for i, fm in enumerate(fms):
                if fm:
                    grps.setdefault(fm, []).append(i)
            s_maps = (v1_scores_real[pname][mid], v80_scores_real[pname][mid], v90_scores_real[pname][mid], v91_scores_real[pname][mid])
            ice_m = pd_p["ice_out"].get(mid, {})
            gl_m = pd_p["gl_out"].get(mid, {})
            for idxs in grps.values():
                if len(idxs) < 2:
                    continue
                for mi, sm in enumerate(s_maps):
                    vals = [sm.get(sl[i]) for i in idxs]
                    if all(v is not None and math.isfinite(float(v)) for v in vals):
                        arr = np.asarray([float(v) for v in vals], dtype=np.float64)
                        ss[mi] += float(np.sum((arr - float(arr.mean())) ** 2))
                        df[mi] += len(idxs) - 1
                # Within-group within-coverage-block pooled SD for ICE and GL
                pats = {}
                for i in idxs:
                    s = sl[i]
                    vi, vg = ice_m.get(s), gl_m.get(s)
                    hi = vi is not None and math.isfinite(float(vi))
                    hg = vg is not None and math.isfinite(float(vg))
                    if hi or hg:
                        pats.setdefault((hi, hg), []).append(i)
                for (hi, hg), p_idxs in pats.items():
                    if len(p_idxs) < 2:
                        continue
                    if hi:
                        arr = np.asarray([float(ice_m[sl[i]]) for i in p_idxs], dtype=np.float64)
                        phys_ss[0] += float(np.sum((arr - float(arr.mean())) ** 2))
                        phys_df[0] += len(p_idxs) - 1
                    if hg:
                        arr = np.asarray([float(gl_m[sl[i]]) for i in p_idxs], dtype=np.float64)
                        phys_ss[1] += float(np.sum((arr - float(arr.mean())) ** 2))
                        phys_df[1] += len(p_idxs) - 1
    model_sd = tuple(math.sqrt(s / d) if d > 0 and s > 0 else 1.0 for s, d in zip(ss, df))
    phys_sd = tuple(math.sqrt(s / d) if d > 0 and s > 0 else 1.0 for s, d in zip(phys_ss, phys_df))
    return model_sd, phys_sd


lopo_pooled_sds = {p: compute_lopo_pooled_sds(exclude_panel=p) for p in PANEL_ORDER}
full_pooled_sds = compute_lopo_pooled_sds(exclude_panel=None)
log("Full pooled within-formula SDs (v1, v80, v90, v91):", [round(x, 4) for x in full_pooled_sds[0]], "phys(ice, gl):", [round(x, 4) for x in full_pooled_sds[1]])


# Codex Phase-13 Problem A primitives
def _codex_contrast(x: np.ndarray, sigma: float) -> np.ndarray:
    if len(x) < 2 or not np.isfinite(x).all() or not (0.0 < sigma < float("inf")):
        return np.zeros(len(x), dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return np.zeros(len(x), dtype=np.float64)
    rng = hi - lo
    return 4.0 * math.tanh(rng / (4.0 * sigma)) * ((x - lo) / rng - 0.5)


def apply_codex_phase13_isobayes(
    S0: np.ndarray,
    top25_plus: list[str],
    fms: list[str],
    raw_mat: np.ndarray,   # (n, 4) -> v1, v80, v90, v91
    weights: tuple[float, float, float, float],
    sd_tuple: tuple[float, float, float, float],
    phys_mat: np.ndarray,  # (n, 2) -> ICE, GL
    phys_sd: tuple[float, float],
    logcounts: np.ndarray, # (n, 3) -> lpmid, log1p(lotus), lsid
    d_global: np.ndarray,
    beta: float = 0.80,
    rho_iso: float = 0.0,
    kappa: float = 0.0,
    alpha_glob: float = 0.0,
) -> np.ndarray:
    n = len(S0)
    groups: dict[str, list[int]] = {}
    for i, fm in enumerate(fms):
        groups.setdefault(fm if fm else f"__singleton_{i}", []).append(i)

    out = np.empty(n, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = float(w_arr[w_arr > 0].sum())
    assert w_sum > 0

    for gk, idxs in groups.items():
        g = np.asarray(idxs, dtype=int)
        if len(g) == 1:
            out[g] = S0[g]
            continue
        neural_c = np.zeros(len(g), dtype=np.float64)
        for m_idx in range(4):
            w_m = float(w_arr[m_idx]) / w_sum
            if w_m > 0.0:
                neural_c += w_m * _codex_contrast(raw_mat[g, m_idx], float(sd_tuple[m_idx]))
        if float(alpha_glob) > 0.0:
            neural = (1.0 - float(alpha_glob)) * neural_c + float(alpha_glob) * d_global[g]
        else:
            neural = neural_c

        doc = np.zeros(len(g), dtype=np.float64)
        if float(kappa) != 0.0:
            for c_idx in range(3):
                col = logcounts[g, c_idx]
                ok = np.isfinite(col)
                if ok.any():
                    doc[ok] += np.tanh((col[ok] - float(col[ok].mean())) / 2.0) / 3.0

        a = S0[g] + float(beta) * neural + float(kappa) * doc
        logb = a - _logsumexp_arr(a)
        u = logb.copy()

        if float(rho_iso) != 0.0:
            x = phys_mat[g]
            mask = np.isfinite(x)
            pats = {}
            for row_i in range(len(g)):
                pats.setdefault((bool(mask[row_i, 0]), bool(mask[row_i, 1])), []).append(row_i)
            for (hi, hg), p_rows in pats.items():
                if not (hi or hg) or len(p_rows) < 2:
                    continue
                idx_a = np.asarray(p_rows, dtype=int)
                f_parts = []
                if hi:
                    f_parts.append(_codex_contrast(x[idx_a, 0], float(phys_sd[0])))
                if hg:
                    f_parts.append(_codex_contrast(x[idx_a, 1], float(phys_sd[1])))
                f_phys = np.mean(np.stack(f_parts, axis=0), axis=0)
                h = logb[idx_a] + float(rho_iso) * f_phys
                u[idx_a] = h - _logsumexp_arr(h) + _logsumexp_arr(logb[idx_a])

        lse_g = _logsumexp_arr(S0[g])
        out[g] = lse_g + u
        mass_new = float(np.sum(np.exp(out[g])))
        mass_ref = math.exp(lse_g)
        assert abs(mass_new - mass_ref) <= 1e-8 * max(1.0, mass_ref), (gk, mass_new, mass_ref)
    return out


def apply_unified_v95_iso(
    top25_plus: list[str],
    top25_minus: list[str],
    lib_max: float,
    apex_hit: bool,
    v1_map: dict[str, float] | None,
    v80_map: dict[str, float] | None,
    v90_map: dict[str, float] | None,
    v91_map: dict[str, float] | None,
    ice_m: dict | None,
    gl_m: dict | None,
    sd_tuple: tuple[float, float, float, float],
    phys_sd: tuple[float, float],
    eta: float = 0.0,
    rho: float = 0.0,
    w_leg_up: float = 0.0,
    beta_iso: float = 0.0,
    iso_mode: str = "global",   # "global" | "codex13"
    iso_weights: tuple[float, float, float, float] | None = None,
    rho_iso: float = 0.0,
    kappa: float = 0.0,
    alpha_glob: float = 0.0,
    r1_margin: float = math.log(2.0),
    tau_lib: float = 0.80,
) -> tuple[list[str], dict[str, Any] | None]:
    n = len(top25_plus)
    if n < 2 or lib_max >= tau_lib or apex_hit:
        return list(top25_plus), None

    fms = [smi_formula.get(s, "") for s in top25_plus]
    raw_hp = np.asarray([1.0 / (i + 1.0) for i in range(n)], dtype=np.float64)
    hp = raw_hp / float(raw_hp.sum())
    log_hp = np.log(hp)

    minus_rank = {s: idx + 1 for idx, s in enumerate(top25_minus)}
    raw_hm = np.asarray([1.0 / float(minus_rank.get(s, n + 1)) for s in top25_plus], dtype=np.float64)
    hm = raw_hm / float(raw_hm.sum())

    b1 = _bounded_tanh2_list([v1_map.get(s) if v1_map else None for s in top25_plus])
    b80 = _bounded_tanh2_list([v80_map.get(s) if v80_map else None for s in top25_plus])
    b90 = _bounded_tanh2_list([v90_map.get(s) if v90_map else None for s in top25_plus])
    b91 = _bounded_tanh2_list([v91_map.get(s) if v91_map else None for s in top25_plus])

    d_main = np.zeros(n, dtype=np.float64)
    if b91 is not None and b90 is not None:
        d_main = (1.0 - float(eta)) * np.asarray(b91) + float(eta) * np.asarray(b90)
    elif b91 is not None:
        d_main = np.asarray(b91, dtype=np.float64)
    elif b90 is not None:
        d_main = np.asarray(b90, dtype=np.float64)

    if float(w_leg_up) > 0.0 and b1 is not None and b80 is not None:
        d_leg = 0.5 * np.asarray(b1, dtype=np.float64) + 0.5 * np.asarray(b80, dtype=np.float64)
        d = (1.0 - float(w_leg_up)) * d_main + float(w_leg_up) * d_leg
    else:
        d = d_main

    groups: dict[str, list[int]] = {}
    for i, fm in enumerate(fms):
        groups.setdefault(fm if fm else f"__singleton_{i}", []).append(i)

    D_G, q = {}, np.zeros(n, dtype=np.float64)
    for gkey, idxs in groups.items():
        g_arr = np.asarray(idxs, dtype=int)
        w = hm[g_arr] / float(hm[g_arr].sum())
        log_w = np.log(np.maximum(w, 1e-300))
        dg = _logsumexp_arr(log_w + d[g_arr])
        D_G[gkey] = dg
        qg = np.exp(log_w + d[g_arr] - dg)
        q[g_arr] = qg / float(qg.sum())

    hard_r1_lock = math.isinf(r1_margin)
    m_val = 0.0 if hard_r1_lock else float(r1_margin)
    t = np.empty(n, dtype=np.float64)
    gkey_of = []
    for i, fm in enumerate(fms):
        gk = fm if fm else f"__singleton_{i}"
        gkey_of.append(gk)
        t[i] = float(log_hp[i]) + float(D_G[gk]) + (m_val if i == 0 else 0.0)

    log_PG = {gk: _logsumexp_arr(t[np.asarray(idxs, dtype=int)]) for gk, idxs in groups.items()}
    log_a = np.asarray([log_PG[gkey_of[i]] + math.log(max(float(q[i]), 1e-300)) for i in range(n)], dtype=np.float64)

    L = np.ones(n, dtype=np.float64)
    if (ice_m or gl_m) and float(rho) != 0.0:
        patterns: dict[str, list[int]] = {"ICE_ONLY": [], "GL_ONLY": [], "BOTH": [], "NEITHER": []}
        ice_vals, gl_vals = {}, {}
        for i, s in enumerate(top25_plus):
            vi = ice_m.get(s) if ice_m else None
            vg = gl_m.get(s) if gl_m else None
            hi = vi is not None and math.isfinite(float(vi))
            hg = vg is not None and math.isfinite(float(vg))
            if hi: ice_vals[i] = float(vi)
            if hg: gl_vals[i] = float(vg)
            if hi and hg: patterns["BOTH"].append(i)
            elif hi: patterns["ICE_ONLY"].append(i)
            elif hg: patterns["GL_ONLY"].append(i)
            else: patterns["NEITHER"].append(i)

        for pat_name in ("ICE_ONLY", "GL_ONLY", "BOTH"):
            idxs = patterns[pat_name]
            if len(idxs) < 2:
                continue
            if pat_name == "ICE_ONLY":
                f_vec = np.asarray(_bounded_tanh2_subset([ice_vals[i] for i in idxs]), dtype=np.float64)
            elif pat_name == "GL_ONLY":
                f_vec = np.asarray(_bounded_tanh2_subset([gl_vals[i] for i in idxs]), dtype=np.float64)
            else:
                bi = np.asarray(_bounded_tanh2_subset([ice_vals[i] for i in idxs]), dtype=np.float64)
                bg = np.asarray(_bounded_tanh2_subset([gl_vals[i] for i in idxs]), dtype=np.float64)
                f_vec = 0.5 * (bi + bg)
            la_sub = log_a[np.asarray(idxs, dtype=int)]
            log_norm = _logsumexp_arr(la_sub + float(rho) * f_vec) - _logsumexp_arr(la_sub)
            for pos_k, cand_i in enumerate(idxs):
                L[cand_i] = math.exp(float(rho) * float(f_vec[pos_k]) - log_norm)

    log_FG = {}
    sum_PG = sum(math.exp(v) for v in log_PG.values())
    sum_PG_FG = 0.0
    for gk, idxs in groups.items():
        fg = sum(float(q[k]) * float(L[k]) for k in idxs)
        log_FG[gk] = math.log(max(fg, 1e-300))
        sum_PG_FG += math.exp(log_PG[gk]) * fg
    assert abs(sum_PG_FG - sum_PG) <= 1e-6 * max(1.0, sum_PG)

    S0 = np.asarray([float(t[i]) + float(log_FG[gkey_of[i]]) for i in range(n)], dtype=np.float64)

    if iso_mode == "codex13":
        def _vec(m):
            return [_safe_float(m, s) for s in top25_plus]
        raw_mat = np.column_stack([_vec(v1_map), _vec(v80_map), _vec(v90_map), _vec(v91_map)])
        phys_mat = np.column_stack([_vec(ice_m), _vec(gl_m)])
        logcounts = np.asarray([h1n1_logcounts(s) for s in top25_plus], dtype=np.float64)
        w_iso = iso_weights or (0.0, 0.0, float(eta), 1.0 - float(eta))
        S = apply_codex_phase13_isobayes(
            S0, top25_plus, fms, raw_mat, w_iso, sd_tuple, phys_mat, phys_sd, logcounts, d,
            beta=float(beta_iso), rho_iso=float(rho_iso), kappa=float(kappa), alpha_glob=float(alpha_glob),
        )
    else:
        if float(beta_iso) == 0.0:
            S = S0
        else:
            S = np.empty(n, dtype=np.float64)
            for gk, idxs in groups.items():
                g_arr = np.asarray(idxs, dtype=int)
                u_g = (t[g_arr] - float(log_PG[gk])) + float(beta_iso) * d[g_arr]
                log_r = u_g - _logsumexp_arr(u_g)
                S[g_arr] = float(log_PG[gk]) + float(log_FG[gk]) + log_r
                grp_mass_new = float(np.sum(np.exp(S[g_arr])))
                grp_mass_ref = math.exp(float(log_PG[gk]) + float(log_FG[gk]))
                assert abs(grp_mass_new - grp_mass_ref) <= 1e-9 * max(1.0, grp_mass_ref)
            assert abs(float(np.sum(np.exp(S))) - sum_PG) <= 1e-6 * max(1.0, sum_PG)

    if hard_r1_lock:
        order = [0] + sorted(range(1, n), key=lambda i: (-float(S[i]), i))
    else:
        order = sorted(range(n), key=lambda i: (-float(S[i]), i))
    return [top25_plus[i] for i in order], {"S": S, "order": order}


# Codex Phase-13 Problem B (`CondDP` + Flat controlled comparison + multi-scorer)
def apply_deep_pool_v95(
    top25_cur: list[str],
    S_cur: np.ndarray | None,
    lib_max: float,
    apex_hit: bool,
    deep_entry: dict | None,
    s_maps: tuple[dict[str, float] | None, dict[str, float] | None, dict[str, float] | None, dict[str, float] | None],
    dp_weights: tuple[float, float, float, float],
    dp_mode: str = "flat",      # "flat" | "cond"
    tau_new: float = 1.5,
    eta_same: float = 1.0,
    r1_margin: float = math.log(2.0),
    r1_lock_deep: bool = False,
    wrong: bool = False,
    t_dig: str | None = None,
) -> tuple[list[str], dict[str, int]]:
    diag = dict(ins=0, same_ins=0, novel_ins=0, same_rescued=0, novel_rescued=0, evicted_true=0)
    if not deep_entry or lib_max >= 0.80 or apex_hit or S_cur is None:
        return list(top25_cur[:25]), diag
    cur = list(top25_cur[:25])
    K = len(cur)
    if K == 0 or len(S_cur) != K:
        return cur, diag

    # Deduplicate union using official digest (aligning internal K first, then deep 26..50)
    seen_digs = {smi_digest.get(s) for s in cur if smi_digest.get(s)}
    deep_smis = []
    deep_v90 = {}
    for c in deep_entry["cands"]:
        if c[1] is not None or c[2] is None or not (26 <= int(c[2]) <= 50):
            continue
        sc_s = str(c[0])
        dg = smi_digest.get(sc_s)
        if not dg or dg in seen_digs:
            continue
        seen_digs.add(dg)
        deep_smis.append(sc_s)
        deep_v90[sc_s] = c[5] if wrong else c[4]
    if not deep_smis:
        return cur, diag

    union_smis = cur + deep_smis
    v90_deep_col = [_safe_float(s_maps[2], s) for s in cur] + [
        float(deep_v90[s]) if (deep_v90.get(s) is not None and math.isfinite(float(deep_v90[s]))) else float("nan")
        for s in deep_smis
    ]
    raw = np.column_stack([
        [_safe_float(s_maps[0], s) for s in union_smis],
        [_safe_float(s_maps[1], s) for s in union_smis],
        v90_deep_col,
        [_safe_float(s_maps[3], s) for s in union_smis],
    ])
    w = np.asarray(dp_weights, dtype=np.float64)
    active = w > 0
    X = raw[:, active]
    w_act = w[active]
    if not np.isfinite(X[:K]).all():
        return cur, diag

    mu = X[:K].mean(axis=0)
    sd = X[:K].std(axis=0)
    valid = np.isfinite(X).all(axis=1)
    use = sd > 1e-8
    if not use.any():
        return cur, diag

    d = np.zeros(len(X), dtype=np.float64)
    w_norm = w_act[use] / float(w_act[use].sum())
    d[valid] = (2.0 * np.tanh((X[valid][:, use] - mu[use]) / (2.0 * sd[use]))) @ w_norm

    u = S_cur - _logsumexp_arr(S_cur)
    z = np.full(len(X), -float("inf"), dtype=np.float64)
    z[:K] = u

    if dp_mode == "flat":
        u_mean = float(u.mean())
        d_mean = float(d[:K].mean())
        for yi in range(K, len(X)):
            if valid[yi]:
                z[yi] = u_mean + d[yi] - d_mean - float(tau_new)
    elif dp_mode == "cond":
        fms = [smi_formula.get(s, "") for s in union_smis]
        bins: dict[Any, list[int]] = {}
        for idx_u, fm in enumerate(fms):
            bins.setdefault(fm if fm else (None, idx_u), []).append(idx_u)
        u_mean = float(u.mean())
        d_mean = float(d[:K].mean())
        for g_list in bins.values():
            g_arr = np.asarray(g_list, dtype=int)
            ii = g_arr[g_arr < K]
            yy = g_arr[(g_arr >= K) & valid[g_arr]]
            if not len(yy):
                continue
            if len(ii):
                b = d[yy] - _logsumexp_arr(d[ii]) - float(eta_same)
                h = _logsumexp_arr(np.r_[0.0, b])
                z[ii] = u[ii] - h
                z[yy] = _logsumexp_arr(u[ii]) + b - h
            else:
                z[yy] = u_mean + d[yy] - d_mean - float(tau_new)
    else:
        raise ValueError(dp_mode)

    logp = z - _logsumexp_arr(z)
    p = np.exp(logp)
    assert abs(float(p[np.isfinite(p)].sum()) - 1.0) <= 1e-8

    work = list(range(K))
    v = 1.0 / np.arange(1, K + 1, dtype=np.float64)
    dv = v - np.r_[v[1:], 0.0]
    deep_order = K + np.argsort(-logp[K:], kind="stable")

    cur_fms = {smi_formula.get(s, "") for s in cur if smi_formula.get(s, "")}
    had_true_before = t_dig is not None and t_dig in {smi_digest.get(s) for s in cur}

    for y_idx in deep_order:
        y_i = int(y_idx)
        if not math.isfinite(float(logp[y_i])):
            continue
        p_work = p[np.asarray(work, dtype=int)]
        delta = np.cumsum(((float(p[y_i]) - p_work) * dv)[::-1])[::-1]
        if r1_lock_deep or (float(logp[y_i]) - float(logp[work[0]]) <= float(r1_margin)):
            delta[0] = -float("inf")
        k = int(np.argmax(delta))
        if delta[k] > 0.0:
            work.insert(k, y_i)
            evicted = work.pop()
            diag["ins"] += 1
            y_fm = smi_formula.get(union_smis[y_i], "")
            is_same = bool(y_fm and y_fm in cur_fms)
            if is_same:
                diag["same_ins"] += 1
            else:
                diag["novel_ins"] += 1
            if t_dig is not None and smi_digest.get(union_smis[y_i]) == t_dig and k < 25:
                if is_same:
                    diag["same_rescued"] += 1
                else:
                    diag["novel_rescued"] += 1
            if t_dig is not None and evicted < K and smi_digest.get(union_smis[evicted]) == t_dig:
                diag["evicted_true"] += 1

    out_smis = [union_smis[i] for i in work[:25]]
    if had_true_before and t_dig not in {smi_digest.get(s) for s in out_smis}:
        # Ensure evicted_true tracks final Top-25 loss cleanly
        diag["evicted_true"] = max(diag["evicted_true"], 1)
    return out_smis, diag


# LOPO empirical Bayes estimator for kappa on multi-isomer true-formula groups in training panels
def estimate_eb_kappa(exclude_panel: str | None, weights: tuple[float, float, float, float], beta: float = 0.80, rho: float = 1.50, eta: float = 0.25) -> float:
    sd_tup, phys_sd = lopo_pooled_sds[exclude_panel] if exclude_panel in lopo_pooled_sds else full_pooled_sds
    cand_kappas = (0.0, 0.5, 1.0)
    totals = {k: 0.0 for k in cand_kappas}
    for pname in PANEL_ORDER:
        if pname == exclude_panel:
            continue
        pd_p = panel_data[pname]
        for mid in sorted(pd_p["stock"].keys()):
            b_rec = panels_blind[pname][mid]
            lib_max = float(b_rec["meta"].get("library_max") or 0.0)
            apex_hit = bool(b_rec["meta"].get("apex_hit"))
            if lib_max >= 0.80 or apex_hit:
                continue
            sl_p = pre_xfm_slates_d4b[pname][mid]
            sl_m = pre_xfm_minus_d4b[pname][mid]
            t_dig, _ = truths[pname][mid]
            t_idx = next((i for i, s in enumerate(sl_p) if smi_digest.get(s) == t_dig), None)
            if t_idx is None:
                continue
            fms = [smi_formula.get(s, "") for s in sl_p]
            t_fm = fms[t_idx]
            if not t_fm:
                continue
            g_idxs = [i for i, f in enumerate(fms) if f == t_fm]
            if len(g_idxs) < 2:
                continue
            _, xinfo = apply_unified_v95_iso(
                sl_p, sl_m, lib_max, apex_hit,
                v1_scores_real[pname][mid], v80_scores_real[pname][mid],
                v90_scores_real[pname][mid], v91_scores_real[pname][mid],
                pd_p["ice_out"].get(mid, {}), pd_p["gl_out"].get(mid, {}),
                sd_tup, phys_sd, eta=eta, rho=rho, beta_iso=beta,
                iso_mode="codex13", iso_weights=weights, kappa=0.0,
            )
            if xinfo is None:
                continue
            S_base = xinfo["S"]
            lc = np.asarray([h1n1_logcounts(sl_p[i]) for i in g_idxs], dtype=np.float64)
            doc = np.zeros(len(g_idxs), dtype=np.float64)
            for ci in range(3):
                col = lc[:, ci]
                ok = np.isfinite(col)
                if ok.any():
                    doc[ok] += np.tanh((col[ok] - float(col[ok].mean())) / 2.0) / 3.0
            t_pos = g_idxs.index(t_idx)
            s_g = S_base[np.asarray(g_idxs, dtype=int)]
            for k in cand_kappas:
                a = s_g + k * doc
                totals[k] += float(a[t_pos] - _logsumexp_arr(a))
    return min(cand_kappas, key=lambda k: (-totals[k], k))


lopo_eb_kappa = {
    "D3c": {p: estimate_eb_kappa(p, (0.25, 0.25, 0.125, 0.375), beta=0.80, rho=1.50, eta=0.25) for p in PANEL_ORDER},
    "D4b": {p: estimate_eb_kappa(p, (0.25, 0.25, 0.50, 0.0), beta=0.80, rho=1.50, eta=1.00) for p in PANEL_ORDER},
}
log("LOPO EB kappa estimates:", lopo_eb_kappa)


# 10. Eval Engine
def rr25(digs: list[str], t_dig: str) -> tuple[int, float]:
    if t_dig in digs[:25]:
        r = digs[:25].index(t_dig) + 1
        return r, 1.0 / r
    return 0, 0.0


def build_eval_rows(slates_by_panel: dict[str, dict[str, list[str]]], panels: tuple[str, ...]) -> list[tuple]:
    rows = []
    for pname in panels:
        for mid in sorted(panel_data[pname]["stock"].keys()):
            t_dig, scaf = truths[pname][mid]
            digs = smis_to_digs(slates_by_panel[pname][mid])
            r, m = rr25(digs, t_dig)
            rows.append((f"{pname}:{mid}", f"{pname}:{scaf}", r, m, int(r == 1), int(0 < r <= 5), int(0 < r <= 25)))
    return rows


def summarize_vs_base(rows: list[tuple], base_rows: list[tuple], n_boot: int = 4000, seed: int = 20261203) -> dict:
    n = len(rows)
    out = dict(
        n=n,
        mrr25=round(float(np.mean([r[3] for r in rows])), 6) if n else 0.0,
        top1=int(sum(r[4] for r in rows)),
        top5=int(sum(r[5] for r in rows)),
        recall25=int(sum(r[6] for r in rows)),
    )
    diffs_by_scaf = {}
    t1_fixed = t1_broken = 0
    for a, b in zip(rows, base_rows):
        diffs_by_scaf.setdefault(a[1], []).append(a[3] - b[3])
        if b[4] == 0 and a[4] == 1: t1_fixed += 1
        elif b[4] == 1 and a[4] == 0: t1_broken += 1
    keys = sorted(diffs_by_scaf.keys())
    if not keys or n == 0:
        out["vs_base"] = dict(delta_mrr25=0.0, ci95=[0.0, 0.0], delta_top1=0, t1_fixed=0, t1_broken=0, improved=0, worsened=0)
        return out
    sums = np.array([sum(diffs_by_scaf[k]) for k in keys], dtype=np.float64)
    cnts = np.array([len(diffs_by_scaf[k]) for k in keys], dtype=np.float64)
    delta = float(sums.sum() / cnts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    out["vs_base"] = dict(
        delta_mrr25=round(delta, 6), ci95=[round(float(lo), 6), round(float(hi), 6)],
        delta_top1=int(t1_fixed - t1_broken), t1_fixed=int(t1_fixed), t1_broken=int(t1_broken),
        improved=int(sum((a[3] - b[3]) > 1e-12 for a, b in zip(rows, base_rows))),
        worsened=int(sum((a[3] - b[3]) < -1e-12 for a, b in zip(rows, base_rows))),
    )
    return out


def run_v95_cfg(
    tail4: bool = True,
    h1n1_scale: float = 1.0,
    alpha_fb: float = 0.0,
    sdr_b15: bool = True,
    xfm_enabled: bool = True,
    eta: float = 0.25,
    rho: float = 1.50,
    w_leg_up: float = 0.0,
    beta_iso: float = 0.0,
    iso_mode: str = "global",
    iso_weights: tuple[float, float, float, float] | None = None,
    rho_iso: float = 0.0,
    kappa: float | str = 0.0,
    kappa_track: str = "D3c",
    alpha_glob: float = 0.0,
    dp_mode: str | None = None,     # None | "flat" | "cond"
    dp_weights: tuple[float, float, float, float] | None = None,
    tau_new: float = 1.5,
    eta_same: float = 1.0,
    r1_lock_deep: bool = False,
    wrong: bool = False,
) -> tuple[dict[str, dict[str, list[str]]], dict]:
    out = {p: {} for p in PANEL_ORDER}
    diag = Counter()
    for pname in PANEL_ORDER:
        pd_p = panel_data[pname]
        mids = sorted(pd_p["stock"].keys())
        s0_p = s0_by_excl[pname]
        sd_tup, phys_sd = lopo_pooled_sds[pname]
        kap_val = float(lopo_eb_kappa[kappa_track][pname]) if kappa == "eb_lopo" else float(kappa)

        for idx_m, mid in enumerate(mids):
            w_mid = mids[(idx_m + 1) % len(mids)]
            b_rec = panels_blind[pname][mid]
            lib_max = float(b_rec["meta"].get("library_max") or 0.0)
            apex_hit = bool(b_rec["meta"].get("apex_hit"))
            orig_bef = pd_p["before"][mid]
            sl = list(orig_bef)
            rec = pd_p["vt_records"].get(mid)
            if pname != "mb110":
                if mid in pd_p["vtchk_routed"] and rec is not None:
                    sl = vt_merge_aligned(sl, orig_bef, rec, VT_RULE)
            else:
                sl = list(pd_p["stock"][mid])
            if tail4:
                sl = vt_analog_agree.vt_tail_restore_list(sl, orig_bef, cutoff=4, key_fn=lambda s: smi_taut_ik14.get(s) or None)
            pre_29b_sl = list(sl)
            if h1n1_scale > 0.0:
                nm_use = h1n1_neutral_mass[pname].get(w_mid if wrong else mid)
                sl = apply_h1n1_one(sl, nm_use, scale=h1n1_scale, guarded=True, lib_max=lib_max, apex_hit=apex_hit)

            q_id = w_mid if wrong else mid
            ice_use = pd_p["ice_out"].get(q_id, {})
            gl_use = pd_p["gl_out"].get(q_id, {})
            v1_use = v1_scores_wrong[pname][mid] if wrong else v1_scores_real[pname][mid]
            v80_use = v80_scores_wrong[pname][mid] if wrong else v80_scores_real[pname][mid]
            v90_use = v90_scores_wrong[pname][mid] if wrong else v90_scores_real[pname][mid]
            v91_use = v91_scores_wrong[pname][mid] if wrong else v91_scores_real[pname][mid]

            sl = apply_icegl_with_v91_fallback(sl, ice_use, gl_use, v91_map=v91_use, alpha_fb=alpha_fb, s0=s0_p)
            if sdr_b15:
                sl = apply_sdr_one(sl, v1_use, v80_use, restrict_set=ev_smiles_by_panel[pname].get(mid, set()), blend=0.15)

            S_out = None
            if xfm_enabled:
                sl, xinfo = apply_unified_v95_iso(
                    sl, pre_29b_sl, lib_max=lib_max, apex_hit=apex_hit,
                    v1_map=v1_use, v80_map=v80_use, v90_map=v90_use, v91_map=v91_use,
                    ice_m=ice_use, gl_m=gl_use, sd_tuple=sd_tup, phys_sd=phys_sd,
                    eta=eta, rho=rho, w_leg_up=w_leg_up, beta_iso=beta_iso,
                    iso_mode=iso_mode, iso_weights=iso_weights, rho_iso=rho_iso,
                    kappa=kap_val, alpha_glob=alpha_glob,
                )
                if xinfo is not None:
                    S_out = xinfo["S"][np.asarray(xinfo["order"], dtype=int)]

            if dp_mode is not None:
                d_ent = deep_r1.get(pname, {}).get(mid)
                t_dig = truths[pname][mid][0]
                sl, d_diag = apply_deep_pool_v95(
                    sl, S_out, lib_max, apex_hit, d_ent,
                    s_maps=(v1_use, v80_use, v90_use, v91_use),
                    dp_weights=dp_weights or (0.0, 0.0, 1.0, 0.0),
                    dp_mode=dp_mode, tau_new=float(tau_new), eta_same=float(eta_same),
                    r1_lock_deep=r1_lock_deep, wrong=wrong, t_dig=t_dig,
                )
                for dk, dv in d_diag.items():
                    diag[dk] += dv
                if d_diag["ins"] > 0:
                    diag["deep_mols"] += 1
            out[pname][mid] = sl[:25]
    return out, dict(diag)


# Build Experiment Matrix
W_D3C_MAIN = (0.0, 0.0, 0.25, 0.75)
W_D4B_MAIN = (0.0, 0.0, 1.0, 0.0)
W_D3C_4S = (0.25, 0.25, 0.125, 0.375)
W_D4B_3S = (0.25, 0.25, 0.50, 0.0)

EXPS: dict[str, dict] = {
    # 0. Mandatory v94 parity anchors
    "00_bedrock_exp355": dict(tail4=False, h1n1_scale=0.0, alpha_fb=0.0, sdr_b15=False, xfm_enabled=False),
    "A1b_drop_nlc_v91": dict(tail4=True, h1n1_scale=0.0, alpha_fb=0.0, sdr_b15=True, eta=0.0, rho=0.0),
    "M_D4b_v90_rho100": dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.00),
    "M_D3c_v91_eta025_rho100": dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.00),
    "B_D4b_rho150_b080": dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.50, beta_iso=0.80),
    "B_D3c_rho150_b100": dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, beta_iso=1.00),
    "DP_D3c_r150_b100_t15": dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, beta_iso=1.00, dp_mode="flat", dp_weights=W_D4B_MAIN, tau_new=1.5),
}

# Family 1: 4-Scorer upstream cross-formula Bayes (w_leg in {0.15, 0.25, 0.35})
for wl, wtag in [(0.15, "w15"), (0.25, "w25"), (0.35, "w35")]:
    EXPS[f"F1_D4b_leg_{wtag}"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.50, w_leg_up=wl, beta_iso=0.80)
    EXPS[f"F1_D3c_leg_{wtag}"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, w_leg_up=wl, beta_iso=1.00)

# Family 2: Codex Phase-13 IsoBayes (contrast, 3S/4S weights, EB kappa, within-block phys rho_iso)
for track, eta_v, fb_v, w2, w4, b_def in [
    ("D4b", 1.00, 0.00, W_D4B_MAIN, W_D4B_3S, 0.80),
    ("D3c", 0.25, 0.05, W_D3C_MAIN, W_D3C_4S, 0.80),
]:
    base_kw = dict(tail4=True, h1n1_scale=1.0, alpha_fb=fb_v, sdr_b15=True, eta=eta_v, rho=1.50, iso_mode="codex13", kappa_track=track)
    # 2a) Contrast only, original scorer weights vs 4-scorer weights
    for bv, btag in [(0.80, "b080"), (1.00, "b100")]:
        EXPS[f"I_{track}_c2_{btag}"] = dict(**base_kw, beta_iso=bv, iso_weights=w2)
        EXPS[f"I_{track}_c4_{btag}"] = dict(**base_kw, beta_iso=bv, iso_weights=w4)
    # 2b) Hybrid global+contrast (0.5/0.5) at b=0.80 / 1.00
    EXPS[f"I_{track}_hyb4_{'b080'}"] = dict(**base_kw, beta_iso=0.80, iso_weights=w4, alpha_glob=0.50)
    EXPS[f"I_{track}_hyb4_{'b100'}"] = dict(**base_kw, beta_iso=1.00, iso_weights=w4, alpha_glob=0.50)
    # 2c) Continuous literature/DB prior kappa in {0.5, 1.0, eb_lopo} at b=0.80 (both c2 and c4)
    for kv, ktag in [(0.5, "k05"), (1.0, "k10"), ("eb_lopo", "keb")]:
        EXPS[f"I_{track}_c4_b080_{ktag}"] = dict(**base_kw, beta_iso=0.80, iso_weights=w4, kappa=kv)
    # 2d) Within-formula physical agreement rho_iso in {0.5, 1.0}
    for rv, rtag in [(0.50, "ri05"), (1.00, "ri10")]:
        EXPS[f"I_{track}_c4_b080_{rtag}"] = dict(**base_kw, beta_iso=0.80, iso_weights=w4, rho_iso=rv)
        EXPS[f"I_{track}_c4_b080_keb_{rtag}"] = dict(**base_kw, beta_iso=0.80, iso_weights=w4, kappa="eb_lopo", rho_iso=rv)
    # 2e) Strict WRONG control
    EXPS[f"I_{track}_c4_b080_keb_ri05_WRONG"] = dict(**base_kw, beta_iso=0.80, iso_weights=w4, kappa="eb_lopo", rho_iso=0.50, wrong=True)

# Family 3: Codex Phase-13 CondDP vs Flat DP (controlled same-scorer + multi-scorer)
for track, eta_v, fb_v, b_best, w_dp_main, w_dp_4s in [
    ("D4b", 1.00, 0.00, 0.80, W_D4B_MAIN, W_D4B_3S),
    ("D3c", 0.25, 0.05, 1.00, W_D3C_MAIN, W_D3C_4S),
]:
    kw_b = dict(tail4=True, h1n1_scale=1.0, alpha_fb=fb_v, sdr_b15=True, eta=eta_v, rho=1.50, beta_iso=b_best)
    # Flat vs CondDP on SAME v90 scorer, tau_new=1.5
    EXPS[f"DP_{track}_flat_v90_t15"] = dict(**kw_b, dp_mode="flat", dp_weights=W_D4B_MAIN, tau_new=1.5)
    for es, etag in [(0.5, "e05"), (1.0, "e10"), (1.5, "e15")]:
        EXPS[f"DP_{track}_cond_v90_{etag}_t15"] = dict(**kw_b, dp_mode="cond", dp_weights=W_D4B_MAIN, eta_same=es, tau_new=1.5)
    # Now upgrade deep scorer to D3c main (`0.75*v91+0.25*v90`) or 3S/4S ensemble on CondDP & Flat!
    if track == "D3c":
        EXPS["DP_D3c_flat_v91mix_t15"] = dict(**kw_b, dp_mode="flat", dp_weights=w_dp_main, tau_new=1.5)
        for es, etag in [(0.5, "e05"), (1.0, "e10"), (1.5, "e15")]:
            EXPS[f"DP_D3c_cond_v91mix_{etag}_t15"] = dict(**kw_b, dp_mode="cond", dp_weights=w_dp_main, eta_same=es, tau_new=1.5)
        EXPS["DP_D3c_cond_4s_e10_t15"] = dict(**kw_b, dp_mode="cond", dp_weights=w_dp_4s, eta_same=1.0, tau_new=1.5)
        EXPS["DP_D3c_cond_v91mix_e10_t15_WRONG"] = dict(**kw_b, dp_mode="cond", dp_weights=w_dp_main, eta_same=1.0, tau_new=1.5, wrong=True)
    else:
        EXPS["DP_D4b_cond_3s_e10_t15"] = dict(**kw_b, dp_mode="cond", dp_weights=w_dp_4s, eta_same=1.0, tau_new=1.5)
        EXPS["DP_D4b_cond_v90_e10_t15_WRONG"] = dict(**kw_b, dp_mode="cond", dp_weights=W_D4B_MAIN, eta_same=1.0, tau_new=1.5, wrong=True)

# Family 4: Joint IsoBayes + CondDP stacks on both tracks
for track, eta_v, fb_v, w4, w_dp in [
    ("D4b", 1.00, 0.00, W_D4B_3S, W_D4B_3S),
    ("D3c", 0.25, 0.05, W_D3C_4S, W_D3C_MAIN),
]:
    kw_j = dict(tail4=True, h1n1_scale=1.0, alpha_fb=fb_v, sdr_b15=True, eta=eta_v, rho=1.50, iso_mode="codex13", iso_weights=w4, beta_iso=0.80, kappa_track=track)
    EXPS[f"J_{track}_c4_cond_e10_t15"] = dict(**kw_j, kappa="eb_lopo", rho_iso=0.50, dp_mode="cond", dp_weights=w_dp, eta_same=1.0, tau_new=1.5)
    EXPS[f"J_{track}_hyb4_cond_e10_t15"] = dict(**kw_j, alpha_glob=0.50, kappa="eb_lopo", rho_iso=0.50, dp_mode="cond", dp_weights=w_dp, eta_same=1.0, tau_new=1.5)
    EXPS[f"J_{track}_c4_cond_e10_t15_WRONG"] = dict(**kw_j, kappa="eb_lopo", rho_iso=0.50, dp_mode="cond", dp_weights=w_dp, eta_same=1.0, tau_new=1.5, wrong=True)

# Family 4b: High-rho_iso {1.0, 1.5} x {c2, global(alpha_glob=1.0)} + Joint CondDP on D4b & D3c
EXPS["I_D4b_c2_b080_ri10"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.00, sdr_b15=True, eta=1.00, rho=1.50, iso_mode="codex13", iso_weights=W_D4B_MAIN, beta_iso=0.80, rho_iso=1.00)
EXPS["I_D4b_c2_b080_ri15"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.00, sdr_b15=True, eta=1.00, rho=1.50, iso_mode="codex13", iso_weights=W_D4B_MAIN, beta_iso=0.80, rho_iso=1.50)
EXPS["I_D3c_c2_b100_ri10"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, iso_mode="codex13", iso_weights=W_D3C_MAIN, beta_iso=1.00, rho_iso=1.00)
EXPS["I_D3c_c2_b100_ri15"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, iso_mode="codex13", iso_weights=W_D3C_MAIN, beta_iso=1.00, rho_iso=1.50)
EXPS["I_D4b_g_b080_ri10"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.00, sdr_b15=True, eta=1.00, rho=1.50, iso_mode="codex13", iso_weights=W_D4B_MAIN, beta_iso=0.80, alpha_glob=1.00, rho_iso=1.00)
EXPS["I_D3c_g_b100_ri10"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, iso_mode="codex13", iso_weights=W_D3C_MAIN, beta_iso=1.00, alpha_glob=1.00, rho_iso=1.00)
EXPS["I_D3c_g_b100_ri15"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, iso_mode="codex13", iso_weights=W_D3C_MAIN, beta_iso=1.00, alpha_glob=1.00, rho_iso=1.50)
EXPS["J_D3c_c4_b080_ri10_cond"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, iso_mode="codex13", iso_weights=W_D3C_4S, beta_iso=0.80, rho_iso=1.00, dp_mode="cond", dp_weights=W_D3C_MAIN, eta_same=1.0, tau_new=1.5)
EXPS["J_D3c_g_b100_ri10_cond"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, iso_mode="codex13", iso_weights=W_D3C_MAIN, beta_iso=1.00, alpha_glob=1.00, rho_iso=1.00, dp_mode="cond", dp_weights=W_D3C_MAIN, eta_same=1.0, tau_new=1.5)
EXPS["J_D4b_c4_b080_ri10_cond"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.00, sdr_b15=True, eta=1.00, rho=1.50, iso_mode="codex13", iso_weights=W_D4B_3S, beta_iso=0.80, rho_iso=1.00, dp_mode="cond", dp_weights=W_D4B_3S, eta_same=1.0, tau_new=1.5)

# Family 5: no-H1N1 (`h1n1_scale=0.0`) LB-Aligned Track on D3c_noH & C1e_noH
for track, eta_v, fb_v, w2, w4 in [
    ("D3c", 0.25, 0.05, W_D3C_MAIN, W_D3C_4S),
    ("C1e", 1.00, 0.00, W_D4B_MAIN, W_D4B_3S),
]:
    kw_noh = dict(tail4=True, h1n1_scale=0.0, alpha_fb=fb_v, sdr_b15=True, eta=eta_v, rho=1.50)
    # 5a) Global beta_iso sweep
    for bv, btag in [(0.80, "b080"), (1.00, "b100"), (1.25, "b125"), (1.50, "b150")]:
        EXPS[f"N_{track}_noH_{btag}"] = dict(**kw_noh, beta_iso=bv)
    # 5b) Codex Phase-13 IsoBayes (kappa=0.0, no H1N1 prior)
    kw_noh_i = dict(**kw_noh, iso_mode="codex13", kappa=0.0)
    for bv, btag in [(0.80, "b080"), (1.00, "b100")]:
        EXPS[f"N_{track}_noH_c2_{btag}"] = dict(**kw_noh_i, beta_iso=bv, iso_weights=w2)
        EXPS[f"N_{track}_noH_c4_{btag}"] = dict(**kw_noh_i, beta_iso=bv, iso_weights=w4)
    EXPS[f"N_{track}_noH_hyb4_b100"] = dict(**kw_noh_i, beta_iso=1.00, iso_weights=w4, alpha_glob=0.50)
    EXPS[f"N_{track}_noH_hyb4_b125"] = dict(**kw_noh_i, beta_iso=1.25, iso_weights=w4, alpha_glob=0.50)
    EXPS[f"N_{track}_noH_c4_b080_ri05"] = dict(**kw_noh_i, beta_iso=0.80, iso_weights=w4, rho_iso=0.50)
    EXPS[f"N_{track}_noH_c4_b080_ri10"] = dict(**kw_noh_i, beta_iso=0.80, iso_weights=w4, rho_iso=1.00)
    EXPS[f"N_{track}_noH_g_b100_ri10"] = dict(**kw_noh_i, beta_iso=1.00, iso_weights=w2, alpha_glob=1.00, rho_iso=1.00)
    EXPS[f"N_{track}_noH_g_b150_ri10"] = dict(**kw_noh_i, beta_iso=1.50, iso_weights=w2, alpha_glob=1.00, rho_iso=1.00)
    if track == "D3c":
        EXPS["N_D3c_noH_c4_b100_ri05"] = dict(**kw_noh_i, beta_iso=1.00, iso_weights=w4, rho_iso=0.50)
        EXPS["N_D3c_noH_c2_b100_ri10"] = dict(**kw_noh_i, beta_iso=1.00, iso_weights=w2, rho_iso=1.00)
        EXPS["N_D3c_noH_c2_b100_ri15"] = dict(**kw_noh_i, beta_iso=1.00, iso_weights=w2, rho_iso=1.50)
        EXPS["N_D3c_noH_hyb4_b100_ri10"] = dict(**kw_noh_i, beta_iso=1.00, iso_weights=w4, alpha_glob=0.50, rho_iso=1.00)
        EXPS["N_D3c_noH_g_b100_ri15"] = dict(**kw_noh_i, beta_iso=1.00, iso_weights=w2, alpha_glob=1.00, rho_iso=1.50)
        EXPS["N_D3c_noH_g_b125_ri10"] = dict(**kw_noh_i, beta_iso=1.25, iso_weights=w2, alpha_glob=1.00, rho_iso=1.00)
        EXPS["N_D3c_noH_g_b100_ri10_WRONG"] = dict(**kw_noh_i, beta_iso=1.00, iso_weights=w2, alpha_glob=1.00, rho_iso=1.00, wrong=True)
    else:
        EXPS["N_C1e_noH_c2_b080_ri10"] = dict(**kw_noh_i, beta_iso=0.80, iso_weights=w2, rho_iso=1.00)
        EXPS["N_C1e_noH_c2_b080_ri15"] = dict(**kw_noh_i, beta_iso=0.80, iso_weights=w2, rho_iso=1.50)

# 5c) CondDP stacked on no-H1N1 + negative control
EXPS["N_D3c_noH_b100_cond_v91mix"] = dict(tail4=True, h1n1_scale=0.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, beta_iso=1.00, dp_mode="cond", dp_weights=W_D3C_MAIN, eta_same=1.0, tau_new=1.5)
EXPS["N_C1e_noH_b100_cond_v90"] = dict(tail4=True, h1n1_scale=0.0, alpha_fb=0.00, sdr_b15=True, eta=1.00, rho=1.50, beta_iso=1.00, dp_mode="cond", dp_weights=W_D4B_MAIN, eta_same=1.0, tau_new=1.5)
EXPS["N_D3c_noH_hyb4_b100_cond"] = dict(tail4=True, h1n1_scale=0.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, iso_mode="codex13", kappa=0.0, beta_iso=1.00, iso_weights=W_D3C_4S, alpha_glob=0.50, dp_mode="cond", dp_weights=W_D3C_MAIN, eta_same=1.0, tau_new=1.5)
EXPS["N_D3c_noH_g_b100_ri10_cond"] = dict(tail4=True, h1n1_scale=0.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, iso_mode="codex13", kappa=0.0, beta_iso=1.00, iso_weights=W_D3C_MAIN, alpha_glob=1.00, rho_iso=1.00, dp_mode="cond", dp_weights=W_D3C_MAIN, eta_same=1.0, tau_new=1.5)
EXPS["N_D3c_noH_c2_b100_ri10_cond"] = dict(tail4=True, h1n1_scale=0.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, iso_mode="codex13", kappa=0.0, beta_iso=1.00, iso_weights=W_D3C_MAIN, rho_iso=1.00, dp_mode="cond", dp_weights=W_D3C_MAIN, eta_same=1.0, tau_new=1.5)
EXPS["N_C1e_noH_c2_b080_ri10_cond"] = dict(tail4=True, h1n1_scale=0.0, alpha_fb=0.00, sdr_b15=True, eta=1.00, rho=1.50, iso_mode="codex13", kappa=0.0, beta_iso=0.80, iso_weights=W_D4B_MAIN, rho_iso=1.00, dp_mode="cond", dp_weights=W_D4B_MAIN, eta_same=1.0, tau_new=1.5)
EXPS["N_D3c_noH_c4_b100_WRONG"] = dict(tail4=True, h1n1_scale=0.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, iso_mode="codex13", kappa=0.0, beta_iso=1.00, iso_weights=W_D3C_4S, wrong=True)

log(f"Running {len(EXPS)} v95 experiments...")
base_rows_471 = base_rows_e217 = None
cached_471: dict[str, list[tuple]] = {}
results: dict[str, dict] = {}
audit_slates: dict[str, dict] = {}

for name, cfg in EXPS.items():
    sl_p, diag = run_v95_cfg(**cfg)
    if name in ("N_D3c_noH_b100", "N_D3c_noH_g_b100_ri10", "B_D3c_rho150_b100"):
        audit_slates[name] = sl_p
    r471 = build_eval_rows(sl_p, PANEL_ORDER)
    r217 = [r for r in r471 if r[0].startswith(("e180121:", "e18096:"))]
    cached_471[name] = r471
    if base_rows_471 is None:
        base_rows_471, base_rows_e217 = r471, r217
    pp = {
        p: summarize_vs_base([r for r in r471 if r[0].startswith(f"{p}:")], [r for r in base_rows_471 if r[0].startswith(f"{p}:")], n_boot=1000)
        for p in PANEL_ORDER
    }
    res = dict(all_471=summarize_vs_base(r471, base_rows_471), e180_strict_unseen_217=summarize_vs_base(r217, base_rows_e217), per_panel=pp, diag=diag)
    results[name] = res
    log(f"{name:34s} | 471={res['all_471']['mrr25']:.6f} R25={res['all_471']['recall25']} T1={res['all_471']['top1']} | E217={res['e180_strict_unseen_217']['mrr25']:.6f} | MB={pp['mb110']['mrr25']:.4f}")

# Strict v94 Parity Assertions (< 2e-6)
assert abs(results["00_bedrock_exp355"]["all_471"]["mrr25"] - 0.641771) < 2e-6, results["00_bedrock_exp355"]
assert abs(results["A1b_drop_nlc_v91"]["e180_strict_unseen_217"]["mrr25"] - 0.717723) < 2e-6, results["A1b_drop_nlc_v91"]
assert abs(results["M_D4b_v90_rho100"]["e180_strict_unseen_217"]["mrr25"] - 0.718151) < 2e-6, results["M_D4b_v90_rho100"]
assert abs(results["B_D4b_rho150_b080"]["all_471"]["mrr25"] - 0.665942) < 2e-6, results["B_D4b_rho150_b080"]
assert abs(results["B_D4b_rho150_b080"]["e180_strict_unseen_217"]["mrr25"] - 0.724962) < 2e-6, results["B_D4b_rho150_b080"]
assert abs(results["B_D3c_rho150_b100"]["all_471"]["mrr25"] - 0.668525) < 2e-6, results["B_D3c_rho150_b100"]
assert abs(results["B_D3c_rho150_b100"]["e180_strict_unseen_217"]["mrr25"] - 0.728944) < 2e-6, results["B_D3c_rho150_b100"]
assert abs(results["DP_D3c_r150_b100_t15"]["all_471"]["mrr25"] - 0.669601) < 2e-6, results["DP_D3c_r150_b100_t15"]
assert abs(results["DP_D3c_r150_b100_t15"]["e180_strict_unseen_217"]["mrr25"] - 0.729136) < 2e-6, results["DP_D3c_r150_b100_t15"]
log("EXACT V94 PARITY VERIFIED (<2e-6)!")

# Head-to-head Comparisons + Strict 5-Panel LOPO
head_to_head = {}
h2h_pairs = [
    ("DP_D3c_cond_v90_e10_t15", "DP_D3c_flat_v90_t15"),
    ("DP_D3c_cond_v91mix_e10_t15", "DP_D3c_cond_v90_e10_t15"),
    ("DP_D3c_cond_v91mix_e10_t15", "B_D3c_rho150_b100"),
    ("DP_D4b_cond_v90_e10_t15", "B_D4b_rho150_b080"),
    ("I_D3c_c4_b080_keb_ri05", "B_D3c_rho150_b100"),
    ("I_D3c_hyb4_b100", "B_D3c_rho150_b100"),
    ("I_D4b_c4_b080_keb_ri05", "B_D4b_rho150_b080"),
    ("J_D3c_c4_cond_e10_t15", "B_D3c_rho150_b100"),
    ("J_D3c_hyb4_cond_e10_t15", "B_D3c_rho150_b100"),
    ("J_D4b_c4_cond_e10_t15", "B_D4b_rho150_b080"),
    ("N_D3c_noH_b100", "A1b_drop_nlc_v91"),
    ("N_D3c_noH_b100", "B_D3c_rho150_b100"),
    ("N_C1e_noH_b100", "A1b_drop_nlc_v91"),
    ("N_D3c_noH_hyb4_b100_cond", "A1b_drop_nlc_v91"),
    ("N_D3c_noH_hyb4_b100_cond", "B_D3c_rho150_b100"),
    ("N_D3c_noH_b100_cond_v91mix", "A1b_drop_nlc_v91"),
    ("N_D3c_noH_b100_cond_v91mix", "N_D3c_noH_b100"),
    ("N_D3c_noH_g_b100_ri10", "A1b_drop_nlc_v91"),
    ("N_D3c_noH_g_b100_ri10", "B_D3c_rho150_b100"),
    ("N_D3c_noH_c2_b100_ri10", "A1b_drop_nlc_v91"),
    ("N_D3c_noH_c2_b100_ri10", "B_D3c_rho150_b100"),
    ("I_D3c_c4_b080_ri10", "A1b_drop_nlc_v91"),
    ("I_D3c_c4_b080_ri10", "B_D3c_rho150_b100"),
    ("I_D3c_g_b100_ri10", "B_D3c_rho150_b100"),
    ("N_C1e_noH_c2_b080_ri10", "A1b_drop_nlc_v91"),
]
for cand, ref in h2h_pairs:
    if cand in cached_471 and ref in cached_471:
        head_to_head[f"{cand}__vs__{ref}"] = {
            "all_471": summarize_vs_base(cached_471[cand], cached_471[ref]),
            "e217": summarize_vs_base(
                [r for r in cached_471[cand] if r[0].startswith(("e180121:", "e18096:"))],
                [r for r in cached_471[ref] if r[0].startswith(("e180121:", "e18096:"))],
            ),
        }


def run_lopo(pool: list[str], ref_key: str):
    chosen, out_rows = {}, []
    for ho in PANEL_ORDER:
        best_n = max(pool, key=lambda n: float(np.mean([r[3] for r in cached_471[n] if not r[0].startswith(f"{ho}:")])))
        chosen[ho] = best_n
        out_rows.extend([r for r in cached_471[best_n] if r[0].startswith(f"{ho}:")])
    row_map = {r[0]: r for r in out_rows}
    aligned = [row_map[r[0]] for r in base_rows_471]
    ref_map = {r[0]: r for r in cached_471[ref_key]}
    ref_rows = [ref_map[r[0]] for r in base_rows_471]
    return {
        "chosen_by_fold": chosen,
        "vs_bedrock": summarize_vs_base(aligned, base_rows_471),
        f"vs_{ref_key}": summarize_vs_base(aligned, ref_rows),
        "e217_vs_ref": summarize_vs_base(
            [r for r in aligned if r[0].startswith(("e180121:", "e18096:"))],
            [r for r in ref_rows if r[0].startswith(("e180121:", "e18096:"))],
        ),
    }


lopo_summaries = {
    "strict_v95_d4b_isobayes": run_lopo(
        ["B_D4b_rho150_b080", "I_D4b_c4_b080", "I_D4b_hyb4_b080", "I_D4b_c4_b080_keb", "I_D4b_c4_b080_ri05", "I_D4b_c4_b080_keb_ri05"],
        "B_D4b_rho150_b080",
    ),
    "strict_v95_d4b_joint": run_lopo(
        ["B_D4b_rho150_b080", "DP_D4b_flat_v90_t15", "DP_D4b_cond_v90_e10_t15", "J_D4b_c4_cond_e10_t15", "J_D4b_hyb4_cond_e10_t15"],
        "B_D4b_rho150_b080",
    ),
    "strict_v95_d3c_isobayes": run_lopo(
        ["B_D3c_rho150_b100", "I_D3c_c4_b080", "I_D3c_c4_b100", "I_D3c_hyb4_b100", "I_D3c_c4_b080_keb", "I_D3c_c4_b080_keb_ri05"],
        "B_D3c_rho150_b100",
    ),
    "strict_v95_d3c_joint": run_lopo(
        ["B_D3c_rho150_b100", "DP_D3c_r150_b100_t15", "DP_D3c_cond_v91mix_e10_t15", "J_D3c_c4_cond_e10_t15", "J_D3c_hyb4_cond_e10_t15"],
        "B_D3c_rho150_b100",
    ),
    "strict_v95_noH1N1_all5": run_lopo(
        [
            "A1b_drop_nlc_v91", "N_D3c_noH_b080", "N_D3c_noH_b100", "N_D3c_noH_b125",
            "N_D3c_noH_c4_b100", "N_D3c_noH_hyb4_b100", "N_D3c_noH_hyb4_b125",
            "N_D3c_noH_c4_b080_ri05", "N_D3c_noH_c4_b080_ri10",
            "N_D3c_noH_c2_b100_ri10", "N_D3c_noH_g_b100_ri10",
            "N_D3c_noH_b100_cond_v91mix", "N_D3c_noH_hyb4_b100_cond", "N_D3c_noH_g_b100_ri10_cond",
        ],
        "A1b_drop_nlc_v91",
    ),
}

# E217 Top-5 Error Audit on N_D3c_noH_b100 & B_D3c_rho150_b100
def build_e217_top5_audit(sl_p: dict[str, dict[str, list[str]]]) -> dict[str, Any]:
    counts = Counter()
    r2_5_breakdown = Counter()
    signal_oracle = {k: [0, 0] for k in ("v91", "v90", "v80", "v1", "ICE", "GL", "ICE_GL_avg")}
    for pname in ("e180121", "e18096"):
        pd_p = panel_data[pname]
        for mid in sorted(pd_p["stock"].keys()):
            t_dig, _ = truths[pname][mid]
            sl = sl_p[pname][mid][:25]
            digs = smis_to_digs(sl)
            r, _ = rr25(digs, t_dig)
            if r == 1:
                counts["rank1"] += 1
            elif 2 <= r <= 5:
                counts["rank2_to_5"] += 1
                cands5 = sl[:5]
                t_smi = next((s for s in cands5 if smi_digest.get(s) == t_dig), None)
                if t_smi and smi_formula.get(t_smi, "") and smi_formula.get(t_smi, "") == smi_formula.get(cands5[0], ""):
                    r2_5_breakdown["same_formula_as_rank1"] += 1
                else:
                    r2_5_breakdown["diff_formula_from_rank1"] += 1
                b_rec = panels_blind[pname][mid]
                prot = float(b_rec["meta"].get("library_max") or 0.0) >= 0.80 or bool(b_rec["meta"].get("apex_hit"))
                r2_5_breakdown["protected_lib80_or_apex" if prot else "unlocked"] += 1

                ice_m = pd_p["ice_out"].get(mid, {})
                gl_m = pd_p["gl_out"].get(mid, {})
                sig_maps = {
                    "v91": v91_scores_real[pname][mid],
                    "v90": v90_scores_real[pname][mid],
                    "v80": v80_scores_real[pname][mid],
                    "v1": v1_scores_real[pname][mid],
                    "ICE": ice_m,
                    "GL": gl_m,
                    "ICE_GL_avg": {
                        s: 0.5 * (_safe_float(ice_m, s) + _safe_float(gl_m, s))
                        for s in cands5
                        if math.isfinite(_safe_float(ice_m, s)) and math.isfinite(_safe_float(gl_m, s))
                    },
                }
                for sk, smap in sig_maps.items():
                    scored = []
                    for idx_s, s in enumerate(cands5):
                        sv = _safe_float(smap, s)
                        if math.isfinite(sv):
                            scored.append((sv, idx_s, s))
                    if len(scored) >= 2 and any(smi_digest.get(s) == t_dig for _, _, s in scored):
                        signal_oracle[sk][1] += 1
                        best_s = max(scored, key=lambda x: (x[0], -x[1]))[2]
                        if smi_digest.get(best_s) == t_dig:
                            signal_oracle[sk][0] += 1
            elif 6 <= r <= 25:
                counts["rank6_to_25"] += 1
            else:
                counts["miss"] += 1
    return {
        "n": sum(counts.values()),
        "rank_counts": dict(counts),
        "rank2_to_5_breakdown": dict(r2_5_breakdown),
        "rank2_to_5_oracle_top1": {
            k: dict(hits=v[0], covered=v[1], rate=round(v[0] / v[1], 4) if v[1] else 0.0)
            for k, v in signal_oracle.items()
        },
    }


e217_top5_error_audit = {
    k: build_e217_top5_audit(v) for k, v in audit_slates.items()
}


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj): raise ValueError("NaN in JSON")
        return ("inf" if obj > 0 else "-inf") if math.isinf(obj) else obj
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


report = dict(
    status="VERIFIED_V95_HIER_BAYES_CPU",
    rdkit_version=rdBase.rdkitVersion,
    competition_submission=False,
    full_pooled_sds={"models": full_pooled_sds[0], "phys": full_pooled_sds[1]},
    lopo_eb_kappa=lopo_eb_kappa,
    experiments=results,
    head_to_head=head_to_head,
    lopo_summaries=lopo_summaries,
    e217_top5_error_audit=e217_top5_error_audit,
    elapsed_s=round(time.time() - T0, 2),
)
out_p = OUT / "v95_hier_bayes_report.json"
out_b = (json.dumps(_json_sanitize(report), indent=2, allow_nan=False) + "\n").encode("utf-8")
out_p.write_bytes(out_b)
log("V95_HIER_DONE bytes:", len(out_b), "elapsed:", report["elapsed_s"])
'''


def build(out_dir: Path, owner: str = "zhuating", slug: str = "enveda-075-v95-hier-bayes-cpu") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for fn in SOV_MODULES:
        raw = (HERE / fn).read_bytes()
        compile(raw, fn, "exec")
        embedded[fn] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    entry = f"EMBEDDED_SOV_MODULES = {embedded!r}\n\n" + V95_RUNNER
    compile(entry, slug, "exec")
    (out_dir / "run.py").write_text(entry)
    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel/1",
            "aryanawasthiteykik/casmi26-e180-not-in-train/2",
            "zhuating/enveda-075-5panel-postpipe-blind-zhuating",
            "sanpier/casmi-spectrum-model-v1",
            "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
            "dmitriigluzdov/casmi26-pubchem-popularity-prior",
            "ahmedberatozer/casmi26-glacier/1",
            "zhuating/enveda-075-scorer-v91-open-weights",
        ],
        "kernel_sources": [
            "popwenman/casmi26-scorer-train-v80/1",
            "zhuating/enveda-075-e180121-v80-source-held/1",
            "ccjjllt/enveda-075-e18096-v80-source-held/1",
            "qingyu1232/enveda-075-pluskal-v80-source-held/1",
            "jiyujia/enveda-075-riken-pc-guard-v80-archive/1",
            "ccjjllt/enveda-075-0511-mb110-native-top5/1",
            "jiyujia/enveda-075-native-head-training-roster-labels/1",
            "jiyujia/enveda-075-riken-pc-guard-blind-score/1",
            "jiyujia/enveda-075b-external-massbank-202611/1",
            "qingyu1232/enveda-075-phase6-b2-deep-v90",
        ],
        "docker_image": CPU_IMAGE,
    }
    assert meta["enable_gpu"] is False and meta["enable_tpu"] is False and meta["enable_internet"] is False
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"id": meta["id"], "enable_gpu": meta["enable_gpu"], "run_bytes": len(entry), "out_dir": str(out_dir)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--owner", default="zhuating")
    ap.add_argument("--slug", default="enveda-075-v95-hier-bayes-cpu")
    args = ap.parse_args()
    print(json.dumps(build(args.out, owner=args.owner, slug=args.slug), indent=2))
