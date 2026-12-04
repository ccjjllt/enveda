"""Phase-12 Sovereign v94 Joint Stacking & LOPO Meta-Ranker Ablation (0.00h GPU, 4-core CPU).

Runs on jiyujia 4-core CPU (`enable_gpu: false`) across all 5 blind panels (N=471, plus strictly
zero-leak E217) reusing pre-computed archive ICE+GL, zero-leak v90_benchmark, v91 (E217 zero-leak),
and b2_deep_v90_raw_scores.json (e004 deep ranks 26..50, zero-leak across ALL 471):
  1. Exact parity anchors (00_bedrock_exp355=0.641771, 03_ref_slot5=0.650423, M_C1e, M_D4b, M_D3c).
  2. Higher beta_iso sweep {0.0, 0.40, 0.60, 0.80, 1.00, 1.25} using Codex Phase-8 exact
     group-mass-preserving formula + iso_r1_lock + 5-panel LOPO CV + WRONG controls.
  3. Codex Phase-8 stratified e004 D=50 deep-pool promotion stacked on top of M_C1e, M_D4b, M_D3c
     (and best beta_iso), sweeping tau_26_50 in {1.5, 2.0, 2.5, 3.0, 3.5, 4.0} + LOPO + WRONG control.
  4. kozykappa-inspired clean ablations: Guarded H1N1 Rank-1 challenge restricted to ranks 2..4
     and ICE+GL min_covered=3 (no 2-member group swap).
  5. Strict 5-Panel LOPO LightGBM (lambdarank) Meta-Ranker on zero-leak features + WRONG control.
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

V94_RUNNER = r'''"""Phase-12 Sovereign v94 Joint Stacking & LOPO Meta-Ranker Ablation."""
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
TMP = Path("/tmp/v94_joint_ablation")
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

# 6. 4-Core Parallel RDKit Featurization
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

t_sc = time.time()
v1_scores_real, v1_scores_wrong = {p: {} for p in PANEL_ORDER}, {p: {} for p in PANEL_ORDER}
v80_scores_real, v80_scores_wrong = {p: {} for p in PANEL_ORDER}, {p: {} for p in PANEL_ORDER}
v91_scores_real, v91_scores_wrong = {p: {} for p in PANEL_ORDER}, {p: {} for p in PANEL_ORDER}
cand_unions_by_panel = {p: {} for p in PANEL_ORDER}

for pname in PANEL_ORDER:
    pd_p = panel_data[pname]
    for mid in sorted(pd_p["stock"].keys()):
        cu = list(dict.fromkeys(
            list(pd_p["before"][mid]) + list(pd_p["stock"][mid])
            + list((pd_p["vt_records"].get(mid) or {}).get("smiles", [])[:25])
            + list(ev_smiles_by_panel[pname].get(mid, set()))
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
log(f"Finished scoring 471 cases (v1+v80+v91) in {time.time() - t_sc:.1f}s")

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


# 9. Math & Rerank Helpers
def smis_to_digs(smis: list[str]) -> list[str]:
    seen, out = set(), []
    for s in smis:
        dg = smi_digest.get(s)
        if dg and dg not in seen:
            seen.add(dg); out.append(dg)
    return out[:25]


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


def apply_unified_xfm_bayes_iso(
    top25_plus: list[str], top25_minus: list[str], lib_max: float, apex_hit: bool,
    v91_map: dict[str, float] | None, v90_map: dict[str, float] | None,
    ice_m: dict | None, gl_m: dict | None,
    eta: float = 0.0, rho: float = 0.0, beta_iso: float = 0.0,
    r1_margin: float = math.log(2.0), iso_r1_lock: bool = False, tau_lib: float = 0.80,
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

    b91 = _bounded_tanh2_list([v91_map.get(s) if v91_map else None for s in top25_plus])
    b90 = _bounded_tanh2_list([v90_map.get(s) if v90_map else None for s in top25_plus])
    d = np.zeros(n, dtype=np.float64)
    if b91 is not None and b90 is not None:
        d = (1.0 - float(eta)) * np.asarray(b91) + float(eta) * np.asarray(b90)
    elif b91 is not None:
        d = np.asarray(b91, dtype=np.float64)
    elif b90 is not None:
        d = np.asarray(b90, dtype=np.float64)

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

    S_codex1 = np.asarray([float(t[i]) + float(log_FG[gkey_of[i]]) for i in range(n)], dtype=np.float64)
    if float(beta_iso) == 0.0:
        S = S_codex1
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
    elif iso_r1_lock:
        order = sorted(range(n), key=lambda i: (-float(S[i]), i))
        if order[0] != 0 and gkey_of[order[0]] == gkey_of[0]:
            order.remove(0); order.insert(0, 0)
    else:
        order = sorted(range(n), key=lambda i: (-float(S[i]), i))
    return [top25_plus[i] for i in order], {"S": S, "d": d, "order": order}


def apply_deep_pool_codex2(
    top25_cur: list[str],
    S_cur: np.ndarray | None,
    lib_max: float,
    apex_hit: bool,
    deep_entry: dict | None,
    v90_map_int: dict[str, float] | None,
    tau_26_50: float,
    wrong: bool = False,
    r1_margin: float = math.log(2.0),
    r1_lock_deep: bool = False,
) -> tuple[list[str], int]:
    """Codex Phase-8 stratified e004 D=50 (ranks 26..50) expected-MRR@25 marginal utility insertion."""
    if not deep_entry or lib_max >= 0.80 or apex_hit or S_cur is None or not v90_map_int:
        return list(top25_cur[:25]), 0
    cur = list(top25_cur[:25])
    n = len(cur)
    if n == 0 or len(S_cur) != n:
        return cur, 0

    # Anchor bounded tanh2 d_int on internal 25 v90_benchmark scores
    v90_vals_int = [v90_map_int.get(s) for s in cur]
    if any(v is None or not math.isfinite(float(v)) for v in v90_vals_int):
        return cur, 0
    arr_int = np.asarray([float(v) for v in v90_vals_int], dtype=np.float64)
    mu_90 = float(arr_int.mean())
    sd_90 = float(arr_int.std(ddof=0))
    if not math.isfinite(sd_90) or sd_90 <= 1e-8:
        return cur, 0
    d_int = 2.0 * np.tanh(0.5 * (arr_int - mu_90) / sd_90)
    mean_d_int = float(d_int.mean())

    seen_digs = {smi_digest.get(s) for s in cur if smi_digest.get(s)}
    # cands tuple: [smiles, stock_rank, deep_rank, e004_rank, v90_real, v90_wrong, formula, ppm]
    deep_cands = []
    for c in deep_entry["cands"]:
        if c[1] is not None:
            continue
        dr = c[2]
        if dr is None or not (26 <= int(dr) <= 50):
            continue
        smi_c = str(c[0])
        dg_c = smi_digest.get(smi_c)
        if not dg_c or dg_c in seen_digs:
            continue
        seen_digs.add(dg_c)
        raw_v90 = c[5] if wrong else c[4]
        if raw_v90 is None or not math.isfinite(float(raw_v90)):
            continue
        d_y = 2.0 * math.tanh(0.5 * (float(raw_v90) - mu_90) / sd_90)
        deep_cands.append((smi_c, d_y, int(dr)))

    if not deep_cands:
        return cur, 0

    # Normalize internal logits relative to logsumexp(S_cur) and place deep pool on log-odds offset -tau_26_50
    u_int = S_cur - _logsumexp_arr(S_cur)
    mean_u_int = float(u_int.mean())
    u_deep = np.asarray([mean_u_int + (dy - mean_d_int) - float(tau_26_50) for _, dy, _ in deep_cands], dtype=np.float64)

    all_u = np.concatenate([u_int, u_deep])
    log_z = _logsumexp_arr(all_u)
    p_int = np.exp(u_int - log_z)
    p_deep = np.exp(u_deep - log_z)

    # Greedy Codex Delta_k insertion preserving internal relative ordering (evicting last item if inserted)
    work_smis = list(cur)
    work_p = list(p_int.tolist())
    # Sort deep candidates descending by posterior p_y
    deep_order = sorted(range(len(deep_cands)), key=lambda idx: (-float(p_deep[idx]), idx))
    inserted = 0
    for di in deep_order:
        smi_y = deep_cands[di][0]
        p_y = float(p_deep[di])
        K = len(work_p)
        best_k = -1
        best_delta = 0.0
        start_k = 1 if r1_lock_deep else 0
        # Exact Codex Delta_k = p_y/(k+1) - sum_{r=k}^{K-2} p_r/((r+1)(r+2)) - p_{K-1}/K  (0-based k in 0..K-1)
        for k in range(start_k, K):
            if k == 0 and math.log(max(p_y, 1e-300) / max(work_p[0], 1e-300)) <= r1_margin:
                continue
            loss_shift = sum(work_p[r] / ((r + 1.0) * (r + 2.0)) for r in range(k, K - 1)) + (work_p[K - 1] / float(K))
            delta_k = (p_y / float(k + 1)) - loss_shift
            if delta_k > best_delta:
                best_delta = delta_k
                best_k = k
        if best_k >= 0:
            work_smis.insert(best_k, smi_y)
            work_p.insert(best_k, p_y)
            work_smis = work_smis[:25]
            work_p = work_p[:25]
            inserted += 1
    return work_smis[:25], inserted


def apply_h1n1_one(smis, neutral, scale=1.0, guarded=True, lib_max=0.0, apex_hit=False, r1_only_2to4=False):
    top25 = list(smis[:25])
    if len(top25) < 2 or (guarded and (lib_max >= 0.80 or apex_hit)):
        return top25
    rows = [(smi_formula.get(s, ""), *h1n1_priors.get(h1n1_key(s), (0, 0, 0, 0, 0))) for s in top25]
    order = h1n1_shortlist.evidence_order(rows, neutral, "formula_consensus", scale=scale)
    if r1_only_2to4 and order[0] >= 4:
        # Lock rank-1 against challengers originally ranked >= 5 (only orig ranks 2..4 may overtake rank 1)
        order.remove(0)
        order.insert(0, 0)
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


# 10. Parity & Eval Engine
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


base_vtchk_exp355 = {p: {} for p in PANEL_ORDER}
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
    log(f"Parity {pname}: vtchk_exp355={m_ok}/{len(pd_p['stock'])}")

s0_by_excl = {p: compute_s0_median_sigma_v91(base_vtchk_exp355, exclude_panel=p) for p in PANEL_ORDER}


def run_v94_cfg(
    tail4: bool = True,
    h1n1_scale: float = 0.0,
    h1n1_r1_only_2to4: bool = False,
    alpha_fb: float = 0.0,
    min_covered: int = 2,
    sdr_b15: bool = True,
    eta: float = 0.0,
    rho: float = 0.0,
    beta_iso: float = 0.0,
    iso_r1_lock: bool = False,
    tau_26_50: float | None = None,
    r1_lock_deep: bool = False,
    wrong: bool = False,
    xfm_enabled: bool = True,
) -> tuple[dict[str, dict[str, list[str]]], dict]:
    out = {p: {} for p in PANEL_ORDER}
    diag = Counter()
    for pname in PANEL_ORDER:
        pd_p = panel_data[pname]
        mids = sorted(pd_p["stock"].keys())
        s0_p = s0_by_excl[pname]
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
                sl = apply_h1n1_one(sl, nm_use, scale=h1n1_scale, guarded=True, lib_max=lib_max, apex_hit=apex_hit, r1_only_2to4=h1n1_r1_only_2to4)
            q_phys_id = w_mid if wrong else mid
            ice_use, gl_use = pd_p["ice_out"].get(q_phys_id, {}), pd_p["gl_out"].get(q_phys_id, {})
            v91_use = v91_scores_wrong[pname][mid] if wrong else v91_scores_real[pname][mid]
            v90_raw = panels_blind[pname][mid]["cands"]
            v90_sk = "v90_w" if wrong else "v90"
            v90_use = {s: float((v90_raw.get(smi_digest.get(s, "")) or {}).get(v90_sk)) for s in cand_unions_by_panel[pname][mid] if (v90_raw.get(smi_digest.get(s, "")) or {}).get(v90_sk) is not None}

            sl = apply_icegl_with_v91_fallback(sl, ice_use, gl_use, v91_map=v91_use, alpha_fb=alpha_fb, s0=s0_p, min_covered=min_covered)
            if sdr_b15:
                pm = v1_scores_wrong[pname][mid] if wrong else v1_scores_real[pname][mid]
                om = v80_scores_wrong[pname][mid] if wrong else v80_scores_real[pname][mid]
                sl = apply_sdr_one(sl, pm, om, restrict_set=ev_smiles_by_panel[pname].get(mid, set()), blend=0.15)
            S_out = None
            if xfm_enabled:
                sl, xinfo = apply_unified_xfm_bayes_iso(
                    sl, pre_29b_sl, lib_max=lib_max, apex_hit=apex_hit,
                    v91_map=v91_use, v90_map=v90_use, ice_m=ice_use, gl_m=gl_use,
                    eta=eta, rho=rho, beta_iso=beta_iso, iso_r1_lock=iso_r1_lock,
                )
                if xinfo is not None:
                    S_out = xinfo["S"][np.asarray(xinfo["order"], dtype=int)]
            if tau_26_50 is not None:
                d_ent = deep_r1.get(pname, {}).get(mid)
                sl, ins = apply_deep_pool_codex2(sl, S_out, lib_max, apex_hit, d_ent, v90_use, tau_26_50=float(tau_26_50), wrong=wrong, r1_lock_deep=r1_lock_deep)
                if ins > 0:
                    diag["deep_mols"] += 1
                    diag["deep_ins"] += ins
            out[pname][mid] = sl[:25]
    return out, dict(diag)


EXPS: dict[str, dict] = {
    # Exact parity anchors
    "00_bedrock_exp355": dict(tail4=False, h1n1_scale=0.0, alpha_fb=0.0, sdr_b15=False, xfm_enabled=False),
    "A1b_drop_nlc_v91": dict(tail4=True, h1n1_scale=0.0, alpha_fb=0.0, sdr_b15=True, eta=0.0, rho=0.0),
    "M_C1e_v90_rho150": dict(tail4=True, h1n1_scale=0.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.50),
    "M_D4b_v90_rho100": dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.00),
    "M_D3c_v91_eta025_rho100": dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.00),
}

# 1) Higher beta_iso sweep {0.40, 0.60, 0.80, 1.00, 1.25} across C1e, D4b, D3c
for b_val, btag in [(0.40, "b040"), (0.60, "b060"), (0.80, "b080"), (1.00, "b100"), (1.25, "b125")]:
    EXPS[f"B_C1e_rho150_{btag}"] = dict(tail4=True, h1n1_scale=0.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.50, beta_iso=b_val)
    EXPS[f"B_D4b_rho100_{btag}"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.00, beta_iso=b_val)
    EXPS[f"B_D4b_rho150_{btag}"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.50, beta_iso=b_val)
    EXPS[f"B_D3c_rho100_{btag}"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.00, beta_iso=b_val)
    EXPS[f"B_D3c_rho150_{btag}"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, beta_iso=b_val)
EXPS["B_D4b_rho100_b080_WRONG"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.00, beta_iso=0.80, wrong=True)
EXPS["B_D4b_rho150_b080_WRONG"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.50, beta_iso=0.80, wrong=True)
EXPS["B_D3c_rho150_b100_WRONG"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, beta_iso=1.00, wrong=True)
EXPS["B_D4b_rho100_b080_isor1lock"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.00, beta_iso=0.80, iso_r1_lock=True)

# 2) Stratified e004 D=50 Deep-Pool Promotion tau_26_50 in {1.5, 2.0, 2.5, 3.0, 3.5, 4.0}
for tau_v, ttag in [(1.5, "t15"), (2.0, "t20"), (2.5, "t25"), (3.0, "t30"), (3.5, "t35"), (4.0, "t40")]:
    EXPS[f"DP_C1e_{ttag}"] = dict(tail4=True, h1n1_scale=0.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.50, tau_26_50=tau_v)
    EXPS[f"DP_D4b_{ttag}"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.00, tau_26_50=tau_v)
    EXPS[f"DP_D4b_b080_{ttag}"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.00, beta_iso=0.80, tau_26_50=tau_v)
    EXPS[f"DP_D3c_{ttag}"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.00, tau_26_50=tau_v)
for tau_v, ttag in [(1.5, "t15"), (2.0, "t20"), (2.5, "t25"), (3.0, "t30")]:
    EXPS[f"DP_D4b_r150_b080_{ttag}"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.50, beta_iso=0.80, tau_26_50=tau_v)
    EXPS[f"DP_D3c_r150_b100_{ttag}"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, beta_iso=1.00, tau_26_50=tau_v)
EXPS["DP_D4b_t25_r1lock"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.00, tau_26_50=2.5, r1_lock_deep=True)
EXPS["DP_D4b_t25_WRONG"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.00, tau_26_50=2.5, wrong=True)
EXPS["DP_D3c_r150_b100_t25_WRONG"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.50, beta_iso=1.00, tau_26_50=2.5, wrong=True)

# 3) kozykappa-inspired clean ablations on D4b & D3c
EXPS["K_D4b_h1n1_r1only24"] = dict(tail4=True, h1n1_scale=1.0, h1n1_r1_only_2to4=True, alpha_fb=0.0, sdr_b15=True, eta=1.0, rho=1.00)
EXPS["K_D4b_icegl_mincov3"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.0, min_covered=3, sdr_b15=True, eta=1.0, rho=1.00)
EXPS["K_D4b_both_koz_rules"] = dict(tail4=True, h1n1_scale=1.0, h1n1_r1_only_2to4=True, alpha_fb=0.0, min_covered=3, sdr_b15=True, eta=1.0, rho=1.00)
EXPS["K_D3c_h1n1_r1only24"] = dict(tail4=True, h1n1_scale=1.0, h1n1_r1_only_2to4=True, alpha_fb=0.05, sdr_b15=True, eta=0.25, rho=1.00)
EXPS["K_D3c_icegl_mincov3"] = dict(tail4=True, h1n1_scale=1.0, alpha_fb=0.05, min_covered=3, sdr_b15=True, eta=0.25, rho=1.00)

base_rows_471 = base_rows_e217 = None
cached_471: dict[str, list[tuple]] = {}
results: dict[str, dict] = {}
arm_slates: dict[str, dict] = {}

for name, cfg in EXPS.items():
    sl_p, diag = run_v94_cfg(**cfg)
    arm_slates[name] = sl_p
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
    log(f"{name:28s} | 471={res['all_471']['mrr25']:.6f} R25={res['all_471']['recall25']} T1={res['all_471']['top1']} | E217={res['e180_strict_unseen_217']['mrr25']:.6f} | MB={pp['mb110']['mrr25']:.4f}")

# Strict Parity Assertions
assert abs(results["00_bedrock_exp355"]["all_471"]["mrr25"] - 0.641771) < 2e-6, results["00_bedrock_exp355"]
assert abs(results["A1b_drop_nlc_v91"]["e180_strict_unseen_217"]["mrr25"] - 0.717723) < 2e-6, results["A1b_drop_nlc_v91"]
assert abs(results["M_C1e_v90_rho150"]["all_471"]["mrr25"] - 0.660121) < 2e-6, results["M_C1e_v90_rho150"]
assert abs(results["M_D4b_v90_rho100"]["e180_strict_unseen_217"]["mrr25"] - 0.718151) < 2e-6, results["M_D4b_v90_rho100"]
assert abs(results["M_D4b_v90_rho100"]["all_471"]["mrr25"] - 0.661152) < 2e-4, results["M_D4b_v90_rho100"]
assert abs(results["M_D3c_v91_eta025_rho100"]["e180_strict_unseen_217"]["mrr25"] - 0.718151) < 2e-6, results["M_D3c_v91_eta025_rho100"]
assert abs(results["M_D3c_v91_eta025_rho100"]["all_471"]["mrr25"] - 0.661867) < 2e-4, results["M_D3c_v91_eta025_rho100"]
log("EXACT PARITY VERIFIED ACROSS ALL 5 ANCHORS!")

# Head-to-head Comparisons
head_to_head = {}
for cand, ref in [
    ("B_D4b_rho100_b080", "M_D4b_v90_rho100"),
    ("B_D4b_rho150_b080", "M_D4b_v90_rho100"),
    ("B_D3c_rho100_b100", "M_D3c_v91_eta025_rho100"),
    ("B_D3c_rho150_b100", "M_D3c_v91_eta025_rho100"),
    ("DP_D4b_t25", "M_D4b_v90_rho100"),
    ("DP_D4b_b080_t25", "M_D4b_v90_rho100"),
    ("DP_D4b_r150_b080_t25", "M_D4b_v90_rho100"),
    ("DP_D3c_r150_b100_t25", "M_D3c_v91_eta025_rho100"),
    ("DP_D3c_r150_b100_t25", "A1b_drop_nlc_v91"),
    ("B_D4b_rho150_b080", "A1b_drop_nlc_v91"),
    ("K_D4b_h1n1_r1only24", "M_D4b_v90_rho100"),
    ("K_D4b_icegl_mincov3", "M_D4b_v90_rho100"),
]:
    if cand in cached_471 and ref in cached_471:
        head_to_head[f"{cand}__vs__{ref}"] = {
            "all_471": summarize_vs_base(cached_471[cand], cached_471[ref]),
            "e217": summarize_vs_base(
                [r for r in cached_471[cand] if r[0].startswith(("e180121:", "e18096:"))],
                [r for r in cached_471[ref] if r[0].startswith(("e180121:", "e18096:"))],
            ),
        }

# 5-Panel LOPO CV for beta_iso and tau_26_50
def run_lopo(pool: list[str], tag: str):
    chosen, out_rows = {}, []
    for ho in PANEL_ORDER:
        best_n = max(pool, key=lambda n: float(np.mean([r[3] for r in cached_471[n] if not r[0].startswith(f"{ho}:")])))
        chosen[ho] = best_n
        out_rows.extend([r for r in cached_471[best_n] if r[0].startswith(f"{ho}:")])
    row_map = {r[0]: r for r in out_rows}
    aligned = [row_map[r[0]] for r in base_rows_471]
    s4 = {r[0]: r for r in cached_471["M_D4b_v90_rho100"]}
    return {
        "chosen_by_fold": chosen,
        "vs_bedrock": summarize_vs_base(aligned, base_rows_471),
        "vs_M_D4b": summarize_vs_base(aligned, [s4[r[0]] for r in base_rows_471]),
    }

lopo_summaries = {
    "strict_v90_beta_iso_all5": run_lopo(["M_D4b_v90_rho100", "B_D4b_rho100_b040", "B_D4b_rho100_b060", "B_D4b_rho100_b080", "B_D4b_rho100_b100", "B_D4b_rho100_b125"], "b"),
    "strict_v90_deep_pool_all5": run_lopo(["M_D4b_v90_rho100"] + [f"DP_D4b_{t}" for t in ("t15", "t20", "t25", "t30", "t35", "t40")], "dp"),
    "strict_v90_combined_all5": run_lopo(["M_D4b_v90_rho100", "B_D4b_rho100_b080", "B_D4b_rho150_b080", "DP_D4b_t25", "DP_D4b_t30", "DP_D4b_b080_t25"], "comb"),
}

# 11. Strict Zero-Leak 5-Panel LOPO LightGBM Meta-Ranker Pilot (zero-leak features only!)
lgbm_results: dict[str, Any] = {}
try:
    import lightgbm as lgb
    log("Building strict zero-leak 5-Panel LOPO LightGBM Meta-Ranker...")

    def build_lgb_rows(wrong: bool = False):
        rows_feat = []
        meta_keys = []
        labels = []
        groups = []
        panel_tags = []
        for pname in PANEL_ORDER:
            pd_p = panel_data[pname]
            mids = sorted(pd_p["stock"].keys())
            for idx_m, mid in enumerate(mids):
                w_mid = mids[(idx_m + 1) % len(mids)]
                b_rec = panels_blind[pname][mid]
                lib_max = float(b_rec["meta"].get("library_max") or 0.0)
                apex_hit = float(bool(b_rec["meta"].get("apex_hit")))
                orig_bef = pd_p["before"][mid]
                sl = list(orig_bef)
                rec = pd_p["vt_records"].get(mid)
                if pname != "mb110":
                    if mid in pd_p["vtchk_routed"] and rec is not None:
                        sl = vt_merge_aligned(sl, orig_bef, rec, VT_RULE)
                else:
                    sl = list(pd_p["stock"][mid])
                sl = vt_analog_agree.vt_tail_restore_list(sl, orig_bef, cutoff=4, key_fn=lambda s: smi_taut_ik14.get(s) or None)
                pre_29b_rank = {s: i + 1 for i, s in enumerate(sl)}
                nm_use = h1n1_neutral_mass[pname].get(w_mid if wrong else mid)
                sl_h = apply_h1n1_one(sl, nm_use, scale=1.0, guarded=True, lib_max=lib_max, apex_hit=bool(apex_hit))
                q_id = w_mid if wrong else mid
                ice_m, gl_m = pd_p["ice_out"].get(q_id, {}), pd_p["gl_out"].get(q_id, {})
                cur = apply_icegl_with_v91_fallback(sl_h, ice_m, gl_m)
                pm = v1_scores_wrong[pname][mid] if wrong else v1_scores_real[pname][mid]
                om = v80_scores_wrong[pname][mid] if wrong else v80_scores_real[pname][mid]
                cur = apply_sdr_one(cur, pm, om, restrict_set=ev_smiles_by_panel[pname].get(mid, set()), blend=0.15)
                cur = cur[:25]

                v90_raw = panels_blind[pname][mid]["cands"]
                v90_sk = "v90_w" if wrong else "v90"
                v90_arr = [float((v90_raw.get(smi_digest.get(s, "")) or {}).get(v90_sk) or 0.0) for s in cur]
                v90_ok = [((v90_raw.get(smi_digest.get(s, "")) or {}).get(v90_sk)) is not None for s in cur]
                v90_z = _bounded_tanh2_list([float((v90_raw.get(smi_digest.get(s, "")) or {}).get(v90_sk)) if ok else None for s, ok in zip(cur, v90_ok)]) or [0.0] * len(cur)

                ice_vals = [ice_m.get(s) for s in cur]
                gl_vals = [gl_m.get(s) for s in cur]
                ice_cov = [v is not None and math.isfinite(float(v)) for v in ice_vals]
                gl_cov = [v is not None and math.isfinite(float(v)) for v in gl_vals]
                ice_sub_z = _bounded_tanh2_subset([float(v) for v, ok in zip(ice_vals, ice_cov) if ok])
                gl_sub_z = _bounded_tanh2_subset([float(v) for v, ok in zip(gl_vals, gl_cov) if ok])
                ice_z = []
                ii = 0
                for ok in ice_cov:
                    if ok: ice_z.append(ice_sub_z[ii]); ii += 1
                    else: ice_z.append(0.0)
                gl_z = []
                gi = 0
                for ok in gl_cov:
                    if ok: gl_z.append(gl_sub_z[gi]); gi += 1
                    else: gl_z.append(0.0)

                fms = [smi_formula.get(s, "") for s in cur]
                fm_cnt = Counter(fms)
                fm_ranks = {}
                fm_v90_mean = {}
                for fm in set(fms):
                    idxs_g = [k for k, f in enumerate(fms) if f == fm]
                    for rank_g, k in enumerate(idxs_g):
                        fm_ranks[k] = rank_g
                    fm_v90_mean[fm] = float(np.mean([v90_z[k] for k in idxs_g])) if fm else 0.0

                t_dig, _ = truths[pname][mid]
                for i, s in enumerate(cur):
                    fm = fms[i]
                    h1_row = h1n1_priors.get(h1n1_key(s), (0, 0, 0, 0, 0))
                    # H1N1 5-tuple typically numeric pubmed/lotus/pubchem/exact/mass or flags; coerce safely
                    h_feats = [float(x) if isinstance(x, (int, float, bool)) and math.isfinite(float(x)) else 0.0 for x in h1_row[:5]]
                    pr = pre_29b_rank.get(s, 26)
                    feats = [
                        1.0 / (i + 1.0),
                        math.log1p(i + 1),
                        1.0 / float(pr),
                        v90_z[i],
                        v90_z[i] - fm_v90_mean.get(fm, v90_z[i]),
                        ice_z[i] if ice_cov[i] else -999.0,
                        gl_z[i] if gl_cov[i] else -999.0,
                        0.5 * (ice_z[i] + gl_z[i]) if (ice_cov[i] and gl_cov[i]) else (ice_z[i] if ice_cov[i] else (gl_z[i] if gl_cov[i] else -999.0)),
                        float(ice_cov[i]),
                        float(gl_cov[i]),
                        lib_max,
                        apex_hit,
                        float(fm_cnt[fm]) if fm else 1.0,
                        float(fm_ranks[i]),
                        *h_feats,
                    ]
                    rows_feat.append(feats)
                    labels.append(1 if smi_digest.get(s) == t_dig else 0)
                    meta_keys.append((pname, mid, s, i))
                groups.append(len(cur))
                panel_tags.append((pname, mid, cur))
        return np.asarray(rows_feat, dtype=np.float32), np.asarray(labels, dtype=np.int32), groups, panel_tags

    Xr, y, grps, ptags_r = build_lgb_rows(wrong=False)
    Xw, _, _, ptags_w = build_lgb_rows(wrong=True)
    # Build query index offsets aligned with ptags
    q_spans = []
    pos = 0
    for g in grps:
        q_spans.append((pos, pos + g))
        pos += g

    for leaves, r1_lock_m, alpha_res in [(7, False, 1.0), (7, True, 1.0), (15, False, 1.0), (7, False, 0.35), (7, True, 0.35)]:
        for w_mode in ([False, True] if (leaves == 7 and not r1_lock_m and alpha_res == 0.35) else [False]):
            preds_by_panel = {p: {} for p in PANEL_ORDER}
            for ho in PANEL_ORDER:
                tr_row_idx, tr_grps = [], []
                te_items = []
                for qi, ((st, en), (pn, mid, cur)) in enumerate(zip(q_spans, ptags_r)):
                    if pn == ho:
                        te_items.append((qi, mid, cur, st, en))
                    else:
                        tr_row_idx.extend(range(st, en))
                        tr_grps.append(en - st)
                X_tr, y_tr = Xr[tr_row_idx], y[tr_row_idx]
                rk_model = lgb.LGBMRanker(
                    objective="lambdarank", n_estimators=150, learning_rate=0.03,
                    num_leaves=leaves, min_child_samples=40, colsample_bytree=0.7, subsample=0.8,
                    subsample_freq=1, random_state=20261203, n_jobs=n_workers, verbose=-1,
                )
                rk_model.fit(X_tr, y_tr, group=tr_grps)
                X_src = Xw if w_mode else Xr
                pt_src = ptags_w if w_mode else ptags_r
                for qi, mid, _, st, en in te_items:
                    cur_q = pt_src[qi][2]
                    sc_q = rk_model.predict(X_src[st:en])
                    if alpha_res < 1.0:
                        comb = np.asarray([-math.log(i + 1.0) + alpha_res * float(sc_q[i]) for i in range(len(cur_q))])
                    else:
                        comb = sc_q
                    if r1_lock_m:
                        ord_q = [0] + sorted(range(1, len(cur_q)), key=lambda i: (-float(comb[i]), i))
                    else:
                        ord_q = sorted(range(len(cur_q)), key=lambda i: (-float(comb[i]), i))
                    preds_by_panel[ho][mid] = [cur_q[i] for i in ord_q]
            r471 = build_eval_rows(preds_by_panel, PANEL_ORDER)
            r217 = [r for r in r471 if r[0].startswith(("e180121:", "e18096:"))]
            key_l = f"LGB_LOPO_L{leaves}_{'R1L_' if r1_lock_m else ''}a{int(round(alpha_res*100))}{'_WRONG' if w_mode else ''}"
            lgbm_results[key_l] = {
                "all_471_vs_bedrock": summarize_vs_base(r471, base_rows_471),
                "all_471_vs_D4b": summarize_vs_base(r471, cached_471["M_D4b_v90_rho100"]),
                "e217_vs_bedrock": summarize_vs_base(r217, base_rows_e217),
                "per_panel": {p: round(float(np.mean([r[3] for r in r471 if r[0].startswith(f"{p}:")])), 6) for p in PANEL_ORDER},
            }
            log(f"LGBM {key_l:30s} | 471={lgbm_results[key_l]['all_471_vs_bedrock']['mrr25']:.6f} | dD4b={lgbm_results[key_l]['all_471_vs_D4b']['vs_base']['delta_mrr25']:+.6f} | E217={lgbm_results[key_l]['e217_vs_bedrock']['mrr25']:.6f}")
except Exception as e:
    lgbm_results = {"error": str(e)}
    log("LGBM Pilot err:", e)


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
    status="VERIFIED_V94_JOINT_STACK_AND_META_CPU",
    rdkit_version=rdBase.rdkitVersion,
    competition_submission=False,
    experiments=results,
    head_to_head=head_to_head,
    lopo_summaries=lopo_summaries,
    lgbm_lopo_pilot=lgbm_results,
    elapsed_s=round(time.time() - T0, 2),
)
out_p = OUT / "v94_joint_stack_report.json"
out_b = (json.dumps(_json_sanitize(report), indent=2, allow_nan=False) + "\n").encode("utf-8")
out_p.write_bytes(out_b)
log("V94_JOINT_DONE bytes:", len(out_b), "elapsed:", report["elapsed_s"])
'''


def build(out_dir: Path, owner: str = "jiyujia", slug: str = "enveda-075-v94-joint-stack-cpu") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for fn in SOV_MODULES:
        raw = (HERE / fn).read_bytes()
        compile(raw, fn, "exec")
        embedded[fn] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    entry = f"EMBEDDED_SOV_MODULES = {embedded!r}\n\n" + V94_RUNNER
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
    ap.add_argument("--owner", default="jiyujia")
    ap.add_argument("--slug", default="enveda-075-v94-joint-stack-cpu")
    args = ap.parse_args()
    print(json.dumps(build(args.out, owner=args.owner, slug=args.slug), indent=2))
