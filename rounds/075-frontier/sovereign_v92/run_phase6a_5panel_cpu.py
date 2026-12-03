"""Phase-6A 5-Panel Zero-Leak Offline CPU Ablation (0.00h GPU, zhuating 4-core CPU).

Systematically solves the 07h (-0.004 vs Exp355) forensic puzzle and validates four
zero-extra-GPU Sovereign v93 candidate upgrades on top of the 0.514 bedrock (Exp355)
and Wave-2 Slot #5 (07j + Scorer v91):
  1. Parity checks: 00_bedrock (0.641771 / E217=0.706882), 07i_b15_v90bench, 07j_b15_v91open (0.650423 / E217=0.717723).
  2. Forensic NLC & Iron-Law-1-Guarded H1N1: drop net-negative NLC; apply H1N1 ONLY when
     library_max < 0.80 and not apex_hit across scale in {0.70, 1.00, 1.35} and r1_lock in {False, True}.
  3. Codex Formula #2 (Same-Formula Double-Missing Scorer v91 Fallback): per-formula-group
     fallback ONLY when |G| >= 2 and zero finite ICE/GL scores exist in G, using full-Top25
     bounded scale u_j = 0.5 * (1 + tanh((x_j - mu) / (2 * max(sigma, s_0)))) and
     T_j = 1/r_j + alpha * (u_j - mean_G(u)) with Rank-1 strictly locked (alpha in {0.025, 0.05, 0.10, 0.20}),
     evaluated overall AND specifically on the double-missing subgroup + wrong-spectrum control.
  4. Codex Formula #1 (Missing-Aware Unified Discriminative + Forward-Physics Cross-Formula Bayes):
     combines d_j = (1 - eta)*B(v91) + eta*B(v90) with exact mass-conserving ICE/GL physical
     likelihood factor L_j within each coverage pattern C in {ICE_ONLY, GL_ONLY, BOTH}, asserting
     exact conservation sum_G(P_G * F_G) == sum_G(P_G), across (eta, rho, r1_margin) + LOPO CV +
     circular +1 wrong-spectrum negative controls.

Runs strictly on Kaggle 4-core CPU (`enable_gpu: false`, 0.00h GPU).
Note on leakage: zhuating/enveda-075-scorer-v91-open-weights was trained with zero_leak_exclude=false,
so ONLY e180_strict_unseen_217 (E180121 + E18096, N=217) is strictly zero-leak for v91, while
ALL 5 panels (N=471) are strictly zero-leak for v90_benchmark, ICE, GL, H1N1, NLC, SDR, tail4.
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

PHASE6A_RUNNER = r'''"""Phase-6A 5-Panel (N=471 + strictly zero-leak E217) CPU Ablation."""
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
TMP = Path("/tmp/phase6a_ablation")
TMP.mkdir(parents=True, exist_ok=True)

PANEL_ORDER = ("e180121", "e18096", "pluskal64", "riken80", "mb110")
PANEL_SPECS = {
    "e180121": {"mount_substr": "e180121-v80-source-held", "cases": 121},
    "e18096": {"mount_substr": "e18096-v80-source-held", "cases": 96},
    "pluskal64": {"mount_substr": "pluskal-v80-source-held", "cases": 64},
    "riken80": {"mount_substr": "riken-pc-guard-v80-archive", "cases": 80},
    "mb110": {"mount_substr": "0511-mb110-native-top5", "cases": 110},
}
EXPECTED_STOCK = {
    "e180121": 0.698489,
    "e18096": 0.685066,
    "pluskal64": 0.822725,
    "riken80": 0.763226,
    "mb110": 0.306334,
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
import nlc_consistency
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


def query_parquet_from_ice_in(ice_in_path: Path) -> pd.DataFrame:
    items = json.loads(ice_in_path.read_bytes())
    rows = []
    for item in items:
        mid = str(item["mid"])
        for idx, scan in enumerate(item["spectra"], 1):
            rows.append(
                dict(
                    molecule_id=mid,
                    spectrum_id=f"{mid}_{idx:02d}",
                    ms2_mzs=list(scan["mz"]),
                    ms2_normalized_intensities=list(scan["it"]),
                    base_peak_intensity=1.0,
                    adduct=str(scan.get("adduct") or ""),
                    ionization_mode=str(scan.get("mode") or ""),
                    instrument_type=str(scan.get("instrument") or ""),
                    precursor_mz=float(scan["prec"]),
                    collision_energy_orig=str(scan.get("ce_orig") or ""),
                    collision_energy_ev=list(scan.get("ce_ev") or []),
                    collision_energy_orig_units=str(scan.get("ce_units") or ""),
                )
            )
    return pd.DataFrame(rows)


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
                tk.append("")
                tfz.append(None)
            else:
                tk.append(pair[0])
                tfz.append(pair[1])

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


# 3. Load sealed blind bridge features (already has strictly zero-leak v90_benchmark real + wrong scores)
seal_path = find_file("5panel-postpipe-blind", "five_panel_blind_seal.json")
seal = json.loads(seal_path.read_bytes())
feat_gz = seal_path.with_name(seal["features_file"])
if feat_gz.is_file():
    with gzip.open(feat_gz, "rb") as f:
        blind_doc = json.loads(f.read().decode("utf-8"))
else:
    feat_raw = seal_path.with_name(seal["features_file"].removesuffix(".gz"))
    blind_doc = json.loads(feat_raw.read_bytes().decode("utf-8"))
panels_blind = blind_doc["panels"]
log(f"Loaded blind bridge (cases={seal['total_cases']}, v90_ckpt={seal['v90_ckpt_name']}, sha={seal['v90_ckpt_sha256'][:12]})")

# 4. Load CSV/JSON slates BEFORE pyarrow/torch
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

    panel_data[pname] = dict(
        pdir=pdir,
        before=before,
        stock=stock,
        vt_records=vt_records,
        ice_out=ice_out,
        gl_out=gl_out,
        vtchk_routed=vtchk_routed,
    )
    log(f"Loaded {pname}: cases={len(stock)}, ice={len(ice_out)}, gl={len(gl_out)}")


# 5. Locate v1/v80 bundles & Scorer v91 bundle
def find_v1_bundle() -> Path:
    v1_dir = find_dir("casmi-spectrum-model-v1")
    for p in sorted(v1_dir.rglob("final_model.pt"), key=lambda x: len(str(x))):
        if (p.parent / "config.json").is_file():
            return p.parent
    zips = sorted(v1_dir.rglob("casmi_spectrum_model_v1.zip"), key=lambda x: len(str(x)))
    assert zips, f"casmi_spectrum_model_v1 missing in {v1_dir}"
    dest = TMP / "v1_bundle"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(dest)
    hits = sorted(dest.rglob("final_model.pt"), key=lambda x: len(str(x)))
    return hits[0].parent


V1_BUNDLE = find_v1_bundle()
V80_CKPT = find_file("casmi26-scorer-train-v80", "final_model.pt")
V91_CKPT = find_file("scorer-v91-open-weights", "best_validation_model.pt")
V91_BUNDLE = V91_CKPT.parent
V1_FP_BITS = int(json.loads((V1_BUNDLE / "config.json").read_text())["fp_bits"])
log(f"Bundles ready: v1={V1_BUNDLE}, v80={V80_CKPT}, v91={V91_CKPT}")

# 6. 4-Core Parallel RDKit Featurization
smi_list = sorted(s for s in all_smis if isinstance(s, str) and s.strip())
t_feat = time.time()


def _worker_feat(chunk: list[str]):
    import sys as _sys
    if str(MOD_DIR) not in _sys.path:
        _sys.path.insert(0, str(MOD_DIR))
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    import nlc_consistency as _nlc

    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    m2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=V1_FP_BITS)
    out = []
    for s in chunk:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            dig = "INVALID:" + hashlib.sha256(s.encode()).hexdigest()[:16]
            out.append((s, dig, "", "", "", None, None))
            continue
        try:
            raw_ik14 = Chem.MolToInchiKey(mol)[:14] or ""
            fm = CalcMolFormula(mol)
            nlc_d = _nlc.nlc_losses(s)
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
            out.append((s, dig, raw_ik14, taut_ik14, fm, nlc_d, np.packbits(fp_arr)))
        except Exception:
            dig = "INVALID:" + hashlib.sha256(s.encode()).hexdigest()[:16]
            out.append((s, dig, "", "", "", None, None))
    return out


n_workers = min(4, os.cpu_count() or 4)
chunk_sz = max(128, len(smi_list) // (n_workers * 8) + 1)
chunks = [smi_list[i : i + chunk_sz] for i in range(0, len(smi_list), chunk_sz)]
smi_digest, smi_raw_ik14, smi_taut_ik14, smi_formula, smi_nlc_losses, smi_fp_packed = {}, {}, {}, {}, {}, {}
with ProcessPoolExecutor(max_workers=n_workers) as pool:
    for res_chunk in pool.map(_worker_feat, chunks):
        for s, dig, raw_ik, taut_ik, fm, nlc_d, fp_p in res_chunk:
            smi_digest[s] = dig
            smi_raw_ik14[s] = raw_ik
            smi_taut_ik14[s] = taut_ik
            smi_formula[s] = fm
            smi_nlc_losses[s] = nlc_d
            smi_fp_packed[s] = fp_p
log(f"RDKit 4-core featurization done in {time.time() - t_feat:.1f}s ({len(smi_digest)} SMILES)")

# 7. Import pyarrow, torch & gl_fuse strictly AFTER ProcessPoolExecutor finishes
import pyarrow.compute as _pc
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(n_workers)

ev_smiles_by_panel = {}
nlc_specs_by_panel = {p: {} for p in PANEL_ORDER}
for pname in PANEL_ORDER:
    pd_p = panel_data[pname]
    pdir = pd_p["pdir"]
    ev_df = pd.read_parquet(pdir / "frozen_candidate_evidence.parquet", columns=["molecule_id", "smiles"])
    ev_df["molecule_id"] = ev_df["molecule_id"].astype(str)
    ev_smiles_by_panel[pname] = {str(m): set(g["smiles"].astype(str).tolist()) for m, g in ev_df.groupby("molecule_id", sort=False)}
    if (pdir / "effective_query_spectra.parquet").is_file():
        qdf = pd.read_parquet(pdir / "effective_query_spectra.parquet")
    else:
        qdf = query_parquet_from_ice_in(pdir / "ice_work/ice_in.json")
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    q_groups = {str(m): g for m, g in qdf.groupby("molecule_id", sort=False)}
    pd_p["qdf"] = qdf
    pd_p["q_groups"] = q_groups
    pd_p["q_records"] = {mid: g.to_dict("records") for mid, g in q_groups.items()}
    pd_p["all_neg"] = {
        mid: (
            all(str(a).strip().endswith("-") for a in g["adduct"].tolist())
            and (
                ("ionization_mode" not in g.columns)
                or all(str(m).strip().lower().startswith("neg") or str(m).strip() == "-1" for m in g["ionization_mode"].tolist())
            )
        )
        for mid, g in q_groups.items()
    }
    for mid, g in q_groups.items():
        nlc_specs_by_panel[pname][mid] = nlc_consistency.nlc_spectra(g)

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
    max_p = int(cfg.get("max_peaks", 96))
    min_p = int(cfg.get("min_peaks", 1))
    fp_bits = int(cfg["fp_bits"])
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
            valid_s.append(s)
            fps.append(p)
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
    cos = np.concatenate(cos_all)
    fpp = np.concatenate(fp_all)
    sc = (cos / float(cfg["temperature"]) + float(cfg["fp_score_weight"]) * fpp).mean(0).astype(np.float64)
    return {s: float(v) for s, v in zip(valid_s, sc) if math.isfinite(float(v))}


# 8. Score v1, v80 AND Scorer v91 (real + wrong control) across all 471 cases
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
    mids = sorted(pd_p["stock"].keys())
    for idx_m, mid in enumerate(mids):
        cu = list(dict.fromkeys(
            list(pd_p["before"][mid])
            + list(pd_p["stock"][mid])
            + list((pd_p["vt_records"].get(mid) or {}).get("smiles", [])[:25])
            + list(ev_smiles_by_panel[pname].get(mid, set()))
        ))
        cand_unions_by_panel[pname][mid] = cu

# Warm up v91 molecule cache & score v1/v80/v91
done_m = 0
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

        done_m += 1
        if done_m % 100 == 0:
            log(f"Scored {done_m}/471 cases (v1 + v80 + v91 real/wrong) in {time.time() - t_sc:.1f}s")
log(f"Finished scoring ALL 471 cases in {time.time() - t_sc:.1f}s")

# 9. Load H1N1 catalogue priors
v4g_dir = find_dir("attributed-v4g-reproduction-assets")
pop_dir = find_dir("pubchem-popularity-prior")
pool_file = sorted(v4g_dir.rglob("pool_meta.parquet"), key=lambda p: len(str(p)))[0]
ann_file = sorted([p for p in pop_dir.rglob("pubchemlite_annotations.parquet") if (p.parent / "pool_lsid.npy").is_file()], key=lambda p: len(str(p)))[0]
mass_mod = h1n1_shortlist._load_mass_module(v4g_dir)
assert mass_mod is not None, "casmi/chem.py missing"

def h1n1_key(smi: str) -> str:
    return smi_taut_ik14.get(smi) or smi_raw_ik14.get(smi) or ""

wanted_h1n1_keys = {h1n1_key(s) for s in smi_list if h1n1_key(s)}
h1n1_priors = h1n1_shortlist.catalogue(pool_file, ann_file, wanted_h1n1_keys)
h1n1_neutral_mass = {}
for pname in PANEL_ORDER:
    qdf = panel_data[pname]["qdf"]
    nm = mass_mod.neutral_mass(qdf["precursor_mz"], qdf["adduct"])
    tmp_df = pd.DataFrame({"molecule_id": qdf["molecule_id"].astype(str), "neutral": nm})
    h1n1_neutral_mass[pname] = tmp_df.groupby("molecule_id").neutral.median().dropna().to_dict()
log(f"Loaded H1N1 priors ({len(h1n1_priors)}/{len(wanted_h1n1_keys)})")

# 10. Bind strictly detached 5-panel truths & Murcko scaffolds
_TAUT = rdMolStandardize.TautomerEnumerator()
comp_dir = find_dir("enveda-CASMI26-molecule-id-mass-spectra")
train_pq = comp_dir / "train.parquet"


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
    payload = json.dumps([ik14, sorted(heavy.items())], separators=(",", ":")).encode()
    dig = hashlib.sha256(payload).hexdigest()
    core = MurckoScaffold.GetScaffoldForMol(can)
    if core.GetNumAtoms():
        gen = MurckoScaffold.MakeScaffoldGeneric(core)
        scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(gen), isomericSmiles=False) or ik14
    else:
        scaf = f"ACYCLIC:{ik14}"
    return dig, scaf


def peak_signature(precursor, mzs, intensities):
    m = np.asarray(mzs, dtype="<f8")
    it = np.asarray(intensities, dtype="<f8")
    if not math.isfinite(float(precursor)) or float(precursor) <= 0 or m.ndim != 1 or m.shape != it.shape or len(m) < 3:
        return None
    h = hashlib.sha256(np.asarray(float(precursor), dtype="<f8").tobytes())
    h.update(m.tobytes())
    h.update(it.tobytes())
    return h.hexdigest()


def bind_e180_truth(panel_mount: str, compact_path: Path):
    qdf = pd.read_parquet(find_file(panel_mount, "effective_query_spectra.parquet"), columns=["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    obs, wanted = {}, set()
    for mid, g in qdf.groupby("molecule_id", sort=False):
        pins = [peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
        obs[mid] = pins
        wanted.update(pins)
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
        common = set.intersection(*(set(matches.get(p, {}).keys()) for p in pins))
        assert len(common) == 1
        dig = next(iter(common))
        truth[mid] = (dig, matches[pins[0]][dig])
    return truth


def bind_pluskal_truth():
    p = find_file("native-head-training-roster-labels", "native_head_training_labels.json")
    rows = json.loads(p.read_bytes())
    truth = {}
    for r in rows:
        if r.get("source") == "pluskal_ms2":
            dig, scaf = official_digest_and_scaf(r["truth_smiles"])
            truth[str(r["molecule_id"])] = (dig, scaf)
    assert len(truth) == 64
    return truth


def bind_riken_truth(blind_riken: dict):
    qdf = pd.read_parquet(find_file("riken-pc-guard-v80-archive", "effective_query_spectra.parquet"), columns=["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    obs, wanted = {}, set()
    for mid, g in qdf.groupby("molecule_id", sort=False):
        pins = [peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
        obs[mid] = pins
        wanted.update(pins)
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
        st_slate = blind_riken[mid]["slates"]["stock"]
        if dig is None and st_rank > 0:
            dig = st_slate[st_rank - 1]
        truth[mid] = (dig if dig is not None else f"UNMATCHED_MISS:{mid}", st_scaf)
    return truth


def bind_mb110_truth():
    df = pd.read_parquet(find_file("external-massbank-202611", "labels.parquet"), columns=["molecule_id", "truth_smiles"])
    truth = {}
    for r in df.itertuples(index=False):
        dig, scaf = official_digest_and_scaf(r.truth_smiles)
        truth[str(r.molecule_id)] = (dig, scaf)
    assert len(truth) == 110
    return truth


compact = find_file("casmi26-e180-not-in-train", "e180_not_in_train.parquet")
truths = {
    "e180121": bind_e180_truth("e180121-v80-source-held", compact),
    "e18096": bind_e180_truth("e18096-v80-source-held", compact),
    "pluskal64": bind_pluskal_truth(),
    "riken80": bind_riken_truth(panels_blind["riken80"]),
    "mb110": bind_mb110_truth(),
}
log("Bound all 5 panel ground truths cleanly")


# 11. Helpers & Mathematical Primitives (Codex Formula #1 and #2)
def smis_to_digs(smis: list[str]) -> list[str]:
    seen, out = set(), []
    for s in smis:
        dg = smi_digest.get(s)
        if dg and dg not in seen:
            seen.add(dg)
            out.append(dg)
    return out[:25]


def _logsumexp_arr(arr: np.ndarray) -> float:
    m = float(np.max(arr))
    if not math.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(arr - m))))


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
            top25 = list(sl[:25])
            if len(top25) < 2:
                continue
            rmap = v91_scores_real[pname][mid]
            vals = [rmap.get(s) for s in top25]
            if all(v is not None and math.isfinite(float(v)) for v in vals):
                sd = float(np.std(np.asarray(vals, dtype=np.float64), ddof=0))
                if math.isfinite(sd) and sd > 1e-8:
                    sigmas.append(sd)
    return float(np.median(sigmas)) if sigmas else 1.0


def apply_icegl_with_v91_fallback(
    smis: list[str],
    ice_m: dict,
    gl_m: dict,
    v91_map: dict[str, float] | None = None,
    alpha_fb: float = 0.0,
    s0: float = 1.0,
) -> tuple[list[str], bool]:
    """Run 0.50*ICE + 0.50*GL on physically covered groups; apply Codex Formula #2 on
    formula groups |G| >= 2 where BOTH ice_m and gl_m have zero finite entries."""
    top25 = list(smis[:25])
    if len(top25) < 2:
        return top25, False
    fms = [smi_formula.get(s, "") for s in top25]
    if ice_m or gl_m:
        base_scores = [1.0 / (i + 1.0) for i in range(len(top25))]
        order = gl_fuse.rerank_multi(top25, None, base_scores, fms, [ice_m or {}, gl_m or {}], [0.5, 0.5], top_n=25, min_covered=2)
        cur = [top25[i] for i in order]
    else:
        cur = list(top25)

    if alpha_fb <= 0.0 or not v91_map:
        return cur, False

    cur_fms = [smi_formula.get(s, "") for s in cur]
    raw_all = [v91_map.get(s) for s in cur]
    if not all(v is not None and math.isfinite(float(v)) for v in raw_all):
        return cur, False
    arr_all = np.asarray([float(v) for v in raw_all], dtype=np.float64)
    mu = float(arr_all.mean())
    sigma = float(arr_all.std(ddof=0))
    scale = max(sigma, float(s0)) if s0 > 0 else sigma
    if not math.isfinite(scale) or scale <= 1e-8:
        return cur, False

    grps = {}
    for gi, fm in enumerate(cur_fms):
        if fm:
            grps.setdefault(fm, []).append(gi)

    out = list(cur)
    touched = False
    for gidxs in grps.values():
        if len(gidxs) < 2:
            continue
        any_phys = False
        for gi in gidxs:
            s = cur[gi]
            vi = ice_m.get(s) if ice_m else None
            vg = gl_m.get(s) if gl_m else None
            if (vi is not None and math.isfinite(float(vi))) or (vg is not None and math.isfinite(float(vg))):
                any_phys = True
                break
        if any_phys:
            continue

        # Double-missing multi-isomer group: hard-lock rank 0 (index 0), sort rest stably by (-T_j, r_j)
        u_vals = {gi: 0.5 * (1.0 + math.tanh((float(arr_all[gi]) - mu) / (2.0 * scale))) for gi in gidxs}
        u_bar = float(np.mean([u_vals[gi] for gi in gidxs]))
        T_vals = {gi: (1.0 / (gi + 1.0)) + float(alpha_fb) * (u_vals[gi] - u_bar) for gi in gidxs}

        has_r1 = 0 in gidxs
        free_slots = [gi for gi in gidxs if gi != 0]
        free_sorted = sorted(free_slots, key=lambda gi: (-T_vals[gi], gi))
        new_order = ([0] + free_sorted) if has_r1 else free_sorted
        if new_order != gidxs:
            touched = True
            for slot, src_idx in zip(gidxs, new_order):
                out[slot] = cur[src_idx]
    if touched:
        assert out[0] == cur[0], "Formula-group v91 fallback violated R1 lock"
    return out, touched


def apply_unified_xfm_bayes(
    top25_plus: list[str],
    top25_minus: list[str],
    lib_max: float,
    apex_hit: bool,
    v91_map: dict[str, float] | None,
    v90_map: dict[str, float] | None,
    ice_m: dict | None,
    gl_m: dict | None,
    eta: float = 0.0,
    rho: float = 0.0,
    r1_margin: float = math.log(2.0),
    tau_lib: float = 0.80,
) -> list[str]:
    """Codex Formula #1: exact mass-conserving discriminative + forward-physics cross-formula Bayes."""
    n = len(top25_plus)
    if n < 2 or lib_max >= tau_lib or apex_hit:
        return list(top25_plus)

    fms = [smi_formula.get(s, "") for s in top25_plus]
    # h^+ from current list top25_plus
    raw_hp = np.asarray([1.0 / (i + 1.0) for i in range(n)], dtype=np.float64)
    hp = raw_hp / float(raw_hp.sum())
    log_hp = np.log(hp)

    # h^- from pre-29b list top25_minus matched by SMILES identity
    minus_rank = {s: idx + 1 for idx, s in enumerate(top25_minus)}
    raw_hm = np.asarray([1.0 / float(minus_rank.get(s, n + 1)) for s in top25_plus], dtype=np.float64)
    hm = raw_hm / float(raw_hm.sum())

    # Neural discriminative evidence B(v91), B(v90) over full top25_plus
    b91 = _bounded_tanh2_list([v91_map.get(s) if v91_map else None for s in top25_plus])
    b90 = _bounded_tanh2_list([v90_map.get(s) if v90_map else None for s in top25_plus])
    d = np.zeros(n, dtype=np.float64)
    if b91 is not None and b90 is not None:
        d = (1.0 - float(eta)) * np.asarray(b91) + float(eta) * np.asarray(b90)
    elif b91 is not None:
        d = np.asarray(b91, dtype=np.float64)
    elif b90 is not None:
        d = np.asarray(b90, dtype=np.float64)

    # Formula grouping + pre-29b group weights w_j, D_G, q_j
    groups: dict[str, list[int]] = {}
    for i, fm in enumerate(fms):
        groups.setdefault(fm if fm else f"__singleton_{i}", []).append(i)

    D_G = {}
    q = np.zeros(n, dtype=np.float64)
    for gkey, idxs in groups.items():
        g_arr = np.asarray(idxs, dtype=int)
        w = hm[g_arr]
        w = w / float(w.sum())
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

    # Missing-aware physical likelihood ratio L_j normalized within each coverage pattern C
    L = np.ones(n, dtype=np.float64)
    if float(rho) != 0.0 and (ice_m or gl_m):
        patterns: dict[str, list[int]] = {"ICE_ONLY": [], "GL_ONLY": [], "BOTH": [], "NEITHER": []}
        ice_vals, gl_vals = {}, {}
        for i, s in enumerate(top25_plus):
            vi = ice_m.get(s) if ice_m else None
            vg = gl_m.get(s) if gl_m else None
            hi = vi is not None and math.isfinite(float(vi))
            hg = vg is not None and math.isfinite(float(vg))
            if hi:
                ice_vals[i] = float(vi)
            if hg:
                gl_vals[i] = float(vg)
            if hi and hg:
                patterns["BOTH"].append(i)
            elif hi:
                patterns["ICE_ONLY"].append(i)
            elif hg:
                patterns["GL_ONLY"].append(i)
            else:
                patterns["NEITHER"].append(i)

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

    # Group physical factor F_G = sum_{k in G} q_k * L_k + numerical mass conservation check
    log_FG = {}
    sum_PG = sum(math.exp(v) for v in log_PG.values())
    sum_PG_FG = 0.0
    for gk, idxs in groups.items():
        fg = sum(float(q[k]) * float(L[k]) for k in idxs)
        log_FG[gk] = math.log(max(fg, 1e-300))
        sum_PG_FG += math.exp(log_PG[gk]) * fg
    assert abs(sum_PG_FG - sum_PG) <= 1e-6 * max(1.0, sum_PG), f"Mass conservation failed: {sum_PG_FG} vs {sum_PG}"

    S = [float(t[i]) + float(log_FG[gkey_of[i]]) for i in range(n)]
    if hard_r1_lock:
        order = [0] + sorted(range(1, n), key=lambda i: (-S[i], i))
    else:
        order = sorted(range(n), key=lambda i: (-S[i], i))
    return [top25_plus[i] for i in order]


def apply_nlc_one(smis, specs, lib_max, apex_hit):
    top25 = list(smis[:25])
    if len(top25) < 2:
        return top25
    score, strength = nlc_consistency.nlc_scores(specs, top25, loss_cache=smi_nlc_losses)
    if score is None:
        return top25
    protect = (lib_max >= nlc_consistency.NLC_LIB_TAU) or apex_hit
    out, _ = nlc_consistency.nlc_rerank(top25, score, strength, protect, w=1.0, rank1=False, formula_cache=smi_formula)
    return out


def apply_h1n1_one(smis, neutral, scale=1.35, lock_r1=False, guarded=False, lib_max=0.0, apex_hit=False):
    top25 = list(smis[:25])
    if len(top25) < 2:
        return top25
    if guarded and (lib_max >= 0.80 or apex_hit):
        return top25
    rows = [(smi_formula.get(s, ""), *h1n1_priors.get(h1n1_key(s), (0, 0, 0, 0, 0))) for s in top25]
    order = h1n1_shortlist.evidence_order(rows, neutral, "formula_consensus", scale=scale)
    if lock_r1 and order[0] != 0:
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


# 12. Census of ICE/GL coverage & double-missing multi-isomer groups across 471 cases
base_vtchk_exp355 = {p: {} for p in PANEL_ORDER}
base_vt_only = {p: {} for p in PANEL_ORDER}
census = {"total_mols": 0, "all_neg_mols": 0, "no_icegl_mol": 0, "mols_with_dm_group": 0, "dm_groups_total": 0, "dm_neg_mols": 0, "by_panel": {}}

for pname in PANEL_ORDER:
    pd_p = panel_data[pname]
    p_stats = {"n": len(pd_p["stock"]), "all_neg": 0, "no_icegl_mol": 0, "mols_with_dm_grp": 0, "dm_grps": 0}
    n_vt355_match = 0
    for mid in sorted(pd_p["stock"].keys()):
        bef = pd_p["before"][mid]
        rec = pd_p["vt_records"].get(mid)
        if pname != "mb110":
            vt_sl = vt_merge_aligned(bef, bef, rec, VT_RULE) if (mid in pd_p["vtchk_routed"] and rec is not None) else list(bef)
        else:
            vt_sl = list(pd_p["stock"][mid])
        base_vt_only[pname][mid] = vt_sl
        ice_m, gl_m = pd_p["ice_out"].get(mid, {}), pd_p["gl_out"].get(mid, {})
        v355, _ = apply_icegl_with_v91_fallback(vt_sl, ice_m, gl_m, alpha_fb=0.0)
        base_vtchk_exp355[pname][mid] = v355
        if smis_to_digs(v355) == panels_blind[pname][mid]["slates"]["vtchk_exp355"]:
            n_vt355_match += 1

        is_neg = pd_p["all_neg"].get(mid, False)
        p_stats["all_neg"] += int(is_neg)
        census["all_neg_mols"] += int(is_neg)
        census["total_mols"] += 1
        if not (ice_m or gl_m):
            p_stats["no_icegl_mol"] += 1
            census["no_icegl_mol"] += 1

        grps = {}
        for gi, s in enumerate(v355[:25]):
            fm = smi_formula.get(s, "")
            if fm:
                grps.setdefault(fm, []).append(s)
        mol_dm = 0
        for gsmis in grps.values():
            if len(gsmis) >= 2 and not any(
                (s in ice_m and ice_m[s] is not None and math.isfinite(float(ice_m[s])))
                or (s in gl_m and gl_m[s] is not None and math.isfinite(float(gl_m[s])))
                for s in gsmis
            ):
                mol_dm += 1
        if mol_dm > 0:
            p_stats["mols_with_dm_grp"] += 1
            p_stats["dm_grps"] += mol_dm
            census["mols_with_dm_group"] += 1
            census["dm_groups_total"] += mol_dm
            if is_neg:
                census["dm_neg_mols"] += 1
    census["by_panel"][pname] = p_stats
    log(f"Parity {pname}: vtchk_exp355={n_vt355_match}/{len(pd_p['stock'])} | census={p_stats}")

s0_global = compute_s0_median_sigma_v91(base_vtchk_exp355)
s0_by_excl_panel = {p: compute_s0_median_sigma_v91(base_vtchk_exp355, exclude_panel=p) for p in PANEL_ORDER}
census["v91_median_sigma_global"] = round(s0_global, 6)
census["v91_median_sigma_lopo"] = {p: round(v, 6) for p, v in s0_by_excl_panel.items()}
log("Census summary:", json.dumps(census))


# 13. Evaluation engine + 4000-draw scaffold-clustered 95% CIs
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
        if b[4] == 0 and a[4] == 1:
            t1_fixed += 1
        elif b[4] == 1 and a[4] == 0:
            t1_broken += 1
    keys = sorted(diffs_by_scaf.keys())
    if not keys or n == 0:
        out["vs_base"] = dict(
            delta_mrr25=0.0, ci95=[0.0, 0.0], delta_top1=0, t1_fixed=0, t1_broken=0, improved=0, worsened=0
        )
        return out
    sums = np.array([sum(diffs_by_scaf[k]) for k in keys], dtype=np.float64)
    cnts = np.array([len(diffs_by_scaf[k]) for k in keys], dtype=np.float64)
    delta = float(sums.sum() / cnts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    out["vs_base"] = dict(
        delta_mrr25=round(delta, 6),
        ci95=[round(float(lo), 6), round(float(hi), 6)],
        delta_top1=int(t1_fixed - t1_broken),
        t1_fixed=int(t1_fixed),
        t1_broken=int(t1_broken),
        improved=int(sum((a[3] - b[3]) > 1e-12 for a, b in zip(rows, base_rows))),
        worsened=int(sum((a[3] - b[3]) < -1e-12 for a, b in zip(rows, base_rows))),
    )
    return out


def _shuffle_finite_on_slate(score_map: dict[str, Any], slate: list[str], seed_key: str) -> dict[str, float]:
    if not score_map:
        return {}
    seen = set()
    keys = []
    for s in slate:
        if s not in seen and s in score_map and score_map[s] is not None and math.isfinite(float(score_map[s])):
            seen.add(s)
            keys.append(s)
    if len(keys) < 2:
        return {k: float(score_map[k]) for k in keys}
    vals = [float(score_map[k]) for k in keys]
    seed = int.from_bytes(hashlib.sha256(seed_key.encode("utf-8")).digest()[:8], "little")
    perm = np.random.default_rng(seed).permutation(len(vals))
    return {k: vals[int(perm[i])] for i, k in enumerate(keys)}


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            raise ValueError("NaN encountered in JSON report")
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


# 14. Full configurable Sovereign runner implementing all Phase-6A hypotheses
def run_phase6a_config(
    nlc: bool = False,
    tail4: bool = True,
    h1n1_scale: float = 0.0,       # 0 = off
    h1n1_guarded: bool = True,     # True => Iron Law 1 guard (lib_max < 0.80 and not apex_hit)
    h1n1_lock_r1: bool = False,
    alpha_fb: float = 0.0,         # Codex #2 double-missing v91 same-formula fallback
    fb_unlocked_only: bool = False,
    sdr_b15: bool = True,
    eta: float = 0.0,              # 0=v91, 1=v90, 0.25/0.5=blend
    rho: float = 0.0,              # Codex #1 missing-aware ICE+GL cross-formula factor
    r1_margin: float = math.log(2.0),
    h_minus_mode: str = "pre_29b", # 'pre_29b' | 'pre_xfm'
    wrong: bool = False,
    phys_only: bool = False,
    shuffle_phys: bool = False,
    xfm_enabled: bool = True,
) -> tuple[dict[str, dict[str, list[str]]], dict]:
    out = {p: {} for p in PANEL_ORDER}
    diag = Counter()
    for pname in PANEL_ORDER:
        pd_p = panel_data[pname]
        mids = sorted(pd_p["stock"].keys())
        s0_p = s0_by_excl_panel[pname]
        for idx_m, mid in enumerate(mids):
            w_mid = mids[(idx_m + 1) % len(mids)]
            b_rec = panels_blind[pname][mid]
            lib_max = float(b_rec["meta"].get("library_max") or 0.0)
            apex_hit = bool(b_rec["meta"].get("apex_hit"))
            orig_bef = pd_p["before"][mid]
            sl = list(orig_bef)

            if nlc:
                sl = apply_nlc_one(sl, nlc_specs_by_panel[pname][mid], lib_max, apex_hit)

            pre_vt_sl = list(sl)
            rec = pd_p["vt_records"].get(mid)
            if pname != "mb110":
                if mid in pd_p["vtchk_routed"] and rec is not None:
                    sl = vt_merge_aligned(pre_vt_sl, orig_bef, rec, VT_RULE)
            else:
                if pre_vt_sl == orig_bef:
                    sl = list(pd_p["stock"][mid])
                elif mid in pd_p["vtchk_routed"] and rec is not None:
                    sl = vt_merge_aligned(pre_vt_sl, orig_bef, rec, VT_RULE)

            if tail4:
                sl = vt_analog_agree.vt_tail_restore_list(sl, pre_vt_sl, cutoff=4, key_fn=lambda s: smi_taut_ik14.get(s) or None)

            pre_29b_sl = list(sl)

            if h1n1_scale > 0.0:
                nm_use = h1n1_neutral_mass[pname].get(w_mid if wrong else mid)
                sl = apply_h1n1_one(sl, nm_use, scale=h1n1_scale, lock_r1=h1n1_lock_r1, guarded=h1n1_guarded, lib_max=lib_max, apex_hit=apex_hit)

            ice_use = pd_p["ice_out"].get(w_mid if wrong else mid, {})
            gl_use = pd_p["gl_out"].get(w_mid if wrong else mid, {})
            v91_use = v91_scores_wrong[pname][mid] if wrong else v91_scores_real[pname][mid]
            v90_raw = panels_blind[pname][mid]["cands"]
            v90_sk = "v90_w" if wrong else "v90"
            v90_use = {s: (v90_raw.get(smi_digest.get(s, "")) or {}).get(v90_sk) for s in cand_unions_by_panel[pname][mid]}
            v90_use = {s: float(v) for s, v in v90_use.items() if v is not None and math.isfinite(float(v))}

            use_alpha = float(alpha_fb)
            if fb_unlocked_only and (lib_max >= 0.80 or apex_hit):
                use_alpha = 0.0
            sl, dm_touched = apply_icegl_with_v91_fallback(sl, ice_use, gl_use, v91_map=v91_use, alpha_fb=use_alpha, s0=s0_p)
            if dm_touched:
                diag["dm_v91_fb_changed"] += 1

            if sdr_b15:
                pm = v1_scores_wrong[pname][mid] if wrong else v1_scores_real[pname][mid]
                om = v80_scores_wrong[pname][mid] if wrong else v80_scores_real[pname][mid]
                sl = apply_sdr_one(sl, pm, om, restrict_set=ev_smiles_by_panel[pname].get(mid, set()), blend=0.15)

            if xfm_enabled:
                ice_xfm = _shuffle_finite_on_slate(ice_use, sl[:25], f"ice|{pname}|{mid}") if shuffle_phys else ice_use
                gl_xfm = _shuffle_finite_on_slate(gl_use, sl[:25], f"gl|{pname}|{mid}") if shuffle_phys else gl_use
                h_minus_sl = pre_29b_sl if h_minus_mode == "pre_29b" else sl
                sl = apply_unified_xfm_bayes(
                    sl,
                    h_minus_sl,
                    lib_max=lib_max,
                    apex_hit=apex_hit,
                    v91_map=None if phys_only else v91_use,
                    v90_map=None if phys_only else v90_use,
                    ice_m=ice_xfm,
                    gl_m=gl_xfm,
                    eta=eta,
                    rho=rho,
                    r1_margin=r1_margin,
                )
            out[pname][mid] = sl
    return out, dict(diag)


EXPERIMENTS = [
    # Parity anchors
    ("00_bedrock_exp355", dict(nlc=False, tail4=False, sdr_b15=False, xfm_enabled=False)),
    ("01_ref_07i_v90bench", dict(nlc=True, tail4=True, h1n1_scale=1.35, h1n1_guarded=False, sdr_b15=True, eta=1.0, rho=0.0, h_minus_mode="pre_xfm")),
    ("02_ref_07j_v90bench", dict(nlc=True, tail4=True, h1n1_scale=0.0, sdr_b15=True, eta=1.0, rho=0.0, h_minus_mode="pre_xfm")),
    ("03_ref_07j_v91open_slot5", dict(nlc=True, tail4=True, h1n1_scale=0.0, sdr_b15=True, eta=0.0, rho=0.0, h_minus_mode="pre_xfm")),

    # Workstream A: Forensic 07h decomposition & Guarded H1N1 + Drop NLC
    ("A1a_drop_nlc_v90", dict(nlc=False, tail4=True, h1n1_scale=0.0, sdr_b15=True, eta=1.0, rho=0.0)),
    ("A1b_drop_nlc_v91", dict(nlc=False, tail4=True, h1n1_scale=0.0, sdr_b15=True, eta=0.0, rho=0.0)),
    ("A2_exp355_plus_xfm_v91_only", dict(nlc=False, tail4=False, h1n1_scale=0.0, sdr_b15=False, eta=0.0, rho=0.0)),
    ("A3a_guarded_h1n1_s135_v90", dict(nlc=False, tail4=True, h1n1_scale=1.35, h1n1_guarded=True, sdr_b15=True, eta=1.0, rho=0.0)),
    ("A3b_guarded_h1n1_s100_v90", dict(nlc=False, tail4=True, h1n1_scale=1.00, h1n1_guarded=True, sdr_b15=True, eta=1.0, rho=0.0)),
    ("A3c_guarded_h1n1_s070_v90", dict(nlc=False, tail4=True, h1n1_scale=0.70, h1n1_guarded=True, sdr_b15=True, eta=1.0, rho=0.0)),
    ("A3d_guarded_h1n1_s135_r1lock_v90", dict(nlc=False, tail4=True, h1n1_scale=1.35, h1n1_guarded=True, h1n1_lock_r1=True, sdr_b15=True, eta=1.0, rho=0.0)),
    ("A3e_guarded_h1n1_s135_v91", dict(nlc=False, tail4=True, h1n1_scale=1.35, h1n1_guarded=True, sdr_b15=True, eta=0.0, rho=0.0)),
    ("A3f_guarded_h1n1_s070_v91", dict(nlc=False, tail4=True, h1n1_scale=0.70, h1n1_guarded=True, sdr_b15=True, eta=0.0, rho=0.0)),
    ("A3g_guarded_h1n1_s135_r1lock_v91", dict(nlc=False, tail4=True, h1n1_scale=1.35, h1n1_guarded=True, h1n1_lock_r1=True, sdr_b15=True, eta=0.0, rho=0.0)),
    ("A3h_guarded_h1n1_s135_WRONG_v90", dict(nlc=False, tail4=True, h1n1_scale=1.35, h1n1_guarded=True, sdr_b15=True, eta=1.0, rho=0.0, wrong=True)),

    # Workstream B: Codex #2 Same-Formula Double-Missing Scorer v91 Fallback
    ("B1a_dm_v91_a0025", dict(nlc=False, tail4=True, alpha_fb=0.025, sdr_b15=True, eta=0.0, rho=0.0)),
    ("B1b_dm_v91_a0050", dict(nlc=False, tail4=True, alpha_fb=0.050, sdr_b15=True, eta=0.0, rho=0.0)),
    ("B1c_dm_v91_a0100", dict(nlc=False, tail4=True, alpha_fb=0.100, sdr_b15=True, eta=0.0, rho=0.0)),
    ("B1d_dm_v91_a0200", dict(nlc=False, tail4=True, alpha_fb=0.200, sdr_b15=True, eta=0.0, rho=0.0)),
    ("B2_dm_v91_a0050_unlocked_only", dict(nlc=False, tail4=True, alpha_fb=0.050, fb_unlocked_only=True, sdr_b15=True, eta=0.0, rho=0.0)),
    ("B3_dm_v91_a0050_WRONG", dict(nlc=False, tail4=True, alpha_fb=0.050, sdr_b15=True, eta=0.0, rho=0.0, wrong=True)),

    # Workstream C: Codex #1 Unified Discriminative (v91+v90) x Forward-Physics (ICE+GL) Cross-Formula Bayes
    ("C1a_v90_rho025", dict(nlc=False, tail4=True, sdr_b15=True, eta=1.0, rho=0.25)),
    ("C1b_v90_rho050", dict(nlc=False, tail4=True, sdr_b15=True, eta=1.0, rho=0.50)),
    ("C1c_v90_rho075", dict(nlc=False, tail4=True, sdr_b15=True, eta=1.0, rho=0.75)),
    ("C1d_v90_rho100", dict(nlc=False, tail4=True, sdr_b15=True, eta=1.0, rho=1.00)),
    ("C2a_eta025_rho000", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.25, rho=0.00)),
    ("C2b_eta025_rho025", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.25, rho=0.25)),
    ("C2c_eta025_rho050", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.25, rho=0.50)),
    ("C2d_eta025_rho075", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.25, rho=0.75)),
    ("C2e_eta025_rho100", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.25, rho=1.00)),
    ("C3a_eta050_rho000", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.50, rho=0.00)),
    ("C3b_eta050_rho025", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.50, rho=0.25)),
    ("C4a_v91_rho025", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.00, rho=0.25)),
    ("C4b_v91_rho050", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.00, rho=0.50)),
    ("C4c_v91_rho075", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.00, rho=0.75)),
    ("C5a_eta025_rho025_r1m3", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.25, rho=0.25, r1_margin=math.log(3.0))),
    ("C5b_eta025_rho025_r1lock", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.25, rho=0.25, r1_margin=math.inf)),
    ("C6a_v90_rho050_WRONG", dict(nlc=False, tail4=True, sdr_b15=True, eta=1.0, rho=0.50, wrong=True)),
    ("C6b_eta025_rho050_WRONG", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.25, rho=0.50, wrong=True)),

    # Workstream D: Candidate Clean Combined Stacks (v93 candidates)
    ("D1_v91_a005_eta025_rho025", dict(nlc=False, tail4=True, alpha_fb=0.050, sdr_b15=True, eta=0.25, rho=0.25)),
    ("D2_v91_a005_eta025_rho025_gh1n1_s135", dict(nlc=False, tail4=True, h1n1_scale=1.35, h1n1_guarded=True, alpha_fb=0.050, sdr_b15=True, eta=0.25, rho=0.25)),
    ("D3_v91_a005_eta025_rho050_gh1n1_s100", dict(nlc=False, tail4=True, h1n1_scale=1.00, h1n1_guarded=True, alpha_fb=0.050, sdr_b15=True, eta=0.25, rho=0.50)),
    ("D3b_v91_a005_eta025_rho075_gh1n1_s100", dict(nlc=False, tail4=True, h1n1_scale=1.00, h1n1_guarded=True, alpha_fb=0.050, sdr_b15=True, eta=0.25, rho=0.75)),
    ("D4_v90_strict_a0_rho025_gh1n1_s135", dict(nlc=False, tail4=True, h1n1_scale=1.35, h1n1_guarded=True, alpha_fb=0.0, sdr_b15=True, eta=1.00, rho=0.25)),
    ("D5_v91_a005_eta025_rho050_WRONG", dict(nlc=False, tail4=True, alpha_fb=0.050, sdr_b15=True, eta=0.25, rho=0.50, wrong=True)),

    # Phase-6B: rho Peak Exploration, Physics-Only Arm & Shuffled-Physics Controls
    ("C0_phys_only_rho050", dict(nlc=False, tail4=True, sdr_b15=True, phys_only=True, eta=0.0, rho=0.50)),
    ("C0b_phys_only_rho100", dict(nlc=False, tail4=True, sdr_b15=True, phys_only=True, eta=0.0, rho=1.00)),
    ("C0c_phys_only_rho100_SHUF_PHYS", dict(nlc=False, tail4=True, sdr_b15=True, phys_only=True, shuffle_phys=True, eta=0.0, rho=1.00)),
    ("C1e_v90_rho150", dict(nlc=False, tail4=True, sdr_b15=True, eta=1.0, rho=1.50)),
    ("C1f_v90_rho200", dict(nlc=False, tail4=True, sdr_b15=True, eta=1.0, rho=2.00)),
    ("C1g_v90_rho100_SHUF_PHYS", dict(nlc=False, tail4=True, sdr_b15=True, shuffle_phys=True, eta=1.0, rho=1.00)),
    ("C2f_eta025_rho150", dict(nlc=False, tail4=True, sdr_b15=True, eta=0.25, rho=1.50)),
    ("C2g_eta025_rho100_SHUF_PHYS", dict(nlc=False, tail4=True, sdr_b15=True, shuffle_phys=True, eta=0.25, rho=1.00)),
    ("D3c_v91_a005_eta025_rho100_gh1n1_s100", dict(nlc=False, tail4=True, h1n1_scale=1.00, h1n1_guarded=True, alpha_fb=0.050, sdr_b15=True, eta=0.25, rho=1.00)),
    ("D4b_v90_strict_rho100_gh1n1_s100", dict(nlc=False, tail4=True, h1n1_scale=1.00, h1n1_guarded=True, alpha_fb=0.0, sdr_b15=True, eta=1.00, rho=1.00)),
]

base_rows_471 = build_eval_rows(base_vtchk_exp355, PANEL_ORDER)
base_rows_361 = build_eval_rows(base_vtchk_exp355, ("e180121", "e18096", "pluskal64", "riken80"))
base_rows_ool = build_eval_rows(base_vtchk_exp355, ("e180121", "e18096", "mb110"))
base_rows_e217 = build_eval_rows(base_vtchk_exp355, ("e180121", "e18096"))
base_rows_by_panel = {p: build_eval_rows(base_vtchk_exp355, (p,)) for p in PANEL_ORDER}

# Double-missing molecule subset (indices across 471 cases)
dm_mask_471 = []
neg_mask_471 = []
for pname in PANEL_ORDER:
    pd_p = panel_data[pname]
    for mid in sorted(pd_p["stock"].keys()):
        ice_m, gl_m = pd_p["ice_out"].get(mid, {}), pd_p["gl_out"].get(mid, {})
        v355 = base_vtchk_exp355[pname][mid]
        grps = {}
        for s in v355[:25]:
            fm = smi_formula.get(s, "")
            if fm:
                grps.setdefault(fm, []).append(s)
        has_dm = any(
            len(gsmis) >= 2 and not any(
                (s in ice_m and ice_m[s] is not None and math.isfinite(float(ice_m[s])))
                or (s in gl_m and gl_m[s] is not None and math.isfinite(float(gl_m[s])))
                for s in gsmis
            )
            for gsmis in grps.values()
        )
        dm_mask_471.append(has_dm)
        neg_mask_471.append(bool(pd_p["all_neg"].get(mid, False)))

base_dm = [r for r, f in zip(base_rows_471, dm_mask_471) if f]
base_neg = [r for r, f in zip(base_rows_471, neg_mask_471) if f]

results = {}
cached_471 = {}
log("=== RUNNING PHASE-6A (N=471 + STRICT E217) SOVEREIGN CPU ABLATION ===")
for name, kw in EXPERIMENTS:
    slates, diag = run_phase6a_config(**kw)
    rows_471 = build_eval_rows(slates, PANEL_ORDER)
    rows_361 = build_eval_rows(slates, ("e180121", "e18096", "pluskal64", "riken80"))
    rows_ool = build_eval_rows(slates, ("e180121", "e18096", "mb110"))
    rows_e217 = build_eval_rows(slates, ("e180121", "e18096"))
    cached_471[name] = rows_471

    s471 = summarize_vs_base(rows_471, base_rows_471)
    s361 = summarize_vs_base(rows_361, base_rows_361)
    sool = summarize_vs_base(rows_ool, base_rows_ool)
    se217 = summarize_vs_base(rows_e217, base_rows_e217)
    sdm = summarize_vs_base([r for r, f in zip(rows_471, dm_mask_471) if f], base_dm)
    sneg = summarize_vs_base([r for r, f in zip(rows_471, neg_mask_471) if f], base_neg)
    per_panel = {p: summarize_vs_base(build_eval_rows(slates, (p,)), base_rows_by_panel[p]) for p in PANEL_ORDER}

    results[name] = dict(
        config=kw,
        diag=diag,
        all_471=s471,
        four_panel_361=s361,
        out_of_library_327=sool,
        e180_strict_unseen_217=se217,
        dm_subgroup=sdm,
        neg_subgroup=sneg,
        per_panel=per_panel,
    )
    v4 = s471["vs_base"]
    ve = se217["vs_base"]
    e1 = per_panel["e180121"]["vs_base"]["delta_mrr25"]
    e9 = per_panel["e18096"]["vs_base"]["delta_mrr25"]
    pk = per_panel["pluskal64"]["vs_base"]["delta_mrr25"]
    rk = per_panel["riken80"]["vs_base"]["delta_mrr25"]
    mb = per_panel["mb110"]["vs_base"]["delta_mrr25"]
    log(
        f"  {name:34s} | 471={s471['mrr25']:.6f} ({v4['delta_mrr25']:+.6f}) | E217={se217['mrr25']:.6f} ({ve['delta_mrr25']:+.6f} {ve['t1_fixed']}f/{ve['t1_broken']}b) "
        f"| dm={sdm['vs_base']['delta_mrr25']:+.5f} | E121={e1:+.4f} E96={e9:+.4f} PK={pk:+.4f} RK={rk:+.4f} MB={mb:+.4f}"
    )

# Assert exact baseline parity
assert abs(results["00_bedrock_exp355"]["all_471"]["mrr25"] - 0.641771) < 2e-6, results["00_bedrock_exp355"]
assert abs(results["02_ref_07j_v90bench"]["e180_strict_unseen_217"]["mrr25"] - 0.711578) < 2e-6, results["02_ref_07j_v90bench"]
assert abs(results["02_ref_07j_v90bench"]["all_471"]["mrr25"] - 0.647692) < 2e-4, results["02_ref_07j_v90bench"]
assert abs(results["03_ref_07j_v91open_slot5"]["e180_strict_unseen_217"]["mrr25"] - 0.717723) < 2e-6, results["03_ref_07j_v91open_slot5"]
log("EXACT PARITY VERIFIED: 00_bedrock=0.641771, 07j_v90_E217=0.711578 & 07j_v91open_E217=0.717723!")

# Pure LOPO selection summaries across candidate pools
def run_lopo(pool_arms: list[str], panels: tuple[str, ...]) -> dict:
    chosen = {}
    held_rows = []
    base_held = []
    for ho in panels:
        tr = [p for p in panels if p != ho]
        best_arm = max(
            pool_arms,
            key=lambda a: sum(results[a]["per_panel"][p]["mrr25"] * results[a]["per_panel"][p]["n"] for p in tr)
            / sum(results[a]["per_panel"][p]["n"] for p in tr),
        )
        chosen[ho] = best_arm
        held_rows.extend([r for r in cached_471[best_arm] if r[0].startswith(f"{ho}:")])
        base_held.extend([r for r in base_rows_471 if r[0].startswith(f"{ho}:")])
    return {"chosen_by_fold": chosen, "summary_vs_bedrock": summarize_vs_base(held_rows, base_held)}


lopo_summaries = {
    "strict_zero_leak_v90_all5": run_lopo(
        [
            "02_ref_07j_v90bench", "A1a_drop_nlc_v90", "A3a_guarded_h1n1_s135_v90", "A3b_guarded_h1n1_s100_v90",
            "A3c_guarded_h1n1_s070_v90", "C0_phys_only_rho050", "C0b_phys_only_rho100",
            "C1a_v90_rho025", "C1b_v90_rho050", "C1c_v90_rho075", "C1d_v90_rho100", "C1e_v90_rho150", "C1f_v90_rho200",
            "D4_v90_strict_a0_rho025_gh1n1_s135", "D4b_v90_strict_rho100_gh1n1_s100",
        ],
        PANEL_ORDER,
    ),
    "v91_all5_with_leak_caveat": run_lopo(
        [
            "03_ref_07j_v91open_slot5", "A1b_drop_nlc_v91", "A3e_guarded_h1n1_s135_v91", "B1b_dm_v91_a0050",
            "C2a_eta025_rho000", "C2b_eta025_rho025", "C2c_eta025_rho050", "C2d_eta025_rho075", "C2e_eta025_rho100", "C2f_eta025_rho150",
            "C4a_v91_rho025", "C4b_v91_rho050", "C4c_v91_rho075",
            "D1_v91_a005_eta025_rho025", "D2_v91_a005_eta025_rho025_gh1n1_s135", "D3_v91_a005_eta025_rho050_gh1n1_s100",
            "D3b_v91_a005_eta025_rho075_gh1n1_s100", "D3c_v91_a005_eta025_rho100_gh1n1_s100",
        ],
        PANEL_ORDER,
    ),
    "strict_e217_v91_2panel": run_lopo(
        [
            "03_ref_07j_v91open_slot5", "A1b_drop_nlc_v91", "A3e_guarded_h1n1_s135_v91", "B1b_dm_v91_a0050",
            "C2a_eta025_rho000", "C2b_eta025_rho025", "C2c_eta025_rho050", "C2d_eta025_rho075", "C2e_eta025_rho100", "C2f_eta025_rho150",
            "C4a_v91_rho025", "C4b_v91_rho050", "C4c_v91_rho075",
            "D1_v91_a005_eta025_rho025", "D2_v91_a005_eta025_rho025_gh1n1_s135", "D3_v91_a005_eta025_rho050_gh1n1_s100",
            "D3b_v91_a005_eta025_rho075_gh1n1_s100", "D3c_v91_a005_eta025_rho100_gh1n1_s100",
        ],
        ("e180121", "e18096"),
    ),
}
log("LOPO v90 strict 5-panel:", json.dumps(lopo_summaries["strict_zero_leak_v90_all5"]))
log("LOPO v91 5-panel (caveat E217 strict):", json.dumps(lopo_summaries["v91_all5_with_leak_caveat"]))
log("LOPO v91 strict E217 2-panel:", json.dumps(lopo_summaries["strict_e217_v91_2panel"]))

# Paired head-to-head comparisons vs Slot #5 (03_ref_07j_v91open_slot5) and 01_ref_07i_v90bench
head_to_head = {}
for cmp_arm in (
    "A1b_drop_nlc_v91",
    "A2_exp355_plus_xfm_v91_only",
    "A3e_guarded_h1n1_s135_v91",
    "A3f_guarded_h1n1_s070_v91",
    "B1b_dm_v91_a0050",
    "C0_phys_only_rho050",
    "C0b_phys_only_rho100",
    "C1d_v90_rho100",
    "C1e_v90_rho150",
    "C2a_eta025_rho000",
    "C2b_eta025_rho025",
    "C2c_eta025_rho050",
    "C2d_eta025_rho075",
    "C2e_eta025_rho100",
    "C2f_eta025_rho150",
    "C4a_v91_rho025",
    "C4b_v91_rho050",
    "D1_v91_a005_eta025_rho025",
    "D2_v91_a005_eta025_rho025_gh1n1_s135",
    "D3_v91_a005_eta025_rho050_gh1n1_s100",
    "D3b_v91_a005_eta025_rho075_gh1n1_s100",
    "D3c_v91_a005_eta025_rho100_gh1n1_s100",
    "D4b_v90_strict_rho100_gh1n1_s100",
):
    vs_slot5 = summarize_vs_base(cached_471[cmp_arm], cached_471["03_ref_07j_v91open_slot5"])
    vs_e217_slot5 = summarize_vs_base(
        [r for r in cached_471[cmp_arm] if r[0].startswith(("e180121:", "e18096:"))],
        [r for r in cached_471["03_ref_07j_v91open_slot5"] if r[0].startswith(("e180121:", "e18096:"))],
    )
    head_to_head[f"{cmp_arm}_vs_slot5"] = {"all_471": vs_slot5, "e217": vs_e217_slot5}
    log(
        f"  [H2H vs Slot5] {cmp_arm:36s} | d471={vs_slot5['vs_base']['delta_mrr25']:+.6f} CI={vs_slot5['vs_base']['ci95']} "
        f"| dE217={vs_e217_slot5['vs_base']['delta_mrr25']:+.6f} CI={vs_e217_slot5['vs_base']['ci95']}"
    )

report = dict(
    status="VERIFIED_PHASE6A_5PANEL_CPU_ABLATION",
    rdkit_version=rdBase.rdkitVersion,
    competition_submission=False,
    note=(
        "e180_strict_unseen_217 (E180121+E18096, N=217) is 100% strictly zero-leak for Scorer v91; "
        "all 5 panels (N=471) are strictly zero-leak for v90_benchmark, ICE, GL, H1N1, NLC, SDR, tail4."
    ),
    census=census,
    experiments=results,
    head_to_head=head_to_head,
    lopo_summaries=lopo_summaries,
    elapsed_s=round(time.time() - T0, 2),
)
out_p = OUT / "phase6a_5panel_report.json"
out_b = (json.dumps(_json_sanitize(report), indent=2, allow_nan=False) + "\n").encode("utf-8")
out_p.write_bytes(out_b)
log("PHASE6A_DONE sha256:", hashlib.sha256(out_b).hexdigest(), "bytes:", len(out_b), "elapsed:", report["elapsed_s"])
'''


def build(out_dir: Path, owner: str = "zhuating", slug: str = "enveda-075-phase6a-5panel-cpu") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for fn in SOV_MODULES:
        raw = (HERE / fn).read_bytes()
        compile(raw, fn, "exec")
        embedded[fn] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    entry = f"EMBEDDED_SOV_MODULES = {embedded!r}\n\n" + PHASE6A_RUNNER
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
            "dmitriigluzdov/casmi26-natural-product-knowledge-table",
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
        ],
        "docker_image": CPU_IMAGE,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"id": meta["id"], "enable_gpu": meta["enable_gpu"], "run_bytes": len(entry), "out_dir": str(out_dir)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--owner", default="zhuating")
    ap.add_argument("--slug", default="enveda-075-phase6a-5panel-cpu")
    args = ap.parse_args()
    print(json.dumps(build(args.out, owner=args.owner, slug=args.slug), indent=2))
