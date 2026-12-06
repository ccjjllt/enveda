"""Phase-16 Zero-GPU Exact-Mass Bond-Cleavage Fragmentation Physics (`v97-FragPhys`) 5-Panel Ablation.

Runs on zhuating 4-core CPU (`enable_gpu: false`) across all 5 blind panels (N=471, plus strictly
zero-leak E217):
  1. Mandatory parity gate matching `075-v96-iso-top5-cpu-2026-12-04.json` to <2e-6 on
     A1b_drop_nlc_v91, N_D3c_noH_hyb2_b125_ri125_rm20, N_D3c_noH_hyb2_b125_ri125_rm20_pmid,
     and N_C1e_noH_g_b150_ri15_phm.
  2. Standalone `FragPhys` (`s_stein`, `s_int`, `s_1b`, `s_mix50`) Oracle audit on:
     - the 44 remaining E217 Rank 2..5 same-formula errors, and
     - all unlocked multi-isomer groups across all 5 panels (+ real vs wrong mean margin).
  3. Within-formula group-mass-conserving fusion (`gamma_frag * _codex_contrast(frag, sd)`),
     uncovered-only physics fallback (`frag_uncov_only=True`), and cross-formula likelihood `rho_frag`.
  4. Strict 5-Panel LOPO + Paired Bootstrap 95% CIs vs `v96b` champions + isolated `frag_wrong`
     & full `WRONG` negative controls.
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
    "frag_phys_magma.py",
)

V97_RUNNER = r'''"""Phase-16 Sovereign v97-FragPhys Zero-GPU 5-Panel Ablation."""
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
TMP = Path("/tmp/v97_fragphys")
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
FROZEN_MODEL_SDS = (1.419537, 1.501849, 6.241438, 5.024121)
FROZEN_PHYS_SDS = (0.104762, 0.120456)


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

import frag_phys_magma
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


# 3. Load sealed blind bridge features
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

# 4. Load CSV/JSON slates & collect ALL SMILES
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

# 6. 4-Core Parallel RDKit Featurization + Exact-Mass Fragment Table Building (BEFORE importing pyarrow/torch!)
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
            out.append((s, dig, "", "", "", None, None))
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
            frag_tbl = frag_phys_magma.build_fragment_mass_table(s)
            out.append((s, dig, raw_ik14, taut_ik14, fm, np.packbits(fp_arr), frag_tbl))
        except Exception:
            dig = "INVALID:" + hashlib.sha256(s.encode()).hexdigest()[:16]
            out.append((s, dig, "", "", "", None, None))
    return out


n_workers = min(4, os.cpu_count() or 4)
chunk_sz = max(128, len(smi_list) // (n_workers * 8) + 1)
chunks = [smi_list[i : i + chunk_sz] for i in range(0, len(smi_list), chunk_sz)]
smi_digest, smi_raw_ik14, smi_taut_ik14, smi_formula, smi_fp_packed, smi_frag_tbl = {}, {}, {}, {}, {}, {}
n_frag_ok = 0
with ProcessPoolExecutor(max_workers=n_workers) as pool:
    for res_chunk in pool.map(_worker_feat, chunks):
        for s, dig, raw_ik, taut_ik, fm, fp_p, f_tbl in res_chunk:
            smi_digest[s] = dig
            smi_raw_ik14[s] = raw_ik
            smi_taut_ik14[s] = taut_ik
            smi_formula[s] = fm
            smi_fp_packed[s] = fp_p
            smi_frag_tbl[s] = f_tbl
            if f_tbl is not None:
                n_frag_ok += 1
log(f"RDKit + FragPhys table featurization done in {time.time() - t_feat:.1f}s ({len(smi_digest)} SMILES, frag_ok={n_frag_ok})")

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
    pd_p["q_scans"] = {mid: frag_phys_magma.prepare_query_scans(recs) for mid, recs in pd_p["q_records"].items()}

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
FRAG_KINDS = ("stein", "int", "1b", "mix50")
frag_scores_real = {fk: {p: {} for p in PANEL_ORDER} for fk in FRAG_KINDS}
frag_scores_wrong = {fk: {p: {} for p in PANEL_ORDER} for fk in FRAG_KINDS}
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
        qr_sc, qw_sc = pd_p["q_scans"].get(mid, []), pd_p["q_scans"].get(w_mid, [])
        cu = cand_unions_by_panel[pname][mid]
        v1_scores_real[pname][mid] = score_kit_model(v1_net, v1_feat, v1_cfg, q_r, cu)
        v1_scores_wrong[pname][mid] = score_kit_model(v1_net, v1_feat, v1_cfg, q_w, cu)
        v80_scores_real[pname][mid] = score_kit_model(v80_net, v80_feat, v80_cfg, q_r, cu)
        v80_scores_wrong[pname][mid] = score_kit_model(v80_net, v80_feat, v80_cfg, q_w, cu)
        sc91_r = v91_scorer.score_candidates(qr_rec, cu)
        sc91_w = v91_scorer.score_candidates(qw_rec, cu)
        v91_scores_real[pname][mid] = {s: float(v) for s, v in zip(cu, sc91_r) if np.isfinite(v)}
        v91_scores_wrong[pname][mid] = {s: float(v) for s, v in zip(cu, sc91_w) if np.isfinite(v)}

        for is_w, scans, dst in ((False, qr_sc, frag_scores_real), (True, qw_sc, frag_scores_wrong)):
            d_st, d_in, d_1b, d_mx = {}, {}, {}, {}
            for s in cu:
                st, si, s1 = frag_phys_magma.score_query_against_table(smi_frag_tbl.get(s), scans)
                d_st[s] = st
                d_in[s] = si
                d_1b[s] = s1
                d_mx[s] = 0.5 * st + 0.5 * s1
            dst["stein"][pname][mid] = d_st
            dst["int"][pname][mid] = d_in
            dst["1b"][pname][mid] = d_1b
            dst["mix50"][pname][mid] = d_mx
log(f"Finished scoring 471 cases (v1/v80/v91 + FragPhys real/wrong) in {time.time() - t_sc:.1f}s")

v90_scores_real, v90_scores_wrong = {p: {} for p in PANEL_ORDER}, {p: {} for p in PANEL_ORDER}
for pname in PANEL_ORDER:
    for mid in sorted(panel_data[pname]["stock"].keys()):
        raw_c = panels_blind[pname][mid]["cands"]
        mr, mw = {}, {}
        for s in cand_unions_by_panel[pname][mid]:
            rec_d = raw_c.get(smi_digest.get(s, "")) or {}
            if rec_d.get("v90") is not None:
                mr[s] = float(rec_d["v90"])
            if rec_d.get("v90_w") is not None:
                mw[s] = float(rec_d["v90_w"])
        v90_scores_real[pname][mid] = mr
        v90_scores_wrong[pname][mid] = mw

# 8. Ground-Truth Binding (no H1N1 assets needed at all since all experiments are no-H1N1!)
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


# Precompute no-H1N1 slates for FragPhys pooled SDs & S0 parity
base_vtchk_exp355 = {p: {} for p in PANEL_ORDER}
pre_xfm_slates_noh = {p: {} for p in PANEL_ORDER}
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

        sl = vt_analog_agree.vt_tail_restore_list(vt_sl, bef, cutoff=4, key_fn=lambda s: smi_taut_ik14.get(s) or None)
        sl = apply_icegl_with_v91_fallback(sl, pd_p["ice_out"].get(mid, {}), pd_p["gl_out"].get(mid, {}))
        sl = apply_sdr_one(sl, v1_scores_real[pname][mid], v80_scores_real[pname][mid], restrict_set=ev_smiles_by_panel[pname].get(mid, set()), blend=0.15)
        pre_xfm_slates_noh[pname][mid] = sl[:25]
    log(f"Parity {pname}: vtchk_exp355={m_ok}/{len(pd_p['stock'])}")

s0_by_excl = {p: compute_s0_median_sigma_v91(base_vtchk_exp355, exclude_panel=p) for p in PANEL_ORDER}


def compute_lopo_frag_sds(exclude_panel: str | None = None) -> dict[str, float]:
    ss = {fk: 0.0 for fk in FRAG_KINDS}
    df = {fk: 0 for fk in FRAG_KINDS}
    for pname in PANEL_ORDER:
        if pname == exclude_panel:
            continue
        for mid, sl in pre_xfm_slates_noh[pname].items():
            b_rec = panels_blind[pname][mid]
            if float(b_rec["meta"].get("library_max") or 0.0) >= 0.80 or bool(b_rec["meta"].get("apex_hit")):
                continue
            grps: dict[str, list[int]] = {}
            for i, s in enumerate(sl):
                fm = smi_formula.get(s, "")
                if fm:
                    grps.setdefault(fm, []).append(i)
            for idxs in grps.values():
                if len(idxs) < 2:
                    continue
                for fk in FRAG_KINDS:
                    fmap = frag_scores_real[fk][pname][mid]
                    arr = np.asarray([_safe_float(fmap, sl[i]) for i in idxs], dtype=np.float64)
                    if np.isfinite(arr).all():
                        ss[fk] += float(np.sum((arr - float(arr.mean())) ** 2))
                        df[fk] += len(idxs) - 1
    return {fk: (math.sqrt(ss[fk] / df[fk]) if df[fk] > 0 and ss[fk] > 0 else 1.0) for fk in FRAG_KINDS}


lopo_frag_sds = {p: compute_lopo_frag_sds(exclude_panel=p) for p in PANEL_ORDER}
full_frag_sds = compute_lopo_frag_sds(exclude_panel=None)
log("Full pooled FragPhys SDs:", {k: round(v, 5) for k, v in full_frag_sds.items()})


def _codex_contrast(x: np.ndarray, sigma: float) -> np.ndarray:
    if len(x) < 2 or not np.isfinite(x).all() or not (0.0 < sigma < float("inf")):
        return np.zeros(len(x), dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return np.zeros(len(x), dtype=np.float64)
    rng = hi - lo
    return 4.0 * math.tanh(rng / (4.0 * sigma)) * ((x - lo) / rng - 0.5)


def apply_unified_v97_frag(
    top25_plus: list[str],
    top25_minus: list[str],
    lib_max: float,
    apex_hit: bool,
    v90_map: dict[str, float] | None,
    v91_map: dict[str, float] | None,
    ice_m: dict | None,
    gl_m: dict | None,
    frag_map: dict[str, float] | None,
    frag_sd: float,
    eta: float = 0.25,
    rho: float = 1.50,
    beta_iso: float = 1.25,
    iso_mode: str = "v97",   # "global" | "v97"
    iso_weights: tuple[float, float, float, float] | None = None,
    rho_iso: float = 1.25,
    alpha_glob: float = 0.50,
    r1_margin_iso: float | None = 0.20,
    iso_prior: str = "mid",
    gamma_frag: float = 0.0,
    frag_uncov_only: bool = False,
    rho_frag: float = 0.0,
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
    log_hm = np.log(np.maximum(hm, 1e-300))

    b90 = _bounded_tanh2_list([v90_map.get(s) if v90_map else None for s in top25_plus])
    b91 = _bounded_tanh2_list([v91_map.get(s) if v91_map else None for s in top25_plus])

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

    if frag_map and float(rho_frag) != 0.0:
        b_frag = _bounded_tanh2_list([frag_map.get(s) for s in top25_plus])
        if b_frag is not None:
            bf_arr = np.asarray(b_frag, dtype=np.float64)
            log_qL = np.asarray([math.log(max(float(q[i]) * float(L[i]), 1e-300)) for i in range(n)], dtype=np.float64)
            log_base_xfm = np.asarray([log_PG[gkey_of[i]] + log_qL[i] for i in range(n)], dtype=np.float64)
            lnorm_f = _logsumexp_arr(log_base_xfm + float(rho_frag) * bf_arr) - _logsumexp_arr(log_base_xfm)
            for i in range(n):
                L[i] *= math.exp(float(rho_frag) * float(bf_arr[i]) - lnorm_f)

    log_FG = {}
    sum_PG = sum(math.exp(v) for v in log_PG.values())
    sum_PG_FG = 0.0
    for gk, idxs in groups.items():
        fg = sum(float(q[k]) * float(L[k]) for k in idxs)
        log_FG[gk] = math.log(max(fg, 1e-300))
        sum_PG_FG += math.exp(log_PG[gk]) * fg
    assert abs(sum_PG_FG - sum_PG) <= 1e-6 * max(1.0, sum_PG)

    S0 = np.asarray([float(t[i]) + float(log_FG[gkey_of[i]]) for i in range(n)], dtype=np.float64)

    if iso_mode == "global":
        S = S0
    else:
        w_arr = np.asarray(iso_weights or (0.0, 0.0, float(eta), 1.0 - float(eta)), dtype=np.float64)
        w_sum = float(w_arr[w_arr > 0].sum())
        assert w_sum > 0
        if iso_prior == "hm":
            base_log_p = log_hm
        elif iso_prior == "mid":
            base_log_p = 0.5 * log_hp + 0.5 * log_hm
        elif iso_prior == "hp":
            base_log_p = log_hp
        else:
            raise ValueError(iso_prior)
        m_iso = m_val if r1_margin_iso is None else float(r1_margin_iso)
        exact_v95_prior = (iso_prior == "hp" and r1_margin_iso is None)
        p_iso_vec = base_log_p.copy()
        p_iso_vec[0] += m_iso

        raw90 = np.asarray([_safe_float(v90_map, s) for s in top25_plus], dtype=np.float64)
        raw91 = np.asarray([_safe_float(v91_map, s) for s in top25_plus], dtype=np.float64)
        phys_mat = np.column_stack([
            [_safe_float(ice_m, s) for s in top25_plus],
            [_safe_float(gl_m, s) for s in top25_plus],
        ])
        frag_vec = np.asarray([_safe_float(frag_map, s) for s in top25_plus], dtype=np.float64)

        S = np.empty(n, dtype=np.float64)
        for gk, idxs in groups.items():
            g = np.asarray(idxs, dtype=int)
            if len(g) == 1:
                S[g] = S0[g]
                continue

            if float(alpha_glob) >= 1.0:
                neural = d[g]
            else:
                neural_c = np.zeros(len(g), dtype=np.float64)
                if w_arr[2] > 0:
                    neural_c += (w_arr[2] / w_sum) * _codex_contrast(raw90[g], FROZEN_MODEL_SDS[2])
                if w_arr[3] > 0:
                    neural_c += (w_arr[3] / w_sum) * _codex_contrast(raw91[g], FROZEN_MODEL_SDS[3])
                neural = (1.0 - float(alpha_glob)) * neural_c + float(alpha_glob) * d[g]

            x = phys_mat[g]
            mask = np.isfinite(x)
            pats = {}
            for row_i in range(len(g)):
                pats.setdefault((bool(mask[row_i, 0]), bool(mask[row_i, 1])), []).append(row_i)
            has_icegl_pair = any((hi or hg) and len(p_rows) >= 2 for (hi, hg), p_rows in pats.items())

            f_frag = np.zeros(len(g), dtype=np.float64)
            if frag_map is not None and float(gamma_frag) != 0.0:
                if (not frag_uncov_only) or (not has_icegl_pair):
                    f_frag = _codex_contrast(frag_vec[g], float(frag_sd))

            p_g = S0[g] if exact_v95_prior else p_iso_vec[g]
            a = p_g + float(beta_iso) * neural + float(gamma_frag) * f_frag
            logb = a - _logsumexp_arr(a)
            u = logb.copy()

            if float(rho_iso) != 0.0:
                for (hi, hg), p_rows in pats.items():
                    if not (hi or hg) or len(p_rows) < 2:
                        continue
                    idx_a = np.asarray(p_rows, dtype=int)
                    if hi and hg:
                        ci = _codex_contrast(x[idx_a, 0], FROZEN_PHYS_SDS[0])
                        cg = _codex_contrast(x[idx_a, 1], FROZEN_PHYS_SDS[1])
                        f_phys = 0.5 * (ci + cg)
                    elif hi:
                        f_phys = _codex_contrast(x[idx_a, 0], FROZEN_PHYS_SDS[0])
                    else:
                        f_phys = _codex_contrast(x[idx_a, 1], FROZEN_PHYS_SDS[1])
                    h = logb[idx_a] + float(rho_iso) * f_phys
                    lse_blk = _logsumexp_arr(logb[idx_a])
                    u[idx_a] = h - _logsumexp_arr(h) + lse_blk
                    assert abs(float(np.sum(np.exp(u[idx_a]))) - math.exp(lse_blk)) <= 1e-9

            lse_g = _logsumexp_arr(S0[g])
            S[g] = lse_g + u
            mass_new = float(np.sum(np.exp(S[g])))
            mass_ref = math.exp(lse_g)
            assert abs(mass_new - mass_ref) <= 1e-8 * max(1.0, mass_ref)

    order = sorted(range(n), key=lambda i: (-float(S[i]), i))
    return [top25_plus[i] for i in order], {"S": S, "order": order}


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


def summarize_vs_base(rows: list[tuple], base_rows: list[tuple], n_boot: int = 4000, seed: int = 20261204) -> dict:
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


def run_v97_cfg(
    alpha_fb: float = 0.05,
    xfm_enabled: bool = True,
    eta: float = 0.25,
    rho: float = 1.50,
    beta_iso: float = 1.25,
    iso_mode: str = "v97",
    iso_weights: tuple[float, float, float, float] = (0.0, 0.0, 0.25, 0.75),
    rho_iso: float = 1.25,
    alpha_glob: float = 0.50,
    r1_margin_iso: float | None = 0.20,
    iso_prior: str = "mid",
    frag_kind: str = "stein",
    gamma_frag: float = 0.0,
    frag_uncov_only: bool = False,
    rho_frag: float = 0.0,
    frag_wrong: bool = False,
    wrong: bool = False,
) -> dict[str, dict[str, list[str]]]:
    out = {p: {} for p in PANEL_ORDER}
    for pname in PANEL_ORDER:
        pd_p = panel_data[pname]
        mids = sorted(pd_p["stock"].keys())
        s0_p = s0_by_excl[pname]
        f_sd = lopo_frag_sds[pname][frag_kind]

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
            sl = vt_analog_agree.vt_tail_restore_list(sl, orig_bef, cutoff=4, key_fn=lambda s: smi_taut_ik14.get(s) or None)
            pre_29b_sl = list(sl)

            q_id = w_mid if wrong else mid
            ice_use = pd_p["ice_out"].get(q_id, {})
            gl_use = pd_p["gl_out"].get(q_id, {})
            v1_use = v1_scores_wrong[pname][mid] if wrong else v1_scores_real[pname][mid]
            v80_use = v80_scores_wrong[pname][mid] if wrong else v80_scores_real[pname][mid]
            v90_use = v90_scores_wrong[pname][mid] if wrong else v90_scores_real[pname][mid]
            v91_use = v91_scores_wrong[pname][mid] if wrong else v91_scores_real[pname][mid]
            frag_use = frag_scores_wrong[frag_kind][pname][mid] if (wrong or frag_wrong) else frag_scores_real[frag_kind][pname][mid]

            sl = apply_icegl_with_v91_fallback(sl, ice_use, gl_use, v91_map=v91_use, alpha_fb=alpha_fb, s0=s0_p)
            sl = apply_sdr_one(sl, v1_use, v80_use, restrict_set=ev_smiles_by_panel[pname].get(mid, set()), blend=0.15)

            if xfm_enabled:
                sl, _ = apply_unified_v97_frag(
                    sl, pre_29b_sl, lib_max=lib_max, apex_hit=apex_hit,
                    v90_map=v90_use, v91_map=v91_use, ice_m=ice_use, gl_m=gl_use,
                    frag_map=frag_use, frag_sd=f_sd, eta=eta, rho=rho, beta_iso=beta_iso,
                    iso_mode=iso_mode, iso_weights=iso_weights, rho_iso=rho_iso,
                    alpha_glob=alpha_glob, r1_margin_iso=r1_margin_iso, iso_prior=iso_prior,
                    gamma_frag=gamma_frag, frag_uncov_only=frag_uncov_only, rho_frag=rho_frag,
                )
            out[pname][mid] = sl[:25]
    return out


W_D3C = (0.0, 0.0, 0.25, 0.75)
W_C1E = (0.0, 0.0, 1.00, 0.00)

V96_PMID = dict(alpha_fb=0.05, eta=0.25, rho=1.50, iso_mode="v97", iso_weights=W_D3C, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid")
V96_HP = dict(alpha_fb=0.05, eta=0.25, rho=1.50, iso_mode="v97", iso_weights=W_D3C, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="hp")
V96_C1E = dict(alpha_fb=0.00, eta=1.00, rho=1.50, iso_mode="v97", iso_weights=W_C1E, beta_iso=1.50, rho_iso=1.50, alpha_glob=1.00, r1_margin_iso=None, iso_prior="hm")

EXPS: dict[str, dict] = {
    # 0. Mandatory v96b Parity Anchors
    "A1b_drop_nlc_v91": dict(alpha_fb=0.0, eta=0.0, rho=0.0, beta_iso=0.0, iso_mode="global", r1_margin_iso=None, iso_prior="hp"),
    "V96_pmid": dict(**V96_PMID),
    "V96_hp": dict(**V96_HP),
    "V96_C1e_v90only": dict(**V96_C1E),
}

# 1. Within-formula FragPhys sweep on V96_pmid
for fk in FRAG_KINDS:
    for gf, gtag in [(0.15, "g15"), (0.30, "g30"), (0.50, "g50"), (0.75, "g75"), (1.00, "g100")]:
        EXPS[f"V97_pmid_{fk}_{gtag}"] = dict(**V96_PMID, frag_kind=fk, gamma_frag=gf)

# 2. Within-formula FragPhys on V96_hp & V96_C1e (v90-only)
for fk in ("stein", "1b", "mix50"):
    for gf, gtag in [(0.25, "g25"), (0.50, "g50"), (0.75, "g75")]:
        EXPS[f"V97_hp_{fk}_{gtag}"] = dict(**V96_HP, frag_kind=fk, gamma_frag=gf)
        EXPS[f"V97_C1e_{fk}_{gtag}"] = dict(**V96_C1E, frag_kind=fk, gamma_frag=gf)

# 3. Uncovered-only FragPhys fallback (targeting neg-mode & rare adducts missing ICE+GL)
for fk in ("stein", "1b"):
    for gf, gtag in [(0.25, "g25"), (0.50, "g50"), (0.75, "g75")]:
        EXPS[f"V97_pmid_uncov_{fk}_{gtag}"] = dict(**V96_PMID, frag_kind=fk, gamma_frag=gf, frag_uncov_only=True)
        EXPS[f"V97_hp_uncov_{fk}_{gtag}"] = dict(**V96_HP, frag_kind=fk, gamma_frag=gf, frag_uncov_only=True)

# 4. Cross-formula FragPhys likelihood rho_frag
for rf, rtag in [(0.25, "rf25"), (0.50, "rf50")]:
    EXPS[f"V97_pmid_stein_{rtag}"] = dict(**V96_PMID, frag_kind="stein", rho_frag=rf)
    EXPS[f"V97_pmid_stein_g50_{rtag}"] = dict(**V96_PMID, frag_kind="stein", gamma_frag=0.50, rho_frag=rf)
    EXPS[f"V97_C1e_stein_g50_{rtag}"] = dict(**V96_C1E, frag_kind="stein", gamma_frag=0.50, rho_frag=rf)

# 5. Isolated FragPhys WRONG controls & Full WRONG controls
EXPS["V97_pmid_stein_g50_FRAGWRONG"] = dict(**V96_PMID, frag_kind="stein", gamma_frag=0.50, frag_wrong=True)
EXPS["V97_pmid_1b_g50_FRAGWRONG"] = dict(**V96_PMID, frag_kind="1b", gamma_frag=0.50, frag_wrong=True)
EXPS["V97_pmid_stein_g50_WRONG"] = dict(**V96_PMID, frag_kind="stein", gamma_frag=0.50, wrong=True)
EXPS["V97_C1e_stein_g50_FRAGWRONG"] = dict(**V96_C1E, frag_kind="stein", gamma_frag=0.50, frag_wrong=True)

log(f"Running {len(EXPS)} v97 experiments...")
base_rows_471 = base_rows_e217 = None
cached_471: dict[str, list[tuple]] = {}
results: dict[str, dict] = {}
all_slates: dict[str, dict] = {}

for name, cfg in EXPS.items():
    sl_p = run_v97_cfg(**cfg)
    if name in ("V96_pmid", "V96_hp", "V96_C1e_v90only") or (not name.endswith(("WRONG",))):
        all_slates[name] = sl_p
    r471 = build_eval_rows(sl_p, PANEL_ORDER)
    r217 = [r for r in r471 if r[0].startswith(("e180121:", "e18096:"))]
    cached_471[name] = r471
    if base_rows_471 is None:
        base_rows_471, base_rows_e217 = r471, r217
    pp = {
        p: summarize_vs_base([r for r in r471 if r[0].startswith(f"{p}:")], [r for r in base_rows_471 if r[0].startswith(f"{p}:")], n_boot=1000)
        for p in PANEL_ORDER
    }
    res = dict(all_471=summarize_vs_base(r471, base_rows_471), e180_strict_unseen_217=summarize_vs_base(r217, base_rows_e217), per_panel=pp)
    results[name] = res
    log(f"{name:34s} | 471={res['all_471']['mrr25']:.6f} T1={res['all_471']['top1']} | E217={res['e180_strict_unseen_217']['mrr25']:.6f} T1={res['e180_strict_unseen_217']['top1']} | MB={pp['mb110']['mrr25']:.4f} | RK={pp['riken80']['mrr25']:.4f}")

# Strict Parity Assertions (< 2e-6 vs 075-v96-iso-top5-cpu-2026-12-04.json)
assert abs(results["A1b_drop_nlc_v91"]["all_471"]["mrr25"] - 0.651378) < 2e-6, results["A1b_drop_nlc_v91"]
assert abs(results["A1b_drop_nlc_v91"]["e180_strict_unseen_217"]["mrr25"] - 0.717723) < 2e-6, results["A1b_drop_nlc_v91"]
assert abs(results["V96_hp"]["all_471"]["mrr25"] - 0.671837) < 2e-6, results["V96_hp"]
assert abs(results["V96_hp"]["e180_strict_unseen_217"]["mrr25"] - 0.738776) < 2e-6, results["V96_hp"]
assert abs(results["V96_pmid"]["all_471"]["mrr25"] - 0.670825) < 2e-6, results["V96_pmid"]
assert abs(results["V96_pmid"]["e180_strict_unseen_217"]["mrr25"] - 0.740323) < 2e-6, results["V96_pmid"]
assert abs(results["V96_C1e_v90only"]["all_471"]["mrr25"] - 0.667197) < 2e-6, results["V96_C1e_v90only"]
assert abs(results["V96_C1e_v90only"]["e180_strict_unseen_217"]["mrr25"] - 0.738018) < 2e-6, results["V96_C1e_v90only"]
log("EXACT V96B PARITY VERIFIED (<2e-6)!")


# Standalone FragPhys Diagnostic Audit
def standalone_frag_audit(sl_p: dict[str, dict[str, list[str]]]) -> dict[str, Any]:
    e217_r25_oracle = {k: [0, 0] for k in ("stein", "int", "1b", "mix50", "v91", "GL", "ICE")}
    all_unlocked_iso_oracle = {k: [0, 0] for k in ("stein", "int", "1b", "mix50", "v91", "GL", "ICE")}
    real_vs_wrong_diffs = {fk: [] for fk in FRAG_KINDS}
    for pname in PANEL_ORDER:
        pd_p = panel_data[pname]
        for mid in sorted(pd_p["stock"].keys()):
            b_rec = panels_blind[pname][mid]
            if float(b_rec["meta"].get("library_max") or 0.0) >= 0.80 or bool(b_rec["meta"].get("apex_hit")):
                continue
            t_dig, _ = truths[pname][mid]
            sl = sl_p[pname][mid][:25]
            t_smi = next((s for s in sl if smi_digest.get(s) == t_dig), None)
            if t_smi:
                for fk in FRAG_KINDS:
                    rv = frag_scores_real[fk][pname][mid].get(t_smi, 0.0)
                    wv = frag_scores_wrong[fk][pname][mid].get(t_smi, 0.0)
                    real_vs_wrong_diffs[fk].append(rv - wv)
            digs = smis_to_digs(sl)
            r, _ = rr25(digs, t_dig)
            if not t_smi:
                continue
            t_fm = smi_formula.get(t_smi, "")
            same_cands = [s for s in sl if t_fm and smi_formula.get(s, "") == t_fm] if t_fm else []
            if len(same_cands) < 2:
                continue
            sig_maps = {
                "stein": frag_scores_real["stein"][pname][mid],
                "int": frag_scores_real["int"][pname][mid],
                "1b": frag_scores_real["1b"][pname][mid],
                "mix50": frag_scores_real["mix50"][pname][mid],
                "v91": v91_scores_real[pname][mid],
                "GL": pd_p["gl_out"].get(mid, {}),
                "ICE": pd_p["ice_out"].get(mid, {}),
            }
            for sk, smap in sig_maps.items():
                scored = [( _safe_float(smap, s), i, s) for i, s in enumerate(same_cands) if math.isfinite(_safe_float(smap, s))]
                if len(scored) >= 2 and any(smi_digest.get(s) == t_dig for _, _, s in scored):
                    all_unlocked_iso_oracle[sk][1] += 1
                    best_s = max(scored, key=lambda x: (x[0], -x[1]))[2]
                    if smi_digest.get(best_s) == t_dig:
                        all_unlocked_iso_oracle[sk][0] += 1
            if pname in ("e180121", "e18096") and 2 <= r <= 5:
                cands5 = sl[:5]
                for sk, smap in sig_maps.items():
                    scored = [(_safe_float(smap, s), i, s) for i, s in enumerate(cands5) if math.isfinite(_safe_float(smap, s))]
                    if len(scored) >= 2 and any(smi_digest.get(s) == t_dig for _, _, s in scored):
                        e217_r25_oracle[sk][1] += 1
                        best_s = max(scored, key=lambda x: (x[0], -x[1]))[2]
                        if smi_digest.get(best_s) == t_dig:
                            e217_r25_oracle[sk][0] += 1
    return {
        "e217_44_r25_oracle": {k: dict(hits=v[0], covered=v[1], rate=round(v[0] / v[1], 4) if v[1] else 0.0) for k, v in e217_r25_oracle.items()},
        "all_unlocked_same_formula_oracle": {k: dict(hits=v[0], covered=v[1], rate=round(v[0] / v[1], 4) if v[1] else 0.0) for k, v in all_unlocked_iso_oracle.items()},
        "real_minus_wrong_truth_mean": {fk: round(float(np.mean(vs)), 6) if vs else 0.0 for fk, vs in real_vs_wrong_diffs.items()},
        "real_gt_wrong_rate": {fk: round(float(np.mean([d > 0 for d in vs])), 4) if vs else 0.0 for fk, vs in real_vs_wrong_diffs.items()},
    }


frag_diagnostic = standalone_frag_audit(all_slates["V96_pmid"])

pmid_pool = ["V96_pmid"] + [n for n in EXPS if n.startswith("V97_pmid_") and not n.endswith("WRONG")]
hp_pool = ["V96_hp"] + [n for n in EXPS if n.startswith("V97_hp_") and not n.endswith("WRONG")]
c1e_pool = ["V96_C1e_v90only"] + [n for n in EXPS if n.startswith("V97_C1e_") and not n.endswith("WRONG")]

best_pmid_e217 = max(pmid_pool, key=lambda n: (results[n]["e180_strict_unseen_217"]["mrr25"], results[n]["all_471"]["mrr25"]))
best_pmid_471 = max(pmid_pool, key=lambda n: (results[n]["all_471"]["mrr25"], results[n]["e180_strict_unseen_217"]["mrr25"]))
best_hp_471 = max(hp_pool, key=lambda n: (results[n]["all_471"]["mrr25"], results[n]["e180_strict_unseen_217"]["mrr25"]))
best_c1e_e217 = max(c1e_pool, key=lambda n: (results[n]["e180_strict_unseen_217"]["mrr25"], results[n]["all_471"]["mrr25"]))

head_to_head = {}
for cand, ref in (
    (best_pmid_e217, "V96_pmid"),
    (best_pmid_471, "V96_pmid"),
    (best_hp_471, "V96_hp"),
    (best_c1e_e217, "V96_C1e_v90only"),
    ("V97_pmid_stein_g50_FRAGWRONG", "V96_pmid"),
    ("V97_pmid_1b_g50_FRAGWRONG", "V96_pmid"),
):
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
        f"vs_{ref_key}": summarize_vs_base(aligned, ref_rows),
        f"e217_vs_{ref_key}": summarize_vs_base(
            [r for r in aligned if r[0].startswith(("e180121:", "e18096:"))],
            [r for r in ref_rows if r[0].startswith(("e180121:", "e18096:"))],
        ),
    }


lopo_summaries = {
    "strict_v97_pmid": run_lopo(pmid_pool, "V96_pmid"),
    "strict_v97_hp": run_lopo(hp_pool, "V96_hp"),
    "strict_v97_c1e": run_lopo(c1e_pool, "V96_C1e_v90only"),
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
    status="VERIFIED_V97_FRAGPHYS_CPU",
    rdkit_version=rdBase.rdkitVersion,
    competition_submission=False,
    full_frag_sds=full_frag_sds,
    frag_diagnostic=frag_diagnostic,
    leaders=dict(best_pmid_e217=best_pmid_e217, best_pmid_471=best_pmid_471, best_hp_471=best_hp_471, best_c1e_e217=best_c1e_e217),
    experiments=results,
    head_to_head=head_to_head,
    lopo_summaries=lopo_summaries,
    elapsed_s=round(time.time() - T0, 2),
)
out_p = OUT / "v97_fragphys_cpu.json"
out_b = (json.dumps(_json_sanitize(report), indent=2, allow_nan=False) + "\n").encode("utf-8")
out_p.write_bytes(out_b)
log("V97_FRAGPHYS_DONE bytes:", len(out_b), "elapsed:", report["elapsed_s"])
'''


def build(out_dir: Path, owner: str = "zhuating", slug: str = "enveda-075-v97-fragphys-cpu") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for fn in SOV_MODULES:
        raw = (HERE / fn).read_bytes()
        compile(raw, fn, "exec")
        embedded[fn] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    entry = f"EMBEDDED_SOV_MODULES = {embedded!r}\n\n" + V97_RUNNER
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
    assert meta["enable_gpu"] is False and meta["enable_tpu"] is False and meta["enable_internet"] is False
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"id": meta["id"], "enable_gpu": meta["enable_gpu"], "run_bytes": len(entry), "out_dir": str(out_dir)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--owner", default="zhuating")
    ap.add_argument("--slug", default="enveda-075-v97-fragphys-cpu")
    args = ap.parse_args()
    print(json.dumps(build(args.out, owner=args.owner, slug=args.slug), indent=2))
