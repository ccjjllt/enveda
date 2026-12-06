"""Phase-17 Zero-Drift Production-Parity Verification (`v97b-prod-parity`, 0.00h GPU, 4-core CPU).

Directly exercises production `xfm_bayes_post.apply_unified_xfm_bayes` and
`xfm_bayes_post.apply_cond_dp_deep_pool` + `frag_phys_magma` across all 5 blind panels
(N=471 + strictly zero-leak E217 + e004 deep ranks 26..50):
  1. Verifies ZERO drift (<2e-6) against offline `075-v97-fragphys-cpu-2026-12-04.json`.
  2. Tests combined Wave-4 production stacks (`rho_frag` + `gamma_frag` + `CondDP`) on
     `V97_pmid`, `V97_hp`, and strictly zero-leak `v90`-only `V97_C1e`.
  3. Verifies strict 5-panel LOPO (with paired bootstrap 95% CIs vs `A1b_drop_nlc_v91` and
     `V96_pmid`) and negative controls (`FRAGWRONG` and full `WRONG`).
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

V97B_RUNNER = r'''"""Phase-17 Sovereign v97b Zero-Drift Production-Parity Verification."""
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
TMP = Path("/tmp/v97b_prod_parity")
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

import frag_phys_magma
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

# 4. Load CSV/JSON slates & collect ALL SMILES (including e004 deep 26..50)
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

# 6. 4-Core Parallel RDKit Featurization + Exact-Mass Fragment Table Building (BEFORE pyarrow/torch!)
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
smi_digest, smi_taut_ik14, smi_formula, smi_fp_packed, smi_frag_tbl = {}, {}, {}, {}, {}
with ProcessPoolExecutor(max_workers=n_workers) as pool:
    for res_chunk in pool.map(_worker_feat, chunks):
        for s, dig, _raw_ik, taut_ik, fm, fp_p, f_tbl in res_chunk:
            smi_digest[s] = dig
            smi_taut_ik14[s] = taut_ik
            smi_formula[s] = fm
            smi_fp_packed[s] = fp_p
            smi_frag_tbl[s] = f_tbl
log(f"RDKit + FragPhys table featurization done in {time.time() - t_feat:.1f}s ({len(smi_digest)} SMILES)")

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
frag_stein_real, frag_stein_wrong = {p: {} for p in PANEL_ORDER}, {p: {} for p in PANEL_ORDER}
frag_1b_real, frag_1b_wrong = {p: {} for p in PANEL_ORDER}, {p: {} for p in PANEL_ORDER}
cand_unions_by_panel = {p: {} for p in PANEL_ORDER}
deep_pool_by_panel = {p: {} for p in PANEL_ORDER}

for pname in PANEL_ORDER:
    pd_p = panel_data[pname]
    for mid in sorted(pd_p["stock"].keys()):
        d_ent = deep_r1.get(pname, {}).get(mid)
        deep_smis, dv90_r, dv90_w = [], {}, {}
        if d_ent:
            for c in d_ent["cands"]:
                if c[1] is None and c[2] is not None and 26 <= int(c[2]) <= 50:
                    sc_s = str(c[0])
                    deep_smis.append(sc_s)
                    if c[4] is not None:
                        dv90_r[sc_s] = float(c[4])
                    if c[5] is not None:
                        dv90_w[sc_s] = float(c[5])
        deep_pool_by_panel[pname][mid] = (deep_smis, dv90_r, dv90_w)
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

        d_st_r, d_1b_r, d_st_w, d_1b_w = {}, {}, {}, {}
        for s in cu:
            tbl = smi_frag_tbl.get(s)
            st, _si, s1 = frag_phys_magma.score_query_against_table(tbl, qr_sc)
            d_st_r[s], d_1b_r[s] = st, s1
            stw, _siw, s1w = frag_phys_magma.score_query_against_table(tbl, qw_sc)
            d_st_w[s], d_1b_w[s] = stw, s1w
        frag_stein_real[pname][mid] = d_st_r
        frag_1b_real[pname][mid] = d_1b_r
        frag_stein_wrong[pname][mid] = d_st_w
        frag_1b_wrong[pname][mid] = d_1b_w
log(f"Finished scoring 471 cases (+e004 D=50 deep pool) in {time.time() - t_sc:.1f}s")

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

# 8. Ground-Truth Binding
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


# 9. Helpers & Production Pipeline Runner
def smis_to_digs(smis: list[str]) -> list[str]:
    seen, out = set(), []
    for s in smis:
        dg = smi_digest.get(s)
        if dg and dg not in seen:
            seen.add(dg); out.append(dg)
    return out[:25]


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


base_vtchk_exp355 = {p: {} for p in PANEL_ORDER}
for pname in PANEL_ORDER:
    pd_p = panel_data[pname]
    for mid in sorted(pd_p["stock"].keys()):
        bef = pd_p["before"][mid]
        rec = pd_p["vt_records"].get(mid)
        vt_sl = (vt_merge_aligned(bef, bef, rec, VT_RULE) if (mid in pd_p["vtchk_routed"] and rec is not None) else list(bef)) if pname != "mb110" else list(pd_p["stock"][mid])
        base_vtchk_exp355[pname][mid] = apply_icegl_with_v91_fallback(vt_sl, pd_p["ice_out"].get(mid, {}), pd_p["gl_out"].get(mid, {}))
s0_by_excl = {p: compute_s0_median_sigma_v91(base_vtchk_exp355, exclude_panel=p) for p in PANEL_ORDER}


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


def run_prod_cfg(
    alpha_fb: float = 0.05,
    xfm_enabled: bool = True,
    v90_only: bool = False,
    eta: float = 0.25,
    rho: float = 1.50,
    beta_iso: float = 1.25,
    rho_iso: float = 1.25,
    alpha_glob: float = 0.50,
    r1_margin_iso: float | None = 0.20,
    iso_prior: str = "mid",
    rho_frag: float = 0.0,
    gamma_frag: float = 0.0,
    frag_kind: str = "stein",
    frag_uncov_only: bool = False,
    enable_cond_dp: bool = False,
    frag_wrong: bool = False,
    wrong: bool = False,
) -> tuple[dict[str, dict[str, list[str]]], dict]:
    out = {p: {} for p in PANEL_ORDER}
    diag = Counter()
    frag_sd_val = float(xfm_bayes_post.DEFAULT_FRAG_SDS[frag_kind])

    for pname in PANEL_ORDER:
        pd_p = panel_data[pname]
        s0_p = s0_by_excl[pname]
        mids = sorted(pd_p["stock"].keys())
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

            if frag_kind == "1b":
                f_use = frag_1b_wrong[pname][mid] if (wrong or frag_wrong) else frag_1b_real[pname][mid]
            else:
                # For stein + uncov/gamma ablation (`rf50` uses stein cross-formula + optional `1b` within-formula)
                f_use = frag_stein_wrong[pname][mid] if (wrong or frag_wrong) else frag_stein_real[pname][mid]

            sl = apply_icegl_with_v91_fallback(sl, ice_use, gl_use, v91_map=v91_use, alpha_fb=alpha_fb, s0=s0_p)
            sl = apply_sdr_one(sl, v1_use, v80_use, restrict_set=ev_smiles_by_panel[pname].get(mid, set()), blend=0.15)

            if xfm_enabled:
                fms = [smi_formula.get(s, "") for s in sl]
                if v90_only:
                    s1_map, s2_map = v90_use, None
                    s1_sd, s2_sd = xfm_bayes_post.DEFAULT_SCORER2_SD, xfm_bayes_post.DEFAULT_SCORER2_SD
                    eff_eta = 0.0
                else:
                    s1_map, s2_map = v91_use, v90_use
                    s1_sd, s2_sd = xfm_bayes_post.DEFAULT_SCORER1_SD, xfm_bayes_post.DEFAULT_SCORER2_SD
                    eff_eta = eta

                sl, xinfo = xfm_bayes_post.apply_unified_xfm_bayes(
                    sl, pre_29b_sl, fms,
                    library_max=lib_max, apex_hit=apex_hit,
                    v1_scores=s1_map, v2_scores=s2_map,
                    ice_m=ice_use, gl_m=gl_use,
                    eta=eff_eta, rho=rho, beta_iso=beta_iso, rho_iso=rho_iso,
                    alpha_glob=alpha_glob, r1_margin_iso=r1_margin_iso, iso_prior=iso_prior,
                    scorer1_sd=s1_sd, scorer2_sd=s2_sd,
                    frag_scores=f_use, rho_frag=rho_frag, gamma_frag=gamma_frag,
                    frag_uncov_only=frag_uncov_only, frag_sd=frag_sd_val,
                )

                if enable_cond_dp and xinfo.get("S_ordered") is not None:
                    deep_smis, dv90_r, dv90_w = deep_pool_by_panel[pname][mid]
                    dv90 = dv90_w if wrong else dv90_r
                    if deep_smis:
                        s2_dp = {**v90_use, **dv90} if not v90_only else None
                        s1_dp = ({**v90_use, **dv90} if v90_only else v91_use)
                        seen_digs = {smi_digest.get(s) for s in sl if smi_digest.get(s)}
                        dedup_deep = []
                        for ds in deep_smis:
                            dg = smi_digest.get(ds)
                            if dg and dg not in seen_digs:
                                seen_digs.add(dg)
                                dedup_deep.append(ds)
                        fmap_dp = {s: smi_formula.get(s, "") for s in sl + dedup_deep}
                        sl, dp_d = xfm_bayes_post.apply_cond_dp_deep_pool(
                            sl, xinfo["S_ordered"], dedup_deep, fmap_dp,
                            v1_scores=s1_dp, v2_scores=s2_dp, eta=eff_eta,
                            eta_same=1.0, tau_new=1.5,
                            library_max=lib_max, apex_hit=apex_hit,
                        )
                        diag["dp_ins"] += int(dp_d.get("ins", 0))
                        if dp_d.get("ins", 0) > 0:
                            diag["dp_mols"] += 1
            out[pname][mid] = sl[:25]
    return out, dict(diag)


EXPS: dict[str, dict] = {
    # 0. Exact Production Parity Anchors (matching offline v96b / v97 to <2e-6)
    "A1b_drop_nlc_v91": dict(alpha_fb=0.0, xfm_enabled=False),
    "V96_pmid": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid"),
    "V96_hp": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="hp"),
    "V97_pmid_rf50": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid", rho_frag=0.50, frag_kind="stein"),
    "V96_C1e": dict(alpha_fb=0.00, v90_only=True, rho=1.50, beta_iso=1.50, rho_iso=1.50, alpha_glob=1.00, r1_margin_iso=None, iso_prior="hm"),

    # 1. Cross-formula rho_frag sweep & combinations on V97_pmid
    "V97_pmid_rf75": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid", rho_frag=0.75, frag_kind="stein"),
    "V97_pmid_rf100": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid", rho_frag=1.00, frag_kind="stein"),
    "V97_pmid_rf50_1bg50": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid", rho_frag=0.50, gamma_frag=0.50, frag_kind="1b"),
    "V97_pmid_rf50_1bg100": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid", rho_frag=0.50, gamma_frag=1.00, frag_kind="1b"),
    "V97_pmid_rf50_uncov50": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid", rho_frag=0.50, gamma_frag=0.50, frag_kind="stein", frag_uncov_only=True),

    # 2. Combined with production CondDP (`e004_candidate_inputs.json` ranks 26..50)
    "V97_pmid_rf50_cond": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid", rho_frag=0.50, frag_kind="stein", enable_cond_dp=True),
    "V97_pmid_rf50_1bg50_cond": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid", rho_frag=0.50, gamma_frag=0.50, frag_kind="1b", enable_cond_dp=True),
    "V97_pmid_rf50_1bg100_cond": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid", rho_frag=0.50, gamma_frag=1.00, frag_kind="1b", enable_cond_dp=True),
    "V97_pmid_rf50_uncov50_cond": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid", rho_frag=0.50, gamma_frag=0.50, frag_kind="stein", frag_uncov_only=True, enable_cond_dp=True),

    # 3. Wave-4 hp Pareto & strictly zero-leak v90-only C1e combinations
    "V97_hp_rf50": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="hp", rho_frag=0.50, frag_kind="stein"),
    "V97_hp_rf50_cond": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="hp", rho_frag=0.50, frag_kind="stein", enable_cond_dp=True),
    "V97_hp_rf50_1bg50_cond": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="hp", rho_frag=0.50, gamma_frag=0.50, frag_kind="1b", enable_cond_dp=True),
    "V97_C1e_rf50": dict(alpha_fb=0.00, v90_only=True, rho=1.50, beta_iso=1.50, rho_iso=1.50, alpha_glob=1.00, r1_margin_iso=None, iso_prior="hm", rho_frag=0.50, frag_kind="stein"),
    "V97_C1e_rf50_1bg75": dict(alpha_fb=0.00, v90_only=True, rho=1.50, beta_iso=1.50, rho_iso=1.50, alpha_glob=1.00, r1_margin_iso=None, iso_prior="hm", rho_frag=0.50, gamma_frag=0.75, frag_kind="1b"),
    "V97_C1e_rf50_1bg75_cond": dict(alpha_fb=0.00, v90_only=True, rho=1.50, beta_iso=1.50, rho_iso=1.50, alpha_glob=1.00, r1_margin_iso=None, iso_prior="hm", rho_frag=0.50, gamma_frag=0.75, frag_kind="1b", enable_cond_dp=True),

    # 4. Negative controls (isolated cross-formula FRAGWRONG + full WRONG)
    "V97_pmid_rf50_FRAGWRONG": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid", rho_frag=0.50, frag_kind="stein", frag_wrong=True),
    "V97_pmid_rf50_cond_WRONG": dict(alpha_fb=0.05, eta=0.25, rho=1.50, beta_iso=1.25, rho_iso=1.25, alpha_glob=0.50, r1_margin_iso=0.20, iso_prior="mid", rho_frag=0.50, frag_kind="stein", enable_cond_dp=True, wrong=True),
}

log(f"Running {len(EXPS)} production-parity checks...")
base_rows_471 = base_rows_e217 = None
cached_471: dict[str, list[tuple]] = {}
results: dict[str, dict] = {}

for name, cfg in EXPS.items():
    sl_p, diag = run_prod_cfg(**cfg)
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
    log(f"{name:28s} | 471={res['all_471']['mrr25']:.6f} R25={res['all_471']['recall25']} T1={res['all_471']['top1']} | E217={res['e180_strict_unseen_217']['mrr25']:.6f} T1={res['e180_strict_unseen_217']['top1']} | MB={pp['mb110']['mrr25']:.4f}")

# Mandatory ZERO-DRIFT Production Parity Assertions (< 2e-6 vs offline v96b/v97 JSONs)
assert abs(results["A1b_drop_nlc_v91"]["all_471"]["mrr25"] - 0.651378) < 2e-6, results["A1b_drop_nlc_v91"]
assert abs(results["A1b_drop_nlc_v91"]["e180_strict_unseen_217"]["mrr25"] - 0.717723) < 2e-6, results["A1b_drop_nlc_v91"]
assert abs(results["V96_pmid"]["all_471"]["mrr25"] - 0.670825) < 2e-6, results["V96_pmid"]
assert abs(results["V96_pmid"]["e180_strict_unseen_217"]["mrr25"] - 0.740323) < 2e-6, results["V96_pmid"]
assert abs(results["V96_hp"]["all_471"]["mrr25"] - 0.671837) < 2e-6, results["V96_hp"]
assert abs(results["V96_hp"]["e180_strict_unseen_217"]["mrr25"] - 0.738776) < 2e-6, results["V96_hp"]
assert abs(results["V97_pmid_rf50"]["all_471"]["mrr25"] - 0.672950) < 2e-6, results["V97_pmid_rf50"]
assert abs(results["V97_pmid_rf50"]["e180_strict_unseen_217"]["mrr25"] - 0.740323) < 2e-6, results["V97_pmid_rf50"]
assert abs(results["V96_C1e"]["all_471"]["mrr25"] - 0.667196) < 2e-6, results["V96_C1e"]
assert abs(results["V96_C1e"]["e180_strict_unseen_217"]["mrr25"] - 0.738018) < 2e-6, results["V96_C1e"]
log("EXACT ZERO-DRIFT PRODUCTION PARITY VERIFIED (<2e-6)!")

# Head-to-head + Strict 5-Panel LOPO
v97_d3c_pool = [n for n in EXPS if n.startswith(("V96_pmid", "V96_hp", "V97_pmid_", "V97_hp_")) and not n.endswith("WRONG")]
v97_c1e_pool = [n for n in EXPS if n.startswith(("V96_C1e", "V97_C1e_"))]

best_d3c_471 = max(v97_d3c_pool, key=lambda n: (results[n]["all_471"]["mrr25"], results[n]["e180_strict_unseen_217"]["mrr25"]))
best_d3c_e217 = max(v97_d3c_pool, key=lambda n: (results[n]["e180_strict_unseen_217"]["mrr25"], results[n]["all_471"]["mrr25"]))
best_c1e_471 = max(v97_c1e_pool, key=lambda n: (results[n]["all_471"]["mrr25"], results[n]["e180_strict_unseen_217"]["mrr25"]))

head_to_head = {}
for cand, ref in (
    (best_d3c_471, "A1b_drop_nlc_v91"),
    (best_d3c_471, "V96_pmid"),
    (best_d3c_e217, "A1b_drop_nlc_v91"),
    (best_d3c_e217, "V96_pmid"),
    ("V97_pmid_rf50_cond", "V97_pmid_rf50"),
    ("V97_pmid_rf50_cond", "V96_pmid"),
    ("V97_pmid_rf50_cond", "A1b_drop_nlc_v91"),
    ("V97_hp_rf50_cond", "A1b_drop_nlc_v91"),
    (best_c1e_471, "A1b_drop_nlc_v91"),
    (best_c1e_471, "V96_C1e"),
    ("V97_pmid_rf50_FRAGWRONG", "V97_pmid_rf50"),
):
    head_to_head[f"{cand}__vs__{ref}"] = {
        "all_471": summarize_vs_base(cached_471[cand], cached_471[ref]),
        "e217": summarize_vs_base(
            [r for r in cached_471[cand] if r[0].startswith(("e180121:", "e18096:"))],
            [r for r in cached_471[ref] if r[0].startswith(("e180121:", "e18096:"))],
        ),
    }


def run_lopo(pool: list[str], ref_keys: list[str]):
    chosen, out_rows = {}, []
    for ho in PANEL_ORDER:
        best_n = max(pool, key=lambda n: float(np.mean([r[3] for r in cached_471[n] if not r[0].startswith(f"{ho}:")])))
        chosen[ho] = best_n
        out_rows.extend([r for r in cached_471[best_n] if r[0].startswith(f"{ho}:")])
    row_map = {r[0]: r for r in out_rows}
    aligned = [row_map[r[0]] for r in base_rows_471]
    res = {"chosen_by_fold": chosen}
    for rk in ref_keys:
        ref_map = {r[0]: r for r in cached_471[rk]}
        ref_rows = [ref_map[r[0]] for r in base_rows_471]
        res[f"vs_{rk}"] = summarize_vs_base(aligned, ref_rows)
        res[f"e217_vs_{rk}"] = summarize_vs_base(
            [r for r in aligned if r[0].startswith(("e180121:", "e18096:"))],
            [r for r in ref_rows if r[0].startswith(("e180121:", "e18096:"))],
        )
    return res


lopo_summaries = {
    "strict_v97b_d3c": run_lopo(v97_d3c_pool, ["A1b_drop_nlc_v91", "V96_pmid"]),
    "strict_v97b_c1e": run_lopo(v97_c1e_pool, ["A1b_drop_nlc_v91", "V96_C1e"]),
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
    status="VERIFIED_V97B_PROD_PARITY_CPU",
    rdkit_version=rdBase.rdkitVersion,
    competition_submission=False,
    leaders=dict(best_d3c_471=best_d3c_471, best_d3c_e217=best_d3c_e217, best_c1e_471=best_c1e_471),
    experiments=results,
    head_to_head=head_to_head,
    lopo_summaries=lopo_summaries,
    elapsed_s=round(time.time() - T0, 2),
)
out_p = OUT / "v97b_prod_parity_cpu.json"
out_b = (json.dumps(_json_sanitize(report), indent=2, allow_nan=False) + "\n").encode("utf-8")
out_p.write_bytes(out_b)
log("V97B_PROD_PARITY_DONE bytes:", len(out_b), "elapsed:", report["elapsed_s"])
'''


def build(out_dir: Path, owner: str = "zhuating", slug: str = "enveda-075-v97b-prod-parity-cpu") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for fn in SOV_MODULES:
        raw = (HERE / fn).read_bytes()
        compile(raw, fn, "exec")
        embedded[fn] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    entry = f"EMBEDDED_SOV_MODULES = {embedded!r}\n\n" + V97B_RUNNER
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
    ap.add_argument("--slug", default="enveda-075-v97b-prod-parity-cpu")
    args = ap.parse_args()
    print(json.dumps(build(args.out, owner=args.owner, slug=args.slug), indent=2))
