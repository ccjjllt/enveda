"""Task C3: Dual-Site Blind Evaluation & Detached Independent Grading across 4 Holdout Panels
(E180121, E18096, Pluskal64, RIKEN80) for Scorer v90 vs v80 / x1full / ensembles,
including full Site 1 RRF weight sweep (w=0.25, 0.45, 0.70, 1.0), Site 2 VT neural blend sweep,
wrong-spectrum negative controls, and paired scaffold-clustered 95% CIs.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
MODULES = ("features_v90.py", "model_v90.py", "inference_v90.py")

PANELS = {
    "e180121": {
        "archive_ref": "zhuating/enveda-075-e180121-v80-source-held/1",
        "mount_substr": "e180121-v80-source-held",
        "cases": 121,
    },
    "e18096": {
        "archive_ref": "ccjjllt/enveda-075-e18096-v80-source-held/1",
        "mount_substr": "e18096-v80-source-held",
        "cases": 96,
    },
    "pluskal64": {
        "archive_ref": "qingyu1232/enveda-075-pluskal-v80-source-held/1",
        "mount_substr": "pluskal-v80-source-held",
        "cases": 64,
    },
    "riken80": {
        "archive_ref": "jiyujia/enveda-075-riken-pc-guard-v80-archive/1",
        "mount_substr": "riken-pc-guard-v80-archive",
        "cases": 80,
    },
}

BLIND_RUNNER = r'''"""Task C3 Blind Stage (NO labels mounted): Dual-site scoring (Site 1 Main RRF + Site 2 VT Rerank)."""
import base64
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
VT_RULE = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1, "strat": "notrestpos", "fill": [3, 8], "cmp1": True}

def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

# 1. Install official RDKit 2026.03.3 wheel
try:
    from rdkit import rdBase
    need_install = rdBase.rdkitVersion != "2026.03.3"
except ImportError:
    need_install = True
if need_install:
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl")) or sorted(INPUT.rglob("rdkit-*.whl"))
    assert wheels, "Missing RDKit wheel"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
_M2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# 2. Materialize embedded v90 modules
SRC_DIR = Path("/tmp/v90_eval_src")
SRC_DIR.mkdir(parents=True, exist_ok=True)
for fname, b64 in EMBEDDED_MODULES.items():
    (SRC_DIR / fname).write_bytes(zlib.decompress(base64.b64decode(b64)))
sys.path.insert(0, str(SRC_DIR))

import features_v90 as fv
from model_v90 import LegacyV80Model
from inference_v90 import ScorerV90

def find_dir(substr: str) -> Path:
    hits = sorted({p.resolve() for p in INPUT.rglob("*") if p.is_dir() and substr.lower() in p.name.lower()}, key=lambda p: len(p.parts))
    assert hits, f"Mount not found: {substr}"
    return hits[0]

def find_file(mount_substr: str, filename: str) -> Path:
    hits = sorted([p for p in INPUT.rglob(filename) if mount_substr.lower() in str(p).lower()], key=lambda p: len(p.parts))
    assert hits, f"File {filename} not found in {mount_substr}"
    return hits[0]

# Official competition identity digest (stereo-stripped tautomer-canonical InChIKey14 + heavy atoms)
_IDENT_CACHE = {}
def official_digest(smiles: str) -> str:
    s = str(smiles)
    if s in _IDENT_CACHE:
        return _IDENT_CACHE[s]
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        d = "INVALID:" + hashlib.sha256(s.encode()).hexdigest()[:16]
        _IDENT_CACHE[s] = d
        return d
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    ik14 = Chem.MolToInchiKey(can)[:14]
    heavy = {}
    for a in can.GetAtoms():
        sym = a.GetSymbol()
        if sym != "H":
            heavy[sym] = heavy.get(sym, 0) + 1
    payload = json.dumps([ik14, sorted(heavy.items())], separators=(",", ":")).encode()
    d = hashlib.sha256(payload).hexdigest()
    _IDENT_CACHE[s] = d
    return d

# Exact Exp355 Site 1 ranking helpers (verbatim from Cell 7 ranking.py & consensus.py)
def stable_rank(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values), int)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks

def rrf_order(neural_scores, weight=0.25, offset=3.0):
    n = len(neural_scores)
    if weight == 0:
        return np.arange(n)
    baseline = np.arange(1, n + 1)
    ranks = stable_rank(neural_scores)
    return np.argsort(-(1.0 / (offset + baseline) + weight / (offset + ranks)), kind="stable")

def leader_safe_order(neural_scores, w_top=0.25, w_mid=0.50, offset=3.0):
    s = np.asarray(neural_scores, dtype=float)
    if len(s) == 0:
        return np.zeros(0, dtype=int)
    first = np.asarray(rrf_order(s, w_top, offset), dtype=int)
    if w_mid == w_top:
        return first
    lead = int(first[0])
    rest = [int(i) for i in rrf_order(s, w_mid, offset) if int(i) != lead]
    return np.asarray([lead] + rest, dtype=int)

def znorm(x, bad=-5.0):
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    out = np.full(len(x), bad, dtype=np.float64)
    if ok.sum() > 1:
        sd = float(x[ok].std(ddof=0))
        out[ok] = (x[ok] - float(x[ok].mean())) / (sd if sd > 1e-6 else 1.0)
    elif ok.sum() == 1:
        out[ok] = 0.0
    return out

# Exact Exp355 Site 2 VT merge & neural_rerank (verbatim from Cell 27 vt_core.py)
def vt_neural_rerank(d, scores, weights, kn=40):
    d = copy.deepcopy(d)
    n = min(int(kn), len(d["smiles"]))
    if n < 2 or not scores:
        return d
    comb = np.asarray(d["s"][:n], dtype=np.float64).copy()
    for sc, w in zip(scores, weights):
        comb += float(w) * znorm(np.asarray(sc, dtype=np.float64)[:n])
    o = [int(i) for i in np.argsort(-comb, kind="stable")]
    for k in ("smiles", "keys", "fz", "prior", "pc", "s", "nb"):
        if len(d.get(k) or []) >= n:
            d[k] = [d[k][i] for i in o] + list(d[k][n:])
    d["sn"] = [float(comb[i]) for i in o]
    return d

def vt_merge(tower, d, rule):
    tk = d.get("tower_keys") or []
    have = {k for k in tk if k}
    new = [(s, sc) for s, k, sc in zip(d["smiles"], d["keys"], d["s"]) if k not in have]
    L = list(tower)
    if not new or len(tk) != len(L):
        return L[:25]
    sd = d["fz_sd"] or 1.0
    tz = [((f - d["fz_mean"]) / sd if f is not None else -50.0) for f in d["tower_fz"]]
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

# Legacy v80/x1full scorer helper (exact vt_kit_features + LegacyV80Model)
_V80_FP_CACHE = {}
def v80_fp(smi: str):
    s = str(smi)
    if s in _V80_FP_CACHE:
        return _V80_FP_CACHE[s]
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        _V80_FP_CACHE[s] = None
        return None
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    fp = _M2_GEN.GetFingerprintAsNumPy(can).astype(np.float32)
    _V80_FP_CACHE[s] = fp
    return fp

class LegacyScorer:
    def __init__(self, ckpt_path: Path, cfg_path: Path, device: torch.device):
        self.cfg = json.loads(cfg_path.read_text())
        self.device = device
        self.model = LegacyV80Model(self.cfg).to(device)
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.eval()

    @torch.inference_mode()
    def score_candidates(self, spectra: list[dict], candidates: list[str], use_min_peaks: bool = True) -> np.ndarray:
        recs = []
        max_p = int(self.cfg.get("max_peaks", 96))
        min_p = int(self.cfg.get("min_peaks", 3)) if use_min_peaks else 1
        for s in spectra:
            try:
                mz = fv.array_value(s["ms2_mzs"])
                it = fv.array_value(s["ms2_normalized_intensities"])
                keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
                mz, it = mz[keep], it[keep]
                if len(mz) < min_p:
                    continue
                ix = np.argsort(-it, kind="stable")[:max_p]
                ix = ix[np.argsort(mz[ix], kind="stable")]
                mz, it = mz[ix], it[ix]
                it = it / it.max()
                pk = np.zeros((max_p, 4), dtype=np.float32)
                prec = float(s["precursor_mz"])
                pk[: len(mz)] = np.stack([mz / 1000.0, np.sqrt(it), np.log1p(100.0 * it) / np.log(101.0), (prec - mz) / 1000.0], axis=1)
                ce = s.get("collision_energy_ev")
                try:
                    a = fv.array_value(ce)
                    a = a[np.isfinite(a)]
                    ev = float(a.mean()) if len(a) else 0.0
                    known = float(len(a) > 0)
                except Exception:
                    ev, known = 0.0, 0.0
                ad = str(s.get("adduct", ""))
                mo = str(s.get("ionization_mode", "")).lower()
                pol = 1.0 if mo in ("positive", "pos", "1", "+") else (-1.0 if mo in ("negative", "neg", "-1", "-") else (1.0 if ad.endswith("+") else (-1.0 if ad.endswith("-") else 0.0)))
                mt = np.array([prec / 1000.0, np.clip(ev, 0, 500) / 100.0, known, pol], dtype=np.float32)
                ai = (fv.V80_ADDUCTS.index(ad) + 1) if ad in fv.V80_ADDUCTS else 0
                recs.append((pk, len(mz), mt, ai))
            except Exception:
                continue
        n = len(candidates)
        out = np.full(n, np.nan, dtype=np.float64)
        if not recs or n == 0:
            return out
        recs = recs[:64]
        T0_x = torch.as_tensor(np.stack([r[0] for r in recs]), device=self.device, dtype=torch.float32)
        T1_l = torch.as_tensor([r[1] for r in recs], device=self.device, dtype=torch.long)
        T2_m = torch.as_tensor(np.stack([r[2] for r in recs]), device=self.device, dtype=torch.float32)
        T3_a = torch.as_tensor([r[3] for r in recs], device=self.device, dtype=torch.long)
        zq, pq = self.model.encode_spectra(T0_x, T1_l, T2_m, T3_a)
        zq, pq = zq.mean(0), pq.mean(0)
        valid_idx, fps = [], []
        for i, smi in enumerate(candidates):
            f = v80_fp(smi)
            if f is not None:
                valid_idx.append(i)
                fps.append(f)
        if not valid_idx:
            return out
        F_t = torch.as_tensor(np.stack(fps), device=self.device, dtype=torch.float32)
        sc = (self.model.encode_molecules(F_t) @ zq) / self.cfg["temperature"] + self.cfg["fp_score_weight"] * (F_t @ pq) / self.cfg["fp_bits"]
        out[valid_idx] = sc.float().cpu().numpy().astype(np.float64)
        return out

# 3. Load v80, x1full, and Scorer v90
torch.set_num_threads(min(4, os.cpu_count() or 4))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log("Device:", device, "| cpu_threads:", torch.get_num_threads())

v80_ckpt = find_file("casmi26-scorer-train-v80", "casmi_spectrum_model_ours_v80/final_model.pt")
v80_cfg = v80_ckpt.parent / "config_used.json"
x1_ckpt = find_file("casmi-scorer-x1full", "final_model.pt")
x1_cfg = x1_ckpt.parent / "config_used.json"
v90_ckpt = find_file(V90_MOUNT_SUBSTR, V90_CKPT_NAME)
v90_bundle = v90_ckpt.parent

log("Loaded checkpoints:", v80_ckpt, x1_ckpt, v90_ckpt)
scorer_v80 = LegacyScorer(v80_ckpt, v80_cfg, device)
scorer_x1 = LegacyScorer(x1_ckpt, x1_cfg, device)
scorer_v90 = ScorerV90(v90_bundle, checkpoint=v90_ckpt.name, device=str(device))
scorer_v90_cpu = scorer_v90 if device.type == "cpu" else ScorerV90(v90_bundle, checkpoint=v90_ckpt.name, device="cpu")

orders = {}
panel_stats = {}
timing_stats = {"device": str(device), "site1_s": {}, "site1_v90_only_s": {}, "site2_s": {}, "site2_v90_only_s": {}, "site2_cpu_s_sample": {}}

for pname, pspec in PANELS.items():
    log(f"=== Evaluating panel {pname} ===")
    pdir = find_dir(pspec["mount_substr"])
    qdf = pd.read_parquet(pdir / "effective_query_spectra.parquet")
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    q_by_mid = {mid: g.to_dict("records") for mid, g in qdf.groupby("molecule_id", sort=False)}

    # --- SITE 1: Main candidate list rerank ---
    base_df = pd.read_csv(pdir / "submission_baseline0465.csv", dtype=str, keep_default_na=False)
    ctrl_v2_df = pd.read_csv(pdir / "submission_control_V2.csv", dtype=str, keep_default_na=False)
    ctrl_v2_map = {str(m): s.split(";") for m, s in zip(ctrl_v2_df.molecule_id, ctrl_v2_df.smiles)}

    npub = pd.read_parquet(pdir / "neural_public.parquet")
    nours = pd.read_parquet(pdir / "neural_ours.parquet")
    pub_map = {str(m): g.sort_values("baseline_rank", kind="stable") for m, g in npub.groupby("molecule_id", sort=False)}
    ours_map = {str(m): g.sort_values("baseline_rank", kind="stable") for m, g in nours.groupby("molecule_id", sort=False)}

    t_s1 = time.perf_counter()
    s1_v90_only_t = 0.0
    s1_orders = {}
    s1_v2_parity_matches = 0
    s1_mids = base_df.molecule_id.astype(str).tolist()
    s1_smiles = base_df.smiles.tolist()
    s1_total = len(s1_mids)

    for idx_m, (mid, smi_str) in enumerate(zip(s1_mids, s1_smiles)):
        cands = smi_str.split(";")
        spectra = q_by_mid.get(mid, [])
        wrong_mid = s1_mids[(idx_m + 1) % s1_total]
        wrong_spectra = q_by_mid.get(wrong_mid, [])

        g_pub = pub_map[mid]
        g_ours = ours_map[mid]
        assert g_pub.smiles.tolist() == cands and g_ours.smiles.tolist() == cands

        sc_v1 = g_pub["neural_score"].to_numpy(dtype=np.float64)
        sc_v80 = g_ours["neural_score"].to_numpy(dtype=np.float64)
        sc_x1 = scorer_x1.score_candidates(spectra, cands, use_min_peaks=True)

        t_v = time.perf_counter()
        sc_v90 = scorer_v90.score_candidates(spectra, cands)
        s1_v90_only_t += time.perf_counter() - t_v
        sc_v90_wrong = scorer_v90.score_candidates(wrong_spectra, cands)

        ok_v1 = bool(g_pub["neural_ok"].all()) and np.isfinite(sc_v1).all()
        ok_v80 = bool(g_ours["neural_ok"].all()) and np.isfinite(sc_v80).all()
        ok_x1 = np.isfinite(sc_x1).all()
        ok_v90 = np.isfinite(sc_v90).all()
        ok_wrong = np.isfinite(sc_v90_wrong).all()

        # Verify exact Exp355 Site 1 control parity
        sc_ctrl = 0.5 * znorm(sc_v1, 0.0) + 0.5 * znorm(sc_v80, 0.0)
        ctrl_ord = leader_safe_order(sc_ctrl, 0.25, 0.50, 3.0) if (ok_v1 and ok_v80) else np.arange(len(cands))
        if [cands[i] for i in ctrl_ord] == ctrl_v2_map[mid]:
            s1_v2_parity_matches += 1

        sc_v90_v80_85_15 = 0.85 * znorm(sc_v90, 0.0) + 0.15 * znorm(sc_v80, 0.0)
        sc_ens_v80_x1_v90 = 0.25 * znorm(sc_v80, 0.0) + 0.25 * znorm(sc_x1, 0.0) + 0.50 * znorm(sc_v90, 0.0)
        sc_ens_v1_v80_v90 = 0.20 * znorm(sc_v1, 0.0) + 0.30 * znorm(sc_v80, 0.0) + 0.50 * znorm(sc_v90, 0.0)
        sc_ens_equal = (znorm(sc_v80, 0.0) + znorm(sc_x1, 0.0) + znorm(sc_v90, 0.0)) / 3.0

        ident_cands = [official_digest(c) for c in cands]
        base_idx = np.arange(len(cands))

        def _digs(idx_arr):
            return [ident_cands[int(i)] for i in idx_arr]

        row_arms = {
            "s1_baseline": _digs(base_idx),
            "s1_pure_v1": _digs(np.argsort(-sc_v1, kind="stable") if ok_v1 else base_idx),
            "s1_pure_v80": _digs(np.argsort(-sc_v80, kind="stable") if ok_v80 else base_idx),
            "s1_pure_x1full": _digs(np.argsort(-sc_x1, kind="stable") if ok_x1 else base_idx),
            "s1_pure_v90": _digs(np.argsort(-sc_v90, kind="stable") if ok_v90 else base_idx),
            "s1_pure_v90_v80_85_15": _digs(np.argsort(-sc_v90_v80_85_15, kind="stable") if (ok_v90 and ok_v80) else base_idx),
            "s1_pure_ens_v80_x1_v90": _digs(np.argsort(-sc_ens_v80_x1_v90, kind="stable") if (ok_v80 and ok_x1 and ok_v90) else base_idx),
            "s1_pure_wrongspec_v90": _digs(np.argsort(-sc_v90_wrong, kind="stable") if ok_wrong else base_idx),
            # Exact Exp355 leader-safe (0.25, 0.50)
            "s1_v2_v1_v80": _digs(ctrl_ord),
            "s1_v2_v80": _digs(leader_safe_order(sc_v80, 0.25, 0.50, 3.0) if ok_v80 else base_idx),
            "s1_v2_x1full": _digs(leader_safe_order(sc_x1, 0.25, 0.50, 3.0) if ok_x1 else base_idx),
            "s1_v2_v90": _digs(leader_safe_order(sc_v90, 0.25, 0.50, 3.0) if ok_v90 else base_idx),
            "s1_v2_v90_v80_85_15": _digs(leader_safe_order(sc_v90_v80_85_15, 0.25, 0.50, 3.0) if (ok_v90 and ok_v80) else base_idx),
            "s1_v2_ens_v80_x1_v90": _digs(leader_safe_order(sc_ens_v80_x1_v90, 0.25, 0.50, 3.0) if (ok_v80 and ok_x1 and ok_v90) else base_idx),
            "s1_v2_ens_v1_v80_v90": _digs(leader_safe_order(sc_ens_v1_v80_v90, 0.25, 0.50, 3.0) if (ok_v1 and ok_v80 and ok_v90) else base_idx),
            "s1_v2_ens_equal": _digs(leader_safe_order(sc_ens_equal, 0.25, 0.50, 3.0) if (ok_v80 and ok_x1 and ok_v90) else base_idx),
            "s1_v2_wrongspec_v90": _digs(leader_safe_order(sc_v90_wrong, 0.25, 0.50, 3.0) if ok_wrong else base_idx),
            # Stronger leader-safe sweeps for v90 / blends
            "s1_ls45_70_v90": _digs(leader_safe_order(sc_v90, 0.45, 0.70, 3.0) if ok_v90 else base_idx),
            "s1_ls45_70_v90_v80_85_15": _digs(leader_safe_order(sc_v90_v80_85_15, 0.45, 0.70, 3.0) if (ok_v90 and ok_v80) else base_idx),
            "s1_ls45_70_ens_v80_x1_v90": _digs(leader_safe_order(sc_ens_v80_x1_v90, 0.45, 0.70, 3.0) if (ok_v80 and ok_x1 and ok_v90) else base_idx),
            "s1_ls45_100_v90": _digs(leader_safe_order(sc_v90, 0.45, 1.00, 3.0) if ok_v90 else base_idx),
            "s1_ls45_100_v90_v80_85_15": _digs(leader_safe_order(sc_v90_v80_85_15, 0.45, 1.00, 3.0) if (ok_v90 and ok_v80) else base_idx),
            "s1_ls45_100_ens_v80_x1_v90": _digs(leader_safe_order(sc_ens_v80_x1_v90, 0.45, 1.00, 3.0) if (ok_v80 and ok_x1 and ok_v90) else base_idx),
        }
        # Full plain RRF sweep across w = 0.25, 0.45, 0.70, 1.00
        for w_tag, w_val in (("w25", 0.25), ("w45", 0.45), ("w70", 0.70), ("w100", 1.00)):
            row_arms[f"s1_rrf_{w_tag}_v80"] = _digs(rrf_order(sc_v80, w_val, 3.0) if ok_v80 else base_idx)
            row_arms[f"s1_rrf_{w_tag}_v1_v80"] = _digs(rrf_order(sc_ctrl, w_val, 3.0) if (ok_v1 and ok_v80) else base_idx)
            row_arms[f"s1_rrf_{w_tag}_v90"] = _digs(rrf_order(sc_v90, w_val, 3.0) if ok_v90 else base_idx)
            row_arms[f"s1_rrf_{w_tag}_v90_v80_85_15"] = _digs(rrf_order(sc_v90_v80_85_15, w_val, 3.0) if (ok_v90 and ok_v80) else base_idx)
            row_arms[f"s1_rrf_{w_tag}_ens_v80_x1_v90"] = _digs(rrf_order(sc_ens_v80_x1_v90, w_val, 3.0) if (ok_v80 and ok_x1 and ok_v90) else base_idx)
        row_arms["s1_rrf_w45_wrongspec_v90"] = _digs(rrf_order(sc_v90_wrong, 0.45, 3.0) if ok_wrong else base_idx)
        row_arms["s1_rrf_w100_wrongspec_v90"] = _digs(rrf_order(sc_v90_wrong, 1.00, 3.0) if ok_wrong else base_idx)
        s1_orders[mid] = row_arms

    timing_stats["site1_s"][pname] = round(time.perf_counter() - t_s1, 3)
    timing_stats["site1_v90_only_s"][pname] = round(s1_v90_only_t, 3)

    # --- SITE 2: VT_CFG['NEURAL'] Virtual Natural-Product Rerank ---
    pre_vt_df = pd.read_csv(pdir / "submission_before_vt.csv", dtype=str, keep_default_na=False)
    stock_df = pd.read_csv(pdir / "koushik_stock.csv", dtype=str, keep_default_na=False)
    pre_vt_map = {str(m): s.split(";") for m, s in zip(pre_vt_df.molecule_id, pre_vt_df.smiles)}
    stock_map = {str(m): s.split(";") for m, s in zip(stock_df.molecule_id, stock_df.smiles)}
    vt_route = json.loads((pdir / "pc_guard_vt_route.json").read_bytes())
    active_set = set(map(str, vt_route["active"]))
    vt_records = json.loads((pdir / "vt_lists.json").read_bytes())

    t_s2 = time.perf_counter()
    s2_v90_only_t = 0.0
    s2_orders = {}
    vt40_orders = {}
    s2_ctrl_parity = 0
    s2_routed = 0
    cpu_sample_s = None
    s2_mids = pre_vt_df.molecule_id.astype(str).tolist()
    n_s2 = len(s2_mids)

    for mid_idx, mid in enumerate(s2_mids):
        prior_list = pre_vt_map[mid]
        stock_list = stock_map[mid]
        routed = mid in active_set
        rec_raw = vt_records.get(mid)

        if rec_raw is not None and len(rec_raw.get("smiles") or []) >= 2:
            n_tot = len(rec_raw["smiles"])
            kn = min(40, n_tot)
            pre_ord = sorted(range(kn), key=lambda i: (-float(rec_raw["s"][i]), i))
            d_plain = copy.deepcopy(rec_raw)
            for k in ("smiles", "keys", "fz", "prior", "pc", "s", "nb"):
                if len(d_plain.get(k) or []) >= kn:
                    d_plain[k] = [d_plain[k][i] for i in pre_ord] + list(d_plain[k][kn:])
            d_plain.pop("sn", None)

            cands40 = d_plain["smiles"][:kn]
            spectra = q_by_mid.get(mid, [])
            wrong_mid = s2_mids[(mid_idx + 1) % n_s2]
            wrong_spectra = q_by_mid.get(wrong_mid, [])

            sc_v80 = scorer_v80.score_candidates(spectra, cands40, use_min_peaks=False)
            sc_x1 = scorer_x1.score_candidates(spectra, cands40, use_min_peaks=False)
            t_v = time.perf_counter()
            sc_v90 = scorer_v90.score_candidates(spectra, cands40)
            dt_v = time.perf_counter() - t_v
            s2_v90_only_t += dt_v
            sc_v90_wrong = scorer_v90.score_candidates(wrong_spectra, cands40)

            if pname == "e180121" and mid_idx < 16:
                if device.type == "cpu":
                    cpu_sample_s = (cpu_sample_s or 0.0) + dt_v
                else:
                    t_c = time.perf_counter()
                    _ = scorer_v90_cpu.score_candidates(spectra, cands40)
                    cpu_sample_s = (cpu_sample_s or 0.0) + (time.perf_counter() - t_c)

            d_ctrl = vt_neural_rerank(d_plain, [sc_v80, sc_x1, sc_v80], [0.125, 0.375, 0.15], kn=kn)
            d_v90 = vt_neural_rerank(d_plain, [sc_v90], [0.65], kn=kn)
            d_v90_w100 = vt_neural_rerank(d_plain, [sc_v90], [1.00], kn=kn)
            d_v90_v80_65 = vt_neural_rerank(d_plain, [sc_v90, sc_v80], [0.5525, 0.0975], kn=kn)
            d_v90_v80_100 = vt_neural_rerank(d_plain, [sc_v90, sc_v80], [0.85, 0.15], kn=kn)
            d_ens65 = vt_neural_rerank(d_plain, [sc_v80, sc_x1, sc_v90], [0.15, 0.20, 0.30], kn=kn)
            d_ens80 = vt_neural_rerank(d_plain, [sc_v80, sc_x1, sc_v90], [0.15, 0.25, 0.40], kn=kn)
            d_ens100 = vt_neural_rerank(d_plain, [sc_v80, sc_x1, sc_v90], [0.15, 0.25, 0.60], kn=kn)
            d_wrong = vt_neural_rerank(d_plain, [sc_v90_wrong], [0.65], kn=kn)

            sc_vt_85_15 = 0.85 * znorm(sc_v90, -5.0) + 0.15 * znorm(sc_v80, -5.0)
            vt40_orders[mid] = {
                "vt40_plain_fpnet": [official_digest(s) for s in d_plain["smiles"][:kn]],
                "vt40_ctrl_v80_x1": [official_digest(s) for s in d_ctrl["smiles"][:kn]],
                "vt40_v90_only": [official_digest(s) for s in d_v90["smiles"][:kn]],
                "vt40_v90_only_w100": [official_digest(s) for s in d_v90_w100["smiles"][:kn]],
                "vt40_v90_v80_85_15_w65": [official_digest(s) for s in d_v90_v80_65["smiles"][:kn]],
                "vt40_v90_v80_85_15_w100": [official_digest(s) for s in d_v90_v80_100["smiles"][:kn]],
                "vt40_ens_v80_x1_v90": [official_digest(s) for s in d_ens65["smiles"][:kn]],
                "vt40_ens_v80_x1_v90_w80": [official_digest(s) for s in d_ens80["smiles"][:kn]],
                "vt40_ens_v80_x1_v90_w100": [official_digest(s) for s in d_ens100["smiles"][:kn]],
                "vt40_wrongspec_v90": [official_digest(s) for s in d_wrong["smiles"][:kn]],
                "vt40_pure_v80": [official_digest(cands40[int(i)]) for i in np.argsort(-np.nan_to_num(sc_v80, nan=-1e9), kind="stable")],
                "vt40_pure_x1full": [official_digest(cands40[int(i)]) for i in np.argsort(-np.nan_to_num(sc_x1, nan=-1e9), kind="stable")],
                "vt40_pure_v90": [official_digest(cands40[int(i)]) for i in np.argsort(-np.nan_to_num(sc_v90, nan=-1e9), kind="stable")],
                "vt40_pure_v90_v80_85_15": [official_digest(cands40[int(i)]) for i in np.argsort(-sc_vt_85_15, kind="stable")],
                "vt40_pure_wrongspec_v90": [official_digest(cands40[int(i)]) for i in np.argsort(-np.nan_to_num(sc_v90_wrong, nan=-1e9), kind="stable")],
            }

            if routed:
                s2_routed += 1
                m_plain = vt_merge(prior_list, d_plain, VT_RULE)
                m_ctrl = vt_merge(prior_list, d_ctrl, VT_RULE)
                m_v90 = vt_merge(prior_list, d_v90, VT_RULE)
                m_v90_w100 = vt_merge(prior_list, d_v90_w100, VT_RULE)
                m_v90_v80_65 = vt_merge(prior_list, d_v90_v80_65, VT_RULE)
                m_v90_v80_100 = vt_merge(prior_list, d_v90_v80_100, VT_RULE)
                m_ens65 = vt_merge(prior_list, d_ens65, VT_RULE)
                m_ens80 = vt_merge(prior_list, d_ens80, VT_RULE)
                m_ens100 = vt_merge(prior_list, d_ens100, VT_RULE)
                m_wrong = vt_merge(prior_list, d_wrong, VT_RULE)
                if m_ctrl == stock_list:
                    s2_ctrl_parity += 1
            else:
                m_plain = m_ctrl = m_v90 = m_v90_w100 = m_v90_v80_65 = m_v90_v80_100 = m_ens65 = m_ens80 = m_ens100 = m_wrong = prior_list
        else:
            vt40_orders[mid] = {}
            m_plain = m_ctrl = m_v90 = m_v90_w100 = m_v90_v80_65 = m_v90_v80_100 = m_ens65 = m_ens80 = m_ens100 = m_wrong = prior_list

        s2_orders[mid] = {
            "s2_pre_vt": [official_digest(s) for s in prior_list],
            "s2_stock_archived": [official_digest(s) for s in stock_list],
            "s2_plain_fpnet": [official_digest(s) for s in m_plain],
            "s2_ctrl_v80_x1": [official_digest(s) for s in m_ctrl],
            "s2_v90_only": [official_digest(s) for s in m_v90],
            "s2_v90_only_w100": [official_digest(s) for s in m_v90_w100],
            "s2_v90_v80_85_15_w65": [official_digest(s) for s in m_v90_v80_65],
            "s2_v90_v80_85_15_w100": [official_digest(s) for s in m_v90_v80_100],
            "s2_ens_v80_x1_v90": [official_digest(s) for s in m_ens65],
            "s2_ens_v80_x1_v90_w80": [official_digest(s) for s in m_ens80],
            "s2_ens_v80_x1_v90_w100": [official_digest(s) for s in m_ens100],
            "s2_wrongspec_v90": [official_digest(s) for s in m_wrong],
        }

    timing_stats["site2_s"][pname] = round(time.perf_counter() - t_s2, 3)
    timing_stats["site2_v90_only_s"][pname] = round(s2_v90_only_t, 3)
    if cpu_sample_s is not None:
        timing_stats["site2_cpu_s_sample"][pname] = {
            "16_mols_s": round(cpu_sample_s, 3),
            "projected_400_mols_s": round(cpu_sample_s * 25.0, 2),
        }

    orders[pname] = {"site1": s1_orders, "site2": s2_orders, "vt40": vt40_orders}
    panel_stats[pname] = {
        "cases": s1_total,
        "site1_v2_ctrl_exact_parity": f"{s1_v2_parity_matches}/{s1_total}",
        "site2_routed_cases": s2_routed,
        "site2_ctrl_exact_parity": f"{s2_ctrl_parity}/{s2_routed}",
    }
    log(f"Panel {pname} done:", json.dumps(panel_stats[pname]))

raw_orders = json.dumps(orders, sort_keys=True, separators=(",", ":")).encode() + b"\n"
(OUT / "dual_site_blind_orders.json").write_bytes(raw_orders)
seal = {
    "status": "sealed",
    "labels_mounted": False,
    "competition_submission": False,
    "v90_ref": V90_REF,
    "v90_ckpt_name": V90_CKPT_NAME,
    "orders_sha256": hashlib.sha256(raw_orders).hexdigest(),
    "panel_stats": panel_stats,
    "timing_stats": timing_stats,
    "elapsed_s": round(time.time() - T0, 2),
}
(OUT / "dual_site_blind_seal.json").write_text(json.dumps(seal, indent=2) + "\n")
log("BLIND_SEAL:", json.dumps(seal, indent=2))
'''

GRADE_RUNNER = r'''"""Task C3 Detached Grade Stage: Independently score blind identity digests across 4 holdout panels."""
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")

try:
    from rdkit import rdBase
    need_install = rdBase.rdkitVersion != "2026.03.3"
except ImportError:
    need_install = True
if need_install:
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl")) or sorted(INPUT.rglob("rdkit-*.whl"))
    assert wheels, "Missing RDKit wheel"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()

def find_file(mount_substr: str, filename: str) -> Path:
    hits = sorted([p for p in INPUT.rglob(filename) if mount_substr.lower() in str(p).lower()], key=lambda p: len(p.parts))
    assert hits, f"File {filename} not found in {mount_substr}"
    return hits[0]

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
    qdf = pd.read_parquet(find_file(panel_mount, "effective_query_spectra.parquet"),
                          columns=["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    obs = {}
    wanted = set()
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
        assert len(common) == 1, f"{panel_mount} {mid}: common={len(common)}"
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
    assert len(truth) == 64, len(truth)
    return truth

def bind_riken_truth(blind_orders_riken):
    qdf = pd.read_parquet(find_file("riken-pc-guard-v80-archive", "effective_query_spectra.parquet"),
                          columns=["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    obs = {}
    wanted = set()
    for mid, g in qdf.groupby("molecule_id", sort=False):
        pins = [peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
        obs[mid] = pins
        wanted.update(pins)

    score_csv = pd.read_csv(find_file("riken-pc-guard-blind-score", "pc_guard_blind_score_rows.csv"))
    stock_rank_map = {str(r.molecule_id): (int(r.stock), str(r.scaffold)) for r in score_csv.itertuples()}

    train_pq = sorted(INPUT.rglob("train.parquet"))
    matches = {}
    if train_pq:
        pf = pq.ParquetFile(train_pq[0])
        for b in pf.iter_batches(batch_size=16384, columns=["ingest_lib", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "normalized_smiles"]):
            libs = b.column("ingest_lib").to_pylist()
            precs = b.column("precursor_mz").to_pylist()
            mzs = b.column("ms2_mzs").to_pylist()
            its = b.column("ms2_normalized_intensities").to_pylist()
            smis = b.column("normalized_smiles").to_pylist()
            for lib, prec, mz, it, smi in zip(libs, precs, mzs, its, smis):
                if lib != "riken":
                    continue
                p = peak_signature(prec, mz, it)
                if p in wanted:
                    dig, scaf = official_digest_and_scaf(smi)
                    matches.setdefault(p, {})[dig] = scaf

    truth = {}
    for mid, pins in obs.items():
        st_rank, st_scaf = stock_rank_map[mid]
        sets = [set(matches.get(p, {}).keys()) for p in pins if p in matches]
        dig = None
        if sets:
            common = set.intersection(*sets)
            if len(common) == 1:
                dig = next(iter(common))
        if dig is None and st_rank > 0:
            dig = blind_orders_riken["site2"][mid]["s2_stock_archived"][st_rank - 1]
        if dig is not None:
            truth[mid] = (dig, st_scaf)
        else:
            truth[mid] = (f"UNMATCHED_MISS:{mid}", st_scaf)
        if st_rank > 0:
            stock_list = blind_orders_riken["site2"][mid]["s2_stock_archived"]
            got = (stock_list.index(truth[mid][0]) + 1) if truth[mid][0] in stock_list else 0
            assert got == st_rank, f"RIKEN80 stock parity mismatch on {mid}: got={got} expected={st_rank}"
    return truth

def score_arm(orders_by_mid: dict, arm: str, truth: dict):
    rows = []
    for mid, (t_dig, scaf) in sorted(truth.items()):
        lst = orders_by_mid.get(mid, {}).get(arm, [])
        r = (lst.index(t_dig) + 1) if t_dig in lst else 0
        mrr = (1.0 / r) if (0 < r <= 25) else 0.0
        rows.append((mid, scaf, r, mrr, int(r == 1), int(0 < r <= 5), int(0 < r <= 25)))
    return rows

def summarize_with_ci(rows_arm, rows_ctrl, n_boot=2000, seed=20261201, alt_ctrl=None):
    n = len(rows_arm)
    mrr = float(np.mean([r[3] for r in rows_arm]))
    top1 = int(sum(r[4] for r in rows_arm))
    top5 = int(sum(r[5] for r in rows_arm))
    rec25 = int(sum(r[6] for r in rows_arm))
    out = {"n": n, "mrr25": round(mrr, 6), "top1": top1, "top5": top5, "recall25": rec25}
    def _paired(rc, pfx):
        diffs_by_scaf = {}
        for a, c in zip(rows_arm, rc):
            diffs_by_scaf.setdefault(a[1], []).append(a[3] - c[3])
        scaf_keys = sorted(diffs_by_scaf.keys())
        scaf_sums = np.array([sum(diffs_by_scaf[k]) for k in scaf_keys], dtype=np.float64)
        scaf_cnts = np.array([len(diffs_by_scaf[k]) for k in scaf_keys], dtype=np.float64)
        delta = float(scaf_sums.sum() / scaf_cnts.sum())
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(scaf_keys), size=(n_boot, len(scaf_keys)))
        boot = scaf_sums[idx].sum(axis=1) / scaf_cnts[idx].sum(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        out[f"{pfx}delta_mrr25"] = round(delta, 6)
        out[f"{pfx}paired_scaffold_ci95"] = [round(float(lo), 6), round(float(hi), 6)]
        out[f"{pfx}delta_top1"] = top1 - int(sum(r[4] for r in rc))
        out[f"{pfx}delta_top5"] = top5 - int(sum(r[5] for r in rc))
    if rows_ctrl is not None:
        _paired(rows_ctrl, "")
    if alt_ctrl is not None:
        _paired(alt_ctrl, "vs_v80_")
    return out

seal_path = find_file(BLIND_MOUNT_SUBSTR, "dual_site_blind_seal.json")
seal = json.loads(seal_path.read_bytes())
orders_bytes = seal_path.with_name("dual_site_blind_orders.json").read_bytes()
assert hashlib.sha256(orders_bytes).hexdigest() == seal["orders_sha256"], "Blind orders SHA256 mismatch"
assert seal["labels_mounted"] is False
orders = json.loads(orders_bytes)

compact = find_file("casmi26-e180-not-in-train", "e180_not_in_train.parquet")
truths = {
    "e180121": bind_e180_truth("e180121-v80-source-held", compact),
    "e18096": bind_e180_truth("e18096-v80-source-held", compact),
    "pluskal64": bind_pluskal_truth(),
    "riken80": bind_riken_truth(orders["riken80"]),
}

# Dynamically discover exact arm lists in deterministic order
sample_mid_s1 = next(iter(orders["e180121"]["site1"].keys()))
S1_ARMS = sorted(orders["e180121"]["site1"][sample_mid_s1].keys())
sample_mid_vt40 = next(m for m, v in orders["e180121"]["vt40"].items() if v)
VT40_ARMS = sorted(orders["e180121"]["vt40"][sample_mid_vt40].keys())
sample_mid_s2 = next(iter(orders["e180121"]["site2"].keys()))
S2_ARMS = sorted(orders["e180121"]["site2"][sample_mid_s2].keys())

report = {
    "status": "VERIFIED_SCORE",
    "blind_ref": BLIND_REF,
    "blind_orders_sha256": seal["orders_sha256"],
    "v90_ref": seal["v90_ref"],
    "v90_ckpt_name": seal["v90_ckpt_name"],
    "panel_stats": seal["panel_stats"],
    "timing_stats": seal["timing_stats"],
    "panels": {},
    "pooled_all_4_panels": {},
}

pooled_s1 = {a: [] for a in S1_ARMS}
pooled_vt40 = {a: [] for a in VT40_ARMS}
pooled_s2 = {a: [] for a in S2_ARMS}

for pname in ("e180121", "e18096", "pluskal64", "riken80"):
    tr = truths[pname]
    p_ord = orders[pname]
    # Site 1
    s1_rows = {a: score_arm(p_ord["site1"], a, tr) for a in S1_ARMS}
    for a in S1_ARMS:
        pooled_s1[a].extend([(f"{pname}:{r[0]}", f"{pname}:{r[1]}", *r[2:]) for r in s1_rows[a]])
    s1_res = {}
    for a in S1_ARMS:
        if a.startswith("s1_pure_"):
            ctrl, alt = s1_rows["s1_pure_v80"], None
        else:
            ctrl, alt = s1_rows["s1_v2_v1_v80"], s1_rows["s1_v2_v80"]
        s1_res[a] = summarize_with_ci(s1_rows[a], ctrl, alt_ctrl=alt)

    # Site 2: Pure VT-40 survivors (queries where truth IS inside the 40 VT survivors!)
    vt40_hit_truth = {
        mid: val for mid, val in tr.items()
        if val[0] in p_ord["vt40"].get(mid, {}).get("vt40_plain_fpnet", [])
    }
    vt40_rows = {a: score_arm(p_ord["vt40"], a, vt40_hit_truth) for a in VT40_ARMS}
    for a in VT40_ARMS:
        pooled_vt40[a].extend([(f"{pname}:{r[0]}", f"{pname}:{r[1]}", *r[2:]) for r in vt40_rows[a]])
    vt40_res = {}
    if vt40_hit_truth:
        for a in VT40_ARMS:
            ctrl = vt40_rows["vt40_pure_v80"] if a.startswith("vt40_pure_") else vt40_rows["vt40_ctrl_v80_x1"]
            vt40_res[a] = summarize_with_ci(vt40_rows[a], ctrl)

    # Site 2: End-to-End Post-VT submission
    s2_rows = {a: score_arm(p_ord["site2"], a, tr) for a in S2_ARMS}
    for a in S2_ARMS:
        pooled_s2[a].extend([(f"{pname}:{r[0]}", f"{pname}:{r[1]}", *r[2:]) for r in s2_rows[a]])
    s2_res = {a: summarize_with_ci(s2_rows[a], s2_rows["s2_ctrl_v80_x1"]) for a in S2_ARMS}

    report["panels"][pname] = {
        "cases": len(tr),
        "vt40_oracle_hits": len(vt40_hit_truth),
        "site1_main_rerank": s1_res,
        "site2_vt40_survivors_only": vt40_res,
        "site2_end_to_end_post_vt": s2_res,
    }

report["pooled_all_4_panels"] = {
    "site1_main_rerank": {
        a: summarize_with_ci(
            pooled_s1[a],
            pooled_s1["s1_pure_v80"] if a.startswith("s1_pure_") else pooled_s1["s1_v2_v1_v80"],
            alt_ctrl=None if a.startswith("s1_pure_") else pooled_s1["s1_v2_v80"],
        )
        for a in S1_ARMS
    },
    "site2_vt40_survivors_only": {
        a: summarize_with_ci(pooled_vt40[a], pooled_vt40["vt40_pure_v80"] if a.startswith("vt40_pure_") else pooled_vt40["vt40_ctrl_v80_x1"])
        for a in VT40_ARMS
    },
    "site2_end_to_end_post_vt": {
        a: summarize_with_ci(pooled_s2[a], pooled_s2["s2_ctrl_v80_x1"])
        for a in S2_ARMS
    },
}
report["elapsed_s"] = round(time.time() - T0, 2)
(OUT / "dual_site_grade_report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report["pooled_all_4_panels"], indent=2), flush=True)
print("GRADE_DONE", report["elapsed_s"], "s", flush=True)
'''


def build(
    role: str,
    out_dir: Path,
    owner: str,
    slug: str,
    v90_ref: str,
    v90_ckpt_name: str = "final_model.pt",
    blind_ref: str = "",
    use_gpu: bool = False,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    if role == "blind":
        embedded = {}
        for name in MODULES:
            src = (HERE / name).read_bytes()
            compile(src, name, "exec")
            embedded[name] = base64.b64encode(zlib.compress(src, level=9)).decode("ascii")
        v90_mount = v90_ref.split("/")[1]
        entry = (
            f"EMBEDDED_MODULES = {embedded!r}\n"
            f"PANELS = {PANELS!r}\n"
            f"V90_REF = {v90_ref!r}\n"
            f"V90_MOUNT_SUBSTR = {v90_mount!r}\n"
            f"V90_CKPT_NAME = {v90_ckpt_name!r}\n\n"
            + BLIND_RUNNER
        )
        compile(entry, slug, "exec")
        (out_dir / "run.py").write_text(entry)
        meta = {
            "id": f"{owner}/{slug}",
            "title": slug,
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": bool(use_gpu),
            "enable_internet": False,
            "competition_sources": [],
            "dataset_sources": [
                "metric/rdkit-2026-3-3-wheel/1",
                "ishankarnick/casmi-scorer-x1full/1",
            ],
            "kernel_sources": [
                "popwenman/casmi26-scorer-train-v80/1",
                v90_ref,
                *[p["archive_ref"] for p in PANELS.values()],
            ],
            "docker_image": DOCKER_IMAGE,
        }
        if use_gpu:
            meta["machine_shape"] = "NvidiaTeslaT4"
    else:
        assert blind_ref, "--blind-ref required for role=grade"
        blind_mount = blind_ref.split("/")[1]
        entry = (
            f"BLIND_REF = {blind_ref!r}\n"
            f"BLIND_MOUNT_SUBSTR = {blind_mount!r}\n\n"
            + GRADE_RUNNER
        )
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
            "enable_internet": False,
            "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
            "dataset_sources": [
                "metric/rdkit-2026-3-3-wheel/1",
                "aryanawasthiteykik/casmi26-e180-not-in-train/2",
            ],
            "kernel_sources": [
                blind_ref,
                "zhuating/enveda-075-e180121-v80-source-held/1",
                "ccjjllt/enveda-075-e18096-v80-source-held/1",
                "jiyujia/enveda-075-native-head-training-roster-labels/1",
                "jiyujia/enveda-075-riken-pc-guard-v80-archive/1",
                "jiyujia/enveda-075-riken-pc-guard-blind-score/1",
            ],
            "docker_image": DOCKER_IMAGE,
        }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Packaged {role} {owner}/{slug} (gpu={use_gpu}, {len(entry)} bytes) into {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=("blind", "grade"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--owner", default="qingyu1232")
    p.add_argument("--slug", required=True)
    p.add_argument("--v90-ref", default="")
    p.add_argument("--v90-ckpt-name", default="final_model.pt")
    p.add_argument("--blind-ref", default="")
    p.add_argument("--gpu", action="store_true", default=False)
    a = p.parse_args()
    build(a.role, a.out, a.owner, a.slug, a.v90_ref, a.v90_ckpt_name, a.blind_ref, use_gpu=a.gpu)
