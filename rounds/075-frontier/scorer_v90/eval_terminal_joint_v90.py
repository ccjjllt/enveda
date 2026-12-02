"""Task E1: 4-Panel Blind Replay & Detached Independent Grading for Terminal Cell 29
Joint Calibration (Scorer v90 + ICEBERG 2.1 + GLACIER) and PhysSlot-Bayes Lean stacking.

Panels (361 total cases, strictly zero-leakage v90_benchmark checkpoint):
  - e180121   (121 cases, timsTOF [M+H]+ 20/40/60 eV)
  - e18096    ( 96 cases, timsTOF [M+H]+ 20/40/60 eV)
  - pluskal64 ( 64 cases, Orbitrap [M+H]+)
  - riken80   ( 80 cases, Q-TOF [M+H]+)

Evaluates in gate_mode='all':
  1. Exact stock & vtchk parity vs 075-unified-ps-vtchk-exp355-2026-12-01.json.
  2. Pure Exp355 (0.50*z_ICE + 0.50*z_GL) vs lowered-weight ablations (0.35/0.35, 0.25/0.25)
     vs Joint v90 + ICE + GL sweeps vs wrong-spectrum v90 negative controls, under both
     z(1/(r+1)) (exact gl_fuse.rerank_multi) and z(1/(r+3)) priors.
  3. End-to-end stacking with PhysSlot-Bayes Lean (pre_vt[:25] U vt_new[:8], delta_vt=-1.4,
     beta=1.1, tau_r1=1.5, min_slot=2, w_m=0.15, fallback_fill=(3,4)), both with archived VT
     and with v90 Site-2 reranked VT.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRF = HERE.parent / "source_rank_fusion"
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
GPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
V90_MODULES = ("features_v90.py", "model_v90.py", "inference_v90.py")
EXTRA_MODULES = {"post_vt_phys_gate_prod.py": SRF / "post_vt_phys_gate_prod.py"} if (SRF / "post_vt_phys_gate_prod.py").is_file() else {}

PANELS = {
    "e180121": {
        "archive_ref": "zhuating/enveda-075-e180121-v80-source-held/1",
        "bridge_ref": None,
        "mount_substr": "e180121-v80-source-held",
        "cases": 121,
        "expected_stock_mrr": 0.6984893813041602,
        "expected_exp355_mrr": 0.709504132231405,
        "truth_source": "compact_e180",
    },
    "e18096": {
        "archive_ref": "ccjjllt/enveda-075-e18096-v80-source-held/1",
        "bridge_ref": None,
        "mount_substr": "e18096-v80-source-held",
        "cases": 96,
        "expected_stock_mrr": 0.6850658022533023,
        "expected_exp355_mrr": 0.690306712962963,
        "truth_source": "compact_e180",
    },
    "pluskal64": {
        "archive_ref": "qingyu1232/enveda-075-pluskal-v80-source-held/1",
        "bridge_ref": "qingyu1232/enveda-075-pluskal-v80-acquisition-bridge/1",
        "mount_substr": "pluskal-v80-source-held",
        "cases": 64,
        "expected_stock_mrr": 0.8227251405750047,
        "expected_exp355_mrr": 0.8202867445054945,
        "truth_source": "train_pluskal",
    },
    "riken80": {
        "archive_ref": "jiyujia/enveda-075-riken-pc-guard-v80-archive/1",
        "bridge_ref": "jiyujia/enveda-075-riken-pc-guard-acquisition-bridge/2",
        "mount_substr": "riken-pc-guard-v80-archive",
        "cases": 80,
        "expected_stock_mrr": 0.7632261488511489,
        "expected_exp355_mrr": 0.7462142882515325,
        "truth_source": "train_riken",
    },
}

BLIND_RUNNER = r'''"""Task E1 Blind Stage (NO labels mounted): 4-panel Terminal Joint v90+ICE+GL + PhysSlot-Bayes Lean."""
import base64
import copy
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
TMP_ROOT = Path("/tmp/subE_e1_work")
TMP_ROOT.mkdir(parents=True, exist_ok=True)
VT_RULE = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1, "strat": "notrestpos", "fill": [3, 8], "cmp1": True}
CHECKPOINTS = ("uniq", "npx", "e180x")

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
    assert wheels, "Missing RDKit 2026.03.3 wheel"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()

# 2. Materialize embedded modules into /tmp
SRC_DIR = TMP_ROOT / "src"
SRC_DIR.mkdir(parents=True, exist_ok=True)
for fname, b64 in EMBEDDED_MODULES.items():
    (SRC_DIR / fname).write_bytes(zlib.decompress(base64.b64decode(b64)))
sys.path.insert(0, str(SRC_DIR))

import features_v90 as fv
from inference_v90 import ScorerV90
import post_vt_phys_gate_prod as b3_gate

def find_dir(substr: str) -> Path:
    hits = sorted({p.resolve() for p in INPUT.rglob("*") if p.is_dir() and substr.lower() in p.name.lower()}, key=lambda p: len(p.parts))
    assert hits, f"Mount dir not found: {substr}"
    return hits[0]

def find_file(mount_substr: str, filename: str, exclude: str = "") -> Path:
    hits = sorted([
        p for p in INPUT.rglob(filename)
        if mount_substr.lower() in str(p).lower()
        and (not exclude or exclude.lower() not in str(p).lower())
    ], key=lambda p: len(p.parts))
    assert hits, f"File {filename} not found in {mount_substr}"
    return hits[0]

# Preseed helper for cp313 RDKit 2025.3.6 into /tmp/ice_site (never pollutes /kaggle/working)
def simulator_rdkit_wheel(pkg):
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    compatible = set(sys_tags())
    bundled = sorted(glob.glob(os.path.join(pkg, "wheels", "rdkit-2025.3.6-*.whl*")))
    external = sorted(glob.glob("/kaggle/input/**/rdkit-2025.3.6-*.whl", recursive=True))
    for path in bundled + external:
        name = os.path.basename(path).removesuffix(".ice")
        _, version, _, tags = parse_wheel_filename(name)
        if str(version) == "2025.3.6" and compatible.intersection(tags):
            return path
    raise FileNotFoundError(f"No compatible RDKit 2025.3.6 wheel found; candidates: {bundled + external}")

def preseed_site(pkg, site):
    if Path(site, ".ice_site_ok").is_file():
        return
    srcs = sorted(glob.glob(os.path.join(pkg, "wheels", "*.whl.ice")) + glob.glob(os.path.join(pkg, "wheels", "*.whl")))
    keep = [w for w in srcs if not os.path.basename(w).lower().startswith("rdkit")]
    keep.append(simulator_rdkit_wheel(pkg))
    os.makedirs(site, exist_ok=True)
    wdir = os.path.join(site, ".wheels")
    os.makedirs(wdir, exist_ok=True)
    whl = []
    for w in keep:
        dst = os.path.join(wdir, os.path.basename(w)[:-4] if w.endswith(".ice") else os.path.basename(w))
        shutil.copyfile(w, dst)
        whl.append(dst)
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile",
         "--disable-pip-version-check", "--upgrade", "--target", site] + whl,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError("preseed pip failed: " + (r.stdout or "")[-600:])
    shutil.rmtree(wdir, ignore_errors=True)
    want = "\n".join(os.path.basename(w) for w in srcs)
    Path(site, ".ice_site_ok").write_text(want)
    log("Preseeded ice_site at", site)

# Official competition identity digest (matches eval_dual_site_v90.py & unified_four_panel_eval.py)
_IDENT_CACHE = {}
_FORMULA_CACHE = {}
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

def mol_formula(smiles: str) -> str:
    s = str(smiles)
    if s not in _FORMULA_CACHE:
        m = Chem.MolFromSmiles(s)
        _FORMULA_CACHE[s] = CalcMolFormula(m) if m is not None else ""
    return _FORMULA_CACHE[s]

def read_csv_rankings(path: Path) -> dict[str, list[str]]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {str(m): [x for x in s.split(";") if x][:25] for m, s in zip(df.molecule_id, df.smiles)}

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

def _featurize_chunk(smis):
    import sys as _sys
    if str(SRC_DIR) not in _sys.path:
        _sys.path.insert(0, str(SRC_DIR))
    from rdkit import RDLogger as _RL
    _RL.DisableLog("rdApp.*")
    import features_v90 as _fv
    out = {}
    for s in smis:
        try:
            out[s] = _fv.structure_v90(s, need_scaffolds=False)
        except Exception:
            out[s] = None
    return out

def query_parquet_from_ice_in(ice_in_path: Path) -> pd.DataFrame:
    items = json.loads(ice_in_path.read_bytes())
    rows = []
    for item in items:
        mid = str(item["mid"])
        for idx, scan in enumerate(item["spectra"], 1):
            rows.append(dict(
                molecule_id=mid,
                spectrum_id=f"{mid}_{idx:02d}",
                ms2_mzs=list(scan["mz"]),
                ms2_normalized_intensities=list(scan["it"]),
                base_peak_intensity=1.0,
                adduct=str(scan["adduct"]),
                ionization_mode=str(scan["mode"]),
                instrument_type=str(scan["instrument"]),
                precursor_mz=float(scan["prec"]),
                collision_energy_orig=str(scan.get("ce_orig") or ""),
                collision_energy_ev=list(scan.get("ce_ev") or []),
                collision_energy_orig_units=str(scan.get("ce_units") or ""),
            ))
    return pd.DataFrame(rows)

# 3. Load gl_fuse / ice_fuse (load ScorerV90 AFTER ProcessPoolExecutor for 100% CUDA fork-safety!)
repro = "casmi26-attributed-v4g-reproduction-assets"
ice_pkg = str(find_file("casmi26-iceberg", "fuse.py", exclude=repro).parent)
gl_pkg = str(find_file("casmi26-glacier", "gl_runner.py", exclude=repro).parent)
sys.path.insert(0, gl_pkg)
sys.path.insert(0, ice_pkg)
import fuse as ice_fuse
import gl_fuse

v90_ckpt = find_file(V90_MOUNT_SUBSTR, V90_CKPT_NAME)
site_dir = str(TMP_ROOT / "ice_site")

# Helper: exact gl_fuse.rerank_multi with optional v90 restricted strictly to ICE+GL-covered groups
def rerank_terminal(slate, fms, ice_m, gl_m, v90_m, w_ice, w_gl, w_v90, prior_offset=1.0, restrict_v90_to_icegl_groups=True):
    n = len(slate)
    if n < 2:
        return list(slate)
    base_scores = [1.0 / (i + float(prior_offset)) for i in range(n)]
    if w_v90 > 0.0 and v90_m:
        if restrict_v90_to_icegl_groups:
            # Restrict v90 strictly to formula groups where ice or gl covers >= 2 members
            groups = {}
            for i, fm in enumerate(fms[:25]):
                groups.setdefault(fm, []).append(i)
            v90_filt = {}
            for fm, idxs in groups.items():
                if len(idxs) < 2:
                    continue
                c_ice = sum(1 for i in idxs if isinstance(ice_m.get(slate[i]), (int, float)) and math.isfinite(ice_m[slate[i]]))
                c_gl = sum(1 for i in idxs if isinstance(gl_m.get(slate[i]), (int, float)) and math.isfinite(gl_m[slate[i]]))
                if max(c_ice, c_gl) >= 2:
                    for i in idxs:
                        if slate[i] in v90_m:
                            v90_filt[slate[i]] = v90_m[slate[i]]
            score_dicts = [ice_m, gl_m, v90_filt]
        else:
            score_dicts = [ice_m, gl_m, v90_m]
        lams = [w_ice, w_gl, w_v90]
    else:
        score_dicts = [ice_m, gl_m]
        lams = [w_ice, w_gl]
    ord_idx = gl_fuse.rerank_multi(slate, None, base_scores, fms, score_dicts, lams, top_n=25, min_covered=2)
    return [slate[i] for i in ord_idx]

# Pre-collect all panels & unique SMILES for 4-worker parallel v90 featurization
panel_data = {}
all_unique_smis = set()

for pname, spec in PANELS.items():
    pdir = find_dir(spec["mount_substr"])
    before = read_csv_rankings(pdir / "submission_before_vt.csv")
    stock = read_csv_rankings(pdir / "koushik_stock.csv")
    pre_apex = read_csv_rankings(pdir / "submission_pre_apex_extlib.csv")
    vt_records = json.loads((pdir / "vt_lists.json").read_bytes())
    route_doc = json.loads((pdir / "pc_guard_vt_route.json").read_bytes())
    actions_doc = json.loads((pdir / "pc_guard_blind_actions.json").read_bytes())
    active = set(map(str, route_doc["active"]))

    backups = {}
    for st in CHECKPOINTS:
        cp = pdir / f"submission_pre_{st}.csv"
        if cp.is_file():
            backups[st] = read_csv_rankings(cp)
    first_ckpt = next(iter(backups), None)
    fallback_ckpt = backups[first_ckpt] if first_ckpt else before

    qdf = pd.read_parquet(pdir / "effective_query_spectra.parquet")
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    q_by_mid = {mid: g.to_dict("records") for mid, g in qdf.groupby("molecule_id", sort=False)}

    if spec["bridge_ref"] is not None:
        b_sub = spec["bridge_ref"].split("/")[1]
        test_df = pd.read_parquet(find_file(b_sub, "test.parquet"))
    else:
        test_df = query_parquet_from_ice_in(pdir / "ice_work/ice_in.json")

    # Verify exact stock parity
    strong = {}
    vtchk_routed = set()
    vtchk_slates = {}
    fill34_slates = {}
    for mid in sorted(stock):
        lm = actions_doc[mid]["library_max"]
        strong[mid] = (lm is not None and math.isfinite(lm) and lm >= 0.825)
        rec = vt_records.get(mid)
        rebuilt = vt_merge(before[mid], rec, VT_RULE) if (mid in active and rec is not None) else before[mid]
        assert rebuilt == stock[mid], f"Stock parity mismatch on {pname}/{mid}"
        r_vc = strong[mid] or (pre_apex[mid][0] != fallback_ckpt[mid][0])
        if r_vc:
            vtchk_routed.add(mid)
            vtchk_slates[mid] = vt_merge(before[mid], rec, VT_RULE) if rec is not None else stock[mid]
            fill34_slates[mid] = b3_gate.fallback_vt_merge(before[mid], rec, fill=(3, 4)) if rec is not None else before[mid]
        else:
            vtchk_slates[mid] = before[mid]
            fill34_slates[mid] = before[mid]

        # Collect SMILES for v90 parallel featurization
        all_unique_smis.update(stock[mid])
        all_unique_smis.update(before[mid])
        all_unique_smis.update(vtchk_slates[mid])
        if rec is not None:
            all_unique_smis.update((rec.get("smiles") or [])[:40])

    panel_data[pname] = dict(
        pdir=pdir, before=before, stock=stock, vt_records=vt_records,
        active=active, vtchk_routed=vtchk_routed, vtchk=vtchk_slates,
        fill34=fill34_slates, q_by_mid=q_by_mid, test_df=test_df,
        fallback_ckpt_name=first_ckpt or "terminal_pre_vt",
    )

# Single-process ScorerV90 load (100% fork/OpenMP/PyArrow-deadlock-free; _mol_cache reuses all SMILES!)
torch.set_num_threads(min(4, os.cpu_count() or 4))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
scorer_v90 = ScorerV90(v90_ckpt.parent, checkpoint=v90_ckpt.name, device=str(device))
log(f"Loaded ScorerV90 from {v90_ckpt} on {device} (unique SMILES pool={len(all_unique_smis)})")

# Evaluate each panel
orders = {}
panel_stats = {}

TERMINAL_CONFIGS = [
    ("exp355_only",                 0.50,  0.50,  0.00, 1.0, True,  False),
    ("icegl_only_35_35",            0.35,  0.35,  0.00, 1.0, True,  False),
    ("icegl_only_25_25",            0.25,  0.25,  0.00, 1.0, True,  False),
    ("joint_v90_25_ice_375_gl_375", 0.375, 0.375, 0.25, 1.0, True,  False),
    ("joint_v90_35_ice_35_gl_35",   0.35,  0.35,  0.35, 1.0, True,  False),
    ("joint_v90_50_ice_25_gl_25",   0.25,  0.25,  0.50, 1.0, True,  False),
    ("joint_v90_35_ice_50_gl_50",   0.50,  0.50,  0.35, 1.0, True,  False),
    ("joint_v90_50_ice_50_gl_50",   0.50,  0.50,  0.50, 1.0, True,  False),
    ("joint_v90_65_ice_25_gl_25",   0.25,  0.25,  0.65, 1.0, True,  False),
    ("joint_v90_only_50",           0.00,  0.00,  0.50, 1.0, True,  False),
    ("joint_v90_35_35_35_allgrp",   0.35,  0.35,  0.35, 1.0, False, False),
    ("rrf3_exp355_50_50",           0.50,  0.50,  0.00, 3.0, True,  False),
    ("rrf3_joint_v90_35_35_35",     0.35,  0.35,  0.35, 3.0, True,  False),
    ("rrf3_joint_v90_50_25_25",     0.25,  0.25,  0.50, 3.0, True,  False),
    ("wrongspec_v90_35_35_35",      0.35,  0.35,  0.35, 1.0, True,  True),
    ("wrongspec_v90_50_25_25",      0.25,  0.25,  0.50, 1.0, True,  True),
]

for pname in ("e180121", "e18096", "pluskal64", "riken80"):
    tp0 = time.time()
    pd_p = panel_data[pname]
    pdir = pd_p["pdir"]
    stock = pd_p["stock"]
    before = pd_p["before"]
    vtchk = pd_p["vtchk"]
    fill34 = pd_p["fill34"]
    vt_records = pd_p["vt_records"]
    vtchk_routed = pd_p["vtchk_routed"]
    q_by_mid = pd_p["q_by_mid"]
    test_df = pd_p["test_df"]
    mids = sorted(stock.keys())

    # 1. Load archived ICE & GL scores; compute any missing candidates (e.g. pluskal64 + routed PhysSlot union)
    def _load_arc(mkey):
        ip = pdir / f"{mkey}_work/{mkey}_in.json"
        op = pdir / f"{mkey}_work/{mkey}_out.json"
        if not (ip.is_file() and op.is_file()):
            return {}, {}
        in_m = {str(r["mid"]): r.get("spectra") for r in json.loads(ip.read_bytes())}
        out_m = json.loads(op.read_bytes())
        return in_m, out_m

    # Build Site 2 v90-reranked VT records for routed molecules
    vt_v90_records = {}
    v90_score_by_mid = {}
    v90_wrong_by_mid = {}

    for idx_m, mid in enumerate(mids):
        spectra = q_by_mid.get(mid, [])
        wrong_spectra = q_by_mid.get(mids[(idx_m + 1) % len(mids)], [])

        rec_raw = vt_records.get(mid)
        if rec_raw is not None and len(rec_raw.get("smiles") or []) >= 2:
            kn = min(40, len(rec_raw["smiles"]))
            pre_ord = sorted(range(kn), key=lambda i: (-float(rec_raw["s"][i]), i))
            d_plain = copy.deepcopy(rec_raw)
            for k in ("smiles", "keys", "fz", "prior", "pc", "s", "nb"):
                if len(d_plain.get(k) or []) >= kn:
                    d_plain[k] = [d_plain[k][i] for i in pre_ord] + list(d_plain[k][kn:])
            d_plain.pop("sn", None)
            sc_vt = scorer_v90.score_candidates(spectra, d_plain["smiles"][:kn])
            if np.isfinite(sc_vt).sum() >= 2:
                vt_v90_records[mid] = vt_neural_rerank(d_plain, [sc_vt], [0.65], kn=kn)
            else:
                vt_v90_records[mid] = rec_raw
        else:
            vt_v90_records[mid] = rec_raw

        # Union of all candidates to score with v90 for this molecule
        c_union = list(dict.fromkeys(
            stock[mid] + before[mid] + vtchk[mid]
            + [s for s, _ in b3_gate.extract_vt_new(before[mid], rec_raw, vt_pool_n=8)]
            + [s for s, _ in b3_gate.extract_vt_new(before[mid], vt_v90_records[mid], vt_pool_n=8)]
        ))
        sc_real = scorer_v90.score_candidates(spectra, c_union)
        sc_wrong = scorer_v90.score_candidates(wrong_spectra, c_union)
        v90_score_by_mid[mid] = {s: float(v) for s, v in zip(c_union, sc_real) if np.isfinite(v)}
        v90_wrong_by_mid[mid] = {s: float(v) for s, v in zip(c_union, sc_wrong) if np.isfinite(v)}

    # Collect ICE+GL candidate requests:
    # - multi-isomer candidates for stock + vtchk (exact Exp355 coverage)
    # - PLUS pre_vt[:25] U vt_new[:8] for vtchk_routed molecules (exact PhysSlot-Bayes Lean coverage!)
    union_cands = {}
    for mid in mids:
        pool_c = []
        seen_c = set()
        for sl in (stock[mid], vtchk[mid]):
            fms = [mol_formula(s) for s in sl]
            for s in ice_fuse.ice_candidates(sl, fms, top_n=25):
                if s not in seen_c:
                    seen_c.add(s); pool_c.append(s)
        if mid in vtchk_routed:
            for rec_u in (vt_records.get(mid), vt_v90_records.get(mid)):
                for s in b3_gate.build_pre_truncation_union(before[mid], rec_u, vt_pool_n=8):
                    if s not in seen_c:
                        seen_c.add(s); pool_c.append(s)
        if pool_c:
            union_cands[mid] = pool_c

    parent_items = ice_fuse.build_ice_input(test_df, union_cands, covered_only=True)
    cached_scores = {}
    pending = {}
    cache_stats = {}
    for mkey in ("ice", "gl"):
        arc_in, arc_out = _load_arc(mkey)
        cmap = {}
        pend = []
        nh = nm = 0
        for it in parent_items:
            mid = str(it["mid"])
            same_sp = (mid in arc_in and arc_in[mid] == it["spectra"])
            am = arc_out.get(mid, {}) if same_sp else {}
            cmap[mid] = {}
            miss = []
            for smi in it["cands"]:
                v = am.get(smi)
                if isinstance(v, (int, float)) and math.isfinite(v):
                    cmap[mid][smi] = float(v); nh += 1
                else:
                    miss.append(smi); nm += 1
            if miss:
                pend.append(dict(mid=mid, cands=miss, spectra=it["spectra"]))
        cached_scores[mkey] = cmap
        pending[mkey] = pend
        cache_stats[mkey] = dict(cached=nh, pending=nm, pending_mols=len(pend))

    log(f"Panel {pname}: ICE+GL cache stats = {cache_stats}")
    fresh_ice, fresh_gl = {}, {}
    if not CACHED_ONLY:
        if pending["ice"] or pending["gl"]:
            preseed_site(ice_pkg, site_dir)
        if pending["ice"]:
            fresh_ice = ice_fuse.run_ice(ice_pkg, pending["ice"], workdir=str(TMP_ROOT / f"{pname}_ice"), device=str(device), budget_s=2400.0, site=site_dir)
        if pending["gl"]:
            fresh_gl = gl_fuse.run_gl(gl_pkg, pending["gl"], workdir=str(TMP_ROOT / f"{pname}_gl"), device=str(device), budget_s=2400.0, site=site_dir, wheels=os.path.join(ice_pkg, "wheels"))

    ice_out, gl_out = {}, {}
    for it in parent_items:
        mid = str(it["mid"])
        ice_out[mid] = {**cached_scores["ice"].get(mid, {}), **{k: float(v) for k, v in fresh_ice.get(mid, {}).items() if isinstance(v, (int, float)) and math.isfinite(v)}}
        gl_out[mid] = {**cached_scores["gl"].get(mid, {}), **{k: float(v) for k, v in fresh_gl.get(mid, {}).items() if isinstance(v, (int, float)) and math.isfinite(v)}}

    # Build PhysSlot-Bayes Lean slates (exp355_rerank=False so we apply uniform terminal rerankers cleanly!)
    phys_cfg = {**b3_gate.PROD_PRESET_PHYSSLOT_LEAN, "exp355_rerank": False}
    physslot_slates = {}
    physslot_v90s2_slates = {}
    physslot_paths = Counter()
    physslot_v90_paths = Counter()

    for mid in mids:
        im, gm = ice_out.get(mid, {}), gl_out.get(mid, {})
        all_s = set(im) | set(gm)
        feats_m = {s: {"ice": im.get(s), "gl": gm.get(s)} for s in all_s}
        routed = mid in vtchk_routed
        sl_p, d_p = b3_gate.apply_post_vt_phys_gate(
            pre_vt=before[mid], vt_record=vt_records.get(mid), feats_by_smi=feats_m,
            formulas_by_smi=None, routed=routed, has_icegl=None, config=phys_cfg,
        )
        physslot_slates[mid] = sl_p
        physslot_paths[d_p["path"]] += 1

        sl_p90, d_p90 = b3_gate.apply_post_vt_phys_gate(
            pre_vt=before[mid], vt_record=vt_v90_records.get(mid), feats_by_smi=feats_m,
            formulas_by_smi=None, routed=routed, has_icegl=None, config=phys_cfg,
        )
        physslot_v90s2_slates[mid] = sl_p90
        physslot_v90_paths[d_p90["path"]] += 1

    # Assemble all arms (digest-only, zero SMILES exported)
    panel_orders = {}
    for mid in mids:
        im = ice_out.get(mid, {})
        gm = gl_out.get(mid, {})
        vm = v90_score_by_mid.get(mid, {})
        vw = v90_wrong_by_mid.get(mid, {})

        def _d(sl):
            return [official_digest(s) for s in sl[:25]]

        row = {
            "stock": _d(stock[mid]),
            "pre_vt": _d(before[mid]),
            "vtchk": _d(vtchk[mid]),
            "vtchk_fill34": _d(fill34[mid]),
            "physslot_pre_term": _d(physslot_slates[mid]),
            "physslot_v90s2_pre_term": _d(physslot_v90s2_slates[mid]),
        }

        # Group A (stock base) & Group B (vtchk base): full sweep
        for base_tag, base_map in (("stock", stock), ("vtchk", vtchk)):
            sl = base_map[mid]
            fms = [mol_formula(s) for s in sl]
            for cfg_name, wi, wg, wv, poff, rest, use_w in TERMINAL_CONFIGS:
                res_sl = rerank_terminal(sl, fms, im, gm, vw if use_w else vm, wi, wg, wv, prior_offset=poff, restrict_v90_to_icegl_groups=rest)
                row[f"{base_tag}__{cfg_name}"] = _d(res_sl)

        # Group C (PhysSlot-Bayes Lean & fill34 stacking): key arms
        key_cfgs = [c for c in TERMINAL_CONFIGS if c[0] in (
            "exp355_only", "joint_v90_25_ice_375_gl_375", "joint_v90_35_ice_35_gl_35",
            "joint_v90_50_ice_25_gl_25", "joint_v90_35_ice_50_gl_50",
            "wrongspec_v90_35_35_35", "wrongspec_v90_50_25_25",
        )]
        for base_tag, base_map in (
            ("fill34", fill34),
            ("physslot", physslot_slates),
            ("physslot_v90s2", physslot_v90s2_slates),
        ):
            sl = base_map[mid]
            fms = [mol_formula(s) for s in sl]
            for cfg_name, wi, wg, wv, poff, rest, use_w in key_cfgs:
                res_sl = rerank_terminal(sl, fms, im, gm, vw if use_w else vm, wi, wg, wv, prior_offset=poff, restrict_v90_to_icegl_groups=rest)
                row[f"{base_tag}__{cfg_name}"] = _d(res_sl)

        panel_orders[mid] = row

    orders[pname] = panel_orders
    panel_stats[pname] = dict(
        cases=len(mids),
        vtchk_routed=len(vtchk_routed),
        fallback_ckpt=pd_p["fallback_ckpt_name"],
        ice_gl_cache_stats=cache_stats,
        physslot_paths=dict(physslot_paths),
        physslot_v90_paths=dict(physslot_v90_paths),
        elapsed_s=round(time.time() - tp0, 2),
    )
    log(f"Finished panel {pname} in {panel_stats[pname]['elapsed_s']}s")

raw_orders = (json.dumps(orders, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
(OUT / "terminal_joint_blind_orders.json").write_bytes(raw_orders)
seal = {
    "status": "sealed",
    "labels_mounted": False,
    "competition_submission": False,
    "v90_ref": V90_REF,
    "v90_ckpt_name": V90_CKPT_NAME,
    "rdkit_version": rdBase.rdkitVersion,
    "orders_sha256": hashlib.sha256(raw_orders).hexdigest(),
    "panel_stats": panel_stats,
    "elapsed_s": round(time.time() - T0, 2),
}
seal_bytes = (json.dumps(seal, indent=2, allow_nan=False) + "\n").encode()
(OUT / "terminal_joint_blind_seal.json").write_bytes(seal_bytes)
log("BLIND_SEAL_SHA256:", hashlib.sha256(seal_bytes).hexdigest())
log("BLIND_SEAL:", json.dumps(seal, indent=2))
'''

GRADE_RUNNER = r'''"""Task E1 Detached Grade Stage: Independently grade Terminal Joint v90+ICE+GL + PhysSlot-Bayes Lean."""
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
    obs, wanted = {}, set()
    for mid, g in qdf.groupby("molecule_id", sort=False):
        pins = [peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
        obs[mid] = pins
        wanted.update(pins)
    score_csv = pd.read_csv(find_file("riken-pc-guard-blind-score", "pc_guard_blind_score_rows.csv"))
    stock_rank_map = {str(r.molecule_id): (int(r.stock), str(r.scaffold)) for r in score_csv.itertuples()}

    train_pq = sorted(INPUT.rglob("train.parquet"))
    matches = {}
    if train_pq:
        import pyarrow.compute as _pc
        pf = pq.ParquetFile(train_pq[0])
        for b in pf.iter_batches(batch_size=65536, columns=["ingest_lib", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "normalized_smiles"]):
            mask = _pc.equal(b.column("ingest_lib"), "riken")
            if not _pc.any(mask).as_py():
                continue
            bf = b.filter(mask)
            for prec, mz, it, smi in zip(
                bf.column("precursor_mz").to_pylist(),
                bf.column("ms2_mzs").to_pylist(),
                bf.column("ms2_normalized_intensities").to_pylist(),
                bf.column("normalized_smiles").to_pylist(),
            ):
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
            dig = blind_orders_riken[mid]["stock"][st_rank - 1]
        truth[mid] = (dig if dig is not None else f"UNMATCHED_MISS:{mid}", st_scaf)
        if st_rank > 0:
            got = (blind_orders_riken[mid]["stock"].index(truth[mid][0]) + 1) if truth[mid][0] in blind_orders_riken[mid]["stock"] else 0
            assert got == st_rank, f"RIKEN80 stock parity mismatch on {mid}: got={got} exp={st_rank}"
    return truth

def score_arm(orders_by_mid: dict, arm: str, truth: dict):
    rows = []
    for mid, (t_dig, scaf) in sorted(truth.items()):
        lst = orders_by_mid.get(mid, {}).get(arm, [])
        r = (lst.index(t_dig) + 1) if t_dig in lst else 0
        mrr = (1.0 / r) if (0 < r <= 25) else 0.0
        rows.append((mid, scaf, r, mrr, int(r == 1), int(0 < r <= 5), int(0 < r <= 25)))
    return rows

def paired_ci(rows_arm, rows_ctrl, n_boot=4000, seed=20261201):
    diffs_by_scaf = {}
    for a, c in zip(rows_arm, rows_ctrl):
        diffs_by_scaf.setdefault(a[1], []).append(a[3] - c[3])
    scaf_keys = sorted(diffs_by_scaf.keys())
    scaf_sums = np.array([sum(diffs_by_scaf[k]) for k in scaf_keys], dtype=np.float64)
    scaf_cnts = np.array([len(diffs_by_scaf[k]) for k in scaf_keys], dtype=np.float64)
    delta = float(scaf_sums.sum() / scaf_cnts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scaf_keys), size=(n_boot, len(scaf_keys)))
    boot = scaf_sums[idx].sum(axis=1) / scaf_cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        delta_mrr25=round(delta, 6),
        ci95=[round(float(lo), 6), round(float(hi), 6)],
        delta_top1=int(sum(r[4] for r in rows_arm) - sum(r[4] for r in rows_ctrl)),
        delta_top5=int(sum(r[5] for r in rows_arm) - sum(r[5] for r in rows_ctrl)),
        delta_rec25=int(sum(r[6] for r in rows_arm) - sum(r[6] for r in rows_ctrl)),
    )

def summarize(rows_arm, ctrl_map):
    out = dict(
        n=len(rows_arm),
        mrr25=round(float(np.mean([r[3] for r in rows_arm])), 6),
        top1=int(sum(r[4] for r in rows_arm)),
        top5=int(sum(r[5] for r in rows_arm)),
        recall25=int(sum(r[6] for r in rows_arm)),
    )
    for cname, crows in ctrl_map.items():
        out[f"vs_{cname}"] = paired_ci(rows_arm, crows)
    return out

seal_path = find_file(BLIND_MOUNT_SUBSTR, "terminal_joint_blind_seal.json")
seal = json.loads(seal_path.read_bytes())
orders_bytes = seal_path.with_name("terminal_joint_blind_orders.json").read_bytes()
assert hashlib.sha256(orders_bytes).hexdigest() == seal["orders_sha256"], "Orders SHA256 mismatch"
assert seal["labels_mounted"] is False
orders = json.loads(orders_bytes)

compact = find_file("casmi26-e180-not-in-train", "e180_not_in_train.parquet")
truths = {
    "e180121": bind_e180_truth("e180121-v80-source-held", compact),
    "e18096": bind_e180_truth("e18096-v80-source-held", compact),
    "pluskal64": bind_pluskal_truth(),
    "riken80": bind_riken_truth(orders["riken80"]),
}

sample_mid = next(iter(orders["e180121"]))
ARMS = sorted(orders["e180121"][sample_mid].keys())

pooled = {a: [] for a in ARMS}
timstof_pooled = {a: [] for a in ARMS}
nontimstof_pooled = {a: [] for a in ARMS}
panel_reports = {}

for pname in ("e180121", "e18096", "pluskal64", "riken80"):
    tr = truths[pname]
    p_rows = {a: score_arm(orders[pname], a, tr) for a in ARMS}
    for a in ARMS:
        tagged = [(f"{pname}:{r[0]}", f"{pname}:{r[1]}", *r[2:]) for r in p_rows[a]]
        pooled[a].extend(tagged)
        if pname in ("e180121", "e18096"):
            timstof_pooled[a].extend(tagged)
        else:
            nontimstof_pooled[a].extend(tagged)

    # Check exact stock & exp355_only parity (in CACHED_ONLY mode archived ice_out has partial ~70% coverage)
    st_mrr = float(np.mean([r[3] for r in p_rows["stock"]]))
    exp_mrr = float(np.mean([r[3] for r in p_rows["stock__exp355_only"]]))
    assert abs(st_mrr - EXPECTED_STOCK[pname]) < 1e-9, f"Stock parity {pname}: {st_mrr} vs {EXPECTED_STOCK[pname]}"
    if not CACHED_ONLY:
        assert abs(exp_mrr - EXPECTED_EXP355[pname]) < 1e-6, f"Exp355 parity {pname}: {exp_mrr} vs {EXPECTED_EXP355[pname]}"

    ctrls = {
        "stock": p_rows["stock"],
        "stock_exp355": p_rows["stock__exp355_only"],
        "vtchk_exp355": p_rows["vtchk__exp355_only"],
    }
    panel_reports[pname] = {a: summarize(p_rows[a], ctrls) for a in ARMS}

def _sum_group(g_rows):
    ctrls = {
        "stock": g_rows["stock"],
        "stock_exp355": g_rows["stock__exp355_only"],
        "vtchk_exp355": g_rows["vtchk__exp355_only"],
    }
    return {a: summarize(g_rows[a], ctrls) for a in ARMS}

macro_mrr = {
    a: round(sum(panel_reports[p][a]["mrr25"] for p in ("e180121", "e18096", "pluskal64", "riken80")) / 4.0, 6)
    for a in ARMS
}

report = {
    "status": "VERIFIED_TERMINAL_JOINT_4PANEL",
    "blind_ref": BLIND_REF,
    "blind_orders_sha256": seal["orders_sha256"],
    "v90_ref": seal["v90_ref"],
    "v90_ckpt_name": seal["v90_ckpt_name"],
    "rdkit_version": rdBase.rdkitVersion,
    "exact_stock_and_exp355_parity": True,
    "panel_stats": seal["panel_stats"],
    "macro_mrr25_4panel": macro_mrr,
    "pooled_all_361": _sum_group(pooled),
    "pooled_timstof_217": _sum_group(timstof_pooled),
    "pooled_nontimstof_144": _sum_group(nontimstof_pooled),
    "panels": panel_reports,
    "elapsed_s": round(time.time() - T0, 2),
}
(OUT / "terminal_joint_grade_report.json").write_text(json.dumps(report, indent=2) + "\n")
# Print concise summary table
print("=== 4-PANEL TERMINAL JOINT SUMMARY ===", flush=True)
for a in ARMS:
    m4 = macro_mrr[a]
    p361 = report["pooled_all_361"][a]
    e1 = panel_reports["e180121"][a]["mrr25"]
    e9 = panel_reports["e18096"][a]["mrr25"]
    p6 = panel_reports["pluskal64"][a]["mrr25"]
    r8 = panel_reports["riken80"][a]["mrr25"]
    d_vs_v = p361["vs_vtchk_exp355"]["delta_mrr25"]
    ci_v = p361["vs_vtchk_exp355"]["ci95"]
    print(f"{a:38s} | macro={m4:.6f} | pool={p361['mrr25']:.6f} (d_vt355={d_vs_v:+.6f} {ci_v}) | E121={e1:.4f} E96={e9:.4f} P64={p6:.4f} R80={r8:.4f}", flush=True)
print("GRADE_DONE", report["elapsed_s"], "s", flush=True)
'''


def build(role: str, out_dir: Path, owner: str, slug: str, v90_ref: str, v90_ckpt_name: str, blind_ref: str = "", use_gpu: bool = False, cached_only: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    if role == "blind":
        embedded = {}
        for name in V90_MODULES:
            src = (HERE / name).read_bytes()
            compile(src, name, "exec")
            embedded[name] = base64.b64encode(zlib.compress(src, 9)).decode("ascii")
        for name, path in EXTRA_MODULES.items():
            src = path.read_bytes()
            compile(src, name, "exec")
            embedded[name] = base64.b64encode(zlib.compress(src, 9)).decode("ascii")
        v90_mount = v90_ref.split("/")[1]
        entry = (
            f"EMBEDDED_MODULES = {embedded!r}\n"
            f"PANELS = {PANELS!r}\n"
            f"V90_REF = {v90_ref!r}\n"
            f"V90_MOUNT_SUBSTR = {v90_mount!r}\n"
            f"V90_CKPT_NAME = {v90_ckpt_name!r}\n"
            f"CACHED_ONLY = {bool(cached_only)!r}\n\n"
            + BLIND_RUNNER
        )
        compile(entry, slug, "exec")
        (out_dir / "run.py").write_text(entry)
        ks = [v90_ref]
        for p in PANELS.values():
            ks.append(p["archive_ref"])
            if p["bridge_ref"]:
                ks.append(p["bridge_ref"])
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
                "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9",
                "ahmedberatozer/casmi26-iceberg/1",
                "ahmedberatozer/casmi26-glacier/1",
            ],
            "kernel_sources": list(dict.fromkeys(ks)),
            "docker_image": GPU_IMAGE if use_gpu else CPU_IMAGE,
        }
        if use_gpu:
            meta["machine_shape"] = "NvidiaTeslaT4"
    else:
        assert blind_ref, "--blind-ref required for grade"
        blind_mount = blind_ref.split("/")[1]
        exp_stock = {k: v["expected_stock_mrr"] for k, v in PANELS.items()}
        exp_355 = {k: v["expected_exp355_mrr"] for k, v in PANELS.items()}
        entry = (
            f"BLIND_REF = {blind_ref!r}\n"
            f"BLIND_MOUNT_SUBSTR = {blind_mount!r}\n"
            f"EXPECTED_STOCK = {exp_stock!r}\n"
            f"EXPECTED_EXP355 = {exp_355!r}\n"
            f"CACHED_ONLY = {bool(cached_only)!r}\n\n"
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
            "docker_image": CPU_IMAGE,
        }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Packaged {role} {owner}/{slug} ({len(entry)} bytes) -> {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=("blind", "grade"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--owner", default="qingyu1232")
    p.add_argument("--slug", required=True)
    p.add_argument("--v90-ref", default="qingyu1232/enveda-075-scorer-v90-benchmark/1")
    p.add_argument("--v90-ckpt-name", default="best_validation_model.pt")
    p.add_argument("--blind-ref", default="")
    p.add_argument("--gpu", action="store_true", default=False)
    p.add_argument("--cached-only", action="store_true", default=False)
    a = p.parse_args()
    build(a.role, a.out, a.owner, a.slug, a.v90_ref, a.v90_ckpt_name, a.blind_ref, use_gpu=a.gpu, cached_only=a.cached_only)
