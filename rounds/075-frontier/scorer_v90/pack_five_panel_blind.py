"""Package 5-Panel Zero-Leak Blind Post-Pipeline & e004 Outsider Feature/Scoring Kernel on Kaggle CPU.

Panels (N = 471 total cases, 100% identity + generic Murcko scaffold zero-leak for v90_benchmark):
  - e180121   (121 cases, timsTOF [M+H]+, out-of-library)
  - e18096    ( 96 cases, timsTOF [M+H]+, out-of-library)
  - pluskal64 ( 64 cases, Orbitrap [M+H]+, library-hit-heavy)
  - riken80   ( 80 cases, Q-TOF [M+H]+, library-hit-heavy)
  - mb110     (110 cases, External MassBank 2026-11, multi-source out-of-library)

Exports strictly label-free digest-only blind feature bundle (`five_panel_blind_features.json.gz`)
and SHA256 seal (`five_panel_blind_seal.json`) for detached CPU grading on `jiyujia`.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
V90_MODULES = ("features_v90.py", "model_v90.py", "inference_v90.py")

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
    "mb110": {
        "archive_ref": "ccjjllt/enveda-075-0511-mb110-native-top5/1",
        "mount_substr": "0511-mb110-native-top5",
        "cases": 110,
    },
}

BLIND_RUNNER = r'''"""5-Panel (N=471) Strictly Label-Free Blind Feature & Zero-Leak v90/v80/x1 Scoring on Kaggle CPU."""
import base64
import copy
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
TMP = Path("/tmp/subf1_blind")
TMP.mkdir(parents=True, exist_ok=True)
VT_RULE = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1, "strat": "notrestpos", "fill": [3, 8], "cmp1": True}
CHECKPOINTS = ("uniq", "npx", "e180x")
OUTSIDER_CAP = 60


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# 1. Install official RDKit 2026.03.3 wheel BEFORE any RDKit/worker imports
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

# 2. Materialize embedded v90 modules into /tmp/v90_src
SRC_DIR = TMP / "v90_src"
SRC_DIR.mkdir(parents=True, exist_ok=True)
for fname, b64 in EMBEDDED_MODULES.items():
    (SRC_DIR / fname).write_bytes(zlib.decompress(base64.b64decode(b64)))
sys.path.insert(0, str(SRC_DIR))


def find_dir(substr: str) -> Path:
    hits = sorted(
        {p.resolve() for p in INPUT.rglob("*") if p.is_dir() and substr.lower() in p.name.lower()},
        key=lambda p: len(p.parts),
    )
    assert hits, f"Mount dir not found: {substr}"
    return hits[0]


def find_file(mount_substr: str, filename: str, exclude: str = "") -> Path:
    hits = sorted(
        [
            p
            for p in INPUT.rglob(filename)
            if mount_substr.lower() in str(p).lower()
            and (not exclude or exclude.lower() not in str(p).lower())
        ],
        key=lambda p: len(p.parts),
    )
    assert hits, f"File {filename} not found in {mount_substr}"
    return hits[0]


def read_csv_rankings(path: Path) -> dict[str, list[str]]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {str(m): [x for x in s.split(";") if x][:25] for m, s in zip(df.molecule_id, df.smiles)}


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


def _r5(v):
    if v is None:
        return None
    f = float(v)
    return round(f, 5) if math.isfinite(f) else None


def _e004_channels(e004: dict, mid: str):
    eng = e004.get("engine2", {}).get(mid) or {}
    pc = e004.get("pubchem", {}).get(mid) or {}
    fo = list(e004.get("fusion_overflow", {}).get(mid) or [])
    e2 = list(eng.get("smiles") or [])
    mt = list(e004.get("base_tail", {}).get(mid) or [])
    pc_list = list(pc.get("pc") or [])
    pf = list(e004.get("prefusion", {}).get(mid) or [])
    pc_fz_raw = list(pc.get("pc_fz") or [])
    pc_fz_map = {}
    for s, fz in zip(pc_list, pc_fz_raw):
        try:
            fv_val = float(fz)
            if math.isfinite(fv_val):
                pc_fz_map.setdefault(str(s), fv_val)
        except Exception:
            pass
    pc_S = _r5(pc.get("S"))
    pc_top_pop = _r5(pc.get("top_pop"))
    return dict(fo=fo, e2=e2, mt=mt, pc=pc_list, pf=pf, pc_fz_map=pc_fz_map, pc_S=pc_S, pc_top_pop=pc_top_pop)


# 3. Load natural products key table (optional graceful fallback)
np_keys = set()
npt_hits = sorted(INPUT.rglob("natural_products.parquet"))
if npt_hits:
    import pyarrow.parquet as pq
    cols = [c for c in ("ik14", "scorer_key") if c in pq.read_schema(npt_hits[0]).names]
    if cols:
        tbl = pq.read_table(npt_hits[0], columns=cols)
        for c in cols:
            np_keys.update(str(v)[:14] for v in tbl[c].to_pylist() if v)
log(f"Loaded natural_products keys: {len(np_keys)}")

# 4. Load all 5 panels and gather unique SMILES BEFORE importing torch!
panel_raw = {}
all_unique_smis = set()
parity_checks = {}

for pname, spec in PANELS.items():
    pdir = find_dir(spec["mount_substr"])
    before = read_csv_rankings(pdir / "submission_before_vt.csv")
    stock = read_csv_rankings(pdir / "koushik_stock.csv")
    assert len(stock) == spec["cases"], f"{pname}: expected {spec['cases']}, got {len(stock)}"
    vt_records = json.loads((pdir / "vt_lists.json").read_bytes()) if (pdir / "vt_lists.json").is_file() else {}
    e004 = json.loads((pdir / "e004_candidate_inputs.json").read_bytes())
    ev_df = pd.read_parquet(pdir / "frozen_candidate_evidence.parquet")
    ev_df["molecule_id"] = ev_df["molecule_id"].astype(str)
    ev_lib = ev_df.groupby("molecule_id")["library_max"].max().to_dict() if "library_max" in ev_df.columns else {}
    ev_proxy = ev_df.groupby("molecule_id")["proxy_gl"].any().to_dict() if "proxy_gl" in ev_df.columns else {}

    actions_doc = json.loads((pdir / "pc_guard_blind_actions.json").read_bytes()) if (pdir / "pc_guard_blind_actions.json").is_file() else {}
    prov_doc = json.loads((pdir / "final_top5_c41_provenance.json").read_bytes()) if (pdir / "final_top5_c41_provenance.json").is_file() else {}
    prov_lib = prov_doc.get("library") or {}

    pre_apex = read_csv_rankings(pdir / "submission_pre_apex_extlib.csv") if (pdir / "submission_pre_apex_extlib.csv").is_file() else None
    post_apex = read_csv_rankings(pdir / "pc_guard_post_apex.csv") if (pdir / "pc_guard_post_apex.csv").is_file() else None

    backups = {}
    for st in CHECKPOINTS:
        for fn in (f"submission_pre_{st}.csv", f"pc_guard_pre_{st}.csv"):
            cp = pdir / fn
            if cp.is_file():
                backups[st] = read_csv_rankings(cp)
                break
    first_ckpt = next(iter(backups), None)
    fallback_ckpt = backups[first_ckpt] if first_ckpt else before

    if (pdir / "effective_query_spectra.parquet").is_file():
        qdf = pd.read_parquet(pdir / "effective_query_spectra.parquet")
    else:
        qdf = query_parquet_from_ice_in(pdir / "ice_work/ice_in.json")
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    q_by_mid = {mid: g.to_dict("records") for mid, g in qdf.groupby("molecule_id", sort=False)}

    ice_out = json.loads((pdir / "ice_work/ice_out.json").read_bytes()) if (pdir / "ice_work/ice_out.json").is_file() else {}
    gl_out = json.loads((pdir / "gl_work/gl_out.json").read_bytes()) if (pdir / "gl_work/gl_out.json").is_file() else {}

    if (pdir / "pc_guard_vt_route.json").is_file():
        route_doc = json.loads((pdir / "pc_guard_vt_route.json").read_bytes())
        active = set(map(str, route_doc["active"]))
    else:
        active = set(str(k) for k in vt_records.keys())

    lib_max_map = {}
    apex_hit_map = {}
    pre_apex_diff_before = {}
    vtchk_routed = set()
    vtchk_slates = {}
    n_parity_ok = 0

    for mid in sorted(stock):
        if mid in actions_doc and actions_doc[mid].get("library_max") is not None:
            lm = float(actions_doc[mid]["library_max"])
        elif mid in prov_lib and prov_lib[mid] is not None:
            lm = float(prov_lib[mid])
        else:
            lm = float(ev_lib.get(mid, 0.0) or 0.0)
        if not math.isfinite(lm):
            lm = 0.0
        lib_max_map[mid] = lm

        if pre_apex is not None and post_apex is not None:
            apex_hit_map[mid] = bool(pre_apex[mid] and post_apex[mid] and pre_apex[mid][0] != post_apex[mid][0])
        else:
            apex_hit_map[mid] = False
        pre_apex_diff_before[mid] = bool(pre_apex is not None and pre_apex[mid] and before[mid] and pre_apex[mid][0] != before[mid][0])

        rec = vt_records.get(mid)
        rebuilt = vt_merge(before[mid], rec, VT_RULE) if (mid in active and rec is not None) else before[mid]
        if rebuilt == stock[mid]:
            n_parity_ok += 1
        elif pname != "mb110":
            raise AssertionError(f"Stock parity mismatch on {pname}/{mid}")

        if pname != "mb110" and pre_apex is not None:
            r_vc = (lm >= 0.825) or (pre_apex[mid][0] != fallback_ckpt[mid][0])
            if r_vc:
                vtchk_routed.add(mid)
                vtchk_slates[mid] = vt_merge(before[mid], rec, VT_RULE) if rec is not None else stock[mid]
            else:
                vtchk_slates[mid] = before[mid]
        else:
            if mid in active and rec is not None:
                vtchk_routed.add(mid)
            vtchk_slates[mid] = stock[mid]

        all_unique_smis.update(stock[mid])
        all_unique_smis.update(before[mid])
        all_unique_smis.update(vtchk_slates[mid])
        if rec is not None:
            all_unique_smis.update((rec.get("smiles") or [])[:40])
        ch = _e004_channels(e004, mid)
        for key in ("fo", "e2", "mt", "pc", "pf"):
            for s in ch[key][:100]:
                s2 = str(s).strip()
                if s2 and s2 != "CCO":
                    all_unique_smis.add(s2)

    parity_checks[pname] = {
        "cases": len(stock),
        "stock_vt_parity": f"{n_parity_ok}/{len(stock)}",
        "has_ice_out": bool(ice_out),
        "has_gl_out": bool(gl_out),
        "vt_active": len(active),
        "vtchk_routed": len(vtchk_routed),
        "n_lib_ge_080": int(sum(v >= 0.80 for v in lib_max_map.values())),
        "n_lib_ge_0825": int(sum(v >= 0.825 for v in lib_max_map.values())),
        "n_apex_hit": int(sum(apex_hit_map.values())),
    }
    log(f"Loaded panel {pname}: {json.dumps(parity_checks[pname])}")
    panel_raw[pname] = dict(
        before=before, stock=stock, vt_records=vt_records, e004=e004,
        q_by_mid=q_by_mid, ice_out=ice_out, gl_out=gl_out,
        lib_max=lib_max_map, apex_hit=apex_hit_map, pre_apex_diff_before=pre_apex_diff_before,
        proxy_gl=ev_proxy, active=active, vtchk_routed=vtchk_routed, vtchk=vtchk_slates,
    )

# 5. Parallel 4-core RDKit featurization BEFORE importing torch (100% fork-safe!)
smi_list = sorted(s for s in all_unique_smis if isinstance(s, str) and s.strip())
log(f"Starting 4-core parallel RDKit featurization of {len(smi_list)} unique SMILES...")
t_feat = time.time()


def _worker_featurize(chunk: list[str]):
    import sys as _sys
    if str(SRC_DIR) not in _sys.path:
        _sys.path.insert(0, str(SRC_DIR))
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    import features_v90 as _fv
    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    m2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    out = []
    for s in chunk:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            dig = "INVALID:" + hashlib.sha256(s.encode()).hexdigest()[:16]
            out.append((s, dig, "", "", None, None))
            continue
        try:
            Chem.RemoveStereochemistry(mol)
            can = taut.Canonicalize(mol)
            ik14 = Chem.MolToInchiKey(can)[:14]
            heavy = {}
            for a in can.GetAtoms():
                sym = a.GetSymbol()
                if sym != "H":
                    heavy[sym] = heavy.get(sym, 0) + 1
            payload = json.dumps([ik14, sorted(heavy.items())], separators=(",", ":")).encode()
            dig = hashlib.sha256(payload).hexdigest()
            fm = CalcMolFormula(can)
            fp_arr = m2_gen.GetFingerprintAsNumPy(can).astype(np.uint8)
            fp_packed = np.packbits(fp_arr)
            v90_d = _fv.structure_v90(s, need_scaffolds=False)
            out.append((s, dig, ik14, fm, v90_d, fp_packed))
        except Exception:
            dig = "INVALID:" + hashlib.sha256(s.encode()).hexdigest()[:16]
            out.append((s, dig, "", "", None, None))
    return out


n_workers = min(4, os.cpu_count() or 4)
chunk_sz = max(256, len(smi_list) // (n_workers * 8) + 1)
chunks = [smi_list[i : i + chunk_sz] for i in range(0, len(smi_list), chunk_sz)]
smi_digest = {}
smi_ik14 = {}
smi_formula = {}
v90_mol_cache = {}
v80_fp_packed_cache = {}

with ProcessPoolExecutor(max_workers=n_workers) as pool:
    for res_chunk in pool.map(_worker_featurize, chunks):
        for s, dig, ik14, fm, v90_d, fp_p in res_chunk:
            smi_digest[s] = dig
            smi_ik14[s] = ik14
            smi_formula[s] = fm
            v90_mol_cache[s] = v90_d
            v80_fp_packed_cache[s] = fp_p

feat_s = round(time.time() - t_feat, 2)
log(f"Parallel RDKit featurization done in {feat_s}s ({len(smi_digest)} SMILES, valid_v90={sum(v is not None for v in v90_mol_cache.values())})")

# 6. Import torch AFTER fork pool closes, load v90_benchmark + v80 + x1full + gl_fuse
import torch
import features_v90 as fv
from model_v90 import LegacyV80Model
from inference_v90 import ScorerV90

gl_pkg = str(find_file("casmi26-glacier", "gl_fuse.py").parent)
sys.path.insert(0, gl_pkg)
import gl_fuse

torch.set_num_threads(n_workers)
device = torch.device("cpu")

v90_ckpt = find_file("enveda-075-v90-bench-weights", "best_validation_model.pt")
v80_ckpt = find_file("casmi26-scorer-train-v80", "final_model.pt")
x1_ckpt = find_file("casmi-scorer-x1full", "final_model.pt")
v90_ckpt_sha256 = hashlib.sha256(v90_ckpt.read_bytes()).hexdigest()

scorer_v90 = ScorerV90(v90_ckpt.parent, checkpoint=v90_ckpt.name, device="cpu")
scorer_v90._mol_cache = v90_mol_cache


class FastLegacyScorer:
    def __init__(self, ckpt_path: Path, fp_cache: dict):
        cdir = ckpt_path.parent
        cfg_p = cdir / "config_used.json"
        if not cfg_p.is_file():
            cfg_p = cdir / "config.json"
        self.cfg = json.loads(cfg_p.read_text())
        self.model = LegacyV80Model(self.cfg).to(device)
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.eval()
        self.fp_cache = fp_cache

    @torch.inference_mode()
    def score_candidates(self, spectra: list[dict], candidates: list[str]) -> np.ndarray:
        recs = []
        max_p = int(self.cfg.get("max_peaks", 96))
        min_p = int(self.cfg.get("min_peaks", 3))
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
        T0_x = torch.as_tensor(np.stack([r[0] for r in recs]), dtype=torch.float32)
        T1_l = torch.as_tensor([r[1] for r in recs], dtype=torch.long)
        T2_m = torch.as_tensor(np.stack([r[2] for r in recs]), dtype=torch.float32)
        T3_a = torch.as_tensor([r[3] for r in recs], dtype=torch.long)
        zq, pq = self.model.encode_spectra(T0_x, T1_l, T2_m, T3_a)
        zq, pq = zq.mean(0), pq.mean(0)
        valid_idx, fps = [], []
        for i, smi in enumerate(candidates):
            p = self.fp_cache.get(smi)
            if p is not None:
                valid_idx.append(i)
                fps.append(p)
        if not valid_idx:
            return out
        F_u8 = np.unpackbits(np.stack(fps), axis=1)[:, :2048].astype(np.float32)
        F_t = torch.from_numpy(F_u8)
        sc = (self.model.encode_molecules(F_t) @ zq) / self.cfg["temperature"] + self.cfg["fp_score_weight"] * (F_t @ pq) / self.cfg["fp_bits"]
        out[valid_idx] = sc.float().numpy().astype(np.float64)
        return out


scorer_v80 = FastLegacyScorer(v80_ckpt, v80_fp_packed_cache)
scorer_x1 = FastLegacyScorer(x1_ckpt, v80_fp_packed_cache)
log(f"Loaded scorers on CPU: v90={v90_ckpt.name} (sha={v90_ckpt_sha256[:12]}), v80, x1full")


def rerank_terminal_same_formula(slate, ice_m, gl_m, v90_m, w_ice, w_gl, w_v90):
    n = len(slate)
    if n < 2 or not (ice_m or gl_m):
        return list(slate)
    fms = [smi_formula.get(s, "") for s in slate]
    base_scores = [1.0 / (i + 1.0) for i in range(n)]
    if w_v90 > 0.0 and v90_m:
        groups = {}
        for i, fm in enumerate(fms[:25]):
            groups.setdefault(fm, []).append(i)
        v90_filt = {}
        for fm, idxs in groups.items():
            if len(idxs) < 2:
                continue
            ci = sum(1 for i in idxs if isinstance(ice_m.get(slate[i]), (int, float)) and math.isfinite(ice_m[slate[i]]))
            cg = sum(1 for i in idxs if isinstance(gl_m.get(slate[i]), (int, float)) and math.isfinite(gl_m[slate[i]]))
            if max(ci, cg) >= 2:
                for i in idxs:
                    if slate[i] in v90_m:
                        v90_filt[slate[i]] = v90_m[slate[i]]
        sdicts = [ice_m, gl_m, v90_filt]
        lams = [w_ice, w_gl, w_v90]
    else:
        sdicts = [ice_m, gl_m]
        lams = [w_ice, w_gl]
    ord_idx = gl_fuse.rerank_multi(slate, None, base_scores, fms, sdicts, lams, top_n=25, min_covered=2)
    return [slate[i] for i in ord_idx]


# 7. Score all 5 panels (real + circular +1 wrong-spectrum negative control)
t_score = time.time()
export_panels = {}
panel_timings = {}

for pname in ("e180121", "e18096", "pluskal64", "riken80", "mb110"):
    tp0 = time.time()
    pr = panel_raw[pname]
    mids = sorted(pr["stock"].keys())
    p_out = {}

    for idx_m, mid in enumerate(mids):
        spectra = pr["q_by_mid"].get(mid, [])
        wrong_spectra = pr["q_by_mid"].get(mids[(idx_m + 1) % len(mids)], [])

        # Site-2 zero-leak v90 VT rerank (exact eval_terminal_joint_v90 rule: [sc_v90], [0.65], fill=[3,8])
        rec_raw = pr["vt_records"].get(mid)
        if rec_raw is not None and len(rec_raw.get("smiles") or []) >= 2:
            kn = min(40, len(rec_raw["smiles"]))
            pre_ord = sorted(range(kn), key=lambda i: (-float(rec_raw["s"][i]), i))
            d_plain = copy.deepcopy(rec_raw)
            for k in ("smiles", "keys", "fz", "prior", "pc", "s", "nb"):
                if len(d_plain.get(k) or []) >= kn:
                    d_plain[k] = [d_plain[k][i] for i in pre_ord] + list(d_plain[k][kn:])
            d_plain.pop("sn", None)
            sc_vt = scorer_v90.score_candidates(spectra, d_plain["smiles"][:kn])
            rec_v90 = vt_neural_rerank(d_plain, [sc_vt], [0.65], kn=kn) if np.isfinite(sc_vt).sum() >= 2 else rec_raw
        else:
            rec_v90 = rec_raw

        if mid in pr["vtchk_routed"] and rec_v90 is not None:
            sl_vtchk_v90s2 = vt_merge(pr["before"][mid], rec_v90, VT_RULE)
        else:
            sl_vtchk_v90s2 = list(pr["vtchk"][mid])

        # Archived ICE+GL scores
        ice_m = pr["ice_out"].get(mid, {}) or {}
        gl_m = pr["gl_out"].get(mid, {}) or {}

        # Score base slates first for E1 Terminal Joint (0.375 ICE + 0.375 GL + 0.25 v90)
        sl_vtchk_exp355 = rerank_terminal_same_formula(pr["vtchk"][mid], ice_m, gl_m, {}, 0.50, 0.50, 0.0)
        v90_s2_arr = scorer_v90.score_candidates(spectra, sl_vtchk_v90s2)
        v90_s2_map = {s: float(v) for s, v in zip(sl_vtchk_v90s2, v90_s2_arr) if np.isfinite(v)}
        sl_vtchk_v90s2_e1 = rerank_terminal_same_formula(sl_vtchk_v90s2, ice_m, gl_m, v90_s2_map, 0.375, 0.375, 0.25)

        # Extract e004 channels & best 1-based channel ranks by official_digest
        ch = _e004_channels(pr["e004"], mid)
        chan_ranks = {}  # digest -> [fo_r, e2_r, mt_r, pc_r, pf_r]
        pc_fz_by_dig = {}
        for c_idx, key in enumerate(("fo", "e2", "mt", "pc", "pf")):
            for r1, raw_s in enumerate(ch[key][:100], 1):
                s2 = str(raw_s).strip()
                if not s2 or s2 == "CCO":
                    continue
                dg = smi_digest.get(s2)
                if not dg or dg.startswith("INVALID:"):
                    continue
                arr = chan_ranks.setdefault(dg, [0, 0, 0, 0, 0])
                if arr[c_idx] == 0:
                    arr[c_idx] = r1
                if key == "pc" and s2 in ch["pc_fz_map"] and dg not in pc_fz_by_dig:
                    pc_fz_by_dig[dg] = ch["pc_fz_map"][s2]

        # Round-robin Top-60 prior-anchored outsiders (dedup by official_digest, excluding sl_vtchk_v90s2_e1)
        taken_e1 = {smi_digest[s] for s in sl_vtchk_v90s2_e1 if s in smi_digest}
        lists_4 = [ch["fo"][:100], ch["e2"][:100], ch["mt"][:100], ch["pc"][:100]]
        max_depth = max((len(v) for v in lists_4), default=0)
        outsider_smis = []
        outsider_digs = []
        seen_out_digs = set(taken_e1)
        for d_i in range(max_depth):
            if len(outsider_digs) >= OUTSIDER_CAP:
                break
            for lst in lists_4:
                if d_i >= len(lst) or len(outsider_digs) >= OUTSIDER_CAP:
                    continue
                s2 = str(lst[d_i]).strip()
                if not s2 or s2 == "CCO":
                    continue
                dg = smi_digest.get(s2)
                if not dg or dg.startswith("INVALID:") or dg in seen_out_digs:
                    continue
                seen_out_digs.add(dg)
                outsider_smis.append(s2)
                outsider_digs.append(dg)

        # Also ensure top-60 outsiders excluding stock are covered in union!
        taken_stock = {smi_digest[s] for s in pr["stock"][mid] if s in smi_digest}
        outsider_stock_digs = []
        seen_os = set(taken_stock)
        extra_os_smis = []
        for d_i in range(max_depth):
            if len(outsider_stock_digs) >= OUTSIDER_CAP:
                break
            for lst in lists_4:
                if d_i >= len(lst) or len(outsider_stock_digs) >= OUTSIDER_CAP:
                    continue
                s2 = str(lst[d_i]).strip()
                if not s2 or s2 == "CCO":
                    continue
                dg = smi_digest.get(s2)
                if not dg or dg.startswith("INVALID:") or dg in seen_os:
                    continue
                seen_os.add(dg)
                outsider_stock_digs.append(dg)
                if dg not in seen_out_digs:
                    extra_os_smis.append(s2)

        # Build canonical digest -> representative SMILES union across ALL slates & outsiders
        dig_to_smi = {}
        for seq in (pr["before"][mid], pr["stock"][mid], pr["vtchk"][mid], sl_vtchk_v90s2, sl_vtchk_exp355, sl_vtchk_v90s2_e1, outsider_smis, extra_os_smis):
            for s in seq:
                dg = smi_digest.get(s)
                if dg and dg not in dig_to_smi:
                    dig_to_smi[dg] = s

        union_digs = list(dig_to_smi.keys())
        union_smis = [dig_to_smi[dg] for dg in union_digs]

        # Score ALL union candidates with v90, v80, x1 on REAL and CIRCULAR +1 WRONG spectra
        v90_r = scorer_v90.score_candidates(spectra, union_smis)
        v90_w = scorer_v90.score_candidates(wrong_spectra, union_smis)
        v80_r = scorer_v80.score_candidates(spectra, union_smis)
        v80_w = scorer_v80.score_candidates(wrong_spectra, union_smis)
        x1_r = scorer_x1.score_candidates(spectra, union_smis)
        x1_w = scorer_x1.score_candidates(wrong_spectra, union_smis)

        rr_rank_e1 = {dg: i + 1 for i, dg in enumerate(outsider_digs)}
        rr_rank_st = {dg: i + 1 for i, dg in enumerate(outsider_stock_digs)}

        cands_rec = {}
        for i, (dg, smi) in enumerate(zip(union_digs, union_smis)):
            cr = chan_ranks.get(dg, [0, 0, 0, 0, 0])
            ik14 = smi_ik14.get(smi, "")
            cands_rec[dg] = {
                "fm": smi_formula.get(smi, ""),
                "is_np": bool(ik14 and ik14 in np_keys),
                "fo_r": cr[0],
                "e2_r": cr[1],
                "mt_r": cr[2],
                "pc_r": cr[3],
                "pf_r": cr[4],
                "rr_e1": rr_rank_e1.get(dg, 0),
                "rr_st": rr_rank_st.get(dg, 0),
                "pc_fz": _r5(pc_fz_by_dig.get(dg)),
                "ice": _r5(ice_m.get(smi)),
                "gl": _r5(gl_m.get(smi)),
                "v90": _r5(v90_r[i]),
                "v80": _r5(v80_r[i]),
                "x1": _r5(x1_r[i]),
                "v90_w": _r5(v90_w[i]),
                "v80_w": _r5(v80_w[i]),
                "x1_w": _r5(x1_w[i]),
            }

        def _to_digs(seq):
            seen_d = set()
            out_d = []
            for s in seq:
                dg = smi_digest.get(s)
                if dg and dg not in seen_d:
                    seen_d.add(dg)
                    out_d.append(dg)
            return out_d[:25]

        adducts = sorted({str(r.get("adduct") or "") for r in spectra if r.get("adduct")})
        p_out[mid] = {
            "meta": {
                "library_max": _r5(pr["lib_max"][mid]),
                "apex_hit": bool(pr["apex_hit"][mid]),
                "pre_apex_diff_before": bool(pr["pre_apex_diff_before"][mid]),
                "vt_routed": bool(mid in pr["active"]),
                "vtchk_routed": bool(mid in pr["vtchk_routed"]),
                "proxy_gl": bool(pr["proxy_gl"].get(mid, False)),
                "n_scans": len(spectra),
                "adducts": adducts,
                "pc_S": ch["pc_S"],
                "pc_top_pop": ch["pc_top_pop"],
                "has_icegl": bool(ice_m or gl_m),
            },
            "slates": {
                "before": _to_digs(pr["before"][mid]),
                "stock": _to_digs(pr["stock"][mid]),
                "vtchk": _to_digs(pr["vtchk"][mid]),
                "vtchk_v90s2": _to_digs(sl_vtchk_v90s2),
                "vtchk_exp355": _to_digs(sl_vtchk_exp355),
                "vtchk_v90s2_e1": _to_digs(sl_vtchk_v90s2_e1),
            },
            "outsiders_e1": outsider_digs,
            "outsiders_stock": outsider_stock_digs,
            "cands": cands_rec,
        }

    export_panels[pname] = p_out
    panel_timings[pname] = round(time.time() - tp0, 2)
    log(f"Scored panel {pname} ({len(p_out)} mols) in {panel_timings[pname]}s")

score_s = round(time.time() - t_score, 2)
feat_path = OUT / "five_panel_blind_features.json.gz"
raw_json = json.dumps({"panels": export_panels}, separators=(",", ":"), allow_nan=False).encode("utf-8")
with gzip.open(feat_path, "wb", compresslevel=6) as f:
    f.write(raw_json)
feat_sha = hashlib.sha256(feat_path.read_bytes()).hexdigest()

seal = {
    "status": "COMPLETE",
    "labels_mounted": False,
    "competition_submission": False,
    "rdkit_version": rdBase.rdkitVersion,
    "device": "cpu",
    "v90_ckpt_name": v90_ckpt.name,
    "v90_ckpt_sha256": v90_ckpt_sha256,
    "outsider_cap": OUTSIDER_CAP,
    "total_cases": sum(len(v) for v in export_panels.values()),
    "panel_parity": parity_checks,
    "features_file": feat_path.name,
    "features_bytes": feat_path.stat().st_size,
    "features_sha256": feat_sha,
    "timing": {
        "featurize_s": feat_s,
        "score_s": score_s,
        "per_panel_s": panel_timings,
        "total_s": round(time.time() - T0, 2),
    },
}
seal_path = OUT / "five_panel_blind_seal.json"
seal_bytes = (json.dumps(seal, indent=2, allow_nan=False) + "\n").encode("utf-8")
seal_path.write_bytes(seal_bytes)
log("BLIND_SEAL:", json.dumps(seal, indent=2))
log("BLIND_SEAL_SHA256:", hashlib.sha256(seal_bytes).hexdigest())
'''


def build(out_dir: Path, owner: str = "ccjjllt", slug: str = "enveda-075-5panel-postpipe-blind") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for name in V90_MODULES:
        raw = (HERE / name).read_bytes()
        compile(raw, name, "exec")
        embedded[name] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    entry = f"PANELS = {PANELS!r}\nEMBEDDED_MODULES = {embedded!r}\n\n" + BLIND_RUNNER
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
        "competition_sources": [],
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel/1",
            "ccjjllt/enveda-075-v90-bench-weights",
            "ishankarnick/casmi-scorer-x1full/1",
            "ahmedberatozer/casmi26-glacier/1",
            "ahmedberatozer/casmi26-iceberg/1",
            "dmitriigluzdov/casmi26-natural-product-knowledge-table",
        ],
        "kernel_sources": [
            "popwenman/casmi26-scorer-train-v80/1",
            "zhuating/enveda-075-e180121-v80-source-held/1",
            "ccjjllt/enveda-075-e18096-v80-source-held/1",
            "qingyu1232/enveda-075-pluskal-v80-source-held/1",
            "jiyujia/enveda-075-riken-pc-guard-v80-archive/1",
            "ccjjllt/enveda-075-0511-mb110-native-top5/1",
        ],
        "docker_image": CPU_IMAGE,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"id": meta["id"], "run_bytes": len(entry), "out_dir": str(out_dir)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--owner", default="ccjjllt")
    p.add_argument("--slug", default="enveda-075-5panel-postpipe-blind")
    a = p.parse_args()
    print(json.dumps(build(a.out, owner=a.owner, slug=a.slug), indent=2))
