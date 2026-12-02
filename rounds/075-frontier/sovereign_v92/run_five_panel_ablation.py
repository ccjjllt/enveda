"""Package and run the 5-Panel (N=471) Strictly Zero-Leak Sovereign v92 Ablation on Kaggle 4-Core CPU.

Evaluates every Sovereign v92 candidate component (using the EXACT production
modules from `rounds/075-frontier/sovereign_v92/`) on top of the 0.514 bedrock
(`vtchk_exp355`) across all 5 strictly zero-leak panels (`N=471`: E180121=121,
E18096=96, Pluskal64=64, RIKEN80=80, MB110=110) with 4000-draw scaffold-clustered
95% CIs, Top-1 fixed/broken attribution, per-panel deltas, and circular +1
wrong-spectrum negative controls:
  1. NLC (exact-structure labile-bond neutral loss, pre-VT & post-VT, rank1=False/True)
  2. H1N1 shortlist reranker (`formula_consensus`, `source_agreement`, `corroborated_challenger`, R1-locked)
  3. SDR (`neural_public` v1 vs `neural_ours` v80; Rank 1 locked, Ranks 2-25; blend 0.25 & 0.15)
  4. `dennis6886` `vt_tail_restore` (cutoff 4, 2, 6; pre-ICE+GL and post-ICE+GL)
  5. `E180X 1.1` vs `1.0` (from `submission_pre_e180x.csv`, with 1.0 parity check)
  6. F1 `arm2c_xfm_tanh2` (`r1_margin=log(2)` vs `+inf`, `v90_benchmark` vs `v1+v80`,
     both solo on `vtchk_exp355` and stacked on top of `NLC + H1N1 + SDR + tail_restore`)
  7. Stacked production combinations mapping directly to Wave-2 Slots #3, #4, #5.

Runs strictly on `jiyujia` Kaggle 4-core CPU (`enable_gpu: false`, `enable_internet: false`).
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
    "e180x_v11.py",
    "h1n1_shortlist.py",
    "sdr_disagreement.py",
    "vt_analog_agree.py",
    "xfm_bayes_post.py",
)

ABLATION_RUNNER = r'''"""5-Panel (N=471) Strictly Zero-Leak Sovereign v92 Offline Ablation on Kaggle 4-Core CPU."""
import base64
import copy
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
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
TMP = Path("/tmp/sov_v92_ablation")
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
CHECKPOINTS = ("uniq", "npx", "e180x")


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# 1. Install official RDKit 2026.03.3 wheel BEFORE any worker/RDKit import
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

# 2. Materialize exact Sovereign v92 production modules
MOD_DIR = TMP / "sov_mods"
MOD_DIR.mkdir(parents=True, exist_ok=True)
for fname, zb in EMBEDDED_SOV_MODULES.items():
    (MOD_DIR / fname).write_bytes(zlib.decompress(base64.b64decode(zb)))
sys.path.insert(0, str(MOD_DIR))

import e180x_v11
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
    """Exact vt_core.merge with tower_keys/tower_fz realigned if `tower` is a permutation of `orig_before`."""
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


# 3. Load sealed blind features from jiyujia/enveda-075-5panel-postpipe-blind-bridge
seal_path = find_file("5panel-postpipe-blind-bridge", "five_panel_blind_seal.json")
seal = json.loads(seal_path.read_bytes())
feat_gz = seal_path.with_name(seal["features_file"])
if feat_gz.is_file():
    with gzip.open(feat_gz, "rb") as f:
        blind_doc = json.loads(f.read().decode("utf-8"))
else:
    feat_raw = seal_path.with_name(seal["features_file"].removesuffix(".gz"))
    blind_doc = json.loads(feat_raw.read_bytes().decode("utf-8"))
panels_blind = blind_doc["panels"]
log(f"Loaded sealed blind features (cases={seal['total_cases']}, v90_ckpt={seal['v90_ckpt_name']}, sha={seal['v90_ckpt_sha256'][:12]})")

# 4. Load CSV/JSON archive slates BEFORE importing pyarrow/torch (100% fork-safe!)
panel_data = {}
all_smis = set()
pre_e180x_avail = {}

for pname in PANEL_ORDER:
    spec = PANEL_SPECS[pname]
    pdir = find_dir(spec["mount_substr"])
    before = read_csv_rankings(pdir / "submission_before_vt.csv")
    stock = read_csv_rankings(pdir / "koushik_stock.csv")
    assert len(stock) == spec["cases"], f"{pname}: {len(stock)} != {spec['cases']}"
    vt_records = json.loads((pdir / "vt_lists.json").read_bytes()) if (pdir / "vt_lists.json").is_file() else {}
    ice_out = json.loads((pdir / "ice_work/ice_out.json").read_bytes()) if (pdir / "ice_work/ice_out.json").is_file() else {}
    gl_out = json.loads((pdir / "gl_work/gl_out.json").read_bytes()) if (pdir / "gl_work/gl_out.json").is_file() else {}

    pre_e180x = None
    for fn in ("submission_pre_e180x.csv", "pc_guard_pre_e180x.csv"):
        if (pdir / fn).is_file():
            pre_e180x = read_csv_rankings(pdir / fn)
            break
    pre_e180x_avail[pname] = pre_e180x is not None

    pre_apex = read_csv_rankings(pdir / "submission_pre_apex_extlib.csv") if (pdir / "submission_pre_apex_extlib.csv").is_file() else None
    vtchk_routed = {mid for mid, rec in panels_blind[pname].items() if rec["meta"].get("vtchk_routed")}

    for mid in stock:
        all_smis.update(before[mid])
        all_smis.update(stock[mid])
        if pre_e180x is not None and mid in pre_e180x:
            all_smis.update(pre_e180x[mid])
        rec = vt_records.get(mid)
        if rec is not None:
            all_smis.update((rec.get("smiles") or [])[:25])

    panel_data[pname] = dict(
        pdir=pdir,
        before=before,
        stock=stock,
        pre_e180x=pre_e180x,
        pre_apex=pre_apex,
        vt_records=vt_records,
        ice_out=ice_out,
        gl_out=gl_out,
        vtchk_routed=vtchk_routed,
    )
    log(f"Loaded CSV/JSON archive {pname}: cases={len(stock)}, pre_e180x={pre_e180x is not None}")

# 5. Locate v1 bundle (extracted or zip)
def find_v1_bundle() -> Path:
    v1_dir = find_dir("casmi-spectrum-model-v1")
    for p in sorted(v1_dir.rglob("final_model.pt"), key=lambda x: len(str(x))):
        if (p.parent / "config.json").is_file():
            return p.parent
    zips = sorted(v1_dir.rglob("casmi_spectrum_model_v1.zip"), key=lambda x: len(str(x)))
    assert zips, f"sanpier/casmi-spectrum-model-v1 missing final_model.pt/zip in {v1_dir}"
    dest = TMP / "v1_bundle"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(dest)
    hits = sorted(dest.rglob("final_model.pt"), key=lambda x: len(str(x)))
    assert hits, "final_model.pt missing in v1 zip"
    return hits[0].parent


V1_BUNDLE = find_v1_bundle()
V80_CKPT = find_file("casmi26-scorer-train-v80", "final_model.pt")
V1_FP_BITS = int(json.loads((V1_BUNDLE / "config.json").read_text())["fp_bits"])
log(f"Located v1 bundle: {V1_BUNDLE} (fp_bits={V1_FP_BITS}) | v80 ckpt: {V80_CKPT}")

# 6. 4-Core Parallel RDKit Featurization: SINGLE TautomerEnumerator().Canonicalize() per SMILES!
#    Computes official_digest, raw_ik14, taut_ik14, formula, NLC losses, AND exact v1/v80 Morgan FP all at once!
smi_list = sorted(s for s in all_smis if isinstance(s, str) and s.strip())
log(f"Parallel 4-core RDKit featurization (1x tautomer) for {len(smi_list)} unique SMILES...")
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
            fp_packed = np.packbits(fp_arr)
            out.append((s, dig, raw_ik14, taut_ik14, fm, nlc_d, fp_packed))
        except Exception:
            dig = "INVALID:" + hashlib.sha256(s.encode()).hexdigest()[:16]
            out.append((s, dig, "", "", "", None, None))
    return out


n_workers = min(4, os.cpu_count() or 4)
chunk_sz = max(128, len(smi_list) // (n_workers * 8) + 1)
chunks = [smi_list[i : i + chunk_sz] for i in range(0, len(smi_list), chunk_sz)]

smi_digest = {}
smi_raw_ik14 = {}
smi_taut_ik14 = {}
smi_formula = {}
smi_nlc_losses = {}
smi_fp_packed = {}

with ProcessPoolExecutor(max_workers=n_workers) as pool:
    for res_chunk in pool.map(_worker_feat, chunks):
        for s, dig, raw_ik, taut_ik, fm, nlc_d, fp_p in res_chunk:
            smi_digest[s] = dig
            smi_raw_ik14[s] = raw_ik
            smi_taut_ik14[s] = taut_ik
            smi_formula[s] = fm
            smi_nlc_losses[s] = nlc_d
            smi_fp_packed[s] = fp_p

log(f"Parallel RDKit featurization done in {time.time() - t_feat:.1f}s ({len(smi_digest)} SMILES)")

# 7. Import pyarrow, torch & gl_fuse strictly AFTER fork pool closes!
import pyarrow.compute as _pc
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(n_workers)

# Load per-panel parquet evidence & query spectra now (after fork pool closed)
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
    for mid, g in q_groups.items():
        nlc_specs_by_panel[pname][mid] = nlc_consistency.nlc_spectra(g)
log("Loaded parquet evidence & precomputed NLC spectra for all 471 cases")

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


v1_net, v1_feat, v1_cfg = load_kit_scorer(V1_BUNDLE, V1_BUNDLE / "final_model.pt")
v80_net, v80_feat, v80_cfg = load_kit_scorer(V1_BUNDLE, V80_CKPT)
log("Loaded exact sanpier v1 and popwenman v80 on 4-core CPU")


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


t_v1 = time.time()
v1_scores_real = {p: {} for p in PANEL_ORDER}
v1_scores_wrong = {p: {} for p in PANEL_ORDER}
v80_scores_real = {p: {} for p in PANEL_ORDER}
v80_scores_wrong = {p: {} for p in PANEL_ORDER}

for pname in PANEL_ORDER:
    pd_p = panel_data[pname]
    mids = sorted(pd_p["stock"].keys())
    for idx_m, mid in enumerate(mids):
        q_r = pd_p["q_groups"][mid]
        q_w = pd_p["q_groups"][mids[(idx_m + 1) % len(mids)]]
        cand_union = list(dict.fromkeys(
            list(pd_p["before"][mid])
            + list(pd_p["stock"][mid])
            + list((pd_p["vt_records"].get(mid) or {}).get("smiles", [])[:25])
            + list(ev_smiles_by_panel[pname].get(mid, set()))
        ))
        v1_scores_real[pname][mid] = score_kit_model(v1_net, v1_feat, v1_cfg, q_r, cand_union)
        v1_scores_wrong[pname][mid] = score_kit_model(v1_net, v1_feat, v1_cfg, q_w, cand_union)
        v80_scores_real[pname][mid] = score_kit_model(v80_net, v80_feat, v80_cfg, q_r, cand_union)
        v80_scores_wrong[pname][mid] = score_kit_model(v80_net, v80_feat, v80_cfg, q_w, cand_union)
log(f"Scored exact v1 + v80 (real + wrong control) across all 471 cases in {time.time() - t_v1:.1f}s")

# 8. Load H1N1 catalogue & E180X 1.0/1.1 key sets (fast directory-scoped lookup!)
t_db = time.time()
v4g_dir = find_dir("attributed-v4g-reproduction-assets")
pop_dir = find_dir("pubchem-popularity-prior")
pool_file = sorted(v4g_dir.rglob("pool_meta.parquet"), key=lambda p: len(str(p)))[0]
ann_file = sorted([p for p in pop_dir.rglob("pubchemlite_annotations.parquet") if (p.parent / "pool_lsid.npy").is_file()], key=lambda p: len(str(p)))[0]
mass_mod = h1n1_shortlist._load_mass_module(v4g_dir)
assert mass_mod is not None, "casmi/chem.py not found"

# Reuse precomputed 4-core tautomer-canonical IK14 (verify parity with mass_mod.score_key on sample!)
_sample_agree = sum((mass_mod.score_key(s) or smi_raw_ik14.get(s, "")) == (smi_taut_ik14.get(s, "") or smi_raw_ik14.get(s, "")) for s in smi_list[:20])
log(f"H1N1 score_key vs precomputed taut_ik14 parity check: {_sample_agree}/20")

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

comp_dir = find_dir("enveda-CASMI26-molecule-id-mass-spectra")
train_pq = comp_dir / "train.parquet"
assert train_pq.is_file(), train_pq
e180x_10_a, e180x_10_b, e180x_10_info = e180x_v11.ex_sets(train_pq, INPUT, use_v11=False)
e180x_11_a, e180x_11_b, e180x_11_info = e180x_v11.ex_sets(train_pq, INPUT, use_v11=True)
log(f"Loaded H1N1 priors ({len(h1n1_priors)}/{len(wanted_h1n1_keys)}) & E180X 1.0/1.1 sets in {time.time() - t_db:.1f}s")
log("E180X 1.0:", json.dumps(e180x_10_info))
log("E180X 1.1:", json.dumps(e180x_11_info))

# 9. Bind ground truths & Murcko scaffolds across all 5 panels (exact grade_five_panel_postpipe logic)
_TAUT = rdMolStandardize.TautomerEnumerator()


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
    qdf = pd.read_parquet(
        find_file(panel_mount, "effective_query_spectra.parquet"),
        columns=["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    )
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


def bind_riken_truth(blind_riken: dict):
    qdf = pd.read_parquet(
        find_file("riken-pc-guard-v80-archive", "effective_query_spectra.parquet"),
        columns=["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    )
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
        st_slate = blind_riken[mid]["slates"]["stock"]
        if dig is None and st_rank > 0:
            dig = st_slate[st_rank - 1]
        truth[mid] = (dig if dig is not None else f"UNMATCHED_MISS:{mid}", st_scaf)
        if st_rank > 0:
            got = (st_slate.index(truth[mid][0]) + 1) if truth[mid][0] in st_slate else 0
            assert got == st_rank, f"RIKEN80 parity fail {mid}"
    return truth


def bind_mb110_truth():
    df = pd.read_parquet(find_file("external-massbank-202611", "labels.parquet"), columns=["molecule_id", "truth_smiles"])
    truth = {}
    for r in df.itertuples(index=False):
        dig, scaf = official_digest_and_scaf(r.truth_smiles)
        truth[str(r.molecule_id)] = (dig, scaf)
    assert len(truth) == 110, len(truth)
    return truth


compact = find_file("casmi26-e180-not-in-train", "e180_not_in_train.parquet")
truths = {
    "e180121": bind_e180_truth("e180121-v80-source-held", compact),
    "e18096": bind_e180_truth("e18096-v80-source-held", compact),
    "pluskal64": bind_pluskal_truth(),
    "riken80": bind_riken_truth(panels_blind["riken80"]),
    "mb110": bind_mb110_truth(),
}
log("Bound all 5 panel truths cleanly!")

# 10. Helper primitives for exact pipeline stage replay
def smis_to_digs(smis: list[str]) -> list[str]:
    seen, out = set(), []
    for s in smis:
        dg = smi_digest.get(s)
        if dg and dg not in seen:
            seen.add(dg)
            out.append(dg)
    return out[:25]


def apply_icegl(smis: list[str], ice_m: dict, gl_m: dict) -> list[str]:
    top25 = list(smis[:25])
    if len(top25) < 2 or not (ice_m or gl_m):
        return top25
    fms = [smi_formula.get(s, "") for s in top25]
    base_scores = [1.0 / (i + 1.0) for i in range(len(top25))]
    order = gl_fuse.rerank_multi(top25, None, base_scores, fms, [ice_m or {}, gl_m or {}], [0.5, 0.5], top_n=25, min_covered=2)
    return [top25[i] for i in order]


def apply_nlc_one(smis: list[str], specs: list, lib_max: float, apex_hit: bool, w: float = 1.0, rank1: bool = False) -> list[str]:
    top25 = list(smis[:25])
    if len(top25) < 2:
        return top25
    score, strength = nlc_consistency.nlc_scores(specs, top25, loss_cache=smi_nlc_losses)
    if score is None:
        return top25
    protect = (lib_max >= nlc_consistency.NLC_LIB_TAU) or apex_hit
    out, _ = nlc_consistency.nlc_rerank(top25, score, strength, protect, w=w, rank1=rank1, formula_cache=smi_formula)
    return out


def apply_h1n1_one(smis: list[str], neutral: float | None, mode: str = "formula_consensus", scale: float = 1.35, lock_r1: bool = False) -> list[str]:
    top25 = list(smis[:25])
    if len(top25) < 2:
        return top25
    rows = []
    for s in top25:
        k = h1n1_key(s)
        fm = smi_formula.get(s, "")
        rows.append((fm, *h1n1_priors.get(k, (0, 0, 0, 0, 0))))
    order = h1n1_shortlist.evidence_order(rows, neutral, mode, scale=scale)
    if lock_r1 and order[0] != 0:
        order.remove(0)
        order.insert(0, 0)
    return [top25[i] for i in order]


def apply_sdr_one(
    smis: list[str],
    pub_map: dict[str, float],
    ours_map: dict[str, float],
    restrict_set: set[str] | None = None,
    lam: float = 0.10,
    blend: float = 0.25,
    max_shift: int = 3,
) -> list[str]:
    top25 = list(smis[:25])
    common = [s for s in (restrict_set if restrict_set is not None else top25) if s in pub_map and s in ours_map]
    # Deduplicate preserving order
    common = list(dict.fromkeys(common))
    if len(common) < sdr_disagreement.SDR_MIN_COVERED:
        return top25
    zp = sdr_disagreement.sdr_zscore([pub_map[s] for s in common])
    zo = sdr_disagreement.sdr_zscore([ours_map[s] for s in common])
    smap = {s: float(0.5 * (p + o) - float(lam) * abs(p - o)) for s, p, o in zip(common, zp, zo)}
    return sdr_disagreement.sdr_rerank_candidates(top25, smap, blend=blend, max_shift=max_shift)


def apply_xfm_one(
    smis: list[str],
    pname: str,
    mid: str,
    scorer_kind: str,
    r1_margin: float,
    wrong: bool = False,
) -> list[str]:
    top25 = list(smis[:25])
    b_rec = panels_blind[pname][mid]
    lib_max = float(b_rec["meta"].get("library_max") or 0.0)
    apex_hit = bool(b_rec["meta"].get("apex_hit"))
    fms = [smi_formula.get(s, "") for s in top25]
    if scorer_kind == "v90":
        sk = "v90_w" if wrong else "v90"
        ns = []
        for s in top25:
            dg = smi_digest.get(s)
            val = (b_rec["cands"].get(dg) or {}).get(sk) if dg else None
            ns.append(val)
    elif scorer_kind in ("v1_v80", "v1v80"):
        pm = v1_scores_wrong[pname][mid] if wrong else v1_scores_real[pname][mid]
        om = v80_scores_wrong[pname][mid] if wrong else v80_scores_real[pname][mid]
        zp = xfm_bayes_post._zscore_dict(pm, top25)
        zo = xfm_bayes_post._zscore_dict(om, top25)
        ns = [(0.5 * zp[s] + 0.5 * zo[s]) if (s in zp and s in zo) else None for s in top25]
    else:
        raise ValueError(scorer_kind)
    out, _ = xfm_bayes_post.apply_post_pipeline_xfm_tanh2(
        top25, fms, ns, library_max=lib_max, apex_hit=apex_hit, tau_lib=0.80, lam=1.0, r1_margin=r1_margin
    )
    return out


# 11. Verify exact parity on stock, vtchk_exp355, and E180X 1.0!
e180x_10_parity = {}
base_before = {}
base_vtchk = {}
base_vtchk_exp355 = {}

for pname in PANEL_ORDER:
    pd_p = panel_data[pname]
    base_before[pname] = {}
    base_vtchk[pname] = {}
    base_vtchk_exp355[pname] = {}
    n_e10_match = 0
    n_vt355_match = 0
    for mid in sorted(pd_p["stock"].keys()):
        bef = pd_p["before"][mid]
        base_before[pname][mid] = bef
        if pd_p["pre_e180x"] is not None and mid in pd_p["pre_e180x"]:
            pe = pd_p["pre_e180x"][mid]
            ks = [smi_raw_ik14.get(s) or None for s in pe]
            re10 = e180x_v11.ex_reorder(pe, ks, e180x_10_a, e180x_10_b, use_b=True)
            if re10 == bef:
                n_e10_match += 1

        rec = pd_p["vt_records"].get(mid)
        if pname != "mb110":
            vt_sl = vt_merge_aligned(bef, bef, rec, VT_RULE) if (mid in pd_p["vtchk_routed"] and rec is not None) else list(bef)
        else:
            vt_sl = list(pd_p["stock"][mid])
        base_vtchk[pname][mid] = vt_sl
        v355 = apply_icegl(vt_sl, pd_p["ice_out"].get(mid, {}), pd_p["gl_out"].get(mid, {}))
        base_vtchk_exp355[pname][mid] = v355
        if smis_to_digs(v355) == panels_blind[pname][mid]["slates"]["vtchk_exp355"]:
            n_vt355_match += 1
    e180x_10_parity[pname] = f"{n_e10_match}/{len(pd_p['stock'])}" if pd_p["pre_e180x"] is not None else "no_pre_e180x"
    log(f"Parity {pname}: vtchk_exp355={n_vt355_match}/{len(pd_p['stock'])}, E180X_1.0_vs_before={e180x_10_parity[pname]}")

# 12. Evaluation & 4000-draw scaffold-clustered bootstrap engine
def rr25(digs: list[str], t_dig: str) -> tuple[int, float]:
    if t_dig in digs[:25]:
        r = digs[:25].index(t_dig) + 1
        return r, 1.0 / r
    return 0, 0.0


def build_eval_rows(slates_by_panel: dict[str, dict[str, list[str]]], panels: tuple[str, ...] = PANEL_ORDER) -> list[tuple]:
    rows = []
    for pname in panels:
        for mid in sorted(panel_data[pname]["stock"].keys()):
            t_dig, scaf = truths[pname][mid]
            digs = smis_to_digs(slates_by_panel[pname][mid])
            r, m = rr25(digs, t_dig)
            rows.append((f"{pname}:{mid}", f"{pname}:{scaf}", r, m, int(r == 1), int(0 < r <= 5), int(0 < r <= 25)))
    return rows


def summarize_vs_base(rows: list[tuple], base_rows: list[tuple], n_boot: int = 4000, seed: int = 20261202) -> dict:
    n = len(rows)
    out = dict(
        n=n,
        mrr25=round(float(np.mean([r[3] for r in rows])), 6) if n else 0.0,
        top1=int(sum(r[4] for r in rows)),
        top5=int(sum(r[5] for r in rows)),
        recall25=int(sum(r[6] for r in rows)),
    )
    diffs_by_scaf = {}
    t1_fixed = t1_broken = t5_fixed = t5_broken = 0
    for a, b in zip(rows, base_rows):
        diffs_by_scaf.setdefault(a[1], []).append(a[3] - b[3])
        if b[4] == 0 and a[4] == 1:
            t1_fixed += 1
        elif b[4] == 1 and a[4] == 0:
            t1_broken += 1
        if b[5] == 0 and a[5] == 1:
            t5_fixed += 1
        elif b[5] == 1 and a[5] == 0:
            t5_broken += 1
    keys = sorted(diffs_by_scaf.keys())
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
        delta_top5=int(t5_fixed - t5_broken),
        t5_fixed=int(t5_fixed),
        t5_broken=int(t5_broken),
        delta_rec25=int(out["recall25"] - sum(r[6] for r in base_rows)),
        improved=int(sum((a[3] - b[3]) > 1e-12 for a, b in zip(rows, base_rows))),
        worsened=int(sum((a[3] - b[3]) < -1e-12 for a, b in zip(rows, base_rows))),
        changed_mols=int(sum(a[2] != b[2] for a, b in zip(rows, base_rows))),
        unique_scaffolds=len(keys),
    )
    return out


# Check exact stock parity assertion
for pname in PANEL_ORDER:
    st_rows = build_eval_rows({pname: panel_data[pname]["stock"]}, (pname,))
    st_mrr = float(np.mean([r[3] for r in st_rows]))
    assert abs(st_mrr - EXPECTED_STOCK[pname]) < 1e-4, f"Stock parity fail {pname}: {st_mrr} vs {EXPECTED_STOCK[pname]}"
log("ALL 5 PANELS EXACT STOCK PARITY VERIFIED!")


# 13. Build full modular pipeline runner so every single arm & stack executes in exact live order!
def run_pipeline_config(
    use_e180x11: bool = False,
    nlc_mode: str = "off",          # 'off' | 'pre_vt' | 'pre_vt_r1' | 'post_vt'
    tail_restore_cutoff: int = 0,   # 0=off, else 2/4/6 (pre-ICE+GL)
    tail_restore_post_icegl: int = 0,
    h1n1_mode: str = "off",         # 'off' | 'formula_consensus' | 'formula_consensus_r1lock' | 'source_agreement' | 'corroborated_challenger'
    sdr_mode: str = "off",          # 'off' | 'v1_v80_ev_b25' | 'v1_v80_ev_b15' | 'v1_v80_all25_b25' | 'v1_v80_ev_b25_wrong'
    xfm_mode: str = "off",          # 'off' | 'v90_r1m2' | 'v90_r1lock' | 'v1v80_r1m2' | 'v1v80_r1lock' | 'v90_r1m2_wrong' | 'v1v80_r1m2_wrong'
) -> tuple[dict[str, dict[str, list[str]]], dict]:
    out = {p: {} for p in PANEL_ORDER}
    diag = Counter()
    for pname in PANEL_ORDER:
        pd_p = panel_data[pname]
        for mid in sorted(pd_p["stock"].keys()):
            b_rec = panels_blind[pname][mid]
            lib_max = float(b_rec["meta"].get("library_max") or 0.0)
            apex_hit = bool(b_rec["meta"].get("apex_hit"))
            orig_bef = pd_p["before"][mid]
            sl = list(orig_bef)

            # Stage A: E180X 1.1 (replayed from submission_pre_e180x.csv where archived)
            if use_e180x11:
                if pd_p["pre_e180x"] is not None and mid in pd_p["pre_e180x"]:
                    pe = pd_p["pre_e180x"][mid]
                    ks = [smi_raw_ik14.get(s) or None for s in pe]
                    sl = e180x_v11.ex_reorder(pe, ks, e180x_11_a, e180x_11_b, use_b=True)
                    if sl != orig_bef:
                        diag["e180x11_changed"] += 1
                else:
                    # Fallback on panels without pre_e180x (apply E180X 1.1 directly on orig_bef to check solo_a effect)
                    ks = [smi_raw_ik14.get(s) or None for s in sl]
                    sl2 = e180x_v11.ex_reorder(sl, ks, e180x_11_a, e180x_11_b, use_b=True)
                    if sl2 != sl:
                        diag["e180x11_fallback_changed"] += 1
                    sl = sl2

            # Stage B: NLC pre-VT (exact live Exp382 order)
            if nlc_mode in ("pre_vt", "pre_vt_r1"):
                sl_n = apply_nlc_one(sl, nlc_specs_by_panel[pname][mid], lib_max, apex_hit, w=1.0, rank1=(nlc_mode == "pre_vt_r1"))
                if sl_n != sl:
                    diag["nlc_changed"] += 1
                sl = sl_n

            pre_vt_sl = list(sl)

            # Stage C: VTchk (with exact tower alignment when pre-VT reordered!)
            rec = pd_p["vt_records"].get(mid)
            if pname != "mb110":
                if mid in pd_p["vtchk_routed"] and rec is not None:
                    sl = vt_merge_aligned(pre_vt_sl, orig_bef, rec, VT_RULE)
            else:
                if pre_vt_sl == orig_bef:
                    sl = list(pd_p["stock"][mid])
                elif mid in pd_p["vtchk_routed"] and rec is not None:
                    sl = vt_merge_aligned(pre_vt_sl, orig_bef, rec, VT_RULE)

            # Diagnostic NLC post-VT
            if nlc_mode == "post_vt":
                sl_n = apply_nlc_one(sl, nlc_specs_by_panel[pname][mid], lib_max, apex_hit, w=1.0, rank1=False)
                if sl_n != sl:
                    diag["nlc_changed"] += 1
                sl = sl_n

            # Stage D: dennis6886 vt_tail_restore (pre-ICE+GL)
            if tail_restore_cutoff > 0:
                sl_tr = vt_analog_agree.vt_tail_restore_list(
                    sl, pre_vt_sl, cutoff=tail_restore_cutoff, key_fn=lambda s: smi_taut_ik14.get(s) or None
                )
                if sl_tr != sl:
                    diag["tail_restore_changed"] += 1
                sl = sl_tr

            # Stage E: H1N1 shortlist reranker (runs BEFORE ICE+GL v2)
            if h1n1_mode != "off":
                lock_r1 = h1n1_mode.endswith("_r1lock")
                base_m = h1n1_mode.removesuffix("_r1lock")
                sl_h = apply_h1n1_one(sl, h1n1_neutral_mass[pname].get(mid), mode=base_m, scale=1.35, lock_r1=lock_r1)
                if sl_h != sl:
                    diag["h1n1_changed"] += 1
                sl = sl_h

            # Stage F: Forward MS/MS Isomer Fusion (0.50 ICE + 0.50 GL)
            sl = apply_icegl(sl, pd_p["ice_out"].get(mid, {}), pd_p["gl_out"].get(mid, {}))

            # Optional diagnostic: vt_tail_restore post-ICE+GL
            if tail_restore_post_icegl > 0:
                sl_tr = vt_analog_agree.vt_tail_restore_list(
                    sl, pre_vt_sl, cutoff=tail_restore_post_icegl, key_fn=lambda s: smi_taut_ik14.get(s) or None
                )
                if sl_tr != sl:
                    diag["tail_restore_post_changed"] += 1
                sl = sl_tr

            # Stage G: SDR (Rank 1 locked, Ranks 2-25)
            if sdr_mode != "off":
                wrong_s = sdr_mode.endswith("_wrong")
                pm = v1_scores_wrong[pname][mid] if wrong_s else v1_scores_real[pname][mid]
                om = v80_scores_wrong[pname][mid] if wrong_s else v80_scores_real[pname][mid]
                rset = None if "all25" in sdr_mode else ev_smiles_by_panel[pname].get(mid, set())
                blend = 0.15 if "b15" in sdr_mode else 0.25
                sl_s = apply_sdr_one(sl, pm, om, restrict_set=rset, lam=0.10, blend=blend, max_shift=3)
                assert sl_s[0] == sl[0], f"SDR R1 violation {pname}/{mid}"
                if sl_s != sl:
                    diag["sdr_changed"] += 1
                sl = sl_s

            # Stage H: F1 arm2c_xfm_tanh2 (Iron Law 1 protected)
            if xfm_mode != "off":
                wrong_x = xfm_mode.endswith("_wrong")
                core_x = xfm_mode.removesuffix("_wrong")
                sk, r1m_k = core_x.split("_", 1)
                r1m = math.inf if r1m_k == "r1lock" else math.log(2.0)
                sl_x = apply_xfm_one(sl, pname, mid, scorer_kind=sk, r1_margin=r1m, wrong=wrong_x)
                if sl_x != sl:
                    diag["xfm_changed"] += 1
                sl = sl_x

            out[pname][mid] = sl
    return out, dict(diag)


# 14. Define complete ablation matrix (single components + sensitivity + wrong controls + stacks!)
EXPERIMENTS = [
    # Baseline anchor
    ("00_bedrock_vtchk_exp355", dict()),
    # 1. NLC
    ("01a_nlc_pre_vt_r2to25", dict(nlc_mode="pre_vt")),
    ("01b_nlc_pre_vt_rank1_on", dict(nlc_mode="pre_vt_r1")),
    ("01c_nlc_post_vt_r2to25", dict(nlc_mode="post_vt")),
    # 2. H1N1
    ("02a_h1n1_formula_consensus", dict(h1n1_mode="formula_consensus")),
    ("02b_h1n1_formula_consensus_r1lock", dict(h1n1_mode="formula_consensus_r1lock")),
    ("02c_h1n1_source_agreement", dict(h1n1_mode="source_agreement")),
    ("02d_h1n1_corroborated_challenger", dict(h1n1_mode="corroborated_challenger")),
    # 3. SDR
    ("03a_sdr_v1_v80_blend025", dict(sdr_mode="v1_v80_ev_b25")),
    ("03b_sdr_v1_v80_blend015", dict(sdr_mode="v1_v80_ev_b15")),
    ("03c_sdr_v1_v80_all25_blend025", dict(sdr_mode="v1_v80_all25_b25")),
    ("03d_sdr_v1_v80_WRONG_CTRL", dict(sdr_mode="v1_v80_ev_b25_wrong")),
    # 4. dennis6886 vt_tail_restore
    ("04a_vt_tail_restore_k4_pre_icegl", dict(tail_restore_cutoff=4)),
    ("04b_vt_tail_restore_k2_pre_icegl", dict(tail_restore_cutoff=2)),
    ("04c_vt_tail_restore_k6_pre_icegl", dict(tail_restore_cutoff=6)),
    ("04d_vt_tail_restore_k4_post_icegl", dict(tail_restore_post_icegl=4)),
    # 5. E180X 1.1 vs 1.0
    ("05a_e180x_v11", dict(use_e180x11=True)),
    # 6. F1 arm2c_xfm_tanh2 (solo on vtchk_exp355)
    ("06a_xfm_v90bench_r1m2", dict(xfm_mode="v90_r1m2")),
    ("06b_xfm_v90bench_r1lock", dict(xfm_mode="v90_r1lock")),
    ("06c_xfm_v1v80_r1m2", dict(xfm_mode="v1v80_r1m2")),
    ("06d_xfm_v1v80_r1lock", dict(xfm_mode="v1v80_r1lock")),
    ("06e_xfm_v90bench_r1m2_WRONG_CTRL", dict(xfm_mode="v90_r1m2_wrong")),
    ("06f_xfm_v1v80_r1m2_WRONG_CTRL", dict(xfm_mode="v1v80_r1m2_wrong")),
    # 7. Stacked Wave-2 Candidates (Slot #3 / #4 / #5)
    ("07a_stack_exp382_clean", dict(nlc_mode="pre_vt", h1n1_mode="formula_consensus", sdr_mode="v1_v80_ev_b25")),
    ("07b_stack_exp382_h1n1_r1lock", dict(nlc_mode="pre_vt", h1n1_mode="formula_consensus_r1lock", sdr_mode="v1_v80_ev_b25")),
    ("07c_stack_exp382_no_h1n1", dict(nlc_mode="pre_vt", sdr_mode="v1_v80_ev_b25")),
    ("07d_stack_exp382_plus_tail4", dict(nlc_mode="pre_vt", tail_restore_cutoff=4, h1n1_mode="formula_consensus", sdr_mode="v1_v80_ev_b25")),
    ("07e_stack_exp382_plus_e180x11", dict(use_e180x11=True, nlc_mode="pre_vt", h1n1_mode="formula_consensus", sdr_mode="v1_v80_ev_b25")),
    ("07f_stack_exp382_plus_xfm_v90_r1m2", dict(nlc_mode="pre_vt", h1n1_mode="formula_consensus", sdr_mode="v1_v80_ev_b25", xfm_mode="v90_r1m2")),
    ("07g_stack_exp382_plus_xfm_v90_r1lock", dict(nlc_mode="pre_vt", h1n1_mode="formula_consensus", sdr_mode="v1_v80_ev_b25", xfm_mode="v90_r1lock")),
    ("07h_stack_exp382_plus_xfm_v1v80_r1m2", dict(nlc_mode="pre_vt", h1n1_mode="formula_consensus", sdr_mode="v1_v80_ev_b25", xfm_mode="v1v80_r1m2")),
    ("07i_stack_exp382_tail4_xfm_v90_r1m2", dict(nlc_mode="pre_vt", tail_restore_cutoff=4, h1n1_mode="formula_consensus", sdr_mode="v1_v80_ev_b25", xfm_mode="v90_r1m2")),
    ("07j_stack_nlc_tail4_sdr_xfm_v90_r1m2", dict(nlc_mode="pre_vt", tail_restore_cutoff=4, sdr_mode="v1_v80_ev_b25", xfm_mode="v90_r1m2")),
    ("07k_stack_nlc_h1n1r1lock_tail4_sdr_xfm_v90_r1m2", dict(nlc_mode="pre_vt", tail_restore_cutoff=4, h1n1_mode="formula_consensus_r1lock", sdr_mode="v1_v80_ev_b25", xfm_mode="v90_r1m2")),
    ("07l_stack_all_e180x11_nlc_tail4_h1n1_sdr_xfm_v90_r1m2", dict(use_e180x11=True, nlc_mode="pre_vt", tail_restore_cutoff=4, h1n1_mode="formula_consensus", sdr_mode="v1_v80_ev_b25", xfm_mode="v90_r1m2")),
]

base_rows_471 = build_eval_rows(base_vtchk_exp355, PANEL_ORDER)
base_rows_361 = build_eval_rows(base_vtchk_exp355, ("e180121", "e18096", "pluskal64", "riken80"))
base_rows_ool = build_eval_rows(base_vtchk_exp355, ("e180121", "e18096", "mb110"))
base_rows_by_panel = {p: build_eval_rows(base_vtchk_exp355, (p,)) for p in PANEL_ORDER}

results = {}
cached_rows = {}
log("=== RUNNING 5-PANEL (N=471) SOVEREIGN v92 ZERO-LEAK ABLATION ===")
for name, kw in EXPERIMENTS:
    slates, diag = run_pipeline_config(**kw)
    rows_471 = build_eval_rows(slates, PANEL_ORDER)
    rows_361 = build_eval_rows(slates, ("e180121", "e18096", "pluskal64", "riken80"))
    rows_ool = build_eval_rows(slates, ("e180121", "e18096", "mb110"))
    cached_rows[name] = rows_471
    per_panel = {p: summarize_vs_base(build_eval_rows(slates, (p,)), base_rows_by_panel[p]) for p in PANEL_ORDER}
    s471 = summarize_vs_base(rows_471, base_rows_471)
    s361 = summarize_vs_base(rows_361, base_rows_361)
    sool = summarize_vs_base(rows_ool, base_rows_ool)
    results[name] = dict(
        config=kw,
        diag=diag,
        pooled_471=s471,
        four_panel_361=s361,
        out_of_library_327=sool,
        per_panel=per_panel,
    )
    vb = s471["vs_base"]
    e1 = per_panel["e180121"]["vs_base"]["delta_mrr25"]
    e9 = per_panel["e18096"]["vs_base"]["delta_mrr25"]
    pk = per_panel["pluskal64"]["vs_base"]["delta_mrr25"]
    rk = per_panel["riken80"]["vs_base"]["delta_mrr25"]
    mb = per_panel["mb110"]["vs_base"]["delta_mrr25"]
    log(
        f"  {name:52s} | MRR={s471['mrr25']:.6f} d={vb['delta_mrr25']:+.6f} CI={vb['ci95']} "
        f"| T1={vb['delta_top1']:+d} ({vb['t1_fixed']}f/{vb['t1_broken']}b) T5={vb['delta_top5']:+d} "
        f"| E121={e1:+.4f} E96={e9:+.4f} PK={pk:+.4f} RK={rk:+.4f} MB={mb:+.4f}"
    )

# 15. Marginal gain of F1 arm2c_xfm_tanh2 ON TOP OF Exp382-Clean and Exp382+tail4 (paired bootstrap!)
marginal_comparisons = {}
for label, arm_a, arm_b in (
    ("xfm_v90_r1m2_over_exp382_clean", "07f_stack_exp382_plus_xfm_v90_r1m2", "07a_stack_exp382_clean"),
    ("xfm_v90_r1lock_over_exp382_clean", "07g_stack_exp382_plus_xfm_v90_r1lock", "07a_stack_exp382_clean"),
    ("xfm_v1v80_r1m2_over_exp382_clean", "07h_stack_exp382_plus_xfm_v1v80_r1m2", "07a_stack_exp382_clean"),
    ("xfm_v90_r1m2_over_exp382_tail4", "07i_stack_exp382_tail4_xfm_v90_r1m2", "07d_stack_exp382_plus_tail4"),
    ("tail4_over_exp382_clean", "07d_stack_exp382_plus_tail4", "07a_stack_exp382_clean"),
    ("e180x11_over_exp382_clean", "07e_stack_exp382_plus_e180x11", "07a_stack_exp382_clean"),
    ("h1n1_r1lock_vs_h1n1_full_in_stack", "07b_stack_exp382_h1n1_r1lock", "07a_stack_exp382_clean"),
    ("h1n1_full_over_nlc_sdr", "07a_stack_exp382_clean", "07c_stack_exp382_no_h1n1"),
):
    marginal_comparisons[label] = summarize_vs_base(cached_rows[arm_a], cached_rows[arm_b])
    vb = marginal_comparisons[label]["vs_base"]
    log(
        f"  [MARGINAL] {label:40s} | d={vb['delta_mrr25']:+.6f} CI={vb['ci95']} "
        f"| T1={vb['delta_top1']:+d} ({vb['t1_fixed']}f/{vb['t1_broken']}b)"
    )

report = dict(
    status="VERIFIED_SOVEREIGN_V92_5PANEL_ZERO_LEAK_ABLATION",
    rdkit_version=rdBase.rdkitVersion,
    competition_submission=False,
    total_cases=471,
    panels=list(PANEL_ORDER),
    bedrock_anchor="vtchk_exp355",
    v90_ckpt_name=seal["v90_ckpt_name"],
    v90_ckpt_sha256=seal["v90_ckpt_sha256"],
    pre_e180x_available=pre_e180x_avail,
    e180x_10_parity=e180x_10_parity,
    e180x_10_info=e180x_10_info,
    e180x_11_info=e180x_11_info,
    h1n1_catalogue_matched=len(h1n1_priors),
    h1n1_catalogue_queried=len(wanted_h1n1_keys),
    experiments=results,
    marginal_comparisons=marginal_comparisons,
    elapsed_s=round(time.time() - T0, 2),
)
out_path = OUT / "sovereign_v92_five_panel_ablation.json"
out_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
out_path.write_bytes(out_bytes)
log("ABLATION_COMPLETE sha256:", hashlib.sha256(out_bytes).hexdigest(), "bytes:", len(out_bytes), "elapsed:", report["elapsed_s"])
'''


def build(out_dir: Path, owner: str = "jiyujia", slug: str = "enveda-075-sovereign-v92-5panel-ablation") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    embedded = {}
    for fn in SOV_MODULES:
        raw = (HERE / fn).read_bytes()
        compile(raw, fn, "exec")
        embedded[fn] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    entry = f"EMBEDDED_SOV_MODULES = {embedded!r}\n\n" + ABLATION_RUNNER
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
            "jiyujia/enveda-075-5panel-postpipe-blind-bridge",
            "sanpier/casmi-spectrum-model-v1",
            "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
            "dmitriigluzdov/casmi26-pubchem-popularity-prior",
            "dmitriigluzdov/casmi26-natural-product-knowledge-table",
            "ahmedberatozer/casmi26-glacier/1",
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
    return {"id": meta["id"], "run_bytes": len(entry), "out_dir": str(out_dir)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--owner", default="jiyujia")
    p.add_argument("--slug", default="enveda-075-sovereign-v92-5panel-ablation")
    a = p.parse_args()
    print(json.dumps(build(a.out, owner=a.owner, slug=a.slug), indent=2))
