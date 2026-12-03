"""Part B.2 & Part C CPU Study on qingyu1232: Prior-Regularized Deep-Pool Rescue (5-panel stock+e004 & MB110 C34 Top-250) with v90_benchmark."""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

V91_DIR = Path("/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/scorer_v91")
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"

RUNNER = r'''"""Part B.2 Prior-Regularized Deep-Pool Rescue + Part C Error Attribution (100% Zero-Leak v90_benchmark on CPU)."""
import base64
import collections
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as _pc
import pyarrow.parquet as pq
import torch

torch.set_num_threads(4)
T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
TMP = Path("/tmp/b2_deep_v90")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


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
    assert hits, f"File {filename} not found in {mdir}"
    return hits[0]


try:
    from rdkit import rdBase
    need_install = rdBase.rdkitVersion != "2026.03.3"
except ImportError:
    need_install = True
if need_install:
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wdir = find_dir("rdkit-2026-3-3-wheel")
    wheels = sorted(wdir.rglob(f"rdkit-2026.3.3-{tag}-*.whl")) or sorted(wdir.rglob("rdkit-*.whl"))
    assert wheels
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3"

from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(256)

MOD_DIR = TMP / "v90_mods"
MOD_DIR.mkdir(parents=True, exist_ok=True)
for fn, zb in EMBEDDED_MODS.items():
    (MOD_DIR / fn).write_bytes(zlib.decompress(base64.b64decode(zb)))
sys.path.insert(0, str(MOD_DIR))
from inference_v90 import ScorerV90


@lru_cache(maxsize=300000)
def mol_info(smiles: str):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    fm = CalcMolFormula(mol)
    mw = float(ExactMolWt(mol))
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    ik14 = Chem.MolToInchiKey(can)[:14]
    heavy = {}
    for a in can.GetAtoms():
        sym = a.GetSymbol()
        if sym != "H":
            heavy[sym] = heavy.get(sym, 0) + 1
    payload = json.dumps([ik14, sorted(heavy.items())], separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest(), fm, mw


@lru_cache(maxsize=50000)
def scaffold_key(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return ""
    try:
        sc = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol))
        return Chem.MolToSmiles(sc) or Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return Chem.MolToInchiKey(mol)[:14]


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
                    ms2_mzs=list(scan["mz"]),
                    ms2_normalized_intensities=list(scan["it"]),
                    adduct=str(scan.get("adduct") or ""),
                    instrument_type=str(scan.get("instrument") or ""),
                    collision_energy=str(scan.get("collision_energy") or ""),
                    precursor_mz=float(scan["prec"]),
                )
            )
    return pd.DataFrame(rows)


def peak_signature(precursor, mzs, intensities):
    m = np.asarray(mzs, dtype="<f8")
    it = np.asarray(intensities, dtype="<f8")
    if not math.isfinite(float(precursor)) or float(precursor) <= 0 or m.ndim != 1 or m.shape != it.shape or len(m) < 3:
        return None
    h = hashlib.sha256(np.asarray(float(precursor), dtype="<f8").tobytes())
    h.update(m.tobytes())
    h.update(it.tobytes())
    return h.hexdigest()


PANEL_SPECS = {
    "e180121": "e180121-v80-source-held",
    "e18096": "e18096-v80-source-held",
    "pluskal64": "pluskal-v80-source-held",
    "riken80": "riken-pc-guard-v80-archive",
    "mb110": "0511-mb110-native-top5",
}
PANEL_ORDER = ("e180121", "e18096", "pluskal64", "riken80", "mb110")

comp_dir = find_dir("enveda-CASMI26-molecule-id-mass-spectra")
train_pq = comp_dir / "train.parquet"
compact_e180 = find_file("casmi26-e180-not-in-train", "e180_not_in_train.parquet")

panel_dirs, panel_queries, panel_stock = {}, {}, {}
for pname in PANEL_ORDER:
    pdir = find_dir(PANEL_SPECS[pname])
    panel_dirs[pname] = pdir
    panel_stock[pname] = read_csv_rankings(pdir / "koushik_stock.csv")
    if (pdir / "effective_query_spectra.parquet").is_file():
        qdf = pd.read_parquet(pdir / "effective_query_spectra.parquet")
    else:
        qdf = query_parquet_from_ice_in(pdir / "ice_work/ice_in.json")
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    panel_queries[pname] = qdf


def bind_e180_truth(pname: str):
    qdf = panel_queries[pname]
    obs, wanted = {}, set()
    for mid, g in qdf.groupby("molecule_id", sort=False):
        pins = [peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
        obs[mid] = pins
        wanted.update(pins)
    cdf = pd.read_parquet(compact_e180, columns=["adduct", "mode", "precursor_mz", "mzs", "intensities", "smiles"])
    matches = {}
    for r in cdf.itertuples():
        if r.adduct != "[M+H]+" or r.mode != "positive":
            continue
        p = peak_signature(r.precursor_mz, r.mzs, r.intensities)
        if p in wanted:
            mi = mol_info(r.smiles)
            if mi:
                matches.setdefault(p, {})[mi[0]] = (mi[1], mi[2], str(r.smiles))
    truth = {}
    for mid, pins in obs.items():
        common = set.intersection(*(set(matches.get(p, {}).keys()) for p in pins))
        assert len(common) == 1
        dg = next(iter(common))
        fm, mw, smi = matches[pins[0]][dg]
        truth[mid] = (dg, fm, mw, smi)
    return truth


def bind_pluskal_truth():
    rows = json.loads(find_file("native-head-training-roster-labels", "native_head_training_labels.json").read_bytes())
    truth = {}
    for r in rows:
        if r.get("source") == "pluskal_ms2":
            smi = str(r["truth_smiles"])
            mi = mol_info(smi)
            truth[str(r["molecule_id"])] = (mi[0], mi[1], mi[2], smi)
    return truth


def bind_riken_truth():
    qdf = panel_queries["riken80"]
    obs, wanted = {}, set()
    for mid, g in qdf.groupby("molecule_id", sort=False):
        pins = [peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
        obs[mid] = pins
        wanted.update(pins)
    score_csv = pd.read_csv(find_file("riken-pc-guard-blind-score", "pc_guard_blind_score_rows.csv"))
    stock_rank_map = {str(r.molecule_id): int(r.stock) for r in score_csv.itertuples()}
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
                mi = mol_info(smi)
                if mi:
                    matches.setdefault(p, {})[mi[0]] = (mi[1], mi[2], str(smi))
    truth = {}
    for mid, pins in obs.items():
        st_rank = stock_rank_map[mid]
        sets = [set(matches.get(p, {}).keys()) for p in pins if p in matches]
        dig = next(iter(set.intersection(*sets))) if sets and len(set.intersection(*sets)) == 1 else None
        if dig is not None:
            fm, mw, smi = matches[[p for p in pins if dig in matches.get(p, {})][0]][dig]
            truth[mid] = (dig, fm, mw, smi)
        elif st_rank > 0:
            smi = panel_stock["riken80"][mid][st_rank - 1]
            mi = mol_info(smi)
            truth[mid] = (mi[0], mi[1], mi[2], smi)
        else:
            truth[mid] = (f"UNMATCHED:{mid}", "", float("nan"), "")
    return truth


def bind_mb110_truth():
    df = pd.read_parquet(find_file("external-massbank-202611", "labels.parquet"), columns=["molecule_id", "truth_smiles"])
    truth = {}
    for r in df.itertuples(index=False):
        smi = str(r.truth_smiles)
        mi = mol_info(smi)
        truth[str(r.molecule_id)] = (mi[0], mi[1], mi[2], smi)
    return truth


truths = {
    "e180121": bind_e180_truth("e180121"),
    "e18096": bind_e180_truth("e18096"),
    "pluskal64": bind_pluskal_truth(),
    "riken80": bind_riken_truth(),
    "mb110": bind_mb110_truth(),
}
log("Bound all 471 truth digests")

# Load strictly zero-leak v90_benchmark
v90_dir = find_dir("scorer-v90-benchmark")
bundle_dir = (v90_dir / "v90_benchmark") if (v90_dir / "v90_benchmark").is_dir() else v90_dir
ckpt_name = "best_validation_model.pt" if (bundle_dir / "best_validation_model.pt").is_file() else "final_model.pt"
scorer = ScorerV90(bundle_dir, checkpoint=ckpt_name, device="cpu")
log("Loaded ScorerV90 zero-leak v90_benchmark on CPU")

ADDUCT_OFFSET = {
    "[M+H]+": 1.007276466812,
    "M+H+": 1.007276466812,
    "[M+Na]+": 22.989220702,
    "M+Na+": 22.989220702,
    "[M+NH4]+": 18.03382555,
    "M+NH4+": 18.03382555,
    "[M+K]+": 38.963158,
    "[M-H]-": -1.007276466812,
}


def qrows_to_v90_specs(df_sub: pd.DataFrame):
    specs = []
    nm = None
    for r in df_sub.itertuples(index=False):
        ad = str(getattr(r, "adduct", "") or "")
        pr = float(r.precursor_mz)
        if nm is None and ad in ADDUCT_OFFSET and math.isfinite(pr):
            nm = pr - ADDUCT_OFFSET[ad]
        specs.append(
            dict(
                precursor_mz=pr,
                adduct=ad,
                instrument_type=str(getattr(r, "instrument_type", "") or ""),
                collision_energy=str(getattr(r, "collision_energy", "") or ""),
                ms2_mzs=list(r.ms2_mzs),
                ms2_normalized_intensities=list(r.ms2_normalized_intensities),
            )
        )
    return specs, nm


# -------------------------------------------------------------------------
# REGIME 1: All 5 Panels (N=471) stock_plus_e004 (depth up to ~128)
# -------------------------------------------------------------------------
regime1_cases = {p: {} for p in PANEL_ORDER}
t_r1 = time.time()

for pname in PANEL_ORDER:
    pdir = panel_dirs[pname]
    e004 = json.loads((pdir / "e004_candidate_inputs.json").read_bytes())
    ev_df = pd.read_parquet(pdir / "frozen_candidate_evidence.parquet")
    libmax_by_mid = ev_df.groupby(ev_df["molecule_id"].astype(str))["library_max"].max().to_dict() if "library_max" in ev_df.columns else {}
    q_groups = {str(mid): qrows_to_v90_specs(g) for mid, g in panel_queries[pname].groupby("molecule_id", sort=False)}
    mids = sorted(panel_stock[pname])
    tp0 = time.time()

    for idx_m, mid in enumerate(mids):
        specs_r, nm = q_groups[mid]
        specs_w, _ = q_groups[mids[(idx_m + 1) % len(mids)]]
        st_smis = panel_stock[pname][mid][:25]
        fo = [str(x) for x in (e004.get("fusion_overflow", {}).get(mid) or []) if x]
        e2 = [str(x) for x in ((e004.get("engine2", {}).get(mid) or {}).get("smiles") or []) if x]
        mt = [str(x) for x in (e004.get("base_tail", {}).get(mid) or []) if x]
        pc = [str(x) for x in ((e004.get("pubchem", {}).get(mid) or {}).get("pc") or []) if x]
        pf = [str(x) for x in (e004.get("prefusion", {}).get(mid) or []) if x]
        lists5 = [fo, e2, mt, pc, pf]
        rr = []
        mx = max((len(x) for x in lists5), default=0)
        for i in range(mx):
            for lst in lists5:
                if i < len(lst) and lst[i] != "CCO":
                    rr.append(lst[i])
        pc_set = set(pc)
        e2_set = set(e2)
        mt_set = set(mt)

        # Deduplicate strictly by official digest, tracking origin & ranks
        cands = []  # list of dicts
        seen = {}
        for rk, s in enumerate(st_smis, 1):
            mi = mol_info(s)
            if not mi:
                continue
            dg, fm, mw = mi
            if dg not in seen:
                seen[dg] = len(cands)
                cands.append({
                    "smiles": s, "digest": dg, "formula": fm, "mass": mw,
                    "stock_rank": rk, "deep_rank": rk, "e004_rank": None,
                    "in_pc": s in pc_set, "in_e2": s in e2_set, "in_mt": s in mt_set,
                })
        deep_idx = len(cands)
        for e_rk, s in enumerate(rr, 1):
            mi = mol_info(s)
            if not mi:
                continue
            dg, fm, mw = mi
            if dg in seen:
                c0 = cands[seen[dg]]
                if c0["e004_rank"] is None:
                    c0["e004_rank"] = e_rk
                c0["in_pc"] = c0["in_pc"] or (s in pc_set)
                c0["in_e2"] = c0["in_e2"] or (s in e2_set)
                c0["in_mt"] = c0["in_mt"] or (s in mt_set)
            else:
                deep_idx += 1
                seen[dg] = len(cands)
                cands.append({
                    "smiles": s, "digest": dg, "formula": fm, "mass": mw,
                    "stock_rank": None, "deep_rank": deep_idx, "e004_rank": e_rk,
                    "in_pc": s in pc_set, "in_e2": s in e2_set, "in_mt": s in mt_set,
                })

        smis_all = [c["smiles"] for c in cands]
        sc_real = scorer.score_candidates(specs_r, smis_all).tolist()
        sc_wrong = scorer.score_candidates(specs_w, smis_all).tolist()
        for c, sr, sw in zip(cands, sc_real, sc_wrong):
            c["v90_real"] = round(float(sr), 5)
            c["v90_wrong"] = round(float(sw), 5)
            c["ppm"] = round(abs(c["mass"] - nm) / max(1e-6, nm) * 1e6, 2) if (nm and math.isfinite(c["mass"])) else None

        regime1_cases[pname][mid] = {
            "library_max": float(libmax_by_mid.get(mid, 0.0) or 0.0),
            "neutral_mass": nm,
            "cands": cands,
        }
    log(f"Regime 1 {pname} ({len(mids)} queries) done in {time.time()-tp0:.1f}s")

r1_elapsed = time.time() - t_r1

# -------------------------------------------------------------------------
# REGIME 2: MB110 C34 Normalized Reservoir (Top-250 deep pool, 110 queries)
# -------------------------------------------------------------------------
t_r2 = time.time()
res_pq = find_file("mb110-c34-normalized-reservoir", "mb110_c34_normalized_reservoir.parquet")
res_df = pd.read_parquet(res_pq)
smi_col = "smiles" if "smiles" in res_df.columns else "normalized_smiles"
res_df["molecule_id"] = res_df["molecule_id"].astype(str)
res_groups = {}
for mid, g in res_df.groupby("molecule_id", sort=False):
    g2 = g.sort_values("rank", ascending=True) if "rank" in g.columns else g
    res_groups[mid] = list(zip(g2[smi_col].astype(str).tolist(), g2["rank"].astype(int).tolist(), g2["c34_score"].astype(float).tolist()))

q_mb = {str(mid): qrows_to_v90_specs(g) for mid, g in panel_queries["mb110"].groupby("molecule_id", sort=False)}
ev_mb = pd.read_parquet(panel_dirs["mb110"] / "frozen_candidate_evidence.parquet")
libmax_mb = ev_mb.groupby(ev_mb["molecule_id"].astype(str))["library_max"].max().to_dict() if "library_max" in ev_mb.columns else {}
mids_mb = sorted(panel_stock["mb110"])
regime2_cases = {}

for idx_m, mid in enumerate(mids_mb):
    specs_r, nm = q_mb[mid]
    specs_w, _ = q_mb[mids_mb[(idx_m + 1) % len(mids_mb)]]
    st_smis = panel_stock["mb110"][mid][:25]
    c34_rows = res_groups.get(mid, [])[:250]

    cands = []
    seen = {}
    for rk, s in enumerate(st_smis, 1):
        mi = mol_info(s)
        if not mi:
            continue
        dg, fm, mw = mi
        if dg not in seen:
            seen[dg] = len(cands)
            cands.append({"smiles": s, "digest": dg, "formula": fm, "mass": mw, "stock_rank": rk, "c34_rank": None, "c34_score": None, "deep_rank": rk})
    deep_idx = len(cands)
    for s, crk, csc in c34_rows:
        mi = mol_info(s)
        if not mi:
            continue
        dg, fm, mw = mi
        if dg in seen:
            c0 = cands[seen[dg]]
            if c0["c34_rank"] is None:
                c0["c34_rank"] = int(crk)
                c0["c34_score"] = round(float(csc), 5)
        else:
            deep_idx += 1
            seen[dg] = len(cands)
            cands.append({"smiles": s, "digest": dg, "formula": fm, "mass": mw, "stock_rank": None, "c34_rank": int(crk), "c34_score": round(float(csc), 5), "deep_rank": deep_idx})

    smis_all = [c["smiles"] for c in cands]
    sc_real = scorer.score_candidates(specs_r, smis_all).tolist()
    sc_wrong = scorer.score_candidates(specs_w, smis_all).tolist()
    for c, sr, sw in zip(cands, sc_real, sc_wrong):
        c["v90_real"] = round(float(sr), 5)
        c["v90_wrong"] = round(float(sw), 5)
        c["ppm"] = round(abs(c["mass"] - nm) / max(1e-6, nm) * 1e6, 2) if (nm and math.isfinite(c["mass"])) else None

    regime2_cases[mid] = {
        "library_max": float(libmax_mb.get(mid, 0.0) or 0.0),
        "neutral_mass": nm,
        "cands": cands,
    }
r2_elapsed = time.time() - t_r2
log(f"Regime 2 MB110 C34 Top-250 done in {r2_elapsed:.1f}s")


# -------------------------------------------------------------------------
# EVALUATION HARNESS: Prior-Regularized Rescoring + LOPO CV + Controls + CIs
# -------------------------------------------------------------------------
def eval_cases(cases_by_panel: dict[str, dict], rank_fn):
    per_case = {}
    for pname, qmap in cases_by_panel.items():
        for mid, entry in qmap.items():
            t_dig, _, _, t_smi = truths[pname][mid]
            ordered = rank_fn(entry)
            mrr = 0.0
            for rk, c in enumerate(ordered[:25], 1):
                if c["digest"] == t_dig:
                    mrr = 1.0 / rk
                    break
            scaff = scaffold_key(t_smi) if t_smi else f"{pname}:{mid}"
            per_case[(pname, mid)] = (mrr, 1.0 if mrr == 1.0 else 0.0, 1.0 if mrr >= 0.2 else 0.0, 1.0 if mrr > 0 else 0.0, scaff)
    return per_case


def summarize_vs(cand_cases, base_cases, seed=42):
    keys = sorted(base_cases)
    def agg(sub):
        n = len(sub)
        return {
            "n": n,
            "mrr25": round(float(np.mean([cand_cases[k][0] for k in sub])), 6),
            "base_mrr25": round(float(np.mean([base_cases[k][0] for k in sub])), 6),
            "delta": round(float(np.mean([cand_cases[k][0] - base_cases[k][0] for k in sub])), 6),
            "top1": int(sum(cand_cases[k][1] for k in sub)),
            "top5": int(sum(cand_cases[k][2] for k in sub)),
            "top25": int(sum(cand_cases[k][3] for k in sub)),
        }
    out = {"all": agg(keys)}
    for p in sorted({k[0] for k in keys}):
        out[p] = agg([k for k in keys if k[0] == p])
    by_sc = collections.defaultdict(list)
    for k in keys:
        by_sc[base_cases[k][4]].append(cand_cases[k][0] - base_cases[k][0])
    sc_means = np.array([np.mean(v) for v in by_sc.values()], dtype=np.float64)
    sc_cnts = np.array([len(v) for v in by_sc.values()], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sc_means), size=(4000, len(sc_means)))
    draws = (sc_means[idx] * sc_cnts[idx]).sum(axis=1) / sc_cnts[idx].sum()
    out["all"]["ci95_scaffold"] = [round(float(np.quantile(draws, 0.025)), 6), round(float(np.quantile(draws, 0.975)), 6)]
    out["all"]["unique_scaffolds"] = len(sc_means)
    return out


def make_rescorer(max_depth: int, use_wrong: bool, alpha: float, lam: float, bound: str, protect_k: int, lib_guard: float, pen_out: float, tau_out: float | None, z_scope: str = "stock25"):
    key_sc = "v90_wrong" if use_wrong else "v90_real"
    def rank_fn(entry):
        cands = [c for c in entry["cands"] if c["deep_rank"] <= max_depth]
        stock_only = [c for c in entry["cands"] if c["stock_rank"] is not None]
        if entry["library_max"] >= lib_guard or not cands:
            return stock_only
        ref_cands = stock_only if (z_scope == "stock25" and len(stock_only) >= 2) else cands
        ref_vals = np.array([c[key_sc] for c in ref_cands], dtype=np.float64)
        mu, sd = float(np.mean(ref_vals)), float(np.std(ref_vals))
        sd = sd if sd > 1e-6 else 1.0

        def b_fn(z):
            if bound == "raw":
                return z
            elif bound == "tanh1":
                return math.tanh(z)
            elif bound == "tanh2":
                return 2.0 * math.tanh(z / 2.0)
            elif bound == "cauchy":
                return z / (1.0 + 0.25 * z * z)
            return z

        scored = []
        for idx_c, c in enumerate(cands):
            z = (c[key_sc] - mu) / sd
            is_stock = c["stock_rank"] is not None
            if is_stock and c["stock_rank"] <= protect_k:
                scored.append((0, c["stock_rank"], 0.0, idx_c, c))
                continue
            if not is_stock and tau_out is not None and z < tau_out:
                continue
            if is_stock:
                lp = -alpha * math.log(c["stock_rank"])
            else:
                rk_ref = c.get("c34_rank") or c["deep_rank"]
                lp = -alpha * math.log(max(26, rk_ref)) - pen_out
            tot = lp + lam * b_fn(z)
            scored.append((1, 0, -tot, idx_c, c))
        scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        res = [x[4] for x in scored]
        # Append any remaining stock candidates if truncated
        seen_dg = {c["digest"] for c in res}
        for c in stock_only:
            if c["digest"] not in seen_dg:
                res.append(c)
        return res
    return rank_fn


# Stock baseline across 471
stock_471 = eval_cases(regime1_cases, lambda e: [c for c in e["cands"] if c["stock_rank"] is not None])

# Sweep on Regime 1 (D=25 vs D=50 vs D=100) + strict LOPO CV
grid = []
for bound in ("raw", "tanh2"):
    for protect_k in (0, 1, 5):
        for alpha in (0.5, 1.0, 1.5, 2.5):
            for lam in (0.3, 0.6, 1.0, 1.5, 2.5):
                for pen_out, tau_out in ((0.0, None), (1.0, None), (2.0, None), (1.0, 1.5), (1.5, 2.0)):
                    if bound == "raw" and (pen_out, tau_out) not in ((0.0, None), (1.5, 2.0)):
                        continue
                    grid.append((bound, protect_k, alpha, lam, pen_out, tau_out))

r1_depth_results = {}
for depth in (25, 50, 100):
    # Evaluate all grid configs on real spectra for LOPO selection
    cfgs_real = {}
    for cfg in grid:
        bound, pk, al, lm, po, to = cfg
        if depth == 25 and (po != 0.0 or to is not None):
            continue
        cfgs_real[cfg] = eval_cases(regime1_cases, make_rescorer(depth, False, al, lm, bound, pk, 0.80, po, to))

    # Strict LOPO CV: for each held-out panel p, pick best cfg by mean MRR across the OTHER 4 panels!
    lopo_real_cases = {}
    lopo_wrong_cases = {}
    lopo_chosen = {}
    for p_hold in PANEL_ORDER:
        train_keys = [k for k in stock_471 if k[0] != p_hold]
        best_cfg = max(cfgs_real, key=lambda c: float(np.mean([cfgs_real[c][k][0] for k in train_keys])))
        lopo_chosen[p_hold] = list(best_cfg)
        for k, val in cfgs_real[best_cfg].items():
            if k[0] == p_hold:
                lopo_real_cases[k] = val
        # Also evaluate exact same chosen config on circular +1 WRONG spectrum
        bound, pk, al, lm, po, to = best_cfg
        wrong_map = eval_cases({p_hold: regime1_cases[p_hold]}, make_rescorer(depth, True, al, lm, bound, pk, 0.80, po, to))
        lopo_wrong_cases.update(wrong_map)

    # Also test best fixed unregularized naive raw deep (protect_k=0, alpha=0, lam=1, raw, no guard)
    naive_real = eval_cases(regime1_cases, make_rescorer(depth, False, 0.0, 1.0, "raw", 0, 1.01, 0.0, None, z_scope="pool"))
    naive_wrong = eval_cases(regime1_cases, make_rescorer(depth, True, 0.0, 1.0, "raw", 0, 1.01, 0.0, None, z_scope="pool"))

    r1_depth_results[f"D{depth}"] = {
        "lopo_chosen_configs": lopo_chosen,
        "lopo_real_vs_stock": summarize_vs(lopo_real_cases, stock_471),
        "lopo_wrong_vs_stock": summarize_vs(lopo_wrong_cases, stock_471),
        "naive_unreg_real_vs_stock": summarize_vs(naive_real, stock_471),
        "naive_unreg_wrong_vs_stock": summarize_vs(naive_wrong, stock_471),
    }
    # If depth > 25, also store direct paired delta vs D25 LOPO!
    if depth == 25:
        d25_lopo_ref = lopo_real_cases
    else:
        r1_depth_results[f"D{depth}"]["lopo_real_vs_D25_lopo"] = summarize_vs(lopo_real_cases, d25_lopo_ref)
    log(f"R1 D={depth}: lopo_real={r1_depth_results[f'D{depth}']['lopo_real_vs_stock']['all']} | lopo_wrong={r1_depth_results[f'D{depth}']['lopo_wrong_vs_stock']['all']} | naive={r1_depth_results[f'D{depth}']['naive_unreg_real_vs_stock']['all']}")

# -------------------------------------------------------------------------
# REGIME 2 EVALUATION: MB110 C34 Top-25 vs Top-50 vs Top-100 vs Top-250
# -------------------------------------------------------------------------
r2_wrap = {"mb110": regime2_cases}
stock_mb = eval_cases(r2_wrap, lambda e: [c for c in e["cands"] if c["stock_rank"] is not None])
r2_depth_results = {}
# Use sensible prior-regularized configs transfers from R1 (plus MB110 sweep sensitivity table)
for depth in (25, 50, 100, 250):
    naive_r = eval_cases(r2_wrap, make_rescorer(depth, False, 0.0, 1.0, "raw", 0, 1.01, 0.0, None, z_scope="pool"))
    naive_w = eval_cases(r2_wrap, make_rescorer(depth, True, 0.0, 1.0, "raw", 0, 1.01, 0.0, None, z_scope="pool"))
    # Transfer best E217/Pluskal/RIKEN LOPO config from R1 D=100 (zero MB110 leakage!)
    p_cfg = tuple(r1_depth_results["D100"]["lopo_chosen_configs"]["mb110"])
    bound, pk, al, lm, po, to = p_cfg
    lopo_tr_r = eval_cases(r2_wrap, make_rescorer(depth, False, al, lm, bound, pk, 0.80, po, to))
    lopo_tr_w = eval_cases(r2_wrap, make_rescorer(depth, True, al, lm, bound, pk, 0.80, po, to))
    # Also test protected tail entry (protect_k=5, alpha=1.5, lam=1.5, tanh2, pen_out=1.0, tau_out=1.5)
    prot5_r = eval_cases(r2_wrap, make_rescorer(depth, False, 1.5, 1.5, "tanh2", 5, 0.80, 1.0, 1.5))
    prot5_w = eval_cases(r2_wrap, make_rescorer(depth, True, 1.5, 1.5, "tanh2", 5, 0.80, 1.0, 1.5))
    # Also test protect_k=1, alpha=1.5, lam=1.2, tanh2, pen_out=1.0, tau_out=1.5
    prot1_r = eval_cases(r2_wrap, make_rescorer(depth, False, 1.5, 1.2, "tanh2", 1, 0.80, 1.0, 1.5))
    prot1_w = eval_cases(r2_wrap, make_rescorer(depth, True, 1.5, 1.2, "tanh2", 1, 0.80, 1.0, 1.5))
    r2_depth_results[f"D{depth}"] = {
        "transferred_mb110_lopo_cfg": list(p_cfg),
        "transferred_real": summarize_vs(lopo_tr_r, stock_mb),
        "transferred_wrong": summarize_vs(lopo_tr_w, stock_mb),
        "prot5_real": summarize_vs(prot5_r, stock_mb),
        "prot5_wrong": summarize_vs(prot5_w, stock_mb),
        "prot1_real": summarize_vs(prot1_r, stock_mb),
        "prot1_wrong": summarize_vs(prot1_w, stock_mb),
        "naive_unreg_real": summarize_vs(naive_r, stock_mb),
        "naive_unreg_wrong": summarize_vs(naive_w, stock_mb),
    }
    log(f"R2 MB110 C34 D={depth}: tr={r2_depth_results[f'D{depth}']['transferred_real']['all']} | tr_w={r2_depth_results[f'D{depth}']['transferred_wrong']['all']} | naive={r2_depth_results[f'D{depth}']['naive_unreg_real']['all']}")

# -------------------------------------------------------------------------
# PART C: Error Attribution of v90_benchmark (Top-25 pure v90 vs LOPO D25)
# -------------------------------------------------------------------------
err_attr = {}
tot_err = collections.Counter()
for pname in PANEL_ORDER:
    pe = collections.Counter()
    for mid, entry in regime1_cases[pname].items():
        t_dig, t_fm, _, _ = truths[pname][mid]
        top25 = [c for c in entry["cands"] if c["stock_rank"] is not None]
        if not top25:
            continue
        by_v90 = sorted(top25, key=lambda c: (-c["v90_real"], c["stock_rank"]))
        r1_c = by_v90[0]
        truth_in_top25 = [c for c in top25 if c["digest"] == t_dig]
        truth_in_e004 = [c for c in entry["cands"] if c["digest"] == t_dig and c["stock_rank"] is None]
        libmax = entry["library_max"]
        pe["total"] += 1
        if r1_c["digest"] == t_dig:
            pe["pure_v90_top1"] += 1
        else:
            pe["pure_v90_miss_top1"] += 1
            if not truth_in_top25:
                pe["miss_not_in_top25"] += 1
                if truth_in_e004:
                    pe["miss_not_in_top25_but_in_e004"] += 1
            else:
                if r1_c["formula"] == t_fm:
                    pe["miss_in_top25_SAME_FORMULA_isomer"] += 1
                    if libmax >= 0.80:
                        pe["same_formula_err_lib_ge080"] += 1
                    else:
                        pe["same_formula_err_lib_lt080"] += 1
                else:
                    pe["miss_in_top25_DIFF_FORMULA"] += 1
                    if libmax >= 0.80:
                        pe["diff_formula_err_lib_ge080"] += 1
                    else:
                        pe["diff_formula_err_lib_lt080"] += 1
        # Also measure gap between true score & best wrong decoy score in Top-25
        if truth_in_top25:
            t_sc = truth_in_top25[0]["v90_real"]
            same_f_decoys = [c["v90_real"] for c in top25 if c["digest"] != t_dig and c["formula"] == t_fm]
            diff_f_decoys = [c["v90_real"] for c in top25 if c["digest"] != t_dig and c["formula"] != t_fm]
            if same_f_decoys:
                pe["has_same_f_decoy"] += 1
                if t_sc < max(same_f_decoys):
                    pe["lost_to_same_f_decoy"] += 1
            if diff_f_decoys:
                pe["has_diff_f_decoy"] += 1
                if t_sc < max(diff_f_decoys):
                    pe["lost_to_diff_f_decoy"] += 1
    err_attr[pname] = dict(pe)
    tot_err.update(pe)
err_attr["total_471"] = dict(tot_err)
log("Part C Error Attribution:", json.dumps(err_attr["total_471"]))

# Save lightweight summary report + compact per-query v90 score table separately
summary = {
    "status": "COMPLETE_B2_DEEP_V90",
    "model": "qingyu1232/enveda-075-scorer-v90-benchmark/1 (strictly zero-leak across 5 panels)",
    "r1_elapsed_s": round(r1_elapsed, 2),
    "r2_elapsed_s": round(r2_elapsed, 2),
    "regime1_5panel_stock_plus_e004": r1_depth_results,
    "regime2_mb110_c34_top250": r2_depth_results,
    "part_c_error_attribution": err_attr,
    "elapsed_s": round(time.time() - T0, 2),
}
(OUT / "b2_deep_v90_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

# Compact raw scores for downstream joint fusion on ccjjllt
raw_scores = {
    "regime1": {
        p: {
            m: {
                "library_max": e["library_max"],
                "cands": [[c["smiles"], c["stock_rank"], c["deep_rank"], c["e004_rank"], c["v90_real"], c["v90_wrong"], c["formula"], c["ppm"]] for c in e["cands"]],
            }
            for m, e in pm.items()
        }
        for p, pm in regime1_cases.items()
    },
    "regime2_mb110": {
        m: {
            "library_max": e["library_max"],
            "cands": [[c["smiles"], c["stock_rank"], c["c34_rank"], c["c34_score"], c["v90_real"], c["v90_wrong"], c["formula"], c["ppm"]] for c in e["cands"]],
        }
        for m, e in regime2_cases.items()
    },
}
(OUT / "b2_deep_v90_raw_scores.json").write_text(json.dumps(raw_scores, allow_nan=False))
log("DONE b2_deep_v90")
'''


def build(out_dir: Path, owner: str = "qingyu1232", slug: str = "enveda-075-phase6-b2-deep-v90") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    mods = {}
    for fn in ("features_v90.py", "model_v90.py", "inference_v90.py"):
        raw = (V91_DIR / fn).read_bytes()
        compile(raw, fn, "exec")
        mods[fn] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    entry = f"EMBEDDED_MODS = {mods!r}\n\n" + RUNNER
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
        ],
        "kernel_sources": [
            "qingyu1232/enveda-075-scorer-v90-benchmark/1",
            "qingyu1232/enveda-075-mb110-c34-normalized-reservoir/1",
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
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.out), indent=2))
