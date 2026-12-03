"""Fast (<30s) qingyu1232 CPU analysis on saved b2-deep-v90 & a2-mist-5panel outputs: exact axis=1 scaffold CIs + MB110 C34 continuous prior sweep."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"

RUNNER = r'''"""Exact axis=1 scaffold CIs + MB110 C34 continuous score prior + R1 guard sweep."""
import collections
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as _pc
import pyarrow.parquet as pq

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")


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

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(256)


@lru_cache(maxsize=300000)
def official_digest(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return ""
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    ik14 = Chem.MolToInchiKey(can)[:14]
    heavy = {}
    for a in can.GetAtoms():
        sym = a.GetSymbol()
        if sym != "H":
            heavy[sym] = heavy.get(sym, 0) + 1
    payload = json.dumps([ik14, sorted(heavy.items())], separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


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
        for scan in item["spectra"]:
            rows.append(dict(molecule_id=mid, ms2_mzs=list(scan["mz"]), ms2_normalized_intensities=list(scan["it"]), precursor_mz=float(scan["prec"])))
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

panel_queries, panel_stock = {}, {}
for pname in PANEL_ORDER:
    pdir = find_dir(PANEL_SPECS[pname])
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
            dg = official_digest(r.smiles)
            if dg:
                matches.setdefault(p, {})[dg] = str(r.smiles)
    truth = {}
    for mid, pins in obs.items():
        common = set.intersection(*(set(matches.get(p, {}).keys()) for p in pins))
        dg = next(iter(common))
        truth[mid] = (dg, f"{pname}:{scaffold_key(matches[pins[0]][dg])}")
    return truth


def bind_pluskal_truth():
    rows = json.loads(find_file("native-head-training-roster-labels", "native_head_training_labels.json").read_bytes())
    return {str(r["molecule_id"]): (official_digest(r["truth_smiles"]), f"pluskal64:{scaffold_key(r['truth_smiles'])}") for r in rows if r.get("source") == "pluskal_ms2"}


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
        for prec, mz, it, smi in zip(bf.column("precursor_mz").to_pylist(), bf.column("ms2_mzs").to_pylist(), bf.column("ms2_normalized_intensities").to_pylist(), bf.column("normalized_smiles").to_pylist()):
            p = peak_signature(prec, mz, it)
            if p in wanted:
                dg = official_digest(smi)
                if dg:
                    matches.setdefault(p, {})[dg] = str(smi)
    truth = {}
    for mid, pins in obs.items():
        st_rank = stock_rank_map[mid]
        sets = [set(matches.get(p, {}).keys()) for p in pins if p in matches]
        dig = next(iter(set.intersection(*sets))) if sets and len(set.intersection(*sets)) == 1 else None
        if dig is not None:
            smi = matches[[p for p in pins if dig in matches.get(p, {})][0]][dig]
            truth[mid] = (dig, f"riken80:{scaffold_key(smi)}")
        elif st_rank > 0:
            smi = panel_stock["riken80"][mid][st_rank - 1]
            truth[mid] = (official_digest(smi), f"riken80:{scaffold_key(smi)}")
        else:
            truth[mid] = (f"UNMATCHED:{mid}", f"riken80:UNM_{mid}")
    return truth


def bind_mb110_truth():
    df = pd.read_parquet(find_file("external-massbank-202611", "labels.parquet"), columns=["molecule_id", "truth_smiles"])
    return {str(r.molecule_id): (official_digest(r.truth_smiles), f"mb110:{scaffold_key(r.truth_smiles)}") for r in df.itertuples(index=False)}


truths = {
    "e180121": bind_e180_truth("e180121"),
    "e18096": bind_e180_truth("e18096"),
    "pluskal64": bind_pluskal_truth(),
    "riken80": bind_riken_truth(),
    "mb110": bind_mb110_truth(),
}
log("Bound truths")

raw_doc = json.loads(find_file("phase6-b2-deep-v90", "b2_deep_v90_raw_scores.json").read_bytes())
mist_doc = json.loads(find_file("phase6-a2-mist-5panel", "a2_mist_5panel.json").read_bytes())["per_query_scores"]

# Rehydrate candidates with official_digest
reg1 = {}
for p in PANEL_ORDER:
    reg1[p] = {}
    for mid, entry in raw_doc["regime1"][p].items():
        cands = []
        for idx_c, row in enumerate(entry["cands"], 1):
            smi, st_rk, dp_rk, e4_rk, v_r, v_w, fm, ppm = row
            cands.append({"digest": official_digest(smi), "stock_rank": st_rk, "deep_rank": dp_rk, "e004_rank": e4_rk, "v90_real": v_r, "v90_wrong": v_w, "formula": fm, "ppm": ppm})
        reg1[p][mid] = {"library_max": entry["library_max"], "cands": cands}

reg2 = {}
for mid, entry in raw_doc["regime2_mb110"].items():
    cands = []
    for idx_c, row in enumerate(entry["cands"], 1):
        smi, st_rk, c34_rk, c34_sc, v_r, v_w, fm, ppm = row
        cands.append({"digest": official_digest(smi), "stock_rank": st_rk, "c34_rank": c34_rk, "c34_score": c34_sc, "deep_rank": idx_c, "v90_real": v_r, "v90_wrong": v_w, "formula": fm, "ppm": ppm})
    reg2[mid] = {"library_max": entry["library_max"], "cands": cands}


def eval_map(cases_by_panel, rank_fn):
    out = {}
    for p, pm in cases_by_panel.items():
        for mid, entry in pm.items():
            t_dig, scaf = truths[p][mid]
            ordered = rank_fn(entry)
            mrr = 0.0
            for rk, c in enumerate(ordered[:25], 1):
                if c["digest"] == t_dig:
                    mrr = 1.0 / rk
                    break
            out[(p, mid)] = (mrr, int(mrr == 1.0), int(mrr >= 0.2), int(mrr > 0), scaf)
    return out


def summarize_fixed_ci(cand_cases, base_cases, seed=42):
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
    sc_keys = sorted(by_sc)
    sums = np.array([sum(by_sc[k]) for k in sc_keys], dtype=np.float64)
    cnts = np.array([len(by_sc[k]) for k in sc_keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sc_keys), size=(4000, len(sc_keys)))
    draws = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    out["all"]["ci95_scaffold"] = [round(float(np.quantile(draws, 0.025)), 6), round(float(np.quantile(draws, 0.975)), 6)]
    out["all"]["unique_scaffolds"] = len(sc_keys)
    return out


# 1) Fixed CIs for MIST vs Stock
stock_471 = eval_map(reg1, lambda e: [c for c in e["cands"] if c["stock_rank"] is not None])
mist_fixed = {}
for alpha in (0.25, 0.50, 1.0):
    for use_w, lbl in ((False, "real"), (True, "wrong")):
        def make_m_fn(a=alpha, w=use_w):
            def fn(e):
                return []  # handled via mist_doc directly
            return fn
        m_cases = {}
        for p in PANEL_ORDER:
            for mid in mist_doc[p]:
                t_dig, scaf = truths[p][mid]
                smis = panel_stock[p][mid][:25]
                rec = mist_doc[p][mid]
                sc_list = rec["scores_wrong" if use_w else "scores_real"]
                forms = rec["forms"]
                first_idx = {}
                for i in range(len(smis)):
                    f = forms[i] or f"_U_{i}"
                    if f not in first_idx:
                        first_idx[f] = i
                by_f = collections.defaultdict(list)
                for i in range(len(smis)):
                    if sc_list[i] is not None:
                        by_f[forms[i] or f"_U_{i}"].append(i)
                z_map = {}
                for f, idxs in by_f.items():
                    vals = np.array([sc_list[i] for i in idxs], dtype=np.float64)
                    if len(vals) >= 2 and np.std(vals) > 1e-8:
                        zs = (vals - np.mean(vals)) / np.std(vals)
                        for i, z in zip(idxs, zs):
                            z_map[i] = float(z)
                f_rank, f_cnt = {}, collections.Counter()
                for i in range(len(smis)):
                    f = forms[i] or f"_U_{i}"
                    f_rank[i] = f_cnt[f]
                    f_cnt[f] += 1
                perm = sorted(range(len(smis)), key=lambda i: (0 if i == 0 else 1, first_idx[forms[i] or f"_U_{i}"], -(-math.log(f_rank[i] + 1.0) + alpha * z_map.get(i, 0.0)), i))
                ordered = [official_digest(smis[i]) for i in perm]
                mrr = (1.0 / (ordered.index(t_dig) + 1)) if t_dig in ordered else 0.0
                m_cases[(p, mid)] = (mrr, int(mrr == 1.0), int(mrr >= 0.2), int(mrr > 0), scaf)
        mist_fixed[f"within_blend_a{alpha}_{lbl}"] = summarize_fixed_ci(m_cases, stock_471)

# 2) Fixed CIs for R1 (D25, D50, D100) including protected & ppm-filtered variants + LOPO CV
def make_r_fn(max_depth, use_wrong, alpha, lam, bound, pk, lib_guard, pen_out, tau_out, ppm_max=None):
    ksc = "v90_wrong" if use_wrong else "v90_real"
    def fn(entry):
        cands = [c for c in entry["cands"] if c["deep_rank"] <= max_depth]
        stock_only = [c for c in entry["cands"] if c["stock_rank"] is not None]
        if entry["library_max"] >= lib_guard or not cands:
            return stock_only
        vals = np.array([c[ksc] for c in (stock_only if len(stock_only) >= 2 else cands)], dtype=np.float64)
        mu, sd = float(np.mean(vals)), float(np.std(vals))
        sd = sd if sd > 1e-6 else 1.0
        scored = []
        for idx_c, c in enumerate(cands):
            z = (c[ksc] - mu) / sd
            is_st = c["stock_rank"] is not None
            if is_st and c["stock_rank"] <= pk:
                scored.append((0, c["stock_rank"], 0.0, idx_c, c))
                continue
            if not is_st:
                if tau_out is not None and z < tau_out:
                    continue
                if ppm_max is not None and c["ppm"] is not None and c["ppm"] > ppm_max:
                    continue
            b = (2.0 * math.tanh(z / 2.0)) if bound == "tanh2" else z
            lp = (-alpha * math.log(c["stock_rank"])) if is_st else (-alpha * math.log(max(26, c.get("c34_rank") or c["deep_rank"])) - pen_out)
            scored.append((1, 0, -(lp + lam * b), idx_c, c))
        scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        res = [x[4] for x in scored]
        seen_dg = {c["digest"] for c in res}
        for c in stock_only:
            if c["digest"] not in seen_dg:
                res.append(c)
        return res
    return fn


grid = []
for bound in ("raw", "tanh2"):
    for pk in (0, 1, 5):
        for al in (0.5, 1.0, 1.5, 2.5):
            for lm in (0.3, 0.6, 1.0, 1.5, 2.5):
                for po, to, pm in ((0.0, None, None), (1.0, None, None), (1.0, 1.5, 15.0), (1.5, 2.0, 15.0)):
                    grid.append((bound, pk, al, lm, po, to, pm))

r1_fixed = {}
for depth in (25, 50, 100):
    cfgs_r = {}
    for cfg in grid:
        bound, pk, al, lm, po, to, pm = cfg
        if depth == 25 and (po != 0.0 or to is not None or pm is not None):
            continue
        cfgs_r[cfg] = eval_map(reg1, make_r_fn(depth, False, al, lm, bound, pk, 0.80, po, to, pm))
    lopo_r, lopo_w, chosen = {}, {}, {}
    for p_hold in PANEL_ORDER:
        tkeys = [k for k in stock_471 if k[0] != p_hold]
        best = max(cfgs_r, key=lambda c: float(np.mean([cfgs_r[c][k][0] for k in tkeys])))
        chosen[p_hold] = list(best)
        for k, v in cfgs_r[best].items():
            if k[0] == p_hold:
                lopo_r[k] = v
        bound, pk, al, lm, po, to, pm = best
        lopo_w.update(eval_map({p_hold: reg1[p_hold]}, make_r_fn(depth, True, al, lm, bound, pk, 0.80, po, to, pm)))
    naive_r = eval_map(reg1, make_r_fn(depth, False, 0.0, 1.0, "raw", 0, 1.01, 0.0, None))
    naive_w = eval_map(reg1, make_r_fn(depth, True, 0.0, 1.0, "raw", 0, 1.01, 0.0, None))
    r1_fixed[f"D{depth}"] = {
        "lopo_chosen": chosen,
        "lopo_real_vs_stock": summarize_fixed_ci(lopo_r, stock_471),
        "lopo_wrong_vs_stock": summarize_fixed_ci(lopo_w, stock_471),
        "naive_real_vs_stock": summarize_fixed_ci(naive_r, stock_471),
        "naive_wrong_vs_stock": summarize_fixed_ci(naive_w, stock_471),
    }
    if depth == 25:
        d25_ref = lopo_r
    else:
        r1_fixed[f"D{depth}"]["lopo_real_vs_D25"] = summarize_fixed_ci(lopo_r, d25_ref)
        r1_fixed[f"D{depth}"]["lopo_real_vs_wrong"] = summarize_fixed_ci(lopo_r, lopo_w)

# 3) Fixed CIs + Continuous c34_score prior on MB110 C34 D25..D250
r2_wrap = {"mb110": reg2}
stock_mb = eval_map(r2_wrap, lambda e: [c for c in e["cands"] if c["stock_rank"] is not None])


def make_c34_cont_fn(max_depth, use_wrong, w_c34, lam, pk, pen_out, tau_out, ppm_max):
    ksc = "v90_wrong" if use_wrong else "v90_real"
    def fn(entry):
        cands = [c for c in entry["cands"] if c["deep_rank"] <= max_depth]
        stock_only = [c for c in entry["cands"] if c["stock_rank"] is not None]
        if entry["library_max"] >= 0.80 or not cands:
            return stock_only
        vals = np.array([c[ksc] for c in (stock_only if len(stock_only) >= 2 else cands)], dtype=np.float64)
        mu, sd = float(np.mean(vals)), float(np.std(vals))
        sd = sd if sd > 1e-6 else 1.0
        # c34_score baseline (for stock candidates missing c34_score, impute monotonic score from c34 max)
        c34_vals = [c["c34_score"] for c in cands if c["c34_score"] is not None]
        c34_top = max(c34_vals) if c34_vals else 0.0
        c34_min = min(c34_vals) if c34_vals else 0.0
        scored = []
        for idx_c, c in enumerate(cands):
            z = (c[ksc] - mu) / sd
            is_st = c["stock_rank"] is not None
            if is_st and c["stock_rank"] <= pk:
                scored.append((0, c["stock_rank"], 0.0, idx_c, c))
                continue
            if not is_st:
                if tau_out is not None and z < tau_out:
                    continue
                if ppm_max is not None and c["ppm"] is not None and c["ppm"] > ppm_max:
                    continue
            if c["c34_score"] is not None:
                c_prior = w_c34 * c["c34_score"]
            else:
                c_prior = w_c34 * (c34_top - 0.1 * (c["stock_rank"] - 1))
            if not is_st:
                c_prior -= pen_out
            b = 2.0 * math.tanh(z / 2.0)
            scored.append((1, 0, -(c_prior + lam * b), idx_c, c))
        scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        res = [x[4] for x in scored]
        seen_dg = {c["digest"] for c in res}
        for c in stock_only:
            if c["digest"] not in seen_dg:
                res.append(c)
        return res
    return fn


r2_fixed = {}
for depth in (25, 50, 100, 250):
    cfg_mb = r1_fixed["D100"]["lopo_chosen"]["mb110"]
    bound, pk, al, lm, po, to, pm = cfg_mb
    tr_r = eval_map(r2_wrap, make_r_fn(depth, False, al, lm, bound, pk, 0.80, po, to, pm))
    tr_w = eval_map(r2_wrap, make_r_fn(depth, True, al, lm, bound, pk, 0.80, po, to, pm))
    pr5_r = eval_map(r2_wrap, make_r_fn(depth, False, 1.5, 1.5, "tanh2", 5, 0.80, 1.0, 1.5, 15.0))
    pr5_w = eval_map(r2_wrap, make_r_fn(depth, True, 1.5, 1.5, "tanh2", 5, 0.80, 1.0, 1.5, 15.0))
    pr1_r = eval_map(r2_wrap, make_r_fn(depth, False, 1.5, 1.2, "tanh2", 1, 0.80, 1.0, 1.5, 15.0))
    pr1_w = eval_map(r2_wrap, make_r_fn(depth, True, 1.5, 1.2, "tanh2", 1, 0.80, 1.0, 1.5, 15.0))
    c34_r = eval_map(r2_wrap, make_c34_cont_fn(depth, False, 1.0, 1.2, 1, 1.0, 1.5, 15.0))
    c34_w = eval_map(r2_wrap, make_c34_cont_fn(depth, True, 1.0, 1.2, 1, 1.0, 1.5, 15.0))
    nv_r = eval_map(r2_wrap, make_r_fn(depth, False, 0.0, 1.0, "raw", 0, 1.01, 0.0, None))
    nv_w = eval_map(r2_wrap, make_r_fn(depth, True, 0.0, 1.0, "raw", 0, 1.01, 0.0, None))
    r2_fixed[f"D{depth}"] = {
        "tr_cfg": cfg_mb,
        "tr_real_vs_stock": summarize_fixed_ci(tr_r, stock_mb)["all"],
        "tr_wrong_vs_stock": summarize_fixed_ci(tr_w, stock_mb)["all"],
        "tr_real_vs_wrong": summarize_fixed_ci(tr_r, tr_w)["all"],
        "prot5_real_vs_stock": summarize_fixed_ci(pr5_r, stock_mb)["all"],
        "prot5_wrong_vs_stock": summarize_fixed_ci(pr5_w, stock_mb)["all"],
        "prot1_real_vs_stock": summarize_fixed_ci(pr1_r, stock_mb)["all"],
        "prot1_wrong_vs_stock": summarize_fixed_ci(pr1_w, stock_mb)["all"],
        "c34score_prior_real_vs_stock": summarize_fixed_ci(c34_r, stock_mb)["all"],
        "c34score_prior_wrong_vs_stock": summarize_fixed_ci(c34_w, stock_mb)["all"],
        "naive_real_vs_stock": summarize_fixed_ci(nv_r, stock_mb)["all"],
        "naive_wrong_vs_stock": summarize_fixed_ci(nv_w, stock_mb)["all"],
    }
    if depth == 25:
        mb_d25_tr = tr_r
        mb_d25_p1 = pr1_r
    else:
        r2_fixed[f"D{depth}"]["tr_real_vs_D25"] = summarize_fixed_ci(tr_r, mb_d25_tr)["all"]
        r2_fixed[f"D{depth}"]["prot1_real_vs_D25"] = summarize_fixed_ci(pr1_r, mb_d25_p1)["all"]

out = {
    "status": "COMPLETE_C34_CI_PRIOR",
    "mist_fixed_ci_vs_stock": mist_fixed,
    "r1_fixed_ci": r1_fixed,
    "r2_mb110_c34_fixed_ci": r2_fixed,
    "elapsed_s": round(time.time() - T0, 2),
}
(OUT / "c34_ci_and_prior.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
log("DONE c34_ci_and_prior")
'''


def build(out_dir: Path, owner: str = "qingyu1232", slug: str = "enveda-075-phase6-c34-ci-prior") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    compile(RUNNER, slug, "exec")
    (out_dir / "run.py").write_text(RUNNER)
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
            "qingyu1232/enveda-075-phase6-b2-deep-v90/1",
            "qingyu1232/enveda-075-phase6-a2-mist-5panel/1",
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
    return {"id": meta["id"], "run_bytes": len(RUNNER), "out_dir": str(out_dir)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.out), indent=2))
