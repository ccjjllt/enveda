"""Part A.2 CPU Evaluation: casmi26-mist-msg-v1 (Zenodo 11580401 mist_fp.ckpt) on all 5 zero-leak panels (N=471)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"

RUNNER = r'''"""Part A.2 CPU Inference & 5-Panel Evaluation for ahmedberatozer/casmi26-mist-msg-v1."""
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
import torch

torch.set_num_threads(4)
T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
TMP = Path("/tmp/a2_mist_eval")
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
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(256)


@lru_cache(maxsize=250000)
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
        for idx, scan in enumerate(item["spectra"], 1):
            rows.append(
                dict(
                    molecule_id=mid,
                    ms2_mzs=list(scan["mz"]),
                    ms2_normalized_intensities=list(scan["it"]),
                    adduct=str(scan.get("adduct") or ""),
                    ionization_mode=str(scan.get("mode") or "positive"),
                    instrument_type=str(scan.get("instrument") or ""),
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
        assert len(common) == 1
        dg = next(iter(common))
        truth[mid] = (dg, matches[pins[0]][dg])
    return truth


def bind_pluskal_truth():
    rows = json.loads(find_file("native-head-training-roster-labels", "native_head_training_labels.json").read_bytes())
    return {str(r["molecule_id"]): (official_digest(r["truth_smiles"]), str(r["truth_smiles"])) for r in rows if r.get("source") == "pluskal_ms2"}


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
            truth[mid] = (dig, smi)
        elif st_rank > 0:
            smi = panel_stock["riken80"][mid][st_rank - 1]
            truth[mid] = (official_digest(smi), smi)
        else:
            truth[mid] = (f"UNMATCHED:{mid}", "")
    return truth


def bind_mb110_truth():
    df = pd.read_parquet(find_file("external-massbank-202611", "labels.parquet"), columns=["molecule_id", "truth_smiles"])
    return {str(r.molecule_id): (official_digest(r.truth_smiles), str(r.truth_smiles)) for r in df.itertuples(index=False)}


truths = {
    "e180121": bind_e180_truth("e180121"),
    "e18096": bind_e180_truth("e18096"),
    "pluskal64": bind_pluskal_truth(),
    "riken80": bind_riken_truth(),
    "mb110": bind_mb110_truth(),
}
log("Bound 471 truth digests")

# Initialize MIST adapter cleanly on CPU using pinned Zenodo 11580401 weights & source
mist_dir = find_dir("casmi26-mist-msg-v1")
sys.path.insert(0, str(mist_dir / "scorer"))
import mist_adapter as ma

api = ma.load_source(mist_dir)
ckpt_paths = list(mist_dir.rglob("mist_fp.ckpt"))
assert len(ckpt_paths) == 1
ckpt_p = ckpt_paths[0]
assert ckpt_p.stat().st_size == ma.CHECKPOINT_BYTES
blob = ckpt_p.read_bytes()
assert hashlib.md5(blob).hexdigest() == ma.CHECKPOINT_MD5
assert hashlib.sha256(blob).hexdigest() == ma.CHECKPOINT_SHA256
del blob

ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
hp = dict(ck["hyper_parameters"])
model = api.MistNet(**hp)
model.load_state_dict(ck["state_dict"], strict=True)
del ck
model.eval().to("cpu")

workdir = TMP / "mist_subforms"
workdir.mkdir(parents=True, exist_ok=True)
feat_hp = dict(hp)
feat_hp.update(subform_folder=str(workdir), cache_featurizers=False, augment_data=False, forward_labels=None, forward_aug_folder=None, magma_folder=None)

adapter = object.__new__(ma.MistAdapter)
adapter.api = api
adapter.torch = torch
adapter.hp = hp
adapter.device = "cpu"
adapter.model = model
adapter.workdir = workdir
adapter.spec_featurizer = api.feats.PeakFormulaTest(**feat_hp)
adapter.fp_featurizer = api.feats.FingerprintFeaturizer(fp_names=hp["fp_names"])
log("Loaded MistNet mist_fp.ckpt strictly on CPU")

cand_cache = {}
def parse_cand(smi: str):
    if smi in cand_cache:
        return cand_cache[smi]
    try:
        res = ("ok", adapter.candidate(smi))
    except Exception as e:
        res = ("err", str(e))
    cand_cache[smi] = res
    return res


def normalize_adduct_mist(ad: str) -> str:
    s = str(ad or "").strip()
    if s in ("[M+H]+", "M+H+", "[M+H]1+", "M+H"):
        return "[M+H]+"
    if s in ("[M+Na]+", "M+Na+", "[M+Na]1+", "M+Na"):
        return "[M+Na]+"
    return s


def row_to_dict(r) -> dict:
    return {
        "adduct": normalize_adduct_mist(getattr(r, "adduct", "")),
        "ionization_mode": str(getattr(r, "ionization_mode", "positive") or "positive"),
        "precursor_mz": float(r.precursor_mz),
        "ms2_mzs": list(r.ms2_mzs),
        "ms2_normalized_intensities": list(r.ms2_normalized_intensities),
        "instrument_type": str(getattr(r, "instrument_type", "") or ""),
    }


def score_query_mist(tag: str, q_rows: list[dict], smis: list[str]):
    # Group candidates by formula (only compare / predict per unique formula)
    form_groups = collections.defaultdict(list)
    cand_forms = [None] * len(smis)
    skip_reasons = collections.Counter()
    for idx_c, s in enumerate(smis):
        st, val = parse_cand(s)
        if st != "ok":
            skip_reasons[val] += 1
            continue
        formula, fp, prod = val
        cand_forms[idx_c] = formula
        form_groups[formula].append((idx_c, fp, prod))

    scores = [None] * len(smis)
    for formula, items in form_groups.items():
        prod = items[0][2]
        feats_list = []
        for sidx, row in enumerate(q_rows):
            name = f"{tag}_s{sidx}_{formula}"
            try:
                ft, _ = adapter.feature(row, formula, name, prod)
                feats_list.append(ft)
                # cleanup json immediately to keep tmp small
                jf = workdir / f"{name}.json"
                if jf.is_file():
                    jf.unlink()
            except Exception as e:
                skip_reasons[f"feat:{e}"] += 1
        if not feats_list:
            continue
        try:
            pred = adapter.predict(feats_list)  # (n_rows, 4096)
            fps = np.stack([it[1] for it in items], axis=0)  # (n_cands, 4096)
            cos = adapter.cosine(pred, fps).mean(axis=0)  # (n_cands,)
            for (idx_c, _, _), val in zip(items, cos.tolist()):
                scores[idx_c] = round(float(val), 6)
        except Exception as e:
            skip_reasons[f"pred:{e}"] += 1
    return scores, cand_forms, dict(skip_reasons)


mist_data = {p: {} for p in PANEL_ORDER}
per_panel_stats = {}
t_inf0 = time.time()
total_q_real = 0

for pname in PANEL_ORDER:
    mids = sorted(panel_stock[pname])
    q_by_mid = {mid: [row_to_dict(r) for r in g.itertuples(index=False)] for mid, g in panel_queries[pname].groupby("molecule_id", sort=False)}
    skip_agg = collections.Counter()
    n_scored_real, n_scored_wrong = 0, 0
    tp0 = time.time()
    for idx_m, mid in enumerate(mids):
        smis = panel_stock[pname][mid][:25]
        w_mid = mids[(idx_m + 1) % len(mids)]
        sc_r, forms, sk_r = score_query_mist(f"{pname}_{mid}_r", q_by_mid[mid], smis)
        sc_w, _, _ = score_query_mist(f"{pname}_{mid}_w", q_by_mid[w_mid], smis)
        skip_agg.update(sk_r)
        if any(x is not None for x in sc_r):
            n_scored_real += 1
        if any(x is not None for x in sc_w):
            n_scored_wrong += 1
        total_q_real += 1
        mist_data[pname][mid] = {
            "scores_real": sc_r,
            "scores_wrong": sc_w,
            "forms": forms,
        }
    dt_p = time.time() - tp0
    per_panel_stats[pname] = {
        "n": len(mids),
        "n_scored_real": n_scored_real,
        "n_scored_wrong": n_scored_wrong,
        "elapsed_s": round(dt_p, 2),
        "ms_per_query_real_plus_wrong": round(1000.0 * dt_p / max(1, len(mids)), 1),
        "skip_reasons": dict(skip_agg),
    }
    log(f"MIST {pname}: scored={n_scored_real}/{len(mids)} elapsed={dt_p:.1f}s skips={dict(skip_agg)}")

inf_elapsed = time.time() - t_inf0


# Evaluate standalone, within-formula rescoring, and stock+alpha*z_within_formula + LOPO CV + 4000-draw scaffold bootstrap
def eval_ranking_5panel(rank_orders: dict[str, dict[str, list[int]]]):
    # rank_orders[pname][mid] = permutation of range(len(stock[:25]))
    per_case = {}
    for pname in PANEL_ORDER:
        for mid, perm in rank_orders[pname].items():
            t_dig, t_smi = truths[pname][mid]
            smis = panel_stock[pname][mid][:25]
            ordered = [smis[i] for i in perm]
            mrr = 0.0
            for rk, s in enumerate(ordered[:25], 1):
                if official_digest(s) == t_dig:
                    mrr = 1.0 / rk
                    break
            scaff = scaffold_key(t_smi) if t_smi else f"{pname}:{mid}"
            per_case[(pname, mid)] = (mrr, 1.0 if mrr == 1.0 else 0.0, 1.0 if mrr >= 0.2 else 0.0, 1.0 if mrr > 0 else 0.0, scaff)
    return per_case


def summarize_cases(cand_cases, base_cases, seed=42):
    keys = sorted(base_cases)
    def agg(sub_keys):
        n = len(sub_keys)
        return {
            "n": n,
            "mrr25": round(float(np.mean([cand_cases[k][0] for k in sub_keys])), 6),
            "base_mrr25": round(float(np.mean([base_cases[k][0] for k in sub_keys])), 6),
            "delta": round(float(np.mean([cand_cases[k][0] - base_cases[k][0] for k in sub_keys])), 6),
            "top1": int(sum(cand_cases[k][1] for k in sub_keys)),
            "top5": int(sum(cand_cases[k][2] for k in sub_keys)),
            "top25": int(sum(cand_cases[k][3] for k in sub_keys)),
        }
    out = {"all_471": agg(keys)}
    for pname in PANEL_ORDER:
        pk = [k for k in keys if k[0] == pname]
        out[pname] = agg(pk)
    # 4000-draw scaffold bootstrap on all_471
    by_sc = collections.defaultdict(list)
    for k in keys:
        by_sc[base_cases[k][4]].append(cand_cases[k][0] - base_cases[k][0])
    sc_means = np.array([np.mean(v) for v in by_sc.values()], dtype=np.float64)
    sc_cnts = np.array([len(v) for v in by_sc.values()], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sc_means), size=(4000, len(sc_means)))
    draws = (sc_means[idx] * sc_cnts[idx]).sum(axis=1) / sc_cnts[idx].sum()
    out["all_471"]["ci95_scaffold"] = [round(float(np.quantile(draws, 0.025)), 6), round(float(np.quantile(draws, 0.975)), 6)]
    out["all_471"]["unique_scaffolds"] = len(sc_means)
    return out


def make_orders(mode: str, use_wrong: bool = False, alpha: float = 0.0, protect_r1: bool = False):
    orders = {p: {} for p in PANEL_ORDER}
    for pname in PANEL_ORDER:
        for mid, rec in mist_data[pname].items():
            n = len(panel_stock[pname][mid][:25])
            sc_list = rec["scores_wrong" if use_wrong else "scores_real"]
            forms = rec["forms"]
            if mode == "stock":
                orders[pname][mid] = list(range(n))
            elif mode == "raw_mist_global":
                # Sort all scorable by MIST desc, keep unscorable at original relative tail
                orders[pname][mid] = sorted(range(n), key=lambda i: (-(sc_list[i] if sc_list[i] is not None else -1e9), i))
            elif mode == "within_formula_pure":
                # Keep cross-formula order & first appearance of each formula group; sort inside same-formula slots
                first_idx = {}
                for i in range(n):
                    f = forms[i] or f"_UNK_{i}"
                    if f not in first_idx:
                        first_idx[f] = i
                orders[pname][mid] = sorted(
                    range(n),
                    key=lambda i: (
                        0 if (protect_r1 and i == 0) else 1,
                        first_idx[forms[i] or f"_UNK_{i}"],
                        -(sc_list[i] if sc_list[i] is not None else -1e9),
                        i,
                    ),
                )
            elif mode == "within_formula_blend":
                # Stock prior decay + alpha * within-formula z-score of MIST
                by_f = collections.defaultdict(list)
                for i in range(n):
                    if sc_list[i] is not None:
                        by_f[forms[i] or f"_UNK_{i}"].append(i)
                z_map = {}
                for f, idxs in by_f.items():
                    vals = np.array([sc_list[i] for i in idxs], dtype=np.float64)
                    if len(vals) >= 2 and np.std(vals) > 1e-8:
                        zs = (vals - np.mean(vals)) / np.std(vals)
                        for i, z in zip(idxs, zs):
                            z_map[i] = float(z)
                    else:
                        for i in idxs:
                            z_map[i] = 0.0
                first_idx = {}
                for i in range(n):
                    f = forms[i] or f"_UNK_{i}"
                    if f not in first_idx:
                        first_idx[f] = i
                # Rank prior inside formula group + alpha * z
                f_rank = {}
                f_cnt = collections.Counter()
                for i in range(n):
                    f = forms[i] or f"_UNK_{i}"
                    f_rank[i] = f_cnt[f]
                    f_cnt[f] += 1
                orders[pname][mid] = sorted(
                    range(n),
                    key=lambda i: (
                        0 if (protect_r1 and i == 0) else 1,
                        first_idx[forms[i] or f"_UNK_{i}"],
                        -(-math.log(f_rank[i] + 1.0) + alpha * z_map.get(i, 0.0)),
                        i,
                    ),
                )
    return orders


base_cases = eval_ranking_5panel(make_orders("stock"))
arms = {
    "raw_mist_global_real": summarize_cases(eval_ranking_5panel(make_orders("raw_mist_global", False)), base_cases),
    "raw_mist_global_wrong": summarize_cases(eval_ranking_5panel(make_orders("raw_mist_global", True)), base_cases),
    "within_formula_pure_real": summarize_cases(eval_ranking_5panel(make_orders("within_formula_pure", False, protect_r1=False)), base_cases),
    "within_formula_pure_wrong": summarize_cases(eval_ranking_5panel(make_orders("within_formula_pure", True, protect_r1=False)), base_cases),
    "within_formula_r1prot_real": summarize_cases(eval_ranking_5panel(make_orders("within_formula_pure", False, protect_r1=True)), base_cases),
}
for alpha in (0.25, 0.5, 1.0, 2.0):
    arms[f"within_blend_a{alpha}_real"] = summarize_cases(eval_ranking_5panel(make_orders("within_formula_blend", False, alpha=alpha, protect_r1=True)), base_cases)
    arms[f"within_blend_a{alpha}_wrong"] = summarize_cases(eval_ranking_5panel(make_orders("within_formula_blend", True, alpha=alpha, protect_r1=True)), base_cases)

# Real vs wrong separation on true structure (when in Top-25 and scored)
true_real, true_wrong = [], []
for pname in PANEL_ORDER:
    for mid, rec in mist_data[pname].items():
        t_dig, _ = truths[pname][mid]
        for i, s in enumerate(panel_stock[pname][mid][:25]):
            if official_digest(s) == t_dig:
                sr = rec["scores_real"][i]
                sw = rec["scores_wrong"][i]
                if sr is not None and sw is not None:
                    true_real.append(sr)
                    true_wrong.append(sw)
                break

report = {
    "status": "COMPLETE_A2_MIST_5PANEL",
    "model": "ahmedberatozer/casmi26-mist-msg-v1 (Zenodo 11580401 mist_fp.ckpt)",
    "device": "cpu (torch threads=4)",
    "inference_elapsed_s": round(inf_elapsed, 2),
    "avg_ms_per_query_pair": round(1000.0 * inf_elapsed / max(1, total_q_real), 1),
    "per_panel_stats": per_panel_stats,
    "true_struct_real_vs_wrong": {
        "n_paired": len(true_real),
        "real_mean": round(float(np.mean(true_real)), 5) if true_real else None,
        "wrong_mean": round(float(np.mean(true_wrong)), 5) if true_wrong else None,
        "mean_gap": round(float(np.mean(np.array(true_real) - np.array(true_wrong))), 5) if true_real else None,
        "frac_real_gt_wrong": round(float(np.mean(np.array(true_real) > np.array(true_wrong))), 4) if true_real else None,
    },
    "arms_vs_stock": arms,
    "per_query_scores": mist_data,
    "elapsed_s": round(time.time() - T0, 2),
}
out_p = OUT / "a2_mist_5panel.json"
out_b = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
out_p.write_bytes(out_b)
log("DONE a2_mist_5panel:", len(out_b), "bytes")
'''


def build(out_dir: Path, owner: str = "qingyu1232", slug: str = "enveda-075-phase6-a2-mist-5panel") -> dict:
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
            "ahmedberatozer/casmi26-mist-msg-v1/2",
            "aryanawasthiteykik/casmi26-e180-not-in-train/2",
        ],
        "kernel_sources": [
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
