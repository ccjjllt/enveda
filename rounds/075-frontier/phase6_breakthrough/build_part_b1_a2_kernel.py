"""Build Part B.1 (Deep-Pool Schema & Recall@K) & Part A.2 (Open Model Compliance & Inspection) CPU kernel."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"

RUNNER = r'''"""Part B.1 (Deep-Pool Schemas & Recall@K) + Part A.2 (MIST-v1 / JESTR / FRIGID Audit) on CPU."""
import collections
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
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


# 1. Install RDKit 2026.03.3 BEFORE any fork/torch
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

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()


def find_dir(substr: str) -> Path:
    hits = sorted(
        {p.resolve() for p in INPUT.rglob("*") if p.is_dir() and substr.lower() in p.name.lower()},
        key=lambda p: len(p.parts),
    )
    assert hits, f"Mount dir not found: {substr}"
    return hits[0]


def find_file(mount_substr: str, filename: str) -> Path:
    mdir = find_dir(mount_substr)
    hits = sorted(mdir.rglob(filename), key=lambda p: len(p.parts))
    assert hits, f"File {filename} not found in {mdir}"
    return hits[0]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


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


def _worker_digests(chunk: list[str]) -> list[tuple[str, str]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    out = []
    for s in chunk:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append((s, ""))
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
            out.append((s, hashlib.sha256(payload).hexdigest()))
        except Exception:
            out.append((s, ""))
    return out


def read_csv_rankings(path: Path) -> dict[str, list[str]]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {str(m): [x for x in s.split(";") if x] for m, s in zip(df.molecule_id, df.smiles)}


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


# =========================================================================
# PART B.1: Deep-Pool Schema Discovery & Recall@25/50/100/250/Full Study
# (Runs strictly BEFORE importing torch so ProcessPoolExecutor fork is safe)
# =========================================================================
log("=== PART B.1: Auditing all 5 panels + deep reservoirs + PubChem priors ===")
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

panel_queries = {}
panel_stock = {}
panel_dirs = {}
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
            dg = official_digest(r.smiles)
            if dg:
                matches.setdefault(p, set()).add(dg)
    truth = {}
    for mid, pins in obs.items():
        common = set.intersection(*(matches.get(p, set()) for p in pins))
        assert len(common) == 1, f"{pname} {mid}: {len(common)}"
        truth[mid] = next(iter(common))
    return truth


def bind_pluskal_truth():
    rows = json.loads(find_file("native-head-training-roster-labels", "native_head_training_labels.json").read_bytes())
    return {str(r["molecule_id"]): official_digest(r["truth_smiles"]) for r in rows if r.get("source") == "pluskal_ms2"}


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
                    matches.setdefault(p, set()).add(dg)
    truth = {}
    for mid, pins in obs.items():
        st_rank = stock_rank_map[mid]
        sets = [matches.get(p, set()) for p in pins if p in matches]
        dig = next(iter(set.intersection(*sets))) if sets and len(set.intersection(*sets)) == 1 else None
        if dig is None and st_rank > 0:
            dig = official_digest(panel_stock["riken80"][mid][st_rank - 1])
        truth[mid] = dig if dig is not None else f"UNMATCHED:{mid}"
    return truth


def bind_mb110_truth():
    df = pd.read_parquet(find_file("external-massbank-202611", "labels.parquet"), columns=["molecule_id", "truth_smiles"])
    return {str(r.molecule_id): official_digest(r.truth_smiles) for r in df.itertuples(index=False)}


truths = {
    "e180121": bind_e180_truth("e180121"),
    "e18096": bind_e180_truth("e18096"),
    "pluskal64": bind_pluskal_truth(),
    "riken80": bind_riken_truth(),
    "mb110": bind_mb110_truth(),
}
log("Bound all 471 truth digests")

archive_schemas = {}
recall_summary = {}
KS = (25, 50, 100, 250, 10000)

# Preload MB110 C34 reservoir + gather ALL SMILES across 5 panels + reservoir for 4-core RDKit digest cache
res_pq = find_file("mb110-c34-normalized-reservoir", "mb110_c34_normalized_reservoir.parquet")
res_seal_p = find_file("mb110-c34-normalized-reservoir", "mb110_c34_normalized_reservoir_seal.json")
res_df = pd.read_parquet(res_pq)
res_seal = json.loads(res_seal_p.read_bytes()) if res_seal_p.is_file() else {}
res_cols = list(res_df.columns)
res_rows = int(len(res_df))
log(f"Loaded mb110_c34_normalized_reservoir: rows={res_rows}, cols={res_cols}")

smi_col = "smiles" if "smiles" in res_df.columns else "normalized_smiles"
all_smis = set(res_df[smi_col].dropna().astype(str).tolist())

panel_chans = {}
for pname in PANEL_ORDER:
    pdir = panel_dirs[pname]
    if pname == "e180121":
        archive_schemas["e180121_files"] = sorted(str(p.relative_to(pdir)) for p in pdir.rglob("*") if p.is_file() and "__pycache__" not in str(p))
    e004 = json.loads((pdir / "e004_candidate_inputs.json").read_bytes())
    eng_lists = json.loads((pdir / "eng_lists.json").read_bytes()) if (pdir / "eng_lists.json").is_file() else {}
    four_lists = json.loads((pdir / "four_source_lists.json").read_bytes()) if (pdir / "four_source_lists.json").is_file() else {}
    vt_lists = json.loads((pdir / "vt_lists.json").read_bytes()) if (pdir / "vt_lists.json").is_file() else {}
    ev_df = pd.read_parquet(pdir / "frozen_candidate_evidence.parquet")
    if pname == "e180121":
        archive_schemas["e004_top_keys"] = {k: len(v) if isinstance(v, dict) else str(type(v)) for k, v in e004.items()}
        sm = sorted(panel_stock[pname])[0]
        archive_schemas["e004_sample_lens"] = {
            "fo": len(e004.get("fusion_overflow", {}).get(sm) or []),
            "e2": len((e004.get("engine2", {}).get(sm) or {}).get("smiles") or []),
            "mt": len(e004.get("base_tail", {}).get(sm) or []),
            "pc": len((e004.get("pubchem", {}).get(sm) or {}).get("pc") or []),
            "pf": len(e004.get("prefusion", {}).get(sm) or []),
        }
        archive_schemas["eng_lists_sample"] = {k: (len(v) if isinstance(v, (list, dict)) else str(type(v))) for k, v in list(eng_lists.items())[:5]} if isinstance(eng_lists, dict) else str(type(eng_lists))
        archive_schemas["four_source_sample"] = {k: (len(v) if isinstance(v, (list, dict)) else str(type(v))) for k, v in list(four_lists.items())[:5]} if isinstance(four_lists, dict) else str(type(four_lists))
        archive_schemas["frozen_evidence_cols"] = list(ev_df.columns)
        archive_schemas["frozen_evidence_rows"] = int(len(ev_df))

    mids = sorted(panel_stock[pname])
    chan_maps = {c: {} for c in ("fo", "e2", "mt", "pc", "pf", "rr_all", "stock_plus_e004", "stock_plus_all_archive")}
    for mid in mids:
        fo = [str(x) for x in (e004.get("fusion_overflow", {}).get(mid) or []) if x]
        e2 = [str(x) for x in ((e004.get("engine2", {}).get(mid) or {}).get("smiles") or []) if x]
        mt = [str(x) for x in (e004.get("base_tail", {}).get(mid) or []) if x]
        pc = [str(x) for x in ((e004.get("pubchem", {}).get(mid) or {}).get("pc") or []) if x]
        pf = [str(x) for x in (e004.get("prefusion", {}).get(mid) or []) if x]
        chan_maps["fo"][mid] = fo
        chan_maps["e2"][mid] = e2
        chan_maps["mt"][mid] = mt
        chan_maps["pc"][mid] = pc
        chan_maps["pf"][mid] = pf
        lists5 = [fo, e2, mt, pc, pf]
        rr = []
        mx = max((len(x) for x in lists5), default=0)
        for i in range(mx):
            for lst in lists5:
                if i < len(lst) and lst[i] != "CCO":
                    rr.append(lst[i])
        chan_maps["rr_all"][mid] = rr
        chan_maps["stock_plus_e004"][mid] = list(panel_stock[pname][mid][:25]) + rr
        vt_s = [str(x) for x in ((vt_lists.get(mid) or {}).get("smiles") or []) if x]
        ev_s = ev_df.loc[ev_df["molecule_id"].astype(str) == mid, "smiles"].astype(str).tolist()
        chan_maps["stock_plus_all_archive"][mid] = list(panel_stock[pname][mid][:25]) + vt_s + ev_s + rr
        all_smis.update(chan_maps["stock_plus_all_archive"][mid])
    panel_chans[pname] = chan_maps

smi_list = sorted(s for s in all_smis if isinstance(s, str) and s.strip())
log(f"Parallel 4-core RDKit digest computation for {len(smi_list)} unique SMILES across 5 panels + C34 reservoir...")
n_w = min(4, os.cpu_count() or 4)
chunk_sz = max(512, len(smi_list) // (n_w * 8) + 1)
chunks = [smi_list[i : i + chunk_sz] for i in range(0, len(smi_list), chunk_sz)]
smi_dig = {}
with ProcessPoolExecutor(max_workers=n_w) as pool:
    for res_chunk in pool.map(_worker_digests, chunks):
        for s, dg in res_chunk:
            if dg:
                smi_dig[s] = dg
log(f"Parallel digests finished: {len(smi_dig)} valid")


def eval_list_recall(cands_by_mid: dict[str, list[str]], truth_map: dict[str, str]):
    counts = {f"R@{k if k < 10000 else 'full'}": 0 for k in KS}
    lens = []
    for mid, t_dig in truth_map.items():
        smis = cands_by_mid.get(mid, [])
        seen = set()
        digs = []
        for s in smis:
            d = smi_dig.get(s)
            if d and d not in seen:
                seen.add(d)
                digs.append(d)
        lens.append(len(digs))
        for k in KS:
            lbl = f"R@{k if k < 10000 else 'full'}"
            if t_dig in digs[:k]:
                counts[lbl] += 1
    return {
        "n": len(truth_map),
        "len_min_med_max": [int(min(lens)), float(np.median(lens)), int(max(lens))] if lens else [],
        "hits": counts,
    }


for pname in PANEL_ORDER:
    cm = panel_chans[pname]
    recall_summary[pname] = {
        "stock": eval_list_recall(panel_stock[pname], truths[pname]),
        "e004_pc": eval_list_recall(cm["pc"], truths[pname]),
        "e004_e2": eval_list_recall(cm["e2"], truths[pname]),
        "e004_mt": eval_list_recall(cm["mt"], truths[pname]),
        "e004_fo": eval_list_recall(cm["fo"], truths[pname]),
        "e004_rr_all": eval_list_recall(cm["rr_all"], truths[pname]),
        "stock_plus_e004": eval_list_recall(cm["stock_plus_e004"], truths[pname]),
        "stock_plus_all_archive": eval_list_recall(cm["stock_plus_all_archive"], truths[pname]),
    }
    log(f"Recall@K {pname}: stock={recall_summary[pname]['stock']['hits']} | stock+e004={recall_summary[pname]['stock_plus_e004']['hits']} (len={recall_summary[pname]['stock_plus_e004']['len_min_med_max']})")

# Evaluate MB110 C34 reservoir sorted by native rank/score
mb_c34_by_mid = {}
mb_stock_plus_c34 = {}
res_df["molecule_id"] = res_df["molecule_id"].astype(str)
for mid, g in res_df.groupby("molecule_id", sort=False):
    if "c34_rank" in g.columns:
        g2 = g.sort_values("c34_rank", ascending=True)
    elif "rank" in g.columns:
        g2 = g.sort_values("rank", ascending=True)
    elif "score" in g.columns:
        g2 = g.sort_values("score", ascending=False)
    else:
        g2 = g
    smis = g2[smi_col].astype(str).tolist()
    mb_c34_by_mid[mid] = smis
    mb_stock_plus_c34[mid] = list(panel_stock["mb110"][mid][:25]) + smis
for mid in panel_stock["mb110"]:
    mb_stock_plus_c34.setdefault(mid, list(panel_stock["mb110"][mid][:25]))

recall_summary["mb110_c34_reservoir"] = {
    "cols": res_cols,
    "rows": res_rows,
    "sample_row": {k: (str(v)[:100] if not isinstance(v, (int, float, bool)) else v) for k, v in res_df.iloc[0].to_dict().items()},
    "c34_only_110": eval_list_recall(mb_c34_by_mid, truths["mb110"]),
    "stock_plus_c34_110": eval_list_recall(mb_stock_plus_c34, truths["mb110"]),
}
log("MB110 C34 reservoir Recall@K:", recall_summary["mb110_c34_reservoir"]["stock_plus_c34_110"])

# Inspect v4g & pubchem-popularity-prior schemas
v4g_dir = find_dir("attributed-v4g-reproduction-assets")
pop_dir = find_dir("pubchem-popularity-prior")
v4g_files = sorted(str(p.relative_to(v4g_dir)) for p in v4g_dir.rglob("*") if p.is_file())
pop_files = sorted(str(p.relative_to(pop_dir)) for p in pop_dir.rglob("*") if p.is_file())

pool_meta_hits = sorted(v4g_dir.rglob("pool_meta.parquet"))
pool_meta_info = {}
if pool_meta_hits:
    pmp = pool_meta_hits[0]
    pool_meta_info = {"path": str(pmp.relative_to(v4g_dir)), "rows": pq.ParquetFile(pmp).metadata.num_rows, "cols": pq.read_schema(pmp).names}

ann_hits = sorted([p for p in pop_dir.rglob("pubchemlite_annotations.parquet") if (p.parent / "pool_lsid.npy").is_file()])
ann_info = {}
if ann_hits:
    ap = ann_hits[0]
    ann_info = {"path": str(ap.relative_to(pop_dir)), "rows": pq.ParquetFile(ap).metadata.num_rows, "cols": pq.read_schema(ap).names}

tier_files = []
for rel in pop_files:
    if "tier" in rel.lower() or rel.endswith((".npy", ".parquet", ".json")):
        fp = pop_dir / rel
        if len(tier_files) < 80:
            tier_files.append((rel, fp.stat().st_size))

agg_471 = {}
for arm in ("stock", "e004_rr_all", "stock_plus_e004", "stock_plus_all_archive"):
    agg_hits = collections.Counter()
    for pname in PANEL_ORDER:
        agg_hits.update(recall_summary[pname][arm]["hits"])
    agg_471[arm] = dict(agg_hits)

# =========================================================================
# PART A.2: Open MassSpecGym Model Assets Compliance, Checksums & Adapter Inspection
# (Imported AFTER ProcessPoolExecutor closed!)
# =========================================================================
log("=== PART A.2: Auditing MIST-msg-v1, JESTR, FRIGID ===")
import torch

a2_audit = {}

# 1. ahmedberatozer/casmi26-mist-msg-v1
mist_dir = find_dir("casmi26-mist-msg-v1")
mist_files = sorted(str(p.relative_to(mist_dir)) for p in mist_dir.rglob("*") if p.is_file())
mist_texts = {}
for fn in (
    "INTEGRATION_MANIFEST.json",
    "WEIGHTS_LICENSE_AND_ATTRIBUTION.md",
    "provenance/ZENODO_RECORD_11580401.json",
    "provenance/GITHUB_COMMIT.json",
    "provenance/mist_checkpoint_inventory.json",
    "scorer/STATIC_REVIEW.md",
    "scorer/pinned_source_hashes.json",
    "scorer/mist_adapter.py",
    "scorer/mist_runner.py",
    "source/LICENSE.md",
    "source/requirements.txt",
):
    fp = mist_dir / fn
    if fp.is_file():
        mist_texts[fn] = fp.read_text(errors="replace")[:4000]

mist_nist_hits = []
for rel in mist_files:
    fp = mist_dir / rel
    if fp.suffix in (".py", ".md", ".txt", ".json", ".yaml", ".yml"):
        txt = fp.read_text(errors="replace")
        for i, line in enumerate(txt.splitlines(), 1):
            if "nist" in line.lower():
                mist_nist_hits.append(f"{rel}:{i}: {line[:160]}")

mist_ckpt_p = mist_dir / "weights/mist_fp.ckpt"
mist_ckpt_sha = sha256_file(mist_ckpt_p) if mist_ckpt_p.is_file() else None
mist_ckpt_meta = {}
if mist_ckpt_p.is_file():
    ck = torch.load(mist_ckpt_p, map_location="cpu", weights_only=False)
    mist_ckpt_meta = {
        "top_keys": list(ck.keys()) if isinstance(ck, dict) else str(type(ck)),
        "epoch": ck.get("epoch") if isinstance(ck, dict) else None,
        "global_step": ck.get("global_step") if isinstance(ck, dict) else None,
        "hyper_parameters": {k: str(v)[:200] for k, v in (ck.get("hyper_parameters") or {}).items()} if isinstance(ck, dict) and isinstance(ck.get("hyper_parameters"), dict) else None,
        "state_dict_len": len(ck.get("state_dict") or {}) if isinstance(ck, dict) else None,
        "state_dict_sample_keys": list((ck.get("state_dict") or {}).keys())[:15] if isinstance(ck, dict) else None,
    }
    del ck

a2_audit["mist_msg_v1"] = {
    "file_count": len(mist_files),
    "files": mist_files,
    "texts": mist_texts,
    "nist_mentions_in_repo": mist_nist_hits[:30],
    "ckpt_sha256": mist_ckpt_sha,
    "ckpt_meta": mist_ckpt_meta,
}
log("Audited casmi26-mist-msg-v1: sha=", mist_ckpt_sha)

# 2. danieludekwe/jestr-massspecgym-weights
jestr_dir = find_dir("jestr-massspecgym-weights")
jestr_info = {"files": {}, "texts": {}, "ckpt_meta": {}}
for p in sorted(jestr_dir.rglob("*")):
    if p.is_file():
        rel = str(p.relative_to(jestr_dir))
        if p.suffix in (".md", ".txt", "") and p.stat().st_size < 100_000:
            jestr_info["texts"][rel] = p.read_text(errors="replace")
        elif p.suffix in (".pt", ".pth", ".ckpt"):
            jestr_info["files"][rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            ck = torch.load(p, map_location="cpu", weights_only=False)
            if isinstance(ck, dict):
                if "state_dict" in ck or "model_state_dict" in ck:
                    sd = ck.get("state_dict") or ck.get("model_state_dict") or {}
                    jestr_info["ckpt_meta"][rel] = {"keys": list(ck.keys()), "n_tensors": len(sd), "sample": [(k, list(v.shape)) for k, v in list(sd.items())[:10]]}
                else:
                    jestr_info["ckpt_meta"][rel] = {"raw_state_dict_len": len(ck), "sample": [(k, list(v.shape) if hasattr(v, "shape") else str(type(v))) for k, v in list(ck.items())[:12]]}
            del ck
a2_audit["jestr_massspecgym_weights"] = jestr_info
log("Audited jestr-massspecgym-weights:", jestr_info["files"])

# 3. asifmuddin/frigid-checkpoints-casmi2026
frigid_dir = find_dir("frigid-checkpoints-casmi2026")
frigid_info = {"files": {}, "ckpt_meta": {}}
for p in sorted(frigid_dir.rglob("*")):
    if p.is_file():
        rel = str(p.relative_to(frigid_dir))
        sz = p.stat().st_size
        sh = sha256_file(p)
        frigid_info["files"][rel] = {"bytes": sz, "sha256": sh}
        if sz < 500_000_000:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            if isinstance(ck, dict):
                hp = ck.get("hyper_parameters")
                frigid_info["ckpt_meta"][rel] = {
                    "top_keys": list(ck.keys()),
                    "epoch": ck.get("epoch"),
                    "global_step": ck.get("global_step"),
                    "hyper_parameters": {k: str(v)[:200] for k, v in hp.items()} if isinstance(hp, dict) else str(hp)[:400],
                    "state_dict_len": len(ck.get("state_dict") or {}),
                    "has_nist_str": "nist" in json.dumps({k: str(v) for k, v in ck.items() if k != "state_dict"}, default=str).lower(),
                }
            del ck
        else:
            try:
                with zipfile.ZipFile(p, "r") as zf:
                    names = zf.namelist()
                    frigid_info["ckpt_meta"][rel] = {"zip_entries_count": len(names), "zip_sample": names[:15]}
            except Exception as ze:
                frigid_info["ckpt_meta"][rel] = {"zip_inspect_err": str(ze)}
a2_audit["frigid_checkpoints_casmi2026"] = frigid_info
log("Audited frigid-checkpoints-casmi2026:", frigid_info["files"])

report = {
    "status": "COMPLETE_PART_B1_AND_A2_AUDIT",
    "rdkit_version": rdBase.rdkitVersion,
    "part_a2_models": a2_audit,
    "part_b1_deep_pools": {
        "archive_schemas": archive_schemas,
        "recall_by_panel": recall_summary,
        "recall_total_471": agg_471,
        "v4g_assets": {"files_count": len(v4g_files), "files_sample": v4g_files[:60], "pool_meta": pool_meta_info},
        "pubchem_prior": {"files_count": len(pop_files), "tier_and_data_files": tier_files, "pubchemlite_annotations": ann_info},
    },
    "elapsed_s": round(time.time() - T0, 2),
}
out_p = OUT / "part_b1_a2_audit.json"
out_b = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
out_p.write_bytes(out_b)
log("DONE part_b1_a2_audit:", len(out_b), "bytes, sha256=", hashlib.sha256(out_b).hexdigest())
'''


def build(out_dir: Path, owner: str = "qingyu1232", slug: str = "enveda-075-phase6-deep-schema-models") -> dict:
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
            "danieludekwe/jestr-massspecgym-weights/1",
            "asifmuddin/frigid-checkpoints-casmi2026/2",
            "aryanawasthiteykik/casmi26-e180-not-in-train/2",
            "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9",
            "dmitriigluzdov/casmi26-pubchem-popularity-prior/13",
        ],
        "kernel_sources": [
            "zhuating/enveda-075-e180121-v80-source-held/1",
            "ccjjllt/enveda-075-e18096-v80-source-held/1",
            "qingyu1232/enveda-075-pluskal-v80-source-held/1",
            "jiyujia/enveda-075-riken-pc-guard-v80-archive/1",
            "ccjjllt/enveda-075-0511-mb110-native-top5/1",
            "qingyu1232/enveda-075-mb110-c34-normalized-reservoir/1",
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
    p.add_argument("--owner", default="qingyu1232")
    p.add_argument("--slug", default="enveda-075-phase6-deep-schema-models")
    a = p.parse_args()
    print(json.dumps(build(a.out, owner=a.owner, slug=a.slug), indent=2))
