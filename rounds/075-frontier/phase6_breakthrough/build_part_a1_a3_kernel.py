"""Build and optionally run Part A.1 (casmi-open-msms-spectra) & Part A.3 (COCONUT/LOTUS/ChEBI-LMSD) CPU audit kernel."""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALOG_GEN = Path("/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/analog_frontier/analog_gen.py")
ANALOG_CORE = Path("/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/analog_frontier/analog_core_v2.py")
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"

RUNNER = r'''"""Part A.1 + A.3 Kaggle 4-Core CPU Audit: casmi-open-msms-spectra & Candidate Catalogs."""
import base64
import collections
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

import numba
import numpy as np
import pandas as pd
import pyarrow.compute as _pc
import pyarrow.parquet as pq

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
TMP = Path("/tmp/part_a1_a3")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# 1. Install RDKit 2026.03.3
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
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()

# Materialize analog_gen.py & analog_core_v2.py helpers for exact modcos / deltas
MOD_DIR = TMP / "mods"
MOD_DIR.mkdir(parents=True, exist_ok=True)
for fn, zb in EMBEDDED_MODS.items():
    (MOD_DIR / fn).write_bytes(zlib.decompress(base64.b64decode(zb)))
sys.path.insert(0, str(MOD_DIR))
import analog_core_v2 as ac2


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
                    adduct=str(scan.get("adduct") or ""),
                    ionization_mode=str(scan.get("mode") or ""),
                    instrument_type=str(scan.get("instrument") or ""),
                    precursor_mz=float(scan["prec"]),
                )
            )
    return pd.DataFrame(rows)


from functools import lru_cache


@lru_cache(maxsize=200000)
def official_info(smiles: str):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    raw_ik14 = Chem.MolToInchiKey(mol)[:14]
    fm = CalcMolFormula(mol)
    mw = float(ExactMolWt(mol))
    m2 = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m2)
    can = _TAUT.Canonicalize(m2)
    canon_ik14 = Chem.MolToInchiKey(can)[:14]
    heavy = {}
    for a in can.GetAtoms():
        sym = a.GetSymbol()
        if sym != "H":
            heavy[sym] = heavy.get(sym, 0) + 1
    payload = json.dumps([canon_ik14, sorted(heavy.items())], separators=(",", ":")).encode()
    dig = hashlib.sha256(payload).hexdigest()
    return dict(raw_ik14=raw_ik14, canon_ik14=canon_ik14, digest=dig, formula=fm, exact_mass=mw, smiles=str(smiles))


def peak_signature(precursor, mzs, intensities):
    m = np.asarray(mzs, dtype="<f8")
    it = np.asarray(intensities, dtype="<f8")
    if not math.isfinite(float(precursor)) or float(precursor) <= 0 or m.ndim != 1 or m.shape != it.shape or len(m) < 3:
        return None
    h = hashlib.sha256(np.asarray(float(precursor), dtype="<f8").tobytes())
    h.update(m.tobytes())
    h.update(it.tobytes())
    return h.hexdigest()


# 2. Load 5 panels + truth bindings + slates from 5panel blind bridge
PANEL_SPECS = {
    "e180121": "e180121-v80-source-held",
    "e18096": "e18096-v80-source-held",
    "pluskal64": "pluskal-v80-source-held",
    "riken80": "riken-pc-guard-v80-archive",
    "mb110": "0511-mb110-native-top5",
}
PANEL_ORDER = ("e180121", "e18096", "pluskal64", "riken80", "mb110")

seal_path = find_file("5panel-postpipe-blind", "five_panel_blind_seal.json")
seal = json.loads(seal_path.read_bytes())
feat_gz = seal_path.with_name(seal["features_file"])
with gzip.open(feat_gz, "rb") as f:
    blind_panels = json.loads(f.read().decode("utf-8"))["panels"]
log(f"Loaded blind slates: total_cases={seal['total_cases']}")

comp_dir = find_dir("enveda-CASMI26-molecule-id-mass-spectra")
train_pq = comp_dir / "train.parquet"
compact_e180 = find_file("casmi26-e180-not-in-train", "e180_not_in_train.parquet")

panel_queries = {}
panel_stock = {}
panel_e004 = {}
for pname in PANEL_ORDER:
    pdir = find_dir(PANEL_SPECS[pname])
    panel_stock[pname] = read_csv_rankings(pdir / "koushik_stock.csv")
    panel_e004[pname] = json.loads((pdir / "e004_candidate_inputs.json").read_bytes())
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
            info = official_info(r.smiles)
            if info:
                matches.setdefault(p, {})[info["digest"]] = info
    truth = {}
    for mid, pins in obs.items():
        common = set.intersection(*(set(matches.get(p, {}).keys()) for p in pins))
        assert len(common) == 1, f"{pname} {mid}: common={len(common)}"
        dig = next(iter(common))
        truth[mid] = matches[pins[0]][dig]
    return truth


def bind_pluskal_truth():
    rows = json.loads(find_file("native-head-training-roster-labels", "native_head_training_labels.json").read_bytes())
    truth = {}
    for r in rows:
        if r.get("source") == "pluskal_ms2":
            truth[str(r["molecule_id"])] = official_info(r["truth_smiles"])
    assert len(truth) == 64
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
                info = official_info(smi)
                if info:
                    matches.setdefault(p, {})[info["digest"]] = info
    truth = {}
    for mid, pins in obs.items():
        st_rank = stock_rank_map[mid]
        sets = [set(matches.get(p, {}).keys()) for p in pins if p in matches]
        dig = None
        if sets:
            common = set.intersection(*sets)
            if len(common) == 1:
                dig = next(iter(common))
                info = matches[[p for p in pins if dig in matches.get(p, {})][0]][dig]
                truth[mid] = info
                continue
        if st_rank > 0:
            st_digs = []
            for s in panel_stock["riken80"][mid][:25]:
                inf = official_info(s)
                st_digs.append(inf["digest"] if inf else "")
            if dig is not None:
                assert st_digs[st_rank - 1] == dig, f"RIKEN80 parity fail {mid}"
                truth[mid] = matches[[p for p in pins if dig in matches.get(p, {})][0]][dig]
            else:
                truth[mid] = official_info(panel_stock["riken80"][mid][st_rank - 1])
        else:
            if dig is not None:
                truth[mid] = matches[[p for p in pins if dig in matches.get(p, {})][0]][dig]
            else:
                truth[mid] = dict(raw_ik14="", canon_ik14="", digest=f"UNMATCHED:{mid}", formula="", exact_mass=float("nan"))
    return truth


def bind_mb110_truth():
    df = pd.read_parquet(find_file("external-massbank-202611", "labels.parquet"), columns=["molecule_id", "truth_smiles"])
    return {str(r.molecule_id): official_info(r.truth_smiles) for r in df.itertuples(index=False)}


truths = {
    "e180121": bind_e180_truth("e180121"),
    "e18096": bind_e180_truth("e18096"),
    "pluskal64": bind_pluskal_truth(),
    "riken80": bind_riken_truth(),
    "mb110": bind_mb110_truth(),
}
log("Bound all 471 truth structures")

# Check vtchk_exp355 and stock hits/misses across all 471 cases
vtchk_exp355_miss = {}
stock_miss = {}
for pname in PANEL_ORDER:
    vt_m, st_m = [], []
    for mid in sorted(panel_stock[pname]):
        t_dig = truths[pname][mid]["digest"]
        if t_dig not in blind_panels[pname][mid]["slates"]["vtchk_exp355"][:25]:
            vt_m.append(mid)
        st_digs = []
        for s in panel_stock[pname][mid][:25]:
            inf = official_info(s)
            if inf:
                st_digs.append(inf["digest"])
        if t_dig not in st_digs:
            st_m.append(mid)
    vtchk_exp355_miss[pname] = vt_m
    stock_miss[pname] = st_m
log("Top-25 misses vtchk_exp355:", {k: len(v) for k, v in vtchk_exp355_miss.items()}, "total=", sum(len(v) for v in vtchk_exp355_miss.values()))
log("Top-25 misses stock:", {k: len(v) for k, v in stock_miss.items()}, "total=", sum(len(v) for v in stock_miss.values()))

# Precompute query scans + neutral masses + all e004 SMILES canonical ik14 for Part A.3 comparison
panel_qspecs = {p: {} for p in PANEL_ORDER}
panel_qmeta = {p: {} for p in PANEL_ORDER}
for pname in PANEL_ORDER:
    for mid, g in panel_queries[pname].groupby("molecule_id", sort=False):
        scans = []
        precs = []
        adds = []
        for r in g.itertuples(index=False):
            ad = ac2.normalize_adduct(r.adduct) or str(r.adduct)
            m, it = ac2.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            if len(m) >= 3:
                scans.append((ad, float(r.precursor_mz), m, it))
                precs.append(float(r.precursor_mz))
                adds.append(ad)
        panel_qspecs[pname][mid] = scans
        # Estimate neutral mass from first valid adduct
        nm = None
        for ad, pr in zip(adds, precs):
            if ad in ac2.ADDUCT_MASS:
                nm = pr - ac2.ADDUCT_MASS[ad]
                break
        panel_qmeta[pname][mid] = {"neutral_mass": nm, "adducts": sorted(set(adds)), "precs": precs}

# =========================================================================
# PART A.3: Candidate Structure Catalogs (COCONUT, LOTUS, ChEBI+LMSD)
# =========================================================================
log("=== PART A.3: Auditing COCONUT, LOTUS, ChEBI+LMSD ===")
coco_dir = find_dir("casmi-coconut-candidates")
lotus_dir = find_dir("casmi26-lotus-candidates")
chebi_dir = find_dir("casmi-chebi-lmsd-structures")

coco_df = pd.read_parquet(coco_dir / "coconut_structures.parquet")
lotus_df = pd.read_parquet(lotus_dir / "candidates_lotus.parquet")
chebi_df = pd.read_parquet(chebi_dir / "bio_structures.parquet")
chebi_stats = json.loads((chebi_dir / "stats.json").read_text()) if (chebi_dir / "stats.json").is_file() else {}
coco_txt = (coco_dir / "006_coconut_public_export.txt").read_text()[:1500] if (coco_dir / "006_coconut_public_export.txt").is_file() else ""
lotus_readme = (lotus_dir / "README.md").read_text()[:1500] if (lotus_dir / "README.md").is_file() else ""
chebi_attr = (chebi_dir / "ATTRIBUTION.md").read_text()[:1500] if (chebi_dir / "ATTRIBUTION.md").is_file() else ""

# Gather e004 union ik14s and train ik14s to check NOVELTY beyond what e004/train already have
e004_smis = set()
for pname in PANEL_ORDER:
    e004 = panel_e004[pname]
    for sec in ("fusion_overflow", "base_tail", "prefusion"):
        for v in (e004.get(sec) or {}).values():
            if isinstance(v, list):
                e004_smis.update(str(x) for x in v)
    for v in (e004.get("engine2") or {}).values():
        if isinstance(v, dict):
            e004_smis.update(str(x) for x in (v.get("smiles") or []))
    for v in (e004.get("pubchem") or {}).values():
        if isinstance(v, dict):
            e004_smis.update(str(x) for x in (v.get("pc") or []))
log(f"Collected {len(e004_smis)} unique e004 SMILES across 5 panels; canonicalizing...")

# Also get truth raw_ik14 and canon_ik14 sets
all_truth_raw = {t["raw_ik14"] for p in PANEL_ORDER for t in truths[p].values() if t["raw_ik14"]}
all_truth_canon = {t["canon_ik14"] for p in PANEL_ORDER for t in truths[p].values() if t["canon_ik14"]}

# Pre-filter catalog tables to rows matching truth raw/canon ik14 OR within 20 ppm neutral mass of any query
q_masses = np.array([panel_qmeta[p][m]["neutral_mass"] for p in PANEL_ORDER for m in panel_qmeta[p] if panel_qmeta[p][m]["neutral_mass"] is not None], dtype=np.float64)

def catalog_hits(df: pd.DataFrame, key_col: str, mass_col: str, smi_col: str):
    keys = df[key_col].astype(str)
    masses = pd.to_numeric(df[mass_col], errors="coerce").to_numpy(dtype=np.float64)
    # exact key hit
    key_hit_mask = keys.isin(all_truth_raw | all_truth_canon).to_numpy()
    # mass window hit (20 ppm of any query mass)
    mass_mask = np.zeros(len(df), dtype=bool)
    valid_m = np.isfinite(masses)
    for qm in q_masses:
        tol = max(0.005, qm * 20e-6)
        mass_mask |= valid_m & (np.abs(masses - qm) <= tol)
    sub = df.loc[key_hit_mask | mass_mask, [key_col, smi_col, mass_col]].copy()
    raw_map = {}   # raw_ik14 -> set of (smi, mass)
    canon_map = {} # canon_ik14 -> set of (smi, mass)
    for r in sub.itertuples(index=False):
        k_orig = str(r[0])[:14]
        smi = str(r[1])
        mw = float(r[2]) if np.isfinite(r[2]) else None
        raw_map.setdefault(k_orig, []).append((smi, mw))
        inf = official_info(smi)
        if inf:
            raw_map.setdefault(inf["raw_ik14"], []).append((smi, inf["exact_mass"]))
            canon_map.setdefault(inf["canon_ik14"], []).append((smi, inf["exact_mass"]))
    return raw_map, canon_map

coco_raw, coco_canon = catalog_hits(coco_df, "key", "exact_mass", "smiles")
lotus_raw, lotus_canon = catalog_hits(lotus_df, "inchikey14", "monoisotopic_mass", "smiles")
chebi_raw, chebi_canon = catalog_hits(chebi_df, "inchikey14", "monoisotopic_mass", "smiles")

# Check E18057 (non-[M+H]+ rows in casmi26-e180-not-in-train) coverage in catalogs too
cdf_e180 = pd.read_parquet(compact_e180, columns=["ik14", "smiles", "adduct"])
e180_non_mh = cdf_e180[cdf_e180["adduct"] != "[M+H]+"].drop_duplicates("ik14")
e180_non_mh_keys = set(e180_non_mh["ik14"].astype(str).str[:14])
coco_all_keys = set(coco_df["key"].astype(str).str[:14])
lotus_all_keys = set(lotus_df["inchikey14"].astype(str).str[:14])
chebi_all_keys = set(chebi_df["inchikey14"].astype(str).str[:14])

# Also check if missed Top-25 truth SMILES appear in e004 channels of that molecule
e004_by_mol_digs = {p: {} for p in PANEL_ORDER}
for pname in PANEL_ORDER:
    e004 = panel_e004[pname]
    for mid in panel_stock[pname]:
        smis = set()
        for sec in ("fusion_overflow", "base_tail", "prefusion"):
            smis.update(str(x) for x in (e004.get(sec) or {}).get(mid, []) or [])
        smis.update(str(x) for x in ((e004.get("engine2") or {}).get(mid) or {}).get("smiles", []) or [])
        smis.update(str(x) for x in ((e004.get("pubchem") or {}).get(mid) or {}).get("pc", []) or [])
        digs = set()
        for s in smis:
            inf = official_info(s)
            if inf:
                digs.add(inf["digest"])
        e004_by_mol_digs[pname][mid] = digs

cat_summary = {
    "meta": {
        "coconut": {"rows": int(len(coco_df)), "unique_keys": int(coco_df["key"].nunique()), "cols": list(coco_df.columns), "notes_head": coco_txt[:400]},
        "lotus": {"rows": int(len(lotus_df)), "unique_keys": int(lotus_df["inchikey14"].nunique()), "cols": list(lotus_df.columns), "notes_head": lotus_readme[:400]},
        "chebi_lmsd": {"rows": int(len(chebi_df)), "unique_keys": int(chebi_df["inchikey14"].nunique()), "cols": list(chebi_df.columns), "stats": chebi_stats, "notes_head": chebi_attr[:400]},
        "union_unique_raw_keys": len(coco_all_keys | lotus_all_keys | chebi_all_keys),
        "e180_non_mh_unique_ik14": len(e180_non_mh_keys),
        "e180_non_mh_in_union": int(len(e180_non_mh_keys & (coco_all_keys | lotus_all_keys | chebi_all_keys))),
    },
    "per_panel": {},
    "totals_471": {},
}

tot_counts = collections.Counter()
for pname in PANEL_ORDER:
    pc = collections.Counter()
    for mid in sorted(panel_stock[pname]):
        t = truths[pname][mid]
        c_ik = t["canon_ik14"]
        r_ik = t["raw_ik14"]
        nm = panel_qmeta[pname][mid]["neutral_mass"]
        is_vt_miss = mid in vtchk_exp355_miss[pname]
        is_st_miss = mid in stock_miss[pname]
        in_e004 = t["digest"] in e004_by_mol_digs[pname][mid]
        if not c_ik:
            pc["unmatched_truth"] += 1
            continue

        def _hit(rmap, cmap):
            hits = cmap.get(c_ik, []) or rmap.get(r_ik, [])
            if not hits:
                return False, False
            if nm is None:
                return True, False
            tol = max(0.005, nm * 10e-6)
            within10 = any((m is not None and abs(m - nm) <= tol) for _, m in hits)
            return True, within10

        hc, wc10 = _hit(coco_raw, coco_canon)
        hl, wl10 = _hit(lotus_raw, lotus_canon)
        hb, wb10 = _hit(chebi_raw, chebi_canon)
        hu = hc or hl or hb
        wu10 = wc10 or wl10 or wb10

        pc["total"] += 1
        pc["all_coco"] += int(hc)
        pc["all_lotus"] += int(hl)
        pc["all_chebi_lmsd"] += int(hb)
        pc["all_union"] += int(hu)
        pc["all_union_10ppm"] += int(wu10)
        if is_st_miss:
            pc["stock_miss"] += 1
            pc["stock_miss_union"] += int(hu)
            pc["stock_miss_union_10ppm"] += int(wu10)
        if is_vt_miss:
            pc["vtchk_exp355_miss"] += 1
            pc["vt_miss_coco"] += int(hc)
            pc["vt_miss_lotus"] += int(hl)
            pc["vt_miss_chebi_lmsd"] += int(hb)
            pc["vt_miss_union"] += int(hu)
            pc["vt_miss_union_10ppm"] += int(wu10)
            pc["vt_miss_in_e004"] += int(in_e004)
            pc["vt_miss_in_cat_NOT_in_e004"] += int(hu and not in_e004)
            pc["vt_miss_in_cat10ppm_NOT_in_e004"] += int(wu10 and not in_e004)
    cat_summary["per_panel"][pname] = dict(pc)
    for k, v in pc.items():
        tot_counts[k] += v
cat_summary["totals_471"] = dict(tot_counts)
log("Part A.3 catalog coverage done:", json.dumps(cat_summary["totals_471"]))

# =========================================================================
# PART A.1: sergiomalv/casmi-open-msms-spectra Compliance & Signal Coverage
# =========================================================================
log("=== PART A.1: Auditing sergiomalv/casmi-open-msms-spectra ===")
open_dir = find_dir("casmi-open-msms-spectra")
open_summary = json.loads((open_dir / "public_summary.json").read_text()) if (open_dir / "public_summary.json").is_file() else {}
open_df = pd.read_parquet(open_dir / "public_spectra.parquet")
log(f"Loaded casmi-open-msms-spectra: rows={len(open_df)}, cols={list(open_df.columns)}")

# Explicit NIST / CASMI / competition contamination check
nist_hits = {}
for col in ("source", "library", "licence", "accession", "instrument_type"):
    if col in open_df.columns:
        s = open_df[col].fillna("").astype(str).str.lower()
        m_nist = s.str.contains("nist", na=False)
        m_casmi = s.str.contains("casmi", na=False)
        nist_hits[col] = {"nist_count": int(m_nist.sum()), "casmi_count": int(m_casmi.sum())}
        if m_nist.sum() > 0:
            nist_hits[col]["nist_examples"] = open_df.loc[m_nist, col].head(5).tolist()

open_meta_audit = {
    "public_summary": open_summary,
    "rows": int(len(open_df)),
    "unique_raw_ik14": int(open_df["inchikey14"].nunique()),
    "unique_canon_ik14": int(open_df["canon_ik14"].nunique()) if "canon_ik14" in open_df.columns else None,
    "source_counts": open_df["source"].value_counts().to_dict(),
    "licence_counts": open_df["licence"].value_counts().to_dict(),
    "adduct_counts": open_df["adduct"].value_counts().to_dict(),
    "top30_libraries": open_df["library"].value_counts().head(30).to_dict(),
    "nist_casmi_scan": nist_hits,
}

# Verify canon_ik14 parity on a sample of 500 rows with RDKit 2026.03.3
sample_ok = 0
sample_n = 0
for smi, cik in zip(open_df["smiles"].iloc[::800].tolist(), open_df["canon_ik14"].iloc[::800].tolist()):
    inf = official_info(smi)
    if inf:
        sample_n += 1
        if inf["canon_ik14"] == str(cik)[:14]:
            sample_ok += 1
open_meta_audit["canon_ik14_rdkit2026_parity"] = f"{sample_ok}/{sample_n}"
log("NIST scan & canon parity:", open_meta_audit["nist_casmi_scan"], open_meta_audit["canon_ik14_rdkit2026_parity"])

# Build exact baseline 3-source structure sets (train + massbankharmonized + extlib-gnps-full)
log("Reading train.parquet, massbankharmonized, extlib-gnps-full ik14s...")
pf_tr = pq.ParquetFile(train_pq)
train_ik14_all = set()
train_ik14_no_e180 = set()
train_ik14_no_riken = set()
for b in pf_tr.iter_batches(batch_size=131072, columns=["ingest_lib", "inchikey14"]):
    libs = b.column("ingest_lib").to_pylist()
    iks = b.column("inchikey14").to_pylist()
    for lb, ik in zip(libs, iks):
        if ik:
            train_ik14_all.add(ik)
            if lb != "enveda-180":
                train_ik14_no_e180.add(ik)
            if lb != "riken":
                train_ik14_no_riken.add(ik)

mb_pq = find_file("massbankharmonized", "spectra.parquet")
mb_df = pd.read_parquet(mb_pq, columns=["source", "smiles", "precursor_mz", "adduct", "ms_type", "instrument_type", "is_casmi_subset", "mzs", "intensities"])
is_ms2 = mb_df["ms_type"].fillna("").astype(str).str.upper() == "MS2"
is_casmi = mb_df["is_casmi_subset"].fillna(False).astype(bool)
is_nist = mb_df["source"].fillna("").astype(str).str.lower().str.contains("nist", na=False)
ins_low = mb_df["instrument_type"].fillna("").astype(str).str.lower()
is_gc = ins_low.apply(lambda s: any(bad in s for bad in ac2._MB_DROP_INSTR_SUBSTRS))
prec_ok = pd.to_numeric(mb_df["precursor_mz"], errors="coerce").notna()
mb_clean = mb_df.loc[is_ms2 & (~is_casmi) & (~is_nist) & (~is_gc) & prec_ok & mb_df["smiles"].notna()].copy()

# Compute unique raw_ik14 & canon_ik14 for mb_clean (unique smiles only!)
mb_smi_map = {}
for smi in set(mb_clean["smiles"].astype(str).tolist()):
    inf = official_info(smi)
    if inf:
        mb_smi_map[smi] = (inf["raw_ik14"], inf["canon_ik14"])
mb_raw_iks = {v[0] for v in mb_smi_map.values()}
mb_canon_iks = {v[1] for v in mb_smi_map.values()}

gnps_meta_p = find_file("extlib-gnps-full", "ext_meta.parquet")
gnps_df = pd.read_parquet(gnps_meta_p)
src_low = gnps_df["source_library"].fillna("").astype(str).str.lower()
lic_low = gnps_df["licence"].fillna("").astype(str).str.lower() if "licence" in gnps_df.columns else pd.Series("", index=gnps_df.index)
g_keep = (~src_low.str.contains("nist", na=False)) & (~lic_low.str.contains("nist", na=False)) & (~src_low.str.contains("casmi", na=False)) & gnps_df["normalized_smiles"].notna()
gnps_clean = gnps_df.loc[g_keep].copy()
gnps_raw_iks = set(gnps_clean["inchikey14"].dropna().astype(str).str[:14].tolist())
# Note gnps normalized_smiles already standardized; check sample or compute canon_ik14 on unique smiles
gnps_unique_smis = set(gnps_clean["normalized_smiles"].astype(str).tolist())
gnps_canon_iks = set()
for smi in gnps_unique_smis:
    m = Chem.MolFromSmiles(smi)
    if m is not None:
        gnps_canon_iks.add(Chem.MolToInchiKey(m)[:14])

base_3src_raw = train_ik14_all | mb_raw_iks | gnps_raw_iks
base_3src_canon_approx = train_ik14_all | mb_canon_iks | gnps_canon_iks

open_raw_iks = set(open_df["inchikey14"].astype(str).str[:14].tolist())
open_canon_iks = set(open_df["canon_ik14"].astype(str).str[:14].tolist())
new_raw_iks = open_raw_iks - base_3src_raw
new_canon_iks = open_canon_iks - base_3src_canon_approx

new_by_source = {}
for src_val, grp in open_df.groupby("source"):
    s_raw = set(grp["inchikey14"].astype(str).str[:14])
    s_can = set(grp["canon_ik14"].astype(str).str[:14])
    new_by_source[str(src_val)] = {
        "rows": int(len(grp)),
        "unique_raw_ik14": len(s_raw),
        "unique_canon_ik14": len(s_can),
        "new_raw_beyond_3src": len(s_raw - base_3src_raw),
        "new_canon_beyond_3src": len(s_can - base_3src_canon_approx),
    }

open_meta_audit["overlap_with_3src"] = {
    "train_raw_ik14": len(train_ik14_all),
    "massbank_clean_raw_ik14": len(mb_raw_iks),
    "massbank_clean_canon_ik14": len(mb_canon_iks),
    "gnps_clean_raw_ik14": len(gnps_raw_iks),
    "base_3src_union_raw_ik14": len(base_3src_raw),
    "open_msms_raw_ik14": len(open_raw_iks),
    "open_msms_canon_ik14": len(open_canon_iks),
    "new_raw_ik14_beyond_3src": len(new_raw_iks),
    "new_canon_ik14_beyond_3src": len(new_canon_iks),
    "new_rows_with_new_raw_ik14": int(open_df["inchikey14"].astype(str).str[:14].isin(new_raw_iks).sum()),
    "by_source": new_by_source,
}
log("Open MS/MS overlap summary:", json.dumps(open_meta_audit["overlap_with_3src"]))

# Now build full 3-source Library using exact analog_core_v2.library_from_parquet (takes ~40-60s)
# AND build open-msms-only Library (plus combined!) to evaluate Class-1 & Class-3 coverage cleanly!
log("Building baseline 3-source Library (analog_core_v2)...")
lib_base_no_e180 = ac2.library_from_parquet(str(train_pq), skip_libs=("enveda-180",), include_ext=True, input_root=str(INPUT))
log(f"Built lib_base_no_e180: stats={lib_base_no_e180.source_stats}")

# Build open-msms Library (both ALL and no-MassBank for MB110 zero-leakage!)
def build_open_lib(df_sub: pd.DataFrame) -> ac2.Library:
    sidx, aidx = {}, {}
    smiles, masses_l, prec, struct, add, mzl, itl = [], [], [], [], [], [], []
    offs = [0]
    for r in df_sub.itertuples(index=False):
        ad = ac2.normalize_adduct(r.adduct)
        if ad is None or ad not in ac2.ADDUCT_MASS:
            continue
        m, it = ac2.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
        if len(m) < 3:
            continue
        ik = str(r.canon_ik14)[:14] if getattr(r, "canon_ik14", None) else str(r.inchikey14)[:14]
        s = sidx.get(ik)
        if s is None:
            s = sidx[ik] = len(sidx)
            smiles.append(str(r.smiles))
            masses_l.append(float(r.exact_mass))
        a = aidx.setdefault(ad, len(aidx))
        prec.append(float(r.precursor_mz))
        struct.append(s)
        add.append(a)
        mzl.append(m)
        itl.append(it)
        offs.append(offs[-1] + len(m))
    structs_df = pd.DataFrame({"ik14": list(sidx), "smiles": smiles, "mass": masses_l})
    return ac2.Library(
        np.array(prec, dtype=np.float64),
        np.array(struct, dtype=np.int32),
        np.array(add, dtype=np.int16),
        np.array(offs, dtype=np.int64),
        np.concatenate(mzl),
        np.concatenate(itl),
        structs_df,
        aidx,
        source_stats={"total_specs": len(prec), "total_structs": len(sidx)},
    )

lib_open_all = build_open_lib(open_df)
lib_open_nomb = build_open_lib(open_df[open_df["source"] != "MassBank"])
log(f"Built lib_open_all={lib_open_all.source_stats}, lib_open_nomb={lib_open_nomb.source_stats}")

# Map lib_base structs to canon_ik14 as well for exact canon_ik14 exclusions/truth checks
base_ik_to_canon = {}
for smi, ik in zip(lib_base_no_e180.structs["smiles"].tolist(), lib_base_no_e180.structs["ik14"].tolist()):
    m = Chem.MolFromSmiles(smi)
    if m is not None:
        Chem.RemoveStereochemistry(m)
        can = _TAUT.Canonicalize(m)
        base_ik_to_canon[ik] = Chem.MolToInchiKey(can)[:14]
    else:
        base_ik_to_canon[ik] = ik

base_canon_to_sids = collections.defaultdict(set)
for idx_s, ik in enumerate(lib_base_no_e180.structs["ik14"].tolist()):
    base_canon_to_sids[ik].add(idx_s)
    base_canon_to_sids[base_ik_to_canon.get(ik, ik)].add(idx_s)

open_all_ik_to_sid = {ik: i for i, ik in enumerate(lib_open_all.structs["ik14"].tolist())}
open_nomb_ik_to_sid = {ik: i for i, ik in enumerate(lib_open_nomb.structs["ik14"].tolist())}
open_ik_sources = open_df.groupby("canon_ik14")["source"].apply(lambda s: sorted(set(map(str, s)))).to_dict()
open_ik_libs = open_df.groupby("canon_ik14")["library"].apply(lambda s: sorted(set(map(str, s)))[:5]).to_dict()
open_ik_lics = open_df.groupby("canon_ik14")["licence"].apply(lambda s: sorted(set(map(str, s)))).to_dict()

ac2.warmup_numba()

# Exact Class-1 scan (precursor ppm <= 15, same adduct, cosine = modcos with shift=0, min_match>=4)
@numba.njit(cache=True)
def class1_best(rows, precs, lib_prec, lib_struct, lib_off, lib_mz, lib_it, p, ppm_tol, frag_tol, min_match, qm, qi):
    tol_mz = max(0.005, p * ppm_tol * 1e-6)
    lo = np.searchsorted(precs, p - tol_mz)
    hi = np.searchsorted(precs, p + tol_mz)
    best_sc = 0.0
    best_s = -1
    best_nm = 0
    for pos in range(lo, hi):
        ri = rows[pos]
        o0 = lib_off[ri]
        o1 = lib_off[ri + 1]
        sc, nm = ac2.modcos(qm, qi, lib_mz[o0:o1], lib_it[o0:o1], 0.0, frag_tol)
        if nm >= min_match and sc > best_sc:
            best_sc = sc
            best_s = int(lib_struct[ri])
            best_nm = int(nm)
    return best_sc, best_s, best_nm

def query_class1(lib: ac2.Library, qspecs, ppm=15.0, min_match=4):
    best_sc = 0.0
    best_ik = None
    best_nm = 0
    for ad, pr, qm, qi in qspecs:
        a = lib.add_codes.get(ad)
        if a is None or a not in lib.by_adduct:
            continue
        rows, precs = lib.by_adduct[a]
        sc, s, nm = class1_best(rows, precs, lib.prec, lib.struct, lib.off, lib.mz, lib.it, pr, ppm, 0.02, min_match, qm, qi)
        if s >= 0 and sc > best_sc:
            best_sc = float(sc)
            best_ik = str(lib.structs["ik14"].iloc[s])
            best_nm = int(nm)
    return best_sc, best_ik, best_nm

# Evaluate Class-1 & Class-3 across all 5 panels (real + circular +1 wrong control)
from rdkit.Chem import DataStructs, rdFingerprintGenerator
m2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def morgan_sim(smi1: str, smi2: str) -> float:
    m1 = Chem.MolFromSmiles(smi1); m2 = Chem.MolFromSmiles(smi2)
    if m1 is None or m2 is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(m2_gen.GetFingerprint(m1), m2_gen.GetFingerprint(m2)))

c1_results = {}
c3_results = {}
new_c1_events = []
new_c3_tanimotos = {"base": [], "open_new": []}

for pname in PANEL_ORDER:
    mids = sorted(panel_stock[pname])
    c1_p = collections.Counter()
    c3_p = collections.Counter()
    open_lib_panel = lib_open_nomb if pname == "mb110" else lib_open_all
    open_ik_map = open_nomb_ik_to_sid if pname == "mb110" else open_all_ik_to_sid

    for idx_m, mid in enumerate(mids):
        t = truths[pname][mid]
        t_canon = t["canon_ik14"]
        t_raw = t["raw_ik14"]
        t_smi = t.get("smiles", "")
        q_r = panel_qspecs[pname][mid]
        q_w = panel_qspecs[pname][mids[(idx_m + 1) % len(mids)]]

        # --- Class-1 real ---
        b_sc, b_ik, _ = query_class1(lib_base_no_e180, q_r)
        b_is_true = b_ik is not None and (b_ik in (t_raw, t_canon) or base_ik_to_canon.get(b_ik) == t_canon)
        o_sc, o_ik, _ = query_class1(open_lib_panel, q_r)
        o_is_true = o_ik is not None and (o_ik in (t_raw, t_canon))
        oa_sc, oa_ik, _ = query_class1(lib_open_all, q_r) if pname == "mb110" else (o_sc, o_ik, 0)
        oa_is_true = oa_ik is not None and (oa_ik in (t_raw, t_canon))

        for tau, tag in ((0.80, "80"), (0.85, "85")):
            b_hit = b_sc >= tau
            o_hit = o_sc >= tau
            oa_hit = oa_sc >= tau
            c1_p[f"base_hit_{tag}"] += int(b_hit)
            c1_p[f"base_tp_{tag}"] += int(b_hit and b_is_true)
            c1_p[f"base_fp_{tag}"] += int(b_hit and not b_is_true)
            c1_p[f"open_hit_{tag}"] += int(o_hit)
            c1_p[f"open_tp_{tag}"] += int(o_hit and o_is_true)
            c1_p[f"open_fp_{tag}"] += int(o_hit and not o_is_true)
            if o_hit and o_is_true and not (b_hit and b_is_true):
                c1_p[f"new_open_tp_{tag}"] += 1
                if tag == "80":
                    new_c1_events.append({
                        "panel": pname, "mid": mid, "open_cos": round(o_sc, 4), "base_cos": round(b_sc, 4),
                        "sources": open_ik_sources.get(o_ik, []), "libs": open_ik_libs.get(o_ik, []),
                        "licences": open_ik_lics.get(o_ik, []),
                    })
            if o_hit and o_is_true and (o_sc > b_sc):
                c1_p[f"open_higher_tp_{tag}"] += 1
            if pname == "mb110":
                c1_p[f"open_all_mb_tp_{tag}"] += int(oa_hit and oa_is_true)
                c1_p[f"open_all_mb_fp_{tag}"] += int(oa_hit and not oa_is_true)

        # --- Class-1 wrong control ---
        bw_sc, _, _ = query_class1(lib_base_no_e180, q_w)
        ow_sc, _, _ = query_class1(open_lib_panel, q_w)
        c1_p["base_wrong_hit_80"] += int(bw_sc >= 0.80)
        c1_p["open_wrong_hit_80"] += int(ow_sc >= 0.80)

        # --- Class-3 modified-cosine analog donor coverage (strictly exclude own structure!) ---
        ex_base = set(base_canon_to_sids.get(t_raw, set())) | set(base_canon_to_sids.get(t_canon, set()))
        ex_open = set()
        if t_raw in open_ik_map:
            ex_open.add(open_ik_map[t_raw])
        if t_canon in open_ik_map:
            ex_open.add(open_ik_map[t_canon])

        nb_base = ac2.neighbours(lib_base_no_e180, q_r, exclude_structs=ex_base)
        nb_open = ac2.neighbours(open_lib_panel, q_r, exclude_structs=ex_open)
        b_top_sc = nb_base[0][1] if nb_base else 0.0
        o_top_sc = nb_open[0][1] if nb_open else 0.0
        b_riks = {base_ik_to_canon.get(str(lib_base_no_e180.structs["ik14"].iloc[s]), str(lib_base_no_e180.structs["ik14"].iloc[s])) for s, _, _, _ in nb_base}
        o_riks = {str(open_lib_panel.structs["ik14"].iloc[s]) for s, _, _, _ in nb_open}

        c3_p["base_has_donor_50"] += int(b_top_sc >= 0.50)
        c3_p["base_has_donor_60"] += int(b_top_sc >= 0.60)
        c3_p["base_has_donor_70"] += int(b_top_sc >= 0.70)
        c3_p["open_has_donor_50"] += int(o_top_sc >= 0.50)
        c3_p["open_has_donor_60"] += int(o_top_sc >= 0.60)
        c3_p["open_has_donor_70"] += int(o_top_sc >= 0.70)
        c3_p["union_has_donor_50"] += int(max(b_top_sc, o_top_sc) >= 0.50)
        c3_p["union_has_donor_60"] += int(max(b_top_sc, o_top_sc) >= 0.60)
        c3_p["union_has_donor_70"] += int(max(b_top_sc, o_top_sc) >= 0.70)
        c3_p["new_donor_when_base_none_50"] += int(b_top_sc < 0.50 and o_top_sc >= 0.50)
        c3_p["new_donor_when_base_none_60"] += int(b_top_sc < 0.60 and o_top_sc >= 0.60)
        c3_p["open_beats_base_top_sc"] += int(o_top_sc > b_top_sc and o_top_sc >= 0.50)
        c3_p["new_unique_donor_ik14_count"] += len(o_riks - b_riks)
        if t_smi:
            if nb_base and b_top_sc >= 0.50:
                new_c3_tanimotos["base"].append(morgan_sim(t_smi, str(lib_base_no_e180.structs["smiles"].iloc[nb_base[0][0]])))
            if nb_open and o_top_sc >= 0.50 and o_top_sc > b_top_sc:
                new_c3_tanimotos["open_new"].append(morgan_sim(t_smi, str(open_lib_panel.structs["smiles"].iloc[nb_open[0][0]])))
        nb_ow = ac2.neighbours(open_lib_panel, q_w, exclude_structs=ex_open)
        c3_p["open_wrong_has_donor_50"] += int(bool(nb_ow and nb_ow[0][1] >= 0.50))

    c1_results[pname] = dict(c1_p)
    c3_results[pname] = dict(c3_p)
    log(f"Panel {pname}: C1={c1_results[pname]} | C3={c3_results[pname]}")

# Aggregate totals (471 and E217)
def sum_dicts(dmap, keys):
    out = collections.Counter()
    for k in keys:
        out.update(dmap[k])
    return dict(out)

report = {
    "status": "COMPLETE_PART_A1_A3_AUDIT",
    "rdkit_version": rdBase.rdkitVersion,
    "part_a1_open_msms": {
        "metadata_and_compliance": open_meta_audit,
        "lib_base_stats": lib_base_no_e180.source_stats,
        "class1_per_panel": c1_results,
        "class1_total_471": sum_dicts(c1_results, PANEL_ORDER),
        "class1_e217": sum_dicts(c1_results, ("e180121", "e18096")),
        "new_c1_events": new_c1_events,
        "class3_per_panel": c3_results,
        "class3_total_471": sum_dicts(c3_results, PANEL_ORDER),
        "class3_e217": sum_dicts(c3_results, ("e180121", "e18096")),
        "c3_donor_tanimoto": {
            k: {"n": len(v), "mean": round(float(np.mean(v)), 4) if v else None, "frac_ge_05": round(float(np.mean(np.array(v) >= 0.5)), 4) if v else None}
            for k, v in new_c3_tanimotos.items()
        },
    },
    "part_a3_candidate_catalogs": cat_summary,
    "elapsed_s": round(time.time() - T0, 2),
}
out_p = OUT / "part_a1_a3_audit.json"
out_b = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
out_p.write_bytes(out_b)
log("DONE part_a1_a3_audit:", len(out_b), "bytes, sha256=", hashlib.sha256(out_b).hexdigest())
'''


def build(out_dir: Path, owner: str = "ccjjllt", slug: str = "enveda-075-phase6-parta-libs-cats") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    mods = {}
    for p in (ANALOG_GEN, ANALOG_CORE):
        raw = p.read_bytes()
        compile(raw, p.name, "exec")
        mods[p.name] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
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
            "sergiomalv/casmi-open-msms-spectra/1",
            "samartalwar/casmi-2026-spectral-library-massbankharmonized/1",
            "taeyangg4/casmi26-extlib-gnps-full/1",
            "xjoannax88/casmi-coconut-candidates/4",
            "qwertykeypadapple/casmi26-lotus-candidates/2",
            "sergiomalv/casmi-chebi-lmsd-structures/1",
            "aryanawasthiteykik/casmi26-e180-not-in-train/2",
        ],
        "kernel_sources": [
            "ccjjllt/enveda-075-5panel-postpipe-blind/1",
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
    p.add_argument("--owner", default="ccjjllt")
    p.add_argument("--slug", default="enveda-075-phase6-parta-libs-cats")
    a = p.parse_args()
    print(json.dumps(build(a.out, owner=a.owner, slug=a.slug), indent=2))
