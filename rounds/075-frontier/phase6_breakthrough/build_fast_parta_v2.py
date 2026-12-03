"""Fast Part A.1 (Compliance, Overlap, Exact Class-1) + Part A.3 (Catalog Recall) CPU kernel (< 2 min)."""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

ANALOG_GEN = Path("/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/analog_frontier/analog_gen.py")
ANALOG_CORE = Path("/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/analog_frontier/analog_core_v2.py")
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"

RUNNER = r'''"""Fast Part A.1 (Open-MSMS Compliance/Overlap/Class-1) + Part A.3 (Catalog Coverage)."""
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
from functools import lru_cache
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import pyarrow.compute as _pc
import pyarrow.parquet as pq

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
TMP = Path("/tmp/fast_parta")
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
    assert wheels, "Missing RDKit 2026.03.3 wheel"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
log("RDKit verified:", rdBase.rdkitVersion)

from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(256)

MOD_DIR = TMP / "mods"
MOD_DIR.mkdir(parents=True, exist_ok=True)
for fn, zb in EMBEDDED_MODS.items():
    (MOD_DIR / fn).write_bytes(zlib.decompress(base64.b64decode(zb)))
sys.path.insert(0, str(MOD_DIR))
import analog_core_v2 as ac2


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
                    precursor_mz=float(scan["prec"]),
                )
            )
    return pd.DataFrame(rows)


@lru_cache(maxsize=250000)
def official_info(smiles: str):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    raw_ik14 = Chem.MolToInchiKey(mol)[:14]
    mw = float(ExactMolWt(mol))
    fm = CalcMolFormula(mol)
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    canon_ik14 = Chem.MolToInchiKey(can)[:14]
    heavy = {}
    for a in can.GetAtoms():
        sym = a.GetSymbol()
        if sym != "H":
            heavy[sym] = heavy.get(sym, 0) + 1
    payload = json.dumps([canon_ik14, sorted(heavy.items())], separators=(",", ":")).encode()
    dig = hashlib.sha256(payload).hexdigest()
    return dict(raw_ik14=raw_ik14, canon_ik14=canon_ik14, digest=dig, formula=fm, exact_mass=mw, smiles=str(smiles))


def fast_ik14_mass(smiles: str):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None, None
    return Chem.MolToInchiKey(mol)[:14], float(ExactMolWt(mol))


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

seal_path = find_file("5panel-postpipe-blind", "five_panel_blind_seal.json")
seal = json.loads(seal_path.read_bytes())
with gzip.open(seal_path.with_name(seal["features_file"]), "rb") as f:
    blind_panels = json.loads(f.read().decode("utf-8"))["panels"]

comp_dir = find_dir("enveda-CASMI26-molecule-id-mass-spectra")
train_pq = comp_dir / "train.parquet"
compact_e180 = find_file("casmi26-e180-not-in-train", "e180_not_in_train.parquet")

panel_queries, panel_stock, panel_e004 = {}, {}, {}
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
            inf = official_info(r.smiles)
            if inf:
                matches.setdefault(p, {})[inf["digest"]] = inf
    truth = {}
    for mid, pins in obs.items():
        common = set.intersection(*(set(matches.get(p, {}).keys()) for p in pins))
        assert len(common) == 1
        dig = next(iter(common))
        truth[mid] = matches[pins[0]][dig]
    return truth


def bind_pluskal_truth():
    rows = json.loads(find_file("native-head-training-roster-labels", "native_head_training_labels.json").read_bytes())
    return {str(r["molecule_id"]): official_info(r["truth_smiles"]) for r in rows if r.get("source") == "pluskal_ms2"}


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
                inf = official_info(smi)
                if inf:
                    matches.setdefault(p, {})[inf["digest"]] = inf
    truth = {}
    for mid, pins in obs.items():
        st_rank = stock_rank_map[mid]
        sets = [set(matches.get(p, {}).keys()) for p in pins if p in matches]
        dig = next(iter(set.intersection(*sets))) if sets and len(set.intersection(*sets)) == 1 else None
        if dig is not None:
            truth[mid] = matches[[p for p in pins if dig in matches.get(p, {})][0]][dig]
        elif st_rank > 0:
            truth[mid] = official_info(panel_stock["riken80"][mid][st_rank - 1])
        else:
            truth[mid] = dict(raw_ik14="", canon_ik14="", digest=f"UNMATCHED:{mid}", formula="", exact_mass=float("nan"), smiles="")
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
log("Bound all 471 truth digests")

vtchk_exp355_miss = {}
stock_miss = {}
for pname in PANEL_ORDER:
    vt_m, st_m = [], []
    for mid in sorted(panel_stock[pname]):
        t_dig = truths[pname][mid]["digest"]
        if t_dig not in blind_panels[pname][mid]["slates"]["vtchk_exp355"][:25]:
            vt_m.append(mid)
        st_digs = [official_info(s)["digest"] for s in panel_stock[pname][mid][:25] if official_info(s)]
        if t_dig not in st_digs:
            st_m.append(mid)
    vtchk_exp355_miss[pname] = vt_m
    stock_miss[pname] = st_m
log("Top-25 misses vtchk_exp355:", {k: len(v) for k, v in vtchk_exp355_miss.items()}, "stock:", {k: len(v) for k, v in stock_miss.items()})

panel_qspecs = {p: {} for p in PANEL_ORDER}
panel_qmeta = {p: {} for p in PANEL_ORDER}
all_q_precs = []
for pname in PANEL_ORDER:
    for mid, g in panel_queries[pname].groupby("molecule_id", sort=False):
        scans, precs, adds = [], [], []
        for r in g.itertuples(index=False):
            ad = ac2.normalize_adduct(r.adduct) or str(r.adduct)
            m, it = ac2.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            if len(m) >= 3:
                scans.append((ad, float(r.precursor_mz), m, it))
                precs.append(float(r.precursor_mz))
                adds.append(ad)
                all_q_precs.append(float(r.precursor_mz))
        panel_qspecs[pname][mid] = scans
        nm = None
        for ad, pr in zip(adds, precs):
            if ad in ac2.ADDUCT_MASS:
                nm = pr - ac2.ADDUCT_MASS[ad]
                break
        panel_qmeta[pname][mid] = {"neutral_mass": nm, "adducts": sorted(set(adds)), "precs": precs}
all_q_precs_arr = np.sort(np.unique(np.asarray(all_q_precs, dtype=np.float64)))

# =========================================================================
# PART A.3: Candidate Structure Catalogs (COCONUT, LOTUS, ChEBI+LMSD)
# =========================================================================
log("Part A.3: Loading COCONUT, LOTUS, ChEBI+LMSD...")
coco_dir = find_dir("casmi-coconut-candidates")
lotus_dir = find_dir("casmi26-lotus-candidates")
chebi_dir = find_dir("casmi-chebi-lmsd-structures")
coco_df = pd.read_parquet(coco_dir / "coconut_structures.parquet")
lotus_df = pd.read_parquet(lotus_dir / "candidates_lotus.parquet")
chebi_df = pd.read_parquet(chebi_dir / "bio_structures.parquet")
chebi_stats = json.loads((chebi_dir / "stats.json").read_text()) if (chebi_dir / "stats.json").is_file() else {}
coco_txt = (coco_dir / "006_coconut_public_export.txt").read_text()[:1000] if (coco_dir / "006_coconut_public_export.txt").is_file() else ""
lotus_readme = (lotus_dir / "README.md").read_text()[:1000] if (lotus_dir / "README.md").is_file() else ""
chebi_attr = (chebi_dir / "ATTRIBUTION.md").read_text()[:1000] if (chebi_dir / "ATTRIBUTION.md").is_file() else ""

all_truth_raw = {t["raw_ik14"] for p in PANEL_ORDER for t in truths[p].values() if t["raw_ik14"]}
all_truth_canon = {t["canon_ik14"] for p in PANEL_ORDER for t in truths[p].values() if t["canon_ik14"]}
q_masses = np.array([panel_qmeta[p][m]["neutral_mass"] for p in PANEL_ORDER for m in panel_qmeta[p] if panel_qmeta[p][m]["neutral_mass"] is not None], dtype=np.float64)


def catalog_hits(df: pd.DataFrame, key_col: str, mass_col: str, smi_col: str):
    keys = df[key_col].astype(str)
    masses = pd.to_numeric(df[mass_col], errors="coerce").to_numpy(dtype=np.float64)
    key_hit_mask = keys.isin(all_truth_raw | all_truth_canon).to_numpy()
    mass_mask = np.zeros(len(df), dtype=bool)
    valid_m = np.isfinite(masses)
    for qm in q_masses:
        tol = max(0.005, qm * 20e-6)
        mass_mask |= valid_m & (np.abs(masses - qm) <= tol)
    sub = df.loc[key_hit_mask | mass_mask, [key_col, smi_col, mass_col]].copy()
    raw_map, canon_map = {}, {}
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

cdf_e180 = pd.read_parquet(compact_e180, columns=["ik14", "adduct"])
e180_non_mh_keys = set(cdf_e180[cdf_e180["adduct"] != "[M+H]+"]["ik14"].dropna().astype(str).str[:14])
coco_all_keys = set(coco_df["key"].astype(str).str[:14])
lotus_all_keys = set(lotus_df["inchikey14"].astype(str).str[:14])
chebi_all_keys = set(chebi_df["inchikey14"].astype(str).str[:14])

# Check missed vtchk_exp355 molecules against e004 channels (only missed cases -> very fast!)
e004_miss_digs = {p: {} for p in PANEL_ORDER}
for pname in PANEL_ORDER:
    e004 = panel_e004[pname]
    for mid in vtchk_exp355_miss[pname]:
        smis = set()
        for sec in ("fusion_overflow", "base_tail", "prefusion"):
            smis.update(str(x) for x in (e004.get(sec) or {}).get(mid, []) or [])
        smis.update(str(x) for x in ((e004.get("engine2") or {}).get(mid) or {}).get("smiles", []) or [])
        smis.update(str(x) for x in ((e004.get("pubchem") or {}).get(mid) or {}).get("pc", []) or [])
        t_mw = truths[pname][mid]["exact_mass"]
        digs = set()
        for s in smis:
            _, mw = fast_ik14_mass(s)
            if mw is not None and (not math.isfinite(t_mw) or abs(mw - t_mw) <= 0.1):
                inf = official_info(s)
                if inf:
                    digs.add(inf["digest"])
        e004_miss_digs[pname][mid] = digs

cat_summary = {
    "meta": {
        "coconut": {"rows": int(len(coco_df)), "unique_keys": len(coco_all_keys), "cols": list(coco_df.columns), "notes_head": coco_txt[:400]},
        "lotus": {"rows": int(len(lotus_df)), "unique_keys": len(lotus_all_keys), "cols": list(lotus_df.columns), "notes_head": lotus_readme[:400]},
        "chebi_lmsd": {"rows": int(len(chebi_df)), "unique_keys": len(chebi_all_keys), "cols": list(chebi_df.columns), "stats": chebi_stats, "notes_head": chebi_attr[:400]},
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
        c_ik, r_ik = t["canon_ik14"], t["raw_ik14"]
        nm = panel_qmeta[pname][mid]["neutral_mass"]
        is_vt_miss = mid in vtchk_exp355_miss[pname]
        is_st_miss = mid in stock_miss[pname]
        in_e004 = is_vt_miss and (t["digest"] in e004_miss_digs[pname][mid])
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
            return True, any((m is not None and abs(m - nm) <= tol) for _, m in hits)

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
log("Part A.3 DONE:", json.dumps(cat_summary["totals_471"]))

# =========================================================================
# PART A.1: casmi-open-msms-spectra Provenance, Overlap & Fast Exact Class-1
# =========================================================================
log("Part A.1: Loading casmi-open-msms-spectra...")
open_dir = find_dir("casmi-open-msms-spectra")
open_summary = json.loads((open_dir / "public_summary.json").read_text()) if (open_dir / "public_summary.json").is_file() else {}
open_df = pd.read_parquet(open_dir / "public_spectra.parquet")

nist_hits = {}
for col in ("source", "library", "licence", "accession", "instrument_type"):
    if col in open_df.columns:
        s = open_df[col].fillna("").astype(str).str.lower()
        m_nist = s.str.contains("nist", na=False)
        m_casmi = s.str.contains("casmi", na=False)
        nist_hits[col] = {"nist_count": int(m_nist.sum()), "casmi_count": int(m_casmi.sum())}
        if m_nist.sum() > 0:
            nist_hits[col]["nist_examples"] = open_df.loc[m_nist, col].head(5).tolist()

sample_ok, sample_n = 0, 0
for smi, cik in zip(open_df["smiles"].iloc[::800].tolist(), open_df["canon_ik14"].iloc[::800].tolist()):
    inf = official_info(smi)
    if inf:
        sample_n += 1
        if inf["canon_ik14"] == str(cik)[:14]:
            sample_ok += 1

open_meta_audit = {
    "public_summary": open_summary,
    "rows": int(len(open_df)),
    "cols": list(open_df.columns),
    "unique_raw_ik14": int(open_df["inchikey14"].nunique()),
    "unique_canon_ik14": int(open_df["canon_ik14"].nunique()),
    "source_counts": open_df["source"].value_counts().to_dict(),
    "licence_counts": open_df["licence"].value_counts().to_dict(),
    "adduct_counts": open_df["adduct"].value_counts().to_dict(),
    "top25_libraries": open_df["library"].value_counts().head(25).to_dict(),
    "nist_casmi_scan": nist_hits,
    "canon_ik14_rdkit2026_parity": f"{sample_ok}/{sample_n}",
}

# Baseline 3-source unique raw/canon ik14 overlap check (fast!)
pf_tr = pq.ParquetFile(train_pq)
train_ik14_all = set()
for b in pf_tr.iter_batches(batch_size=131072, columns=["inchikey14"]):
    train_ik14_all.update(x for x in b.column("inchikey14").to_pylist() if x)

mb_pq = find_file("massbankharmonized", "spectra.parquet")
mb_df = pd.read_parquet(mb_pq, columns=["source", "smiles", "precursor_mz", "adduct", "ms_type", "instrument_type", "is_casmi_subset", "mzs", "intensities"])
is_ms2 = mb_df["ms_type"].fillna("").astype(str).str.upper() == "MS2"
is_casmi = mb_df["is_casmi_subset"].fillna(False).astype(bool)
is_nist = mb_df["source"].fillna("").astype(str).str.lower().str.contains("nist", na=False)
ins_low = mb_df["instrument_type"].fillna("").astype(str).str.lower()
is_gc = ins_low.apply(lambda s: any(bad in s for bad in ac2._MB_DROP_INSTR_SUBSTRS))
prec_ok = pd.to_numeric(mb_df["precursor_mz"], errors="coerce").notna()
mb_clean = mb_df.loc[is_ms2 & (~is_casmi) & (~is_nist) & (~is_gc) & prec_ok & mb_df["smiles"].notna()].copy()

mb_raw_iks, mb_canon_iks = set(), set()
for smi in set(mb_clean["smiles"].astype(str).tolist()):
    rk, _ = fast_ik14_mass(smi)
    if rk:
        mb_raw_iks.add(rk)

gnps_meta_p = find_file("extlib-gnps-full", "ext_meta.parquet")
gnps_df = pd.read_parquet(gnps_meta_p)
src_low = gnps_df["source_library"].fillna("").astype(str).str.lower()
lic_low = gnps_df["licence"].fillna("").astype(str).str.lower() if "licence" in gnps_df.columns else pd.Series("", index=gnps_df.index)
g_keep = (~src_low.str.contains("nist", na=False)) & (~lic_low.str.contains("nist", na=False)) & (~src_low.str.contains("casmi", na=False)) & gnps_df["normalized_smiles"].notna()
gnps_clean = gnps_df.loc[g_keep].copy()
gnps_raw_iks = set(gnps_clean["inchikey14"].dropna().astype(str).str[:14].tolist())

# Compute canon_ik14 on open_df ONLY where raw_ik14 overlaps OR compute canon_ik14 via official_info on mb_clean (~15k) & gnps_clean unique smiles not in open_raw_iks?
# Actually compute canon_ik14 for mb_clean unique smiles (~15k -> ~10s) and gnps_clean (~20k -> ~10s) only if needed, OR check exact raw_ik14 + canonicalize open_raw_iks & base SMILES!
# Wait: open_df ALREADY has canon_ik14! To be exact about `new_canon_iks`, canonicalize unique SMILES in mb_clean (~15k) and gnps_clean (fast Chem.MolToInchiKey + _TAUT on unique SMILES whose raw_ik14 is not already missing).
# Better: canonicalize unique smiles of mb_clean (~15k) & gnps_clean (~15k) -> ~25s total!
for smi in set(mb_clean["smiles"].astype(str).tolist()):
    inf = official_info(smi)
    if inf:
        mb_canon_iks.add(inf["canon_ik14"])
gnps_canon_iks = set()
for smi in set(gnps_clean["normalized_smiles"].astype(str).tolist()):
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
log("Overlap audit DONE:", json.dumps(open_meta_audit["overlap_with_3src"]))

# FAST EXACT CLASS-1 (pre-filter libraries strictly to precursor m/z within 25 ppm of ANY query precursor!)
def near_any_q_prec(precs_arr: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(all_q_precs_arr, precs_arr)
    mask = np.zeros(len(precs_arr), dtype=bool)
    for off in (-1, 0):
        ii = np.clip(idx + off, 0, len(all_q_precs_arr) - 1)
        tol = np.maximum(0.01, all_q_precs_arr[ii] * 25e-6)
        mask |= np.isfinite(precs_arr) & (np.abs(precs_arr - all_q_precs_arr[ii]) <= tol)
    return mask


# Collect filtered spectra from 3 sources (train no e180 + mb_clean + gnps_clean) & open_df
def collect_lib_records_filtered(df_iter, get_fields_fn):
    by_add = collections.defaultdict(list)
    for row in df_iter:
        ad, pr, mz, it, smi, ik = get_fields_fn(row)
        ad_n = ac2.normalize_adduct(ad)
        if ad_n is None or ad_n not in ac2.ADDUCT_MASS:
            continue
        m, iv = ac2.top_peaks(mz, it, float(pr))
        if len(m) < 3:
            continue
        by_add[ad_n].append((float(pr), m, iv, str(smi), str(ik)[:14]))
    out = {}
    for ad, recs in by_add.items():
        recs.sort(key=lambda x: x[0])
        out[ad] = (
            np.array([r[0] for r in recs], dtype=np.float64),
            [r[1] for r in recs],
            [r[2] for r in recs],
            [r[3] for r in recs],
            [r[4] for r in recs],
        )
    return out


# 1) open_df filtered
op_mask = near_any_q_prec(pd.to_numeric(open_df["precursor_mz"], errors="coerce").to_numpy(dtype=np.float64))
op_sub = open_df.loc[op_mask].copy()
log(f"Filtered open_df for Class-1: {len(op_sub)} / {len(open_df)}")
lib_open_all_c1 = collect_lib_records_filtered(op_sub.itertuples(index=False), lambda r: (r.adduct, r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities, r.smiles, r.canon_ik14))
lib_open_nomb_c1 = collect_lib_records_filtered(op_sub[op_sub["source"] != "MassBank"].itertuples(index=False), lambda r: (r.adduct, r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities, r.smiles, r.canon_ik14))

# 2) 3src filtered
base_recs = collections.defaultdict(list)
for b in pf_tr.iter_batches(batch_size=65536, columns=["ingest_lib", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "normalized_smiles", "inchikey14"]):
    p_arr = b.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)
    m_p = near_any_q_prec(p_arr)
    libs = b.column("ingest_lib").to_pylist()
    adds = b.column("adduct").to_pylist()
    mzs = b.column("ms2_mzs").to_pylist()
    its = b.column("ms2_normalized_intensities").to_pylist()
    smis = b.column("normalized_smiles").to_pylist()
    iks = b.column("inchikey14").to_pylist()
    for i in np.flatnonzero(m_p):
        if libs[i] == "enveda-180":
            continue
        ad_n = ac2.normalize_adduct(adds[i])
        if ad_n is None or ad_n not in ac2.ADDUCT_MASS:
            continue
        m, iv = ac2.top_peaks(mzs[i], its[i], float(p_arr[i]))
        if len(m) >= 3:
            inf = official_info(smis[i])
            cik = inf["canon_ik14"] if inf else str(iks[i])[:14]
            base_recs[ad_n].append((float(p_arr[i]), m, iv, str(smis[i]), cik))

mb_mask = near_any_q_prec(pd.to_numeric(mb_clean["precursor_mz"], errors="coerce").to_numpy(dtype=np.float64))
for r in mb_clean.loc[mb_mask].itertuples(index=False):
    ad_n = ac2.normalize_adduct(r.adduct)
    if ad_n is None or ad_n not in ac2.ADDUCT_MASS:
        continue
    m, iv = ac2.top_peaks(r.mzs, r.intensities, float(r.precursor_mz))
    if len(m) >= 3:
        inf = official_info(r.smiles)
        cik = inf["canon_ik14"] if inf else ""
        base_recs[ad_n].append((float(r.precursor_mz), m, iv, str(r.smiles), cik))

gnps_dir = find_dir("extlib-gnps-full")
ext_mz = np.load(gnps_dir / "ext_mz.npy", mmap_mode="r")
ext_in = np.load(gnps_dir / "ext_in.npy", mmap_mode="r")
gnps_keep_idx = np.flatnonzero(g_keep.to_numpy())
g_prec = pd.to_numeric(gnps_clean["precursor_mz"], errors="coerce").to_numpy(dtype=np.float64)
g_pmask = near_any_q_prec(g_prec)
for pos in np.flatnonzero(g_pmask):
    row = gnps_clean.iloc[pos]
    orig_i = int(gnps_keep_idx[pos])
    ad_n = ac2.normalize_adduct(row["adduct"])
    if ad_n is None or ad_n not in ac2.ADDUCT_MASS:
        continue
    mz_row = ext_mz[orig_i]
    in_row = ext_in[orig_i]
    nz = (mz_row > 0) & (in_row > 0)
    m, iv = ac2.top_peaks(mz_row[nz], in_row[nz], float(g_prec[pos]))
    if len(m) >= 3:
        inf = official_info(row["normalized_smiles"])
        cik = inf["canon_ik14"] if inf else str(row["inchikey14"])[:14]
        base_recs[ad_n].append((float(g_prec[pos]), m, iv, str(row["normalized_smiles"]), cik))

lib_base_c1 = {}
for ad, recs in base_recs.items():
    recs.sort(key=lambda x: x[0])
    lib_base_c1[ad] = (
        np.array([r[0] for r in recs], dtype=np.float64),
        [r[1] for r in recs],
        [r[2] for r in recs],
        [r[3] for r in recs],
        [r[4] for r in recs],
    )
log("Filtered Class-1 libraries ready:", {k: len(v[0]) for k, v in lib_open_all_c1.items()})
ac2.warmup_numba()


def query_c1_fast(lib_map, qspecs, ppm=15.0, min_match=4, exclude_ik_set=None):
    best_sc, best_ik, best_nm = 0.0, None, 0
    for ad, pr, qm, qi in qspecs:
        if ad not in lib_map:
            continue
        precs, mzs_l, its_l, smis_l, iks_l = lib_map[ad]
        tol = max(0.005, pr * ppm * 1e-6)
        lo = int(np.searchsorted(precs, pr - tol))
        hi = int(np.searchsorted(precs, pr + tol))
        for pos in range(lo, hi):
            if exclude_ik_set and iks_l[pos] in exclude_ik_set:
                continue
            sc, nm = ac2.modcos(qm, qi, mzs_l[pos], its_l[pos], 0.0, 0.02)
            if nm >= min_match and sc > best_sc:
                best_sc = float(sc)
                best_ik = iks_l[pos]
                best_nm = int(nm)
    return best_sc, best_ik, best_nm


open_ik_sources = open_df.groupby("canon_ik14")["source"].apply(lambda s: sorted(set(map(str, s)))).to_dict()
open_ik_libs = open_df.groupby("canon_ik14")["library"].apply(lambda s: sorted(set(map(str, s)))[:5]).to_dict()
open_ik_lics = open_df.groupby("canon_ik14")["licence"].apply(lambda s: sorted(set(map(str, s)))).to_dict()

c1_results = {}
new_c1_events = []
for pname in PANEL_ORDER:
    mids = sorted(panel_stock[pname])
    c1_p = collections.Counter()
    open_lib = lib_open_nomb_c1 if pname == "mb110" else lib_open_all_c1
    for idx_m, mid in enumerate(mids):
        t = truths[pname][mid]
        t_canon, t_raw = t["canon_ik14"], t["raw_ik14"]
        q_r = panel_qspecs[pname][mid]
        q_w = panel_qspecs[pname][mids[(idx_m + 1) % len(mids)]]

        b_sc, b_ik, _ = query_c1_fast(lib_base_c1, q_r)
        b_true = b_ik is not None and b_ik in (t_raw, t_canon)
        o_sc, o_ik, _ = query_c1_fast(open_lib, q_r)
        o_true = o_ik is not None and o_ik in (t_raw, t_canon)
        oa_sc, oa_ik, _ = query_c1_fast(lib_open_all_c1, q_r) if pname == "mb110" else (o_sc, o_ik, 0)
        oa_true = oa_ik is not None and oa_ik in (t_raw, t_canon)

        for tau, tag in ((0.80, "80"), (0.85, "85")):
            bh, oh, oah = (b_sc >= tau), (o_sc >= tau), (oa_sc >= tau)
            c1_p[f"base_hit_{tag}"] += int(bh)
            c1_p[f"base_tp_{tag}"] += int(bh and b_true)
            c1_p[f"base_fp_{tag}"] += int(bh and not b_true)
            c1_p[f"open_hit_{tag}"] += int(oh)
            c1_p[f"open_tp_{tag}"] += int(oh and o_true)
            c1_p[f"open_fp_{tag}"] += int(oh and not o_true)
            if oh and o_true and not (bh and b_true):
                c1_p[f"new_open_tp_{tag}"] += 1
                if tag == "80":
                    new_c1_events.append({
                        "panel": pname, "mid": mid, "open_cos": round(o_sc, 4), "base_cos": round(b_sc, 4),
                        "sources": open_ik_sources.get(o_ik, []), "libs": open_ik_libs.get(o_ik, []),
                        "licences": open_ik_lics.get(o_ik, []),
                    })
            if pname == "mb110":
                c1_p[f"open_all_mb_tp_{tag}"] += int(oah and oa_true)
                c1_p[f"open_all_mb_fp_{tag}"] += int(oah and not oa_true)

        bw_sc, _, _ = query_c1_fast(lib_base_c1, q_w)
        ow_sc, _, _ = query_c1_fast(open_lib, q_w)
        c1_p["base_wrong_hit_80"] += int(bw_sc >= 0.80)
        c1_p["open_wrong_hit_80"] += int(ow_sc >= 0.80)

    c1_results[pname] = dict(c1_p)
    log(f"Panel {pname} Class-1:", c1_results[pname])


def sum_dicts(dmap, keys):
    out = collections.Counter()
    for k in keys:
        out.update(dmap[k])
    return dict(out)


report = {
    "status": "COMPLETE_FAST_PARTA_V2",
    "rdkit_version": rdBase.rdkitVersion,
    "part_a1_open_msms": {
        "metadata_and_compliance": open_meta_audit,
        "class1_per_panel": c1_results,
        "class1_total_471": sum_dicts(c1_results, PANEL_ORDER),
        "class1_e217": sum_dicts(c1_results, ("e180121", "e18096")),
        "new_c1_events": new_c1_events,
    },
    "part_a3_candidate_catalogs": cat_summary,
    "elapsed_s": round(time.time() - T0, 2),
}
out_p = OUT / "fast_parta_v2.json"
out_b = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
out_p.write_bytes(out_b)
log("DONE fast_parta_v2:", len(out_b), "bytes, sha256=", hashlib.sha256(out_b).hexdigest())
'''


def build(out_dir: Path, owner: str = "ccjjllt", slug: str = "enveda-075-phase6-fast-parta-v2") -> dict:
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
    a = p.parse_args()
    print(json.dumps(build(a.out), indent=2))
