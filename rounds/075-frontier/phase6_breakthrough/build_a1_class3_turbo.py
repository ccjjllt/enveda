"""Fast 4-core spawn Class-3 modified-cosine analog donor audit for sergiomalv/casmi-open-msms-spectra vs 3-source."""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

ANALOG_GEN = Path("/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/analog_frontier/analog_gen.py")
ANALOG_CORE = Path("/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/analog_frontier/analog_core_v2.py")
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"

RUNNER = r'''"""4-Core Spawn Class-3 Analog Donor Audit: casmi-open-msms-spectra beyond 3-source (N=471)."""
import base64
import collections
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import zlib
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
TMP = Path("/tmp/a1_c3_turbo")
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
from rdkit.Chem import DataStructs, rdFingerprintGenerator
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(128)
_M2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

MOD_DIR = TMP / "mods"
MOD_DIR.mkdir(parents=True, exist_ok=True)
for fn, zb in EMBEDDED_MODS.items():
    (MOD_DIR / fn).write_bytes(zlib.decompress(base64.b64decode(zb)))
sys.path.insert(0, str(MOD_DIR))
import analog_core_v2 as ac2


@lru_cache(maxsize=250000)
def official_info(smiles: str):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    raw_ik14 = Chem.MolToInchiKey(mol)[:14]
    mw = float(ExactMolWt(mol))
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    canon_ik14 = Chem.MolToInchiKey(can)[:14]
    return raw_ik14, canon_ik14, mw, str(smiles)


def read_csv_rankings(path: Path) -> dict[str, list[str]]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {str(m): [x for x in s.split(";") if x][:25] for m, s in zip(df.molecule_id, df.smiles)}


def query_parquet_from_ice_in(ice_in_path: Path) -> pd.DataFrame:
    items = json.loads(ice_in_path.read_bytes())
    rows = []
    for item in items:
        mid = str(item["mid"])
        for idx, scan in enumerate(item["spectra"], 1):
            rows.append(dict(molecule_id=mid, ms2_mzs=list(scan["mz"]), ms2_normalized_intensities=list(scan["it"]), adduct=str(scan.get("adduct") or ""), precursor_mz=float(scan["prec"])))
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


WORKER_CODE = r"""
import os, pickle, sys
from pathlib import Path
sys.path.insert(0, "/tmp/a1_c3_turbo/mods")
import numpy as np
import pandas as pd
import analog_core_v2 as ac2

_G = {}

def _unpack(d):
    lib = object.__new__(ac2.Library)
    lib.prec = d["prec"]
    lib.struct = d["struct"]
    lib.adduct = d["adduct"]
    lib.off = d["off"]
    lib.mz = d["mz"]
    lib.it = d["it"]
    lib.structs = pd.DataFrame({"mass": d["mass"]})
    lib.add_codes = d["add_codes"]
    lib.by_adduct = d["by_adduct"]
    lib.source_stats = {}
    return lib

def init_worker(lib_pkl_path):
    with open(lib_pkl_path, "rb") as f:
        raw = pickle.load(f)
    for k, v in raw.items():
        _G[k] = _unpack(v)
    ac2.warmup_numba()

def run_chunk(tasks):
    lib_base = _G["lib_base"]
    lib_open_all = _G["lib_open_all"]
    lib_open_nomb = _G["lib_open_nomb"]
    out = []
    for pname, mid, q_r, q_w, ex_base, ex_open in tasks:
        olib = lib_open_nomb if pname == "mb110" else lib_open_all
        nb_base = ac2.neighbours(lib_base, q_r, exclude_structs=ex_base)
        nb_open = ac2.neighbours(olib, q_r, exclude_structs=ex_open)
        nb_ow = ac2.neighbours(olib, q_w, exclude_structs=ex_open)
        b_top_sc = float(nb_base[0][1]) if nb_base else 0.0
        o_top_sc = float(nb_open[0][1]) if nb_open else 0.0
        ow_top_sc = float(nb_ow[0][1]) if nb_ow else 0.0
        b_sids = [int(x[0]) for x in nb_base[:20]]
        o_sids = [int(x[0]) for x in nb_open[:20]]
        out.append((pname, mid, b_top_sc, o_top_sc, ow_top_sc, b_sids, o_sids))
    return out
"""
(TMP / "c3_worker.py").write_text(WORKER_CODE)


def main():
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
                inf = official_info(r.smiles)
                if inf:
                    matches.setdefault(p, {})[inf[1]] = inf
        truth = {}
        for mid, pins in obs.items():
            common = set.intersection(*(set(matches.get(p, {}).keys()) for p in pins))
            assert len(common) == 1
            truth[mid] = matches[pins[0]][next(iter(common))]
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
                        matches.setdefault(p, {})[inf[1]] = inf
        truth = {}
        for mid, pins in obs.items():
            st_rank = stock_rank_map[mid]
            sets = [set(matches.get(p, {}).keys()) for p in pins if p in matches]
            cik = next(iter(set.intersection(*sets))) if sets and len(set.intersection(*sets)) == 1 else None
            if cik is not None:
                truth[mid] = matches[[p for p in pins if cik in matches.get(p, {})][0]][cik]
            elif st_rank > 0:
                truth[mid] = official_info(panel_stock["riken80"][mid][st_rank - 1])
            else:
                truth[mid] = ("", "", float("nan"), "")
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
    log("Bound 471 truth info")

    panel_qspecs = {p: {} for p in PANEL_ORDER}
    for pname in PANEL_ORDER:
        for mid, g in panel_queries[pname].groupby("molecule_id", sort=False):
            scans = []
            for r in g.itertuples(index=False):
                ad = ac2.normalize_adduct(r.adduct) or str(r.adduct)
                m, it = ac2.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
                if len(m) >= 3:
                    scans.append((ad, float(r.precursor_mz), m, it))
            panel_qspecs[pname][mid] = scans

    # Build baseline 3-source library & open-msms library
    log("Building lib_base_no_e180...")
    lib_base = ac2.library_from_parquet(str(train_pq), skip_libs=("enveda-180",), include_ext=True, input_root=str(INPUT))
    log("Built lib_base_no_e180:", lib_base.source_stats)

    open_dir = find_dir("casmi-open-msms-spectra")
    open_df = pd.read_parquet(open_dir / "public_spectra.parquet", columns=["source", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "smiles", "canon_ik14", "exact_mass"])

    def build_open_lib(df_sub: pd.DataFrame) -> ac2.Library:
        sidx, aidx = {}, {}
        smiles, masses_l, prec, struct, add, mzl, itl = [], [], [], [], [], [], []
        offs = [0]
        ad_col = [ac2.normalize_adduct(a) for a in df_sub["adduct"].tolist()]
        pr_col = df_sub["precursor_mz"].tolist()
        mz_col = df_sub["ms2_mzs"].tolist()
        it_col = df_sub["ms2_normalized_intensities"].tolist()
        sm_col = df_sub["smiles"].tolist()
        ik_col = df_sub["canon_ik14"].tolist()
        mw_col = df_sub["exact_mass"].tolist()
        for ad, pr, mzs, its, smi, ik, mw in zip(ad_col, pr_col, mz_col, it_col, sm_col, ik_col, mw_col):
            if ad is None or ad not in ac2.ADDUCT_MASS:
                continue
            m, it = ac2.top_peaks(mzs, its, float(pr))
            if len(m) < 3:
                continue
            s = sidx.get(ik)
            if s is None:
                s = sidx[ik] = len(sidx)
                smiles.append(str(smi))
                masses_l.append(float(mw))
            a = aidx.setdefault(ad, len(aidx))
            prec.append(float(pr))
            struct.append(s)
            add.append(a)
            mzl.append(m)
            itl.append(it)
            offs.append(offs[-1] + len(m))
        structs_df = pd.DataFrame({"ik14": list(sidx), "smiles": smiles, "mass": masses_l})
        return ac2.Library(
            np.array(prec, dtype=np.float64), np.array(struct, dtype=np.int32), np.array(add, dtype=np.int16),
            np.array(offs, dtype=np.int64), np.concatenate(mzl), np.concatenate(itl),
            structs_df, aidx, source_stats={"total_specs": len(prec), "total_structs": len(sidx)},
        )

    lib_open_all = build_open_lib(open_df)
    lib_open_nomb = build_open_lib(open_df[open_df["source"].astype(str).str.lower() != "massbank"])
    log("Built open libs:", lib_open_all.source_stats, lib_open_nomb.source_stats)

    # Vectorized mass pre-filter (<0.1s!) before canonicalizing matching base structs
    tm_arr = np.sort(np.unique(np.asarray([t[2] for p in PANEL_ORDER for t in truths[p].values() if math.isfinite(t[2])], dtype=np.float64)))
    base_canon_to_sids = collections.defaultdict(set)
    base_iks = lib_base.structs["ik14"].tolist()
    base_masses = lib_base.structs["mass"].to_numpy(dtype=np.float64)
    base_smis = lib_base.structs["smiles"].tolist()
    idx_tm = np.searchsorted(tm_arr, base_masses)
    near_tm = np.zeros(len(base_masses), dtype=bool)
    for off_i in (-1, 0):
        ii = np.clip(idx_tm + off_i, 0, len(tm_arr) - 1)
        near_tm |= np.isfinite(base_masses) & (np.abs(base_masses - tm_arr[ii]) <= 0.1)
    for idx_s, ik in enumerate(base_iks):
        base_canon_to_sids[ik].add(idx_s)
    for idx_s in np.flatnonzero(near_tm):
        inf = official_info(base_smis[int(idx_s)])
        if inf:
            base_canon_to_sids[inf[1]].add(int(idx_s))

    open_all_ik_to_sid = {ik: i for i, ik in enumerate(lib_open_all.structs["ik14"].tolist())}
    open_nomb_ik_to_sid = {ik: i for i, ik in enumerate(lib_open_nomb.structs["ik14"].tolist())}

    def _pack(lib):
        return {
            "prec": lib.prec, "struct": lib.struct, "adduct": lib.adduct,
            "off": lib.off, "mz": lib.mz, "it": lib.it,
            "mass": lib.structs["mass"].to_numpy(dtype=np.float64),
            "add_codes": lib.add_codes, "by_adduct": lib.by_adduct,
        }

    # Save plain-numpy-dict libs pickle for 4-core spawn workers
    import pickle
    lib_pkl = TMP / "libs.pkl"
    with open(lib_pkl, "wb") as f:
        pickle.dump({"lib_base": _pack(lib_base), "lib_open_all": _pack(lib_open_all), "lib_open_nomb": _pack(lib_open_nomb)}, f, protocol=pickle.HIGHEST_PROTOCOL)

    tasks = []
    for pname in PANEL_ORDER:
        mids = sorted(panel_stock[pname])
        o_map = open_nomb_ik_to_sid if pname == "mb110" else open_all_ik_to_sid
        for idx_m, mid in enumerate(mids):
            t_raw, t_canon, _, _ = truths[pname][mid]
            ex_base = set(base_canon_to_sids.get(t_raw, set())) | set(base_canon_to_sids.get(t_canon, set()))
            ex_open = set()
            if t_raw in o_map:
                ex_open.add(o_map[t_raw])
            if t_canon in o_map:
                ex_open.add(o_map[t_canon])
            tasks.append((pname, mid, panel_qspecs[pname][mid], panel_qspecs[pname][mids[(idx_m + 1) % len(mids)]], ex_base, ex_open))

    n_w = min(4, os.cpu_count() or 4)
    chunks = [tasks[i::n_w] for i in range(n_w)]
    log(f"Dispatching {len(tasks)} Class-3 queries across {n_w} spawn workers...")
    sys.path.insert(0, str(TMP))
    import c3_worker
    results = []
    with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn"), initializer=c3_worker.init_worker, initargs=(str(lib_pkl),)) as pool:
        for res_c in pool.map(c3_worker.run_chunk, chunks):
            results.extend(res_c)
    log(f"Finished {len(results)} Class-3 queries!")

    def morgan_sim(s1: str, s2: str) -> float:
        m1, m2 = Chem.MolFromSmiles(s1), Chem.MolFromSmiles(s2)
        if m1 is None or m2 is None:
            return 0.0
        return float(DataStructs.TanimotoSimilarity(_M2.GetFingerprint(m1), _M2.GetFingerprint(m2)))

    c3_results = {p: collections.Counter() for p in PANEL_ORDER}
    tanis = {"base": [], "open_new": []}
    for pname, mid, b_sc, o_sc, ow_sc, b_sids, o_sids in results:
        cp = c3_results[pname]
        cp["base_has_donor_50"] += int(b_sc >= 0.50)
        cp["base_has_donor_60"] += int(b_sc >= 0.60)
        cp["base_has_donor_70"] += int(b_sc >= 0.70)
        cp["open_has_donor_50"] += int(o_sc >= 0.50)
        cp["open_has_donor_60"] += int(o_sc >= 0.60)
        cp["open_has_donor_70"] += int(o_sc >= 0.70)
        cp["union_has_donor_50"] += int(max(b_sc, o_sc) >= 0.50)
        cp["union_has_donor_60"] += int(max(b_sc, o_sc) >= 0.60)
        cp["union_has_donor_70"] += int(max(b_sc, o_sc) >= 0.70)
        cp["new_donor_when_base_none_50"] += int(b_sc < 0.50 and o_sc >= 0.50)
        cp["new_donor_when_base_none_60"] += int(b_sc < 0.60 and o_sc >= 0.60)
        cp["open_beats_base_top_sc"] += int(o_sc > b_sc and o_sc >= 0.50)
        cp["open_wrong_has_donor_50"] += int(ow_sc >= 0.50)
        b_riks = {str(lib_base.structs["ik14"].iloc[s]) for s in b_sids}
        olib = lib_open_nomb if pname == "mb110" else lib_open_all
        o_riks = {str(olib.structs["ik14"].iloc[s]) for s in o_sids}
        cp["new_unique_donor_ik14_top20"] += len(o_riks - b_riks)
        t_smi = truths[pname][mid][3]
        if t_smi:
            if b_sids and b_sc >= 0.50:
                tanis["base"].append(morgan_sim(t_smi, str(lib_base.structs["smiles"].iloc[b_sids[0]])))
            if o_sids and o_sc >= 0.50 and o_sc > b_sc:
                tanis["open_new"].append(morgan_sim(t_smi, str(olib.structs["smiles"].iloc[o_sids[0]])))

    c3_dicts = {p: dict(c3_results[p]) for p in PANEL_ORDER}
    def sum_dicts(dmap, keys):
        out = collections.Counter()
        for k in keys:
            out.update(dmap[k])
        return dict(out)

    report = {
        "status": "COMPLETE_A1_CLASS3_TURBO",
        "lib_base_stats": lib_base.source_stats,
        "lib_open_all_stats": lib_open_all.source_stats,
        "lib_open_nomb_stats": lib_open_nomb.source_stats,
        "class3_per_panel": c3_dicts,
        "class3_total_471": sum_dicts(c3_dicts, PANEL_ORDER),
        "class3_e217": sum_dicts(c3_dicts, ("e180121", "e18096")),
        "c3_donor_tanimoto": {
            k: {"n": len(v), "mean": round(float(np.mean(v)), 4) if v else None, "frac_ge_05": round(float(np.mean(np.array(v) >= 0.5)), 4) if v else None}
            for k, v in tanis.items()
        },
        "elapsed_s": round(time.time() - T0, 2),
    }
    (OUT / "a1_class3_turbo.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    log("DONE a1_class3_turbo:", json.dumps(report["class3_total_471"]))


if __name__ == "__main__":
    main()
'''


def build(out_dir: Path, owner: str = "qingyu1232", slug: str = "enveda-075-phase6-a1-class3-turbo") -> dict:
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
    return {"id": meta["id"], "run_bytes": len(entry), "out_dir": str(out_dir)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.out), indent=2))
