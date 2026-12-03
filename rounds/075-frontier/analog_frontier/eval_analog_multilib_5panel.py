"""5-Panel Zero-Leak Head-to-Head Evaluation: Analog v1 (train-only) vs v2 (3-source open donor library).

Runs on `jiyujia` 4-core CPU (`enable_gpu: false`, `enable_internet: false`) across all 5 zero-leak panels
(N = 471: Pluskal64=64, RIKEN80=80, MB110=110, E180121=121, E18096=96).

Strict zero-leakage protocol:
  - Every query excludes its OWN structure (`raw ik14` AND RDKit 2026.03.3 tautomer-canonical `ik14`)
    from BOTH `lib_v1` and `lib_v2` via `exclude_structs`, simulating Class-3 unseen molecules.
  - Compares `v1` (train.parquet skip enveda-180) vs `v2` (+ NIST-clean MassBank-harmonized MS2
    + NIST-clean GNPS-full with linear intensity `ext_in**2`).
  - Measures Recall@200, Recall@25, Top-5, Top-1, MRR@25 (with 4000-draw scaffold-clustered 95% CIs),
    VT overlap rate & true-structure VT×Analog agreement hits, downstream `_vt_agree` (V66AG Cell 32)
    MRR@25 delta, and projected 400-query single-core & 4-core wall-clock runtime (< 18 min gate).
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import multiprocessing as mp
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.compute as _pc
import pyarrow.parquet as pq

T0 = time.time()
PANEL_ORDER = ("pluskal64", "riken80", "mb110", "e180121", "e18096")
PANEL_MOUNTS = {
    "e180121": ("e180121-v80-source-held", 121),
    "e18096": ("e18096-v80-source-held", 96),
    "pluskal64": ("pluskal-v80-source-held", 64),
    "riken80": ("riken-pc-guard-v80-archive", 80),
    "mb110": ("0511-mb110-native-top5", 110),
}
VT_RULE = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1, "strat": "notrestpos", "fill": [3, 8], "cmp1": True}
AGREE_W = 0.5
AGREE_MIN_PRED = -1.0
AGREE_DIRECT_TAU = 0.80
ANALOG_DUMP_K = 200


def log(*args: Any) -> None:
    print(f"[{time.time() - T0:7.1f}s]", *args, flush=True)


def find_dir(root: Path, substr: str) -> Path:
    hits = sorted(
        {p.resolve() for p in root.rglob("*") if p.is_dir() and substr.lower() in p.name.lower()},
        key=lambda p: len(p.parts),
    )
    assert hits, f"Mount dir not found: {substr}"
    return hits[0]


def find_file(root: Path, substr: str, filename: str) -> Path:
    hits = sorted(
        [p for p in root.rglob(filename) if not substr or substr.lower() in str(p).lower()],
        key=lambda p: (len(p.parts), str(p)),
    )
    assert hits, f"File {filename} not found under {substr}"
    return hits[0]


def find_all(root: Path, pattern: str) -> list[Path]:
    hits = sorted(root.rglob(pattern), key=lambda p: (len(p.parts), str(p)))
    assert hits, f"Pattern not found: {pattern}"
    return hits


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
                    collision_energy_ev=list(scan.get("ce_ev") or []),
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


def official_mol_info(smiles: str, taut) -> dict[str, str]:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(str(smiles))
    assert mol is not None, smiles
    raw_ik14 = Chem.MolToInchiKey(mol)[:14]
    formula = rdMolDescriptors.CalcMolFormula(mol)
    m2 = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m2)
    can = taut.Canonicalize(m2)
    canon_ik14 = Chem.MolToInchiKey(can)[:14]
    heavy = {}
    for a in can.GetAtoms():
        sym = a.GetSymbol()
        if sym != "H":
            heavy[sym] = heavy.get(sym, 0) + 1
    payload = json.dumps([canon_ik14, sorted(heavy.items())], separators=(",", ":")).encode()
    dig = hashlib.sha256(payload).hexdigest()
    core = MurckoScaffold.GetScaffoldForMol(can)
    if core.GetNumAtoms():
        gen = MurckoScaffold.MakeScaffoldGeneric(core)
        scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(gen), isomericSmiles=False) or canon_ik14
    else:
        scaf = f"ACYCLIC:{canon_ik14}"
    return {
        "smiles": str(smiles),
        "raw_ik14": raw_ik14,
        "canon_ik14": canon_ik14,
        "formula": formula,
        "digest": dig,
        "scaffold": scaf,
    }


def vt_merge(tower: list[str], d: dict, rule: dict) -> list[str]:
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


def bind_all_panel_truths(input_root: Path, panel_data: dict[str, dict], train_parquet: Path, taut) -> dict[str, dict[str, dict]]:
    compact = find_file(input_root, "casmi26-e180-not-in-train", "e180_not_in_train.parquet")
    cdf = pd.read_parquet(compact, columns=["adduct", "mode", "precursor_mz", "mzs", "intensities", "smiles"])

    def _bind_e180(pname: str) -> dict[str, dict]:
        qdf = panel_data[pname]["qdf"]
        obs, wanted = {}, set()
        for mid, g in qdf.groupby("molecule_id", sort=False):
            pins = [peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
            obs[str(mid)] = pins
            wanted.update(pins)
        matches: dict[str, dict[str, dict]] = {}
        for r in cdf.itertuples():
            if r.adduct != "[M+H]+" or r.mode != "positive":
                continue
            p = peak_signature(r.precursor_mz, r.mzs, r.intensities)
            if p in wanted:
                info = official_mol_info(r.smiles, taut)
                matches.setdefault(p, {})[info["digest"]] = info
        truth = {}
        for mid, pins in obs.items():
            common = set.intersection(*(set(matches.get(p, {}).keys()) for p in pins))
            assert len(common) == 1, f"{pname}/{mid}: common={len(common)}"
            dig = next(iter(common))
            truth[mid] = matches[pins[0]][dig]
        return truth

    def _bind_pluskal() -> dict[str, dict]:
        p = find_file(input_root, "native-head-training-roster-labels", "native_head_training_labels.json")
        rows = json.loads(p.read_bytes())
        truth = {}
        for r in rows:
            if r.get("source") == "pluskal_ms2":
                truth[str(r["molecule_id"])] = official_mol_info(r["truth_smiles"], taut)
        assert len(truth) == 64, len(truth)
        return truth

    def _bind_mb110() -> dict[str, dict]:
        p = find_file(input_root, "external-massbank-202611", "labels.parquet")
        df = pd.read_parquet(p, columns=["molecule_id", "truth_smiles"])
        truth = {str(r.molecule_id): official_mol_info(r.truth_smiles, taut) for r in df.itertuples(index=False)}
        assert len(truth) == 110, len(truth)
        return truth

    def _bind_riken() -> dict[str, dict]:
        qdf = panel_data["riken80"]["qdf"]
        stock = panel_data["riken80"]["stock"]
        obs, wanted = {}, set()
        for mid, g in qdf.groupby("molecule_id", sort=False):
            pins = [peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
            obs[str(mid)] = pins
            wanted.update(pins)
        score_csv = pd.read_csv(find_file(input_root, "riken-pc-guard-blind-score", "pc_guard_blind_score_rows.csv"))
        stock_rank_map = {str(r.molecule_id): (int(r.stock), str(r.scaffold)) for r in score_csv.itertuples()}

        pf = pq.ParquetFile(train_parquet)
        matches: dict[str, dict[str, dict]] = {}
        for b in pf.iter_batches(
            batch_size=65536,
            columns=["ingest_lib", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "normalized_smiles"],
        ):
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
                    info = official_mol_info(smi, taut)
                    matches.setdefault(p, {})[info["digest"]] = info
        truth = {}
        for mid, pins in obs.items():
            st_rank, st_scaf = stock_rank_map[mid]
            sets = [set(matches.get(p, {}).keys()) for p in pins if p in matches]
            info = None
            if sets:
                common = set.intersection(*sets)
                if len(common) == 1:
                    dig = next(iter(common))
                    for p in pins:
                        if p in matches and dig in matches[p]:
                            info = matches[p][dig]
                            break
            if info is None and st_rank > 0:
                info = official_mol_info(stock[mid][st_rank - 1], taut)
            if info is None:
                info = {
                    "smiles": "",
                    "raw_ik14": f"UNMATCHED_{mid}",
                    "canon_ik14": f"UNMATCHED_{mid}",
                    "formula": "",
                    "digest": f"UNMATCHED_{mid}",
                    "scaffold": st_scaf,
                }
            truth[mid] = info
        assert len(truth) == 80, len(truth)
        return truth

    return {
        "e180121": _bind_e180("e180121"),
        "e18096": _bind_e180("e18096"),
        "pluskal64": _bind_pluskal(),
        "riken80": _bind_riken(),
        "mb110": _bind_mb110(),
    }


def build_self_exclude_map(lib, cases: list[dict[str, Any]], taut) -> dict[str, set[int]]:
    """Map uid -> set of library struct indices matching the query's raw_ik14 OR tautomer-canonical ik14."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    raw_ik_to_sids: dict[str, list[int]] = collections.defaultdict(list)
    for sid, ik in enumerate(lib.structs.ik14.tolist()):
        raw_ik_to_sids[str(ik)].append(sid)

    # Mass bucket lookup to catch any tautomer in lib with a different raw ik14 (same neutral mass within 1 mDa)
    masses = lib.structs.mass.to_numpy()
    order = np.argsort(np.where(np.isfinite(masses), masses, -1.0))
    sorted_m = np.where(np.isfinite(masses), masses, -1.0)[order]

    smiles_arr = lib.structs.smiles.tolist()
    canon_cache: dict[int, str] = {}

    def _lib_canon(sid: int) -> str:
        c = canon_cache.get(sid)
        if c is None:
            m = Chem.MolFromSmiles(smiles_arr[sid])
            if m is not None:
                try:
                    m2 = Chem.Mol(m)
                    Chem.RemoveStereochemistry(m2)
                    c = Chem.MolToInchiKey(taut.Canonicalize(m2))[:14]
                except Exception:
                    c = str(lib.structs.ik14[sid])
            else:
                c = str(lib.structs.ik14[sid])
            canon_cache[sid] = c
        return c

    excl: dict[str, set[int]] = {}
    for case in cases:
        uid = case["uid"]
        tr = case["truth"]
        sids: set[int] = set(raw_ik_to_sids.get(tr["raw_ik14"], ()))
        sids.update(raw_ik_to_sids.get(tr["canon_ik14"], ()))
        if tr["smiles"]:
            m = Chem.MolFromSmiles(tr["smiles"])
            if m is not None:
                from rdkit.Chem.Descriptors import ExactMolWt
                mw = float(ExactMolWt(m))
                lo = int(np.searchsorted(sorted_m, mw - 0.002))
                hi = int(np.searchsorted(sorted_m, mw + 0.002))
                for sid in order[lo:hi]:
                    si = int(sid)
                    if si in sids:
                        continue
                    ms = Chem.MolFromSmiles(smiles_arr[si])
                    if ms is not None and rdMolDescriptors.CalcMolFormula(ms) == tr["formula"]:
                        if _lib_canon(si) == tr["canon_ik14"]:
                            sids.add(si)
        excl[uid] = sids
    return excl


# Globals for fork-based 4-core worker evaluation (ZERO lightgbm in workers or before fork!)
_E_LIB = None
_E_BITS = None
_E_FEATS: list[str] = []
_E_QSPECS: dict[str, list] = {}
_E_LOGITS: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_E_EXCL: dict[str, set[int]] = {}

_EW_CACHE: dict = {}


def _eval_worker_init() -> None:
    global _EW_CACHE
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    _EW_CACHE = {}


def _eval_one_case_feats(uid: str) -> dict[str, Any]:
    """Generate analog candidates and 19 features only (LightGBM scoring runs in parent after pool closes)."""
    global _EW_CACHE
    import analog_core_v2 as ac2

    tq0 = time.perf_counter()
    q = _E_QSPECS.get(uid, [])
    excl = _E_EXCL.get(uid, set())
    if not q:
        return {"uid": uid, "query_s": 0.0, "direct_excl": 0.0, "n_nb": 0, "n_cands": 0, "f": None}

    dm_excl, _ = ac2.direct_match(_E_LIB, q, exclude_structs=excl)
    nb = ac2.neighbours(_E_LIB, q, exclude_structs=excl)
    cands = ac2.generate_candidates(_E_LIB, nb) if nb else None
    if cands is None or cands.empty:
        return {
            "uid": uid,
            "query_s": round(time.perf_counter() - tq0, 4),
            "direct_excl": float(dm_excl),
            "n_nb": len(nb),
            "n_cands": 0,
            "f": None,
        }

    if len(_EW_CACHE) > 20000:
        _EW_CACHE.clear()
    f = ac2.features(cands, q, frag_cache=_EW_CACHE)
    z = _E_LOGITS.get(uid)
    f = ac2.add_fp_features(f, z[0] if z else None, z[1] if z else None, _E_BITS)
    keep_cols = ["ik14", "smiles"] + _E_FEATS
    return {
        "uid": uid,
        "query_s": round(time.perf_counter() - tq0, 4),
        "direct_excl": float(dm_excl),
        "n_nb": len(nb),
        "n_cands": int(len(f)),
        "f": f[keep_cols],
    }


def score_raw_outputs_in_parent(
    raw_map: dict[str, dict[str, Any]],
    cases: list[dict[str, Any]],
    booster,
    feats: list[str],
    path_codes: list[str],
    taut,
) -> dict[str, dict[str, Any]]:
    """Run LightGBM Booster.predict strictly in parent process after all forked pools have exited."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    truth_by_uid = {c["uid"]: c["truth"] for c in cases}
    out: dict[str, dict[str, Any]] = {}
    for uid, rec in raw_map.items():
        f = rec["f"]
        if f is None or f.empty:
            out[uid] = {
                "uid": uid,
                "query_s": rec["query_s"],
                "direct_excl": rec["direct_excl"],
                "n_nb": rec["n_nb"],
                "n_cands": 0,
                "rank": 0,
                "top200": {},
            }
            continue
        tp0 = time.perf_counter()
        X = f[feats].copy()
        X["path_code"] = pd.Categorical(X["path_code"], categories=path_codes)
        preds = booster.predict(X)
        pred_s = time.perf_counter() - tp0

        f_s = f[["ik14", "smiles"]].copy()
        f_s["pred"] = preds
        f_s = f_s.sort_values("pred", ascending=False, kind="mergesort")
        top = f_s.drop_duplicates("ik14").head(ANALOG_DUMP_K)

        tr = truth_by_uid[uid]
        hit_rank = 0
        for r_i, (ck, cs) in enumerate(zip(top["ik14"].tolist(), top["smiles"].tolist()), 1):
            if ck == tr["raw_ik14"] or ck == tr["canon_ik14"]:
                hit_rank = r_i
                break
            if tr["formula"]:
                m = Chem.MolFromSmiles(cs)
                if m is not None and rdMolDescriptors.CalcMolFormula(m) == tr["formula"]:
                    try:
                        m2 = Chem.Mol(m)
                        Chem.RemoveStereochemistry(m2)
                        if Chem.MolToInchiKey(taut.Canonicalize(m2))[:14] == tr["canon_ik14"]:
                            hit_rank = r_i
                            break
                    except Exception:
                        pass

        top200 = {str(k): float(p) for k, p in zip(top["ik14"].tolist(), top["pred"].tolist())}
        out[uid] = {
            "uid": uid,
            "query_s": round(float(rec["query_s"]) + pred_s, 4),
            "direct_excl": rec["direct_excl"],
            "n_nb": rec["n_nb"],
            "n_cands": rec["n_cands"],
            "rank": int(hit_rank),
            "top_pred": float(top["pred"].iloc[0]),
            "top200": top200,
        }
    return out


def bootstrap_paired_delta(
    items_a: list[tuple[str, float]],
    items_b: list[tuple[str, float]],
    n_boot: int = 4000,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Scaffold-clustered paired bootstrap CI for mean(A - B)."""
    diffs_by_scaf: dict[str, list[float]] = collections.defaultdict(list)
    for (sc, va), (_, vb) in zip(items_a, items_b):
        diffs_by_scaf[sc].append(va - vb)
    keys = sorted(diffs_by_scaf.keys())
    sums = np.array([sum(diffs_by_scaf[k]) for k in keys], dtype=np.float64)
    cnts = np.array([len(diffs_by_scaf[k]) for k in keys], dtype=np.float64)
    delta = float(sums.sum() / max(1.0, cnts.sum()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = sums[idx].sum(axis=1) / np.maximum(1.0, cnts[idx].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "delta": round(delta, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "n_scaffolds": len(keys),
        "p_boot_gt0": round(float((boots > 0.0).mean()), 4),
    }


def summarize_variant(
    cases: list[dict[str, Any]],
    res_map: dict[str, dict[str, Any]],
    panel_data: dict[str, dict],
    taut,
) -> tuple[dict[str, Any], list[tuple[str, float]], list[tuple[str, float]], list[tuple[str, float]]]:
    """Summarize standalone Analog metrics, VT overlap, and downstream _vt_agree MRR@25."""
    # Helper to compute official digest for a SMILES (cached)
    dig_cache: dict[str, str] = {}

    def _dig(s: str) -> str:
        d = dig_cache.get(s)
        if d is None:
            try:
                d = official_mol_info(s, taut)["digest"]
            except Exception:
                d = ""
            dig_cache[s] = d
        return d

    def _rr25_slate(sl: list[str], t_dig: str) -> float:
        for i, s in enumerate(sl[:25], 1):
            if _dig(s) == t_dig:
                return 1.0 / i
        return 0.0

    by_panel: dict[str, list[dict]] = collections.defaultdict(list)
    for c in cases:
        by_panel[c["panel"]].append(c)

    panel_summaries = {}
    all_analog_mrr: list[tuple[str, float]] = []
    all_stock_mrr: list[tuple[str, float]] = []
    all_agree_mrr: list[tuple[str, float]] = []

    def _agg(sub_cases: list[dict]) -> dict[str, Any]:
        n = len(sub_cases)
        n_cands_pos = 0
        rec200 = rec25 = top5 = top1 = 0
        mrr25_sum = 0.0
        tot_query_s = 0.0
        n_cands_list = []
        vt_active_n = 0
        vt_mol_overlap = 0
        vt_cand_overlaps = []
        vt_truth_in_vt = 0
        vt_truth_in_both = 0
        stock_mrr_sum = 0.0
        agree_mrr_sum = 0.0
        agree_changed = 0
        agree_top1_changed = 0
        agree_helped = 0
        agree_hurt = 0

        for c in sub_cases:
            uid = c["uid"]
            pname = c["panel"]
            mid = c["mid"]
            tr = c["truth"]
            r = res_map[uid]
            tot_query_s += float(r["query_s"])
            if r["n_cands"] > 0:
                n_cands_pos += 1
                n_cands_list.append(r["n_cands"])
            rk = int(r["rank"])
            rr = (1.0 / rk) if (1 <= rk <= 25) else 0.0
            if 1 <= rk <= 200:
                rec200 += 1
            if 1 <= rk <= 25:
                rec25 += 1
            if 1 <= rk <= 5:
                top5 += 1
            if rk == 1:
                top1 += 1
            mrr25_sum += rr

            # VT overlap & exact V66AG Cell 32 _vt_agree simulation
            pd_p = panel_data[pname]
            stock_sl = pd_p["stock"][mid]
            before_sl = pd_p["before"][mid]
            vt_rec = pd_p["vt_records"].get(mid)
            lib_max = float(pd_p["lib_max"].get(mid, 0.0))
            st_rr = _rr25_slate(stock_sl, tr["digest"])
            ag_rr = st_rr

            top200 = r["top200"]
            good_analog = {k: p for k, p in top200.items() if p >= AGREE_MIN_PRED}

            if vt_rec is not None and vt_rec.get("smiles"):
                vt_active_n += 1
                vkeys = vt_rec["keys"]
                ov = sum(1 for k in vkeys if k in good_analog)
                if ov > 0:
                    vt_mol_overlap += 1
                vt_cand_overlaps.append(ov)
                truth_in_vt = (tr["raw_ik14"] in vkeys) or (tr["canon_ik14"] in vkeys)
                if truth_in_vt:
                    vt_truth_in_vt += 1
                    if (tr["raw_ik14"] in good_analog) or (tr["canon_ik14"] in good_analog):
                        vt_truth_in_both += 1

                # Apply exact V66AG Cell 32 _vt_agree rule when pipeline library_max < 0.80 & VT acted
                if lib_max < AGREE_DIRECT_TAU and vt_merge(before_sl, vt_rec, VT_RULE) == stock_sl:
                    bonus = [
                        (AGREE_W * (1.0 + max(-3.0, min(3.0, good_analog[k])) / 3.0)) if k in good_analog else 0.0
                        for k in vkeys
                    ]
                    if any(bonus):
                        s2 = [s + b for s, b in zip(vt_rec["s"], bonus)]
                        order = sorted(range(len(s2)), key=lambda i: -s2[i])
                        d2 = dict(
                            vt_rec,
                            smiles=[vt_rec["smiles"][i] for i in order],
                            keys=[vt_rec["keys"][i] for i in order],
                            s=[s2[i] for i in order],
                        )
                        merged = vt_merge(before_sl, d2, VT_RULE)
                        if merged != stock_sl:
                            agree_changed += 1
                            if merged[0] != stock_sl[0]:
                                agree_top1_changed += 1
                        ag_rr = _rr25_slate(merged, tr["digest"])
                        if ag_rr > st_rr + 1e-9:
                            agree_helped += 1
                        elif ag_rr < st_rr - 1e-9:
                            agree_hurt += 1

            stock_mrr_sum += st_rr
            agree_mrr_sum += ag_rr
            if sub_cases is cases:
                scaf = f"{pname}:{tr['scaffold']}"
                all_analog_mrr.append((scaf, rr))
                all_stock_mrr.append((scaf, st_rr))
                all_agree_mrr.append((scaf, ag_rr))

        return {
            "n": n,
            "n_with_cands": n_cands_pos,
            "mean_n_cands": round(float(np.mean(n_cands_list)), 1) if n_cands_list else 0.0,
            "hits_top1": top1,
            "hits_top5": top5,
            "hits_rec25": rec25,
            "hits_rec200": rec200,
            "top1": round(top1 / max(1, n), 6),
            "top5": round(top5 / max(1, n), 6),
            "recall25": round(rec25 / max(1, n), 6),
            "recall200": round(rec200 / max(1, n), 6),
            "mrr25": round(mrr25_sum / max(1, n), 6),
            "sum_single_core_query_s": round(tot_query_s, 2),
            "mean_single_core_query_s": round(tot_query_s / max(1, n), 4),
            "vt_active": vt_active_n,
            "vt_mol_overlap_n": vt_mol_overlap,
            "vt_mol_overlap_rate": round(vt_mol_overlap / max(1, vt_active_n), 5),
            "vt_cand_overlap_mean": round(float(np.mean(vt_cand_overlaps)), 3) if vt_cand_overlaps else 0.0,
            "vt_truth_in_vt": vt_truth_in_vt,
            "vt_truth_in_both_analog_and_vt": vt_truth_in_both,
            "stock_mrr25": round(stock_mrr_sum / max(1, n), 6),
            "vt_agree_mrr25": round(agree_mrr_sum / max(1, n), 6),
            "vt_agree_delta_vs_stock": round((agree_mrr_sum - stock_mrr_sum) / max(1, n), 6),
            "vt_agree_changed": agree_changed,
            "vt_agree_top1_changed": agree_top1_changed,
            "vt_agree_helped": agree_helped,
            "vt_agree_hurt": agree_hurt,
        }

    for pname in PANEL_ORDER:
        panel_summaries[pname] = _agg(by_panel[pname])
    overall = _agg(cases)
    return {"overall": overall, "by_panel": panel_summaries}, all_analog_mrr, all_stock_mrr, all_agree_mrr


def main() -> None:
    global _E_LIB, _E_BITS, _E_FEATS, _E_QSPECS, _E_LOGITS, _E_EXCL

    input_root = Path("/kaggle/input")
    work = Path("/tmp/analog_v2_eval_work")
    work.mkdir(parents=True, exist_ok=True)
    src_dir = Path(__file__).resolve().parent
    out_dir = Path("/kaggle/working")

    os.environ["NUMBA_CACHE_DIR"] = str(work / "numba_cache")
    (work / "numba_cache").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(src_dir))

    # NOTE: Do NOT import lightgbm until AFTER all fork() worker pools finish (prevents libgomp fork deadlock!)
    from rdkit import RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize
    import analog_core_v2 as ac2
    import frag_rescore as fr

    RDLogger.DisableLog("rdApp.*")
    assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
    taut = rdMolStandardize.TautomerEnumerator()
    log(f"ENV RDKit={rdBase.rdkitVersion} | CPUs={os.cpu_count()}")

    # Locate required inputs
    train_parquet = find_file(input_root, "enveda-casmi26", "train.parquet")
    model_path = find_file(input_root, "", "analog_ranker_ours.txt")
    fpnet_py = find_file(input_root, "casmi26-v3-models", "fpnet.py")
    code_dir = fpnet_py.parent.parent
    ab_paths = find_all(input_root, "casmi26-v3-models/fpnet_*.pt")
    assert len(ab_paths) == 2, ab_paths
    fold0_pt = find_file(input_root, "fold-safe-fpnet", "fpnet_fold0.pt")
    bits = np.load(find_file(input_root, "casmi26-v2-pool", "fp_bits.npy"))

    feats = list(ac2.FEATS) + list(ac2.FP_FEATS)
    assert len(feats) == 19, feats
    log(f"Ranker located (deferred load post-fork): {model_path} ({model_path.stat().st_size:,} bytes), feats={len(feats)}")

    # 1. Load all 5 zero-leak panels & bind ground truths
    panel_data: dict[str, dict] = {}
    all_spec_rows = []
    qspecs_map: dict[str, list] = {}

    for pname in PANEL_ORDER:
        substr, expected_n = PANEL_MOUNTS[pname]
        pdir = find_dir(input_root, substr)
        before = read_csv_rankings(pdir / "submission_before_vt.csv")
        stock = read_csv_rankings(pdir / "koushik_stock.csv")
        assert len(stock) == expected_n, f"{pname}: {len(stock)} != {expected_n}"
        vt_records = json.loads((pdir / "vt_lists.json").read_bytes()) if (pdir / "vt_lists.json").is_file() else {}
        ev_df = pd.read_parquet(pdir / "frozen_candidate_evidence.parquet")
        ev_df["molecule_id"] = ev_df["molecule_id"].astype(str)
        ev_lib = ev_df.groupby("molecule_id")["library_max"].max().to_dict() if "library_max" in ev_df.columns else {}
        actions_doc = json.loads((pdir / "pc_guard_blind_actions.json").read_bytes()) if (pdir / "pc_guard_blind_actions.json").is_file() else {}
        prov_doc = json.loads((pdir / "final_top5_c41_provenance.json").read_bytes()) if (pdir / "final_top5_c41_provenance.json").is_file() else {}
        prov_lib = prov_doc.get("library") or {}
        lib_max_map = {}
        for mid in stock:
            if mid in actions_doc and actions_doc[mid].get("library_max") is not None:
                lm = float(actions_doc[mid]["library_max"])
            elif mid in prov_lib and prov_lib[mid] is not None:
                lm = float(prov_lib[mid])
            else:
                lm = float(ev_lib.get(mid, 0.0) or 0.0)
            lib_max_map[mid] = lm if math.isfinite(lm) else 0.0

        if (pdir / "effective_query_spectra.parquet").is_file():
            qdf = pd.read_parquet(pdir / "effective_query_spectra.parquet")
        else:
            qdf = query_parquet_from_ice_in(pdir / "ice_work/ice_in.json")
        qdf["molecule_id"] = qdf["molecule_id"].astype(str)
        panel_data[pname] = {
            "before": before,
            "stock": stock,
            "vt_records": vt_records,
            "lib_max": lib_max_map,
            "qdf": qdf,
        }
        if "base_peak_intensity" in qdf.columns:
            qdf_sorted = qdf.sort_values("base_peak_intensity", ascending=False, kind="mergesort")
        else:
            qdf_sorted = qdf
        for r in qdf_sorted.itertuples(index=False):
            uid = f"{pname}::{r.molecule_id}"
            m_tp, i_tp = ac2.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if len(m_tp) >= 3:
                ad_norm = ac2.normalize_adduct(r.adduct) or str(r.adduct)
                qspecs_map.setdefault(uid, []).append((ad_norm, float(r.precursor_mz), m_tp, i_tp))
            ce = getattr(r, "collision_energy_ev", None)
            if ce is None:
                ce_clean = []
            else:
                arr = np.atleast_1d(np.asarray(ce, dtype=float))
                ce_clean = [float(x) for x in arr if math.isfinite(x)]
            all_spec_rows.append(
                {
                    "molecule_id": uid,
                    "adduct": str(r.adduct),
                    "ionization_mode": str(r.ionization_mode),
                    "precursor_mz": float(r.precursor_mz),
                    "ms2_mzs": np.asarray(r.ms2_mzs, dtype=np.float64),
                    "ms2_normalized_intensities": np.asarray(r.ms2_normalized_intensities, dtype=np.float64),
                    "collision_energy_ev": ce_clean,
                }
            )

    truths = bind_all_panel_truths(input_root, panel_data, train_parquet, taut)
    cases = []
    for pname in PANEL_ORDER:
        for mid in sorted(panel_data[pname]["stock"].keys()):
            uid = f"{pname}::{mid}"
            cases.append({"uid": uid, "panel": pname, "mid": mid, "truth": truths[pname][mid]})
    log(f"Loaded all 5 panels: total_cases={len(cases)}, specs={len(all_spec_rows):,}")

    # 2. Compute FPNet logits ONCE for all 471 cases BEFORE fork
    q_pq = work / "panel5_spectra.parquet"
    pd.DataFrame(all_spec_rows).to_parquet(q_pq, index=False)
    t_fp = time.time()
    fp_npz = work / "panel5_logits.npz"
    cmd = [
        sys.executable,
        str(src_dir / "analog_fpnet.py"),
        str(q_pq),
        str(fp_npz),
        str(code_dir),
        str(fold0_pt),
        *[str(p) for p in ab_paths],
    ]
    r_fp = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    fpnet_s = round(time.time() - t_fp, 2)
    assert r_fp.returncode == 0, f"analog_fpnet failed:\n{r_fp.stdout}\n{r_fp.stderr}"
    z = np.load(fp_npz)
    logits = {str(k): (a.astype(np.float32), b.astype(np.float32)) for k, a, b in zip(z["keys"], z["ab"], z["f0"])}
    log(f"FPNet logits computed for {len(logits)}/{len(cases)} panel cases in {fpnet_s}s")

    # Warm up numba before fork
    ac2._FPG.clear()
    _ = fr.warmup()
    ac2.warmup_numba()

    _E_BITS = bits
    _E_FEATS = feats
    _E_QSPECS = qspecs_map
    _E_LOGITS = logits

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    # Phase A: Run BOTH v1 and v2 candidate generation + 19-feature extraction in 4-core fork pools
    # (zero LightGBM loaded before fork -> zero libgomp fork deadlock!)
    raw_arm_runs: dict[str, dict[str, Any]] = {}
    for tag, inc in (("v1_train_only", False), ("v2_3source_open", True)):
        t_b = time.time()
        lib = ac2.library_from_parquet(
            str(train_parquet),
            skip_libs=("enveda-180",),
            include_ext=inc,
            input_root=str(input_root),
        )
        lib_build_s = round(time.time() - t_b, 2)
        lib_stats = dict(lib.source_stats)
        excl_map = build_self_exclude_map(lib, cases, taut)
        n_excl_nonzero = sum(1 for v in excl_map.values() if v)
        log(
            f"[{tag}] Library built in {lib_build_s}s: specs={len(lib.prec):,}, structs={len(lib.structs):,}, "
            f"self_excluded_queries={n_excl_nonzero}/{len(cases)}, stats={json.dumps(lib_stats)}"
        )

        _E_LIB = lib
        _E_EXCL = excl_map
        uids = [c["uid"] for c in cases]
        t_ev = time.time()
        ctx = mp.get_context("fork")
        n_workers = min(4, os.cpu_count() or 1)
        raw_map: dict[str, dict[str, Any]] = {}
        with ctx.Pool(processes=n_workers, initializer=_eval_worker_init) as pool:
            for done, res in enumerate(pool.imap_unordered(_eval_one_case_feats, uids, chunksize=2), 1):
                raw_map[res["uid"]] = res
                if done == 1 or done % 50 == 0 or done == len(uids):
                    log(f"[{tag}] Featurized {done}/{len(uids)} cases ({time.time() - t_ev:.1f}s)")
        eval_wall_s = round(time.time() - t_ev, 2)
        rss_gb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 3)

        _E_LIB = None
        del lib
        raw_arm_runs[tag] = {
            "include_ext": inc,
            "lib_build_s": lib_build_s,
            "eval_wall_4core_s": eval_wall_s,
            "self_excluded_queries": n_excl_nonzero,
            "library_stats": lib_stats,
            "rss_gb": rss_gb,
            "raw_map": raw_map,
        }

    # Phase B: Import LightGBM strictly AFTER all fork() pools have closed and score both arms in parent
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(model_path))
    assert booster.feature_name() == feats, f"Ranker feature mismatch: {booster.feature_name()} != {feats}"
    log(f"Loaded LightGBM {lgb.__version__} ranker post-fork cleanly; scoring v1 & v2...")

    results: dict[str, dict[str, Any]] = {}
    for tag, run_rec in raw_arm_runs.items():
        t_sc = time.time()
        res_map = score_raw_outputs_in_parent(run_rec["raw_map"], cases, booster, feats, ac2.PATH_CODES, taut)
        score_s = round(time.time() - t_sc, 2)
        log(f"[{tag}] Scored {len(res_map)} cases in parent in {score_s}s")
        summary, analog_mrr, stock_mrr, agree_mrr = summarize_variant(cases, res_map, panel_data, taut)
        lib_build_s = run_rec["lib_build_s"]
        eval_wall_s = run_rec["eval_wall_4core_s"]
        mean_q_s = summary["overall"]["mean_single_core_query_s"]
        # On production GPU notebook, analog_fpnet runs on CUDA (~20s for 400 mols)
        proj_400_gpu_nb_single_s = lib_build_s + 20.0 + mean_q_s * 400.0
        proj_400_full_cpu_single_s = lib_build_s + fpnet_s * (400.0 / len(cases)) + mean_q_s * 400.0
        proj_400_gpu_nb_4core_s = lib_build_s + 20.0 + (eval_wall_s + score_s) * (400.0 / len(cases))

        results[tag] = {
            "include_ext": run_rec["include_ext"],
            "lib_build_s": lib_build_s,
            "eval_wall_4core_s": eval_wall_s,
            "lgb_score_parent_s": score_s,
            "proj_400_single_core_min": round(proj_400_gpu_nb_single_s / 60.0, 2),
            "proj_400_full_cpu_single_core_min": round(proj_400_full_cpu_single_s / 60.0, 2),
            "proj_400_4core_min": round(proj_400_gpu_nb_4core_s / 60.0, 2),
            "self_excluded_queries": run_rec["self_excluded_queries"],
            "library_stats": run_rec["library_stats"],
            "summary": summary,
            "rss_gb": run_rec["rss_gb"],
            "_analog_mrr": analog_mrr,
            "_stock_mrr": stock_mrr,
            "_agree_mrr": agree_mrr,
        }

    v1 = results["v1_train_only"]
    v2 = results["v2_3source_open"]

    paired_analog = bootstrap_paired_delta(v2["_analog_mrr"], v1["_analog_mrr"])
    paired_agree_v2_vs_v1 = bootstrap_paired_delta(v2["_agree_mrr"], v1["_agree_mrr"])
    paired_agree_v1_vs_stock = bootstrap_paired_delta(v1["_agree_mrr"], v1["_stock_mrr"])
    paired_agree_v2_vs_stock = bootstrap_paired_delta(v2["_agree_mrr"], v2["_stock_mrr"])

    v1_ov = v1["summary"]["overall"]
    v2_ov = v2["summary"]["overall"]
    v2_strictly_better = (
        (v2_ov["mrr25"] > v1_ov["mrr25"])
        and (v2_ov["recall200"] >= v1_ov["recall200"])
        and (v2_ov["recall25"] >= v1_ov["recall25"])
    )
    under_18m = v2["proj_400_single_core_min"] < 18.0
    promote_v2 = bool(v2_strictly_better and under_18m)

    # Strip private arrays before JSON export
    for d in (v1, v2):
        for k in ("_analog_mrr", "_stock_mrr", "_agree_mrr"):
            d.pop(k, None)

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compliance": {
            "nist_free": True,
            "strict_self_exclusion_all_5_panels": True,
            "rdkit_version": rdBase.rdkitVersion,
            "ranker_model": model_path.name,
            "ranker_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        },
        "n_cases_total": len(cases),
        "panels": list(PANEL_ORDER),
        "fpnet_471_cpu_s": fpnet_s,
        "v1_train_only": v1,
        "v2_3source_open": v2,
        "paired_comparisons": {
            "analog_standalone_v2_minus_v1": paired_analog,
            "vt_agree_v2_minus_v1": paired_agree_v2_vs_v1,
            "vt_agree_v1_minus_stock": paired_agree_v1_vs_stock,
            "vt_agree_v2_minus_stock": paired_agree_v2_vs_stock,
        },
        "decision_gate": {
            "v2_strictly_better_standalone": v2_strictly_better,
            "v2_proj_400_single_core_min": v2["proj_400_single_core_min"],
            "v2_under_18min": under_18m,
            "promote_v2_bundle": promote_v2,
        },
        "total_s": round(time.time() - T0, 1),
    }

    out_path = out_dir / "analog_v2_multilib_eval.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log("DECISION_GATE:", json.dumps(report["decision_gate"]))
    log("PAIRED_COMPARISONS:", json.dumps(report["paired_comparisons"]))
    log("ANALOG_V2_EVAL_DONE")


if __name__ == "__main__":
    main()
