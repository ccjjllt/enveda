"""Strict Zero-Leak 5-Panel (N=471 + E217) Codex #1 Evaluation for Scorer v92-GraphSpec.

Runs on either Kaggle, Colab T4 or CPU after training completes. Replays the Phase-6A
candidate lists with matched v90 baselines and evaluates:
  1) Scorer v92-GraphSpec standalone in Codex #1 (eta=0, rho=0.0 / 1.0 + wrong control)
  2) 2-way ensemble with v90_benchmark (strictly zero-leak across ALL 471 & E217)
  3) 3-way ensemble with v91 + v90_benchmark (471 & E217)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.compute as _pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
SOV_DIR = HERE.parent / "sovereign_v92"
PANEL_ORDER = ("e180121", "e18096", "pluskal64", "riken80", "mb110")
PANEL_SPECS = {
    "e180121": {"mount_substr": "e180121-v80-source-held", "cases": 121},
    "e18096": {"mount_substr": "e18096-v80-source-held", "cases": 96},
    "pluskal64": {"mount_substr": "pluskal-v80-source-held", "cases": 64},
    "riken80": {"mount_substr": "riken-pc-guard-v80-archive", "cases": 80},
    "mb110": {"mount_substr": "0511-mb110-native-top5", "cases": 110},
}
VT_RULE = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1, "strat": "notrestpos", "fill": [3, 8], "cmp1": True}


def _find_dir(root: Path, substr: str) -> Path:
    hits = sorted([p for p in root.rglob("*") if p.is_dir() and substr.lower() in str(p).lower()], key=lambda x: len(x.parts))
    assert hits, f"Dir not found: {substr} under {root}"
    return hits[0]


def _find_file(root: Path, mount_substr: str, filename: str) -> Path:
    hits = sorted([p for p in root.rglob(filename) if mount_substr.lower() in str(p).lower()], key=lambda x: len(x.parts))
    assert hits, f"File {filename} under {mount_substr} not found under {root}"
    return hits[0]


def _read_csv_rankings(path: Path) -> dict[str, list[str]]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    column = "smiles" if "smiles" in df.columns else "predictions"
    if df["molecule_id"].duplicated().any():
        raise ValueError(f"Duplicate molecule IDs in {path}")
    return {mid: [s for s in pred.split(";") if s][:25] for mid, pred in zip(df["molecule_id"], df[column])}


def _read_ice_queries(path: Path) -> pd.DataFrame:
    rows = []
    for item in json.loads(path.read_bytes()):
        for index, scan in enumerate(item["spectra"], 1):
            rows.append(dict(molecule_id=str(item["mid"]), spectrum_id=f"{item['mid']}_{index:02d}",
                             ms2_mzs=scan["mz"], ms2_normalized_intensities=scan["it"],
                             adduct=scan.get("adduct") or "", ionization_mode=scan.get("mode") or "",
                             instrument_type=scan.get("instrument") or "", precursor_mz=float(scan["prec"]),
                             collision_energy_ev=scan.get("ce_ev") or []))
    return pd.DataFrame(rows)


def _vt_merge_aligned(tower: list[str], orig_before: list[str], rec: dict | None, rule: dict) -> list[str]:
    L = list(tower[:25])
    if rec is None or not rec.get("smiles"):
        return L
    sd = rec["fz_std"] if rec.get("fz_std", 0) > 1e-8 else 1.0
    m = {s: (f - rec["fz_mean"]) / sd for s, f in zip(rec["smiles"], rec["fz"]) if f is not None}
    ls = set(L)
    new = sorted([(s, z) for s, z in m.items() if s not in ls], key=lambda x: -x[1])
    if not new:
        return L
    om = {s: f for s, f in zip(rec["smiles"], rec["fz"])}
    tfz = [om.get(s) for s in L]
    tz = [((f - rec["fz_mean"]) / sd if f is not None else -50.0) for f in tfz]
    out, i, j, n = [], 0, 0, 0
    while (i < len(L) or j < len(new)) and len(out) < 25:
        c = rule.get("c1", rule["c"]) if not out else rule["c"]
        if j < len(new) and n < rule["kmax"] and len(out) + 1 >= rule["pmin"] and (i >= len(L) or new[j][1] > tz[i] + c):
            out.append(new[j][0])
            j += 1
            n += 1
        elif i < len(L):
            out.append(L[i])
            i += 1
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


def _bounded_tanh2_list(vals: list[float | None]) -> list[float] | None:
    if not vals or any(v is None or not math.isfinite(float(v)) for v in vals):
        return None
    arr = np.asarray([float(v) for v in vals], dtype=np.float64)
    sd = float(arr.std(ddof=0))
    if not math.isfinite(sd) or sd <= 1e-8:
        return None
    z = (arr - float(arr.mean())) / sd
    return [float(2.0 * math.tanh(0.5 * zi)) for zi in z]


def _load_v90_scorer(bundle_dir: Path, checkpoint: str, device: str):
    names = ("features_v90", "model_v90", "inference_v90")
    previous = {name: sys.modules.get(name) for name in names}
    try:
        for name in names:
            path = bundle_dir / f"{name}.py"
            module_key = f"_eval5_{abs(hash(str(bundle_dir)))}_{name}"
            spec = importlib.util.spec_from_file_location(module_key, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_key] = module
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return module.ScorerV90(bundle_dir, checkpoint=checkpoint, device=device)
    finally:
        for name, original in previous.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


def run_eval5(bundle_dir: Path, checkpoint: str, eval_root: Path, out_json: Path, device: str = "cuda", v91_bundle: Path | None = None):
    t0 = time.time()
    if str(SOV_DIR) not in sys.path:
        sys.path.insert(0, str(SOV_DIR))
    import h1n1_shortlist
    import sdr_disagreement
    import vt_analog_agree
    import xfm_bayes_post

    gl_pkg = str(_find_file(eval_root, "casmi26-glacier", "gl_fuse.py").parent)
    if gl_pkg not in sys.path:
        sys.path.insert(0, gl_pkg)
    import gl_fuse

    seal_path = _find_file(eval_root, "5panel-postpipe-blind", "five_panel_blind_seal.json")
    seal = json.loads(seal_path.read_bytes())
    feat_gz = seal_path.with_name(seal["features_file"])
    if feat_gz.is_file():
        with gzip.open(feat_gz, "rb") as f:
            blind_doc = json.loads(f.read().decode("utf-8"))
    else:
        blind_doc = json.loads(seal_path.with_name(seal["features_file"].removesuffix(".gz")).read_bytes().decode("utf-8"))
    panels_blind = blind_doc["panels"]

    panel_data: dict[str, dict[str, Any]] = {}
    all_smis: set[str] = set()
    for pname in PANEL_ORDER:
        spec = PANEL_SPECS[pname]
        pdir = _find_dir(eval_root, spec["mount_substr"])
        before = _read_csv_rankings(pdir / "submission_before_vt.csv")
        stock = _read_csv_rankings(pdir / "koushik_stock.csv")
        if len(stock) != spec["cases"]:
            raise ValueError(f"{pname} expected {spec['cases']} queries, got {len(stock)}")
        vt_records = json.loads((pdir / "vt_lists.json").read_bytes()) if (pdir / "vt_lists.json").is_file() else {}
        ice_out = json.loads((pdir / "ice_work/ice_out.json").read_bytes()) if (pdir / "ice_work/ice_out.json").is_file() else {}
        gl_out = json.loads((pdir / "gl_work/gl_out.json").read_bytes()) if (pdir / "gl_work/gl_out.json").is_file() else {}
        vtchk_routed = {mid for mid, rec in panels_blind[pname].items() if rec["meta"].get("vtchk_routed")}
        ev_df = pd.read_parquet(pdir / "frozen_candidate_evidence.parquet", columns=["molecule_id", "smiles"])
        ev_df["molecule_id"] = ev_df["molecule_id"].astype(str)
        ev_smiles = {str(m): set(g["smiles"].astype(str).tolist()) for m, g in ev_df.groupby("molecule_id", sort=False)}
        if (pdir / "effective_query_spectra.parquet").is_file():
            qdf = pd.read_parquet(pdir / "effective_query_spectra.parquet")
        else:
            qdf = _read_ice_queries(pdir / "ice_work/ice_in.json")
        qdf["molecule_id"] = qdf["molecule_id"].astype(str)
        q_records = {str(m): g.to_dict("records") for m, g in qdf.groupby("molecule_id", sort=False)}
        for mid in stock:
            all_smis.update(before[mid])
            all_smis.update(stock[mid])
            all_smis.update((vt_records.get(mid) or {}).get("smiles", [])[:25])
            all_smis.update(ev_smiles.get(mid, set()))
        panel_data[pname] = dict(
            before=before, stock=stock, vt_records=vt_records, ice_out=ice_out, gl_out=gl_out,
            vtchk_routed=vtchk_routed, ev_smiles=ev_smiles, qdf=qdf, q_records=q_records,
        )

    _taut = rdMolStandardize.TautomerEnumerator()
    smi_digest, smi_taut_ik14, smi_formula = {}, {}, {}
    for s in sorted(all_smis):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            smi_digest[s] = "INVALID:" + hashlib.sha256(s.encode()).hexdigest()[:16]
            smi_taut_ik14[s] = ""
            smi_formula[s] = ""
            continue
        smi_formula[s] = CalcMolFormula(mol)
        m_can = Chem.Mol(mol)
        Chem.RemoveStereochemistry(m_can)
        can = _taut.Canonicalize(m_can)
        ik14 = Chem.MolToInchiKey(can)[:14] or ""
        heavy = {}
        for a in can.GetAtoms():
            sym = a.GetSymbol()
            if sym != "H":
                heavy[sym] = heavy.get(sym, 0) + 1
        payload = json.dumps([ik14, sorted(heavy.items())], separators=(",", ":")).encode()
        smi_digest[s] = hashlib.sha256(payload).hexdigest()
        smi_taut_ik14[s] = ik14

    def official_digest_and_scaf(smiles: str):
        mol = Chem.MolFromSmiles(str(smiles))
        assert mol is not None, smiles
        Chem.RemoveStereochemistry(mol)
        can = _taut.Canonicalize(mol)
        ik14 = Chem.MolToInchiKey(can)[:14]
        heavy = {}
        for a in can.GetAtoms():
            sym = a.GetSymbol()
            if sym != "H":
                heavy[sym] = heavy.get(sym, 0) + 1
        dig = hashlib.sha256(json.dumps([ik14, sorted(heavy.items())], separators=(",", ":")).encode()).hexdigest()
        core = MurckoScaffold.GetScaffoldForMol(can)
        if core.GetNumAtoms():
            gen = MurckoScaffold.MakeScaffoldGeneric(core)
            scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(gen), isomericSmiles=False) or ik14
        else:
            scaf = f"ACYCLIC:{ik14}"
        return dig, scaf

    # Score Scorer v92-GraphSpec (real + circular +1 wrong control) across all 471 cases
    v92_scorer = _load_v90_scorer(bundle_dir, checkpoint, device)
    v91_scorer = _load_v90_scorer(v91_bundle, "best_validation_model.pt", device) if v91_bundle else None
    v92_real, v92_wrong = {p: {} for p in PANEL_ORDER}, {p: {} for p in PANEL_ORDER}
    v91_real, v91_wrong = {p: {} for p in PANEL_ORDER}, {p: {} for p in PANEL_ORDER}
    cand_unions = {p: {} for p in PANEL_ORDER}

    for pname in PANEL_ORDER:
        pd_p = panel_data[pname]
        mids = sorted(pd_p["stock"].keys())
        for idx_m, mid in enumerate(mids):
            w_mid = mids[(idx_m + 1) % len(mids)]
            cu = list(dict.fromkeys(
                list(pd_p["before"][mid]) + list(pd_p["stock"][mid])
                + list((pd_p["vt_records"].get(mid) or {}).get("smiles", [])[:25])
                + list(pd_p["ev_smiles"].get(mid, set()))
            ))
            cand_unions[pname][mid] = cu
            sr_r = v92_scorer.score_candidates(pd_p["q_records"][mid], cu)
            sr_w = v92_scorer.score_candidates(pd_p["q_records"][w_mid], cu)
            v92_real[pname][mid] = {s: float(v) for s, v in zip(cu, sr_r) if np.isfinite(v)}
            v92_wrong[pname][mid] = {s: float(v) for s, v in zip(cu, sr_w) if np.isfinite(v)}
            if v91_scorer is not None:
                r91 = v91_scorer.score_candidates(pd_p["q_records"][mid], cu)
                w91 = v91_scorer.score_candidates(pd_p["q_records"][w_mid], cu)
                v91_real[pname][mid] = {s: float(v) for s, v in zip(cu, r91) if np.isfinite(v)}
                v91_wrong[pname][mid] = {s: float(v) for s, v in zip(cu, w91) if np.isfinite(v)}

    # Load truths (identical to run_phase6a_5panel_cpu.py)
    compact = _find_file(eval_root, "casmi26-e180-not-in-train", "e180_not_in_train.parquet")
    train_pq = _find_file(eval_root, "enveda-CASMI26-molecule-id-mass-spectra", "train.parquet")

    def _peak_sig(prec, mzs, its):
        m = np.asarray(mzs, dtype="<f8")
        it = np.asarray(its, dtype="<f8")
        if not math.isfinite(float(prec)) or float(prec) <= 0 or len(m) < 3 or m.shape != it.shape:
            return None
        h = hashlib.sha256(np.asarray(float(prec), dtype="<f8").tobytes())
        h.update(m.tobytes())
        h.update(it.tobytes())
        return h.hexdigest()

    def _bind_e180(mount: str):
        qdf = panel_data[mount]["qdf"]
        obs, wanted = {}, set()
        for mid, g in qdf.groupby("molecule_id", sort=False):
            pins = [_peak_sig(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
            obs[str(mid)] = pins
            wanted.update(pins)
        cdf = pd.read_parquet(compact, columns=["adduct", "mode", "precursor_mz", "mzs", "intensities", "smiles"])
        matches = {}
        for r in cdf.itertuples():
            if r.adduct != "[M+H]+" or r.mode != "positive":
                continue
            p = _peak_sig(r.precursor_mz, r.mzs, r.intensities)
            if p in wanted:
                dig, scaf = official_digest_and_scaf(r.smiles)
                matches.setdefault(p, {})[dig] = scaf
        truth = {}
        for mid, pins in obs.items():
            common = set.intersection(*(set(matches.get(p, {})) for p in pins))
            if len(common) != 1:
                raise ValueError(f"Expected a single E180 identity for {mount}/{mid}, got {len(common)}")
            digest = next(iter(common))
            truth[mid] = (digest, matches[pins[0]][digest])
        return truth

    nh_rows = json.loads(_find_file(eval_root, "native-head-training-roster-labels", "native_head_training_labels.json").read_bytes())
    pluskal_truth = {str(r["molecule_id"]): official_digest_and_scaf(r["truth_smiles"]) for r in nh_rows if r.get("source") == "pluskal_ms2"}
    mb_df = pd.read_parquet(_find_file(eval_root, "external-massbank-202611", "labels.parquet"), columns=["molecule_id", "truth_smiles"])
    mb_truth = {str(r.molecule_id): official_digest_and_scaf(r.truth_smiles) for r in mb_df.itertuples(index=False)}

    # RIKEN truth binding
    rk_obs, rk_wanted = {}, set()
    for mid, g in panel_data["riken80"]["qdf"].groupby("molecule_id", sort=False):
        pins = [_peak_sig(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
        rk_obs[str(mid)] = pins
        rk_wanted.update(pins)
    score_csv = pd.read_csv(_find_file(eval_root, "riken-pc-guard-blind-score", "pc_guard_blind_score_rows.csv"))
    stock_rk = {str(r.molecule_id): (int(r.stock), str(r.scaffold)) for r in score_csv.itertuples()}
    rk_matches = {}
    pf = pq.ParquetFile(train_pq)
    for b in pf.iter_batches(batch_size=65536, columns=["ingest_lib", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "normalized_smiles"]):
        mask = _pc.equal(b.column("ingest_lib"), "riken")
        if not _pc.any(mask).as_py():
            continue
        bf = b.filter(mask)
        for prec, mz, it, smi in zip(bf.column("precursor_mz").to_pylist(), bf.column("ms2_mzs").to_pylist(), bf.column("ms2_normalized_intensities").to_pylist(), bf.column("normalized_smiles").to_pylist()):
            p = _peak_sig(prec, mz, it)
            if p in rk_wanted:
                dig, scaf = official_digest_and_scaf(smi)
                rk_matches.setdefault(p, {})[dig] = scaf
    rk_truth = {}
    for mid, pins in rk_obs.items():
        st_rank, st_scaf = stock_rk[mid]
        sets = [set(rk_matches.get(p, {}).keys()) for p in pins if p in rk_matches]
        dig = next(iter(set.intersection(*sets))) if sets and len(set.intersection(*sets)) == 1 else None
        if dig is None and st_rank > 0:
            dig = panels_blind["riken80"][mid]["slates"]["stock"][st_rank - 1]
        rk_truth[mid] = (dig if dig is not None else f"UNMATCHED_MISS:{mid}", st_scaf)

    truths = {
        "e180121": _bind_e180("e180121"),
        "e18096": _bind_e180("e18096"),
        "pluskal64": pluskal_truth,
        "riken80": rk_truth,
        "mb110": mb_truth,
    }

    # H1N1 priors for D4b / D3c compatibility
    v4g_dir = _find_dir(eval_root, "attributed-v4g-reproduction-assets")
    pop_dir = _find_dir(eval_root, "pubchem-popularity-prior")
    pool_file = sorted(v4g_dir.rglob("pool_meta.parquet"), key=lambda p: len(str(p)))[0]
    ann_file = sorted([p for p in pop_dir.rglob("pubchemlite_annotations.parquet") if (p.parent / "pool_lsid.npy").is_file()], key=lambda p: len(str(p)))[0]
    mass_mod = h1n1_shortlist._load_mass_module(v4g_dir)
    wanted_h1n1 = {smi_taut_ik14[s] for s in all_smis if smi_taut_ik14.get(s)}
    h1n1_priors = h1n1_shortlist.catalogue(pool_file, ann_file, wanted_h1n1)
    h1n1_neutral = {}
    for pname in PANEL_ORDER:
        qdf = panel_data[pname]["qdf"]
        nm = mass_mod.neutral_mass(qdf["precursor_mz"], qdf["adduct"])
        h1n1_neutral[pname] = pd.DataFrame({"molecule_id": qdf["molecule_id"].astype(str), "neutral": nm}).groupby("molecule_id").neutral.median().dropna().to_dict()

    def _run_arm(mode: str, eta: float = 0.0, rho: float = 1.0, w92: float = 1.0, w90: float = 0.0, w91: float = 0.0, h1n1_s: float = 0.0, wrong: bool = False):
        rows_471 = []
        for pname in PANEL_ORDER:
            pd_p = panel_data[pname]
            mids = sorted(pd_p["stock"].keys())
            for idx_m, mid in enumerate(mids):
                w_mid = mids[(idx_m + 1) % len(mids)]
                b_rec = panels_blind[pname][mid]
                lib_max = float(b_rec["meta"].get("library_max") or 0.0)
                apex_hit = bool(b_rec["meta"].get("apex_hit"))
                orig_bef = pd_p["before"][mid]
                sl = list(orig_bef)
                rec = pd_p["vt_records"].get(mid)
                if pname != "mb110":
                    if mid in pd_p["vtchk_routed"] and rec is not None:
                        sl = _vt_merge_aligned(sl, orig_bef, rec, VT_RULE)
                else:
                    sl = list(pd_p["stock"][mid])
                sl = vt_analog_agree.vt_tail_restore_list(sl, orig_bef, cutoff=4, key_fn=lambda s: smi_taut_ik14.get(s) or None)
                pre_29b = list(sl)
                if h1n1_s > 0.0 and lib_max < 0.80 and not apex_hit:
                    nm_use = h1n1_neutral[pname].get(w_mid if wrong else mid)
                    h_rows = [(smi_formula.get(s, ""), *h1n1_priors.get(smi_taut_ik14.get(s, ""), (0, 0, 0, 0, 0))) for s in sl]
                    ord_h = h1n1_shortlist.evidence_order(h_rows, nm_use, "formula_consensus", scale=h1n1_s)
                    sl = [sl[i] for i in ord_h]
                ice_m = pd_p["ice_out"].get(w_mid if wrong else mid, {})
                gl_m = pd_p["gl_out"].get(w_mid if wrong else mid, {})
                fms = [smi_formula.get(s, "") for s in sl]
                if ice_m or gl_m:
                    order = gl_fuse.rerank_multi(sl, None, [1.0 / (i + 1.0) for i in range(len(sl))], fms, [ice_m or {}, gl_m or {}], [0.5, 0.5], top_n=25, min_covered=2)
                    sl = [sl[i] for i in order]
                if mode != "bedrock":
                    v92_m = v92_wrong[pname][mid] if wrong else v92_real[pname][mid]
                    v90_raw = panels_blind[pname][mid]["cands"]
                    v90_sk = "v90_w" if wrong else "v90"
                    v90_m = {s: float((v90_raw.get(smi_digest.get(s, "")) or {}).get(v90_sk)) for s in cand_unions[pname][mid] if (v90_raw.get(smi_digest.get(s, "")) or {}).get(v90_sk) is not None}
                    v91_m = (v91_wrong[pname][mid] if wrong else v91_real[pname][mid]) if v91_scorer is not None else {}

                    # Build blended discriminative dict over sl
                    b92 = _bounded_tanh2_list([v92_m.get(s) for s in sl])
                    b90 = _bounded_tanh2_list([v90_m.get(s) for s in sl])
                    b91 = _bounded_tanh2_list([v91_m.get(s) for s in sl]) if v91_m else None
                    blend_map = {}
                    for i, s in enumerate(sl):
                        val = 0.0
                        w_sum = 0.0
                        if b92 is not None and w92 > 0:
                            val += w92 * b92[i]
                            w_sum += w92
                        if b90 is not None and w90 > 0:
                            val += w90 * b90[i]
                            w_sum += w90
                        if b91 is not None and w91 > 0:
                            val += w91 * b91[i]
                            w_sum += w91
                        if w_sum > 0:
                            blend_map[s] = val / w_sum

                    sl, _ = xfm_bayes_post.apply_unified_xfm_bayes(
                        sl, pre_29b, [smi_formula.get(s, "") for s in sl],
                        library_max=lib_max, apex_hit=apex_hit,
                        v1_scores=blend_map, v2_scores=None,
                        ice_m=ice_m, gl_m=gl_m, eta=0.0, rho=rho, r1_margin=math.log(2.0),
                    )
                t_dig, _ = truths[pname][mid]
                digs = []
                seen_d = set()
                for s in sl:
                    dg = smi_digest.get(s)
                    if dg and dg not in seen_d:
                        seen_d.add(dg)
                        digs.append(dg)
                digs = digs[:25]
                r = (digs.index(t_dig) + 1) if t_dig in digs else 0
                rows_471.append((pname, mid, r, (1.0 / r) if r > 0 else 0.0, int(r == 1)))
        df = pd.DataFrame(rows_471, columns=["panel", "mid", "rank", "mrr25", "top1"])
        e217 = df[df["panel"].isin(["e180121", "e18096"])]
        return {
            "all_471_mrr25": round(float(df["mrr25"].mean()), 6),
            "e217_mrr25": round(float(e217["mrr25"].mean()), 6),
            "e217_top1": int(e217["top1"].sum()),
            "per_panel": {p: round(float(df[df["panel"] == p]["mrr25"].mean()), 6) for p in PANEL_ORDER},
        }

    arms = {
        "00_bedrock_exp355": _run_arm("bedrock"),
        "ref_v90_bench_rho10": _run_arm("xfm", rho=1.0, w92=0.0, w90=1.0),
        "ref_v90_D4b": _run_arm("xfm", rho=1.0, w92=0.0, w90=1.0, h1n1_s=1.0),
        "v92_standalone_rho0": _run_arm("xfm", rho=0.0, w92=1.0, w90=0.0),
        "v92_standalone_rho10": _run_arm("xfm", rho=1.0, w92=1.0, w90=0.0),
        "v92_standalone_WRONG": _run_arm("xfm", rho=1.0, w92=1.0, w90=0.0, wrong=True),
        "ens_v92_50_v90_50_rho10": _run_arm("xfm", rho=1.0, w92=0.50, w90=0.50),
        "ens_v92_50_v90_50_D4b": _run_arm("xfm", rho=1.0, w92=0.50, w90=0.50, h1n1_s=1.0),
        "ens_v92_50_v90_50_WRONG": _run_arm("xfm", rho=1.0, w92=0.50, w90=0.50, wrong=True),
    }
    if v91_scorer is not None:
        arms["ens_3way_v92_35_v91_45_v90_20_D3c"] = _run_arm("xfm", rho=1.0, w92=0.35, w91=0.45, w90=0.20, h1n1_s=1.0)
        arms["ens_3way_v92_35_v91_45_v90_20_WRONG"] = _run_arm("xfm", rho=1.0, w92=0.35, w91=0.45, w90=0.20, h1n1_s=1.0, wrong=True)

    out_doc = {"status": "EVAL5_COMPLETE", "elapsed_s": round(time.time() - t0, 2), "arms": arms}
    out_json.write_text(json.dumps(out_doc, indent=2) + "\n")
    print("EVAL5_DONE:", json.dumps(out_doc, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best_validation_model.pt")
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--v91-bundle", type=Path, default=None)
    a = ap.parse_args()
    run_eval5(a.bundle, a.checkpoint, a.eval_root, a.out, device=a.device, v91_bundle=a.v91_bundle)
