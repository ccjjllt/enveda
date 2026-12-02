"""Detached CPU Grader & Nested 5-Panel LOPO-CV Engine for Post-Pipeline Bayes Reranking & e004 Outsider Rescue.

Runs on `jiyujia` CPU with strictly detached ground-truth labels across all 5 strictly zero-leak
panels (N = 471: E180121=121, E18096=96, Pluskal64=64, RIKEN80=80, MB110=110).

Evaluates:
  1. Exact stock parity across all 5 panels + baseline progression (before -> stock -> vtchk -> vtchk_v90s2 -> vtchk_exp355 -> vtchk_v90s2_e1).
  2. Exact e004 Top-60 Outsider Oracle Recall@25 ceiling audit per channel, formula match, and v90 z_L separation (real vs wrong).
  3. Codex Ultra 11-arm + low-DOF comparator ablation under strict 5-panel Outer LOPO-CV (on both vtchk_v90s2_e1 and stock, pure zero-leak v90).
  4. Strict Nested 5-Panel LOPO-CV + Joint E180-Family Holdout (E180121+E18096 held out jointly) + 4000-draw scaffold-clustered 95% CIs + circular +1 wrong-spectrum negative controls + full RR attribution.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"

GRADE_RUNNER = r'''"""Detached 5-Panel (N=471) Grader, Oracle Audit, and Strict Nested LOPO-CV."""
import base64
import gzip
import hashlib
import json
import math
import subprocess
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as _pc
import pyarrow.parquet as pq

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
TMP = Path("/tmp/subf1_grade")
TMP.mkdir(parents=True, exist_ok=True)
PANEL_ORDER = ("e180121", "e18096", "pluskal64", "riken80", "mb110")
EXPECTED_STOCK = {
    "e180121": 0.698489,
    "e18096": 0.685066,
    "pluskal64": 0.822725,
    "riken80": 0.763226,
    "mb110": 0.306334,
}


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# 1. Install official RDKit 2026.03.3 wheel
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

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()

# 2. Materialize embedded post_pipeline_bayes_rescue.py
SRC_DIR = TMP / "src"
SRC_DIR.mkdir(parents=True, exist_ok=True)
(SRC_DIR / "post_pipeline_bayes_rescue.py").write_bytes(zlib.decompress(base64.b64decode(RESCUE_MOD_Z)))
sys.path.insert(0, str(SRC_DIR))
import post_pipeline_bayes_rescue as pbr


def find_file(mount_substr: str, filename: str) -> Path:
    hits = sorted(
        [p for p in INPUT.rglob(filename) if mount_substr.lower() in str(p).lower()],
        key=lambda p: len(p.parts),
    )
    assert hits, f"File {filename} not found in {mount_substr}"
    return hits[0]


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

    train_pq = sorted(INPUT.rglob("train.parquet"))
    matches = {}
    if train_pq:
        pf = pq.ParquetFile(train_pq[0])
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
            assert got == st_rank, f"RIKEN80 stock parity mismatch on {mid}: got={got} exp={st_rank}"
    return truth


def bind_mb110_truth():
    lbl_path = find_file("external-massbank-202611", "labels.parquet")
    df = pd.read_parquet(lbl_path, columns=["molecule_id", "truth_smiles"])
    truth = {}
    for r in df.itertuples(index=False):
        dig, scaf = official_digest_and_scaf(r.truth_smiles)
        truth[str(r.molecule_id)] = (dig, scaf)
    assert len(truth) == 110, len(truth)
    return truth


# 3. Verify blind seal & load features
seal_path = find_file(BLIND_MOUNT_SUBSTR, "five_panel_blind_seal.json")
seal_raw = seal_path.read_bytes()
actual_seal_sha = hashlib.sha256(seal_raw).hexdigest()
if EXPECTED_BLIND_SEAL_SHA:
    assert actual_seal_sha == EXPECTED_BLIND_SEAL_SHA, f"Seal SHA mismatch: {actual_seal_sha} != {EXPECTED_BLIND_SEAL_SHA}"
seal = json.loads(seal_raw)
assert seal["labels_mounted"] is False and seal["competition_submission"] is False
feat_path = seal_path.with_name(seal["features_file"])
if feat_path.is_file():
    assert hashlib.sha256(feat_path.read_bytes()).hexdigest() == seal["features_sha256"], "Features .gz SHA mismatch"
    with gzip.open(feat_path, "rb") as f:
        raw_bytes = f.read()
else:
    unpacked = seal_path.with_name(seal["features_file"].removesuffix(".gz"))
    assert unpacked.is_file(), f"Missing blind features: {feat_path} and {unpacked}"
    raw_bytes = unpacked.read_bytes()
if EXPECTED_RAW_JSON_SHA:
    assert hashlib.sha256(raw_bytes).hexdigest() == EXPECTED_RAW_JSON_SHA, "Raw JSON SHA mismatch"
blind_doc = json.loads(raw_bytes.decode("utf-8"))
panels_blind = blind_doc["panels"]
log(f"Loaded sealed blind features (sha={seal['features_sha256'][:12]}, cases={seal['total_cases']})")

# 4. Bind all 5 panel truths & assemble case records
compact = find_file("casmi26-e180-not-in-train", "e180_not_in_train.parquet")
truths = {
    "e180121": bind_e180_truth("e180121-v80-source-held", compact),
    "e18096": bind_e180_truth("e18096-v80-source-held", compact),
    "pluskal64": bind_pluskal_truth(),
    "riken80": bind_riken_truth(panels_blind["riken80"]),
    "mb110": bind_mb110_truth(),
}

cases_by_panel = {}
for pname in PANEL_ORDER:
    p_cases = []
    pb = panels_blind[pname]
    tr = truths[pname]
    assert set(pb.keys()) == set(tr.keys()), f"Roster mismatch on {pname}"
    for mid in sorted(pb.keys()):
        t_dig, scaf = tr[mid]
        rec = dict(pb[mid])
        rec["panel"] = pname
        rec["mid"] = mid
        rec["truth_digest"] = t_dig
        rec["scaffold"] = f"{pname}:{scaf}"
        p_cases.append(rec)
    cases_by_panel[pname] = p_cases
log("Bound all 5 panel truths:", {p: len(v) for p, v in cases_by_panel.items()})


def rr25(slate: list[str], t_dig: str) -> tuple[int, float]:
    if t_dig in slate[:25]:
        r = slate[:25].index(t_dig) + 1
        return r, 1.0 / r
    return 0, 0.0


def eval_rows_summary(rows: list[tuple], ctrl_rows: list[tuple] | None = None, n_boot: int = 4000, seed: int = 20261202) -> dict:
    # row = (uid, scaf, rank, mrr, top1, top5, rec25)
    n = len(rows)
    out = dict(
        n=n,
        mrr25=round(float(np.mean([r[3] for r in rows])), 6) if n else 0.0,
        top1=int(sum(r[4] for r in rows)),
        top5=int(sum(r[5] for r in rows)),
        recall25=int(sum(r[6] for r in rows)),
    )
    if ctrl_rows is not None and n:
        diffs_by_scaf = {}
        for a, c in zip(rows, ctrl_rows):
            diffs_by_scaf.setdefault(a[1], []).append(a[3] - c[3])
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
            delta_top1=int(out["top1"] - sum(r[4] for r in ctrl_rows)),
            delta_top5=int(out["top5"] - sum(r[5] for r in ctrl_rows)),
            delta_rec25=int(out["recall25"] - sum(r[6] for r in ctrl_rows)),
            improved=int(sum((a[3] - c[3]) > 1e-12 for a, c in zip(rows, ctrl_rows))),
            worsened=int(sum((a[3] - c[3]) < -1e-12 for a, c in zip(rows, ctrl_rows))),
            unique_scaffolds=len(keys),
        )
    return out


def make_rows_from_slates(cases: list[dict], slates_by_mid: dict[str, list[str]]) -> list[tuple]:
    rows = []
    for c in cases:
        sl = slates_by_mid[c["mid"]]
        r, m = rr25(sl, c["truth_digest"])
        rows.append((f"{c['panel']}:{c['mid']}", c["scaffold"], r, m, int(r == 1), int(0 < r <= 5), int(0 < r <= 25)))
    return rows


# === PART 1: EXACT STOCK PARITY & BASELINE PROGRESSION ===
SLATE_STAGES = ("before", "stock", "vtchk", "vtchk_v90s2", "vtchk_exp355", "vtchk_v90s2_e1")
stage_report = {"per_panel": {}, "pooled_471": {}}
pooled_stage_rows = {st: [] for st in SLATE_STAGES}

for pname in PANEL_ORDER:
    p_cases = cases_by_panel[pname]
    p_rows = {st: make_rows_from_slates(p_cases, {c["mid"]: c["slates"][st] for c in p_cases}) for st in SLATE_STAGES}
    st_mrr = float(np.mean([r[3] for r in p_rows["stock"]]))
    assert abs(st_mrr - EXPECTED_STOCK[pname]) < 1e-4, f"Stock MRR parity fail on {pname}: {st_mrr:.6f} vs {EXPECTED_STOCK[pname]}"
    stage_report["per_panel"][pname] = {st: eval_rows_summary(p_rows[st], p_rows["stock"] if st != "stock" else None) for st in SLATE_STAGES}
    for st in SLATE_STAGES:
        pooled_stage_rows[st].extend(p_rows[st])

for st in SLATE_STAGES:
    stage_report["pooled_471"][st] = eval_rows_summary(pooled_stage_rows[st], pooled_stage_rows["stock"] if st != "stock" else None)
log("PART 1 stock parity verified across all 5 panels! Pooled stock MRR@25:", stage_report["pooled_471"]["stock"]["mrr25"],
    "| vtchk_v90s2_e1:", stage_report["pooled_471"]["vtchk_v90s2_e1"]["mrr25"])


# === PART 2: EXACT e004 TOP-60 OUTSIDER ORACLE RECALL@25 CEILING AUDIT ===
def oracle_audit(slate_key: str, outsider_key: str, tau_lib: float = 0.80) -> dict:
    per_panel = {}
    all_cases = [c for p in PANEL_ORDER for c in cases_by_panel[p]]

    def _summarize_group(group: list[dict]) -> dict:
        n = len(group)
        n_unlocked = n_in_L = n_miss_L = n_in_O = n_in_O_unlocked = 0
        chan_hits = Counter()
        n_multi_ch = n_top1_fm = n_top5_fm = 0
        true_z_real, max_decoy_z_real, true_z_wrong, max_decoy_z_wrong = [], [], [], []
        true_rank_raw_v90, true_rank_prior, true_rank_comb = [], [], []

        for c in group:
            L = c["slates"][slate_key]
            O = c[outsider_key]
            t_dig = c["truth_digest"]
            meta = c["meta"]
            unlocked = (float(meta.get("library_max") or 0.0) < tau_lib) and (not bool(meta.get("apex_hit")))
            if unlocked:
                n_unlocked += 1
            if t_dig in L:
                n_in_L += 1
                continue
            n_miss_L += 1
            if t_dig in O:
                n_in_O += 1
                if unlocked:
                    n_in_O_unlocked += 1
                cand = c["cands"][t_dig]
                chs = [k for k in ("fo_r", "e2_r", "mt_r", "pc_r") if int(cand.get(k) or 0) > 0]
                for k in chs:
                    chan_hits[k] += 1
                if len(chs) >= 2:
                    n_multi_ch += 1
                l_fms = [str((c["cands"].get(d) or {}).get("fm") or "") for d in L]
                fm = str(cand.get("fm") or "")
                if fm and l_fms and fm == l_fms[0]:
                    n_top1_fm += 1
                if fm and fm in set(l_fms[:5]):
                    n_top5_fm += 1

                # z_L diagnostics on true outsider vs max decoy outsider (real & wrong)
                for sk, tz_l, dz_l in (("v90", true_z_real, max_decoy_z_real), ("v90_w", true_z_wrong, max_decoy_z_wrong)):
                    s_L = np.array([c["cands"][d].get(sk) if c["cands"][d].get(sk) is not None else np.nan for d in L], dtype=float)
                    if np.isfinite(s_L).all() and s_L.std(ddof=0) > 1e-8:
                        mu, sd = float(s_L.mean()), float(s_L.std(ddof=0))
                        vt = cand.get(sk)
                        if vt is not None and math.isfinite(float(vt)):
                            tz_l.append((float(vt) - mu) / sd)
                        dec_zs = []
                        for d in O:
                            if d == t_dig:
                                continue
                            dv = (c["cands"].get(d) or {}).get(sk)
                            if dv is not None and math.isfinite(float(dv)):
                                dec_zs.append((float(dv) - mu) / sd)
                        if dec_zs:
                            dz_l.append(max(dec_zs))

                # Rank of true outsider inside O by raw v90 vs channel-prior vs combined Cauchy score
                v_w = pbr._channel_prior_weights(L, O, c["cands"])
                o_v90 = [float((c["cands"].get(d) or {}).get("v90") if (c["cands"].get(d) or {}).get("v90") is not None else -1e9) for d in O]
                s_L = np.array([c["cands"][d].get("v90") if c["cands"][d].get("v90") is not None else np.nan for d in L], dtype=float)
                if np.isfinite(s_L).all() and s_L.std(ddof=0) > 1e-8:
                    mu, sd = float(s_L.mean()), float(s_L.std(ddof=0))
                    z_o = (np.asarray(o_v90) - mu) / sd
                    b_o = pbr.compute_bounded_llr(z_o, "cauchy")
                    comb_o = np.log(np.clip(v_w, 1e-12, 1.0)) + 0.8 * b_o
                    ti = O.index(t_dig)
                    true_rank_raw_v90.append(1 + int(sum(x > o_v90[ti] for x in o_v90)))
                    true_rank_prior.append(1 + int(sum(x > v_w[ti] for x in v_w)))
                    true_rank_comb.append(1 + int(sum(x > comb_o[ti] for x in comb_o)))

        def _stats(arr):
            if not arr:
                return None
            a = np.asarray(arr, dtype=float)
            return dict(n=len(a), mean=round(float(a.mean()), 3), median=round(float(np.median(a)), 3))

        p_in_O = (n_in_O_unlocked / n) if n else 0.0
        return dict(
            n=n,
            n_unlocked=n_unlocked,
            n_in_L=n_in_L,
            n_miss_L=n_miss_L,
            n_in_O_all=n_in_O,
            n_in_O_unlocked=n_in_O_unlocked,
            oracle_recall25_gain_unlocked=round(p_in_O, 5),
            headroom_mrr_at_slot1=round(p_in_O / 1.0, 5),
            headroom_mrr_at_slot2=round(p_in_O / 2.0, 5),
            headroom_mrr_at_slot6=round(p_in_O / 6.0, 5),
            channel_hits=dict(chan_hits),
            multi_channel_hits=n_multi_ch,
            top1_formula_match_hits=n_top1_fm,
            top5_formula_match_hits=n_top5_fm,
            true_outsider_zL_real=_stats(true_z_real),
            max_decoy_outsider_zL_real=_stats(max_decoy_z_real),
            true_outsider_zL_wrong=_stats(true_z_wrong),
            max_decoy_outsider_zL_wrong=_stats(max_decoy_z_wrong),
            true_rank_in_O_raw_v90=_stats(true_rank_raw_v90),
            true_rank_in_O_prior=_stats(true_rank_prior),
            true_rank_in_O_combined=_stats(true_rank_comb),
        )

    for p in PANEL_ORDER:
        per_panel[p] = _summarize_group(cases_by_panel[p])
    return dict(
        slate_key=slate_key,
        tau_lib=tau_lib,
        pooled_471=_summarize_group(all_cases),
        per_panel=per_panel,
    )


oracle_e1 = oracle_audit("vtchk_v90s2_e1", "outsiders_e1", tau_lib=0.80)
oracle_stock = oracle_audit("stock", "outsiders_stock", tau_lib=0.80)
log("PART 2 Oracle e004 Top-60 Audit (vtchk_v90s2_e1):", json.dumps(oracle_e1["pooled_471"]))


# === PART 3 & 4: STRICT 5-PANEL OUTER LOPO-CV, NESTED LOPO-CV, JOINT E180 HOLDOUT, WRONG-SPECTRUM CONTROL ===
def _eval_arm_on_cases(
    eval_cases: list[dict],
    arm: pbr.ArmConfig,
    rho: float,
    lam: float,
    cal_real: np.ndarray | None,
    cal_wrong: np.ndarray | None,
    score_key: str,
    slate_key: str,
    outsider_key: str,
    rr_key: str,
) -> tuple[list[tuple], dict]:
    rows = []
    attr = Counter()
    out_rr_gain = 0.0
    inlist_rr_loss = 0.0
    r1_fixed = r1_broken = v5_false = prot_changed = 0
    out_admitted_total = out_true_rescued = 0

    for c in eval_cases:
        base_sl = c["slates"][slate_key]
        new_sl, diag = pbr.rerank_case(
            c, arm, rho, lam, cal_real=cal_real, cal_wrong=cal_wrong,
            score_key=score_key, slate_key=slate_key, outsider_key=outsider_key, rr_key=rr_key,
        )
        if diag["protected"] and new_sl != base_sl:
            prot_changed += 1
        t_dig = c["truth_digest"]
        r0, m0 = rr25(base_sl, t_dig)
        r1, m1 = rr25(new_sl, t_dig)
        rows.append((f"{c['panel']}:{c['mid']}", c["scaffold"], r1, m1, int(r1 == 1), int(0 < r1 <= 5), int(0 < r1 <= 25)))

        if r0 != 1 and r1 == 1:
            r1_fixed += 1
        elif r0 == 1 and r1 != 1:
            r1_broken += 1

        if r0 == 0 and r1 > 0:
            out_rr_gain += m1
            out_true_rescued += 1
        elif r0 > 0 and m1 < m0:
            inlist_rr_loss += (m0 - m1)

        out_admitted_total += int(diag["n_outsiders_admitted"])
        if diag["outsider_top5_admitted"]:
            base_set = set(base_sl)
            for dg in new_sl[:5]:
                if dg not in base_set and dg != t_dig:
                    v5_false += 1
        if diag["changed"]:
            attr["changed_mols"] += 1
        if diag["r1_changed"]:
            attr["r1_changed_mols"] += 1

    assert prot_changed == 0, f"IRON LAW 1 VIOLATION on {arm.name}: protected_changed={prot_changed}"
    n = max(1, len(eval_cases))
    return rows, dict(
        protected_changed=prot_changed,
        changed_mols=int(attr["changed_mols"]),
        r1_changed_mols=int(attr["r1_changed_mols"]),
        r1_fixed=r1_fixed,
        r1_broken=r1_broken,
        outsiders_admitted_total=out_admitted_total,
        outsiders_true_rescued=out_true_rescued,
        outsider_rr_gained_mean=round(out_rr_gain / n, 6),
        inlist_displaced_rr_lost_mean=round(inlist_rr_loss / n, 6),
        top5_false_outsiders_V5=v5_false,
    )


def _build_oof_conformal_cals(
    train_panels: tuple[str, ...],
    arm: pbr.ArmConfig,
    score_key: str,
    slate_key: str,
    outsider_key: str,
    rr_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    if not arm.open_top5 or len(train_panels) < 2:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    c_real_parts, c_wrong_parts = [], []
    for hp in train_panels:
        inner_tr = [c for p in train_panels if p != hp for c in cases_by_panel[p]]
        r_in, l_in = pbr.fit_rho_lambda(inner_tr, arm, score_key=score_key, slate_key=slate_key, outsider_key=outsider_key, rr_key=rr_key)
        c_real_parts.append(pbr.compute_conformal_cal_scores(cases_by_panel[hp], arm, r_in, l_in, wrong_mode=False, score_key=score_key, slate_key=slate_key, outsider_key=outsider_key, rr_key=rr_key))
        c_wrong_parts.append(pbr.compute_conformal_cal_scores(cases_by_panel[hp], arm, r_in, l_in, wrong_mode=True, score_key=score_key, slate_key=slate_key, outsider_key=outsider_key, rr_key=rr_key))
    return (
        np.concatenate(c_real_parts) if c_real_parts else np.zeros(0, dtype=np.float64),
        np.concatenate(c_wrong_parts) if c_wrong_parts else np.zeros(0, dtype=np.float64),
    )


def run_lopo_suite(slate_key: str, outsider_key: str, rr_key: str, tau_lib: float = 0.80, score_key: str = "v90") -> dict:
    arms = pbr.default_ablation_arms(tau_lib=tau_lib)
    base_rows_by_panel = {
        p: make_rows_from_slates(cases_by_panel[p], {c["mid"]: c["slates"][slate_key] for c in cases_by_panel[p]})
        for p in PANEL_ORDER
    }
    base_rows_all = [r for p in PANEL_ORDER for r in base_rows_by_panel[p]]

    # 3A. Strict 5-Panel Outer LOPO-CV for every arm (real + wrong-spectrum negative control)
    arms_report = {}
    arm_oof_rows = {}

    for arm in arms:
        oof_rows_all = []
        oof_wrong_all = []
        per_panel_res = {}
        fold_params = {}
        agg_attr = Counter()
        agg_rr_gain = 0.0
        agg_rr_loss = 0.0

        for hold_p in PANEL_ORDER:
            tr_panels = tuple(p for p in PANEL_ORDER if p != hold_p)
            tr_cases = [c for p in tr_panels for c in cases_by_panel[p]]
            te_cases = cases_by_panel[hold_p]
            rho_hat, lam_hat = (0.1, 0.0) if arm.is_baseline else pbr.fit_rho_lambda(
                tr_cases, arm, score_key=score_key, slate_key=slate_key, outsider_key=outsider_key, rr_key=rr_key
            )
            cal_r, cal_w = _build_oof_conformal_cals(tr_panels, arm, score_key, slate_key, outsider_key, rr_key)
            fold_params[hold_p] = dict(rho=round(rho_hat, 5), lam=round(lam_hat, 5), cal_n=int(len(cal_r)))

            p_rows, p_attr = _eval_arm_on_cases(
                te_cases, arm, rho_hat, lam_hat, cal_r, cal_w, score_key, slate_key, outsider_key, rr_key
            )
            oof_rows_all.extend(p_rows)
            per_panel_res[hold_p] = dict(
                **eval_rows_summary(p_rows, base_rows_by_panel[hold_p]),
                attr=p_attr,
            )
            for k in ("protected_changed", "changed_mols", "r1_changed_mols", "r1_fixed", "r1_broken", "outsiders_admitted_total", "outsiders_true_rescued", "top5_false_outsiders_V5"):
                agg_attr[k] += int(p_attr[k])
            agg_rr_gain += p_attr["outsider_rr_gained_mean"] * len(te_cases)
            agg_rr_loss += p_attr["inlist_displaced_rr_lost_mean"] * len(te_cases)

            # Wrong-spectrum negative control (using exact same fitted rho_hat, lam_hat on wrong logits!)
            w_rows, _ = _eval_arm_on_cases(
                te_cases, arm, rho_hat, lam_hat, cal_r, cal_w, score_key + "_w", slate_key, outsider_key, rr_key
            )
            oof_wrong_all.extend(w_rows)

        arm_oof_rows[arm.name] = oof_rows_all
        n_tot = len(oof_rows_all)
        pooled_real = eval_rows_summary(oof_rows_all, base_rows_all)
        pooled_wrong = eval_rows_summary(oof_wrong_all, base_rows_all)
        real_vs_wrong = eval_rows_summary(oof_rows_all, oof_wrong_all)["vs_base"]
        arms_report[arm.name] = dict(
            pooled_471=pooled_real,
            wrong_spectrum_471=pooled_wrong,
            real_minus_wrong=real_vs_wrong,
            per_panel=per_panel_res,
            fold_params=fold_params,
            pooled_attr=dict(
                **{k: int(v) for k, v in agg_attr.items()},
                outsider_rr_gained_mean=round(agg_rr_gain / n_tot, 6),
                inlist_displaced_rr_lost_mean=round(agg_rr_loss / n_tot, 6),
            ),
        )

    # 3B. Strict Nested 5-Panel LOPO-CV (inner LOPO selects best arm on 4 panels, evaluates on held-out 5th)
    nested_rows_all = []
    nested_wrong_all = []
    nested_choices = {}
    for outer_p in PANEL_ORDER:
        inner_panels = tuple(p for p in PANEL_ORDER if p != outer_p)
        best_score = -1e9
        best_arm = arms[0]  # baseline always competes!
        inner_summary = {}

        for arm in arms:
            panel_deltas = []
            lib_regression = False
            for ip in inner_panels:
                sub_tr = [c for p in inner_panels if p != ip for c in cases_by_panel[p]]
                r_in, l_in = (0.1, 0.0) if arm.is_baseline else pbr.fit_rho_lambda(
                    sub_tr, arm, score_key=score_key, slate_key=slate_key, outsider_key=outsider_key, rr_key=rr_key
                )
                # Strict inner conformal cal on sub_tr only
                sub_p_names = tuple(p for p in inner_panels if p != ip)
                cal_r, cal_w = _build_oof_conformal_cals(sub_p_names, arm, score_key, slate_key, outsider_key, rr_key)
                ip_rows, _ = _eval_arm_on_cases(
                    cases_by_panel[ip], arm, r_in, l_in, cal_r, cal_w, score_key, slate_key, outsider_key, rr_key
                )
                d_ip = float(np.mean([a[3] - b[3] for a, b in zip(ip_rows, base_rows_by_panel[ip])]))
                panel_deltas.append(d_ip)
                if ip in ("pluskal64", "riken80") and d_ip < -1e-6:
                    lib_regression = True
            eq_delta = float(np.mean(panel_deltas))
            inner_summary[arm.name] = round(eq_delta, 6)
            if (not lib_regression) and (eq_delta > best_score + 1e-9 or (abs(eq_delta - best_score) <= 1e-9 and arm.intervention_rank < best_arm.intervention_rank)):
                best_score = eq_delta
                best_arm = arm

        # Fit best_arm on all 4 inner_panels and evaluate on outer_p
        tr_cases = [c for p in inner_panels for c in cases_by_panel[p]]
        r_out, l_out = (0.1, 0.0) if best_arm.is_baseline else pbr.fit_rho_lambda(
            tr_cases, best_arm, score_key=score_key, slate_key=slate_key, outsider_key=outsider_key, rr_key=rr_key
        )
        cal_r, cal_w = _build_oof_conformal_cals(inner_panels, best_arm, score_key, slate_key, outsider_key, rr_key)
        o_rows, o_attr = _eval_arm_on_cases(
            cases_by_panel[outer_p], best_arm, r_out, l_out, cal_r, cal_w, score_key, slate_key, outsider_key, rr_key
        )
        ow_rows, _ = _eval_arm_on_cases(
            cases_by_panel[outer_p], best_arm, r_out, l_out, cal_r, cal_w, score_key + "_w", slate_key, outsider_key, rr_key
        )
        nested_rows_all.extend(o_rows)
        nested_wrong_all.extend(ow_rows)
        nested_choices[outer_p] = dict(
            selected_arm=best_arm.name,
            inner_eq_delta=round(best_score, 6),
            rho=round(r_out, 5),
            lam=round(l_out, 5),
            outer_result=eval_rows_summary(o_rows, base_rows_by_panel[outer_p]),
            outer_attr=o_attr,
        )

    nested_report = dict(
        pooled_471=eval_rows_summary(nested_rows_all, base_rows_all),
        wrong_spectrum_471=eval_rows_summary(nested_wrong_all, base_rows_all),
        real_minus_wrong=eval_rows_summary(nested_rows_all, nested_wrong_all)["vs_base"],
        per_outer_fold=nested_choices,
    )

    # 3C. Joint E180-Family Holdout (hold out BOTH e180121 + e18096, train ONLY on pluskal64 + riken80 + mb110)
    tr_non_e180 = [c for p in ("pluskal64", "riken80", "mb110") for c in cases_by_panel[p]]
    te_e180 = cases_by_panel["e180121"] + cases_by_panel["e18096"]
    base_e180_rows = base_rows_by_panel["e180121"] + base_rows_by_panel["e18096"]
    joint_e180_res = {}
    for arm in arms:
        r_e, l_e = (0.1, 0.0) if arm.is_baseline else pbr.fit_rho_lambda(
            tr_non_e180, arm, score_key=score_key, slate_key=slate_key, outsider_key=outsider_key, rr_key=rr_key
        )
        cal_r, cal_w = _build_oof_conformal_cals(("pluskal64", "riken80", "mb110"), arm, score_key, slate_key, outsider_key, rr_key)
        e_rows, e_attr = _eval_arm_on_cases(te_e180, arm, r_e, l_e, cal_r, cal_w, score_key, slate_key, outsider_key, rr_key)
        ew_rows, _ = _eval_arm_on_cases(te_e180, arm, r_e, l_e, cal_r, cal_w, score_key + "_w", slate_key, outsider_key, rr_key)
        joint_e180_res[arm.name] = dict(
            rho=round(r_e, 5),
            lam=round(l_e, 5),
            e180_217=eval_rows_summary(e_rows, base_e180_rows),
            wrong_217=eval_rows_summary(ew_rows, base_e180_rows),
            attr=e_attr,
        )

    return dict(
        slate_key=slate_key,
        score_key=score_key,
        tau_lib=tau_lib,
        arms_lopo=arms_report,
        nested_lopo=nested_report,
        joint_e180_holdout=joint_e180_res,
    )


log("Running PRIMARY 5-Panel LOPO suite on vtchk_v90s2_e1 (pure zero-leak v90, tau_lib=0.80)...")
primary_e1_t80 = run_lopo_suite("vtchk_v90s2_e1", "outsiders_e1", "rr_e1", tau_lib=0.80, score_key="v90")
log("PRIMARY vtchk_v90s2_e1 Nested LOPO:", json.dumps(primary_e1_t80["nested_lopo"]["pooled_471"]))

log("Running sensitivity tau_lib=0.825 on vtchk_v90s2_e1...")
sens_e1_t825 = run_lopo_suite("vtchk_v90s2_e1", "outsiders_e1", "rr_e1", tau_lib=0.825, score_key="v90")

log("Running 0.514-ANCHOR vtchk_exp355 5-Panel LOPO suite (pure zero-leak v90, tau_lib=0.80)...")
exp355_t80 = run_lopo_suite("vtchk_exp355", "outsiders_stock", "rr_st", tau_lib=0.80, score_key="v90")
log("vtchk_exp355 Nested LOPO:", json.dumps(exp355_t80["nested_lopo"]["pooled_471"]))

log("Running STOCK anchor 5-Panel LOPO suite (pure zero-leak v90, tau_lib=0.80)...")
stock_t80 = run_lopo_suite("stock", "outsiders_stock", "rr_st", tau_lib=0.80, score_key="v90")
log("STOCK Nested LOPO:", json.dumps(stock_t80["nested_lopo"]["pooled_471"]))

# Library-max & apex_hit stratification audit across all 5 panels
lib_hist = {}
for p in PANEL_ORDER:
    lms = [float(c["meta"].get("library_max") or 0.0) for c in cases_by_panel[p]]
    lib_hist[p] = {
        "n": len(lms),
        "lt_050": int(sum(x < 0.50 for x in lms)),
        "050_065": int(sum(0.50 <= x < 0.65 for x in lms)),
        "065_080": int(sum(0.65 <= x < 0.80 for x in lms)),
        "ge_080": int(sum(x >= 0.80 for x in lms)),
        "ge_0825": int(sum(x >= 0.825 for x in lms)),
        "apex_hit": int(sum(bool(c["meta"].get("apex_hit")) for c in cases_by_panel[p])),
        "median_lib_max": round(float(np.median(lms)), 4),
    }

# Print compact leaderboard table for immediate log visibility
log("=== PRIMARY (vtchk_v90s2_e1, tau_lib=0.80, pure zero-leak v90) 5-PANEL LOPO LEADERBOARD ===")
for aname, ad in primary_e1_t80["arms_lopo"].items():
    p = ad["pooled_471"]
    vb = p["vs_base"]
    rw = ad["real_minus_wrong"]
    pk_d = ad["per_panel"]["pluskal64"]["vs_base"]["delta_mrr25"]
    rk_d = ad["per_panel"]["riken80"]["vs_base"]["delta_mrr25"]
    mb_d = ad["per_panel"]["mb110"]["vs_base"]["delta_mrr25"]
    e1_d = ad["per_panel"]["e180121"]["vs_base"]["delta_mrr25"]
    e9_d = ad["per_panel"]["e18096"]["vs_base"]["delta_mrr25"]
    log(
        f"  {aname:36s} | mrr={p['mrr25']:.6f} d={vb['delta_mrr25']:+.6f} CI={vb['ci95']} "
        f"| T1={vb['delta_top1']:+d} T5={vb['delta_top5']:+d} R25={vb['delta_rec25']:+d} "
        f"| E121={e1_d:+.4f} E96={e9_d:+.4f} PK={pk_d:+.4f} RK={rk_d:+.4f} MB={mb_d:+.4f} "
        f"| R-W={rw['delta_mrr25']:+.5f}"
    )

log("=== 0.514-ANCHOR (vtchk_exp355, tau_lib=0.80, pure zero-leak v90) 5-PANEL LOPO LEADERBOARD ===")
for aname, ad in exp355_t80["arms_lopo"].items():
    p = ad["pooled_471"]
    vb = p["vs_base"]
    rw = ad["real_minus_wrong"]
    pk_d = ad["per_panel"]["pluskal64"]["vs_base"]["delta_mrr25"]
    rk_d = ad["per_panel"]["riken80"]["vs_base"]["delta_mrr25"]
    mb_d = ad["per_panel"]["mb110"]["vs_base"]["delta_mrr25"]
    e1_d = ad["per_panel"]["e180121"]["vs_base"]["delta_mrr25"]
    e9_d = ad["per_panel"]["e18096"]["vs_base"]["delta_mrr25"]
    log(
        f"  {aname:36s} | mrr={p['mrr25']:.6f} d={vb['delta_mrr25']:+.6f} CI={vb['ci95']} "
        f"| T1={vb['delta_top1']:+d} T5={vb['delta_top5']:+d} R25={vb['delta_rec25']:+d} "
        f"| E121={e1_d:+.4f} E96={e9_d:+.4f} PK={pk_d:+.4f} RK={rk_d:+.4f} MB={mb_d:+.4f} "
        f"| R-W={rw['delta_mrr25']:+.5f}"
    )

report = dict(
    status="VERIFIED_5PANEL_ZERO_LEAK_POSTPIPE_GRADE",
    rdkit_version=rdBase.rdkitVersion,
    competition_submission=False,
    blind_seal_sha256=actual_seal_sha,
    blind_features_sha256=seal["features_sha256"],
    v90_ckpt_sha256=seal["v90_ckpt_sha256"],
    total_cases=471,
    panels=list(PANEL_ORDER),
    library_max_hist=lib_hist,
    part1_baseline_progression=stage_report,
    part2_oracle_e004_top60=dict(vtchk_v90s2_e1=oracle_e1, stock=oracle_stock),
    part3_primary_vtchk_v90s2_e1_tau080=primary_e1_t80,
    part4_sensitivity_vtchk_v90s2_e1_tau0825=sens_e1_t825,
    part5_vtchk_exp355_tau080=exp355_t80,
    part6_stock_anchor_tau080=stock_t80,
    elapsed_s=round(time.time() - T0, 2),
)
out_path = OUT / "five_panel_postpipe_grade_report.json"
out_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
out_path.write_bytes(out_bytes)
log("GRADE_DONE sha256:", hashlib.sha256(out_bytes).hexdigest(), "bytes:", len(out_bytes))
'''


def build(
    out_dir: Path,
    blind_ref: str,
    blind_source_type: str,
    blind_seal_sha: str,
    raw_json_sha: str = "",
    owner: str = "jiyujia",
    slug: str = "enveda-075-5panel-postpipe-grade",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    mod_raw = (HERE / "post_pipeline_bayes_rescue.py").read_bytes()
    compile(mod_raw, "post_pipeline_bayes_rescue.py", "exec")
    mod_z = base64.b64encode(zlib.compress(mod_raw, level=9)).decode("ascii")

    blind_mount_substr = blind_ref.split("/")[1]
    header = (
        f"BLIND_MOUNT_SUBSTR = {blind_mount_substr!r}\n"
        f"EXPECTED_BLIND_SEAL_SHA = {blind_seal_sha!r}\n"
        f"EXPECTED_RAW_JSON_SHA = {raw_json_sha!r}\n"
        f"RESCUE_MOD_Z = {mod_z!r}\n\n"
    )
    entry = header + GRADE_RUNNER
    compile(entry, slug, "exec")
    (out_dir / "run.py").write_text(entry)

    dataset_sources = [
        "metric/rdkit-2026-3-3-wheel/1",
        "aryanawasthiteykik/casmi26-e180-not-in-train/2",
    ]
    kernel_sources = [
        "zhuating/enveda-075-e180121-v80-source-held/1",
        "ccjjllt/enveda-075-e18096-v80-source-held/1",
        "jiyujia/enveda-075-native-head-training-roster-labels/1",
        "jiyujia/enveda-075-riken-pc-guard-v80-archive/1",
        "jiyujia/enveda-075-riken-pc-guard-blind-score/1",
        "jiyujia/enveda-075b-external-massbank-202611/1",
    ]
    if blind_source_type == "dataset":
        dataset_sources.append(blind_ref)
    else:
        kernel_sources.append(blind_ref)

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
        "dataset_sources": dataset_sources,
        "kernel_sources": kernel_sources,
        "docker_image": CPU_IMAGE,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"id": meta["id"], "run_bytes": len(entry), "out_dir": str(out_dir)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blind-ref", required=True)
    p.add_argument("--blind-source-type", default="kernel", choices=("kernel", "dataset"))
    p.add_argument("--blind-seal-sha", default="")
    p.add_argument("--raw-json-sha", default="")
    p.add_argument("--owner", default="jiyujia")
    p.add_argument("--slug", default="enveda-075-5panel-postpipe-grade")
    a = p.parse_args()
    print(json.dumps(build(a.out, a.blind_ref, a.blind_source_type, a.blind_seal_sha, raw_json_sha=a.raw_json_sha, owner=a.owner, slug=a.slug), indent=2))
