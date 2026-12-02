"""Branch Alpha modules: Biotransformation Analog Dump, VT x Analog Agreement, and VT Tail Restore.

1. `run_analog_dump`: Generates mass-shifted spectral-neighbour biotransformation
   analogs via an attached clean analog bundle (`analog_core.py` + LightGBM
   ranker, e.g. `zhuating/enveda-075-analog-bundle-v1` or `v2`) in `dump` mode
   (`analog_cands.json`).
   - CRITICAL SMOKE GUARD: When `commit_mode == 'smoke'` and `not is_rerun`,
     strictly restricts BOTH FPNet logit scoring and analog candidate generation
     to the active `ANALOG_SMOKE_N = 12` smoke molecules and skips the
     `enveda-np-examples` redundancy check so smoke wall-time stays 20-24 min.
     During `is_rerun=True`, runs all 400 hidden molecules.
2. `run_vt_agree`: Applies independent VT x Analog agreement bonus
   `s += AGREE_W * (1 + clip(pred, -3, 3) / 3)` (pred >= -1.0, direct < 0.80)
   and replays `vt_core.merge` on VT-acted molecules.
3. `run_vt_tail_restore` (`dennis6886` label-free intervention): Preserves the
   top `cutoff` (default 4) post-VT candidates and restores pre-VT tail priority
   deduplicated by RDKit tautomer-canonical InChIKey-14.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ANALOG_DEFAULT_MODEL = "analog_ranker_ours.txt"
ANALOG_SMOKE_N = 40
ANALOG_DUMP_K = 200
ANALOG_MAX_HOURS = 6.5

AGREE_DEFAULT_W = 0.5
AGREE_DEFAULT_MIN_PRED = -1.0
AGREE_DEFAULT_DIRECT_TAU = 0.80


def _analog_logits(
    dst: str,
    work: str,
    query_parquet: str,
    comp_dir: Path,
    is_rerun: bool,
    skip_np_check: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray]:
    find = lambda pat: sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True))
    code = os.path.dirname(os.path.dirname(find("casmi26-v3-models/code/casmi/fpnet.py")[0]))
    ab = find("casmi26-v3-models/fpnet_*.pt")
    fold0 = find("fpnet_fold0.pt")[0]
    bits = np.load(find("casmi26-v2-pool/fp_bits.npy")[0])
    assert len(ab) == 2, ab

    jobs = [(str(query_parquet), os.path.join(work, "analog_logits.npz"))]
    if (not is_rerun) and (not skip_np_check):
        tr = pd.read_parquet(comp_dir / "train.parquet", filters=[("ingest_lib", "==", "enveda-np-examples")])
        tr["molecule_id"] = tr.inchikey14
        np_pq = os.path.join(work, "analog_np.parquet")
        tr.to_parquet(np_pq)
        jobs.append((np_pq, os.path.join(work, "analog_np_logits.npz")))

    for src, dst_npz in jobs:
        r = subprocess.run(
            [sys.executable, os.path.join(dst, "analog_fpnet.py"), src, dst_npz, code, fold0, *ab],
            capture_output=True,
            text=True,
            timeout=3600,
        )
        tail = (r.stdout + r.stderr).strip().splitlines()[-1:] if (r.stdout + r.stderr).strip() else [str(r.returncode)]
        print("[analog]", tail, flush=True)
        if r.returncode != 0:
            raise RuntimeError(f"analog_fpnet.py failed (rc={r.returncode}): {(r.stdout + r.stderr)[-400:]}")

    z = np.load(jobs[0][1])
    out = {str(k): (a.astype(np.float32), b.astype(np.float32)) for k, a, b in zip(z["keys"], z["ab"], z["f0"])}
    return out, bits


def _resolve_analog_model(dst: str, model_name: str) -> str:
    cand = os.path.join(dst, model_name)
    if os.path.isfile(cand):
        return cand
    for fallback in ("analog_ranker_ours.txt", "analog_ranker3.txt"):
        p = os.path.join(dst, fallback)
        if os.path.isfile(p):
            return p
    txts = sorted(glob.glob(os.path.join(dst, "*.txt")))
    if txts:
        return txts[0]
    raise FileNotFoundError(f"Analog LightGBM ranker model {model_name!r} not found in {dst}")


def run_analog_dump(
    work: Path | str,
    comp: Path | str,
    nb_t0: float | None = None,
    is_rerun: bool = False,
    commit_mode: str = "smoke",
    model_name: str = ANALOG_DEFAULT_MODEL,
    use_fpnet: bool = True,
    dump_k: int = ANALOG_DUMP_K,
    smoke_n: int = ANALOG_SMOKE_N,
    max_hours: float = ANALOG_MAX_HOURS,
) -> dict[str, Any]:
    t0 = time.time()
    work_s = str(work)
    comp_p = Path(comp)
    if (not is_rerun) and (commit_mode == "fast"):
        audit = {"status": "skipped_fast_commit", "dumped_mols": 0}
        print("[analog]", json.dumps(audit), flush=True)
        return audit
    if nb_t0 is not None and (t0 - float(nb_t0)) / 3600.0 > float(max_hours):
        audit = {"status": "skipped_session_guard", "dumped_mols": 0}
        print("[analog]", json.dumps(audit), flush=True)
        return audit

    src = next(iter(sorted(glob.glob("/kaggle/input/**/analog_core.py", recursive=True), key=len)), None)
    assert src, "analog dataset (analog_core.py) not attached under /kaggle/input"
    dst = os.path.join(work_s, "analog_src")
    shutil.copytree(os.path.dirname(src), dst, dirs_exist_ok=True)
    if dst not in sys.path:
        sys.path.insert(0, dst)

    import analog_core as ac
    import lightgbm as lgb

    sub_path = os.path.join(work_s, "submission.csv")
    sub = pd.read_csv(
        sub_path if os.path.isfile(sub_path) else comp_p / "sample_submission.csv",
        dtype=str,
        keep_default_na=False,
    )
    test = pd.read_parquet(comp_p / "test.parquet")

    is_smoke = (not is_rerun) and (commit_mode == "smoke")
    smoke_mids: set[str] | None = None
    query_pq_for_fpnet = str(comp_p / "test.parquet")
    if is_smoke:
        active_mids = [
            str(m)
            for m, s in zip(sub.molecule_id.astype(str), sub.smiles)
            if len([t for t in str(s).split(";") if t]) >= 2
        ]
        if not active_mids:
            active_mids = list(test["molecule_id"].astype(str).drop_duplicates().head(int(smoke_n)))
        smoke_mids = set(active_mids[: int(smoke_n)])
        test = test[test["molecule_id"].astype(str).isin(smoke_mids)].copy()
        smoke_pq = os.path.join(work_s, "analog_smoke_test.parquet")
        test.to_parquet(smoke_pq, index=False)
        query_pq_for_fpnet = smoke_pq
        print(f"[analog] smoke cap active: restricting to {len(smoke_mids)} active molecules (skipping np-examples check)", flush=True)

    lib = ac.library_from_parquet(str(comp_p / "train.parquet"))
    print(f"[analog] library {len(lib.prec):,} spectra / {len(lib.structs):,} structures in {time.time() - t0:.1f}s", flush=True)

    model_path = _resolve_analog_model(dst, model_name)
    model = lgb.Booster(model_file=model_path)
    feats = model.feature_name()

    logits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    bits = None
    if use_fpnet:
        try:
            logits, bits = _analog_logits(
                dst, work_s, query_pq_for_fpnet, comp_p, is_rerun=is_rerun, skip_np_check=is_smoke
            )
        except Exception as exc:
            print("[analog] fpnet logits unavailable:", repr(exc), flush=True)

    test = test.sort_values("base_peak_intensity", ascending=False)
    qspecs: dict[str, list[tuple]] = {}
    for r in test.itertuples(index=False):
        m, i = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if len(m) >= 3:
            qspecs.setdefault(str(r.molecule_id), []).append((r.adduct, float(r.precursor_mz), m, i))

    counts = collections.Counter()
    rows = []
    cache: dict = {}
    dumped: dict[str, dict[str, Any]] = {}

    for mid_raw, _smis in zip(sub.molecule_id, sub.smiles):
        mid = str(mid_raw)
        if smoke_mids is not None and mid not in smoke_mids:
            counts["smoke_skipped"] += 1
            continue
        try:
            q = qspecs.get(mid, [])
            dm, _ = ac.direct_match(lib, q)
            nb = ac.neighbours(lib, q)
            cands = ac.generate_candidates(lib, nb) if nb else None
            if cands is None or cands.empty:
                counts["no_cands"] += 1
                continue
            f = ac.features(cands, q, frag_cache=cache)
            z = logits.get(mid)
            f = ac.add_fp_features(f, z[0] if z else None, z[1] if z else None, bits)
            f["pred"] = model.predict(f[feats])
            f = f.sort_values("pred", ascending=False)
            rows.append(
                dict(
                    molecule_id=mid,
                    direct=float(dm),
                    n_nb=int(len(nb)),
                    n_cands=int(len(f)),
                    top_pred=float(f.pred.iloc[0]),
                    top_smiles=str(f.smiles.iloc[0]),
                    top_sc=float(f.max_sc.iloc[0]),
                )
            )
            top = f.drop_duplicates("ik14").head(int(dump_k))
            dumped[mid] = dict(direct=float(dm), cands={str(k): float(p) for k, p in zip(top.ik14, top.pred)})
            counts["dumped"] += 1
        except Exception as exc:
            counts["error"] += 1
            if is_smoke:
                print(f"[analog] error on {mid}: {exc!r}", flush=True)
        if len(cache) > 20000:
            cache.clear()

    pd.DataFrame(rows).to_csv(os.path.join(work_s, "analog_audit.csv"), index=False)
    dump_path = os.path.join(work_s, "analog_cands.json")
    with open(dump_path, "w", encoding="utf-8") as handle:
        json.dump(dumped, handle)

    audit = {
        "status": "dumped",
        "model_file": os.path.basename(model_path),
        "is_smoke": bool(is_smoke),
        "smoke_cap": int(smoke_n) if is_smoke else None,
        "fpnet_mols": int(len(logits)),
        "dumped_mols": int(len(dumped)),
        "counts": dict(counts),
        "seconds": round(time.time() - t0, 1),
    }
    Path(work_s, "analog_dump_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"[analog] dumped candidates for {len(dumped)} molecules in {audit['seconds']}s", flush=True)
    if is_smoke:
        assert len(dumped) >= 1, f"Smoke expected len(dumped) >= 1, got {audit}"
    return audit


def run_vt_agree(
    work: Path | str,
    vt_rule: dict[str, Any],
    is_rerun: bool = False,
    agree_w: float = AGREE_DEFAULT_W,
    agree_min_pred: float = AGREE_DEFAULT_MIN_PRED,
    agree_direct_tau: float = AGREE_DEFAULT_DIRECT_TAU,
    agree_tower: bool = False,
    commit_mode: str = "smoke",
) -> dict[str, Any]:
    t0 = time.time()
    if (not is_rerun) and (commit_mode == "fast"):
        audit = {"status": "skipped_fast_commit"}
        print("[agree]", json.dumps(audit), flush=True)
        return audit
    work_s = str(work)
    vdir = os.path.join(work_s, "vt_channel")
    vt_json = os.path.join(work_s, "vt_lists.json")
    analog_json = os.path.join(work_s, "analog_cands.json")
    before_vt_csv = os.path.join(work_s, "submission_before_vt.csv")

    if not os.path.isfile(vt_json):
        audit = {"status": "skipped_no_vt_lists"}
        print("[agree]", json.dumps(audit), flush=True)
        return audit
    if not os.path.isfile(analog_json):
        if not is_rerun:
            raise FileNotFoundError("analog_cands.json missing for VT x Analog agreement")
        audit = {"status": "skipped_no_analog_cands"}
        print("[agree]", json.dumps(audit), flush=True)
        return audit

    if vdir not in sys.path:
        sys.path.insert(0, vdir)
    import vt_core

    R = json.load(open(vt_json))
    A = json.load(open(analog_json, encoding="utf-8"))
    if not is_rerun:
        assert len(A) >= 1, "Smoke expected non-empty analog_cands.json for VT x Analog agreement"

    before = dict(pd.read_csv(before_vt_csv, dtype=str, keep_default_na=False).values)
    sub_path = os.path.join(work_s, "submission.csv")
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    counts = collections.Counter()
    new = []

    for mid_raw, cur in zip(sub.molecule_id, sub.smiles):
        mid = str(mid_raw)
        d, a, b = R.get(mid), A.get(mid), before.get(mid)
        if d is None or a is None or b is None or float(a["direct"]) >= float(agree_direct_tau) or not d.get("smiles"):
            new.append(cur)
            continue
        try:
            cand_list = [t for t in b.split(";") if t][:25]
            if ";".join(vt_core.merge(cand_list, d, vt_rule)) != cur:
                counts["outside"] += 1
                new.append(cur)
                continue

            def _bonus(k: str) -> float:
                p = a["cands"].get(k)
                if p is not None and float(p) >= float(agree_min_pred):
                    return float(agree_w) * (1.0 + max(-3.0, min(3.0, float(p))) / 3.0)
                return 0.0

            bonus = [_bonus(k) for k in d["keys"]]
            tb = [_bonus(k) if k else 0.0 for k in (d.get("tower_keys") or [])] if agree_tower else []
            if not any(bonus) and not any(tb):
                counts["no_overlap"] += 1
                new.append(cur)
                continue
            s2 = [float(s) + float(x) for s, x in zip(d["s"], bonus)]
            order = sorted(range(len(s2)), key=lambda i: -s2[i])
            d2 = dict(
                d,
                smiles=[d["smiles"][i] for i in order],
                keys=[d["keys"][i] for i in order],
                s=[s2[i] for i in order],
            )
            if any(tb):
                sd = d["fz_sd"] or 1.0
                d2["tower_fz"] = [(f + x * sd) if f is not None else f for f, x in zip(d["tower_fz"], tb)]
                counts["tower_bonus"] += sum(1 for x in tb if x)
            merged = vt_core.merge(cand_list, d2, vt_rule)
            assert 1 <= len(merged) <= 25 and all(isinstance(t, str) and t and ";" not in t for t in merged)
            out = ";".join(merged)
            counts["agree"] += 1
            counts["changed"] += int(out != cur)
            counts["top1"] += int(merged[0] != cur.split(";")[0])
            new.append(out)
        except Exception:
            if not is_rerun:
                raise
            counts["error"] += 1
            new.append(cur)

    res = sub.assign(smiles=new)
    assert len(res) == len(sub)
    sub.to_csv(os.path.join(work_s, "submission_before_agree.csv"), index=False)
    tmp = sub_path + ".agree_tmp"
    res.to_csv(tmp, index=False)
    os.replace(tmp, sub_path)

    audit = {
        "status": "applied",
        "agree_w": float(agree_w),
        "agree_min_pred": float(agree_min_pred),
        "agree_direct_tau": float(agree_direct_tau),
        "analog_mols": int(len(A)),
        "counts": dict(counts),
        "seconds": round(time.time() - t0, 2),
    }
    Path(work_s, "vt_agree_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("[agree]", json.dumps(audit), flush=True)
    return audit


def vt_tail_restore_list(
    current: list[str],
    prior: list[str] | None,
    cutoff: int = 4,
    key_fn=None,
) -> list[str]:
    """Keep top `cutoff` post-VT candidates and restore pre-VT tail priority, deduplicated by canonical IK14."""
    if not prior or len(current) < 2:
        return list(current)
    if key_fn is None:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize

        RDLogger.DisableLog("rdApp.*")
        te = rdMolStandardize.TautomerEnumerator()

        @lru_cache(maxsize=200_000)
        def _default_key(smi: str) -> str | None:
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    return None
                Chem.RemoveStereochemistry(mol)
                return Chem.MolToInchiKey(te.Canonicalize(mol))[:14] or None
            except Exception:
                return None

        key_fn = _default_key

    seen: set[str] = set()
    result: list[str] = []
    for smi in list(current[: int(cutoff)]) + list(prior) + list(current[int(cutoff) :]):
        ident = key_fn(smi)
        if ident and ident not in seen:
            seen.add(ident)
            result.append(smi)
            if len(result) == 25:
                break
    return result or list(current)


def run_vt_tail_restore(
    work: Path | str,
    cutoff: int = 4,
    is_rerun: bool = False,
) -> dict[str, Any]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    work_p = Path(work)
    sub_p = work_p / "submission.csv"
    before_vt_p = work_p / "submission_before_vt.csv"
    if not before_vt_p.is_file():
        audit = {"status": "skipped_no_before_vt"}
        print("[tail-restore]", json.dumps(audit), flush=True)
        return audit

    te = rdMolStandardize.TautomerEnumerator()

    @lru_cache(maxsize=200_000)
    def _canon_key(smi: str) -> str | None:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return None
            Chem.RemoveStereochemistry(mol)
            return Chem.MolToInchiKey(te.Canonicalize(mol))[:14] or None
        except Exception:
            return None

    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    before_df = pd.read_csv(before_vt_p, dtype=str, keep_default_na=False)
    prior_map = {
        str(m): [s for s in str(x).split(";") if s]
        for m, x in zip(before_df.molecule_id, before_df.smiles)
    }

    new_smiles = []
    changed = 0
    leader_changed = 0
    for mid_raw, raw in zip(sub.molecule_id, sub.smiles):
        mid = str(mid_raw)
        cur = [s for s in str(raw).split(";") if s]
        rev = vt_tail_restore_list(cur, prior_map.get(mid), cutoff=cutoff, key_fn=_canon_key)
        assert 1 <= len(rev) <= 25 and all(s and ";" not in s for s in rev)
        if rev != cur:
            changed += 1
            leader_changed += int(rev[0] != cur[0])
        new_smiles.append(";".join(rev))

    assert leader_changed == 0, f"vt_tail_restore unexpectedly changed rank 1 on {leader_changed} mols"
    shutil.copy2(sub_p, work_p / "submission_before_tail_restore.csv")
    res = sub.assign(smiles=new_smiles)
    tmp = work_p / "submission.tail_restore.tmp.csv"
    res.to_csv(tmp, index=False)
    os.replace(tmp, sub_p)

    audit = {
        "status": "applied",
        "cutoff": int(cutoff),
        "molecules": int(len(sub)),
        "changed": int(changed),
        "leader_changed": int(leader_changed),
        "seconds": round(time.time() - t0, 2),
    }
    (work_p / "vt_tail_restore_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("[tail-restore]", json.dumps(audit), flush=True)
    return audit
