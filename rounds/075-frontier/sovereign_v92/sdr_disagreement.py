"""SDR: Scorer Disagreement Reranking (Exp378/382, Rank 1 strictly locked, Ranks 2-25).

Uses the untouched Cell 10 `neural_public.parquet` (sanpier v1) and
`neural_ours.parquet` (popwenman v80) z-scores to compute an agreement-penalized
consensus `0.5 * (z_pub + z_ours) - lam * |z_pub - z_ours|`, softly blending it
with `-log(rank)` on Ranks 2-25 while rejecting any shift > `max_shift` and
strictly asserting `rank1_changes == 0`.
"""
from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SDR_DEFAULT_LAM = 0.10
SDR_DEFAULT_BLEND = 0.25
SDR_MIN_RANK = 2
SDR_MAX_RANK = 25
SDR_MIN_COVERED = 3
SDR_DEFAULT_MAX_SHIFT = 3


def sdr_load_scores(path: Path | str, score_name: str) -> pd.DataFrame:
    df = pd.read_parquet(
        path,
        columns=["molecule_id", "smiles", "neural_score", "neural_ok"],
    )
    df["molecule_id"] = df["molecule_id"].astype(str)
    df["smiles"] = df["smiles"].astype(str)
    df["neural_score"] = pd.to_numeric(df["neural_score"], errors="coerce")
    valid = df["neural_ok"].eq(True) & np.isfinite(df["neural_score"]) & df["smiles"].ne("")
    df = df.loc[valid, ["molecule_id", "smiles", "neural_score"]].copy()
    df = df.groupby(["molecule_id", "smiles"], as_index=False, sort=False)["neural_score"].mean()
    return df.rename(columns={"neural_score": score_name})


def sdr_zscore(values_or_series) -> np.ndarray:
    values = np.asarray(values_or_series, dtype=np.float64)
    mean = float(np.mean(values))
    std = float(np.std(values))
    if std < 1e-6:
        return np.zeros_like(values)
    return np.clip((values - mean) / std, -3.0, 3.0)


def sdr_build_scores_from_dfs(
    public_df: pd.DataFrame,
    ours_df: pd.DataFrame,
    lam: float = SDR_DEFAULT_LAM,
    min_covered: int = SDR_MIN_COVERED,
) -> dict[str, dict[str, float]]:
    merged = public_df.merge(
        ours_df,
        on=["molecule_id", "smiles"],
        how="inner",
        validate="one_to_one",
    )
    score_maps: dict[str, dict[str, float]] = {}
    for mid, group in merged.groupby("molecule_id", sort=False):
        if len(group) < int(min_covered):
            continue
        z_public = sdr_zscore(group["score_public"])
        z_ours = sdr_zscore(group["score_ours"])
        consensus = 0.5 * (z_public + z_ours)
        disagreement = np.abs(z_public - z_ours)
        sdr_score = consensus - float(lam) * disagreement
        score_maps[str(mid)] = dict(zip(group["smiles"], sdr_score))
    return score_maps


def sdr_build_scores(
    public_path: Path | str,
    ours_path: Path | str,
    lam: float = SDR_DEFAULT_LAM,
    min_covered: int = SDR_MIN_COVERED,
) -> dict[str, dict[str, float]]:
    public_df = sdr_load_scores(public_path, "score_public")
    ours_df = sdr_load_scores(ours_path, "score_ours")
    return sdr_build_scores_from_dfs(public_df, ours_df, lam=lam, min_covered=min_covered)


def sdr_rerank_candidates(
    candidates: list[str],
    score_map: dict[str, float],
    blend: float = SDR_DEFAULT_BLEND,
    min_rank: int = SDR_MIN_RANK,
    max_rank: int = SDR_MAX_RANK,
    min_covered: int = SDR_MIN_COVERED,
    max_shift: int = SDR_DEFAULT_MAX_SHIFT,
) -> list[str]:
    original = list(candidates)
    reordered = list(candidates)
    if len(candidates) < int(min_rank):
        return original

    start = int(min_rank) - 1
    stop = min(int(max_rank), len(candidates))
    covered_slots = [i for i in range(start, stop) if candidates[i] in score_map]
    if len(covered_slots) < int(min_covered):
        return original

    final_scores = {
        candidates[i]: -float(np.log(i + 1)) + float(blend) * float(score_map[candidates[i]])
        for i in covered_slots
    }
    ranked_smiles = sorted(
        [candidates[i] for i in covered_slots],
        key=lambda smi: -final_scores[smi],
    )
    for i, smi in zip(covered_slots, ranked_smiles):
        reordered[i] = smi

    old_positions = {smi: i for i, smi in enumerate(original)}
    observed_shift = max((abs(i - old_positions[smi]) for i, smi in enumerate(reordered)), default=0)
    if observed_shift > int(max_shift):
        return original

    assert reordered[0] == original[0], "SDR rank-1 lock violated"
    assert len(reordered) == len(original)
    assert Counter(reordered) == Counter(original)
    assert reordered[max_rank:] == original[max_rank:]
    return reordered


def run_sdr(
    root: Path | str,
    pub_bundle: str,
    ours_bundle: str,
    run_pipeline: bool = True,
    pipeline_done: bool = True,
    enabled: bool = True,
    lam: float = SDR_DEFAULT_LAM,
    blend: float = SDR_DEFAULT_BLEND,
    max_shift: int = SDR_DEFAULT_MAX_SHIFT,
    is_rerun: bool = False,
) -> dict[str, Any]:
    root_p = Path(root)
    sub_p = root_p / "submission.csv"
    pub_p = root_p / "neural_public.parquet"
    ours_p = root_p / "neural_ours.parquet"
    backup_p = root_p / "submission_before_sdr.csv"
    tmp_p = root_p / "submission_sdr.tmp.csv"
    audit_p = root_p / "sdr_audit.json"

    if not enabled:
        return {"status": "disabled"}
    if not run_pipeline:
        return {"status": "skipped_fast_commit"}
    if not pipeline_done:
        return {"status": "skipped_no_pipeline"}
    if not all(p.is_file() for p in (sub_p, pub_p, ours_p)):
        msg = "SDR required files missing (submission.csv / neural_public.parquet / neural_ours.parquet)"
        if not is_rerun:
            raise FileNotFoundError(msg)
        return {"status": "skipped_missing_files"}
    if str(pub_bundle) == str(ours_bundle):
        msg = "SDR skipped: PUB_BUNDLE == OURS_BUNDLE"
        if not is_rerun:
            raise RuntimeError(msg)
        return {"status": "skipped_identical_bundles"}

    shutil.copy2(sub_p, backup_p)
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub.columns else "predicted_smiles"
    score_maps = sdr_build_scores(pub_p, ours_p, lam=lam)

    new_predictions: list[str] = []
    eligible_count = 0
    changed_count = 0
    moved_candidates = 0
    rank1_changes = 0

    for mid, raw in zip(sub["molecule_id"].astype(str), sub[col]):
        sep = ";" if ";" in raw else " "
        candidates = [smi for smi in raw.split(sep) if smi]
        if not candidates or mid not in score_maps or len(set(candidates)) != len(candidates):
            new_predictions.append(raw)
            continue
        score_map = score_maps[mid]
        n_covered = sum(smi in score_map for smi in candidates[SDR_MIN_RANK - 1 : SDR_MAX_RANK])
        if n_covered < SDR_MIN_COVERED:
            new_predictions.append(raw)
            continue
        eligible_count += 1
        reranked = sdr_rerank_candidates(candidates, score_map, blend=blend, max_shift=max_shift)
        if reranked != candidates:
            changed_count += 1
            moved_candidates += sum(a != b for a, b in zip(candidates, reranked))
            rank1_changes += int(candidates[0] != reranked[0])
            new_predictions.append(sep.join(reranked))
        else:
            new_predictions.append(raw)

    assert rank1_changes == 0, f"SDR modified rank 1 on {rank1_changes} molecules"
    assert len(new_predictions) == len(sub)

    audit = {
        "status": "success",
        "lambda": float(lam),
        "blend": float(blend),
        "max_shift": int(max_shift),
        "total_molecules": int(len(sub)),
        "scored_molecules": int(len(score_maps)),
        "eligible_molecules": int(eligible_count),
        "reranked_molecules": int(changed_count),
        "moved_candidates": int(moved_candidates),
        "rank1_changes": int(rank1_changes),
    }

    if changed_count > 0:
        sub[col] = new_predictions
        sub.to_csv(tmp_p, index=False)
        check = pd.read_csv(tmp_p, dtype=str, keep_default_na=False)
        assert check.columns.tolist() == sub.columns.tolist()
        assert check["molecule_id"].tolist() == sub["molecule_id"].tolist()
        assert check[col].tolist() == new_predictions
        os.replace(tmp_p, sub_p)

    audit_p.write_text(json.dumps(audit, indent=2) + "\n")
    print("[SDR]", json.dumps(audit), flush=True)
    return audit
