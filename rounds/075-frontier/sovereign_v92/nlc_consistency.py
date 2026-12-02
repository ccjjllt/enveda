"""NLC: Exact-structure labile-bond neutral-loss consistency reranker (Exp375/382).

Computes diagnostic neutral losses directly from candidate molecular graphs
(O-glycosides, C-glycosides, acyl esters, sulfates, phosphates + disjoint pair
sums) with no external loss table, scores each candidate by the fraction of
diagnostic MS/MS intensity explained, and reranks ranks 2-25 via
`key = -ln(rank) + w * score` (rank 1 locked by default; optional gated rank-1
swap via `rank1=True`).
"""
from __future__ import annotations

import glob
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NLC_VERSION = "1.0.0"
NLC_DEFAULT_W = 1.0
NLC_DEFAULT_RANK1 = False
NLC_LEAD_MAX = 0.10
NLC_CHAL_MIN = 0.70
NLC_STRENGTH = 0.15
NLC_LIB_TAU = 0.90
NLC_MIN_LOSS = 75.0
NLC_MIN_INT = 0.02
NLC_MIN_DIAG = 0.05
NLC_TOL_DA = 0.004
NLC_TOL_PPM = 8.0
NLC_MAX_GROUPS = 12
NLC_CAP_S = 900.0

_NLC_H = 1.00782503207
_NLC_O = 15.99491461956
_NLC_NH3 = 17.02654910
_NLC_HCOOH = 46.00547930
_NLC_CROSS_RING = (120.04226, 90.03169)  # C4H8O4, C3H6O3 from a C-hexoside


def _nlc_array(x: Any) -> np.ndarray:
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except ValueError:
            x = x.replace(",", " ").strip("[]").split()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _nlc_side_mass(mol, start: int, cut: int, iso) -> tuple[float, frozenset[int]]:
    seen, stack = {start}, [start]
    while stack:
        atom = mol.GetAtomWithIdx(stack.pop())
        for nb in atom.GetNeighbors():
            idx = nb.GetIdx()
            if idx != cut and idx not in seen:
                seen.add(idx)
                stack.append(idx)
    mass = 0.0
    for idx in seen:
        atom = mol.GetAtomWithIdx(idx)
        mass += iso(atom.GetSymbol()) + _NLC_H * (
            atom.GetTotalNumHs() + (1 if atom.GetFormalCharge() < 0 else 0)
        )
    return mass, frozenset(seen)


def _nlc_anomeric(mol, atom, other_idx: int) -> bool:
    if atom.GetSymbol() != "C" or atom.GetIsAromatic() or not atom.IsInRing():
        return False
    for nb in atom.GetNeighbors():
        if nb.GetIdx() != other_idx and nb.GetSymbol() == "O" and nb.IsInRing():
            bond = mol.GetBondBetweenAtoms(atom.GetIdx(), nb.GetIdx())
            if bond is not None and bond.IsInRing():
                return True
    return False


def nlc_losses(smiles: str, cache: dict[str, np.ndarray | None] | None = None, max_groups: int = NLC_MAX_GROUPS) -> np.ndarray | None:
    if cache is not None and smiles in cache:
        return cache[smiles]
    from rdkit import Chem

    out = None
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        pt = Chem.GetPeriodicTable()
        iso = pt.GetMostCommonIsotopeMass
        groups = []
        for bond in mol.GetBonds():
            if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
                continue
            a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
            for o, x in ((a1, a2), (a2, a1)):
                if o.GetSymbol() == "O" and o.GetDegree() == 2:
                    if _nlc_anomeric(mol, x, o.GetIdx()):
                        m, side = _nlc_side_mass(mol, x.GetIdx(), o.GetIdx(), iso)
                        groups.append(((m - _NLC_H,), side))
                    elif x.GetSymbol() == "C" and any(
                        nb.GetBondType() == Chem.BondType.DOUBLE and nb.GetOtherAtom(x).GetSymbol() == "O"
                        for nb in x.GetBonds()
                    ):
                        m, side = _nlc_side_mass(mol, x.GetIdx(), o.GetIdx(), iso)
                        groups.append(((m - _NLC_H, m + _NLC_O + _NLC_H), side))
                    elif x.GetSymbol() == "S":
                        m, side = _nlc_side_mass(mol, x.GetIdx(), o.GetIdx(), iso)
                        groups.append(((m - _NLC_H,), side))
                    elif x.GetSymbol() == "P":
                        m, side = _nlc_side_mass(mol, x.GetIdx(), o.GetIdx(), iso)
                        groups.append(((m - _NLC_H, m + _NLC_O + _NLC_H), side))
                elif o.GetIsAromatic() and o.GetSymbol() == "C" and _nlc_anomeric(mol, x, o.GetIdx()):
                    groups.append((_NLC_CROSS_RING, frozenset()))
        groups = groups[: int(max_groups)]
        losses = [d for g, _ in groups for d in g]
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if groups[i][1] and groups[j][1] and not (groups[i][1] & groups[j][1]):
                    losses.append(groups[i][0][0] + groups[j][0][0])
        out = np.unique(np.round(np.asarray(losses, dtype=np.float64), 5))
    if cache is not None:
        cache[smiles] = out
    return out


def nlc_spectra(
    sub_df: pd.DataFrame,
    min_loss: float = NLC_MIN_LOSS,
    min_int: float = NLC_MIN_INT,
    tol_da: float = NLC_TOL_DA,
    tol_ppm: float = NLC_TOL_PPM,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    specs = []
    for r in sub_df.itertuples(index=False):
        adduct = str(r.adduct)
        if adduct.endswith(("2+", "2-")):
            continue
        prec = float(r.precursor_mz)
        mz, it = _nlc_array(r.ms2_mzs), _nlc_array(r.ms2_normalized_intensities)
        if len(mz) != len(it) or not len(mz) or not np.isfinite(prec):
            continue
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        mz, it = mz[ok], it[ok]
        if not len(it):
            continue
        it = it / it.max()
        loss = prec - mz
        keep = (it >= min_int) & (loss >= min_loss)
        if not keep.any():
            continue
        shifts = [0.0]
        if "NH4" in adduct:
            shifts.append(_NLC_NH3)
        if "FA" in adduct or "HCOO" in adduct:
            shifts.append(_NLC_HCOOH)
        variants = np.stack([loss[keep] - s for s in shifts], 1)
        specs.append((max(tol_da, tol_ppm * 1e-6 * prec), it[keep], variants))
    return specs


def nlc_scores(
    specs: list[tuple[float, np.ndarray, np.ndarray]],
    cands: list[str],
    loss_cache: dict[str, np.ndarray | None] | None = None,
    min_diag: float = NLC_MIN_DIAG,
) -> tuple[np.ndarray | None, float]:
    losses = [nlc_losses(s, cache=loss_cache) for s in cands]
    per, strength = [], 0.0
    for tol, it, var in specs:
        ex = np.zeros((len(cands), len(it)), dtype=bool)
        for k, d in enumerate(losses):
            if d is not None and len(d):
                ex[k] = (np.abs(var[:, :, None] - d[None, None, :]) <= tol).any(axis=(1, 2))
        diag = ex.any(axis=0)
        total = float(it[diag].sum())
        if total < min_diag:
            continue
        strength = max(strength, total)
        per.append((ex[:, diag] * it[diag]).sum(axis=1) / total)
    if not per:
        return None, 0.0
    return np.mean(per, axis=0), strength


def _nlc_formula(smiles: str, cache: dict[str, str | None]) -> str | None:
    if smiles not in cache:
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula

        mol = Chem.MolFromSmiles(smiles)
        cache[smiles] = CalcMolFormula(mol) if mol is not None else None
    return cache[smiles]


def nlc_rerank(
    cand_list: list[str],
    score: np.ndarray,
    strength: float,
    protect: bool,
    w: float = NLC_DEFAULT_W,
    rank1: bool = NLC_DEFAULT_RANK1,
    lead_max: float = NLC_LEAD_MAX,
    chal_min: float = NLC_CHAL_MIN,
    min_strength: float = NLC_STRENGTH,
    formula_cache: dict[str, str | None] | None = None,
) -> tuple[list[str], bool]:
    keys = [-math.log(i + 1) + float(w) * float(score[i]) for i in range(len(cand_list))]
    order = [0] + sorted(range(1, len(cand_list)), key=lambda i: -keys[i])
    out, swapped = [cand_list[i] for i in order], False
    if rank1 and not protect and len(cand_list) > 1 and strength >= min_strength and float(score[0]) <= lead_max:
        fcache = formula_cache if formula_cache is not None else {}
        f1 = _nlc_formula(cand_list[0], fcache)
        for i in (1, 2):
            if (
                i < len(cand_list)
                and float(score[i]) >= chal_min
                and f1 is not None
                and _nlc_formula(cand_list[i], fcache) == f1
            ):
                rest = [x for x in out if x not in (cand_list[0], cand_list[i])]
                out, swapped = [cand_list[i], cand_list[0]] + rest, True
                break
    return out, swapped


def apply_nlc(
    work: Path | str,
    comp: Path | str | None,
    is_rerun: bool,
    enabled: bool = True,
    w: float = NLC_DEFAULT_W,
    rank1: bool = NLC_DEFAULT_RANK1,
    cap_s: float = NLC_CAP_S,
) -> dict[str, Any]:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    work_p = Path(work)
    if not enabled:
        return {"status": "disabled", "version": NLC_VERSION}

    sub_path = work_p / "submission.csv"
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"], list(sub.columns)

    comp_p = (
        Path(comp)
        if comp is not None
        else Path(sorted(glob.glob("/kaggle/input/**/sample_submission.csv", recursive=True), key=len)[0]).parent
    )
    te = pd.read_parquet(
        comp_p / "test.parquet",
        columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    )
    groups = {str(m): g for m, g in te.groupby("molecule_id", sort=False)}

    lib: dict[str, float] = {}
    pre: dict[str, str] = {}
    ev = work_p / "frozen_candidate_evidence.parquet"
    pre_path = work_p / "submission_pre_apex_extlib.csv"
    if ev.is_file():
        lib = (
            pd.read_parquet(ev, columns=["molecule_id", "library_max"])
            .groupby("molecule_id")
            .library_max.max()
            .to_dict()
        )
        lib = {str(k): float(v) for k, v in lib.items()}
    if pre_path.is_file():
        pre = {
            str(m): str(x).split(";")[0]
            for m, x in pd.read_csv(pre_path, dtype=str, keep_default_na=False).values
        }
    if rank1 and is_rerun:
        assert ev.is_file() and pre_path.is_file(), "NLC rank-1 gates need evidence and pre-overlay files"

    loss_cache: dict[str, np.ndarray | None] = {}
    formula_cache: dict[str, str | None] = {}
    new_smiles: list[str] = []
    report: dict[str, Any] = dict(
        status="applied",
        lists=int(len(sub)),
        with_losses=0,
        reordered=0,
        rank1_swaps=0,
        unreadable=0,
        timed_out=0,
    )
    for mid, raw in zip(sub.molecule_id.astype(str), sub.smiles):
        cand_list = [t for t in str(raw).split(";") if t][:25]
        if len(cand_list) < 2 or mid not in groups or (time.time() - t0) > float(cap_s):
            report["timed_out"] += int((time.time() - t0) > float(cap_s))
            new_smiles.append(raw)
            continue
        score, strength = nlc_scores(nlc_spectra(groups[mid]), cand_list, loss_cache=loss_cache)
        if score is None:
            new_smiles.append(raw)
            continue
        report["with_losses"] += 1
        report["unreadable"] += sum(loss_cache.get(s) is None for s in cand_list)
        protect = lib.get(mid, 0.0) >= NLC_LIB_TAU or (mid in pre and pre[mid] != cand_list[0])
        reranked, swapped = nlc_rerank(
            cand_list, score, strength, protect, w=w, rank1=rank1, formula_cache=formula_cache
        )
        assert sorted(reranked) == sorted(cand_list), mid
        if not rank1:
            assert reranked[0] == cand_list[0], f"NLC rank-1 lock violated on {mid}"
        report["reordered"] += int(reranked != cand_list)
        report["rank1_swaps"] += int(swapped)
        new_smiles.append(";".join(reranked))

    res = sub.copy()
    res["smiles"] = new_smiles
    sub.to_csv(work_p / "submission_pre_nlc.csv", index=False)
    tmp = work_p / "submission.nlc_tmp.csv"
    res.to_csv(tmp, index=False)
    os.replace(tmp, sub_path)
    report.update(version=NLC_VERSION, rank1_rule=bool(rank1), w=float(w), seconds=round(time.time() - t0, 2))
    (work_p / "nlc_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[nlc]", json.dumps(report), flush=True)
    return report
