"""H1N1 bounded shortlist evidence reranker (Exp375/378/382).

Runs AFTER VT (and VT x Analog Agree / Tail Restore) and BEFORE Forward MS/MS
Isomer Fusion v2 (Guarded ICE+GL v2). Uses formula neutral-mass accuracy,
top-10 formula consensus, PubChem/PubMed documentation depth, LOTUS origin
references, and source breadth from attached public databases (`pool_meta.parquet`
and `pubchemlite_annotations.parquet`), with zero query labels.
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
import shutil
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MASSES = dict(
    C=12.0,
    H=1.00782503223,
    N=14.00307400443,
    O=15.99491461957,
    S=31.9720711744,
    P=30.97376199842,
    F=18.99840316273,
    Cl=34.968852682,
    Br=78.9183376,
    I=126.9044719,
    Si=27.976926535,
)
MODES = ("documentation", "formula_consensus", "source_agreement", "corroborated_challenger")

_FALLBACK_ADDUCT_DELTA = {
    "[M+H]+": 1.007276466812,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": -17.003289,
    "[M-2H2O+H]+": -35.013854,
    "[M-H]-": -1.007276466812,
    "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M-H2O-H]-": -19.01784,
}


def formula_mass(formula: str) -> float | None:
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not parts or "".join(a + b for a, b in parts) != formula or any(a not in MASSES for a, b in parts):
        return None
    return sum(MASSES[a] * int(b or 1) for a, b in parts)


def evidence_order(rows: list[tuple], neutral: float | None, mode: str, scale: float = 1.0) -> list[int]:
    """Bounded shortlist permutation for `(formula, lsid, lpmid, lotus, npflags, src)` tuples."""
    formulas: Counter[str] = Counter()
    for i, row in enumerate(rows[:10]):
        if row[0]:
            formulas[row[0]] += 1.0 / math.sqrt(1.0 + i)
    f_total = sum(formulas.values())
    scores: list[float] = []
    independent: list[tuple[float, float, float]] = []
    for i, (formula, lsid, lpmid, lotus, npflags, src) in enumerate(rows):
        mass = formula_mass(formula)
        ppm = abs(mass - neutral) / neutral * 1e6 if neutral and mass else None
        mass_score = math.exp(-0.5 * (ppm / 5.0) ** 2) if ppm is not None else 0.5
        citation = min(1.0, float(lpmid) / 3.0)
        origin = min(1.0, math.log1p(float(lotus)) / 2.0)
        breadth = min(1.0, bin(int(src)).count("1") / 4.0)
        docs = 0.46 * citation + 0.31 * origin + 0.13 * min(1.0, float(lsid) / 5.0) + 0.10 * breadth
        agreement = min(citation, max(origin, 0.65 * bool(npflags)))
        consensus = (formulas[formula] / f_total) if (f_total and formula) else 0.0
        independent.append((citation, origin, agreement))
        if mode == "documentation":
            signal = 1.65 * docs + 0.35 * agreement
        elif mode == "formula_consensus":
            signal = 0.75 * mass_score + 0.50 * consensus + 1.10 * docs
        elif mode == "source_agreement":
            signal = 1.10 * docs + 0.85 * agreement + 0.35 * breadth
        else:
            signal = 1.30 * docs + 1.00 * agreement + 0.25 * mass_score
        scores.append(-math.log1p(i) + float(scale) * signal)

    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    if len(order) > 1 and order[0] != 0:
        j = order[0]
        keep = mode == "source_agreement" or j > 3
        if mode == "corroborated_challenger":
            keep = keep or not (
                j <= 2
                and rows[0][0]
                and rows[0][0] == rows[j][0]
                and independent[j][0] >= 0.55
                and independent[j][1] >= 0.45
                and (scores[j] - scores[0]) >= 0.15
            )
        if keep:
            order.remove(0)
            order.insert(0, 0)
    return order


def catalogue(pool_file: Path, annotation_file: Path, wanted: set[str]) -> dict[str, tuple]:
    """Look up structure metadata in attached PubChemLite/pool popularity databases."""
    cols = ["lsid", "lpmid", "lotus_refs", "np", "src_mask"]
    pool = pd.read_parquet(pool_file, columns=["key"])
    mask = pool.key.isin(wanted).to_numpy()
    ix = np.flatnonzero(mask)
    nums = [np.load(Path(annotation_file).parent / ("pool_" + c + ".npy"), mmap_mode="r")[ix] for c in cols]
    result = dict(zip(pool.key[mask], zip(*nums)))
    lite = pd.read_parquet(annotation_file, columns=["ik14", *cols])
    for key, *vals in lite[lite.ik14.isin(wanted)].itertuples(index=False, name=None):
        old = result.get(key, (0, 0, 0, 0, 0))
        result[key] = tuple(max(a, b) for a, b in zip(old[:3], vals[:3])) + (
            int(old[3]) | int(vals[3]),
            int(old[4]) | int(vals[4]),
        )
    return result


def _load_mass_module(assets: Path):
    hits = sorted(assets.rglob("casmi26-v4b-models/code/casmi/chem.py"), key=lambda p: len(str(p)))
    if not hits:
        hits = sorted(assets.rglob("casmi/chem.py"), key=lambda p: len(str(p)))
    if hits:
        spec = importlib.util.spec_from_file_location("casmi_mass_conversion", str(hits[0]))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return None


def _fallback_neutral_mass(precursor_mz: pd.Series, adduct: pd.Series) -> pd.Series:
    offs = adduct.astype(str).map(_FALLBACK_ADDUCT_DELTA)
    return pd.to_numeric(precursor_mz, errors="coerce") - offs


def apply_overlay(
    mode: str,
    submission: Path | str,
    competition: Path | str,
    assets: Path | str,
    scale: float = 1.35,
    save_backup: bool = True,
    guarded: bool = False,
    tau_lib: float = 0.80,
) -> dict[str, Any]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    sub_p = Path(submission)
    comp_p = Path(competition)
    assets_p = Path(assets)
    root_p = sub_p.parent

    # Always snapshot the post-VT / pre-Cell-29 state before H1N1/ICE+GL mutate submission.csv
    shutil.copy2(sub_p, sub_p.with_name("submission_pre_29b.csv"))

    pool_hits = sorted(assets_p.rglob("casmi26-v2-pool/pool_meta.parquet"), key=lambda p: len(str(p)))
    if not pool_hits:
        pool_hits = sorted(assets_p.rglob("pool_meta.parquet"), key=lambda p: len(str(p)))
    assert pool_hits, "pool_meta.parquet not found under assets"
    pool = pool_hits[0]

    ann_hits = sorted(
        [
            p
            for p in assets_p.rglob("pubchemlite_annotations.parquet")
            if "casmi26-pubchem-popularity-prior" in str(p) and (p.parent / "pool_lsid.npy").is_file()
        ],
        key=lambda p: len(str(p)),
    )
    if not ann_hits:
        ann_hits = sorted(
            [p for p in assets_p.rglob("pubchemlite_annotations.parquet") if (p.parent / "pool_lsid.npy").is_file()],
            key=lambda p: len(str(p)),
        )
    assert ann_hits, "pubchemlite_annotations.parquet + pool_lsid.npy not found under assets"
    annotation = ann_hits[0]

    mass_module = _load_mass_module(assets_p)
    spectra = pd.read_parquet(comp_p / "test.parquet", columns=["molecule_id", "adduct", "precursor_mz"])
    if mass_module is not None and hasattr(mass_module, "neutral_mass"):
        spectra["neutral"] = mass_module.neutral_mass(spectra.precursor_mz, spectra.adduct)
    else:
        spectra["neutral"] = _fallback_neutral_mass(spectra.precursor_mz, spectra.adduct)
    masses = spectra.groupby(spectra["molecule_id"].astype(str)).neutral.median().dropna().to_dict()

    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    assert sub.molecule_id.is_unique and set(sub.molecule_id.astype(str)) <= set(spectra.molecule_id.astype(str))
    col = "smiles" if "smiles" in sub else "predicted_smiles"

    @lru_cache(maxsize=None)
    def identify(smiles: str) -> tuple[str, str]:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            return "", ""
        key = ""
        if mass_module is not None and hasattr(mass_module, "score_key"):
            key = mass_module.score_key(smiles) or ""
        if not key:
            key = Chem.MolToInchiKey(mol)[:14]
        return key, rdMolDescriptors.CalcMolFormula(mol)

    lists = [s.split(";") if ";" in s else s.split() for s in sub[col]]
    keys = {identify(s)[0] for lst in lists for s in lst[:25]} - {""}
    priors = catalogue(pool, annotation, keys)

    lib_max_map: dict[str, float] = {}
    pre_apex_r1: dict[str, str] = {}
    post_apex_r1: dict[str, str] = {}
    if guarded:
        ev_p = root_p / "frozen_candidate_evidence.parquet"
        if ev_p.is_file():
            ev_df = pd.read_parquet(ev_p, columns=["molecule_id", "library_max"])
            lib_max_map = {
                str(k): float(v)
                for k, v in ev_df.groupby("molecule_id")["library_max"].max().to_dict().items()
                if v is not None and math.isfinite(float(v))
            }
        pre_apex_p = root_p / "submission_pre_apex_extlib.csv"
        if pre_apex_p.is_file():
            pa_df = pd.read_csv(pre_apex_p, dtype=str, keep_default_na=False)
            pa_col = "smiles" if "smiles" in pa_df.columns else "predicted_smiles"
            pre_apex_r1 = {str(m): str(s).replace(" ", ";").split(";")[0] for m, s in zip(pa_df.molecule_id, pa_df[pa_col])}
        for ckpt_name in ("submission_pre_p5tail.csv", "submission_pre_uniq.csv", "submission_pre_npx.csv", "submission_pre_e180x.csv"):
            cp = root_p / ckpt_name
            if cp.is_file():
                cdf = pd.read_csv(cp, dtype=str, keep_default_na=False)
                c_col = "smiles" if "smiles" in cdf.columns else "predicted_smiles"
                post_apex_r1 = {str(m): str(s).replace(" ", ";").split(";")[0] for m, s in zip(cdf.molecule_id, cdf[c_col])}
                break

    changed = 0
    leaders = 0
    protected = 0
    for i, (mid, lst) in enumerate(zip(sub.molecule_id.astype(str), lists)):
        if len(lst) < 2:
            continue
        if guarded:
            cur_post_r1 = post_apex_r1.get(mid, lst[0] if lst else "")
            is_apex = bool(mid in pre_apex_r1 and pre_apex_r1[mid] and pre_apex_r1[mid] != cur_post_r1)
            if lib_max_map.get(mid, 0.0) >= float(tau_lib) or is_apex:
                protected += 1
                continue
        rows = []
        for smiles in lst[:25]:
            key, formula = identify(smiles)
            rows.append((formula, *priors.get(key, (0, 0, 0, 0, 0))))
        order = evidence_order(rows, masses.get(mid), mode, scale=scale)
        assert sorted(order) == list(range(len(rows)))
        if mode == "source_agreement":
            assert order[0] == 0
        ranked = [lst[j] for j in order] + lst[25:]
        if ranked != lst:
            changed += 1
            leaders += int(ranked[0] != lst[0])
            sep = ";" if ";" in sub.at[i, col] else " "
            sub.at[i, col] = sep.join(ranked)

    if save_backup:
        shutil.copy2(sub_p, sub_p.with_name("submission_pre_h1n1.csv"))
    tmp = sub_p.with_suffix(".h1n1.tmp.csv")
    sub.to_csv(tmp, index=False)
    check = pd.read_csv(tmp, dtype=str, keep_default_na=False)
    assert check.equals(sub)
    tmp.replace(sub_p)

    diag = dict(
        status="applied",
        method=mode,
        scale=float(scale),
        guarded=bool(guarded),
        tau_lib=float(tau_lib),
        rows=int(len(sub)),
        protected_mols=int(protected),
        changed_lists=int(changed),
        changed_leaders=int(leaders),
        matched_structures=int(len(priors)),
        unique_structures=int(len(keys)),
        neutral_mass_rows=int(sum(str(k) in masses for k in sub.molecule_id)),
    )
    (sub_p.parent / "evidence-diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n")
    print("[h1n1]", json.dumps(diag), flush=True)
    return diag
