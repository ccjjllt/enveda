"""Evaluate precursor mass for all supported adducts and fragment evidence for M±H."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import formula_blind as base

PROTON = base.PROTON
WATER = 18.010564684
SHIFTS = {
    "[M+H]+": PROTON, "[M-H]-": -PROTON, "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158, "[M+NH4]+": 18.033823, "[M-H2O+H]+": PROTON-WATER,
    "[M-2H2O+H]+": PROTON-2*WATER, "[M-H2O-H]-": -PROTON-WATER,
}
FRAGMENT_ADDUCTS = {"[M+H]+", "[M-H]-"}
FIELDS = {"precursor_mz", "adduct", "polarity", "collision_energy_ev",
          "mzs", "intensities", "molecule_id", "spectrum_id", "instrument_type"}


def load_queries(blob, expected):
    if sha256(blob).hexdigest() != expected:
        raise ValueError("Source-curated anonymous spectra do not match their seal")
    grouped = defaultdict(list)
    scan_ids = set()
    for row in json.loads(blob):
        if set(row) != FIELDS or row["adduct"] not in SHIFTS:
            raise ValueError("Invalid anonymous spectral schema")
        if row["spectrum_id"] in scan_ids or len(row["mzs"]) != len(row["intensities"]):
            raise ValueError("Duplicate spectrum ID or inconsistent arrays")
        sign = "positive" if row["adduct"].endswith("+") else "negative"
        if row["polarity"] != sign or not np.isfinite(
            [row["precursor_mz"], *row["mzs"], *row["intensities"]]).all():
            raise ValueError("Inconsistent polarity or non-finite values")
        if len(row["mzs"]) < 4 or row["precursor_mz"] <= 0:
            raise ValueError("Too few measured peaks or a nonpositive precursor")
        scan_ids.add(row["spectrum_id"])
        grouped[row["molecule_id"]].append(row)
    return grouped


def measured_neutral(row):
    return float(row["precursor_mz"] - SHIFTS[row["adduct"]])


def formula_rank(blob, expected, out):
    roster = load_queries(blob, expected)
    if not roster:
        raise ValueError("No measured MS2 queries survived the frozen source curation")
    rows = {}
    for q, scans in sorted(roster.items()):
        neutral = [measured_neutral(scan) for scan in scans]
        center = float(np.median(neutral))
        tolerance = max(.005, center * 10e-6)
        formulas, errors = base.enumerate_formulas(center, tolerance, base.MAXIMA, 1)
        mass_order = sorted((float(error), base.hill_formula(formula))
                            for formula, error in zip(formulas, errors, strict=True))
        eligible = [
            dict(query_id=q, scan_id=scan["spectrum_id"],
                 peaks=list(zip(scan["mzs"], scan["intensities"], strict=True)),
                 precursor_mz=scan["precursor_mz"], ion_type=scan["adduct"])
            for scan in scans if scan["adduct"] in FRAGMENT_ADDUCTS
        ]
        # The original subformula model is only calibrated for proton exchange.
        fragments, fragment_scan_counts = base.rank(eligible) if eligible else (None, [])
        rows[q] = dict(
            scan_ids=[scan["spectrum_id"] for scan in scans], adducts=dict(Counter(scan["adduct"] for scan in scans)),
            measured_neutral_da=neutral, neutral_center_da=center, mass_tolerance_da=tolerance,
            mass_only=[dict(formula=formula, rank=i, mass_error_ppm=error / center * 1e6)
                       for i, (error, formula) in enumerate(mass_order, 1)],
            source_fragment_model=fragments, fragment_scan_counts=fragment_scan_counts,
        )
    out.mkdir(exist_ok=True, parents=True)
    result = (json.dumps(rows, separators=(",", ":"), allow_nan=False) + "\n").encode()
    (out / "sinularia_formula_predictions.json").write_bytes(result)
    seal = dict(status="sealed", query_sha256=expected, prediction_sha256=sha256(result).hexdigest(),
                driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                fragment_model_sha256=sha256(Path(base.__file__).read_bytes()).hexdigest(),
                compounds=len(rows), scans=sum(len(r["scan_ids"]) for r in rows.values()),
                fragment_compounds=sum(r["source_fragment_model"] is not None for r in rows.values()),
                policy="Mass-only enumerates at the median of anonymous calibrated neutral masses. "
                       "The fixed fragment ranker uses only positive protonated and negative deprotonated scans.")
    (out / "sinularia_formula_seal.json").write_text(json.dumps(seal, indent=2) + "\n")
    print(seal, flush=True)
