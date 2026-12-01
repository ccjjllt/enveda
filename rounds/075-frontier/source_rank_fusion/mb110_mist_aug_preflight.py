"""Freeze an MB110 comparison of measured fragments against fixed controls."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import e18057_mist_aug_transfer as aug
import mb110_maxsim_deep_recall as pool
import mb110_mist_deep_reservoir as previous
import mb110_v80_deep_c34_score as stock
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
SLUG = "enveda-075-mb110-mist-aug-preflight"
PLAN = "mb110_mist_aug_plan.json"
SEAL = "mb110_mist_aug_plan_seal.json"
POLICY = (
    "Keep first five distinct archived C34 formulas, after native protonated 10 ppm feasibility, in old order. "
    "Retain the original first formula binding where feasible. Hold candidate budgets and within-formula slots fixed. "
    "Use measured spectrum, matched formula/precursor/ion/instrument with fragments removed, and the pre-existing "
    "signed 0.1 Da fragment shift. Include a same-ion, same-instrument, same measured-energy wrong spectrum only "
    "when precursor agreement is within 10 ppm. A single fixed bit permutation is the density-preserving control. "
    "Append no structures to the original slate. Compute deep within-formula retrieval independently on the sealed "
    "C34 reservoir. Candidate truth and exact catalog strata have no role in selecting formulas or controls."
)


def preflight():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    require_blind(inputs)
    eligible = json.loads(checked(file_for(inputs, PINS["eligible_ref"], "diffms_mb110_mist_eligible.json"),
                                  PINS["eligible_sha256"]))
    roster = json.loads(checked(file_for(inputs, FREEZE_REF, "diffms_mb110_roster.json"), FREEZE_SHA256))
    query = file_for(inputs, QUERY_REF, "test.parquet")
    with query.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != QUERY_SHA256:
            raise ValueError("Changed anonymous measured spectrum input")
    rows = pq.read_table(query, columns=["molecule_id", "spectrum_id", "adduct", "instrument_type",
                                        "precursor_mz", "collision_energy_ev", "ms2_mzs"]).to_pylist()
    by_spectrum = {r["spectrum_id"]: r for r in rows}
    if len(rows) != 170 or len(by_spectrum) != len(rows) or len(eligible) != 53 or not set(eligible) <= roster.keys():
        raise ValueError("Original independently held cohort changed")
    scans = {mid: by_spectrum[roster[mid]["spectrum_id"]] for mid in sorted(eligible)}
    if any(r["adduct"] != "[M+H]+" or r["molecule_id"] != mid for mid, r in scans.items()):
        raise ValueError("Expected the original measured protonated scan")

    root = file_for(inputs, BASE_REF, "koushik_stock.csv").parent
    reference = original_slates(checked(root / "koushik_stock.csv", BASE_STOCK_PIN))
    pc = json.loads(checked(root / "pc_lists.json", PC_SHA256))
    manifest, table = read_reservoir(inputs, PINS["pool_ref"], PINS["pool_sha256"])
    if manifest["output"]["sha256"] != PINS["pool_rows_sha256"]:
        raise ValueError("The verified normalized C34 reservoir changed")

    def features(literal):
        mol = Chem.MolFromSmiles(literal)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
            return None, None
        return CalcMolFormula(mol), CalcExactMolWt(mol)

    plan, counters = {}, Counter()
    for mid, scan in scans.items():
        precursor = float(scan["precursor_mz"])
        tolerance = precursor * 1.e-5
        feasible = []
        for literal in pc[mid]["pc"]:
            formula, mass = features(literal)
            if formula is not None and formula not in feasible and abs(mass + 1.007276466621 - precursor) <= tolerance:
                feasible.append(formula)
            if len(feasible) == 5:
                break
        formulas = feasible
        head_groups = Counter(features(literal)[0] for literal in reference[mid][:5])
        donors = [(abs(float(other["precursor_mz"]) - precursor), other_mid)
                  for other_mid, other in scans.items() if (other_mid != mid
                  and other["adduct"] == scan["adduct"] and other["instrument_type"] == scan["instrument_type"]
                  and other["collision_energy_ev"] and other["collision_energy_ev"] == scan["collision_energy_ev"]
                  and other["ms2_mzs"] != scan["ms2_mzs"]
                  and abs(float(other["precursor_mz"]) - precursor) <= tolerance)]
        donor = min(donors)[1] if donors else None
        plan[mid] = dict(spectrum_id=scan["spectrum_id"], formulas=formulas,
                         wrong_spectrum_id=scans[donor]["spectrum_id"] if donor else None,
                         fixed_shift=float(roster[mid]["fragment_shift_da"]), deep_counts={})
        counters.update(cases=1, feasible_first=bool(formulas and formulas[0] == roster[mid]["formula"]),
                        hypothesis_positions=len(formulas), at_least_two_formulas=len(formulas) >= 2,
                        strict_wrong=donor is not None,
                        writable_head5=any(head_groups[f] >= 2 for f in formulas))

    expected = {mid: result["normalized"] for mid, result in manifest["counts"].items()}
    for mid, data in cases_from_row_groups(table, expected, ("molecule_id", "rank", "smiles")):
        if mid not in plan:
            continue
        candidates = Counter()
        for rank, literal in zip(data["rank"], data["smiles"], strict=True):
            formula, _ = features(literal)
            if formula in plan[mid]["formulas"]:
                candidates[formula] += 1
                counters.update(deep_candidate_positions=1, beyond_original_c34_100=int(rank > 100))
        plan[mid]["deep_counts"] = candidates
    if set(plan) != set(eligible) or not counters["deep_candidate_positions"]:
        raise ValueError("No authenticated blind comparison cohort or candidate pool remains")
    raw = (json.dumps(plan, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
    (out / PLAN).write_bytes(raw)
    seal = dict(status="sealed", private=True, no_labels=True, competition_submission=False, no_model_requests=True,
                policy=POLICY, plan_sha256=sha256(raw).hexdigest(), counts=counters,
                eligibility_scope="Experimental MSG identity and scaffold isolation. Synthetic exposure not assigned.",
                bit_permutation_seed=20261201, fingerprint_width=4096,
                runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (out / SEAL).write_text(json.dumps(seal, indent=2, allow_nan=False) + "\n")
    print(json.dumps(seal), flush=True)


def build(out):
    shared = run_path(str(HERE.parent / "virtual_np/build.py"))
    evidence = json.loads((REFS / "075-diffms-v3-public-assets-2026-12-01.json").read_bytes())["blind_protocol"]
    query = json.loads((REFS / "075-mb110-native-ce-query-transport-retry-2026-11-30.json").read_bytes())
    archive = json.loads((REFS / "075-jiyujia-mb110-c34-full-reservoir-v2-2026-11-30.json").read_bytes())
    if query["status"] != "VERIFIED_BRIDGE" or evidence["freeze_status"] != "COMPLETE":
        raise ValueError("Expected verified anonymous formula and measured-scan versions")
    pins = previous.verified_pins()
    constants = dict(PLAN=PLAN, SEAL=SEAL, POLICY=POLICY, PINS=pins,
                     FREEZE_REF=evidence["freeze_ref"], FREEZE_SHA256=evidence["freeze_result"]["roster_sha256"],
                     QUERY_REF=query["ref"], QUERY_SHA256=query["result"]["output"]["sha256"],
                     BASE_REF=stock.BASE_REF, BASE_STOCK_PIN=stock.BASE_STOCK_PIN,
                     PC_SHA256=archive["result"]["inputs"]["pc_lists_sha256"])
    constants.update({key: getattr(pool, key) for key in ("PREP_FILE", "PREP_SEAL", "LIMIT", "SCANS", "CASES")})
    mounts = [constants["FREEZE_REF"], constants["QUERY_REF"], stock.BASE_REF, pins["eligible_ref"], pins["pool_ref"]]
    code = "\n\n".join((
        "import csv,json,subprocess,sys\nfrom collections import Counter\nfrom hashlib import file_digest,sha256\n"
        "from io import BytesIO,StringIO\nfrom pathlib import Path\nimport pyarrow.parquet as pq\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        shared["METRIC_BOOTSTRAP"], "\n".join(f"{name}={value!r}" for name, value in constants.items()),
        functions(HERE / "sim_pair_real_blind.py", ("file_for", "checked", "original_slates")),
        *map(getsource, (pool.require_blind, pool.checked_parquet, pool.cases_from_row_groups, pool.read_reservoir)),
        getsource(preflight), "preflight()\n",
    ))
    compile(code, SLUG, "exec")
    meta = dict(id=f"jiyujia/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[shared["WHEEL"] + "/1"], docker_image=shared["IMAGE"])
    return write_package(out, meta, code.encode(), dict(stage="preflight", device="CPU", output=SEAL,
                         optional_exact_catalog_ref=aug.CATALOG_REF))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
