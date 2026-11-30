"""Compare the host's fixed positive-ion offset with the independently fitted Class1 correction."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
SLUG = "enveda-075-class1-electron-convention"
HOST_ELECTRON_OFFSET_DA = .000548
ARMS = ("raw", "fitted", "official_positive", "official_then_full_fitted")


def audit(tmp, out, prior, prediction_slug, prediction_pin):
    import numpy as np

    seal_path = mounted(prediction_slug, "calibration_seal.json")
    seal = json.loads(payload(seal_path, prediction_pin))
    pred = json.loads(payload(seal_path.with_name("calibration_predictions.json"), seal["prediction_sha256"]))
    labels = {r["molecule_id"]: r["truth_smiles"] for r in checked_labels(tmp)}
    if seal["status"] != "sealed_predictions" or seal["cases"] != 48 or len(pred["measurements"]) != 184 or seal["query_sha256"] != QUERY_PIN:
        raise ValueError("Different Class1 prediction lineage or input roster")
    groups = defaultdict(dict)
    for r in pred["measurements"]:
        mid, ion = r["molecule_id"], r["ion"]
        neutral = neutral_structure(labels[mid])
        if neutral is None:
            raise ValueError("Unexpected non-neutral truth in the Class1 holdout")
        exact = neutral[0] + SHIFTS[ion]
        raw, fitted = r["raw_mz"], r["calibrated_mz"]
        offset = HOST_ELECTRON_OFFSET_DA if ion.endswith("+") else 0.
        masses = (raw, fitted, raw - offset, (raw - offset) * fitted / raw)
        groups[mid, ion][raw] = [ion_error(mz, exact) for mz in masses]
    controls = {(r["molecule_id"], r["ion"]): r for r in csv.DictReader((tmp / "prior_rows.csv").read_text().splitlines())}
    if groups.keys() != controls.keys() or len(groups) != 76:
        raise ValueError("Class1 comparison does not reproduce previous group roster")
    rows = []
    for (mid, ion), obs in sorted(groups.items()):
        medians = np.median(list(obs.values()), axis=0).tolist()
        old = controls[mid, ion]
        if abs(medians[0] - float(old["raw_ppm"])) > 1e-10 or abs(medians[1] - float(old["calibrated_ppm"])) > 1e-10:
            raise ValueError("Exact pre-frozen Class1 controls changed")
        rows.append(dict(molecule_id=mid, ion=ion, **dict(zip(ARMS, medians, strict=True))))

    def metrics(arm, cohort):
        signed = np.array([r[arm] for r in cohort])
        ae = np.abs(signed)
        return dict(groups=len(cohort), median_signed_ppm=float(np.median(signed)), median_abs_ppm=float(np.median(ae)),
                    p90_abs_ppm=float(np.quantile(ae, .9)), within_1ppm=int(sum(ae <= 1)))

    cohorts = {"all": rows}
    for ion in SHIFTS:
        cohorts[ion] = [r for r in rows if r["ion"] == ion]
    file = out / "class1_electron_convention_rows.csv"
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status="scored", official_positive_offset_da=HOST_ELECTRON_OFFSET_DA,
                  prediction_sha256=prediction_pin, label_sha256=LABEL_PIN,
                  original_comparison_sha256=prior, per_query_sha256=sha256(file.read_bytes()).hexdigest(),
                  paired_original_group_controls=len(rows), stats={name: {a: metrics(a, cohort) for a in ARMS}
                                                                    for name, cohort in cohorts.items()},
                  scope="Applies the published hidden positive m/z convention to the same held-out source as a diagnostic. The full fit was originally learned under the uncorrected convention. The extra correction arm illustrates applying both successively; it is not a residual calibration learned on adjusted training data.")
    dump(out / "class1_electron_convention_result.json", result)


def build(out):
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    calibration = HERE / "class1_mass_calibration.py"
    refroot = ROOT / "data/references/075-class1-precursor-calibration-2026-11-28.json"
    ref = json.loads(refroot.read_bytes())
    prior_rows = refroot.with_suffix(".csv").read_bytes()
    prior_hash = sha256(prior_rows).hexdigest()
    if prior_hash != ref["mass_result"]["per_query_sha256"]:
        raise ValueError("Exact previous comparison file changed")
    cfg = run_path(str(HERE.parent / "vt_fill/build.py"))["CONFIG"]["class1"]
    _, _, folder, query_sha, label_sha = cfg
    labels = (Path(folder) / "private/score_labels.parquet").read_bytes()
    if sha256(labels).hexdigest() != label_sha:
        raise ValueError("Changed evaluation labels")
    values = {"HOST_ELECTRON_OFFSET_DA": HOST_ELECTRON_OFFSET_DA, "ARMS": ARMS,
              "SHIFTS": {"[M+H]+": 1.007276466621, "[M-H]-": -1.007276466621},
              "QUERY_PIN": query_sha, "LABEL_PIN": label_sha, "N_CASES": 48}
    pack = {name: common["pack"](data) for name, data in {
        "labels.parquet": labels, "prior_rows.csv": prior_rows,
        "c39_request_cache.py": (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()}.items()}
    owner, prediction, _ = ref["mass-predict_ref"].split("/")
    assert owner == OWNER
    setup = "\n".join(f"{name}={value!r}" for name, value in values.items())
    helper = functions(HERE / "npx_head_protection.py", ["payload", "mounted", "dump"])
    compare = functions(calibration, ["neutral_structure", "checked_labels", "ion_error"])
    entry = f"audit(tmp,out,{prior_hash!r},{prediction!r},{ref['mass_prediction_sha256']!r})"
    code = f"""import base64,csv,json,sys,subprocess,tempfile,zlib
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{setup}
{helper}
{compare}
{functions(Path(__file__), ['audit'])}
with tempfile.TemporaryDirectory(prefix='class1-electron-') as d:
    tmp=Path(d)
    for name,(data,h) in {pack!r}.items():
        raw=zlib.decompress(base64.b64decode(data))
        if sha256(raw).hexdigest()!=h:
            raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,d)
    {entry}
"""
    compile(code, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    settings = dict(id=f"{OWNER}/{SLUG}", title=SLUG, language="python", code_file="run.py", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=[ref["mass-predict_ref"]],
                    dataset_sources=[common["WHEEL"]], competition_sources=[], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
