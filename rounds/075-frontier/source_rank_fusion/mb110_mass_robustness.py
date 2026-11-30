"""Stress the frozen MassBank mass-only gains under precursor m/z uncertainty."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "ccjjllt"
PARENT = "enveda-075-mb110-fragment-formula-gate"
SLUG = "enveda-075-mb110-mass-robustness"
ARMS = ("original", "mass_only", "stable_1p5ppm", "stable_3ppm", "stable_5ppm", "biased_plus3ppm", "biased_minus3ppm")
SCALES = {"stable_1p5ppm": 1.5, "stable_3ppm": 3., "stable_5ppm": 5.}


def rank_changes(stock, unperturbed, ions):
    import numpy as np
    from formula_blind import MASSES, PROTON

    variants = dict.fromkeys(ARMS, stock)
    if ions:
        labels, compositions = formulas_for_slate(stock)
    else:
        compositions = None
    if compositions is not None and len(compositions[0]) >= 2:
        unique, counts = compositions
        masses = counts @ MASSES
        center = float(np.median(ions))

        def winner(neutral):
            residual = np.abs(masses - neutral)
            nearest = int(np.argmin(residual))
            if residual[nearest] <= max(.005, neutral * 10e-6) and np.count_nonzero(residual == residual[nearest]) == 1:
                return nearest
            return None

        def promote(candidate):
            if candidate is None:
                return stock
            pos = labels.index(unique[candidate])
            return [stock[pos], *stock[:pos], *stock[pos + 1:]]

        selected = winner(float(np.median([observed - PROTON for observed in ions])))
        variants["mass_only"] = promote(selected)
        if selected is not None:
            for name, scale in SCALES.items():
                if (winner(min(ions) * (1 - scale * 1e-6) - PROTON) == selected
                        and winner(max(ions) * (1 + scale * 1e-6) - PROTON) == selected):
                    variants[name] = variants["mass_only"]
        variants["biased_plus3ppm"] = promote(winner(center * (1 + 3e-6) - PROTON))
        variants["biased_minus3ppm"] = promote(winner(center * (1 - 3e-6) - PROTON))
    if variants["mass_only"] != unperturbed or any(Counter(v) != Counter(stock) for v in variants.values()):
        raise ValueError("Unperturbed rankings must exactly reproduce the frozen baseline and budget")
    return variants


def predict(tmp, out, prior_sha, query_sha):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    from frozen import mounted, payload, dump

    path = mounted(PARENT, "fragment_formula_seal.json")
    seal = json.loads(payload(path, prior_sha))
    old = json.loads(payload(path.with_name("fragment_formula_predictions.json"), seal["prediction_sha256"]))
    query = tmp / "query.parquet"
    payload(query, query_sha)
    if seal["status"] != "sealed" or seal["cohort"] != "mb110" or seal["query_sha256"] != query_sha:
        raise ValueError("Different base prediction or query inputs")
    roots = defaultdict(list)
    data = pq.read_table(query, columns=["molecule_id", "precursor_mz", "adduct", "ionization_mode",
                                         "ms2_mzs", "ms2_normalized_intensities"]).to_pylist()
    for row in data:
        roots[row["molecule_id"]].append(row)
    if len(roots) != 110 or roots.keys() != old["rankings"].keys():
        raise ValueError("Unexpected MassBank roster")
    ranks = {}
    for mid, scans in roots.items():
        # Keep the exact previous deduplication: same m/z and both peak arrays.
        distinct = {(r["precursor_mz"], tuple(r["ms2_mzs"]), tuple(r["ms2_normalized_intensities"]))
                    for r in scans if r["adduct"] == "[M+H]+" and str(r["ionization_mode"]).lower().startswith("pos")}
        ions = [scan[0] for scan in distinct]
        prior = old["rankings"][mid]
        ranks[mid] = rank_changes(prior["original"], prior["mass_only"], ions)
    result = dump(out / "mb110_mass_robustness_predictions.json", ranks)
    dump(out / "mb110_mass_robustness_seal.json", dict(status="sealed", cases=len(ranks), query_sha256=query_sha,
         old_seal_sha256=prior_sha, prediction_sha256=result, exact_original_controls=len(ranks),
         scope="Candidate decision stress on documented MassBank m/z. Robust arms require the identical nearest formula across the complete observed precursor span and a fixed ppm padding around it. Both signed 3 ppm biases are diagnostic."))


def grade(tmp, out, seal_sha, truth_sha):
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function
    from frozen import mounted, payload, dump, summary

    path = mounted(SLUG, "mb110_mass_robustness_seal.json")
    seal = json.loads(payload(path, seal_sha))
    predictions = json.loads(payload(path.with_name("mb110_mass_robustness_predictions.json"), seal["prediction_sha256"]))
    label_path = tmp / "labels.parquet"
    payload(label_path, truth_sha)
    labels = pq.read_table(label_path, columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    if (seal["status"] != "sealed" or seal["exact_original_controls"] != 110 or len(labels) != 110
            or predictions.keys() != {r["molecule_id"] for r in labels}):
        raise ValueError("Prediction, exact control or truth mismatch")
    identify = identity_function()
    rows = []
    for r in labels:
        mid = r["molecule_id"]
        truth = identify(r["truth_smiles"])
        if truth is None or truth[0] != r["truth_key"]:
            raise ValueError("Unbound competition identity")
        arms = predictions[mid]
        row = dict(molecule_id=mid, scaffold=r["scaffold"])
        for arm in ARMS:
            row[arm] = next((i for i, s in enumerate(arms[arm], 1) if identify(s) == truth), 0)
            row["changed_" + arm] = arms[arm] != arms["original"]
        rows.append(row)
    file = out / "mb110_mass_robustness_rows.csv"
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(out / "mb110_mass_robustness_result.json", dict(status="scored", seal_sha256=seal_sha, labels_sha256=truth_sha,
         rows_sha256=sha256(file.read_bytes()).hexdigest(), action_counts={a: sum(r["changed_" + a] for r in rows) for a in ARMS},
         metrics={a: summary(rows, a, "original") for a in ARMS}, primary="stable_3ppm",
         scope="Fixed perturbation on external MassBank. It distinguishes robust ranking margins from reliance on near-exact m/z; it does not stand in for measured-timsTOF validation."))


def build(stage, out, seal, version):
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    source = run_path(str(HERE.parent / "vt_fill/build.py"))["CONFIG"]["mb110"]
    _, _, folder, query_sha, label_sha = source
    helpers = functions(HERE / "npx_head_protection.py", ["payload", "mounted", "dump", "summary"])
    files = {"frozen.py": ("import json\nfrom collections import defaultdict\nfrom pathlib import Path\n"
                           "from hashlib import sha256\n" + helpers).encode()}
    if stage == "predict":
        parent = json.loads((ROOT / "data/references/075-mb110-fragment-formula-gate-2026-11-28.json").read_bytes())
        if parent["status"] != "SCORED":
            raise ValueError("Need the original scored formula arm")
        files["query.parquet"] = (Path(folder) / "blind/test.parquet").read_bytes()
        if sha256(files["query.parquet"]).hexdigest() != query_sha:
            raise ValueError("Query archive changed")
        files["formula_blind.py"] = (HERE.parent / "pure_isolates/formula_blind.py").read_bytes()
        slug, dependency = SLUG, parent["prediction"]
        body = functions(HERE / "fragment_formula_gate.py", ["formulas_for_slate"]) + "\n" + functions(Path(__file__), ["rank_changes", "predict"])
        entry = f"predict(tmp,out,{parent['seal_sha256']!r},{query_sha!r})"
    else:
        if seal is None or len(seal) != 64:
            raise ValueError("Pin the completed blind output")
        files["labels.parquet"] = (Path(folder) / "private/score_labels.parquet").read_bytes()
        if sha256(files["labels.parquet"]).hexdigest() != label_sha:
            raise ValueError("Private labels changed")
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        slug, dependency = SLUG + "-score", f"{OWNER}/{SLUG}/{version}"
        body = functions(Path(__file__), ["grade"])
        entry = f"grade(tmp,out,{seal!r},{label_sha!r})"
    settings = "\n".join(f"{n}={globals()[n]!r}" for n in ("ARMS", "SCALES", "PARENT", "SLUG"))
    archive = {name: common["pack"](raw) for name, raw in files.items()}
    code = f"""import base64,csv,json,re,sys,subprocess,tempfile,zlib
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{settings}
{body}
with tempfile.TemporaryDirectory(prefix='mb110-mass-robustness-') as d:
    tmp=Path(d)
    for name,(s,pin) in {archive!r}.items():
        raw=zlib.decompress(base64.b64decode(s))
        if sha256(raw).hexdigest()!=pin:
            raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,d)
    {entry}
"""
    compile(code, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    options = dict(id=f"{OWNER}/{slug}", title=slug, language="python", code_file="run.py", kernel_type="script",
                   is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=[dependency],
                   dataset_sources=[common["WHEEL"]], competition_sources=[], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(options, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "grade"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seal")
    cli.add_argument("--version", type=int, default=1)
    build(**vars(cli.parse_args()))
