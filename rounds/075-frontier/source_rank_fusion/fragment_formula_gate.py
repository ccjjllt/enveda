"""Test fragment-supported formula changes on the frozen structural slate."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

HERE = Path(__file__).resolve().parent
BASELINE = "without_npx+expanded_consensus"
ARMS = ("original", "fragment_replicated", "fragment_any", "mass_only")
COLS = ("molecule_id", "spectrum_id", "adduct", "ionization_mode", "precursor_mz",
        "ms2_mzs", "ms2_normalized_intensities")


def formulas_for_slate(slate):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from formula_blind import ELEMENTS, MAXIMA
    import numpy as np

    labels = []
    formulas = {}
    for text in slate:
        mol = Chem.MolFromSmiles(text)
        if mol is None or Chem.GetFormalCharge(mol) or any(atom.GetIsotope() for atom in mol.GetAtoms()):
            return None, None
        label = CalcMolFormula(mol)
        if label not in formulas:
            elements = {e: int(c or 1) for e, c in re.findall(r"([A-Z][a-z]?)(\d*)", label)}
            if not set(elements) <= set(ELEMENTS) or not elements.get("C"):
                return None, None
            formulas[label] = [elements.get(el, 0) for el in ELEMENTS]
        labels.append(label)
    counts = np.array(list(formulas.values()), dtype=np.int32)
    if np.any(counts > MAXIMA):
        return None, None
    return labels, (list(formulas), counts)


def fragment_signals(scan, counts):
    import numpy as np
    from formula_blind import OFFSETS, PROTON, enumerate_formulas, evidence, peaks_for_ranking

    used = peaks_for_ranking(dict(precursor_mz=scan["precursor_mz"],
                                 peaks=list(zip(scan["ms2_mzs"], scan["ms2_normalized_intensities"], strict=True))))
    calibration = np.zeros((len(OFFSETS), len(counts)))
    exclusive = np.zeros(len(counts), dtype=np.int32)
    bounds = counts.max(axis=0)
    for mz, weight in used:
        tolerance = max(.003, mz * 20e-6)
        for i, offset in enumerate(OFFSETS):
            candidates, errors = enumerate_formulas(mz - PROTON + offset, tolerance, bounds, 0)
            compatible = evidence(counts, candidates, errors, tolerance)
            calibration[i] += weight * compatible
            if i == 0 and np.count_nonzero(compatible > 0) == 1:
                exclusive += compatible >= .5
    return calibration[0] - calibration[1:].mean(axis=0), exclusive, len(used)


def propose(slate, scans):
    import numpy as np
    from formula_blind import MASSES, PROTON

    arms = {arm: slate for arm in ARMS}
    labels, compositions = formulas_for_slate(slate)
    if compositions is None or len(compositions[0]) < 2:
        return arms, {"status": "unsupported_or_single_formula"}
    unique, counts = compositions
    data = []
    seen = set()
    for scan in scans:
        if scan["adduct"] != "[M+H]+" or not str(scan["ionization_mode"]).lower().startswith("pos"):
            continue
        key = (scan["precursor_mz"], tuple(scan["ms2_mzs"]), tuple(scan["ms2_normalized_intensities"]))
        if key not in seen:
            seen.add(key)
            data.append(scan)
    if not data:
        return arms, {"status": "no_distinct_protonated_spectrum"}

    def order(winner):
        pos = labels.index(unique[winner])
        return [slate[pos], *slate[:pos], *slate[pos+1:]]

    mass = np.median([row["precursor_mz"] - PROTON for row in data])
    residual = np.abs(counts @ MASSES - mass)
    nearest = int(np.argmin(residual))
    if residual[nearest] <= max(.005, mass * 10e-6) and np.count_nonzero(residual == residual[nearest]) == 1:
        arms["mass_only"] = order(nearest)
    scored = [fragment_signals(scan, counts) for scan in data]
    signals, exclusives, peaks = (np.array(column) for column in zip(*scored, strict=True))
    average = signals.mean(axis=0)
    winner = int(np.argmax(average))
    second = float(np.max(np.delete(average, winner)))
    if average[winner] > second:
        arms["fragment_any"] = order(winner)
    differences = signals[:, winner] - np.max(np.delete(signals, winner, axis=1), axis=1)
    eligible = (len(data) >= 2 and np.all(peaks >= 6) and np.all(exclusives[:, winner] >= 1)
                and np.all(differences >= .15) and residual[winner] <= max(.005, mass * 10e-6))
    if eligible:
        arms["fragment_replicated"] = order(winner)
    return arms, dict(status="scored", scans=len(data), head_formula=labels[0], best_fragment_formula=unique[winner],
                      best_mass_formula=unique[nearest], fragment_margin=float(average[winner] - second),
                      min_scan_margin=float(differences.min()), min_exclusive_peaks=int(exclusives[:, winner].min()),
                      eligible=bool(eligible), formula_count=len(unique))


def predict(tmp, out, cohort, slug, seal_sha, query_sha):
    import pyarrow.parquet as pq
    from rdkit import RDLogger
    from frozen import mounted, payload, dump

    RDLogger.DisableLog("rdApp.*")
    path = mounted(slug, "cascade_consensus_seal.json")
    seal = json.loads(payload(path, seal_sha))
    if seal["status"] != "sealed" or seal["cohort"] != cohort:
        raise ValueError("Wrong candidate slate archive")
    archive = json.loads(payload(path.parent / "cascade_consensus_predictions.json", seal["prediction_sha256"]))
    query = tmp / "query.parquet"
    payload(query, query_sha)
    groups = defaultdict(list)
    for scan in pq.read_table(query, columns=list(COLS)).to_pylist():
        groups[scan["molecule_id"]].append(scan)
    if set(groups) != archive.keys() or len(groups) != seal["queries"]:
        raise ValueError("Paired masked spectra do not match the candidate roster")
    rows, audits = {}, {}
    for mid, candidates in archive.items():
        slate = candidates[BASELINE]
        arms, audit = propose(slate, groups[mid])
        if any(Counter(order) != Counter(slate) for order in arms.values()):
            raise ValueError("The formula gate changed structural candidate membership")
        rows[mid] = arms
        audits[mid] = audit
    digest = dump(out / "fragment_formula_predictions.json", dict(rankings=rows, audits=audits))
    dump(out / "fragment_formula_seal.json", dict(status="sealed", cohort=cohort, queries=len(rows),
                                                 prediction_sha256=digest, cascade_seal_sha256=seal_sha,
                                                 query_sha256=query_sha, policy="Distinct protonated scans and formula-specific fragment support. Absolute margin .15 in every scan with at least one exclusive fragment. Move only earliest matching candidate."))


def grade(tmp, out, slug, seal_sha, label_sha):
    import pyarrow.parquet as pq
    from frozen import mounted, payload, dump, summary
    from c39_request_cache import identity_function

    path = mounted(slug, "fragment_formula_seal.json")
    seal = json.loads(payload(path, seal_sha))
    source = json.loads(payload(path.parent / "fragment_formula_predictions.json", seal["prediction_sha256"]))
    labels = tmp / "labels.parquet"
    payload(labels, label_sha)
    known = pq.read_table(labels, columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    if {r["molecule_id"] for r in known} != source["rankings"].keys() or len(known) != seal["queries"]:
        raise ValueError("Label roster differs")
    rows = []
    identify = identity_function()
    for row in known:
        truth = identify(row["truth_smiles"])
        if truth is None or truth[0] != row["truth_key"]:
            raise ValueError("Invalid competition identity")
        mid = row["molecule_id"]
        arms = source["rankings"][mid]
        fields = {"molecule_id": mid, "scaffold": row["scaffold"]}
        for name in ARMS:
            fields[name] = next((i for i, s in enumerate(arms[name], 1) if identify(s) == truth), 0)
            fields["changed_" + name] = arms[name] != arms["original"]
        rows.append(fields)
    loc = out / "fragment_formula_rows.csv"
    with loc.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(out / "fragment_formula_result.json", dict(
        status="scored", cohort=seal["cohort"], seal_sha256=seal_sha, label_sha256=label_sha,
        metrics={name: summary(rows, name, "original") for name in ARMS},
        actions={name: sum(r["changed_" + name] for r in rows) for name in ARMS},
        applicability=dict(Counter(row["status"] for row in source["audits"].values())),
        per_query_sha256=sha256(loc.read_bytes()).hexdigest()))


def build(args):
    from real_trace_build import functions
    frontier = HERE.parent
    common = run_path(str(frontier / "virtual_np/build.py"))
    source = run_path(str(frontier / "vt_fill/build.py"))
    owner, _, folder, query_sha, label_sha = source["CONFIG"][args.cohort]
    name = "enveda-075-" + args.cohort
    slug = name + "-fragment-formula-gate"
    modules = ["formulas_for_slate", "fragment_signals", "propose", "predict", "grade"]
    code = ("from collections import Counter, defaultdict\nimport csv, json, re\nfrom hashlib import sha256\n"
            "from pathlib import Path\n" + f"BASELINE={BASELINE!r}\nARMS={ARMS!r}\nCOLS={COLS!r}\n"
            + functions(Path(__file__), modules))
    helpers = functions(HERE / "npx_head_protection.py", ["payload", "mounted", "dump", "summary"])
    files = {
        "formula_gate.py": code.encode(),
        "frozen.py": ("import json\nfrom collections import defaultdict\nfrom hashlib import sha256\n"
                      "from pathlib import Path\n" + helpers).encode(),
    }
    if args.stage == "predict":
        parent = name + "-cascade-consensus"
        files["formula_blind.py"] = (frontier / "pure_isolates/formula_blind.py").read_bytes()
        files["query.parquet"] = (Path(folder) / "blind/test.parquet").read_bytes()
        if sha256(files["query.parquet"]).hexdigest() != query_sha:
            raise ValueError("Prediction must use the original anonymous spectra")
        call = f"predict(tmp,out,{args.cohort!r},{parent!r},{args.seal!r},{query_sha!r})"
    else:
        parent = slug
        slug += "-score"
        label_file = "labels.parquet" if args.cohort == "np60" else "score_labels.parquet"
        files["labels.parquet"] = (Path(folder) / "private" / label_file).read_bytes()
        if sha256(files["labels.parquet"]).hexdigest() != label_sha:
            raise ValueError("Separate labels changed")
        files["c39_request_cache.py"] = (frontier / "virtual_np/c39_request_cache.py").read_bytes()
        call = f"grade(tmp,out,{parent!r},{args.seal!r},{label_sha!r})"
    for filename, content in files.items():
        if filename.endswith(".py"):
            compile(content, filename, "exec")
    data = {name: common["pack"](content) for name, content in files.items()}
    runner = f"""import base64,hashlib,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='fragment-formula-') as d:
    tmp=Path(d)
    for name,(b,pin) in {data!r}.items():
        raw=zlib.decompress(base64.b64decode(b))
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,d)
    from formula_gate import {args.stage}
    {call}
"""
    compile(runner, slug, "exec")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.py").write_text(runner)
    meta = dict(id=f"{owner}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common["WHEEL"]],
                kernel_sources=[f"{owner}/{parent}/{args.version}"], competition_sources=[], docker_image=common["IMAGE"])
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("mb110", "np60", "class1"))
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--seal", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--version", type=int, default=1)
    build(parser.parse_args())
