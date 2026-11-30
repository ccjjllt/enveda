"""Package separate offline formula prediction and grading for sealed MetaSci spectra."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
OWNER = "zhuating"
SLUG = "enveda-075-metasci-formula-pilot"


def predict(path, query_pin, out):
    from collections import defaultdict
    from formula_blind import rank

    blob = path.read_bytes()
    if sha256(blob).hexdigest() != query_pin:
        raise ValueError("Anonymous source spectra differ from their curation seal")
    groups = defaultdict(list)
    for row in json.loads(blob):
        groups[row["molecule_id"]].append(dict(ion_type=row["adduct"], precursor_mz=row["precursor_mz"],
            scan_id=row["spectrum_id"], peaks=list(zip(row["ms2_mzs"], row["ms2_normalized_intensities"], strict=True))))
    if not groups:
        raise ValueError("Need a nonempty curation seal")
    formulas = {mid: rank(scans)[0] for mid, scans in groups.items()}
    data = (json.dumps(formulas, separators=(",", ":"), allow_nan=False) + "\n").encode()
    (out / "metasci_formula_predictions.json").write_bytes(data)
    seal = dict(status="sealed", query_sha256=query_pin, prediction_sha256=sha256(data).hexdigest(),
                molecules=len(formulas), scope="Raw measured precursor and anonymous MS2. Fixed bounded formulas and fragment subformula ranking; no candidate structures or truths.")
    (out / "metasci_formula_seal.json").write_text(json.dumps(seal, indent=2) + "\n")


def grade(path, label_pin, query_pin, prediction_pin, out):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != label_pin:
        raise ValueError("Author labels differ from the curation seal")
    seal, = (p for p in Path("/kaggle/input").rglob("metasci_formula_seal.json") if SLUG in p.parts)
    data = seal.read_bytes()
    if sha256(data).hexdigest() != prediction_pin or json.loads(data)["query_sha256"] != query_pin:
        raise ValueError("Unexpected independent formula prediction")
    pred = seal.with_name("metasci_formula_predictions.json").read_bytes()
    if sha256(pred).hexdigest() != json.loads(data)["prediction_sha256"]:
        raise ValueError("Ranked formulas differ from their prediction seal")
    ranks = json.loads(pred)
    truths = {}
    for row in json.loads(blob):
        mid = row["molecule_id"]
        truth = row["formula"]
        if truths.setdefault(mid, truth) != truth:
            raise ValueError("Conflicting authored formula for one anonymized standard")
    if set(truths) != set(ranks):
        raise ValueError("Curation roster differs from predictions")
    rows = []
    for mid, truth in truths.items():
        found = next((r for r in ranks[mid] if r["formula"] == truth), {})
        rows.append(dict(molecule_id=mid, author_formula=truth, candidates=len(ranks[mid]),
                         mass_only_rank=found.get("mass_only_rank"), corrected_fragment_rank=found.get("rank"),
                         raw_fragment_rank=found.get("raw_fragment_rank")))
    report = dict(status="scored", query_sha256=query_pin, label_sha256=label_pin, forecast_seal_sha256=prediction_pin,
                  molecules=len(rows), rows=rows, scope="Acquisition and formula trace diagnostic only. This small standard panel has no prospective leaderboard or population precision estimate.")
    (out / "metasci_formula_result.json").write_text(json.dumps(report, indent=2) + "\n")


def build(stage, directory, out, prediction_pin=None):
    import inspect

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    curation = json.loads((directory / "seal.json").read_bytes())
    if curation["status"] != "sealed" or not curation["molecules"]:
        raise ValueError("Need a nonempty MetaSci curation seal")
    query_pin, label_pin = curation["query_sha256"], curation["label_sha256"]
    if stage == "predict":
        path, expected, deps, slug = "query.json", query_pin, [], SLUG
        files = {"formula_blind.py": (HERE.parent / "pure_isolates/formula_blind.py").read_bytes()}
        call = f"predict(tmp/{path!r},{query_pin!r},output)"
    else:
        if prediction_pin is None or len(prediction_pin) != 64:
            raise ValueError("Pin the completed independent predictions")
        path, expected, deps, slug = "labels.json", label_pin, [f"{OWNER}/{SLUG}/1"], SLUG + "-score"
        files = {}
        call = f"grade(tmp/{path!r},{label_pin!r},{query_pin!r},{prediction_pin!r},output)"
    files[path] = (directory / path).read_bytes()
    if sha256(files[path]).hexdigest() != expected:
        raise ValueError("Curation artifact differs from expected SHA")
    packed = {name: common["pack"](blob) for name, blob in files.items()}
    func = inspect.getsource(predict if stage == "predict" else grade)
    runner = f"""import sys,tempfile,base64,zlib,json
from hashlib import sha256
from pathlib import Path
SLUG={SLUG!r}
{func}
with tempfile.TemporaryDirectory(prefix='metasci-formula-') as temp:
    tmp=Path(temp)
    output=Path('/kaggle/working')
    for name,(encoded,pin) in {packed!r}.items():
        data=zlib.decompress(base64.b64decode(encoded))
        if sha256(data).hexdigest()!=pin: raise ValueError(name)
        (tmp/name).write_bytes(data)
    sys.path.insert(0,temp)
    {call}
"""
    compile(runner, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(runner)
    meta = dict(id=OWNER + "/" + slug, title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], dataset_sources=[],
                kernel_sources=deps)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "grade"))
    cli.add_argument("--directory", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--prediction-pin")
    build(**vars(cli.parse_args()))
