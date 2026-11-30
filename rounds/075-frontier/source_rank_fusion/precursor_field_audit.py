"""Trace Class1 precursor records to the host training file and audit NP60 source precision."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


COMP = "enveda-casmi26-molecule-id-mass-spectra"
CLASS = "enveda-075-class1-guard-input"
SLUG = "enveda-075-precursor-field-audit"
PROTON = 1.007276466621
CLASS_PINS = {
    "test.parquet": "aef188a4c89e5c0ec4dea361f793557edd51950fdbbbf33823b727fc5429f09c",
    "score_labels.parquet": "ded91fc71d012829020ca30b61f4d741eeea1ef615560f749088fd58bee3b083",
}
NP_PINS = {
    "blind/test.parquet": "2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4",
    "private/labels.parquet": "ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa",
    "private/spectra_provenance.parquet": "0ca11bb727a66332a71e580f18be1dfdffe7b45d1d87bc9e271e12d2eafd8bb5",
}


def payload(root, name, pin):
    path = root / name
    if sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError(f"Changed source asset: {name}")
    return path


def mounted(slug, name):
    path, = (p for p in Path("/kaggle/input").rglob(name) if slug in {x.lower() for x in p.parts})
    return path


def spectrum_key(row):
    return (row["adduct"], float(row["precursor_mz"]), tuple(row["ms2_mzs"]),
            tuple(row["ms2_normalized_intensities"]))


def mass_error(row, smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or Chem.GetFormalCharge(molecule) or len(Chem.GetMolFrags(molecule)) != 1:
        return None
    exact = CalcExactMolWt(molecule) + {"[M+H]+": PROTON, "[M-H]-": -PROTON}[row["adduct"]]
    return (float(row["precursor_mz"]) - exact) * 1e6 / exact


def summarize(records):
    import numpy as np

    signed = np.asarray([r["mass_error_ppm"] for r in records if r["mass_error_ppm"] is not None])
    absolute = np.abs(signed)
    if not len(signed):
        return {"spectra": len(records), "valid": 0}
    distinct_mz = defaultdict(set)
    for row in records:
        distinct_mz[row["molecule_id"], row["adduct"]].add(row["precursor_mz"])
    return dict(spectra=len(records), valid=len(signed), identities=len({r["molecule_id"] for r in records}),
                within_ppm={str(t): int(np.count_nonzero(absolute <= t)) for t in (.05, .1, .5, 1, 3, 5)},
                abs_quantiles=np.quantile(absolute, [.5, .9, 1]).tolist(),
                signed_quantiles=np.quantile(signed, [0, .25, .5, .75, 1]).tolist(),
                identity_adduct_pairs=len(distinct_mz), identity_adduct_pairs_with_varying_mz=sum(
                    len(values) > 1 for values in distinct_mz.values()))


def main(bundle):
    import numpy as np
    import pyarrow.parquet as pq

    out = Path("/kaggle/working")
    cols = ["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    class_paths = {n: mounted(CLASS, n) for n in CLASS_PINS}
    for name, path in class_paths.items():
        payload(path.parent, name, CLASS_PINS[name])
    class_query = pq.read_table(class_paths["test.parquet"], columns=cols + ["molecule_id"]).to_pylist()
    class_labels = {r["molecule_id"]: r["truth_smiles"] for r in pq.read_table(class_paths["score_labels.parquet"]).to_pylist()}
    if len(class_query) != 184 or len(class_labels) != 48:
        raise ValueError("Changed Class1 roster")
    train = mounted(COMP, "train.parquet")
    raw = pq.read_table(train, columns=cols + ["instrument_type", "normalized_smiles", "precursor_error_ppm"],
                        filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pylist()
    expected = {spectrum_key(row) for row in class_query}
    lookup = defaultdict(list)
    for row in raw:
        if str(row["instrument_type"]).lower().strip() == "timstof":
            key = spectrum_key(row)
            if key in expected:
                lookup[key].append(row)
    if len(raw) != 1184 or set(lookup) != expected:
        raise ValueError("Could not bind all frozen Class1 spectra to the competition's source rows")
    class_rows = []
    candidate_diffs = []
    for row in class_query:
        observed = lookup[spectrum_key(row)]
        errors = {x["precursor_error_ppm"] for x in observed}
        smiles = class_labels[row["molecule_id"]]
        ppm = mass_error(row, smiles)
        valid = [float(x) for x in errors if x is not None and np.isfinite(x)]
        host_error = valid[0] if len(valid) == 1 else None
        if ppm is not None and host_error is not None:
            candidate_diffs.append((abs(ppm - host_error), abs(ppm + host_error)))
        class_rows.append(dict(molecule_id=row["molecule_id"], adduct=row["adduct"],
                               precursor_mz=row["precursor_mz"], mass_error_ppm=ppm, host_ppm=host_error,
                               raw_row_multiplicity=len(observed)))

    files = {name: payload(bundle, name, pin) for name, pin in NP_PINS.items()}
    scans = pq.read_table(files["blind/test.parquet"], columns=["molecule_id", "spectrum_id", "adduct", "precursor_mz"]).to_pylist()
    labels = {r["molecule_id"]: r["truth_smiles"] for r in pq.read_table(files["private/labels.parquet"]).to_pylist()}
    lineage = {r["spectrum_id"]: r for r in pq.read_table(files["private/spectra_provenance.parquet"]).to_pylist()}
    if len(labels) != 60 or len(lineage) != 98 or set(lineage) != {r["spectrum_id"] for r in scans}:
        raise ValueError("Changed NP60 roster or missing source lineage")
    partitions = defaultdict(list)
    for row in scans:
        authored = lineage[row["spectrum_id"]]
        if authored["molecule_id"] != row["molecule_id"]:
            raise ValueError("NP60 provenance identity differs from frozen query")
        value = dict(row, mass_error_ppm=mass_error(row, labels[row["molecule_id"]]))
        partitions[authored["source"]].append(value)
    differences = np.asarray(candidate_diffs).reshape(-1, 2)
    result = dict(
        status="completed_source_field_audit", competition_submission=False,
        class1_inputs=CLASS_PINS, np60_inputs=NP_PINS,
        class1=dict(summary=summarize(class_rows), source="competition train.parquet/enveda-np-examples/timsTOF",
                    all_exact_spectral_payload_matches=len(lookup), raw_source_rows=len(raw),
                    host_precursor_error_unique=sum(r["host_ppm"] is not None for r in class_rows),
                    host_error_differences_against_independent_RDKit_adduct_mass_calculation=dict(
                        usable_ions=len(differences), same_sign_delta_below_point_one_ppm=int(sum(differences[:,0] < .1)),
                        opposite_sign_delta_below_point_one_ppm=int(sum(differences[:,1] < .1))),
                    by_adduct={ion: summarize([r for r in class_rows if r["adduct"] == ion])
                               for ion in sorted({r["adduct"] for r in class_rows})}),
        np60={source: summarize(rows) for source, rows in sorted(partitions.items())},
        scope="Exact raw training spectrum join checks exported Class1 mass values and host error metadata. It does not re-centroid proprietary acquisition files. NP60 summarizes its deposited focused-ion fields; closeness to theory alone does not establish a calculation or measurement.")
    (out / "precursor_field_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def build(out):
    import inspect

    here = Path(__file__).resolve().parent
    common = run_path(str(here.parent / "virtual_np/build.py"))
    panel = Path("/private/tmp/enveda-075-retrieval-pilot-panel")
    data = {name: common["pack"](payload(panel, name, pin).read_bytes()) for name, pin in NP_PINS.items()}
    source = "\n\n".join(inspect.getsource(f) for f in (payload, mounted, spectrum_key, mass_error, summarize, main))
    code = f"""import base64,json,sys,subprocess,tempfile,zlib
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
{common['METRIC_BOOTSTRAP']}
COMP={COMP!r}
CLASS={CLASS!r}
PROTON={PROTON!r}
CLASS_PINS={CLASS_PINS!r}
NP_PINS={NP_PINS!r}
{source}
with tempfile.TemporaryDirectory() as directory:
    bundle=Path(directory)
    for name,(encoded,pin) in {data!r}.items():
        raw=zlib.decompress(base64.b64decode(encoded))
        if sha256(raw).hexdigest()!=pin: raise ValueError(name)
        path=bundle/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(raw)
    main(bundle)
"""
    compile(code, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    meta = dict(id=f"ccjjllt/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common["WHEEL"]],
                kernel_sources=[f"ccjjllt/{CLASS}/1"], competition_sources=["enveda-CASMI26-molecule-id-mass-spectra"],
                docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(**vars(parser.parse_args()))
