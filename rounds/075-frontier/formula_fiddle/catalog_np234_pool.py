"""Freeze COCONUT candidate recall on the second measured natural-product panel."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from catalog_prior import SOURCE, SOURCE_RECEIPT
from catalog_prior_whuf import CATALOG, CAT_SEAL, OWNER, ROOT
from catalog_whuf_structure import scan_catalog


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-np234-catalog-transfer-pool"
BLIND = "enveda-075-np234-transfer-blind"
LABELS = "enveda-075-np234-transfer-labels"
LIMITS = (1, 5)


def formulas(mz_values, counts):
    from statistics import median
    from formula_blind import MAXIMA, PROTON, enumerate_formulas, hill_formula

    neutral = median(mz - PROTON for mz in set(mz_values))
    rows, errors = enumerate_formulas(neutral, max(.005, neutral * 10e-6), MAXIMA, 1)
    mass = [f for _, f in sorted((float(err), hill_formula(r)) for r, err in zip(rows, errors, strict=True))]
    order = sorted(enumerate(mass), key=lambda r: (-counts.get(r[1], 0), r[0]))
    return dict(mass=mass, catalog=[r[1] for r in order[:max(LIMITS)]], neutral_mass=neutral)


def extract(out, query_pin):
    from collections import defaultdict
    import pyarrow.parquet as pq

    path = mounted(BLIND, "np234_transfer_seal.json")
    query = checked(path, query_pin)
    raw = path.with_name("np234_transfer_queries.parquet")
    if query["status"] != "sealed" or digest(raw) != query["queries_sha256"]:
        raise ValueError("Unexpected anonymous second-panel spectra")
    prior_path = mounted(CATALOG, "catalog_formula_seal.json")
    prior = checked(prior_path, CAT_SEAL)
    counts = checked(prior_path.with_name("catalog_formula_counts.json"), prior["counts_sha256"])
    scans = pq.read_table(raw, columns=["molecule_id", "spectrum_id", "adduct", "precursor_mz"]).to_pylist()
    grouped = defaultdict(list)
    for row in scans:
        if row["adduct"] != "[M+H]+" or not 1.007276466621 < row["precursor_mz"] < float("inf"):
            raise ValueError("Outside the existing neutral-formula convention")
        grouped[row["molecule_id"]].append(row["precursor_mz"])
    if (len(scans) != query["report"]["retained_spectra"] or len({r["spectrum_id"] for r in scans}) != len(scans)
            or len(grouped) != query["report"]["retained_identities"]):
        raise ValueError("NP234 provenance roster mismatch")
    predictions = {q: formulas(values, counts) for q, values in sorted(grouped.items())}
    wanted = {f for r in predictions.values() for f in r["catalog"]}
    pool, summary, source = scan_catalog(wanted)
    if source["sha256"] != prior["release_sha256"]:
        raise ValueError("Catalog counts and literal structures use different releases")
    pin = emit(out / "np234_catalog_pool.json", dict(queries=predictions, formula_structures=pool))
    emit(out / "np234_catalog_pool_seal.json", dict(status="sealed", cases=len(predictions), scans=len(scans),
         query_seal_sha256=query_pin, query_sha256=query["queries_sha256"], prediction_sha256=pin,
         source_release_sha256=source["sha256"], counts_sha256=prior["counts_sha256"], inspected_catalog=dict(summary),
         protocol="Each molecule uses the median of its distinct archived observed precursor values translated by proton mass. Keep mass enumeration within max(5 mDa, 10 ppm). Sort formulas by frozen COCONUT frequency then mass. Fully scan the same CC0 archive for top-one and top-five formulas."))


def grade(out, seal_pin, label_pin):
    import csv
    from statistics import median
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from c39_request_cache import identity_function

    path = mounted(SLUG, "np234_catalog_pool_seal.json")
    seal = checked(path, seal_pin)
    pool = checked(path.with_name("np234_catalog_pool.json"), seal["prediction_sha256"])
    labels_path = mounted(LABELS, "np234_transfer_label_seal.json")
    label_seal = checked(labels_path, label_pin)
    labels = checked(labels_path.with_name("np234_transfer_labels.json"), label_seal["labels_sha256"])
    if (seal["status"] != "sealed" or label_seal["status"] != "sealed" or labels.keys() != pool["queries"].keys()
            or seal["query_seal_sha256"] != label_seal["blind_seal_sha256"] or seal["query_sha256"] != label_seal["queries_sha256"]
            or len(labels) != seal["cases"]):
        raise ValueError("Independent NP234 labels do not bind to the predictions")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    rows = []
    for q, lab in labels.items():
        key = identify(lab["smiles"])
        if key != (lab["official_identity"][0], tuple(tuple(x) for x in lab["official_identity"][1])):
            raise ValueError("Independent NP234 truth identity differs")
        molecule = Chem.MolFromSmiles(lab["smiles"])
        formula = hill(CalcMolFormula(molecule)) if molecule is not None else None
        proposal = pool["queries"][q]
        row = dict(molecule_id=q, formula_eligible=formula in proposal["mass"],
                   mass_formula1=bool(formula and proposal["mass"][:1] == [formula]))
        for limit in LIMITS:
            selection = proposal["catalog"][:limit]
            identities = {(r["identity"][0], tuple(tuple(x) for x in r["identity"][1]))
                          for f in selection for r in pool["formula_structures"][f]}
            row.update({f"top{limit}_size":len(identities), f"top{limit}_truth_formula":formula in selection,
                        f"top{limit}_truth_structure":key in identities})
        rows.append(row)
    path = out / "np234_catalog_pool_rows.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {f"top{k}": dict(formula_hits=sum(r[f"top{k}_truth_formula"] for r in rows),
                structure_hits=sum(r[f"top{k}_truth_structure"] for r in rows),
                median_candidates=median(r[f"top{k}_size"] for r in rows),
                all_candidates=sum(r[f"top{k}_size"] for r in rows)) for k in LIMITS}
    emit(out / "np234_catalog_pool_result.json", dict(status="scored", cases=len(rows), seal_sha256=seal_pin,
         label_seal_sha256=label_pin, per_query_sha256=digest(path), metrics=metrics,
         formula_enumeration_hits=sum(r["formula_eligible"] for r in rows), mass_top1=sum(r["mass_formula1"] for r in rows),
         scope="Training-derived measured natural-product development spectra after WHUF structure/scaffold exclusion. Exact candidate availability before ranking. Public COCONUT structure overlap is intentional."))


def build(args):
    import sys
    from textwrap import indent

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    assets = {"c39_request_cache.py": (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()}
    slug = SLUG
    if args.stage == "extract":
        assets["formula_blind.py"] = (HERE.parent / "pure_isolates/formula_blind.py").read_bytes()
        deps = [f"{OWNER}/{BLIND}/{args.blind_version}", f"{OWNER}/{CATALOG}/1", f"{OWNER}/{SOURCE}/1"]
        body = "\n".join(map(getsource, (formulas, scan_catalog, extract)))
        invoke = f"extract(out,{args.pin!r})"
    else:
        if not args.labels or len(args.labels) != 64:
            raise ValueError("Pin the independent label replay")
        slug += "-score"
        deps = [f"{OWNER}/{SLUG}/{args.version}", f"{OWNER}/{LABELS}/{args.label_version}"]
        body = getsource(grade)
        invoke = f"grade(out,{args.pin!r},{args.labels!r})"
    names = ("SOURCE", "SOURCE_RECEIPT", "CATALOG", "CAT_SEAL", "SLUG", "BLIND", "LABELS", "LIMITS")
    defs = "\n".join(f"{n}={globals()[n]!r}" for n in names)
    helpers = functions(HERE / "catalog_prior.py", ["checked", "digest", "emit", "hill", "mounted"])
    contents = {k: common["pack"](v) for k, v in assets.items()}
    loader = f"""for name,(blob,pin) in {contents!r}.items():
    raw=zlib.decompress(base64.b64decode(blob))
    if sha256(raw).hexdigest()!=pin:raise ValueError(name)
    (tmp/name).write_bytes(raw)
sys.path.insert(0,directory)
{invoke}
"""
    source = f"""import base64,json,re,subprocess,sys,tempfile,zlib
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{defs}
{helpers}
{body}
with tempfile.TemporaryDirectory(prefix='np234-catalog-pool-') as directory:
    tmp=Path(directory)
{indent(loader, '    ')}"""
    compile(source, slug, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(source)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", kernel_type="script", language="python",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                    kernel_sources=deps, dataset_sources=[common["WHEEL"]], competition_sources=[])
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--labels")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--blind-version", type=int, default=1)
    parser.add_argument("--label-version", type=int, default=1)
    args = parser.parse_args()
    if len(args.pin) != 64:
        parser.error("Bind the exact completed upstream archive")
    build(args)
