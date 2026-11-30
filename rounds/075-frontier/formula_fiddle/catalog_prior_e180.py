"""Test whether the frozen natural-product formula prior transfers to non-protonated E18057."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from catalog_prior_whuf import CATALOG, CAT_SEAL, OWNER, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-e18057-catalog-formula"
QUERIES = "enveda-075-e180-nonprotonated-blind"
LABELS = "enveda-075-e180-nonprotonated-select"
ARMS = ("mass", "catalog", "catalog_mass")


def order_for_mass(center, frequency):
    from formula_blind import MAXIMA, enumerate_formulas, hill_formula

    compositions, errors = enumerate_formulas(center, max(.005, center * 10e-6), MAXIMA, 1)
    mass = [f for _, f in sorted((float(error), hill_formula(row)) for row, error in zip(compositions, errors, strict=True))]
    mass_rank = {f: i for i, f in enumerate(mass, 1)}
    catalog = sorted(mass, key=lambda f: (-frequency.get(f, 0), mass_rank[f], f))
    groups = {}
    for i, f in enumerate(catalog, 1):
        groups.setdefault(frequency.get(f, 0), i)
    fused = sorted(mass, key=lambda f: (-(1 / (2 + mass_rank[f]) + 1 / (2 + groups[frequency.get(f, 0)])), mass_rank[f], f))
    return dict(mass=mass, catalog=catalog, catalog_mass=fused)


def predict(out, query_pin):
    import pyarrow.parquet as pq
    from statistics import median

    blind = checked(mounted(QUERIES, "blind_manifest.json"), query_pin)
    cp = mounted(CATALOG, "catalog_formula_seal.json")
    cat = checked(cp, CAT_SEAL)
    frequency = checked(cp.with_name("catalog_formula_counts.json"), cat["counts_sha256"])
    query = mounted(QUERIES, "test.parquet")
    if blind["status"] != "frozen" or cat["status"] != "sealed" or len(frequency) != 90900 or digest(query) != blind["files"]["test.parquet"]:
        raise ValueError("Catalog or anonymous timsTOF sources differ")
    io = pq.read_table(query, columns=["molecule_id", "spectrum_id", "adduct", "ionization_mode", "precursor_mz"]).to_pylist()
    data = defaultdict(lambda: defaultdict(set))
    for r in io:
        ion = r["adduct"]
        mode = "positive" if ion.endswith("+") else "negative"
        if ion not in SHIFTS or r["ionization_mode"] != mode or not 0 < r["precursor_mz"] < float("inf"):
            raise ValueError("Invalid measured precursor or documented ion")
        data[r["molecule_id"]][ion].add(r["precursor_mz"])
    if len(data) != 57 or len(io) != 201 or len({r["spectrum_id"] for r in io}) != 201:
        raise ValueError("Anonymous roster changed")
    entries = {}
    for mid, adducts in sorted(data.items()):
        neutral = median(median(values) - SHIFTS[a] for a, values in adducts.items())
        entries[mid] = dict(neutral=neutral, ranking=order_for_mass(neutral, frequency))
    collected = emit(out / "e180_catalog_formula_predictions.json", entries)
    emit(out / "e180_catalog_formula_seal.json", dict(status="sealed", cases=57, scans=201, query_manifest_sha256=query_pin,
         catalog_sha256=CAT_SEAL, predictions_sha256=collected,
         policy="Unweighted median across unique precursors within each adduct, then the neutral-mass median across adducts. Freeze all formulas within max(5 mDa, 10 ppm); compare mass, fixed catalog count and equal reciprocal rank fusion."))


def grade(out, seal_pin, lab_pin):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula, CalcExactMolWt
    from c39_request_cache import identity_function

    pred = mounted(SLUG, "e180_catalog_formula_seal.json")
    seal = checked(pred, seal_pin)
    data = checked(pred.with_name("e180_catalog_formula_predictions.json"), seal["predictions_sha256"])
    path = mounted(LABELS, "labels.parquet")
    if digest(path) != lab_pin or seal["status"] != "sealed" or seal["catalog_sha256"] != CAT_SEAL:
        raise ValueError("Invalid anonymous/label freeze")
    labels = pq.read_table(path, columns=["molecule_id", "truth_key", "truth_smiles", "primary_adduct"]).to_pylist()
    if len(labels) != 57 or {r["molecule_id"] for r in labels} != data.keys():
        raise ValueError("Unexpected E180 independent identities")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    rows = []
    for r in labels:
        q = r["molecule_id"]
        m = Chem.MolFromSmiles(r["truth_smiles"])
        key = identify(r["truth_smiles"])
        if m is None or key is None or key[0] != r["truth_key"]:
            raise ValueError("Unbound E180 label identity")
        formula = hill(CalcMolFormula(m))
        chosen = data[q]["ranking"]
        exact = CalcExactMolWt(m)
        observed = data[q]["neutral"]
        row = dict(molecule_id=q, correct_formula=formula, primary_adduct=r["primary_adduct"],
                   neutral_error_ppm=(observed / exact - 1) * 1e6, formula_candidates=len(chosen["mass"]))
        for arm in ARMS:
            row[arm] = chosen[arm].index(formula) + 1 if formula in chosen[arm] else 0
        rows.append(row)
    metrics = {a: dict(top1=sum(r[a] == 1 for r in rows), top5=sum(0 < r[a] <= 5 for r in rows),
                       top25=sum(0 < r[a] <= 25 for r in rows), mrr25=sum(1 / r[a] for r in rows if 0 < r[a] <= 25) / len(rows))
               for a in ARMS}
    emit(out / "e180_catalog_formula_result.json", dict(status="scored", cases=len(rows),
         formula_coverage=sum(r["mass"] > 0 for r in rows), metrics=metrics, rows=rows,
         seal_sha256=seal_pin, labels_sha256=lab_pin, scope="Prospective non-protonated timsTOF holdout enriched for Enamine synthetic structures. All arms use the same neutral CHNOPS/F/Cl/Br candidate enumeration. This grades formula ranking only."))


def build(stage, out, seal, version):
    import sys

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    e180 = run_path(str(HERE.parent / "source_rank_fusion/e180_precursor_transfer.py"))
    ref = json.loads((ROOT / "data/references/075-0511-e18057-confirmation-2026-11-28.json").read_bytes())
    slug = SLUG
    deps, files = [], {}
    if stage == "predict":
        deps = [ref["frozen_queries"], f"{OWNER}/{CATALOG}/1"]
        files["formula_blind.py"] = (HERE.parent / "pure_isolates/formula_blind.py").read_bytes()
        call = f"predict(out,{ref['blind_manifest_sha256']!r})"
        body = functions(Path(__file__), ["order_for_mass", "predict"])
    else:
        if not seal or len(seal) != 64:
            raise ValueError("Pin the completed anonymous formula output")
        slug += "-score"
        deps = [f"{OWNER}/{SLUG}/{version}", ref["selection"]]
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        call = f"grade(out,{seal!r},{ref['labels_sha256']!r})"
        body = functions(Path(__file__), ["grade"])
    const = {n: globals()[n] for n in ("SLUG", "CATALOG", "CAT_SEAL", "QUERIES", "LABELS", "ARMS")}
    const["SHIFTS"] = e180["SHIFTS"]
    constants = "\n".join(f"{k}={v!r}" for k, v in const.items())
    base = functions(HERE / "catalog_prior.py", ["checked", "mounted", "digest", "emit", "hill"])
    packed = {k: common["pack"](v) for k, v in files.items()}
    source = f"""import base64,json,re,sys,subprocess,tempfile,zlib
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{constants}
{base}
{body}
with tempfile.TemporaryDirectory(prefix='e180-catalog-formula-') as d:
    for name,(blob,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (Path(d)/name).write_bytes(raw)
    sys.path.insert(0,d)
    {call}
"""
    compile(source, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(source)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                dataset_sources=[common["WHEEL"]], competition_sources=[], kernel_sources=deps)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    args = parser.parse_args()
    build(args.stage, args.out, args.seal, args.version)
