"""Test a frozen catalog formula frequency as a structural ranking vote on MB110."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "ccjjllt"
SLUG = "enveda-075-mb110-catalog-formula"
BASE = "enveda-075-mb110-fragment-formula-gate"
CATALOG_PIN = "2c505b2f80afa9f2cf0131c92f61a9d2876565136b857fb562e9049f1f67065b"
ARMS = ("original", "mass_only", "catalog", "catalog_mass", "catalog_unseen_head")


def choose(stock, precursors, frequency):
    import numpy as np
    from formula_blind import MASSES, PROTON

    result = {a: stock for a in ARMS[2:]}
    if not precursors:
        return result
    order, formula_matrix = formulas_for_slate(stock)
    if formula_matrix is None or len(formula_matrix[0]) < 2:
        return result
    names, matrix = formula_matrix
    center = float(np.median([mz - PROTON for mz in precursors]))
    offsets = dict(zip(names, np.abs(matrix @ MASSES - center), strict=True))
    allowed = [f for f in names if offsets[f] <= max(.005, center * 10e-6)]
    if not allowed or not any(frequency.get(f, 0) for f in allowed):
        return result

    def promote(f):
        index = order.index(f)
        return [stock[index], *stock[:index], *stock[index + 1:]]

    raw_mass = sorted(allowed, key=lambda f: (offsets[f], order.index(f)))
    mass_rank = {f: i for i, f in enumerate(raw_mass, 1)}
    counts = {f: frequency.get(f, 0) for f in allowed}
    prioritized = sorted(allowed, key=lambda f: (-counts[f], mass_rank[f], f))
    by_count = {}
    for i, f in enumerate(prioritized, 1):
        by_count.setdefault(counts[f], i)
    fused = min(allowed, key=lambda f: (-(1 / (2 + by_count[counts[f]]) + 1 / (2 + mass_rank[f])), mass_rank[f], f))
    result["catalog"] = promote(prioritized[0])
    result["catalog_mass"] = promote(fused)
    if frequency.get(order[0], 0) == 0:
        result["catalog_unseen_head"] = result["catalog"]
    return result


def predict(tmp, out, base_pin, query_pin):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    p = mounted(BASE, "fragment_formula_seal.json")
    prior = json.loads(payload(p, base_pin))
    results = json.loads(payload(p.with_name("fragment_formula_predictions.json"), prior["prediction_sha256"]))
    freq = json.loads(payload(tmp / "catalog_formula_counts.json", CATALOG_PIN))
    query = tmp / "query.parquet"
    payload(query, query_pin)
    if prior["status"] != "sealed" or prior["queries"] != 110 or prior["query_sha256"] != query_pin:
        raise ValueError("Different fixed candidate or query data")
    cols = ["molecule_id", "precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"]
    grouped = defaultdict(set)
    for r in pq.read_table(query, columns=cols).to_pylist():
        signals = grouped[r["molecule_id"]]
        if r["adduct"] == "[M+H]+" and str(r["ionization_mode"]).lower().startswith("pos"):
            signals.add((r["precursor_mz"], tuple(r["ms2_mzs"]), tuple(r["ms2_normalized_intensities"])))
    existing = results["rankings"]
    if len(freq) != 90900 or grouped.keys() != existing.keys() or len(existing) != 110:
        raise ValueError("Unexpected catalog or fixed population")
    data = {}
    for mid, r in existing.items():
        stock = r["original"]
        variants = {a: r[a] for a in ARMS[:2]}
        variants.update(choose(stock, [s[0] for s in grouped[mid]], freq))
        if any(Counter(sl) != Counter(stock) for sl in variants.values()):
            raise ValueError("Catalog vote changed the structural candidate budget")
        data[mid] = variants
    digest = dump(out / "catalog_before_structural_rank.json", data)
    dump(out / "catalog_structural_seal.json", dict(status="sealed", cases=len(data), predictions_sha256=digest,
         base_sha256=base_pin, query_sha256=query_pin, catalog_sha256=CATALOG_PIN,
         protocol="Only existing distinct neutral formulas within the archived 5 mDa or 10 ppm gate may compete. Maximum catalog count, equal RRF of count and mass ranks, and count restricted to an unrepresented stock head. Move the first existing candidate of the chosen formula only."))


def grade(tmp, out, pin, truth_pin):
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function

    p = mounted(SLUG, "catalog_structural_seal.json")
    seal = json.loads(payload(p, pin))
    data = json.loads(payload(p.with_name("catalog_before_structural_rank.json"), seal["predictions_sha256"]))
    truth = tmp / "labels.parquet"
    payload(truth, truth_pin)
    labels = pq.read_table(truth, columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    if len(labels) != 110 or seal["cases"] != 110 or data.keys() != {r["molecule_id"] for r in labels}:
        raise ValueError("Mismatched prospective prediction and evaluation populations")
    identify = identity_function()
    rows = []
    for r in labels:
        mid = r["molecule_id"]
        key = identify(r["truth_smiles"])
        if key is None or key[0] != r["truth_key"]:
            raise ValueError("Unbound truth identity")
        row = dict(molecule_id=mid, scaffold=r["scaffold"])
        for a in ARMS:
            slate = data[mid][a]
            row[a] = next((i for i, s in enumerate(slate, 1) if identify(s) == key), 0)
            row["changed_" + a] = slate != data[mid]["original"]
        rows.append(row)
    loc = out / "catalog_structural_rows.csv"
    with loc.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(out / "catalog_structural_result.json", dict(status="scored", cases=len(rows), seal_sha256=pin,
         labels_sha256=truth_pin, per_query_sha256=sha256(loc.read_bytes()).hexdigest(),
         actions={a: sum(r["changed_" + a] for r in rows) for a in ARMS},
         metrics={a: summary(rows, a, "original") for a in ARMS}, primary="catalog",
         scope="Retrospective structure ranking on the already evaluated positive MB110 slate. The catalog policy was selected on a separate nine-identity formula experiment. Deposited precursor fields can be near theoretical."))


def build(stage, out, seal, version):
    from inspect import getsource
    import sys

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    _, _, folder, query_sha, label_sha = run_path(str(HERE.parent / "vt_fill/build.py"))["CONFIG"]["mb110"]
    co = ROOT / "artifacts/075-frontier/formula-catalog-prior/catalog_formula_counts.json"
    arc = ROOT / "data/references/075-mb110-fragment-formula-gate-2026-11-28.json"
    base = json.loads(arc.read_bytes())
    slug = SLUG
    code = getsource(globals()[stage])
    names = ("SLUG", "BASE", "ARMS", "CATALOG_PIN")
    if stage == "predict":
        check = {"query.parquet": (Path(folder) / "blind/test.parquet", query_sha),
                 "catalog_formula_counts.json": (co, CATALOG_PIN)}
        extra = {"formula_blind.py": (HERE.parent / "pure_isolates/formula_blind.py").read_bytes()}
        code = (functions(HERE.parent / "source_rank_fusion/fragment_formula_gate.py", ["formulas_for_slate"])
                + "\n" + getsource(choose) + "\n" + code)
        dep = base["prediction"]
        call = f"predict(tmp,out,{base['seal_sha256']!r},{query_sha!r})"
    else:
        if seal is None or len(seal) != 64:
            raise ValueError("Need the actual completed prediction seal")
        slug += "-score"
        check = {"labels.parquet": (Path(folder) / "private/score_labels.parquet", label_sha)}
        extra = {"c39_request_cache.py": (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()}
        dep = f"{OWNER}/{SLUG}/{version}"
        call = f"grade(tmp,out,{seal!r},{label_sha!r})"
    for name, (path, pin) in check.items():
        extra[name] = path.read_bytes()
        if sha256(extra[name]).hexdigest() != pin:
            raise ValueError("Changed input file: " + name)
    parts = {name: common["pack"](raw) for name, raw in extra.items()}
    settings = "\n".join(f"{n}={globals()[n]!r}" for n in names)
    helpers = functions(HERE.parent / "source_rank_fusion/npx_head_protection.py", ["payload", "mounted", "dump", "summary"])
    run = f"""import base64,csv,json,re,subprocess,sys,tempfile,zlib
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{settings}
{helpers}
{code}
with tempfile.TemporaryDirectory(prefix='mb110-catalog-') as d:
    tmp=Path(d)
    for name,(raw,pin) in {parts!r}.items():
        bytes_=zlib.decompress(base64.b64decode(raw))
        if sha256(bytes_).hexdigest()!=pin:
            raise ValueError(name)
        (tmp/name).write_bytes(bytes_)
    sys.path.insert(0,d)
    {call}
"""
    compile(run, slug, "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(run)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"], competition_sources=[],
                dataset_sources=[common["WHEEL"]], kernel_sources=[dep])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal")
    parser.add_argument("--version", default=1, type=int)
    build(**vars(parser.parse_args()))
