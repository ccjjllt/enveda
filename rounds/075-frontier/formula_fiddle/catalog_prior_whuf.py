"""Confirm the fixed COCONUT formula rule on WHUF identities outside the four-pilot roster."""

import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
SLUG = "enveda-075-formula-catalog-whuf-holdout"
CATALOG = "enveda-075-formula-catalog-prior"
CAT_SEAL = "72a7a72f33202be1925579080aa0c84ff3df94c75117c9aa026ccdce25aef66e"
EXPECTED = {"whuf42": 42}
ARMS = ("fragment", "mass_only", "catalog", "catalog_fragment")
PINS = {
    "whuf_spectra.json": "cf3e0f2429b4e3e4cd1c18b13b4061b9ca68e5cf1dd0d04efa392a274d2334e1",
    "whuf_labels.json": "0b89d470feba6d760e49cc037cb9bc12ea0efae60f89b5d26605a509f5891451",
    "identity_groups_private.json": "ac540e1a4facc87129b417027d6ea68fc90e1c1b34453e8df71f681df744120a",
    "separate_scoring_labels.json": "231c41f225a92d7b48ffdd214e97e043f7210c7059b308fe59aaf66cd79bad14",
}


def predict(data, out):
    from formula_blind import rank

    raw = lzma.decompress(data.read_bytes())
    if sha256(raw).hexdigest() != PINS["whuf_spectra.json"]:
        raise ValueError("The frozen WHUF acquisition roster changed")
    sealed = checked(mounted(CATALOG, "catalog_formula_seal.json"), CAT_SEAL)
    frequency = checked(mounted(CATALOG, "catalog_formula_counts.json"), sealed["counts_sha256"])
    if sealed["status"] != "sealed" or len(frequency) != sealed["inventory"]["unique_formulas"]:
        raise ValueError("Unexpected COCONUT prior archive")
    spectra = json.loads(raw)
    cases = {}
    for i, scan in enumerate(spectra, 1):
        qid = scan["query"]
        if set(scan) != {"query", "adduct", "precursor_mz", "peaks"} or scan["adduct"] != "[M+H]+" or qid in cases:
            raise ValueError("Invalid anonymous WHUF single-protonation payload")
        formulas, _ = rank([dict(scan_id=qid, ion_type=scan["adduct"], precursor_mz=scan["precursor_mz"], peaks=scan["peaks"])])
        if not formulas:
            raise ValueError("Source formula enumerator produced no mass-compatible formula")
        cases[qid] = formulas
        if i % 7 == 0:
            print(f"Enumerated {i}/{len(spectra)} anonymous spectra", flush=True)
    results = rank_cases({"whuf42": cases}, frequency)["whuf42"]
    result_sha = emit(out / "whuf_catalog_holdout_predictions.json", results)
    emit(out / "whuf_catalog_holdout_seal.json", dict(status="sealed", spectra=len(results),
         anonymous_queries_sha256=PINS["whuf_spectra.json"], catalog_seal_sha256=CAT_SEAL,
         catalog_counts_sha256=sealed["counts_sha256"], prediction_sha256=result_sha,
         formula_enumerator_sha256=digest(Path(rank.__code__.co_filename)),
         protocol="Apply the pilot rule unchanged to all 42 frozen anonymous spectra. Score with one representative per normalized identity, then exclude identities shared with the four-pilot labels. Every formula remains eligible."))


def grade(tmp, out, seal_sha):
    import csv
    import gzip
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from c39_request_cache import identity_function

    path = mounted(SLUG, "whuf_catalog_holdout_seal.json")
    seal = checked(path, seal_sha)
    preds = checked(path.with_name("whuf_catalog_holdout_predictions.json"), seal["prediction_sha256"])
    labels = checked(tmp / "whuf_labels.json", PINS["whuf_labels.json"])
    groups = checked(tmp / "identity_groups_private.json", PINS["identity_groups_private.json"])
    pilot = checked(tmp / "separate_scoring_labels.json", PINS["separate_scoring_labels.json"])
    if (seal["status"] != "sealed" or seal["catalog_seal_sha256"] != CAT_SEAL or seal["spectra"] != 42
        or len(groups) != 41 or set(labels) != set(preds) or sorted(labels) != sorted(q for group in groups for q in group)):
        raise ValueError("Incorrect catalog or anonymous/label roster")
    keys = set()
    raw_connectivity = {}
    truth = {}
    identify = identity_function()
    RDLogger.DisableLog("rdApp.*")
    for q, row in labels.items():
        m = Chem.MolFromSmiles(row["smiles"])
        key = identify(row["smiles"])
        if m is None or key is None or Chem.GetFormalCharge(m) or not (formula := hill(CalcMolFormula(m))):
            raise ValueError("WHUF source invalid for neutral formula scoring")
        raw_connectivity[q] = Chem.MolToInchiKey(m)[:14]
        truth[q] = (key[0], formula)
    keyset = {v["key"] for v in pilot.values()}
    catalog = checked(mounted(CATALOG, "catalog_formula_seal.json"), CAT_SEAL)
    source = mounted(CATALOG, "catalog_standard_keys.txt.gz")
    if digest(source) != catalog["keys_sha256"]:
        raise ValueError("Catalog identity diagnostic changed")
    wanted = set(raw_connectivity.values())
    with gzip.open(source, "rt", encoding="ascii") as stream:
        keys.update(line[:14] for line in stream if line[:14] in wanted)
    rows, withheld = [], set()
    for group in groups:
        if len({truth[q] for q in group}) != 1:
            raise ValueError("Previously frozen normalized replicate identity changed")
        q = min(group)
        key, target = truth[q]
        if key in keyset:
            withheld.add(key)
            continue
        p = preds[q]
        row = dict(molecule_id=q, reference_spectra=len(group), true_formula=target,
                   catalog_has_raw_connectivity=raw_connectivity[q] in keys,
                   formula_count=len(p["fragment"]), present_in_original_formula_roster=target in p["fragment"])
        for arm in ARMS:
            row[arm] = p[arm].index(target) + 1 if target in p[arm] else 0
            row[arm + "_first"] = p[arm][0] if p[arm] else ""
        rows.append(row)
    if withheld != keyset or len(rows) != 37:
        raise ValueError("All four pilot identities must be removed from the independent score")
    file = out / "whuf_catalog_holdout_rows.csv"
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {}
    strata = {"all": rows, "in_catalog": [r for r in rows if r["catalog_has_raw_connectivity"]],
              "outside_catalog": [r for r in rows if not r["catalog_has_raw_connectivity"]]}
    for name, scope in strata.items():
        metrics[name] = {arm: dict(cases=len(scope), top1=sum(r[arm] == 1 for r in scope),
            top5=sum(0 < r[arm] <= 5 for r in scope), top25=sum(0 < r[arm] <= 25 for r in scope),
            mrr25=sum(1 / r[arm] for r in scope if 0 < r[arm] <= 25) / len(scope) if scope else None)
            for arm in ARMS}
    emit(out / "whuf_catalog_holdout_result.json", dict(status="scored", cases=len(rows), pilot_identities_excluded=len(withheld),
         original_formula_coverage=sum(r["present_in_original_formula_roster"] for r in rows), metrics=metrics,
         seal_sha256=seal_sha, labels_sha256=PINS["whuf_labels.json"], per_query_sha256=digest(file),
         scope="Independent identities in the same WHUF laboratory corpus. Chemical scaffold distribution may overlap the four-pilot set and broader public model training. These are formula rankings, not competition structure ranks."))


def build(stage, scratch, out, seal, version):
    from inspect import getsource
    import sys

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    slug = SLUG
    catalog_dep = f"{OWNER}/{CATALOG}/1"
    pins = json.loads((ROOT / "data/references/075-formula-catalog-prior-2026-11-28.json").read_bytes())
    if pins["status"] != "SCORED" or pins["seal_sha256"] != CAT_SEAL or pins["prediction"] != catalog_dep:
        raise ValueError("Use the actual scored catalog pilot")
    dependencies = [catalog_dep]
    raw = {}
    if stage == "predict":
        source = (scratch / "whuf_spectra.json").read_bytes()
        if sha256(source).hexdigest() != PINS["whuf_spectra.json"]:
            raise ValueError("Use the anonymous acquisition archive")
        raw["whuf_spectra.xz"] = lzma.compress(source, preset=6)
        raw["formula_blind.py"] = (HERE.parent / "pure_isolates/formula_blind.py").read_bytes()
        entry = "predict(tmp/'whuf_spectra.xz', out)"
    else:
        if seal is None or len(seal) != 64:
            raise ValueError("Pin the completed blinded prediction")
        slug += "-score"
        dependencies.append(f"{OWNER}/{SLUG}/{version}")
        pilot = ROOT / "artifacts/075-frontier/whuf-four/scoring/separate_scoring_labels.json"
        for p in (scratch / "whuf_labels.json", scratch / "identity_groups_private.json", pilot):
            raw[p.name] = p.read_bytes()
            if sha256(raw[p.name]).hexdigest() != PINS[p.name]:
                raise ValueError("Truth file changed: " + p.name)
        raw["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        entry = f"grade(tmp,out,{seal!r})"
    definitions = functions(HERE / "catalog_prior.py", ["checked", "mounted", "digest", "emit", "hill", "rank_cases"])
    settings = "\n".join(f"{k} = {globals()[k]!r}" for k in ("SLUG", "CATALOG", "CAT_SEAL", "EXPECTED", "ARMS", "PINS"))
    packs = {name: common["pack"](bytes_) for name, bytes_ in raw.items()}
    code = f"""import base64,json,lzma,re,subprocess,sys,tempfile,zlib
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{settings}
{definitions}
{getsource(globals()[stage])}
with tempfile.TemporaryDirectory(prefix='whuf-catalog-holdout-') as d:
    tmp=Path(d)
    for name,(blob,digest_pin) in {packs!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=digest_pin:
            raise ValueError(name)
        (tmp/name).write_bytes(data)
    sys.path.insert(0,d)
    {entry}
"""
    compile(code, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    cfg = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
               is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
               dataset_sources=[common["WHEEL"]], competition_sources=[], kernel_sources=dependencies)
    (out / "kernel-metadata.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--scratch", type=Path, default=Path("/private/tmp/enveda-whuf-dimer"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    build(**vars(parser.parse_args()))
