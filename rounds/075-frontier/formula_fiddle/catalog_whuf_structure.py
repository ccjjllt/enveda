"""Extract complete COCONUT structures for frozen WHUF formulas, then score pool recall."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from catalog_prior import SOURCE, SOURCE_RECEIPT, checked, digest, emit, hill, mounted
from catalog_prior_whuf import CAT_SEAL, OWNER, PINS, ROOT, SLUG as FORMULA_SLUG


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-whuf-catalog-structure-pool"
SOURCE_REF = f"{OWNER}/{SOURCE}/1"
FORMULA_REF = f"{OWNER}/{FORMULA_SLUG}/1"
ARMS = ("top1", "top3")


def scan_catalog(wanted):
    from collections import Counter
    import csv
    from io import TextIOWrapper
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
    from zipfile import ZipFile
    from c39_request_cache import identity_function

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    receipt_path = mounted(SOURCE, "coconut_2026_full_source_receipt.json")
    receipt = checked(receipt_path, SOURCE_RECEIPT)
    archive = receipt_path.with_name(receipt["filename"])
    if receipt["license"] != "CC0-1.0" or receipt["version"] != "2026-11" or digest(archive) != receipt["sha256"]:
        raise ValueError("A different COCONUT snapshot was mounted")
    stats = Counter()
    structures = {f: {} for f in wanted}
    csv.field_size_limit(64 * 1024 * 1024)
    with ZipFile(archive) as zipped:
        member = zipped.getinfo(receipt["csv_member"])
        if member.file_size != receipt["csv_bytes"] or f"{member.CRC:08x}" != receipt["csv_crc32"]:
            raise ValueError("Changed full COCONUT CSV")
        with zipped.open(member) as handle, TextIOWrapper(handle, encoding="utf-8-sig", newline="") as text:
            reader = csv.DictReader(text, strict=True)
            if reader.fieldnames != receipt["columns"]:
                raise ValueError("Changed COCONUT CSV columns")
            for row in reader:
                stats["catalog_rows"] += 1
                formula = hill((row.get("molecular_formula") or "").strip())
                if formula not in wanted:
                    continue
                stats["formula_matching_rows"] += 1
                smiles = (row.get("canonical_smiles") or "").strip()
                if not smiles or "." in smiles or row.get("formal_charge", "").strip() not in {"0", "0.0"}:
                    stats["excluded_catalog_charge_or_components"] += 1
                    continue
                mol = Chem.MolFromSmiles(smiles)
                if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
                    stats["excluded_structure_charge_components_or_parse"] += 1
                    continue
                if hill(CalcMolFormula(mol)) != formula:
                    stats["excluded_rdkit_formula_disagreement"] += 1
                    continue
                key = identify(smiles)
                if key is None:
                    stats["excluded_metric_normalization_failure"] += 1
                    continue
                stats["valid_source_rows"] += 1
                # Keep each different literal structure as a downstream scoring option, grouping
                # them by competition identity. Stereochemical or tautomer duplicates never
                # count twice in structural recall, and every contributing record is retained.
                variants = structures[formula].setdefault(key, {})
                variant = variants.setdefault(smiles, dict(smiles=smiles, exact_mass=CalcExactMolWt(mol), sources=[]))
                variant["sources"].append(dict(identifier=row["identifier"], standard_inchi_key=row.get("standard_inchi_key", "")))
    if stats["catalog_rows"] != 738793:
        raise ValueError("Not all frozen COCONUT records were read")
    pool = {}
    for f, entries in sorted(structures.items()):
        pool[f] = [dict(identity=key, variants=sorted(v.values(), key=lambda r: r["smiles"])) for key, v in sorted(entries.items())]
    return pool, stats, receipt


def extract(out, formula_pin):
    seal_path = mounted(FORMULA_SLUG, "whuf_catalog_holdout_seal.json")
    seal = checked(seal_path, formula_pin)
    if (seal["status"] != "sealed" or seal["spectra"] != 42 or seal["catalog_seal_sha256"] != CAT_SEAL
            or seal["anonymous_queries_sha256"] != PINS["whuf_spectra.json"]):
        raise ValueError("Unexpected WHUF formula prediction seal")
    predictions = checked(seal_path.with_name("whuf_catalog_holdout_predictions.json"), seal["prediction_sha256"])
    by_query = {q: {"top1": r["catalog"][:1], "top3": r["catalog"][:3]} for q, r in predictions.items()}
    wanted = {f for r in by_query.values() for f in r["top3"]}
    if len(by_query) != 42 or not wanted or any(not r["top1"] for r in by_query.values()):
        raise ValueError("Incomplete anonymous formula roster")

    pool, stats, receipt = scan_catalog(wanted)
    data_sha = emit(out / "whuf_catalog_structure_candidates.json", dict(formula_structures=pool, queries=by_query))
    emit(out / "whuf_catalog_structure_seal.json", dict(status="sealed", queries=len(by_query),
         predicted_formulas=len(wanted), source_release_sha256=receipt["sha256"], source_receipt_sha256=SOURCE_RECEIPT,
         prior_formula_seal_sha256=formula_pin, prior_predictions_sha256=seal["prediction_sha256"],
         structure_candidates_sha256=data_sha, counts=dict(stats),
         policy="Frozen catalog formula top1/top3. Parse the complete CC0 CSV and retain all compatible neutral single-component records whose RDKit formula agrees. Group by official normalized identity. All literal structures, exact masses and sources stay attached. No mass filter, structural ranking or labels in extraction."))


def evaluate(tmp, out, pool_pin, formula_pin):
    import csv
    from statistics import median
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from c39_request_cache import identity_function

    path = mounted(SLUG, "whuf_catalog_structure_seal.json")
    seal = checked(path, pool_pin)
    roster = checked(path.with_name("whuf_catalog_structure_candidates.json"), seal["structure_candidates_sha256"])
    if (seal["status"] != "sealed" or seal["queries"] != 42 or seal["prior_formula_seal_sha256"] != formula_pin):
        raise ValueError("Unexpected formula and structure provenance")
    labels = checked(tmp / "whuf_labels.json", PINS["whuf_labels.json"])
    groups = checked(tmp / "identity_groups_private.json", PINS["identity_groups_private.json"])
    pilot = checked(tmp / "separate_scoring_labels.json", PINS["separate_scoring_labels.json"])
    if (len(groups) != 41 or set(labels) != set(roster["queries"])
            or sorted(labels) != sorted(q for group in groups for q in group)):
        raise ValueError("Unexpected anonymous WHUF and scoring populations")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    targets = {}
    for q, row in labels.items():
        mol = Chem.MolFromSmiles(row["smiles"])
        ident = identify(row["smiles"])
        if ident is None or mol is None or Chem.GetFormalCharge(mol):
            raise ValueError("Unusable neutral WHUF reference")
        targets[q] = (ident, hill(CalcMolFormula(mol)))
    pilot_keys = {row["key"] for row in pilot.values()}
    filtered = set()
    rows = []
    for group in groups:
        if len({targets[q] for q in group}) != 1:
            raise ValueError("Changed normalized identities of the frozen replicate group")
        q = min(group)
        (key, elements), formula = targets[q]
        if key in pilot_keys:
            filtered.add(key)
            continue
        row = dict(molecule_id=q, reference_spectra=len(group), true_formula=formula)
        for arm in ARMS:
            formulae = roster["queries"][q][arm]
            candidates = [c for f in formulae for c in roster["formula_structures"][f]]
            identities = {(c["identity"][0], tuple(map(tuple, c["identity"][1]))) for c in candidates}
            hits = [s["identifier"] for c in candidates if (c["identity"][0], tuple(map(tuple, c["identity"][1]))) == (key, elements)
                    for v in c["variants"] for s in v["sources"]]
            row.update({f"{arm}_formulae": ";".join(formulae), f"{arm}_true_formula": formula in formulae,
                        f"{arm}_identities": len(identities), f"{arm}_literal_smiles": len({v["smiles"] for c in candidates for v in c["variants"]}),
                        f"{arm}_hit": bool(hits), f"{arm}_witness_records": ";".join(sorted(set(hits)))})
        rows.append(row)
    if filtered != pilot_keys or len(rows) != 37:
        raise ValueError("Did not reproduce the independent WHUF37 evaluation split")
    file = out / "whuf_catalog_structure_rows.csv"
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {}
    for arm in ARMS:
        counts = [r[f"{arm}_identities"] for r in rows]
        hits = sum(r[f"{arm}_hit"] for r in rows)
        metrics[arm] = dict(queries=len(rows), true_formula_present=sum(r[f"{arm}_true_formula"] for r in rows),
                            structural_hits=hits, recall=hits / len(rows), unique_identities_min=min(counts),
                            unique_identities_median=median(counts), unique_identities_max=max(counts),
                            unique_identities_total=sum(counts), pools_above_25=sum(k > 25 for k in counts))
    emit(out / "whuf_catalog_structure_result.json", dict(status="scored", cases=len(rows), pilot_identities_excluded=len(filtered),
         structure_seal_sha256=pool_pin, prediction_formula_seal_sha256=formula_pin, labels_sha256=PINS["whuf_labels.json"],
         metrics=metrics, per_query_sha256=digest(file),
         scope="Exact normalized candidate-pool coverage before structural ranking. Published COCONUT overlaps the author corpus, so this tests known-catalog candidate retrieval on the held-out identity roster, not novel-structure ranking or leaderboard performance."))


def build(args):
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    formula = json.loads((ROOT / "data/references/075-formula-catalog-whuf-holdout-2026-11-28.json").read_bytes())
    if formula["status"] != "SCORED" or formula["prediction"] != FORMULA_REF:
        raise ValueError("Use the actual completed WHUF formula run")
    formula_pin = formula["seal_sha256"]
    raw = {"c39_request_cache.py": (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()}
    slug = SLUG
    if args.stage == "extract":
        dependencies = [FORMULA_REF, SOURCE_REF]
        code = getsource(scan_catalog) + "\n" + getsource(extract)
        call = f"extract(out,{formula_pin!r})"
    else:
        if not args.seal or len(args.seal) != 64:
            raise ValueError("Need the completed candidate-pool seal")
        slug += "-score"
        dependencies = [f"{OWNER}/{SLUG}/{args.version}"]
        pilot = ROOT / "artifacts/075-frontier/whuf-four/scoring/separate_scoring_labels.json"
        for path in (args.scratch / "whuf_labels.json", args.scratch / "identity_groups_private.json", pilot):
            raw[path.name] = path.read_bytes()
            if sha256(raw[path.name]).hexdigest() != PINS[path.name]:
                raise ValueError("Changed source label: " + path.name)
        code = getsource(evaluate)
        call = f"evaluate(tmp,out,{args.seal!r},{formula_pin!r})"
    pins = {"whuf_spectra.json": PINS["whuf_spectra.json"]} if args.stage == "extract" else PINS
    settings = dict(SLUG=SLUG, SOURCE=SOURCE, SOURCE_RECEIPT=SOURCE_RECEIPT, FORMULA_SLUG=FORMULA_SLUG,
                    PINS=pins, CAT_SEAL=CAT_SEAL, ARMS=ARMS)
    defs = "\n".join(f"{name}={value!r}" for name, value in settings.items())
    helpers = "\n".join(getsource(f) for f in (checked, digest, emit, hill, mounted))
    packs = {name: common["pack"](data) for name, data in raw.items()}
    source = f"""import base64,json,re,subprocess,sys,tempfile,zlib
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{defs}
{helpers}
{code}
with tempfile.TemporaryDirectory(prefix='whuf-catalog-structure-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packs!r}.items():
        payload=zlib.decompress(base64.b64decode(blob))
        if sha256(payload).hexdigest()!=pin: raise ValueError(name)
        (tmp/name).write_bytes(payload)
    sys.path.insert(0,directory)
    {call}
"""
    compile(source, slug, "exec")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.py").write_text(source)
    options = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                   is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                   dataset_sources=[common["WHEEL"]], competition_sources=[], kernel_sources=dependencies)
    (args.out / "kernel-metadata.json").write_text(json.dumps(options, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "evaluate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/private/tmp/enveda-whuf-dimer"))
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    build(parser.parse_args())
