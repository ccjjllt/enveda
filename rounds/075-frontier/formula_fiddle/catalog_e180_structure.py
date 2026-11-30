"""Audit exact COCONUT structure coverage for frozen anonymous E18057 formulas."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from catalog_prior import SOURCE, SOURCE_RECEIPT, checked, digest, emit, hill, mounted
from catalog_prior_whuf import CAT_SEAL, OWNER, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-e18057-catalog-structure"
FORMULA_SLUG = "enveda-075-e18057-catalog-formula"
STOCK = "enveda-075-0511-e18057-confirmation"
LABELS = "enveda-075-e180-nonprotonated-select"
ARMS = {"top1": 1, "top5": 5}


def extract(out, formula_pin, query_pin):
    from collections import Counter
    import csv
    from io import TextIOWrapper
    from zipfile import ZipFile

    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from c39_request_cache import identity_function

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError("Unexpected structure identity runtime")
    identify = identity_function()
    seal_path = mounted(FORMULA_SLUG, "e180_catalog_formula_seal.json")
    seal = checked(seal_path, formula_pin)
    predictions = checked(seal_path.with_name("e180_catalog_formula_predictions.json"), seal["predictions_sha256"])
    if (seal["status"] != "sealed" or seal["cases"] != 57 or seal["scans"] != 201 or len(predictions) != 57
            or seal["query_manifest_sha256"] != query_pin or seal["catalog_sha256"] != CAT_SEAL):
        raise ValueError("Changed anonymous E18057 formula freeze")
    queries = {q: {arm: r["ranking"]["catalog"][:n] for arm, n in ARMS.items()} for q, r in predictions.items()}
    wanted = {formula for arms in queries.values() for formula in arms["top5"]}
    if not wanted or any(not arms["top1"] or len(set(arms["top5"])) != len(arms["top5"]) for arms in queries.values()):
        raise ValueError("Incomplete or duplicate anonymous formula assignments")

    receipt_path = mounted(SOURCE, "coconut_2026_full_source_receipt.json")
    receipt = checked(receipt_path, SOURCE_RECEIPT)
    archive = receipt_path.with_name(receipt["filename"])
    if (receipt["license"] != "CC0-1.0" or receipt["version"] != "2026-11" or digest(archive) != receipt["sha256"]):
        raise ValueError("Changed COCONUT official release")
    stats = Counter()
    pools = {formula: {} for formula in wanted}
    csv.field_size_limit(64 * 1024 * 1024)
    with ZipFile(archive) as zipped:
        member = zipped.getinfo(receipt["csv_member"])
        if member.file_size != receipt["csv_bytes"] or f"{member.CRC:08x}" != receipt["csv_crc32"]:
            raise ValueError("Changed COCONUT CSV")
        with zipped.open(member) as handle, TextIOWrapper(handle, encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != receipt["columns"]:
                raise ValueError("Changed COCONUT CSV header")
            for row in reader:
                stats["catalog_rows"] += 1
                formula = hill((row.get("molecular_formula") or "").strip())
                if formula not in pools:
                    continue
                stats["formula_matching_rows"] += 1
                smiles = (row.get("canonical_smiles") or "").strip()
                if not smiles or "." in smiles or row.get("formal_charge", "").strip() not in {"0", "0.0"}:
                    stats["rejected_catalog_charge_or_components"] += 1
                    continue
                mol = Chem.MolFromSmiles(smiles)
                if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
                    stats["rejected_parse_charge_or_components"] += 1
                    continue
                if hill(CalcMolFormula(mol)) != formula:
                    stats["rejected_rdkit_formula_disagreement"] += 1
                    continue
                key = identify(smiles)
                if key is None:
                    stats["rejected_identity_normalization"] += 1
                    continue
                stats["valid_source_rows"] += 1
                variants = pools[formula].setdefault(key, {})
                variants.setdefault(smiles, set()).add(row["identifier"])
    if stats["catalog_rows"] != 738793:
        raise ValueError("Incomplete COCONUT release scan")
    structures = {f: [dict(identity=k, variants={smiles: sorted(ids) for smiles, ids in sorted(variants.items())})
                      for k, variants in sorted(pool.items())] for f, pool in sorted(pools.items())}
    candidates_pin = emit(out / "e180_catalog_structure_candidates.json", dict(queries=queries, formula_structures=structures))
    emit(out / "e180_catalog_structure_seal.json", dict(status="sealed", cases=57, scans=201, formulas=len(wanted),
         source_release_sha256=receipt["sha256"], source_receipt_sha256=SOURCE_RECEIPT, formula_seal_sha256=formula_pin,
         formula_predictions_sha256=seal["predictions_sha256"], query_manifest_sha256=query_pin,
         candidates_sha256=candidates_pin, counts=dict(stats),
         policy="Complete CC0 COCONUT 2026-11 neutral single-component structure slates for frozen catalog top 1/top 5 formula predictions; group by official identity and preserve literal candidates."))
    print(f"Frozen {len(wanted)} formulas and scanned {stats['catalog_rows']} source records", flush=True)


def grade(out, pool_pin, formula_pin, query_pin, label_pin, stock_pin, expected_stock):
    import csv
    from statistics import median

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from c39_request_cache import identity_function

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError("Unexpected structure identity runtime")
    identify = identity_function()
    pool_path = mounted(SLUG, "e180_catalog_structure_seal.json")
    seal = checked(pool_path, pool_pin)
    roster = checked(pool_path.with_name("e180_catalog_structure_candidates.json"), seal["candidates_sha256"])
    stock_path = mounted(STOCK, "e180_confirm_seal.json")
    stock_seal = checked(stock_path, stock_pin)
    if (seal["status"] != "sealed" or stock_seal["status"] != "sealed" or seal["formula_seal_sha256"] != formula_pin
            or seal["source_receipt_sha256"] != SOURCE_RECEIPT or seal["cases"] != 57 or seal["scans"] != 201
            or seal["query_manifest_sha256"] != query_pin or stock_seal["blind_manifest_sha256"] != query_pin):
        raise ValueError("Incompatible query, formula, catalog or stock provenance")
    stock_file = stock_path.with_name("koushik_stock.csv")
    label_file = mounted(LABELS, "labels.parquet")
    if digest(stock_file) != stock_seal["files"]["koushik_stock.csv"] or digest(label_file) != label_pin:
        raise ValueError("Changed label or stock bytes")
    with stock_file.open(newline="") as stream:
        stock_rows = list(csv.DictReader(stream))
    stock = {row["molecule_id"]: row["smiles"].split(";") for row in stock_rows}
    labels = pq.read_table(label_file, columns=["molecule_id", "truth_smiles", "truth_key", "heavy", "generic_murcko",
                                                "primary_adduct"]).to_pylist()
    if (len(labels) != 57 or len(stock_rows) != 57 or len({r["generic_murcko"] for r in labels}) != 57
            or set(stock) != set(roster["queries"]) or set(stock) != {r["molecule_id"] for r in labels}
            or any(not 1 <= len(s) <= 25 or not all(s) for s in stock.values())):
        raise ValueError("Inconsistent E18057 reference and prediction rosters")
    rows = []
    unique_by_arm = {arm: set() for arm in ARMS}
    for r in sorted(labels, key=lambda r: r["molecule_id"]):
        q = r["molecule_id"]
        ref = identify(r["truth_smiles"])
        heavy = tuple((element, int(count)) for element, count in json.loads(r["heavy"]))
        if ref != (r["truth_key"], heavy):
            raise ValueError("Unbound E180 normalization witness")
        formula = hill(CalcMolFormula(Chem.MolFromSmiles(r["truth_smiles"])))
        stock_order = [identify(smiles) for smiles in stock[q]]
        stock_keys = {key for key in stock_order if key is not None}
        row = dict(molecule_id=q, primary_adduct=r["primary_adduct"],
                   true_formula=formula, stock_rank=next((i for i, key in enumerate(stock_order, 1) if key == ref), 0))
        for arm in ARMS:
            formulas = roster["queries"][q][arm]
            candidates = [record for f in formulas for record in roster["formula_structures"][f]]
            key_of = lambda record: (record["identity"][0], tuple(map(tuple, record["identity"][1])))
            keys = {key_of(record) for record in candidates}
            unique_by_arm[arm].update(keys)
            witnesses = sorted({ident for record in candidates if key_of(record) == ref
                                for ids in record["variants"].values() for ident in ids})
            row.update({f"{arm}_formula_hit": formula in formulas, f"{arm}_hit": ref in keys,
                        f"{arm}_unique": len(keys), f"{arm}_new_vs_stock": len(keys-stock_keys),
                        f"{arm}_literals": len({s for record in candidates for s in record["variants"]}),
                        f"{arm}_witnesses": ";".join(witnesses)})
        rows.append(row)
    stock_hits = sum(bool(r["stock_rank"]) for r in rows)
    if stock_hits != expected_stock:
        raise ValueError("Frozen 0.511 stock did not reproduce prior exact top-25 hits")
    metrics = {}
    for arm in ARMS:
        sizes = [r[f"{arm}_unique"] for r in rows]
        gains = sum(r[f"{arm}_hit"] and not r["stock_rank"] for r in rows)
        metrics[arm] = dict(hits=sum(r[f"{arm}_hit"] for r in rows), unique_true_formulas=sum(r[f"{arm}_formula_hit"] for r in rows),
                            additional_hits_vs_stock=gains, stock_or_catalog_hits=stock_hits+gains,
                            official_unique_query_candidate_pairs=sum(sizes), official_unique_structures=len(unique_by_arm[arm]),
                            unique_query_candidate_pairs_new_vs_stock=sum(r[f"{arm}_new_vs_stock"] for r in rows),
                            literal_query_candidate_pairs=sum(r[f"{arm}_literals"] for r in rows),
                            min_per_query=min(sizes), median_per_query=median(sizes), max_per_query=max(sizes),
                            queries_with_candidates=sum(n > 0 for n in sizes), pools_above_25=sum(n > 25 for n in sizes))
    file = out / "e180_catalog_structure_rows.csv"
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status="scored", cases=57, primary="top1", structure_seal_sha256=pool_pin,
                  formula_seal_sha256=formula_pin, query_manifest_sha256=query_pin, labels_sha256=label_pin,
                  stock_seal_sha256=stock_pin, stock_top25_hits=stock_hits, metrics=metrics, per_query_sha256=digest(file),
                  scope="COCONUT structure-pool coverage for fixed anonymous formula slates. There is no structural ranking or change to the Koushik stock top 25.")
    emit(out / "e180_catalog_structure_result.json", result)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


def build(stage, out, seal, version):
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    refs = ROOT / "data/references"
    formula = json.loads((refs / "075-e18057-catalog-formula-2026-11-28.json").read_bytes())
    blind = json.loads((refs / "075-0511-e18057-confirmation-2026-11-28.json").read_bytes())
    formula_pin = formula["seal_sha256"]
    query_pin = blind["blind_manifest_sha256"]
    if (formula["prediction_status"] != "COMPLETE" or formula["prediction"] != f"{OWNER}/{FORMULA_SLUG}/1"
            or formula["seal"]["query_manifest_sha256"] != query_pin or formula["seal"]["catalog_sha256"] != CAT_SEAL):
        raise ValueError("Need the completed anonymous E18057 formula prediction")
    constants = dict(SLUG=SLUG, SOURCE=SOURCE, SOURCE_RECEIPT=SOURCE_RECEIPT, FORMULA_SLUG=FORMULA_SLUG,
                     CAT_SEAL=CAT_SEAL, ARMS=ARMS)
    slug = SLUG
    if stage == "extract":
        sources = [formula["prediction"], f"{OWNER}/{SOURCE}/1"]
        code = getsource(extract)
        call = f"extract(out,{formula_pin!r},{query_pin!r})"
    else:
        if not seal or len(seal) != 64 or blind["status"] != "SCORED":
            raise ValueError("Need the completed formula-pool and baseline seals")
        stock = blind["gpu"]
        if stock["ref"] != f"{OWNER}/{STOCK}/1" or blind["selection"] != f"{OWNER}/{LABELS}/2":
            raise ValueError("Unexpected stock or label source")
        stock_hits = blind["result"]["groups"]["all"]["top5_vs_stock"]["top25"]["before"]
        slug += "-score"
        sources = [f"{OWNER}/{SLUG}/{version}", blind["selection"], stock["ref"]]
        constants.update(STOCK=STOCK, LABELS=LABELS)
        code = getsource(grade)
        call = f"grade(out,{seal!r},{formula_pin!r},{query_pin!r},{blind['labels_sha256']!r},{stock['seal_sha256']!r},{stock_hits!r})"
    helper = "\n".join(getsource(fn) for fn in (checked, digest, emit, hill, mounted))
    blob, pin = common["pack"]((HERE.parent / "virtual_np/c39_request_cache.py").read_bytes())
    settings = "\n".join(f"{name}={value!r}" for name, value in constants.items())
    source = f"""import base64,json,re,subprocess,sys,tempfile,zlib
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{settings}
{helper}
{code}
with tempfile.TemporaryDirectory(prefix='e180-catalog-structure-') as directory:
    payload=zlib.decompress(base64.b64decode({blob!r}))
    if sha256(payload).hexdigest()!={pin!r}: raise ValueError('Normalization code changed')
    Path(directory,'c39_request_cache.py').write_bytes(payload)
    sys.path.insert(0,directory)
    {call}
"""
    compile(source, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(source)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                    kernel_sources=sources, dataset_sources=[common["WHEEL"]+"/1"], competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal")
    parser.add_argument("--version", default=1, type=int)
    build(**vars(parser.parse_args()))
