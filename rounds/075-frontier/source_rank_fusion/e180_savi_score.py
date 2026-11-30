"""Score frozen SAVI-2020 candidates against E180 structures offline."""

import argparse
import ast
import csv
import gzip
from hashlib import sha256
import inspect
import json
from pathlib import Path
import re
from runpy import run_path
from statistics import median


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-e18057-savi-score"
SAVI = "enveda-075-e18057-savi-windows"
STOCK = "enveda-075-0511-e18057-confirmation"
LABELS = "enveda-075-e180-nonprotonated-select"
STOCK_SHA = "0f86122dec37ab6778d9f71f25107876cc11a1b7a59e7b95cf2e077f16bb0d26"
LABEL_SHA = "d6229ce63e97928c5fb80ff61af83e90c8704600224ac37ffff92f71b3d04552"
QUERY_SHA = "6e186305b998e7a6fba5b71204730487cfdc9c57919574fc76d8694d1c14f950"
SAVI_CODE_SHA = "0594d861f32e6ed1b5bd1e1f12e0e83221cd3920f8a732784e5a6b333a5cb0b8"
VIEWS = ("median_native", "scan_union_3ppm", "expanded_union")


def mounted(slug, name, pin):
    path, = (p for p in Path("/kaggle/input").rglob(name) if slug in p.parts)
    if sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("Input hash differs for " + name)
    return path


def grade(savi_seal_sha, savi_candidate_sha):
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase
    from official_identity import identity

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError("Unexpected RDKit")
    savi_seal = json.loads(mounted(SAVI, "e18057_savi_seal.json", savi_seal_sha).read_bytes())
    stock_seal = json.loads(mounted(STOCK, "e180_confirm_seal.json", STOCK_SHA).read_bytes())
    if (savi_seal["status"] != "sealed" or stock_seal["status"] != "sealed"
            or savi_seal["source_stats"]["source_bytes_read"] != 7450486016
            or savi_seal["source_stats"]["sdf_records"] != 2955416
            or savi_seal["query_manifest_sha256"] != QUERY_SHA or stock_seal["blind_manifest_sha256"] != QUERY_SHA
            or savi_seal["code_sha256"] != SAVI_CODE_SHA
            or savi_seal["candidates_sha256"] != savi_candidate_sha):
        raise ValueError("Unbound source, cohort, code, or candidate archive")
    query_ids = set(savi_seal["counts_by_query"])
    if len(query_ids) != 57 or query_ids != set(savi_seal["windows"]):
        raise ValueError("Unexpected sealed query IDs")

    stock_archive = mounted(STOCK, "koushik_stock.csv", stock_seal["files"]["koushik_stock.csv"])
    with stock_archive.open(newline="") as file:
        stock_rows = list(csv.DictReader(file))
    stock = {row["molecule_id"]: [s for s in row["smiles"].split(";") if s] for row in stock_rows}
    if len(stock_rows) != 57 or set(stock) != query_ids or any(not 1 <= len(seq) <= 25 for seq in stock.values()):
        raise ValueError("Unexpected stock slate")

    raw_by_query = {query: {view: set() for view in VIEWS} for query in query_ids}
    by_query = {query: {view: set() for view in VIEWS} for query in query_ids}
    invalid = 0
    pairs = set()
    with gzip.open(mounted(SAVI, "e18057_savi_candidates.csv.gz", savi_candidate_sha),
                   "rt", newline="") as file:
        for row in csv.DictReader(file):
            query, smiles = row["molecule_id"], row["smiles"]
            if query not in query_ids or (query, smiles) in pairs:
                raise ValueError("Unexpected query or duplicate raw candidate")
            pairs.add((query, smiles))
            windows = savi_seal["windows"][query]
            mass = float(row["neutral_exact_mass_da"])
            native = int(row["median_native"])
            scan = int(row["scan_union_3ppm"])
            error_margin = 1e-9
            lower, upper = windows["median_native_window_da"]
            expected_native = lower-error_margin <= mass <= upper+error_margin
            expected_scan = any(lower-error_margin <= mass <= upper+error_margin
                                for lower, upper in windows["scan_windows_da"])
            if (native not in (0, 1) or scan not in (0, 1) or not (native or scan)
                    or (native and not expected_native) or (scan and not expected_scan)):
                raise ValueError("Unexpected measured precursor window flag")
            key = identity(smiles)
            if key is None:
                invalid += 1
            for view, included in zip(VIEWS, (native, scan, True), strict=True):
                if included:
                    raw_by_query[query][view].add(smiles)
                    if key is not None:
                        by_query[query][view].add(key)
    if len(pairs) != savi_seal["total_query_candidate_pairs"]:
        raise ValueError("Incomplete candidate archive")
    for query, candidates in raw_by_query.items():
        raw_counts = tuple(len(candidates[view]) for view in VIEWS)
        frozen = savi_seal["counts_by_query"][query]
        if raw_counts != tuple(frozen[view] for view in ("median_native", "scan_union_3ppm", "union")):
            raise ValueError("Candidate counts differ from the blind seal")

    truth = pq.read_table(mounted(LABELS, "labels.parquet", LABEL_SHA),
                          columns=["molecule_id", "truth_smiles", "truth_key", "heavy", "generic_murcko"]).to_pylist()
    if (len(truth) != 57 or {row["molecule_id"] for row in truth} != query_ids
            or len({row["generic_murcko"] for row in truth}) != 57):
        raise ValueError("Unexpected label roster")
    rows = []
    for item in sorted(truth, key=lambda row: row["molecule_id"]):
        query = item["molecule_id"]
        target = identity(item["truth_smiles"])
        expected = item["truth_key"], tuple((s, int(n)) for s, n in json.loads(item["heavy"]))
        if target != expected:
            raise ValueError("Label disagrees with the official chemical identity calculation")
        stock_keys = [identity(smiles) for smiles in stock[query]]
        rank = next((i for i, key in enumerate(stock_keys, 1) if key == target), 0)
        stock_unique = {key for key in stock_keys if key is not None}
        row = dict(molecule_id=query, stock_top25_rank=rank, stock_unique=len(stock_unique))
        for view, keys in by_query[query].items():
            row[f"{view}_hit"] = int(target in keys)
            row[f"{view}_unique"] = len(keys)
            row[f"{view}_new_vs_stock"] = len(keys-stock_unique)
        rows.append(row)

    stock_hits = sum(bool(row["stock_top25_rank"]) for row in rows)
    summary = {}
    for view in VIEWS:
        sizes = [row[f"{view}_unique"] for row in rows]
        matches = sum(row[f"{view}_hit"] for row in rows)
        gains = sum(bool(row[f"{view}_hit"]) and not row["stock_top25_rank"] for row in rows)
        summary[view] = dict(
            hits=matches, additionally_recalled_vs_stock=gains, stock_or_savi_coverage=stock_hits+gains,
            queries_with_candidates=sum(size > 0 for size in sizes),
            official_unique_query_candidate_pairs=sum(sizes),
            official_unique_structures=len(set().union(*(query[view] for query in by_query.values()))),
            unique_pairs_in_addition_to_stock=sum(row[f"{view}_new_vs_stock"] for row in rows),
            min_unique_per_query=min(sizes), median_unique_per_query=median(sizes), max_unique_per_query=max(sizes),
            raw_smiles_query_candidate_pairs=sum(len(query[view]) for query in raw_by_query.values()),
        )
    out = Path("/kaggle/working")
    per_query = out / "e18057_savi_score_rows.csv"
    with per_query.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = dict(
        status="SCORED", queries=57, source_sha256=savi_seal["source_sha256"], source_license=savi_seal["source_license"],
        savi_seal_sha256=savi_seal_sha, savi_candidates_sha256=savi_candidate_sha, labels_sha256=LABEL_SHA,
        stock_seal_sha256=STOCK_SHA, query_manifest_sha256=QUERY_SHA, stock_top25_hits=stock_hits,
        stock_mrr25=sum(1/row["stock_top25_rank"] for row in rows if row["stock_top25_rank"])/len(rows),
        invalid_savi_candidate_pairs=invalid, views=summary, row_sha256=sha256(per_query.read_bytes()).hexdigest(),
        scope="Catalog coverage at all matching masses. No SAVI ranker, replacement slate or leaderboard estimate.",
    )
    (out / "e18057_savi_score.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result), flush=True)


def build(out, savi_seal_sha, savi_candidate_sha):
    if not all(re.fullmatch(r"[a-f0-9]{64}", digest) for digest in (savi_seal_sha, savi_candidate_sha)):
        raise ValueError("Provide verified blind SAVI manifest and candidate SHA-256 values")
    config = run_path(str(HERE.parent/"virtual_np/build.py"))
    identity_src = (HERE.parent/"final_slots/audit.py").read_text()
    node, = (node for node in ast.parse(identity_src).body if isinstance(node, ast.FunctionDef) and node.name == "identity")
    definition = "\n".join(identity_src.splitlines()[node.decorator_list[0].lineno-1:node.end_lineno])
    identity = ("from collections import Counter\nfrom functools import lru_cache\nfrom rdkit import Chem\n"
                "from rdkit.Chem.MolStandardize import rdMolStandardize\n"
                "TAUTOMER = rdMolStandardize.TautomerEnumerator()\n"+definition+"\n")
    constants = ("SAVI", "STOCK", "LABELS", "STOCK_SHA", "LABEL_SHA", "QUERY_SHA", "SAVI_CODE_SHA", "VIEWS")
    program = ("import csv,gzip,json,subprocess,sys,tempfile\nfrom hashlib import sha256\n"
               "from pathlib import Path\nfrom statistics import median\ninputs=Path('/kaggle/input')\n"
               +config["METRIC_BOOTSTRAP"]+"\n"
               +"\n".join(f"{name}={globals()[name]!r}" for name in constants)+"\n"
               +inspect.getsource(mounted)+"\n"+inspect.getsource(grade)+"\n"
               +"with tempfile.TemporaryDirectory() as tmp:\n"
               +f"    Path(tmp,'official_identity.py').write_text({identity!r})\n"
               +"    sys.path.insert(0,tmp)\n"
               +f"    grade({savi_seal_sha!r},{savi_candidate_sha!r})\n")
    compile(identity, "official_identity.py", "exec")
    compile(program, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out/"run.py").write_text(program)
    meta = dict(id="jiyujia/"+SLUG, title=SLUG, language="python", kernel_type="script", code_file="run.py",
                is_private=True, enable_internet=False, enable_gpu=False, docker_image=config["IMAGE"],
                dataset_sources=[config["WHEEL"]+"/1"], competition_sources=[],
                kernel_sources=[f"jiyujia/{SAVI}/1", f"jiyujia/{STOCK}/1", f"jiyujia/{LABELS}/2"])
    (out/"kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--savi-seal-sha", required=True)
    parser.add_argument("--savi-candidate-sha", required=True)
    build(**vars(parser.parse_args()))
