"""Measure sealed COCONUT formula-pool rescue of historical NP60 top-25 misses."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from textwrap import indent

from catalog_np234_pool import LIMITS, formulas
from catalog_prior import SOURCE, SOURCE_RECEIPT, checked, digest, emit, hill, mounted
from catalog_prior_whuf import CATALOG, CAT_SEAL, OWNER, ROOT
from catalog_whuf_structure import scan_catalog


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-np60-catalog-novelty"
COHORT = Path("/private/tmp/enveda-075-retrieval-pilot-panel")
QUERY_PIN = "2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4"
LABEL_PIN = "ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa"
STOCK_PIN = "65780d77c4f88cb197172074beb6fd543cd929e84c2de7d9ebbe44adb627eb55"
WHUF_PIN = "0b89d470feba6d760e49cc037cb9bc12ea0efae60f89b5d26605a509f5891451"
STOCK_MRR = 0.44520791708291707


def extract(tmp, out):
    from collections import Counter, defaultdict
    import pyarrow.parquet as pq

    query = tmp / "queries.parquet"
    if digest(query) != QUERY_PIN:
        raise ValueError("Anonymous NP60 spectra changed")
    prior_file = mounted(CATALOG, "catalog_formula_seal.json")
    prior = checked(prior_file, CAT_SEAL)
    counts = checked(prior_file.with_name("catalog_formula_counts.json"), prior["counts_sha256"])
    scans = pq.read_table(query, columns=["molecule_id", "spectrum_id", "adduct", "precursor_mz"]).to_pylist()
    ions = Counter(r["adduct"] for r in scans)
    keys = {r["molecule_id"] for r in scans}
    if (len(scans) != 98 or len(keys) != 60 or len({r["spectrum_id"] for r in scans}) != 98
            or ions != {"[M+H]+": 48, "[M-H]-": 50}):
        raise ValueError("Historical NP60 measured scan roster changed")
    positive = defaultdict(list)
    for r in scans:
        if r["adduct"] == "[M+H]+":
            if not 1.007276466621 < r["precursor_mz"] < float("inf"):
                raise ValueError("Invalid observed protonated precursor")
            positive[r["molecule_id"]].append(r["precursor_mz"])
    proposals = {q: formulas(positive[q], counts) if q in positive else None for q in sorted(keys)}
    wanted = {f for r in proposals.values() if r is not None for f in r["catalog"]}
    pool, summary, source = scan_catalog(wanted)
    if source["sha256"] != prior["release_sha256"]:
        raise ValueError("Formula counts and structures came from different catalog releases")
    pin = emit(out / "np60_catalog_novelty_pool.json", dict(queries=proposals, formula_structures=pool))
    emit(out / "np60_catalog_novelty_seal.json", dict(status="sealed", cases=len(keys), scans=len(scans),
         protonated_scans=ions["[M+H]+"], protonated_cases=len(positive), queries_sha256=QUERY_PIN,
         pool_sha256=pin, source_release_sha256=source["sha256"], counts_sha256=prior["counts_sha256"],
         inspected_catalog=dict(summary),
         protocol="Use only anonymous protonated acquisitions. Subtract proton mass from the median of distinct archived precursor observations. Enumerate all formulas in max(5 mDa, 10 ppm). Rank by the frozen COCONUT frequency, then absolute mass error. Keep all structures and variants for catalog formula top1/top5. Abstain without a protonated scan."))


def metric_key(record):
    return record[0], tuple(tuple(x) for x in record[1])


def grade(tmp, out, seal_pin):
    import csv
    from statistics import median
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from c39_request_cache import identity_function

    path = mounted(SLUG, "np60_catalog_novelty_seal.json")
    seal = checked(path, seal_pin)
    pool = checked(path.with_name("np60_catalog_novelty_pool.json"), seal["pool_sha256"])
    labels_path = tmp / "labels.parquet"
    stock_path = tmp / "historical_stock.csv"
    if seal["queries_sha256"] != QUERY_PIN or digest(labels_path) != LABEL_PIN or digest(stock_path) != STOCK_PIN:
        raise ValueError("Independent score inputs differ from their frozen source")
    labels = pq.read_table(labels_path, columns=["molecule_id", "truth_key", "truth_smiles", "source"]).to_pylist()
    with stock_path.open(newline="") as source:
        stock_rows = [r for r in csv.DictReader(source) if r["panel"] == "NP60"]
    stock = {r["molecule_id"]: int(r["stock"]) for r in stock_rows}
    if (len(stock_rows) != 60 or len(stock) != 60 or len(labels) != 60 or len({r["molecule_id"] for r in labels}) != 60
            or any(not 0 <= rank <= 25 for rank in stock.values()) or sum(bool(rank) for rank in stock.values()) != 48
            or abs(sum(1 / rank for rank in stock.values() if rank) / 60 - STOCK_MRR) > 1e-14
            or stock.keys() != pool["queries"].keys() or {r["molecule_id"] for r in labels} != stock.keys()):
        raise ValueError("Historical NP60 final stock ranks do not reproduce the archived 0.445208 result")
    whuf = checked(tmp / "whuf_labels.json", WHUF_PIN)
    if len(whuf) != 42:
        raise ValueError("WHUF independent comparison labels differ")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    whuf_keys = {identify(r["smiles"]) for r in whuf.values()}
    whuf_raw = {Chem.MolToInchiKey(Chem.MolFromSmiles(r["smiles"]))[:14] for r in whuf.values()}
    if None in whuf_keys or len(whuf_keys) != 41:
        raise ValueError("Unexpected original WHUF official identities")
    rows = []
    for label in labels:
        q = label["molecule_id"]
        target = identify(label["truth_smiles"])
        if target is None or target[0] != label["truth_key"]:
            raise ValueError("Label chemistry does not reproduce the independent reference identity")
        mol = Chem.MolFromSmiles(label["truth_smiles"])
        formula = hill(CalcMolFormula(mol))
        raw = Chem.MolToInchiKey(mol)[:14]
        proposal = pool["queries"][q]
        row = dict(molecule_id=q, source=label["source"], historical_stock_rank=stock[q],
                   whuf_overlap=target in whuf_keys or raw in whuf_raw, protonated=proposal is not None,
                   true_formula_enumerated=proposal is not None and formula in proposal["mass"])
        for limit in LIMITS:
            selection = proposal["catalog"][:limit] if proposal is not None else []
            keys = {metric_key(r["identity"]) for f in selection for r in pool["formula_structures"][f]}
            hit = target in keys
            row.update({f"top{limit}_formula": formula in selection, f"top{limit}_candidates": len(keys),
                        f"top{limit}_structure": hit, f"top{limit}_stock_miss_recovered": not stock[q] and hit})
        rows.append(row)
    path = out / "np60_catalog_novelty_rows.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def summary(group):
        return dict(cases=len(group), protonated_cases=sum(r["protonated"] for r in group),
                    historical_stock_top25_hits=sum(r["historical_stock_rank"] > 0 for r in group),
                    historical_stock_misses=sum(r["historical_stock_rank"] == 0 for r in group),
                    formula_enumeration_hits=sum(r["true_formula_enumerated"] for r in group),
                    **{f"top{k}": dict(formula_hits=sum(r[f"top{k}_formula"] for r in group),
                        structure_hits=sum(r[f"top{k}_structure"] for r in group),
                        candidate_pairs=sum(r[f"top{k}_candidates"] for r in group),
                        median_candidates_on_eligible=median(r[f"top{k}_candidates"] for r in group if r["protonated"])
                        if any(r["protonated"] for r in group) else 0,
                        recovered_historical_misses=sorted(r["molecule_id"] for r in group if r[f"top{k}_stock_miss_recovered"]))
                       for k in LIMITS})

    groups = {"all": rows, "protonated": [r for r in rows if r["protonated"]],
              "whuf_disjoint": [r for r in rows if not r["whuf_overlap"]],
              "whuf_disjoint_protonated": [r for r in rows if r["protonated"] and not r["whuf_overlap"]]}
    emit(out / "np60_catalog_novelty_result.json", dict(status="scored", cases=len(rows), seal_sha256=seal_pin,
         labels_sha256=LABEL_PIN, stock_csv_sha256=STOCK_PIN, whuf_sha256=WHUF_PIN, per_query_sha256=digest(path),
         historical_stock_mrr25=STOCK_MRR, groups={name: summary(group) for name, group in groups.items()},
         scope="Complete candidate availability only. A recovered historical top25 miss is a true structure outside historical stock, without assigning a candidate rank. Compare the independently archived historical NP60 stock rather than the current 0.511 run. WHUF overlap uses either official identity or raw connectivity."))


def build(args):
    import sys

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    assets = {"c39_request_cache.py": (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()}
    slug = SLUG
    if args.stage == "extract":
        assets["formula_blind.py"] = (HERE.parent / "pure_isolates/formula_blind.py").read_bytes()
        inputs = {"queries.parquet": (COHORT / "blind/test.parquet", QUERY_PIN)}
        depend = [f"{OWNER}/{CATALOG}/1", f"{OWNER}/{SOURCE}/1"]
        methods, call = (formulas, scan_catalog, extract), "extract(tmp,out)"
    else:
        slug += "-score"
        inputs = {"labels.parquet": (COHORT / "private/labels.parquet", LABEL_PIN),
                  "historical_stock.csv": (ROOT / "data/references/075-c41-fixed-source-slots-2026-11-28.csv", STOCK_PIN),
                  "whuf_labels.json": (Path("/private/tmp/enveda-whuf-dimer/whuf_labels.json"), WHUF_PIN)}
        depend = [f"{OWNER}/{SLUG}/{args.version}"]
        methods, call = (metric_key, grade), f"grade(tmp,out,{args.seal!r})"
    for name, (path, pin) in inputs.items():
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(f"Frozen local input changed: {name}")
        assets[name] = raw
    constants = "\n".join(f"{k}={globals()[k]!r}" for k in ("SLUG", "SOURCE", "SOURCE_RECEIPT", "CATALOG", "CAT_SEAL",
                         "QUERY_PIN", "LABEL_PIN", "STOCK_PIN", "WHUF_PIN", "STOCK_MRR", "LIMITS"))
    helpers = functions(HERE / "catalog_prior.py", ["checked", "digest", "emit", "hill", "mounted"])
    packs = {k: common["pack"](raw) for k, raw in assets.items()}
    code = "\n".join(map(getsource, methods))
    source = f"""import base64,json,re,subprocess,sys,tempfile,zlib
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{constants}
{helpers}
{code}
with tempfile.TemporaryDirectory(prefix='np60-catalog-novelty-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packs!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
{indent(call, '    ')}
"""
    compile(source, slug, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(source)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                competition_sources=[], kernel_sources=depend, dataset_sources=[common["WHEEL"]])
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--seal")
    args = parser.parse_args()
    if args.stage == "grade" and (not args.seal or not re.fullmatch(r"[0-9a-f]{64}", args.seal)):
        parser.error("Use the exact completed prediction seal")
    build(args)
