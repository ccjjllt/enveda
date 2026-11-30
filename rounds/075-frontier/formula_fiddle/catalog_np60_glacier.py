"""Replay the frozen NP60 COCONUT pool with instrument-conditioned GLACIER spectra."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_glacier_rank import ARMS, ION, RUNNER, SHIFT, WEIGHTS, clean_peaks, cosine, load_model, rankings
from catalog_np234_glacier import prediction_jobs
from catalog_np60_mist import SLUG as MIST, STOCK
from catalog_np60_novelty import COHORT, LABEL_PIN, OWNER, QUERY_PIN, ROOT, SLUG as POOL, metric_key
from catalog_prior import checked, digest, emit, mounted


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-np60-catalog-glacier"
ENERGY = 40.
ACQUISITIONS = {"timsTOF": ("QTOF", 43), "Orbitrap": ("Orbitrap", 4)}
CONDITION_BUDGET = 12_000
STOCK_MRR = 0.43156433843933845


def predict(tmp, out, pool_pin, mist_pin):
    from collections import Counter
    import time
    import pyarrow.parquet as pq

    started = time.monotonic()
    p = mounted(POOL, "np60_catalog_novelty_seal.json")
    pool_seal = checked(p, pool_pin)
    pool = checked(p.with_name("np60_catalog_novelty_pool.json"), pool_seal["pool_sha256"])
    p = mounted(MIST, "np60_catalog_mist_seal.json")
    mist_seal = checked(p, mist_pin)
    mist = checked(p.with_name("np60_catalog_mist_predictions.json"), mist_seal["prediction_sha256"])
    p = tmp / "queries.parquet"
    if (pool_seal["cases"] != 60 or pool_seal["scans"] != 98 or pool_seal["queries_sha256"] != QUERY_PIN
            or mist_seal["eligible"] != 47 or mist_seal["query_sha256"] != QUERY_PIN or digest(p) != QUERY_PIN
            or mist_seal["pool_seal_sha256"] != pool_pin or mist_seal["pool_sha256"] != pool_seal["pool_sha256"]
            or pool["queries"].keys() != mist["ranks"].keys()):
        raise ValueError("Frozen NP60 acquisitions and candidate membership differ")
    columns = ("molecule_id", "spectrum_id", "adduct", "instrument_type", "precursor_mz", "collision_energy_orig_units",
               "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities")
    spectra = pq.read_table(p, columns=list(columns)).to_pylist()
    by_id = {r["spectrum_id"]: r for r in spectra}
    if len(spectra) != 98 or len(by_id) != 98 or len(mist["selections"]) != 47:
        raise ValueError("Unexpected frozen NP60 acquisition count")
    gl, predictor, rdkit, torch = load_model(tmp)
    cases, jobs = {}, set()
    for q, prop in pool["queries"].items():
        formulas = prop["catalog"][:1] if prop else []
        records = pool["formula_structures"][formulas[0]] if formulas else []
        order = mist["ranks"][q]["mist"]
        if sorted(order) != list(range(len(records))) or mist["ranks"][q]["catalog"] != list(range(len(records))):
            raise ValueError("Binary MIST reordered a different universe")
        selected = mist["selections"].get(q)
        if selected is None:
            if records:
                raise ValueError("Unselected polarities should not have a COCONUT pool")
            continue
        spectrum = by_id[selected["spectrum_id"]]
        raw = spectrum["instrument_type"]
        if (q != spectrum["molecule_id"] or selected["adduct"] != ION or spectrum["adduct"] != ION
                or selected["instrument_type"] != raw or selected["precursor_mz"] != spectrum["precursor_mz"]
                or raw not in ACQUISITIONS):
            raise ValueError("No verified GLACIER family or authenticated MIST-selected acquisition")
        token, _ = ACQUISITIONS[raw]
        if gl.instr_token({"instrument": raw}) != token:
            raise ValueError("Verified GLACIER asset uses an unexpected family mapping")
        if spectrum["collision_energy_orig_units"] != "unknown" or spectrum["collision_energy_ev"] != []:
            raise ValueError("Original eV availability changed in the frozen acquisition")
        cases[q] = (spectrum, token, records)
        jobs.update((v["smiles"], ION, token, ENERGY) for r in records for v in r["variants"])
    counts = dict(Counter(s["instrument_type"] for s, _, _ in cases.values()))
    if counts != {k:v[1] for k,v in ACQUISITIONS.items()} or not 0 < len(jobs) <= CONDITION_BUDGET:
        raise ValueError("Fixed complete-pool GLACIER budget or acquisition inventory differs")
    estimated = prediction_jobs(gl, predictor, jobs)
    output, audit = {}, {}
    for q in pool["queries"]:
        if q not in cases:
            output[q] = {a:[] for a in ARMS}
            audit[q] = dict(source_instrument=None, model_instrument=None, inference_eV=None,
                            spectrum_id=None, candidates=0, supported_candidates=0)
            continue
        source, token, records = cases[q]
        scan = dict(precursor_mz=source["precursor_mz"],
                    peaks=list(zip(source["ms2_mzs"], source["ms2_normalized_intensities"], strict=True)))
        values = {v["smiles"]:estimated.get((v["smiles"], ION, token, ENERGY))
                  for r in records for v in r["variants"]}
        if records and scan["peaks"]:
            order, diagnostics = rankings(records, scan, values, mist["ranks"][q])
            usable = len(diagnostics["usable_candidates"])
        else:
            order, usable = {a:mist["ranks"][q]["mist"] for a in ARMS}, 0
        if any(sorted(a) != list(range(len(records))) for a in order.values()):
            raise ValueError("A forward arm changed the complete structure universe")
        output[q] = order
        audit[q] = dict(source_instrument=source["instrument_type"], model_instrument=token, inference_eV=ENERGY,
                        spectrum_id=source["spectrum_id"], candidates=len(records), supported_candidates=usable)
    payload = emit(out / "np60_catalog_glacier_predictions.json", dict(ranks=output, audit=audit))
    emit(out / "np60_catalog_glacier_seal.json", dict(status="sealed", cases=60, applicable_cases=len(cases),
         device="cpu", acquisition_counts=counts, observed_eV_cases=0, fixed_eV=ENERGY,
         query_sha256=QUERY_PIN, pool_seal_sha256=pool_pin, mist_seal_sha256=mist_pin, prediction_sha256=payload,
         runner_sha256=RUNNER, weights_sha256=WEIGHTS, candidate_pairs=sum(r["candidates"] for r in audit.values()),
         attempted_conditions=len(jobs), supported_conditions=len(estimated), successful_conditions=sum(v is not None for v in estimated.values()),
         rdkit=rdkit, torch=torch, wall_seconds=time.monotonic()-started,
         protocol="Complete frozen first-formula pool, using the same lowest-ID protonated spectrum as binary MIST. Verified timsTOF and Orbitrap taxonomy; all eV arrays were empty, so 40 eV is a fixed model input for both families. GLACIER-only score and equal RRF k=10 with MIST; matched control shifts only the GLACIER query fragments by +.035 Da. Denominator includes every frozen case."))


def grade(tmp, out, seal_pin, pool_pin, stock_seal_pin):
    import csv
    import math
    import pyarrow.parquet as pq
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    p = mounted(SLUG, "np60_catalog_glacier_seal.json")
    seal = checked(p, seal_pin)
    pred = checked(p.with_name("np60_catalog_glacier_predictions.json"), seal["prediction_sha256"])
    p = mounted(POOL, "np60_catalog_novelty_seal.json")
    pool_seal = checked(p, pool_pin)
    pool = checked(p.with_name("np60_catalog_novelty_pool.json"), pool_seal["pool_sha256"])
    p = mounted(STOCK, "np60_koushik_seal.json")
    stock_seal = checked(p, stock_seal_pin)
    stock_file = p.with_name("koushik_stock.csv")
    label_file = tmp / "labels.parquet"
    if (stock_seal["queries_sha256"] != QUERY_PIN or pool_seal["queries_sha256"] != QUERY_PIN
            or seal["query_sha256"] != QUERY_PIN or seal["pool_seal_sha256"] != pool_pin
            or digest(stock_file) != stock_seal["hashes"]["koushik_stock.csv"] or digest(label_file) != LABEL_PIN):
        raise ValueError("Actual Koushik stock or exact underlying panel changed")
    with stock_file.open(newline="") as f:
        stock = {r["molecule_id"]:r["smiles"].split(";") for r in csv.DictReader(f)}
    labels = pq.read_table(label_file, columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    if len(labels) != 60 or {r["molecule_id"] for r in labels} != stock.keys() or stock.keys() != pred["ranks"].keys():
        raise ValueError("Scoring identities differ from the frozen NP60 roster")
    RDLogger.DisableLog("rdApp.*")
    identity = identity_function()
    rows = []
    for lab in labels:
        q = lab["molecule_id"]
        truth = identity(lab["truth_smiles"])
        fixed = [identity(s) for s in stock[q]]
        if truth is None or truth[0] != lab["truth_key"] or None in fixed or not 1 <= len(fixed) <= 25 or len(set(fixed)) != len(fixed):
            raise ValueError("Unbound truth or invalid authenticated stock membership")
        proposal = pool["queries"][q]
        formula = proposal["catalog"][:1] if proposal else []
        candidates = [metric_key(r["identity"]) for r in pool["formula_structures"][formula[0]]] if formula else []
        inventory = set(fixed)
        row = dict(molecule_id=q, scaffold=lab["scaffold"], truth_in_pool=truth in candidates,
                   stock=next((i for i,s in enumerate(fixed,1) if s == truth),0),
                   extra_candidates=len(set(candidates)-inventory), **pred["audit"][q])
        for arm in ARMS:
            order = pred["ranks"][q][arm]
            if sorted(order) != list(range(len(candidates))):
                raise ValueError("Standalone ranking changed the complete candidate membership")
            ranked = [candidates[i] for i in order]
            new = [s for s in ranked if s not in inventory][:5]
            merged = fixed[:25-len(new)] + new
            if merged[:20] != fixed[:20] or len(merged) > 25 or len(merged) != len(set(merged)):
                raise ValueError("Protected stock positions or candidate cap changed")
            row[arm] = next((i for i,s in enumerate(ranked,1) if s == truth),0)
            row[arm+"_tail"] = next((i for i,s in enumerate(merged,1) if s == truth),0)
        rows.append(row)
    path = out / "np60_catalog_glacier_rows.csv"
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pairs = ("stock", *ARMS, *(a+"_tail" for a in ARMS))
    capped = [{**r, **{a:r[a] if r[a] <= 25 else 0 for a in pairs}} for r in rows]
    groups = {"all":capped, "protonated":[r for r in capped if r["source_instrument"]],
              **{k:[r for r in capped if r["source_instrument"] == k] for k in ACQUISITIONS}}
    summary_by_group = {g:{a:summary(items,a,"stock") for a in pairs} for g,items in groups.items()}
    if not math.isclose(summary_by_group["all"]["stock"]["mrr25"], STOCK_MRR, rel_tol=0., abs_tol=1e-12):
        raise ValueError("Actual independent Koushik MRR must match the archived control")
    emit(out / "np60_catalog_glacier_result.json", dict(status="scored", cases=60, seal_sha256=seal_pin,
         pool_seal_sha256=pool_pin, stock_seal_sha256=stock_seal_pin, labels_sha256=LABEL_PIN,
         per_query_sha256=digest(path), metrics=summary_by_group,
         available_stock_misses=sorted(r["molecule_id"] for r in rows if r["stock"] == 0 and r["truth_in_pool"]),
         scope="Paired exact identity grading against archived real .511 stock. Standalone orders use fixed membership. Integrated arms hold the first twenty positions and add at most five novel structures. 40 eV is a standardized model condition because no acquisition supplies verified eV."))


def build(args):
    import sys
    sys.path.insert(0,str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    refs = ROOT / "data/references"
    pool = json.loads((refs / "075-np60-catalog-novelty-2026-11-28.json").read_bytes())
    mist = json.loads((refs / "075-np60-catalog-mist-2026-11-28.json").read_bytes())
    stock = json.loads((refs / "075-0511-np60-native-top5-2026-11-28.json").read_bytes())
    if (pool["prediction_status"] != "COMPLETE" or mist["prediction_status"] != "COMPLETE"
            or mist["pool_seal_sha256"] != pool["seal_sha256"] or stock["gpu_status"] != "COMPLETE"
            or stock["status"] != "SCORED" or stock["gpu_seal_sha256"] != mist["stock_seal_sha256"]):
        raise ValueError("Expected three verified Kaggle parent archives")
    deps = [pool["prediction"]]
    name = SLUG
    constants = "\n".join(f"{k}={globals()[k]!r}" for k in ("SLUG","POOL","MIST","STOCK","ION","RUNNER","SHIFT","WEIGHTS",
                           "ARMS","ENERGY","ACQUISITIONS","CONDITION_BUDGET","STOCK_MRR","QUERY_PIN","LABEL_PIN"))
    if args.stage == "predict":
        queries = (COHORT / "blind/test.parquet").read_bytes()
        if sha256(queries).hexdigest() != QUERY_PIN:
            raise ValueError("Anonymous spectra bytes changed")
        deps.append(mist["prediction"])
        files = {"queries.parquet":queries}
        methods = (load_model,clean_peaks,cosine,rankings,prediction_jobs,predict)
        extra = "import numpy as np\n"
        call = f"predict(tmp,out,{pool['seal_sha256']!r},{mist['seal_sha256']!r})\n"
        image = run_path(str(HERE.parent / "marlin/build.py"))["IMAGE"]
        wheel = ["ahmedberatozer/casmi26-glacier", "ahmedberatozer/casmi26-iceberg"]
    else:
        if not args.seal or len(args.seal) != 64:
            raise ValueError("Expected frozen blinded predictions")
        name += "-score"
        labels = (COHORT / "private/labels.parquet").read_bytes()
        if sha256(labels).hexdigest() != LABEL_PIN:
            raise ValueError("Independent labels bytes changed")
        files = {"labels.parquet":labels, "c39_request_cache.py":(HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()}
        deps.extend([f"{OWNER}/{SLUG}/{args.version}",stock["gpu_notebook"]])
        methods = (metric_key,grade)
        extra = "from collections import defaultdict\n" + functions(HERE.parent / "source_rank_fusion/npx_head_protection.py", ["summary"])
        call = common["METRIC_BOOTSTRAP"] + f"\ngrade(tmp,out,{args.seal!r},{pool['seal_sha256']!r},{stock['gpu_seal_sha256']!r})\n"
        image, wheel = common["IMAGE"], [common["WHEEL"]]
    helpers = "\n".join(map(getsource,(checked,digest,emit,mounted,*methods)))
    packs = {k:common["pack"](v) for k,v in files.items()}
    source = f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{constants}
{extra}
{helpers}
with tempfile.TemporaryDirectory(prefix='np60-glacier-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packs!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(data)
    sys.path.insert(0,directory)
{indent(call,'    ')}"""
    compile(source,name,"exec")
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out / "run.py").write_text(source)
    meta = dict(id=f"{OWNER}/{name}",title=name,code_file="run.py",language="python",kernel_type="script",is_private=True,
                enable_gpu=False,enable_internet=False,docker_image=image,dataset_sources=wheel,kernel_sources=deps,competition_sources=[])
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict","grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--seal")
    build(parser.parse_args())
