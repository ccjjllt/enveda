"""Compare sealed 40 eV GLACIER with inferred-energy metadata on the same NP60 spectra."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
import math
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_glacier_rank import ARMS, ION, RUNNER, SHIFT, WEIGHTS, clean_peaks, cosine, load_model, rankings
from catalog_np234_glacier import prediction_jobs
from catalog_np60_glacier import ACQUISITIONS, CONDITION_BUDGET, ENERGY, SLUG as FIXED
from catalog_np60_mist import SLUG as MIST, STOCK
from catalog_np60_novelty import COHORT, LABEL_PIN, OWNER, QUERY_PIN, ROOT, SLUG as POOL, metric_key
from catalog_prior import checked, digest, emit, mounted


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-np60-glacier-energy"
SOURCE_PIN = "7875ab687d724bb8afe9719bcfe3099f88ba55ea23cde49be77b201b7d905396"
MYCO = "timsTOF"
STEM = "np60_glacier_energy"
SCORE_BASELINES = {
    "stock": "stock", "fixed": "fixed", "fixed_shifted": "fixed",
    "inferred": "fixed", "inferred_shifted": "fixed_shifted",
    "fixed_tail": "stock", "inferred_tail": "fixed_tail",
}
PROTOCOL = (
    "Use the same frozen 60 acquisitions-by-identity, the same selected protonated scans and "
    "every structure and variant in the same first-formula pool. Compare the sealed 40 eV "
    "orders with orders that feed the raw, unitless MycoMSBase export values to the model's "
    "eV input on the 43 matched timsTOF spectra. The values may summarize an energy ramp. "
    "They are inferred conditions, and the observed eV count remains zero. Run only conditions "
    "that differ from 40, with the same actual fragments and +0.035 Da controls. Carry the "
    "fixed orders through for all other cases. The tail comparison holds the stock first "
    "20 positions and fills at most five positions with novel official identities. "
    "Evaluate all 60 identities and the 43-identity source subset with separately mounted labels."
)


def sealed(slug, stem, pin, payload, field):
    path = mounted(slug, stem + "_seal.json")
    seal = checked(path, pin)
    if seal["status"] != "sealed":
        raise ValueError(f"Missing successful seal for {slug}")
    return seal, checked(path.with_name(stem + payload), seal[field])


def fixed_inputs(pins):
    frozen, fixed = sealed(FIXED, "np60_catalog_glacier", pins["fixed"], "_predictions.json", "prediction_sha256")
    pool_seal, pool = sealed(POOL, "np60_catalog_novelty", pins["pool"], "_pool.json", "pool_sha256")
    if (frozen["query_sha256"] != QUERY_PIN or pool_seal["queries_sha256"] != QUERY_PIN
            or frozen["pool_seal_sha256"] != pins["pool"] or frozen["mist_seal_sha256"] != pins["mist"]
            or frozen["runner_sha256"] != RUNNER or frozen["weights_sha256"] != WEIGHTS
            or frozen["fixed_eV"] != ENERGY or frozen["observed_eV_cases"] != 0
            or frozen["acquisition_counts"] != {key: value[1] for key, value in ACQUISITIONS.items()}
            or len(pool["queries"]) != 60 or pool["queries"].keys() != fixed["ranks"].keys()
            or fixed["audit"].keys() != fixed["ranks"].keys()):
        raise ValueError("Fixed GLACIER parent or formula universe disagrees with the planned comparison")
    return pool_seal, pool, fixed


def formula_records(pool, query):
    proposal = pool["queries"][query]
    return pool["formula_structures"][proposal["catalog"][0]] if proposal and proposal["catalog"] else []


def source_values(tmp, pins):
    bundle = checked(tmp / "conditions.json", pins["conditions"])
    values = bundle["raw_values"]
    if (bundle["query_sha256"] != QUERY_PIN or bundle["source_sha256"] != SOURCE_PIN
            or len(values) != ACQUISITIONS[MYCO][1]
            or not all(math.isfinite(float(v)) and 30 <= float(v) <= 46.2 for v in values.values())):
        raise ValueError("Anonymous unitless conditions disagree with the source audit")
    return values


def predict(tmp, out, pins):
    import time
    import pyarrow.parquet as pq

    start = time.monotonic()
    pool_seal, pool, fixed = fixed_inputs(pins)
    mist_seal, mist = sealed(MIST, "np60_catalog_mist", pins["mist"], "_predictions.json", "prediction_sha256")
    values = source_values(tmp, pins)
    queries = tmp / "queries.parquet"
    if (digest(queries) != QUERY_PIN or mist_seal["pool_seal_sha256"] != pins["pool"]
            or mist_seal["pool_sha256"] != pool_seal["pool_sha256"] or mist_seal["query_sha256"] != QUERY_PIN
            or mist["ranks"].keys() != pool["queries"].keys()):
        raise ValueError("Unexpected query or MIST snapshot")
    columns = ["molecule_id", "spectrum_id", "adduct", "instrument_type", "precursor_mz",
               "collision_energy_orig", "collision_energy_orig_units", "collision_energy_ev",
               "ms2_mzs", "ms2_normalized_intensities"]
    queries = pq.read_table(queries, columns=columns).to_pylist()
    by_id = {r["spectrum_id"]: r for r in queries}
    audits = {q: audit for q, audit in fixed["audit"].items() if audit["source_instrument"] == MYCO}
    if len(queries) != 98 or len(by_id) != 98 or {r["spectrum_id"] for r in audits.values()} != values.keys():
        raise ValueError("Audited conditions must cover exactly the selected Myco timsTOF spectra")

    model_instrument = ACQUISITIONS[MYCO][0]
    work, jobs = {}, set()
    for query, audit in audits.items():
        scan = by_id[audit["spectrum_id"]]
        raw = values[scan["spectrum_id"]]
        condition = float(raw)
        if (scan["molecule_id"] != query or scan["adduct"] != ION or scan["instrument_type"] != MYCO
                or audit["model_instrument"] != model_instrument or audit["inference_eV"] != ENERGY
                or mist["selections"][query]["spectrum_id"] != scan["spectrum_id"]
                or scan["collision_energy_orig"] != raw or scan["collision_energy_orig_units"] != "unknown"
                or scan["collision_energy_ev"]):
            raise ValueError("The audited raw condition did not match the frozen source spectrum")
        if condition != ENERGY:
            records = formula_records(pool, query)
            work[query] = (scan, condition, records)
            jobs.update((v["smiles"], ION, model_instrument, condition) for r in records for v in r["variants"])
    if not 0 < len(jobs) <= CONDITION_BUDGET:
        raise ValueError("Unexpected inferred-energy inference budget")
    gl, predictor, rdkit, torch = load_model(tmp)
    if gl.instr_token({"instrument": MYCO}) != model_instrument:
        raise ValueError("The archived GLACIER instrument mapping changed")
    estimated = prediction_jobs(gl, predictor, jobs)

    changes = {}
    for query, (scan, condition, records) in work.items():
        peaks = list(zip(scan["ms2_mzs"], scan["ms2_normalized_intensities"], strict=True))
        predicted = {v["smiles"]: estimated.get((v["smiles"], ION, model_instrument, condition))
                     for r in records for v in r["variants"]}
        orders = fixed["ranks"][query]
        supported = 0
        if records and peaks:
            spectrum = dict(precursor_mz=scan["precursor_mz"], peaks=peaks)
            orders, diagnostics = rankings(records, spectrum, predicted, mist["ranks"][query])
            supported = len(diagnostics["usable_candidates"])
        if any(sorted(orders[arm]) != list(range(len(records))) for arm in ("glacier", "shifted_glacier")):
            raise ValueError("An energy arm changed the candidate membership")
        changes[query] = dict(spectrum_id=scan["spectrum_id"], model_condition=condition, support=supported,
                              actual=orders["glacier"], shifted=orders["shifted_glacier"])

    pin = emit(out / f"{STEM}_predictions.json", changes)
    emit(out / f"{STEM}_seal.json", dict(status="sealed", cases=60, metadata_cases=len(audits),
         changed_model_conditions=len(changes), observed_eV_cases=0, units_status="inferred",
         input_sha256=pins, query_sha256=QUERY_PIN, condition_source_sha256=SOURCE_PIN,
         prediction_sha256=pin, device="cpu", runner_sha256=RUNNER, weights_sha256=WEIGHTS,
         attempted_conditions=len(jobs), supported_conditions=len(estimated),
         successful_conditions=sum(v is not None for v in estimated.values()),
         rdkit=rdkit, torch=torch, wall_seconds=time.monotonic()-start, protocol=PROTOCOL))


def grade(tmp, out, pins, comparison_pin, expected):
    import csv
    import pyarrow.parquet as pq
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    _, pool, fixed = fixed_inputs(pins)
    seal, changed = sealed(SLUG, STEM, comparison_pin, "_predictions.json", "prediction_sha256")
    values = source_values(tmp, pins)
    audited = {q: audit["spectrum_id"] for q, audit in fixed["audit"].items() if audit["source_instrument"] == MYCO}
    expected_changes = {q for q, scan in audited.items() if float(values[scan]) != ENERGY}
    if (seal["input_sha256"] != pins or seal["protocol"] != PROTOCOL or seal["observed_eV_cases"] != 0
            or seal["metadata_cases"] != len(audited) or seal["changed_model_conditions"] != len(changed)
            or set(audited.values()) != values.keys() or changed.keys() != expected_changes):
        raise ValueError("The independently scored inferred condition differs from the frozen panel")

    p = mounted(STOCK, "np60_koushik_seal.json")
    stock_seal = checked(p, pins["stock"])
    stock_file = p.with_name("koushik_stock.csv")
    labels = tmp / "labels.parquet"
    if (stock_seal["queries_sha256"] != QUERY_PIN or digest(stock_file) != stock_seal["hashes"][stock_file.name]
            or digest(labels) != LABEL_PIN):
        raise ValueError("Independent labels or stock list changed")
    with stock_file.open(newline="") as stream:
        stock = {r["molecule_id"]: r["smiles"].split(";") for r in csv.DictReader(stream)}
    labels = pq.read_table(labels, columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    if (len(labels) != 60 or {r["molecule_id"] for r in labels} != stock.keys()
            or stock.keys() != fixed["ranks"].keys()):
        raise ValueError("Expected 60 matching stock and label identities")

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    rows = []
    for label in labels:
        query = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        stock_order = [identify(smiles) for smiles in stock[query]]
        stock_set = set(stock_order)
        if (truth is None or truth[0] != label["truth_key"] or None in stock_set or len(stock_set) != len(stock_order)
                or not 1 <= len(stock_order) <= 25):
            raise ValueError("Unexpected official identity during isolated scoring")
        candidates = [metric_key(r["identity"]) for r in formula_records(pool, query)]
        fixed_orders = fixed["ranks"][query]
        orders = dict(fixed=fixed_orders["glacier"], fixed_shifted=fixed_orders["shifted_glacier"])
        update = changed.get(query)
        if update and (update["spectrum_id"] != audited[query]
                       or update["model_condition"] != float(values[audited[query]])):
            raise ValueError("The alternate GLACIER condition does not bind to the chosen spectrum")
        orders["inferred"] = update["actual"] if update else orders["fixed"]
        orders["inferred_shifted"] = update["shifted"] if update else orders["fixed_shifted"]
        row = dict(molecule_id=query, scaffold=label["scaffold"], eligible=query in audited,
                   inference_condition=update["model_condition"] if update else fixed["audit"][query]["inference_eV"],
                   stock=next((i for i, candidate in enumerate(stock_order, 1) if candidate == truth), 0))
        for arm, order in orders.items():
            if sorted(order) != list(range(len(candidates))):
                raise ValueError("A ranked slate changed the complete pool")
            ranked = [candidates[i] for i in order]
            row[arm] = next((i for i, candidate in enumerate(ranked, 1) if candidate == truth), 0)
            if arm in ("fixed", "inferred"):
                novel = [candidate for candidate in ranked if candidate not in stock_set][:5]
                tail = stock_order[:25-len(novel)] + novel
                if tail[:20] != stock_order[:20] or len(set(tail)) != len(tail):
                    raise ValueError("Tail changed the protective first twenty or repeated an identity")
                row[arm + "_tail"] = next((i for i, candidate in enumerate(tail, 1) if candidate == truth), 0)
        rows.append(row)

    path = out / f"{STEM}_rows.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    capped = [dict(row, **{arm: row[arm] if row[arm] <= 25 else 0 for arm in SCORE_BASELINES}) for row in rows]
    groups = {"all": capped, "timsTOF": [r for r in capped if r["eligible"]]}
    metrics = {group: {arm: summary(items, arm, base) for arm, base in SCORE_BASELINES.items()}
               for group, items in groups.items()}
    if any(not math.isclose(metrics[group][arm]["mrr25"], reference, abs_tol=1e-12, rel_tol=0.0)
           for group, baseline in expected.items() for arm, reference in baseline.items()):
        raise ValueError("Frozen 40 eV scores differ from the independently previously scored control")
    emit(out / f"{STEM}_result.json", dict(status="scored", prediction_seal_sha256=comparison_pin, input_sha256=pins,
         labels_sha256=LABEL_PIN, per_query_sha256=digest(path), metrics=metrics,
         actual_minus_shifted={group: {arm: results[arm]["mrr25"] - results[arm + "_shifted"]["mrr25"]
                                      for arm in ("fixed", "inferred")} for group, results in metrics.items()},
         protocol=PROTOCOL))


def build(args):
    import sys
    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    refs = ROOT / "data/references"

    def receipt(name):
        return json.loads((refs / f"075-{name}-2026-11-28.json").read_bytes())

    pool, mist, fixed, stock = map(receipt, (
        "np60-catalog-novelty", "np60-catalog-mist", "np60-catalog-glacier", "0511-np60-native-top5"))
    if (fixed["status"] != "SCORED" or fixed["prediction_status"] != "COMPLETE"
            or fixed["scorer_status"] != "COMPLETE" or fixed["result"]["seal_sha256"] != fixed["seal_sha256"]
            or fixed["pool_seal_sha256"] != pool["seal_sha256"] or fixed["mist_seal_sha256"] != mist["seal_sha256"]
            or fixed["stock_seal_sha256"] != stock["gpu_seal_sha256"] or fixed["result"]["labels_sha256"] != LABEL_PIN):
        raise ValueError("Need the fixed 40 eV predictions and their independent score")
    source = checked(refs / "075-np60-collision-energy-source-2026-11-28.json", SOURCE_PIN)
    rows = source["selected_mycomsbase_spectra"]
    values = {row["spectrum_id"]: row["raw_collision_energy"] for row in rows}
    if (source["queries_sha256"] != QUERY_PIN or source["observed_eV_cases"] != 0
            or source["mycomsbase_details"]["unit_status"] != "inferred"
            or len(rows) != len(values) or len(values) != 43 or any(row["raw_unit"] is not None for row in rows)):
        raise ValueError("The source report must authenticate exactly 43 unitless metadata values")
    # Source accessions and structure-resolving metadata stay out of both notebook packages.
    conditions = json.dumps(dict(query_sha256=QUERY_PIN, source_sha256=SOURCE_PIN, raw_values=values),
                            sort_keys=True, separators=(",", ":")).encode()
    files = {"conditions.json": conditions}
    pins = dict(fixed=fixed["seal_sha256"], pool=pool["seal_sha256"], mist=mist["seal_sha256"],
                stock=stock["gpu_seal_sha256"], conditions=sha256(conditions).hexdigest())
    deps = [fixed["prediction"], pool["prediction"]]
    name = SLUG
    extra = "import numpy as np\n"
    shared = (checked, digest, emit, mounted, sealed, fixed_inputs, formula_records, source_values)
    if args.stage == "predict":
        query_file = COHORT / "blind/test.parquet"
        if digest(query_file) != QUERY_PIN:
            raise ValueError("Anonymous query bytes differ")
        files["queries.parquet"] = query_file.read_bytes()
        deps.append(mist["prediction"])
        methods = (load_model, clean_peaks, cosine, rankings, prediction_jobs, predict)
        call = f"predict(tmp, out, {pins!r})"
        image = run_path(str(HERE.parent / "marlin/build.py"))["IMAGE"]
        wheel = ["ahmedberatozer/casmi26-glacier", "ahmedberatozer/casmi26-iceberg"]
    else:
        if not args.seal or len(args.seal) != 64 or any(c not in "0123456789abcdef" for c in args.seal):
            raise ValueError("Expected exact sealed prediction SHA-256")
        labels = COHORT / "private/labels.parquet"
        if digest(labels) != LABEL_PIN:
            raise ValueError("Independent label bytes differ")
        files["labels.parquet"] = labels.read_bytes()
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        deps.extend([f"{OWNER}/{SLUG}/{args.version}", stock["gpu_notebook"]])
        name += "-score"
        methods = (metric_key, grade)
        extra += "from collections import defaultdict\n" + functions(
            HERE.parent / "source_rank_fusion/npx_head_protection.py", ["summary"])
        arms = dict(stock="stock", fixed="glacier", fixed_shifted="shifted_glacier", fixed_tail="glacier_tail")
        expected = {group: {a: fixed["result"]["metrics"][group][original]["mrr25"] for a, original in arms.items()}
                    for group in ("all", "timsTOF")}
        call = common["METRIC_BOOTSTRAP"] + f"\ngrade(tmp, out, {pins!r}, {args.seal!r}, {expected!r})"
        image, wheel = common["IMAGE"], [common["WHEEL"]]
    constants = "\n".join(f"{key}={globals()[key]!r}" for key in (
        "SLUG", "STEM", "FIXED", "POOL", "MIST", "STOCK", "SOURCE_PIN", "QUERY_PIN", "LABEL_PIN", "RUNNER",
        "WEIGHTS", "SHIFT", "ACQUISITIONS", "MYCO", "ARMS", "ION", "ENERGY", "CONDITION_BUDGET",
        "SCORE_BASELINES", "PROTOCOL"))
    helpers = "\n".join(map(getsource, (*shared, *methods)))
    packed = {key: common["pack"](value) for key, value in files.items()}
    entry = f"""import base64,json,math,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{constants}
{extra}
{helpers}
with tempfile.TemporaryDirectory(prefix='np60-glacier-energy-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packed!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=pin:
            raise ValueError(name)
        (tmp/name).write_bytes(data)
    sys.path.insert(0,directory)
{indent(call, '    ')}
"""
    compile(entry, name, "exec")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.py").write_text(entry)
    metadata = dict(id=f"{OWNER}/{name}", title=name, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=image,
                    dataset_sources=wheel, kernel_sources=deps, competition_sources=[])
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--seal")
    build(parser.parse_args())
