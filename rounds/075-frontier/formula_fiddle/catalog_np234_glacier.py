"""Transfer fixed MIST and GLACIER fusion to measured timsTOF collision energies."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_glacier_rank import ARMS as GL_ARMS, INSTRUMENT, ION, RUNNER, SHIFT, WEIGHTS, clean_peaks, cosine, load_model, rankings
from catalog_np234_pool import BLIND, LABELS, SLUG as POOL
from catalog_prior import checked, digest, emit, mounted
from catalog_prior_whuf import OWNER


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-np234-catalog-glacier"
MIST = "enveda-075-np234-catalog-mist"
BUDGET = 40
TRANSFER_ARMS = ("mist", "glacier", "shifted_glacier", "mist_glacier", "mist_shifted_glacier")


def prediction_jobs(model, predictor, jobs):
    import torch

    ready = sorted(job for job in jobs if model.smiles_ok(job[0])[0])
    predicted = {}
    for lo in range(0, len(ready), 128):
        batch = set(ready[lo:lo+128])
        with torch.inference_mode():
            if not predictor.predict(batch, float("inf")):
                raise RuntimeError("GLACIER did not finish a complete CPU batch")
        predicted.update((j, predictor.cache.get(j)) for j in batch)
        predictor.cache.clear()
        predictor.pcache.clear()
        if lo % 1024 == 0:
            print(f"GLACIER attempted {len(predicted)}/{len(ready)} conditions", flush=True)
    return predicted


def predict(tmp, out, query_pin, pool_pin, mist_pin):
    import math
    import time
    import pyarrow.parquet as pq

    started = time.monotonic()
    pool_path = mounted(POOL, "np234_catalog_pool_seal.json")
    pool_seal = checked(pool_path, pool_pin)
    pool = checked(pool_path.with_name("np234_catalog_pool.json"), pool_seal["prediction_sha256"])
    mist_path = mounted(MIST, "np234_catalog_mist_seal.json")
    mist_seal = checked(mist_path, mist_pin)
    mist = checked(mist_path.with_name("np234_catalog_mist_predictions.json"), mist_seal["prediction_sha256"])
    query_path = mounted(BLIND, "np234_transfer_seal.json")
    query_seal = checked(query_path, query_pin)
    query = query_path.with_name("np234_transfer_queries.parquet")
    if (pool_seal["query_seal_sha256"] != query_pin or mist_seal["query_seal_sha256"] != query_pin
            or digest(query) != query_seal["queries_sha256"] or mist_seal["pool_seal_sha256"] != pool_pin
            or mist_seal["pool_sha256"] != pool_seal["prediction_sha256"] or len(pool["queries"]) != 198
            or mist["ranks"].keys() != pool["queries"].keys() or mist["selections"].keys() != pool["queries"].keys()):
        raise ValueError("Frozen NP234 query, candidate and binary-MIST sources disagree")
    wanted = {r["spectrum_id"] for r in mist["selections"].values()}
    data = pq.read_table(query).to_pylist()
    scans = {s["spectrum_id"]:s for s in data if s["spectrum_id"] in wanted}
    if len(scans) != len(wanted) or len(data) != 537:
        raise ValueError("Could not recover the selected acquisitions")

    work = {}
    jobs = set()
    for q, detail in mist["selections"].items():
        row = scans[detail["spectrum_id"]]
        if row["molecule_id"] != q or row["adduct"] != ION or detail["precursor_mz"] != row["precursor_mz"]:
            raise ValueError("MIST and the blinded experimental acquisition differ")
        energy = detail["recorded_single_ev"]
        if energy is None:
            continue
        mass_energy, = row["collision_energy_ev"]
        condition = abs(float(energy))
        if not row["has_recorded_single_ev"] or energy != mass_energy or not math.isfinite(condition):
            raise ValueError("Missing source-confirmed single collision-energy setting")
        if "timstof" not in row["instrument_type"].casefold() or row["instrument_type"] != detail["instrument"]:
            raise ValueError("Instrument family differs from archived timsTOF")
        formula = pool["queries"][q]["catalog"][:1]
        records = pool["formula_structures"][formula[0]] if formula else []
        order = mist["ranks"][q]["mist"]
        if sorted(order) != list(range(len(records))):
            raise ValueError("MIST changed complete candidate pool membership")
        selected = [records[i] for i in order[:BUDGET]]
        for record in selected:
            jobs.update((v["smiles"], ION, INSTRUMENT, condition) for v in record["variants"])
        work[q] = (row, condition, selected)

    if len(work) != mist_seal["recorded_single_ev_cases"] or not jobs:
        raise ValueError("Unexpected recorded-energy subset or no eligible candidate requests")
    gl, predictor, runtime, torch_version = load_model(tmp)
    estimated = prediction_jobs(gl, predictor, jobs)
    decisions = {}
    audit = {}
    for q, baseline in mist["ranks"].items():
        full = baseline["mist"]
        decisions[q] = {a: full for a in TRANSFER_ARMS}
        audit[q] = dict(observed_single_ev=q in work, model_candidates=0, shortlist_size=0, energy_ev=None)
        if q not in work:
            continue
        row, energy, records = work[q]
        audit[q].update(energy_ev=energy, shortlist_size=len(records))
        if not records:
            continue
        scan = dict(precursor_mz=row["precursor_mz"], peaks=list(zip(row["ms2_mzs"],row["ms2_normalized_intensities"],strict=True)))
        simulated = {v["smiles"]:estimated.get((v["smiles"], ION, INSTRUMENT, energy))
                     for c in records for v in c["variants"]}
        ordered = list(range(len(records)))
        scores, diagnostics = rankings(records, scan, simulated, dict(mist=ordered, catalog=ordered))
        audit[q]["model_candidates"] = len(diagnostics["usable_candidates"])
        for arm in TRANSFER_ARMS:
            updated = [full[i] for i in scores[arm]] + full[len(records):]
            if sorted(updated) != sorted(full):
                raise ValueError("Reordering changed the locked shortlist")
            decisions[q][arm] = updated
    payload = emit(out / "np234_catalog_glacier_predictions.json", dict(ranks=decisions, audit=audit))
    emit(out / "np234_catalog_glacier_seal.json", dict(status="sealed", cases=len(decisions), measured_cases=len(work),
         query_seal_sha256=query_pin, pool_seal_sha256=pool_pin, mist_seal_sha256=mist_pin, prediction_sha256=payload,
         runner_sha256=RUNNER, weights_sha256=WEIGHTS, requested_conditions=len(jobs),
         completed_conditions=sum(p is not None for p in estimated.values()), device="cpu", rdkit=runtime, torch=torch_version,
         wall_seconds=time.monotonic()-started,
         protocol="Apply only to the chosen, experimentally recorded single-eV protonated timsTOF scan used by MIST. Encode QTOF per author family map, using measured magnitude. Forward-score the frozen first 40 binary-MIST candidate identities and their variants, keep the tail, compare GLACIER-only and equal RRF offset 10. Shift only GLACIER query fragments by +0.035 Da for the control. Ineligible cases retain the frozen binary ranking."))


def grade(out, seal_pin, pool_pin, label_pin):
    import csv
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    p = mounted(SLUG, "np234_catalog_glacier_seal.json")
    seal = checked(p, seal_pin)
    rank_data = checked(p.with_name("np234_catalog_glacier_predictions.json"), seal["prediction_sha256"])
    p = mounted(POOL, "np234_catalog_pool_seal.json")
    pool_seal = checked(p, pool_pin)
    pool = checked(p.with_name("np234_catalog_pool.json"), pool_seal["prediction_sha256"])
    p = mounted(LABELS, "np234_transfer_label_seal.json")
    labels_seal = checked(p, label_pin)
    labels = checked(p.with_name("np234_transfer_labels.json"), labels_seal["labels_sha256"])
    if (len(labels) != 198 or labels.keys() != rank_data["ranks"].keys() or seal["pool_seal_sha256"] != pool_pin
            or labels_seal["blind_seal_sha256"] != pool_seal["query_seal_sha256"]):
        raise ValueError("Independent NP234 scoring roster differs")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    rows = []
    for q, label in labels.items():
        key = identify(label["smiles"])
        if key != (label["official_identity"][0], tuple(tuple(x) for x in label["official_identity"][1])):
            raise ValueError("Unbound independent reference")
        formula = pool["queries"][q]["catalog"][:1]
        candidates = pool["formula_structures"][formula[0]] if formula else []
        identities = [(r["identity"][0],tuple(tuple(x) for x in r["identity"][1])) for r in candidates]
        row = dict(molecule_id=q, truth_in_pool=key in identities, **rank_data["audit"][q])
        for a in TRANSFER_ARMS:
            order = rank_data["ranks"][q][a]
            if sorted(order) != list(range(len(identities))):
                raise ValueError("Incomplete ranked membership")
            row[a] = next((i for i,k in enumerate(order,1) if identities[k]==key),0)
        row["truth_in_shortlist"] = 0 < row["mist"] <= row["shortlist_size"]
        rows.append(row)
    path = out / "np234_catalog_glacier_rows.csv"
    with path.open("w",newline="") as output:
        writer = csv.DictWriter(output,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    splits = {"all": rows, "source_measured_single_ev": [r for r in rows if r["observed_single_ev"]]}
    def metrics(data):
        return {a:dict(top1=sum(r[a]==1 for r in data),top5=sum(0<r[a]<=5 for r in data),top25=sum(0<r[a]<=25 for r in data),
                       mrr25=sum(1/r[a] for r in data if 0<r[a]<=25)/len(data)) for a in TRANSFER_ARMS}
    report = {s:dict(cases=len(data),full_pool_hits=sum(r["truth_in_pool"] for r in data),
                    short_hits=sum(r["truth_in_shortlist"] for r in data),metrics=metrics(data)) for s,data in splits.items()}
    emit(out / "np234_catalog_glacier_result.json", dict(status="scored", cases=len(rows), seal_sha256=seal_pin,
         pool_seal_sha256=pool_pin, label_seal_sha256=label_pin, per_query_sha256=digest(path), panels=report,
         scope="Measured training-derived natural product spectra held out from WHUF by identity and nonempty scaffold; older models' full individual pretraining exposure not verified."))


def build(args):
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    names = ("SLUG", "BLIND", "POOL", "MIST", "LABELS", "BUDGET", "TRANSFER_ARMS", "ION", "INSTRUMENT", "RUNNER", "WEIGHTS", "SHIFT")
    constants = "\n".join(f"{k}={globals()[k]!r}" for k in names) + f"\nARMS={GL_ARMS!r}"
    files = {}
    deps = [f"{OWNER}/{POOL}/{args.pool_version}"]
    slug = SLUG
    if args.stage == "predict":
        deps.extend([f"{OWNER}/{BLIND}/{args.query_version}",f"{OWNER}/{MIST}/{args.mist_version}"])
        methods = (load_model,clean_peaks,cosine,rankings,prediction_jobs,predict)
        image=run_path(str(HERE.parent/"marlin/build.py"))["IMAGE"]
        data=["ahmedberatozer/casmi26-glacier","ahmedberatozer/casmi26-iceberg"]
        invocation=f"import numpy as np\npredict(tmp,out,{args.query!r},{args.pool!r},{args.pin!r})\n"
    else:
        slug += "-score"
        methods = (grade,)
        deps.extend([f"{OWNER}/{LABELS}/{args.labels_version}",f"{OWNER}/{SLUG}/{args.version}"])
        image,data=common["IMAGE"],[common["WHEEL"]]
        files["c39_request_cache.py"]=(HERE.parent/"virtual_np/c39_request_cache.py").read_bytes()
        invocation=common["METRIC_BOOTSTRAP"]+f"\ngrade(out,{args.pin!r},{args.pool!r},{args.labels!r})\n"
    helpers = "\n".join(map(getsource, (checked, digest, emit, mounted, *methods)))
    packs={k:common["pack"](raw) for k,raw in files.items()}
    source=f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{constants}
{helpers}
with tempfile.TemporaryDirectory(prefix='np234-glacier-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packs!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
{indent(invocation,'    ')}"""
    compile(source,slug,"exec")
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"run.py").write_text(source)
    meta=dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py",language="python",kernel_type="script",
              is_private=True,enable_gpu=False,enable_internet=False,docker_image=image,kernel_sources=deps,dataset_sources=data,competition_sources=[])
    (args.out/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("predict","grade"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--pin",required=True)
    parser.add_argument("--pool",required=True)
    parser.add_argument("--query")
    parser.add_argument("--labels")
    for dependency in ("query","pool","mist","labels"):
        parser.add_argument(f"--{dependency}-version",type=int,default=1)
    parser.add_argument("--version",type=int,default=1)
    args=parser.parse_args()
    pins=(args.pin,args.pool,args.query if args.stage=="predict" else args.labels)
    if any(not pin or len(pin)!=64 for pin in pins):
        parser.error("Use exact completed anonymous and independent score seals")
    build(args)
