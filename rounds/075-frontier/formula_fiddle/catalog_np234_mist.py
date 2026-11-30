"""Compare MIST rankers on the same complete NP234 COCONUT candidate pools."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_mist_rank import install_mist_runtime, load_encoder
from catalog_mist_soft_rank import rank_bits, variant_bits
from catalog_np234_pool import BLIND, LABELS, SLUG as POOL
from catalog_prior_whuf import OWNER, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-np234-catalog-mist"
QUERY_PIN = "f8f482ae5fca26e791d2f0a1746228b2f36d4098f61b8fc3274fe78bc5821886"
QUERY_DATA_PIN = "5139dfda2a7c811f2977d13ddc91e9bbe44283c1e1bcb20e43320fdbe825ee8b"
CASES, SCANS, OBSERVED_CASES = 198, 537, 132
ARMS = ("catalog", "mist", "soft", "shifted_mist", "shifted_soft")
COLS = ("molecule_id", "spectrum_id", "adduct", "instrument_type", "precursor_mz", "collision_energy_ev",
        "has_recorded_single_ev", "ms2_mzs", "ms2_normalized_intensities")


def open_pool(pin):
    path = mounted(POOL, "np234_catalog_pool_seal.json")
    seal = checked(path, pin)
    if (seal["status"] != "sealed" or seal["query_seal_sha256"] != QUERY_PIN or seal["query_sha256"] != QUERY_DATA_PIN
            or seal["cases"] != CASES or seal["scans"] != SCANS):
        raise ValueError("Candidate pool does not belong to the frozen NP234 panel")
    return seal, checked(path.with_name("np234_catalog_pool.json"), seal["prediction_sha256"])


def read_scans():
    import math
    from collections import defaultdict
    import pyarrow.parquet as pq

    path = mounted(BLIND, "np234_transfer_seal.json")
    seal = checked(path, QUERY_PIN)
    data = path.with_name("np234_transfer_queries.parquet")
    if seal["status"] != "sealed" or seal["queries_sha256"] != QUERY_DATA_PIN or digest(data) != QUERY_DATA_PIN:
        raise ValueError("Anonymous spectra changed")
    rows = pq.read_table(data, columns=list(COLS)).to_pylist()
    grouped = defaultdict(list)
    for row in rows:
        if (row["instrument_type"] != "timsTOF" or row["adduct"] != "[M+H]+"
                or not 1.007276466621 < row["precursor_mz"] < float("inf")):
            raise ValueError("Outside frozen positive timsTOF cohort")
        if row["has_recorded_single_ev"] and (len(row["collision_energy_ev"]) != 1
                                             or not math.isfinite(row["collision_energy_ev"][0])):
            raise ValueError("Recorded-single-eV flag disagrees with archived energy")
        grouped[row["molecule_id"]].append(row)
    if len(grouped) != CASES or len(rows) != SCANS or len({r["spectrum_id"] for r in rows}) != SCANS:
        raise ValueError("Anonymous spectra do not match the published roster")
    return grouped


def choose(scans):
    observed = [r for r in scans if r["has_recorded_single_ev"]]
    if observed:
        return min(observed, key=lambda r: (abs(abs(r["collision_energy_ev"][0]) - 40), r["spectrum_id"]))
    return min(scans, key=lambda r: r["spectrum_id"])


def predict(tmp, out, pool_pin, sha_model, sha_runtime):
    import numpy as np
    from mist_features import fingerprint

    seal, pool = open_pool(pool_pin)
    scans = read_scans()
    if scans.keys() != pool["queries"].keys():
        raise ValueError("Spectra and candidate pools have different IDs")
    staged, model, encoder = load_encoder(tmp)
    if model != sha_model or digest(staged) != sha_runtime:
        raise ValueError("MIST checkpoint or model runtime differs from sealed WHUF replay")
    scratch = tmp / "subformulas"
    scratch.mkdir()
    ranks, selections, diagnostics = {}, {}, {}
    variant_cache = {}
    for index, q in enumerate(sorted(scans), 1):
        row = choose(scans[q])
        actual_ev = row["collision_energy_ev"][0] if row["has_recorded_single_ev"] else None
        selections[q] = dict(spectrum_id=row["spectrum_id"], recorded_single_ev=actual_ev,
                             instrument=row["instrument_type"], precursor_mz=row["precursor_mz"], adduct=row["adduct"])
        peaks = list(zip(row["ms2_mzs"], row["ms2_normalized_intensities"], strict=True))
        catalog = pool["queries"][q]["catalog"]
        formula = catalog[0] if catalog else None
        if formula not in variant_cache:
            variant_cache[formula] = variant_bits(pool["formula_structures"].get(formula, []))
        groups = variant_cache[formula]
        slate = list(range(len(groups)))
        ranks[q] = {arm: slate for arm in ARMS}
        diagnostics[q] = dict(formula=formula, candidates=len(groups))
        for shift, binary, continuous, detail in ((0.0, "mist", "soft", "measured"),
                                                 (.035, "shifted_mist", "shifted_soft", "shifted")):
            if not groups:
                diagnostics[q][detail] = {"status": "empty_pool"}
                continue
            scan = dict(query_id=row["spectrum_id"] + ("_shifted" if shift else ""), instrument="unknown",
                        ion_type=row["adduct"], peaks=[[m + shift, i] for m, i in peaks], precursor_mz=row["precursor_mz"])
            p, audit = fingerprint(scan, formula, encoder, scratch)
            diagnostics[q][detail] = audit
            if p is None:
                continue
            if p.shape != (4096,) or not np.isfinite(p).all() or not 0 <= p.min() <= p.max() <= 1:
                raise ValueError("Invalid MIST probability vector")
            ranks[q][binary] = rank_bits(groups, (p >= .187).astype(np.int32))
            ranks[q][continuous] = rank_bits(groups, p.astype(np.float64))
        if any(sorted(r) != slate for r in ranks[q].values()):
            raise ValueError("Ranking changed membership of the frozen candidate roster")
        if index % 25 == 0:
            print(f"Ranked {index}/{CASES} anonymous candidate pools", flush=True)
    observed = sum(r["recorded_single_ev"] is not None for r in selections.values())
    if observed != OBSERVED_CASES:
        raise ValueError("Recorded-single-eV subgroup differs from the frozen archive")
    pin = emit(out / "np234_catalog_mist_predictions.json", dict(ranks=ranks, selections=selections, diagnostics=diagnostics))
    emit(out / "np234_catalog_mist_seal.json", dict(status="sealed", cases=CASES, scans=SCANS, recorded_single_ev_cases=observed,
         query_seal_sha256=QUERY_PIN, query_sha256=QUERY_DATA_PIN, pool_seal_sha256=pool_pin, pool_sha256=seal["prediction_sha256"],
         prediction_sha256=pin, model_sha256=model, model_runtime_sha256=sha_runtime,
         protocol="One protonated spectrum per case: observed single collision energy closest in magnitude to 40 eV, then spectrum ID, otherwise lowest spectrum ID. Preserve signed source eV and timsTOF metadata. MIST receives unknown instrument. Rank every top-formula COCONUT identity using max over archived variants and Morgan r2/4096. Compare original order, binary threshold .187 and continuous Tanimoto. Add .035 Da to all fragment m/z values for the two paired perturbation arms."))


def metrics(rows):
    base = sum(1 / r["catalog"] for r in rows if 0 < r["catalog"] <= 25) / len(rows)
    scores = {}
    for arm in ARMS:
        ranks = [r[arm] for r in rows]
        mrr = sum(1 / r for r in ranks if 0 < r <= 25) / len(rows)
        scores[arm] = dict(top1=sum(r == 1 for r in ranks), top5=sum(0 < r <= 5 for r in ranks),
                           top25=sum(0 < r <= 25 for r in ranks), mrr25=mrr, delta_mrr25_vs_catalog=mrr-base)
    return dict(cases=len(rows), covered=sum(r["truth_in_pool"] for r in rows), arms=scores)


def grade(out, rank_pin, pool_pin, label_pin):
    import csv
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    p = mounted(SLUG, "np234_catalog_mist_seal.json")
    seal = checked(p, rank_pin)
    data = checked(p.with_name("np234_catalog_mist_predictions.json"), seal["prediction_sha256"])
    base, pool = open_pool(pool_pin)
    p = mounted(LABELS, "np234_transfer_label_seal.json")
    provenance = checked(p, label_pin)
    labels = checked(p.with_name("np234_transfer_labels.json"), provenance["labels_sha256"])
    if (seal["status"] != "sealed" or seal["cases"] != CASES or seal["scans"] != SCANS
            or provenance["status"] != "sealed" or provenance["blind_seal_sha256"] != QUERY_PIN
            or provenance["queries_sha256"] != QUERY_DATA_PIN or seal["query_sha256"] != QUERY_DATA_PIN
            or seal["pool_seal_sha256"] != pool_pin or seal["pool_sha256"] != base["prediction_sha256"]
            or len(labels) != CASES or any(r.keys() != labels.keys() for r in (data["ranks"], data["selections"], pool["queries"]))):
        raise ValueError("Ranking, full candidates and independent labels do not bind")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    rows = []
    for q, label in sorted(labels.items()):
        truth = identify(label["smiles"])
        expected = label["official_identity"]
        if truth != (expected[0], tuple(tuple(pair) for pair in expected[1])):
            raise ValueError("Truth identity differs from the independent label replay")
        catalog = pool["queries"][q]["catalog"]
        records = pool["formula_structures"].get(catalog[0], []) if catalog else []
        keys = [(r["identity"][0], tuple(tuple(pair) for pair in r["identity"][1])) for r in records]
        if len(set(keys)) != len(keys):
            raise ValueError("Repeated official identity in frozen top-formula candidates")
        selection = data["selections"][q]
        row = dict(molecule_id=q, spectrum_id=selection["spectrum_id"], recorded_single_ev=selection["recorded_single_ev"],
                   candidates=len(keys), truth_in_pool=truth in keys)
        i = keys.index(truth) if truth in keys else None
        for arm in ARMS:
            order = data["ranks"][q][arm]
            if sorted(order) != list(range(len(keys))):
                raise ValueError("Output arm omitted or introduced an official identity")
            row[arm] = order.index(i) + 1 if i is not None else 0
        rows.append(row)
    observed = [row for row in rows if row["recorded_single_ev"] is not None]
    if len(observed) != OBSERVED_CASES or seal["recorded_single_ev_cases"] != len(observed):
        raise ValueError("Unexpected measured-eV subgroup")
    table = out / "np234_catalog_mist_rows.csv"
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    emit(out / "np234_catalog_mist_result.json", dict(status="scored", cases=CASES, rank_seal_sha256=rank_pin,
         pool_seal_sha256=pool_pin, label_seal_sha256=label_pin, per_query_sha256=digest(table),
         metrics=dict(all=metrics(rows), recorded_single_ev=metrics(observed)),
         scope="Training-derived NP234 natural-product development spectra after WHUF identity and scaffold exclusions. Model training exposure is unresolved. Full exact ranks are within frozen first-formula candidate pools. Zero rank denotes an absent official identity."))


def build(args):
    import sys

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    setup = run_path(str(HERE.parent / "marlin/build.py"))
    target = SLUG
    deps = [f"{OWNER}/{POOL}/{args.pool_version}"]
    files = {}
    names = ("SLUG", "BLIND", "LABELS", "POOL", "QUERY_PIN", "QUERY_DATA_PIN", "CASES", "SCANS", "OBSERVED_CASES", "ARMS", "COLS")
    defs = "\n".join(f"{k}={globals()[k]!r}" for k in names)
    shared = ("import json\nfrom hashlib import sha256\nfrom pathlib import Path\n" + defs + "\n"
              + functions(HERE / "catalog_prior.py", ["checked", "mounted", "digest", "emit"]) + getsource(open_pool))
    if args.stage == "predict":
        deps.extend([f"{OWNER}/{BLIND}/1", setup["STAGE"], setup["PREP"] + "/3"])
        image, wheels = setup["IMAGE"], ["kvswim/frigidckpts-casmi26/1"]
        hard = json.loads((ROOT / "data/references/075-whuf-catalog-mist-rank-2026-11-28.json").read_bytes())
        model, runtime = (hard["seal"][name] for name in ("model_sha256", "runtime_sha256"))
        subset = run_path(str(HERE.parent / "pure_isolates/build_positive.py"))["code_subset"]
        files["marlin_runtime.py"] = subset(HERE.parent / "marlin/pilot.py",
                {"STAGE", "VERSION", "MIST_SHA", "locate", "verify", "digest", "runtime"})
        fingerprint = functions(HERE.parent / "whuf_pilot/run_t4.py", ["fingerprint"])
        substitutions = (("if scan['instrument']!='qTof' or utils.instrument_to_type['Q-ToF (LCMS)']!='qtof':",
                          "if scan['instrument']!='unknown':"),
                         ("instrument='Q-ToF (LCMS)'", "instrument='unknown'"),
                         ("return fp,dict(", "return probability.reshape(-1),dict("))
        for old, new in substitutions:
            if fingerprint.count(old) != 1:
                raise ValueError("Original MIST fingerprint entrypoint changed")
            fingerprint = fingerprint.replace(old, new)
        files["mist_features.py"] = ("from math import prod\nimport json,re\nimport numpy as np\n" + fingerprint).encode()
        methods = "\n".join(map(getsource, (load_encoder, rank_bits, variant_bits, read_scans, choose, predict)))
        files["predict.py"] = (shared + "\n" + methods + f"\npredict(Path(__file__).parent,Path('/kaggle/working'),"
                               f"{args.pool!r},{model!r},{runtime!r})\n").encode()
        run = getsource(install_mist_runtime) + "\ninstall_mist_runtime(inputs,tmp,'predict.py')\n"
    else:
        if not args.labels or len(args.labels) != 64 or not args.rank or len(args.rank) != 64:
            raise ValueError("Pin independent labels and completed ranks")
        target += "-score"
        deps.extend([f"{OWNER}/{SLUG}/{args.rank_version}", f"{OWNER}/{LABELS}/{args.label_version}"])
        image, wheels = common["IMAGE"], [common["WHEEL"]]
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        files["grade.py"] = (shared + "\n" + getsource(metrics) + "\n" + getsource(grade)).encode()
        run = common["METRIC_BOOTSTRAP"] + f"\nfrom grade import grade\ngrade(out,{args.rank!r},{args.pool!r},{args.labels!r})\n"
    packs = {k: common["pack"](data) for k, data in files.items()}
    source = f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='np234-catalog-mist-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packs!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(data)
    sys.path.insert(0,directory)
{indent(run, '    ')}"""
    compile(source, target, "exec")
    for name, blob in files.items():
        compile(blob, name, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(source)
    meta = dict(id=f"{OWNER}/{target}", title=target, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=image, competition_sources=[],
                kernel_sources=deps, dataset_sources=wheels)
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--pool-version", type=int, required=True)
    parser.add_argument("--rank")
    parser.add_argument("--rank-version", type=int)
    parser.add_argument("--labels")
    parser.add_argument("--label-version", type=int)
    args = parser.parse_args()
    if len(args.pool) != 64:
        parser.error("Use the completed NP234 candidate-pool seal SHA-256")
    build(args)
