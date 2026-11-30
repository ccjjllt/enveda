"""Score the frozen WHUF COCONUT slates with fixed-energy GLACIER spectra."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
import lzma
from pathlib import Path
from runpy import run_path

from catalog_mist_rank import SLUG as MIST, POOL, mount_pool
from catalog_prior import checked, digest, emit, mounted
from catalog_prior_whuf import OWNER, PINS, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-whuf-catalog-glacier-rank"
POOL_PIN = "7d1580cc4e5f6d46ba02c032902079934c6650020810fc6ccb9d58051882b6c0"
MIST_PIN = "2480286614f1e890430d1304b052c012189ef2b88f2a6fa90f2e703a5ae19f66"
RUNNER = "5c4f74313ac54263d05d987c39d012d81ec57c5f35e1095ecd49a5bcb6440fca"
WEIGHTS = "9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12"
ION = "[M+H]+"
INSTRUMENT = "QTOF"
ENERGY = 40.
SHIFT = .035
ARMS = ("catalog", "mist", "glacier", "shifted_glacier", "mist_glacier", "mist_shifted_glacier")


def load_model(tmp):
    import sys
    from types import SimpleNamespace

    path = mounted("casmi26-glacier", "gl_runner.py")
    package = path.parent
    ice = mounted("casmi26-iceberg", "ice_runner.py").parent
    if digest(path) != RUNNER or digest(package / "ckpt/glacier.pt") != WEIGHTS:
        raise ValueError("The existing verified GLACIER model or runner changed")
    sys.path.insert(0, str(package))
    import gl_runner as gl

    log = gl.Log()
    version = gl.setup_env(SimpleNamespace(pkg=str(package), site=str(tmp / "gl_site"),
                                          wheels=str(ice / "wheels"), any_rdkit=False), log)
    import torch

    torch.set_num_threads(2)
    if version != "2025.03.6":
        raise ValueError(f"Expected verified GLACIER RDKit runtime, got {version}")
    predictor = gl.Predictor(gl.load_model(str(package), "cpu", log), "cpu", 24, log)
    return gl, predictor, version, str(torch.__version__)


def clean_peaks(mz, intensity, precursor):
    mz = np.asarray(mz, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    keep = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0) & (mz < precursor - .5)
    mz, intensity = mz[keep], intensity[keep]
    if not len(mz):
        return mz, intensity
    keep = intensity >= .002 * intensity.max()
    mz, intensity = mz[keep], intensity[keep]
    if len(mz) > 256:
        top = np.argsort(intensity, kind="stable")[-256:]
        mz, intensity = mz[top], intensity[top]
    order = np.argsort(mz, kind="stable")
    return mz[order], intensity[order] / intensity.sum()


def cosine(query, prediction):
    qm, qi = query
    pm, pi = prediction
    high = np.minimum(np.searchsorted(pm, qm), len(pm) - 1)
    low = np.maximum(high - 1, 0)
    nearest = np.where(np.abs(pm[high] - qm) < np.abs(pm[low] - qm), high, low)
    error = np.abs(pm[nearest] - qm)
    good = np.flatnonzero(error <= np.maximum(.01, qm * 20e-6))
    least_error = good[np.argsort(error[good], kind="stable")]
    _, unique = np.unique(nearest[least_error], return_index=True)
    hits = least_error[unique]
    return float(np.sqrt(qi[hits]) @ np.sqrt(pi[nearest[hits]]))


def rankings(records, scan, predicted, mist):
    n = len(records)
    original = list(range(n))
    if mist["catalog"] != original or sorted(mist["mist"]) != original:
        raise ValueError("The MIST and forward candidate memberships differ")
    scores = [[None] * n for _ in range(2)]
    precursor = float(scan["precursor_mz"])
    masses, intensities = clean_peaks(*(zip(*scan["peaks"], strict=True)), precursor)
    valid_variants = 0
    if len(masses) >= 4:
        queries = ((masses, intensities), (masses + SHIFT, intensities))
        for i, record in enumerate(records):
            variants = []
            for variant in record["variants"]:
                peaks = predicted.get(variant["smiles"])
                if peaks is not None:
                    clean = clean_peaks(*peaks, precursor)
                    if len(clean[0]):
                        variants.append(clean)
            valid_variants += len(variants)
            if variants:
                for q, values in zip(queries, scores, strict=True):
                    values[i] = max(cosine(q, v) for v in variants)
    eligible = [i for i in original if scores[0][i] is not None]
    orders = dict(catalog=original, mist=mist["mist"])
    mist_rank = {i: r for r, i in enumerate(mist["mist"], 1)}
    for forward, fused, values in zip(ARMS[2:4], ARMS[4:], scores, strict=True):
        ranked = sorted(eligible, key=lambda i: (-values[i], i))
        forward_rank = {}
        for rank, i in enumerate(ranked, 1):
            forward_rank[i] = rank if rank == 1 or values[i] != values[ranked[rank - 2]] else forward_rank[ranked[rank - 2]]
        orders[forward] = ranked + [i for i in original if i not in forward_rank]
        # A missing model score receives no forward vote. If all are missing, this equals MIST.
        orders[fused] = sorted(original, key=lambda i: (
            -(1 / (10 + mist_rank[i]) + (1 / (10 + forward_rank[i]) if i in forward_rank else 0.)), mist_rank[i]))
    return orders, dict(usable_query_peaks=len(masses), usable_variants=valid_variants,
                        usable_candidates=eligible, glacier_scores=scores[0], shifted_scores=scores[1])


def predict(tmp, out):
    import time

    start = time.monotonic()
    pool_seal, pool = mount_pool(POOL_PIN)
    mist_path = mounted(MIST, "whuf_catalog_mist_seal.json")
    mist_seal = checked(mist_path, MIST_PIN)
    mist = checked(mist_path.with_name("whuf_catalog_mist_predictions.json"), mist_seal["prediction_sha256"])
    if mist_seal["pool_sha256"] != POOL_PIN or mist_seal["structure_candidates_sha256"] != pool_seal["structure_candidates_sha256"]:
        raise ValueError("MIST used a different candidate pool")
    spectra = checked(tmp / "whuf_spectra.json", PINS["whuf_spectra.json"])
    queries = pool["queries"]
    if len(queries) != 42 or {row["query"] for row in spectra} != queries.keys() or mist["ranks"].keys() != queries.keys():
        raise ValueError("Anonymous acquisition or MIST roster changed")
    candidates = {q: pool["formula_structures"].get(queries[q]["top1"][0], []) for q in queries}
    literal = sorted({v["smiles"] for slate in candidates.values() for row in slate for v in row["variants"]})
    gl, predictor, rdkit, torch_version = load_model(tmp)
    import torch

    supported = [s for s in literal if gl.smiles_ok(s)[0]]
    predicted = {}
    for offset in range(0, len(supported), 128):
        jobs = {(s, ION, INSTRUMENT, ENERGY) for s in supported[offset:offset + 128]}
        with torch.inference_mode():
            if not predictor.predict(jobs, float("inf")):
                raise RuntimeError("GLACIER stopped during a complete-pool prediction")
        for job in jobs:
            predicted[job[0]] = predictor.cache.get(job)
        predictor.cache.clear()
        predictor.pcache.clear()
        if offset % 512 == 0:
            print(f"GLACIER {len(predicted)}/{len(supported)} distinct supported structures", flush=True)
    arms, diagnostics = {}, {}
    for scan in spectra:
        q = scan["query"]
        if scan["adduct"] != ION:
            raise ValueError("Unexpected WHUF adduct")
        arms[q], diagnostics[q] = rankings(candidates[q], scan, predicted, mist["ranks"][q])
        if any(sorted(order) != list(range(len(candidates[q]))) for order in arms[q].values()):
            raise ValueError("A forward arm changed candidate membership")
    sha = emit(out / "whuf_catalog_glacier_predictions.json", dict(ranks=arms, diagnostics=diagnostics))
    emit(out / "whuf_catalog_glacier_seal.json", dict(status="sealed", queries=len(spectra), pool_sha256=POOL_PIN,
         structure_candidates_sha256=pool_seal["structure_candidates_sha256"], mist_sha256=MIST_PIN, forward_predictions_sha256=sha,
         query_sha256=PINS["whuf_spectra.json"], runner_sha256=RUNNER, weights_sha256=WEIGHTS, literal_structures=len(literal),
         supported_structures=len(supported), predicted_structures=sum(p is not None for p in predicted.values()),
         model_featurization_failures=predictor.n_feat_fail, model_prediction_failures=predictor.n_fail,
         device="cpu", rdkit=rdkit, torch=torch_version, wall_seconds=time.monotonic()-start,
         fixed_condition=dict(adduct=ION, instrument=INSTRUMENT, input_energy_ev=ENERGY),
         policy="All frozen catalog top1 formula structures. Match absolute fragments with the historical one-to-one square-root cosine. Max over literal variants. Control shifts measured peaks +0.035 Da with forward inputs unchanged. Equal reciprocal rank fusion offset 10 with sealed MIST."))


def grade(tmp, out, pin):
    import csv
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    seal_path = mounted(SLUG, "whuf_catalog_glacier_seal.json")
    seal = checked(seal_path, pin)
    pool_seal, pool = mount_pool(POOL_PIN)
    data = checked(seal_path.with_name("whuf_catalog_glacier_predictions.json"), seal["forward_predictions_sha256"])
    labels = checked(tmp / "whuf_labels.json", PINS["whuf_labels.json"])
    groups = checked(tmp / "identity_groups_private.json", PINS["identity_groups_private.json"])
    pilot = checked(tmp / "separate_scoring_labels.json", PINS["separate_scoring_labels.json"])
    if (seal["status"] != "sealed" or seal["pool_sha256"] != POOL_PIN or seal["mist_sha256"] != MIST_PIN
            or seal["structure_candidates_sha256"] != pool_seal["structure_candidates_sha256"]
            or len(labels) != 42 or len(groups) != 41 or data["ranks"].keys() != labels.keys()):
        raise ValueError("Unbound structure pool or label roster")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    withheld = {r["key"] for r in pilot.values()}
    rows, excluded = [], set()
    for group in groups:
        truth, = {identify(labels[q]["smiles"]) for q in group}
        if truth is None:
            raise ValueError("Unbound WHUF label")
        if truth[0] in withheld:
            excluded.add(truth[0])
            continue
        q = min(group)
        first, = pool["queries"][q]["top1"]
        records = pool["formula_structures"].get(first, [])
        identities = [(r["identity"][0], tuple(map(tuple, r["identity"][1]))) for r in records]
        truth_i = identities.index(truth) if truth in identities else -1
        d = data["diagnostics"][q]
        row = dict(molecule_id=q, candidates=len(identities), truth_in_pool=truth_i >= 0,
                   truth_forward_eligible=truth_i in d["usable_candidates"], usable_query_peaks=d["usable_query_peaks"],
                   usable_candidates=len(d["usable_candidates"]), usable_variants=d["usable_variants"])
        for arm in ARMS:
            order = data["ranks"][q][arm]
            if sorted(order) != list(range(len(identities))):
                raise ValueError("Changed membership in the forward scoring arm")
            row[arm] = order.index(truth_i) + 1 if truth_i >= 0 else 0
        rows.append(row)
    if excluded != withheld or len(rows) != 37 or sum(r["truth_in_pool"] for r in rows) != 35:
        raise ValueError("Changed independent evaluation roster or pool")
    path = out / "whuf_catalog_glacier_rows.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {a: dict(top1=sum(r[a] == 1 for r in rows), top5=sum(0 < r[a] <= 5 for r in rows),
                       top25=sum(0 < r[a] <= 25 for r in rows), mrr25=sum(1 / r[a] for r in rows if 0 < r[a] <= 25) / 37)
               for a in ARMS}
    emit(out / "whuf_catalog_glacier_result.json", dict(status="scored", prediction_seal_sha256=pin, pool_sha256=POOL_PIN,
         mist_sha256=MIST_PIN, cases=len(rows), truth_in_pool=35, truth_forward_eligible=sum(r["truth_forward_eligible"] for r in rows),
         candidates=sum(r["candidates"] for r in rows), forward_eligible_candidates=sum(r["usable_candidates"] for r in rows),
         queries_with_usable_model=sum(r["usable_candidates"] > 0 for r in rows), metrics=metrics,
         labels_sha256=PINS["whuf_labels.json"], per_query_sha256=digest(path),
         scope="All 37 WHUF identities scored. The SCIEX X500R QTOF deposits lack collision energies per scan. 40 eV is a fixed model setting. Pretraining exposure to author structures is incompletely documented."))


def build(stage, out, scratch, seal, version):
    from textwrap import indent

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    slug = SLUG if stage == "predict" else SLUG + "-score"
    deps = [f"{OWNER}/{POOL}/1"]
    image = common["IMAGE"]
    wheels = [common["WHEEL"]]
    files = {}
    if stage == "predict":
        raw = (scratch / "whuf_spectra.json").read_bytes()
        if sha256(raw).hexdigest() != PINS["whuf_spectra.json"]:
            raise ValueError("Changed anonymous spectrum file")
        files["whuf_spectra.json.xz"] = lzma.compress(raw)
        deps.append(f"{OWNER}/{MIST}/1")
        code = (load_model, clean_peaks, cosine, rankings, predict)
        wheels = ["ahmedberatozer/casmi26-glacier", "ahmedberatozer/casmi26-iceberg"]
        image = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
        call = "import numpy as np\n(tmp/'whuf_spectra.json').write_bytes(lzma.decompress((tmp/'whuf_spectra.json.xz').read_bytes()))\npredict(tmp,out)"
    else:
        if not seal or len(seal) != 64:
            raise ValueError("Expected frozen forward predictions")
        deps.append(f"{OWNER}/{SLUG}/{version}")
        code = (grade,)
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        pilot = ROOT / "artifacts/075-frontier/whuf-four/scoring/separate_scoring_labels.json"
        for path in (scratch / "whuf_labels.json", scratch / "identity_groups_private.json", pilot):
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != PINS[path.name]:
                raise ValueError("Changed frozen label file")
            files[path.name] = raw
        call = common["METRIC_BOOTSTRAP"] + f"\ngrade(tmp,out,{seal!r})"
    names = ("SLUG", "POOL", "MIST", "POOL_PIN", "MIST_PIN", "RUNNER", "WEIGHTS", "ION", "INSTRUMENT", "ENERGY", "SHIFT", "ARMS")
    constants = "\n".join(f"{k}={globals()[k]!r}" for k in names)
    use_pins = {"whuf_spectra.json": PINS["whuf_spectra.json"]} if stage == "predict" else PINS
    helpers = "\n".join(getsource(f) for f in (digest, checked, emit, mounted, mount_pool, *code))
    packs = {name: common["pack"](raw) for name, raw in files.items()}
    source = f"""import base64,json,lzma,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{constants}
PINS={use_pins!r}
{helpers}
with tempfile.TemporaryDirectory(prefix='whuf-glacier-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packs!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
{indent(call,'    ')}
"""
    compile(source, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(source)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=image,
                dataset_sources=wheels, kernel_sources=deps, competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/private/tmp/enveda-whuf-dimer"))
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    build(**vars(parser.parse_args()))
