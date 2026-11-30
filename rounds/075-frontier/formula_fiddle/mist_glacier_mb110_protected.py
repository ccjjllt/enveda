"""Transfer fixed MIST/GLACIER fusion to the protected Koushik MassBank tail."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_glacier_rank import ENERGY, INSTRUMENT, ION, RUNNER, SHIFT, WEIGHTS
from catalog_prior import SOURCE, SOURCE_RECEIPT
from catalog_prior_whuf import CATALOG, CAT_SEAL
from mist_mb110_protected_supply import SLUG as UPSTREAM
from mist_mb110_transfer import COLS, OWNER, ROOT, STAGING, STOCK


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-mb110-protected-glacier"
CAP = 25
ARMS = ("stock", "catalog_tail", "mist_tail", "glacier_tail", "shifted_glacier_tail", "fusion_tail", "fusion_shifted_tail")


def mist_order(records, scans, formula, encoder, scratch):
    from rdkit import Chem, DataStructs
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    indexes = list(range(len(records)))
    if not indexes or not scans:
        return indexes, 0
    generator = GetMorganGenerator(radius=2, fpSize=4096)
    fingerprints = [[generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in r["variants"]] for r in records]
    scores = [0.] * len(indexes)
    usable = 0
    for scan in scans:
        bits, detail = fingerprint(scan, formula, encoder, scratch)
        if bits is None or not bits.any() or not detail["assigned_subformulae"]:
            continue
        usable += 1
        query = DataStructs.ExplicitBitVect(4096)
        query.SetBitsFromList([i for i, bit in enumerate(bits) if bit])
        for i, variants in enumerate(fingerprints):
            scores[i] += max(DataStructs.BulkTanimotoSimilarity(query, variants))
    return sorted(indexes, key=lambda i: (-scores[i], i)), usable


def select_qtof(rows):
    scans = []
    for spectrum in eligible_spectra([r for r in rows if r["instrument_type"] == "LC-ESI-QTOF"]):
        mz, intensities = zip(*spectrum["peaks"], strict=True)
        if len(clean_peaks(mz, intensities, spectrum["precursor_mz"])[0]) >= 4:
            scans.append(dict(spectrum, instrument="qTof"))
    return scans


def prepare(tmp, stock_pin, query_pin, upstream_pin):
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function

    _, model_pin, encoder = load_encoder(tmp)
    verify(tmp/"stock.csv", stock_pin)
    verify(tmp/"test.parquet", query_pin)
    stock = rankings((tmp/"stock.csv").read_bytes())
    rows = pq.read_table(tmp/"test.parquet", columns=[*COLS, "instrument_type"]).to_pylist()
    groups = defaultdict(list)
    for row in rows:
        groups[row["molecule_id"]].append(row)
    qtof = sum(r["instrument_type"] == "LC-ESI-QTOF" and r["adduct"] == ION for r in rows)
    if len(rows) != 170 or qtof != 83 or len({r["spectrum_id"] for r in rows}) != 170 or len(stock) != 110 or groups.keys() != stock.keys():
        raise ValueError("Anonymous acquisition or instrument roster changed")
    upstream_path = mounted(UPSTREAM, "mb110_protected_seal.json")
    upstream = checked(upstream_path, upstream_pin)
    prior = checked(upstream_path.with_name("mb110_protected_predictions.json"), upstream["prediction_sha256"])
    if (upstream["status"] != "sealed" or upstream["cases"] != 110 or upstream["stock_sha256"] != stock_pin
            or upstream["query_sha256"] != query_pin or upstream["model_sha256"] != model_pin or prior.keys() != stock.keys()):
        raise ValueError("Prior protected-tail seal does not match the fixed MassBank panel")
    frequency = checked(mounted(CATALOG, "catalog_formula_seal.json"), CAT_SEAL)
    counts = checked(mounted(CATALOG, "catalog_formula_counts.json"), frequency["counts_sha256"])
    scans = {mid: eligible_spectra(g) for mid, g in groups.items()}
    formulas = {mid: catalog_formula(s, counts) for mid, s in scans.items()}
    pool, stats, receipt = scan_catalog({f for f in formulas.values() if f is not None})
    if (receipt["sha256"] != frequency["release_sha256"] or receipt["sha256"] != upstream["catalog_release_sha256"]
            or frequency["counts_sha256"] != upstream["catalog_frequency_sha256"]):
        raise ValueError("Catalog prior and replica do not share a release")
    identify = identity_function()
    scratch = tmp/"subformula_assignments"
    scratch.mkdir()
    output = {}
    for mid, base in stock.items():
        official = {identify(s) for s in base}
        records = pool.get(formulas[mid], [])
        novel = [r for r in records if r["identity"] not in official]
        full_keys = json.loads(json.dumps([r["identity"] for r in novel]))
        previous = prior[mid]
        if (None in official or formulas[mid] != previous["formula"] or full_keys != previous["novel_catalog_keys"]
                or previous["slates"]["stock"] != base or len(records) != previous["catalog_size"]):
            raise ValueError("The full outsider pool differs from the prior blind protection run")
        selected = select_qtof(groups[mid])
        shortlist = [dict(identity=r["identity"], variants=[v["smiles"] for v in r["variants"]]) for r in novel[:CAP]] if selected else []
        mist, usable = mist_order(shortlist, selected, formulas[mid], encoder, scratch)
        output[mid] = dict(stock=base, candidates=shortlist, full_keys=full_keys, scans=selected, mist=mist, mist_scans=usable)
    bridge = emit(tmp/"inputs.json", output)
    emit(tmp/"inputs_seal.json", dict(cases=len(output), scan_count=len(rows), qtof_scan_count=qtof,
         stock_sha256=stock_pin, query_sha256=query_pin, upstream_predictions_sha256=upstream["prediction_sha256"],
         upstream_seal_sha256=upstream_pin, catalog_release_sha256=receipt["sha256"], catalog_rows=stats["catalog_rows"],
         model_sha256=model_pin, bridge_sha256=bridge, candidate_cap=CAP))


def score_glacier(query, predicted, shift):
    ranks = {}
    eligible_scans = []
    for s in query["scans"]:
        mz, intensity = clean_peaks(*zip(*s["peaks"], strict=True), s["precursor_mz"])
        if len(mz) >= 4:
            eligible_scans.append((s["precursor_mz"], (mz+shift, intensity)))
    for i, r in enumerate(query["candidates"]):
        similarities = []
        for precursor, observed in eligible_scans:
            valid = []
            for structure in r["variants"]:
                peaks = predicted.get(structure)
                if peaks is None:
                    continue
                clean = clean_peaks(*peaks, precursor)
                if len(clean[0]):
                    valid.append(cosine(observed, clean))
            if valid:
                similarities.append(max(valid))
        if similarities:
            ranks[i] = sum(similarities) / len(similarities)
    ordered = sorted(ranks, key=lambda i: (-ranks[i], i))
    votes = {}
    for rank, i in enumerate(ordered, 1):
        previous = ordered[rank-2] if rank > 1 else None
        votes[i] = votes[previous] if previous is not None and ranks[i] == ranks[previous] else rank
    return ordered, votes


def forward(tmp, out):
    import time

    start = time.monotonic()
    preparation = json.loads((tmp/"inputs_seal.json").read_bytes())
    data = checked(tmp/"inputs.json", preparation["bridge_sha256"])
    gl, predictor, rdkit, torch_version = load_model(tmp)
    import torch

    structures = sorted({s for q in data.values() for r in q["candidates"] for s in r["variants"]})
    supported = [s for s in structures if gl.smiles_ok(s)[0]]
    predicted = {}
    for offset in range(0, len(supported), 128):
        jobs = {(s, ION, INSTRUMENT, ENERGY) for s in supported[offset:offset+128]}
        with torch.inference_mode():
            if not predictor.predict(jobs, float("inf")):
                raise RuntimeError("GLACIER stopped predicting the fixed shortlist")
        for job in jobs:
            predicted[job[0]] = predictor.cache.get(job)
        predictor.cache.clear()
        predictor.pcache.clear()
    result = {}
    for mid, q in data.items():
        candidates, base = q["candidates"], q["stock"]
        original = list(range(len(candidates)))
        orders = {"catalog_tail": original, "mist_tail": q["mist"]}
        mist_rank = {i: rank for rank, i in enumerate(q["mist"], 1)}
        forward_count = []
        for model, fusion, shift in (("glacier_tail", "fusion_tail", 0.), ("shifted_glacier_tail", "fusion_shifted_tail", SHIFT)):
            ranked, votes = score_glacier(q, predicted, shift)
            forward_count.append(len(votes))
            orders[model] = ranked + [i for i in original if i not in votes]
            orders[fusion] = sorted(original, key=lambda i: (
                -(1/(10+mist_rank[i]) + (1/(10+votes[i]) if i in votes else 0.)), mist_rank[i]))
        if any(sorted(order) != original for order in orders.values()):
            raise ValueError("Ranking arms use different shortlists")
        slates = {"stock": base}
        for arm, order in orders.items():
            new = [candidates[i]["variants"][0] for i in order[:5]]
            slates[arm] = base[:25-len(new)]+new
            if slates[arm][:min(len(base), 20)] != base[:20] or len(slates[arm]) > 25:
                raise ValueError("A protected stock position changed")
        result[mid] = dict(slates=slates, full_keys=q["full_keys"], shortlist=[r["identity"] for r in candidates],
                           qtof_scans=len(q["scans"]), mist_scans=q["mist_scans"], forward_count=forward_count)
    pin = emit(out/"mb110_glacier_protection_predictions.json", result)
    emit(out/"mb110_glacier_protection_seal.json", dict(status="sealed", **preparation, predictions_sha256=pin,
         runner_sha256=RUNNER, weights_sha256=WEIGHTS, device="CPU", torch=torch_version, rdkit_glacier=rdkit,
         literal_structures=len(structures), supported_structures=len(supported), native_predictions=sum(p is not None for p in predicted.values()),
         fixed_energy_ev=ENERGY, shift_da=SHIFT, wall_seconds=time.monotonic()-start,
         protocol="Only frozen LC-ESI-QTOF protonated scans with four cleaned peaks; other queries retain stock. Rank identical first 25 novel official identities in deterministic catalog order with MIST, fixed 40 eV GLACIER, and equal RRF k10. Shift GLACIER query fragments only in control. Preserve original first 20 and use at most five tail slots."))


def grade(tmp, out, seal_pin, label_pin, stock_pin, query_pin):
    import csv
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function

    path = mounted(SLUG, "mb110_glacier_protection_seal.json")
    seal = checked(path, seal_pin)
    data = checked(path.with_name("mb110_glacier_protection_predictions.json"), seal["predictions_sha256"])
    if (seal["status"] != "sealed" or seal["cases"] != 110 or seal["scan_count"] != 170 or seal["qtof_scan_count"] != 83
            or seal["stock_sha256"] != stock_pin or seal["query_sha256"] != query_pin or digest(tmp/"labels.parquet") != label_pin):
        raise ValueError("Changed stock, study population or scoring labels")
    stock = rankings((tmp/"stock.csv").read_bytes())
    labels = pq.read_table(tmp/"labels.parquet", columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    if len(labels) != 110 or stock.keys() != data.keys() or stock.keys() != {r["molecule_id"] for r in labels}:
        raise ValueError("Changed MassBank truth roster")
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label["molecule_id"]
        current = data[mid]
        base = stock[mid]
        truth = identify(label["truth_smiles"])
        full = [(k, tuple(map(tuple, heavy))) for k, heavy in current["full_keys"]]
        shortlist = [(k, tuple(map(tuple, heavy))) for k, heavy in current["shortlist"]]
        base_keys = {identify(s) for s in base}
        if (truth is None or truth[0] != label["truth_key"] or current["slates"]["stock"] != base
                or len(full) != len(set(full)) or set(full) & base_keys
                or shortlist != (full[:CAP] if current["qtof_scans"] else [])):
            raise ValueError("Scoring inputs changed the fixed candidate roster")
        row = dict(molecule_id=mid, scaffold=label["scaffold"], qtof_scans=current["qtof_scans"], mist_scans=current["mist_scans"],
                   full_pool=len(full), shortlist=len(shortlist), truth_in_full_pool=truth in full,
                   truth_in_shortlist=truth in shortlist, model_candidates=current["forward_count"][0])
        for arm in ARMS:
            slate = current["slates"][arm]
            keys = [identify(s) for s in slate]
            added = set(keys)-base_keys
            expected = min(len(shortlist), 5) if arm != "stock" else 0
            if (slate[:min(len(base), 20)] != base[:20] or len(slate) > 25 or None in keys
                    or not added <= set(shortlist) or len(added) != expected):
                raise ValueError("A final arm violated the prefix or tail protection")
            row[arm] = keys.index(truth)+1 if truth in keys else 0
        rows.append(row)
    output = out/"mb110_glacier_protection_rows.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    eligible = [row for row in rows if row["qtof_scans"]]
    scores = {arm: summary(rows, arm, "stock") for arm in ARMS}
    if abs(scores["stock"]["mrr25"]-.3063341204250295) > 1e-12 or scores["stock"]["cutoffs"][25]["count"] != 53:
        raise ValueError("Original paired stock score failed to reproduce")
    integration = dict(full_pool_true=sum(r["truth_in_full_pool"] for r in rows), qtof_full_pool_true=sum(r["truth_in_full_pool"] for r in eligible),
                       qtof_shortlist_true=sum(r["truth_in_shortlist"] for r in eligible), eligible_queries=len(eligible),
                       eligible_with_native_glacier=sum(r["model_candidates"] > 0 for r in eligible))
    emit(out/"mb110_glacier_protection_result.json", dict(status="scored", cases=len(rows), seal_sha256=seal_pin,
         labels_sha256=label_pin, per_query_sha256=digest(output), primary="fusion_tail", protected_prefix_all_cases=True,
         metrics=scores, qtof_metrics={arm: summary(eligible, arm, "stock") for arm in ARMS} if eligible else {}, inventory=integration,
         scope="Independent MassBank 110 frozen Koushik stock with QTOF subset. 40 eV is a fixed model input. Training overlap for older MIST and GLACIER remains incompletely documented."))


def build(stage, out, seal, version):
    import sys

    sys.path.insert(0, str(HERE.parent/"source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent/"virtual_np/build.py"))
    marlin = run_path(str(HERE.parent/"marlin/build.py"))
    ref_path = ROOT/"data/references/075-0511-mb110-native-top5-2026-11-28.json"
    receipt = json.loads(ref_path.read_bytes())
    pins = receipt["manifest"]["output_sha256"]
    stock_pin = receipt["gpu_receipt"]["hashes"]["koushik_stock.csv"]
    stock = STOCK.read_bytes()
    if sha256(stock).hexdigest() != stock_pin:
        raise ValueError("Literal author stock changed")
    keys = ("SLUG", "UPSTREAM", "COLS", "SOURCE", "SOURCE_RECEIPT", "CATALOG", "CAT_SEAL", "ION", "ENERGY", "INSTRUMENT", "RUNNER", "WEIGHTS", "SHIFT", "CAP", "ARMS")
    settings = "\n".join(f"{key}={globals()[key]!r}" for key in keys)
    helpers = functions(HERE/"catalog_prior.py", ["checked", "digest", "emit", "mounted", "hill"])
    stock_helpers = functions(HERE.parent/"source_rank_fusion/npx_head_protection.py", ["rankings", "summary"])
    base = "import csv,json,re\nfrom collections import defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\nfrom pathlib import Path\n"
    files = {"stock.csv": stock, "c39_request_cache.py": (HERE.parent/"virtual_np/c39_request_cache.py").read_bytes()}
    slug = SLUG
    if stage == "predict":
        earlier = json.loads(ref_path.with_name("075-mb110-mist-protected-supply-2026-11-28.json").read_bytes())
        if earlier.get("prediction_status") != "COMPLETE" or len(earlier.get("seal_sha256", "")) != 64:
            raise ValueError("Need evidence of the original anonymous outsider-pool seal")
        upstream = earlier["prediction"]
        upstream_pin = earlier["seal_sha256"]
        query = (STAGING/"blind/test.parquet").read_bytes()
        if sha256(query).hexdigest() != pins["test.parquet"]:
            raise ValueError("Anonymous frozen spectra changed")
        files["test.parquet"] = query
        files["formula_blind.py"] = (HERE.parent/"pure_isolates/formula_blind.py").read_bytes()
        subset = run_path(str(HERE.parent/"pure_isolates/build_positive.py"))["code_subset"]
        files["marlin_runtime.py"] = subset(HERE.parent/"marlin/pilot.py", {"STAGE", "VERSION", "MIST_SHA", "locate", "verify", "digest", "runtime"})
        fingerprint_code = functions(HERE.parent/"whuf_pilot/run_t4.py", ["fingerprint"])
        load_mist = functions(HERE/"catalog_mist_rank.py", ["load_encoder"])
        scan = functions(HERE/"catalog_whuf_structure.py", ["scan_catalog"])
        policy = functions(HERE/"mist_mb110_protected_supply.py", ["catalog_formula", "eligible_spectra"])
        clean = functions(HERE/"catalog_glacier_rank.py", ["clean_peaks"])
        call = f"prepare(Path(__file__).parent,{stock_pin!r},{pins['test.parquet']!r},{upstream_pin!r})"
        files["prepare.py"] = "\n\n".join((base+"from math import prod\nimport numpy as np\nfrom marlin_runtime import verify\n",
            settings, helpers, stock_helpers, load_mist, scan, policy, clean, fingerprint_code,
            getsource(mist_order), getsource(select_qtof), getsource(prepare), call)).encode()
        forward_helpers = functions(HERE/"catalog_glacier_rank.py", ["load_model", "clean_peaks", "cosine"])
        files["forward.py"] = "\n\n".join((base+"import numpy as np\n", settings, helpers, forward_helpers,
            getsource(score_glacier), getsource(forward), "forward(Path(__file__).parent,Path('/kaggle/working'))")).encode()
        post = functions(HERE/"catalog_mist_rank.py", ["install_mist_runtime"])+"\ninstall_mist_runtime(inputs,tmp,'prepare.py')\nsubprocess.run([sys.executable,str(tmp/'forward.py')],check=True)\n"
        deps = [upstream, marlin["STAGE"], marlin["PREP"]+"/3", f"{OWNER}/{SOURCE}/1", f"{OWNER}/{CATALOG}/1"]
        image, wheels = marlin["IMAGE"], ["kvswim/frigidckpts-casmi26/1", "ahmedberatozer/casmi26-glacier", "ahmedberatozer/casmi26-iceberg"]
    else:
        if not seal or len(seal) != 64:
            raise ValueError("Pin the completed transfer prediction")
        slug += "-score"
        files["labels.parquet"] = (STAGING/"private/score_labels.parquet").read_bytes()
        if sha256(files["labels.parquet"]).hexdigest() != pins["score_labels.parquet"]:
            raise ValueError("Held-out label file changed")
        deps, image, wheels = [f"{OWNER}/{SLUG}/{version}"], common["IMAGE"], [common["WHEEL"]]
        post = "\n\n".join((common["METRIC_BOOTSTRAP"], base, settings, helpers, stock_helpers,
                             getsource(grade), f"grade(tmp,out,{seal!r},{pins['score_labels.parquet']!r},{stock_pin!r},{pins['test.parquet']!r})\n"))
    packed = {name: common["pack"](raw) for name, raw in files.items()}
    source = f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='mb110-glacier-protection-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
{indent(post, '    ')}"""
    compile(source, slug, "exec")
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out/"run.py").write_text(source)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=False, enable_internet=False, docker_image=image, kernel_sources=deps, dataset_sources=wheels, competition_sources=[])
    (out/"kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    build(**vars(parser.parse_args()))
