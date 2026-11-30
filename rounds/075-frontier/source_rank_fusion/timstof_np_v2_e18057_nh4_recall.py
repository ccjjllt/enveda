"""Blind V2 SWA retrieval and detached grading in the frozen E18057 ammonium windows."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import los_full_fingerprint_rerank as control
import los_pubchem_full_source_fingerprint as full
import los_pubchem_native_ammonium_full_predict as physical
from native_objective_e18057_real_slate import blend, metrics, mono_mass
from real_trace_build import functions
import timstof_np_v2_e18057_native as native
from timstof_np_v2_e180121 import ASSET, ASSET_PINS, load_scorer, spectrum_tensors


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
SLUG = "enveda-075-timstof-v2-e18057-nh4-recall"
SCORES = "timstof_v2_e18057_nh4_predictions.json"
PREDICTION_SEAL = "timstof_v2_e18057_nh4_prediction_seal.json"
RESULT = "timstof_v2_e18057_nh4_result.json"
ROWS = "timstof_v2_e18057_nh4_rows.csv"
N_AMMONIUM = 15
STRICT_DISTINCT = 856463
FEATURE_BATCH = 512
RRF_OFFSET = 20
PHYSICAL_METHODS = ("adduct_prior", "spectral_residual", "wrong_spectrum_residual")
POLICY = (
    "All 15 dominant native ammonium queries, original four blind formula arms, complete strict PubChem "
    "literal inventory and exact C34 neutral ±10 ppm windows. Score every eligible literal with published "
    "Step B v2 SWA, using the mean spectrum-to-molecule cosine and published cosine-plus-fingerprint variant. "
    "No chemical input substitution and no candidate cap before scoring. Compare against same-source uncapped "
    "C34, its frozen physical-adduct residual experiment, and fixed equal-weight rank fusion. V2 wrong control "
    "transfers only measured peaks within exact adduct and eV tuple on the same paired real scan subset. "
    "The historical wrong comparator keeps its independently defined pairing. Hybrid preserves the original first 20 slots."
)


def vectors_for(groups, pairs, model, features, cfg):
    import torch

    vectors = {}
    for q, scans in groups.items():
        paired = [r for r in scans if r["spectrum_id"] in pairs]
        variants = {"real": scans}
        if paired:
            variants["matched_real"] = paired
            variants["matched_wrong"] = []
            for r in paired:
                donor = pairs[r["spectrum_id"]]
                variants["matched_wrong"].append(dict(r, ms2_mzs=donor["ms2_mzs"],
                                                      ms2_normalized_intensities=donor["ms2_normalized_intensities"]))
        for arm, rows in variants.items():
            ids, batch = spectrum_tensors(rows, features, cfg["max_peaks"], "cpu")
            if ids != [r["spectrum_id"] for r in rows]:
                raise ValueError("The author features did not preserve the same paired acquisition subset")
            embedding, logits = model.encode_spectra(*batch)
            vectors[q, arm] = embedding.mean(dim=0), logits.mean(dim=0)
    return vectors


def update_top(old, members, scores, identify):
    from itertools import chain

    joined = chain(old, ((float(score), cid, literal) for (cid, literal), score in zip(members, scores, strict=True)))
    best, seen = [], set()
    for score, cid, literal in sorted(joined, key=lambda r: (-r[0], r[1], r[2])):
        key = identify(literal)
        if key is not None and key not in seen:
            best.append((score, cid, literal))
            seen.add(key)
            if len(best) == FULL_LIMIT:
                break
    return best


def rank_pool(candidates, proposed, masses, vectors, model, features, cfg, identify):
    import numpy as np
    import torch
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    routes = defaultdict(set)
    for q, arms in proposed.items():
        for values in arms.values():
            for formula in values:
                routes[formula].add(q)
    elements = Chem.GetPeriodicTable()
    counts, winners = {}, {}
    tolerance = {q: mass * PPM * 1e-6 for q, mass in masses.items()}
    eligible_literals = 0
    for formula, routed in sorted(routes.items()):
        members = candidates.get(formula, ())
        formula_mass = mono_mass(formula, elements)
        possible = {q for q in routed if abs(formula_mass - masses[q]) <= tolerance[q] + 1e-7}
        if not possible or not members:
            continue
        views = [key for key in sorted(vectors) if key[0] in possible]
        embed = torch.stack([vectors[k][0] for k in views])
        logits = torch.stack([vectors[k][1] for k in views])
        for offset in range(0, len(members), FEATURE_BATCH):
            batch = members[offset:offset + FEATURE_BATCH]
            fp, ok = features.multifp_batch([literal for _, literal in batch])
            if not ok.all() or fp.shape != (len(batch), cfg["fp_bits"]):
                raise ValueError("An exact strict literal failed the published V2 molecule tower features")
            exact = np.asarray([CalcExactMolWt(Chem.MolFromSmiles(literal)) for _, literal in batch])
            if np.any(np.abs(exact - formula_mass) > 1e-7):
                raise ValueError("The neutral mass disagrees with the published strict formula")
            fingerprint = torch.from_numpy(fp)
            molecule = model.encode_molecules(fingerprint)
            cosine = embed @ molecule.T
            combined = cosine / cfg["temperature"] + cfg["fp_score_weight"] * (
                logits @ (fingerprint > 0).to(fingerprint.dtype).T) / cfg["fp_bits"]
            matrix = {"cosine": cosine.numpy(), "combined": combined.numpy()}
            if any(not np.isfinite(values).all() for values in matrix.values()):
                raise ValueError("V2 returned a nonfinite candidate score")
            masks = {q: np.flatnonzero(np.abs(exact - masses[q]) <= tolerance[q]) for q in possible}
            eligible_literals += len({i for indices in masks.values() for i in indices})
            for q, columns in masks.items():
                counts[q, formula] = counts.get((q, formula), 0) + len(columns)
            for index, (q, view) in enumerate(views):
                columns = masks[q]
                if not len(columns):
                    continue
                eligible = [batch[i] for i in columns]
                for name, values in matrix.items():
                    key = q, formula, view, name
                    winners[key] = update_top(winners.get(key, ()), eligible, values[index, columns], identify)
        print(json.dumps(dict(formula=formula, eligible_literals=eligible_literals)), flush=True)
    return winners, counts, eligible_literals


def predict(out, pins):
    from itertools import chain
    from rdkit import RDLogger, rdBase
    from time import monotonic
    import torch

    start = monotonic()
    if rdBase.rdkitVersion != "2026.03.3" or any(inputs.rglob("labels.parquet")):
        raise ValueError("Prediction requires metric RDKit and a strictly anonymous input set")
    RDLogger.DisableLog("rdApp.*")
    if sha256(SUPPORT_PAYLOAD.encode()).hexdigest() != pins["support"]:
        raise ValueError("The verified training-domain report changed")
    support = json.loads(SUPPORT_PAYLOAD)
    qualified = support["ion_support"][PRIMARY_ADDUCT]
    if (support["status"], support["scope"], support["held_label_mounted"], support["held_acquisitions_checked"],
            support["author_ref"], support["features_sha256"], support["train_sha256"], support["fold_sha256"],
            qualified["embedding_id"], qualified["is_literal_author_token"]) != (
            "qualified", "training_only", False, False, ASSET, ASSET_PINS["features.py"], TRAIN_SHA, FOLD_SHA, 4, True):
        raise ValueError("The published runtime, training cohort, or literal ammonium token changed")
    if qualified["train"]["timstof"]["confirmed_unique_structures"] <= 0:
        raise ValueError("There is no verified feature-eligible native timsTOF support for this token")
    ids, _, _, masses, proposed, _ = frozen_inputs(pins)
    strict, candidates, literals = read_candidates(pins, proposed)
    if len(literals) != STRICT_DISTINCT or strict["sha256"] != pins["strict_bytes"]:
        raise ValueError("The complete strict source differs from the uncapped C34 control")
    del literals
    stock, stock_pin = original_stock()
    side = mounted(pins["c34_all_ref"].split("/")[1], CONTROL_SEAL)
    archived = checked(side, pins["c34_all_seal"])
    previous = checked(side.with_name(CONTROL_PREDICTIONS), archived["rankings_sha256"])
    if (archived["status"] != "sealed" or any(pins[k] != value for k, value in archived["inputs"].items())
            or archived["stock_payload_sha256"] != stock_pin or archived["native_ppm"] != PPM
            or archived["unscoreable_distinct_literals"] != 0 or archived["distinct_literals"] != STRICT_DISTINCT
            or set(ids) != set(stock) or set(ids) != set(previous)):
        raise ValueError("The original slate and same-pool C34 ranking have different scopes")
    model, features, cfg, _ = load_scorer("cpu")
    scans, views, primary = native_scans(features)
    if set(views) != set(ids):
        raise ValueError("The anonymous spectra differ from the original neutral mass roster")
    pairs = wrong_pairs(scans)
    groups = {q: [r for r in views[q] if r["adduct"] == PRIMARY_ADDUCT]
              for q in ids if primary[q] == PRIMARY_ADDUCT}
    if len(groups) != N_AMMONIUM:
        raise ValueError("The original dominant ammonium scope changed")
    physical_path = mounted(pins["physical_ref"].split("/")[1], PHYSICAL_SEAL)
    physical_seal = checked(physical_path, pins["physical_seal"])
    historical = checked(physical_path.with_name(PHYSICAL_PREDICTIONS), physical_seal["predictions_sha256"])
    if (physical_seal["status"] != "sealed" or physical_seal["cases"] != N_AMMONIUM
            or physical_seal["native_ppm"] != PPM or physical_seal["stock_payload_sha256"] != stock_pin
            or physical_seal["source_file_sha256"] != strict["sha256"]
            or any(physical_seal["inputs"][k] != pins[k] for k in archived["inputs"])
            or set(historical) != set(groups)):
        raise ValueError("The historical ammonium controls have a different source, window, or scope")
    masses = dict(zip(ids, masses.tolist(), strict=True))
    identify = identity_function()
    with torch.inference_mode():
        vectors = vectors_for(groups, pairs, model, features, cfg)
        winners, counts, visited = rank_pool(candidates, {q: proposed[q] for q in groups}, masses, vectors,
                                             model, features, cfg, identify)
    result = {}
    for q, group in groups.items():
        arms = {}
        for arm, formulas in proposed[q].items():
            base = previous[q][arm]["native_10ppm"]
            compared = sum(counts.get((q, formula), 0) for formula in formulas)
            if compared != base["scoreable"]:
                raise ValueError("A V2 query did not score the identical full-source C34 mass window")
            c34 = [r["smiles"] for r in base["full_top100"]]
            controls = historical[q]["arms"][arm]["native_10ppm"]
            if c34 != [r["smiles"] for r in controls["c34"]["full_top100"]]:
                raise ValueError("The archived physical and original C34 control rankings differ")
            physical_slates = {k: [r["smiles"] for r in controls[k]["full_top100"]]
                               for k in PHYSICAL_METHODS if controls[k] is not None}
            values = {}
            for name in ("cosine", "combined"):
                for case, view in vectors:
                    if case != q:
                        continue
                    ordered = update_top(chain.from_iterable(winners.get((q, f, view, name), ()) for f in formulas),
                                         (), (), identify)
                    neural = [r[2] for r in ordered]
                    values[f"{name}/{view}"] = dict(neural=neural, rrf=blend(c34, neural, identify))
            arms[arm] = dict(c34=c34, candidate_count=compared, historical=physical_slates, variants=values)
        result[q] = dict(arms=arms, stock=stock[q], matched_scans=sum(r["spectrum_id"] in pairs for r in group),
                         physical_donor=historical[q]["donor"],
                         donors=sorted({pairs[r["spectrum_id"]]["molecule_id"] for r in group
                                        if r["spectrum_id"] in pairs}),
                         tight_10ppm_scans=sum(abs(r["precursor_mz"] - pairs[r["spectrum_id"]]["precursor_mz"])
                                              <= r["precursor_mz"] * 1e-5 for r in group if r["spectrum_id"] in pairs))
    seal = dict(status="sealed", cases=N_AMMONIUM, source_acquisitions=len(scans), native_adduct=PRIMARY_ADDUCT,
                labels_mounted=False, original_pool_rows=strict["output_rows"],
                competition_submission=False, pins=pins, author_asset=ASSET, policy=POLICY,
                evaluated_literals=visited, paired_cases=sum(bool(r["matched_scans"]) for r in result.values()),
                paired_scans=sum(r["matched_scans"] for r in result.values()),
                historical_paired_cases=physical_seal["paired_wrong_cases"],
                predictions_sha256=emit(out / SCORES, result), seconds=monotonic() - start)
    emit(out / PREDICTION_SEAL, seal)
    print(json.dumps(seal), flush=True)


def grade(out, pins):
    import csv
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    path = mounted(pins["predict_ref"].split("/")[1], PREDICTION_SEAL)
    seal = checked(path, pins["predict_seal"])
    pred = checked(path.with_name(SCORES), seal["predictions_sha256"])
    lp = mounted(pins["labels_ref"].split("/")[1], "labels.parquet")
    if (digest(lp) != pins["labels_sha256"] or seal["status"] != "sealed" or seal["labels_mounted"]
            or seal["policy"] != POLICY or seal["native_adduct"] != PRIMARY_ADDUCT or seal["competition_submission"]):
        raise ValueError("The anonymous prediction or independent label seal changed")
    all_rows = pq.read_table(lp, columns=["molecule_id", "truth_smiles", "truth_key", "heavy", "primary_adduct",
                                        "generic_murcko"]).to_pylist()
    truth = {r["molecule_id"]: r for r in all_rows if r["primary_adduct"] == PRIMARY_ADDUCT}
    if len(all_rows) != 57 or len(truth) != N_AMMONIUM or set(truth) != set(pred):
        raise ValueError("Independent score expects the same measured ammonium stratum")
    scaffolds = {r["molecule_id"]: r["generic_murcko"] for r in all_rows}
    if len(set(scaffolds.values())) != len(scaffolds):
        raise ValueError("The original held scaffold separation changed")
    identify = identity_function()
    ranked = []
    for q, x in sorted(pred.items()):
        label = truth[q]
        expected = (label["truth_key"], tuple(tuple(v) for v in json.loads(label["heavy"])))
        donors = x["donors"] + ([x["physical_donor"]] if x["physical_donor"] else [])
        if identify(label["truth_smiles"]) != expected or any(scaffolds[d] == scaffolds[q] for d in donors):
            raise ValueError("Reference identity or matched wrong scaffold audit failed")
        record = dict(molecule_id=q, matched_scans=x["matched_scans"], tight_10ppm_scans=x["tight_10ppm_scans"],
                      stock_rank=first_rank(x["stock"], expected, identify), historical_paired=bool(x["physical_donor"]))
        for arm, wrapped in x["arms"].items():
            c34 = wrapped["c34"]
            record[f"{arm}/c34/rank"] = first_rank(c34, expected, identify)
            record[f"{arm}/c34/tail_rank"] = first_rank(conservative(x["stock"], c34, identify), expected, identify)
            for name, slate in wrapped["historical"].items():
                record[f"{arm}/historical/{name}/rank"] = first_rank(slate, expected, identify)
                record[f"{arm}/historical/{name}/tail_rank"] = first_rank(conservative(x["stock"], slate, identify), expected, identify)
            for name, item in wrapped["variants"].items():
                if item["rrf"] != blend(c34, item["neural"], identify):
                    raise ValueError("Rank fusion changed after the blind release")
                for variant, slate in item.items():
                    keys = set(map(identify, slate))
                    if None in keys or len(slate) > FULL_LIMIT or len(slate) != len(keys):
                        raise ValueError("Prediction lost official candidate deduplication")
                    prefix = f"{arm}/{name}/{variant}"
                    record[prefix + "/rank"] = first_rank(slate, expected, identify)
                    record[prefix + "/tail_rank"] = first_rank(conservative(x["stock"], slate, identify), expected, identify)
        ranked.append(record)
    summary = {}
    for cohort, subset in (("all", ranked), ("matched", [r for r in ranked if r["matched_scans"]]),
                           ("historical_matched", [r for r in ranked if r["historical_paired"]])):
        fields = [key for key in sorted({k for r in subset for k in r}) if key.endswith("rank")]
        metrics_by_field = {key: metrics([r for r in subset if key in r], key) for key in fields}
        for key, stat in metrics_by_field.items():
            if "/matched_real/" in key:
                wrong = metrics_by_field[key.replace("/matched_real/", "/matched_wrong/")]
                stat["paired_delta_mrr25"] = stat["mrr25"] - wrong["mrr25"]
                stat["paired_delta_top100"] = stat["top100"] - wrong["top100"]
        summary[cohort] = metrics_by_field
    with (out / ROWS).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for r in ranked for k in r}))
        writer.writeheader()
        writer.writerows(ranked)
    report = dict(status="scored", cases=N_AMMONIUM, device="CPU", competition_submission=False,
                  prediction=pins["predict_ref"], prediction_seal_sha256=pins["predict_seal"],
                  rows_sha256=digest(out / ROWS), paired_cases=seal["paired_cases"],
                  historical_paired_cases=seal["historical_paired_cases"], groups=summary)
    emit(out / RESULT, report)
    print(json.dumps({k: report[k] for k in ("status", "cases", "paired_cases", "rows_sha256")}), flush=True)


def build(stage, out, prediction_pin=None):
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    scope = ("SLUG", "SCORES", "PREDICTION_SEAL", "RESULT", "ROWS", "N_AMMONIUM", "STRICT_DISTINCT",
             "FEATURE_BATCH", "RRF_OFFSET", "POLICY", "ASSET", "ASSET_PINS", "PHYSICAL_METHODS")
    constants = {key: globals()[key] for key in scope}
    constants.update({key: getattr(control, key) for key in ("CASES", "C34", "C34_SEAL", "QUERY_MANIFEST", "QUERY_PIN",
                      "ARRAY", "BIT_PIN", "N_BITS", "SEAL", "E180_PINS", "PROPOSAL_FILE", "PROPOSAL_SEAL", "ARMS",
                      "FULL_LIMIT", "STOCK_LIMIT", "STOCK_HEAD", "PPM", "STOCK_FILE")})
    if stage == "predict":
        rec = json.loads((REFS / "075-timstof-np-v2-e18057-adduct-support-2026-11-30.json").read_bytes())
        if rec["status"] != "VERIFIED" or rec["kernel_ref"] not in {
                f"{owner}/{native.SLUG}/1" for owner in native.CENSUS_OWNERS}:
            raise ValueError("Prediction requires the verified native adduct eligibility report")
        payload = rec["report_payload"]
        if sha256(payload.encode()).hexdigest() != rec["report_sha256"] or json.loads(payload) != rec["report"]:
            raise ValueError("Training-domain aggregate bytes do not match the verified remote seal")
        c34 = json.loads((REFS / "075-e18057-pubchem-full-source-fingerprint-2026-11-29.json").read_bytes())
        prior = json.loads((REFS / "075-e18057-pubchem-native-ammonium-full-2026-11-29.json").read_bytes())
        if prior["status"] != "SCORED" or prior["prediction"]["cases"] != N_AMMONIUM:
            raise ValueError("The published same-window physical control has not been verified")
        source = c34["prediction"]
        pins = dict(source["inputs"], support=rec["report_sha256"], strict_bytes=source["source_file_sha256"],
                    support_ref=rec["kernel_ref"], c34_all_ref=c34["predict_ref"], c34_all_seal=c34["prediction_pin"],
                    physical_ref=prior["predict_ref"], physical_seal=prior["prediction_sha256"])
        mounts = [pins[k] for k in ("strict_ref", "cache_ref", "proposal_ref", "c34_all_ref")]
        mounts.extend((ASSET, native.BLIND, control.C34, pins["physical_ref"]))
        constants.update({key: getattr(full, key) for key in ("CORPUS_SHA", "MAX_CID", "SOURCE_ROWS", "HEADER",
                          "MAX_ROW_BYTES", "OUTPUT", "STRICT_SEAL_FILE")})
        constants.update({key: getattr(native, key) for key in ("BLIND", "FIELDS", "PRIMARY_ADDUCT", "ION_SCREEN",
                          "PAIR_DA", "TRAIN_SHA", "FOLD_SHA")})
        constants.update(CONTROL_SEAL=full.PREDICTION_SEAL, CONTROL_PREDICTIONS=full.PREDICTIONS, SUPPORT_PAYLOAD=payload)
        constants.update(PHYSICAL_SEAL=physical.PREDICTION_SEAL, PHYSICAL_PREDICTIONS=physical.PREDICTIONS)
        methods = (full.DigestReader, control.frozen_inputs, control.original_stock, full.read_candidates,
                   load_scorer, spectrum_tensors,
                   native.spectral_quality, native.energy, native.native_scans, native.wrong_pairs,
                   vectors_for, update_top, mono_mass, rank_pool, blend, predict)
        name, outputs = SLUG, [PREDICTION_SEAL, SCORES]
    else:
        if not prediction_pin or len(prediction_pin) != 64 or any(c not in "0123456789abcdef" for c in prediction_pin):
            raise ValueError("Supply the exact blind prediction digest")
        reference = json.loads((REFS / "075-0511-e18057-confirmation-2026-11-28.json").read_bytes())
        pins = dict(predict_ref=f"{native.OWNER}/{SLUG}/1", predict_seal=prediction_pin,
                    labels_ref=reference["selection"], labels_sha256=reference["labels_sha256"])
        mounts = [pins["predict_ref"], pins["labels_ref"]]
        constants["PRIMARY_ADDUCT"] = native.PRIMARY_ADDUCT
        methods = (control.first_rank, control.conservative, blend, metrics, grade)
        name, outputs = SLUG + "-score", [RESULT, ROWS]
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ("checked", "mounted", "digest", "emit"))
    identity = functions(HERE.parent / "virtual_np/c39_request_cache.py", ("identity_function",))
    header = ("import io,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n"
              "from hashlib import sha256\nfrom math import isfinite\nfrom pathlib import Path\n"
              "inputs=Path('/kaggle/input'); out=Path('/kaggle/working')")
    runtime = "\n\n".join((header, common["METRIC_BOOTSTRAP"], "\n".join(f"{k}={v!r}" for k, v in constants.items()),
                             helpers, identity, *(getsource(fn) for fn in methods), f"{stage}(out, {pins!r})")) + "\n"
    compile(runtime, name, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    metadata = dict(id=f"{native.OWNER}/{name}", title=name, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    dataset_sources=[common["WHEEL"] + "/1"], kernel_sources=mounts, docker_image=common["IMAGE"])
    raw = json.dumps(metadata, indent=2) + "\n"
    (out / "kernel-metadata.json").write_text(raw)
    return dict(ref=f"{metadata['id']}/1", outputs=outputs, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), inputs=mounts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prediction-pin")
    print(json.dumps(build(**vars(parser.parse_args()))))
