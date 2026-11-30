"""Package blind native ammonium PubChem retrieval on the full routed formula pools."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import sys

import los_full_fingerprint_rerank as reference
import los_pubchem_full_source_fingerprint as full
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
sys.path.insert(0, str(HERE.parent / "e180_holdout"))
import native_adduct_residual_transfer as residual


SLUG = "enveda-075-pubchem-e18057-nh4-full"
PREDICTIONS = "e18057_pubchem_nh4_full_predictions.json"
PREDICTION_SEAL = "e18057_pubchem_nh4_full_seal.json"
NH4_CASES = 15
PAIRED_CASES = 13
POLICY = (
    "Score every fingerprintable strict PubChem literal routed to a primary native ammonium query. "
    "Keep the original 10,226 ordered C34 bits, literal CID, and signed float32 dot product. "
    "In each query, formula and mass view, scale the centered frozen bit correction by the standard "
    "deviation of the unmodified C34 scores across that entire candidate pool. Rank four independent "
    "score views by score and CID, deduplicate official identities, and assess PubChem top 25 and "
    "stock head 20 with up to five new candidates. The wrong-spectrum view retains the true C34 vector "
    "and substitutes the closest different measured ammonium embedding within 10 Da."
)


def listwise_scores(base, sampled, weights):
    import numpy as np

    correction = sampled @ weights
    adjusted = base + base.std(dtype=np.float64) * (correction - correction.mean())
    if not np.isfinite(adjusted).all():
        raise ValueError("The frozen residual produced a nonfinite retrieval score")
    return adjusted


def formula_features(rows, formula, query_logits, bits, residual_bits, chem):
    import math
    import numpy as np

    sampled = np.empty((len(rows), len(residual_bits)), dtype=np.uint8)
    base = np.empty((len(query_logits), len(rows)), dtype=np.float32)
    mass = np.empty(len(rows), dtype=np.float64)
    literals = []
    for cid, literal in rows:
        props = chem.mol_props(literal)
        if props is None or props[0] != formula or not math.isfinite(props[1]):
            raise ValueError("A strict PubChem literal disagrees with the frozen C34 chemistry")
        raw = chem.raw_fingerprint(literal)
        if raw is None:
            continue
        if raw.shape != (chem.FP_RAW_BITS,) or raw.dtype != np.uint8:
            raise ValueError("Unexpected original C34 raw fingerprint layout")
        offset = len(literals)
        active = raw[bits].astype(np.float32)
        for i, query in enumerate(query_logits):
            base[i, offset] = float(active @ query)
        sampled[offset] = raw[residual_bits]
        mass[offset] = props[1]
        literals.append((cid, literal))
    size = len(literals)
    if not np.isfinite(base[:, :size]).all():
        raise ValueError("Nonfinite original C34 scores")
    return literals, mass[:size], base[:, :size], sampled[:size]


def formula_ranking(base, sampled, positions, weights, literals, identify):
    scores = dict(c34=base[positions])
    candidate_bits = sampled[positions]
    for method, coefficients in zip(METHODS[1:], weights, strict=True):
        if coefficients is not None:
            scores[method] = listwise_scores(scores["c34"], candidate_bits, coefficients) if len(positions) else ()
    return {
        method: best_unique(((float(score), *literals[i]) for i, score in zip(positions, values, strict=True)), identify)[0]
        for method, values in scores.items()
    }


def rank_full_ammonium(out, pins):
    from collections import defaultdict
    from time import monotonic

    import numpy as np
    from rdkit import RDLogger, rdBase
    from official_identity import identity_function

    started = monotonic()
    RDLogger.DisableLog("rdApp.*")
    ids, logits, bits, masses, proposals, cache = frozen_inputs(pins)
    source, candidates, literal_index = read_candidates(pins, proposals)
    del literal_index
    stock, stock_pin = original_stock()
    if (set(stock) != set(ids) or logits.dtype != np.float32 or not np.isfinite(logits).all()
            or bits.shape != (N_BITS,) or not np.issubdtype(bits.dtype, np.integer) or len(np.unique(bits)) != N_BITS
            or source["output_rows"] != STRICT_ROWS or source["sha256"] != STRICT_PAYLOAD_SHA):
        raise ValueError("Strict candidate payload, C34 fingerprint coordinates or stock roster changed")
    chem_path, = (p for p in inputs.rglob("chem.py") if p.parent.name == "casmi"
                  and ASSETS.split("/")[1] in p.parts and "casmi26-v3-models" in p.parts)
    chem_pin = cache["source"]["runtime_source_sha256"]["chem.py"]
    if digest(chem_path) != chem_pin or rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Changed original C34 chemistry source or competition RDKit version")
    sys.path.insert(0, str(chem_path.parent.parent))
    from casmi import chem

    if bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS:
        raise ValueError("The selected C34 coordinates fall outside the published fingerprint layout")
    cfg = dict(scope="physical", base_inputs=pins, **pins)
    groups, primary, feature_pin = load_query_features(cfg, cache, ids)
    fit, fit_proof = load_fit(cfg)
    indexes = {q: i for i, q in enumerate(ids)}
    routes = defaultdict(list)
    ammonium = [q for q in ids if primary[q] == AMMONIUM]
    donors, weights = {}, {}
    for q in ammonium:
        mass = masses[indexes[q]]
        possible = [(abs(mass - masses[indexes[other]]), other) for other, ion in groups
                    if other != q and ion == AMMONIUM]
        distance, donor = min(possible, default=(float("inf"), None))
        donors[q] = (donor, float(distance)) if distance <= WRONG_MAX_DA else (None, None)
        donor = donors[q][0]
        wrong = groups[donor, AMMONIUM][1] if donor is not None else None
        weights[q] = weights_for(AMMONIUM, groups[q, AMMONIUM][1], wrong, fit)
        for formula in sorted({f for values in proposals[q].values() for f in values}):
            routes[formula].append(q)
    paired_wrong = sum(donor is not None for donor, _ in donors.values())
    if len(ammonium) != NH4_CASES or paired_wrong != PAIRED_CASES or not routes:
        raise ValueError("The blind ammonium roster or frozen wrong-spectrum pairing changed")

    identify = identity_function()
    scores = {q: defaultdict(dict) for q in ammonium}
    residual_bits = bits[fit["bit_columns"]]
    routed = scored = dots = 0
    for formula, queries in routes.items():
        rows = candidates.pop(formula, ())
        query_indices = [indexes[q] for q in queries]
        literals, mass, base, sampled = formula_features(rows, formula, logits[query_indices], bits, residual_bits, chem)
        routed += len(rows)
        scored += len(literals)
        dots += len(literals) * len(queries)
        positions = np.arange(len(literals))
        for i, q in enumerate(queries):
            target = masses[query_indices[i]]
            native = positions[np.fromiter((within_native(value, target) for value in mass), dtype=bool, count=len(mass))]
            for view, chosen in zip(VIEWS, (positions, native), strict=True):
                # A formula's 101st identity cannot enter the merged top 100: 100 distinct better identities precede it.
                scores[q][formula][view] = formula_ranking(base[i], sampled, chosen, weights[q], literals, identify)
        print(json.dumps(dict(formula=formula, routed_literals=routed, scored_literals=scored, c34_dot_products=dots)),
              flush=True)
    if not scored:
        raise ValueError("No scoreable literals survived the complete blind ammonium routes")

    rankings = {}
    for q in ammonium:
        arms = {}
        for arm, formulas in proposals[q].items():
            views = {}
            for view in VIEWS:
                methods = {}
                for method in METHODS:
                    if method == "wrong_spectrum_residual" and donors[q][0] is None:
                        methods[method] = None
                        continue
                    merged = ((r["full_score"], r["source_ordinal"], r["smiles"])
                              for formula in formulas for r in scores[q][formula][view][method])
                    ranked, _ = best_unique(merged, identify)
                    names = [row["smiles"] for row in ranked]
                    methods[method] = dict(full_top100=ranked, lots_top25=names[:STOCK_LIMIT],
                                           stock_head20_new5=conservative(stock[q], names, identify))
                views[view] = methods
            arms[arm] = views
        donor, distance = donors[q]
        rankings[q] = dict(donor=donor, donor_distance_da=distance, arms=arms)

    ranked_pin = emit(out / PREDICTIONS, rankings)
    manifest = dict(status="sealed", cases=len(ammonium), paired_wrong_cases=paired_wrong,
                    predictions_sha256=ranked_pin, inputs=pins, stock_ref=C34, stock_payload_sha256=stock_pin,
                    source_file_sha256=source["sha256"], source_raw_tsv_sha256=source["raw_tsv_sha256"],
                    source_rows=source["output_rows"], cache_array_sha256=cache["logits_sha256"],
                    query_feature_array_sha256=feature_pin, fit_evidence=fit_proof, full_bits=N_BITS,
                    native_ppm=PPM, original_chemistry_sha256=chem_pin, routed_formulas=len(routes),
                    routed_literals=routed, scoreable_literals=scored, c34_dot_products=dots,
                    unscoreable_literals=routed - scored, total_seconds=monotonic() - started, policy=POLICY)
    emit(out / PREDICTION_SEAL, manifest)
    print(json.dumps({k: manifest[k] for k in ("status", "cases", "paired_wrong_cases", "scoreable_literals")}), flush=True)


def frozen_pins():
    def receipt(stem, date="2026-11-28"):
        return json.loads((REFS / f"075-{stem}-{date}.json").read_bytes())

    strict = receipt("e18057-pubchem-direct-rank", "2026-11-29")
    proposal = receipt("e180-los-blind-formula-prefix")
    cache = receipt("e18057-c34-query-cache")
    stock = receipt("0511-e18057-confirmation")
    fit = receipt("e180-native-adduct-ammonium-fit")
    features = receipt("e18057-native-query-features")
    training = receipt("e180-native-fpnet-features-full")
    decoys = receipt("e180-native-adduct-pubchem-decoy-pool")
    coverage = receipt("e18057-native-ammonium-coverage")
    resolved, fitted, feature, pairing = strict["resolve"], fit["result"], features["result"], coverage["result"]
    model_ions = (*residual.IONS, residual.AMMONIUM)
    pins = dict(strict_ref=strict["resolve_ref"], strict_seal=strict["resolve_pin"],
                cache_ref=cache["cache"], cache=cache["seal_sha256"],
                proposal_ref=proposal["proposal"], proposal=proposal["proposal_seal_sha256"], c34=reference.C34_SEAL,
                fit_ref=fit["fit"], fit=fit["result_sha256"], query_ref=features["feature"], query=features["result_sha256"])
    exact = (
        (pins["strict_ref"], pins["strict_seal"], "enveda-075-pubchem-e18057-direct-resolve"),
        (pins["cache_ref"], pins["cache"], "enveda-075-e18057-c34-query-cache"),
        (pins["proposal_ref"], pins["proposal"], "enveda-075-los-blind-formula-proposals"),
        (reference.C34, pins["c34"], "enveda-075-0511-e18057-confirmation"),
        (pins["fit_ref"], pins["fit"], "enveda-075-e180-native-ammonium-probe"),
        (pins["query_ref"], pins["query"], "enveda-075-e18057-native-query-features"),
    )
    if any(not re.fullmatch(rf"{reference.OWNER}/{slug}/[1-9][0-9]*", ref)
           or not re.fullmatch(r"[0-9a-f]{64}", pin) for ref, pin, slug in exact):
        raise ValueError("Use exact sealed versions of each blind input and fitted model")
    if (resolved["status"] != "resolved" or resolved["output_rows"] != 856464 or not resolved["output_complete"]
            or resolved["corpus_sha256"] != full.CORPUS_SHA or resolved["input"]["proposal_seal_sha256"] != pins["proposal"]
            or proposal["proposal_status"] != "COMPLETE" or cache["status"] != "SEALED" or cache["cache_status"] != "COMPLETE"
            or stock["gpu"]["status"] != "COMPLETE" or stock["gpu"]["ref"] != reference.C34
            or stock["gpu"]["seal_sha256"] != pins["c34"] or stock["blind_manifest_sha256"] != reference.QUERY_MANIFEST
            or features["status"] != "SEALED" or features["feature_status"] != "COMPLETE" or feature["status"] != "sealed"
            or (feature["inputs"]["cache"], feature["inputs"]["cache_sha256"]) != (pins["cache_ref"], pins["cache"])
            or fit["status"] != "SCORED" or fit["fit_status"] != "COMPLETE" or set(fitted["validation_by_adduct"]) != set(model_ions)
            or (fitted["feature_ref"], fitted["feature_pin"]) != (training["feature"], training["result_sha256"])
            or (fitted["candidate_ref"], fitted["candidate_pin"]) != (decoys["job"], decoys["report_sha256"])
            or training["result"]["base_bits_sha256"] != reference.BIT_PIN
            or training["result"]["feature_refs"]["anchor"] != pins["cache_ref"]
            or coverage["status"] != "SEALED" or coverage["census_status"] != "COMPLETE" or pairing["status"] != "sealed"
            or (pairing["features"], pairing["feature_sha256"]) != (pins["query_ref"], pins["query"])
            or (pairing["cache"], pairing["cache_sha256"]) != (pins["cache_ref"], pins["cache"])
            or (pairing["ammonium_dominant"], pairing["dominant_paired"], pairing["mass_tolerance_da"])
                != (NH4_CASES, PAIRED_CASES, residual.WRONG_MAX_DA)):
        raise ValueError("The strict resolution, blind query features, stock and independent fit receipts must agree")
    residual.fit_directions(fitted)
    return pins, model_ions, resolved


def build(out):
    pins, model_ions, resolved = frozen_pins()
    stock_names = ("ASSETS", "C34", "C34_SEAL", "QUERY_MANIFEST", "QUERY_PIN", "ARRAY", "BIT_PIN", "N_BITS", "SEAL",
                   "E180_PINS", "PROPOSAL_FILE", "PROPOSAL_SEAL", "CASES", "ARMS", "VIEWS", "FULL_LIMIT", "STOCK_LIMIT",
                   "STOCK_HEAD", "PPM", "STOCK_FILE")
    source_names = ("CORPUS_SHA", "MAX_CID", "SOURCE_ROWS", "HEADER", "MAX_ROW_BYTES", "OUTPUT", "STRICT_SEAL_FILE")
    residual_names = ("AMMONIUM", "WRONG_MAX_DA", "EMBEDDING_COLUMNS", "FINGERPRINT_COLUMNS", "QUERY_ARCHIVE_IONS",
                      "QUERY_FEATURES", "QUERY_SEAL", "FIT_RESULT", "WEIGHTS", "METHODS")
    constants = {name: getattr(module, name) for module, names in (
        (reference, stock_names), (full, source_names), (residual, residual_names)) for name in names}
    constants.update(IONS=model_ions, STRICT_ROWS=resolved["output_rows"], STRICT_PAYLOAD_SHA=resolved["sha256"],
                     NH4_CASES=NH4_CASES, PAIRED_CASES=PAIRED_CASES, PREDICTIONS=PREDICTIONS,
                     PREDICTION_SEAL=PREDICTION_SEAL, POLICY=POLICY)
    methods = (full.DigestReader, reference.frozen_inputs, full.read_candidates, reference.original_stock,
               reference.within_native, reference.conservative, reference.best_unique, residual.fit_directions,
               residual.load_fit, residual.load_query_features, residual.weights_for, listwise_scores,
               formula_features, formula_ranking, rank_full_ammonium)
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    identity = ("from collections import Counter\nfrom functools import lru_cache\n"
                + functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"]))
    code = "\n\n".join((
        "import io,json,math,os,re,subprocess,sys,tempfile\nfrom hashlib import sha256\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{k}={v!r}" for k, v in constants.items()),
        helpers, *(getsource(method) for method in methods),
        "with tempfile.TemporaryDirectory(prefix='pubchem-native-ammonium-') as tmp:\n"
        f"    Path(tmp,'official_identity.py').write_text({identity!r})\n    sys.path.insert(0,tmp)\n"
        f"    rank_full_ammonium(out,{pins!r})\n",
    ))
    compile(code, SLUG, "exec")
    compile(identity, "official_identity.py", "exec")
    mounts = [pins[key] for key in ("strict_ref", "cache_ref", "proposal_ref", "fit_ref", "query_ref")] + [reference.C34]
    metadata = dict(id=f"{reference.OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=False, enable_internet=False,
                    docker_image=common["IMAGE"], kernel_sources=mounts, competition_sources=[],
                    dataset_sources=[reference.ASSETS + "/9", common["WHEEL"]])
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(code)
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), mounts=mounts, inputs=pins,
                outputs=[PREDICTIONS, PREDICTION_SEAL])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    print(json.dumps(build(**vars(parser.parse_args()))))
