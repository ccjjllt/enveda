"""Package a blind, fixed-slate E18057 transfer of the native-adduct FPNet residual."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
import math
from pathlib import Path
import re
from runpy import run_path
import sys

from native_adduct_ammonium_probe import AMMONIUM
from native_adduct_listwise_probe import EMBEDDING_COLUMNS, FINGERPRINT_COLUMNS, IONS, WRONG_MAX_DA


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
import los_full_fingerprint_rerank as upstream
from native_adduct_blind_query_features import ARRAY as QUERY_FEATURES, MANIFEST as QUERY_SEAL
from real_trace_build import functions


OWNER = "jiyujia"
SLUG = "enveda-075-e18057-native-residual"
QUERY_ARCHIVE_IONS = IONS
FIT_RESULT = "native_adduct_listwise_result.json"
WEIGHTS = "native_adduct_listwise_weights.npz"
PREDICTIONS = "e18057_native_residual_predictions.json"
PREDICT_SEAL = "e18057_native_residual_seal.json"
RESULT = "e18057_native_residual_result.json"
ROWS = "e18057_native_residual_rows.csv"
METHODS = ("c34", "adduct_prior", "spectral_residual", "wrong_spectrum_residual")
SLATES = ("lots_top25", "stock_head20_new5")
POLICY = (
    "Keep the original C34 top-25 membership and every formula slot per query, proposal arm, and mass view. "
    "For the hybrid, keep the original stock head and every stock member in its original slot. A query uses its "
    "most observed adduct with lexical ties. Only ions represented in that fit may receive a residual. "
    "Within each movable same-formula block, retain archived all-query C34 scores as the common base and use "
    "the trained centering, score standardization, embedding projection, and signed bit correction. "
    "Equal adjusted scores retain the original rank. The wrong-spectrum arm uses the closest different query "
    "with the same observed ion within the training control's 10 Da bound, while keeping the real C34 base. "
    "This transfer cannot add a hit to the fixed top 25. The prefix scope only audits replay with no weights."
)


def fit_directions(report):
    values = {
        "prior_vs_c34": report["validation"]["adduct_prior"]["delta_mrr"],
        "spectral_vs_c34": report["validation"]["spectral_residual"]["delta_mrr"],
        "spectral_vs_prior": report["validation"]["spectral_vs_prior"]["delta_mrr"],
        "actual_vs_wrong": report["paired_wrong_spectrum"].get("actual_vs_wrong", {}).get("delta_mrr"),
    }
    observed = [values[k] for k in ("prior_vs_c34", "spectral_vs_c34", "spectral_vs_prior")]
    if values["actual_vs_wrong"] is not None:
        observed.append(values["actual_vs_wrong"])
    if report["status"] != "scored" or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in observed):
        raise ValueError("Use a fully scored fit with finite validation results")
    return values


def load_fit(cfg):
    import numpy as np

    if cfg["scope"] == "engineering_prefix":
        if cfg.get("fit") or cfg.get("fit_ref"):
            raise ValueError("The engineering prefix may only exercise the coefficient-free replay")
        return None, None
    path = mounted(cfg["fit_ref"].split("/")[1], FIT_RESULT)
    report = checked(path, cfg["fit"])
    directions = fit_directions(report)
    if (report["negative_budget"] != 16 or report["fitted_bit_columns"] != FINGERPRINT_COLUMNS
            or report["spectral_projection_dimensions"] != EMBEDDING_COLUMNS):
        raise ValueError("The coefficient archive must match the fixed native-adduct training design")
    path = path.with_name(WEIGHTS)
    if digest(path) != report["hashes"][WEIGHTS]:
        raise ValueError("Native-adduct coefficients differ from the scored validation run")
    with np.load(path, allow_pickle=False) as raw:
        fit = {name: raw[name] for name in ("bit_columns", "mean", "axes", "std", "bias_only_weights", "residual_weights")}
        if raw["adducts"].tolist() != list(IONS):
            raise ValueError("Changed trained ion order")
    n, k = len(IONS), EMBEDDING_COLUMNS
    shapes = {"bit_columns": (FINGERPRINT_COLUMNS,), "mean": (1024,), "axes": (1024, k), "std": (k,),
              "bias_only_weights": (n, FINGERPRINT_COLUMNS), "residual_weights": (n+k, FINGERPRINT_COLUMNS)}
    cols = fit["bit_columns"]
    if (any(a.shape != shapes[name] or not np.isfinite(a).all() for name, a in fit.items())
            or not np.issubdtype(cols.dtype, np.integer) or len(np.unique(cols)) != len(cols)
            or cols.min() < 0 or cols.max() >= N_BITS or (fit["std"] <= 0).any()):
        raise ValueError("Malformed native-adduct coefficient layout")
    return fit, dict(weights_sha256=report["hashes"][WEIGHTS], validation_directions=directions)


def load_query_features(cfg, cache, ids):
    import numpy as np

    path = mounted(cfg["query_ref"].split("/")[1], QUERY_SEAL)
    seal = checked(path, cfg["query"])
    if (seal["status"] != "sealed" or seal["queries"] != len(ids) or seal["spectra"] != 201
            or seal["inputs"]["cache"] != cfg["base_inputs"]["cache_ref"]
            or seal["inputs"]["cache_sha256"] != cfg["base_inputs"]["cache"]
            or seal["source"] != cache["source"] or seal["ions"] != list(QUERY_ARCHIVE_IONS)):
        raise ValueError("Native groups and original C34 query vectors must use the same anonymous spectra and models")
    path = path.with_name(QUERY_FEATURES)
    if digest(path) != seal["feature_array_sha256"]:
        raise ValueError("Changed native-adduct query vectors")
    with np.load(path, allow_pickle=False) as data:
        observed, used = data["observed_count"], data["used_count"]
        groups = list(zip(data["molecule_id"].tolist(), data["adduct"].tolist(), strict=True))
        logits, embedding = data["group_logits"], data["embedding"]
    n = len(groups)
    if (n != seal["measured_ion_groups"] or len(set(groups)) != n or set(q for q, _ in groups) != set(ids)
            or observed.shape != (n,) or used.shape != (n,) or observed.sum() != seal["spectra"]
            or not np.issubdtype(observed.dtype, np.integer) or not np.issubdtype(used.dtype, np.integer)
            or (observed <= 0).any() or not np.array_equal(used, np.minimum(observed, 16))
            or logits.shape != (n, N_BITS) or embedding.shape != (n, 1024)
            or not np.isfinite(logits).all() or not np.isfinite(embedding).all()):
        raise ValueError("Incomplete measured-ion feature archive")
    group_arrays = {pair: (int(observed[i]), embedding[i]) for i, pair in enumerate(groups)}
    primaries = {q: min((a for x, a in groups if x == q), key=lambda a: (-group_arrays[q, a][0], a)) for q in ids}
    if sum(a in QUERY_ARCHIVE_IONS for a in primaries.values()) != seal["supported_dominant_queries"]:
        raise ValueError("Dominant measured ion selection differs from the frozen roster")
    return group_arrays, primaries, seal["feature_array_sha256"]


def reference_slates(cfg):
    path = mounted(cfg["base_ref"].split("/")[1], RERANK_SEAL)
    reference = checked(path, cfg["base"])
    source, shortlist = load_shortlist(cfg["base_inputs"])
    stock, stock_pin = original_stock()
    if (reference["status"] != "sealed" or reference["control"] or reference["cases"] != CASES
            or reference["native_ppm"] != PPM or reference["inputs"] != cfg["base_inputs"]
            or reference["full_bits"] != N_BITS or reference["shortlist_sha256"] != source["shortlist_sha256"]
            or reference["stock_payload_sha256"] != stock_pin or source["inputs"] != cfg["candidate_source"]):
        raise ValueError("Require the original full fingerprint order within the exact candidate scope")
    base = checked(path.with_name(RERANK_FILE), reference["rankings_sha256"])
    if not (base.keys() == stock.keys() == shortlist.keys()):
        raise ValueError("Full fingerprint, formula mapping, and stock query rosters differ")
    return base, shortlist, stock, reference


def baseline_slots(record, coarse, formulas, stock, identify):
    ranked = record["full_top100"]
    literal = [r["smiles"] for r in ranked]
    indexed = {r["smiles"]: r for r in coarse}
    keys = {identify(s) for s in literal}
    if (None in keys or len(keys) != len(literal) or len(literal) > FULL_LIMIT
            or any(r["smiles"] not in indexed or r["source_ordinal"] != indexed[r["smiles"]]["source_ordinal"]
                   or indexed[r["smiles"]]["formula"] not in formulas or not math.isfinite(r["full_score"]) for r in ranked)
            or ranked != sorted(ranked, key=lambda r: (-r["full_score"], r["source_ordinal"], r["smiles"]))
            or record["lots_top25"] != literal[:STOCK_LIMIT]
            or record["stock_head20_new5"] != conservative(stock, literal, identify)):
        raise ValueError("Original C34 top 25 membership or formula route changed")
    slots = {s: indexed[s]["formula"] for s in literal}
    scores = {r["smiles"]: r["full_score"] for r in ranked}
    return slots, scores


def movable_slots(name, slate, formulas, stock, identify):
    from collections import defaultdict

    slots = defaultdict(list)
    reserved = {identify(s) for s in stock} if name == "stock_head20_new5" else set()
    for i, literal in enumerate(slate):
        if name == "stock_head20_new5" and (i < STOCK_HEAD or identify(literal) in reserved):
            continue
        slots[formulas[literal]].append(i)
    return [tuple(positions) for positions in slots.values() if len(positions) > 1]


def formula_permutation(base, ordered, slots):
    if ordered is None or len(ordered) != len(base):
        return False
    movable = {i for block in slots for i in block}
    return (all(a == b for i, (a, b) in enumerate(zip(base, ordered, strict=True)) if i not in movable)
            and all(sorted(base[i] for i in block) == sorted(ordered[i] for i in block) for block in slots))


def weights_for(ion, embedding, wrong_embedding, fit):
    import numpy as np

    i = IONS.index(ion)
    residual = fit["residual_weights"]
    prior = fit["bias_only_weights"][i]

    def correction(view):
        x = np.clip(((view - fit["mean"]) @ fit["axes"]) / fit["std"], -5., 5.)
        return residual[i] + x @ residual[len(IONS):]

    return prior, correction(embedding), correction(wrong_embedding) if wrong_embedding is not None else None


def reorder(base, slots, scores, fingerprint, weights, paired):
    import numpy as np

    methods = {k: list(base) for k in METHODS}
    if not paired:
        methods["wrong_spectrum_residual"] = None
    if weights is None:
        return methods
    for block in slots:
        members = [base[i] for i in block]
        score = np.asarray([scores[s] for s in members], dtype=np.float32)
        standard = (score - score.mean()) / max(1e-6, score.std())
        raw = np.stack([fingerprint(s) for s in members]).astype(np.float32)
        raw -= raw.mean(axis=0)
        for name, vector in zip(METHODS[1:], weights, strict=True):
            if vector is None:
                continue
            order = np.argsort(-(standard + raw @ vector), kind="stable")
            for i, j in zip(block, order, strict=True):
                methods[name][i] = members[j]
    return methods


def predict(out, cfg):
    from functools import lru_cache

    import numpy as np
    from rdkit import RDLogger, rdBase
    from official_identity import identity_function

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Native transfer requires the competition RDKit")
    base, shortlist, stock, reference = reference_slates(cfg)
    ids, _, bits, masses, formulas, cache = frozen_inputs(cfg["base_inputs"])
    if set(ids) != set(base):
        raise ValueError("C34 query roster differs from candidate ranks")
    groups, primaries, feature_pin = load_query_features(cfg, cache, ids)
    fit, fit_proof = load_fit(cfg)
    if fit is not None:
        chem, = (p for p in Path("/kaggle/input").rglob("chem.py") if p.parent.name == "casmi"
                 and ASSETS.split("/")[1] in p.parts and "casmi26-v3-models" in p.parts)
        chem_pin = cache["source"]["runtime_source_sha256"]["chem.py"]
        if digest(chem) != chem_pin or reference["original_chemistry_sha256"] != chem_pin:
            raise ValueError("Changed exact C34 chemistry")
        sys.path.insert(0, str(chem.parent.parent))
        from casmi import chem as native

        columns = bits[fit["bit_columns"]]

        @lru_cache(maxsize=None)
        def fingerprint(smiles):
            fp = native.raw_fingerprint(smiles)
            if fp is None or fp.shape != (native.FP_RAW_BITS,) or fp.dtype != np.uint8:
                raise ValueError("A shortlisted candidate no longer yields the exact C34 bit basis")
            return fp[columns]
    else:
        fingerprint = None
    identify = identity_function()
    mass = dict(zip(ids, masses, strict=True))
    annotations, predictions = {}, {}
    for q in ids:
        ion = primaries[q]
        active = ion in IONS
        donor, distance = None, None
        if active:
            options = [(abs(mass[q] - mass[other]), other) for other, a in groups if other != q and a == ion]
            if options and min(options)[0] <= WRONG_MAX_DA:
                distance, donor = min(options)
        weights = None
        if fit is not None and active:
            wrong = groups[donor, ion][1] if donor is not None else None
            weights = weights_for(ion, groups[q, ion][1], wrong, fit)
        annotations[q] = dict(adduct=ion, supported=active, donor=donor, donor_distance_da=distance)
        predictions[q] = {}
        if base[q].keys() != set(ARMS) or any(v.keys() != set(VIEWS) for v in base[q].values()):
            raise ValueError("Changed original proposal-arm roster")
        for arm in ARMS:
            predictions[q][arm] = {}
            for view in VIEWS:
                record = base[q][arm][view]
                slots, scores = baseline_slots(record, shortlist[q][arm], formulas[q][arm], stock[q], identify)
                result = {}
                for name in SLATES:
                    original = record[name]
                    movable = movable_slots(name, original, slots, stock[q], identify)
                    methods = reorder(original, movable, scores, fingerprint, weights, donor is not None)
                    if any(value is not None and not formula_permutation(original, value, movable) for value in methods.values()):
                        raise ValueError("A residual crossed a fixed formula slot or changed membership")
                    result[name] = methods
                predictions[q][arm][view] = result
    checksum = emit(out / PREDICTIONS, dict(queries=annotations, predictions=predictions))
    emit(out / PREDICT_SEAL, dict(status="sealed", inputs=cfg, rows=CASES, predictions_sha256=checksum,
                                 feature_array_sha256=feature_pin, fit_evidence=fit_proof,
                                 supported_queries=sum(v["supported"] for v in annotations.values()),
                                 paired_wrong_queries=sum(v["donor"] is not None for v in annotations.values()), policy=POLICY))


def statistics(rows, method, reference):
    import numpy as np

    pairs = [(r[method], r[reference]) for r in rows if r[method] is not None and r[reference] is not None]
    if not pairs:
        return dict(cases=0)
    new, old = np.asarray(pairs).T
    rr = np.divide(1., new, out=np.zeros(len(pairs)), where=new != 0)
    baseline = np.divide(1., old, out=np.zeros(len(pairs)), where=old != 0)
    delta = rr - baseline
    draws = np.random.default_rng(20261128).integers(0, len(pairs), (5000, len(pairs)))
    return dict(cases=len(pairs), mrr25=float(rr.mean()), delta_mrr25=float(delta.mean()),
                paired_scaffold_ci95=np.quantile(delta[draws].mean(1), [.025, .975]).tolist(),
                cutoffs={k: dict(hits=int(((new > 0) & (new <= k)).sum()),
                                 gained=int(((new > 0) & (new <= k) & ((old == 0) | (old > k))).sum()),
                                 lost=int(((old > 0) & (old <= k) & ((new == 0) | (new > k))).sum())) for k in (1, 5, 25)})


def grade(out, cfg):
    import csv

    import pyarrow.parquet as pq
    from official_identity import identity_function

    path = mounted(cfg["prediction_ref"].split("/")[1], PREDICT_SEAL)
    seal = checked(path, cfg["prediction"])
    blind = checked(path.with_name(PREDICTIONS), seal["predictions_sha256"])
    pins = seal["inputs"]
    if (seal["status"] != "sealed" or seal["rows"] != CASES or pins != cfg["predict_inputs"]
            or bool(seal["fit_evidence"]) != (pins["scope"] == "physical")):
        raise ValueError("Require an independently frozen blind transfer on the same exact inputs")
    base, shortlist, stock, _ = reference_slates(pins)
    path = mounted(cfg["label_ref"].split("/")[1], "labels.parquet")
    if digest(path) != cfg["labels"]:
        raise ValueError("Changed independent E18057 labels")
    table = pq.read_table(path, columns=["molecule_id", "truth_smiles", "truth_key", "heavy", "generic_murcko"])
    labels = {r["molecule_id"]: r for r in table.to_pylist()}
    if (table.num_rows != CASES or len(labels) != CASES or len({r["generic_murcko"] for r in labels.values()}) != CASES
            or not (labels.keys() == base.keys() == blind["queries"].keys() == blind["predictions"].keys())):
        raise ValueError("External truth, distinct scaffold, and blind prediction rosters differ")
    identify = identity_function()
    rows = []
    for q, label in sorted(labels.items()):
        truth = (label["truth_key"], tuple(tuple(pair) for pair in json.loads(label["heavy"])))
        if identify(label["truth_smiles"]) != truth:
            raise ValueError("Archived label does not bind to the competition identity")
        route = blind["queries"][q]
        donor = route["donor"]
        if donor is not None and (labels[donor]["generic_murcko"] == label["generic_murcko"] or donor == q):
            raise ValueError("The independently scored wrong spectrum shares the query scaffold")
        for arm in ARMS:
            formulas = {r["smiles"]: r["formula"] for r in shortlist[q][arm]}
            for view in VIEWS:
                for name in SLATES:
                    original = base[q][arm][view][name]
                    replay = blind["predictions"][q][arm][view][name]
                    slots = movable_slots(name, original, formulas, stock[q], identify)
                    moves = {m: sum(a != b for a, b in zip(original, r)) if r is not None else None for m, r in replay.items()}
                    if (replay.keys() != set(METHODS) or replay["c34"] != original
                            or (replay["wrong_spectrum_residual"] is None) != (donor is None)
                            or (pins["scope"] == "engineering_prefix" or not route["supported"]) and any(moves.values())
                            or any(value is not None and not formula_permutation(original, value, slots) for value in replay.values())):
                        raise ValueError("Independent top-25 membership, formula slots, or C34 verification failed")
                    ranks = {k: first_rank(value, truth, identify) if value is not None else None for k, value in replay.items()}
                    rows.append(dict(molecule_id=q, proposal=arm, view=view, slate=name, adduct=route["adduct"],
                                     trained_ion=route["supported"], paired_donor=donor, donor_distance_da=route["donor_distance_da"],
                                     movable_formula_blocks=len(slots), **ranks, **{m + "_slots_changed": n for m, n in moves.items()}))
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for view in VIEWS:
            result[arm][view] = {}
            for name in SLATES:
                cases = [r for r in rows if (r["proposal"], r["view"], r["slate"]) == (arm, view, name)]
                groups = dict(all=cases, trained_ions=[r for r in cases if r["trained_ion"]],
                              paired=[r for r in cases if r["paired_donor"] is not None])
                groups.update({ion: [r for r in cases if r["adduct"] == ion] for ion in IONS})
                result[arm][view][name] = {k: dict(
                    versus_c34={m: statistics(rs, m, "c34") for m in METHODS},
                    spectral_vs_prior=statistics(rs, "spectral_residual", "adduct_prior"),
                    actual_vs_wrong=statistics(rs, "spectral_residual", "wrong_spectrum_residual"),
                    cases_with_movable_formula_blocks=sum(r["movable_formula_blocks"] > 0 for r in rs),
                    lists_changed={m: sum(bool(r[m + "_slots_changed"]) for r in rs) for m in METHODS}) for k, rs in groups.items()}
    table = out / ROWS
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    emit(out / RESULT, dict(status="scored", cases=len(labels), score_scope=pins["scope"], model_ions=IONS,
                            prediction_sha256=cfg["prediction"],
                            labels_sha256=cfg["labels"], rows_sha256=digest(table), fixed_membership=True, summaries=result,
                            scope="External E18057 fixed-slate experiment. The engineering prefix has no fitted residual."))


def build(stage, out, scope, candidate_receipt=None, query_ref=None, query_seal=None, fit_receipt=None,
          prediction_ref=None, prediction_seal=None):
    def receipt(stem):
        return json.loads((ROOT / f"data/references/075-{stem}-2026-11-28.json").read_bytes())

    def exact(ref, pin):
        if not (re.fullmatch(r"jiyujia/[\w-]+/[1-9]\d*", ref or "") and re.fullmatch(r"[0-9a-f]{64}", pin or "")):
            raise ValueError("Each private Kaggle source requires an exact version and SHA-256 seal")

    model_ions = IONS
    if scope == "engineering_prefix":
        if candidate_receipt is not None or fit_receipt is not None:
            raise ValueError("Use only the frozen prefix and no fitted weights for the engineering scope")
        raw = receipt("e180-los-full-fingerprint")
        base_ref, base_pin = raw["prediction"], raw["prediction_seal_sha256"]
        base_inputs = raw["prediction_seal"]["inputs"]
        candidate_source = raw["result"]["shortlist_input_scope"]
        if raw["status"] != "SCORED" or "los-prefix-formula-candidates" not in candidate_source["candidate_ref"]:
            raise ValueError("Expected the original engineering prefix score")
        fit_ref = fit_pin = None
    else:
        if candidate_receipt is None or fit_receipt is None:
            raise ValueError("Physical transfer requires a verified real candidate receipt and actual fitted result")
        raw = json.loads(candidate_receipt.read_bytes())
        base_ref, base_pin = raw["predict"], raw["predict_seal_sha256"]
        base_inputs = raw["predict_seal"]["inputs"]
        candidate_source = raw["merge_seal"]["inputs"]
        partitions = candidate_source.get("candidate_sources", [])
        if (raw["predict_status"] != "COMPLETE" or not partitions
                or any(not re.fullmatch(r"jiyujia/enveda-075-los-resolve-[\w-]+/[1-9]\d*", p["candidate_ref"])
                       for p in partitions)):
            raise ValueError("Real transfer requires an actual sealed strict LOTS physical candidate partition")
        fit = json.loads(fit_receipt.read_bytes())
        fit_ref, fit_pin = fit["fit"], fit["result_sha256"]
        if fit["status"] != "SCORED" or fit["fit_status"] != "COMPLETE":
            raise ValueError("Require an actual scored frozen fit")
        result = fit["result"]
        fitted_adducts = set(result["validation_by_adduct"])
        if fitted_adducts == set(IONS) | {AMMONIUM}:
            model_ions = (*IONS, AMMONIUM)
        elif fitted_adducts != set(IONS):
            raise ValueError("Use the frozen three- or four-adduct comparison")
        fit_directions(result)
        features = receipt("e180-native-fpnet-features-full")
        decoys = receipt("e180-native-adduct-pubchem-decoy-pool")
        if ((result["feature_ref"], result["feature_pin"], result["candidate_ref"], result["candidate_pin"]) !=
                (features["feature"], features["result_sha256"], decoys["job"], decoys["report_sha256"])
                or features["result"]["base_bits_sha256"] != upstream.BIT_PIN
                or features["result"]["feature_refs"]["anchor"] != base_inputs["cache_ref"]):
            raise ValueError("The actual fit and the external replay must share the isolated training and C34 bit sources")
        exact(fit_ref, fit_pin)
    for ref, pin in ((base_ref, base_pin), (base_inputs["shortlist_ref"], base_inputs["shortlist"]), (query_ref, query_seal)):
        exact(ref, pin)
    if not query_ref.startswith(f"{OWNER}/enveda-075-e18057-native-query-features/"):
        raise ValueError("Use the independent blind E18057 native feature notebook")
    if base_inputs["control"]:
        raise ValueError("Use a sealed genuine LOTS prediction")
    cfg = dict(scope=scope, model_ions=list(model_ions), base_ref=base_ref, base=base_pin,
               base_inputs=base_inputs, candidate_source=candidate_source,
               query_ref=query_ref, query=query_seal, fit_ref=fit_ref, fit=fit_pin)
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    identity = ("from collections import Counter\nfrom functools import lru_cache\n" +
                functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"]))
    names = ("ASSETS", "ARRAY", "BIT_PIN", "C34", "C34_SEAL", "CASES", "CONTROL_FILES", "E180_PINS", "N_BITS", "SEAL",
             "QUERY_MANIFEST", "QUERY_PIN", "PROPOSAL_FILE", "PROPOSAL_SEAL", "ARMS", "VIEWS", "FULL_LIMIT", "STOCK_LIMIT",
             "STOCK_HEAD", "PPM", "STOCK_FILE", "SHORTLIST_FILES", "RERANK_FILE", "RERANK_SEAL")
    local = ("EMBEDDING_COLUMNS", "FINGERPRINT_COLUMNS", "QUERY_ARCHIVE_IONS", "WRONG_MAX_DA", "QUERY_FEATURES", "QUERY_SEAL",
             "FIT_RESULT", "WEIGHTS", "PREDICTIONS", "PREDICT_SEAL", "RESULT", "ROWS", "METHODS", "SLATES", "POLICY")
    constants = [*(f"{k}={getattr(upstream, k)!r}" for k in names), *(f"{k}={globals()[k]!r}" for k in local), f"IONS={model_ions!r}"]
    methods = [upstream.original_stock, upstream.load_shortlist, upstream.conservative, reference_slates, movable_slots, formula_permutation]
    mounts = [upstream.C34, base_ref, base_inputs["shortlist_ref"]]
    datasets = [common["WHEEL"]]
    if stage == "predict":
        if prediction_ref or prediction_seal:
            raise ValueError("No grading input may enter the predictor")
        mounts.extend([base_inputs["cache_ref"], base_inputs["proposal_ref"], query_ref])
        if fit_ref is not None:
            mounts.append(fit_ref)
            datasets.append(upstream.ASSETS + "/9")
        methods += [upstream.frozen_inputs, fit_directions, load_fit, load_query_features, baseline_slots, weights_for, reorder, predict]
    else:
        exact(prediction_ref, prediction_seal)
        stock = receipt("0511-e18057-confirmation")
        cfg = dict(predict_inputs=cfg, prediction_ref=prediction_ref, prediction=prediction_seal,
                   label_ref=stock["selection"], labels=stock["labels_sha256"])
        mounts.extend([prediction_ref, cfg["label_ref"]])
        methods += [upstream.first_rank, statistics, grade]
    suffix = "physical" if scope == "physical" else "prefix"
    name = "enveda-075-e18057-nh4-residual" if AMMONIUM in model_ions else SLUG
    slug = f"{name}-{suffix}-{stage}"
    code = "\n\n".join(("import json,math,subprocess,sys,tempfile\nfrom hashlib import sha256\nfrom pathlib import Path\n"
                          "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')", common["METRIC_BOOTSTRAP"],
                          "\n".join(constants), helpers, *(getsource(f) for f in methods),
                          f"with tempfile.TemporaryDirectory(prefix='native-residual-transfer-') as tmp:\n"
                          f"    Path(tmp,'official_identity.py').write_text({identity!r})\n"
                          f"    sys.path.insert(0,tmp)\n    {stage}(out,{cfg!r})\n"))
    compile(code, slug, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                kernel_sources=list(dict.fromkeys(mounts)), dataset_sources=datasets, competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), inputs=cfg)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "grade"))
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--scope", choices=("engineering_prefix", "physical"), required=True)
    cli.add_argument("--candidate-receipt", type=Path)
    cli.add_argument("--query-ref", required=True)
    cli.add_argument("--query-seal", required=True)
    cli.add_argument("--fit-receipt", type=Path)
    cli.add_argument("--prediction-ref")
    cli.add_argument("--prediction-seal")
    print(json.dumps(build(**vars(cli.parse_args()))))
