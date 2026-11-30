"""Transfer the frozen ammonium fragment and four-adduct residual to real E18057 candidate slates."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import native_adduct_fragment_probe as fragment
import native_adduct_residual_transfer as transfer
from native_adduct_ammonium_probe import AMMONIUM


SLUG = "enveda-075-e18057-ammonium-fragment"
FRAGMENT_PRED = "e18057_ammonium_fragment_predictions.json"
FRAGMENT_SEAL = "e18057_ammonium_fragment_seal.json"
FRAGMENT_RESULT = "e18057_ammonium_fragment_result.json"
FRAGMENT_ROWS = "e18057_ammonium_fragment_rows.csv"
FRAGMENT_METHODS = ("c34", "fragment", "residual", "combined",
                    "paired_fragment", "wrong_fragment", "paired_combined", "wrong_combined")
PAIR_METHODS = FRAGMENT_METHODS[4:]
DESIGN = (
    "The 57 E18057 queries, four formula proposals, both original mass views, and each original top-25 slate "
    "use the strict physical LOTS partition. The C34 reference, 20 stock head positions, stock members and every "
    "formula slot are held fixed as applicable. The fitted four-adduct FPNet residual is unchanged. "
    "Only measured dominant ammonium queries are reranked. Fragment evidence uses the same acyclic single-bond "
    "formula losses, measured precursor-relative matching, and neighboring shift subtraction as the original "
    "native validation probe. Fragment fusion gives equal standardized weight to fragment and C34. Combined "
    "gives equal standardized weight to fragment and full residual-adjusted C34. The paired donor is the "
    "closest different query with measured ammonium within 10 Da and usable peaks, with equal scan and peak "
    "budgets. Actual and wrong combined arms share the true embedding so the physical comparison varies only "
    "the fragment peaks. Labels are separate and measure fixed-list recall and within-formula rank independently "
    "when the official isomer and at least one other member share the true formula in the original slate."
)


def fragment_orders(original, blocks, scores, bit_fp, correction, theory, scans, paired_scans):
    import numpy as np

    def standard(values):
        return (values - values.mean()) / max(1e-6, float(values.std()))

    methods = {name: None if name in PAIR_METHODS and paired_scans is None else list(original)
               for name in FRAGMENT_METHODS}
    enabled = nonconstant = 0
    if correction is None:
        return methods, enabled, nonconstant
    for block in blocks:
        members = [original[i] for i in block]
        base = standard(np.asarray([scores[s] for s in members], dtype=np.float32))
        raw = np.stack([bit_fp(s) for s in members]).astype(np.float32)
        raw -= raw.mean(axis=0)
        residual = base + raw @ correction
        ordered_scores = {"residual": residual}
        ions = [theory(s) for s in members]
        if scans and all(v is not None for v in ions) and any(ions):
            support = physical(ions, scans)[1]
            ordered_scores["fragment"] = .5 * (base + standard(support))
            ordered_scores["combined"] = .5 * (standard(residual) + standard(support))
            enabled += 1
            nonconstant += bool(np.ptp(support) > 0)
            if paired_scans is not None:
                for prefix, view in zip(("paired", "wrong"), paired_scans, strict=True):
                    contrast = standard(physical(ions, view)[1])
                    ordered_scores[prefix + "_fragment"] = .5 * (base + contrast)
                    ordered_scores[prefix + "_combined"] = .5 * (standard(residual) + contrast)
        else:
            ordered_scores["combined"] = residual
            if paired_scans is not None:
                ordered_scores["paired_combined"] = ordered_scores["wrong_combined"] = residual
        for name, values in ordered_scores.items():
            for i, j in zip(block, np.argsort(-values, kind="stable"), strict=True):
                methods[name][i] = members[j]
    return methods, enabled, nonconstant


def predict_fragments(out, cfg, proof):
    from collections import defaultdict
    from functools import lru_cache
    from time import monotonic

    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase
    from official_identity import identity_function

    start = monotonic()
    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3" or tuple(IONS) != (*QUERY_ARCHIVE_IONS, AMMONIUM):
        raise ValueError("Require the official chemistry and frozen four-adduct fit")
    base, shortlist, stock, reference = reference_slates(cfg)
    ids, _, bits, masses, formulas, cache = frozen_inputs(cfg["base_inputs"])
    if set(ids) != set(base):
        raise ValueError("Changed E18057 query roster")
    groups, primaries, feature_pin = load_query_features(cfg, cache, ids)
    if cache["source"]["blind"] != proof["blind_ref"] or cache["source"]["query_sha256"] != proof["query_sha256"]:
        raise ValueError("The fixed candidate and fragment acquisitions differ")
    path = mounted(proof["blind_ref"].split("/")[1], "test.parquet")
    if digest(path) != proof["query_sha256"]:
        raise ValueError("Changed exact E18057 anonymous scans")
    columns = ["molecule_id", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    rows = pq.read_table(path, columns=columns).to_pylist()
    scans = defaultdict(list)
    for row in rows:
        scans[row["molecule_id"], row["adduct"]].append(row)
    if scans.keys() != groups.keys() or any(len(s) != groups[k][0] for k, s in scans.items()):
        raise ValueError("The exact archive scans do not reproduce the native feature roster")
    ammonium = {q: clean_views(s) for (q, a), s in scans.items() if a == AMMONIUM}
    fit, fit_proof = load_fit(cfg)
    native_path, = (p for p in Path("/kaggle/input").rglob("chem.py") if p.parent.name == "casmi"
                    and ASSETS.split("/")[1] in p.parts and "casmi26-v3-models" in p.parts)
    chem_pin = digest(native_path)
    if chem_pin != cache["source"]["runtime_source_sha256"]["chem.py"]:
        raise ValueError("Changed original fingerprint chemistry")
    if chem_pin != reference["original_chemistry_sha256"]:
        raise ValueError("The original candidate rank and residual must share the same bit basis")
    sys.path.insert(0, str(native_path.parent.parent))
    from casmi import chem

    selected = bits[fit["bit_columns"]]

    @lru_cache(maxsize=None)
    def bit_fp(smiles):
        bits_raw = chem.raw_fingerprint(smiles)
        if bits_raw is None or bits_raw.shape != (chem.FP_RAW_BITS,) or bits_raw.dtype != np.uint8:
            raise ValueError("A fixed C34 candidate no longer yields its fingerprint")
        return bits_raw[selected]

    @lru_cache(maxsize=None)
    def theory(smiles):
        cuts = loss_formulas(smiles)
        return losses(cuts, AMMONIUM) if cuts is not None else None

    mass = dict(zip(ids, masses, strict=True))
    identify = identity_function()
    annotations, rankings = {}, {}
    for q in ids:
        active = primaries[q] == AMMONIUM
        views = ammonium[q] if active else []
        options = [(abs(mass[q] - mass[other]), other) for other, s in ammonium.items()
                   if views and s and other != q and abs(mass[q] - mass[other]) <= WRONG_MAX_DA]
        distance, donor = min(options, default=(None, None))
        match_count = matched_peaks = 0
        paired_scans = None
        if donor is not None:
            paired, wrong = [], []
            for left, right in zip(views, ammonium[donor]):
                n = min(len(left[1]), len(right[1]))
                paired.append([left[0], left[1][:n]])
                wrong.append([right[0], right[1][:n]])
                matched_peaks += n
            paired_scans = paired, wrong
            match_count = len(paired)
        correction = weights_for(AMMONIUM, groups[q, AMMONIUM][1], None, fit)[1] if active else None
        annotations[q] = dict(adduct=primaries[q], eligible=active, usable_scans=len(views), donor=donor,
                              donor_distance_da=distance, matched_scans=match_count, matched_peaks=matched_peaks)
        rankings[q] = {}
        for arm in ARMS:
            rankings[q][arm] = {}
            for view in VIEWS:
                record = base[q][arm][view]
                formula, scores = baseline_slots(record, shortlist[q][arm], formulas[q][arm], stock[q], identify)
                slates = {}
                for name in SLATES:
                    original = record[name]
                    blocks = movable_slots(name, original, formula, stock[q], identify)
                    values, enabled, nonconstant = fragment_orders(original, blocks, scores, bit_fp, correction,
                                                                  theory, views, paired_scans)
                    if any(v is not None and not formula_permutation(original, v, blocks) for v in values.values()):
                        raise ValueError("A fragment arm changed original candidates or formula slots")
                    slates[name] = dict(rankings=values, enabled_blocks=enabled, nonconstant_blocks=nonconstant)
                rankings[q][arm][view] = slates
    pin = emit(out / FRAGMENT_PRED, dict(queries=annotations, rankings=rankings))
    emit(out / FRAGMENT_SEAL, dict(status="sealed", predictions_sha256=pin, inputs=cfg, physical_inputs=proof,
                                  features_sha256=feature_pin, fit=fit_proof, queries=len(ids),
                                  eligible=sum(a["eligible"] for a in annotations.values()),
                                  paired=sum(bool(a["donor"]) for a in annotations.values()), policy=DESIGN,
                                  seconds=monotonic()-start))


def grade_fragments(out, cfg, proof):
    from functools import lru_cache
    import csv

    import pyarrow.parquet as pq
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from official_identity import identity_function

    path = mounted(cfg["prediction_ref"].split("/")[1], FRAGMENT_SEAL)
    seal = checked(path, cfg["prediction"])
    blind = checked(path.with_name(FRAGMENT_PRED), seal["predictions_sha256"])
    pins = cfg["predict_inputs"]
    if seal["status"] != "sealed" or seal["inputs"] != pins or seal["physical_inputs"] != proof:
        raise ValueError("Changed independent blind fragment seal")
    base, shortlist, stock, _ = reference_slates(pins)
    path = mounted(cfg["label_ref"].split("/")[1], "labels.parquet")
    if digest(path) != cfg["labels"]:
        raise ValueError("Changed independent E18057 truth")
    table = pq.read_table(path, columns=["molecule_id", "truth_smiles", "truth_key", "heavy", "generic_murcko"])
    labels = {r["molecule_id"]: r for r in table.to_pylist()}
    if (table.num_rows != CASES or seal["queries"] != CASES or len(labels) != CASES
            or len({r["generic_murcko"] for r in labels.values()}) != CASES
            or labels.keys() != base.keys() or labels.keys() != blind["queries"].keys()
            or labels.keys() != blind["rankings"].keys()):
        raise ValueError("Changed independently held scaffold cohort")
    identify = identity_function()

    @lru_cache(maxsize=None)
    def formula(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        return CalcMolFormula(molecule) if molecule is not None else None

    rows = []
    for q, label in sorted(labels.items()):
        truth = (label["truth_key"], tuple(tuple(pair) for pair in json.loads(label["heavy"])))
        target = formula(label["truth_smiles"])
        if identify(label["truth_smiles"]) != truth or target is None:
            raise ValueError("The truth must bind its official identity and formula")
        route = blind["queries"][q]
        donor = route["donor"]
        if donor is not None and labels[donor]["generic_murcko"] == label["generic_murcko"]:
            raise ValueError("Wrong spectrum shares the independent scaffold")
        for arm in ARMS:
            formulas = {r["smiles"]: r["formula"] for r in shortlist[q][arm]}
            for view in VIEWS:
                record = base[q][arm][view]
                candidate_rank = first_rank([r["smiles"] for r in record["full_top100"]], truth, identify)
                for name in SLATES:
                    original = record[name]
                    blocks = movable_slots(name, original, formulas, stock[q], identify)
                    item = blind["rankings"][q][arm][view][name]
                    orders = item["rankings"]
                    if (orders.keys() != set(FRAGMENT_METHODS) or orders["c34"] != original
                            or any((orders[k] is None) != (donor is None) for k in PAIR_METHODS)
                            or not route["eligible"] and any(v is not None and v != original for v in orders.values())
                            or any(v is not None and not formula_permutation(original, v, blocks) for v in orders.values())):
                        raise ValueError("Independent fragment ranking changed the reference slate")
                    same_formula = {s for s in original if (formulas[s] if s in formulas else formula(s)) == target}
                    ranks = {k: first_rank(v, truth, identify) if v is not None else None for k, v in orders.items()}
                    conditional = {k: first_rank([s for s in v if s in same_formula], truth, identify)
                                   if v is not None else None for k, v in orders.items()}
                    if any(v is not None and bool(v) != bool(ranks["c34"]) for v in ranks.values()):
                        raise ValueError("Official isomer recall changed within a fixed slate")
                    movable = ranks["c34"] and any(ranks["c34"] - 1 in block for block in blocks)
                    rows.append(dict(molecule_id=q, proposal=arm, view=view, slate=name, adduct=route["adduct"],
                                     eligible=route["eligible"], paired=donor is not None,
                                     full_top100_rank=candidate_rank, stock_rank=first_rank(stock[q], truth, identify),
                                     same_formula_candidates=len(same_formula), movable_true_isomer=bool(movable),
                                     enabled_blocks=item["enabled_blocks"],
                                     nonconstant_blocks=item["nonconstant_blocks"], **ranks,
                                     **{"same_" + k: v for k, v in conditional.items()}))
    summaries = {}
    for arm in ARMS:
        for view in VIEWS:
            for name in SLATES:
                selected = [r for r in rows if (r["proposal"], r["view"], r["slate"]) == (arm, view, name)]
                primary = [r for r in selected if r["eligible"]]
                groups = {"all": selected, "ammonium": primary, "ammonium_paired": [r for r in primary if r["paired"]]}
                summary = {}
                for key, cases in groups.items():
                    same = [r for r in cases if r["same_c34"] and r["same_formula_candidates"] >= 2]
                    summary[key] = dict(
                        cases=len(cases), isomer_full_top100_hits=sum(r["full_top100_rank"] > 0 for r in cases),
                        isomer_fixed_top25_hits=sum(r["c34"] > 0 for r in cases),
                        isomer_stock_hits=sum(r["stock_rank"] > 0 for r in cases),
                        isomer_new_vs_stock_full_top100_hits=sum(r["full_top100_rank"] > 0 and not r["stock_rank"] for r in cases),
                        isomer_new_vs_stock_fixed_top25_hits=sum(r["c34"] > 0 and not r["stock_rank"] for r in cases),
                        same_formula_competitive_hits=len(same), physical_nonconstant_cases=sum(
                            r["nonconstant_blocks"] > 0 for r in cases),
                        same_formula_movable_true_isomer_hits=sum(r["movable_true_isomer"] for r in same),
                        overall_mrr={m: statistics(cases, m, "c34") for m in FRAGMENT_METHODS},
                        same_formula_mrr={m: statistics(same, "same_" + m, "same_c34") for m in FRAGMENT_METHODS},
                        same_formula_true_vs_wrong_fragment=statistics(same, "same_paired_fragment", "same_wrong_fragment"),
                        same_formula_true_vs_wrong_combined=statistics(same, "same_paired_combined", "same_wrong_combined"))
                summaries["/".join((arm, view, name))] = summary
    table = out / FRAGMENT_ROWS
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    emit(out / FRAGMENT_RESULT, dict(status="scored", cases=len(labels), eligible=seal["eligible"], paired=seal["paired"],
                                     prediction_sha256=cfg["prediction"], labels_sha256=cfg["labels"],
                                     rows_sha256=digest(table), summaries=summaries, policy=DESIGN))


def build(stage, out, candidate_receipt, query_ref, query_seal, fit_receipt, prediction_ref=None, prediction_seal=None):
    inherited = transfer.build(stage, out, "physical", candidate_receipt, query_ref, query_seal, fit_receipt,
                               prediction_ref, prediction_seal)
    cfg = inherited["inputs"]
    base_cfg = cfg.get("predict_inputs", cfg)
    if tuple(base_cfg["model_ions"]) != (*transfer.QUERY_ARCHIVE_IONS, AMMONIUM):
        raise ValueError("Use the sealed four-ion weight archive including ammonium")
    path = transfer.ROOT / "data/references/075-e18057-c34-query-cache-2026-11-28.json"
    cache = json.loads(path.read_bytes())
    if (cache["cache"], cache["seal_sha256"]) != (base_cfg["base_inputs"]["cache_ref"], base_cfg["base_inputs"]["cache"]):
        raise ValueError("The physical candidate must use the same fixed C34 query cache")
    source = cache["seal"]["source"]
    proof = dict(blind_ref=source["blind"], query_sha256=source["query_sha256"])
    slug = f"{SLUG}-{stage}"
    run = out / "run.py"
    original = run.read_text()
    tail = ast.parse(original).body[-1]
    call = tail.body[-1].value if isinstance(tail, ast.With) and isinstance(tail.body[-1], ast.Expr) else None
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != stage
            or sha256(original.encode()).hexdigest() != inherited["runtime_sha256"]):
        raise ValueError("The checked strict LOTS builder no longer has its original launch layout")
    lines = original.splitlines(keepends=True)
    body = "".join(lines[:tail.lineno-1])
    launch = "".join(lines[tail.lineno-1:tail.body[-1].lineno-1])
    names = ("AMMONIUM", "FRAGMENT_PRED", "FRAGMENT_SEAL", "FRAGMENT_RESULT", "FRAGMENT_ROWS",
             "FRAGMENT_METHODS", "PAIR_METHODS", "DESIGN")
    consts = {k: globals()[k] for k in names}
    extra = []
    metadata = out / "kernel-metadata.json"
    meta = json.loads(metadata.read_bytes())
    if stage == "predict":
        chem = run_path(str(transfer.HERE.parent / "source_rank_fusion/bond_cut_isomer.py"))
        masses = run_path(str(transfer.HERE.parent / "source_rank_fusion/e180_precursor_transfer.py"))
        consts.update({k: masses[k] for k in ("PROTON", "WATER", "SHIFTS")})
        consts.update({k: getattr(fragment, k) for k in ("WATER_LOSS", "OFFSETS", "MAX_SCANS")})
        consts["ELEMENT_MASS"] = chem["ELEMENT_MASS"]
        peak_source = (transfer.HERE.parent / "pure_isolates/formula_blind.py").read_text()
        peaks, = (n for n in ast.parse(peak_source).body if isinstance(n, ast.FunctionDef) and n.name == "peaks_for_ranking")
        extra = [ast.get_source_segment(peak_source, peaks), *(getsource(f) for f in (
            chem["neutral_dbe_valid"], fragment.clean_views, fragment.loss_formulas, fragment.losses,
            fragment.physical, fragment_orders, predict_fragments))]
        meta["kernel_sources"].append(proof["blind_ref"])
    else:
        extra = [getsource(grade_fragments)]
    code = "\n\n".join([body, "from collections import Counter", *(f"{k}={v!r}" for k, v in consts.items()),
                         *extra, launch + f"    {stage}_fragments(out,{cfg!r},{proof!r})\n"])
    compile(code, slug, "exec")
    run.write_text(code)
    meta.update(id=f"jiyujia/{slug}", title=slug)
    metadata.write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), inputs=cfg, physical_inputs=proof)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "grade"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--candidate-receipt", type=Path, required=True)
    cli.add_argument("--query-ref", required=True)
    cli.add_argument("--query-seal", required=True)
    cli.add_argument("--fit-receipt", type=Path, required=True)
    cli.add_argument("--prediction-ref")
    cli.add_argument("--prediction-seal")
    print(json.dumps(build(**vars(cli.parse_args()))))
