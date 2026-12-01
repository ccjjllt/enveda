"""Compare the isolated rare-ion MIST views on one identical full candidate pool."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import e18057_mist_noaug_transfer as mist
import los_full_fingerprint_rerank as c34
import los_pubchem_full_source_fingerprint as full
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = mist.OWNER
REFERENCES = HERE.parents[2] / "data/references"
RANKING = "e18057_mist_noaug_candidate_orders.json"
RANKING_SEAL = "e18057_mist_noaug_candidate_seal.json"
GRADE = "e18057_mist_noaug_grade.json"
COMPARE = ("c34", "real", "wrong", "parent_only", "real_residual", "wrong_residual")
STRICT_REF = "jiyujia/enveda-075-pubchem-e18057-direct-resolve/1"
STRICT_PIN = "d6f567ed8738226a31ac28935d672c94c89913251023784ded7dde002783117a"
POSTERIOR_REF = f"{OWNER}/{mist.SLUG}-posteriors/2"
RANK_REF = f"{OWNER}/{mist.SLUG}-rank/1"


def check_source_scope(posterior, pins):
    if "model" in pins and (posterior["model_sha256"] != pins["model"]
                            or posterior["eligibility_sha256"] != pins["eligibility"]
                            or posterior["overlap_sha256"] != pins["overlap"]
                            or posterior["scope"] != "real_and_synthetic_isolated"):
        raise ValueError("Unexpected augmented model, anonymous eligibility or overlap binding")


def prediction(out, pins):
    import numpy as np
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    if rdBase.rdkitVersion != "2026.03.3" or any(Path("/kaggle/input").rglob("labels.parquet")):
        raise ValueError("The candidate run requires the pinned normalizer and no held labels")
    RDLogger.DisableLog("rdApp.*")
    posterior_path = mounted(POSTERIOR_REF.split("/")[1], POSTERIOR_SEAL)
    posterior = checked(posterior_path, pins["posterior"])
    check_source_scope(posterior, pins)
    if (posterior["status"] != "sealed" or posterior["labels_mounted"]
            or posterior["query_sha256"] != QUERY_PIN or posterior["proposal_seal_sha256"] != pins["proposal"]):
        raise ValueError("The previously sealed anonymous spectra and formula policy changed")
    array_path = posterior_path.with_name(POSTERIOR_ARRAY)
    if digest(array_path) != posterior["posterior_sha256"]:
        raise ValueError("The anonymous posterior array changed")
    with np.load(array_path, allow_pickle=False) as vectors:
        index = list(zip(vectors["molecule_ids"].tolist(), vectors["formulas"].tolist(), strict=True))
        data = {arm: vectors[arm] for arm in ("real", "wrong", "parent_only")}
    if (len(index) != len(set(index)) or len(index) != posterior["hypotheses"]
            or index != [(row["molecule_id"], row["formula"]) for row in posterior["observations"]]
            or any(array.shape != (len(index), 4096) for array in data.values())):
        raise ValueError("Mismatch between the registered formulas and spectrum vectors")

    ids, logits, bits, masses, proposals, cache = frozen_inputs(pins)
    strict, candidates, _ = read_candidates(pins, proposals)
    stock, stock_pin = original_stock()
    q = {mid: i for i, mid in enumerate(ids)}
    if not {mid for mid, _ in index} <= q.keys() or set(stock) != set(q):
        raise ValueError("The original C34 stage and isolated posterior have different query sets")
    chem_path, = (p for p in Path("/kaggle/input").rglob("chem.py") if p.parent.name == "casmi"
                  and ASSETS.split("/")[1] in p.parts and "casmi26-v3-models" in p.parts)
    if digest(chem_path) != cache["source"]["runtime_source_sha256"]["chem.py"]:
        raise ValueError("Original C34 chemistry implementation changed")
    sys.path.insert(0, str(chem_path.parent.parent))
    from casmi import chem

    if bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS:
        raise ValueError("Invalid original C34 coordinates")
    identify = identity_function()
    morgan = GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)

    def logodds(array):
        clipped = np.clip(array, 1.e-5, 1. - 1.e-5)
        return np.log(clipped) - np.log1p(-clipped)

    by_formula = defaultdict(list)
    for i, (mid, formula) in enumerate(index):
        r = np.stack([data[arm][i] for arm in ("real", "wrong", "parent_only")])
        if not np.isfinite(r[[0, 2]]).all() or not (np.isfinite(r[1]).all() or np.isnan(r[1]).all()):
            raise ValueError("Missing original or malformed wrong-spectrum posterior")
        by_formula[formula].append((mid, r, logodds(r[:2]) - logodds(r[2])))
    orders, size, checked_semantics = defaultdict(dict), Counter(), 0
    for ordinal, (formula, routes) in enumerate(by_formula.items(), 1):
        scored = {mid: {arm: [] for arm in COMPARE} for mid, _, _ in routes}
        for cid, literal in candidates.get(formula, ()):
            properties = chem.mol_props(literal)
            if properties is None or properties[0] != formula:
                raise ValueError("Expected an unchanged exact neutral formula")
            in_window = [(mid, r, residual) for mid, r, residual in routes
                         if within_native(properties[1], masses[q[mid]])]
            if not in_window:
                continue
            raw = chem.raw_fingerprint(literal)
            if raw is None:
                size["unscoreable_literals"] += 1
                continue
            if raw.shape != (chem.FP_RAW_BITS,) or raw.dtype != np.uint8:
                raise ValueError("Invalid raw candidate fingerprint layout")
            active = np.flatnonzero(raw[:4096])
            if checked_semantics < 48:
                molecule = Chem.MolFromSmiles(literal)
                if set(active) != set(morgan.GetFingerprint(molecule).GetOnBits()):
                    raise ValueError("Candidate Morgan bits do not match the independent MIST chemistry")
                checked_semantics += 1
            if not len(active):
                continue
            c34_vector = raw[bits].astype(np.float32)
            for mid, r, residual in in_window:
                normalized = r[:, active].sum(axis=1) / np.maximum(np.linalg.norm(r, axis=1) * len(active) ** .5, 1.e-6)
                shift = residual[:, active].sum(axis=1) / len(active)
                scores = (float(c34_vector @ logits[q[mid]]), *normalized.tolist(), *shift.tolist())
                for arm, score in zip(COMPARE, scores, strict=True):
                    if np.isfinite(score):
                        scored[mid][arm].append((score, cid, literal))
                size["query_candidate_positions"] += 1
        for mid, outputs in scored.items():
            pool_sizes = {arm: len(items) for arm, items in outputs.items()}
            if any(count not in (0, pool_sizes["c34"]) for count in pool_sizes.values()):
                raise ValueError("Candidate budget changed by spectrum view")
            orders[mid][formula] = {arm: [r["smiles"] for r in best_unique(items, identify)[0]]
                                     for arm, items in outputs.items()}
        if ordinal % 8 == 0:
            print(json.dumps(dict(formulas_finished=ordinal, counts=size)), flush=True)
    formula_order = defaultdict(list)
    for mid, formula in index:
        formula_order[mid].append(formula)
    final = {}
    for mid, forms in orders.items():
        final[mid] = {}
        for arm in COMPARE:
            round_robin = [forms[formula][arm][depth] for depth in range(100) for formula in formula_order[mid]
                           if len(forms[formula][arm]) > depth]
            final[mid][arm] = conservative(stock[mid], round_robin, identify)[:len(stock[mid])]
    pin = emit(out / RANKING, dict(per_formula=orders, fixed_slots=final, stock={mid: stock[mid] for mid in orders}))
    seal = dict(status="sealed", competition_submission=False, labels_mounted=False, cases=len(orders),
                posterior_sha256=pins["posterior"], eligibility_sha256=posterior["eligibility_sha256"],
                stock_sha256=stock_pin, strict_source_sha256=strict["sha256"], ranking_sha256=pin,
                compared_arms=COMPARE, candidate_counts=size, morgan_controls=checked_semantics,
                formula_prior="Original predeclared C34/catalog/FIDDLE interleave. Same five new terminal slots for every arm.")
    emit(out / RANKING_SEAL, seal)
    print(json.dumps(seal), flush=True)


def grade(out, pins):
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected exact metric chemistry")
    RDLogger.DisableLog("rdApp.*")
    rank_path = mounted(RANK_REF.split("/")[1], RANKING_SEAL)
    sealed = checked(rank_path, pins["ranking"])
    posterior_path = mounted(POSTERIOR_REF.split("/")[1], POSTERIOR_SEAL)
    posterior = checked(posterior_path, pins["posterior"])
    check_source_scope(posterior, pins)
    if (sealed["status"] != "sealed" or sealed["labels_mounted"] or sealed["competition_submission"]
            or sealed["posterior_sha256"] != pins["posterior"]
            or sealed["eligibility_sha256"] != posterior["eligibility_sha256"]):
        raise ValueError("Detached grade does not bind the sealed anonymous orders")
    result = checked(rank_path.with_name(RANKING), sealed["ranking_sha256"])
    label_path = mounted(LABEL_SLUG, "labels.parquet")
    if digest(label_path) != LABEL_PIN:
        raise ValueError("The original held labels changed")
    labels = pq.read_table(label_path, columns=["molecule_id", "truth_smiles", "truth_key", "primary_adduct",
                                                "generic_murcko"]).to_pylist()
    stock, stock_pin = original_stock()
    if (len(labels) != 57 or len({row["generic_murcko"] for row in labels}) != 57
            or stock_pin != sealed["stock_sha256"] or not result["stock"].keys() <= stock.keys()
            or any(stock[mid] != items for mid, items in result["stock"].items())):
        raise ValueError("The held cohort and original stock do not reproduce")
    observations = {(row["molecule_id"], row["formula"]): row for row in posterior["observations"]}
    identify = identity_function()
    rows = []

    def at_rank(literals, target):
        return next((j for j, literal in enumerate(literals, 1) if identify(literal) == target), 0)

    def rr(rank):
        return 1. / rank if 0 < rank <= 25 else 0.

    if "model" in pins:
        eligible = set(posterior["strict_eligible_ids"])
        if (len(eligible) != posterior["eligible_cases"] or not eligible <= {row["molecule_id"] for row in labels}
                or not result["stock"].keys() <= eligible):
            raise ValueError("Eligible labels do not bind the anonymous posterior cohort")
        labels = [row for row in labels if row["molecule_id"] in eligible]

    for label in labels:
        mid = label["molecule_id"]
        target = identify(label["truth_smiles"])
        if target is None or target[0] != label["truth_key"]:
            raise ValueError("Independent label identity differs from competition normalization")
        formula = CalcMolFormula(Chem.MolFromSmiles(label["truth_smiles"]))
        per_query = result["per_formula"].get(mid, {})
        controls = result["fixed_slots"].get(mid, {})
        obs = observations.get((mid, formula))
        ranks = dict(stock=at_rank(stock[mid], target))
        conditioned = {}
        for arm in COMPARE:
            if arm in controls and (len(controls[arm]) != len(stock[mid])
                                    or controls[arm][:20] != stock[mid][:20]):
                raise ValueError("Equal-budget terminal replacement changed the protected head")
            ranks[arm] = at_rank(controls.get(arm, stock[mid]), target)
            conditioned[arm] = at_rank(per_query.get(formula, {}).get(arm, ()), target)
        rows.append(dict(adduct=label["primary_adduct"], hypotheses=len(per_query), routed=formula in per_query,
                         recorded_obs=obs, ranks=ranks, conditioned=conditioned))

    def summary(group, field, arms):
        if not group:
            return dict(cases=0)
        metrics = {}
        for arm in arms:
            ranks = [item[field][arm] for item in group]
            metrics[arm] = dict(mrr25=float(np.mean([rr(rank) for rank in ranks])),
                                top5=sum(0 < rank <= 5 for rank in ranks),
                                top25=sum(0 < rank <= 25 for rank in ranks),
                                top100=sum(0 < rank <= 100 for rank in ranks))
        return dict(cases=len(group), metrics=metrics)

    def paired(group, real, control):
        if not group:
            return dict(cases=0)
        delta = np.array([rr(row["conditioned"][real]) - rr(row["conditioned"][control]) for row in group])
        draws = np.random.default_rng(7520261201).integers(0, len(group), size=(4096, len(group)))
        return dict(cases=len(group), delta_mrr25=float(delta.mean()),
                    improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()),
                    paired_unique_scaffold_ci95=np.quantile(delta[draws].mean(1), [.025, .975]).tolist())

    def plausible(row):
        return row["recorded_obs"] and row["recorded_obs"]["fragments"]["real"] > 0

    routed = [row for row in rows if row["routed"]]
    measured = [row for row in routed if plausible(row)]
    paired_10da = [row for row in measured if (row["recorded_obs"]["fragments"]["wrong"] or 0) > 0]
    paired_ppm = [row for row in paired_10da if row["recorded_obs"]["wrong_gap_da"]
                  <= row["recorded_obs"]["original_precursor"] * 1.e-5]
    result = dict(status="scored", competition_submission=False, individual_labels_exported=False,
                  scope="Detached rank-only. Conditioned results select the independently known formula only after sealing.",
                  ranking_sha256=pins["ranking"], posterior_sha256=pins["posterior"], cases=len(rows),
                  active_cases=sum(row["hypotheses"] > 0 for row in rows),
                  terminal=summary(rows, "ranks", ("stock", *COMPARE)),
                  terminal_active=summary([row for row in rows if row["hypotheses"]], "ranks", ("stock", *COMPARE)),
                  conditioned_routed=summary(routed, "conditioned", COMPARE),
                  real_subformula_cases=summary(measured, "conditioned", COMPARE),
                  real_vs_c34=paired(measured, "real", "c34"), parent_control=paired(measured, "real", "parent_only"),
                  by_adduct={ion: summary([row for row in measured if row["adduct"] == ion], "conditioned", COMPARE)
                             for ion in sorted({row["adduct"] for row in rows})},
                  paired_10da=dict(raw=paired(paired_10da, "real", "wrong"),
                                   residual=paired(paired_10da, "real_residual", "wrong_residual")),
                  paired_10ppm=dict(raw=paired(paired_ppm, "real", "wrong"),
                                    residual=paired(paired_ppm, "real_residual", "wrong_residual")))
    emit(out / GRADE, result)
    print(json.dumps(result), flush=True)


def build(out, posterior_pin, ranking_pin=None, *, workflow=mist.SLUG, posterior_ref=POSTERIOR_REF,
          rank_ref=RANK_REF, posterior_files=(mist.POSTERIOR_SEAL, mist.POSTERIOR_ARRAY),
          ranking_files=(RANKING, RANKING_SEAL, GRADE), source_pins=None):
    if len(posterior_pin or "") != 64:
        raise ValueError("The verified anonymous posterior digest is required")
    proposal, cache = [json.loads((REFERENCES / f"075-{name}-2026-11-28.json").read_bytes())
                       for name in ("e180-los-blind-formula-prefix", "e18057-c34-query-cache")]
    pins = dict(strict_ref=STRICT_REF, strict_seal=STRICT_PIN, cache_ref=cache["cache"], cache=cache["seal_sha256"],
                proposal_ref=proposal["proposal"], proposal=proposal["proposal_seal_sha256"],
                c34=c34.C34_SEAL, posterior=posterior_pin)
    if source_pins:
        pins.update(source_pins)
    if pins["proposal"] != mist.FORMULA_PIN:
        raise ValueError("The original independent formula pool differs")
    shared = run_path(str(HERE.parent / "virtual_np/build.py"))
    names = ("ASSETS", "C34", "C34_SEAL", "QUERY_MANIFEST", "QUERY_PIN", "ARRAY", "BIT_PIN", "N_BITS", "SEAL",
             "E180_PINS", "PROPOSAL_FILE", "PROPOSAL_SEAL", "CASES", "ARMS", "FULL_LIMIT", "STOCK_LIMIT", "STOCK_HEAD",
             "PPM", "STOCK_FILE")
    constants = {key: getattr(c34, key) for key in names}
    constants.update({key: getattr(full, key) for key in ("CORPUS_SHA", "MAX_CID", "SOURCE_ROWS", "HEADER",
                                                          "MAX_ROW_BYTES", "OUTPUT", "STRICT_SEAL_FILE")})
    posterior_seal, posterior_array = posterior_files
    ranking, ranking_seal, grade_file = ranking_files
    constants.update(COMPARE=COMPARE, POSTERIOR_REF=posterior_ref, POSTERIOR_SEAL=posterior_seal,
                     POSTERIOR_ARRAY=posterior_array, RANKING=ranking, RANKING_SEAL=ranking_seal)
    if ranking_pin is not None:
        if len(ranking_pin) != 64:
            raise ValueError("The verified anonymous candidate order digest is required")
        constants.update(RANK_REF=rank_ref, LABEL_SLUG=mist.LABEL_SLUG, LABEL_PIN=mist.LABEL_PIN, GRADE=grade_file)
        pins["ranking"] = ranking_pin
    source = "\n\n".join((
        "import io,json,os,subprocess,sys\nfrom collections import Counter,defaultdict\n"
        "from functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'",
        shared["METRIC_BOOTSTRAP"], "\n".join(f"{key}={value!r}" for key, value in constants.items()),
        functions(HERE.parent / "formula_fiddle/catalog_prior.py", ("checked", "mounted", "digest", "emit")),
        functions(HERE.parent / "virtual_np/c39_request_cache.py", ("identity_function",)),
        getsource(check_source_scope),
        *(getsource(method) for method in ((c34.original_stock, grade) if ranking_pin else
                                           (full.DigestReader, c34.frozen_inputs, full.read_candidates, c34.original_stock,
                                            c34.within_native, c34.best_unique, c34.conservative, prediction))),
        f"{'grade' if ranking_pin else 'prediction'}(out,{pins!r})\n",
    ))
    mounts = ((rank_ref, posterior_ref, c34.C34, f"{OWNER}/{mist.LABEL_SLUG}/2") if ranking_pin
              else (STRICT_REF, pins["cache_ref"], pins["proposal_ref"], c34.C34, posterior_ref))
    datasets = (shared["WHEEL"],) if ranking_pin else (c34.ASSETS, shared["WHEEL"])
    return mist.package(out, "grade" if ranking_pin else "rank", source, mounts, False, datasets=datasets,
                        image=shared["IMAGE"], workflow=workflow)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--posterior-pin", required=True)
    cli.add_argument("--ranking-pin")
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
