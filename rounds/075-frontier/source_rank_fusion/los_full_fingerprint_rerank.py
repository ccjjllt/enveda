"""Package blind LOTS full C34 fingerprint reranking and independent E18057 grading."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from los_e18057_fpnet_cache import ASSETS, C34, C34_SEAL, N_BITS, OWNER, QUERY_MANIFEST
from los_weighted_morgan_shortlist import ARMS, ARRAY, BIT_PIN, BUDGET, E180_PINS, PROPOSAL_FILE, PROPOSAL_SEAL, QUERY_PIN, SEAL, frozen_inputs


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "enveda-075-los-e18057-full-fingerprint"
CASES = 57
FULL_LIMIT = 100
STOCK_LIMIT = 25
STOCK_HEAD = 20
PPM = 10
VIEWS = ("formula", "native_10ppm")
STOCK_FILE = "koushik_stock.csv"
SHORTLIST_FILES = ("e18057_morgan_shortlist_seal.json", "e18057_morgan_shortlists.json")
CONTROL_FILES = ("e18057_morgan_control_result.json", "e18057_morgan_control_shortlists.json")
RERANK_FILE = "e18057_los_full_fingerprint_predictions.json"
RERANK_SEAL = "e18057_los_full_fingerprint_seal.json"
GRADE_FILE = "e18057_los_full_fingerprint_result.json"
GRADE_ROWS = "e18057_los_full_fingerprint_rows.csv"
POLICY = (
    "Each arm begins with at most 1,000 literal candidates from its frozen blind weighted-Morgan list. "
    "For each literal compute the original C34 raw fingerprint once, retain the exact selected bit order, "
    "and rank by the unmodified signed float32 FPNet dot product. Use the source ordinal to break ties. "
    "The formula view retains proposals by formula without a mass gate. The native_10ppm view requires "
    "absolute neutral mass error at most 10 ppm relative to the original C34 target, without widening. "
    "After sorting, collapse official identities and retain up to 100. LOTS-only uses the first 25. "
    "The conservative arm preserves the original first 20, appends up to five highest ranked identities "
    "absent from the entire stock slate, then fills any remaining positions with the original tail in order. "
    "The C34 control is an interface audit on archived candidate literals, not a LOTS result."
)


def original_stock():
    import csv

    seal_path = mounted(C34.split("/")[1], "e180_confirm_seal.json")
    seal = checked(seal_path, C34_SEAL)
    source = seal_path.with_name(STOCK_FILE)
    if (seal["status"] != "sealed" or seal["molecules"] != CASES
            or seal["blind_manifest_sha256"] != QUERY_MANIFEST or digest(source) != seal["files"][STOCK_FILE]):
        raise ValueError("Original stock is not bound to the frozen anonymous E18057 cohort")
    with source.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    stock = {row["molecule_id"]: row["smiles"].split(";") for row in records}
    if len(records) != CASES or len(stock) != CASES or any(
        not 1 <= len(items) <= STOCK_LIMIT or not all(items) for items in stock.values()
    ):
        raise ValueError("Invalid frozen original stock slate")
    return stock, seal["files"][STOCK_FILE]


def load_shortlist(pins):
    names = CONTROL_FILES if pins["control"] else SHORTLIST_FILES
    path = mounted(pins["shortlist_ref"].split("/")[1], names[0])
    seal = checked(path, pins["shortlist"])
    if (seal["status"] != ("audited" if pins["control"] else "sealed") or seal["cases"] != CASES
            or not pins["control"] and not seal["inputs"].get("candidate_sha256")
            or any(seal["inputs"][k] != pins[k] for k in ("cache_ref", "cache", "proposal_ref", "proposal", "c34"))):
        raise ValueError("Shortlist, blind formula and three-model vector seals do not agree")
    return seal, checked(path.with_name(names[1]), seal["shortlist_sha256"])


def within_native(mass, target):
    return abs(mass - target) <= target * PPM * 1e-6


def conservative(stock, ranked, identify):
    seen = {identify(literal) for literal in stock}
    winners = []
    for literal in ranked:
        key = identify(literal)
        if key is not None and key not in seen:
            winners.append(literal)
            seen.add(key)
        if len(winners) == STOCK_LIMIT - STOCK_HEAD:
            break
    return stock[:STOCK_HEAD] + winners + stock[STOCK_HEAD:STOCK_LIMIT-len(winners)]


def best_unique(scored, identify):
    from collections import Counter

    seen, ranked = set(), []
    audit = Counter()
    for row in sorted(scored, key=lambda row: (-row[0], row[1], row[2])):
        key = identify(row[2])
        audit["examined_for_identity"] += 1
        if key is None:
            audit["invalid_official_identity"] += 1
        elif key in seen:
            audit["duplicate_official_identity"] += 1
        else:
            seen.add(key)
            ranked.append(dict(smiles=row[2], full_score=row[0], source_ordinal=row[1]))
        if len(ranked) == FULL_LIMIT:
            break
    return ranked, dict(audit)


def predict(out, pins):
    from collections import defaultdict
    import math
    from time import monotonic

    import numpy as np
    from rdkit import RDLogger, rdBase
    from official_identity import identity_function

    start = monotonic()
    RDLogger.DisableLog("rdApp.*")
    ids, logits, bits, masses, proposals, cache = frozen_inputs(pins)
    source, shortlist = load_shortlist(pins)
    stock, stock_pin = original_stock()
    if not (set(ids) == shortlist.keys() == stock.keys()) or source["cache_array_sha256"] != cache["logits_sha256"]:
        raise ValueError("Shortlist, fitted vectors and original stock do not have the same blind cases")
    if (logits.dtype != np.float32 or not np.isfinite(logits).all() or logits.shape != (CASES, N_BITS)
            or bits.shape != (N_BITS,) or not np.issubdtype(bits.dtype, np.integer) or len(np.unique(bits)) != N_BITS):
        raise ValueError("Unexpected full C34 ordered coordinate matrix")
    paths = [p for p in Path("/kaggle/input").rglob("chem.py") if p.parent.name == "casmi"
             and ASSETS.split("/")[1] in p.parts and "casmi26-v3-models" in p.parts]
    chem_path, = paths
    chem_pin = cache["source"]["runtime_source_sha256"]["chem.py"]
    if digest(chem_path) != chem_pin or rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Changed original C34 feature and exact mass implementation")
    sys.path.insert(0, str(chem_path.parent.parent))
    from casmi import chem

    if bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS:
        raise ValueError("Full chemistry bit layout does not contain the published coordinates")
    index = {q: i for i, q in enumerate(ids)}
    queries = defaultdict(set)
    formulas, by_ordinal = {}, {}
    pairs = 0
    for q, arms in shortlist.items():
        if set(arms) != set(ARMS):
            raise ValueError("Unexpected proposal arm")
        for arm, rows in arms.items():
            literals = {r["smiles"] for r in rows}
            if len(literals) != len(rows) or len(rows) > BUDGET:
                raise ValueError("The upstream literal shortlist changed its per-query budget")
            pairs += len(rows)
            for row in rows:
                literal, ordinal, formula = row["smiles"], row["source_ordinal"], row["formula"]
                if (not literal or type(ordinal) is not int or ordinal < 1 or formula not in proposals[q][arm]
                        or not math.isfinite(row["morgan_score"]) or formulas.setdefault(literal, formula) != formula
                        or by_ordinal.setdefault(ordinal, literal) != literal):
                    raise ValueError("Unbound source ordinal, weighted score or anonymous formula route")
                queries[literal].add(index[q])

    full, exact_masses, failed = defaultdict(dict), {}, 0
    feat_start = monotonic()
    for literal, ids_for_literal in queries.items():
        properties = chem.mol_props(literal)
        if properties is None or properties[0] != formulas[literal] or not math.isfinite(properties[1]):
            raise ValueError("A validated shortlist encoding no longer agrees with native formula or mass")
        exact_masses[literal] = properties[1]
        raw = chem.raw_fingerprint(literal)
        if raw is None:
            failed += 1
            continue
        if raw.shape != (chem.FP_RAW_BITS,) or raw.dtype != np.uint8:
            raise ValueError("Unexpected native C34 fingerprint layout")
        selected = raw[bits].astype(np.float32)
        # Each association is a single vector product, as in C34's raw f.z audit.
        for i in ids_for_literal:
            score = float(selected @ logits[i])
            if not math.isfinite(score):
                raise ValueError("Nonfinite full fingerprint dot product")
            full[i][literal] = score
    feature_seconds = monotonic() - feat_start

    identify = identity_function()
    result = {}
    for q in sorted(shortlist):
        i = index[q]
        result[q] = {}
        for arm, rows in shortlist[q].items():
            scored = [(full[i][r["smiles"]], r["source_ordinal"], r["smiles"]) for r in rows if r["smiles"] in full[i]]
            view_masks = {"formula": scored, "native_10ppm": [r for r in scored if within_native(exact_masses[r[2]], masses[i])]}
            views = {}
            for view, candidates in view_masks.items():
                ranked, identity_audit = best_unique(candidates, identify)
                slates = [r["smiles"] for r in ranked]
                views[view] = dict(full_top100=ranked, lots_top25=slates[:STOCK_LIMIT],
                                   stock_head20_new5=conservative(stock[q], slates, identify),
                                   scoreable=len(candidates), identity_audit=identity_audit)
            result[q][arm] = views
    rank_pin = emit(out / RERANK_FILE, result)
    report = dict(status="sealed", device="cpu", cases=CASES, inputs=pins, control=pins["control"],
                  rankings_sha256=rank_pin, shortlist_sha256=source["shortlist_sha256"], stock_payload_sha256=stock_pin,
                  full_bits=N_BITS, original_chemistry_sha256=chem_pin, candidate_arm_pairs=pairs,
                  distinct_literals=len(queries), unscoreable_distinct_literals=failed,
                  query_literal_scores=sum(len(v) for v in full.values()), native_ppm=PPM,
                  feature_seconds=feature_seconds, total_seconds=monotonic()-start, policy=POLICY)
    emit(out / RERANK_SEAL, report)
    print(json.dumps({k: report[k] for k in ("status", "control", "distinct_literals", "feature_seconds", "total_seconds")}))


def first_rank(candidates, expected, identify):
    return next((i for i, literal in enumerate(candidates, 1) if identify(literal) == expected), 0)


def paired_scores(rows, arm, view):
    import numpy as np

    measures = ("coarse_rank", "full_top100_rank", "lots_top25_rank", "stock_head20_new5_rank")
    ranks = {name: np.array([r["ranks"][arm][view][name] for r in rows]) for name in measures}
    stock = np.array([r["stock_rank"] for r in rows])
    base_rr = np.divide(1., stock, out=np.zeros(len(rows)), where=stock > 0)
    result = {name.removesuffix("_rank") + "_hits": int((values > 0).sum()) for name, values in ranks.items()}
    for method in ("lots_top25", "stock_head20_new5"):
        current = ranks[method + "_rank"]
        rr = np.divide(1., current, out=np.zeros(len(rows)), where=current > 0)
        delta = rr - base_rr
        draws = np.random.default_rng(20261128).integers(0, len(rows), (5000, len(rows)))
        result[method] = dict(mrr25=float(rr.mean()), delta_mrr25=float(delta.mean()),
                              paired_scaffold_ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
                              cutoffs={k: dict(hits=int(((current > 0) & (current <= k)).sum()),
                                               gained=int(((current > 0) & (current <= k) & ((stock == 0) | (stock > k))).sum()),
                                               lost=int(((stock > 0) & (stock <= k) & ((current == 0) | (current > k))).sum()))
                                       for k in (1, 5, 25)})
    return result


def grade(out, pins):
    import csv
    from functools import lru_cache
    import math

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
    from official_identity import identity_function

    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Unexpected competition metric version")
    seal_path = mounted(pins["rerank_ref"].split("/")[1], RERANK_SEAL)
    blind = checked(seal_path, pins["rerank"])
    predictions = checked(seal_path.with_name(RERANK_FILE), blind["rankings_sha256"])
    shortlist_seal, shortlist = load_shortlist(pins)
    ids, _, _, masses, proposals, _ = frozen_inputs(pins)
    stock, stock_pin = original_stock()
    if (blind["status"] != "sealed" or blind["cases"] != CASES or blind["control"] or blind["native_ppm"] != PPM
            or blind["shortlist_sha256"] != shortlist_seal["shortlist_sha256"] or blind["stock_payload_sha256"] != stock_pin
            or blind["inputs"] != {k: v for k, v in pins.items() if k not in ("rerank_ref", "rerank", "label_ref", "labels")}):
        raise ValueError("Independent grading requires the same sealed, genuine LOTS prediction sources")
    label_path = mounted(pins["label_ref"].split("/")[1], "labels.parquet")
    if digest(label_path) != pins["labels"]:
        raise ValueError("Independent labels changed")
    labels = pq.read_table(label_path, columns=["molecule_id", "truth_smiles", "truth_key", "heavy", "generic_murcko"]).to_pylist()
    if (len(labels) != CASES or len({r["generic_murcko"] for r in labels}) != CASES
            or {r["molecule_id"] for r in labels} != set(ids) or set(ids) != shortlist.keys() or set(ids) != predictions.keys()):
        raise ValueError("The independent label, scaffold or prediction rosters changed")
    identify = identity_function()
    center = dict(zip(ids, masses, strict=True))

    @lru_cache(maxsize=100_000)
    def exact_mass(literal):
        return CalcExactMolWt(Chem.MolFromSmiles(literal))

    rows = []
    for label in sorted(labels, key=lambda r: r["molecule_id"]):
        q = label["molecule_id"]
        expected = (label["truth_key"], tuple(tuple(pair) for pair in json.loads(label["heavy"])))
        if identify(label["truth_smiles"]) != expected:
            raise ValueError("Stored truth does not bind the official metric identity")
        formula = CalcMolFormula(Chem.MolFromSmiles(label["truth_smiles"]))
        row = dict(molecule_id=q, stock_rank=first_rank(stock[q], expected, identify), formula_ranks={}, ranks={})
        for arm in ARMS:
            proposal = proposals[q][arm]
            row["formula_ranks"][arm] = proposal.index(formula) + 1 if formula in proposal else 0
            coarse = shortlist[q][arm]
            coarse_hits = []
            for i, candidate in enumerate(coarse, 1):
                # A different heavy-atom composition cannot match the official identity.
                if heavy(candidate["formula"]) == heavy(formula) and identify(candidate["smiles"]) == expected:
                    coarse_hits.append((i, within_native(exact_mass(candidate["smiles"]), center[q])))
            targets = {r["smiles"]: r["source_ordinal"] for r in coarse}
            row["ranks"][arm] = {}
            for view in VIEWS:
                ranking = predictions[q][arm][view]
                full = [r["smiles"] for r in ranking["full_top100"]]
                lots, hybrid = ranking["lots_top25"], ranking["stock_head20_new5"]
                keys = {identify(s) for s in full}
                if (len(full) > FULL_LIMIT or None in keys or len(keys) != len(full) or lots != full[:STOCK_LIMIT]
                        or any(targets.get(r["smiles"]) != r["source_ordinal"] for r in ranking["full_top100"])
                        or any(not math.isfinite(r["full_score"]) for r in ranking["full_top100"])
                        or view == "native_10ppm" and any(not within_native(exact_mass(s), center[q]) for s in full)
                        or hybrid != conservative(stock[q], full, identify)):
                    raise ValueError("Full scoring did not preserve the official candidate and protected stock budgets")
                rank100 = first_rank(full, expected, identify)
                rank_coarse = next((i for i, in_window in coarse_hits if view == "formula" or in_window), 0)
                if rank100 and not rank_coarse:
                    raise ValueError("Model candidate gained identity after the frozen shortlist or native mass gate")
                row["ranks"][arm][view] = dict(coarse_rank=rank_coarse, full_top100_rank=rank100,
                                             lots_top25_rank=rank100 if rank100 <= STOCK_LIMIT else 0,
                                             stock_head20_new5_rank=first_rank(hybrid, expected, identify))
        rows.append(row)
    if sum(r["stock_rank"] > 0 for r in rows) != 1:
        raise ValueError("Archived stock comparison no longer reproduces the one-hit E18057 control")
    groups = {"all": rows, "stock_misses": [r for r in rows if not r["stock_rank"]]}
    summary = {}
    for name, group in groups.items():
        summary[name] = dict(cases=len(group), stock_top25_hits=sum(r["stock_rank"] > 0 for r in group),
                             stock_mrr25=sum(1 / r["stock_rank"] for r in group if r["stock_rank"]) / len(group),
                             arms={arm: dict(formula_hits=sum(r["formula_ranks"][arm] > 0 for r in group),
                                             views={view: paired_scores(group, arm, view) for view in VIEWS}) for arm in ARMS})
    csv_path = out / GRADE_ROWS
    flat = [dict(molecule_id=r["molecule_id"], stock_rank=r["stock_rank"],
                 **{arm + "_formula_rank": r["formula_ranks"][arm] for arm in ARMS},
                 **{f"{arm}__{view}__{metric}": value for arm, views in r["ranks"].items()
                    for view, metrics in views.items() for metric, value in metrics.items()}) for r in rows]
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    report = dict(status="scored", cases=CASES, labels_sha256=pins["labels"], rerank_seal_sha256=pins["rerank"],
                  proposal_seal_sha256=pins["proposal"], shortlist_seal_sha256=pins["shortlist"],
                  shortlist_input_scope=shortlist_seal["inputs"], native_ppm=PPM, rows_sha256=digest(csv_path),
                  groups=summary, scope="Fixed external E18057 sample and sealed candidate source, not a leaderboard result.",
                  policy=POLICY)
    emit(out / GRADE_FILE, report)
    print(json.dumps({k: report[k] for k in ("status", "cases", "rows_sha256")}))


def build(stage, out, shortlist_ref=None, shortlist_seal=None, rerank_ref=None, rerank_seal=None, control=False,
          pubchem_direct=False):
    from los_blind_formula_probe import heavy
    from real_trace_build import functions

    def valid_ref(value):
        return re.fullmatch(r"[\w-]+/[\w-]+/[1-9][0-9]*", value or "")

    def valid_pin(value):
        return re.fullmatch(r"[0-9a-f]{64}", value or "")

    def receipt(name):
        return json.loads((ROOT / "data/references" / f"075-{name}-2026-11-28.json").read_bytes())

    source, cache, stock = (receipt(name) for name in (
        "e180-los-blind-formula-prefix", "e18057-c34-query-cache", "0511-e18057-confirmation"))
    if (source["proposal_status"] != "COMPLETE" or cache["status"] != "SEALED" or cache["cache_status"] != "COMPLETE"
            or stock["gpu"]["status"] != "COMPLETE" or stock["gpu"]["ref"] != C34 or stock["gpu"]["seal_sha256"] != C34_SEAL
            or stock["blind_manifest_sha256"] != QUERY_MANIFEST):
        raise ValueError("The declared blind dependencies must be frozen before packaging")
    if control:
        if stage != "predict" or any((shortlist_ref, shortlist_seal, rerank_ref, rerank_seal, pubchem_direct)):
            raise ValueError("C34 is a prediction-only interface control")
        audit = receipt("e18057-morgan-shortlist-control")
        if audit["status"] != "AUDITED" or audit["benchmark_status"] != "COMPLETE":
            raise ValueError("The completed shortlist interface control is required")
        shortlist_ref, shortlist_seal = audit["benchmark"], audit["result_sha256"]
    elif not (shortlist_ref or shortlist_seal):
        if pubchem_direct:
            raise ValueError("Direct PubChem reranking requires its frozen shortlist")
        shortlist = receipt("e180-los-prefix-candidates")
        if shortlist["status"] != "SHORTLIST_SEALED" or shortlist["shortlist_status"] != "COMPLETE":
            raise ValueError("The fixed-sample LOTS shortlist is not yet sealed")
        shortlist_ref, shortlist_seal = shortlist["shortlist"], shortlist["shortlist_seal_sha256"]
    if not valid_ref(shortlist_ref) or not valid_pin(shortlist_seal):
        raise ValueError("Supply the exact version and seal SHA-256 of the completed LOTS shortlist")
    pins = dict(shortlist_ref=shortlist_ref, shortlist=shortlist_seal, cache_ref=cache["cache"], cache=cache["seal_sha256"],
                proposal_ref=source["proposal"], proposal=source["proposal_seal_sha256"], c34=C34_SEAL, control=control)
    if pubchem_direct:
        pins["candidate_source"] = "NCBI PubChem Compound CID-SMILES snapshot"
    modules = [C34, pins["cache_ref"], pins["proposal_ref"], shortlist_ref]
    methods = [frozen_inputs, original_stock, load_shortlist, within_native, conservative]
    if stage == "grade":
        if not valid_ref(rerank_ref) or not valid_pin(rerank_seal):
            raise ValueError("Supply the exact version and seal SHA-256 of the completed LOTS reranking")
        pins.update(rerank_ref=rerank_ref, rerank=rerank_seal, label_ref=stock["selection"], labels=stock["labels_sha256"])
        modules.extend([rerank_ref, pins["label_ref"]])
        methods.extend([heavy, first_rank, paired_scores, grade])
    else:
        if rerank_ref or rerank_seal:
            raise ValueError("No grading archive enters the prediction package")
        methods.extend([best_unique, predict])
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    identity = ("from collections import Counter\nfrom functools import lru_cache\n" +
                functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"]))
    names = ("ASSETS", "C34", "C34_SEAL", "QUERY_MANIFEST", "QUERY_PIN", "ARRAY", "BIT_PIN", "N_BITS", "SEAL", "E180_PINS",
             "PROPOSAL_FILE", "PROPOSAL_SEAL", "CASES", "ARMS", "VIEWS", "BUDGET", "FULL_LIMIT", "STOCK_LIMIT", "STOCK_HEAD",
             "PPM", "STOCK_FILE", "SHORTLIST_FILES", "CONTROL_FILES", "RERANK_FILE", "RERANK_SEAL", "GRADE_FILE", "GRADE_ROWS", "POLICY")
    slug = ("enveda-075-pubchem-e18057-full-fingerprint" if pubchem_direct else SLUG)
    slug += "-score" if stage == "grade" else "-control" if control else ""
    constants = {key: globals()[key] for key in names}
    if pubchem_direct:
        constants["POLICY"] = POLICY.replace("LOTS", "direct PubChem")
    code = "\n\n".join((
        "import json,os,re,subprocess,sys,tempfile\nfrom hashlib import sha256\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{key}={value!r}" for key, value in constants.items()), helpers,
        *(getsource(method) for method in methods),
        f"with tempfile.TemporaryDirectory(prefix='los-full-fingerprint-') as tmp:\n"
        f"    Path(tmp,'official_identity.py').write_text({identity!r})\n    sys.path.insert(0,tmp)\n    {stage}(out,{pins!r})\n",
    ))
    compile(code, slug, "exec")
    compile(identity, "official_identity.py", "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                kernel_sources=modules, competition_sources=[],
                dataset_sources=[common["WHEEL"]] if stage == "grade" else [ASSETS, common["WHEEL"]])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return sha256(code.encode()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "grade"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--shortlist-ref")
    cli.add_argument("--shortlist-seal")
    cli.add_argument("--rerank-ref")
    cli.add_argument("--rerank-seal")
    cli.add_argument("--control", action="store_true")
    cli.add_argument("--pubchem-direct", action="store_true")
    print(build(**vars(cli.parse_args())))
