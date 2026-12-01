"""Isolate experimental spectra when probing the released augmented MSG encoder."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import diffms_fp2mol_pilot as bridge
import diffms_mb110_conditional as mist
import e18057_mist_aug_transfer as aug
import e18057_mist_noaug_rank as archive
import e18057_mist_noaug_transfer as native
import los_full_fingerprint_rerank as c34
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
SLUG = "enveda-075-e18057-mist-measured"
BLIND_VERSION = 2
BLIND_REF = f"{native.OWNER}/{SLUG}-blind/{BLIND_VERSION}"
ORDERS = "e18057_mist_measured_orders.json"
POSTERIORS = "e18057_mist_measured_posteriors.npz"
SEAL = "e18057_mist_measured_seal.json"
GRADE = "e18057_mist_measured_grade.json"
SCOPED_CASES = 49
ARMS = ("real", "wrong", "parent_only", "real_residual", "wrong_residual")
SCOPE = "Experimental MSG train/selected-val identity and scaffold held out. Synthetic structural exposure is possible."


def infer_views(scans, formulas):
    import numpy as np
    import torch

    model_slug = MODEL_REF.split("/")[1]
    inputs, observations = defaultdict(list), {}
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        source = check(mounted(ASSET_SLUG, f"DiffMS-{SOURCE}.tar.gz"), SOURCE_PIN)
        with tarfile.open(source) as packed:
            packed.extractall(scratch, filter="data")
        sys.path.insert(0, str(scratch / f"DiffMS-{SOURCE}"))
        from src.mist import utils

        author_source = check(mounted(model_slug, "mist_author_source.zip"), AUTHOR_PIN)
        with zipfile.ZipFile(author_source) as packed:
            packed.extractall(scratch)
        author, = (p for p in scratch.iterdir() if (p / "src/mist/models/scaled_mist.py").is_file())
        sys.path.insert(0, str(author / "src"))
        from mist.models.scaled_mist import ScaledMIST

        checkpoint = torch.load(check(mounted(model_slug, "mist_msg_aug.ckpt"), WEIGHT_PIN),
                                map_location="cpu", weights_only=False)
        encoder = ScaledMIST(**checkpoint["config"]["model"])
        encoder.load_state_dict(checkpoint["ema_model"], strict=True)
        encoder.eval().requires_grad_(False)
        del checkpoint
        if any(utils.ion_remap.get(ion) not in utils.ION_LST for ion in SUPPORTED):
            raise ValueError("An original native adduct mapping is missing")

        with torch.inference_mode():
            for mid, proposed in sorted(formulas.items()):
                observed = pick_native_scan(scans[mid])
                adduct = observed["adduct"]
                precursor = float(observed["precursor_mz"])
                instrument = observed["instrument_type"]
                ion = utils.ion_remap[adduct]
                donors = [(abs(row["precursor_mz"] - precursor), other, row["spectrum_id"], row)
                          for other in formulas if other != mid for row in scans[other]
                          if row["adduct"] == adduct and row["instrument_type"] == instrument
                          and row["collision_energy_ev"] and row["collision_energy_ev"] == observed["collision_energy_ev"]
                          and row["ms2_mzs"] != observed["ms2_mzs"]
                          and abs(row["precursor_mz"] - precursor) <= 10.]
                wrong = min(donors, key=lambda row: row[:3]) if donors else None
                for formula in proposed:
                    if (not utils.has_valid_els(formula)
                            or abs(utils.formula_mass(formula) + utils.ion_to_mass[ion] - precursor) > precursor * 1.e-5):
                        continue
                    fragments = {}
                    for arm, scan in (("real", observed), ("wrong", wrong[-1] if wrong else None), ("parent_only", None)):
                        if arm == "wrong" and scan is None:
                            vector, fragments[arm] = np.full(4096, np.nan, np.float32), 0
                        else:
                            data = None
                            if scan is not None:
                                peaks = np.column_stack((scan["ms2_mzs"], scan["ms2_normalized_intensities"]))
                                keep = (np.isfinite(peaks).all(axis=1) & (peaks[:, 0] > 0)
                                        & (peaks[:, 0] <= precursor + 1) & (peaks[:, 1] > 0))
                                data = utils.process_spec_file({"parentmass": precursor},
                                                              [("ms2", peaks[keep])], max_peaks=60)
                            assignment = utils.get_output_dict(f"{mid}_{arm}", data, formula, "ppm", 20., ion)
                            vector, fragments[arm] = encode_spectrum(assignment, instrument, utils, encoder)
                        inputs[arm].append(vector)
                    if fragments["parent_only"]:
                        raise ValueError("The parent-only control contains fragments")
                    obs = dict(adduct=adduct, fragments=fragments, wrong_gap_da=wrong[0] if wrong else None,
                               matched_10ppm=bool(wrong and wrong[0] <= precursor * 1.e-5 and fragments["wrong"]),
                               real_parent_max=float(np.max(np.abs(inputs["real"][-1] - inputs["parent_only"][-1]))))
                    observations.setdefault(mid, {})[formula] = obs
    return {arm: np.stack(values) for arm, values in inputs.items()}, observations


def blind():
    import numpy as np
    import torch
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    torch.set_num_threads(4)
    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3" or any(INPUT.rglob("labels.parquet")):
        raise ValueError("Blind scoring requires the pinned normalizer and no label mount")
    scans, formulas, eligible_pin = read_anonymous()
    if len(formulas) != SCOPED_CASES or eligible_pin != ELIGIBLE_PIN:
        raise ValueError("The original measured eligibility cohort changed")
    stock, stock_pin = original_stock()
    rank_seal_path = mounted(C34_ARCHIVE.split("/")[1], C34_ARCHIVE_SEAL)
    rank_seal = checked(rank_seal_path, C34_ARCHIVE_PIN)
    if (rank_seal["status"] != "sealed" or rank_seal["labels_mounted"] or rank_seal["competition_submission"]
            or rank_seal["eligibility_sha256"] != eligible_pin or rank_seal["stock_sha256"] != stock_pin):
        raise ValueError("C34 order is not bound to the original anonymous candidate source")
    c34_orders = checked(rank_seal_path.with_name(C34_ARCHIVE_ORDERS), rank_seal["ranking_sha256"])
    if (not set(c34_orders["per_formula"]) <= formulas.keys()
            or any(stock[mid] != items for mid, items in c34_orders["stock"].items())):
        raise ValueError("Archived C34 and original stock candidates disagree")
    vectors, observations = infer_views(scans, formulas)
    index = {(mid, formula): i for i, (mid, formula) in enumerate(
        (mid, formula) for mid, rows in observations.items() for formula in rows)}
    if len(observations) != SCOPED_CASES or len(index) != len(vectors["real"]):
        raise ValueError("No posterior coverage for an original measured query")
    np.savez_compressed(OUTPUT / POSTERIORS, molecule_ids=np.asarray([mid for mid, _ in index]),
                        formulas=np.asarray([formula for _, formula in index]), **vectors)
    generator = GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    identify = identity_function()

    @lru_cache(maxsize=24000)
    def features(literal):
        molecule = Chem.MolFromSmiles(literal)
        return (CalcMolFormula(molecule), np.asarray(generator.GetFingerprint(molecule).GetOnBits(), dtype=np.int32)
                ) if molecule is not None else (None, np.empty(0, dtype=np.int32))

    def logodds(vector):
        bounded = np.clip(vector, 1.e-5, 1. - 1.e-5)
        return np.log(bounded) - np.log1p(-bounded)

    residuals = {arm + "_residual": logodds(vectors[arm]) - logodds(vectors["parent_only"])
                 for arm in ("real", "wrong")}

    def reorder(pool, slots, i, arm):
        obs = observations[mids[i]][names[i]]
        base = arm.removesuffix("_residual")
        if base != "parent_only" and not obs["fragments"][base]:
            return slots
        reference = residuals[arm][i] if arm in residuals else vectors[arm][i]
        scores = {}
        for j in slots:
            bits = features(pool[j])[1]
            if not len(bits):
                return slots
            scores[j] = float(reference[bits].sum() / (len(bits) if arm in residuals else len(bits) ** .5))
        return sorted(slots, key=lambda j: (-scores[j], j))

    def rank_stock(mid, reference, width, arm):
        ordered, groups = list(reference), defaultdict(list)
        for j, literal in enumerate(reference[:width]):
            formula, _ = features(literal)
            if (mid, formula) in index:
                groups[formula].append(j)
        for formula, slots in groups.items():
            if len(slots) > 1:
                for old, new in zip(slots, reorder(reference, slots, index[mid, formula], arm), strict=True):
                    ordered[old] = reference[new]
        return ordered

    mids, names = zip(*index, strict=True)
    result, changes, counts = {}, Counter(), Counter()
    for mid in sorted(formulas):
        reference = stock[mid]
        heads = {arm: rank_stock(mid, reference, 5, arm) for arm in ARMS}
        wide = {arm: rank_stock(mid, reference, 25, arm) for arm in ARMS}
        choices = {}
        for formula, obs in observations[mid].items():
            pool = c34_orders["per_formula"].get(mid, {}).get(formula, {}).get("c34", ())
            if len(pool) != len(set(pool)) or len(pool) > 100 or any(
                features(literal)[0] != formula or identify(literal) is None for literal in pool
            ):
                raise ValueError("Invalid original fixed C34 pool")
            slots = list(range(len(pool)))
            choices[formula] = {"pool": pool, "orders": {arm: reorder(pool, slots, index[mid, formula], arm)
                                                       for arm in ARMS}, "obs": obs}
            counts["c34_candidate_positions"] += len(pool)
        changes.update(f"{group}/{arm}" for group, orders in (("head5", heads), ("stock25", wide))
                       for arm, order in orders.items() if order != reference)
        counts.update(("wrong_10ppm_query",) if any(x["matched_10ppm"] for x in observations[mid].values()) else ())
        counts.update(("wrong_10da_query",) if any(x["fragments"]["wrong"] for x in observations[mid].values()) else ())
        result[mid] = dict(choices=choices, head5=heads, stock25=wide)
    order_pin = emit(OUTPUT / ORDERS, result)
    seal = dict(status="sealed", scope=SCOPE, runtime_sha256=file_pin(Path(__file__)), cases=len(result),
                no_labels=True, competition_submission=False, model_sha256=WEIGHT_PIN,
                eligibility_sha256=eligible_pin, measured_overlap_sha256=OVERLAP_PIN,
                c34_archive_sha256=C34_ARCHIVE_PIN, original_stock_sha256=stock_pin, hypotheses=len(index),
                posterior_sha256=file_pin(OUTPUT / POSTERIORS), orders_sha256=order_pin, counts=counts,
                changes=changes, morgan_controls=verify_morgan_semantics())
    emit(OUTPUT / SEAL, seal)
    print(json.dumps(seal), flush=True)


def grade():
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    path = mounted(BLIND_REF.split("/")[1], SEAL)
    seal = checked(path, BLIND_SEAL_PIN)
    result = checked(path.with_name(ORDERS), seal["orders_sha256"])
    labels_file = check(mounted(LABEL_SLUG, "labels.parquet"), LABEL_PIN)
    labels = pq.read_table(labels_file, columns=["molecule_id", "truth_smiles", "truth_key", "generic_murcko"]).to_pylist()
    stock, stock_pin = original_stock()
    if (seal["status"] != "sealed" or not seal["no_labels"] or seal["competition_submission"]
            or digest(path.with_name(POSTERIORS)) != seal["posterior_sha256"]
            or seal["eligibility_sha256"] != ELIGIBLE_PIN or seal["model_sha256"] != WEIGHT_PIN
            or seal["original_stock_sha256"] != stock_pin or len(result) != SCOPED_CASES
            or not result.keys() <= {r["molecule_id"] for r in labels}
            or len({r["generic_murcko"] for r in labels}) != len(labels)):
        raise ValueError("The isolated grade inputs do not match the sealed blind run")
    strict_ids = None
    if CATALOG_REPORT_PIN:
        catalog = mounted(CATALOG_REF.split("/")[1], "mist_aug_4m_overlap.json")
        audit = checked(catalog, CATALOG_REPORT_PIN)
        if (audit["status"] != "scored" or not audit["strict_eligibility_exported"] or audit["held_labels_exported"]
                or audit["weight_sha256"] != WEIGHT_PIN or audit["catalog_sha256"] != CATALOG_PIN):
            raise ValueError("Unverified author synthetic catalog isolation")
        strict_ids = set(checked(catalog.with_name("mist_aug_4m_eligible.json"), audit["eligible_sha256"])["e18057"])
        panel = audit["panels"]["e18057"]
        if len(strict_ids) != panel["no_catalog_match"] or not strict_ids <= result.keys():
            raise ValueError("Synthetic isolation list does not bind this cohort")
    identify = identity_function()

    def rank(items, target):
        return next((j for j, literal in enumerate(items, 1) if identify(literal) == target), 0)

    rows = []
    for label in labels:
        mid = label["molecule_id"]
        if mid not in result:
            continue
        truth = label["truth_smiles"]
        target = identify(truth)
        if target is None or target[0] != label["truth_key"]:
            raise ValueError("The independent label differs from its normalized identity")
        rd_formula = CalcMolFormula(Chem.MolFromSmiles(truth))
        data = result[mid]
        measured = data["choices"].get(rd_formula)
        item = dict(mid=mid, matched=measured["obs"] if measured else None)
        for group, width in (("head5", 5), ("stock25", 25)):
            expected = stock[mid]
            values = {"original": rank(expected, target)}
            for arm in ARMS:
                order = data[group][arm]
                if Counter(order) != Counter(expected) or order[width:] != expected[width:]:
                    raise ValueError("A blind order changed the fixed original slate")
                values[arm] = rank(order, target)
            item[group] = values
        if measured:
            pool = measured["pool"]
            item["c34"] = {"original": rank(pool, target)}
            for arm in ARMS:
                order = measured["orders"][arm]
                if sorted(order) != list(range(len(pool))):
                    raise ValueError("A modeled order changed the C34 budget")
                item["c34"][arm] = rank([pool[j] for j in order], target)
        rows.append(item)

    def rr(r):
        return 1. / r if 0 < r <= 25 else 0.

    def summarize(selected, key):
        if not selected:
            return {"cases": 0}
        return dict(cases=len(selected), arms={
            arm: dict(mrr25=float(np.mean([rr(row[key][arm]) for row in selected])),
                      top1=sum(row[key][arm] == 1 for row in selected),
                      top5=sum(0 < row[key][arm] <= 5 for row in selected),
                      top25=sum(0 < row[key][arm] <= 25 for row in selected),
                      top100=sum(0 < row[key][arm] <= 100 for row in selected))
            for arm in ("original", *ARMS)})

    def paired(selected, key, baseline):
        if not selected:
            return {"cases": 0}
        delta = np.array([rr(row[key]["real"]) - rr(row[key][baseline]) for row in selected])
        sample = np.random.default_rng(7520261201).integers(0, len(delta), size=(4096, len(delta)))
        return dict(cases=len(delta), mrr25_delta=float(delta.mean()), improved=int((delta > 0).sum()),
                    worse=int((delta < 0).sum()), ci95_by_scaffold=np.quantile(delta[sample].mean(1), [.025, .975]).tolist())

    def panel(selected):
        routed = [row for row in selected if "c34" in row]
        paired_wrong = [row for row in routed if row["matched"]["fragments"]["real"] and row["matched"]["fragments"]["wrong"]]
        strict_wrong = [row for row in paired_wrong if row["matched"]["matched_10ppm"]]
        return dict(head5=summarize(selected, "head5"), stock25=summarize(selected, "stock25"),
                    c34_true_formula_after_freeze=summarize(routed, "c34"),
                    contrasts=dict(head5_real_vs_original=paired(selected, "head5", "original"),
                                   c34_headroom=sum(0 < row["c34"]["original"] for row in routed),
                                   c34_real_vs_original=paired(routed, "c34", "original"),
                                   c34_real_vs_parent=paired(routed, "c34", "parent_only"),
                                   c34_real_vs_wrong_10da=paired(paired_wrong, "c34", "wrong"),
                                   c34_real_vs_wrong_10ppm=paired(strict_wrong, "c34", "wrong")))

    summary = dict(status="scored", runtime_sha256=file_pin(Path(__file__)), scope=SCOPE,
                   competition_submission=False, individual_labels_exported=False, blind_seal_sha256=BLIND_SEAL_PIN,
                   fully_route_bound_catalog_report_sha256=CATALOG_REPORT_PIN, experimental_panel=panel(rows))
    if strict_ids is not None:
        summary["synthetic_catalog_strata"] = {
            "no_catalog_identity_or_scaffold_match": panel([row for row in rows if row["mid"] in strict_ids]),
            "identity_or_scaffold_possible_exposure": panel([row for row in rows if row["mid"] not in strict_ids]),
        }
    emit(OUTPUT / GRADE, summary)
    print(json.dumps(summary), flush=True)


def build(stage, out, blind_pin=None, catalog_pin=None):
    shared = run_path(str(HERE.parent / "virtual_np/build.py"))
    reference = json.loads((REFS / "075-e18057-mist-noaug-transfer-2026-12-01.json").read_bytes())
    old_rank, overlap = (reference[key] for key in ("rank", "overlap"))
    if any(r.get("status") != "VERIFIED" or r.get("kaggle_status") != "COMPLETE" for r in (old_rank, overlap)):
        raise ValueError("Expected original verified anonymous C34 archive and measured-train isolation")
    constants = dict(SCOPE=SCOPE, SCOPED_CASES=SCOPED_CASES, ARMS=ARMS,
                     CASES=c34.CASES, STOCK_LIMIT=c34.STOCK_LIMIT, STOCK_FILE=c34.STOCK_FILE,
                     C34=c34.C34, C34_SEAL=c34.C34_SEAL, QUERY_MANIFEST=c34.QUERY_MANIFEST,
                     ELIGIBLE_PIN=overlap["result"]["eligible_sha256"], POSTERIORS=POSTERIORS, ORDERS=ORDERS, SEAL=SEAL,
                     WEIGHT_PIN=aug.WEIGHT_PIN)
    if stage == "blind":
        keys = ("SUPPORTED", "ROWS", "QUERY_SLUG", "QUERY_PIN", "FORMULA_SLUG", "FORMULA_PIN", "FORMULA_ARMS",
                "ROSTER_PIN", "OVERLAP", "ELIGIBLE")
        constants.update({key: getattr(native, key) for key in keys})
        constants.update(ASSET_SLUG=bridge.ASSET_SLUG, SOURCE=bridge.SOURCE, SOURCE_PIN=bridge.SOURCE_PIN,
                         OVERLAP_SLUG=overlap["ref"].split("/")[1], OVERLAP_PIN=overlap["aggregate_sha256"],
                         MODEL_REF=aug.MODEL_REF, AUTHOR_PIN=aug.AUTHOR_PIN, C34_ARCHIVE=old_rank["ref"],
                         C34_ARCHIVE_SEAL=archive.RANKING_SEAL, C34_ARCHIVE_ORDERS=archive.RANKING,
                         C34_ARCHIVE_PIN=old_rank["aggregate_sha256"])
        mounts = (f"{native.OWNER}/{bridge.ASSET_SLUG}/1", overlap["ref"], f"{native.OWNER}/{native.QUERY_SLUG}/2",
                  f"{native.OWNER}/{native.FORMULA_SLUG}/2", aug.MODEL_REF, old_rank["ref"], c34.C34)
        behavior = (native.read_anonymous, aug.pick_native_scan, aug.encode_spectrum, mist.verify_morgan_semantics,
                    infer_views, blind)
    else:
        if len(blind_pin or "") != 64 or catalog_pin is not None and len(catalog_pin) != 64:
            raise ValueError("Grade requires a verified blind seal and an optional exact catalog report")
        constants.update(LABEL_SLUG=native.LABEL_SLUG, LABEL_PIN=native.LABEL_PIN, BLIND_REF=BLIND_REF,
                         BLIND_SEAL_PIN=blind_pin, CATALOG_REPORT_PIN=catalog_pin, CATALOG_REF=aug.CATALOG_REF,
                         CATALOG_PIN=aug.CATALOG_PIN, GRADE=GRADE)
        mounts = (BLIND_REF, f"{native.OWNER}/{native.LABEL_SLUG}/2", c34.C34)
        if catalog_pin:
            mounts += (aug.CATALOG_REF,)
        behavior = (grade,)
    source = "\n\n".join((
        "import hashlib,json,subprocess,sys,tarfile,tempfile,zipfile\n"
        "from collections import Counter,defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\n"
        "from pathlib import Path\nINPUT=inputs=Path('/kaggle/input')\nOUTPUT=out=Path('/kaggle/working')",
        shared["METRIC_BOOTSTRAP"], "\n".join(f"{key}={value!r}" for key, value in constants.items()),
        functions(HERE.parent / "formula_fiddle/catalog_prior.py", ("checked", "digest", "emit")),
        functions(HERE.parent / "virtual_np/c39_request_cache.py", ("identity_function",)),
        *(getsource(method) for method in (bridge.mounted, bridge.file_pin, bridge.check, c34.original_stock, *behavior)),
        f"{stage}()\n",
    ))
    receipt = native.package(out, stage, source, mounts, False, datasets=(shared["WHEEL"],),
                             image=shared["IMAGE"], version=BLIND_VERSION if stage == "blind" else 1, workflow=SLUG)
    return dict(receipt, stage=stage, output=SEAL if stage == "blind" else GRADE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("blind", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blind-pin")
    parser.add_argument("--catalog-pin")
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
