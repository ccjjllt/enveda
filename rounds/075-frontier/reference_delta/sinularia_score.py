"""Join the four author structure cards after sealing predictions, then audit frozen catalogs."""

from collections import Counter
from hashlib import sha256
from itertools import islice
import csv
import json
import multiprocessing as mp
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

from c39_request_cache import identity_function
import snapshot_windows as snapshots
from sinularia_blind import load_queries, measured_neutral


def summary(rows, method):
    assessed = [r for r in rows if r["available_methods"][method]]
    ranks = [r["ranks"][method] for r in assessed]
    return dict(compounds=len(assessed), hits={k: sum(r is not None and r <= k for r in ranks) for k in (1, 5, 25)},
                mrr25=sum(1 / r for r in ranks if r is not None and r <= 25) / len(ranks) if ranks else None)


def author_truth(cards, selection):
    cards = dict(cards)
    normalize = identity_function()
    labels = {}
    covered = set()
    for record in selection["receipts"]:
        name = record["npmrd"]
        rows = record.get("selection", [])
        if len(rows) != record["selected_scans"] or len({r["raw_scan_id"] for r in rows}) != len(rows):
            raise ValueError("Source selection is incomplete")
        ids = {r["molecule_id"] for r in rows}
        if len(ids) > 1 or (ids and covered & ids):
            raise ValueError("A candidate query was assigned to two author structures")
        covered.update(ids)
        card = cards.pop(name)
        mol = Chem.MolFromSmiles(card["smiles"])
        if mol is None or Chem.MolToInchiKey(mol) != record["raw_inchikey"]:
            raise ValueError("Author structure not bound to the source acquisition: " + name)
        metric = normalize(card["smiles"])
        if metric is None or CalcMolFormula(mol) != card["formula"]:
            raise ValueError("Invalid normalization or source formula: " + name)
        labels[name] = dict(query=next(iter(ids), None), expected_scans=sorted(r["spectrum_id"] for r in rows),
                            raw_inchikey=record["raw_inchikey"], identity=metric, mass=CalcExactMolWt(mol),
                            formula=card["formula"], source=card["source"], sha256=card["sha256"])
    if cards:
        raise ValueError("Unused author cards")
    return labels


def formula_results(labels, predictions, scans):
    rows = []
    methods = {"mass_only": ("mass_only", "rank"), "fragment": ("source_fragment_model", "rank"),
               "fragment_raw": ("source_fragment_model", "raw_fragment_rank")}
    for accession, lab in labels.items():
        q = lab["query"]
        predicted = predictions[q] if q is not None else {}
        available = {arm: predicted.get(table) is not None for arm, (table, _) in methods.items()}
        if sorted(predicted.get("scan_ids", [])) != lab["expected_scans"]:
            raise ValueError("Prediction/author scan joins disagree")
        ranks, leaders = {}, {}
        for arm, (table, rank) in methods.items():
            ranking = predicted.get(table) or []
            ranks[arm] = next((r[rank] for r in ranking if r["formula"] == lab["formula"]), None)
            leaders[arm] = min(ranking, key=lambda r: r[rank])["formula"] if ranking else None
        rows.append(dict(accession=accession, query=q, formula=lab["formula"], available_methods=available,
                         ranks=ranks, leaders=leaders, scans=len(scans.get(q, [])),
                         adducts=predicted.get("adducts", {}),
                         neutral_mass_error_ppm=[1e6 * (measured_neutral(s)/lab["mass"] - 1) for s in scans.get(q, [])]))
    return dict(rows=rows, methods={arm: summary(rows, arm) for arm in methods})


def windows(labels, grouped):
    by_sample = {}
    for name, card in labels.items():
        mass = card["mass"]
        half = max(.0003, mass * 2e-6)
        items = [dict(id="theoretical", lower=mass-half, upper=mass+half)]
        for s in grouped.get(card["query"], []):
            observed = measured_neutral(s)
            items.append(dict(id=s["spectrum_id"], lower=observed/(1+4.6e-6), upper=observed/(1-3e-6)))
        by_sample[name] = items
    return by_sample


def index_results(labels, limits):
    from frozen_indexes import MAIN, TRAIN, digest, find, scan, store
    train = find("casmi26-natural-product-panel-benchmark", "structures.parquet")
    pool = find("casmi26-v2-pool", "pool_meta.parquet")
    if digest(train) != TRAIN or digest(pool) != MAIN:
        raise ValueError("Frozen training identities or pool do not match")
    training = pd.read_parquet(train, columns=["inchikey14", "scorer_key"])
    train_keys = set(training["inchikey14"]) | set(training["scorer_key"])
    main = pd.read_parquet(pool, columns=["key", "mass", "smiles"])
    vt = store("casmi26-vt0", "vt")
    if len(vt[0]) != 47_702_392:
        raise ValueError("Invalid VT0 index")
    pubchem = {tier: store("casmi26-pubchem-popularity-prior", tier)
               for tier in ("pc", "delta_pc", "growth_pc")}
    normalize = identity_function()
    output = {}
    for name, label in labels.items():
        norm = label["identity"]
        raw_key = label["raw_inchikey"][:14]
        arms = limits[name]
        in_mass = main["key"].isin([raw_key, norm[0]])
        for w in arms:
            in_mass |= main["mass"].between(w["lower"], w["upper"])
        matching = {int(i): float(row.mass) for i, row in main[in_mass].iterrows() if normalize(row.smiles) == norm}
        by_arm = {
            w["id"]: dict(main_matches=[i for i, m in matching.items() if w["lower"] <= m <= w["upper"]],
                          vt0=scan(vt, norm, label["mass"], w["lower"], w["upper"]),
                          pubchem={tier: scan(index, norm, label["mass"], w["lower"], w["upper"])
                                   for tier, index in pubchem.items()})
            for w in arms
        }
        output[name] = dict(training_key_present=raw_key in train_keys or norm[0] in train_keys,
                            main_matches_all_extracted=matching, windows=by_arm)
    return output


def full_snapshot_results(labels, limits):
    csv.field_size_limit(64 * 1024 * 1024)
    result = {}
    with mp.get_context("fork").Pool(4, initializer=snapshots.initialize, initargs=(limits,)) as workers:
        for source in snapshots.PINS:
            counts, candidates = Counter(), []
            batches = snapshots.batches(snapshots.rows(source, counts))
            while tasks := list(islice(batches, 16)):
                for stats, hits in workers.map(snapshots.scan, tasks):
                    counts.update(stats)
                    candidates.extend(hits)
            expected = counts["nonempty_smiles"] + counts["malformed_width"] + counts["missing_smiles"]
            if counts["source_rows"] != expected or counts["source_rows"] <= 0:
                raise ValueError("Incomplete raw snapshot")
            by_source = {}
            for name, label in labels.items():
                keep = [r for r in candidates if r["query"] == name]
                selection = {}
                for arm in limits[name]:
                    key = arm["id"]
                    arm_rows = [r for r in keep if key in r["scans"]]
                    selection[key] = dict(rows=len(arm_rows),
                                          identities=len({(r["metric_key"], r["heavy"]) for r in arm_rows}),
                                          truth_witnesses=[r["accession"] for r in arm_rows
                                                           if (r["metric_key"], r["heavy"]) == label["identity"]])
                by_source[name] = selection
            result[source] = dict(source_counts=counts, by_sample=by_source)
            print(source, counts, flush=True)
    return result


def run(query_blob, preparation_blob, seal_blob, ranks_blob, card_blob, source_hashes, out):
    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected official metric runtime")
    names = ("query", "preparation", "formula_seal", "formula_predictions", "cards")
    for name, data in zip(names, (query_blob, preparation_blob, seal_blob, ranks_blob, card_blob), strict=True):
        if sha256(data).hexdigest() != source_hashes[name]:
            raise ValueError("Input digest mismatch: " + name)
    seal = json.loads(seal_blob)
    preparation = json.loads(preparation_blob)
    if (seal["status"] != "sealed" or seal["prediction_sha256"] != source_hashes["formula_predictions"] or
            seal["query_sha256"] != preparation["query_sha256"] or seal["query_sha256"] != source_hashes["query"]):
        raise ValueError("Mismatched source curation and anonymous predictions")
    grouped = load_queries(query_blob, seal["query_sha256"])
    labels = author_truth(json.loads(card_blob), preparation)
    predictions = json.loads(ranks_blob)
    if {r["query"] for r in labels.values() if r["query"]} != grouped.keys() or predictions.keys() != grouped.keys():
        raise ValueError("Roster mismatch between predictions, acquisition and author cards")
    formula = formula_results(labels, predictions, grouped)
    limits = windows(labels, grouped)
    indexes = index_results(labels, limits)
    full = full_snapshot_results(labels, limits)
    result = dict(status="scored", source_hashes=source_hashes, labels=labels, bounded_windows=limits,
                  formula=formula, candidate_indexes=indexes, full_snapshots=full,
                  caveat="The source-curation matches precursors to established isolates and assigns the adduct using the author "
                         "mass. Predictions receive only anonymized MS2 and the curated adduct. Formula scoring is conditional "
                         "on that adduct and applies to retained scans. A catalog miss only covers the listed pinned snapshots.")
    (out / "sinularia_formula_and_coverage.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
