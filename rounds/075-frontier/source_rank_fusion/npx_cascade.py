"""Replay the released E180X and VT after the frozen NPX stage intervention."""

from collections import Counter
import csv
from hashlib import file_digest, sha256
from io import StringIO
import json
from pathlib import Path

from npx_helpers import dump, mounted, payload, rankings, summary
from author_cascade import ex_keyer, ex_reorder, ex_sets, merge, RULE

OUT = Path("/kaggle/working")
COMP = "enveda-casmi26-molecule-id-mass-spectra"
TRAIN_SHA = "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"
POOL_SHA = "82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0"
SEAL = "npx_cascade_seal.json"
PREDICTED = "npx_cascade_predictions.json"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def e180_sets(tmp, audit):
    inputs = Path("/kaggle/input")
    train, = (p for p in inputs.rglob("train.parquet") if COMP in {s.lower() for s in p.parts})
    pool = mounted("casmi26-v2-pool", "pool_meta.parquet")
    tables = {"pool_meta": pool}
    if "natural_products" in audit["tables"]:
        tables["natural_products"] = mounted("casmi26-natural-product-knowledge-table", "natural_products.parquet")
    sources = {name: digest(path) for name, path in tables.items()}
    if digest(train) != TRAIN_SHA or sources["pool_meta"] != POOL_SHA:
        raise ValueError("Different training table or main pool")
    for name, path in tables.items():
        (tmp / (name + ".parquet")).symlink_to(path)
    a, b, details = ex_sets(train, tmp)
    for field in ("e180", "other", "natural", "tier_a", "tier_b", "tables"):
        if details[field] != audit[field]:
            raise ValueError("Original E180X membership audit does not reproduce: " + field)
    return a, b, dict(training_sha256=TRAIN_SHA, tables=sources, counts=details)


def align_overlay(record, archived_tower, new_tower):
    if (len(set(archived_tower)) != len(archived_tower) or
            Counter(new_tower) != Counter(archived_tower)):
        raise ValueError("A saved VT record can only be reused for a permutation")
    indexed = {s: i for i, s in enumerate(archived_tower)}
    order = [indexed[s] for s in new_tower]
    aligned = dict(record)
    for field in ("tower_keys", "tower_fz"):
        values = record[field]
        if len(values) != len(archived_tower):
            raise ValueError("Incomplete saved tower evidence")
        aligned[field] = [values[i] for i in order]
    return aligned


def read_npf(seal_sha, gpu_sha, queries):
    seal_path = mounted("enveda-075-mb110-v168-npf", "npf_transfer_seal.json")
    seal = json.loads(payload(seal_path, seal_sha))
    if (seal["status"] != "sealed" or seal["gpu_seal_sha256"] != gpu_sha or seal["n"] != len(queries)):
        raise ValueError("NPF was not sealed for this same GPU run")
    ranked = json.loads(payload(seal_path.parent / "npf_transfer_predictions.json", seal["prediction_sha256"]))
    if ranked.keys() != queries:
        raise ValueError("Different NPF query roster")
    return ranked


def predict(tmp, cohort, npx_slug, source_slug, npx_seal_sha, query_sha, npf_seal_sha=None):
    import pandas as pd
    import pyarrow.parquet as pq

    npx_path = mounted(npx_slug, "npx_head_protection_seal.json")
    npx_seal = json.loads(payload(npx_path, npx_seal_sha))
    locked = json.loads(payload(npx_path.parent / "npx_head_protection_predictions.json",
                                npx_seal["prediction_sha256"]))
    if npx_seal["status"] != "sealed" or npx_seal["cohort"] != cohort:
        raise ValueError("Wrong precommitted NPX archive")
    src_name = cohort + "_koushik_seal.json"
    gpu_path = mounted(source_slug, src_name)
    gpu = json.loads(payload(gpu_path, npx_seal["source_sha256"][src_name]))
    if gpu["queries_sha256"] != query_sha or gpu["virtual"]["neural_weights"] != [.125, .375, .15]:
        raise ValueError("Different query or VT source")
    work = gpu_path.parent
    observed = {}

    def read(name):
        content = payload(work / name, npx_seal["source_sha256"].get(name, gpu["hashes"].get(name)))
        observed[name] = sha256(content).hexdigest()
        return content

    original_tower = rankings(read("submission_before_vt.csv"))
    stock = rankings(read("koushik_stock.csv"))
    audit = json.loads(read("e180x_audit.json"))
    if audit["status"] != "applied" or audit["use_tier_b"] is not True:
        raise ValueError("The archived E180X must have applied both tiers")
    a, b, tier_source = e180_sets(tmp, audit)
    vt = json.loads(read("vt_lists.json"))
    pre_apex = rankings(read("submission_pre_apex_extlib.csv"))
    before_uniq = rankings(read("submission_pre_uniq.csv")) if (work / "submission_pre_uniq.csv").exists() else {}
    query = tmp / "query.parquet"
    payload(query, query_sha)
    modes = pq.read_table(query, columns=["molecule_id", "ionization_mode"]).to_pandas()
    positives = modes["ionization_mode"].astype(str).str.lower().str.startswith("pos").groupby(
        modes["molecule_id"].astype(str)).all().to_dict()
    evidence = work / "frozen_candidate_evidence.parquet"
    lib = pd.read_parquet(evidence, columns=["molecule_id", "library_max"]).groupby(
        "molecule_id")["library_max"].max().to_dict()
    observed[evidence.name] = digest(evidence)
    if any(set(rows) != set(stock) for rows in (original_tower, vt, locked["candidates"], positives)):
        raise ValueError("VT and precommitted NPX inputs do not have the same query roster")
    gpu_sha = digest(gpu_path)
    npf = read_npf(npf_seal_sha, gpu_sha, stock.keys()) if npf_seal_sha else None
    key = ex_keyer()
    predictions, audit_rows = {}, {}
    for mid, data in locked["candidates"].items():
        before_vt = original_tower[mid]
        record = vt[mid]
        old = data["post_npx"]
        if data["stock"] != stock[mid]:
            raise ValueError("Npx replay references a different stock list")
        if ex_reorder(old, list(map(key, old)), a, b) != before_vt:
            raise ValueError("Original E180X output differs from the archive for " + mid)

        def apply(tower):
            active = (lib.get(mid, 0.0) >= .825 or not positives[mid] or
                      pre_apex.get(mid, tower)[0] != before_uniq.get(mid, tower)[0])
            return (merge(tower, align_overlay(record, before_vt, tower), RULE) if active else tower), active

        baseline, eligible = apply(before_vt)
        if baseline != stock[mid]:
            raise ValueError("Original VT output differs from the archive for " + mid)
        predictions[mid] = {"stock": baseline}
        actions = audit_rows[mid] = dict(precommitted=locked["decisions"][mid]["stage_action"], original_vt_active=eligible)
        if npf is None:
            arms = {"protected_npx": data["stage_guard"], "without_npx": data["pre_npx"]}
        else:
            source = npf[mid]
            if source["stock"] != baseline or source["post_npx"] != old:
                raise ValueError("The frozen NPF and NPX archives use different controls")
            arms = {"npf": source["author_stage"], "npf_table_only": source["author_stage_table_only"]}
            if any(order[0] != old[0] for order in arms.values()):
                raise ValueError("NPF changed the head before E180X")
        for name, alternate in arms.items():
            new_tower = ex_reorder(alternate, list(map(key, alternate)), a, b)
            final, new_eligible = apply(new_tower)
            predictions[mid][name] = final
            actions[name] = dict(e180x_list_changed=new_tower != before_vt,
                                 e180x_head_changed=new_tower[0] != before_vt[0], vt_active=new_eligible,
                                 final_list_changed=final != baseline, final_head_changed=final[0] != baseline[0])
    d = dump(OUT / PREDICTED, dict(predictions=predictions, actions=audit_rows))
    dump(OUT / SEAL, dict(status="sealed", cohort=cohort, rows=len(stock), prediction_sha256=d,
                         npx_seal_sha256=npx_seal_sha, npf_seal_sha256=npf_seal_sha,
                         parent_gpu_sha256=gpu_sha, input_sha256=observed,
                         query_sha256=query_sha, e180x_tiers=tier_source,
                         stock_rows_exact_e180x=len(stock), stock_rows_exact_vt=len(stock)))


def grade(tmp, slug, seal_sha, label_sha):
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function

    seal_path = mounted(slug, SEAL)
    seal = json.loads(payload(seal_path, seal_sha))
    frozen = json.loads(payload(seal_path.parent / PREDICTED, seal["prediction_sha256"]))
    p = tmp / "labels.parquet"
    payload(p, label_sha)
    labels = pq.read_table(p, columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    arms = ("stock", "npf", "npf_table_only") if seal.get("npf_seal_sha256") else (
        "stock", "protected_npx", "without_npx")
    if {r["molecule_id"] for r in labels} != set(frozen["predictions"]) or len(labels) != seal["rows"]:
        raise ValueError("Different or incomplete held-out labels")
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        if truth is None or truth[0] != label["truth_key"]:
            raise ValueError("Label fails official identity normalization")
        row = {"molecule_id": mid, "scaffold": label["scaffold"]}
        for arm in arms:
            row[arm] = next((i for i, smiles in enumerate(frozen["predictions"][mid][arm], 1)
                             if identify(smiles) == truth), 0)
        rows.append(row)
    metrics = {arm: summary(rows, arm, "stock") for arm in arms}
    p = OUT / "npx_cascade_rows.csv"
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    actions = frozen["actions"]
    dump(OUT / "npx_cascade_result.json", dict(
        status="scored", cohort=seal["cohort"], seal_sha256=seal_sha, labels_sha256=label_sha,
        metrics=metrics, per_query_sha256=digest(p),
        changed={arm: {field: sum(r[arm][field] for r in actions.values())
                       for field in ("e180x_head_changed", "final_head_changed", "final_list_changed")}
                 for arm in arms[1:]},
        differences={mid: row for mid, row in actions.items() if row["precommitted"]},
    ))
