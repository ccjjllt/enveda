"""Separate NPX input ordering from the adaptive VT eligibility decision."""

import csv
import json

from author_cascade import RULE, ex_keyer, ex_reorder, merge
from npx_cascade import align_overlay, digest, e180_sets
from npx_helpers import dump, mounted, payload, rankings, summary


SEAL = "vt_stratum_seal.json"
PREDICTIONS = "vt_stratum_predictions.json"
INPUTS = {
    "stock": ("post_npx", "stock"),
    "protect_npx": ("stage_guard", "protected_npx"),
    "skip_npx": ("pre_npx", "without_npx"),
}
ROUTES = ("author", "locked", "actual_apex")


def predict(tmp, out, config):
    import pandas as pd
    import pyarrow.parquet as pq

    cascade_path = mounted(config["cascade_slug"], "npx_cascade_seal.json")
    cascade = json.loads(payload(cascade_path, config["cascade_sha256"]))
    old_run = json.loads(payload(cascade_path.with_name("npx_cascade_predictions.json"),
                                 cascade["prediction_sha256"]))
    if (cascade["status"], cascade["cohort"], cascade["rows"], cascade["stock_rows_exact_e180x"],
            cascade["stock_rows_exact_vt"]) != ("sealed", "mb110", 110, 110, 110):
        raise ValueError("Invalid paired cascade receipt")
    npx_path = mounted(config["npx_slug"], "npx_head_protection_seal.json")
    npx = json.loads(payload(npx_path, cascade["npx_seal_sha256"]))
    earlier = json.loads(payload(npx_path.with_name("npx_head_protection_predictions.json"),
                                 npx["prediction_sha256"]))
    gpu_path = mounted(config["gpu_slug"], "mb110_koushik_seal.json")
    gpu = json.loads(payload(gpu_path, cascade["parent_gpu_sha256"]))
    if gpu["queries_sha256"] != cascade["query_sha256"]:
        raise ValueError("Different frozen queries")
    work = gpu_path.parent

    def read(name):
        return payload(work / name, cascade["input_sha256"][name])

    if (work / "submission_pre_uniq.csv").exists():
        raise ValueError("MB110 requires the original missing UNIQ snapshot")
    apex_path = work / "apex_extlib_audit.json"
    apex = json.loads(payload(apex_path))
    if (apex.get("status"), sorted(apex.get("sources", [])), apex.get("molecules")) != (
            "excluded by source", ["gnps", "massbank"], 110):
        raise ValueError("Actual APEX zero is not established")
    table_a, table_b, tier = e180_sets(tmp, json.loads(read("e180x_audit.json")))
    if tier["tables"] != cascade["e180x_tiers"]["tables"]:
        raise ValueError("Different E180X tables")
    before_vt = rankings(read("submission_before_vt.csv"))
    stock = rankings(read("koushik_stock.csv"))
    pre_apex = rankings(read("submission_pre_apex_extlib.csv"))
    vt = json.loads(read("vt_lists.json"))
    evidence = work / "frozen_candidate_evidence.parquet"
    if digest(evidence) != cascade["input_sha256"][evidence.name]:
        raise ValueError("Different library strength input")
    lm = pd.read_parquet(evidence, columns=["molecule_id", "library_max"]).groupby(
        "molecule_id")["library_max"].max().to_dict()
    query = tmp / "query.parquet"
    payload(query, cascade["query_sha256"])
    q = pq.read_table(query, columns=["molecule_id", "ionization_mode"]).to_pandas()
    all_positive = q["ionization_mode"].astype(str).str.lower().str.startswith("pos").groupby(
        q["molecule_id"].astype(str)).all().to_dict()
    ids = set(stock)
    if len(ids) != 110 or any(set(group) != ids for group in (
            before_vt, pre_apex, vt, earlier["candidates"], earlier["decisions"],
            old_run["actions"], old_run["predictions"], all_positive)):
        raise ValueError("Different queries among pinned sources")

    key = ex_keyer()
    predictions, actions = {}, {}
    for mid in sorted(ids):
        previous = earlier["candidates"][mid]
        archived = before_vt[mid]
        always_on = bool(lm.get(mid, 0.0) >= .825 or not all_positive[mid])
        original = always_on or pre_apex[mid][0] != archived[0]
        if original != old_run["actions"][mid]["original_vt_active"]:
            raise ValueError("Old eligibility differs for " + mid)
        prediction, action = {}, {}
        for input_name, (source_field, old_field) in INPUTS.items():
            candidates = previous[source_field]
            ordered = ex_reorder(candidates, list(map(key, candidates)), table_a, table_b)
            if input_name == "stock" and ordered != archived:
                raise ValueError("Original E180X differs for " + mid)
            record = align_overlay(vt[mid], archived, ordered)
            fallback = ordered[0] != pre_apex[mid][0]
            mask = dict(author=always_on or fallback, locked=original, actual_apex=always_on)
            for route in ROUTES:
                prediction[f"{input_name}_{route}"] = (
                    merge(ordered, record, RULE) if mask[route] else ordered)
            if prediction[f"{input_name}_author"] != old_run["predictions"][mid][old_field]:
                raise ValueError("Prior cascade differs for " + mid + "/" + input_name)
            action[f"{input_name}_pre_vt_head"] = ordered[0]
            action[f"{input_name}_fallback"] = fallback
            action.update({f"{input_name}_{route}_active": on for route, on in mask.items()})
        if stock[mid] != prediction["stock_author"] or prediction["stock_locked"] != stock[mid]:
            raise ValueError("Original VT differs for " + mid)
        predictions[mid] = prediction
        actions[mid] = dict(action, pre_apex_head=pre_apex[mid][0], always_on=always_on,
                            actual_apex_changed=False, protected=earlier["decisions"][mid]["stage_action"])
    prediction_sha = dump(out / PREDICTIONS, dict(predictions=predictions, actions=actions))
    dump(out / SEAL, dict(
        status="sealed", rows=110, prediction_sha256=prediction_sha,
        cascade_sha256=config["cascade_sha256"], gpu_seal_sha256=cascade["parent_gpu_sha256"],
        npx_seal_sha256=cascade["npx_seal_sha256"], query_sha256=cascade["query_sha256"],
        source_hashes=cascade["input_sha256"], apex_audit_sha256=digest(apex_path),
        e180x_source=tier, missing_pre_uniq=True, apex_confirmed_changes=0,
        stock_e180x_equal=110, stock_vt_equal=110, previous_cascade_equal=330,
        source_sha256=digest(tmp / "vt_stratum_factorial.py"),
        route_counts={f"{arm}_{route}": sum(r[f"{arm}_{route}_active"] for r in actions.values())
                      for arm in INPUTS for route in ROUTES},
    ))
    print("Sealed all nine cells", prediction_sha, flush=True)


def grade(tmp, out, slug, seal_sha, label_sha):
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function

    p = mounted(slug, SEAL)
    seal = json.loads(payload(p, seal_sha))
    frozen = json.loads(payload(p.with_name(PREDICTIONS), seal["prediction_sha256"]))
    labels = tmp / "labels.parquet"
    payload(labels, label_sha)
    truth_rows = pq.read_table(labels, columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    ids = set(frozen["predictions"])
    if (seal["status"], seal["rows"], seal["stock_vt_equal"], seal["previous_cascade_equal"]) != (
            "sealed", 110, 110, 330) or len(truth_rows) != 110 or {r["molecule_id"] for r in truth_rows} != ids:
        raise ValueError("Incomplete held-out scoring data")
    identify = identity_function()
    arms = [f"{arm}_{route}" for arm in INPUTS for route in ROUTES]
    rows = []
    for label in truth_rows:
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        if not truth or truth[0] != label["truth_key"]:
            raise ValueError("Label key does not match official normalization")
        ranks = {a: next((k for k, smiles in enumerate(frozen["predictions"][mid][a], 1)
                          if identify(smiles) == truth), 0) for a in arms}
        decisions = {f"{a}_active": frozen["actions"][mid][f"{a}_active"] for a in arms}
        rows.append(dict(molecule_id=mid, scaffold=label["scaffold"], **ranks, **decisions))
    p = out / "vt_stratum_rows.csv"
    with p.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    pairings = {
        f"{arm}_route_switch": (f"{arm}_author", f"{arm}_locked")
        for arm in ("protect_npx", "skip_npx")
    }
    pairings.update({
        f"{arm}_order_fixed_route": (f"{arm}_locked", "stock_author")
        for arm in ("protect_npx", "skip_npx")
    })
    pairings.update({
        f"{arm}_order_actual_apex_route": (f"{arm}_actual_apex", "stock_actual_apex")
        for arm in ("protect_npx", "skip_npx")
    })
    pairings.update({f"{arm}_replace_author_fallback": (f"{arm}_actual_apex", f"{arm}_author")
                     for arm in INPUTS})
    contrasts = {name: dict(summary(rows, alt, base), alternative=alt, baseline=base)
                 for name, (alt, base) in pairings.items()}
    route_changes = {
        arm: {
            "locked_to_author_off": [r["molecule_id"] for r in rows if r[f"{arm}_locked_active"]
                                     and not r[f"{arm}_author_active"]],
            "locked_to_author_on": [r["molecule_id"] for r in rows if not r[f"{arm}_locked_active"]
                                    and r[f"{arm}_author_active"]],
            "author_to_actual_apex_off": [r["molecule_id"] for r in rows if r[f"{arm}_author_active"]
                                          and not r[f"{arm}_actual_apex_active"]],
        } for arm in INPUTS
    }
    metrics = {a: summary(rows, a, "stock_author") for a in arms}
    restored = {r["molecule_id"]: {a: r[a] for a in arms} for r in rows
                if frozen["actions"][r["molecule_id"]]["protected"]}
    dump(out / "vt_stratum_result.json", dict(
        status="scored", seal_sha256=seal_sha, labels_sha256=label_sha,
        per_query_sha256=digest(p), metrics=metrics, contrasts=contrasts,
        route_counts=seal["route_counts"], route_changes=route_changes,
        protected_queries=restored,
    ))
