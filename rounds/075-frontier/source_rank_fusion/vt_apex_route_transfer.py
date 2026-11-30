"""Replay the original VT merge and replace only its APEX activation signal."""

from collections import Counter
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path

from author_merge import merge
from npx_helpers import dump, mounted, payload, rankings, summary


RULE = dict(mode="score", c=1.0, c1=1.5, pmin=1, kmax=1, strat="notrestpos", fill=[3, 8], cmp1=True)
SEAL = "vt_apex_route_seal.json"
PREDICTIONS = "vt_apex_route_predictions.json"
LATER = (
    ("aprior", "submission_pre_aprior.csv"),
    ("uniq", "submission_pre_uniq.csv"),
    ("npx", "submission_pre_npx.csv"),
    ("e180x", "submission_pre_e180x.csv"),
)


def no_change(audit):
    status = audit.get("status")
    if status in {"disabled", "failed closed: original bytes kept"}:
        return True
    if status == "applied":
        return audit.get("changed_lists") == 0 and audit.get("top1_changed") == 0
    return status == "gate failed: original bytes kept"


def actual_apex(read, exists, pre_apex, pre_vt, cohort):
    """Recover literal heads after APEX and reconcile the independent promotion audit."""
    ids = set(pre_apex)
    if not exists("apex_extlib_audit.json"):
        if cohort == "class1" and exists("class1_apex_reference_counts.json"):
            counts = json.loads(read("class1_apex_reference_counts.json"))
            if counts.get("retained") == 0:
                return set(), "class1 source filter retained zero references", 0
        raise ValueError("Missing evidence of APEX completion or a guarded zero")
    audit = json.loads(read("apex_extlib_audit.json"))
    if audit.get("molecules") != len(ids):
        raise ValueError("APEX audit does not cover the frozen query roster")
    if audit.get("status") == "excluded by source":
        if cohort not in {"mb110", "np60"} or sorted(audit.get("sources", [])) != ["gnps", "massbank"]:
            raise ValueError("Unexpected APEX source exclusion")
        return set(), "both APEX sources were excluded before search", 0
    num = audit.get("promoted")
    if type(num) is not int or not 0 <= num <= len(ids):
        raise ValueError("An independent APEX promotion count is required")
    if num == 0:
        return set(), "completed APEX audit reports zero promotions", 0

    # P5 and FR preserve ranks 1 and 2. A later before-layer snapshot
    # still carries the post-APEX head only if every skipped layer kept its list.
    post, source = pre_vt, "submission_before_vt.csv"
    for layer, snapshot in LATER:
        if exists(snapshot):
            post, source = rankings(read(snapshot)), snapshot
            break
        audit_name = layer + "_audit.json"
        if not exists(audit_name) or not no_change(json.loads(read(audit_name))):
            raise ValueError(f"Cannot recover post-APEX heads across {layer} without a settled no-change audit")
    if set(post) != ids:
        raise ValueError("Recovered APEX heads do not cover the original roster")
    changed = {mid for mid in ids if pre_apex[mid][0] != post[mid][0]}
    if len(changed) != num:
        raise ValueError(f"Recovered APEX heads ({len(changed)}) do not match audit.promoted ({num})")
    if exists("aprior_audit.json"):
        ap = json.loads(read("aprior_audit.json"))
        if type(ap.get("protected_apex")) is int and ap["protected_apex"] != num:
            raise ValueError("APRIOR pre-head evidence disagrees with APEX audit")
    return changed, source, num


def predict(query, out, cohort, gpu_slug, gpu_seal, n, query_sha, control=None):
    import pandas as pd
    import pyarrow.parquet as pq

    gpu_file = mounted(gpu_slug, "e180_confirm_seal.json" if cohort == "e18057" else cohort + "_koushik_seal.json")
    seal = json.loads(payload(gpu_file, gpu_seal))
    if seal["status"] != "sealed" or seal["virtual"]["failures"] != 0 or seal["virtual"]["kmax"] != RULE["kmax"]:
        raise ValueError("No completed error-free VT archive")
    if seal.get("queries", seal.get("molecules")) != n:
        raise ValueError("GPU query count differs")
    if cohort == "e18057":
        manifest = mounted("enveda-075-e180-nonprotonated-blind", "blind_manifest.json")
        blind_query = json.loads(payload(manifest, seal["blind_manifest_sha256"]))
        if blind_query["files"]["test.parquet"] != query_sha:
            raise ValueError("Frozen E18057 blind spectra differ")
    elif (seal["queries_sha256"] != query_sha or seal["virtual"]["neural_weights"] != [.125, .375, .15]
          or seal["virtual"]["prior"] != .25):
        raise ValueError("Different sealed panel or VT scorer")
    payload(query, query_sha)
    parent = gpu_file.parent
    pins = seal.get("files", seal.get("hashes", {}))
    hashes = {}

    def read(name):
        raw = payload(parent / name, pins.get(name))
        hashes[name] = sha256(raw).hexdigest()
        return raw

    def exists(name):
        return (parent / name).is_file()

    before = rankings(read("submission_before_vt.csv"))
    base = rankings(read("koushik_stock.csv"))
    old_apex = rankings(read("submission_pre_apex_extlib.csv"))
    old_uniq = rankings(read("submission_pre_uniq.csv")) if exists("submission_pre_uniq.csv") else before
    data = json.loads(read("vt_lists.json"))
    evidence_path = parent / "frozen_candidate_evidence.parquet"
    evidence = pd.read_parquet(evidence_path, columns=["molecule_id", "library_max"])
    lm = evidence.groupby("molecule_id")["library_max"].max().to_dict()
    with evidence_path.open("rb") as stream:
        hashes[evidence_path.name] = file_digest(stream, "sha256").hexdigest()
    scans = pq.read_table(query, columns=["molecule_id", "ionization_mode"]).to_pandas()
    positives = scans.assign(pos=scans.ionization_mode.astype(str).str.lower().str.startswith("pos")).groupby(
        "molecule_id").pos.all().to_dict()
    ids = set(before)
    if len(ids) != n or any(set(items) != ids for items in (base, old_apex, old_uniq, data, positives)):
        raise ValueError("Incomplete prediction roster")
    actual, recovery, audited = actual_apex(read, exists, old_apex, before, cohort)
    frozen, counts = {}, Counter()
    for mid in sorted(ids):
        record = data[mid]
        strong, nonpositive = bool(lm.get(mid, 0.0) >= .825), not bool(positives[mid])
        original_signal = old_apex[mid][0] != old_uniq[mid][0]
        real_signal = mid in actual
        enabled = strong or nonpositive
        old_route = enabled or original_signal
        real_route = enabled or real_signal
        old = merge(before[mid], record, RULE) if old_route else before[mid]
        changed = merge(before[mid], record, RULE) if real_route else before[mid]
        if old != base[mid]:
            raise ValueError(f"Original VT replay differs for {mid}")
        if any(not 1 <= len(arm) <= 25 or not all(arm) for arm in (old, changed)):
            raise ValueError(f"Invalid candidate budget for {mid}")
        counts.update(k for k, v in dict(stock_route=old_route, real_route=real_route,
                                        routes_disabled=old_route and not real_route, routes_enabled=real_route and not old_route,
                                        literal_roster_changed=changed != old, rank1_changed=changed[0] != old[0],
                                        stock_apex_signal=original_signal, actual_apex_promoted=real_signal,
                                        original_signal_false_positive=original_signal and not real_signal,
                                        original_signal_false_negative=real_signal and not original_signal,
                                        strong_library=strong, has_nonpositive=nonpositive).items() if v)
        frozen[mid] = dict(stock=old, actual_apex=changed, before_vt=before[mid], stock_route=old_route,
                           real_route=real_route, stock_signal=original_signal, actual_signal=real_signal,
                           strong_library=strong, has_nonpositive=nonpositive)
    if control is not None:
        control_path = mounted("enveda-075-mb110-vt-stratum-factorial", "vt_stratum_seal.json")
        original = json.loads(payload(control_path, control))
        old = json.loads(payload(control_path.with_name("vt_stratum_predictions.json"), original["prediction_sha256"]))
        if set(old["predictions"]) != ids or any(r["stock"] != old["predictions"][m]["stock_author"]
                or r["actual_apex"] != old["predictions"][m]["stock_actual_apex"] for m, r in frozen.items()):
            raise ValueError("Did not reproduce the completed MB110 control")
    pred = dump(out / PREDICTIONS, frozen)
    report = dict(status="sealed", cohort=cohort, query_rows=n, prediction_sha256=pred, stock_exact=n,
                  original_gpu_seal_sha256=gpu_seal, queries_sha256=query_sha,
                  apex_head_recovery=recovery, independently_audited_promotions=audited,
                  stock_pre_uniq_source=("submission_pre_uniq.csv" if exists("submission_pre_uniq.csv") else "submission_before_vt.csv"),
                  domain_counts=dict(counts), input_sha256=hashes,
                  prior_factorial_control_sha256=control, prior_factorial_controls_exact=2*n if control else None)
    dump(out / SEAL, report)
    print(report, flush=True)


def grade(labels, out, slug, seal_sha, label_sha, cohort):
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function

    p = mounted(slug, SEAL)
    seal = json.loads(payload(p, seal_sha))
    if seal["status"] != "sealed" or seal["cohort"] != cohort or seal["stock_exact"] != seal["query_rows"]:
        raise ValueError("Expected a complete prediction-only seal")
    frozen = json.loads(payload(p.with_name(PREDICTIONS), seal["prediction_sha256"]))
    payload(labels, label_sha)
    scaffold = "generic_murcko" if cohort == "e18057" else "scaffold"
    truth = pq.read_table(labels, columns=["molecule_id", "truth_key", "truth_smiles", scaffold]).to_pylist()
    if len(truth) != len(frozen) or set(frozen) != {r["molecule_id"] for r in truth}:
        raise ValueError("Frozen and labelled query rosters differ")
    identify = identity_function()
    rows = []
    for label in truth:
        mid = label["molecule_id"]
        key = identify(label["truth_smiles"])
        if key is None or key[0] != label["truth_key"]:
            raise ValueError("Unexpected official label identity")
        r = frozen[mid]
        ranks = {k: next((i for i, s in enumerate(r[k], 1) if identify(s) == key), 0)
                 for k in ("stock", "actual_apex", "before_vt")}
        rows.append(dict(molecule_id=mid, scaffold=label[scaffold], **ranks,
                         **{k: r[k] for k in ("stock_route", "real_route", "stock_signal", "actual_signal",
                                              "has_nonpositive", "strong_library")}))
    csv_path = out / "vt_apex_route_rows.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    doc = dict(status="scored", cohort=cohort, seal_sha256=seal_sha, labels_sha256=label_sha,
               per_query_sha256=sha256(csv_path.read_bytes()).hexdigest(),
               actual_apex_vs_stock=summary(rows, "actual_apex", "stock"),
               stock_vs_before_vt=summary(rows, "stock", "before_vt"),
               route_switch_queries=sum(r["stock_route"] != r["real_route"] for r in rows))
    dump(out / "vt_apex_route_result.json", doc)
    print(doc, flush=True)
