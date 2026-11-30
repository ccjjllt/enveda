"""Evaluate whether upstream NPX treatments and the fixed C41 allocations interact."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from allocations import consensus_allocation, expanded_consensus
from c39_request_cache import identity_function
from frozen import dump, mounted, payload, summary

OUT = Path("/kaggle/working")
SEAL = "cascade_consensus_seal.json"
PREDICTIONS = "cascade_consensus_predictions.json"
NPX = ("stock", "protected_npx", "without_npx")
ALLOCATIONS = ("original", "consensus", "expanded_consensus")
PRIMARY = "protected_npx+consensus"


def load_archive(slug, seal_name, data_name, seal_sha, data_field):
    path = mounted(slug, seal_name)
    seal = json.loads(payload(path, seal_sha))
    if seal["status"] != "sealed":
        raise ValueError("Incomplete archive " + slug)
    return seal, json.loads(payload(path.parent / data_name, seal[data_field]))


def predict(cohort, phase, phase_sha, trace, trace_sha):
    npx_seal, npx = load_archive(phase, "npx_cascade_seal.json", "npx_cascade_predictions.json",
                                 phase_sha, "prediction_sha256")
    trace_seal, real_trace = load_archive(trace, "real_stage_seal.json", "real_stage_predictions.json",
                                          trace_sha, "prediction_sha256")
    if (npx_seal["cohort"] != cohort or npx_seal.get("npf_seal_sha256") or
            npx_seal["parent_gpu_sha256"] != trace_seal["gpu_sha256"]):
        raise ValueError("The two archives refer to different parent predictions")
    source = npx["predictions"]
    if len(source) != npx_seal["rows"] or source.keys() != real_trace.keys():
        raise ValueError("The paired archives use different query sets")
    identify = identity_function()
    results = {}
    for mid, arms in source.items():
        slates = real_trace[mid]["slates"]
        if set(arms) != set(NPX) or slates["stock"] != arms["stock"]:
            raise ValueError("The two archives disagree on the original stock")
        c41 = dict(enumerate(slates["pc"], 1))
        combined = results[mid] = {}
        for family, nominees in arms.items():
            allocations = (nominees, consensus_allocation(nominees, c41, identify),
                           expanded_consensus(nominees, c41, identify))
            for scheme, ranking in zip(ALLOCATIONS, allocations, strict=True):
                keys = [identify(s) for s in ranking]
                if None in keys or len(keys) != len(set(keys)) or len(keys) != len(nominees) or len(keys) > 25:
                    raise ValueError("Illegal candidate budget or repeated identity")
                combined[f"{family}+{scheme}"] = ranking
        if any(combined[f"stock+{scheme}"] != slates[scheme] for scheme in ALLOCATIONS[1:]):
            raise ValueError("Published allocation control does not reproduce " + mid)
    d = dump(OUT / PREDICTIONS, results)
    dump(OUT / SEAL, dict(status="sealed", cohort=cohort, queries=len(results),
                         prediction_sha256=d, npx_seal_sha256=phase_sha, trace_seal_sha256=trace_sha,
                         parent_gpu_sha256=npx_seal["parent_gpu_sha256"],
                         primary=PRIMARY, exact_c41_controls=len(results) * (len(ALLOCATIONS)-1)))


def interaction(rows, arm, npx, allocation):
    def rr(rank):
        return 1 / rank if rank else 0

    groups = defaultdict(list)
    for row in rows:
        d = rr(row[arm]) - rr(row[npx]) - rr(row[allocation]) + rr(row["stock+original"])
        groups[row["scaffold"]].append(d)
    sums = np.array([sum(values) for values in groups.values()])
    sizes = np.array([len(values) for values in groups.values()])
    draws = np.random.default_rng(20261128).integers(0, len(groups), (4000, len(groups)))
    return dict(mrr25=float(sums.sum()/sizes.sum()),
                paired_scaffold_ci95=np.quantile(sums[draws].sum(1)/sizes[draws].sum(1), [.025,.975]).tolist())


def score(tmp, slug, seal_sha, label_sha):
    import pyarrow.parquet as pq
    seal, ranked = load_archive(slug, SEAL, PREDICTIONS, seal_sha, "prediction_sha256")
    labels = tmp / "labels.parquet"
    payload(labels, label_sha)
    known = pq.read_table(labels, columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    if len(known) != seal["queries"] or {r["molecule_id"] for r in known} != ranked.keys():
        raise ValueError("Independent label roster changed")
    identify = identity_function()
    names = [f"{a}+{b}" for a in NPX for b in ALLOCATIONS]
    rows = []
    for label in known:
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        if truth is None or truth[0] != label["truth_key"] or set(ranked[mid]) != set(names):
            raise ValueError("Invalid label or missing factorial arm")
        row = dict(molecule_id=mid, scaffold=label["scaffold"])
        for name in names:
            row[name] = next((i for i, s in enumerate(ranked[mid][name], 1) if identify(s) == truth), 0)
        rows.append(row)
    measures = {name: summary(rows, name, "stock+original") for name in names}
    conditionals = {}
    for a in NPX[1:]:
        for b in ALLOCATIONS[1:]:
            name = f"{a}+{b}"
            npx = f"{a}+original"
            allocation = f"stock+{b}"
            conditionals[name] = dict(vs_same_npx=summary(rows, name, npx),
                                      vs_same_allocation=summary(rows, name, allocation),
                                      interaction=interaction(rows, name, npx, allocation))
    casefile = OUT / "cascade_consensus_rows.csv"
    with casefile.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(OUT / "cascade_consensus_result.json", dict(
        status="scored", cohort=seal["cohort"], seal_sha256=seal_sha, labels_sha256=label_sha, metrics=measures,
        paired_comparisons=conditionals, primary=PRIMARY, per_query_sha256=sha256(casefile.read_bytes()).hexdigest()))
