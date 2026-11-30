"""Compare candidate-relative fragment evidence in fixed MB110 v4 slates."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
SLUG = "enveda-075-mb110-candidate-low-support"
UPSTREAM = "jiyujia/enveda-075-npx-vt-c41-joint/1"
UPSTREAM_SEAL = "npx_vt_c41_joint_seal.json"
UPSTREAM_PRED = "npx_vt_c41_joint_predictions.json"
SEAL = "low_support_seal.json"
PREDICTIONS = "low_support_predictions.json"
RESULT = "low_support_result.json"
ROWS = "low_support_rows.csv"
CASES = 110
SUPPORTS = {"total": 5, "unique": 1, "low_support": 2}
OFFSETS = (-.070, -.035, 0., .035, .070)
ARMS = ("original", *(name + suffix for name in SUPPORTS for suffix in ("", "_minus", "_plus")))
POLICY = {
    "cohort": "Historical MB110 development cohort and hash-sealed v4 joint order",
    "eligibility": "Unprotected v4 query, exactly five different official identities in the first five positions, all the same formula with supported neutral connected chemistry, and usable protonated scans",
    "fragment_source": "The existing acyclic single-bond proposal implementation yields possible matching masses",
    "arms": "Total, exactly one or one-to-two of the same five candidates matching the peak; each at real and plus/minus 35 mDa centers, with the neighboring shifts subtracted",
    "aggregation": "Square-root normalized intensity within scan, equal scan weights, common winner gate at 0.12 mean gap, strict preference in every usable scan, and two matches in at least one scan",
    "budget": "Swap the winner with the first structure only, preserving every other position and all candidates",
    "claim": "No fitted weights, no proof of chemical feasibility, no leaderboard inference",
}


def matching_evidence(masses, scans):
    from bisect import bisect_left

    import numpy as np

    scores = np.zeros((len(SUPPORTS), len(OFFSETS), len(scans), len(masses)))
    hits = np.zeros(scores.shape, dtype=np.int32)
    twice_supported = 0
    for scan_idx, scan in enumerate(scans):
        for mz, weight in scan:
            tolerance = min(.015, max(.003, mz * 20e-6))
            for offset_idx, offset in enumerate(OFFSETS):
                centered = mz + offset
                supporters = []
                for candidate_idx, proposal in enumerate(masses):
                    left = bisect_left(proposal, centered - tolerance)
                    if left < len(proposal) and proposal[left] <= centered + tolerance:
                        supporters.append(candidate_idx)
                count = len(supporters)
                if not count:
                    continue
                twice_supported += offset_idx == 2 and count == 2
                for filter_idx, maximum in enumerate(SUPPORTS.values()):
                    if count <= maximum:
                        scores[filter_idx, offset_idx, scan_idx, supporters] += weight
                        hits[filter_idx, offset_idx, scan_idx, supporters] += 1
    return scores, hits, twice_supported


def rerank(slate, scans, protected, identify):
    import numpy as np

    orders = {arm: slate for arm in ARMS}
    if protected:
        return orders, dict(status="v4_protected")
    if len(slate) < 5:
        return orders, dict(status="fewer_than_five_slots")
    ids = [identify(s) for s in slate[:5]]
    if None in ids or len(set(ids)) != 5:
        return orders, dict(status="fewer_than_five_official_identities")
    parsed = [parse(s) for s in slate[:5]]
    if len({formula for _, formula in parsed}) != 1:
        return orders, dict(status="not_five_same_formula")
    chemistry = [fragment_masses(mol) for mol, _ in parsed]
    parent = chemistry[0][0]
    if parent is None or any(mass is None or abs(mass - parent) > 1e-6 for mass, _ in chemistry):
        return orders, dict(status="unsupported_chemistry")
    measured = list(usable_scans(scans, parent))
    if not measured:
        return orders, dict(status="no_eligible_scan")
    masses = [proposal for _, proposal in chemistry]
    scores, hits, twice_supported = matching_evidence(masses, measured)
    decisions = {}
    for filter_idx, name in enumerate(SUPPORTS):
        for suffix, offset_idx in (("", 2), ("_minus", 1), ("_plus", 3)):
            arm = name + suffix
            raw = scores[filter_idx]
            corrected = raw[offset_idx] - .5 * (raw[offset_idx - 1] + raw[offset_idx + 1])
            winner = int(np.argmax(corrected.mean(axis=0)))
            gap = corrected[:, winner] - np.max(np.delete(corrected, winner, axis=1), axis=1)
            max_hits = int(hits[filter_idx, offset_idx, :, winner].max())
            eligible = bool(gap.mean() >= .12 and np.all(gap > 0) and max_hits >= 2)
            if eligible and winner:
                order = slate.copy()
                order[0], order[winner] = order[winner], order[0]
                orders[arm] = order
            decisions[arm] = dict(position=winner + 1, eligible=eligible, mean_gap=float(gap.mean()),
                                  min_gap=float(gap.min()), max_hits=max_hits)
    return orders, dict(status="scored", scans=len(measured), proposals=list(map(len, masses)),
                        peaks_supported_by_two=twice_supported, decisions=decisions)


def predict(tmp, out, upstream_pin, upstream_body_pin, query_pin):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    path = mounted(UPSTREAM.split("/")[1], UPSTREAM_SEAL)
    prior = json.loads(payload(path, upstream_pin))
    if (prior["status"] != "sealed" or prior["cases"]["mb110"] != CASES
            or prior["source_pins"]["mb110"]["query_sha256"] != query_pin
            or prior["prediction_sha256"] != upstream_body_pin or prior["new_model_requests"] != 0):
        raise ValueError("The frozen v4 archive does not bind the anonymous MB110 spectra")
    body = json.loads(payload(path.with_name(UPSTREAM_PRED), upstream_body_pin))
    orders, actions = (body[name]["mb110"] for name in ("predictions", "actions"))
    query = tmp / "query.parquet"
    payload(query, query_pin)
    groups = defaultdict(list)
    for row in pq.read_table(query, columns=list(COLUMNS)).to_pylist():
        groups[row["molecule_id"]].append(row)
    if len(groups) != CASES or not groups.keys() == orders.keys() == actions.keys():
        raise ValueError("The anonymous query roster changed")
    identify = identity_function()
    rankings, audit = {}, {}
    for mid, record in orders.items():
        slate, protected = record["joint"], actions[mid]["protected"]
        if not 1 <= len(slate) <= 25 or type(protected) is not bool:
            raise ValueError(f"Invalid v4 evidence at {mid}")
        choices, diagnostics = rerank(slate, groups[mid], protected, identify)
        if any(Counter(order[:5]) != Counter(slate[:5]) or order[5:] != slate[5:]
               for order in choices.values()):
            raise ValueError(f"Candidate membership changed at {mid}")
        rankings[mid] = choices
        audit[mid] = diagnostics
    pin = dump(out / PREDICTIONS, dict(rankings=rankings, audit=audit))
    dump(out / SEAL, dict(status="sealed", cases=CASES, cohort="mb110", predictions_sha256=pin,
                          upstream=UPSTREAM, upstream_seal=upstream_pin, upstream_predictions=upstream_body_pin,
                          query_sha256=query_pin, policy=POLICY, new_model_requests=0,
                          applicability=dict(Counter(row["status"] for row in audit.values()))))


def grade(tmp, out, prediction_ref, seal_pin, label_pin, control_pin, upstream_pin):
    import pyarrow.parquet as pq

    path = mounted(prediction_ref.split("/")[1], SEAL)
    seal = json.loads(payload(path, seal_pin))
    if (seal["status"] != "sealed" or seal["cases"] != CASES or seal["cohort"] != "mb110"
            or seal["policy"] != POLICY or seal["upstream_seal"] != upstream_pin or seal["new_model_requests"] != 0):
        raise ValueError("Unexpected blind prediction contract")
    body = json.loads(payload(path.with_name(PREDICTIONS), seal["predictions_sha256"]))
    rankings, audit = body["rankings"], body["audit"]
    read = csv.DictReader(payload(tmp / "controls.csv", control_pin).decode().splitlines())
    controls = {row["molecule_id"]: int(row["joint"]) for row in read if row["panel"] == "mb110"}
    labels = tmp / "labels.parquet"
    payload(labels, label_pin)
    known = pq.read_table(labels, columns=["molecule_id", "truth_key", "truth_smiles", "scaffold", "source"]).to_pylist()
    if (len(known) != CASES or not {r["molecule_id"] for r in known}
            == rankings.keys() == audit.keys() == controls.keys()):
        raise ValueError("The independently scored roster differs")
    identify = identity_function()
    rows = []
    for label in known:
        truth = identify(label["truth_smiles"])
        mid = label["molecule_id"]
        if truth is None or truth[0] != label["truth_key"]:
            raise ValueError(f"Metric identity mismatch at {mid}")
        choices, event = rankings[mid], audit[mid]
        if set(choices) != set(ARMS):
            raise ValueError(f"Prediction arms differ at {mid}")
        base = choices["original"]
        row = dict(molecule_id=mid, scaffold=label["scaffold"], source=label["source"],
                   eligibility=event["status"], peaks_supported_by_two=event.get("peaks_supported_by_two", 0))
        for arm, order in choices.items():
            changed = [i for i, (old, new) in enumerate(zip(base, order, strict=True)) if old != new]
            if (changed and (event["status"] != "scored" or len(changed) != 2
                             or changed[0] != 0 or changed[-1] >= 5 or order[changed[-1]] != base[0]
                             or order[0] != base[changed[-1]])):
                raise ValueError(f"Prediction violates the fixed swap budget at {mid}")
            row[arm] = next((i for i, smi in enumerate(order, 1) if identify(smi) == truth), 0)
            row["changed_" + arm] = bool(changed)
        if row["original"] != controls[mid]:
            raise ValueError(f"Could not reproduce prior v4 truth rank at {mid}")
        rows.append(row)
    csv_path = out / ROWS
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    eligible = [row for row in rows if row["eligibility"] == "scored"]
    dump(out / RESULT, dict(
        status="scored", cases=CASES, prediction_seal_sha256=seal_pin, label_sha256=label_pin,
        rows_sha256=sha256(csv_path.read_bytes()).hexdigest(), applicability=seal["applicability"], policy=POLICY,
        paired_eligible=len(eligible), queries_with_peaks_supported_by_two=sum(r["peaks_supported_by_two"] > 0 for r in eligible),
        metrics={arm: summary(rows, arm, "original") for arm in ARMS},
        eligible_metrics={arm: summary(eligible, arm, "original") for arm in ARMS} if eligible else {},
        low_vs_unique=summary(rows, "low_support", "unique"),
        actions={arm: sum(row["changed_" + arm] for row in rows) for arm in ARMS}))


def build(args):
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    _, _, folder, query_pin, label_pin = run_path(str(HERE.parent / "vt_fill/build.py"))["CONFIG"]["mb110"]
    receipt_path = REFS / "075-npx-vt-c41-joint-2026-11-28.json"
    receipt = json.loads(receipt_path.read_bytes())
    upstream_pin = receipt["prediction_seal_sha256"]
    body_pin = receipt["prediction_seal"]["prediction_sha256"]
    if receipt["predict"] != UPSTREAM or receipt["prediction_seal"]["source_pins"]["mb110"]["query_sha256"] != query_pin:
        raise ValueError("Unexpected build provenance for MB110")
    names = ("UPSTREAM", "UPSTREAM_SEAL", "UPSTREAM_PRED", "SEAL", "PREDICTIONS", "RESULT", "ROWS", "CASES",
             "SUPPORTS", "OFFSETS", "ARMS", "POLICY")
    declarations = [f"{name}={globals()[name]!r}" for name in names]
    prelude = "import csv, json, math\nfrom collections import Counter, defaultdict\nfrom functools import lru_cache\n"
    prelude += "from hashlib import sha256\nfrom pathlib import Path\n"
    bindings = functions(HERE / "npx_head_protection.py", ["payload", "mounted", "dump", "summary"])
    identity = functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    files = {}
    if args.stage == "predict":
        job, sources = SLUG, [UPSTREAM]
        bond = run_path(str(HERE / "bond_cut_isomer.py"))
        declarations.extend(f"{name}={bond[name]!r}" for name in ("ELEMENT_MASS", "PROTON", "COLUMNS"))
        parts = [functions(HERE / "bond_cut_isomer.py", ["parse", "neutral_dbe_valid", "fragment_masses", "usable_scans"]),
                 functions(Path(__file__), ["matching_evidence", "rerank", "predict"])]
        files["formula_blind.py"] = functions(HERE.parent / "pure_isolates/formula_blind.py", ["peaks_for_ranking"]).encode()
        files["query.parquet"] = (Path(folder) / "blind/test.parquet").read_bytes()
        if sha256(files["query.parquet"]).hexdigest() != query_pin:
            raise ValueError("The exact anonymous query input changed")
        call = f"predict(tmp,out,{upstream_pin!r},{body_pin!r},{query_pin!r})"
    else:
        if (not re.fullmatch(rf"jiyujia/{SLUG}/[1-9][0-9]*", args.predict_ref or "")
                or not re.fullmatch(r"[0-9a-f]{64}", args.predict_pin or "")):
            raise ValueError("Provide the exact prediction version and seal SHA-256")
        job, sources = SLUG + "-score", [args.predict_ref]
        parts = [functions(Path(__file__), ["grade"])]
        control_pin = receipt["result"]["rows_sha256"]
        files["controls.csv"] = receipt_path.with_suffix(".csv").read_bytes()
        files["labels.parquet"] = (Path(folder) / "private/score_labels.parquet").read_bytes()
        if any(sha256(files[file]).hexdigest() != pin
               for file, pin in (("labels.parquet", label_pin), ("controls.csv", control_pin))):
            raise ValueError("Previously frozen independent grading input changed")
        call = f"grade(tmp,out,{args.predict_ref!r},{args.predict_pin!r},{label_pin!r},{control_pin!r},{upstream_pin!r})"
    files["experiment.py"] = "\n\n".join([prelude, *declarations, bindings, identity, *parts]).encode()
    for filename, content in files.items():
        if filename.endswith(".py"):
            compile(content, filename, "exec")
    packed = {name: common["pack"](content) for name, content in files.items()}
    runner = f"""import base64,hashlib,subprocess,sys,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='candidate-low-support-') as directory:
    tmp=Path(directory)
    for filename,(sealed,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(sealed))
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError(filename)
        (tmp/filename).write_bytes(raw)
    sys.path.insert(0,directory)
    from experiment import {args.stage}
    {call}
"""
    compile(runner, job, "exec")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.py").write_text(runner)
    meta = dict(id=f"jiyujia/{job}", title=job, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common["WHEEL"] + "/1"],
                kernel_sources=sources, competition_sources=[], docker_image=common["IMAGE"])
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(ref=meta["id"], runtime_sha256=sha256(runner.encode()).hexdigest(), bytes=len(runner.encode()), mounts=sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--predict-ref")
    parser.add_argument("--predict-pin")
    print(json.dumps(build(parser.parse_args())))
