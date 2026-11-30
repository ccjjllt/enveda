"""Package independent scoring of fixed candidate nominations on the v4 MassBank replay."""

import argparse
import csv
from hashlib import sha256
from inspect import getsource
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_v80_deep_c34_score as baseline
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
OWNER = baseline.OWNER
SLUG = "enveda-075-mb110-v4-deep-overlay-score"
PREDICTION_SLUG = "enveda-075-mb110-v4-deep-overlay"
PREDICTIONS = "mb110_v4_deep_overlay_predictions.json"
SEAL = "mb110_v4_deep_overlay_seal.json"
RESULT = "mb110_v4_deep_overlay_score.json"
ROWS = "mb110_v4_deep_overlay_rows.csv"
JOINT_REF = "jiyujia/enveda-075-npx-vt-c41-joint/1"
JOINT_SEAL = "npx_vt_c41_joint_seal.json"
JOINT_PREDICTIONS = "npx_vt_c41_joint_predictions.json"
DEEP_REF = "jiyujia/enveda-075-mb110-v80-deep-c34-transfer/1"
DEEP_SEAL = "mb110_v80_deep_c34_seal.json"
DEEP_PREDICTIONS = "mb110_v80_deep_c34_predictions.json"
V4 = "joint_unrestricted"
FIXED = "fixed_nominee_at6"
PRIMARY = "qualified_nominee_at6"
TAIL = "qualified_nominee_at25"
ARMS = ("stock", V4, FIXED, PRIMARY, TAIL)
PAIRS = ((V4, "stock"), (FIXED, V4), (PRIMARY, V4), (TAIL, V4), (PRIMARY, FIXED), (PRIMARY, TAIL))
SCOPE = "Frozen MB110 development panel and retrospective joint replay. The primary arm transfers the unchanged prior nominee with a qualified joint top-five anchor."


def reference_controls():
    path = REFS / "075-npx-vt-c41-joint-2026-11-28.json"
    archive = json.loads(path.read_bytes())
    result = archive["result"]
    deep = json.loads((REFS / "075-mb110-v80-deep-c34-transfer-2026-11-29.json").read_bytes())
    raw = path.with_suffix(".csv").read_bytes()
    if (archive["status"] != "SCORED" or archive["predict_status"] != "COMPLETE"
            or archive["grade_status"] != "COMPLETE" or archive["predict"] != JOINT_REF
            or result["prediction_seal_sha256"] != archive["prediction_seal_sha256"]
            or sha256(raw).hexdigest() != result["rows_sha256"]
            or deep["status"] != "SCORED" or deep["predict_ref"] != DEEP_REF
            or deep["predict"]["stock_sha256"] != baseline.BASE_STOCK_PIN
            or deep["predict"]["cases"] != baseline.CASES):
        raise ValueError("Changed completed joint or deep reference archive")
    rows = [r for r in csv.DictReader(StringIO(raw.decode())) if r["panel"] == "mb110"]
    stock = baseline.frozen_control()
    if (len(rows) != baseline.CASES or {r["molecule_id"] for r in rows} != stock.keys()
            or any((int(r["stock"]), r["source"], r["scaffold"] if r["scaffold"] != "__acyclic__" else "")
                   != stock[r["molecule_id"]] or r["protected"] not in {"True", "False"} for r in rows)):
        raise ValueError("The archived joint rows disagree with the independently scored stock roster")
    arms = result["summaries"]["mb110"]["all"]["arms"]
    anchors = {arm: {"mrr25": arms[arm]["mrr25"], **{f"top{k}": arms[arm]["top"][str(k)]["count"]
                                                    for k in (1, 5, 25)}} for arm in ("stock", V4)}
    if anchors != {"stock": dict(mrr25=.3063341204250295, top1=29, top5=41, top25=53),
                   V4: dict(mrr25=.3387472413207707, top1=31, top5=45, top25=55)}:
        raise ValueError("The admitted stock and joint result totals changed")
    return dict(CONTROL=stock, JOINT_RANKS={r["molecule_id"]: (int(r[V4]), r["protected"] == "True") for r in rows},
                ANCHORS=anchors, JOINT_PIN=archive["prediction_seal_sha256"],
                JOINT_DATA_PIN=archive["prediction_seal"]["prediction_sha256"],
                DEEP_PIN=deep["predict_pin"], DEEP_DATA_PIN=deep["predict"]["predictions_sha256"])


def read_parents(inputs):
    joint_path = mounted(inputs, JOINT_REF, JOINT_SEAL)
    deep_path = mounted(inputs, DEEP_REF, DEEP_SEAL)
    joint = json.loads(checked(joint_path, JOINT_PIN))
    deep = json.loads(checked(deep_path, DEEP_PIN))
    if (joint["status"] != "sealed" or joint["cases"]["mb110"] != CASES
            or joint["prediction_sha256"] != JOINT_DATA_PIN
            or deep["status"] != "sealed" or deep["cases"] != CASES
            or deep["predictions_sha256"] != DEEP_DATA_PIN or deep["stock_sha256"] != BASE_STOCK_PIN):
        raise ValueError("The scoring inputs disagree with the frozen parent predictions")
    joint_data = json.loads(checked(joint_path.with_name(JOINT_PREDICTIONS), JOINT_DATA_PIN))
    deep_data = json.loads(checked(deep_path.with_name(DEEP_PREDICTIONS), DEEP_DATA_PIN))
    orders, actions = (joint_data[k]["mb110"] for k in ("predictions", "actions"))
    if not (orders.keys() == actions.keys() == deep_data.keys() == CONTROL.keys()):
        raise ValueError("The original parent prediction rosters differ")
    return orders, actions, deep_data


def checked_orders(mid, row, joint, guard, deep, identify):
    orders = row["orders"]
    if set(orders) != set(ARMS) or any(not isinstance(items, list) or len(items) != BUDGET
                                      or not all(isinstance(s, str) and s for s in items)
                                      for items in orders.values()):
        raise ValueError(f"Unexpected fixed candidate budget at {mid}")
    stock, original = joint["stock"], joint[V4]
    if orders["stock"] != stock or orders[V4] != original or deep["orders"]["stock"] != stock:
        raise ValueError(f"Changed stock or v4 parent order at {mid}")
    prior = deep["orders"]["pareto_at6"]
    nominated = prior[5] if prior != stock else None
    if (nominated is not None and prior != stock[:5] + [nominated] + stock[5:-1]
            or row["nominee"] != nominated):
        raise ValueError(f"The originally sealed nomination differs at {mid}")
    protected, qualifies, known = (row[k] for k in ("protected", "qualifies", "candidate_known"))
    if any(type(value) is not bool for value in (protected, qualifies, known)) or protected is not guard:
        raise ValueError(f"Incorrect v4 protection disposition at {mid}")
    keys = {arm: [identify(literal) for literal in slate] for arm, slate in orders.items()}
    if any(None in order or len(set(order)) != BUDGET for order in keys.values()):
        raise ValueError(f"Invalid or duplicate official identity at {mid}")
    candidate_id = identify(nominated) if nominated is not None else None
    if (known != (candidate_id is not None and candidate_id in keys[V4])
            or nominated is not None and (candidate_id is None or candidate_id in keys["stock"])
            or nominated is None and qualifies):
        raise ValueError(f"The frozen nomination or joint identity overlap is inconsistent at {mid}")

    fixed = nominated is not None and not protected and not known
    active = fixed and qualifies
    for arm, apply, slot in ((FIXED, fixed, 5), (PRIMARY, active, 5), (TAIL, active, 24)):
        candidate = original[:slot] + [nominated] + original[slot:-1] if apply else original
        if orders[arm] != candidate:
            raise ValueError(f"The fixed nominee, insertion position, or untouched ranks differ at {mid}/{arm}")
    return keys, fixed, active


def grade(inputs, out, ref, pin):
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    path = mounted(inputs, ref, SEAL)
    seal = json.loads(checked(path, pin))
    if seal["status"] != "sealed" or seal["cases"] != CASES:
        raise ValueError("The overlay prediction archive is incomplete")
    predictions = json.loads(checked(path.with_name(PREDICTIONS), seal["predictions_sha256"]))
    joint, actions, deep = read_parents(inputs)
    labels = label_data(mounted(inputs, LABEL_REF, "labels.parquet").parent)
    if predictions.keys() != CONTROL.keys() or predictions.keys() != {r["molecule_id"] for r in labels}:
        raise ValueError("The independent MassBank 110 rosters differ")
    rows = []
    for label in labels:
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        if truth is None or truth[0] != label["candidate_id"]:
            raise ValueError(f"Changed official truth identity at {mid}")
        overlay = predictions[mid]
        guard = actions[mid]["protected"]
        orders, fixed, active = checked_orders(mid, overlay, joint[mid], guard, deep[mid], identify)
        ranks = {arm: next((i for i, key in enumerate(slate, 1) if key == truth), 0) for arm, slate in orders.items()}
        if ((ranks["stock"], label["source"], label["scaffold"]) != CONTROL[mid]
                or (ranks[V4], guard) != JOINT_RANKS[mid]):
            raise ValueError(f"The published stock or v4 joint truth rank differs at {mid}")
        rows.append(dict(molecule_id=mid, source=label["source"], scaffold=label["scaffold"], active=active,
                         fixed_action=fixed, protected=guard, has_nominee=overlay["nominee"] is not None,
                         qualifies=overlay["qualifies"], candidate_known=overlay["candidate_known"], **ranks))

    overall = summarize(rows)
    for arm, expected in ANCHORS.items():
        measured = dict(overall["metrics"][arm])
        if abs(measured.pop("mrr25") - expected["mrr25"]) > 1e-12 or measured != {
                key: expected[key] for key in ("top1", "top5", "top25")}:
            raise ValueError(f"The published control totals differ for {arm}")
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    groups = {key: subset for key, subset in (("stock_misses", [r for r in rows if not r["stock"]]),
                                              ("v4_misses", [r for r in rows if not r[V4]])) if subset}
    result = dict(status="scored", cases=CASES, primary=PRIMARY, prediction_ref=ref, prediction_seal_sha256=pin,
                  rows_sha256=sha256(table.read_bytes()).hexdigest(), label_ref=LABEL_REF, labels_sha256=LABEL_PIN,
                  query_metadata_sha256=QUERIES_PIN, joint_ref=JOINT_REF, joint_seal_sha256=JOINT_PIN,
                  nomination_ref=DEEP_REF, nomination_seal_sha256=DEEP_PIN, overall=overall,
                  groups={"all": overall, **{name: summarize(subset) for name, subset in groups.items()}},
                  by_source={s: summarize([r for r in rows if r["source"] == s]) for s in SOURCES}, scope=SCOPE)
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(overall), flush=True)


def build(out, prediction_ref, prediction_seal):
    if (not re.fullmatch(rf"{OWNER}/{PREDICTION_SLUG}/[1-9][0-9]*", prediction_ref or "")
            or not re.fullmatch(r"[0-9a-f]{64}", prediction_seal or "")):
        raise ValueError("Pin the exact completed overlay version and its SHA-256 seal")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    constants = {key: globals()[key] for key in (
        "PREDICTIONS", "SEAL", "RESULT", "ROWS", "JOINT_REF", "JOINT_SEAL", "JOINT_PREDICTIONS", "DEEP_REF",
        "DEEP_SEAL", "DEEP_PREDICTIONS", "V4", "FIXED", "PRIMARY", "TAIL", "ARMS", "PAIRS", "SCOPE",
    )}
    constants.update({key: getattr(baseline, key) for key in (
        "LABEL_REF", "LABEL_PIN", "QUERIES_PIN", "BASE_STOCK_PIN", "CASES", "BUDGET", "SOURCES",
    )})
    constants.update(reference_controls())
    identity = functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    metric = functions(HERE.parent / "four_arm/retrieval_pilot_score.py", ["reciprocal", "paired_scaffold_interval"])
    read_inputs = functions(HERE / "deep_c34_pareto.py", ["mounted", "checked"])
    source = "\n\n".join((
        "import csv,json,random,subprocess,sys\nfrom collections import Counter,defaultdict\n"
        "from functools import lru_cache\nfrom hashlib import sha256\nfrom math import fsum\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{key}={value!r}" for key, value in constants.items()),
        identity, metric, read_inputs,
        *(getsource(f) for f in (baseline.label_data, baseline.summarize, read_parents, checked_orders, grade)),
        f"grade(inputs,out,{prediction_ref!r},{prediction_seal!r})\n",
    ))
    compile(source, SLUG, "exec")
    out.mkdir(exist_ok=False, parents=True)
    (out / "run.py").write_text(source)
    mounts = [prediction_ref, JOINT_REF, DEEP_REF, baseline.LABEL_REF]
    metadata = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common["WHEEL"]], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(source.encode()).hexdigest(), mounts=mounts, artifacts=[RESULT, ROWS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prediction-ref", required=True)
    parser.add_argument("--prediction-seal", required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
