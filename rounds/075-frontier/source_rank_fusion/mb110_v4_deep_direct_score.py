"""Package independent scoring of direct deep nominations on the MB110 v4 replay."""

import argparse
import csv
from hashlib import sha256
from inspect import getsource
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_v4_deep_overlay_score as overlay
import mb110_v80_deep_c34_score as baseline
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
OWNER = baseline.OWNER
PREDICTION_SLUG = "enveda-075-mb110-v4-deep-direct"
SLUG = PREDICTION_SLUG + "-score"
PREDICTIONS = "mb110_v4_deep_direct_predictions.json"
SEAL = "mb110_v4_deep_direct_seal.json"
RESULT = "mb110_v4_deep_direct_score.json"
ROWS = "mb110_v4_deep_direct_rows.csv"
OVERLAY_REF = "jiyujia/enveda-075-mb110-v4-deep-overlay/2"
OVERLAY_SCORE = "jiyujia/enveda-075-mb110-v4-deep-overlay-score/1"
V4 = "v4"
FROZEN = "frozen_v80_at6"
PRIMARY = "direct_at6"
TAIL = "direct_at25"
ARMS = ("stock", V4, FROZEN, PRIMARY, TAIL)
PAIRS = ((V4, "stock"), (FROZEN, V4), (PRIMARY, V4), (PRIMARY, FROZEN), (TAIL, V4), (PRIMARY, TAIL))
SCOPE = "Retrospective comparison on the same MB110 development panel. The original v4 replay and the previously scored frozen v80 nominee remain fixed controls."


def controls():
    original = overlay.reference_controls()
    path = REFS / "075-mb110-v4-deep-overlay-2026-11-29.json"
    archived = json.loads(path.read_bytes())
    raw = path.with_suffix(".csv").read_bytes()
    result = archived["result"]
    pin = archived["prediction_seal_sha256"]
    if (archived["status"] != "SCORED" or archived["predict_ref"] != OVERLAY_REF
            or archived["score_ref"] != OVERLAY_SCORE or result["prediction_seal_sha256"] != pin
            or result["primary"] != overlay.PRIMARY or archived["rows_sha256"] != result["rows_sha256"]
            or sha256(raw).hexdigest() != result["rows_sha256"]
            or archived["prediction"]["inputs"]["joint"] != original["JOINT_PIN"]):
        raise ValueError("The fixed v80 overlay score or original v4 evidence has changed")
    rows = list(csv.DictReader(StringIO(raw.decode())))
    controls_by_id = original["CONTROL"]
    v4_by_id = original["JOINT_RANKS"]
    if (len(rows) != baseline.CASES or {r["molecule_id"] for r in rows} != controls_by_id.keys()
            or any((int(r["stock"]), r["source"], r["scaffold"]) != controls_by_id[r["molecule_id"]]
                   or (int(r[overlay.V4]), r["protected"] == "True") != v4_by_id[r["molecule_id"]]
                   or r["protected"] not in {"True", "False"} for r in rows)):
        raise ValueError("Historical overlay rows disagree with the frozen stock and v4 controls")
    anchors = {"stock": original["ANCHORS"]["stock"], V4: original["ANCHORS"][overlay.V4],
               FROZEN: result["overall"]["metrics"][overlay.PRIMARY]}
    if anchors[FROZEN] != dict(mrr25=.3427248420029169, top1=31, top5=45, top25=58):
        raise ValueError("The frozen v80 placement control totals changed")
    return dict(CONTROL=controls_by_id, V4_RANKS=v4_by_id,
                FROZEN_RANKS={r["molecule_id"]: int(r[overlay.PRIMARY]) for r in rows}, ANCHORS=anchors,
                JOINT_PIN=original["JOINT_PIN"], JOINT_DATA_PIN=original["JOINT_DATA_PIN"],
                OVERLAY_PIN=pin, OVERLAY_DATA_PIN=archived["prediction"]["predictions_sha256"],
                OVERLAY_ROWS_PIN=result["rows_sha256"], OVERLAY_RESULT_PIN=archived["result_sha256"])


def read_parents(inputs):
    joint_path = mounted(inputs, JOINT_REF, JOINT_SEAL)
    overlay_path = mounted(inputs, OVERLAY_REF, OVERLAY_SEAL)
    joint = json.loads(checked(joint_path, JOINT_PIN))
    frozen = json.loads(checked(overlay_path, OVERLAY_PIN))
    if (joint["status"] != "sealed" or joint["cases"]["mb110"] != CASES
            or joint["prediction_sha256"] != JOINT_DATA_PIN or frozen["status"] != "sealed"
            or frozen["cases"] != CASES or frozen["predictions_sha256"] != OVERLAY_DATA_PIN
            or frozen["inputs"]["joint_ref"] != JOINT_REF or frozen["inputs"]["joint"] != JOINT_PIN
            or frozen["stock_sha256"] != BASE_STOCK_PIN or frozen["primary"] != OVERLAY_PRIMARY):
        raise ValueError("The scored controls are inconsistent with the archived blind orders")
    joint_data = json.loads(checked(joint_path.with_name(JOINT_PREDICTIONS), JOINT_DATA_PIN))
    archived = json.loads(checked(overlay_path.with_name(OVERLAY_PREDICTIONS), OVERLAY_DATA_PIN))
    joint_orders, actions = (joint_data[k]["mb110"] for k in ("predictions", "actions"))
    if not (joint_orders.keys() == actions.keys() == archived.keys() == CONTROL.keys()):
        raise ValueError("The original parent prediction rosters differ")
    return joint_orders, actions, archived


def checked_orders(mid, row, joint, guard, archived, identify):
    orders = row["orders"]
    if set(orders) != set(ARMS) or any(not isinstance(slate, list) or len(slate) != BUDGET
                                      or not all(isinstance(v, str) and v for v in slate) for slate in orders.values()):
        raise ValueError(f"Unexpected candidate budget or invalid order at {mid}")
    stock, v4 = joint["stock"], joint[JOINT_ARM]
    if (archived["orders"]["stock"] != stock or archived["orders"][JOINT_ARM] != v4
            or orders["stock"] != stock or orders[V4] != v4
            or orders[FROZEN] != archived["orders"][OVERLAY_PRIMARY]
            or type(guard) is not bool or row["protected"] is not guard or archived["protected"] is not guard):
        raise ValueError(f"The frozen parent order or protected disposition differs at {mid}")
    keys = {arm: [identify(value) for value in slate] for arm, slate in orders.items()}
    if any(len(set(values)) != BUDGET or None in values for values in keys.values()):
        raise ValueError(f"Invalid or duplicate official identity at {mid}")
    nominee = row["nominee"]
    if guard and nominee is not None:
        raise ValueError(f"The direct arm nominated a candidate for a protected query at {mid}")
    if nominee is not None:
        nominee_key = identify(nominee)
        nominee_formula = formula(nominee)
        if (nominee_key is None or nominee_key in keys[V4] or nominee_key in keys["stock"]
                or nominee_formula is None or not any(formula(s) == nominee_formula for s in v4[:5])
                or row["eligible"] is not True or row["same_raw_spectra"] is not True):
            raise ValueError(f"The direct nominee is ineligible, preexisting, or lacks a same-formula anchor at {mid}")
    for arm, slot in ((PRIMARY, 5), (TAIL, BUDGET - 1)):
        expected = v4[:slot] + [nominee] + v4[slot:-1] if nominee is not None else v4
        if orders[arm] != expected or orders[arm][:5] != v4[:5]:
            raise ValueError(f"Changed nominee, position, or protected order at {mid}/{arm}")
    if guard and any(orders[arm] != v4 for arm in (FROZEN, PRIMARY, TAIL)):
        raise ValueError(f"A protected query changed at {mid}")
    return keys


def grade(inputs, out, ref, pin):
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    path = mounted(inputs, ref, SEAL)
    seal = json.loads(checked(path, pin))
    bindings = dict(joint_ref=JOINT_REF, joint=JOINT_PIN, overlay_ref=OVERLAY_REF, overlay=OVERLAY_PIN,
                    stock_sha256=BASE_STOCK_PIN)
    if (seal["status"] != "sealed" or seal["cases"] != CASES or seal["primary"] != PRIMARY
            or seal["model_forward_requests"] != 0
            or any(seal["inputs"].get(k) != v for k, v in bindings.items())):
        raise ValueError("The direct prediction seal has the wrong cohort or inputs")
    predictions = json.loads(checked(path.with_name(PREDICTIONS), seal["predictions_sha256"]))
    joint, actions, archived = read_parents(inputs)
    labels = label_data(mounted(inputs, LABEL_REF, "labels.parquet").parent)
    if predictions.keys() != CONTROL.keys() or predictions.keys() != {row["molecule_id"] for row in labels}:
        raise ValueError("The independent MassBank 110 labels and predictions have different rosters")
    rows = []
    for label in labels:
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        if truth is None or truth[0] != label["candidate_id"]:
            raise ValueError(f"Changed official truth identity at {mid}")
        row = predictions[mid]
        guard = actions[mid]["protected"]
        keys = checked_orders(mid, row, joint[mid], guard, archived[mid], identify)
        ranks = {arm: next((i for i, key in enumerate(slate, 1) if key == truth), 0) for arm, slate in keys.items()}
        if ((ranks["stock"], label["source"], label["scaffold"]) != CONTROL[mid]
                or (ranks[V4], guard) != V4_RANKS[mid] or ranks[FROZEN] != FROZEN_RANKS[mid]):
            raise ValueError(f"The published control truth ranks differ at {mid}")
        rows.append(dict(molecule_id=mid, source=label["source"], scaffold=label["scaffold"],
                         protected=guard, active=row["nominee"] is not None, **ranks))

    overall = summarize(rows)
    for arm, expected in ANCHORS.items():
        measured = overall["metrics"][arm]
        if (abs(measured["mrr25"] - expected["mrr25"]) > 1e-12
                or any(measured[k] != expected[k] for k in ("top1", "top5", "top25"))):
            raise ValueError(f"The published control totals differ for {arm}")
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    groups = {arm + "_misses": [r for r in rows if not r[arm]] for arm in ("stock", V4)}
    result = dict(status="scored", cases=CASES, primary=PRIMARY, prediction_ref=ref, prediction_seal_sha256=pin,
                  rows_sha256=sha256(table.read_bytes()).hexdigest(), label_ref=LABEL_REF, labels_sha256=LABEL_PIN,
                  query_metadata_sha256=QUERIES_PIN, joint_ref=JOINT_REF, joint_seal_sha256=JOINT_PIN,
                  overlay_ref=OVERLAY_REF, overlay_seal_sha256=OVERLAY_PIN, overlay_score_ref=OVERLAY_SCORE,
                  overlay_rows_sha256=OVERLAY_ROWS_PIN, overlay_score_sha256=OVERLAY_RESULT_PIN, overall=overall,
                  groups={"all": overall, **{name: summarize(subset) for name, subset in groups.items() if subset}},
                  by_source={source: summarize([row for row in rows if row["source"] == source]) for source in SOURCES},
                  scope=SCOPE)
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(overall), flush=True)


def build(out, prediction_ref, prediction_seal):
    if (not re.fullmatch(rf"{OWNER}/{PREDICTION_SLUG}/[1-9][0-9]*", prediction_ref or "")
            or not re.fullmatch(r"[0-9a-f]{64}", prediction_seal or "")):
        raise ValueError("Pin the exact direct blind prediction version and SHA-256 seal")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    constants = {key: globals()[key] for key in (
        "PREDICTIONS", "SEAL", "RESULT", "ROWS", "OVERLAY_REF", "OVERLAY_SCORE", "V4", "FROZEN", "PRIMARY",
        "TAIL", "ARMS", "PAIRS", "SCOPE",
    )}
    constants.update({key: getattr(overlay, key) for key in ("JOINT_REF", "JOINT_SEAL", "JOINT_PREDICTIONS")})
    constants.update(JOINT_ARM=overlay.V4, OVERLAY_PRIMARY=overlay.PRIMARY, OVERLAY_SEAL=overlay.SEAL,
                     OVERLAY_PREDICTIONS=overlay.PREDICTIONS)
    constants.update({key: getattr(baseline, key) for key in (
        "LABEL_REF", "LABEL_PIN", "QUERIES_PIN", "BASE_STOCK_PIN", "CASES", "BUDGET", "SOURCES",
    )})
    constants.update(controls())
    identity = functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    formula_code = functions(HERE.parent / "virtual_np/final_native_top5.py", ["formula"])
    metric = functions(HERE.parent / "four_arm/retrieval_pilot_score.py", ["reciprocal", "paired_scaffold_interval"])
    read_inputs = functions(HERE / "deep_c34_pareto.py", ["mounted", "checked"])
    source = "\n\n".join((
        "import csv,json,random,subprocess,sys\nfrom collections import Counter,defaultdict\n"
        "from functools import lru_cache\nfrom hashlib import sha256\nfrom math import fsum\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common["METRIC_BOOTSTRAP"], "from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula",
        "\n".join(f"{key}={value!r}" for key, value in constants.items()), identity, formula_code, metric, read_inputs,
        *(getsource(f) for f in (baseline.label_data, baseline.summarize, read_parents, checked_orders, grade)),
        f"grade(inputs,out,{prediction_ref!r},{prediction_seal!r})\n",
    ))
    compile(source, SLUG, "exec")
    out.mkdir(exist_ok=False, parents=True)
    (out / "run.py").write_text(source)
    mounts = [prediction_ref, overlay.JOINT_REF, OVERLAY_REF, baseline.LABEL_REF]
    metadata = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common["WHEEL"]], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(source.encode()).hexdigest(), mounts=mounts, artifacts=[RESULT, ROWS])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--prediction-ref", required=True)
    cli.add_argument("--prediction-seal", required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
