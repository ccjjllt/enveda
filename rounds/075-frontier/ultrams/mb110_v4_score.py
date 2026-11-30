"""Package independent scoring of fixed-pool UltraMS replay on the archived v4 development panel."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_probe as probe
import mb110_score as metrics
import mb110_v4_deep_overlay_score as overlay
import mb110_v80_deep_c34_score as baseline


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
SLUG = "enveda-075-ultrams-mb110-v4-score"
PREDICTION_SLUG = "enveda-075-ultrams-mb110-v4-blind"
PREDICTIONS = "ultrams_mb110_v4_predictions.json"
SEAL = "ultrams_mb110_v4_prediction_seal.json"
RESULT = "ultrams_mb110_v4_score.json"
ROWS = "ultrams_mb110_v4_rows.csv"
PRIMARY = "head_tail_rrf25"
BASE = "v4"
METHODS = ("c34", "ultrams", "rrf25", "wrong")
HEAD_ARMS = tuple(f"head_{method}" for method in METHODS)
TAIL_ARMS = tuple(f"tail_{method}" for method in METHODS)
ARMS = ("stock", BASE, *HEAD_ARMS, *TAIL_ARMS, PRIMARY)
PAIRS = (
    (BASE, "stock"), *((arm, BASE) for arm in ARMS[2:]),
    ("head_ultrams", "head_c34"), ("head_rrf25", "head_c34"), ("head_ultrams", "head_wrong"),
    ("tail_ultrams", "tail_c34"), ("tail_rrf25", "tail_c34"), ("tail_ultrams", "tail_wrong"),
    (PRIMARY, "head_rrf25"), (PRIMARY, "tail_rrf25"),
)
SCOPE = "Fixed-pool UltraMS and C34 replay on the prior MB110 development panel and archived v4 joint ranks."


def read_parents(inputs, pins):
    if (pins["joint_ref"] != JOINT_REF or pins["joint"] != JOINT_PIN
            or pins["ultrams_ref"] != ULTRA_REF or not re.fullmatch(r"[0-9a-f]{64}", pins["ultrams"])
            or ULTRA_PIN is not None and pins["ultrams"] != ULTRA_PIN):
        raise ValueError("The blind overlay does not refer to the frozen v4 and UltraMS archives")
    joint_path = mounted(inputs, JOINT_REF, JOINT_SEAL)
    ultra_path = mounted(inputs, ULTRA_REF, ULTRA_SEAL)
    joint = json.loads(checked(joint_path, JOINT_PIN))
    ultra = json.loads(checked(ultra_path, pins["ultrams"]))
    if (joint["status"] != "sealed" or joint["cases"]["mb110"] != CASES
            or joint["prediction_sha256"] != JOINT_DATA_PIN
            or ultra["status"] != "sealed" or ultra["cases"] != CASES or ultra["scans"] != SCAN_COUNT
            or ultra["budget"] != 100 or ultra["stock_sha256"] != BASE_STOCK_PIN
            or ultra["candidate_sha256"] != DEPTH_SHA or ultra["spectra_sha256"] != SPECTRA_SHA
            or ultra["inputs"]["candidate"] != DEPTH_REF or ultra["inputs"]["stock"] != BASE_REF
            or ultra["methods"] != ["c34", "ultrams", "rrf25", "wrong_spectrum"] or ultra["policy"] != ULTRA_POLICY):
        raise ValueError("The parent seals differ from their verified candidate pool, stock or acquisition")
    joint_data = json.loads(checked(joint_path.with_name(JOINT_PREDICTIONS), JOINT_DATA_PIN))
    ultra_data = json.loads(checked(ultra_path.with_name(ULTRA_PREDICTIONS), ultra["predictions_sha256"]))
    orders, actions = (joint_data[key]["mb110"] for key in ("predictions", "actions"))
    if (not (orders.keys() == actions.keys() == ultra_data.keys() == CONTROL.keys())
            or ultra["paired_wrong_cases"] != sum(r["donor"] is not None for r in ultra_data.values())):
        raise ValueError("The original parent rosters or paired wrong-spectrum counts differ")
    return orders, actions, ultra_data


def audit_head(v4, pool_ranks, identify, fuse):
    from fractions import Fraction

    groups = defaultdict(list)
    for i, text in enumerate(v4[:5]):
        key = identify(text)
        if key in pool_ranks:
            chemical_formula = formula(text)
            if chemical_formula is None:
                raise ValueError("A scored v4 head candidate has no resolved formula")
            groups[chemical_formula].append((i, key))
    ranked = list(v4)
    for group in groups.values():
        source = sorted(group, key=lambda row: pool_ranks[row[1]])
        if fuse:
            original = {item: rank for rank, item in enumerate(group, 1)}
            alternative = {item: rank for rank, item in enumerate(source, 1)}
            source.sort(key=lambda item: (
                -(Fraction(1, 25 + original[item]) + Fraction(1, 25 + alternative[item])), original[item]))
        for (target, _), (origin, _) in zip(group, source, strict=True):
            ranked[target] = v4[origin]
    return ranked


def checked_orders(mid, row, joint, guard, ultra, identify):
    orders = row["orders"]
    stock, v4 = joint["stock"], joint[JOINT_ARM]
    paired = ultra["donor"] is not None
    if (set(orders) != set(ARMS) or orders["stock"] != stock or orders[BASE] != v4 or ultra["stock"] != stock
            or type(guard) is not bool or row["protected"] is not guard or row["paired"] is not paired
            or (guard and v4 != stock)):
        raise ValueError(f"The archived stock, joint order, protection or matched donor differs at {mid}")
    keys = {}
    for arm, slate in orders.items():
        absent = arm in {"head_wrong", "tail_wrong"} and not paired
        if absent:
            if slate is not None:
                raise ValueError(f"Unpaired case supplies a wrong-spectrum arm at {mid}/{arm}")
            keys[arm] = None
            continue
        if not isinstance(slate, list) or len(slate) != BUDGET or not all(isinstance(s, str) and s for s in slate):
            raise ValueError(f"Changed output candidate budget at {mid}/{arm}")
        identities = [identify(text) for text in slate]
        if None in identities or len(set(identities)) != BUDGET:
            raise ValueError(f"Invalid or duplicate official identity at {mid}/{arm}")
        keys[arm] = identities

    parent = ultra["orders"]
    reference = parent["c34"]["full"]
    reference_members = set(reference)
    reference_ids = {identify(text) for text in reference_members}
    if not 1 <= len(reference) <= 100 or len(reference_ids) != len(reference) or None in reference_ids:
        raise ValueError(f"Invalid inherited C34 depth pool at {mid}")
    for method in METHODS:
        view = parent["wrong_spectrum" if method == "wrong" else method]
        if method == "wrong" and not paired:
            if view is not None:
                raise ValueError(f"The archived candidate pool provides an unpaired wrong spectrum at {mid}")
            continue
        full = view["full"]
        rank = {identify(text): i for i, text in enumerate(full, 1)}
        if set(full) != reference_members or len(full) != len(reference):
            raise ValueError(f"An inherited treatment changes the C34 candidate members at {mid}/{method}")
        head_rank = rank if method != "rrf25" else {
            identify(text): i for i, text in enumerate(parent["ultrams"]["full"], 1)}
        expected_head = v4 if guard else audit_head(v4, head_rank, identify, method == "rrf25")
        blocked = set(keys[BASE])
        additions = [] if guard else [text for text in full if identify(text) not in blocked][:5]
        expected_tail = v4[:20] + additions + v4[20:25 - len(additions)]
        if orders[f"head_{method}"] != expected_head or orders[f"tail_{method}"] != expected_tail:
            raise ValueError(f"The protected or same-formula slots and inherited C34 order differ at {mid}/{method}")
    if orders[PRIMARY] != orders["head_rrf25"][:20] + orders["tail_rrf25"][20:]:
        raise ValueError(f"Head and tail combination overlaps or changes its declared slots at {mid}")
    return keys


def summarize(rows):
    return dict(cases=len(rows), paired_cases=sum(r["paired"] for r in rows),
                protected_cases=sum(r["protected"] for r in rows),
                changes={arm: sum(r[f"{arm}_changed"] for r in rows) for arm in ARMS[2:]},
                metrics={arm: metric(rows, arm) for arm in ARMS},
                comparisons={f"{a}_vs_{b}": comparison(rows, a, b) for a, b in PAIRS})


def grade(inputs, out, prediction_ref, prediction_pin):
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    path = mounted(inputs, prediction_ref, SEAL)
    seal = json.loads(checked(path, prediction_pin))
    if (seal["status"] != "sealed" or seal["cases"] != CASES or seal["primary"] != PRIMARY
            or seal["model_forward_requests"] != 0 or seal["candidate_budget"] != BUDGET
            or seal["methods"] != list(ARMS) or seal["stock_sha256"] != BASE_STOCK_PIN
            or seal["candidate_sha256"] != DEPTH_SHA):
        raise ValueError("The blind v4 overlay did not preserve the fixed experiment contract")
    predictions = json.loads(checked(path.with_name(PREDICTIONS), seal["predictions_sha256"]))
    joint, actions, ultra = read_parents(inputs, seal["inputs"])
    labels = label_data(mounted(inputs, LABEL_REF, "labels.parquet").parent)
    if predictions.keys() != CONTROL.keys() or predictions.keys() != {r["molecule_id"] for r in labels}:
        raise ValueError("The scored roster differs from the frozen 110 MassBank queries")

    rows = []
    for label in labels:
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        if truth is None or truth[0] != label["candidate_id"]:
            raise ValueError(f"Changed official truth identity at {mid}")
        row = predictions[mid]
        guard = actions[mid]["protected"]
        keys = checked_orders(mid, row, joint[mid], guard, ultra[mid], identify)
        ranks = {arm: next((i for i, key in enumerate(order, 1) if key == truth), 0)
                 if order is not None else None for arm, order in keys.items()}
        if ((ranks["stock"], label["source"], label["scaffold"]) != CONTROL[mid]
                or (ranks[BASE], guard) != JOINT_RANKS[mid]):
            raise ValueError(f"The independently confirmed stock or v4 rank changed at {mid}")
        changes = {f"{arm}_changed": keys[arm] is not None and keys[arm] != keys[BASE] for arm in ARMS[2:]}
        rows.append(dict(molecule_id=mid, source=label["source"], scaffold=label["scaffold"],
                         protected=guard, paired=row["paired"], **ranks, **changes))

    overall = summarize(rows)
    if (overall["paired_cases"] != seal["paired_wrong_cases"]
            or overall["protected_cases"] != seal["inventory"]["protected"]
            or any(changes != seal["inventory"][f"{arm}_changed"] for arm, changes in overall["changes"].items())):
        raise ValueError("The published intervention and matched-pair counts differ from the sealed rows")
    for arm, expected in ANCHORS.items():
        observed = dict(overall["metrics"][arm])
        if (observed.pop("cases") != CASES or abs(observed.pop("mrr25") - expected["mrr25"]) > 1e-12
                or observed != {k: expected[k] for k in ("top1", "top5", "top25")}):
            raise ValueError(f"The independently read controls disagree for {arm}")
    groups = dict(paired=[r for r in rows if r["paired"]], weak=[r for r in rows if not r["protected"]],
                  protected=[r for r in rows if r["protected"]])
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status="scored", cases=CASES, primary=PRIMARY, prediction_ref=prediction_ref,
                  prediction_seal_sha256=prediction_pin, rows_sha256=sha256(table.read_bytes()).hexdigest(),
                  labels_ref=LABEL_REF, labels_sha256=LABEL_PIN, query_metadata_sha256=QUERIES_PIN,
                  v4_ref=JOINT_REF, v4_seal_sha256=JOINT_PIN, ultrams_ref=ULTRA_REF,
                  ultrams_seal_sha256=seal["inputs"]["ultrams"], overall=overall,
                  groups={"all": overall, **{name: summarize(group) for name, group in groups.items()}},
                  by_source={source: summarize([r for r in rows if r["source"] == source]) for source in SOURCES},
                  scope=SCOPE)
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(overall), flush=True)


def build(out, prediction_ref, prediction_seal):
    owner = probe.OWNER
    parent = json.loads((REFS / "075-ultrams-mb110-open-transfer-2026-11-29.json").read_bytes())
    ultra_ref = parent["predict_ref"]
    if (prediction_ref != f"{owner}/{PREDICTION_SLUG}/1"
            or not re.fullmatch(r"[0-9a-f]{64}", prediction_seal or "")
            or not re.fullmatch(rf"{owner}/{probe.SLUG}(?:-cpu)?/1", ultra_ref)):
        raise ValueError("Pin the exact private overlay and its frozen UltraMS parent")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    archive = overlay.reference_controls()
    constants = {k: getattr(baseline, k) for k in ("LABEL_REF", "LABEL_PIN", "QUERIES_PIN", "BASE_REF",
                                                    "BASE_STOCK_PIN", "CASES", "BUDGET", "SOURCES")}
    constants.update({k: getattr(overlay, k) for k in ("JOINT_REF", "JOINT_SEAL", "JOINT_PREDICTIONS")})
    constants.update({k: getattr(probe, k) for k in ("SCAN_COUNT", "DEPTH_REF", "DEPTH_SHA", "SPECTRA_SHA")})
    constants.update(PREDICTIONS=PREDICTIONS, SEAL=SEAL, RESULT=RESULT, ROWS=ROWS, PRIMARY=PRIMARY,
                     BASE=BASE, METHODS=METHODS, ARMS=ARMS, PAIRS=PAIRS, SCOPE=SCOPE, JOINT_ARM=overlay.V4,
                     ULTRA_REF=ultra_ref, ULTRA_PIN=parent.get("prediction_seal_sha256"), ULTRA_SEAL=probe.SEAL,
                     ULTRA_PREDICTIONS=probe.PREDICTIONS, ULTRA_POLICY=probe.POLICY,
                     CONTROL=archive["CONTROL"], JOINT_RANKS=archive["JOINT_RANKS"],
                     JOINT_PIN=archive["JOINT_PIN"], JOINT_DATA_PIN=archive["JOINT_DATA_PIN"],
                     ANCHORS={"stock": archive["ANCHORS"]["stock"], BASE: archive["ANCHORS"][overlay.V4]})
    virtual = HERE.parent / "virtual_np"
    identity = probe.functions(virtual / "c39_request_cache.py", ["identity_function"])
    formula_source = probe.functions(virtual / "final_native_top5.py", ["formula"])
    statistics = probe.functions(HERE.parent / "four_arm/retrieval_pilot_score.py",
                                 ["reciprocal", "paired_scaffold_interval"])
    source = "\n\n".join((
        "import csv,json,random,re,subprocess,sys\nfrom collections import Counter,defaultdict\n"
        "from functools import lru_cache\nfrom hashlib import sha256\nfrom math import fsum\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common["METRIC_BOOTSTRAP"], "from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula",
        "\n".join(f"{k}={v!r}" for k, v in constants.items()), identity,
        "@lru_cache(maxsize=32768)\n" + formula_source, statistics,
        *(getsource(f) for f in (probe.mounted, probe.checked, baseline.label_data,
                                 metrics.cutoff_rank, metrics.metric, metrics.comparison, read_parents,
                                 audit_head, checked_orders, summarize, grade)),
        f"grade(inputs,out,{prediction_ref!r},{prediction_seal!r})\n",
    ))
    compile(source, SLUG, "exec")
    out.mkdir(exist_ok=False, parents=True)
    (out / "run.py").write_text(source)
    mounts = [prediction_ref, overlay.JOINT_REF, ultra_ref, baseline.LABEL_REF]
    metadata = dict(id=f"{owner}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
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
