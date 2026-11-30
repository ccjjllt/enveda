"""Freeze an equal-budget transfer of the original deep C34 nomination onto the v4 replay."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from deep_c34_pareto import dominates
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
VIRTUAL = HERE.parent / "virtual_np"
REFERENCES = HERE.parents[2] / "data/references"
OWNER = "jiyujia"
SLUG = "enveda-075-mb110-v4-deep-overlay"
JOINT_SEAL = "npx_vt_c41_joint_seal.json"
JOINT_PRED = "npx_vt_c41_joint_predictions.json"
DEEP_SEAL = "mb110_v80_deep_c34_seal.json"
DEEP_PRED = "mb110_v80_deep_c34_predictions.json"
PREDICTIONS = "mb110_v4_deep_overlay_predictions.json"
SEAL = "mb110_v4_deep_overlay_seal.json"
CASES = 110
BASE = "joint_unrestricted"
PRIMARY = "qualified_nominee_at6"
SLOTS = ("stock", BASE, "fixed_nominee_at6", PRIMARY, "qualified_nominee_at25")
POLICY = (
    "Use the single previously sealed v80 Pareto nominee for each query. Keep every protected query and every "
    "joint slate already containing that official identity untouched. The fixed control inserts the nominee "
    "at sixth; the primary additionally requires that the same nominee beats at least one same-formula "
    "joint top-five anchor on both exact archived physical models. Reuse the same candidate for insertion at "
    "sixth and 25th. Drop the former rank 25 and preserve the first five. There is no new nominee search."
)


def insert_fixed(slate, candidate, position):
    return slate[:position - 1] + [candidate] + slate[position - 1:-1]


def predict(inputs, out, pins):
    from collections import Counter

    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    joint_path = mounted(inputs, pins["joint_ref"], JOINT_SEAL)
    deep_path = mounted(inputs, pins["deep_ref"], DEEP_SEAL)
    joint_seal = json.loads(checked(joint_path, pins["joint"]))
    deep_seal = json.loads(checked(deep_path, pins["deep"]))
    original = joint_seal["source_pins"]["mb110"]
    if (joint_seal["status"] != "sealed" or joint_seal["cases"]["mb110"] != CASES
            or deep_seal["status"] != "sealed" or deep_seal["cases"] != CASES
            or original["gpu_ref"] != deep_seal["stock_ref"] or original["gpu_seal"] != deep_seal["stock_seal_sha256"]
            or deep_seal["stock_sha256"] != pins["stock"]
            or deep_seal["historical_cache_ref"] != SUPPLEMENT or deep_seal["historical_cache_hashes"] != SUPPLEMENT_PINS
            or deep_seal["primary"] != "pareto_at6" or deep_seal["fresh_predictor_requests"] != 0):
        raise ValueError("The two frozen blind archives do not share the same authentic v80 stock and older model cache")
    joint = json.loads(checked(joint_path.with_name(JOINT_PRED), joint_seal["prediction_sha256"]))
    deep = json.loads(checked(deep_path.with_name(DEEP_PRED), deep_seal["predictions_sha256"]))
    v4, actions = joint["predictions"]["mb110"], joint["actions"]["mb110"]
    if len(v4) != CASES or not (v4.keys() == actions.keys() == deep.keys()):
        raise ValueError("The fixed nomination archive and joint replay have different queries")
    _, scores, _ = model_archive(supplement_inputs(inputs), v4)
    predictions, inventory = {}, Counter()
    for mid, row in v4.items():
        stock, base = row["stock"], row[BASE]
        archived = deep[mid]
        original_orders = archived["orders"]
        saved = original_orders["pareto_at6"]
        if original_orders["stock"] != stock or len(stock) != 25 or len(base) != 25 or len(saved) != 25:
            raise ValueError(f"Archived stock or candidate budget differs at {mid}")
        protected = actions[mid]["protected"]
        keys = {identify(s) for s in base}
        if type(protected) is not bool or protected and stock != base or None in keys or len(keys) != 25:
            raise ValueError(f"The v4 guard or identity geometry differs at {mid}")
        nominee = saved[5] if saved != stock else None
        known = qualifies = False
        anchors = []
        if nominee is not None:
            if (saved != insert_fixed(stock, nominee, 6) or not archived["eligible"] or not archived["same_raw_spectra"]
                    or nominee not in {x["smiles"] for x in archived["qualifying"]}):
                raise ValueError(f"The frozen v80 treatment is not the claimed one-slot nomination at {mid}")
            key, chemical_formula = identify(nominee), formula(nominee)
            ice, gl = scores["ice"][mid], scores["gl"][mid]
            pair = (ice.get(nominee), gl.get(nominee))
            if (key is None or chemical_formula is None or key in {identify(s) for s in stock}
                    or any(x is None for x in pair)):
                raise ValueError(f"The original nominee is missing its exact identity or physical scores at {mid}")
            known = key in keys
            anchors = [candidate for candidate in base[:5] if formula(candidate) == chemical_formula
                       and ice.get(candidate) is not None and gl.get(candidate) is not None
                       and dominates(pair, (ice[candidate], gl[candidate]))]
            qualifies = bool(anchors)
        can_use = nominee is not None and not known and not protected
        orders = {"stock": stock, BASE: base,
                  "fixed_nominee_at6": insert_fixed(base, nominee, 6) if can_use else base,
                  PRIMARY: insert_fixed(base, nominee, 6) if can_use and qualifies else base,
                  "qualified_nominee_at25": insert_fixed(base, nominee, 25) if can_use and qualifies else base}
        if set(orders) != set(SLOTS) or any(o[:5] != base[:5] or len(o) != len(base)
                                          for k, o in orders.items() if k != "stock"):
            raise ValueError(f"A frozen arm changed the first five or candidate budget at {mid}")
        predictions[mid] = dict(orders=orders, protected=protected, nominee=nominee, qualifies=qualifies,
                                candidate_known=known, same_formula_dual_wins=len(anchors))
        inventory.update(nominated=int(nominee is not None), protected=int(protected), known=int(known),
                         fixed_actions=int(can_use), qualified_actions=int(can_use and qualifies))
    if inventory["nominated"] != deep_seal["inventory"]["activated"]:
        raise ValueError("The original eligible nomination count differs from its seal")
    pred = write_json(out / PREDICTIONS, predictions)
    write_json(out / SEAL, dict(status="sealed", cases=CASES, inputs=pins, predictions_sha256=pred,
                               primary=PRIMARY, stock_sha256=deep_seal["stock_sha256"], inventory=dict(inventory),
                               model_forward_requests=0, candidate_budget=25, policy=POLICY))
    print(dict(inventory), flush=True)


def build(out):
    historical = json.loads((REFERENCES / "075-npx-vt-c41-joint-2026-11-28.json").read_bytes())
    previous = json.loads((REFERENCES / "075-mb110-v80-deep-c34-transfer-2026-11-29.json").read_bytes())
    if historical["predict_status"] != "COMPLETE" or previous["predict"]["status"] != "sealed":
        raise ValueError("Supply both frozen blind parent archives")
    archive = previous["predict"]
    pins = dict(joint_ref=historical["predict"], joint=historical["prediction_seal_sha256"],
                deep_ref=previous["predict_ref"], deep=previous["predict_pin"], stock=archive["stock_sha256"])
    constants = {k: globals()[k] for k in ("JOINT_SEAL", "JOINT_PRED", "DEEP_SEAL", "DEEP_PRED", "PREDICTIONS", "SEAL",
                                           "CASES", "BASE", "PRIMARY", "SLOTS", "POLICY")}
    constants.update(SUPPLEMENT=archive["historical_cache_ref"], SUPPLEMENT_PINS=archive["historical_cache_hashes"])
    common = run_path(str(VIRTUAL / "build.py"))
    archive_read = functions(VIRTUAL / "build_final_native_outsider_mb110_depth50.py", ["supplement_inputs"])
    sources = (
        functions(HERE / "deep_c34_pareto.py", ["mounted", "checked"]),
        functions(VIRTUAL / "c39_request_cache.py", ["identity_function", "write_json", "population", "checked_scores"]),
        functions(VIRTUAL / "final_native_outsider_mb110.py", ["read_json", "model_archive"]),
        "@lru_cache(maxsize=32768)\n" + functions(VIRTUAL / "final_native_top5.py", ["formula"]),
    )
    code = "\n\n".join((
        "from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest,sha256\n"
        "import json,math,subprocess,sys\nfrom pathlib import Path,PurePosixPath\ninputs=Path('/kaggle/input')\n"
        "out=Path('/kaggle/working')", common["METRIC_BOOTSTRAP"],
        "from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula",
        "\n".join(f"{k}={v!r}" for k, v in constants.items()), archive_read, *sources,
        *(getsource(f) for f in (insert_fixed, dominates, predict)), f"predict(inputs,out,{pins!r})",
    ))
    compile(code, SLUG, "exec")
    out.mkdir(exist_ok=False, parents=True)
    (out / "run.py").write_text(code)
    mounts = [pins["joint_ref"], pins["deep_ref"], constants["SUPPLEMENT"]]
    metadata = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common["WHEEL"]], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), mounts=mounts, artifacts=[PREDICTIONS, SEAL])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    print(json.dumps(build(cli.parse_args().out)))
