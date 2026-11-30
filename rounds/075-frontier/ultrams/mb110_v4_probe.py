"""Replay the fixed UltraMS ranks on the sealed MassBank v4 joint candidate lists."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_probe as ultra
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = "jiyujia"
SLUG = "enveda-075-ultrams-mb110-v4-blind"
JOINT_REF = "jiyujia/enveda-075-npx-vt-c41-joint/1"
JOINT_PIN = "2fca8b879bc2c06b2ffa238283f6e3abffbee28929323d1bd5865ff783815b23"
JOINT_SEAL = "npx_vt_c41_joint_seal.json"
JOINT_PREDICTIONS = "npx_vt_c41_joint_predictions.json"
JOINT_STOCK_SEAL = "456188fddd5d2a0a2b416076491bcf88d236cb5c6c696d6800f08026d1696e9b"
ULTRAMS_SEAL = ultra.SEAL
ULTRAMS_PREDICTIONS = ultra.PREDICTIONS
CASE_COUNT = ultra.CASE_COUNT
SCAN_COUNT = ultra.SCAN_COUNT
STOCK_REF = ultra.STOCK_REF
STOCK_SHA = ultra.STOCK_SHA
SPECTRA_SHA = ultra.SPECTRA_SHA
DEPTH_REF = ultra.DEPTH_REF
DEPTH_SHA = ultra.DEPTH_SHA
METHODS = ultra.METHODS
PREDICTIONS = "ultrams_mb110_v4_predictions.json"
SEAL = "ultrams_mb110_v4_prediction_seal.json"
PRIMARY = "head_tail_rrf25"
ARMS = ("stock", "v4", "head_c34", "head_ultrams", "head_rrf25", "head_wrong",
        "tail_c34", "tail_ultrams", "tail_rrf25", "tail_wrong", PRIMARY)
POLICY = (
    "Use the sealed joint_unrestricted order and its protection flags. Head arms hold all members and "
    "permute only scored identities within each same-formula block among the top five positions. "
    "Single-method heads use the method's frozen C34-pool ranks. The RRF head combines the original "
    "v4 and UltraMS block ranks with equal 1/(25+rank) terms; ties keep the v4 order. Tail arms preserve "
    "the first twenty positions, add up to five identities absent from the entire v4 list, and fill "
    "unused positions in original tail order. The primary combines the RRF head and RRF tail. "
    "Protected queries retain v4. Wrong-spectrum arms exist only for paired queries."
)


def ranked_keys(record, identify, case):
    expected = set(METHODS)
    orders = record["orders"]
    if set(orders) != expected:
        raise ValueError(f"Changed archived scoring methods for {case}")
    donor = record["donor"]
    if donor is not None and (not isinstance(donor, str) or not donor or donor == case):
        raise ValueError(f"Invalid matched wrong-spectrum donor for {case}")
    pools = {}
    for name in METHODS:
        ranked = orders[name]
        if ranked is None and name == "wrong_spectrum" and donor is None:
            continue
        if not isinstance(ranked, dict) or not isinstance(ranked.get("full"), list):
            raise ValueError(f"Missing sealed full order for {case}/{name}")
        if name == "wrong_spectrum" and donor is None:
            raise ValueError(f"Unexpected wrong-spectrum order on unpaired query {case}")
        literals = ranked["full"]
        keys = list(map(identify, literals))
        if not 1 <= len(keys) <= 100 or None in keys or len(set(keys)) != len(keys):
            raise ValueError(f"Invalid sealed full order identities for {case}/{name}")
        if pools and set(literals) != set(pools["c34"]):
            raise ValueError(f"Archived methods use different frozen literals for {case}/{name}")
        pools[name] = dict(zip(literals, keys, strict=True))
    return pools


def head_blocks(base, identify, scored):
    groups = {}
    for index, candidate in enumerate(base[:5]):
        if identify(candidate) in scored:
            exact = formula(candidate)
            if exact is None:
                raise ValueError("A scored v4 head candidate has no resolved formula")
            groups.setdefault(exact, []).append(index)
    return [positions for positions in groups.values() if len(positions) > 1]


def head_order(base, identify, ranks, blocks, fuse=False):
    from fractions import Fraction

    result = base.copy()
    for block in blocks:
        scored = sorted(block, key=lambda i: ranks[identify(base[i])])
        if fuse:
            v4_rank = {slot: rank for rank, slot in enumerate(block, 1)}
            ultra_rank = {slot: rank for rank, slot in enumerate(scored, 1)}
            scored = sorted(
                block,
                key=lambda i: (-(Fraction(1, 25 + v4_rank[i]) + Fraction(1, 25 + ultra_rank[i])), i),
            )
        for index, source in zip(block, scored, strict=True):
            result[index] = base[source]
    return result


def tail_order(base, blocked, pool):
    extra = [literal for literal, key in pool.items() if key not in blocked][:5]
    return base[:20] + extra + base[20:25-len(extra)]


def replay_case(base, stock, record, guard, identify, case):
    blocked = set(map(identify, base))
    stock_ids = set(map(identify, stock))
    if (len(base) != 25 or len(stock) != 25 or len(blocked) != 25 or len(stock_ids) != 25
            or None in blocked or None in stock_ids or record["stock"] != stock
            or type(guard) is not bool or (guard and base != stock)):
        raise ValueError(f"The authenticated stock, budget, or guard differs at {case}")
    pools = ranked_keys(record, identify, case)
    ranks = {name: {key: i for i, key in enumerate(pool.values(), 1)} for name, pool in pools.items()}
    blocks = [] if guard else head_blocks(base, identify, ranks["c34"])
    orders = {"stock": stock, "v4": base}
    for arm, method in (("c34", "c34"), ("ultrams", "ultrams"), ("rrf25", "rrf25"), ("wrong", "wrong_spectrum")):
        if method not in pools:
            orders[f"head_{arm}"] = orders[f"tail_{arm}"] = None
            continue
        fused = arm == "rrf25"
        head_method = "ultrams" if fused else method
        orders[f"head_{arm}"] = head_order(base, identify, ranks[head_method], blocks, fuse=fused)
        orders[f"tail_{arm}"] = base if guard else tail_order(base, blocked, pools[method])
    orders[PRIMARY] = orders["head_rrf25"][:20] + orders["tail_rrf25"][20:]
    return (dict(orders={name: orders[name] for name in ARMS}, protected=guard,
                 paired=record["donor"] is not None), bool(blocks))


def predict(inputs, out, pins):
    joint_path = mounted(inputs, pins["joint_ref"], JOINT_SEAL)
    ultra_path = mounted(inputs, pins["ultrams_ref"], ULTRAMS_SEAL)
    joint_seal = json.loads(checked(joint_path, pins["joint"]))
    ultra_seal = json.loads(checked(ultra_path, pins["ultrams"]))
    source = joint_seal["source_pins"]["mb110"]
    if (joint_seal["status"] != "sealed" or joint_seal["cases"]["mb110"] != CASE_COUNT
            or source["gpu_ref"] != STOCK_REF or source["gpu_seal"] != JOINT_STOCK_SEAL
            or ultra_seal["status"] != "sealed" or ultra_seal["cases"] != CASE_COUNT
            or ultra_seal["scans"] != SCAN_COUNT or tuple(ultra_seal["methods"]) != METHODS
            or ultra_seal["stock_sha256"] != STOCK_SHA or ultra_seal["spectra_sha256"] != SPECTRA_SHA
            or ultra_seal["candidate_sha256"] != DEPTH_SHA or ultra_seal["budget"] != 100
            or ultra_seal["inputs"]["candidate"] != DEPTH_REF or ultra_seal["inputs"]["stock"] != STOCK_REF):
        raise ValueError("The two archived predictions do not bind the same published stock and fixed scoring pool")
    joint = json.loads(checked(joint_path.with_name(JOINT_PREDICTIONS), joint_seal["prediction_sha256"]))
    source_orders, actions = joint["predictions"]["mb110"], joint["actions"]["mb110"]
    ultra = json.loads(checked(ultra_path.with_name(ULTRAMS_PREDICTIONS), ultra_seal["predictions_sha256"]))
    if len(ultra) != CASE_COUNT or not (ultra.keys() == source_orders.keys() == actions.keys()):
        raise ValueError("The archived prediction rosters differ")
    identify = identity_function()
    predictions, inventory = {}, Counter()
    for mid, row in source_orders.items():
        if ultra[mid]["donor"] is not None and ultra[mid]["donor"] not in ultra:
            raise ValueError(f"Unknown matched wrong-spectrum donor for {mid}")
        picked, matched_head = replay_case(row["joint_unrestricted"], row["stock"], ultra[mid],
                                           actions[mid]["protected"], identify, mid)
        predictions[mid] = picked
        inventory.update(protected=int(picked["protected"]), paired=int(picked["paired"]), head_eligible=int(matched_head))
        inventory.update({name + "_changed": int(order is not None and order != row["joint_unrestricted"])
                          for name, order in picked["orders"].items() if name not in ("stock", "v4")})
    if inventory["paired"] != ultra_seal["paired_wrong_cases"]:
        raise ValueError("The copied wrong-spectrum eligibility differs from its seal")
    digest = write_json(out / PREDICTIONS, predictions)
    write_json(out / SEAL, dict(status="sealed", cases=CASE_COUNT, inputs=pins, predictions_sha256=digest,
                               primary=PRIMARY, methods=list(ARMS), paired_wrong_cases=inventory["paired"],
                               stock_sha256=STOCK_SHA, candidate_sha256=DEPTH_SHA, inventory=dict(inventory),
                               model_forward_requests=0, candidate_budget=25, policy=POLICY))
    print(dict(inventory), flush=True)


def build(out, prediction_ref, prediction_seal):
    if (not re.fullmatch(rf"{OWNER}/{ultra.SLUG}(?:-cpu)?/1", prediction_ref or "")
            or not re.fullmatch(r"[0-9a-f]{64}", prediction_seal or "")):
        raise ValueError("Provide the exact UltraMS MassBank prediction version and its seal SHA-256")
    virtual = FRONTIER / "virtual_np"
    common = run_path(str(virtual / "build.py"))
    helpers = functions(virtual / "c39_request_cache.py", ["identity_function", "write_json"])
    formula_source = functions(virtual / "final_native_top5.py", ["formula"])
    names = ("JOINT_SEAL", "JOINT_PREDICTIONS", "JOINT_STOCK_SEAL", "ULTRAMS_SEAL", "ULTRAMS_PREDICTIONS",
             "STOCK_REF", "STOCK_SHA", "SPECTRA_SHA", "DEPTH_REF", "DEPTH_SHA", "METHODS", "CASE_COUNT", "SCAN_COUNT",
             "PREDICTIONS", "SEAL", "PRIMARY", "ARMS", "POLICY")
    constants = "\n".join(f"{name}={globals()[name]!r}" for name in names)
    pins = dict(joint_ref=JOINT_REF, joint=JOINT_PIN, ultrams_ref=prediction_ref, ultrams=prediction_seal)
    runtime = "\n\n".join((
        "import json,subprocess,sys\nfrom hashlib import sha256\nfrom pathlib import Path\n"
        "from collections import Counter\nfrom functools import lru_cache\ninputs=Path('/kaggle/input')\n"
        "out=Path('/kaggle/working')",
        common["METRIC_BOOTSTRAP"], "from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula",
        constants, helpers, "@lru_cache(maxsize=32768)\n" + formula_source,
        *(getsource(f) for f in (ultra.checked, ultra.mounted, ranked_keys, head_blocks, head_order,
                                tail_order, replay_case, predict)),
        f"predict(inputs,out,{pins!r})\n",
    ))
    compile(runtime, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    mounts = [prediction_ref, JOINT_REF]
    metadata = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common["WHEEL"]], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), mounts=mounts, artifacts=[PREDICTIONS, SEAL])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-ref", required=True)
    parser.add_argument("--prediction-seal", required=True)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
