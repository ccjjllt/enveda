"""Score new weak-reference C34 reserve nominations against the actual frozen v4 head."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mb110_v80_deep_c34_transfer as v80
from production_npx import replace_once


SLUG = "enveda-075-mb110-v4-deep-direct"
PREDICTIONS = "mb110_v4_deep_direct_predictions.json"
SEAL = "mb110_v4_deep_direct_seal.json"
JOINT_SEAL = "npx_vt_c41_joint_seal.json"
JOINT_PRED = "npx_vt_c41_joint_predictions.json"
OVERLAY_SEAL = "mb110_v4_deep_overlay_seal.json"
OVERLAY_PRED = "mb110_v4_deep_overlay_predictions.json"
ARMS = ("stock", "v4", "frozen_v80_at6", "direct_at6", "direct_at25")
POLICY = (
    "Use identical frozen ICE and GL requests and the same C34 rank 26–100 outsiders as the V80 replay. "
    "Exclude all identities already seen by the authentic branches or present in the v4 final 25. "
    "For a v4-unprotected query with the same measured spectra and non-proxy physical scores, select by "
    "the original same-formula Pareto rule using the v4 top-five anchors. Preserve those five slots. Insert "
    "the same nominee at sixth or 25th, dropping the last candidate. Keep the frozen V80 overlay as its own control."
)


def read_v4(root, pins, stock):
    jp = mounted(root, pins["joint_ref"], JOINT_SEAL)
    op = mounted(root, pins["overlay_ref"], OVERLAY_SEAL)
    joint_seal = json.loads(checked_bytes(jp, pins["joint"]))
    overlay_seal = json.loads(checked_bytes(op, pins["overlay"]))
    original = joint_seal["source_pins"]["mb110"]
    if (joint_seal["status"] != "sealed" or joint_seal["cases"]["mb110"] != CASES
            or original["gpu_ref"] != V80 or original["gpu_seal"] != V80_SEAL
            or overlay_seal["status"] != "sealed" or overlay_seal["cases"] != CASES
            or overlay_seal["stock_sha256"] != STOCK_SHA or overlay_seal["primary"] != "qualified_nominee_at6"
            or overlay_seal["inputs"]["joint_ref"] != pins["joint_ref"]
            or overlay_seal["inputs"]["joint"] != pins["joint"]
            or overlay_seal["inputs"]["deep_ref"] != pins["v80_ref"]
            or overlay_seal["inputs"]["deep"] != pins["v80"]):
        raise ValueError("The two baseline archives do not bind the authentic v80 and v4 replay")
    sealed = json.loads(checked_bytes(jp.with_name(JOINT_PRED), joint_seal["prediction_sha256"]))
    overlay = json.loads(checked_bytes(op.with_name(OVERLAY_PRED), overlay_seal["predictions_sha256"]))
    v4, actions = sealed["predictions"]["mb110"], sealed["actions"]["mb110"]
    if not (len(stock) == CASES and stock.keys() == v4.keys() == actions.keys() == overlay.keys()):
        raise ValueError("The baseline archives disagree about the blind query roster")
    return v4, actions, overlay


def row_v4(mid, before, joint, action, overlay, identify):
    base = joint["joint_unrestricted"]
    keys = {identify(s) for s in base}
    protected = action["protected"]
    frozen = overlay["orders"]["qualified_nominee_at6"]
    if (joint["stock"] != before or overlay["orders"]["stock"] != before
            or overlay["orders"]["joint_unrestricted"] != base or overlay["protected"] is not protected
            or type(protected) is not bool or len(base) != 25 or None in keys or len(keys) != 25
            or len(frozen) != 25 or frozen[:5] != base[:5]
            or protected and (base != before or frozen != base)):
        raise ValueError(f"Unexpected v4 slate, stock, or protection at {mid}")
    if frozen != base:
        candidate = frozen[5]
        candidate_key = identify(candidate)
        if (frozen != base[:5] + [candidate] + base[5:-1] or candidate_key is None or candidate_key in keys
                or candidate != overlay["nominee"] or overlay["qualifies"] is not True):
            raise ValueError(f"Invalid previously sealed one-slot control at {mid}")
    return base, keys, protected, frozen


def direct_orders(mid, before, base, frozen, outsiders, scores, identify, known, allowed):
    insertion, qualifying = decisions(base, outsiders, scores, formula, allowed)
    at6, at25 = insertion["pareto_at6"], insertion["pareto_at25"]
    candidate = at6[5] if at6 != base else None
    if candidate is None:
        if at25 != base or qualifying:
            raise ValueError(f"Inconsistent direct abstention at {mid}")
    elif (not allowed or identify(candidate) is None or identify(candidate) in known
          or candidate not in {r["smiles"] for r in qualifying}
          or at6 != base[:5] + [candidate] + base[5:-1] or at25 != base[:-1] + [candidate]):
        raise ValueError(f"Inconsistent direct insertion at {mid}")
    return dict(stock=before, v4=base, frozen_v80_at6=frozen, direct_at6=at6, direct_at25=at25), candidate, qualifying


def patch_runtime(runtime, pins):
    original = getsource(v80.run)
    updated = replace_once(original, "def run(root, out, packed_v80, packed_evidence, v80_pins):",
                           "def run(root, out, packed_v80, packed_evidence, v80_pins, pins):")
    updated = replace_once(updated, '    stock = current["stock"]\n',
                           '''    stock = current["stock"]
    v4, actions, overlay = read_v4(root, pins, stock)
    pins.update(stock_sha256=STOCK_SHA, historical_cache_ref=SUPPLEMENT, historical_cache_hashes=SUPPLEMENT_PINS,
                historical_trace_ref=TRACE, historical_trace_sha256=TRACE_SHA,
                historical_depth_ref=DEPTH, historical_depth_sha256=DEPTH_SHA,
                historical_pc_head_ref=BASE, historical_pc_head_sha256=HEAD_SHA,
                v80_payload_sha256=packed_v80[1], v80_evidence_sha256=packed_evidence[1])
''')
    updated = replace_once(updated, '''        allowed = same and strength < 0.90 and not proxy
''', '''        base, v4_keys, protected, frozen = row_v4(mid, before, v4[mid], actions[mid], overlay[mid], identify)
        allowed = same and strength < 0.90 and not proxy and not protected
''')
    updated = replace_once(updated, "        observed = set(known)\n", "        observed = known | v4_keys\n")
    start = updated.index("        orders, qualifying = decisions(before,")
    end = updated.index('    if total["archived_joint"]', start)
    updated = updated[:start] + '''        orders, nominee, qualifying = direct_orders(mid, before, base, frozen, outsiders, joint, identify,
                                                     known | v4_keys, allowed)
        total.update(same_raw_spectra=int(same), protected=int(protected), eligible=int(allowed),
                     archived_joint=len(rows), v4_novel_joint=len(outsiders), qualifying=len(qualifying),
                     direct_actions=int(nominee is not None), frozen_v80_actions=int(frozen != base),
                     direct_differs_frozen=int(orders["direct_at6"] != frozen),
                     v4_front_five_anchors=sum(s in joint for s in base[:5]))
        predictions[mid] = dict(orders=orders, protected=protected, nominee=nominee, eligible=allowed,
                                same_raw_spectra=same, novel_joint=len(outsiders), qualifying=qualifying)
''' + updated[end:]
    seal = updated.index('    proof = dict(status="sealed"')
    updated = updated[:seal] + '''    proof = dict(status="sealed", cases=CASES, inputs=pins, predictions_sha256=prediction_pin,
                 arms=list(ARMS), primary="direct_at6", model_forward_requests=0, device="cpu",
                 candidate_budget=25, stock_sha256=STOCK_SHA, inventory=dict(total), policy=POLICY)
    write_json(out / SEAL, proof)
    print(json.dumps(proof["inventory"], sort_keys=True), flush=True)
'''
    constants = {k: globals()[k] for k in ("PREDICTIONS", "SEAL", "ARMS", "POLICY", "JOINT_SEAL", "JOINT_PRED",
                                           "OVERLAY_SEAL", "OVERLAY_PRED")}
    addition = "\n".join(f"{k}={v!r}" for k, v in constants.items()) + "\n\n"
    addition += "\n\n".join(getsource(fn) for fn in (read_v4, row_v4, direct_orders)) + "\n\n"
    runtime = replace_once(runtime, original, addition + updated)
    call, = [node.value for node in ast.parse(runtime).body if isinstance(node, ast.Expr)
             and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
             and node.value.func.id == "run"]
    entry = ast.get_source_segment(runtime, call)
    return replace_once(runtime, entry, entry[:-1] + f", {pins!r})")


def build(out, archive=v80.DEFAULT_ARCHIVE):
    joint = json.loads((v80.REFS / "075-npx-vt-c41-joint-2026-11-28.json").read_bytes())
    overlay = json.loads((v80.REFS / "075-mb110-v4-deep-overlay-2026-11-29.json").read_bytes())
    transfer = json.loads((v80.REFS / "075-mb110-v80-deep-c34-transfer-2026-11-29.json").read_bytes())
    if (joint["predict_status"] != "COMPLETE" or overlay["status"] != "SCORED"
            or transfer["status"] != "SCORED" or overlay["prediction"]["status"] != "sealed"
            or overlay["predict_ref"] != "jiyujia/enveda-075-mb110-v4-deep-overlay/2"
            or joint["predict"] != "jiyujia/enveda-075-npx-vt-c41-joint/1"):
        raise ValueError("Expected the independently released v4, overlay, and v80 controls")
    pins = dict(joint_ref=joint["predict"], joint=joint["prediction_seal_sha256"],
                overlay_ref=overlay["predict_ref"], overlay=overlay["prediction_seal_sha256"],
                v80_ref=transfer["predict_ref"], v80=transfer["predict_pin"])
    with TemporaryDirectory(prefix="v80-deep-direct-") as scratch:
        temp = Path(scratch) / "v80"
        plan = v80.build(temp, archive)
        if plan["runtime_sha256"] != transfer["predict_source_sha256"]:
            raise ValueError("Local v80 blind source does not reproduce the frozen transfer runtime")
        meta = json.loads((temp / "kernel-metadata.json").read_text())
        runtime = patch_runtime((temp / meta["code_file"]).read_text(), pins)
    compile(runtime, SLUG, "exec")
    meta.update(id=f"{v80.OWNER}/{SLUG}", title=SLUG)
    meta["kernel_sources"] += [pins["joint_ref"], pins["overlay_ref"]]
    out.mkdir(parents=True, exist_ok=False)
    (out / meta["code_file"]).write_text(runtime)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), mounts=meta["kernel_sources"],
                artifacts=[PREDICTIONS, SEAL])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--archive", type=Path, default=v80.DEFAULT_ARCHIVE)
    print(json.dumps(build(**vars(cli.parse_args()))))
