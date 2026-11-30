"""Replay the historical deep C34 reserve on the authentic MassBank 0.511 stock."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import sys

from deep_c34_pareto import decisions, dominates
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
VIRTUAL = HERE.parent / "virtual_np"
REFS = HERE.parents[2] / "data/references"
OWNER = "jiyujia"
SLUG = "enveda-075-mb110-v80-deep-c34-transfer"
DEFAULT_ARCHIVE = Path("/private/tmp/enveda-075-koushik-fr-interfaces")
V80 = "ccjjllt/enveda-075-0511-mb110-native-top5/1"
V80_SEAL = "456188fddd5d2a0a2b416076491bcf88d236cb5c6c696d6800f08026d1696e9b"
STOCK = "koushik_stock.csv"
PRE_VT = "submission_before_vt.csv"
STOCK_SHA = "e0734145d51ec69e012218bc4f10fa74e86c628aab8e01466b9d49925292a4c3"
V80_NATIVE_SHA = "6d929eaaaa1eba1f9097129ceaf915209adf4ed999e2dc6e376926d6c42bbd26"
TRACE = "jiyujia/enveda-075-final-native-outsider-mb110-depth50/1"
TRACE_CASES = "final_native_outsider_mb110_depth50_cases.json"
TRACE_SHA = "410de106af2a1261db8af028e3183eaaf82d40252487509537a48e5c69be14be"
PREDICTIONS = "mb110_v80_deep_c34_predictions.json"
SEAL = "mb110_v80_deep_c34_seal.json"
CASES = 110
CASES_WITH_JOINT = 2339
ARMS = ("stock", "first_at6", "pareto_at6", "pareto_at25")
MODELS = ("ice", "gl")
CHANNELS = {"main", "prefusion", "engine2", "pubchem"}
POLICY = (
    "Exact native accepted spectra are required across both v80 and both archived score requests. "
    "On queries with v80 E1 < 0.90 and non-proxy GL, take historical C34 rank 26–100 outsiders absent "
    "by official identity from the stock, before-VT list, four source lists, PubChem, scored VT, and both "
    "v80 native requests. Anchor and challenger scores both come from the same physical depth-50 archive. "
    "Require a strict joint win over a same-formula stock top-five candidate. Select by net joint win "
    "fraction, with C34 depth as the tiebreak. The control takes the first qualifying depth row. "
    "Insert one challenger at rank six or 25 and drop the prior rank 25. Retain the original first five."
)


def checked_bytes(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Archived input hash changed: {path.name}")
    return data


def submission_lists(raw):
    import csv
    import io

    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    if reader.fieldnames != ["molecule_id", "smiles"]:
        raise ValueError("Unexpected sealed v80 submission fields")
    rows = list(reader)
    values = {row["molecule_id"]: row["smiles"].split(";") for row in rows}
    if len(rows) != CASES or len(values) != CASES or any(len(v) != 25 or not all(v) for v in values.values()):
        raise ValueError("Unexpected sealed v80 query roster or list width")
    return values


def unpack_checked(blob, expected):
    import base64
    import zlib

    payload = zlib.decompress(base64.b64decode(blob, validate=True))
    if sha256(payload).hexdigest() != expected:
        raise ValueError("Embedded v80 input payload checksum changed")
    return payload


def mounted(root, ref, name):
    slug = ref.split("/")[1]
    path, = (p for p in root.rglob(name) if slug in p.parts)
    return path


def load_ledger(evidence, library, stock):
    import io
    import math

    import pyarrow.parquet as pq

    proxies = {}
    columns = ["molecule_id", "library_max", "processed", "proxy_gl"]
    for row in pq.read_table(io.BytesIO(evidence), columns=columns).to_pylist():
        mid = row["molecule_id"]
        value = row["library_max"], row["proxy_gl"]
        if (mid not in stock or row["processed"] is not True or type(value[1]) is not bool
                or not isinstance(value[0], (float, int)) or not math.isfinite(value[0])):
            raise ValueError(f"Invalid processed v80 weak-reference evidence for {mid}")
        if proxies.setdefault(mid, value) != value:
            raise ValueError(f"Conflicting native v80 evidence for {mid}")
    if stock.keys() != library.keys() or proxies.keys() != stock.keys():
        raise ValueError("v80 native evidence and C41 library must cover the same roster")
    for mid, strength in library.items():
        if not math.isfinite(strength) or not math.isclose(strength, proxies[mid][0], rel_tol=0., abs_tol=1e-6):
            raise ValueError(f"v80 C41 and native evidence library strengths differ for {mid}")
    return {mid: (library[mid], proxies[mid][1]) for mid in stock}


def run(root, out, packed_v80, packed_evidence, v80_pins):
    import math
    from collections import Counter
    from types import SimpleNamespace

    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    current = json.loads(unpack_checked(*packed_v80))
    stock = current["stock"]
    ledger = load_ledger(unpack_checked(*packed_evidence), current["library"], stock)
    cache_paths = supplement_inputs(root)
    _, scores, metadata = model_archive(cache_paths, stock)
    historical_spectra = {m: spectral_array_bytes(cache_paths[f"{m}_work/{m}_in.json"]) for m in MODELS}
    historical_src = json.loads(checked_bytes(mounted(root, BASE, "pc_lists.json"), HEAD_SHA))
    depth = json.loads(checked_bytes(mounted(root, DEPTH, "pc_depth.json"), DEPTH_SHA))
    tail_cases = json.loads(checked_bytes(mounted(root, TRACE, TRACE_CASES), TRACE_SHA))
    if (len(stock) != CASES or any(rows.keys() != stock.keys()
           for rows in (historical_src, depth, tail_cases, *historical_spectra.values()))):
        raise ValueError("Historical and v80 MassBank candidate or spectrum rosters disagree")

    total = Counter()
    predictions = {}
    for mid, before in stock.items():
        case = tail_cases[mid]
        depth_row = depth[mid]
        pc = current["pc"][mid]
        old_pc = historical_src[mid]
        if (len(depth_row["pc"]) != 100 or len(pc["pc"]) != 25 or pc["pc"] != old_pc["pc"]
                or {identify(s) for s in depth_row["pc"][:25]} != {identify(s) for s in pc["pc"]}
                or not all(math.isclose(pc["target"], x, abs_tol=1e-8, rel_tol=0.)
                           for x in (old_pc["target"], depth_row["target"]))):
            raise ValueError(f"v80 and historical C34 queue heads or mass windows differ for {mid}")
        proved = case["accepted_spectral_bytes_sha256"]
        for model in MODELS:
            if sha256(historical_spectra[model][mid]).hexdigest() != proved[f"depth50_{model}"]:
                raise ValueError(f"Historical {model} does not bind the original accepted spectra for {mid}")
        same = (case["same_nonempty_native_spectra"] is True
                and set(proved.values()) == {current["spectra_sha256"][mid]})
        strength, proxy = ledger[mid]
        allowed = same and strength < 0.90 and not proxy
        known = {key for s in current["known"][mid] if (key := identify(s)) is not None}
        stock_keys = [identify(s) for s in before]
        if None in stock_keys or not set(stock_keys) <= known:
            raise ValueError(f"Missing official v80 stock identity for {mid}")

        ice, gl = (scores[model][mid] for model in MODELS)
        joint = {s: (x, gl[s]) for s, x in ice.items() if x is not None and gl.get(s) is not None}
        outsiders = []
        observed = set(known)
        rows = case["joint_outsiders"]
        ranks = [row["rank"] for row in rows]
        if ranks != sorted(set(ranks)):
            raise ValueError(f"Unexpected historical depth rank order for {mid}")
        for row in rows:
            rank, smiles = row["rank"], row["smiles"]
            if not 26 <= rank <= 100 or depth_row["pc"][rank - 1] != smiles or smiles not in joint:
                raise ValueError(f"Historical candidate is outside the sealed depth or physical scores for {mid}")
            key = identify(smiles)
            if key is not None and key not in observed:
                outsiders.append(SimpleNamespace(rank=rank, smiles=smiles))
                observed.add(key)

        orders, qualifying = decisions(before, outsiders, joint, formula, allowed)
        orders["stock"] = orders.pop("historical")
        for arm, ranked in orders.items():
            slot = 25 if arm == "pareto_at25" else 6
            if len(ranked) != 25 or ranked[:5] != before[:5]:
                raise ValueError(f"Invalid protected v80 head or candidate budget: {mid}/{arm}")
            if ranked != before:
                added = identify(ranked[slot - 1])
                if (not allowed or arm == "stock" or added is None or added in known
                        or ranked[:slot - 1] + ranked[slot:] != before[:-1]):
                    raise ValueError(f"Unexpected edit outside the v80 reserve slot: {mid}/{arm}")
        total.update(same_raw_spectra=int(same), eligible=int(allowed), archived_joint=len(rows),
                     v80_novel_joint=len(outsiders), qualifying=len(qualifying), activated=int(bool(qualifying)),
                     v80_front_five_anchors=sum(s in joint for s in before[:5]),
                     changed_winner=int(orders["first_at6"] != orders["pareto_at6"]))
        predictions[mid] = dict(orders=orders, eligible=allowed, same_raw_spectra=same,
                               novel_joint=len(outsiders), qualifying=qualifying)
    if total["archived_joint"] != CASES_WITH_JOINT:
        raise ValueError("Historical archive no longer reproduces its jointly scored outsider count")

    out.mkdir(parents=True, exist_ok=True)
    prediction_pin = write_json(out / PREDICTIONS, predictions)
    proof = dict(status="sealed", cases=CASES, arms=list(ARMS), primary="pareto_at6", device="cpu",
                 candidate_budget=25, independent_label_dependency=False, fresh_predictor_requests=0,
                 stock_sha256=STOCK_SHA, predictions_sha256=prediction_pin,
                 stock_ref=V80, stock_seal_sha256=V80_SEAL, input_hashes=v80_pins,
                 v80_replay_payload_sha256=packed_v80[1], historical_cache_ref=SUPPLEMENT,
                 historical_cache_hashes=SUPPLEMENT_PINS, historical_cache_metadata=metadata,
                 historical_trace_ref=TRACE, historical_trace_sha256=TRACE_SHA,
                 historical_pc_head_ref=BASE, historical_pc_head_sha256=HEAD_SHA,
                 historical_depth_ref=DEPTH, historical_depth_sha256=DEPTH_SHA,
                 inventory=dict(total), policy=POLICY)
    write_json(out / SEAL, proof)
    print(json.dumps(proof["inventory"], sort_keys=True), flush=True)


def v80_inputs(archive, spectral_array_bytes, pack):
    receipt = json.loads((REFS / "075-0511-mb110-native-top5-2026-11-28.json").read_bytes())
    transfer = json.loads((REFS / "075-0511-mb110-fr-transfer-2026-11-28.json").read_bytes())["planner_receipt"]
    seal = json.loads(checked_bytes(archive / "mb110_koushik_seal.json", V80_SEAL))
    if (receipt["gpu_status"] != "COMPLETE" or receipt["gpu_notebook"] != V80 or receipt["gpu_receipt"] != seal
            or transfer["source_seal_sha256"] != V80_SEAL or seal["queries"] != CASES
            or seal["hashes"][STOCK] != STOCK_SHA):
        raise ValueError("The original complete authentic v80 MassBank archive or its stock seal changed")
    inputs = transfer["source_input_sha256"]
    c41_name = "final_top5_c41_provenance.json"
    evidence = "frozen_candidate_evidence.parquet"
    if inputs[c41_name] != seal["native"]["provenance_sha256"]:
        raise ValueError("The v80 C41 provenance differs from the sealed original")
    c41 = json.loads(checked_bytes(archive / c41_name, inputs[c41_name]))
    routes = ["four_source_lists.json", "pc_lists.json", "vt_lists.json"]
    sources, pc, vt = [json.loads(checked_bytes(archive / name, inputs[name])) for name in routes]
    stock, before_vt = [submission_lists(checked_bytes(archive / n, seal["hashes"][n])) for n in (STOCK, PRE_VT)]
    spectra = {}
    request = {}
    pins = {name: inputs[name] for name in (*routes, c41_name, evidence)}
    pins.update({STOCK: STOCK_SHA, PRE_VT: seal["hashes"][PRE_VT]})
    for model in MODELS:
        name = f"{model}_work/{model}_in.json"
        if c41["file_sha256"][name] != V80_NATIVE_SHA:
            raise ValueError(f"The v80 native spectrum archive changed for {model}")
        raw = checked_bytes(archive / name, V80_NATIVE_SHA)
        request[model] = {row["mid"]: row["cands"] for row in json.loads(raw)}
        spectra[model] = spectral_array_bytes(archive / name)
        pins[name] = V80_NATIVE_SHA
    if (spectra["ice"] != spectra["gl"] or any(rows.keys() != stock.keys() for rows in
         (c41["library"], before_vt, sources, pc, vt, *spectra.values(), *request.values()))):
        raise ValueError("Expected the exact two v80 requests across all 110 blind cases")
    known = {}
    for mid, baseline in stock.items():
        branch = sources[mid]
        if branch.keys() != CHANNELS:
            raise ValueError(f"Unexpected v80 branch roster for {mid}")
        channels = [baseline, before_vt[mid], *branch.values(), pc[mid]["pc"], vt[mid]["smiles"],
                    *(request[model][mid] for model in MODELS)]
        if any(not isinstance(rows, list) or any(not isinstance(s, str) or not s for s in rows) for rows in channels):
            raise ValueError(f"Invalid v80 source literal for {mid}")
        known[mid] = list(dict.fromkeys(s for rows in channels for s in rows))
    packed = dict(stock=stock, library=c41["library"], known=known,
                  pc={mid: {k: r[k] for k in ("pc", "target")} for mid, r in pc.items()},
                  spectra_sha256={mid: sha256(raw).hexdigest() for mid, raw in spectra["ice"].items()})
    return (pack(json.dumps(packed, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()),
            pack(checked_bytes(archive / evidence, inputs[evidence])), pins)


def build(out, archive=DEFAULT_ARCHIVE):
    sys.path.insert(0, str(VIRTUAL))
    from build import IMAGE, METRIC_BOOTSTRAP, WHEEL, pack

    historical_builder = VIRTUAL / "build_final_native_outsider_mb110_depth50.py"
    stock_builder = VIRTUAL / "build_final_native_outsider_mb110.py"
    bindings = {}
    for path, names in ((historical_builder, {"SUPPLEMENT", "SUPPLEMENT_PINS"}),
                        (stock_builder, {"BASE", "DEPTH"})):
        for node in ast.parse(path.read_text()).body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names):
                bindings[node.targets[0].id] = ast.literal_eval(node.value)
    BASE, DEPTH, SUPPLEMENT, SUPPLEMENT_PINS = (bindings[k] for k in ("BASE", "DEPTH", "SUPPLEMENT", "SUPPLEMENT_PINS"))
    cache_readers = functions(historical_builder, ["spectral_array_bytes", "supplement_inputs"])
    parsing = {"json": json}
    exec(cache_readers, parsing)
    packed_v80, packed_evidence, v80_pins = v80_inputs(archive, parsing["spectral_array_bytes"], pack)
    historical = json.loads((REFS / "075-mb110-deep-c34-pareto-2026-11-28.json").read_bytes())
    proof = historical["seal"]
    if (historical["status"] != "SCORED" or proof["pairs"] != CASES or proof["score_cache"] != SUPPLEMENT
            or proof["baseline"] != BASE or proof["depth"] != DEPTH or proof["cache_files"] != SUPPLEMENT_PINS
            or proof["inventory"]["joint"] != CASES_WITH_JOINT):
        raise ValueError("The recorded historical physical-cache experiment changed")
    const = dict(BASE=BASE, DEPTH=DEPTH, SUPPLEMENT=SUPPLEMENT, SUPPLEMENT_PINS=SUPPLEMENT_PINS,
                 HEAD_SHA=proof["baseline_and_depth_files"]["pc_lists.json"],
                 DEPTH_SHA=proof["baseline_and_depth_files"]["pc_depth.json"])
    keys = ("V80", "V80_SEAL", "STOCK_SHA", "TRACE", "TRACE_CASES", "TRACE_SHA", "PREDICTIONS", "SEAL", "CASES",
            "CASES_WITH_JOINT", "ARMS", "MODELS", "POLICY")
    const.update({key: globals()[key] for key in keys})
    runtime = "\n\n".join((
        "from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest, sha256\n"
        "import json, math, subprocess, sys\nfrom pathlib import Path, PurePosixPath\ninputs=Path('/kaggle/input')",
        METRIC_BOOTSTRAP,
        "from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula",
        "\n".join(f"{k}={v!r}" for k, v in const.items()),
        functions(VIRTUAL / "c39_request_cache.py", ["identity_function", "write_json", "population", "checked_scores"]),
        functions(VIRTUAL / "final_native_outsider_mb110.py", ["read_json", "model_archive"]),
        "@lru_cache(maxsize=32768)\n" + functions(VIRTUAL / "final_native_top5.py", ["formula"]),
        cache_readers,
        *(getsource(fn) for fn in (checked_bytes, unpack_checked, mounted, load_ledger, dominates, decisions, run)),
        f"run(inputs,Path('/kaggle/working'),{packed_v80!r},{packed_evidence!r},{v80_pins!r})\n",
    ))
    compile(runtime, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    meta = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[BASE, DEPTH, SUPPLEMENT, TRACE], dataset_sources=[WHEEL], docker_image=IMAGE)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), mounts=meta["kernel_sources"],
                v80_stock_sha256=STOCK_SHA, artifacts=[PREDICTIONS, SEAL])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
