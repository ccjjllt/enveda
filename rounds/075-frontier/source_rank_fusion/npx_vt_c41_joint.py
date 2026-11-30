"""Replay the guarded NPX bypass and VT no-fill with C41 on sealed v80 runs."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from npx_cascade_build import extract_author
from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFS = ROOT / "data/references"
SLUG = "enveda-075-npx-vt-c41-joint"
SEAL = "npx_vt_c41_joint_seal.json"
PREDICTIONS = "npx_vt_c41_joint_predictions.json"
RESULT = "npx_vt_c41_joint_result.json"
ROWS = "npx_vt_c41_joint_rows.csv"
CASES = {"np60": 60, "mb110": 110}
STAGES = ("pre_apex", "pre_npx", "pre_e180x", "pre_vt", "stock", "pc")
VT_FIELDS = ("smiles", "keys", "s", "tower_keys", "tower_fz", "fz_sd", "fz_mean")
ARMS = ("stock", "bypass", "downstream", "joint")
PREDICTED_ARMS = (*ARMS, *(name + "_unrestricted" for name in ARMS[1:]))


def compact(value):
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read_panel(panel, cfg, bundle):
    from io import StringIO

    if panel == "mb110":
        packed = checked(bundle / "mb110.json", cfg["bundle"])
        return packed["trace"], packed["vt"], packed["protection"]

    gpu = mounted(cfg["gpu_ref"].split("/")[1], "np60_koushik_seal.json")
    if checked(gpu, cfg["gpu_seal"])["queries_sha256"] != cfg["query_sha256"]:
        raise ValueError("NP60 query seal differs")
    vt = checked(gpu.with_name("vt_lists.json"), cfg["vt_sha256"])
    route_path = mounted(cfg["route_ref"].split("/")[1], "vt_apex_route_seal.json")
    route = checked(route_path, cfg["route_seal"])
    if route["original_gpu_seal_sha256"] != cfg["gpu_seal"]:
        raise ValueError("NP60 route archive is tied to a different GPU run")
    protection = checked(route_path.with_name("vt_apex_route_predictions.json"), route["prediction_sha256"])
    slates = {}
    census = set()
    for stage, (name, pin) in cfg["stage_files"].items():
        raw = gpu.with_name(name).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(f"NP60 frozen stage file differs: {name}")
        rows = list(csv.DictReader(StringIO(raw.decode())))
        ids = {r["molecule_id"] for r in rows}
        if len(ids) != len(rows) or (census and census != ids):
            raise ValueError(f"Invalid or changed row IDs in {name}")
        census = ids
        for row in rows:
            candidates = [s.strip() for s in row["smiles"].split(";") if s.strip()]
            slates.setdefault(row["molecule_id"], {})[stage] = candidates
    pc_name, pc_pin = cfg["pc_file"]
    pc = checked(gpu.with_name(pc_name), pc_pin)["pubchem"]
    if set(pc) != census:
        raise ValueError("NP60 C41 roster differs")
    for mid in census:
        slates[mid]["pc"] = pc[mid].get("pc", [])
    return slates, vt, protection


def predict(tmp, out, cfg, old_factorial, old_seal, tier, external):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    start = monotonic()
    evidence = mounted(old_factorial.split("/")[1], "vt_c41_factorial_seal.json")
    old = checked(evidence, old_seal)
    historical = checked(evidence.with_name("vt_c41_factorial_predictions.json"), old["prediction_sha256"])
    tiers_a, tiers_b, registered = e180_sets(tmp, tier["counts"])
    if registered["tables"] != tier["tables"]:
        raise ValueError("The original E180X tiers were mounted at different versions")
    identify, e180_key = identity_function(), ex_keyer()
    no_fill = {k: v for k, v in RULE.items() if k != "fill"}

    @lru_cache(maxsize=30000)
    def formula(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        return CalcMolFormula(molecule) if molecule is not None else None

    predictions, actions, counts = {}, {}, {}
    for panel, size in CASES.items():
        trace, vt, protection = read_panel(panel, cfg[panel], tmp)
        ids = set(trace)
        if len(ids) != size or any(set(source) != ids for source in (vt, protection, historical[panel])):
            raise ValueError("Frozen panel rosters differ")
        selected = predictions[panel] = {}
        event = actions[panel] = {}
        count = counts[panel] = Counter()
        for mid, row in trace.items():
            previous, npx = row["pre_npx"], row["pre_e180x"]
            stock_tower, stock = row["pre_vt"], row["stock"]
            if Counter(previous) != Counter(npx) or Counter(npx) != Counter(stock_tower):
                raise ValueError(f"Pre-VT candidate budget changed at {mid}")
            if ex_reorder(npx, list(map(e180_key, npx)), tiers_a, tiers_b) != stock_tower:
                raise ValueError(f"Author E180X did not reproduce {mid}")
            signals = protection[mid]
            protected = signals.get("actual_signal") is not False or signals.get("strong_library") is not False
            if type(signals["has_nonpositive"]) is not bool:
                raise ValueError(f"Nonpositive route was not resolved at {mid}")
            route_first = stock_tower[0] if cfg[panel]["pre_uniq_missing"] else row["pre_uniq"][0]
            base_route = signals["strong_library"] or signals["has_nonpositive"] or row["pre_apex"][0] != route_first
            original = merge(stock_tower, vt[mid], RULE) if base_route else stock_tower
            if original != stock or base_route != signals["stock_route"] or stock != historical[panel][mid]["stock"]:
                raise ValueError(f"Author VT did not reproduce {mid}")

            before_vt = previous if not protected else npx
            bypass_tower = ex_reorder(before_vt, list(map(e180_key, before_vt)), tiers_a, tiers_b)
            bypass_first = bypass_tower[0] if cfg[panel]["pre_uniq_missing"] else route_first
            bypass_route = signals["strong_library"] or signals["has_nonpositive"] or row["pre_apex"][0] != bypass_first
            aligned = align_overlay(vt[mid], stock_tower, bypass_tower)
            bypass = merge(bypass_tower, aligned, RULE) if bypass_route else bypass_tower
            pc = dict(enumerate(row["pc"], 1))
            downstream = merge(stock_tower, vt[mid], no_fill) if base_route else stock_tower
            downstream = consensus_allocation(downstream, pc, identify)
            if not protected and downstream != historical[panel][mid]["joint"]:
                raise ValueError(f"Earlier no-fill + C41 full order differed at {mid}")
            joint = merge(bypass_tower, aligned, no_fill) if bypass_route else bypass_tower
            joint = consensus_allocation(joint, pc, identify)
            candidates = (bypass, downstream, joint) if not protected else (stock, stock, stock)
            formulas = Counter(map(formula, stock))
            if None in formulas:
                raise ValueError(f"Unresolved stock formula at {mid}")
            allowed = set(stock_tower) | set(vt[mid]["smiles"]) | set(row["pc"])
            frozen = selected[mid] = {"stock": stock}
            info = event[mid] = dict(protected=protected)
            count["apex_or_reference_protected"] += protected
            count["npx_skipped_and_changed"] += not protected and previous != npx
            count["e180x_output_changed"] += bypass_tower != stock_tower
            count["original_vt_active"] += base_route
            count["bypass_vt_active"] += bypass_route
            count["vt_route_changed"] += base_route != bypass_route
            for name, slate in zip(ARMS[1:], candidates, strict=True):
                keys = list(map(identify, slate))
                if (not 1 <= len(keys) == len(stock) <= 25 or None in keys or len(set(keys)) != len(keys)
                        or not set(slate) <= allowed):
                    raise ValueError(f"Candidate request or identity budget changed at {panel}/{mid}/{name}")
                veto = Counter(map(formula, slate)) != formulas
                frozen[name + "_unrestricted"] = slate
                frozen[name] = stock if veto else slate
                info[name + "_formula_veto"] = veto
                count[name + "_veto"] += veto
                count[name + "_changed"] += frozen[name] != stock
                count[name + "_changed_unrestricted"] += slate != stock
    pred = emit(out / PREDICTIONS, dict(predictions=predictions, actions=actions))
    emit(out / SEAL, dict(status="sealed", cases=CASES, prediction_sha256=pred, counts=counts,
                         source_pins=cfg, previous_factorial_seal_sha256=old_seal, external_scope=external,
                         e180x=registered, runtime_seconds=round(monotonic() - start, 2), new_model_requests=0))


def report(rows):
    results = {}
    for arm in PREDICTED_ARMS:
        delta = f"{arm}_delta_rr"
        cutoffs = {}
        for k in (1, 5, 25):
            hits = {r["molecule_id"] for r in rows if 0 < r[arm] <= k}
            control = {r["molecule_id"] for r in rows if 0 < r["stock"] <= k}
            cutoffs[k] = dict(count=len(hits), gained=sorted(hits - control), lost=sorted(control - hits))
        results[arm] = dict(mrr25=sum(1 / r[arm] for r in rows if r[arm]) / len(rows),
                            delta_mrr25=sum(r[delta] for r in rows) / len(rows),
                            paired_scaffold=paired_scaffold_interval(rows, arm), top=cutoffs)
    contrasts = ("interaction", "interaction_unrestricted", *(f"{a}_opportunity" for a in ARMS[1:]))
    return dict(cases=len(rows), arms=results, contrasts={
        key: dict(delta_mrr25=sum(r[key + "_delta_rr"] for r in rows) / len(rows),
                  paired_scaffold=paired_scaffold_interval(rows, key)) for key in contrasts})


def grade(tmp, out, parent, seal_pin, label_pins, controls_pin):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    path = mounted(parent.split("/")[1], SEAL)
    seal = checked(path, seal_pin)
    archived = checked(path.with_name(PREDICTIONS), seal["prediction_sha256"])
    controls = checked(tmp / "controls.json", controls_pin)
    summaries, all_rows = {}, []
    for panel, cases in CASES.items():
        p = tmp / f"{panel}.parquet"
        if digest(p) != label_pins[panel]:
            raise ValueError(f"Incorrect label seal for {panel}")
        source = pq.read_table(p, columns=["molecule_id", "truth_key", "truth_smiles", "source", "scaffold"]).to_pylist()
        predictions, decisions = (archived[k][panel] for k in ("predictions", "actions"))
        if len(source) != cases or {r["molecule_id"] for r in source} != predictions.keys():
            raise ValueError(f"Different evaluation roster for {panel}")
        rows = []
        for label in source:
            mid = label["molecule_id"]
            truth = identify(label["truth_smiles"])
            if not truth or truth[0] != label["truth_key"]:
                raise ValueError(f"Identity mismatch for {mid}")
            ranks = {arm: next((i for i, s in enumerate(slate, 1) if identify(s) == truth), 0)
                     for arm, slate in predictions[mid].items()}
            history = [ranks[k] for k in ("stock", "bypass_unrestricted", "downstream_unrestricted")]
            if history != controls[panel][mid]:
                raise ValueError(f"Previously scored single-arm ranks differ for {panel}/{mid}")
            rr = {arm: 1 / rank if rank else 0. for arm, rank in ranks.items()}
            delta = {k + "_delta_rr": value - rr["stock"] for k, value in rr.items()}
            for suffix in ("", "_unrestricted"):
                delta["interaction" + suffix + "_delta_rr"] = (
                    rr["joint" + suffix] - rr["bypass" + suffix] - rr["downstream" + suffix] + rr["stock"])
            for arm in ARMS[1:]:
                delta[arm + "_opportunity_delta_rr"] = rr[arm + "_unrestricted"] - rr[arm]
            rows.append(dict(panel=panel, molecule_id=mid, source=label["source"],
                             scaffold=label["scaffold"] or "__acyclic__", **ranks, **decisions[mid], **delta))
        summaries[panel] = dict(all=report(rows), by_source={
            key: report([r for r in rows if r["source"] == key]) for key in sorted({r["source"] for r in rows})})
        all_rows.extend(rows)
    table = out / ROWS
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    emit(out / RESULT, dict(status="scored", cases=CASES, prediction_seal_sha256=seal_pin,
                           rows_sha256=digest(table), summaries=summaries, counts=seal["counts"],
                           external_scope=seal["external_scope"],
                           scope="Retrospective development panels. A known strong-reference Class1 arm is pending."))


def receipt(stem):
    return json.loads((REFS / f"075-{stem}-2026-11-28.json").read_bytes())


def controls(factorial, cascades):
    import csv

    def table(path, pin):
        if sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError(f"Historical rank file {path.name} changed")
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    path = REFS / "075-v80-vt-c41-factorial-2026-11-28.csv"
    joined = {(r["panel"], r["molecule_id"]): r for r in table(path, factorial["result"]["rows_sha256"])}
    result = {}
    for panel, phase in cascades.items():
        path = REFS / f"075-{panel}-npx-cascade-2026-11-28.csv"
        values = result[panel] = {}
        for row in table(path, phase["result"]["per_query_sha256"]):
            mid = row["molecule_id"]
            earlier = joined[panel, mid]
            if row["stock"] != earlier["stock"]:
                raise ValueError(f"Historical scores disagree for {mid}")
            values[mid] = [int(row["stock"]), int(row["without_npx"]), int(earlier["joint"])]
    return result


def build(out, mb_trace=None, mb_vt=None, author=None, prediction=None, seal_pin=None):
    h = run_path(str(HERE.parent / "virtual_np/build.py"))
    old = receipt("v80-vt-c41-factorial")
    cascades = {"np60": receipt("np60-npx-cascade"), "mb110": receipt("npx-cascade")}
    content, data, competitions = {}, [h["WHEEL"]], []
    if prediction and seal_pin:
        labels = {p: CFG[p][1] for p in CASES}
        for p in CASES:
            b = CFG[p][2].read_bytes()
            if sha256(b).hexdigest() != labels[p]:
                raise ValueError(f"Different label asset for {p}")
            content[p + ".parquet"] = b
        content["controls.json"] = compact(controls(old, cascades))
        call = f"grade(tmp,out,{prediction!r},{seal_pin!r},{labels!r},{sha256(content['controls.json']).hexdigest()!r})"
        bodies = (getsource(grade), getsource(report),
                  functions(HERE.parent / "four_arm/retrieval_pilot_score.py", ["paired_scaffold_interval"]))
        parents, slug = [prediction], SLUG + "-score"
    else:
        historical = old["prediction_seal"]["pins"]
        cfg = {}
        for p in CASES:
            trace = receipt(p + "-real-stage-replay")["result"]["blind"]
            route_receipt = receipt(p + "-vt-apex-route")
            route = route_receipt["prediction_seal"]
            prior = cascades[p]["blind"]
            chain = historical[p]
            if (trace["gpu_sha256"] != route["original_gpu_seal_sha256"] or trace["gpu_sha256"] != prior["parent_gpu_sha256"]
                    or sha256(compact(prior)).hexdigest() != cascades[p]["seal_sha256"]
                    or sha256(compact(route)).hexdigest() != route_receipt["prediction_seal_sha256"]
                    or sha256((json.dumps(trace, indent=2) + "\n").encode()).hexdigest() != chain["trace"]["seal"]
                    or route["input_sha256"]["vt_lists.json"] != prior["input_sha256"]["vt_lists.json"]
                    or prior["rows"] != CASES[p] or route["stock_exact"] != CASES[p]):
                raise ValueError(f"Cannot reconcile existing frozen archive pins for {p}")
            cfg[p] = dict(trace_ref=chain["trace"]["ref"], trace_seal=chain["trace"]["seal"],
                          gpu_ref=chain["gpu_ref"], gpu_seal=trace["gpu_sha256"], query_sha256=prior["query_sha256"],
                          vt_sha256=route["input_sha256"]["vt_lists.json"], route_ref=route_receipt["prediction"],
                          route_seal=route_receipt["prediction_seal_sha256"], npx_history_seal=cascades[p]["seal_sha256"],
                          pre_uniq_missing="submission_pre_uniq.csv" not in trace["source_files"])
            if p == "np60":
                snapshots = dict(pre_apex="submission_pre_apex_extlib.csv", pre_uniq="submission_pre_uniq.csv",
                                 pre_npx="submission_pre_npx.csv", pre_e180x="submission_pre_e180x.csv",
                                 pre_vt="submission_before_vt.csv", stock="koushik_stock.csv")
                cfg[p]["stage_files"] = {k: (name, trace["source_files"][name]) for k, name in snapshots.items()}
                cfg[p]["pc_file"] = ("e004_candidate_inputs.json", trace["source_files"]["e004_candidate_inputs.json"])
            else:
                counts = route["domain_counts"]
                if (any(counts.get(k, 0) for k in ("strong_library", "has_nonpositive", "actual_apex_promoted"))
                        or route["independently_audited_promotions"] != 0 or not cfg[p]["pre_uniq_missing"]):
                    raise ValueError("MB110 needs per-query protection evidence")
                trace_raw, vt_raw = mb_trace.read_bytes(), mb_vt.read_bytes()
                if (sha256(trace_raw).hexdigest() != trace["prediction_sha256"]
                        or sha256(vt_raw).hexdigest() != cfg[p]["vt_sha256"]):
                    raise ValueError("MB110 reduced bundle does not come from the locked original bytes")
                frozen = {mid: {k: r["slates"][k] for k in STAGES} for mid, r in json.loads(trace_raw).items()}
                compact_vt = {mid: {k: r[k] for k in VT_FIELDS} for mid, r in json.loads(vt_raw).items()}
                signals = {mid: dict(actual_signal=False, strong_library=False, has_nonpositive=False,
                                     stock_route=r["pre_apex"][0] != r["pre_vt"][0]) for mid, r in frozen.items()}
                if sum(s["stock_route"] for s in signals.values()) != counts["stock_route"]:
                    raise ValueError("The attributed MB110 author routes differ")
                content["mb110.json"] = compact(dict(trace=frozen, vt=compact_vt, protection=signals))
                cfg[p]["bundle"] = sha256(content["mb110.json"]).hexdigest()
                cfg[p]["source_trace_sha256"] = trace["prediction_sha256"]
        if sha256(author.read_bytes()).hexdigest() != receipt("public-0511-submission")["source"]["upstream_notebook_sha256"]:
            raise ValueError("Different public 0.511 author code")
        def stable_tier(cascade):
            source = cascade["blind"]["e180x_tiers"]
            return {**source, "counts": {k: v for k, v in source["counts"].items() if k != "sets_s"}}

        tier = stable_tier(cascades["np60"])
        if tier != stable_tier(cascades["mb110"]):
            raise ValueError("The histories used different E180X input tables")
        independent = receipt("e18057-real-stage-replay")["result"]["blind"]
        audits = independent["stage_audits"]
        disabled = {arm: audits[arm + "_audit"]["status"] for arm in ("npx", "e180x")}
        if set(disabled.values()) != {"disabled"}:
            raise ValueError("E18057 NPX exposure needs reevaluation")
        external = dict(e18057=dict(cases=57, stage_status=disabled, source_gpu_seal=independent["gpu_sha256"],
                                    missing_snapshots=independent["missing_snapshots"],
                                    vt_c41_score_ref=receipt("e18057-vt-c41-factorial")["scorer"]),
                        class1=dict(cases_expected=48, status="awaiting GPU run", requirements=[
                            "exact v80 pre/post NPX and pre-VT snapshots", "attributed APEX promotions",
                            "original spectra-library strength per query", "separate labels"]))
        call = (f"predict(tmp,out,{cfg!r},{old['prediction']!r},{old['prediction_seal_sha256']!r},"
                f"{tier!r},{external!r})")
        bodies = (*map(getsource, (read_panel, predict)), extract_author(author).decode(),
                  functions(HERE / "npx_cascade.py", ["e180_sets", "align_overlay"]),
                  functions(HERE / "pc_positions.py", ["consensus_allocation"]))
        parents = [old["prediction"], *(cfg["np60"][k] for k in ("gpu_ref", "route_ref"))]
        data.extend(["dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9",
                     "dmitriigluzdov/casmi26-natural-product-knowledge-table/10"])
        competitions = ["enveda-CASMI26-molecule-id-mass-spectra"]
        slug = SLUG

    helper_source = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["mounted", "checked", "digest", "emit"])
    identity = functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    runtime = """import base64,csv,json,random,subprocess,sys,tempfile,zlib
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import monotonic
inputs=Path('/kaggle/input');out=Path('/kaggle/working')"""
    declarations = "\n".join(f"{k}={globals()[k]!r}" for k in (
        "SEAL", "PREDICTIONS", "RESULT", "ROWS", "CASES", "ARMS", "PREDICTED_ARMS"))
    if not prediction:
        declarations += ("\nCOMP='enveda-casmi26-molecule-id-mass-spectra'"
                         "\nTRAIN_SHA='9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'"
                         "\nPOOL_SHA='82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'")
    content = {name: h["pack"](raw) for name, raw in content.items()}
    launch = f"""with tempfile.TemporaryDirectory(prefix='npx-vt-c41-joint-') as d:
    tmp=Path(d)
    for name,(packed,pin) in {content!r}.items():
        raw=zlib.decompress(base64.b64decode(packed))
        if sha256(raw).hexdigest()!=pin:raise ValueError('Packed asset differs: '+name)
        (tmp/name).write_bytes(raw)
    {call}"""
    code = "\n\n".join((runtime, h["METRIC_BOOTSTRAP"], helper_source, declarations, identity, *bodies, launch))
    compile(code, slug, "exec")
    if len(code.encode()) >= 1_000_000:
        raise ValueError("The sealed Kaggle source exceeds the notebook source limit")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(code)
    meta = dict(id="jiyujia/" + slug, title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=data,
                competition_sources=competitions, kernel_sources=parents, docker_image=h["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), runtime_bytes=len(code.encode()), parents=parents)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    for option in ("--mb-trace", "--mb-vt", "--author"):
        cli.add_argument(option, type=Path)
    cli.add_argument("--prediction")
    cli.add_argument("--seal-pin")
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
