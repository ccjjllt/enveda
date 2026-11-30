"""Combine the NP234 formula-expansion and forward-ranking forecasts without inference."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_np234_glacier import SLUG as FORWARD
from catalog_np234_mist import CASES, LABELS, OBSERVED_CASES, POOL, QUERY_DATA_PIN, QUERY_PIN, SCANS, open_pool
from catalog_np234_mist_top5 import BASE, PREFIX, SLUG as MULTI, candidate_ids, official_key, open_first
from catalog_prior import checked, digest, emit, mounted
from catalog_prior_whuf import OWNER, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-np234-formula-forward"
STEM = "np234_formula_forward"
SECONDARY_ARMS = ("multi_mist", "multi_shifted", "multi_catalog")
FIRST_ARMS = {"first_mist": "mist", "first_forward": "mist_glacier", "first_forward_shifted": "mist_shifted_glacier"}
PROTOCOL = (
    "Each archived secondary-formula ranking defines all first-formula slots and the identities at "
    "remaining slots. Within those first-formula slots replay either the original MIST, frozen MIST+GLACIER, "
    "or frozen MIST+shifted GLACIER order. Every occurrence has its original formula-priority ownership. "
    "All nine combinations preserve the complete official-identity union; each keeps the first five original "
    "slots reserved for the first formula, while potentially changing which first-formula identities fill them. "
    "Retain on their own the three first-formula rankings and the three original multi-formula rankings. "
    "The primary comparison is multi_mist_forward versus each of multi_mist, first_forward, and "
    "multi_mist_forward_shifted. Secondary-peak-shifted and catalog secondary orders are separate controls. "
    "No predictor, fitted parameter, extra candidate, or reference label is used during replay."
)


def rank_inputs(pins, pool_seal, first):
    mp = mounted(MULTI, "np234_mist_top5_seal.json")
    ms = checked(mp, pins["multi"])
    multi = checked(mp.with_name("np234_mist_top5_predictions.json"), ms["prediction_sha256"])
    fp = mounted(FORWARD, "np234_catalog_glacier_seal.json")
    fs = checked(fp, pins["forward"])
    forward = checked(fp.with_name("np234_catalog_glacier_predictions.json"), fs["prediction_sha256"])
    if (ms["status"] != "sealed" or fs["status"] != "sealed"
            or ms["cases"] != CASES or fs["cases"] != CASES
            or ms["recorded_single_ev_cases"] != OBSERVED_CASES or fs["measured_cases"] != OBSERVED_CASES
            or any(s["query_seal_sha256"] != QUERY_PIN or s["pool_seal_sha256"] != pins["pool"] for s in (ms, fs))
            or ms["query_sha256"] != QUERY_DATA_PIN or ms["first_rank_seal_sha256"] != pins["first"]
            or fs["mist_seal_sha256"] != pins["first"] or ms["pool_sha256"] != pool_seal["prediction_sha256"]
            or ms["protected_first_formula_positions"] != PREFIX or multi["selections"] != first["selections"]):
        raise ValueError("The NP234 formula and forward rankings have different frozen inputs")
    return multi, forward, ms["accounting"]


def swap_first_slots(original, first_members, first_order):
    replacement = iter(first_order)
    result = [next(replacement) if i in first_members else i for i in original]
    if (next(replacement, None) is not None or sorted(result) != sorted(original)
            or [i for i in result if i in first_members] != first_order
            or any(i != j for i, j in zip(original, result, strict=True) if i not in first_members)):
        raise ValueError("First-formula substitution changed membership or a protected secondary slot")
    return result


def predict(out, pins):
    pool_seal, pool = open_pool(pins["pool"])
    _, first = open_first(pins["first"], pins["pool"], pool_seal["prediction_sha256"])
    multi, forward, expected = rank_inputs(pins, pool_seal, first)
    query_ids = pool["queries"].keys()
    if (len(query_ids) != CASES or any(d.keys() != query_ids for d in
            (first["ranks"], first["selections"], multi["ranks"], forward["ranks"], forward["audit"]))):
        raise ValueError("A frozen rank archive has a different NP234 roster")
    ranks, audit = {}, {}
    for q in sorted(query_ids):
        keys, branches = candidate_ids(pool["queries"][q]["catalog"][:5], pool["formula_structures"])
        slots = branches[0] if branches else {}
        first_local = first["ranks"][q]["mist"]
        fixed = multi["ranks"][q]
        source = forward["ranks"][q]
        if fixed["first_mist"] != first_local or source["mist"] != first_local:
            raise ValueError("Both upstream rankings must reproduce the same original MIST order")
        observed = first["selections"][q]["recorded_single_ev"]
        if forward["audit"][q]["observed_single_ev"] != (observed is not None):
            raise ValueError("The two ranks disagree on recorded collision-energy eligibility")
        converted = {}
        for output, source_name in FIRST_ARMS.items():
            order = source[source_name]
            if (sorted(order) != sorted(slots) or (observed is None and order != first_local)
                    or order[40:] != first_local[40:]):
                raise ValueError("The frozen forward arm changed inventory, eligibility, or its original 40-slot budget")
            converted[output] = [slots[i] for i in order]
        original = converted["first_mist"]
        first_members = set(original)
        for arm in SECONDARY_ARMS:
            order = fixed[arm]
            if (sorted(order) != list(range(len(keys))) or order[:PREFIX][:len(original)] != original[:PREFIX]
                    or [i for i in order if i in first_members] != original):
                raise ValueError("The archived formula rank changed membership or the baseline first-formula ordering")
            converted[arm] = order
            for suffix in ("forward", "forward_shifted"):
                converted[f"{arm}_{suffix}"] = swap_first_slots(order, first_members, converted[f"first_{suffix}"])
        ranks[q] = converted
        audit[q] = dict(spectrum_id=first["selections"][q]["spectrum_id"], recorded_single_ev=observed,
                        first_candidates=len(slots), union_candidates=len(keys))
    measured = sum(r["recorded_single_ev"] is not None for r in audit.values())
    first_count = sum(r["first_candidates"] for r in audit.values())
    union_count = sum(r["union_candidates"] for r in audit.values())
    if measured != OBSERVED_CASES or first_count != expected["first_candidates"] or union_count != expected["union_candidates"]:
        raise ValueError("The replay changed a frozen cohort count")
    prediction_pin = emit(out / (STEM+"_predictions.json"), dict(ranks=ranks, audit=audit))
    emit(out / (STEM+"_seal.json"), dict(status="sealed", device="cpu", cases=len(ranks),
         recorded_single_ev_cases=measured, query_seal_sha256=QUERY_PIN, query_sha256=QUERY_DATA_PIN, input_sha256=pins,
         prediction_sha256=prediction_pin, first_candidates=first_count, union_candidates=union_count, protocol=PROTOCOL))


def score_panel(rows, expected):
    arms = tuple(rows[0]["ranks"])
    table = [dict(molecule_id=r["molecule_id"], scaffold=r["scaffold"],
                  **{arm: rank if rank <= 25 else 0 for arm, rank in r["ranks"].items()}) for r in rows]
    metrics = {arm: summary(table, arm, "first_mist") for arm in arms}
    for arm, archived in expected.items():
        found = metrics[arm]
        if (abs(found["mrr25"] - archived["mrr25"]) > 1e-12
                or any(found["cutoffs"][k]["count"] != archived["top"+str(k)] for k in (1, 5, 25))):
            raise ValueError("Archived independent score did not reproduce for "+arm)
    pairs = (
        ("multi_mist_forward", "multi_mist"),
        ("multi_mist_forward", "first_forward"),
        ("multi_mist_forward", "multi_mist_forward_shifted"),
        ("multi_mist_forward", "multi_shifted_forward"),
        ("multi_mist_forward", "multi_catalog_forward"),
    )
    return dict(cases=len(rows), covered_first=sum(r["truth_in_first_pool"] for r in rows),
                covered_union=sum(r["truth_in_union_pool"] for r in rows), metrics=metrics,
                paired={f"{a}_vs_{b}": summary(table, a, b) for a,b in pairs})


def grade(out, pins, replay_pin, label_pin, expected):
    import csv
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    p = mounted(SLUG, STEM+"_seal.json")
    seal = checked(p, replay_pin)
    replay = checked(p.with_name(STEM+"_predictions.json"), seal["prediction_sha256"])
    _, pool = open_pool(pins["pool"])
    p = mounted(LABELS, "np234_transfer_label_seal.json")
    source = checked(p, label_pin)
    labels = checked(p.with_name("np234_transfer_labels.json"), source["labels_sha256"])
    if (seal["status"] != "sealed" or seal["input_sha256"] != pins or seal["protocol"] != PROTOCOL
            or seal["query_seal_sha256"] != QUERY_PIN or seal["query_sha256"] != QUERY_DATA_PIN
            or source["status"] != "sealed" or source["blind_seal_sha256"] != QUERY_PIN
            or source["queries_sha256"] != QUERY_DATA_PIN or len(labels) != CASES
            or any(d.keys() != labels.keys() for d in (pool["queries"], replay["audit"], replay["ranks"]))):
        raise ValueError("Independently sealed labels do not match the anonymous replay")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    rows = []
    for q, label in sorted(labels.items()):
        truth = identify(label["smiles"])
        if truth != official_key(label["official_identity"]):
            raise ValueError("Independent label identity failed for "+q)
        keys, branches = candidate_ids(pool["queries"][q]["catalog"][:5], pool["formula_structures"])
        match = keys.index(truth) if truth in keys else None
        order = replay["ranks"][q]
        audit = replay["audit"][q]
        row = dict(molecule_id=q, scaffold=";".join(label["generic_scaffolds"]) or q, **audit,
                   truth_in_first_pool=match is not None and bool(branches) and match in branches[0].values(),
                   truth_in_union_pool=match is not None,
                   truth_formula_index=next((i for i, b in enumerate(branches, 1) if match in b.values()), 0))
        row["ranks"] = {arm: rank.index(match) + 1 if match in rank else 0 for arm, rank in order.items()}
        rows.append(row)
    observed = [r for r in rows if r["recorded_single_ev"] is not None]
    if len(observed) != OBSERVED_CASES:
        raise ValueError("The recorded-energy subgroup changed")
    panels = {g: score_panel(rs, expected[g]) for g, rs in (("all", rows), ("recorded_single_ev", observed))}
    path = out / (STEM+"_rows.csv")
    table = [{**{k:v for k,v in row.items() if k != "ranks"}, **row["ranks"]} for row in rows]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    emit(out / (STEM+"_result.json"), dict(status="scored", cases=len(rows), recorded_single_ev_cases=len(observed),
         seal_sha256=replay_pin, input_sha256=pins, label_seal_sha256=label_pin, per_query_sha256=digest(path),
         panels=panels, protocol=PROTOCOL))


def build(args):
    import sys
    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    refs = ROOT / "data/references"

    def receipt(name):
        return json.loads((refs / f"075-{name}-2026-11-28.json").read_bytes())

    sources = dict(pool="np234-catalog-transfer-pool", first="np234-catalog-mist",
                   multi="np234-mist-top5", forward="np234-catalog-glacier")
    docs = {k: receipt(name) for k,name in sources.items()}
    freeze = receipt("np234-transfer-freeze")
    if any(r["status"] != "SCORED" or r["prediction_status"] != "COMPLETE" for r in docs.values()):
        raise ValueError("All upstream anonymous outputs must be complete and independently scored")
    pins = {k: r["seal_sha256"] for k,r in docs.items()}
    if (any(r["seal"]["query_seal_sha256"] != QUERY_PIN for r in docs.values())
            or docs["multi"]["seal"]["first_rank_seal_sha256"] != pins["first"]
            or docs["forward"]["seal"]["mist_seal_sha256"] != pins["first"]
            or any(r["seal"].get("pool_seal_sha256") != pins["pool"] for k,r in docs.items() if k != "pool")
            or freeze["blind_seal_sha256"] != QUERY_PIN or freeze["labels_status"] != "COMPLETE"):
        raise ValueError("Upstream receipts do not describe the same frozen experiment")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    files, wheels = {}, []
    slug = SLUG
    methods = (open_pool, official_key, candidate_ids)
    if args.stage == "predict":
        deps = [r["prediction"] for r in docs.values()]
        methods += (open_first, rank_inputs, swap_first_slots, predict)
        call = f"predict(out, {pins!r})"
    else:
        if not args.seal or len(args.seal) != 64 or any(c not in "0123456789abcdef" for c in args.seal):
            raise ValueError("Pin the completed anonymous replay")
        slug += "-score"
        deps = [docs["pool"]["prediction"], freeze["labels"], f"{OWNER}/{SLUG}/{args.version}"]
        wheels = [common["WHEEL"]]
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        archive_multi, archive_forward = docs["multi"]["result"], docs["forward"]["result"]
        for k,r in (("multi", archive_multi), ("forward", archive_forward)):
            path = refs / f"075-{sources[k]}-2026-11-28.csv"
            if digest(path) != r["per_query_sha256"] or r["label_seal_sha256"] != freeze["labels_seal_sha256"]:
                raise ValueError("Independent control result did not match its sealed evidence")
        if archive_multi["rank_seal_sha256"] != pins["multi"] or archive_forward["seal_sha256"] != pins["forward"]:
            raise ValueError("Control score is bound to another prediction")
        expected = {}
        for section, source in (("all", "all"), ("recorded_single_ev", "source_measured_single_ev")):
            expected[section] = {arm: archive_multi["metrics"][section]["arms"][arm] for arm in SECONDARY_ARMS}
            expected[section].update({k: archive_forward["panels"][source]["metrics"][v] for k,v in FIRST_ARMS.items()})
        methods += (score_panel, grade)
        call = (common["METRIC_BOOTSTRAP"] + "\n"
                + functions(HERE.parent / "source_rank_fusion/npx_head_protection.py", ["summary"])
                + f"\ngrade(out, {pins!r}, {args.seal!r}, {freeze['labels_seal_sha256']!r}, {expected!r})")
    names = ("SLUG", "STEM", "POOL", "BASE", "MULTI", "FORWARD", "LABELS", "CASES", "SCANS", "OBSERVED_CASES",
             "QUERY_PIN", "QUERY_DATA_PIN", "PREFIX", "SECONDARY_ARMS", "FIRST_ARMS", "PROTOCOL")
    defs = "\n".join(f"{n}={globals()[n]!r}" for n in names)
    helpers = "\n\n".join(map(getsource, (checked, mounted, digest, emit, *methods)))
    packs = {name: common["pack"](raw) for name,raw in files.items()}
    script = f"""import base64,json,subprocess,sys,tempfile,zlib
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{defs}
{helpers}
with tempfile.TemporaryDirectory(prefix='np234-formula-forward-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packs!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
{indent(call, '    ')}
"""
    compile(script, slug, "exec")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.py").write_text(script)
    config = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                  is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                  dataset_sources=wheels, kernel_sources=deps, competition_sources=[])
    (args.out / "kernel-metadata.json").write_text(json.dumps(config, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    build(parser.parse_args())
