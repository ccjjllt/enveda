"""Compare one and two measured spectra on the frozen NP234 GLACIER shortlist."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_glacier_rank import INSTRUMENT, ION, RUNNER, SHIFT, WEIGHTS, clean_peaks, cosine, load_model
from catalog_np234_glacier import BUDGET, SLUG as FIXED, prediction_jobs
from catalog_np234_mist import (
    CASES, COLS, OBSERVED_CASES, QUERY_DATA_PIN, QUERY_PIN, SCANS, SLUG as MIST, choose, open_pool, read_scans,
)
from catalog_np234_pool import BLIND, LABELS, SLUG as POOL
from catalog_prior import checked, digest, emit, mounted
from catalog_prior_whuf import OWNER, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-np234-glacier-multiscan"
MIN_EV_GAP = 5.
STEM = "np234_glacier_multiscan"
ARMS = ("mist", "archive_anchor", "archive_anchor_shifted", "anchor", "anchor_shifted",
        "anchor_two_conditions", "anchor_two_conditions_shifted", "paired", "paired_shifted")
PROTOCOL = (
    "Freeze the first forty binary-MIST official identities and their literal variants. Start with the "
    "same archived anchor spectrum, then choose the farthest usable verified absolute single eV at least "
    "5 eV away, resolving ties by anonymous spectrum ID. Use exactly two spectrum conditions. Compare the "
    "anchor matched to its own condition, the anchor matched to both conditions, and each experimental "
    "spectrum matched to its own condition. Clean predictions against the same anchor precursor in all "
    "arms and score every candidate on the same cached predictions. In each "
    "paired comparison, require both conditions to have a valid model spectrum for the same literal "
    "variant. Average the two cosines before taking the best variant of each official identity. Repeat all "
    "comparisons with +0.035 Da added to every measured fragment in the used scan. Keep the frozen "
    "single-scan rankings when the second condition is unavailable. Give each official identity one vote. "
    "A distinct archived eV does not establish an independent experimental acquisition."
)


def inputs_for(pool_pin, mist_pin, fixed_pin):
    from collections import Counter

    pool_seal, pool = open_pool(pool_pin)
    scans = read_scans()
    p = mounted(MIST, "np234_catalog_mist_seal.json")
    mist_seal = checked(p, mist_pin)
    mist = checked(p.with_name("np234_catalog_mist_predictions.json"), mist_seal["prediction_sha256"])
    p = mounted(FIXED, "np234_catalog_glacier_seal.json")
    archive = checked(p, fixed_pin)
    fixed = checked(p.with_name("np234_catalog_glacier_predictions.json"), archive["prediction_sha256"])
    if (archive["status"] != "sealed" or archive["cases"] != CASES or archive["measured_cases"] != OBSERVED_CASES
            or archive["query_seal_sha256"] != QUERY_PIN or archive["pool_seal_sha256"] != pool_pin
            or archive["mist_seal_sha256"] != mist_pin or archive["runner_sha256"] != RUNNER
            or archive["weights_sha256"] != WEIGHTS or mist_seal["query_sha256"] != QUERY_DATA_PIN
            or mist_seal["pool_sha256"] != pool_seal["prediction_sha256"]
            or any(d.keys() != scans.keys() for d in (pool["queries"], mist["ranks"], mist["selections"], fixed["ranks"]))):
        raise ValueError("Unbound NP234 single-scan, candidate, MIST or acquisition archive")

    audit, pairs, jobs = {}, {}, set()
    counts = Counter()
    for q, acquisitions in scans.items():
        anchor = choose(acquisitions)
        selected = mist["selections"][q]
        observed = anchor["has_recorded_single_ev"]
        energy = anchor["collision_energy_ev"][0] if observed else None
        if (selected["spectrum_id"] != anchor["spectrum_id"] or selected["recorded_single_ev"] != energy
                or selected["precursor_mz"] != anchor["precursor_mz"] or selected["instrument"] != anchor["instrument_type"]
                or selected["adduct"] != ION or fixed["audit"][q]["observed_single_ev"] != observed
                or fixed["ranks"][q]["mist"] != mist["ranks"][q]["mist"]):
            raise ValueError("Frozen single-scan or MIST open order differs")
        if observed and fixed["audit"][q]["energy_ev"] != abs(energy):
            raise ValueError("Archived GLACIER used a different energy condition")
        catalog = pool["queries"][q]["catalog"]
        variants = pool["formula_structures"].get(catalog[0], []) if catalog else []
        order = fixed["ranks"][q]["mist"]
        inventory = list(range(len(variants)))
        if any(sorted(fixed["ranks"][q][a]) != inventory for a in ("mist", "glacier", "shifted_glacier")):
            raise ValueError("Frozen single ranking changed the structure inventory")
        records = [variants[i] for i in order[:BUDGET]]
        known = [s for s in acquisitions if s["has_recorded_single_ev"]]
        distinct = set(abs(s["collision_energy_ev"][0]) for s in known)
        counts["recorded_single_ev_scans"] += len(known)
        counts["recorded_single_ev_cases"] += observed
        counts["multiple_recorded_spectra_cases"] += len(known) >= 2
        counts["multiple_exact_abs_ev_cases"] += len(distinct) >= 2
        row = dict(molecule_id=q, anchor_spectrum=anchor["spectrum_id"], anchor_ev=abs(energy) if observed else None,
                   alternate_spectrum=None, alternate_ev=None, ev_gap=None, recorded_scans=len(known),
                   distinct_abs_ev=len(distinct), shortlist_size=len(records), paired_candidates=0,
                   eligible_pair=False, used_pair=False)
        audit[q] = row
        if not observed:
            continue
        alternatives = [s for s in known if abs(abs(s["collision_energy_ev"][0]) - abs(energy)) >= MIN_EV_GAP]
        counts["alternate_at_least_5_ev_cases"] += bool(alternatives)
        cleaned = {}
        for scan in (anchor, *alternatives):
            cleaned[scan["spectrum_id"]] = clean_peaks(scan["ms2_mzs"], scan["ms2_normalized_intensities"], scan["precursor_mz"])
        if not alternatives or len(cleaned[anchor["spectrum_id"]][0]) < 4:
            continue
        usable = [s for s in alternatives if len(cleaned[s["spectrum_id"]][0]) >= 4]
        if not usable:
            continue
        other = min(usable, key=lambda s: (-abs(abs(s["collision_energy_ev"][0]) - abs(energy)), s["spectrum_id"]))
        near, far = abs(energy), abs(other["collision_energy_ev"][0])
        row.update(alternate_spectrum=other["spectrum_id"], alternate_ev=far, ev_gap=abs(far-near), eligible_pair=True)
        counts["pair_with_usable_peaks_cases"] += 1
        if not records:
            continue
        pairs[q] = (records, cleaned[anchor["spectrum_id"]], cleaned[other["spectrum_id"]], anchor["precursor_mz"], near, far)
        for record in records:
            jobs.update((v["smiles"], ION, INSTRUMENT, e) for v in record["variants"] for e in (near, far))
    if (counts["recorded_single_ev_cases"] != OBSERVED_CASES or counts["recorded_single_ev_scans"] != 373
            or len(scans) != CASES):
        raise ValueError("Anonymous observed-energy inventory changed")
    counts.update(cases=CASES, scans=SCANS, pair_with_shortlist_cases=len(pairs), requested_conditions=len(jobs))
    return fixed, audit, pairs, jobs, dict(counts)


def paired_orders(case, predicted):
    records, anchor, other, anchor_mz, near, far = case
    query = (anchor, (anchor[0]+SHIFT, anchor[1]), other, (other[0]+SHIFT, other[1]))
    values = {}
    for i, record in enumerate(records):
        all_variants = []
        for variant in record["variants"]:
            smiles = variant["smiles"]
            pos1 = predicted.get((smiles, ION, INSTRUMENT, near))
            pos2 = predicted.get((smiles, ION, INSTRUMENT, far))
            if pos1 is None or pos2 is None:
                continue
            first = clean_peaks(*pos1, anchor_mz)
            second = clean_peaks(*pos2, anchor_mz)
            if not len(first[0]) or not len(second[0]):
                continue
            a, a_null = (cosine(q, first) for q in query[:2])
            b, b_null = (cosine(q, second) for q in query[:2])
            c, c_null = (cosine(q, second) for q in query[2:])
            all_variants.append((a, a_null, (a+b)/2, (a_null+b_null)/2, (a+c)/2, (a_null+c_null)/2))
        if all_variants:
            values[i] = tuple(max(group) for group in zip(*all_variants, strict=True))
    orders = {arm: sorted(values, key=lambda i: (-values[i][col], i)) + [i for i in range(len(records)) if i not in values]
              for col, arm in enumerate(ARMS[3:])}
    return orders, len(values)


def inventory(out, pool_pin, mist_pin, fixed_pin):
    *_, counts = inputs_for(pool_pin, mist_pin, fixed_pin)
    emit(out / (STEM+"_inventory.json"), dict(status="inventoried", query_seal_sha256=QUERY_PIN,
         pool_seal_sha256=pool_pin, mist_seal_sha256=mist_pin, archive_seal_sha256=fixed_pin, inventory=counts, protocol=PROTOCOL))


def predict(tmp, out, pool_pin, mist_pin, fixed_pin):
    from time import monotonic

    started = monotonic()
    fixed, audit, pairs, jobs, inventory = inputs_for(pool_pin, mist_pin, fixed_pin)
    base = dict(query_seal_sha256=QUERY_PIN, pool_seal_sha256=pool_pin, mist_seal_sha256=mist_pin,
                archive_seal_sha256=fixed_pin, inventory=inventory, protocol=PROTOCOL)
    print(inventory, flush=True)
    if not jobs:
        raise ValueError("No measured-energy pair has both usable peaks and a nonempty frozen shortlist")
    gl, predictor, runtime, torch = load_model(tmp)
    simulated = prediction_jobs(gl, predictor, jobs)
    slates = {}
    for q, original in fixed["ranks"].items():
        rank = original["mist"]
        forward, shifted = original["glacier"], original["shifted_glacier"]
        arms = dict(zip(ARMS, (rank, forward, shifted, forward, shifted, forward, shifted, forward, shifted), strict=True))
        slates[q] = arms
        if q not in pairs:
            continue
        orders, n = paired_orders(pairs[q], simulated)
        audit[q].update(paired_candidates=n, used_pair=n > 0)
        if n:
            size = len(pairs[q][0])
            for arm, indices in orders.items():
                arms[arm] = [rank[i] for i in indices] + rank[size:]
        if any(sorted(v) != sorted(rank) for v in arms.values()):
            raise ValueError("Two-condition reordering changed the frozen structure inventory")
    prediction_pin = emit(out / (STEM+"_predictions.json"), dict(ranks=slates, audit=audit))
    emit(out / (STEM+"_seal.json"), dict(status="sealed", cases=CASES, prediction_sha256=prediction_pin,
         runner_sha256=RUNNER, weights_sha256=WEIGHTS, supported_conditions=len(simulated),
         completed_conditions=sum(p is not None for p in simulated.values()), used_pair_cases=sum(r["used_pair"] for r in audit.values()),
         rdkit=runtime, torch=torch, wall_seconds=monotonic()-started, device="cpu", **base))


def grade(out, prediction_pin, pool_pin, label_pin):
    import csv
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    p = mounted(SLUG, STEM+"_seal.json")
    seal = checked(p, prediction_pin)
    frozen = checked(p.with_name(STEM+"_predictions.json"), seal["prediction_sha256"])
    _, pool = open_pool(pool_pin)
    p = mounted(LABELS, "np234_transfer_label_seal.json")
    labels_seal = checked(p, label_pin)
    labels = checked(p.with_name("np234_transfer_labels.json"), labels_seal["labels_sha256"])
    if (seal["status"] != "sealed" or seal["cases"] != CASES or seal["pool_seal_sha256"] != pool_pin
            or seal["query_seal_sha256"] != QUERY_PIN or labels_seal["blind_seal_sha256"] != QUERY_PIN
            or labels_seal["queries_sha256"] != QUERY_DATA_PIN or len(labels) != CASES
            or any(d.keys() != labels.keys() for d in (pool["queries"], frozen["ranks"], frozen["audit"]))):
        raise ValueError("Independent labels changed or ranking seal is unbound")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    rows = []
    for q, label in sorted(labels.items()):
        convert = lambda v: (v[0], tuple(map(tuple, v[1])))
        truth = identify(label["smiles"])
        if truth != convert(label["official_identity"]):
            raise ValueError("Unbound independent truth on "+q)
        catalog = pool["queries"][q]["catalog"]
        candidates = pool["formula_structures"].get(catalog[0], []) if catalog else []
        keys = [convert(c["identity"]) for c in candidates]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate official identities in candidate pool")
        truth_idx = keys.index(truth) if truth in keys else None
        ranks = frozen["ranks"][q]
        if any(sorted(ranks[arm]) != list(range(len(keys))) for arm in ARMS):
            raise ValueError("Paired prediction changed candidate membership")
        row = dict(scaffold=";".join(label["generic_scaffolds"]) or q, in_pool=truth_idx is not None, **frozen["audit"][q])
        row.update({a: ranks[a].index(truth_idx)+1 if truth_idx is not None else 0 for a in ARMS})
        row["in_shortlist"] = 0 < row["mist"] <= row["shortlist_size"]
        rows.append(row)
    groups = dict(all=rows, recorded=[r for r in rows if r["anchor_ev"] is not None],
                  eligible_pairs=[r for r in rows if r["eligible_pair"]],
                  model_pairs=[r for r in rows if r["used_pair"]])
    comparisons = {a: "archive_anchor" for a in ARMS}
    comparisons.update(paired_vs_anchor=("paired","anchor"), paired_vs_equal_budget=("paired","anchor_two_conditions"),
                       paired_vs_shifted=("paired","paired_shifted"),
                       anchor_two_conditions_vs_shifted=("anchor_two_conditions","anchor_two_conditions_shifted"))
    panels = {}
    for name, cohort in groups.items():
        if not cohort:
            continue
        metrics = {a: summary(cohort, a, b) if isinstance(b,str) else summary(cohort, *b) for a,b in comparisons.items()}
        panels[name] = dict(cases=len(cohort), in_pool=sum(r["in_pool"] for r in cohort),
                            in_shortlist=sum(r["in_shortlist"] for r in cohort), metrics=metrics)
    path = out / (STEM+"_rows.csv")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    emit(out / (STEM+"_result.json"), dict(status="scored", seal_sha256=prediction_pin, pool_seal_sha256=pool_pin,
         label_seal_sha256=label_pin, per_query_sha256=digest(path), panels=panels, inventory=seal["inventory"], protocol=PROTOCOL))


def build(args):
    from sys import path as search_path
    search_path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    refs = ROOT / "data/references"
    read = lambda name: json.loads((refs / f"075-{name}-2026-11-28.json").read_bytes())
    pool, mist, fixed, freeze = map(read, ("np234-catalog-transfer-pool", "np234-catalog-mist",
                                         "np234-catalog-glacier", "np234-transfer-freeze"))
    if (any(r["prediction_status"] != "COMPLETE" for r in (pool,mist,fixed))
            or not all(r.get("seal_sha256") for r in (pool,mist,fixed))
            or freeze["blind_status"] != "COMPLETE" or freeze["labels_status"] != "COMPLETE"):
        raise ValueError("Required legitimate parent archives are incomplete")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    deps = [pool["prediction"]]
    shared = (checked, digest, emit, mounted, open_pool)
    image, wheels = common["IMAGE"], [common["WHEEL"]]
    files = {}
    if args.stage == "grade":
        slug = SLUG+"-score"
        deps.extend([freeze["labels"], f"{OWNER}/{SLUG}/{args.version}"])
        body = "\n".join(map(getsource, (*shared,grade)))
        extra = "from collections import defaultdict\n" + functions(HERE.parent/"source_rank_fusion/npx_head_protection.py", ["summary"])
        invocation = common["METRIC_BOOTSTRAP"] + f"\ngrade(out,{args.seal!r},{pool['seal_sha256']!r},{freeze['labels_seal_sha256']!r})\n"
        files["c39_request_cache.py"] = (HERE.parent/"virtual_np/c39_request_cache.py").read_bytes()
    else:
        slug = SLUG if args.stage == "predict" else SLUG+"-inventory"
        deps.extend([freeze["blind"], mist["prediction"], fixed["prediction"]])
        methods = (*shared,read_scans,choose,clean_peaks,inputs_for)
        pins = f"{pool['seal_sha256']!r},{mist['seal_sha256']!r},{fixed['seal_sha256']!r}"
        if args.stage == "predict":
            methods += (cosine,load_model,prediction_jobs,paired_orders,predict)
            image = run_path(str(HERE.parent/"marlin/build.py"))["IMAGE"]
            wheels = ["ahmedberatozer/casmi26-glacier", "ahmedberatozer/casmi26-iceberg"]
            invocation = f"predict(tmp,out,{pins})\n"
        else:
            methods += (inventory,)
            invocation = f"inventory(out,{pins})\n"
        body = "\n".join(map(getsource, methods))
        extra = "import numpy as np\n"
    names = ("SLUG","STEM","BLIND","POOL","MIST","FIXED","LABELS","BUDGET","ION","INSTRUMENT","RUNNER",
             "WEIGHTS","SHIFT","QUERY_PIN","QUERY_DATA_PIN","CASES","SCANS","OBSERVED_CASES","COLS","MIN_EV_GAP","ARMS","PROTOCOL")
    constants = "\n".join(f"{k}={globals()[k]!r}" for k in names)
    packs = {k:common["pack"](data) for k,data in files.items()}
    source = f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{constants}
{extra}
{body}
with tempfile.TemporaryDirectory(prefix='np234-glacier-multiscan-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packs!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
{indent(invocation, '    ')}"""
    compile(source,slug,"exec")
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"run.py").write_text(source)
    config = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                  is_private=True, enable_gpu=False, enable_internet=False, docker_image=image, kernel_sources=deps,
                  dataset_sources=wheels, competition_sources=[])
    (args.out/"kernel-metadata.json").write_text(json.dumps(config,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory","predict","grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    params = parser.parse_args()
    if params.stage == "grade" and (not params.seal or len(params.seal) != 64):
        parser.error("Pin the complete independent blind prediction seal")
    build(params)
