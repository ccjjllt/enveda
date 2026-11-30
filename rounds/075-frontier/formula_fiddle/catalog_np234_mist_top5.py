"""Rank the frozen NP234 secondary formulas without revising the first-formula MIST results."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_mist_rank import install_mist_runtime, load_encoder
from catalog_mist_soft_rank import rank_bits, variant_bits
from catalog_np234_mist import (BLIND, CASES, COLS, LABELS, OBSERVED_CASES, POOL, QUERY_DATA_PIN,
                               QUERY_PIN, SCANS, SLUG as BASE, open_pool, read_scans)
from catalog_prior_whuf import OWNER, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-np234-catalog-mist-top5"
ARMS = ("first_mist", "multi_mist", "multi_shifted", "multi_catalog")
PREFIX = 5
FORMULA_PENALTY = 4


def open_first(pin, pool_pin, pool_sha):
    path = mounted(BASE, "np234_catalog_mist_seal.json")
    seal = checked(path, pin)
    if (seal["status"] != "sealed" or seal["query_sha256"] != QUERY_DATA_PIN or seal["query_seal_sha256"] != QUERY_PIN
            or seal["pool_seal_sha256"] != pool_pin or seal["pool_sha256"] != pool_sha or seal["cases"] != CASES
            or seal["scans"] != SCANS or seal["recorded_single_ev_cases"] != OBSERVED_CASES):
        raise ValueError("First-formula MIST and candidate archive do not share the same NP234 source")
    return seal, checked(path.with_name("np234_catalog_mist_predictions.json"), seal["prediction_sha256"])


def official_key(record):
    key, atoms = record
    return key, tuple(tuple(pair) for pair in atoms)


def candidate_ids(formulas, structures):
    keys, branches, seen = [], [], set()
    for formula in formulas:
        indices = {}
        for pos, row in enumerate(structures[formula]):
            key = official_key(row["identity"])
            if key not in seen:
                seen.add(key)
                indices[pos] = len(keys)
                keys.append(key)
        branches.append(indices)
    if branches and len(branches[0]) != len(structures[formulas[0]]):
        raise ValueError("Frozen first-formula list has a repeated official identity")
    return keys, branches


def merge_orders(orders):
    if not orders:
        return []
    prefix = orders[0][:PREFIX]
    queued = []
    for formula_index, order in enumerate(orders):
        for rank, candidate in enumerate(order, 1):
            if formula_index or rank > len(prefix):
                queued.append((rank + FORMULA_PENALTY * formula_index, formula_index, rank, candidate))
    return prefix + [item[-1] for item in sorted(queued)]


def predict(tmp, out, pool_pin, first_pin):
    import numpy as np
    from mist_features import fingerprint

    pool_seal, pool = open_pool(pool_pin)
    first_seal, first = open_first(first_pin, pool_pin, pool_seal["prediction_sha256"])
    scans = read_scans()
    if any(ids.keys() != scans.keys() for ids in (pool["queries"], first["selections"], first["ranks"])):
        raise ValueError("Frozen scan, first rank and multi-formula query IDs disagree")
    staged, model, encoder = load_encoder(tmp)
    if model != first_seal["model_sha256"] or digest(staged) != first_seal["model_runtime_sha256"]:
        raise ValueError("Secondary formulas require the exact sealed first-formula checkpoint and runtime")
    scratch = tmp / "subformulas"
    scratch.mkdir()
    ranks, variant_cache = {}, {}
    counts = dict(union_candidates=0, first_candidates=0, secondary_formulas=0, measured_fingerprints=0,
                  shifted_fingerprints=0, measured_unavailable=0, shifted_unavailable=0)
    for index, (q, rows) in enumerate(sorted(scans.items()), 1):
        selection = first["selections"][q]
        row, = [r for r in rows if r["spectrum_id"] == selection["spectrum_id"]]
        actual_ev = row["collision_energy_ev"][0] if row["has_recorded_single_ev"] else None
        if (selection["recorded_single_ev"] != actual_ev or selection["precursor_mz"] != row["precursor_mz"]
                or selection["instrument"] != row["instrument_type"] or selection["adduct"] != row["adduct"]):
            raise ValueError("Selected spectrum metadata differs from the blind source")
        formulas = pool["queries"][q]["catalog"][:5]
        keys, branches = candidate_ids(formulas, pool["formula_structures"])
        first_rank = first["ranks"][q]["mist"]
        if sorted(first_rank) != list(range(len(branches[0]) if branches else 0)):
            raise ValueError("The first branch differs from the sealed binary MIST candidates")
        orders = {arm: [first_rank] if branches else [] for arm in ARMS[1:]}
        peaks = list(zip(row["ms2_mzs"], row["ms2_normalized_intensities"], strict=True))
        counts["union_candidates"] += len(keys)
        counts["first_candidates"] += len(first_rank)
        for position, (formula, members) in enumerate(zip(formulas[1:], branches[1:], strict=True), 2):
            orders["multi_catalog"].append(list(members.values()))
            if not members:
                for arm in ("multi_mist", "multi_shifted"):
                    orders[arm].append([])
                continue
            if formula not in variant_cache:
                variant_cache[formula] = variant_bits(pool["formula_structures"][formula])
            counts["secondary_formulas"] += 1
            for delta, arm, kind in ((0., "multi_mist", "measured"), (.035, "multi_shifted", "shifted")):
                scan = dict(query_id=f"{row['spectrum_id']}_f{position}_{kind}", instrument="unknown", ion_type=row["adduct"],
                            peaks=[[mz + delta, intensity] for mz, intensity in peaks], precursor_mz=row["precursor_mz"])
                probability, _ = fingerprint(scan, formula, encoder, scratch)
                if probability is None:
                    counts[kind + "_unavailable"] += 1
                    orders[arm].append(list(members.values()))
                    continue
                if probability.shape != (4096,) or not np.isfinite(probability).all() or not 0 <= probability.min() <= probability.max() <= 1:
                    raise ValueError("Secondary formula returned an invalid MIST vector")
                counts[kind + "_fingerprints"] += 1
                order = rank_bits(variant_cache[formula], (probability >= .187).astype(np.int32))
                orders[arm].append([members[p] for p in order if p in members])
        ranks[q] = dict(first_mist=first_rank, **{arm: merge_orders(groups) for arm, groups in orders.items()})
        if any(sorted(ranks[q][a]) != list(range(len(keys))) or ranks[q][a][:len(first_rank[:PREFIX])] != first_rank[:PREFIX]
               for a in ARMS[1:]):
            raise ValueError("Multi-formula ordering changed the complete membership or first-formula anchors")
        if index % 25 == 0:
            print(f"Scored secondary formulas for {index}/{CASES} anonymous query IDs", flush=True)
    pin = emit(out / "np234_mist_top5_predictions.json", dict(ranks=ranks, selections=first["selections"]))
    emit(out / "np234_mist_top5_seal.json", dict(status="sealed", cases=len(ranks), scans=SCANS,
         recorded_single_ev_cases=OBSERVED_CASES, query_seal_sha256=QUERY_PIN, query_sha256=QUERY_DATA_PIN,
         pool_seal_sha256=pool_pin, first_rank_seal_sha256=first_pin, pool_sha256=pool_seal["prediction_sha256"],
         prediction_sha256=pin, model_sha256=model, model_runtime_sha256=first_seal["model_runtime_sha256"],
         accounting=counts, protected_first_formula_positions=PREFIX, formula_rank_penalty=FORMULA_PENALTY,
         protocol="Reuse the frozen first formula binary MIST ranks and selected real spectrum. Score every additional nonempty formula branch with the same binary model, deduplicate by official identity with formula-priority ownership, hold first five ranks, and merge remaining ranks with within-formula rank plus four per earlier formula. Controls change only the secondary spectrum peaks by +.035 Da or use original secondary catalog order."))


def summarize(rows):
    def rr(rank):
        return 1 / rank if 0 < rank <= 25 else 0.

    base = sum(rr(r["first_mist"]) for r in rows) / len(rows)
    arms = {}
    for arm in ARMS:
        ranks = [r[arm] for r in rows]
        mrr = sum(rr(rank) for rank in ranks) / len(rows)
        arms[arm] = dict(top1=ranks.count(1), top5=sum(0 < rank <= 5 for rank in ranks),
                         top25=sum(0 < rank <= 25 for rank in ranks), mrr25=mrr, delta_mrr25_vs_first=mrr-base,
                         gained_top25=[r["molecule_id"] for r in rows if 0 < r[arm] <= 25 and not 0 < r["first_mist"] <= 25],
                         lost_top25=[r["molecule_id"] for r in rows if not 0 < r[arm] <= 25 and 0 < r["first_mist"] <= 25],
                         new_formula_top25=[r["molecule_id"] for r in rows if 0 < r[arm] <= 25 and not r["truth_in_first_pool"]])
    return dict(cases=len(rows), covered_first=sum(r["truth_in_first_pool"] for r in rows),
                covered_union=sum(r["truth_in_union_pool"] for r in rows),
                secondary_supply=[r["molecule_id"] for r in rows if r["truth_in_union_pool"] and not r["truth_in_first_pool"]], arms=arms)


def grade(out, pool_pin, first_pin, rank_pin, label_pin):
    import csv
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    pool_seal, pool = open_pool(pool_pin)
    _, first = open_first(first_pin, pool_pin, pool_seal["prediction_sha256"])
    p = mounted(SLUG, "np234_mist_top5_seal.json")
    seal = checked(p, rank_pin)
    pred = checked(p.with_name("np234_mist_top5_predictions.json"), seal["prediction_sha256"])
    p = mounted(LABELS, "np234_transfer_label_seal.json")
    source = checked(p, label_pin)
    labels = checked(p.with_name("np234_transfer_labels.json"), source["labels_sha256"])
    if (seal["status"] != "sealed" or seal["pool_seal_sha256"] != pool_pin or seal["first_rank_seal_sha256"] != first_pin
            or seal["pool_sha256"] != pool_seal["prediction_sha256"] or source["status"] != "sealed"
            or source["blind_seal_sha256"] != QUERY_PIN or source["queries_sha256"] != QUERY_DATA_PIN
            or len(labels) != CASES or any(a.keys() != labels.keys() for a in (pred["ranks"], pred["selections"], pool["queries"]))
            or pred["selections"] != first["selections"] or seal["query_sha256"] != QUERY_DATA_PIN):
        raise ValueError("Independent score dependencies do not match the planned NP234 extension")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    rows = []
    for q, label in sorted(labels.items()):
        truth = identify(label["smiles"])
        if truth != official_key(label["official_identity"]):
            raise ValueError("Truth identity differs from the independent label replay")
        formulas = pool["queries"][q]["catalog"][:5]
        keys, branches = candidate_ids(formulas, pool["formula_structures"])
        match = keys.index(truth) if truth in keys else None
        selection = pred["selections"][q]
        rank = pred["ranks"][q]
        first_rank = first["ranks"][q]["mist"]
        if rank["first_mist"] != first_rank:
            raise ValueError("The paired control did not reproduce the archived binary MIST order")
        row = dict(molecule_id=q, spectrum_id=selection["spectrum_id"], recorded_single_ev=selection["recorded_single_ev"],
                   first_candidates=len(first_rank), union_candidates=len(keys), truth_in_first_pool=match in first_rank,
                   truth_in_union_pool=match is not None, truth_formula_index=next((i for i, m in enumerate(branches, 1) if match in m.values()), 0))
        for arm, order in rank.items():
            if arm != "first_mist" and (sorted(order) != list(range(len(keys))) or order[:len(first_rank[:PREFIX])] != first_rank[:PREFIX]):
                raise ValueError("Multi-formula grade received a changed candidate membership or anchor")
            row[arm] = order.index(match) + 1 if match in order else 0
        rows.append(row)
    observed = [row for row in rows if row["recorded_single_ev"] is not None]
    if len(observed) != OBSERVED_CASES or sum(r["truth_in_first_pool"] for r in rows) != EXPECTED_FIRST or sum(r["truth_in_union_pool"] for r in rows) != EXPECTED_UNION:
        raise ValueError("Independent top-five structure coverage or the measured-eV subgroup did not reproduce")
    table = out / "np234_mist_top5_rows.csv"
    with table.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    emit(out / "np234_mist_top5_result.json", dict(status="scored", cases=len(rows), pool_seal_sha256=pool_pin,
         first_rank_seal_sha256=first_pin, rank_seal_sha256=rank_pin, label_seal_sha256=label_pin,
         per_query_sha256=digest(table), metrics=dict(all=summarize(rows), recorded_single_ev=summarize(observed)),
         scope="NP234 natural-product development spectra with WHUF identity and scaffold exclusions. Candidate construction was blind. Exact published training exposure of the legacy checkpoint has not been resolved."))


def build(args):
    import sys

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    refs = ROOT / "data/references"
    pool = json.loads((refs / "075-np234-catalog-transfer-pool-2026-11-28.json").read_bytes())
    first = json.loads((refs / "075-np234-catalog-mist-2026-11-28.json").read_bytes())
    freeze = json.loads((refs / "075-np234-transfer-freeze-2026-11-28.json").read_bytes())
    if (first["prediction_status"] != "COMPLETE" or pool["prediction_status"] != "COMPLETE"
            or freeze["blind_seal_sha256"] != QUERY_PIN or first["seal"]["pool_seal_sha256"] != pool["seal_sha256"]):
        raise ValueError("Use the completed NP234 pool and first binary ranking")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    setup = run_path(str(HERE.parent / "marlin/build.py"))
    target = SLUG
    deps = [pool["prediction"], first["prediction"]]
    files = {}
    names = ("SLUG", "BLIND", "LABELS", "POOL", "BASE", "QUERY_PIN", "QUERY_DATA_PIN", "CASES", "SCANS",
             "OBSERVED_CASES", "ARMS", "COLS", "PREFIX", "FORMULA_PENALTY")
    defs = "\n".join(f"{k}={globals()[k]!r}" for k in names)
    methods = (open_pool, open_first, official_key, candidate_ids)
    shared = ("import json\nfrom hashlib import sha256\nfrom pathlib import Path\n" + defs + "\n"
              + functions(HERE / "catalog_prior.py", ["checked", "mounted", "digest", "emit"]) + "\n"
              + "\n".join(map(getsource, methods)) + "\n")
    pool_pin, first_pin = pool["seal_sha256"], first["seal_sha256"]
    if args.stage == "predict":
        deps.extend([freeze["blind"], setup["STAGE"], setup["PREP"] + "/3"])
        image, wheels = setup["IMAGE"], ["kvswim/frigidckpts-casmi26/1"]
        subset = run_path(str(HERE.parent / "pure_isolates/build_positive.py"))["code_subset"]
        files["marlin_runtime.py"] = subset(HERE.parent / "marlin/pilot.py",
                {"STAGE", "VERSION", "MIST_SHA", "locate", "verify", "digest", "runtime"})
        fingerprint = functions(HERE.parent / "whuf_pilot/run_t4.py", ["fingerprint"])
        substitutions = (("if scan['instrument']!='qTof' or utils.instrument_to_type['Q-ToF (LCMS)']!='qtof':",
                          "if scan['instrument']!='unknown':"), ("instrument='Q-ToF (LCMS)'", "instrument='unknown'"),
                         ("return fp,dict(", "return probability.reshape(-1),dict("))
        for old, new in substitutions:
            if fingerprint.count(old) != 1:
                raise ValueError("Original MIST fingerprint entrypoint changed")
            fingerprint = fingerprint.replace(old, new)
        files["mist_features.py"] = ("from math import prod\nimport json,re\nimport numpy as np\n" + fingerprint).encode()
        body = "\n".join(map(getsource, (load_encoder, rank_bits, variant_bits, read_scans, merge_orders, predict)))
        files["predict.py"] = (shared + body + f"\npredict(Path(__file__).parent,Path('/kaggle/working'),{pool_pin!r},{first_pin!r})\n").encode()
        run = getsource(install_mist_runtime) + "\ninstall_mist_runtime(inputs,tmp,'predict.py')\n"
    else:
        if not args.rank or len(args.rank) != 64 or freeze["labels_status"] != "COMPLETE":
            raise ValueError("Use the sealed multi-formula rank and independent labels")
        target += "-score"
        deps.extend([f"{OWNER}/{SLUG}/{args.version}", freeze["labels"]])
        image, wheels = common["IMAGE"], [common["WHEEL"]]
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        metrics = pool["result"]["metrics"]
        expected = f"EXPECTED_FIRST={metrics['top1']['structure_hits']!r}\nEXPECTED_UNION={metrics['top5']['structure_hits']!r}\n"
        files["grade.py"] = (shared + expected + getsource(summarize) + "\n" + getsource(grade)).encode()
        run = (common["METRIC_BOOTSTRAP"] + "\nfrom grade import grade\n"
               + f"grade(out,{pool_pin!r},{first_pin!r},{args.rank!r},{freeze['labels_seal_sha256']!r})\n")
    packs = {k: common["pack"](data) for k, data in files.items()}
    source = f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='np234-mist-top5-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packs!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(data)
    sys.path.insert(0,directory)
{indent(run, '    ')}"""
    compile(source, target, "exec")
    for name, blob in files.items():
        compile(blob, name, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(source)
    meta = dict(id=f"{OWNER}/{target}", title=target, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=image, competition_sources=[],
                kernel_sources=deps, dataset_sources=wheels)
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank")
    parser.add_argument("--version", type=int, default=1)
    build(parser.parse_args())
