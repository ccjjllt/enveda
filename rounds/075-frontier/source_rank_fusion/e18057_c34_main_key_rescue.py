"""Freeze the effect of C34's global main-key veto on new E18057 candidates."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import production_v80_c34_depth_cpu_parity as parity
from production_v80_c34_depth import archived_literal
from production_npx import replace_once
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
SLUG = "enveda-075-e18057-c34-main-key-rescue"
STEM = "e18057_c34_main_key_rescue"
CASES = 57
ARMS = ("new_nonmain", "new_all", "new_main")
MAX_NEW = 5
SHALLOW_LIMIT = 25
ARCHIVE = "jiyujia/enveda-075-0511-e18057-confirmation/1"
LABELS = "jiyujia/enveda-075-e180-nonprotonated-select/2"
POLICY = (
    "Reuse frozen E18057 C34 logits, native measured +/-10 ppm, C34 fingerprint passes, prior, "
    "and original stable score order. The stock 25 are computed with the original all-main key exclusion. "
    "Afterward, all three reserve arms exclude identities observed in the same sealed historical "
    "stock and intermediate lists. Compare fresh nonmain keys, fresh keys without a global veto, "
    "and fresh previously vetoed main keys in the same pass. In each arm, preserve the original first "
    "20 slots and insert at most five new official identities. No label participates in nomination."
)


def cases(cache):
    import numpy as np

    path = bind(unique_input(CACHE_SEAL, CACHE), cache["seal_sha256"])
    seal = json.loads(path.read_bytes())
    if seal != cache["seal"] or seal["status"] != "sealed" or seal["vector_dtype"] != "float32":
        raise ValueError("Unexpected native frozen C34 query vector provenance")
    with np.load(bind(path.with_name(CACHE_ARRAY), seal["logits_sha256"]), allow_pickle=False) as inputs:
        ids, logits, targets, bits = (inputs[k] for k in ("molecule_id", "logits", "target_mass", "selected_raw_bits"))
    if (len(ids) != CASES or len(set(ids)) != CASES or any(not isinstance(m, str) or not m for m in ids)
            or logits.shape != (CASES, N_BITS) or logits.dtype != np.float32 or not np.isfinite(logits).all()
            or targets.shape != (CASES,) or not np.isfinite(targets).all() or (targets <= 0).any()
            or bits.shape != (N_BITS,) or not np.issubdtype(bits.dtype, np.integer)
            or len(np.unique(bits)) != N_BITS or (bits < 0).any()):
        raise ValueError("Query cache is incomplete or changed")
    return [(m, float(t), z) for m, t, z in zip(ids.tolist(), targets, logits, strict=True)], bits


def archive(pins, roster):
    from collections import defaultdict

    seal_path = bind(unique_input("e180_confirm_seal.json", ARCHIVE), pins["archive_seal"])
    seal = json.loads(seal_path.read_bytes())
    if (seal["status"] != "sealed" or seal["molecules"] != CASES
            or seal["blind_manifest_sha256"] != pins["query_manifest"]
            or seal["files"]["koushik_stock.csv"] != pins["archive_files"]["koushik_stock.csv"]):
        raise ValueError("Historical pipeline does not bind the independent cache")
    slates = {}
    for name, pin in pins["archive_files"].items():
        path = bind(seal_path.parent / name, pin)
        if name.endswith(".csv"):
            value = rankings(path.read_bytes())
        else:
            blob = json.loads(path.read_bytes())
            if name == "pc_lists.json":
                raw = blob
                value = {m: d["pc"] for m, d in raw.items()}
            else:
                stages = blob
                value = {m: d["pc"] for m, d in stages["pubchem"].items()}
        if value.keys() != roster:
            raise ValueError("Historical slates do not use the same query roster: " + name)
        slates[name] = value
    known = defaultdict(set)
    for lists in slates.values():
        for mid, entries in lists.items():
            known[mid].update(entries)
    for field in ("engine2", "prefusion"):
        for mid, entries in stages[field].items():
            if mid not in roster:
                raise ValueError("A captured candidate stage left the frozen roster")
            known[mid].update(entries.get("smiles", []) if field == "engine2" else entries)
    return slates["koushik_stock.csv"], known, raw


def select_reserves(states, lookup, ranked, pool, existing, identify):
    """Apply source membership only after the exact native score ordering."""
    arms = {key: [] for key in ARMS}
    seen_keys = set()
    seen_identities = {key: set() for key in ARMS}
    for j in ranked:
        key = lookup(j)
        if key is None or key in seen_keys:
            continue
        seen_keys.add(key)
        source = "new_main" if key in pool else "new_nonmain"
        if len(arms[source]) >= SHALLOW_LIMIT and len(arms["new_all"]) >= SHALLOW_LIMIT:
            continue
        record = states(j, key)
        identity = identify(record["smiles"])
        if identity is None or identity in existing:
            continue
        for arm in (source, "new_all"):
            if len(arms[arm]) < SHALLOW_LIMIT and identity not in seen_identities[arm]:
                seen_identities[arm].add(identity)
                arms[arm].append({**record, "static_main": source == "new_main"})
        if all(len(rows) == SHALLOW_LIMIT for rows in arms.values()):
            break
    return arms


def overlay(stock, reserve, count):
    additions = [r["smiles"] for r in reserve[:count]]
    return stock[:20] + additions + stock[20:25 - len(additions)]


def predict(out, cache, pins, snippet, env):
    import os
    from time import monotonic
    from types import ModuleType
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Require competition RDKit identity")
    RDLogger.DisableLog("rdApp.*")
    start = monotonic()
    queries, bits = cases(cache)
    roster = {r[0] for r in queries}
    stock, known, raw = archive(pins, roster)
    worker, priors, rows = inputs_for_worker(cache, bits)
    os.environ.update(env, CASMI_POP_DIR=str(priors))
    module = ModuleType("c34_main_key_rescue")
    module.select_reserves = select_reserves
    exec(snippet, module.__dict__)
    module.init_worker(*worker)
    identify = identity_function()
    module._W["known_by_query"] = {m: {k for s in pool if (k := identify(s)) is not None}
                                   for m, pool in known.items()}
    module._W["identify"] = identify
    output = {}
    for mid, mass, logits in queries:
        if raw[mid]["target"] != mass:
            raise ValueError(f"Historical C34 mass differs for {mid}")
        _, original, _, _, diagnostics = module.probe_one((mid, mass, logits))
        reserved = diagnostics.pop("reserves", {arm: [] for arm in ARMS})
        common = min(MAX_NEW, len(reserved["new_nonmain"]), len(reserved["new_main"]))
        keys = [identify(s) for s in stock[mid]]
        if None in keys or len(set(keys)) != len(keys):
            raise ValueError("Original pipeline contains unresolved or duplicate official identities")
        slates = {arm: overlay(stock[mid], reserved[arm], MAX_NEW) for arm in ARMS}
        matched = {arm: overlay(stock[mid], reserved[arm], common) for arm in ("new_nonmain", "new_main")}
        protected = min(20, len(stock[mid]))
        for slate in list(slates.values()) + list(matched.values()):
            official = [identify(s) for s in slate]
            if (len(slate) > 25 or slate[:protected] != stock[mid][:protected]
                    or None in official or len(set(official)) != len(official)):
                raise ValueError("Reserve branch changed protected slots or created alias duplicates")
        output[mid] = dict(stock=stock[mid], native_cpu=original, native_gpu=raw[mid]["pc"],
                           native_gpu_parity=original == raw[mid]["pc"], candidates=reserved, slates=slates,
                           matched=matched, matched_slots=common, n_window=diagnostics["n_window"],
                           n_pass2=diagnostics["n_pass2"])
        if len(output) % 5 == 0 or len(output) == CASES:
            print(f"Replayed {len(output)} of {CASES} anonymous candidates", flush=True)
    pin = dump(out / (STEM + "_predictions.json"), output)
    report = dict(status="sealed", cases=CASES, no_labels=True, competition_submission=False,
                  candidate_limit=SHALLOW_LIMIT, insert_limit=MAX_NEW, policy=POLICY, inputs=pins,
                  cpu_logits_sha256=cache["seal"]["logits_sha256"], predictions_sha256=pin,
                  cpu_literal_parity=sum(r["native_gpu_parity"] for r in output.values()),
                  store_rows=rows, elapsed_seconds=monotonic() - start)
    dump(out / (STEM + "_seal.json"), report)
    print(json.dumps(dict(cases=CASES, literal_parity=report["cpu_literal_parity"], candidates={
        arm: sum(len(r["candidates"][arm]) for r in output.values()) for arm in ARMS})), flush=True)


def grade(out, pins, ref, seal_pin):
    import csv
    import pyarrow.parquet as pq

    path = bind(unique_input(STEM + "_seal.json", ref), seal_pin)
    seal = json.loads(path.read_bytes())
    if (seal["status"] != "sealed" or seal["cases"] != CASES or seal["inputs"] != pins
            or seal["policy"] != POLICY or seal["no_labels"] is not True or seal["competition_submission"] is not False
            or seal["candidate_limit"] != SHALLOW_LIMIT or seal["insert_limit"] != MAX_NEW):
        raise ValueError("Unexpected blind candidate seal")
    records = json.loads(bind(path.with_name(STEM + "_predictions.json"), seal["predictions_sha256"]).read_bytes())
    if len(records) != CASES:
        raise ValueError("Blind prediction roster changed")
    stock, known, archived = archive(pins, records.keys())
    pool = bind(unique_input("pool_meta.parquet", ASSET, "casmi26-v2-pool"), POOL_SHA)
    pool_keys = set(pq.read_table(pool, columns=["key"]).column("key").to_pylist())
    labels = pq.read_table(bind(unique_input("labels.parquet", LABELS), pins["labels"]),
                          columns=["molecule_id", "truth_smiles", "truth_key", "heavy", "generic_murcko",
                                   "primary_adduct"]).to_pylist()
    if len(labels) != CASES or {r["molecule_id"] for r in labels} != records.keys():
        raise ValueError("The independent labels use another cohort")
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label["molecule_id"]
        rec = records[mid]
        truth = identify(label["truth_smiles"])
        if truth != (label["truth_key"], tuple(tuple(p) for p in json.loads(label["heavy"]))):
            raise ValueError("Independent truth uses wrong normalization")
        if (rec["stock"] != stock[mid] or rec["native_gpu"] != archived[mid]["pc"]
                or rec["native_gpu_parity"] != (rec["native_gpu"] == rec["native_cpu"])):
            raise ValueError("Original C34 or stock candidate order differs")
        initial = {identify(s) for s in known[mid]}
        def rank(slate):
            return next((i for i, s in enumerate(slate, 1) if identify(s) == truth), 0)
        row = dict(molecule_id=mid, scaffold=label["generic_murcko"], adduct=label["primary_adduct"],
                   stock_rank=rank(rec["stock"]), native_cpu_rank=rank(rec["native_cpu"]),
                   native_gpu_rank=rank(rec["native_gpu"]), gpu_cpu_literal_parity=rec["native_gpu_parity"],
                   matched_slots=rec["matched_slots"])
        if rec["matched_slots"] != min(MAX_NEW, len(rec["candidates"]["new_main"]), len(rec["candidates"]["new_nonmain"])):
            raise ValueError(f"Matched arm budget differs for {mid}")
        for arm in ARMS:
            values = rec["candidates"][arm]
            keys = [identify(v["smiles"]) for v in values]
            if (len(values) > SHALLOW_LIMIT or None in keys or len(set(keys)) != len(keys)
                    or set(keys) & initial or any(v["static_main"] != (v["key"] in pool_keys) for v in values)
                    or arm != "new_all" and any(v["static_main"] != (arm == "new_main") for v in values)
                    or rec["slates"][arm] != overlay(stock[mid], values, MAX_NEW)):
                raise ValueError(f"Reserve list violated source or identity budget for {mid}/{arm}")
            row[arm + "_shortlist_rank"] = rank([v["smiles"] for v in values])
            row[arm + "_nomination_top5_rank"] = row[arm + "_shortlist_rank"] if 0 < row[arm + "_shortlist_rank"] <= MAX_NEW else 0
            row[arm + "_tail_rank"] = rank(rec["slates"][arm])
            if arm != "new_all":
                if rec["matched"][arm] != overlay(stock[mid], values, rec["matched_slots"]):
                    raise ValueError(f"Paired insertion is outside the same budget for {mid}/{arm}")
                row[arm + "_matched_rank"] = rank(rec["matched"][arm])
        rows.append(row)
    table = out / (STEM + "_rows.csv")
    with table.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    groups = dict(all=rows, stock_miss=[r for r in rows if not r["stock_rank"]],
                  matched=[r for r in rows if r["matched_slots"]],
                  literal_parity=[r for r in rows if r["gpu_cpu_literal_parity"]])
    def summary(group, field):
        return dict(hits=sum(bool(r[field]) for r in group),
                    mrr25=sum(1 / r[field] for r in group if r[field]) / len(group) if group else None,
                    recovered=sum(bool(r[field]) and not r["stock_rank"] for r in group),
                    lost=sum(not r[field] and bool(r["stock_rank"]) for r in group))
    report = dict(status="scored", cases=len(rows), prediction_ref=ref, prediction_seal_sha256=seal_pin,
                  rows_sha256=digest(table), native_gpu_parity=seal["cpu_literal_parity"],
                  groups={group: dict(cases=len(part), metrics={k: summary(part, k) for k in rows[0] if k.endswith("_rank")})
                          for group, part in groups.items()}, policy=POLICY)
    dump(out / (STEM + "_result.json"), report)
    print(json.dumps(report["groups"]["stock_miss"]), flush=True)


def build(out, ref=None, seal_pin=None):
    p = parity
    cache = json.loads((REFS / "075-e18057-c34-query-cache-2026-11-28.json").read_bytes())
    prior = json.loads((REFS / "075-e18057-real-stage-replay-2026-11-28.json").read_bytes())
    original = json.loads((REFS / "075-0511-e18057-confirmation-2026-11-28.json").read_bytes())
    if (cache["status"] != "SEALED" or cache["cache"] != p.CACHE or prior["status"] != "SCORED"
            or original["status"] != "SCORED" or original["selection"] != LABELS
            or original["gpu"]["ref"] != ARCHIVE or cache["seal"]["source"]["archive"] != ARCHIVE):
        raise ValueError("Need the original historical candidate and query records")
    candidates = prior["result"]["blind"]["source_files"]
    archived = {k: v for k, v in candidates.items() if k.endswith(".csv") or k in (
        "pc_lists.json", "e004_candidate_inputs.json")}
    pins = dict(archive=ARCHIVE, archive_seal=original["gpu"]["seal_sha256"], archive_files=archived,
                query_manifest=original["blind_manifest_sha256"], labels=original["labels_sha256"])
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    datasets = [p.ASSET, p.WHEEL]
    kernel_sources = [ARCHIVE]
    if ref or seal_pin:
        if not re.fullmatch(rf"jiyujia/{SLUG}/[1-9]\d*", ref or "") or not re.fullmatch("[a-f0-9]{64}", seal_pin or ""):
            raise ValueError("Need the exact frozen prediction ref and seal")
        slug = SLUG + "-score"
        runtime = [getsource(f) for f in (archive, overlay, grade)] + [
            f"grade(Path('/kaggle/working'), {pins!r}, {ref!r}, {seal_pin!r})"]
        kernel_sources += [ref, LABELS]
    else:
        slug = SLUG
        source_raw, meta_raw = ((p.BASE / n).read_bytes() for n in ("experiment.ipynb", "kernel-metadata.json"))
        if sha256(source_raw).hexdigest() != p.V4_SOURCE_SHA or sha256(meta_raw).hexdigest() != p.V4_META_SHA:
            raise ValueError("The original authored C34 source changed")
        cell = "".join(json.loads(source_raw)["cells"][p.ARCHIVE_CELL]["source"])
        inner = base64.b64decode(archived_literal(cell, "FROZEN_B64")[1], validate=True)
        if sha256(inner).hexdigest() != archived_literal(cell, "FROZEN_SHA256")[1]:
            raise ValueError("The original inner notebook changed")
        cells = json.loads(inner)["cells"]
        block = "".join(cells[p.C34_CELL]["source"])
        core = archived_literal(block, "CORE")[1]
        scoring = archived_literal(block, "V17_PATCH")[1]
        where = "    return mid, out, out_s, out_k, diag\n"
        extension = """    def rescue_record(j, k):
        return dict(smiles=smis[idx[j]], key=k, native_score=float(sc[j]), raw_fz=float(fz[j]))
    diag['reserves'] = select_reserves(rescue_record, key, order, _W['pool_keys'],
                                      _W['known_by_query'][mid], _W['identify'])
"""
        snippet = core + replace_once(scoring, where, extension + where)
        compile(snippet, slug + "-selector", "exec")
        env = p.original_environment("".join(cells[26]["source"]))
        runtime = [getsource(f) for f in (cases, p.inputs_for_worker, archive, select_reserves, overlay, predict)]
        runtime += [f"predict(Path('/kaggle/working'), { {k: cache[k] for k in ('seal', 'seal_sha256')}!r}, "
                    f"{pins!r}, {snippet!r}, {env!r})"]
        datasets.append(p.POPULARITY)
        kernel_sources.append(p.CACHE)
    constants = dict(**{k: globals()[k] for k in ("STEM", "CASES", "ARMS", "MAX_NEW", "SHALLOW_LIMIT", "ARCHIVE", "LABELS", "POLICY")},
                     **{k: getattr(p, k) for k in ("N_BITS", "ASSET", "POPULARITY", "POOL_SHA", "PRIOR_HELPER_SHA",
                                                   "CACHE", "CACHE_SEAL", "CACHE_ARRAY")})
    entry = "\n\n".join((
        "from collections import Counter\nfrom functools import lru_cache\nimport csv,json,os,sys,subprocess\n"
        "from io import StringIO\nfrom hashlib import file_digest,sha256\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nfor name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):\n"
        "    os.environ[name]='1'",
        common["METRIC_BOOTSTRAP"],
        "\n".join(f"{k} = {v!r}" for k, v in constants.items()),
        *(getsource(f) for f in (p.digest, p.unique_input, p.bind)),
        functions(HERE / "npx_head_protection.py", ("dump", "rankings")),
        functions(HERE.parent / "virtual_np/c39_request_cache.py", ("identity_function",)), *runtime,
    )) + "\n"
    compile(entry, slug, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(entry)
    meta = dict(id=f"jiyujia/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=datasets, kernel_sources=kernel_sources, docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(ref=meta["id"], runtime_sha256=sha256(entry.encode()).hexdigest(), mounts=kernel_sources,
                datasets=datasets, cases=CASES)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--ref")
    cli.add_argument("--seal-pin")
    print(json.dumps(build(**vars(cli.parse_args()))))
