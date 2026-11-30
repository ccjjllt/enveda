"""Compare two equal-budget LOTS shortlists on one sealed physical interval."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import los_full_fingerprint_rerank as fp
from los_capture_witness_score import target_archive
from los_formula_reachability import RESULT as REACH_RESULT, ROWS as REACH_ROWS
from los_full_formula_resolution import BUFFER_BYTES, HEADER, MAX_ROW_BYTES, SEAL as RESOLVER_SEAL, DigestReader
from los_parallel_weighted_morgan import HEAPS, HEAP_SEAL, valid_ref, valid_sha
from los_prefix_probe import CORPUS_SHA
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
ARMS = ("uniform", "top2_double")
PREDICTOR = "enveda-075-los-r0p0-formula-quota-compare"
RESULT = "los_formula_quota_result.json"
ROWS = "los_formula_quota_rows.csv"
POLICY = (
    "Use the same union of FIDDLE measured and C34 top-five formulas and the same at-most-1000 per-query literal budget. "
    "Visit formulas in increasing minimum proposal rank with measured FIDDLE first at equal rank. Uniform visits once per "
    "round; top2_double visits formulas appearing in either top two once again after every first visit. Empty queues cede "
    "their positions. Within a formula reuse the sealed Morgan order; both arms use the original C34 full fingerprint, "
    "native 10 ppm, official identity and protected head20/new5 code. No labeled source enters prediction."
)


def frozen_inputs(pins):
    from itertools import zip_longest

    ids, logits, bits, masses, proposals, cache = source_inputs(pins)
    union, preferred = {}, {}
    for q in ids:
        routes = proposals[q]["fiddle_top5"], proposals[q]["c34_mass_top5"]
        union[q] = list(dict.fromkeys(f for pair in zip_longest(*routes) for f in pair if f is not None))
        preferred[q] = set(routes[0][:2]) | set(routes[1][:2])
    return ids, logits, bits, masses, {q: dict.fromkeys(ARMS, union[q]) for q in ids}, dict(cache, quota_preferred=preferred)


def allocate(queues, formulas, doubled):
    from heapq import heappop, heappush

    priorities = [(0, 0, i, 0) for i, formula in enumerate(formulas) if queues.get(formula)]
    selected = []
    while priorities and len(selected) < BUDGET:
        _, _, i, position = heappop(priorities)
        formula = formulas[i]
        score, negative_ordinal, literal = queues[formula][position]
        selected.append((score, negative_ordinal, literal, formula))
        following = position + 1
        if following < len(queues[formula]):
            weight = 2 if formula in doubled else 1
            heappush(priorities, (following // weight, following % weight, i, following))
    return [dict(formula=f, smiles=s, source_ordinal=-ordinal, morgan_score=score)
            for score, ordinal, s, f in sorted(selected, reverse=True)]


def load_heaps(pins):
    path = mounted(pins["heap_ref"].split("/")[1], HEAP_SEAL)
    seal = checked(path, pins["heap"])
    source = seal["inputs"]
    expected = dict(candidate_ref=pins["resolver_ref"], candidate_sha256=pins["candidate_sha256"],
                    candidate_file=pins["candidate_file"])
    if (seal["status"] != "formula_heaps_sealed" or seal["cases"] != CASES or seal["budget"] != BUDGET
            or seal["interval"] != [1, None] or seal["source_rows"] != seal["range_rows"]
            or seal["source_rows"] != pins["candidate_rows"] or seal["source_rows"] != seal["clocks"]["stats"]["eligible_rows"]
            or any(source[k] != value for k, value in expected.items())
            or any(source[k] != pins[k] for k in ("cache_ref", "cache", "proposal_ref", "proposal", "c34"))):
        raise ValueError("The Morgan heaps do not bind to the complete strict physical interval")
    return seal, checked(path.with_name(HEAPS), seal["heaps_sha256"])


def prepare(out, pins):
    from collections import Counter
    import math

    ids, _, _, _, routes, cache = frozen_inputs(pins)
    preferred = cache["quota_preferred"]
    seal, heaps = load_heaps(pins)
    if set(ids) != heaps.keys() or seal["cache_array_sha256"] != cache["logits_sha256"]:
        raise ValueError("Wrong frozen query roster")
    slates, counts = {}, Counter()
    for q in ids:
        formulas = routes[q][ARMS[0]]
        queues = {f: heaps[q][f] for f in formulas if f in heaps[q]}
        for records in queues.values():
            if (len(records) > BUDGET or records != sorted(records, reverse=True)
                    or len({row[2] for row in records}) != len(records)
                    or any(not math.isfinite(score) or -ordinal < 1 or not literal for score, ordinal, literal in records)):
                raise ValueError("Invalid per-formula heap")
        arms = dict(zip(ARMS, (allocate(queues, formulas, set()), allocate(queues, formulas, preferred[q])), strict=True))
        if any(len(rows) != min(BUDGET, sum(map(len, queues.values()))) for rows in arms.values()):
            raise ValueError("The physical candidate budget is not equal")
        old, new = ({r["smiles"] for r in arms[name]} for name in ARMS)
        if len(old) != len(arms[ARMS[0]]) or len(new) != len(arms[ARMS[1]]) or len(old - new) != len(new - old):
            raise ValueError("The arms do not exchange the same number of candidate identities at the literal stage")
        counts.update(cases_with_two_formulas=int(len(queues) >= 2), changed_cases=int(old != new),
                      exchanges=len(new - old), literal_slots=len(old))
        slates[q] = arms
    shortlist = emit(out / SHORTLIST_FILES[1], slates)
    emit(out / SHORTLIST_FILES[0], dict(status="sealed", cases=len(ids), inputs=pins,
                                       cache_array_sha256=cache["logits_sha256"], shortlist_sha256=shortlist,
                                       coverage=dict(counts), policy=POLICY))


def load_shortlist(pins):
    if "rerank_ref" in pins:
        path = mounted(pins["rerank_ref"].split("/")[1], SHORTLIST_FILES[0])
    else:
        path = out / SHORTLIST_FILES[0]
    seal = json.loads(path.read_bytes())
    expected = {k: v for k, v in pins.items() if k not in ("rerank_ref", "rerank", "label_ref", "labels")}
    if seal["status"] != "sealed" or seal["inputs"] != expected or seal["cases"] != CASES or seal["policy"] != POLICY:
        raise ValueError("The prediction shortlist changed its physical source, policy or budget")
    return seal, checked(path.with_name(SHORTLIST_FILES[1]), seal["shortlist_sha256"])


def strict_alias_members(path, seal, aliases):
    import gzip
    import io

    known = {literal: q for q, literal in aliases.items()}
    seen = {}
    previous = rows = 0
    with path.open("rb", buffering=0) as raw:
        transport = DigestReader(raw)
        with io.BufferedReader(transport, BUFFER_BYTES) as wire, gzip.GzipFile(fileobj=wire, mode="rb") as expanded:
            payload = DigestReader(expanded)
            with io.BufferedReader(payload, BUFFER_BYTES) as stream:
                if stream.readline(MAX_ROW_BYTES) != HEADER:
                    raise ValueError("Wrong strict candidates header")
                while line := stream.readline(MAX_ROW_BYTES):
                    ordinal, formula, literal = line[:-1].split(b"\t", 2)
                    current = int(ordinal)
                    if not line.endswith(b"\n") or not previous < current:
                        raise ValueError("Non-increasing or malformed source row")
                    rows += 1
                    previous = current
                    if literal in known:
                        q = known[literal]
                        declared = formula.decode("ascii")
                        if seen.setdefault(q, declared) != declared:
                            raise ValueError("One published alias resolves to different formulas")
    if (rows != seal["output_rows"] or transport.size != seal["compressed_bytes"]
            or transport.digest.hexdigest() != seal["sha256"] or payload.digest.hexdigest() != seal["raw_tsv_sha256"]):
        raise ValueError("Strict candidate interval differs from the compressed and decoded digest")
    return seen


def compare(out, pins, witness):
    import csv
    from collections import Counter
    from time import monotonic

    import numpy as np
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    started = monotonic()
    grade(out, pins)
    base = json.loads((out / GRADE_FILE).read_bytes())
    shortlist_seal, shortlist = load_shortlist(pins)
    ids, _, _, masses, routes, cache = frozen_inputs(pins)
    centers = dict(zip(ids, masses, strict=True))
    _, heaps = load_heaps(pins)
    resolver_path = mounted(pins["resolver_ref"].split("/")[1], RESOLVER_SEAL)
    resolver = checked(resolver_path, pins["resolver"])
    if (resolver["status"] != "partition_resolved" or not resolver["output_complete"]
            or not resolver["physical_capture_verified"] or resolver["official_rdkit"] != "2026.03.3"
            or (resolver["input"]["shard_count"], resolver["input"]["shard_index"],
                resolver["partition_count"], resolver["partition_index"]) != (4, 0, 4, 0)
            or resolver["path"] != pins["candidate_file"] or resolver["sha256"] != pins["candidate_sha256"]
            or resolver["output_rows"] != pins["candidate_rows"]):
        raise ValueError("Expected the strict first contiguous partition of the physical formula shard")
    reach_path = mounted(witness["reach_ref"].split("/")[1], REACH_RESULT)
    target_path = mounted(witness["target_ref"].split("/")[1], "los_e180_targets_seal.json")
    _, published, proposal_pin = target_archive(target_path, witness["target"], reach_path, witness["reach"])
    if proposal_pin != pins["proposal"] or len(set(published.values())) != len(published):
        raise ValueError("Witness identities do not bind the same anonymous formula proposals")
    present = strict_alias_members(resolver_path.with_name(resolver["path"]), resolver, published)
    table = out / GRADE_ROWS
    with table.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    enrichment = []
    for row in rows:
        q = row["molecule_id"]
        extra = dict(witnessed=False, in_formula_union=False, in_top2_union=False, exact_alias_within_10ppm=False,
                     exact_alias_in_interval=False, exact_alias_heap_rank=0)
        if q in published:
            literal = published[q].decode("ascii")
            formula = neutral_formula(literal)
            exact_mass = CalcExactMolWt(Chem.MolFromSmiles(literal))
            if not formula or not np.isfinite(exact_mass) or q in present and present[q] != formula:
                raise ValueError("Resolved witness no longer matches its verified neutral formula")
            in_union = formula in routes[q][ARMS[0]]
            heap_rank = next((i for i, item in enumerate(heaps[q].get(formula, ()), 1) if item[2] == literal), 0)
            if heap_rank and q not in present:
                raise ValueError("A known literal entered the heap from outside the verified strict interval")
            extra.update(witnessed=True, in_formula_union=in_union, in_top2_union=formula in cache["quota_preferred"][q],
                         exact_alias_within_10ppm=within_native(exact_mass, float(centers[q])),
                         exact_alias_in_interval=q in present, exact_alias_heap_rank=heap_rank)
            for arm in ARMS:
                extra[f"{arm}_exact_alias_selected"] = any(r["smiles"] == literal for r in shortlist[q][arm])
            if any(extra[f"{arm}_exact_alias_selected"] for arm in ARMS) and not (in_union and heap_rank):
                raise ValueError("The allocator must select a known literal from the allowed formula heap")
        else:
            extra.update({f"{arm}_exact_alias_selected": False for arm in ARMS})
        enrichment.append(dict(row, **extra))
    table = out / ROWS
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(enrichment[0]))
        writer.writeheader()
        writer.writerows(enrichment)
    funnel = {}
    for name, group in (("all_witnessed", enrichment), ("stock_misses", [r for r in enrichment if r["stock_rank"] == "0"])):
        totals = Counter()
        for r in group:
            if r["witnessed"]:
                totals.update(witnessed=1, union=r["in_formula_union"], top2_union=r["in_top2_union"],
                              union_native=r["in_formula_union"] and r["exact_alias_within_10ppm"],
                              exact_in_interval=r["exact_alias_in_interval"],
                              interval_union=r["exact_alias_in_interval"] and r["in_formula_union"],
                              interval_union_native=r["exact_alias_in_interval"] and r["in_formula_union"] and r["exact_alias_within_10ppm"],
                              heap_with_union=bool(r["exact_alias_heap_rank"] and r["in_formula_union"]),
                              heap_with_union_native=bool(r["exact_alias_heap_rank"] and r["in_formula_union"] and r["exact_alias_within_10ppm"]))
                for arm in ARMS:
                    selected = r[f"{arm}_exact_alias_selected"]
                    totals.update({f"{arm}_selected": selected, f"{arm}_selected_native": selected and r["exact_alias_within_10ppm"]})
        funnel[name] = dict(totals)
    draws = np.random.default_rng(20261128).integers(0, len(enrichment), (5000, len(enrichment)))
    paired = {}
    for view in VIEWS:
        paired[view] = {}
        for metric in ("coarse_rank", "full_top100_rank", "lots_top25_rank", "stock_head20_new5_rank"):
            a, b = (np.asarray([int(r[f"{arm}__{view}__{metric}"]) for r in enrichment]) for arm in ARMS)
            item = dict(gained=int(((a == 0) & (b > 0)).sum()), lost=int(((a > 0) & (b == 0)).sum()))
            if metric in ("lots_top25_rank", "stock_head20_new5_rank"):
                delta = np.divide(1., b, out=np.zeros(len(b)), where=b > 0) - np.divide(1., a, out=np.zeros(len(a)), where=a > 0)
                cutoffs = {}
                for cutoff in (1, 5, 25):
                    old, new = (a > 0) & (a <= cutoff), (b > 0) & (b <= cutoff)
                    cutoffs[cutoff] = dict(gained=int((new & ~old).sum()), lost=int((old & ~new).sum()))
                item.update(delta_mrr25=float(delta.mean()), cutoffs=cutoffs,
                            paired_scaffold_ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist())
            paired[view][metric] = item
    emit(out / RESULT, dict(status="scored", cases=len(enrichment), sections=base["groups"], rows_sha256=digest(table),
                            shortlist_seal_sha256=base["shortlist_seal_sha256"],
                            comparison=paired, literal_witness_funnel=funnel, equal_budget=shortlist_seal["coverage"],
                            pins=pins, witness=witness, seconds=monotonic()-started, policy=POLICY,
                            scope="One predeclared strict interval only. Exact publisher aliases establish witnessed recall; "
                                  "the official identity score uses all available shortlist encodings. No hidden-set estimate."))


def receipt(name):
    return json.loads((REFS / f"075-{name}-2026-11-28.json").read_bytes())


def build(stage, out, rerank_ref=None, rerank_seal=None):
    from los_blind_formula_probe import heavy
    from los_formula_reachability import neutral_formula

    dependency = receipt("e180-los-rank-resolved-shard0-part0")
    resolver = receipt("e180-los-rdkit-shard0-part0")
    cache, proposal, stock = (receipt(name) for name in (
        "e18057-c34-query-cache", "e180-los-blind-formula-prefix", "0511-e18057-confirmation"))
    if (dependency.get("rank_status") != "COMPLETE" or not valid_ref(dependency.get("rank"))
            or not valid_sha(dependency.get("rank_seal_sha256")) or resolver["status"] != "RESOLVED"
            or resolver["resolver_status"] != "COMPLETE" or dependency["resolution"] != resolver["resolver"]
            or dependency["resolution_seal_sha256"] != resolver["seal_sha256"]
            or cache["status"] != "SEALED" or proposal["proposal_status"] != "COMPLETE"
            or stock["gpu"]["ref"] != fp.C34 or stock["gpu"]["seal_sha256"] != fp.C34_SEAL):
        raise ValueError("Waiting for the existing physical interval, Morgan heaps and all blinded upstream seals")
    source = resolver["seal"]
    pins = dict(resolver_ref=resolver["resolver"], resolver=resolver["seal_sha256"], candidate_file=source["path"],
                candidate_sha256=source["sha256"], candidate_rows=source["output_rows"], heap_ref=dependency["rank"],
                heap=dependency["rank_seal_sha256"], cache_ref=cache["cache"], cache=cache["seal_sha256"],
                proposal_ref=proposal["proposal"], proposal=proposal["proposal_seal_sha256"], c34=fp.C34_SEAL, control=False)
    mounts = [fp.C34, pins["cache_ref"], pins["proposal_ref"], pins["heap_ref"]]
    methods = [frozen_inputs, load_heaps, load_shortlist, fp.original_stock, fp.within_native, fp.conservative]
    if stage == "grade":
        if not valid_ref(rerank_ref) or not valid_sha(rerank_seal):
            raise ValueError("Grade requires the exact sealed quota prediction")
        reach, member = receipt("e180-los-formula-reachability"), receipt("e180-los-membership")
        if reach["status"] != "SCORED" or member["status"] != "AUDITED":
            raise ValueError("Expected exact publisher witness checks")
        witness = dict(reach_ref=reach["benchmark"], reach=reach["result_sha256"], target_ref=member["targets"],
                       target=member["targets_seal_sha256"])
        pins.update(rerank_ref=rerank_ref, rerank=rerank_seal, label_ref=stock["selection"], labels=stock["labels_sha256"])
        mounts.extend([rerank_ref, pins["label_ref"], pins["resolver_ref"], witness["reach_ref"], witness["target_ref"]])
        methods.extend([heavy, fp.first_rank, fp.paired_scores, fp.grade, neutral_formula, target_archive,
                        DigestReader, strict_alias_members, compare])
        launch = f"compare(out,{pins!r},{witness!r})"
    else:
        if rerank_ref or rerank_seal:
            raise ValueError("No completed prediction or witness archive enters prediction")
        methods.extend([allocate, prepare, fp.best_unique, fp.predict])
        launch = f"prepare(out,{pins!r})\npredict(out,{pins!r})"
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    methods_text = [getsource(method) for method in methods]
    if stage == "grade":
        index = methods.index(fp.grade)
        expected = 'shortlist_seal_sha256=pins["shortlist"]'
        if methods_text[index].count(expected) != 1:
            raise ValueError("The shared grader changed its shortlist seal reporting")
        # The quota predictor publishes its shortlist beside the rerank seal, in the same versioned input.
        methods_text[index] = methods_text[index].replace(
            expected, 'shortlist_seal_sha256=digest(mounted(pins["rerank_ref"].split("/")[1], SHORTLIST_FILES[0]))',
        )
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit", "hill"])
    source_input = getsource(fp.frozen_inputs).replace("def frozen_inputs(", "def source_inputs(", 1)
    names = ("ASSETS", "C34", "C34_SEAL", "QUERY_MANIFEST", "QUERY_PIN", "ARRAY", "BIT_PIN", "N_BITS", "SEAL", "E180_PINS",
             "PROPOSAL_FILE", "PROPOSAL_SEAL", "CASES", "VIEWS", "BUDGET", "FULL_LIMIT", "STOCK_LIMIT", "STOCK_HEAD", "PPM", "STOCK_FILE",
             "SHORTLIST_FILES", "RERANK_FILE", "RERANK_SEAL", "GRADE_FILE", "GRADE_ROWS")
    constants = {k: getattr(fp, k) for k in names}
    constants.update({k: globals()[k] for k in ("ARMS", "POLICY", "HEAPS", "HEAP_SEAL")})
    if stage == "grade":
        constants.update({k: globals()[k] for k in ("CORPUS_SHA", "REACH_ROWS", "REACH_RESULT", "BUFFER_BYTES", "HEADER",
                                                   "MAX_ROW_BYTES", "RESOLVER_SEAL", "RESULT", "ROWS")})
    identity = ("from collections import Counter\nfrom functools import lru_cache\n" +
                functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"]))
    launch_text = "\n".join("    " + line for line in launch.splitlines())
    code = "\n\n".join((
        "import io,json,os,re,subprocess,sys,tempfile\nfrom functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{k}={v!r}" for k, v in constants.items()), helpers, source_input,
        *methods_text, f"with tempfile.TemporaryDirectory(prefix='los-formula-quota-') as tmp:\n"
        f"    Path(tmp,'official_identity.py').write_text({identity!r})\n    sys.path.insert(0,tmp)\n{launch_text}\n",
    ))
    slug = PREDICTOR + ("-score" if stage == "grade" else "")
    compile(code, slug, "exec")
    compile(identity, "official_identity.py", "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    metadata = dict(id=f"{fp.OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                    kernel_sources=mounts, competition_sources=[],
                    dataset_sources=[common["WHEEL"]] if stage == "grade" else [fp.ASSETS, common["WHEEL"]])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return sha256(code.encode()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "grade"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--rerank-ref")
    cli.add_argument("--rerank-seal")
    print(build(**vars(cli.parse_args())))
