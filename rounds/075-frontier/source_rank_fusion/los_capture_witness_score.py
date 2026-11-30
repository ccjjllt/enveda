"""Score frozen author aliases in two verified LOTS capture streams."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from los_formula_reachability import ARMS, CASES, neutral_formula, RESULT as REACH_RESULT, ROWS as REACH_ROWS
from los_full_formula_capture import partition
from los_full_formula_resolution import (
    BUFFER_BYTES, CAPTURE_SEAL, CORPUS_ROWS, CORPUS_SHA, DigestReader, HEADER, MAX_ROW_BYTES, NATIVE,
    PENDING, PENDING_HEADER, REVISION, capture_geometry, lane_rows,
)
from los_prefix_probe import OWNER
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "enveda-075-los-capture-witness"
RESULT = "los_capture_witness_result.json"
ROWS = "los_capture_witness_rows.csv"


def target_archive(target_path, target_pin, reach_path, reach_pin):
    import csv

    targets = checked(target_path, target_pin)
    reach = checked(reach_path, reach_pin)
    literal_path = target_path.with_name("los_e180_targets.txt")
    roster_path = reach_path.with_name(REACH_ROWS)
    if (targets["status"] != "sealed" or targets["cases"] != CASES or targets["corpus_sha256"] != CORPUS_SHA
            or reach["status"] != "scored" or reach["cases"] != CASES or reach["pins"]["target_seal"] != target_pin
            or digest(literal_path) != targets["targets_sha256"] or digest(roster_path) != reach["rows_sha256"]):
        raise ValueError("Author aliases and independent formula score do not bind the same release")
    mapping = checked(target_path.with_name("los_e180_targets_map.json"), targets["mapping_sha256"])
    with roster_path.open(encoding="utf-8", newline="") as stream:
        score_rows = list(csv.DictReader(stream))
    roster = {row["molecule_id"]: row for row in score_rows}
    aliases = literal_path.read_bytes().splitlines()
    published = {}
    for alias, entries in zip(aliases, mapping["rows"], strict=True):
        for entry in entries:
            if "published" in entry["forms"]:
                case = entry["molecule_id"]
                if case in published or case not in roster:
                    raise ValueError("Duplicate or unbound author-canonical witness")
                published[case] = alias
    if (len(score_rows) != CASES or roster.keys() != mapping["stock_ranks"].keys()
            or published.keys() != roster.keys() or len(aliases) != targets["serializations"]
            or len(set(aliases)) != len(aliases)
            or any(int(r["stock_rank"]) != mapping["stock_ranks"][q] for q, r in roster.items())):
        raise ValueError("Independent witness and reference rosters differ")
    witnessed = {q: r for q, r in roster.items() if r["lot_witness"] == "True"}
    if (len(witnessed) != reach["witnessed_cases"] or len(witnessed) != 43
            or sum(int(r["stock_rank"]) == 0 for r in witnessed.values()) != reach["witnessed_stock_misses"]
            or any(r["formula_status"] != "verified" for r in witnessed.values())):
        raise ValueError("Expected independently witnessed and formula-verified published aliases")
    return witnessed, {q: published[q] for q in witnessed}, reach["pins"]["proposal_seal"]


def score(out, sources, pins, geometry, expected):
    import csv
    from collections import Counter, defaultdict
    from time import monotonic

    from rdkit import RDLogger, rdBase

    started = monotonic()
    RDLogger.DisableLog("rdApp.*")
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Use the fixed competition RDKit to assign known witness formulas")
    capture_path = mounted(sources["capture"].split("/")[1], CAPTURE_SEAL)
    capture = checked(capture_path, pins["capture"])
    capture_geometry(capture, geometry, expected)
    target_path = mounted(sources["targets"].split("/")[1], "los_e180_targets_seal.json")
    reach_path = mounted(sources["reach"].split("/")[1], REACH_RESULT)
    roster, published, proposal_pin = target_archive(target_path, pins["targets"], reach_path, pins["reach"])
    if proposal_pin != geometry["proposal_seal_sha256"]:
        raise ValueError("Witness formula ranks refer to different anonymous proposals")
    witness_by_alias = defaultdict(list)
    reference = {}
    for q, alias in published.items():
        formula = neutral_formula(alias.decode("ascii"))
        if formula is None:
            raise ValueError("A previously verified published alias has no normalized molecular formula")
        witness_by_alias[alias].append(q)
        reference[q] = formula

    counts = defaultdict(Counter)
    reports = {}
    assigned = set(capture["formulas"])
    formulas = {f.encode("ascii"): f for f in assigned}
    for lane, name in (("native", NATIVE), ("pending", PENDING)):
        lane_start = monotonic()
        report = reports[lane] = {}
        for _, _, declared, literal in lane_rows(capture_path.with_name(name), lane, capture["lanes"][lane], formulas, report):
            for q in witness_by_alias.get(literal, ()):
                kind = lane
                if lane == "native":
                    kind = "native_exact" if declared == reference[q] else "native_other"
                counts[q][kind] += 1
        if lane == "native" and any(report["declared_formula_histogram"].get(f, 0) != n
                                    for f, n in capture["native_formula_matches"].items()):
            raise ValueError("Native capture histogram differs from the seal")
        report["seconds"] = monotonic() - lane_start
        print(f"Verified {lane} capture input of {report['rows']:,} rows", flush=True)

    rows = []
    for q, entry in sorted(roster.items()):
        ranks = {arm: int(entry[arm]) for arm in ARMS}
        row = dict(molecule_id=q, stock_rank=int(entry["stock_rank"]), formula_in_shard=reference[q] in assigned,
                   native_exact=counts[q]["native_exact"], native_other=counts[q]["native_other"], pending=counts[q]["pending"])
        row.update(ranks)
        rows.append(row)
    groups = {"witnessed": rows, "stock_misses": [r for r in rows if r["stock_rank"] == 0]}
    table = out / ROWS
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    emit(out / RESULT, dict(status="audited", sources=sources, pins=pins, geometry=geometry, verified_inputs=reports,
                            rows_sha256=digest(table), groups={k: summarize(v) for k, v in groups.items()},
                            seconds=monotonic() - started,
                            scope="Only independently witnessed exact published aliases. The captured pending lane "
                                  "is pre-resolution. This scorer exports counts and case IDs, no structures or formulas."))


def summarize(rows):
    def counts(selected):
        captured = sum(bool(r["native_exact"] or r["native_other"] or r["pending"]) for r in selected)
        return dict(cases=len(selected), native_exact=sum(bool(r["native_exact"]) for r in selected),
                    native_other=sum(bool(r["native_other"]) for r in selected), pending=sum(bool(r["pending"]) for r in selected),
                    any_lane=captured, no_lane=len(selected) - captured)

    owned = [row for row in rows if row["formula_in_shard"]]
    return dict(all=counts(rows), assigned_to_shard=counts(owned), outside_shard=counts([r for r in rows if not r["formula_in_shard"]]),
                assigned_by_arm={arm: counts([r for r in owned if 0 < r[arm] <= 5]) for arm in ARMS})


def build(out, capture_ref, capture_seal):
    pattern = r"[\w-]+/enveda-075-los-full-formula-(\d{3})-(\d{3})/[1-9]\d*"
    match = re.fullmatch(pattern, capture_ref)
    if not match or not re.fullmatch(r"[0-9a-f]{64}", capture_seal):
        raise ValueError("Supply an exact capture version and seal SHA-256")
    shard_count, shard_index = map(int, match.groups())
    if not 1 <= shard_count <= 334 or not 0 <= shard_index < shard_count:
        raise ValueError("Invalid capture formula shard")

    def read(name):
        return json.loads((ROOT / "data/references" / f"075-{name}-2026-11-28.json").read_bytes())

    member = read("e180-los-membership")
    reach = read("e180-los-formula-reachability")
    prefix = read("e180-los-exact-formula-th-prefix")
    proposal = read("e180-los-blind-formula-prefix")
    release = read("e180-open-structure-catalogs")["lots_of_smiles"]
    replay = prefix["result"]
    complete = member["result"]
    proposal_pin = proposal["proposal_seal_sha256"]
    if (member["status"] != "AUDITED" or reach["status"] != "SCORED" or prefix["status"] != "MEASURED"
            or complete["corpus_sha256"] != CORPUS_SHA or complete["rows"] != CORPUS_ROWS
            or proposal_pin != replay["proposal_seal_sha256"] or proposal_pin != reach["result"]["pins"]["proposal_seal"]
            or member["targets_seal_sha256"] != reach["result"]["pins"]["target_seal"]
            or release["mirror_revision"] != REVISION or release["compressed_sha256"] != CORPUS_SHA):
        raise ValueError("Frozen formula applicability and independent witness receipts differ")
    counts = replay["native_formula_matches"]
    weights = {f: n + replay["slow_exact"]["formula_matches"].get(f, 0) for f, n in counts.items()}
    assignment, _ = partition(counts, weights, shard_count)
    assignment_pin = sha256(json.dumps(assignment, separators=(",", ":")).encode()).hexdigest()
    sources = dict(capture=capture_ref, targets=member["targets"], reach=reach["benchmark"])
    pins = dict(capture=capture_seal, targets=member["targets_seal_sha256"], reach=reach["result_sha256"])
    geometry = dict(shard_count=shard_count, shard_index=shard_index, assignment_sha256=assignment_pin,
                    proposal_seal_sha256=proposal_pin, proposal_sha256=proposal["proposal_seal"]["proposal_sha256"])
    expected = dict(formulas=assignment[shard_index], decoded_bytes=complete["decoded_bytes"],
                    compressed_bytes=complete["compressed_bytes"], source_parts=sorted(x["file"] for x in release["parts"]))
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    names = ("ARMS", "CASES", "BUFFER_BYTES", "CAPTURE_SEAL", "CORPUS_ROWS", "CORPUS_SHA", "HEADER", "MAX_ROW_BYTES",
             "NATIVE", "PENDING", "PENDING_HEADER", "REACH_RESULT", "REACH_ROWS", "RESULT", "REVISION", "ROWS")
    header = "import io,json,re,subprocess,sys\nfrom functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n"
    header += "inputs=Path('/kaggle/input');out=Path('/kaggle/working')"
    constants = "\n".join(f"{k}={globals()[k]!r}" for k in names)
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "digest", "emit", "hill", "mounted"])
    methods = (DigestReader, capture_geometry, lane_rows, neutral_formula, target_archive, summarize, score)
    code = "\n\n".join((header, common["METRIC_BOOTSTRAP"], constants, helpers, *(getsource(f) for f in methods),
                        f"score(out,{sources!r},{pins!r},{geometry!r},{expected!r})"))
    slug = f"{SLUG}-{shard_count:03d}-{shard_index:03d}"
    compile(code, slug, "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(code)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                competition_sources=[], dataset_sources=[common["WHEEL"]], kernel_sources=list(sources.values()))
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), sources=sources, pins=pins, geometry=geometry)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--capture-ref", required=True)
    cli.add_argument("--capture-seal", required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
