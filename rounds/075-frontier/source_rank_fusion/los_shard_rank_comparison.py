"""Compare independently graded E18057 shard-0 ranking scopes."""

import argparse
import csv
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from los_full_fingerprint_rerank import ARMS, CASES, GRADE_FILE, GRADE_ROWS, OWNER, PPM, VIEWS
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "enveda-075-los-shard0-full-comparison"
WITNESS_FILE = "los_capture_witness_result.json"
WITNESS_ROWS = "los_capture_witness_rows.csv"
RESULT = "los_shard0_rank_comparison.json"
ROWS = "los_shard0_rank_comparison_rows.csv"
STAGES = ("coarse_rank", "full_top100_rank", "lots_top25_rank", "stock_head20_new5_rank")


def checked_rows(path, pin, integer_columns):
    if digest(path) != pin:
        raise ValueError("The independent CSV changed")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = {row["molecule_id"]: {key: int(row[key]) for key in integer_columns} for row in rows}
    if len(rows) != CASES or len(values) != CASES:
        raise ValueError("Unexpected independent E18057 population")
    return values


def summarize(first, whole, stock, stage):
    import numpy as np

    old, new, base = (np.asarray(rows) for rows in (first, whole, stock))
    result = dict(first_hits=int((old > 0).sum()), whole_hits=int((new > 0).sum()),
                  gained=int(((new > 0) & (old == 0)).sum()), lost=int(((old > 0) & (new == 0)).sum()))
    if stage in ("coarse_rank", "full_top100_rank"):
        return result
    old_rr, new_rr, base_rr = (np.divide(1., v, out=np.zeros(len(v)), where=v > 0) for v in (old, new, base))
    difference = new_rr - old_rr
    draws = np.random.default_rng(20261129).integers(0, len(new), (5000, len(new)))
    result.update(first_mrr25=float(old_rr.mean()), whole_mrr25=float(new_rr.mean()),
                  stock_mrr25=float(base_rr.mean()), delta_vs_first=float(difference.mean()),
                  delta_vs_stock=float((new_rr - base_rr).mean()),
                  paired_scaffold_ci95_vs_first=np.quantile(difference[draws].mean(axis=1), [.025, .975]).tolist(),
                  paired_scaffold_ci95_vs_stock=np.quantile((new_rr-base_rr)[draws].mean(axis=1), [.025, .975]).tolist(),
                  cutoffs={k: dict(first=int(((old>0) & (old<=k)).sum()), whole=int(((new>0) & (new<=k)).sum()),
                                   stock=int(((base>0) & (base<=k)).sum()),
                                   gained_vs_first=int(((new>0) & (new<=k) & ((old==0) | (old>k))).sum()),
                                   lost_vs_first=int(((old>0) & (old<=k) & ((new==0) | (new>k))).sum()),
                                   gained_vs_stock=int(((new>0) & (new<=k) & ((base==0) | (base>k))).sum()),
                                   lost_vs_stock=int(((base>0) & (base<=k) & ((new==0) | (new>k))).sum())) for k in (1, 5, 25)})
    return result


def compare(out, inputs):
    fields = {f"{a}__{v}__{m}": m for a in ARMS for v in VIEWS for m in STAGES}
    grade, tables = {}, {}
    for role in ("first", "whole"):
        source = inputs[role]
        path = mounted(source["ref"].split("/")[1], GRADE_FILE)
        g = grade[role] = checked(path, source["sha256"])
        if g["status"] != "scored" or g["native_ppm"] != PPM or g["cases"] != CASES:
            raise ValueError("Expected the exact independent E18057 scorer")
        table = tables[role] = checked_rows(path.with_name(GRADE_ROWS), g["rows_sha256"], ("stock_rank", *fields))
        if any(n < 0 for row in table.values() for n in row.values()):
            raise ValueError("Negative candidate or stock rank")
    old, merged = (grade[k]["shortlist_input_scope"] for k in ("first", "whole"))
    fixed = ("cache_ref", "cache", "proposal_ref", "proposal", "c34")
    if (any(grade["first"][k] != grade["whole"][k] for k in ("labels_sha256", "proposal_seal_sha256"))
            or any(old[key] != merged[key] for key in fixed)
            or len(old["candidate_sources"]) != 1 or len(merged["candidate_sources"]) != 4
            or old["candidate_sources"][0] not in merged["candidate_sources"]
            or merged.get("candidate_checksum_scope") != "manifest of complete candidate files and intervals"):
        raise ValueError("The prior and full grades must share the same model, labels and part-zero bytes")
    source_refs = {item["candidate_ref"].split("/")[1] for item in merged["candidate_sources"]}
    if source_refs != {f"enveda-075-los-resolve-004-000-004-{i:03d}" for i in range(4)}:
        raise ValueError("The full grade must be sourced from every physical shard-0 quarter")
    for item in merged["candidate_sources"]:
        interval, = item["intervals"]
        start, stop, source_rows, range_rows = interval
        if (start, stop) != (1, None) or source_rows != range_rows:
            raise ValueError("A complete rank source is required for each quarter")
    wpath = mounted(inputs["witness"]["ref"].split("/")[1], WITNESS_FILE)
    witness = checked(wpath, inputs["witness"]["sha256"])
    if (witness["status"] != "audited" or witness["geometry"]["shard_index"] != 0
            or witness["geometry"]["shard_count"] != 4 or witness["geometry"]["proposal_seal_sha256"] != merged["proposal"]):
        raise ValueError("The witness audit refers to another shard or proposal")
    raw_witness = wpath.with_name(WITNESS_ROWS)
    if digest(raw_witness) != witness["rows_sha256"]:
        raise ValueError("The independent physical witness table changed")
    with raw_witness.open(newline="") as stream:
        seen = {r["molecule_id"] for r in csv.DictReader(stream)
                if not int(r["stock_rank"]) and r["formula_in_shard"] == "True" and int(r["native_exact"]) > 0}
    first, whole = tables["first"], tables["whole"]
    if first.keys() != whole.keys() or not seen <= first.keys() or len(seen) != 12 or any(
        first[q]["stock_rank"] != whole[q]["stock_rank"] for q in first
    ) or sum(r["stock_rank"] > 0 for r in first.values()) != 1:
        raise ValueError("First-quarter, full and physical witness rosters disagree")
    ids = sorted(first)
    populations = {"all": ids, "stock_misses": [q for q in ids if not first[q]["stock_rank"]],
                   "shard0_exact_native_stock_misses": sorted(seen)}
    groups = {name: dict(cases=len(subset), arms={column: summarize(
        [first[q][column] for q in subset], [whole[q][column] for q in subset],
        [first[q]["stock_rank"] for q in subset], stage) for column, stage in fields.items()})
        for name, subset in populations.items()}
    dest = out/ROWS
    names = ["molecule_id", "stock_rank", "shard0_exact_native_witness"] + [
        f"{role}__{name}" for role in ("first", "whole") for name in fields]
    with dest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        for q in ids:
            writer.writerow(dict(molecule_id=q, stock_rank=first[q]["stock_rank"], shard0_exact_native_witness=q in seen,
                                 **{f"{role}__{name}": table[q][name] for role, table in tables.items() for name in fields}))
    emit(out/RESULT, dict(status="scored", inputs=inputs, cases=CASES, rows_sha256=digest(dest), groups=groups,
                          scope="All four captured physical intervals of formula shard 0/4. Fixed E18057 external identities."))


def build(out, first, whole, witness):
    def checked_ref(spec):
        ref, _, pin = spec.partition("=")
        if not re.fullmatch(r"jiyujia/[\w-]+/[1-9]\d*", ref) or not re.fullmatch(r"[a-f0-9]{64}", pin):
            raise ValueError("Provide exact jiyujia scorer version=SHA256")
        return dict(ref=ref, sha256=pin)

    pins = {k: checked_ref(v) for k, v in (("first", first), ("whole", whole), ("witness", witness))}
    mounts = [v["ref"] for v in pins.values()]
    if len({v.split("/")[1] for v in mounts}) != len(mounts):
        raise ValueError("Independent mounted slugs must be distinct")
    common = run_path(str(HERE.parent/"virtual_np/build.py"))
    constants = ("CASES", "PPM", "ARMS", "VIEWS", "STAGES", "GRADE_FILE", "GRADE_ROWS", "WITNESS_FILE", "WITNESS_ROWS", "RESULT", "ROWS")
    code = "\n\n".join((
        "import csv,json\nfrom hashlib import sha256,file_digest\nfrom pathlib import Path\ninputs=Path('/kaggle/input')",
        "\n".join(f"{k}={globals()[k]!r}" for k in constants),
        functions(HERE.parent/"formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"]),
        *(getsource(f) for f in (checked_rows, summarize, compare)),
        f"compare(Path('/kaggle/working'),{pins!r})\n",
    ))
    compile(code, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out/"run.py").write_text(code)
    (out/"kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
        is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
        kernel_sources=mounts, dataset_sources=[], competition_sources=[]), indent=2)+"\n")
    return sha256(code.encode()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    for role in ("first", "whole", "witness"):
        cli.add_argument("--"+role, required=True, metavar="VERSION=SHA256")
    print(build(**vars(cli.parse_args())))
